// Ancuti et al. (2018) Color Balance and Fusion for Underwater Image Enhancement
// GPU compute shader pipeline (wgpu / WGSL).
//
// RGB and Lab intermediate buffers are stored as packed f16 (2 x u32 per pixel via
// pack2x16float / unpack2x16float) for 2x memory bandwidth and compact VRAM footprint.

struct AncutiParams {
    width: u32,
    height: u32,
    dst_w: u32,
    dst_h: u32,
    lut_enabled: u32,
    lut_size: u32,
    side_by_side: u32,
    gamma_enabled: u32,
    gamma: f32,
    gamma_contrast: f32,
    sharpen_strength: f32,
    l_min: f32,
    stretch_gain: f32,
    dr: f32,
    db: f32,
    num_partials: u32,
    wb_gains: vec4<f32>,
    lut_domain_min: vec4<f32>,
    lut_domain_max: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: AncutiParams;

fn unpack_rgb16f(w0: u32, w1: u32) -> vec3<f32> {
    let rg = unpack2x16float(w0);
    let ba = unpack2x16float(w1);
    return vec3<f32>(rg.x, rg.y, ba.x);
}

fn pack_rgb16f(v: vec3<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(vec2<f32>(v.z, 0.0)));
}

fn unpack_rgba16u(w0: u32, w1: u32) -> vec4<f32> {
    let rg = unpack2x16unorm(w0);
    let ba = unpack2x16unorm(w1);
    return vec4<f32>(rg.x, rg.y, ba.x, ba.y);
}

fn pack_rgba16u(v: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16unorm(v.xy), pack2x16unorm(v.zw));
}

// ============================================================================
// Pass 1: Unpack RGBA16 + optional 3D LUT -> packed f16 RGB + workgroup sum
// ============================================================================
@group(1) @binding(0) var<storage, read> p1_in_pixels: array<u32>;
@group(1) @binding(1) var<storage, read> p1_lut_table: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> p1_rgb_out: array<u32>;
@group(1) @binding(3) var<storage, read_write> p1_partials: array<vec4<f32>>;

var<workgroup> wg_sum: array<vec4<f32>, 256>;

fn lut_at(r: u32, g: u32, b: u32, n: u32) -> vec3<f32> {
    return p1_lut_table[(b * n + g) * n + r].xyz;
}

fn sample_lut(rgb: vec3<f32>) -> vec3<f32> {
    let n = params.lut_size;
    let max_idx = f32(n - 1u);
    let span = max(params.lut_domain_max.xyz - params.lut_domain_min.xyz, vec3<f32>(1e-6));
    let norm = clamp((rgb - params.lut_domain_min.xyz) / span, vec3<f32>(0.0), vec3<f32>(1.0));
    let coords = norm * max_idx;

    let r0 = min(u32(floor(coords.x)), n - 1u);
    let g0 = min(u32(floor(coords.y)), n - 1u);
    let b0 = min(u32(floor(coords.z)), n - 1u);
    let r1 = min(r0 + 1u, n - 1u);
    let g1 = min(g0 + 1u, n - 1u);
    let b1 = min(b0 + 1u, n - 1u);

    let fr = coords.x - f32(r0);
    let fg = coords.y - f32(g0);
    let fb = coords.z - f32(b0);

    let c00 = mix(lut_at(r0, g0, b0, n), lut_at(r1, g0, b0, n), fr);
    let c10 = mix(lut_at(r0, g1, b0, n), lut_at(r1, g1, b0, n), fr);
    let c01 = mix(lut_at(r0, g0, b1, n), lut_at(r1, g0, b1, n), fr);
    let c11 = mix(lut_at(r0, g1, b1, n), lut_at(r1, g1, b1, n), fr);
    let c0 = mix(c00, c10, fg);
    let c1 = mix(c01, c11, fg);
    return clamp(mix(c0, c1, fb), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(16, 16, 1)
fn unpack_lut_and_sum(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    var val = vec4<f32>(0.0);
    if (gid.x < params.width && gid.y < params.height) {
        let off = (gid.y * params.width + gid.x) * 2u;
        var rgb = unpack_rgba16u(p1_in_pixels[off], p1_in_pixels[off + 1u]).xyz;
        if (params.lut_enabled != 0u) {
            rgb = sample_lut(rgb);
        }
        let pk = pack_rgb16f(rgb);
        p1_rgb_out[off] = pk.x;
        p1_rgb_out[off + 1u] = pk.y;
        val = vec4<f32>(rgb, 1.0);
    }
    wg_sum[lidx] = val;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lidx < stride) {
            wg_sum[lidx] = wg_sum[lidx] + wg_sum[lidx + stride];
        }
        workgroupBarrier();
    }
    if (lidx == 0u) {
        p1_partials[wid.y * nwg.x + wid.x] = wg_sum[0];
    }
}

// ============================================================================
// Reduction Pass: Sum partials[0..num_partials] -> stats[0] (mean in xyz, count in w)
// ============================================================================
@group(1) @binding(0) var<storage, read> red_partials: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> red_stats: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn reduce_partials(@builtin(local_invocation_index) lidx: u32) {
    var acc = vec4<f32>(0.0);
    var i = lidx;
    while (i < params.num_partials) {
        acc = acc + red_partials[i];
        i = i + 256u;
    }
    wg_sum[lidx] = acc;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lidx < stride) {
            wg_sum[lidx] = wg_sum[lidx] + wg_sum[lidx + stride];
        }
        workgroupBarrier();
    }
    if (lidx == 0u) {
        let total = wg_sum[0];
        let inv_n = 1.0 / max(total.w, 1.0);
        red_stats[0] = vec4<f32>(total.xyz * inv_n, total.w);
    }
}

// ============================================================================
// Pass 2: Channel compensation in-place on rgb + workgroup sum
// ============================================================================
@group(1) @binding(0) var<storage, read_write> p2_rgb: array<u32>;
@group(1) @binding(1) var<storage, read_write> p2_partials: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn compensate_and_sum(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    var val = vec4<f32>(0.0);
    if (gid.x < params.width && gid.y < params.height) {
        let off = (gid.y * params.width + gid.x) * 2u;
        let p = clamp(unpack_rgb16f(p2_rgb[off], p2_rgb[off + 1u]), vec3<f32>(0.0), vec3<f32>(1.0));
        let rc = clamp(p.x + params.dr * (1.0 - p.x) * p.y, 0.0, 1.0);
        let bc = clamp(p.z + params.db * (1.0 - p.z) * p.y, 0.0, 1.0);
        let out_c = vec3<f32>(rc, p.y, bc);
        let pk = pack_rgb16f(out_c);
        p2_rgb[off] = pk.x;
        p2_rgb[off + 1u] = pk.y;
        val = vec4<f32>(out_c, 1.0);
    }
    wg_sum[lidx] = val;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lidx < stride) {
            wg_sum[lidx] = wg_sum[lidx] + wg_sum[lidx + stride];
        }
        workgroupBarrier();
    }
    if (lidx == 0u) {
        p2_partials[wid.y * nwg.x + wid.x] = wg_sum[0];
    }
}

// ============================================================================
// Pass 3: Gray-World WB in-place + 1024-bin luminance histogram (workgroup-local)
// ============================================================================
@group(1) @binding(0) var<storage, read_write> p3_rgb: array<u32>;
@group(1) @binding(1) var<storage, read_write> p3_hist: array<atomic<u32>>;

var<workgroup> wg_hist: array<atomic<u32>, 1024>;

@compute @workgroup_size(16, 16, 1)
fn wb_and_hist(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    for (var k = 0u; k < 4u; k = k + 1u) {
        atomicStore(&wg_hist[lidx + k * 256u], 0u);
    }
    workgroupBarrier();

    if (gid.x < params.width && gid.y < params.height) {
        let off = (gid.y * params.width + gid.x) * 2u;
        let p = unpack_rgb16f(p3_rgb[off], p3_rgb[off + 1u]);
        let wb = clamp(p * params.wb_gains.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
        let pk = pack_rgb16f(wb);
        p3_rgb[off] = pk.x;
        p3_rgb[off + 1u] = pk.y;
        let l = clamp(0.2126 * wb.x + 0.7152 * wb.y + 0.0722 * wb.z, 0.0, 1.0);
        let bin = min(u32(round(l * 1023.0)), 1023u);
        atomicAdd(&wg_hist[bin], 1u);
    }
    workgroupBarrier();

    for (var k = 0u; k < 4u; k = k + 1u) {
        let b = lidx + k * 256u;
        let c = atomicLoad(&wg_hist[b]);
        if (c > 0u) {
            atomicAdd(&p3_hist[b], c);
        }
    }
}

// ============================================================================
// Pass 4a: Luminance stretch in-place on rgb + generate Input 1 (gamma)
// ============================================================================
@group(1) @binding(0) var<storage, read_write> p4_rgb: array<u32>;
@group(1) @binding(1) var<storage, read_write> p4_input1: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn stretch_and_input1(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let off = (gid.y * params.width + gid.x) * 2u;
    var p = unpack_rgb16f(p4_rgb[off], p4_rgb[off + 1u]);
    let l = 0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z;
    if (l > 1e-6) {
        let l_out = clamp((l - params.l_min) * params.stretch_gain, 0.0, 1.0);
        p = clamp(p * (l_out / l), vec3<f32>(0.0), vec3<f32>(1.0));
        let pkp = pack_rgb16f(p);
        p4_rgb[off] = pkp.x;
        p4_rgb[off + 1u] = pkp.y;
    }
    let in1 = pow(max(p, vec3<f32>(0.0)), vec3<f32>(params.gamma_contrast));
    let pk1 = pack_rgb16f(in1);
    p4_input1[off] = pk1.x;
    p4_input1[off + 1u] = pk1.y;
}

// ============================================================================
// Reusable 5-tap separable Gaussian blur on packed f16 RGB (L1-cached direct reads)
// ============================================================================
@group(1) @binding(0) var<storage, read> blur_src: array<u32>;
@group(1) @binding(1) var<storage, read_write> blur_dst: array<u32>;

fn load_blur_src(idx: u32) -> vec3<f32> {
    let off = idx * 2u;
    return unpack_rgb16f(blur_src[off], blur_src[off + 1u]);
}

@compute @workgroup_size(16, 16, 1)
fn blur_rgb_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let max_x = i32(params.width) - 1;
    let row = gid.y * params.width;
    let x = i32(gid.x);

    let p0 = load_blur_src(row + u32(clamp(x - 2, 0, max_x)));
    let p1 = load_blur_src(row + u32(clamp(x - 1, 0, max_x)));
    let p2 = load_blur_src(row + gid.x);
    let p3 = load_blur_src(row + u32(clamp(x + 1, 0, max_x)));
    let p4 = load_blur_src(row + u32(clamp(x + 2, 0, max_x)));

    let acc = (p0 + p4) * (1.0 / 16.0) + (p1 + p3) * (4.0 / 16.0) + p2 * (6.0 / 16.0);
    let off = (row + gid.x) * 2u;
    let pk = pack_rgb16f(acc);
    blur_dst[off] = pk.x;
    blur_dst[off + 1u] = pk.y;
}

@compute @workgroup_size(16, 16, 1)
fn blur9_rgb_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let max_x = i32(params.width) - 1;
    let row = gid.y * params.width;
    let x = i32(gid.x);

    let p0 = load_blur_src(row + u32(clamp(x - 4, 0, max_x)));
    let p1 = load_blur_src(row + u32(clamp(x - 3, 0, max_x)));
    let p2 = load_blur_src(row + u32(clamp(x - 2, 0, max_x)));
    let p3 = load_blur_src(row + u32(clamp(x - 1, 0, max_x)));
    let p4 = load_blur_src(row + gid.x);
    let p5 = load_blur_src(row + u32(clamp(x + 1, 0, max_x)));
    let p6 = load_blur_src(row + u32(clamp(x + 2, 0, max_x)));
    let p7 = load_blur_src(row + u32(clamp(x + 3, 0, max_x)));
    let p8 = load_blur_src(row + u32(clamp(x + 4, 0, max_x)));

    let acc = (p0 + p8) * (1.0 / 256.0)
            + (p1 + p7) * (8.0 / 256.0)
            + (p2 + p6) * (28.0 / 256.0)
            + (p3 + p5) * (56.0 / 256.0)
            + p4 * (70.0 / 256.0);
    let off = (row + gid.x) * 2u;
    let pk = pack_rgb16f(acc);
    blur_dst[off] = pk.x;
    blur_dst[off + 1u] = pk.y;
}

// ============================================================================
// Fused Pass 4c: Vertical 9-tap blur + Unsharp mask -> Input 2
// ============================================================================
@group(1) @binding(0) var<storage, read> usm_src: array<u32>;
@group(1) @binding(1) var<storage, read> usm_blur_h: array<u32>;
@group(1) @binding(2) var<storage, read_write> usm_dst: array<u32>;

fn load_usm_blur_h(idx: u32) -> vec3<f32> {
    let off = idx * 2u;
    return unpack_rgb16f(usm_blur_h[off], usm_blur_h[off + 1u]);
}

@compute @workgroup_size(16, 16, 1)
fn blur9_v_and_unsharp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let max_y = i32(params.height) - 1;
    let y = i32(gid.y);
    let w = params.width;

    let p0 = load_usm_blur_h(u32(clamp(y - 4, 0, max_y)) * w + gid.x);
    let p1 = load_usm_blur_h(u32(clamp(y - 3, 0, max_y)) * w + gid.x);
    let p2 = load_usm_blur_h(u32(clamp(y - 2, 0, max_y)) * w + gid.x);
    let p3 = load_usm_blur_h(u32(clamp(y - 1, 0, max_y)) * w + gid.x);
    let p4 = load_usm_blur_h(gid.y * w + gid.x);
    let p5 = load_usm_blur_h(u32(clamp(y + 1, 0, max_y)) * w + gid.x);
    let p6 = load_usm_blur_h(u32(clamp(y + 2, 0, max_y)) * w + gid.x);
    let p7 = load_usm_blur_h(u32(clamp(y + 3, 0, max_y)) * w + gid.x);
    let p8 = load_usm_blur_h(u32(clamp(y + 4, 0, max_y)) * w + gid.x);
    let b = (p0 + p8) * (1.0 / 256.0)
          + (p1 + p7) * (8.0 / 256.0)
          + (p2 + p6) * (28.0 / 256.0)
          + (p3 + p5) * (56.0 / 256.0)
          + p4 * (70.0 / 256.0);

    let off = (gid.y * w + gid.x) * 2u;
    let s = unpack_rgb16f(usm_src[off], usm_src[off + 1u]);
    let out_c = clamp(s + params.sharpen_strength * (s - b), vec3<f32>(0.0), vec3<f32>(1.0));
    let pk = pack_rgb16f(out_c);
    usm_dst[off] = pk.x;
    usm_dst[off + 1u] = pk.y;
}

// ============================================================================
// Pass 5: Weight map computation (fused blur_v -> Lab + mean Lab + saliency + Lap + Sat)
// ============================================================================
fn srgb_to_lin_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn lab_f(t: f32) -> f32 {
    if (t > 0.008856) {
        return pow(t, 1.0 / 3.0);
    }
    return 7.787 * t + 16.0 / 116.0;
}

fn srgb_to_lab(rgb: vec3<f32>) -> vec3<f32> {
    let r = srgb_to_lin_ch(clamp(rgb.x, 0.0, 1.0));
    let g = srgb_to_lin_ch(clamp(rgb.y, 0.0, 1.0));
    let b = srgb_to_lin_ch(clamp(rgb.z, 0.0, 1.0));

    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) * (1.0 / 0.95047);
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) * (1.0 / 1.08883);

    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    return vec3<f32>(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz));
}

@group(1) @binding(0) var<storage, read> lab_blurred_src: array<u32>;
@group(1) @binding(1) var<storage, read_write> lab_dst: array<u32>;
@group(1) @binding(2) var<storage, read_write> lab_partials: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn lab_and_sum(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    var val = vec4<f32>(0.0);
    if (gid.x < params.width && gid.y < params.height) {
        let off = (gid.y * params.width + gid.x) * 2u;
        let rgb = unpack_rgb16f(lab_blurred_src[off], lab_blurred_src[off + 1u]);
        let lab = srgb_to_lab(rgb);
        let pk = pack_rgb16f(lab);
        lab_dst[off] = pk.x;
        lab_dst[off + 1u] = pk.y;
        val = vec4<f32>(lab, 1.0);
    }
    wg_sum[lidx] = val;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lidx < stride) {
            wg_sum[lidx] = wg_sum[lidx] + wg_sum[lidx + stride];
        }
        workgroupBarrier();
    }
    if (lidx == 0u) {
        lab_partials[wid.y * nwg.x + wid.x] = wg_sum[0];
    }
}

@group(1) @binding(0) var<storage, read> sal_lab: array<u32>;
@group(1) @binding(1) var<storage, read> sal_mean_stats: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> sal_out: array<f32>;
@group(1) @binding(3) var<storage, read_write> sal_max_bits: array<atomic<u32>>;

var<workgroup> wg_max: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn saliency_and_max(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    var d = 0.0;
    if (gid.x < params.width && gid.y < params.height) {
        let idx = gid.y * params.width + gid.x;
        let off = idx * 2u;
        let lab = unpack_rgb16f(sal_lab[off], sal_lab[off + 1u]);
        let mean_lab = sal_mean_stats[0].xyz;
        d = length(lab - mean_lab);
        sal_out[idx] = d;
    }
    wg_max[lidx] = d;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (lidx < stride) {
            wg_max[lidx] = max(wg_max[lidx], wg_max[lidx + stride]);
        }
        workgroupBarrier();
    }
    if (lidx == 0u) {
        atomicMax(&sal_max_bits[0], bitcast<u32>(max(wg_max[0], 0.0)));
    }
}

@group(1) @binding(0) var<storage, read> cw_img: array<u32>;
@group(1) @binding(1) var<storage, read> cw_sal: array<f32>;
@group(1) @binding(2) var<storage, read> cw_max_bits: array<u32>;
@group(1) @binding(3) var<storage, read_write> cw_out: array<f32>;

fn load_cw_img(idx: u32) -> vec3<f32> {
    let off = idx * 2u;
    return unpack_rgb16f(cw_img[off], cw_img[off + 1u]);
}

fn luma_of(rgb: vec3<f32>) -> f32 {
    return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

fn sample_cw_sal(x: u32, y: u32) -> f32 {
    let sw = params.dst_w;
    let sh = params.dst_h;
    let fx = f32(x) * 0.5;
    let fy = f32(y) * 0.5;
    let x0 = min(u32(floor(fx)), sw - 1u);
    let y0 = min(u32(floor(fy)), sh - 1u);
    let x1 = min(x0 + 1u, sw - 1u);
    let y1 = min(y0 + 1u, sh - 1u);
    let wx = fx - f32(x0);
    let wy = fy - f32(y0);
    let s00 = cw_sal[y0 * sw + x0];
    let s10 = cw_sal[y0 * sw + x1];
    let s01 = cw_sal[y1 * sw + x0];
    let s11 = cw_sal[y1 * sw + x1];
    return mix(mix(s00, s10, wx), mix(s01, s11, wx), wy);
}

fn compute_raw_weight(gid: vec3<u32>) -> f32 {
    let w = params.width;
    let h = params.height;
    let x = gid.x;
    let y = gid.y;
    let idx = y * w + x;

    let c_rgb = load_cw_img(idx);
    let c_l = luma_of(c_rgb);

    let d_sat = c_rgb - vec3<f32>(c_l);
    let w_sat = sqrt(dot(d_sat, d_sat) * (1.0 / 3.0));

    let xl = select(x - 1u, 0u, x == 0u);
    let xr = min(x + 1u, w - 1u);
    let yu = select(y - 1u, 0u, y == 0u);
    let yd = min(y + 1u, h - 1u);

    let ll = luma_of(load_cw_img(y * w + xl));
    let lr = luma_of(load_cw_img(y * w + xr));
    let lu = luma_of(load_cw_img(yu * w + x));
    let ld = luma_of(load_cw_img(yd * w + x));
    let w_lap = abs(4.0 * c_l - ll - lr - lu - ld);

    let max_sal = bitcast<f32>(cw_max_bits[0]);
    let inv_sal = select(0.0, 1.0 / max_sal, max_sal > 1e-6);
    let w_sal = sample_cw_sal(x, y) * inv_sal;

    return w_lap + w_sal + w_sat;
}

@compute @workgroup_size(16, 16, 1)
fn combine_weight(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    cw_out[idx] = compute_raw_weight(gid);
}

// Fused combine_weight for Input 2 + normalize into cw_out (which holds raw_w1).
@compute @workgroup_size(16, 16, 1)
fn combine_weight_and_normalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let a = cw_out[idx] + 0.1;
    let b = compute_raw_weight(gid) + 0.1;
    cw_out[idx] = a / max(a + b, 1e-6);
}

// ============================================================================
// Pass 6: Fused 5-tap blur + 2x subsample (RGB and Scalar)
// ============================================================================
@compute @workgroup_size(16, 16, 1)
fn downsample_rgb_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.height) {
        return;
    }
    let w = i32(params.width);
    let max_x = w - 1;
    let row = gid.y * params.width;
    let sx = min(i32(gid.x * 2u), max_x);

    let p0 = load_blur_src(row + u32(clamp(sx - 2, 0, max_x)));
    let p1 = load_blur_src(row + u32(clamp(sx - 1, 0, max_x)));
    let p2 = load_blur_src(row + u32(sx));
    let p3 = load_blur_src(row + u32(clamp(sx + 1, 0, max_x)));
    let p4 = load_blur_src(row + u32(clamp(sx + 2, 0, max_x)));

    let acc = (p0 + p4) * (1.0 / 16.0) + (p1 + p3) * (4.0 / 16.0) + p2 * (6.0 / 16.0);
    let off = (gid.y * params.dst_w + gid.x) * 2u;
    let pk = pack_rgb16f(acc);
    blur_dst[off] = pk.x;
    blur_dst[off + 1u] = pk.y;
}

@compute @workgroup_size(16, 16, 1)
fn downsample_rgb_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let h = i32(params.height);
    let max_y = h - 1;
    let nw = params.dst_w;
    let sy = min(i32(gid.y * 2u), max_y);

    let p0 = load_blur_src(u32(clamp(sy - 2, 0, max_y)) * nw + gid.x);
    let p1 = load_blur_src(u32(clamp(sy - 1, 0, max_y)) * nw + gid.x);
    let p2 = load_blur_src(u32(sy) * nw + gid.x);
    let p3 = load_blur_src(u32(clamp(sy + 1, 0, max_y)) * nw + gid.x);
    let p4 = load_blur_src(u32(clamp(sy + 2, 0, max_y)) * nw + gid.x);

    let acc = (p0 + p4) * (1.0 / 16.0) + (p1 + p3) * (4.0 / 16.0) + p2 * (6.0 / 16.0);
    let off = (gid.y * nw + gid.x) * 2u;
    let pk = pack_rgb16f(acc);
    blur_dst[off] = pk.x;
    blur_dst[off + 1u] = pk.y;
}

@group(1) @binding(0) var<storage, read> sblur_src: array<f32>;
@group(1) @binding(1) var<storage, read_write> sblur_dst: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn downsample_scalar_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.height) {
        return;
    }
    let w = i32(params.width);
    let max_x = w - 1;
    let row = gid.y * params.width;
    let sx = min(i32(gid.x * 2u), max_x);

    let p0 = sblur_src[row + u32(clamp(sx - 2, 0, max_x))];
    let p1 = sblur_src[row + u32(clamp(sx - 1, 0, max_x))];
    let p2 = sblur_src[row + u32(sx)];
    let p3 = sblur_src[row + u32(clamp(sx + 1, 0, max_x))];
    let p4 = sblur_src[row + u32(clamp(sx + 2, 0, max_x))];

    sblur_dst[gid.y * params.dst_w + gid.x] =
        (p0 + p4) * (1.0 / 16.0) + (p1 + p3) * (4.0 / 16.0) + p2 * (6.0 / 16.0);
}

@compute @workgroup_size(16, 16, 1)
fn downsample_scalar_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }
    let h = i32(params.height);
    let max_y = h - 1;
    let nw = params.dst_w;
    let sy = min(i32(gid.y * 2u), max_y);

    let p0 = sblur_src[u32(clamp(sy - 2, 0, max_y)) * nw + gid.x];
    let p1 = sblur_src[u32(clamp(sy - 1, 0, max_y)) * nw + gid.x];
    let p2 = sblur_src[u32(sy) * nw + gid.x];
    let p3 = sblur_src[u32(clamp(sy + 1, 0, max_y)) * nw + gid.x];
    let p4 = sblur_src[u32(clamp(sy + 2, 0, max_y)) * nw + gid.x];

    sblur_dst[gid.y * nw + gid.x] =
        (p0 + p4) * (1.0 / 16.0) + (p1 + p3) * (4.0 / 16.0) + p2 * (6.0 / 16.0);
}

// ============================================================================
// Pass 7: Pyramid base blend & Laplacian reconstruction + final RGBA16 pack
// ============================================================================
@group(1) @binding(0) var<storage, read> base_g1: array<u32>;
@group(1) @binding(1) var<storage, read> base_g2: array<u32>;
@group(1) @binding(2) var<storage, read> base_w1: array<f32>;
@group(1) @binding(3) var<storage, read_write> base_acc: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn pyramid_base_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let off = idx * 2u;
    let a = base_w1[idx];
    let b = 1.0 - a;
    let c1 = unpack_rgb16f(base_g1[off], base_g1[off + 1u]);
    let c2 = unpack_rgb16f(base_g2[off], base_g2[off + 1u]);
    let pk = pack_rgb16f(a * c1 + b * c2);
    base_acc[off] = pk.x;
    base_acc[off + 1u] = pk.y;
}

@group(1) @binding(0) var<storage, read> s1_g1: array<u32>;
@group(1) @binding(1) var<storage, read> s1_g2: array<u32>;
@group(1) @binding(2) var<storage, read> s1_w1: array<f32>;
@group(1) @binding(3) var<storage, read> s1_in_pixels: array<u32>;
@group(1) @binding(4) var<storage, read_write> s1_out_pixels: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn pyramid_single_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let off = idx * 2u;
    let orig = unpack_rgba16u(s1_in_pixels[off], s1_in_pixels[off + 1u]);
    if (params.side_by_side != 0u && gid.x >= params.width / 2u) {
        let pk = pack_rgba16u(orig);
        s1_out_pixels[off] = pk.x;
        s1_out_pixels[off + 1u] = pk.y;
        return;
    }
    let a = s1_w1[idx];
    let b = 1.0 - a;
    let c1 = unpack_rgb16f(s1_g1[off], s1_g1[off + 1u]);
    let c2 = unpack_rgb16f(s1_g2[off], s1_g2[off + 1u]);
    var rgb = clamp(a * c1 + b * c2, vec3<f32>(0.0), vec3<f32>(1.0));
    if (params.gamma_enabled != 0u) {
        rgb = clamp(pow(rgb, vec3<f32>(params.gamma)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let pk = pack_rgba16u(vec4<f32>(rgb, orig.w));
    s1_out_pixels[off] = pk.x;
    s1_out_pixels[off + 1u] = pk.y;
}

@group(1) @binding(0) var<storage, read> rec_cur1: array<u32>;
@group(1) @binding(1) var<storage, read> rec_cur2: array<u32>;
@group(1) @binding(2) var<storage, read> rec_cur_w1: array<f32>;
@group(1) @binding(3) var<storage, read> rec_next1: array<u32>;
@group(1) @binding(4) var<storage, read> rec_next2: array<u32>;
@group(1) @binding(5) var<storage, read> rec_src_acc: array<u32>;
@group(1) @binding(6) var<storage, read_write> rec_dst_acc: array<u32>;
@group(1) @binding(7) var<storage, read> rec_in_pixels: array<u32>;

fn bilerp_next1(nw: u32, x0: u32, x1: u32, y0: u32, y1: u32, wx: f32, wy: f32) -> vec3<f32> {
    let o00 = (y0 * nw + x0) * 2u;
    let o10 = (y0 * nw + x1) * 2u;
    let o01 = (y1 * nw + x0) * 2u;
    let o11 = (y1 * nw + x1) * 2u;
    let p00 = unpack_rgb16f(rec_next1[o00], rec_next1[o00 + 1u]);
    let p10 = unpack_rgb16f(rec_next1[o10], rec_next1[o10 + 1u]);
    let p01 = unpack_rgb16f(rec_next1[o01], rec_next1[o01 + 1u]);
    let p11 = unpack_rgb16f(rec_next1[o11], rec_next1[o11 + 1u]);
    return mix(mix(p00, p10, wx), mix(p01, p11, wx), wy);
}

fn bilerp_next2(nw: u32, x0: u32, x1: u32, y0: u32, y1: u32, wx: f32, wy: f32) -> vec3<f32> {
    let o00 = (y0 * nw + x0) * 2u;
    let o10 = (y0 * nw + x1) * 2u;
    let o01 = (y1 * nw + x0) * 2u;
    let o11 = (y1 * nw + x1) * 2u;
    let p00 = unpack_rgb16f(rec_next2[o00], rec_next2[o00 + 1u]);
    let p10 = unpack_rgb16f(rec_next2[o10], rec_next2[o10 + 1u]);
    let p01 = unpack_rgb16f(rec_next2[o01], rec_next2[o01 + 1u]);
    let p11 = unpack_rgb16f(rec_next2[o11], rec_next2[o11 + 1u]);
    return mix(mix(p00, p10, wx), mix(p01, p11, wx), wy);
}

fn bilerp_src_acc(nw: u32, x0: u32, x1: u32, y0: u32, y1: u32, wx: f32, wy: f32) -> vec3<f32> {
    let o00 = (y0 * nw + x0) * 2u;
    let o10 = (y0 * nw + x1) * 2u;
    let o01 = (y1 * nw + x0) * 2u;
    let o11 = (y1 * nw + x1) * 2u;
    let p00 = unpack_rgb16f(rec_src_acc[o00], rec_src_acc[o00 + 1u]);
    let p10 = unpack_rgb16f(rec_src_acc[o10], rec_src_acc[o10 + 1u]);
    let p01 = unpack_rgb16f(rec_src_acc[o01], rec_src_acc[o01 + 1u]);
    let p11 = unpack_rgb16f(rec_src_acc[o11], rec_src_acc[o11 + 1u]);
    return mix(mix(p00, p10, wx), mix(p01, p11, wx), wy);
}

@compute @workgroup_size(16, 16, 1)
fn pyramid_reconstruct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cw = params.width;
    let ch = params.height;
    if (gid.x >= cw || gid.y >= ch) {
        return;
    }
    let nw = params.dst_w;
    let nh = params.dst_h;
    let fx = clamp((f32(gid.x) + 0.5) * (f32(nw) / f32(cw)) - 0.5, 0.0, f32(nw - 1u));
    let fy = clamp((f32(gid.y) + 0.5) * (f32(nh) / f32(ch)) - 0.5, 0.0, f32(nh - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, nw - 1u);
    let y1 = min(y0 + 1u, nh - 1u);
    let wx = fx - f32(x0);
    let wy = fy - f32(y0);

    let up1 = bilerp_next1(nw, x0, x1, y0, y1, wx, wy);
    let up2 = bilerp_next2(nw, x0, x1, y0, y1, wx, wy);
    let upa = bilerp_src_acc(nw, x0, x1, y0, y1, wx, wy);

    let idx = gid.y * cw + gid.x;
    let off = idx * 2u;
    let c1 = unpack_rgb16f(rec_cur1[off], rec_cur1[off + 1u]);
    let c2 = unpack_rgb16f(rec_cur2[off], rec_cur2[off + 1u]);
    let a = rec_cur_w1[idx];
    let b = 1.0 - a;

    let pk = pack_rgb16f(upa + a * (c1 - up1) + b * (c2 - up2));
    rec_dst_acc[off] = pk.x;
    rec_dst_acc[off + 1u] = pk.y;
}

@compute @workgroup_size(16, 16, 1)
fn pyramid_reconstruct_and_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cw = params.width;
    let ch = params.height;
    if (gid.x >= cw || gid.y >= ch) {
        return;
    }
    let idx = gid.y * cw + gid.x;
    let off = idx * 2u;
    let orig = unpack_rgba16u(rec_in_pixels[off], rec_in_pixels[off + 1u]);
    if (params.side_by_side != 0u && gid.x >= cw / 2u) {
        let pk = pack_rgba16u(orig);
        rec_dst_acc[off] = pk.x;
        rec_dst_acc[off + 1u] = pk.y;
        return;
    }

    let nw = params.dst_w;
    let nh = params.dst_h;
    let fx = clamp((f32(gid.x) + 0.5) * (f32(nw) / f32(cw)) - 0.5, 0.0, f32(nw - 1u));
    let fy = clamp((f32(gid.y) + 0.5) * (f32(nh) / f32(ch)) - 0.5, 0.0, f32(nh - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, nw - 1u);
    let y1 = min(y0 + 1u, nh - 1u);
    let wx = fx - f32(x0);
    let wy = fy - f32(y0);

    let up1 = bilerp_next1(nw, x0, x1, y0, y1, wx, wy);
    let up2 = bilerp_next2(nw, x0, x1, y0, y1, wx, wy);
    let upa = bilerp_src_acc(nw, x0, x1, y0, y1, wx, wy);

    let c1 = unpack_rgb16f(rec_cur1[off], rec_cur1[off + 1u]);
    let c2 = unpack_rgb16f(rec_cur2[off], rec_cur2[off + 1u]);
    let a = rec_cur_w1[idx];
    let b = 1.0 - a;

    var rgb = clamp(upa + a * (c1 - up1) + b * (c2 - up2), vec3<f32>(0.0), vec3<f32>(1.0));
    if (params.gamma_enabled != 0u) {
        rgb = clamp(pow(rgb, vec3<f32>(params.gamma)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let pk = pack_rgba16u(vec4<f32>(rgb, orig.w));
    rec_dst_acc[off] = pk.x;
    rec_dst_acc[off + 1u] = pk.y;
}
