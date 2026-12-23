// Linear-light Underwater Dark Channel Prior (UDCP) estimation with edge-preserving
// Guided Filter (He et al., 2013), running 100% on GPU at 1/4 resolution.

struct DehazeParams {
    src_w: u32,
    src_h: u32,
    dw: u32,
    dh: u32,
    lut_enabled: u32,
    lut_size: u32,
    patch_r: u32,
    guide_r: u32,
    omega: f32,
    t_min: f32,
    eps: f32,
    num_partials: u32,
    lut_domain_min: vec4<f32>,
    lut_domain_max: vec4<f32>,
}

const REC709_ALPHA: f32 = 1.0992968;
const REC709_BETA_OETF: f32 = 0.08124286;

@group(0) @binding(0) var<uniform> params: DehazeParams;

fn rec709_to_linear_ch(v: f32) -> f32 {
    let x = clamp(v, 0.0, 1.0);
    if (x < REC709_BETA_OETF) {
        return x / 4.5;
    }
    return pow((x + (REC709_ALPHA - 1.0)) / REC709_ALPHA, 1.0 / 0.45);
}

fn rec709_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        rec709_to_linear_ch(rgb.x),
        rec709_to_linear_ch(rgb.y),
        rec709_to_linear_ch(rgb.z),
    );
}

// ============================================================================
// Pass 1: 4x4 box downsample RGBA16 + optional 3D LUT + Rec.709 EOTF -> ds_rgb, gb_min
// ============================================================================
@group(1) @binding(0) var<storage, read> p1_in_pixels: array<u32>;
@group(1) @binding(1) var<storage, read> p1_lut_table: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> p1_ds_rgb: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> p1_gb_min: array<f32>;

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
fn downsample_and_gb_min(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let x0 = gid.x * 4u;
    let y0 = gid.y * 4u;
    let x1 = min(x0 + 4u, params.src_w);
    let y1 = min(y0 + 4u, params.src_h);

    var sum = vec3<f32>(0.0);
    var cnt = 0.0;
    for (var y = y0; y < y1; y = y + 1u) {
        let row = y * params.src_w;
        for (var x = x0; x < x1; x = x + 1u) {
            let off = (row + x) * 2u;
            let rg = unpack2x16unorm(p1_in_pixels[off]);
            let ba = unpack2x16unorm(p1_in_pixels[off + 1u]);
            var rgb = vec3<f32>(rg.x, rg.y, ba.x);
            if (params.lut_enabled != 0u) {
                rgb = sample_lut(rgb);
            }
            sum = sum + rec709_to_linear(rgb);
            cnt = cnt + 1.0;
        }
    }
    let avg = sum / max(cnt, 1.0);
    let luma = 0.2126 * avg.x + 0.7152 * avg.y + 0.0722 * avg.z;
    let idx = gid.y * params.dw + gid.x;
    p1_ds_rgb[idx] = vec4<f32>(avg, luma);
    p1_gb_min[idx] = min(avg.y, avg.z);
}

// ============================================================================
// Separable 2D min filter (radius = params.patch_r)
// ============================================================================
@group(1) @binding(0) var<storage, read> mf_src: array<f32>;
@group(1) @binding(1) var<storage, read_write> mf_dst: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn min_filter_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let x0 = select(gid.x - params.patch_r, 0u, gid.x < params.patch_r);
    let x1 = min(gid.x + params.patch_r, params.dw - 1u);
    let row = gid.y * params.dw;
    var m = 1e30;
    for (var xi = x0; xi <= x1; xi = xi + 1u) {
        m = min(m, mf_src[row + xi]);
    }
    mf_dst[row + gid.x] = m;
}

@compute @workgroup_size(16, 16, 1)
fn min_filter_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let y0 = select(gid.y - params.patch_r, 0u, gid.y < params.patch_r);
    let y1 = min(gid.y + params.patch_r, params.dh - 1u);
    let dw = params.dw;
    var m = 1e30;
    for (var yi = y0; yi <= y1; yi = yi + 1u) {
        m = min(m, mf_src[yi * dw + gid.x]);
    }
    mf_dst[gid.y * dw + gid.x] = m;
}

// ============================================================================
// Pass 3: Veiling light estimation (top 0.5% brightest dark_gb pixels)
// ============================================================================
@group(1) @binding(0) var<storage, read> dh_dark_gb: array<f32>;
@group(1) @binding(1) var<storage, read> dh_ds_rgb: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> dh_hist: array<atomic<u32>>;

var<workgroup> wg_hist_filt: array<atomic<u32>, 1024>;
var<workgroup> wg_hist_all: array<atomic<u32>, 1024>;

@compute @workgroup_size(16, 16, 1)
fn dark_channel_hist(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    for (var k = 0u; k < 4u; k = k + 1u) {
        let b = lidx + k * 256u;
        atomicStore(&wg_hist_filt[b], 0u);
        atomicStore(&wg_hist_all[b], 0u);
    }
    workgroupBarrier();

    if (gid.x < params.dw && gid.y < params.dh) {
        let idx = gid.y * params.dw + gid.x;
        let d = clamp(dh_dark_gb[idx], 0.0, 1.0);
        let bin = min(u32(round(d * 1023.0)), 1023u);
        atomicAdd(&wg_hist_all[bin], 1u);
        let luma = dh_ds_rgb[idx].w;
        if (luma < 0.92) {
            atomicAdd(&wg_hist_filt[bin], 1u);
        }
    }
    workgroupBarrier();

    for (var k = 0u; k < 4u; k = k + 1u) {
        let b = lidx + k * 256u;
        let cf = atomicLoad(&wg_hist_filt[b]);
        if (cf > 0u) {
            atomicAdd(&dh_hist[b], cf);
        }
        let ca = atomicLoad(&wg_hist_all[b]);
        if (ca > 0u) {
            atomicAdd(&dh_hist[1024u + b], ca);
        }
    }
}

@group(1) @binding(0) var<storage, read> ft_hist: array<u32>;
@group(1) @binding(1) var<storage, read_write> ft_meta: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn find_veiling_thresh() {
    let n = params.dw * params.dh;
    var filt_total = 0u;
    for (var b = 0u; b < 1024u; b = b + 1u) {
        filt_total = filt_total + ft_hist[b];
    }

    let use_filt = filt_total >= 16u;
    let base_off = select(1024u, 0u, use_filt);
    let pool_len = select(n, filt_total, use_filt);
    let top_k = max(min(max(n / 200u, 4u), pool_len), 1u);

    var cum = 0u;
    var thresh_bin = 0u;
    for (var i = 0u; i < 1024u; i = i + 1u) {
        let bin = 1023u - i;
        cum = cum + ft_hist[base_off + bin];
        if (cum >= top_k) {
            thresh_bin = bin;
            break;
        }
    }

    ft_meta[0] = vec4<f32>(f32(thresh_bin), select(0.0, 1.0, use_filt), 0.0, 0.0);
}

@group(1) @binding(0) var<storage, read> av_dark_gb: array<f32>;
@group(1) @binding(1) var<storage, read> av_ds_rgb: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> av_meta: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> av_partials: array<vec4<f32>>;

var<workgroup> wg_sum: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn accum_veiling(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    var val = vec4<f32>(0.0);
    if (gid.x < params.dw && gid.y < params.dh) {
        let idx = gid.y * params.dw + gid.x;
        let m = av_meta[0];
        let thresh_bin = u32(m.x);
        let use_filt = m.y > 0.5;
        let p = av_ds_rgb[idx];
        let d = clamp(av_dark_gb[idx], 0.0, 1.0);
        let bin = min(u32(round(d * 1023.0)), 1023u);
        if (bin >= thresh_bin && (!use_filt || p.w < 0.92)) {
            val = vec4<f32>(p.xyz, 1.0);
        }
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
        av_partials[wid.y * nwg.x + wid.x] = wg_sum[0];
    }
}

@group(1) @binding(0) var<storage, read> rv_partials: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> rv_veiling: array<vec4<f32>>;

@compute @workgroup_size(256, 1, 1)
fn reduce_veiling(@builtin(local_invocation_index) lidx: u32) {
    var acc = vec4<f32>(0.0);
    var i = lidx;
    while (i < params.num_partials) {
        acc = acc + rv_partials[i];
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
        let inv_c = 1.0 / max(total.w, 1.0);
        let v = clamp(total.xyz * inv_c, vec3<f32>(0.02), vec3<f32>(0.95));
        rv_veiling[0] = vec4<f32>(v, 0.0);
    }
}

// ============================================================================
// Pass 4: Normalized G/B dark channel -> raw transmission + guided filter input
// ============================================================================
@group(1) @binding(0) var<storage, read> ng_ds_rgb: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> ng_veiling: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> ng_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn compute_norm_gb(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let idx = gid.y * params.dw + gid.x;
    let rgb = ng_ds_rgb[idx].xyz;
    let veil = ng_veiling[0].xyz;
    ng_out[idx] = clamp(min(rgb.y / veil.y, rgb.z / veil.z), 0.0, 1.0);
}

// Pack (I, p, I*I, I*p) directly into a vec4<f32> buffer so the Guided Filter
// computes mean_i, mean_p, mean_ii, mean_ip in a single separable vec4 box filter!
@group(1) @binding(0) var<storage, read> tr_ds_rgb: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> tr_min_norm: array<f32>;
@group(1) @binding(2) var<storage, read_write> tr_guided_in: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn pack_guided_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let idx = gid.y * params.dw + gid.x;
    let guide_i = tr_ds_rgb[idx].w;
    let t_raw = clamp(1.0 - params.omega * tr_min_norm[idx], params.t_min, 1.0);
    tr_guided_in[idx] = vec4<f32>(guide_i, t_raw, guide_i * guide_i, guide_i * t_raw);
}

// ============================================================================
// Pass 5: Separable 2D vec4 box filter (radius = params.guide_r) + Guided Filter
// ============================================================================
@group(1) @binding(0) var<storage, read> bf_src: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> bf_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn box_filter_vec4_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let x0 = select(gid.x - params.guide_r, 0u, gid.x < params.guide_r);
    let x1 = min(gid.x + params.guide_r, params.dw - 1u);
    let row = gid.y * params.dw;
    var sum = vec4<f32>(0.0);
    for (var xi = x0; xi <= x1; xi = xi + 1u) {
        sum = sum + bf_src[row + xi];
    }
    bf_dst[row + gid.x] = sum / f32(x1 - x0 + 1u);
}

@compute @workgroup_size(16, 16, 1)
fn box_filter_vec4_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let y0 = select(gid.y - params.guide_r, 0u, gid.y < params.guide_r);
    let y1 = min(gid.y + params.guide_r, params.dh - 1u);
    let dw = params.dw;
    var sum = vec4<f32>(0.0);
    for (var yi = y0; yi <= y1; yi = yi + 1u) {
        sum = sum + bf_src[yi * dw + gid.x];
    }
    bf_dst[gid.y * dw + gid.x] = sum / f32(y1 - y0 + 1u);
}

@group(1) @binding(0) var<storage, read> ab_means: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> ab_out: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn guided_compute_ab(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let idx = gid.y * params.dw + gid.x;
    let m = ab_means[idx]; // (mean_i, mean_p, mean_ii, mean_ip)
    let var_i = max(m.z - m.x * m.x, 0.0);
    let cov_ip = m.w - m.x * m.y;
    let a = cov_ip / (var_i + params.eps);
    let b = m.y - a * m.x;
    ab_out[idx] = vec4<f32>(a, b, 0.0, 0.0);
}

@group(1) @binding(0) var<storage, read> ga_ds_rgb: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> ga_mean_ab: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> ga_t_map: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn guided_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dw || gid.y >= params.dh) {
        return;
    }
    let idx = gid.y * params.dw + gid.x;
    let guide_i = ga_ds_rgb[idx].w;
    let ab = ga_mean_ab[idx];
    ga_t_map[idx] = clamp(ab.x * guide_i + ab.y, params.t_min, 1.0);
}
