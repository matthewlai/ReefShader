struct Params {
    width: u32,
    height: u32,
    downsample_win: u32,
    ds_width: u32,
    ds_height: u32,
    colour_norm_enabled: u32,
    gamma_enabled: u32,
    side_by_side: u32,
    gamma: f32,
    _pad0: u32,
    lut_enabled: u32,
    lut_size: u32,
    dehaze_enabled: u32,
    dehaze_w: u32,
    dehaze_h: u32,
    highlight_rolloff: f32,
    _pad1: u32,
    luma_min_lin: f32,
    exposure_gain: f32,
    shadow_noise_floor: f32,
    gains_lin: vec4<f32>,
    lut_domain_min: vec4<f32>,
    lut_domain_max: vec4<f32>,
    veiling_light: vec4<f32>,
}

const HIST_BINS: u32 = 4096u;

// ITU-R BT.709-6 continuous transfer function constants.
const REC709_ALPHA: f32 = 1.0992968;
const REC709_BETA: f32 = 0.01805397;
const REC709_BETA_OETF: f32 = 0.08124286; // 4.5 * REC709_BETA

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> in_pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_pixels: array<u32>;
@group(0) @binding(3) var<storage, read_write> histogram: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> lut_table: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> t_map: array<f32>;

fn load_pixel(x: u32, y: u32) -> vec4<f32> {
    let cx = min(x, params.width - 1u);
    let cy = min(y, params.height - 1u);
    let idx = (cy * params.width + cx) * 2u;
    let rg = unpack2x16unorm(in_pixels[idx]);
    let ba = unpack2x16unorm(in_pixels[idx + 1u]);
    return vec4<f32>(rg.x, rg.y, ba.x, ba.y);
}

fn store_pixel(x: u32, y: u32, rgba: vec4<f32>) {
    let idx = (y * params.width + x) * 2u;
    out_pixels[idx] = pack2x16unorm(rgba.xy);
    out_pixels[idx + 1u] = pack2x16unorm(rgba.zw);
}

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

fn linear_to_rec709_ch(v: f32) -> f32 {
    let x = clamp(v, 0.0, 1.0);
    if (x < REC709_BETA) {
        return 4.5 * x;
    }
    return REC709_ALPHA * pow(x, 0.45) - (REC709_ALPHA - 1.0);
}

fn linear_to_rec709(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_rec709_ch(rgb.x),
        linear_to_rec709_ch(rgb.y),
        linear_to_rec709_ch(rgb.z),
    );
}

fn soft_shoulder_ch(v: f32, k: f32) -> f32 {
    let x = max(v, 0.0);
    if (k >= 0.9999 || x <= k) {
        return min(x, 1.0);
    }
    let over = x - k;
    let headroom = 1.0 - k;
    return k + headroom * (over / (over + headroom));
}

fn soft_shoulder_rgb(rgb: vec3<f32>, knee: f32) -> vec3<f32> {
    let k = clamp(knee, 0.05, 1.0);
    let c = max(rgb, vec3<f32>(0.0));
    if (k >= 0.9999) {
        return min(c, vec3<f32>(1.0));
    }
    let max_c = max(c.x, max(c.y, c.z));
    let headroom = 1.0 - k;
    var desat = 0.0;
    if (max_c > k) {
        let over = max_c - k;
        desat = 0.45 * (over / (over + headroom));
    }
    let luma = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    let mixed = mix(c, vec3<f32>(luma), desat);
    return vec3<f32>(
        soft_shoulder_ch(mixed.x, k),
        soft_shoulder_ch(mixed.y, k),
        soft_shoulder_ch(mixed.z, k),
    );
}

fn sample_t_map(x: u32, y: u32) -> f32 {
    let dw = params.dehaze_w;
    let dh = params.dehaze_h;
    let fx = clamp((f32(x) + 0.5) * (f32(dw) / f32(params.width)) - 0.5, 0.0, f32(dw - 1u));
    let fy = clamp((f32(y) + 0.5) * (f32(dh) / f32(params.height)) - 0.5, 0.0, f32(dh - 1u));
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, dw - 1u);
    let y1 = min(y0 + 1u, dh - 1u);
    let wx = fx - f32(x0);
    let wy = fy - f32(y0);
    let t00 = t_map[y0 * dw + x0];
    let t10 = t_map[y0 * dw + x1];
    let t01 = t_map[y1 * dw + x0];
    let t11 = t_map[y1 * dw + x1];
    return mix(mix(t00, t10, wx), mix(t01, t11, wx), wy);
}

fn apply_dehaze_pixel(rgb: vec3<f32>, x: u32, y: u32) -> vec3<f32> {
    let t = clamp(sample_t_map(x, y), 0.30, 1.0);
    let luma = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
    let shadow_w = luma / (luma + 0.012);
    let t_eff = 1.0 - (1.0 - t) * shadow_w;
    return max((rgb - params.veiling_light.xyz * (1.0 - t_eff)) / t_eff, vec3<f32>(0.0));
}

fn lut_at(r: u32, g: u32, b: u32, n: u32) -> vec3<f32> {
    return lut_table[(b * n + g) * n + r].xyz;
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

    let c000 = lut_at(r0, g0, b0, n);
    let c100 = lut_at(r1, g0, b0, n);
    let c010 = lut_at(r0, g1, b0, n);
    let c110 = lut_at(r1, g1, b0, n);
    let c001 = lut_at(r0, g0, b1, n);
    let c101 = lut_at(r1, g0, b1, n);
    let c011 = lut_at(r0, g1, b1, n);
    let c111 = lut_at(r1, g1, b1, n);

    let c00 = mix(c000, c100, fr);
    let c10 = mix(c010, c110, fr);
    let c01 = mix(c001, c101, fr);
    let c11 = mix(c011, c111, fr);
    let c0 = mix(c00, c10, fg);
    let c1 = mix(c01, c11, fg);
    return clamp(mix(c0, c1, fb), vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(16, 16, 1)
fn histogram_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.ds_width || gid.y >= params.ds_height) {
        return;
    }

    let win = params.downsample_win;
    let base_x = gid.x * win;
    let base_y = gid.y * win;

    var sum_lin = vec3<f32>(0.0);
    for (var dy = 0u; dy < win; dy = dy + 1u) {
        let cy = min(base_y + dy, params.height - 1u);
        for (var dx = 0u; dx < win; dx = dx + 1u) {
            let cx = min(base_x + dx, params.width - 1u);
            var rgb = load_pixel(cx, cy).xyz;
            if (params.lut_enabled != 0u) {
                rgb = sample_lut(rgb);
            }
            rgb = rec709_to_linear(rgb);
            if (params.dehaze_enabled != 0u) {
                rgb = apply_dehaze_pixel(rgb, cx, cy);
            }
            sum_lin = sum_lin + rgb;
        }
    }

    let count = f32(win * win);
    let avg_lin = clamp(sum_lin / count, vec3<f32>(0.0), vec3<f32>(1.0));
    let avg_709 = linear_to_rec709(avg_lin);
    let luma_lin = 0.2126 * avg_lin.x + 0.7152 * avg_lin.y + 0.0722 * avg_lin.z;
    let luma_709 = linear_to_rec709_ch(luma_lin);
    let scale = f32(HIST_BINS - 1u);

    let bin_r = u32(round(avg_709.x * scale));
    let bin_g = u32(round(avg_709.y * scale));
    let bin_b = u32(round(avg_709.z * scale));
    let bin_l = u32(round(luma_709 * scale));

    atomicAdd(&histogram[bin_r], 1u);
    atomicAdd(&histogram[HIST_BINS + bin_g], 1u);
    atomicAdd(&histogram[2u * HIST_BINS + bin_b], 1u);
    atomicAdd(&histogram[3u * HIST_BINS + bin_l], 1u);
}

@compute @workgroup_size(16, 16, 1)
fn apply_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let orig = load_pixel(gid.x, gid.y);
    if (params.side_by_side != 0u && gid.x >= params.width / 2u) {
        store_pixel(gid.x, gid.y, orig);
        return;
    }

    // Pre-stage: Optional Input LUT (e.g. D-Log M -> Rec.709) + Rec.709 EOTF (Linear light)
    var rgb = orig.xyz;
    if (params.lut_enabled != 0u) {
        rgb = sample_lut(rgb);
    }
    rgb = rec709_to_linear(rgb);

    // Stage 1: Backscatter Removal (Linear-light UDCP Dehaze)
    if (params.dehaze_enabled != 0u) {
        rgb = apply_dehaze_pixel(rgb, gid.x, gid.y);
    }

    if (params.colour_norm_enabled != 0u) {
        // Stage 2: Pure Multiplicative White Balance with Wiener SNR noise-floor weight.
        // Lit subjects get full multiplicative red recovery; dark cave noise relaxes smoothly toward 1.0.
        let luma = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
        let w = luma / (luma + max(params.shadow_noise_floor, 1e-6));
        let eff_wb = mix(vec3<f32>(1.0), params.gains_lin.xyz, w);
        rgb = rgb * eff_wb;

        // Stage 3: Luminance-only Exposure & Black-Floor (preserves neutral shadows & hues)
        let luma_wb = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
        if (luma_wb > 1e-6) {
            let luma_out = max((luma_wb - params.luma_min_lin) * params.exposure_gain, 0.0);
            rgb = rgb * (luma_out / luma_wb);
        }
    }

    // Filmic highlight roll-off (AgX-style highlight desaturation) + Rec.709 OETF
    rgb = soft_shoulder_rgb(rgb, params.highlight_rolloff);
    rgb = linear_to_rec709(rgb);

    // Optional display gamma adjustment
    if (params.gamma_enabled != 0u) {
        rgb = pow(max(rgb, vec3<f32>(0.0)), vec3<f32>(params.gamma));
    }

    store_pixel(gid.x, gid.y, vec4<f32>(rgb, orig.w));
}
