//! Linear-light Underwater Dark Channel Prior (UDCP) dehazing with an edge-preserving
//! guided filter. Operates at 1/4 resolution for transmission estimation (fast and
//! noise-resistant) and applies the spatially varying backscatter removal in linear RGB.

/// Estimate veiling light `B` and a guided-filtered transmission map `t(x)` directly from
/// `RGBA16` pixels (applying optional LUT + Rec.709 EOTF at 1/4 resolution for fast GPU upload).
pub fn estimate_udcp_from_rgba16(
    pixels: &[u16],
    width: usize,
    height: usize,
    lut: Option<&crate::lut::Lut3D>,
    strength: f32,
    t_min: f32,
) -> ([f32; 3], usize, usize, Vec<f32>) {
    let scale = 4usize;
    let dw = width.div_ceil(scale).max(1);
    let dh = height.div_ceil(scale).max(1);
    let n = dw * dh;
    let inv_65535 = 1.0 / 65535.0;

    let mut ds_rgb = vec![[0.0f32; 3]; n];
    let mut guide_luma = vec![0.0f32; n];
    for dy in 0..dh {
        let y0 = dy * scale;
        let y1 = (y0 + scale).min(height);
        for dx in 0..dw {
            let x0 = dx * scale;
            let x1 = (x0 + scale).min(width);
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                let row = y * width;
                for x in x0..x1 {
                    let off = (row + x) * 4;
                    let mut rgb = [
                        pixels[off] as f32 * inv_65535,
                        pixels[off + 1] as f32 * inv_65535,
                        pixels[off + 2] as f32 * inv_65535,
                    ];
                    if let Some(l) = lut {
                        rgb = l.sample(rgb);
                    }
                    sum[0] += crate::colour::rec709_to_linear(rgb[0]);
                    sum[1] += crate::colour::rec709_to_linear(rgb[1]);
                    sum[2] += crate::colour::rec709_to_linear(rgb[2]);
                    cnt += 1.0;
                }
            }
            let inv = 1.0 / cnt.max(1.0);
            let avg = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            let idx = dy * dw + dx;
            ds_rgb[idx] = avg;
            guide_luma[idx] = 0.2126 * avg[0] + 0.7152 * avg[1] + 0.0722 * avg[2];
        }
    }

    estimate_from_downsampled(&ds_rgb, &guide_luma, dw, dh, strength, t_min)
}

/// Estimate veiling light `B` and a guided-filtered transmission map `t(x)` for a linear RGB
/// frame (`width * height` pixels of `[f32; 3]`), returning `(veiling_light, dw, dh, t_map)`
/// at 1/4 resolution.
pub fn estimate_udcp_transmission(
    lin_rgb: &[[f32; 3]],
    width: usize,
    height: usize,
    strength: f32,
    t_min: f32,
) -> ([f32; 3], usize, usize, Vec<f32>) {
    let scale = 4usize;
    let dw = width.div_ceil(scale).max(1);
    let dh = height.div_ceil(scale).max(1);
    let n = dw * dh;

    // 1. Downsample linear RGB to 1/4 resolution by box averaging.
    let mut ds_rgb = vec![[0.0f32; 3]; n];
    let mut guide_luma = vec![0.0f32; n];
    for dy in 0..dh {
        let y0 = dy * scale;
        let y1 = (y0 + scale).min(height);
        for dx in 0..dw {
            let x0 = dx * scale;
            let x1 = (x0 + scale).min(width);
            let mut sum = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for y in y0..y1 {
                let row = y * width;
                for x in x0..x1 {
                    let p = lin_rgb[row + x];
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                    cnt += 1.0;
                }
            }
            let inv = 1.0 / cnt.max(1.0);
            let avg = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            let idx = dy * dw + dx;
            ds_rgb[idx] = avg;
            guide_luma[idx] = 0.2126 * avg[0] + 0.7152 * avg[1] + 0.0722 * avg[2];
        }
    }

    estimate_from_downsampled(&ds_rgb, &guide_luma, dw, dh, strength, t_min)
}

fn estimate_from_downsampled(
    ds_rgb: &[[f32; 3]],
    guide_luma: &[f32],
    dw: usize,
    dh: usize,
    strength: f32,
    t_min: f32,
) -> ([f32; 3], usize, usize, Vec<f32>) {
    let n = dw * dh;

    // 2. Underwater Dark Channel: min(G, B) over a local patch (ignores heavily attenuated Red).
    let patch_r = (dw.min(dh) / 40).clamp(3, 9);
    let mut gb_min = vec![0.0f32; n];
    for i in 0..n {
        gb_min[i] = ds_rgb[i][1].min(ds_rgb[i][2]);
    }
    let dark_gb = min_filter_2d(&gb_min, dw, dh, patch_r);

    // 3. Estimate veiling light B from the top 0.5% brightest pixels in the dark channel,
    // excluding blown-out specular sun/surface highlights (> 0.92 linear) when possible.
    let mut candidates: Vec<(f32, usize)> = dark_gb
        .iter()
        .enumerate()
        .filter(|&(i, _)| guide_luma[i] < 0.92)
        .map(|(i, &d)| (d, i))
        .collect();
    if candidates.len() < 16 {
        candidates = dark_gb.iter().enumerate().map(|(i, &d)| (d, i)).collect();
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top_k = (n / 200).max(4).min(candidates.len()).max(1);
    let mut veiling = [0.0f32; 3];
    for &(_, idx) in &candidates[..top_k] {
        veiling[0] += ds_rgb[idx][0];
        veiling[1] += ds_rgb[idx][1];
        veiling[2] += ds_rgb[idx][2];
    }
    for c in 0..3 {
        veiling[c] = (veiling[c] / top_k as f32).clamp(0.02, 0.95);
    }

    // 4. Raw transmission map from normalized Green & Blue channels.
    let mut norm_gb = vec![0.0f32; n];
    for i in 0..n {
        let g_norm = ds_rgb[i][1] / veiling[1];
        let b_norm = ds_rgb[i][2] / veiling[2];
        norm_gb[i] = g_norm.min(b_norm).clamp(0.0, 1.0);
    }
    let min_norm = min_filter_2d(&norm_gb, dw, dh, patch_r);
    let omega = (0.85 * strength).clamp(0.0, 0.95);
    let mut t_raw = vec![1.0f32; n];
    for i in 0..n {
        t_raw[i] = (1.0 - omega * min_norm[i]).clamp(t_min, 1.0);
    }

    // 5. Refine transmission with an edge-preserving Guided Filter (eliminates halos).
    let guide_r = (dw.min(dh) / 14).clamp(6, 20);
    let t_refined = guided_filter(&guide_luma, &t_raw, dw, dh, guide_r, 0.01);
    let t_clamped: Vec<f32> = t_refined.into_iter().map(|t| t.clamp(t_min, 1.0)).collect();

    (veiling, dw, dh, t_clamped)
}

/// Apply UDCP dehazing in place on linear RGB pixels.
pub fn apply_udcp_dehaze_linear(
    lin_rgb: &mut [[f32; 3]],
    width: usize,
    height: usize,
    strength: f32,
    t_min: f32,
) {
    if strength <= 1e-4 {
        return;
    }
    let (veiling, dw, dh, t_map) =
        estimate_udcp_transmission(lin_rgb, width, height, strength, t_min);

    let scale_x = dw as f32 / width as f32;
    let scale_y = dh as f32 / height as f32;

    for y in 0..height {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (dh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(dh - 1);
        let wy = fy - y0 as f32;
        let row = y * width;

        for x in 0..width {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (dw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(dw - 1);
            let wx = fx - x0 as f32;

            let t00 = t_map[y0 * dw + x0];
            let t10 = t_map[y0 * dw + x1];
            let t01 = t_map[y1 * dw + x0];
            let t11 = t_map[y1 * dw + x1];
            let t0 = t00 + (t10 - t00) * wx;
            let t1 = t01 + (t11 - t01) * wx;
            let t = (t0 + (t1 - t0) * wy).clamp(t_min, 1.0);

            let p = &mut lin_rgb[row + x];
            // Smooth Wiener-style shadow protection so unlit caves aren't crushed by dehaze.
            let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            let shadow_w = luma / (luma + 0.012);
            let t_eff = 1.0 - (1.0 - t) * shadow_w;
            for c in 0..3 {
                p[c] = ((p[c] - veiling[c] * (1.0 - t_eff)) / t_eff).max(0.0);
            }
        }
    }
}

/// Separable 2D box mean filter.
fn box_filter_2d(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];

    // Horizontal pass with running sum
    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for x in 0..=(r.min(w - 1)) {
            sum += src[row + x];
            cnt += 1;
        }
        for x in 0..w {
            tmp[row + x] = sum / cnt as f32;
            let add_x = x + r + 1;
            if add_x < w {
                sum += src[row + add_x];
                cnt += 1;
            }
            if x >= r {
                sum -= src[row + (x - r)];
                cnt -= 1;
            }
        }
    }

    // Vertical pass with running sum
    for x in 0..w {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for y in 0..=(r.min(h - 1)) {
            sum += tmp[y * w + x];
            cnt += 1;
        }
        for y in 0..h {
            dst[y * w + x] = sum / cnt as f32;
            let add_y = y + r + 1;
            if add_y < h {
                sum += tmp[add_y * w + x];
                cnt += 1;
            }
            if y >= r {
                sum -= tmp[(y - r) * w + x];
                cnt -= 1;
            }
        }
    }

    dst
}

/// Separable 2D min filter.
fn min_filter_2d(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = f32::INFINITY;
            for xi in x0..=x1 {
                m = m.min(src[row + xi]);
            }
            tmp[row + x] = m;
        }
    }

    for x in 0..w {
        for y in 0..h {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r).min(h - 1);
            let mut m = f32::INFINITY;
            for yi in y0..=y1 {
                m = m.min(tmp[yi * w + x]);
            }
            dst[y * w + x] = m;
        }
    }

    dst
}

/// Edge-preserving Guided Filter (He et al., 2013).
fn guided_filter(guide: &[f32], src: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let n = w * h;
    let mean_i = box_filter_2d(guide, w, h, r);
    let mean_p = box_filter_2d(src, w, h, r);

    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    for k in 0..n {
        ii[k] = guide[k] * guide[k];
        ip[k] = guide[k] * src[k];
    }
    let mean_ii = box_filter_2d(&ii, w, h, r);
    let mean_ip = box_filter_2d(&ip, w, h, r);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for k in 0..n {
        let var_i = (mean_ii[k] - mean_i[k] * mean_i[k]).max(0.0);
        let cov_ip = mean_ip[k] - mean_i[k] * mean_p[k];
        a[k] = cov_ip / (var_i + eps);
        b[k] = mean_p[k] - a[k] * mean_i[k];
    }

    let mean_a = box_filter_2d(&a, w, h, r);
    let mean_b = box_filter_2d(&b, w, h, r);

    let mut out = vec![0.0f32; n];
    for k in 0..n {
        out[k] = mean_a[k] * guide[k] + mean_b[k];
    }
    out
}
