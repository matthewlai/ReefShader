//! Ancuti et al. (2018) *Color Balance and Fusion for Underwater Image Enhancement*
//! (IEEE Transactions on Image Processing, Vol. 27, No. 1, pp. 379–393).
//!
//! Pipeline:
//! 1. Red (and optional Blue in green/turbid water) channel compensation from Green.
//! 2. Gray-World white balance (with optional temporal EMA smoothing for video stability).
//! 3. Two derived inputs from the white-balanced image:
//!    - Input 1: Gamma-corrected (global contrast).
//!    - Input 2: Unsharp-masked sharpened (local contrast & detail).
//! 4. Three weight maps per input (Laplacian contrast, Achanta saliency in Lab, saturation),
//!    combined with regularization `delta = 0.1` and normalized.
//! 5. Multi-scale Burt–Adelson Laplacian/Gaussian pyramid fusion.

use crate::config::{AncutiConfig, ColourNormConfig};
use crate::error::{ReefShaderError, Result};

/// Temporal EMA state for video-stable Ancuti white balance & compensation.
#[derive(Debug, Clone, Default)]
pub struct AncutiTemporalState {
    prev_raw_means: Option<[f32; 3]>,
    prev_wb_gains: Option<[f32; 3]>,
}

impl AncutiTemporalState {
    pub fn reset(&mut self) {
        self.prev_raw_means = None;
        self.prev_wb_gains = None;
    }
}

/// Validates Ancuti parameters before processing.
fn validate_ancuti_config(cfg: &AncutiConfig, norm: &ColourNormConfig) -> Result<()> {
    if !cfg.compensation.is_finite() || !(0.0..=2.0).contains(&cfg.compensation) {
        return Err(ReefShaderError::Message(format!(
            "ancuti.compensation must be in [0.0, 2.0], got {}",
            cfg.compensation
        )));
    }
    if !cfg.gamma_contrast.is_finite() || !(0.5..=3.5).contains(&cfg.gamma_contrast) {
        return Err(ReefShaderError::Message(format!(
            "ancuti.gamma_contrast must be in [0.5, 3.5], got {}",
            cfg.gamma_contrast
        )));
    }
    if !cfg.sharpen_strength.is_finite() || !(0.0..=3.0).contains(&cfg.sharpen_strength) {
        return Err(ReefShaderError::Message(format!(
            "ancuti.sharpen_strength must be in [0.0, 3.0], got {}",
            cfg.sharpen_strength
        )));
    }
    if !(1..=8).contains(&cfg.pyramid_levels) {
        return Err(ReefShaderError::Message(format!(
            "ancuti.pyramid_levels must be in [1, 8], got {}",
            cfg.pyramid_levels
        )));
    }
    if !norm.temporal_smoothing.is_finite() || !(0.0..1.0).contains(&norm.temporal_smoothing) {
        return Err(ReefShaderError::Message(format!(
            "temporal_smoothing must be in [0.0, 1.0), got {}",
            norm.temporal_smoothing
        )));
    }
    if !norm.max_gain.is_finite() || norm.max_gain <= 0.0 {
        return Err(ReefShaderError::Message(format!(
            "max_gain must be positive and finite, got {}",
            norm.max_gain
        )));
    }
    Ok(())
}

/// Applies Ancuti et al. (2018) in-place on a display-referred (Rec.709 / sRGB) `[0, 1]` RGB buffer.
/// Returns the applied Gray-World WB gains `[g_r, g_g, g_b]` for diagnostics.
pub fn apply_ancuti_rgb(
    rgb: &mut [[f32; 3]],
    w: usize,
    h: usize,
    norm: &ColourNormConfig,
    temporal: &mut AncutiTemporalState,
) -> Result<[f32; 3]> {
    let cfg = &norm.ancuti;
    validate_ancuti_config(cfg, norm)?;
    if w == 0 || h == 0 || rgb.len() != w * h {
        return Err(ReefShaderError::Message(format!(
            "Ancuti buffer size mismatch: len={}, dims={}x{}",
            rgb.len(),
            w,
            h
        )));
    }

    let n = (w * h) as f64;
    let alpha_ema = 1.0 - norm.temporal_smoothing;
    let smoothing = norm.temporal_smoothing;

    // 1. Compute raw channel means (with temporal EMA smoothing).
    let mut sum = [0.0f64; 3];
    for p in rgb.iter() {
        sum[0] += f64::from(p[0]);
        sum[1] += f64::from(p[1]);
        sum[2] += f64::from(p[2]);
    }
    let mut raw_means = [
        (sum[0] / n) as f32,
        (sum[1] / n) as f32,
        (sum[2] / n) as f32,
    ];
    if let Some(prev) = temporal.prev_raw_means {
        for c in 0..3 {
            raw_means[c] = raw_means[c] * alpha_ema + prev[c] * smoothing;
        }
    }
    temporal.prev_raw_means = Some(raw_means);

    // Stage 1: Red (and Blue in turbid green water) channel compensation from Green.
    let comp = cfg.compensation;
    let dr = (raw_means[1] - raw_means[0]).max(0.0) * comp;
    let db = (raw_means[1] - raw_means[2]).max(0.0) * comp;

    let mut comp_sum = [0.0f64; 3];
    for p in rgb.iter_mut() {
        let r = p[0].clamp(0.0, 1.0);
        let g = p[1].clamp(0.0, 1.0);
        let b = p[2].clamp(0.0, 1.0);
        let rc = (r + dr * (1.0 - r) * g).clamp(0.0, 1.0);
        let bc = (b + db * (1.0 - b) * g).clamp(0.0, 1.0);
        p[0] = rc;
        p[1] = g;
        p[2] = bc;
        comp_sum[0] += f64::from(rc);
        comp_sum[1] += f64::from(g);
        comp_sum[2] += f64::from(bc);
    }

    // Stage 2: Gray-World White Balance (clamped by max_gain + temporal EMA smoothing).
    let comp_means = [
        ((comp_sum[0] / n) as f32).max(1e-4),
        ((comp_sum[1] / n) as f32).max(1e-4),
        ((comp_sum[2] / n) as f32).max(1e-4),
    ];
    let avg_mean = (comp_means[0] + comp_means[1] + comp_means[2]) / 3.0;
    let mut wb_gains = [
        (avg_mean / comp_means[0]).clamp(0.5, norm.max_gain),
        (avg_mean / comp_means[1]).clamp(0.5, norm.max_gain),
        (avg_mean / comp_means[2]).clamp(0.5, norm.max_gain),
    ];
    if let Some(prev) = temporal.prev_wb_gains {
        for c in 0..3 {
            wb_gains[c] = wb_gains[c] * alpha_ema + prev[c] * smoothing;
        }
    }
    temporal.prev_wb_gains = Some(wb_gains);

    for p in rgb.iter_mut() {
        p[0] = (p[0] * wb_gains[0]).clamp(0.0, 1.0);
        p[1] = (p[1] * wb_gains[1]).clamp(0.0, 1.0);
        p[2] = (p[2] * wb_gains[2]).clamp(0.0, 1.0);
    }

    // Normalize white-balanced luminance to [0.5%, 99.5%] (capped by max_gain) so the derived
    // gamma-corrected and sharpened fusion inputs span full dynamic range without blowing up caves.
    let mut hist = [0u32; 1024];
    for p in rgb.iter() {
        let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).clamp(0.0, 1.0);
        let bin = (l * 1023.0).round() as usize;
        hist[bin.min(1023)] += 1;
    }
    let total = (w * h) as u32;
    let lo_target = ((total as f64) * 0.005).round() as u32;
    let hi_target = ((total as f64) * 0.995).round() as u32;
    let (mut l_min, mut l_max) = (0.0f32, 1.0f32);
    let mut cum = 0u32;
    let mut got_lo = false;
    for (bin, &c) in hist.iter().enumerate() {
        cum += c;
        if !got_lo && cum >= lo_target {
            l_min = bin as f32 / 1023.0;
            got_lo = true;
        }
        if cum >= hi_target {
            l_max = bin as f32 / 1023.0;
            break;
        }
    }
    let stretch_gain = (1.0 / (l_max - l_min).max(1e-4)).clamp(1.0, norm.max_gain);
    for p in rgb.iter_mut() {
        let l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        if l > 1e-6 {
            let l_out = ((l - l_min) * stretch_gain).clamp(0.0, 1.0);
            let scale = l_out / l;
            p[0] = (p[0] * scale).clamp(0.0, 1.0);
            p[1] = (p[1] * scale).clamp(0.0, 1.0);
            p[2] = (p[2] * scale).clamp(0.0, 1.0);
        }
    }

    // Stage 3: Two derived inputs from the white-balanced image.
    // Input 1: Gamma-corrected for global contrast.
    let gamma_c = cfg.gamma_contrast;
    let mut input1 = vec![[0.0f32; 3]; w * h];
    for (dst, src) in input1.iter_mut().zip(rgb.iter()) {
        dst[0] = src[0].powf(gamma_c);
        dst[1] = src[1].powf(gamma_c);
        dst[2] = src[2].powf(gamma_c);
    }

    // Input 2: Sharpened via unsharp masking (two 5-tap Gaussian passes for smooth local detail).
    let blurred = gaussian_blur_rgb(&gaussian_blur_rgb(rgb, w, h), w, h);
    let sharp_k = cfg.sharpen_strength;
    let mut input2 = vec![[0.0f32; 3]; w * h];
    for ((dst, src), bl) in input2.iter_mut().zip(rgb.iter()).zip(blurred.iter()) {
        dst[0] = (src[0] + sharp_k * (src[0] - bl[0])).clamp(0.0, 1.0);
        dst[1] = (src[1] + sharp_k * (src[1] - bl[1])).clamp(0.0, 1.0);
        dst[2] = (src[2] + sharp_k * (src[2] - bl[2])).clamp(0.0, 1.0);
    }

    // Stage 4: Combined weight maps (Laplacian contrast + Achanta Lab saliency + Saturation).
    let raw_w1 = compute_combined_weight(&input1, w, h);
    let raw_w2 = compute_combined_weight(&input2, w, h);

    const DELTA: f32 = 0.1;
    let mut w1 = vec![0.0f32; w * h];
    let mut w2 = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        let a = raw_w1[i] + DELTA;
        let b = raw_w2[i] + DELTA;
        let denom = (a + b).max(1e-6);
        w1[i] = a / denom;
        w2[i] = b / denom;
    }

    // Stage 5: Multi-scale Burt-Adelson Laplacian/Gaussian pyramid fusion.
    let max_levels = max_pyramid_levels(w, h);
    let levels = (cfg.pyramid_levels as usize).clamp(1, max_levels);

    let fused = fuse_pyramids(&input1, &input2, &w1, &w2, w, h, levels);
    for (dst, src) in rgb.iter_mut().zip(fused.iter()) {
        dst[0] = src[0].clamp(0.0, 1.0);
        dst[1] = src[1].clamp(0.0, 1.0);
        dst[2] = src[2].clamp(0.0, 1.0);
    }

    Ok(wb_gains)
}

fn max_pyramid_levels(w: usize, h: usize) -> usize {
    let mut min_dim = w.min(h);
    let mut levels = 1usize;
    while min_dim >= 8 && levels < 8 {
        min_dim = min_dim.div_ceil(2);
        levels += 1;
    }
    levels
}

/// Computes `W_L (Laplacian contrast) + W_S (Achanta Lab saliency) + W_Sat (Saturation)`.
fn compute_combined_weight(img: &[[f32; 3]], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut luma = vec![0.0f32; n];
    let mut w_sat = vec![0.0f32; n];

    for i in 0..n {
        let [r, g, b] = img[i];
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma[i] = l;
        let dr = r - l;
        let dg = g - l;
        let db = b - l;
        w_sat[i] = ((dr * dr + dg * dg + db * db) / 3.0).sqrt();
    }

    // Laplacian contrast weight: |4*L - (L_left + L_right + L_up + L_down)|
    let mut w_lap = vec![0.0f32; n];
    for y in 0..h {
        let y_up = y.saturating_sub(1);
        let y_dn = (y + 1).min(h - 1);
        for x in 0..w {
            let x_l = x.saturating_sub(1);
            let x_r = (x + 1).min(w - 1);
            let c = luma[y * w + x];
            let lap = 4.0 * c
                - luma[y * w + x_l]
                - luma[y * w + x_r]
                - luma[y_up * w + x]
                - luma[y_dn * w + x];
            w_lap[y * w + x] = lap.abs();
        }
    }

    // Achanta frequency-tuned saliency in CIE Lab space.
    let blurred = gaussian_blur_rgb(img, w, h);
    let mut lab = vec![[0.0f32; 3]; n];
    let mut mean_lab = [0.0f64; 3];
    for i in 0..n {
        let l_ab = srgb_to_lab(blurred[i]);
        lab[i] = l_ab;
        mean_lab[0] += f64::from(l_ab[0]);
        mean_lab[1] += f64::from(l_ab[1]);
        mean_lab[2] += f64::from(l_ab[2]);
    }
    let ml = (mean_lab[0] / n as f64) as f32;
    let ma = (mean_lab[1] / n as f64) as f32;
    let mb = (mean_lab[2] / n as f64) as f32;

    let mut w_sal = vec![0.0f32; n];
    let mut max_sal = 0.0f32;
    for i in 0..n {
        let dl = lab[i][0] - ml;
        let da = lab[i][1] - ma;
        let db = lab[i][2] - mb;
        let d = (dl * dl + da * da + db * db).sqrt();
        w_sal[i] = d;
        if d > max_sal {
            max_sal = d;
        }
    }
    let inv_sal = if max_sal > 1e-6 { 1.0 / max_sal } else { 0.0 };

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = w_lap[i] + w_sal[i] * inv_sal + w_sat[i];
    }
    out
}

/// Approximate sRGB `[0, 1]` → CIE Lab (`L* in [0, 100]`, `a*, b*`).
#[inline]
fn srgb_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    #[inline]
    fn to_lin(c: f32) -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }
    #[inline]
    fn f_lab(t: f32) -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    }
    let r = to_lin(rgb[0]);
    let g = to_lin(rgb[1]);
    let b = to_lin(rgb[2]);

    // D65 sRGB -> XYZ normalized by reference white (0.95047, 1.00000, 1.08883).
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    let fx = f_lab(x);
    let fy = f_lab(y);
    let fz = f_lab(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Separable 5-tap binomial Gaussian blur `[1, 4, 6, 4, 1] / 16` on RGB.
fn gaussian_blur_rgb(src: &[[f32; 3]], w: usize, h: usize) -> Vec<[f32; 3]> {
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let mut tmp = vec![[0.0f32; 3]; w * h];
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in K.iter().enumerate() {
                let sx = (x as isize + ki as isize - 2).clamp(0, max_x) as usize;
                let p = src[row + sx];
                acc[0] += p[0] * kw;
                acc[1] += p[1] * kw;
                acc[2] += p[2] * kw;
            }
            tmp[row + x] = acc;
        }
    }

    // Vertical pass
    let mut dst = vec![[0.0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in K.iter().enumerate() {
                let sy = (y as isize + ki as isize - 2).clamp(0, max_y) as usize;
                let p = tmp[sy * w + x];
                acc[0] += p[0] * kw;
                acc[1] += p[1] * kw;
                acc[2] += p[2] * kw;
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

/// Separable 5-tap binomial Gaussian blur `[1, 4, 6, 4, 1] / 16` on scalar weights.
fn gaussian_blur_scalar(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let mut tmp = vec![0.0f32; w * h];
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kw) in K.iter().enumerate() {
                let sx = (x as isize + ki as isize - 2).clamp(0, max_x) as usize;
                acc += src[row + sx] * kw;
            }
            tmp[row + x] = acc;
        }
    }

    let mut dst = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kw) in K.iter().enumerate() {
                let sy = (y as isize + ki as isize - 2).clamp(0, max_y) as usize;
                acc += tmp[sy * w + x] * kw;
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

fn downsample_rgb(src: &[[f32; 3]], w: usize, h: usize) -> (Vec<[f32; 3]>, usize, usize) {
    let blurred = gaussian_blur_rgb(src, w, h);
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    let mut dst = vec![[0.0f32; 3]; nw * nh];
    for y in 0..nh {
        let sy = (y * 2).min(h - 1);
        for x in 0..nw {
            let sx = (x * 2).min(w - 1);
            dst[y * nw + x] = blurred[sy * w + sx];
        }
    }
    (dst, nw, nh)
}

fn downsample_scalar(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let blurred = gaussian_blur_scalar(src, w, h);
    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    let mut dst = vec![0.0f32; nw * nh];
    for y in 0..nh {
        let sy = (y * 2).min(h - 1);
        for x in 0..nw {
            let sx = (x * 2).min(w - 1);
            dst[y * nw + x] = blurred[sy * w + sx];
        }
    }
    (dst, nw, nh)
}

/// Bilinear upsample of an RGB pyramid level to `(dst_w, dst_h)`.
fn upsample_rgb(
    src: &[[f32; 3]],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<[f32; 3]> {
    let mut dst = vec![[0.0f32; 3]; dst_w * dst_h];
    let sx_scale = src_w as f32 / dst_w as f32;
    let sy_scale = src_h as f32 / dst_h as f32;
    for y in 0..dst_h {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        for x in 0..dst_w {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;

            let p00 = src[y0 * src_w + x0];
            let p10 = src[y0 * src_w + x1];
            let p01 = src[y1 * src_w + x0];
            let p11 = src[y1 * src_w + x1];

            let mut out = [0.0f32; 3];
            for c in 0..3 {
                let top = p00[c] + (p10[c] - p00[c]) * wx;
                let bot = p01[c] + (p11[c] - p01[c]) * wx;
                out[c] = top + (bot - top) * wy;
            }
            dst[y * dst_w + x] = out;
        }
    }
    dst
}

fn fuse_pyramids(
    img1: &[[f32; 3]],
    img2: &[[f32; 3]],
    w1: &[f32],
    w2: &[f32],
    w: usize,
    h: usize,
    levels: usize,
) -> Vec<[f32; 3]> {
    // Build Gaussian pyramids for img1, img2, w1, w2.
    let mut g1: Vec<(Vec<[f32; 3]>, usize, usize)> = Vec::with_capacity(levels);
    let mut g2: Vec<(Vec<[f32; 3]>, usize, usize)> = Vec::with_capacity(levels);
    let mut gw1: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(levels);
    let mut gw2: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(levels);

    g1.push((img1.to_vec(), w, h));
    g2.push((img2.to_vec(), w, h));
    gw1.push((w1.to_vec(), w, h));
    gw2.push((w2.to_vec(), w, h));

    for _ in 1..levels {
        let (prev1, pw, ph) = g1.last().unwrap();
        let next1 = downsample_rgb(prev1, *pw, *ph);
        g1.push(next1);

        let (prev2, pw, ph) = g2.last().unwrap();
        let next2 = downsample_rgb(prev2, *pw, *ph);
        g2.push(next2);

        let (pw1, pw, ph) = gw1.last().unwrap();
        let nw1 = downsample_scalar(pw1, *pw, *ph);
        gw1.push(nw1);

        let (pw2, pw, ph) = gw2.last().unwrap();
        let nw2 = downsample_scalar(pw2, *pw, *ph);
        gw2.push(nw2);
    }

    // Blend coarsest (base) level directly.
    let last = levels - 1;
    let (_, bw, bh) = g1[last];
    let mut acc = vec![[0.0f32; 3]; bw * bh];
    for i in 0..(bw * bh) {
        let a = gw1[last].0[i];
        let b = gw2[last].0[i];
        for c in 0..3 {
            acc[i][c] = a * g1[last].0[i][c] + b * g2[last].0[i][c];
        }
    }
    let mut acc_w = bw;
    let mut acc_h = bh;

    // Reconstruct from coarsest to finest: acc = upsample(acc) + (gw1 * L1 + gw2 * L2).
    for l in (0..last).rev() {
        let (ref cur1, cw, ch) = g1[l];
        let (ref cur2, _, _) = g2[l];
        let up1 = upsample_rgb(&g1[l + 1].0, g1[l + 1].1, g1[l + 1].2, cw, ch);
        let up2 = upsample_rgb(&g2[l + 1].0, g2[l + 1].1, g2[l + 1].2, cw, ch);
        let up_acc = upsample_rgb(&acc, acc_w, acc_h, cw, ch);

        let mut next_acc = vec![[0.0f32; 3]; cw * ch];
        for i in 0..(cw * ch) {
            let a = gw1[l].0[i];
            let b = gw2[l].0[i];
            for c in 0..3 {
                let lap1 = cur1[i][c] - up1[i][c];
                let lap2 = cur2[i][c] - up2[i][c];
                next_acc[i][c] = up_acc[i][c] + a * lap1 + b * lap2;
            }
        }
        acc = next_acc;
        acc_w = cw;
        acc_h = ch;
    }

    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ancuti_recovers_attenuated_red_and_preserves_bounds() {
        let w = 32;
        let h = 32;
        let mut rgb = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let t = x as f32 / (w - 1) as f32;
                rgb[y * w + x] = [0.05 + 0.08 * t, 0.25 + 0.45 * t, 0.35 + 0.50 * t];
            }
        }
        let orig_mid_r = rgb[(h / 2) * w + (w / 2)][0];

        let mut cfg = ColourNormConfig::default();
        cfg.temporal_smoothing = 0.0;
        let mut state = AncutiTemporalState::default();
        let gains = apply_ancuti_rgb(&mut rgb, w, h, &cfg, &mut state).unwrap();

        assert!(gains[0] > 1.0, "expected red WB gain > 1.0, got {gains:?}");
        let new_mid_r = rgb[(h / 2) * w + (w / 2)][0];
        assert!(
            new_mid_r > orig_mid_r * 2.0,
            "expected Ancuti to significantly boost underwater red: {orig_mid_r} -> {new_mid_r}"
        );
        for p in &rgb {
            for c in 0..3 {
                assert!(p[c].is_finite() && (0.0..=1.0).contains(&p[c]));
            }
        }
    }

    #[test]
    fn pyramid_fusion_with_unit_weights_reconstructs_input() {
        let w = 24;
        let h = 20;
        let mut img1 = vec![[0.0f32; 3]; w * h];
        let mut img2 = vec![[0.0f32; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = ((x + y) % 10) as f32 / 10.0;
                img1[y * w + x] = [v, 1.0 - v, 0.5];
                img2[y * w + x] = [0.1, 0.2, 0.3];
            }
        }
        let w1 = vec![1.0f32; w * h];
        let w2 = vec![0.0f32; w * h];
        let fused = fuse_pyramids(&img1, &img2, &w1, &w2, w, h, 4);
        for (a, b) in fused.iter().zip(img1.iter()) {
            for c in 0..3 {
                assert!(
                    (a[c] - b[c]).abs() < 1e-4,
                    "pyramid reconstruction mismatch: {} vs {}",
                    a[c],
                    b[c]
                );
            }
        }
    }
}
