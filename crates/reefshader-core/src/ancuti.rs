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

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::config::{AncutiConfig, ColourNormConfig};
use crate::error::{ReefShaderError, Result};

const LUT_STEPS: usize = 4096;
const LUT_LEN: usize = LUT_STEPS + 1;
const LAB_F_MAX: f32 = 1.05;

static SRGB_TO_LIN_LUT: OnceLock<Box<[f32; LUT_LEN]>> = OnceLock::new();
static LAB_F_LUT: OnceLock<Box<[f32; LUT_LEN]>> = OnceLock::new();

#[inline]
fn srgb_to_lin_lut() -> &'static [f32; LUT_LEN] {
    SRGB_TO_LIN_LUT.get_or_init(|| {
        let mut table = Box::new([0.0f32; LUT_LEN]);
        for (i, slot) in table.iter_mut().enumerate() {
            let c = i as f32 / LUT_STEPS as f32;
            *slot = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        table
    })
}

#[inline]
fn lab_f_lut() -> &'static [f32; LUT_LEN] {
    LAB_F_LUT.get_or_init(|| {
        let mut table = Box::new([0.0f32; LUT_LEN]);
        for (i, slot) in table.iter_mut().enumerate() {
            let t = (i as f32 / LUT_STEPS as f32) * LAB_F_MAX;
            *slot = if t > 0.008856 {
                t.cbrt()
            } else {
                7.787 * t + 16.0 / 116.0
            };
        }
        table
    })
}

#[inline]
pub(crate) fn build_pow_lut(gamma: f32) -> Box<[f32; LUT_LEN]> {
    let mut table = Box::new([0.0f32; LUT_LEN]);
    for (i, slot) in table.iter_mut().enumerate() {
        let v = i as f32 / LUT_STEPS as f32;
        *slot = v.powf(gamma);
    }
    table
}

#[inline]
pub(crate) fn sample_lut_01(lut: &[f32; LUT_LEN], x: f32) -> f32 {
    let scaled = x.clamp(0.0, 1.0) * (LUT_STEPS as f32);
    let idx = scaled as usize;
    if idx >= LUT_STEPS {
        return lut[LUT_STEPS];
    }
    let frac = scaled - idx as f32;
    let a = lut[idx];
    a + (lut[idx + 1] - a) * frac
}

#[inline]
fn sample_lab_f(lut: &[f32; LUT_LEN], t: f32) -> f32 {
    if t <= 0.0 {
        return lut[0];
    }
    if t >= LAB_F_MAX {
        return t.cbrt();
    }
    let scaled = t * (LUT_STEPS as f32 / LAB_F_MAX);
    let idx = scaled as usize;
    if idx >= LUT_STEPS {
        return lut[LUT_STEPS];
    }
    let frac = scaled - idx as f32;
    let a = lut[idx];
    a + (lut[idx + 1] - a) * frac
}

/// Reusable scratch buffers for CPU Ancuti processing to avoid per-frame multi-hundred-MB
/// heap allocations and page-zeroing overhead.
#[derive(Debug, Clone, Default)]
pub(crate) struct AncutiScratch {
    pub(crate) rgb_work: Vec<[f32; 3]>,
    input1: Vec<[f32; 3]>,
    input2: Vec<[f32; 3]>,
    blur_tmp: Vec<[f32; 3]>,
    blur_a: Vec<[f32; 3]>,
    blur_b: Vec<[f32; 3]>,
    luma: Vec<f32>,
    w_sat: Vec<f32>,
    w_lap: Vec<f32>,
    lab: Vec<[f32; 3]>,
    w_sal: Vec<f32>,
    raw_w1: Vec<f32>,
    raw_w2: Vec<f32>,
    w1: Vec<f32>,
    scalar_tmp: Vec<f32>,
    /// Pyramid levels `1..levels` (level 0 borrows `input1`, `input2`, `w1`).
    g1_sub: Vec<(Vec<[f32; 3]>, usize, usize)>,
    g2_sub: Vec<(Vec<[f32; 3]>, usize, usize)>,
    gw1_sub: Vec<(Vec<f32>, usize, usize)>,
    acc_a: Vec<[f32; 3]>,
    acc_b: Vec<[f32; 3]>,
    gamma_lut_key: Option<u32>,
    gamma_lut: Option<Box<[f32; LUT_LEN]>>,
}

impl AncutiScratch {
    fn get_gamma_lut(&mut self, gamma: f32) -> &[f32; LUT_LEN] {
        let key = gamma.to_bits();
        if self.gamma_lut_key != Some(key) {
            self.gamma_lut = Some(build_pow_lut(gamma));
            self.gamma_lut_key = Some(key);
        }
        self.gamma_lut.as_deref().unwrap()
    }
}

/// Temporal EMA state (plus reusable CPU scratch buffers) for video-stable Ancuti white balance.
#[derive(Debug, Clone, Default)]
pub struct AncutiTemporalState {
    prev_raw_means: Option<[f32; 3]>,
    prev_wb_gains: Option<[f32; 3]>,
    pub(crate) scratch: AncutiScratch,
}

impl AncutiTemporalState {
    pub fn reset(&mut self) {
        self.prev_raw_means = None;
        self.prev_wb_gains = None;
    }

    pub(crate) fn smooth_raw_means(
        &mut self,
        mut raw_means: [f32; 3],
        temporal_smoothing: f32,
    ) -> [f32; 3] {
        let alpha_ema = 1.0 - temporal_smoothing;
        if let Some(prev) = self.prev_raw_means {
            for c in 0..3 {
                raw_means[c] = raw_means[c] * alpha_ema + prev[c] * temporal_smoothing;
            }
        }
        self.prev_raw_means = Some(raw_means);
        raw_means
    }

    pub(crate) fn smooth_wb_gains(
        &mut self,
        comp_means: [f32; 3],
        max_gain: f32,
        temporal_smoothing: f32,
    ) -> [f32; 3] {
        let cm = [
            comp_means[0].max(1e-4),
            comp_means[1].max(1e-4),
            comp_means[2].max(1e-4),
        ];
        let avg_mean = (cm[0] + cm[1] + cm[2]) / 3.0;
        let mut wb_gains = [
            (avg_mean / cm[0]).clamp(0.5, max_gain),
            (avg_mean / cm[1]).clamp(0.5, max_gain),
            (avg_mean / cm[2]).clamp(0.5, max_gain),
        ];
        let alpha_ema = 1.0 - temporal_smoothing;
        if let Some(prev) = self.prev_wb_gains {
            for c in 0..3 {
                wb_gains[c] = wb_gains[c] * alpha_ema + prev[c] * temporal_smoothing;
            }
        }
        self.prev_wb_gains = Some(wb_gains);
        wb_gains
    }
}

/// Validates Ancuti parameters before processing.
pub(crate) fn validate_ancuti_config(cfg: &AncutiConfig, norm: &ColourNormConfig) -> Result<()> {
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

pub(crate) fn compute_luma_stretch_from_hist(
    hist: &[u32; 1024],
    total: u32,
    max_gain: f32,
) -> (f32, f32) {
    let lo_target = ((total as f64) * 0.005).round() as u32;
    let hi_target = ((total as f64) * 0.995).round() as u32;
    let (mut l_min, mut l_max) = (0.0f32, 1.0f32);
    let mut cum = 0u32;
    let mut got_lo = false;
    for (bin, &c) in hist.iter().enumerate() {
        cum = cum.saturating_add(c);
        if !got_lo && cum >= lo_target {
            l_min = bin as f32 / 1023.0;
            got_lo = true;
        }
        if cum >= hi_target {
            l_max = bin as f32 / 1023.0;
            break;
        }
    }
    let stretch_gain = (1.0 / (l_max - l_min).max(1e-4)).clamp(1.0, max_gain);
    (l_min, stretch_gain)
}

pub(crate) fn max_pyramid_levels(w: usize, h: usize) -> usize {
    let mut min_dim = w.min(h);
    let mut levels = 1usize;
    while min_dim >= 8 && levels < 8 {
        min_dim = min_dim.div_ceil(2);
        levels += 1;
    }
    levels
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

    let len = w * h;
    let n = len as f64;
    let chunk_size = 65_536usize.max(w * 8);

    // 1. Compute raw channel means (with temporal EMA smoothing).
    let sum = rgb
        .par_chunks(chunk_size)
        .map(|chunk| {
            let mut s = [0.0f64; 3];
            for p in chunk {
                s[0] += f64::from(p[0]);
                s[1] += f64::from(p[1]);
                s[2] += f64::from(p[2]);
            }
            s
        })
        .reduce(
            || [0.0f64; 3],
            |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
        );
    let raw_means = temporal.smooth_raw_means(
        [
            (sum[0] / n) as f32,
            (sum[1] / n) as f32,
            (sum[2] / n) as f32,
        ],
        norm.temporal_smoothing,
    );

    // Stage 1: Red (and Blue in turbid green water) channel compensation from Green.
    let comp = cfg.compensation;
    let dr = (raw_means[1] - raw_means[0]).max(0.0) * comp;
    let db = (raw_means[1] - raw_means[2]).max(0.0) * comp;

    let comp_sum = rgb
        .par_chunks_mut(chunk_size)
        .map(|chunk| {
            let mut s = [0.0f64; 3];
            for p in chunk.iter_mut() {
                let r = p[0].clamp(0.0, 1.0);
                let g = p[1].clamp(0.0, 1.0);
                let b = p[2].clamp(0.0, 1.0);
                let rc = (r + dr * (1.0 - r) * g).clamp(0.0, 1.0);
                let bc = (b + db * (1.0 - b) * g).clamp(0.0, 1.0);
                p[0] = rc;
                p[1] = g;
                p[2] = bc;
                s[0] += f64::from(rc);
                s[1] += f64::from(g);
                s[2] += f64::from(bc);
            }
            s
        })
        .reduce(
            || [0.0f64; 3],
            |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
        );

    // Stage 2: Gray-World White Balance (clamped by max_gain + temporal EMA smoothing)
    // + 1024-bin luminance histogram in the same parallel pass.
    let comp_means = [
        (comp_sum[0] / n) as f32,
        (comp_sum[1] / n) as f32,
        (comp_sum[2] / n) as f32,
    ];
    let wb_gains = temporal.smooth_wb_gains(comp_means, norm.max_gain, norm.temporal_smoothing);

    let hist = rgb
        .par_chunks_mut(chunk_size)
        .fold(
            || [0u32; 1024],
            |mut local_hist, chunk| {
                for p in chunk.iter_mut() {
                    let r = (p[0] * wb_gains[0]).clamp(0.0, 1.0);
                    let g = (p[1] * wb_gains[1]).clamp(0.0, 1.0);
                    let b = (p[2] * wb_gains[2]).clamp(0.0, 1.0);
                    p[0] = r;
                    p[1] = g;
                    p[2] = b;
                    let l = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
                    let bin = (l * 1023.0).round() as usize;
                    local_hist[bin.min(1023)] += 1;
                }
                local_hist
            },
        )
        .reduce(
            || [0u32; 1024],
            |mut a, b| {
                for i in 0..1024 {
                    a[i] += b[i];
                }
                a
            },
        );

    let (l_min, stretch_gain) = compute_luma_stretch_from_hist(&hist, len as u32, norm.max_gain);

    // Luminance stretch + Stage 3a (Input 1 gamma via 1D LUT) in one parallel pass.
    let scratch = &mut temporal.scratch;
    scratch.input1.resize(len, [0.0; 3]);
    let gamma_lut = *scratch.get_gamma_lut(cfg.gamma_contrast);

    rgb.par_chunks_mut(chunk_size)
        .zip(scratch.input1.par_chunks_mut(chunk_size))
        .for_each(|(rgb_chunk, in1_chunk)| {
            for (p, dst1) in rgb_chunk.iter_mut().zip(in1_chunk.iter_mut()) {
                let l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                if l > 1e-6 {
                    let l_out = ((l - l_min) * stretch_gain).clamp(0.0, 1.0);
                    let scale = l_out / l;
                    p[0] = (p[0] * scale).clamp(0.0, 1.0);
                    p[1] = (p[1] * scale).clamp(0.0, 1.0);
                    p[2] = (p[2] * scale).clamp(0.0, 1.0);
                }
                dst1[0] = sample_lut_01(&gamma_lut, p[0]);
                dst1[1] = sample_lut_01(&gamma_lut, p[1]);
                dst1[2] = sample_lut_01(&gamma_lut, p[2]);
            }
        });

    // Stage 3b: Input 2 sharpened via unsharp masking (two 5-tap Gaussian passes).
    scratch.blur_tmp.resize(len, [0.0; 3]);
    scratch.blur_a.resize(len, [0.0; 3]);
    scratch.blur_b.resize(len, [0.0; 3]);
    scratch.input2.resize(len, [0.0; 3]);

    gaussian_blur_rgb_into(rgb, w, h, &mut scratch.blur_tmp, &mut scratch.blur_a);
    gaussian_blur_rgb_into(
        &scratch.blur_a,
        w,
        h,
        &mut scratch.blur_tmp,
        &mut scratch.blur_b,
    );

    let sharp_k = cfg.sharpen_strength;
    scratch
        .input2
        .par_chunks_mut(chunk_size)
        .zip(rgb.par_chunks(chunk_size))
        .zip(scratch.blur_b.par_chunks(chunk_size))
        .for_each(|((dst_chunk, src_chunk), bl_chunk)| {
            for ((dst, src), bl) in dst_chunk
                .iter_mut()
                .zip(src_chunk.iter())
                .zip(bl_chunk.iter())
            {
                dst[0] = (src[0] + sharp_k * (src[0] - bl[0])).clamp(0.0, 1.0);
                dst[1] = (src[1] + sharp_k * (src[1] - bl[1])).clamp(0.0, 1.0);
                dst[2] = (src[2] + sharp_k * (src[2] - bl[2])).clamp(0.0, 1.0);
            }
        });

    // Stage 4: Combined weight maps (Laplacian contrast + Achanta Lab saliency + Saturation).
    scratch.luma.resize(len, 0.0);
    scratch.w_sat.resize(len, 0.0);
    scratch.w_lap.resize(len, 0.0);
    scratch.lab.resize(len, [0.0; 3]);
    scratch.w_sal.resize(len, 0.0);
    scratch.raw_w1.resize(len, 0.0);
    scratch.raw_w2.resize(len, 0.0);
    scratch.w1.resize(len, 0.0);

    compute_combined_weight_into(
        &scratch.input1,
        w,
        h,
        &mut scratch.luma,
        &mut scratch.w_sat,
        &mut scratch.w_lap,
        &mut scratch.blur_tmp,
        &mut scratch.blur_a,
        &mut scratch.lab,
        &mut scratch.w_sal,
        &mut scratch.raw_w1,
    );
    compute_combined_weight_into(
        &scratch.input2,
        w,
        h,
        &mut scratch.luma,
        &mut scratch.w_sat,
        &mut scratch.w_lap,
        &mut scratch.blur_tmp,
        &mut scratch.blur_a,
        &mut scratch.lab,
        &mut scratch.w_sal,
        &mut scratch.raw_w2,
    );

    const DELTA: f32 = 0.1;
    scratch
        .w1
        .par_chunks_mut(chunk_size)
        .zip(scratch.raw_w1.par_chunks(chunk_size))
        .zip(scratch.raw_w2.par_chunks(chunk_size))
        .for_each(|((w1_chunk, r1_chunk), r2_chunk)| {
            for ((dst, &r1), &r2) in w1_chunk
                .iter_mut()
                .zip(r1_chunk.iter())
                .zip(r2_chunk.iter())
            {
                let a = r1 + DELTA;
                let b = r2 + DELTA;
                *dst = a / (a + b).max(1e-6);
            }
        });

    // Stage 5: Multi-scale Burt-Adelson Laplacian/Gaussian pyramid fusion.
    // Since w1 + w2 == 1.0 everywhere and Gaussian downsampling is linear with unit-sum kernel,
    // gw2[l] == 1.0 - gw1[l] at every level; we only build gw1!
    let max_levels = max_pyramid_levels(w, h);
    let levels = (cfg.pyramid_levels as usize).clamp(1, max_levels);

    fuse_pyramids_into(
        &scratch.input1,
        &scratch.input2,
        &scratch.w1,
        w,
        h,
        levels,
        &mut scratch.blur_tmp,
        &mut scratch.scalar_tmp,
        &mut scratch.g1_sub,
        &mut scratch.g2_sub,
        &mut scratch.gw1_sub,
        &mut scratch.acc_a,
        &mut scratch.acc_b,
        rgb,
    );

    Ok(wb_gains)
}

/// Computes `W_L (Laplacian contrast) + W_S (Achanta Lab saliency) + W_Sat (Saturation)` into `out`.
#[allow(clippy::too_many_arguments)]
fn compute_combined_weight_into(
    img: &[[f32; 3]],
    w: usize,
    h: usize,
    luma: &mut [f32],
    w_sat: &mut [f32],
    w_lap: &mut [f32],
    blur_tmp: &mut [[f32; 3]],
    blurred: &mut [[f32; 3]],
    lab: &mut [[f32; 3]],
    w_sal: &mut [f32],
    out: &mut [f32],
) {
    let n = w * h;
    let chunk_size = 65_536usize.max(w * 8);

    // 1. Luminance + Saturation weight in parallel.
    luma.par_chunks_mut(chunk_size)
        .zip(w_sat.par_chunks_mut(chunk_size))
        .zip(img.par_chunks(chunk_size))
        .for_each(|((l_chunk, sat_chunk), img_chunk)| {
            for ((l_dst, s_dst), &[r, g, b]) in l_chunk
                .iter_mut()
                .zip(sat_chunk.iter_mut())
                .zip(img_chunk.iter())
            {
                let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                *l_dst = l;
                let dr = r - l;
                let dg = g - l;
                let db = b - l;
                *s_dst = ((dr * dr + dg * dg + db * db) * (1.0 / 3.0)).sqrt();
            }
        });

    // 2. Laplacian contrast weight: |4*L - (L_left + L_right + L_up + L_down)|
    w_lap
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, lap_row)| {
            let y_up = y.saturating_sub(1) * w;
            let y_cur = y * w;
            let y_dn = (y + 1).min(h - 1) * w;
            let up = &luma[y_up..y_up + w];
            let cur = &luma[y_cur..y_cur + w];
            let dn = &luma[y_dn..y_dn + w];

            if w == 1 {
                lap_row[0] = (4.0 * cur[0] - cur[0] - cur[0] - up[0] - dn[0]).abs();
                return;
            }
            lap_row[0] = (4.0 * cur[0] - cur[0] - cur[1] - up[0] - dn[0]).abs();
            for x in 1..(w - 1) {
                lap_row[x] = (4.0 * cur[x] - cur[x - 1] - cur[x + 1] - up[x] - dn[x]).abs();
            }
            let last = w - 1;
            lap_row[last] = (4.0 * cur[last] - cur[last - 1] - cur[last] - up[last] - dn[last]).abs();
        });

    // 3. Achanta frequency-tuned saliency in CIE Lab space (LUT-accelerated srgb_to_lab).
    gaussian_blur_rgb_into(img, w, h, blur_tmp, blurred);

    let to_lin = srgb_to_lin_lut();
    let f_lut = lab_f_lut();

    let mean_lab = lab
        .par_chunks_mut(chunk_size)
        .zip(blurred.par_chunks(chunk_size))
        .map(|(lab_chunk, bl_chunk)| {
            let mut sum = [0.0f64; 3];
            for (dst, &rgb) in lab_chunk.iter_mut().zip(bl_chunk.iter()) {
                let l_ab = srgb_to_lab_fast(rgb, to_lin, f_lut);
                *dst = l_ab;
                sum[0] += f64::from(l_ab[0]);
                sum[1] += f64::from(l_ab[1]);
                sum[2] += f64::from(l_ab[2]);
            }
            sum
        })
        .reduce(
            || [0.0f64; 3],
            |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
        );

    let ml = (mean_lab[0] / n as f64) as f32;
    let ma = (mean_lab[1] / n as f64) as f32;
    let mb = (mean_lab[2] / n as f64) as f32;

    let max_sal = w_sal
        .par_chunks_mut(chunk_size)
        .zip(lab.par_chunks(chunk_size))
        .map(|(sal_chunk, lab_chunk)| {
            let mut local_max = 0.0f32;
            for (dst, &[l, a, b]) in sal_chunk.iter_mut().zip(lab_chunk.iter()) {
                let dl = l - ml;
                let da = a - ma;
                let db = b - mb;
                let d = (dl * dl + da * da + db * db).sqrt();
                *dst = d;
                if d > local_max {
                    local_max = d;
                }
            }
            local_max
        })
        .reduce(|| 0.0f32, f32::max);

    let inv_sal = if max_sal > 1e-6 { 1.0 / max_sal } else { 0.0 };

    out.par_chunks_mut(chunk_size)
        .zip(w_lap.par_chunks(chunk_size))
        .zip(w_sal.par_chunks(chunk_size))
        .zip(w_sat.par_chunks(chunk_size))
        .for_each(|(((o_c, lap_c), sal_c), sat_c)| {
            for (((o, &lap), &sal), &sat) in o_c
                .iter_mut()
                .zip(lap_c.iter())
                .zip(sal_c.iter())
                .zip(sat_c.iter())
            {
                *o = lap + sal * inv_sal + sat;
            }
        });
}

/// LUT-accelerated sRGB `[0, 1]` -> CIE Lab (`L* in [0, 100]`, `a*, b*`).
#[inline]
fn srgb_to_lab_fast(
    rgb: [f32; 3],
    to_lin: &[f32; LUT_LEN],
    f_lut: &[f32; LUT_LEN],
) -> [f32; 3] {
    let r = sample_lut_01(to_lin, rgb[0]);
    let g = sample_lut_01(to_lin, rgb[1]);
    let b = sample_lut_01(to_lin, rgb[2]);

    // D65 sRGB -> XYZ normalized by reference white (0.95047, 1.00000, 1.08883).
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) * (1.0 / 0.95047);
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) * (1.0 / 1.08883);

    let fx = sample_lab_f(f_lut, x);
    let fy = sample_lab_f(f_lut, y);
    let fz = sample_lab_f(f_lut, z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Separable 5-tap binomial Gaussian blur `[1, 4, 6, 4, 1] / 16` on RGB, parallelized across rows
/// with branchless interior loops for SIMD auto-vectorization.
fn gaussian_blur_rgb_into(
    src: &[[f32; 3]],
    w: usize,
    h: usize,
    tmp: &mut [[f32; 3]],
    dst: &mut [[f32; 3]],
) {
    const W0: f32 = 1.0 / 16.0;
    const W1: f32 = 4.0 / 16.0;
    const W2: f32 = 6.0 / 16.0;
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    // Horizontal pass
    tmp[..w * h]
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src[y * w..(y + 1) * w];
            if w < 5 {
                for x in 0..w {
                    let p0 = in_row[(x as isize - 2).clamp(0, max_x) as usize];
                    let p1 = in_row[(x as isize - 1).clamp(0, max_x) as usize];
                    let p2 = in_row[x];
                    let p3 = in_row[(x as isize + 1).clamp(0, max_x) as usize];
                    let p4 = in_row[(x as isize + 2).clamp(0, max_x) as usize];
                    out_row[x] = [
                        (p0[0] + p4[0]) * W0 + (p1[0] + p3[0]) * W1 + p2[0] * W2,
                        (p0[1] + p4[1]) * W0 + (p1[1] + p3[1]) * W1 + p2[1] * W2,
                        (p0[2] + p4[2]) * W0 + (p1[2] + p3[2]) * W1 + p2[2] * W2,
                    ];
                }
                return;
            }
            for x in 0..2 {
                let p0 = in_row[(x as isize - 2).max(0) as usize];
                let p1 = in_row[(x as isize - 1).max(0) as usize];
                let p2 = in_row[x];
                let p3 = in_row[x + 1];
                let p4 = in_row[x + 2];
                out_row[x] = [
                    (p0[0] + p4[0]) * W0 + (p1[0] + p3[0]) * W1 + p2[0] * W2,
                    (p0[1] + p4[1]) * W0 + (p1[1] + p3[1]) * W1 + p2[1] * W2,
                    (p0[2] + p4[2]) * W0 + (p1[2] + p3[2]) * W1 + p2[2] * W2,
                ];
            }
            for x in 2..(w - 2) {
                let p0 = in_row[x - 2];
                let p1 = in_row[x - 1];
                let p2 = in_row[x];
                let p3 = in_row[x + 1];
                let p4 = in_row[x + 2];
                out_row[x] = [
                    (p0[0] + p4[0]) * W0 + (p1[0] + p3[0]) * W1 + p2[0] * W2,
                    (p0[1] + p4[1]) * W0 + (p1[1] + p3[1]) * W1 + p2[1] * W2,
                    (p0[2] + p4[2]) * W0 + (p1[2] + p3[2]) * W1 + p2[2] * W2,
                ];
            }
            for x in (w - 2)..w {
                let p0 = in_row[x - 2];
                let p1 = in_row[x - 1];
                let p2 = in_row[x];
                let p3 = in_row[(x + 1).min(w - 1)];
                let p4 = in_row[(x + 2).min(w - 1)];
                out_row[x] = [
                    (p0[0] + p4[0]) * W0 + (p1[0] + p3[0]) * W1 + p2[0] * W2,
                    (p0[1] + p4[1]) * W0 + (p1[1] + p3[1]) * W1 + p2[1] * W2,
                    (p0[2] + p4[2]) * W0 + (p1[2] + p3[2]) * W1 + p2[2] * W2,
                ];
            }
        });

    // Vertical pass
    let tmp_ro = &tmp[..w * h];
    dst[..w * h]
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let y0 = (y as isize - 2).clamp(0, max_y) as usize;
            let y1 = (y as isize - 1).clamp(0, max_y) as usize;
            let y2 = y;
            let y3 = (y as isize + 1).clamp(0, max_y) as usize;
            let y4 = (y as isize + 2).clamp(0, max_y) as usize;
            let r0 = &tmp_ro[y0 * w..(y0 + 1) * w];
            let r1 = &tmp_ro[y1 * w..(y1 + 1) * w];
            let r2 = &tmp_ro[y2 * w..(y2 + 1) * w];
            let r3 = &tmp_ro[y3 * w..(y3 + 1) * w];
            let r4 = &tmp_ro[y4 * w..(y4 + 1) * w];
            for x in 0..w {
                let p0 = r0[x];
                let p1 = r1[x];
                let p2 = r2[x];
                let p3 = r3[x];
                let p4 = r4[x];
                out_row[x] = [
                    (p0[0] + p4[0]) * W0 + (p1[0] + p3[0]) * W1 + p2[0] * W2,
                    (p0[1] + p4[1]) * W0 + (p1[1] + p3[1]) * W1 + p2[1] * W2,
                    (p0[2] + p4[2]) * W0 + (p1[2] + p3[2]) * W1 + p2[2] * W2,
                ];
            }
        });
}

/// Fused 5-tap binomial Gaussian blur + 2x subsample on RGB.
/// Computes only even columns in the horizontal pass and only even rows in the vertical pass,
/// which is mathematically identical to full blur followed by 2x decimation at 1/4 the compute.
fn downsample_rgb_into(
    src: &[[f32; 3]],
    w: usize,
    h: usize,
    tmp: &mut Vec<[f32; 3]>,
    dst: &mut Vec<[f32; 3]>,
) -> (usize, usize) {
    const W0: f32 = 1.0 / 16.0;
    const W1: f32 = 4.0 / 16.0;
    const W2: f32 = 6.0 / 16.0;

    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    if tmp.len() < nw * h {
        tmp.resize(nw * h, [0.0; 3]);
    }
    dst.resize(nw * nh, [0.0; 3]);

    // Horizontal pass: evaluate only even x = dx * 2
    tmp[..nw * h]
        .par_chunks_mut(nw)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src[y * w..(y + 1) * w];
            for dx in 0..nw {
                let sx = (dx * 2).min(w - 1) as isize;
                let p0 = in_row[(sx - 2).clamp(0, max_x) as usize];
                let p1 = in_row[(sx - 1).clamp(0, max_x) as usize];
                let p2 = in_row[sx as usize];
                let p3 = in_row[(sx + 1).clamp(0, max_x) as usize];
                let p4 = in_row[(sx + 2).clamp(0, max_x) as usize];
                out_row[dx] = [
                    (p0[0] + p4[0]) * W0 + (p1[0] + p3[0]) * W1 + p2[0] * W2,
                    (p0[1] + p4[1]) * W0 + (p1[1] + p3[1]) * W1 + p2[1] * W2,
                    (p0[2] + p4[2]) * W0 + (p1[2] + p3[2]) * W1 + p2[2] * W2,
                ];
            }
        });

    // Vertical pass: evaluate only even y = dy * 2
    let tmp_ro = &tmp[..nw * h];
    dst[..nw * nh]
        .par_chunks_mut(nw)
        .enumerate()
        .for_each(|(dy, out_row)| {
            let sy = (dy * 2).min(h - 1) as isize;
            let y0 = (sy - 2).clamp(0, max_y) as usize;
            let y1 = (sy - 1).clamp(0, max_y) as usize;
            let y2 = sy as usize;
            let y3 = (sy + 1).clamp(0, max_y) as usize;
            let y4 = (sy + 2).clamp(0, max_y) as usize;
            let r0 = &tmp_ro[y0 * nw..(y0 + 1) * nw];
            let r1 = &tmp_ro[y1 * nw..(y1 + 1) * nw];
            let r2 = &tmp_ro[y2 * nw..(y2 + 1) * nw];
            let r3 = &tmp_ro[y3 * nw..(y3 + 1) * nw];
            let r4 = &tmp_ro[y4 * nw..(y4 + 1) * nw];
            for dx in 0..nw {
                let p0 = r0[dx];
                let p1 = r1[dx];
                let p2 = r2[dx];
                let p3 = r3[dx];
                let p4 = r4[dx];
                out_row[dx] = [
                    (p0[0] + p4[0]) * W0 + (p1[0] + p3[0]) * W1 + p2[0] * W2,
                    (p0[1] + p4[1]) * W0 + (p1[1] + p3[1]) * W1 + p2[1] * W2,
                    (p0[2] + p4[2]) * W0 + (p1[2] + p3[2]) * W1 + p2[2] * W2,
                ];
            }
        });

    (nw, nh)
}

/// Fused 5-tap binomial Gaussian blur + 2x subsample on scalar weights.
fn downsample_scalar_into(
    src: &[f32],
    w: usize,
    h: usize,
    tmp: &mut Vec<f32>,
    dst: &mut Vec<f32>,
) -> (usize, usize) {
    const W0: f32 = 1.0 / 16.0;
    const W1: f32 = 4.0 / 16.0;
    const W2: f32 = 6.0 / 16.0;

    let nw = w.div_ceil(2);
    let nh = h.div_ceil(2);
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    if tmp.len() < nw * h {
        tmp.resize(nw * h, 0.0);
    }
    dst.resize(nw * nh, 0.0);

    tmp[..nw * h]
        .par_chunks_mut(nw)
        .enumerate()
        .for_each(|(y, out_row)| {
            let in_row = &src[y * w..(y + 1) * w];
            for dx in 0..nw {
                let sx = (dx * 2).min(w - 1) as isize;
                let p0 = in_row[(sx - 2).clamp(0, max_x) as usize];
                let p1 = in_row[(sx - 1).clamp(0, max_x) as usize];
                let p2 = in_row[sx as usize];
                let p3 = in_row[(sx + 1).clamp(0, max_x) as usize];
                let p4 = in_row[(sx + 2).clamp(0, max_x) as usize];
                out_row[dx] = (p0 + p4) * W0 + (p1 + p3) * W1 + p2 * W2;
            }
        });

    let tmp_ro = &tmp[..nw * h];
    dst[..nw * nh]
        .par_chunks_mut(nw)
        .enumerate()
        .for_each(|(dy, out_row)| {
            let sy = (dy * 2).min(h - 1) as isize;
            let y0 = (sy - 2).clamp(0, max_y) as usize;
            let y1 = (sy - 1).clamp(0, max_y) as usize;
            let y2 = sy as usize;
            let y3 = (sy + 1).clamp(0, max_y) as usize;
            let y4 = (sy + 2).clamp(0, max_y) as usize;
            let r0 = &tmp_ro[y0 * nw..(y0 + 1) * nw];
            let r1 = &tmp_ro[y1 * nw..(y1 + 1) * nw];
            let r2 = &tmp_ro[y2 * nw..(y2 + 1) * nw];
            let r3 = &tmp_ro[y3 * nw..(y3 + 1) * nw];
            let r4 = &tmp_ro[y4 * nw..(y4 + 1) * nw];
            for dx in 0..nw {
                out_row[dx] =
                    (r0[dx] + r4[dx]) * W0 + (r1[dx] + r3[dx]) * W1 + r2[dx] * W2;
            }
        });

    (nw, nh)
}

#[inline]
fn bilerp_rgb(p00: [f32; 3], p10: [f32; 3], p01: [f32; 3], p11: [f32; 3], wx: f32, wy: f32) -> [f32; 3] {
    let top0 = p00[0] + (p10[0] - p00[0]) * wx;
    let bot0 = p01[0] + (p11[0] - p01[0]) * wx;
    let top1 = p00[1] + (p10[1] - p00[1]) * wx;
    let bot1 = p01[1] + (p11[1] - p01[1]) * wx;
    let top2 = p00[2] + (p10[2] - p00[2]) * wx;
    let bot2 = p01[2] + (p11[2] - p01[2]) * wx;
    [
        top0 + (bot0 - top0) * wy,
        top1 + (bot1 - top1) * wy,
        top2 + (bot2 - top2) * wy,
    ]
}

/// Multi-scale Burt-Adelson Laplacian/Gaussian pyramid fusion with inline bilinear upsampling,
/// zero level-0 clones, single weight pyramid (`gw2 = 1 - gw1`), and scratch buffer reuse.
#[allow(clippy::too_many_arguments)]
fn fuse_pyramids_into(
    img1: &[[f32; 3]],
    img2: &[[f32; 3]],
    w1: &[f32],
    w: usize,
    h: usize,
    levels: usize,
    rgb_tmp: &mut Vec<[f32; 3]>,
    scalar_tmp: &mut Vec<f32>,
    g1_sub: &mut Vec<(Vec<[f32; 3]>, usize, usize)>,
    g2_sub: &mut Vec<(Vec<[f32; 3]>, usize, usize)>,
    gw1_sub: &mut Vec<(Vec<f32>, usize, usize)>,
    acc_a: &mut Vec<[f32; 3]>,
    acc_b: &mut Vec<[f32; 3]>,
    out_rgb: &mut [[f32; 3]],
) {
    let sub_count = levels.saturating_sub(1);
    while g1_sub.len() < sub_count {
        g1_sub.push((Vec::new(), 0, 0));
        g2_sub.push((Vec::new(), 0, 0));
        gw1_sub.push((Vec::new(), 0, 0));
    }

    // Build Gaussian pyramids for levels 1..levels (level 0 is borrowed directly).
    for idx in 0..sub_count {
        let (nw, nh) = if idx == 0 {
            let mut dst1 = std::mem::take(&mut g1_sub[0].0);
            let (nw, nh) = downsample_rgb_into(img1, w, h, rgb_tmp, &mut dst1);
            g1_sub[0] = (dst1, nw, nh);

            let mut dst2 = std::mem::take(&mut g2_sub[0].0);
            downsample_rgb_into(img2, w, h, rgb_tmp, &mut dst2);
            g2_sub[0] = (dst2, nw, nh);

            let mut dstw = std::mem::take(&mut gw1_sub[0].0);
            downsample_scalar_into(w1, w, h, scalar_tmp, &mut dstw);
            gw1_sub[0] = (dstw, nw, nh);
            (nw, nh)
        } else {
            let (pw, ph) = (g1_sub[idx - 1].1, g1_sub[idx - 1].2);
            let mut dst1 = std::mem::take(&mut g1_sub[idx].0);
            let (nw, nh) = downsample_rgb_into(&g1_sub[idx - 1].0, pw, ph, rgb_tmp, &mut dst1);
            g1_sub[idx] = (dst1, nw, nh);

            let mut dst2 = std::mem::take(&mut g2_sub[idx].0);
            downsample_rgb_into(&g2_sub[idx - 1].0, pw, ph, rgb_tmp, &mut dst2);
            g2_sub[idx] = (dst2, nw, nh);

            let mut dstw = std::mem::take(&mut gw1_sub[idx].0);
            downsample_scalar_into(&gw1_sub[idx - 1].0, pw, ph, scalar_tmp, &mut dstw);
            gw1_sub[idx] = (dstw, nw, nh);
            (nw, nh)
        };
        let _ = (nw, nh);
    }

    // Single-level degenerate case: blend directly into out_rgb.
    if levels == 1 {
        out_rgb
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let off = y * w;
                for x in 0..w {
                    let i = off + x;
                    let a = w1[i];
                    let b = 1.0 - a;
                    dst_row[x] = [
                        (a * img1[i][0] + b * img2[i][0]).clamp(0.0, 1.0),
                        (a * img1[i][1] + b * img2[i][1]).clamp(0.0, 1.0),
                        (a * img1[i][2] + b * img2[i][2]).clamp(0.0, 1.0),
                    ];
                }
            });
        return;
    }

    // Blend coarsest (base) level directly into acc_a.
    let last_sub = sub_count - 1;
    let (bw, bh) = (g1_sub[last_sub].1, g1_sub[last_sub].2);
    acc_a.resize(bw * bh, [0.0; 3]);
    {
        let b1 = &g1_sub[last_sub].0;
        let b2 = &g2_sub[last_sub].0;
        let bw1 = &gw1_sub[last_sub].0;
        for i in 0..(bw * bh) {
            let a = bw1[i];
            let b = 1.0 - a;
            acc_a[i] = [
                a * b1[i][0] + b * b2[i][0],
                a * b1[i][1] + b * b2[i][1],
                a * b1[i][2] + b * b2[i][2],
            ];
        }
    }

    let mut cur_acc_in_a = true;

    // Reconstruct from coarsest to finest:
    // acc_fine = upsample(acc_coarse) + gw1 * (cur1 - upsample(next1)) + (1 - gw1) * (cur2 - upsample(next2))
    // All three bilinear upsamples are computed inline per pixel with zero intermediate allocations.
    for l in (0..(levels - 1)).rev() {
        let (cur1, cur2, cur_w1, cw, ch): (&[[f32; 3]], &[[f32; 3]], &[f32], usize, usize) =
            if l == 0 {
                (img1, img2, w1, w, h)
            } else {
                let s = l - 1;
                (
                    &g1_sub[s].0,
                    &g2_sub[s].0,
                    &gw1_sub[s].0,
                    g1_sub[s].1,
                    g1_sub[s].2,
                )
            };

        let next_s = l; // level l+1 lives at sub index l
        let (next1, next2, nw, nh) = (
            &g1_sub[next_s].0[..],
            &g2_sub[next_s].0[..],
            g1_sub[next_s].1,
            g1_sub[next_s].2,
        );

        let sx_scale = nw as f32 / cw as f32;
        let sy_scale = nh as f32 / ch as f32;
        let max_sx = (nw - 1) as f32;
        let max_sy = (nh - 1) as f32;

        // Precompute horizontal bilinear coordinates once per level (cw entries).
        let x_coords: Vec<(usize, usize, f32)> = (0..cw)
            .map(|x| {
                let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_sx);
                let x0 = fx as usize;
                let x1 = (x0 + 1).min(nw - 1);
                (x0, x1, fx - x0 as f32)
            })
            .collect();

        let is_final = l == 0;
        let (src_acc, dst_slice): (&[[f32; 3]], &mut [[f32; 3]]) = if is_final {
            let src = if cur_acc_in_a {
                &acc_a[..nw * nh]
            } else {
                &acc_b[..nw * nh]
            };
            (src, out_rgb)
        } else if cur_acc_in_a {
            acc_b.resize(cw * ch, [0.0; 3]);
            (&acc_a[..nw * nh], &mut acc_b[..cw * ch])
        } else {
            acc_a.resize(cw * ch, [0.0; 3]);
            (&acc_b[..nw * nh], &mut acc_a[..cw * ch])
        };

        dst_slice
            .par_chunks_mut(cw)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_sy);
                let y0 = fy as usize;
                let y1 = (y0 + 1).min(nh - 1);
                let wy = fy - y0 as f32;

                let n1_r0 = &next1[y0 * nw..(y0 + 1) * nw];
                let n1_r1 = &next1[y1 * nw..(y1 + 1) * nw];
                let n2_r0 = &next2[y0 * nw..(y0 + 1) * nw];
                let n2_r1 = &next2[y1 * nw..(y1 + 1) * nw];
                let ac_r0 = &src_acc[y0 * nw..(y0 + 1) * nw];
                let ac_r1 = &src_acc[y1 * nw..(y1 + 1) * nw];

                let c1_row = &cur1[y * cw..(y + 1) * cw];
                let c2_row = &cur2[y * cw..(y + 1) * cw];
                let w1_row = &cur_w1[y * cw..(y + 1) * cw];

                for x in 0..cw {
                    let (x0, x1, wx) = x_coords[x];
                    let up1 = bilerp_rgb(n1_r0[x0], n1_r0[x1], n1_r1[x0], n1_r1[x1], wx, wy);
                    let up2 = bilerp_rgb(n2_r0[x0], n2_r0[x1], n2_r1[x0], n2_r1[x1], wx, wy);
                    let upa = bilerp_rgb(ac_r0[x0], ac_r0[x1], ac_r1[x0], ac_r1[x1], wx, wy);

                    let a = w1_row[x];
                    let b = 1.0 - a;
                    let c1 = c1_row[x];
                    let c2 = c2_row[x];

                    let r = upa[0] + a * (c1[0] - up1[0]) + b * (c2[0] - up2[0]);
                    let g = upa[1] + a * (c1[1] - up1[1]) + b * (c2[1] - up2[1]);
                    let bl = upa[2] + a * (c1[2] - up1[2]) + b * (c2[2] - up2[2]);

                    dst_row[x] = if is_final {
                        [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), bl.clamp(0.0, 1.0)]
                    } else {
                        [r, g, bl]
                    };
                }
            });

        if !is_final {
            cur_acc_in_a = !cur_acc_in_a;
        }
    }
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
        let mut scratch = AncutiScratch::default();
        let mut fused = vec![[0.0f32; 3]; w * h];
        fuse_pyramids_into(
            &img1,
            &img2,
            &w1,
            w,
            h,
            4,
            &mut scratch.blur_tmp,
            &mut scratch.scalar_tmp,
            &mut scratch.g1_sub,
            &mut scratch.g2_sub,
            &mut scratch.gw1_sub,
            &mut scratch.acc_a,
            &mut scratch.acc_b,
            &mut fused,
        );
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

    #[test]
    fn lab_lut_matches_exact_formula() {
        let to_lin = srgb_to_lin_lut();
        let f_lut = lab_f_lut();
        for i in 0..=20 {
            let v = i as f32 / 20.0;
            let rgb = [v, (1.0 - v) * 0.8, 0.5 * v];
            let fast = srgb_to_lab_fast(rgb, to_lin, f_lut);
            let exact_lin = |c: f32| {
                if c <= 0.04045 {
                    c / 12.92
                } else {
                    ((c + 0.055) / 1.055).powf(2.4)
                }
            };
            let exact_f = |t: f32| {
                if t > 0.008856 {
                    t.cbrt()
                } else {
                    7.787 * t + 16.0 / 116.0
                }
            };
            let (r, g, b) = (exact_lin(rgb[0]), exact_lin(rgb[1]), exact_lin(rgb[2]));
            let fx = exact_f((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047);
            let fy = exact_f(0.2126729 * r + 0.7151522 * g + 0.0721750 * b);
            let fz = exact_f((0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883);
            let exact = [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)];
            for c in 0..3 {
                assert!(
                    (fast[c] - exact[c]).abs() < 0.05,
                    "Lab LUT mismatch on ch {c} for {rgb:?}: fast={} vs exact={}",
                    fast[c],
                    exact[c]
                );
            }
        }
    }
}
