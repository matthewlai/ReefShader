use rayon::prelude::*;

use crate::config::{AspectRatio, CropConfig};
use crate::error::{ReefShaderError, Result};

/// Normalized crop rectangle in source-frame coordinates `[0.0, 1.0] × [0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CropRect {
    pub x0: f64,
    pub y0: f64,
    pub width: f64,
    pub height: f64,
}

impl CropRect {
    pub const FULL: Self = Self {
        x0: 0.0,
        y0: 0.0,
        width: 1.0,
        height: 1.0,
    };

    pub fn x1(self) -> f64 {
        self.x0 + self.width
    }

    pub fn y1(self) -> f64 {
        self.y0 + self.height
    }

    /// Returns `true` if this rectangle covers the entire source frame (within floating-point epsilon).
    pub fn is_identity(self) -> bool {
        self.x0.abs() < 1e-6
            && self.y0.abs() < 1e-6
            && (self.width - 1.0).abs() < 1e-6
            && (self.height - 1.0).abs() < 1e-6
    }
}

/// Computes the base normalized crop dimensions `(base_w, base_h)` at `zoom = 1.0`
/// for a source frame of `(src_w, src_h)` and target `aspect_ratio`.
pub fn base_crop_size(src_w: u32, src_h: u32, aspect_ratio: AspectRatio) -> Result<(f64, f64)> {
    if src_w == 0 || src_h == 0 {
        return Err(ReefShaderError::Message(format!(
            "Invalid source dimensions for crop: {src_w}x{src_h}"
        )));
    }
    let Some(target_aspect) = aspect_ratio.ratio() else {
        return Ok((1.0, 1.0));
    };
    let src_aspect = f64::from(src_w) / f64::from(src_h);
    if src_aspect >= target_aspect {
        Ok((target_aspect / src_aspect, 1.0))
    } else {
        Ok((1.0, src_aspect / target_aspect))
    }
}

/// Returns the maximum valid `|pan_x|` and `|pan_y|` offsets (in normalized source coordinates)
/// for the given source dimensions, target aspect ratio, and zoom factor.
pub fn max_pan_offsets(
    src_w: u32,
    src_h: u32,
    aspect_ratio: AspectRatio,
    zoom: f32,
) -> Result<(f64, f64)> {
    if !zoom.is_finite() || zoom < 1.0 {
        return Err(ReefShaderError::Message(format!(
            "Crop zoom must be finite and >= 1.0, got {zoom}"
        )));
    }
    let (base_w, base_h) = base_crop_size(src_w, src_h, aspect_ratio)?;
    let crop_w = base_w / f64::from(zoom);
    let crop_h = base_h / f64::from(zoom);
    Ok(((1.0 - crop_w).max(0.0) * 0.5, (1.0 - crop_h).max(0.0) * 0.5))
}

/// Computes the normalized source-frame crop rectangle for the given source dimensions,
/// target output aspect ratio, and per-clip zoom/pan parameters.
pub fn compute_crop_rect(
    src_w: u32,
    src_h: u32,
    aspect_ratio: AspectRatio,
    crop: &CropConfig,
) -> Result<CropRect> {
    crop.validate()?;
    let (base_w, base_h) = base_crop_size(src_w, src_h, aspect_ratio)?;
    let zoom = f64::from(crop.zoom);
    let width = base_w / zoom;
    let height = base_h / zoom;
    let max_pan_x = (1.0 - width).max(0.0) * 0.5;
    let max_pan_y = (1.0 - height).max(0.0) * 0.5;
    let cx = 0.5 + f64::from(crop.pan_x).clamp(-max_pan_x, max_pan_x);
    let cy = 0.5 + f64::from(crop.pan_y).clamp(-max_pan_y, max_pan_y);
    let x0 = (cx - width * 0.5).clamp(0.0, (1.0 - width).max(0.0));
    let y0 = (cy - height * 0.5).clamp(0.0, (1.0 - height).max(0.0));

    Ok(CropRect {
        x0,
        y0,
        width,
        height,
    })
}

/// Crops `src` (`src_w × src_h` tightly-packed `RGBA16`) to `crop` and bilinearly resamples
/// into `dst` (`dst_w × dst_h` tightly-packed `RGBA16`), preserving full 16-bit precision.
pub fn crop_and_resize_rgba16(
    src: &[u16],
    src_w: u32,
    src_h: u32,
    crop: CropRect,
    dst: &mut Vec<u16>,
    dst_w: u32,
    dst_h: u32,
) -> Result<()> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(ReefShaderError::Message(format!(
            "Invalid dimensions for crop/resize: src={src_w}x{src_h}, dst={dst_w}x{dst_h}"
        )));
    }
    let expected_src = (src_w as usize) * (src_h as usize) * 4;
    if src.len() != expected_src {
        return Err(ReefShaderError::Message(format!(
            "Crop source buffer length mismatch: got {}, expected {} ({}x{} RGBA16)",
            src.len(),
            expected_src,
            src_w,
            src_h
        )));
    }
    if !crop.x0.is_finite()
        || !crop.y0.is_finite()
        || !crop.width.is_finite()
        || !crop.height.is_finite()
        || crop.width <= 0.0
        || crop.height <= 0.0
    {
        return Err(ReefShaderError::Message(format!(
            "Invalid crop rectangle: {crop:?}"
        )));
    }

    let dst_len = (dst_w as usize) * (dst_h as usize) * 4;
    dst.resize(dst_len, 0);

    if crop.is_identity() && src_w == dst_w && src_h == dst_h {
        dst.copy_from_slice(src);
        return Ok(());
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let max_fx = (sw - 1) as f64;
    let max_fy = (sh - 1) as f64;

    // Precompute X sampling coordinates and weights once for all rows.
    let x_samples: Vec<(usize, usize, f32)> = (0..dw)
        .map(|x| {
            let u = (x as f64 + 0.5) / dw as f64;
            let su = crop.x0 + u * crop.width;
            let fx = (su * sw as f64 - 0.5).clamp(0.0, max_fx);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - x0 as f64) as f32;
            (x0 * 4, x1 * 4, wx)
        })
        .collect();

    dst.par_chunks_exact_mut(dw * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let v = (y as f64 + 0.5) / dh as f64;
            let sv = crop.y0 + v * crop.height;
            let fy = (sv * sh as f64 - 0.5).clamp(0.0, max_fy);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = (fy - y0 as f64) as f32;

            let row0 = &src[y0 * sw * 4..(y0 + 1) * sw * 4];
            let row1 = &src[y1 * sw * 4..(y1 + 1) * sw * 4];

            for (x, &(x0_off, x1_off, wx)) in x_samples.iter().enumerate() {
                let d_off = x * 4;
                for c in 0..4 {
                    let s00 = row0[x0_off + c] as f32;
                    let s10 = row0[x1_off + c] as f32;
                    let s01 = row1[x0_off + c] as f32;
                    let s11 = row1[x1_off + c] as f32;
                    let top = s00 + (s10 - s00) * wx;
                    let bot = s01 + (s11 - s01) * wx;
                    dst_row[d_off + c] = (top + (bot - top) * wy).round().clamp(0.0, 65535.0) as u16;
                }
            }
        });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_rect_4x3_to_16x9_crops_vertically_and_clamps_pan() {
        let crop = CropConfig::default();
        let r = compute_crop_rect(3840, 2880, AspectRatio::Ratio16x9, &crop).unwrap();
        assert!((r.x0 - 0.0).abs() < 1e-6);
        assert!((r.width - 1.0).abs() < 1e-6);
        assert!((r.height - 0.75).abs() < 1e-6);
        assert!((r.y0 - 0.125).abs() < 1e-6);

        // Panning up to the top edge
        let top = CropConfig {
            zoom: 1.0,
            pan_x: 0.2, // clamped to 0 since no horizontal slack
            pan_y: -0.5,
        };
        let rt = compute_crop_rect(3840, 2880, AspectRatio::Ratio16x9, &top).unwrap();
        assert!((rt.x0 - 0.0).abs() < 1e-6);
        assert!((rt.y0 - 0.0).abs() < 1e-6);
        assert!((rt.y1() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn crop_rect_16x9_to_4x3_crops_horizontally() {
        let crop = CropConfig::default();
        let r = compute_crop_rect(3840, 2160, AspectRatio::Ratio4x3, &crop).unwrap();
        assert!((r.height - 1.0).abs() < 1e-6);
        assert!((r.y0 - 0.0).abs() < 1e-6);
        assert!((r.width - 0.75).abs() < 1e-6);
        assert!((r.x0 - 0.125).abs() < 1e-6);
    }

    #[test]
    fn crop_rect_zoom_shrinks_window_and_opens_pan_slack() {
        let crop = CropConfig {
            zoom: 2.0,
            pan_x: 0.25,
            pan_y: -0.25,
        };
        let r = compute_crop_rect(1920, 1080, AspectRatio::Auto, &crop).unwrap();
        assert!((r.width - 0.5).abs() < 1e-6);
        assert!((r.height - 0.5).abs() < 1e-6);
        assert!((r.x0 - 0.5).abs() < 1e-6);
        assert!((r.y0 - 0.0).abs() < 1e-6);
    }

    #[test]
    fn crop_rect_rejects_invalid_values() {
        assert!(compute_crop_rect(0, 1080, AspectRatio::Auto, &CropConfig::default()).is_err());
        assert!(
            compute_crop_rect(
                1920,
                1080,
                AspectRatio::Auto,
                &CropConfig {
                    zoom: 0.5,
                    pan_x: 0.0,
                    pan_y: 0.0,
                }
            )
            .is_err()
        );
        assert!(
            compute_crop_rect(
                1920,
                1080,
                AspectRatio::Auto,
                &CropConfig {
                    zoom: f32::NAN,
                    pan_x: 0.0,
                    pan_y: 0.0,
                }
            )
            .is_err()
        );
    }

    #[test]
    fn crop_and_resize_extracts_exact_subregion() {
        // 4x4 image where each pixel encodes (x, y)
        let mut src = vec![0u16; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let off = (y * 4 + x) * 4;
                src[off] = (x as u16) * 10000;
                src[off + 1] = (y as u16) * 10000;
                src[off + 2] = 0;
                src[off + 3] = 65535;
            }
        }
        // Bottom-right 2x2 quadrant: x in [2, 4), y in [2, 4)
        let crop = CropRect {
            x0: 0.5,
            y0: 0.5,
            width: 0.5,
            height: 0.5,
        };
        let mut dst = Vec::new();
        crop_and_resize_rgba16(&src, 4, 4, crop, &mut dst, 2, 2).unwrap();
        assert_eq!(dst[0], 20000);
        assert_eq!(dst[1], 20000);
        assert_eq!(dst[4], 30000);
        assert_eq!(dst[5], 20000);
        assert_eq!(dst[8], 20000);
        assert_eq!(dst[9], 30000);
        assert_eq!(dst[12], 30000);
        assert_eq!(dst[13], 30000);
    }
}
