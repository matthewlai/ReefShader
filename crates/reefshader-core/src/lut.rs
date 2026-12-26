use std::path::Path;

use crate::config::{BuiltinLut, LutSource};
use crate::error::{ReefShaderError, Result};

const BUNDLED_DJI_DLOGM_CUBE: &str =
    include_str!("../../../data/luts/DLOGM_REC709_65_CUBE_ZRG_V1.cube");

/// A parsed Adobe/Resolve `.cube` 3D LUT stored in R-fastest order (`idx = b*N*N + g*N + r`).
#[derive(Debug, Clone)]
pub struct Lut3D {
    pub title: Option<String>,
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// `size^3` entries packed as `[r, g, b, 0.0]` for direct GPU storage buffer upload.
    pub table: Vec<[f32; 4]>,
}

impl Lut3D {
    pub fn load_cube(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::parse_cube(&text, path)
    }

    pub(crate) fn load_builtin(builtin: BuiltinLut) -> Result<Self> {
        match builtin {
            BuiltinLut::DjiDLogM => Self::parse_cube(
                BUNDLED_DJI_DLOGM_CUBE,
                Path::new("builtin://DLOGM_REC709_65_CUBE_ZRG_V1.cube"),
            ),
        }
    }

    pub(crate) fn load_source(source: &LutSource) -> Result<Self> {
        match source {
            LutSource::Builtin(b) => Self::load_builtin(*b),
            LutSource::Custom(path) => Self::load_cube(path),
        }
    }

    pub fn parse_cube(text: &str, path: &Path) -> Result<Self> {
        let mut title: Option<String> = None;
        let mut size: Option<u32> = None;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut table: Vec<[f32; 4]> = Vec::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }

            if let Some(rest) = line.strip_prefix("TITLE") {
                let t = rest.trim().trim_matches('"').trim();
                if !t.is_empty() {
                    title = Some(t.to_string());
                }
                continue;
            }
            if line.starts_with("LUT_1D_SIZE") {
                return Err(ReefShaderError::Message(format!(
                    "{}:{line_no}: 1D .cube LUTs are not supported; expected LUT_3D_SIZE",
                    path.display()
                )));
            }
            if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
                let n: u32 = rest.trim().parse().map_err(|_| {
                    ReefShaderError::Message(format!(
                        "{}:{line_no}: invalid LUT_3D_SIZE '{}'",
                        path.display(),
                        rest.trim()
                    ))
                })?;
                if n < 2 || n > 256 {
                    return Err(ReefShaderError::Message(format!(
                        "{}:{line_no}: LUT_3D_SIZE {n} out of supported range [2, 256]",
                        path.display()
                    )));
                }
                size = Some(n);
                table.reserve((n as usize).pow(3));
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MIN") {
                domain_min = parse_rgb_triple(rest, path, line_no)?;
                continue;
            }
            if let Some(rest) = line.strip_prefix("DOMAIN_MAX") {
                domain_max = parse_rgb_triple(rest, path, line_no)?;
                continue;
            }
            // Ignore optional metadata keywords like LUT_3D_INPUT_RANGE if present.
            if line
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            {
                continue;
            }

            let rgb = parse_rgb_triple(line, path, line_no)?;
            table.push([rgb[0], rgb[1], rgb[2], 0.0]);
        }

        let size = size.ok_or_else(|| {
            ReefShaderError::Message(format!(
                "{}: missing LUT_3D_SIZE declaration",
                path.display()
            ))
        })?;
        for c in 0..3 {
            if !domain_min[c].is_finite()
                || !domain_max[c].is_finite()
                || domain_max[c] <= domain_min[c]
            {
                return Err(ReefShaderError::Message(format!(
                    "{}: invalid DOMAIN_MIN/DOMAIN_MAX on channel {c} ({}..{})",
                    path.display(),
                    domain_min[c],
                    domain_max[c]
                )));
            }
        }
        let expected = (size as usize).pow(3);
        if table.len() != expected {
            return Err(ReefShaderError::Message(format!(
                "{}: expected {expected} RGB entries for LUT_3D_SIZE {size}, found {}",
                path.display(),
                table.len()
            )));
        }

        Ok(Self {
            title,
            size,
            domain_min,
            domain_max,
            table,
        })
    }

    /// Sample the 3D LUT with trilinear interpolation.
    #[inline]
    pub fn sample(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size as usize;
        let max_idx = (n - 1) as f32;

        let mut coords = [0.0f32; 3];
        for c in 0..3 {
            let norm =
                ((rgb[c] - self.domain_min[c]) / (self.domain_max[c] - self.domain_min[c]))
                    .clamp(0.0, 1.0);
            coords[c] = norm * max_idx;
        }

        let r0 = (coords[0].floor() as usize).min(n - 1);
        let g0 = (coords[1].floor() as usize).min(n - 1);
        let b0 = (coords[2].floor() as usize).min(n - 1);
        let r1 = (r0 + 1).min(n - 1);
        let g1 = (g0 + 1).min(n - 1);
        let b1 = (b0 + 1).min(n - 1);

        let fr = coords[0] - r0 as f32;
        let fg = coords[1] - g0 as f32;
        let fb = coords[2] - b0 as f32;

        let at = |r: usize, g: usize, b: usize| -> [f32; 4] {
            self.table[(b * n + g) * n + r]
        };

        let c000 = at(r0, g0, b0);
        let c100 = at(r1, g0, b0);
        let c010 = at(r0, g1, b0);
        let c110 = at(r1, g1, b0);
        let c001 = at(r0, g0, b1);
        let c101 = at(r1, g0, b1);
        let c011 = at(r0, g1, b1);
        let c111 = at(r1, g1, b1);

        let mut out = [0.0f32; 3];
        for ch in 0..3 {
            let c00 = c000[ch] + (c100[ch] - c000[ch]) * fr;
            let c10 = c010[ch] + (c110[ch] - c010[ch]) * fr;
            let c01 = c001[ch] + (c101[ch] - c001[ch]) * fr;
            let c11 = c011[ch] + (c111[ch] - c011[ch]) * fr;
            let c0 = c00 + (c10 - c00) * fg;
            let c1 = c01 + (c11 - c01) * fg;
            out[ch] = (c0 + (c1 - c0) * fb).clamp(0.0, 1.0);
        }
        out
    }
}

fn parse_rgb_triple(s: &str, path: &Path, line_no: usize) -> Result<[f32; 3]> {
    let mut iter = s.split_whitespace();
    let r_s = iter.next().ok_or_else(|| {
        ReefShaderError::Message(format!("{}:{line_no}: missing R value", path.display()))
    })?;
    let g_s = iter.next().ok_or_else(|| {
        ReefShaderError::Message(format!("{}:{line_no}: missing G value", path.display()))
    })?;
    let b_s = iter.next().ok_or_else(|| {
        ReefShaderError::Message(format!("{}:{line_no}: missing B value", path.display()))
    })?;
    let r: f32 = r_s.parse().map_err(|_| {
        ReefShaderError::Message(format!("{}:{line_no}: invalid float '{r_s}'", path.display()))
    })?;
    let g: f32 = g_s.parse().map_err(|_| {
        ReefShaderError::Message(format!("{}:{line_no}: invalid float '{g_s}'", path.display()))
    })?;
    let b: f32 = b_s.parse().map_err(|_| {
        ReefShaderError::Message(format!("{}:{line_no}: invalid float '{b_s}'", path.display()))
    })?;
    if !r.is_finite() || !g.is_finite() || !b.is_finite() {
        return Err(ReefShaderError::Message(format!(
            "{}:{line_no}: non-finite LUT value",
            path.display()
        )));
    }
    Ok([r, g, b])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_sample_cube_lut() {
        // 2x2x2 LUT that swaps R and B channels.
        let cube = "\
# Comment
TITLE \"Swap RB\"
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
0.0 0.0 0.0
0.0 0.0 1.0
0.0 1.0 0.0
0.0 1.0 1.0
1.0 0.0 0.0
1.0 0.0 1.0
1.0 1.0 0.0
1.0 1.0 1.0
";
        let lut = Lut3D::parse_cube(cube, Path::new("swap.cube")).unwrap();
        assert_eq!(lut.title.as_deref(), Some("Swap RB"));
        assert_eq!(lut.size, 2);

        let s = lut.sample([0.2, 0.5, 0.8]);
        assert!((s[0] - 0.8).abs() < 1e-5);
        assert!((s[1] - 0.5).abs() < 1e-5);
        assert!((s[2] - 0.2).abs() < 1e-5);
    }

    #[test]
    fn parse_cube_fails_early_on_bad_size_or_count() {
        assert!(Lut3D::parse_cube("LUT_1D_SIZE 16\n", Path::new("a.cube")).is_err());
        assert!(Lut3D::parse_cube("LUT_3D_SIZE 2\n0.0 0.0 0.0\n", Path::new("b.cube")).is_err());
    }

    #[test]
    fn load_zeb_dlogm_to_rec709_lut() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/luts/DLOGM_REC709_65_CUBE_ZRG_V1.cube");
        if !path.is_file() {
            return;
        }
        let lut = Lut3D::load_cube(&path).expect("Zeb's 65-cube D-Log M LUT should parse cleanly");
        assert_eq!(lut.size, 65);
        assert_eq!(lut.table.len(), 65 * 65 * 65);
        let black = lut.sample([0.0, 0.0, 0.0]);
        let white = lut.sample([1.0, 1.0, 1.0]);
        assert!(black[0] <= 0.01 && black[1] <= 0.01 && black[2] <= 0.01);
        assert!(white[0] >= 0.95 && white[1] >= 0.95 && white[2] >= 0.95);
    }

    #[test]
    fn load_builtin_dji_dlogm_lut() {
        let lut = Lut3D::load_builtin(BuiltinLut::DjiDLogM).unwrap();
        assert_eq!(lut.size, 65);
        assert_eq!(lut.table.len(), 65 * 65 * 65);
    }
}
