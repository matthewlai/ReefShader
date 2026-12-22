use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessingConfig {
    pub scaling: ScalingConfig,
    #[serde(default)]
    pub lut: LutConfig,
    pub gamma: GammaConfig,
    pub colour_norm: ColourNormConfig,
    pub gyroflow: GyroflowConfig,
    pub output: OutputConfig,
    pub encode: EncodeConfig,
    #[serde(default)]
    pub dive_overlay: DiveOverlayConfig,
    pub force_cpu: bool,
}

impl Default for ProcessingConfig {
    fn default() -> Self {
        Self {
            scaling: ScalingConfig::default(),
            lut: LutConfig::default(),
            gamma: GammaConfig::default(),
            colour_norm: ColourNormConfig::default(),
            gyroflow: GyroflowConfig::default(),
            output: OutputConfig::default(),
            encode: EncodeConfig::default(),
            dive_overlay: DiveOverlayConfig::default(),
            force_cpu: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LutConfig {
    pub enabled: bool,
    /// Path to an Adobe/Resolve `.cube` 3D LUT file applied as the first colour stage.
    pub path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScalingConfig {
    pub enabled: bool,
    /// Target output width in pixels (`None` preserves source resolution).
    pub width: Option<u32>,
}

impl Default for ScalingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            width: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GammaConfig {
    pub enabled: bool,
    pub gamma: f32,
}

impl Default for GammaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            gamma: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedColourNorm {
    pub mins: [f32; 3],
    pub maxs: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColourNormConfig {
    pub enabled: bool,
    pub max_gain: f32,
    /// EMA smoothing factor in [0.0, 1.0): 0.0 = no smoothing, 0.95 = strong smoothing.
    pub temporal_smoothing: f32,
    pub downsample_win: u32,
    pub quantile_low: f32,
    pub quantile_high: f32,
    pub blackpoint: f32,
    pub whitepoint: f32,
    /// Optional fixed per-channel offsets and gains (bypasses automatic histogram analysis).
    #[serde(default)]
    pub fixed: Option<FixedColourNorm>,
}

impl Default for ColourNormConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_gain: 10.0,
            temporal_smoothing: 0.95,
            downsample_win: 4,
            quantile_low: 0.0005,
            quantile_high: 0.995,
            blackpoint: 0.0,
            whitepoint: 1.0,
            fixed: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GyroflowConfig {
    pub enabled: bool,
    pub underwater: bool,
    /// Index of refraction relative to air (1.33 for water, 1.0 for air).
    pub light_refraction_coefficient: f64,
    /// Smoothing strength (0.0 = minimal, 1.0 = maximum; default 0.7).
    pub smoothness: f64,
    /// Dynamic zoom window in seconds (0.0 = static zoom, < 0.0 = disabled; default 4.0).
    pub adaptive_zoom: f64,
    /// Optional horizon lock amount in percent (0.0..=100.0; `None` = disabled).
    pub horizon_lock: Option<f64>,
    /// Optional path to a custom Gyroflow lens profile JSON (overrides auto-detection).
    pub lens_profile: Option<PathBuf>,
}

impl Default for GyroflowConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            underwater: true,
            light_refraction_coefficient: 1.33,
            smoothness: 0.7,
            adaptive_zoom: 4.0,
            horizon_lock: None,
            lens_profile: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputConfig {
    pub side_by_side: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodeConfig {
    /// Optional explicit FFmpeg encoder name (e.g. `hevc_videotoolbox`, `libx265`, `libx264`).
    /// When `None`, ReefShader picks the best available encoder for the platform.
    pub codec: Option<String>,
    pub bitrate_mbps: u32,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            codec: None,
            bitrate_mbps: 20,
        }
    }
}

pub const DEFAULT_DIVE_OVERLAY_FORMAT: &str = "dive_site_name,depth|local_time";
pub const DEFAULT_DIVE_OVERLAY_FONT: &str = "Ubuntu (Bundled)";

fn default_dive_overlay_font_scale() -> f32 {
    1.0
}

fn default_dive_overlay_font_family() -> String {
    DEFAULT_DIVE_OVERLAY_FONT.to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OverlayFontWeight {
    Thin,
    Light,
    Regular,
    Medium,
    SemiBold,
    Bold,
    ExtraBold,
}

impl Default for OverlayFontWeight {
    fn default() -> Self {
        Self::Light
    }
}

impl OverlayFontWeight {
    pub const ALL: &'static [Self] = &[
        Self::Thin,
        Self::Light,
        Self::Regular,
        Self::Medium,
        Self::SemiBold,
        Self::Bold,
        Self::ExtraBold,
    ];

    pub fn numeric(self) -> u16 {
        match self {
            Self::Thin => 100,
            Self::Light => 300,
            Self::Regular => 400,
            Self::Medium => 500,
            Self::SemiBold => 600,
            Self::Bold => 700,
            Self::ExtraBold => 800,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Thin => "Thin",
            Self::Light => "Light",
            Self::Regular => "Regular",
            Self::Medium => "Medium",
            Self::SemiBold => "SemiBold",
            Self::Bold => "Bold",
            Self::ExtraBold => "ExtraBold",
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "thin" | "100" => Ok(Self::Thin),
            "light" | "300" => Ok(Self::Light),
            "regular" | "normal" | "400" => Ok(Self::Regular),
            "medium" | "500" => Ok(Self::Medium),
            "semibold" | "semi-bold" | "demibold" | "600" => Ok(Self::SemiBold),
            "bold" | "700" => Ok(Self::Bold),
            "extrabold" | "extra-bold" | "heavy" | "800" => Ok(Self::ExtraBold),
            other => Err(format!(
                "Unknown font weight '{other}'. Supported: thin, light, regular, medium, semibold, bold, extrabold"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiveOverlayConfig {
    pub enabled: bool,
    /// Path to a checked-out Subsurface Git dive log directory.
    pub dive_log_dir: Option<PathBuf>,
    /// Comma-separated fields per line, lines separated by `|`.
    /// Supported fields: `dive_site_name`, `depth`, `local_date`, `local_time`.
    pub format: String,
    /// Font family name (bundled or installed system font).
    #[serde(default = "default_dive_overlay_font_family")]
    pub font_family: String,
    /// Relative font size multiplier (`1.0` = default, scales proportionally with frame height).
    #[serde(default = "default_dive_overlay_font_scale")]
    pub font_scale: f32,
    /// Desired font weight.
    #[serde(default)]
    pub font_weight: OverlayFontWeight,
    /// UTC offset in minutes of timestamps stored by the dive computer in Subsurface.
    pub computer_tz_offset_mins: i32,
    /// UTC offset in minutes of the video's `creation_time` clock.
    pub camera_tz_offset_mins: i32,
    /// UTC offset in minutes used to format `local_time` on the overlay.
    pub display_tz_offset_mins: i32,
    /// Fine clock-drift offset in seconds added when matching the video to a dive.
    pub clock_offset_secs: f64,
}

impl Default for DiveOverlayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            dive_log_dir: None,
            format: DEFAULT_DIVE_OVERLAY_FORMAT.to_string(),
            font_family: default_dive_overlay_font_family(),
            font_scale: default_dive_overlay_font_scale(),
            font_weight: OverlayFontWeight::default(),
            computer_tz_offset_mins: 0,
            camera_tz_offset_mins: 0,
            display_tz_offset_mins: 0,
            clock_offset_secs: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_matches_underwater_defaults() {
        let cfg = ProcessingConfig::default();
        assert!(cfg.colour_norm.enabled);
        assert!(cfg.gamma.enabled);
        assert!(cfg.gyroflow.enabled);
        assert!(cfg.gyroflow.underwater);
        assert!((cfg.gyroflow.light_refraction_coefficient - 1.33).abs() < 1e-6);
        assert!((cfg.colour_norm.max_gain - 10.0).abs() < 1e-6);
        assert!((cfg.colour_norm.blackpoint - 0.0).abs() < 1e-6);
        assert!((cfg.colour_norm.whitepoint - 1.0).abs() < 1e-6);
        assert!((cfg.gamma.gamma - 1.0).abs() < 1e-6);
        assert!((cfg.gyroflow.smoothness - 0.7).abs() < 1e-6);
        assert_eq!(cfg.encode.bitrate_mbps, 20);
        assert!(cfg.encode.codec.is_none());
    }
}
