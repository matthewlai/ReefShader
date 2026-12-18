use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessingConfig {
    pub scaling: ScalingConfig,
    pub gamma: GammaConfig,
    pub colour_norm: ColourNormConfig,
    pub gyroflow: GyroflowConfig,
    pub output: OutputConfig,
    pub encode: EncodeConfig,
    pub force_cpu: bool,
}

impl Default for ProcessingConfig {
    fn default() -> Self {
        Self {
            scaling: ScalingConfig::default(),
            gamma: GammaConfig::default(),
            colour_norm: ColourNormConfig::default(),
            gyroflow: GyroflowConfig::default(),
            output: OutputConfig::default(),
            encode: EncodeConfig::default(),
            force_cpu: false,
        }
    }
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
            gamma: 1.25,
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
            max_gain: 3.0,
            temporal_smoothing: 0.95,
            downsample_win: 4,
            quantile_low: 0.0005,
            quantile_high: 0.995,
            blackpoint: 0.1,
            whitepoint: 0.9,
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
        assert!((cfg.colour_norm.max_gain - 3.0).abs() < 1e-6);
        assert!((cfg.gamma.gamma - 1.25).abs() < 1e-6);
        assert!((cfg.gyroflow.smoothness - 0.7).abs() < 1e-6);
        assert_eq!(cfg.encode.bitrate_mbps, 20);
        assert!(cfg.encode.codec.is_none());
    }
}
