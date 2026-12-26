use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessingConfig {
    pub scaling: ScalingConfig,
    #[serde(default)]
    pub crop: CropConfig,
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
            crop: CropConfig::default(),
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

/// Concrete input colour profile of a video clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ColourProfile {
    /// Standard Rec.709 input.
    #[default]
    Rec709,
    /// DJI D-Log M.
    DjiDLogM,
    /// User-specified `.cube` 3D LUT file.
    CustomLut,
}

impl ColourProfile {
    pub const ALL: &'static [Self] = &[Self::Rec709, Self::DjiDLogM, Self::CustomLut];

    pub fn label(self) -> &'static str {
        match self {
            Self::Rec709 => "Rec.709",
            Self::DjiDLogM => "DJI D-Log M",
            Self::CustomLut => "Custom LUT (→Rec.709)",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Rec709 => "No input LUT applied (standard Rec.709).",
            Self::DjiDLogM => "Applies bundled DJI D-Log M → Rec.709 LUT.",
            Self::CustomLut => "Applies a user-specified .cube 3D LUT. Output treated as Rec.709.",
        }
    }
}

/// User-selected input colour configuration (either auto-detect or an explicit `ColourProfile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum InputColourConfig {
    /// Automatically detect the camera colour profile (e.g. DJI D-Log M; else Rec.709).
    #[default]
    Auto,
    /// Explicitly use a specific `ColourProfile`.
    Explicit(ColourProfile),
}

impl InputColourConfig {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Explicit(profile) => profile.label(),
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "rec709" | "rec.709" | "bt709" | "none" => Ok(Self::Explicit(ColourProfile::Rec709)),
            "dji" | "dji-dlog-m" | "dlog-m" | "dlogm" => {
                Ok(Self::Explicit(ColourProfile::DjiDLogM))
            }
            "custom" => Ok(Self::Explicit(ColourProfile::CustomLut)),
            other => Err(format!(
                "Unknown colour profile '{other}'. Supported: auto, rec709, dji-dlog-m, custom"
            )),
        }
    }
}

/// Internal bundled camera-to-Rec.709 3D LUT identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum BuiltinLut {
    DjiDLogM,
}

/// Internal LUT source (bundled or user-supplied `.cube` file).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum LutSource {
    Builtin(BuiltinLut),
    Custom(PathBuf),
}

/// Internal strategy for mapping an input video's colour profile into linear Rec.709 light.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum LinearMapping {
    /// Input is already Rec.709; apply Rec.709 EOTF linearization only.
    Rec709Linearize,
    /// Apply a 3D LUT to convert to Rec.709, then apply Rec.709 EOTF linearization.
    LutThenRec709Linearize(LutSource),
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LutConfig {
    #[serde(default)]
    pub profile: InputColourConfig,
    /// Path to an Adobe/Resolve `.cube` 3D LUT file (used when `profile == InputColourConfig::Explicit(ColourProfile::CustomLut)`).
    pub custom_path: Option<PathBuf>,
}

impl LutConfig {
    /// Resolves how the input colour profile should be mapped to linear light.
    pub(crate) fn resolve_mapping(
        &self,
        detected: Option<ColourProfile>,
    ) -> std::result::Result<LinearMapping, String> {
        let effective = match self.profile {
            InputColourConfig::Auto => detected.unwrap_or(ColourProfile::Rec709),
            InputColourConfig::Explicit(profile) => profile,
        };
        match effective {
            ColourProfile::Rec709 => Ok(LinearMapping::Rec709Linearize),
            ColourProfile::DjiDLogM => Ok(LinearMapping::LutThenRec709Linearize(
                LutSource::Builtin(BuiltinLut::DjiDLogM),
            )),
            ColourProfile::CustomLut => {
                let path = self.custom_path.as_ref().ok_or_else(|| {
                    "Custom colour profile is selected, but no .cube LUT file was specified"
                        .to_string()
                })?;
                if path.as_os_str().is_empty() {
                    return Err(
                        "Custom colour profile is selected, but no .cube LUT file was specified"
                            .to_string(),
                    );
                }
                Ok(LinearMapping::LutThenRec709Linearize(LutSource::Custom(
                    path.clone(),
                )))
            }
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
            gamma: 1.0,
        }
    }
}

/// Minimum automatic red white-balance multiplier (green WB is fixed at 1.0).
pub const AUTO_WB_R_MIN: f32 = 0.95;
/// Minimum automatic blue white-balance multiplier (green WB is fixed at 1.0).
pub const AUTO_WB_B_MIN: f32 = 0.88;
/// Maximum automatic blue white-balance multiplier (green WB is fixed at 1.0).
pub const AUTO_WB_B_MAX: f32 = 1.08;

/// Fixed 3-stage colour parameters (white balance with green fixed at 1.0, plus luminance levels),
/// using the exact same pipeline and valid ranges as automatic adjustment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedColourNorm {
    /// Red white-balance multiplier (green WB is fixed at 1.0).
    pub wb_r: f32,
    /// Blue white-balance multiplier (green WB is fixed at 1.0).
    pub wb_b: f32,
    /// Post-WB luminance black level in Rec.709 space `[0.0, 1.0)`.
    pub luma_min: f32,
    /// Post-WB luminance white level in Rec.709 space `(luma_min, 1.0]`.
    pub luma_max: f32,
}

impl Default for FixedColourNorm {
    fn default() -> Self {
        Self {
            wb_r: 1.0,
            wb_b: 1.0,
            luma_min: 0.0,
            luma_max: 1.0,
        }
    }
}

fn default_dehaze() -> f32 {
    0.50
}

fn default_highlight_rolloff() -> f32 {
    0.78
}

fn default_max_channel_ratio() -> f32 {
    1.70
}

/// Colour normalisation algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ColourNormMethod {
    /// Ancuti et al. (2018) red/blue channel compensation + Gray-World WB + multi-scale fusion.
    #[default]
    Ancuti,
    /// Linear-light UDCP backscatter dehaze + multiplicative white balance + luminance exposure.
    Udcp,
}

impl ColourNormMethod {
    pub const ALL: &'static [Self] = &[Self::Ancuti, Self::Udcp];

    pub fn label(self) -> &'static str {
        match self {
            Self::Udcp => "UDCP (Linear)",
            Self::Ancuti => "Ancuti (2018 Fusion)",
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "udcp" | "dcp" | "linear" => Ok(Self::Udcp),
            "ancuti" | "fusion" => Ok(Self::Ancuti),
            other => Err(format!(
                "Unknown colour method '{other}'. Supported: udcp, ancuti"
            )),
        }
    }
}

/// Parameters for Ancuti et al. (2018) *Color Balance and Fusion for Underwater Image Enhancement*.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AncutiConfig {
    /// Red/blue channel compensation factor `alpha` (paper default: `1.0`).
    pub compensation: f32,
    /// Gamma exponent for the first fusion input (global contrast; default `1.8`).
    pub gamma_contrast: f32,
    /// Unsharp-mask sharpening weight for the second fusion input (local detail; default `1.0`).
    pub sharpen_strength: f32,
    /// Number of multi-scale pyramid levels (`2..=6`; default `5`).
    pub pyramid_levels: u32,
}

impl Default for AncutiConfig {
    fn default() -> Self {
        Self {
            compensation: 0.60,
            gamma_contrast: 1.65,
            sharpen_strength: 0.85,
            pyramid_levels: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColourNormConfig {
    pub enabled: bool,
    #[serde(default)]
    pub method: ColourNormMethod,
    #[serde(default)]
    pub ancuti: AncutiConfig,
    pub max_gain: f32,
    /// EMA smoothing factor in [0.0, 1.0): 0.0 = no smoothing, 0.95 = strong smoothing.
    pub temporal_smoothing: f32,
    pub downsample_win: u32,
    pub quantile_low: f32,
    pub quantile_high: f32,
    /// Linear-light Underwater Dark Channel Prior (UDCP) backscatter dehaze strength in [0.0, 1.0].
    #[serde(default = "default_dehaze")]
    pub dehaze: f32,
    /// Linear-light filmic highlight shoulder knee in (0.0, 1.0]; 1.0 = hard clip.
    #[serde(default = "default_highlight_rolloff")]
    pub highlight_rolloff: f32,
    /// Maximum allowed red-to-green white-balance gain multiplier.
    #[serde(default = "default_max_channel_ratio")]
    pub max_channel_ratio: f32,
    /// Optional fixed per-channel offsets and gains (bypasses automatic analysis).
    #[serde(default)]
    pub fixed: Option<FixedColourNorm>,
}

impl ColourNormConfig {
    /// Maximum automatic red white-balance multiplier (green WB is fixed at 1.0).
    pub fn auto_wb_r_max(&self) -> f32 {
        let cap = if self.max_channel_ratio.is_finite() && self.max_channel_ratio >= 1.0 {
            self.max_channel_ratio.min(self.max_gain)
        } else {
            self.max_gain
        };
        cap.max(AUTO_WB_R_MIN)
    }
}

impl Default for ColourNormConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            method: ColourNormMethod::default(),
            ancuti: AncutiConfig::default(),
            max_gain: 3.0,
            temporal_smoothing: 0.95,
            downsample_win: 4,
            quantile_low: 0.006,
            quantile_high: 0.982,
            dehaze: default_dehaze(),
            highlight_rolloff: default_highlight_rolloff(),
            max_channel_ratio: default_max_channel_ratio(),
            fixed: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GyroflowConfig {
    pub enabled: bool,
    /// Index of refraction relative to air (1.33 for water, 1.0 for air / disabled).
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
            light_refraction_coefficient: 1.33,
            smoothness: 0.7,
            adaptive_zoom: 4.0,
            horizon_lock: None,
            lens_profile: None,
        }
    }
}

/// Target export aspect ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum AspectRatio {
    /// Preserve the input video's aspect ratio.
    #[default]
    Auto,
    /// 16:9 widescreen.
    Ratio16x9,
    /// 4:3 standard.
    Ratio4x3,
}

impl AspectRatio {
    pub const ALL: &'static [Self] = &[Self::Auto, Self::Ratio16x9, Self::Ratio4x3];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (Same as Input)",
            Self::Ratio16x9 => "16:9",
            Self::Ratio4x3 => "4:3",
        }
    }

    pub fn ratio(self) -> Option<f64> {
        match self {
            Self::Auto => None,
            Self::Ratio16x9 => Some(16.0 / 9.0),
            Self::Ratio4x3 => Some(4.0 / 3.0),
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "16:9" | "16x9" => Ok(Self::Ratio16x9),
            "4:3" | "4x3" => Ok(Self::Ratio4x3),
            other => Err(format!(
                "Unknown aspect ratio '{other}'. Supported: auto, 16:9, 4:3"
            )),
        }
    }
}

pub const MAX_CROP_ZOOM: f32 = 8.0;

/// Per-clip crop framing defined by zoom factor and normalized center offset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CropConfig {
    /// Linear zoom factor (`>= 1.0`; `1.0` = largest crop matching the target aspect ratio).
    pub zoom: f32,
    /// Horizontal offset of crop center from source center in normalized source coordinates (`[-0.5, 0.5]`).
    pub pan_x: f32,
    /// Vertical offset of crop center from source center in normalized source coordinates (`[-0.5, 0.5]`).
    pub pan_y: f32,
}

impl Default for CropConfig {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
        }
    }
}

impl CropConfig {
    pub fn is_default(self) -> bool {
        (self.zoom - 1.0).abs() < 1e-4
            && self.pan_x.abs() < 1e-4
            && self.pan_y.abs() < 1e-4
    }

    pub fn validate(self) -> crate::error::Result<()> {
        if !self.zoom.is_finite() || self.zoom < 1.0 || self.zoom > MAX_CROP_ZOOM {
            return Err(crate::error::ReefShaderError::Message(format!(
                "crop.zoom must be finite and in [1.0, {MAX_CROP_ZOOM}], got {}",
                self.zoom
            )));
        }
        if !self.pan_x.is_finite() || !(-0.5..=0.5).contains(&self.pan_x) {
            return Err(crate::error::ReefShaderError::Message(format!(
                "crop.pan_x must be finite and in [-0.5, 0.5], got {}",
                self.pan_x
            )));
        }
        if !self.pan_y.is_finite() || !(-0.5..=0.5).contains(&self.pan_y) {
            return Err(crate::error::ReefShaderError::Message(format!(
                "crop.pan_y must be finite and in [-0.5, 0.5], got {}",
                self.pan_y
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputConfig {
    pub side_by_side: bool,
    #[serde(default)]
    pub aspect_ratio: AspectRatio,
}

/// Rate control mode for video encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum RateControlMode {
    /// Target average bitrate in Mbps.
    #[default]
    Bitrate,
    /// Constant/iso-quality mode (encoder-specific scale: CRF, CQ, ICQ, QP, or VideoToolbox q).
    Quality,
}

impl RateControlMode {
    pub const ALL: &'static [Self] = &[Self::Bitrate, Self::Quality];

    pub fn label(self) -> &'static str {
        match self {
            Self::Bitrate => "Bitrate",
            Self::Quality => "Quality",
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bitrate" | "abr" | "cbr" => Ok(Self::Bitrate),
            "quality" | "crf" | "cq" | "qp" | "icq" | "q" => Ok(Self::Quality),
            other => Err(format!(
                "Unknown rate control mode '{other}'. Supported: bitrate, quality"
            )),
        }
    }
}

/// Quality scale specification for a specific FFmpeg video encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderQualitySpec {
    /// Short parameter label shown in the UI (e.g. `"Quality"`, `"CRF"`, `"CQ"`, `"ICQ"`, `"QP"`).
    pub param_label: &'static str,
    /// Inclusive minimum value for this encoder's quality scale.
    pub min: u32,
    /// Inclusive maximum value for this encoder's quality scale.
    pub max: u32,
    /// Recommended starting value for underwater video.
    pub default: u32,
    /// `true` if higher values mean higher quality (VideoToolbox), `false` if lower means higher quality.
    pub higher_is_better: bool,
}

/// Returns the iso-quality parameter specification for a known FFmpeg encoder name.
pub fn encoder_quality_spec(encoder_name: &str) -> Option<EncoderQualitySpec> {
    match encoder_name {
        "hevc_videotoolbox" | "h264_videotoolbox" => Some(EncoderQualitySpec {
            param_label: "Quality",
            min: 1,
            max: 100,
            default: 65,
            higher_is_better: true,
        }),
        "hevc_nvenc" => Some(EncoderQualitySpec {
            param_label: "CQ",
            min: 1,
            max: 51,
            default: 24,
            higher_is_better: false,
        }),
        "h264_nvenc" => Some(EncoderQualitySpec {
            param_label: "CQ",
            min: 1,
            max: 51,
            default: 20,
            higher_is_better: false,
        }),
        "hevc_vaapi" => Some(EncoderQualitySpec {
            param_label: "QP",
            min: 1,
            max: 51,
            default: 25,
            higher_is_better: false,
        }),
        "h264_vaapi" => Some(EncoderQualitySpec {
            param_label: "QP",
            min: 1,
            max: 51,
            default: 22,
            higher_is_better: false,
        }),
        "hevc_qsv" => Some(EncoderQualitySpec {
            param_label: "ICQ",
            min: 1,
            max: 51,
            default: 25,
            higher_is_better: false,
        }),
        "h264_qsv" => Some(EncoderQualitySpec {
            param_label: "ICQ",
            min: 1,
            max: 51,
            default: 23,
            higher_is_better: false,
        }),
        "libx265" => Some(EncoderQualitySpec {
            param_label: "CRF",
            min: 0,
            max: 51,
            default: 24,
            higher_is_better: false,
        }),
        "libx264" => Some(EncoderQualitySpec {
            param_label: "CRF",
            min: 0,
            max: 51,
            default: 20,
            higher_is_better: false,
        }),
        _ => None,
    }
}

/// Output bit depth for video encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum OutputBitDepth {
    /// Standard 8-bit output (`yuv420p`). Broadest playback compatibility.
    #[default]
    Bit8,
    /// 10-bit output (`p010le` for hardware encoders, `yuv420p10le` for software encoders).
    /// Reduces banding in underwater gradients; best paired with HEVC.
    Bit10,
}

impl OutputBitDepth {
    pub const ALL: &'static [Self] = &[Self::Bit8, Self::Bit10];

    pub fn label(self) -> &'static str {
        match self {
            Self::Bit8 => "8-bit",
            Self::Bit10 => "10-bit",
        }
    }

    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "8" | "8bit" | "8-bit" => Ok(Self::Bit8),
            "10" | "10bit" | "10-bit" => Ok(Self::Bit10),
            other => Err(format!(
                "Unknown bit depth '{other}'. Supported: 8, 10"
            )),
        }
    }
}

/// Returns `true` if `encoder_name` is an H.264 / AVC encoder.
pub fn is_h264_encoder(encoder_name: &str) -> bool {
    encoder_name.contains("264")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodeConfig {
    /// Optional explicit FFmpeg encoder name (e.g. `hevc_videotoolbox`, `libx265`, `libx264`).
    /// When `None`, ReefShader picks the best available encoder for the platform.
    pub codec: Option<String>,
    /// Output bit depth (8-bit or 10-bit).
    #[serde(default)]
    pub bit_depth: OutputBitDepth,
    /// Rate control mode: target bitrate (Mbps) or constant/iso-quality.
    #[serde(default)]
    pub rate_control: RateControlMode,
    pub bitrate_mbps: u32,
    /// Encoder-specific quality target used when `rate_control == RateControlMode::Quality`.
    /// When `None`, the selected encoder's recommended default quality is used.
    #[serde(default)]
    pub quality: Option<u32>,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self {
            codec: None,
            bit_depth: OutputBitDepth::Bit8,
            rate_control: RateControlMode::Bitrate,
            bitrate_mbps: 20,
            quality: None,
        }
    }
}

pub const DEFAULT_DIVE_OVERLAY_FORMAT: &str = "dive_site_name|depth|local_date,local_time";
pub const DEFAULT_DIVE_OVERLAY_FONT: &str = "Ubuntu (Bundled)";

fn default_dive_overlay_font_scale() -> f32 {
    1.1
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
        assert!((cfg.gyroflow.light_refraction_coefficient - 1.33).abs() < 1e-6);
        assert!((cfg.colour_norm.max_gain - 3.0).abs() < 1e-6);
        assert!((cfg.colour_norm.dehaze - 0.50).abs() < 1e-6);
        assert!((cfg.colour_norm.highlight_rolloff - 0.78).abs() < 1e-6);
        assert!((cfg.colour_norm.max_channel_ratio - 1.70).abs() < 1e-6);
        assert!((cfg.colour_norm.quantile_high - 0.982).abs() < 1e-6);
        assert_eq!(cfg.colour_norm.method, ColourNormMethod::Ancuti);
        assert!((cfg.gamma.gamma - 1.0).abs() < 1e-6);
        assert!((cfg.gyroflow.smoothness - 0.7).abs() < 1e-6);
        assert_eq!(cfg.encode.bitrate_mbps, 20);
        assert!(cfg.encode.codec.is_none());
    }
}
