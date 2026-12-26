use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use reefshader_core::config::{
    AspectRatio, ColourNormMethod, ColourProfile, DEFAULT_DIVE_OVERLAY_FONT,
    DEFAULT_DIVE_OVERLAY_FORMAT, InputColourConfig, OutputBitDepth, OverlayFontWeight,
    ProcessingConfig, RateControlMode, is_h264_encoder,
};
use reefshader_core::overlay::parse_tz_offset_mins;

#[derive(Debug, Parser)]
#[command(
    name = "reefshader",
    version,
    about = "Underwater diving video colour correction and refraction-aware stabilization"
)]
struct Cli {
    /// Input video file
    #[arg(short, long)]
    input: PathBuf,

    /// Output video file
    #[arg(short, long)]
    output: PathBuf,

    /// Optional output width (preserves target aspect ratio; omitted keeps source resolution)
    #[arg(long)]
    width: Option<u32>,

    /// Output aspect ratio: auto (same as input), 16:9, or 4:3
    #[arg(long, default_value = "auto")]
    aspect_ratio: String,

    /// Crop zoom factor (>= 1.0)
    #[arg(long, default_value_t = 1.0)]
    crop_zoom: f32,

    /// Horizontal crop pan offset in [-0.5, 0.5]
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    crop_pan_x: f32,

    /// Vertical crop pan offset in [-0.5, 0.5]
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    crop_pan_y: f32,

    /// Input colour profile: auto, rec709, dji-dlog-m, or custom (with --lut)
    #[arg(long, default_value = "auto")]
    colour_profile: String,

    /// Custom .cube 3D LUT file applied as the first colour processing stage (implies --colour-profile custom)
    #[arg(long)]
    lut: Option<PathBuf>,

    /// Enable automatic colour normalisation
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
    colour_norm: bool,

    /// Colour normalisation method: ancuti or udcp
    #[arg(long, default_value = "ancuti")]
    colour_method: String,

    /// Ancuti (2018) red/blue channel compensation strength
    #[arg(long, default_value_t = 0.60)]
    ancuti_compensation: f32,

    /// Ancuti (2018) gamma contrast exponent for the first fusion input
    #[arg(long, default_value_t = 1.65)]
    ancuti_gamma: f32,

    /// Ancuti (2018) unsharp-mask sharpening strength for the second fusion input
    #[arg(long, default_value_t = 0.85)]
    ancuti_sharpen: f32,

    /// Ancuti (2018) multi-scale pyramid levels (1..=8)
    #[arg(long, default_value_t = 3)]
    ancuti_levels: u32,

    /// Maximum automatic luminance exposure gain
    #[arg(long, default_value_t = 3.0)]
    max_gain: f32,

    /// Backscatter dehaze strength in [0.0, 1.0] (0.0 = disabled)
    #[arg(long, default_value_t = 0.50)]
    dehaze: f32,

    /// Filmic highlight roll-off knee in (0.0, 1.0] (1.0 = hard clip)
    #[arg(long, default_value_t = 0.78)]
    highlight_rolloff: f32,

    /// Temporal smoothing factor in [0.0, 1.0)
    #[arg(long, default_value_t = 0.95)]
    temporal_smoothing: f32,

    /// Enable gamma correction
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
    enable_gamma: bool,

    /// Gamma exponent
    #[arg(long, default_value_t = 1.0)]
    gamma: f32,

    /// Enable Gyroflow stabilisation
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
    gyroflow: bool,

    /// Enable underwater index-of-refraction compensation
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
    underwater: bool,

    /// Water index of refraction for underwater lens correction
    #[arg(long, default_value_t = 1.33)]
    refraction: f64,

    /// Gyroflow smoothing strength (0.0 = minimal, 1.0 = maximum)
    #[arg(long, default_value_t = 0.7)]
    smoothness: f64,

    /// Dynamic zoom window in seconds (0.0 = static zoom, < 0.0 = disabled)
    #[arg(long, default_value_t = 4.0, allow_hyphen_values = true)]
    adaptive_zoom: f64,

    /// Optional horizon lock percentage (0.0..=100.0; omitted = disabled)
    #[arg(long)]
    horizon_lock: Option<f64>,

    /// Optional custom Gyroflow lens profile JSON (omitted = auto-detect from camera metadata)
    #[arg(long)]
    lens_profile: Option<PathBuf>,

    /// Render processed and original video side by side
    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true")]
    side_by_side: bool,

    /// Output video encoder name (e.g. hevc_videotoolbox, libx265, libx264)
    #[arg(long)]
    codec: Option<String>,

    /// Output bit depth: 8 or 10
    #[arg(long, default_value = "8")]
    bit_depth: String,

    /// Rate control mode: bitrate or quality (automatically set to quality if --quality is given)
    #[arg(long)]
    rate_control: Option<String>,

    /// Target output bitrate in Mbps (used with bitrate rate control)
    #[arg(long, default_value_t = 20)]
    bitrate: u32,

    /// Constant/iso-quality value using the selected encoder's scale (e.g. VideoToolbox 1-100 higher=better, CRF/CQ/QP/ICQ 0-51 lower=better)
    #[arg(long)]
    quality: Option<u32>,

    /// Force CPU colour processing instead of wgpu GPU compute
    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true")]
    cpu: bool,

    /// Subsurface Git dive log directory (enables dive telemetry overlay)
    #[arg(long)]
    dive_log: Option<PathBuf>,

    /// Dive telemetry overlay layout (comma = same line, '|' = new line;
    /// fields: dive_site_name, depth, local_date, local_time)
    #[arg(long, default_value = DEFAULT_DIVE_OVERLAY_FORMAT)]
    dive_overlay_format: String,

    /// Font family name for the dive telemetry overlay (bundled or installed system font)
    #[arg(long, default_value = DEFAULT_DIVE_OVERLAY_FONT)]
    dive_overlay_font: String,

    /// Relative font size multiplier for the dive telemetry overlay (e.g. 0.8, 1.0, 1.5)
    #[arg(long, default_value_t = 1.0)]
    dive_overlay_font_scale: f32,

    /// Font weight for the dive telemetry overlay (thin, light, regular, medium, semibold, bold, extrabold)
    #[arg(long, default_value = "light")]
    dive_overlay_font_weight: String,

    /// Timezone of timestamps stored by the dive computer in Subsurface (e.g. UTC, +10:00, -05:00)
    #[arg(long, default_value = "+00:00", allow_hyphen_values = true)]
    computer_tz: String,

    /// Timezone of the camera's creation_time metadata clock (e.g. UTC, +10:00, -05:00)
    #[arg(long, default_value = "+00:00", allow_hyphen_values = true)]
    camera_tz: String,

    /// Display timezone used for the local_time overlay field (e.g. UTC, +10:00, -05:00)
    #[arg(long, default_value = "+00:00", allow_hyphen_values = true)]
    display_tz: String,

    /// Fine clock-drift offset in seconds when matching video to dive log
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    dive_time_offset: f64,
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let cli = Cli::parse();
    reefshader_core::init()?;

    let mut config = ProcessingConfig::default();
    if let Some(width) = cli.width {
        config.scaling.enabled = true;
        config.scaling.width = Some(width);
    }
    config.output.aspect_ratio =
        AspectRatio::parse(&cli.aspect_ratio).map_err(|e| anyhow::anyhow!(e))?;
    config.crop.zoom = cli.crop_zoom;
    config.crop.pan_x = cli.crop_pan_x;
    config.crop.pan_y = cli.crop_pan_y;
    config.crop.validate()?;
    if let Some(lut_path) = cli.lut {
        config.lut.profile = InputColourConfig::Explicit(ColourProfile::CustomLut);
        config.lut.custom_path = Some(lut_path);
    } else {
        config.lut.profile = InputColourConfig::parse(&cli.colour_profile)
            .map_err(|e| anyhow::anyhow!(e))?;
    }
    config.colour_norm.enabled = cli.colour_norm;
    config.colour_norm.method =
        ColourNormMethod::parse(&cli.colour_method).map_err(|e| anyhow::anyhow!(e))?;
    config.colour_norm.ancuti.compensation = cli.ancuti_compensation;
    config.colour_norm.ancuti.gamma_contrast = cli.ancuti_gamma;
    config.colour_norm.ancuti.sharpen_strength = cli.ancuti_sharpen;
    config.colour_norm.ancuti.pyramid_levels = cli.ancuti_levels;
    config.colour_norm.max_gain = cli.max_gain;
    config.colour_norm.dehaze = cli.dehaze;
    config.colour_norm.highlight_rolloff = cli.highlight_rolloff;
    config.colour_norm.temporal_smoothing = cli.temporal_smoothing;
    config.gamma.enabled = cli.enable_gamma;
    config.gamma.gamma = cli.gamma;
    config.gyroflow.enabled = cli.gyroflow;
    config.gyroflow.light_refraction_coefficient = if cli.underwater {
        cli.refraction
    } else {
        1.0
    };
    config.gyroflow.smoothness = cli.smoothness;
    config.gyroflow.adaptive_zoom = cli.adaptive_zoom;
    config.gyroflow.horizon_lock = cli.horizon_lock;
    config.gyroflow.lens_profile = cli.lens_profile;
    config.output.side_by_side = cli.side_by_side;
    config.encode.codec = cli.codec;
    config.encode.bit_depth =
        OutputBitDepth::parse(&cli.bit_depth).map_err(anyhow::Error::msg)?;
    if config.encode.bit_depth == OutputBitDepth::Bit10
        && config
            .encode
            .codec
            .as_deref()
            .is_some_and(is_h264_encoder)
    {
        eprintln!(
            "Warning: 10-bit H.264 is not well supported by most players or hardware encoders; consider HEVC for 10-bit."
        );
    }
    config.encode.bitrate_mbps = cli.bitrate;
    config.encode.quality = cli.quality;
    config.encode.rate_control = match cli.rate_control {
        Some(ref s) => RateControlMode::parse(s).map_err(anyhow::Error::msg)?,
        None if cli.quality.is_some() => RateControlMode::Quality,
        None => RateControlMode::Bitrate,
    };
    config.force_cpu = cli.cpu;

    if let Some(dive_log_dir) = cli.dive_log {
        config.dive_overlay.enabled = true;
        config.dive_overlay.dive_log_dir = Some(dive_log_dir);
        config.dive_overlay.format = cli.dive_overlay_format;
        config.dive_overlay.font_family = cli.dive_overlay_font;
        config.dive_overlay.font_scale = cli.dive_overlay_font_scale;
        config.dive_overlay.font_weight = OverlayFontWeight::parse(&cli.dive_overlay_font_weight)
            .map_err(anyhow::Error::msg)?;
        config.dive_overlay.computer_tz_offset_mins = parse_tz_offset_mins(&cli.computer_tz)?;
        config.dive_overlay.camera_tz_offset_mins = parse_tz_offset_mins(&cli.camera_tz)?;
        config.dive_overlay.display_tz_offset_mins = parse_tz_offset_mins(&cli.display_tz)?;
        config.dive_overlay.clock_offset_secs = cli.dive_time_offset;
    }

    let summary = reefshader_core::process_video(&cli.input, &cli.output, &config)?;
    println!(
        "Done: {} frames ({}x{}) via {} [colour={}, gyroflow={}] -> {} ({:.2}s)",
        summary.frames_processed,
        summary.width,
        summary.height,
        summary.encoder_name,
        summary.colour_backend.name(),
        if summary.stabilized { "on" } else { "off" },
        cli.output.display(),
        summary.elapsed_secs
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_flags_have_expected_defaults() {
        let cli = Cli::try_parse_from(["reefshader", "-i", "in.mp4", "-o", "out.mp4"]).unwrap();
        assert!(cli.colour_norm);
        assert!(cli.enable_gamma);
        assert!(cli.gyroflow);
        assert!(cli.underwater);
        assert!((cli.max_gain - 3.0).abs() < 1e-6);
        assert!((cli.dehaze - 0.50).abs() < 1e-6);
        assert!((cli.highlight_rolloff - 0.78).abs() < 1e-6);
        assert_eq!(cli.colour_method, "ancuti");
        assert!((cli.gamma - 1.0).abs() < 1e-6);
        assert!((cli.smoothness - 0.7).abs() < 1e-6);
        assert!((cli.adaptive_zoom - 4.0).abs() < 1e-6);
        assert!(cli.horizon_lock.is_none());
        assert!(cli.lens_profile.is_none());
        assert!(!cli.side_by_side);
        assert!(!cli.cpu);
    }

    #[test]
    fn positive_flags_can_be_toggled_explicitly() {
        let cli = Cli::try_parse_from([
            "reefshader",
            "-i",
            "in.mp4",
            "-o",
            "out.mp4",
            "--colour-norm=false",
            "--enable-gamma=false",
            "--gyroflow=false",
            "--underwater=false",
            "--side-by-side",
            "--cpu=true",
        ])
        .unwrap();
        assert!(!cli.colour_norm);
        assert!(!cli.enable_gamma);
        assert!(!cli.gyroflow);
        assert!(!cli.underwater);
        assert!(cli.side_by_side);
        assert!(cli.cpu);
    }

    #[test]
    fn dive_overlay_flags_parse_with_independent_timezones() {
        let cli = Cli::try_parse_from([
            "reefshader",
            "-i",
            "in.mp4",
            "-o",
            "out.mp4",
            "--dive-log",
            "test_files/subsurface_dives",
            "--dive-overlay-format",
            "dive_site_name,depth|local_time",
            "--computer-tz",
            "+00:00",
            "--camera-tz",
            "-05:00",
            "--display-tz",
            "+10:00",
            "--dive-time-offset",
            "-2.5",
        ])
        .unwrap();
        assert_eq!(
            cli.dive_log.as_deref(),
            Some(std::path::Path::new("test_files/subsurface_dives"))
        );
        assert_eq!(cli.dive_overlay_format, "dive_site_name,depth|local_time");
        assert_eq!(parse_tz_offset_mins(&cli.computer_tz).unwrap(), 0);
        assert_eq!(parse_tz_offset_mins(&cli.camera_tz).unwrap(), -300);
        assert_eq!(parse_tz_offset_mins(&cli.display_tz).unwrap(), 600);
        assert!((cli.dive_time_offset - (-2.5)).abs() < 1e-6);
    }
}
