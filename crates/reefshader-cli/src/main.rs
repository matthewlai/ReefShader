use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use reefshader_core::config::ProcessingConfig;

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

    /// Optional output width (preserves aspect ratio; omitted keeps source resolution)
    #[arg(long)]
    width: Option<u32>,

    /// Enable automatic colour normalisation
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
    colour_norm: bool,

    /// Maximum per-channel normalisation gain
    #[arg(long, default_value_t = 3.0)]
    max_gain: f32,

    /// Temporal smoothing factor in [0.0, 1.0)
    #[arg(long, default_value_t = 0.95)]
    temporal_smoothing: f32,

    /// Enable gamma correction
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
    enable_gamma: bool,

    /// Gamma exponent
    #[arg(long, default_value_t = 1.25)]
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

    /// Target output bitrate in Mbps
    #[arg(long, default_value_t = 20)]
    bitrate: u32,

    /// Force CPU colour processing instead of wgpu GPU compute
    #[arg(long, default_value_t = false, num_args = 0..=1, default_missing_value = "true")]
    cpu: bool,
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
    config.colour_norm.enabled = cli.colour_norm;
    config.colour_norm.max_gain = cli.max_gain;
    config.colour_norm.temporal_smoothing = cli.temporal_smoothing;
    config.gamma.enabled = cli.enable_gamma;
    config.gamma.gamma = cli.gamma;
    config.gyroflow.enabled = cli.gyroflow;
    config.gyroflow.underwater = cli.underwater;
    config.gyroflow.light_refraction_coefficient = cli.refraction;
    config.gyroflow.smoothness = cli.smoothness;
    config.gyroflow.adaptive_zoom = cli.adaptive_zoom;
    config.gyroflow.horizon_lock = cli.horizon_lock;
    config.gyroflow.lens_profile = cli.lens_profile;
    config.output.side_by_side = cli.side_by_side;
    config.encode.codec = cli.codec;
    config.encode.bitrate_mbps = cli.bitrate;
    config.force_cpu = cli.cpu;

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
        assert!((cli.gamma - 1.25).abs() < 1e-6);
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
}
