pub mod ancuti;
mod ancuti_gpu;
pub mod colour;
pub mod config;
pub mod crop;
pub mod dehaze;
mod dehaze_gpu;
pub mod error;
pub mod gpu;
pub mod lut;
pub mod overlay;
pub mod preview;
pub mod stabilize;
pub mod video;

use std::path::Path;
use std::sync::atomic::AtomicBool;

use colour::ColourPipeline;
use config::ProcessingConfig;
use error::Result;
use overlay::DiveOverlayRenderer;
use stabilize::Stabilizer;
use video::{ProcessSummary, TranscodeProgress};

pub fn init() -> Result<()> {
    video::init_ffmpeg()?;
    Ok(())
}

pub fn process_video(
    input: &Path,
    output: &Path,
    config: &ProcessingConfig,
) -> Result<ProcessSummary> {
    process_video_with_progress(input, output, config, None, None)
}

pub fn process_video_with_progress(
    input: &Path,
    output: &Path,
    config: &ProcessingConfig,
    cancel: Option<&AtomicBool>,
    on_progress: Option<&mut dyn FnMut(TranscodeProgress)>,
) -> Result<ProcessSummary> {
    let meta = video::probe_video(input)?;
    log::info!(
        "Loaded {}: {}x{} @ {:.2} fps ({:.2}s, {} frames)",
        input.display(),
        meta.width,
        meta.height,
        meta.fps,
        meta.duration_ms / 1000.0,
        meta.frame_count
    );

    let (out_w, out_h) = video::compute_output_dimensions(meta.width, meta.height, config)?;
    let crop_rect = crop::compute_crop_rect(
        meta.width,
        meta.height,
        config.output.aspect_ratio,
        &config.crop,
    )?;
    let stab_out = if crop_rect.is_identity() {
        (out_w as usize, out_h as usize)
    } else {
        (meta.width as usize, meta.height as usize)
    };

    let stabilizer = if config.gyroflow.enabled {
        let stab = Stabilizer::new(&config.gyroflow, config.force_cpu)?;
        stab.prepare(
            input,
            meta.duration_ms,
            meta.fps,
            meta.frame_count,
            (meta.width as usize, meta.height as usize),
            stab_out,
            &config.gyroflow,
        )?;
        let profile = stab
            .lens_profile_name()
            .unwrap_or_else(|| "none (gyro only)".to_string());
        log::info!(
            "Gyroflow stabilization ready (refraction={:.2}, smoothness={:.2}, lens_profile={})",
            if config.gyroflow.underwater {
                config.gyroflow.light_refraction_coefficient
            } else {
                1.0
            },
            config.gyroflow.smoothness,
            profile
        );
        Some(stab)
    } else {
        None
    };

    let mut overlay = if config.dive_overlay.enabled {
        let renderer = DiveOverlayRenderer::prepare(
            input,
            meta.creation_time.as_deref(),
            &config.dive_overlay,
        )?;
        log::info!(
            "Dive telemetry overlay ready (format='{}')",
            config.dive_overlay.format
        );
        Some(renderer)
    } else {
        None
    };

    let mut pipeline = ColourPipeline::new(config.force_cpu)?;
    let summary = video::transcode_video_with_progress(
        input,
        output,
        config,
        &mut pipeline,
        stabilizer.as_ref(),
        overlay.as_mut(),
        cancel,
        on_progress,
    )?;

    log::info!(
        "Finished {} -> {} ({} frames, {}x{}, backend={}, stabilized={}, encoder={}, {:.2}s)",
        input.display(),
        output.display(),
        summary.frames_processed,
        summary.width,
        summary.height,
        summary.colour_backend.name(),
        summary.stabilized,
        summary.encoder_name,
        summary.elapsed_secs
    );

    Ok(summary)
}
