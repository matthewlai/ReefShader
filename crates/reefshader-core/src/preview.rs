use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::colour::ColourPipeline;
use crate::config::{
    AspectRatio, DiveOverlayConfig, FixedColourNorm, GyroflowConfig, ProcessingConfig,
};
use crate::crop::{CropRect, compute_crop_rect, crop_and_resize_rgba16};
use crate::error::{ReefShaderError, Result};
use crate::overlay::{DiveOverlayRenderer, RenderedOverlay};
use crate::stabilize::Stabilizer;
use crate::video::{VideoMetadata, compute_output_dimensions, probe_video};

#[derive(Debug, Clone)]
pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    pub processed_rgba8: Vec<u8>,
    pub original_rgba8: Vec<u8>,
    pub overlay: Option<RenderedOverlay>,
    pub crop_rect: CropRect,
    pub frame_time_secs: f64,
    pub frame_index: usize,
    pub process_ms: f64,
    pub lens_profile_name: Option<String>,
    pub colour_gains: [f32; 3],
    pub colour_mins: [f32; 3],
    pub colour_maxs: [f32; 3],
    pub colour_params: FixedColourNorm,
    pub exposure_gain: f32,
}

fn compute_preview_dimensions(src_w: u32, src_h: u32, max_w: u32, max_h: u32) -> (u32, u32) {
    let max_w = max_w.max(2);
    let max_h = max_h.max(2);
    let scale = (f64::from(max_w) / f64::from(src_w))
        .min(f64::from(max_h) / f64::from(src_h))
        .min(1.0);
    let w = (((f64::from(src_w) * scale).round() as u32).max(2) + 1) & !1;
    let h = (((f64::from(src_h) * scale).round() as u32).max(2) + 1) & !1;
    (w.min(src_w.max(2)), h.min(src_h.max(2)))
}

fn compute_overlay_preview_dimensions(
    src_w: u32,
    src_h: u32,
    aspect_ratio: AspectRatio,
    max_w: u32,
    max_h: u32,
) -> (u32, u32) {
    let (nat_w, nat_h) = if let Some(target_aspect) = aspect_ratio.ratio() {
        let src_aspect = f64::from(src_w) / f64::from(src_h);
        if src_aspect >= target_aspect {
            (
                ((f64::from(src_h) * target_aspect).round() as u32).max(2),
                src_h.max(2),
            )
        } else {
            (
                src_w.max(2),
                ((f64::from(src_w) / target_aspect).round() as u32).max(2),
            )
        }
    } else {
        (src_w.max(2), src_h.max(2))
    };
    compute_preview_dimensions(nat_w, nat_h, max_w, max_h)
}

fn rgba16_to_rgba8(src: &[u16]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for (dst, px) in out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        dst[0] = (px[0] >> 8) as u8;
        dst[1] = (px[1] >> 8) as u8;
        dst[2] = (px[2] >> 8) as u8;
        dst[3] = 255;
    }
    out
}

fn rgba16_to_rgb8(src: &[u16]) -> Vec<u8> {
    let mut out = vec![0u8; (src.len() / 4) * 3];
    for (dst, px) in out.chunks_exact_mut(3).zip(src.chunks_exact(4)) {
        dst[0] = (px[0] >> 8) as u8;
        dst[1] = (px[1] >> 8) as u8;
        dst[2] = (px[2] >> 8) as u8;
    }
    out
}

#[cfg(all(feature = "ffmpeg", target_os = "macos"))]
fn try_attach_videotoolbox(dec_ctx: &mut ffmpeg_next::codec::context::Context) -> bool {
    use std::ptr;
    unsafe {
        let mut hw_device_ctx: *mut ffmpeg_next::ffi::AVBufferRef = ptr::null_mut();
        let ret = ffmpeg_next::ffi::av_hwdevice_ctx_create(
            &mut hw_device_ctx,
            ffmpeg_next::ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
            ptr::null(),
            ptr::null_mut(),
            0,
        );
        if ret < 0 || hw_device_ctx.is_null() {
            return false;
        }
        (*dec_ctx.as_mut_ptr()).hw_device_ctx = ffmpeg_next::ffi::av_buffer_ref(hw_device_ctx);
        ffmpeg_next::ffi::av_buffer_unref(&mut hw_device_ctx);
        !(*dec_ctx.as_mut_ptr()).hw_device_ctx.is_null()
    }
}

#[cfg(feature = "ffmpeg")]
struct CachedRawFrame {
    rgba16: Vec<u16>,
    width: u32,
    height: u32,
    timestamp_us: i64,
    frame_index: usize,
}

#[cfg(feature = "ffmpeg")]
struct CachedStabilizer {
    stabilizer: Stabilizer,
    config: GyroflowConfig,
    src_size: (u32, u32),
    out_size: (u32, u32),
    force_cpu: bool,
}

#[cfg(feature = "ffmpeg")]
struct CachedDiveLog {
    dir: PathBuf,
    log: reefshader_dive::DiveLog,
}

#[cfg(feature = "ffmpeg")]
struct CachedOverlay {
    config: DiveOverlayConfig,
    renderer: DiveOverlayRenderer,
}

#[cfg(feature = "ffmpeg")]
pub struct PreviewSession {
    path: PathBuf,
    metadata: VideoMetadata,
    ictx: ffmpeg_next::format::context::Input,
    video_stream_index: usize,
    video_time_base: ffmpeg_next::Rational,
    decoder: ffmpeg_next::decoder::Video,
    first_pts_us: i64,
    decoder_eof_sent: bool,
    decoded_frame: ffmpeg_next::frame::Video,
    sw_frame: ffmpeg_next::frame::Video,
    target_preview_size: (u32, u32),
    to_rgba_scaler: Option<ffmpeg_next::software::scaling::Context>,
    to_rgba_key: Option<(ffmpeg_next::format::Pixel, u32, u32, u32, u32)>,
    src_rgba_frame: Option<ffmpeg_next::frame::Video>,
    cached_frame: Option<CachedRawFrame>,
    stabilizer: Option<CachedStabilizer>,
    dive_log_cache: Option<CachedDiveLog>,
    overlay_cache: Option<CachedOverlay>,
    stab_src_scratch: Vec<u16>,
    out_rgba_buf: Vec<u16>,
    raw_preview_buf: Vec<u16>,
}

#[cfg(feature = "ffmpeg")]
impl PreviewSession {
    pub fn open(path: &Path) -> Result<Self> {
        use ffmpeg_next::{Rational, Rescale, codec, format, frame, media};

        let mut metadata = probe_video(path)?;
        let ictx = format::input(path)?;
        let stream = ictx.streams().best(media::Type::Video).ok_or_else(|| {
            ReefShaderError::Message(format!("No video stream found in {}", path.display()))
        })?;

        let video_stream_index = stream.index();
        let video_time_base = stream.time_base();
        let start_time = stream.start_time();
        let first_pts_us = if start_time != ffmpeg_next::ffi::AV_NOPTS_VALUE {
            start_time.rescale(video_time_base, Rational(1, 1_000_000))
        } else {
            0
        };

        let mut dec_ctx = codec::context::Context::from_parameters(stream.parameters())?;
        #[cfg(target_os = "macos")]
        let hw_attached = try_attach_videotoolbox(&mut dec_ctx);
        #[cfg(not(target_os = "macos"))]
        let hw_attached = false;

        if hw_attached {
            metadata.decoder_name = format!("{} (VideoToolbox)", metadata.decoder_name);
        } else {
            dec_ctx.set_threading(ffmpeg_next::threading::Config {
                kind: ffmpeg_next::threading::Type::Frame,
                count: 0,
            });
        }
        let decoder = dec_ctx.decoder().video()?;

        Ok(Self {
            path: path.to_path_buf(),
            metadata,
            ictx,
            video_stream_index,
            video_time_base,
            decoder,
            first_pts_us,
            decoder_eof_sent: false,
            decoded_frame: frame::Video::empty(),
            sw_frame: frame::Video::empty(),
            target_preview_size: (1280, 720),
            to_rgba_scaler: None,
            to_rgba_key: None,
            src_rgba_frame: None,
            cached_frame: None,
            stabilizer: None,
            dive_log_cache: None,
            overlay_cache: None,
            stab_src_scratch: Vec::new(),
            out_rgba_buf: Vec::new(),
            raw_preview_buf: Vec::new(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    /// Drop any cached `DiveLog` and overlay renderer so the next frame reloads from disk.
    pub fn invalidate_dive_log_cache(&mut self) {
        self.dive_log_cache = None;
        self.overlay_cache = None;
    }

    pub fn current_time_secs(&self) -> f64 {
        self.cached_frame
            .as_ref()
            .map(|f| (f.timestamp_us as f64) / 1_000_000.0)
            .unwrap_or(0.0)
    }

    pub fn has_cached_frame(&self) -> bool {
        self.cached_frame.is_some()
    }

    /// Decodes the next video frame and updates the internal cached raw frame.
    /// Returns `Ok(true)` if a frame was decoded, or `Ok(false)` at EOF.
    pub fn decode_next_frame(&mut self) -> Result<bool> {
        use ffmpeg_next::{Packet, Rational, Rescale, frame, software::scaling};

        loop {
            if self.decoder.receive_frame(&mut self.decoded_frame).is_ok() {
                let src_ts = self.decoded_frame.timestamp().ok_or_else(|| {
                    ReefShaderError::Message(format!(
                        "Decoded preview frame in {} has no timestamp",
                        self.path.display()
                    ))
                })?;

                let frame_to_scale: &frame::Video =
                    if self.decoded_frame.format() == ffmpeg_next::format::Pixel::VIDEOTOOLBOX {
                        unsafe {
                            ffmpeg_next::ffi::av_frame_unref(self.sw_frame.as_mut_ptr());
                            let ret = ffmpeg_next::ffi::av_hwframe_transfer_data(
                                self.sw_frame.as_mut_ptr(),
                                self.decoded_frame.as_ptr(),
                                0,
                            );
                            if ret < 0 {
                                return Err(ReefShaderError::Ffmpeg(ffmpeg_next::Error::from(ret)));
                            }
                        }
                        &self.sw_frame
                    } else {
                        &self.decoded_frame
                    };

                let src_fmt = frame_to_scale.format();
                let src_w = frame_to_scale.width();
                let src_h = frame_to_scale.height();

                let (dst_w, dst_h) = compute_preview_dimensions(
                    src_w,
                    src_h,
                    self.target_preview_size.0,
                    self.target_preview_size.1,
                );
                let key = (src_fmt, src_w, src_h, dst_w, dst_h);
                if self.to_rgba_key != Some(key) {
                    let flags = if dst_w < src_w || dst_h < src_h {
                        scaling::Flags::AREA
                    } else {
                        scaling::Flags::BILINEAR
                    };
                    let mut scaler = scaling::Context::get(
                        src_fmt,
                        src_w,
                        src_h,
                        ffmpeg_next::format::Pixel::RGBA64LE,
                        dst_w,
                        dst_h,
                        flags,
                    )?;
                    let src_full = frame_to_scale.color_range() == ffmpeg_next::color::Range::JPEG;
                    crate::video::configure_sws_bt709(&mut scaler, src_full, true);
                    self.to_rgba_scaler = Some(scaler);
                    self.src_rgba_frame = Some(frame::Video::new(
                        ffmpeg_next::format::Pixel::RGBA64LE,
                        dst_w,
                        dst_h,
                    ));
                    self.to_rgba_key = Some(key);
                }

                let rgba_frame = self.src_rgba_frame.as_mut().unwrap();
                self.to_rgba_scaler
                    .as_mut()
                    .unwrap()
                    .run(frame_to_scale, rgba_frame)?;

                let mut rgba16 = self
                    .cached_frame
                    .take()
                    .map(|c| c.rgba16)
                    .unwrap_or_default();
                crate::video::copy_frame_to_rgba16_buf(rgba_frame, dst_w, dst_h, &mut rgba16);

                let us = src_ts.rescale(self.video_time_base, Rational(1, 1_000_000));
                let rel_us = (us - self.first_pts_us).max(0);
                let frame_index =
                    ((rel_us as f64 / 1_000_000.0) * self.metadata.fps).round() as usize;

                self.cached_frame = Some(CachedRawFrame {
                    rgba16,
                    width: dst_w,
                    height: dst_h,
                    timestamp_us: rel_us,
                    frame_index,
                });
                return Ok(true);
            }

            if self.decoder_eof_sent {
                return Ok(false);
            }

            let mut packet = Packet::empty();
            let mut sent_video_packet = false;
            while packet.read(&mut self.ictx).is_ok() {
                if packet.stream() == self.video_stream_index {
                    self.decoder.send_packet(&packet)?;
                    sent_video_packet = true;
                    break;
                }
            }

            if !sent_video_packet {
                self.decoder.send_eof()?;
                self.decoder_eof_sent = true;
            }
        }
    }

    /// Seeks to `target_secs` and decodes the frame at or immediately following that timestamp.
    pub fn seek_to_secs(&mut self, target_secs: f64) -> Result<bool> {
        let duration_secs = (self.metadata.duration_ms / 1000.0).max(0.0);
        let clamped = target_secs.clamp(0.0, duration_secs);
        let seek_ts = (clamped * f64::from(ffmpeg_next::ffi::AV_TIME_BASE)) as i64;

        self.ictx.seek(seek_ts, ..seek_ts)?;
        self.decoder.flush();
        self.decoder_eof_sent = false;

        let target_us = (clamped * 1_000_000.0) as i64;
        let half_frame_us = (500_000.0 / self.metadata.fps.max(1.0)) as i64;
        let mut decoded_any = false;

        while self.decode_next_frame()? {
            decoded_any = true;
            if let Some(ref f) = self.cached_frame {
                if f.timestamp_us + half_frame_us >= target_us {
                    break;
                }
            }
        }

        Ok(decoded_any)
    }

    /// Renders the currently cached frame (decoding the first frame if none is cached yet)
    /// into both processed and original `RGBA8` preview buffers.
    pub fn render_current_frame(
        &mut self,
        config: &ProcessingConfig,
        pipeline: &mut ColourPipeline,
        max_preview_size: (u32, u32),
        streaming: bool,
    ) -> Result<PreviewFrame> {
        self.target_preview_size = max_preview_size;
        if self.cached_frame.is_none() && !self.decode_next_frame()? {
            return Err(ReefShaderError::Message(format!(
                "No video frames could be decoded from {}",
                self.path.display()
            )));
        }

        let start = Instant::now();
        let (src_w, src_h, timestamp_us, frame_index) = {
            let f = self.cached_frame.as_ref().unwrap();
            (f.width, f.height, f.timestamp_us, f.frame_index)
        };

        let (out_w, out_h) =
            compute_preview_dimensions(src_w, src_h, max_preview_size.0, max_preview_size.1);
        let crop_rect =
            compute_crop_rect(src_w, src_h, config.output.aspect_ratio, &config.crop)?;

        if !streaming {
            pipeline.reset_temporal_state();
        }

        let mut preview_colour_cfg = config.clone();
        preview_colour_cfg.output.side_by_side = false;

        let lens_profile_name = if config.gyroflow.enabled {
            let needs_rebuild = match &self.stabilizer {
                Some(cached) => {
                    cached.force_cpu != config.force_cpu || cached.src_size != (src_w, src_h)
                }
                None => true,
            };

            if needs_rebuild {
                let stab = Stabilizer::new(&config.gyroflow, config.force_cpu)?;
                stab.prepare(
                    &self.path,
                    self.metadata.duration_ms,
                    self.metadata.fps,
                    self.metadata.frame_count,
                    (src_w as usize, src_h as usize),
                    (out_w as usize, out_h as usize),
                    &config.gyroflow,
                )?;
                self.stabilizer = Some(CachedStabilizer {
                    stabilizer: stab,
                    config: config.gyroflow.clone(),
                    src_size: (src_w, src_h),
                    out_size: (out_w, out_h),
                    force_cpu: config.force_cpu,
                });
            } else if let Some(cached) = self.stabilizer.as_mut() {
                if cached.config != config.gyroflow || cached.out_size != (out_w, out_h) {
                    cached
                        .stabilizer
                        .update_config(&config.gyroflow, (out_w as usize, out_h as usize))?;
                    cached.config = config.gyroflow.clone();
                    cached.out_size = (out_w, out_h);
                }
            }

            let cached_stab = self.stabilizer.as_ref().unwrap();
            let raw = self.cached_frame.as_ref().unwrap();

            self.stab_src_scratch.resize(raw.rgba16.len(), 0);
            self.stab_src_scratch.copy_from_slice(&raw.rgba16);
            self.out_rgba_buf
                .resize((out_w as usize) * (out_h as usize) * 4, 0);

            cached_stab.stabilizer.stabilize_rgba16(
                timestamp_us,
                frame_index,
                &mut self.stab_src_scratch,
                (src_w, src_h),
                &mut self.out_rgba_buf,
                (out_w, out_h),
            )?;

            pipeline.set_detected_colour_profile(Some(self.metadata.detected_colour_profile));
            pipeline.process_rgba16(&mut self.out_rgba_buf, out_w, out_h, &preview_colour_cfg)?;

            crop_and_resize_rgba16(
                &raw.rgba16,
                src_w,
                src_h,
                CropRect::FULL,
                &mut self.raw_preview_buf,
                out_w,
                out_h,
            )?;
            cached_stab.stabilizer.lens_profile_name()
        } else {
            let raw = self.cached_frame.as_ref().unwrap();
            crop_and_resize_rgba16(
                &raw.rgba16,
                src_w,
                src_h,
                CropRect::FULL,
                &mut self.raw_preview_buf,
                out_w,
                out_h,
            )?;
            self.out_rgba_buf.resize(self.raw_preview_buf.len(), 0);
            self.out_rgba_buf.copy_from_slice(&self.raw_preview_buf);

            pipeline.set_detected_colour_profile(Some(self.metadata.detected_colour_profile));
            pipeline.process_rgba16(&mut self.out_rgba_buf, out_w, out_h, &preview_colour_cfg)?;
            self.stabilizer
                .as_ref()
                .and_then(|s| s.stabilizer.lens_profile_name())
        };

        let overlay = if config.dive_overlay.enabled {
            let log_dir = config.dive_overlay.dive_log_dir.as_deref().ok_or_else(|| {
                ReefShaderError::Message(
                    "Dive overlay is enabled, but no Subsurface dive log is loaded. Enter your Subsurface Cloud credentials and press Load Dives."
                        .to_string(),
                )
            })?;
            let needs_log = self
                .dive_log_cache
                .as_ref()
                .is_none_or(|c| c.dir != log_dir);
            if needs_log {
                let log = reefshader_dive::DiveLog::load_dir(log_dir)?;
                self.dive_log_cache = Some(CachedDiveLog {
                    dir: log_dir.to_path_buf(),
                    log,
                });
                self.overlay_cache = None;
            }
            let needs_renderer = self
                .overlay_cache
                .as_ref()
                .is_none_or(|c| c.config != config.dive_overlay);
            if needs_renderer {
                let log = &self.dive_log_cache.as_ref().unwrap().log;
                let renderer = DiveOverlayRenderer::prepare_with_log(
                    &self.path,
                    self.metadata.creation_time.as_deref(),
                    &config.dive_overlay,
                    log,
                )?;
                self.overlay_cache = Some(CachedOverlay {
                    config: config.dive_overlay.clone(),
                    renderer,
                });
            }
            let frame_time_secs = (timestamp_us as f64) / 1_000_000.0;
            let (ov_w, ov_h) = compute_overlay_preview_dimensions(
                self.metadata.width,
                self.metadata.height,
                config.output.aspect_ratio,
                max_preview_size.0,
                max_preview_size.1,
            );
            self.overlay_cache
                .as_mut()
                .unwrap()
                .renderer
                .render_for_crop(
                    &self.out_rgba_buf,
                    out_w,
                    out_h,
                    crop_rect,
                    ov_w,
                    ov_h,
                    frame_time_secs,
                )?
        } else {
            self.overlay_cache = None;
            None
        };

        let processed_rgba8 = rgba16_to_rgba8(&self.out_rgba_buf);
        let original_rgba8 = rgba16_to_rgba8(&self.raw_preview_buf);

        Ok(PreviewFrame {
            width: out_w,
            height: out_h,
            processed_rgba8,
            original_rgba8,
            overlay,
            crop_rect,
            frame_time_secs: (timestamp_us as f64) / 1_000_000.0,
            frame_index,
            process_ms: start.elapsed().as_secs_f64() * 1000.0,
            lens_profile_name,
            colour_gains: pipeline.last_gains(),
            colour_mins: pipeline.last_mins(),
            colour_maxs: pipeline.last_maxs(),
            colour_params: pipeline.last_colour_params(),
            exposure_gain: pipeline.last_exposure_gain(),
        })
    }

    /// Runs automatic colour normalisation analysis on the currently cached frame and returns
    /// the resulting 3-stage white-balance and luminance levels.
    pub fn analyze_current_frame(
        &mut self,
        config: &ProcessingConfig,
        pipeline: &mut ColourPipeline,
        max_preview_size: (u32, u32),
    ) -> Result<FixedColourNorm> {
        let mut auto_cfg = config.clone();
        auto_cfg.colour_norm.enabled = true;
        auto_cfg.colour_norm.method = crate::config::ColourNormMethod::Udcp;
        auto_cfg.colour_norm.fixed = None;
        let frame = self.render_current_frame(&auto_cfg, pipeline, max_preview_size, false)?;
        Ok(frame.colour_params)
    }
}

/// Decodes the frame at `target_time_secs` from `input` at full output resolution (applying
/// Gyroflow stabilization, colour correction, gamma, and optional side-by-side layout according
/// to `config`) and writes it as a 90% quality JPEG file to `output_path`.
#[cfg(feature = "ffmpeg")]
pub fn export_snapshot_jpeg(
    input: &Path,
    target_time_secs: f64,
    output_path: &Path,
    config: &ProcessingConfig,
    pipeline: &mut ColourPipeline,
) -> Result<(u32, u32)> {
    use std::fs::File;
    use std::io::BufWriter;

    use ffmpeg_next::{Packet, Rational, Rescale, codec, format, frame, media, software::scaling};

    let meta = probe_video(input)?;
    pipeline.set_detected_colour_profile(Some(meta.detected_colour_profile));
    let (out_w, out_h) = compute_output_dimensions(meta.width, meta.height, config)?;

    let mut ictx = format::input(input)?;
    let stream = ictx.streams().best(media::Type::Video).ok_or_else(|| {
        ReefShaderError::Message(format!("No video stream found in {}", input.display()))
    })?;
    let video_stream_index = stream.index();
    let video_time_base = stream.time_base();
    let start_time = stream.start_time();
    let first_pts_us = if start_time != ffmpeg_next::ffi::AV_NOPTS_VALUE {
        start_time.rescale(video_time_base, Rational(1, 1_000_000))
    } else {
        0
    };

    let mut dec_ctx = codec::context::Context::from_parameters(stream.parameters())?;
    dec_ctx.set_threading(ffmpeg_next::threading::Config {
        kind: ffmpeg_next::threading::Type::Frame,
        count: 0,
    });
    let mut decoder = dec_ctx.decoder().video()?;

    let duration_secs = (meta.duration_ms / 1000.0).max(0.0);
    let clamped = target_time_secs.clamp(0.0, duration_secs);
    let seek_ts = (clamped * f64::from(ffmpeg_next::ffi::AV_TIME_BASE)) as i64;
    ictx.seek(seek_ts, ..seek_ts)?;
    decoder.flush();

    let target_us = (clamped * 1_000_000.0) as i64;
    let half_frame_us = (500_000.0 / meta.fps.max(1.0)) as i64;

    let mut decoded = frame::Video::empty();
    let mut found_frame = false;
    let mut frame_ts_us = 0i64;
    let mut eof_sent = false;

    loop {
        if decoder.receive_frame(&mut decoded).is_ok() {
            let src_ts = decoded.timestamp().ok_or_else(|| {
                ReefShaderError::Message(format!(
                    "Decoded snapshot frame in {} has no timestamp",
                    input.display()
                ))
            })?;
            let us = src_ts.rescale(video_time_base, Rational(1, 1_000_000));
            frame_ts_us = (us - first_pts_us).max(0);
            found_frame = true;
            if frame_ts_us + half_frame_us >= target_us {
                break;
            }
            continue;
        }
        if eof_sent {
            break;
        }
        let mut packet = Packet::empty();
        let mut sent = false;
        while packet.read(&mut ictx).is_ok() {
            if packet.stream() == video_stream_index {
                decoder.send_packet(&packet)?;
                sent = true;
                break;
            }
        }
        if !sent {
            decoder.send_eof()?;
            eof_sent = true;
        }
    }

    if !found_frame {
        return Err(ReefShaderError::Message(format!(
            "Failed to decode snapshot frame at {:.3}s from {}",
            target_time_secs,
            input.display()
        )));
    }

    let src_fmt = decoded.format();
    let src_w = decoded.width();
    let src_h = decoded.height();
    let frame_index = ((frame_ts_us as f64 / 1_000_000.0) * meta.fps).round() as usize;
    let crop_rect = compute_crop_rect(src_w, src_h, config.output.aspect_ratio, &config.crop)?;
    let needs_crop = !crop_rect.is_identity();

    let mut out_rgba_buf = vec![0u16; (out_w as usize) * (out_h as usize) * 4];
    pipeline.reset_temporal_state();

    if config.gyroflow.enabled {
        let mut to_src_rgba = scaling::Context::get(
            src_fmt,
            src_w,
            src_h,
            ffmpeg_next::format::Pixel::RGBA64LE,
            src_w,
            src_h,
            scaling::Flags::BILINEAR,
        )?;
        let src_full = decoded.color_range() == ffmpeg_next::color::Range::JPEG;
        crate::video::configure_sws_bt709(&mut to_src_rgba, src_full, true);
        let mut src_rgba_frame =
            frame::Video::new(ffmpeg_next::format::Pixel::RGBA64LE, src_w, src_h);
        to_src_rgba.run(&decoded, &mut src_rgba_frame)?;
        let mut src_rgba_buf = Vec::new();
        crate::video::copy_frame_to_rgba16_buf(&src_rgba_frame, src_w, src_h, &mut src_rgba_buf);

        let stab_out = if needs_crop {
            (src_w as usize, src_h as usize)
        } else {
            (out_w as usize, out_h as usize)
        };
        let stab = Stabilizer::new(&config.gyroflow, config.force_cpu)?;
        stab.prepare(
            input,
            meta.duration_ms,
            meta.fps,
            meta.frame_count,
            (src_w as usize, src_h as usize),
            stab_out,
            &config.gyroflow,
        )?;

        if needs_crop {
            let mut stab_out_buf = vec![0u16; (src_w as usize) * (src_h as usize) * 4];
            stab.stabilize_rgba16(
                frame_ts_us,
                frame_index,
                &mut src_rgba_buf,
                (src_w, src_h),
                &mut stab_out_buf,
                (src_w, src_h),
            )?;
            crop_and_resize_rgba16(
                &stab_out_buf,
                src_w,
                src_h,
                crop_rect,
                &mut out_rgba_buf,
                out_w,
                out_h,
            )?;
        } else {
            stab.stabilize_rgba16(
                frame_ts_us,
                frame_index,
                &mut src_rgba_buf,
                (src_w, src_h),
                &mut out_rgba_buf,
                (out_w, out_h),
            )?;
        }

        let mut colour_cfg = config.clone();
        if config.output.side_by_side {
            colour_cfg.output.side_by_side = false;
        }
        pipeline.process_rgba16(&mut out_rgba_buf, out_w, out_h, &colour_cfg)?;

        if config.output.side_by_side {
            if needs_crop {
                let mut raw_sbs_buf = Vec::new();
                crop_and_resize_rgba16(
                    &src_rgba_buf,
                    src_w,
                    src_h,
                    crop_rect,
                    &mut raw_sbs_buf,
                    out_w,
                    out_h,
                )?;
                crate::video::overlay_left_half_rgba16(
                    &raw_sbs_buf,
                    &mut out_rgba_buf,
                    out_w,
                    out_h,
                );
            } else if src_w == out_w && src_h == out_h {
                crate::video::overlay_left_half_rgba16(
                    &src_rgba_buf,
                    &mut out_rgba_buf,
                    out_w,
                    out_h,
                );
            } else {
                let mut raw_sbs_scaler = scaling::Context::get(
                    src_fmt,
                    src_w,
                    src_h,
                    ffmpeg_next::format::Pixel::RGBA64LE,
                    out_w,
                    out_h,
                    scaling::Flags::BILINEAR,
                )?;
                let mut raw_sbs_frame =
                    frame::Video::new(ffmpeg_next::format::Pixel::RGBA64LE, out_w, out_h);
                raw_sbs_scaler.run(&decoded, &mut raw_sbs_frame)?;
                let mut raw_sbs_buf = Vec::new();
                crate::video::copy_frame_to_rgba16_buf(
                    &raw_sbs_frame,
                    out_w,
                    out_h,
                    &mut raw_sbs_buf,
                );
                crate::video::overlay_left_half_rgba16(
                    &raw_sbs_buf,
                    &mut out_rgba_buf,
                    out_w,
                    out_h,
                );
            }
        }
    } else if needs_crop {
        let mut to_src_rgba = scaling::Context::get(
            src_fmt,
            src_w,
            src_h,
            ffmpeg_next::format::Pixel::RGBA64LE,
            src_w,
            src_h,
            scaling::Flags::BILINEAR,
        )?;
        let src_full = decoded.color_range() == ffmpeg_next::color::Range::JPEG;
        crate::video::configure_sws_bt709(&mut to_src_rgba, src_full, true);
        let mut src_rgba_frame =
            frame::Video::new(ffmpeg_next::format::Pixel::RGBA64LE, src_w, src_h);
        to_src_rgba.run(&decoded, &mut src_rgba_frame)?;
        let mut src_rgba_buf = Vec::new();
        crate::video::copy_frame_to_rgba16_buf(&src_rgba_frame, src_w, src_h, &mut src_rgba_buf);
        crop_and_resize_rgba16(
            &src_rgba_buf,
            src_w,
            src_h,
            crop_rect,
            &mut out_rgba_buf,
            out_w,
            out_h,
        )?;
        pipeline.process_rgba16(&mut out_rgba_buf, out_w, out_h, config)?;
    } else {
        let mut to_out_rgba = scaling::Context::get(
            src_fmt,
            src_w,
            src_h,
            ffmpeg_next::format::Pixel::RGBA64LE,
            out_w,
            out_h,
            scaling::Flags::BILINEAR,
        )?;
        let src_full = decoded.color_range() == ffmpeg_next::color::Range::JPEG;
        crate::video::configure_sws_bt709(&mut to_out_rgba, src_full, true);
        let mut out_rgba_frame =
            frame::Video::new(ffmpeg_next::format::Pixel::RGBA64LE, out_w, out_h);
        to_out_rgba.run(&decoded, &mut out_rgba_frame)?;
        crate::video::copy_frame_to_rgba16_buf(&out_rgba_frame, out_w, out_h, &mut out_rgba_buf);
        pipeline.process_rgba16(&mut out_rgba_buf, out_w, out_h, config)?;
    }

    if config.dive_overlay.enabled {
        let mut renderer = DiveOverlayRenderer::prepare(
            input,
            meta.creation_time.as_deref(),
            &config.dive_overlay,
        )?;
        let frame_time_secs = (frame_ts_us as f64) / 1_000_000.0;
        renderer.composite_rgba16(&mut out_rgba_buf, out_w, out_h, frame_time_secs)?;
    }

    let rgb8 = rgba16_to_rgb8(&out_rgba_buf);

    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(output_path)?;
    let writer = BufWriter::new(file);
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(writer, 90);
    encoder
        .encode(&rgb8, out_w, out_h, image::ExtendedColorType::Rgb8)
        .map_err(|e| ReefShaderError::Message(format!("Failed to write JPEG snapshot: {e}")))?;

    Ok((out_w, out_h))
}

#[cfg(all(test, feature = "ffmpeg"))]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::video::init_ffmpeg;

    fn test_file(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_files")
            .join(name)
    }

    #[test]
    fn preview_session_renders_and_seeks_wobbegong() {
        init_ffmpeg().unwrap();
        let path = test_file("wobbegong.mp4");
        let mut session = PreviewSession::open(&path).unwrap();
        assert_eq!(session.metadata().width, 640);
        assert_eq!(session.metadata().height, 480);

        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gyroflow.enabled = true;

        let mut pipeline = ColourPipeline::new(true).unwrap();

        let frame0 = session
            .render_current_frame(&cfg, &mut pipeline, (320, 240), false)
            .unwrap();
        assert_eq!(frame0.width, 320);
        assert_eq!(frame0.height, 240);
        assert_eq!(frame0.processed_rgba8.len(), 320 * 240 * 4);
        assert_eq!(frame0.original_rgba8.len(), 320 * 240 * 4);
        assert_ne!(frame0.processed_rgba8, frame0.original_rgba8);

        // Update Gyroflow smoothness without reloading IMU from disk.
        cfg.gyroflow.smoothness = 0.8;
        let frame0_updated = session
            .render_current_frame(&cfg, &mut pipeline, (320, 240), false)
            .unwrap();
        assert_eq!(frame0_updated.width, 320);

        // Render with 16:9 aspect ratio and zoom/pan crop: preview keeps full uncropped frame
        // so the GUI can display desaturated surround outside the crop window.
        cfg.output.aspect_ratio = crate::config::AspectRatio::Ratio16x9;
        cfg.crop.zoom = 1.5;
        cfg.crop.pan_y = -0.05;
        let frame_16x9 = session
            .render_current_frame(&cfg, &mut pipeline, (320, 240), false)
            .unwrap();
        assert_eq!(frame_16x9.width, 320);
        assert_eq!(frame_16x9.height, 240);
        assert!(!frame_16x9.crop_rect.is_identity());
        cfg.output.aspect_ratio = crate::config::AspectRatio::Auto;
        cfg.crop = crate::config::CropConfig::default();

        // Seek to mid-video and render.
        let sought = session.seek_to_secs(2.0).unwrap();
        assert!(sought);
        let frame_mid = session
            .render_current_frame(&cfg, &mut pipeline, (320, 240), false)
            .unwrap();
        assert!(frame_mid.frame_time_secs >= 1.5);

        // Analyze current frame returns valid 3-stage white-balance and luminance bounds.
        let analyzed = session
            .analyze_current_frame(&cfg, &mut pipeline, (320, 240))
            .unwrap();
        assert!(analyzed.wb_r.is_finite() && analyzed.wb_r >= crate::config::AUTO_WB_R_MIN);
        assert!(analyzed.wb_b.is_finite() && analyzed.wb_b >= crate::config::AUTO_WB_B_MIN);
        assert!(analyzed.wb_b <= crate::config::AUTO_WB_B_MAX);
        assert!(analyzed.luma_min.is_finite() && analyzed.luma_max.is_finite());
        assert!(analyzed.luma_max > analyzed.luma_min);

        // Full-resolution JPEG snapshot export (side-by-side).
        let snap_path = std::env::temp_dir().join("reefshader_test_snapshot.jpg");
        let _ = std::fs::remove_file(&snap_path);
        cfg.output.side_by_side = true;
        let (sw, sh) =
            export_snapshot_jpeg(&path, 1.0, &snap_path, &cfg, &mut pipeline).unwrap();
        assert_eq!((sw, sh), (640, 480));
        let bytes = std::fs::read(&snap_path).unwrap();
        assert!(bytes.len() > 1024);
        assert_eq!(&bytes[..3], &[0xFF, 0xD8, 0xFF]);
        let _ = std::fs::remove_file(&snap_path);
    }
}
