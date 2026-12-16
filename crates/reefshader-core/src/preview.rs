use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::colour::ColourPipeline;
use crate::config::{GyroflowConfig, ProcessingConfig};
use crate::error::{ReefShaderError, Result};
use crate::stabilize::Stabilizer;
use crate::video::{VideoMetadata, probe_video};

#[derive(Debug, Clone)]
pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    pub processed_rgba8: Vec<u8>,
    pub original_rgba8: Vec<u8>,
    pub frame_time_secs: f64,
    pub frame_index: usize,
    pub process_ms: f64,
    pub lens_profile_name: Option<String>,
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

fn resize_rgba16(
    src: &[u16],
    src_w: u32,
    src_h: u32,
    dst: &mut Vec<u16>,
    dst_w: u32,
    dst_h: u32,
) {
    let dst_len = (dst_w as usize) * (dst_h as usize) * 4;
    dst.resize(dst_len, 0);
    if src_w == dst_w && src_h == dst_h {
        dst.copy_from_slice(src);
        return;
    }
    let sw = src_w as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    for y in 0..dh {
        let sy = ((y as u64) * (src_h as u64) / (dst_h as u64)) as usize;
        let src_row = sy * sw * 4;
        let dst_row = y * dw * 4;
        for x in 0..dw {
            let sx = ((x as u64) * (src_w as u64) / (dst_w as u64)) as usize;
            let s_off = src_row + sx * 4;
            let d_off = dst_row + x * 4;
            dst[d_off..d_off + 4].copy_from_slice(&src[s_off..s_off + 4]);
        }
    }
}

fn rgba16_to_rgba8(src: &[u16]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for (i, &v) in src.iter().enumerate() {
        out[i] = if i % 4 == 3 { 255 } else { (v >> 8) as u8 };
    }
    out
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
    out_size: (u32, u32),
    force_cpu: bool,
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
    to_rgba_scaler: Option<ffmpeg_next::software::scaling::Context>,
    to_rgba_src: Option<(ffmpeg_next::format::Pixel, u32, u32)>,
    src_rgba_frame: Option<ffmpeg_next::frame::Video>,
    cached_frame: Option<CachedRawFrame>,
    stabilizer: Option<CachedStabilizer>,
    stab_src_scratch: Vec<u16>,
    out_rgba_buf: Vec<u16>,
    raw_preview_buf: Vec<u16>,
}

#[cfg(feature = "ffmpeg")]
impl PreviewSession {
    pub fn open(path: &Path) -> Result<Self> {
        use ffmpeg_next::{Rational, Rescale, codec, format, frame, media};

        let metadata = probe_video(path)?;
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

        let decoder = codec::context::Context::from_parameters(stream.parameters())?
            .decoder()
            .video()?;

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
            to_rgba_scaler: None,
            to_rgba_src: None,
            src_rgba_frame: None,
            cached_frame: None,
            stabilizer: None,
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
                let src_fmt = self.decoded_frame.format();
                let src_w = self.decoded_frame.width();
                let src_h = self.decoded_frame.height();
                let src_ts = self.decoded_frame.timestamp().ok_or_else(|| {
                    ReefShaderError::Message(format!(
                        "Decoded preview frame in {} has no timestamp",
                        self.path.display()
                    ))
                })?;

                if self.to_rgba_src != Some((src_fmt, src_w, src_h)) {
                    self.to_rgba_scaler = Some(scaling::Context::get(
                        src_fmt,
                        src_w,
                        src_h,
                        ffmpeg_next::format::Pixel::RGBA64LE,
                        src_w,
                        src_h,
                        scaling::Flags::BILINEAR,
                    )?);
                    self.src_rgba_frame = Some(frame::Video::new(
                        ffmpeg_next::format::Pixel::RGBA64LE,
                        src_w,
                        src_h,
                    ));
                    self.to_rgba_src = Some((src_fmt, src_w, src_h));
                }

                let rgba_frame = self.src_rgba_frame.as_mut().unwrap();
                self.to_rgba_scaler
                    .as_mut()
                    .unwrap()
                    .run(&self.decoded_frame, rgba_frame)?;

                let mut rgba16 = self
                    .cached_frame
                    .take()
                    .map(|c| c.rgba16)
                    .unwrap_or_default();
                crate::video::copy_frame_to_rgba16_buf(rgba_frame, src_w, src_h, &mut rgba16);

                let us = src_ts.rescale(self.video_time_base, Rational(1, 1_000_000));
                let rel_us = (us - self.first_pts_us).max(0);
                let frame_index =
                    ((rel_us as f64 / 1_000_000.0) * self.metadata.fps).round() as usize;

                self.cached_frame = Some(CachedRawFrame {
                    rgba16,
                    width: src_w,
                    height: src_h,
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

        if !streaming {
            pipeline.reset_temporal_state();
        }

        let mut preview_colour_cfg = config.clone();
        preview_colour_cfg.output.side_by_side = false;

        let lens_profile_name = if config.gyroflow.enabled {
            let needs_rebuild = match &self.stabilizer {
                Some(cached) => cached.force_cpu != config.force_cpu,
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

            pipeline.process_rgba16(&mut self.out_rgba_buf, out_w, out_h, &preview_colour_cfg)?;

            resize_rgba16(
                &raw.rgba16,
                src_w,
                src_h,
                &mut self.raw_preview_buf,
                out_w,
                out_h,
            );
            cached_stab.stabilizer.lens_profile_name()
        } else {
            let raw = self.cached_frame.as_ref().unwrap();
            resize_rgba16(
                &raw.rgba16,
                src_w,
                src_h,
                &mut self.raw_preview_buf,
                out_w,
                out_h,
            );
            self.out_rgba_buf.resize(self.raw_preview_buf.len(), 0);
            self.out_rgba_buf.copy_from_slice(&self.raw_preview_buf);

            pipeline.process_rgba16(&mut self.out_rgba_buf, out_w, out_h, &preview_colour_cfg)?;
            self.stabilizer
                .as_ref()
                .and_then(|s| s.stabilizer.lens_profile_name())
        };

        let processed_rgba8 = rgba16_to_rgba8(&self.out_rgba_buf);
        let original_rgba8 = rgba16_to_rgba8(&self.raw_preview_buf);

        Ok(PreviewFrame {
            width: out_w,
            height: out_h,
            processed_rgba8,
            original_rgba8,
            frame_time_secs: (timestamp_us as f64) / 1_000_000.0,
            frame_index,
            process_ms: start.elapsed().as_secs_f64() * 1000.0,
            lens_profile_name,
        })
    }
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

        // Seek to mid-video and render.
        let sought = session.seek_to_secs(2.0).unwrap();
        assert!(sought);
        let frame_mid = session
            .render_current_frame(&cfg, &mut pipeline, (320, 240), false)
            .unwrap();
        assert!(frame_mid.frame_time_secs >= 1.5);
    }
}
