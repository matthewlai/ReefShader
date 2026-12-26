use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::colour::{ColourBackend, ColourPipeline};
use crate::config::{ColourProfile, ProcessingConfig};
use crate::error::{ReefShaderError, Result};
use crate::overlay::DiveOverlayRenderer;
use crate::stabilize::Stabilizer;

#[derive(Debug, Clone)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_ms: f64,
    pub frame_count: usize,
    pub decoder_name: String,
    pub creation_time: Option<String>,
    pub detected_colour_profile: ColourProfile,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderInfo {
    pub name: String,
    pub display_name: String,
    pub hardware: bool,
}

#[derive(Debug, Clone)]
pub struct ProgressFrame {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct TranscodeProgress {
    pub frames_processed: usize,
    pub total_frames: usize,
    pub frame_time_secs: f64,
    pub fps: f64,
    pub preview: Option<ProgressFrame>,
}

#[derive(Debug, Clone)]
pub struct ProcessSummary {
    pub frames_processed: usize,
    pub width: u32,
    pub height: u32,
    pub encoder_name: String,
    pub colour_backend: ColourBackend,
    pub stabilized: bool,
    pub elapsed_secs: f64,
}

#[cfg(feature = "ffmpeg")]
pub fn init_ffmpeg() -> Result<()> {
    ffmpeg_next::init()?;
    Ok(())
}

#[cfg(feature = "ffmpeg")]
fn stream_frame_rate(
    stream: &ffmpeg_next::Stream,
    path: &Path,
) -> Result<ffmpeg_next::Rational> {
    let avg = stream.avg_frame_rate();
    let real = stream.rate();
    if avg.numerator() <= 0
        || avg.denominator() <= 0
        || real.numerator() <= 0
        || real.denominator() <= 0
    {
        return Err(ReefShaderError::Message(format!(
            "Could not determine valid frame rate for {} (avg {}/{}, r_frame_rate {}/{})",
            path.display(),
            avg.numerator(),
            avg.denominator(),
            real.numerator(),
            real.denominator()
        )));
    }

    let avg_fps = f64::from(avg.numerator()) / f64::from(avg.denominator());
    let real_fps = f64::from(real.numerator()) / f64::from(real.denominator());
    // Prefer the canonical r_frame_rate when it agrees closely with avg_frame_rate
    // (avoids noisy container ratios like 8875/177 when the nominal rate is 50/1).
    if real_fps <= 1000.0 && (real_fps - avg_fps).abs() / avg_fps < 0.02 {
        return Ok(real);
    }

    Err(ReefShaderError::Message(format!(
        "Variable frame rate (VFR) video is not supported for {} (avg_frame_rate={:.3} fps [{}/{}], r_frame_rate={:.3} fps [{}/{}])",
        path.display(),
        avg_fps,
        avg.numerator(),
        avg.denominator(),
        real_fps,
        real.numerator(),
        real.denominator()
    )))
}

#[cfg(feature = "ffmpeg")]
pub fn probe_video(path: &Path) -> Result<VideoMetadata> {
    let mut ictx = ffmpeg_next::format::input(path)?;
    let stream = ictx
        .streams()
        .best(ffmpeg_next::media::Type::Video)
        .ok_or_else(|| {
            ReefShaderError::Message(format!("No video stream found in {}", path.display()))
        })?;

    let rate = stream_frame_rate(&stream, path)?;
    let fps = f64::from(rate.numerator()) / f64::from(rate.denominator());

    let codec_params = stream.parameters();
    let decoder = ffmpeg_next::codec::context::Context::from_parameters(codec_params)?;
    let video = decoder.decoder().video()?;

    let raw_duration = ictx.duration();
    let duration_secs = raw_duration as f64 / f64::from(ffmpeg_next::ffi::AV_TIME_BASE);

    let frame_count = stream.frames() as usize;

    let decoder_name = video
        .codec()
        .map(|c| c.name().to_string())
        .unwrap_or_else(|| video.id().name().to_string());

    let creation_time = ictx
        .metadata()
        .get("creation_time")
        .map(|s| s.to_string())
        .or_else(|| stream.metadata().get("creation_time").map(|s| s.to_string()));

    let width = video.width();
    let height = video.height();
    drop(video);
    let detected_colour_profile = detect_colour_profile_in_context(&mut ictx);

    Ok(VideoMetadata {
        width,
        height,
        fps,
        duration_ms: duration_secs * 1000.0,
        frame_count,
        decoder_name,
        creation_time,
        detected_colour_profile,
    })
}

/// Subset of DJI `djmd` (`dvtm_*.proto`) protobuf messages needed to read the recording colour profile.
#[derive(prost::Message)]
struct DjiDvtmPacket {
    #[prost(message, optional, tag = "2")]
    clip_meta: Option<DjiDvtmClipMeta>,
}

#[derive(prost::Message)]
struct DjiDvtmClipMeta {
    #[prost(message, optional, tag = "4")]
    colour_meta: Option<DjiDvtmColourMeta>,
}

#[derive(prost::Message)]
struct DjiDvtmColourMeta {
    #[prost(uint32, optional, tag = "1")]
    color_mode: Option<u32>,
}

/// Parses a DJI `djmd` (`dvtm_*.proto`) protobuf packet to detect the recording colour profile.
/// Field path `2 -> 4 -> 1` stores `RecordingColorProfile` (`19` = D-Log M).
pub(crate) fn detect_dji_colour_profile_from_djmd(data: &[u8]) -> Option<ColourProfile> {
    use prost::Message;

    const DJI_COLOR_MODE_D_LOG_M: u32 = 19;
    let packet = DjiDvtmPacket::decode(data).ok()?;
    let color_mode = packet.clip_meta?.colour_meta?.color_mode?;
    if color_mode == DJI_COLOR_MODE_D_LOG_M {
        Some(ColourProfile::DjiDLogM)
    } else {
        Some(ColourProfile::Rec709)
    }
}

#[cfg(feature = "ffmpeg")]
fn detect_colour_profile_in_context(
    ictx: &mut ffmpeg_next::format::context::Input,
) -> ColourProfile {
    // We currently only support detecting DJI D-Log M from the `djmd` stream.
    // Everything else is assumed to be Rec.709.
    let djmd_tag = u32::from_le_bytes(*b"djmd");
    let djmd_idx = ictx.streams().find_map(|s| {
        let tag = unsafe { (*s.parameters().as_ptr()).codec_tag };
        let is_djmd = tag == djmd_tag
            || s.metadata()
                .get("handler_name")
                .is_some_and(|h| h.eq_ignore_ascii_case("CAM meta"));
        is_djmd.then_some(s.index())
    });
    let Some(djmd_idx) = djmd_idx else {
        return ColourProfile::Rec709;
    };

    for (scanned, (stream, packet)) in ictx.packets().enumerate() {
        if stream.index() == djmd_idx {
            if let Some(data) = packet.data() {
                if let Some(profile) = detect_dji_colour_profile_from_djmd(data) {
                    return profile;
                }
            }
            break;
        }
        if scanned >= 128 {
            break;
        }
    }
    ColourProfile::Rec709
}

#[cfg(feature = "ffmpeg")]
pub fn detect_colour_profile(path: &Path) -> ColourProfile {
    ffmpeg_next::format::input(path)
        .map(|mut ictx| detect_colour_profile_in_context(&mut ictx))
        .unwrap_or(ColourProfile::Rec709)
}

#[cfg(not(feature = "ffmpeg"))]
pub fn detect_colour_profile(_path: &Path) -> ColourProfile {
    ColourProfile::Rec709
}

/// Fast metadata-only probe that extracts `creation_time` without initializing a video decoder.
#[cfg(feature = "ffmpeg")]
pub fn probe_creation_time(path: &Path) -> Result<Option<String>> {
    let ictx = ffmpeg_next::format::input(path)?;
    if let Some(ct) = ictx.metadata().get("creation_time") {
        return Ok(Some(ct.to_string()));
    }
    if let Some(stream) = ictx.streams().best(ffmpeg_next::media::Type::Video) {
        if let Some(ct) = stream.metadata().get("creation_time") {
            return Ok(Some(ct.to_string()));
        }
    }
    Ok(None)
}

#[cfg(not(feature = "ffmpeg"))]
pub fn probe_creation_time(_path: &Path) -> Result<Option<String>> {
    Err(ReefShaderError::Message(
        "Built without ffmpeg feature".to_string(),
    ))
}

pub fn compute_output_dimensions(
    src_w: u32,
    src_h: u32,
    config: &ProcessingConfig,
) -> Result<(u32, u32)> {
    if src_w == 0 || src_h == 0 {
        return Err(ReefShaderError::Message(format!(
            "Invalid source video dimensions: {src_w}x{src_h}"
        )));
    }
    let src_aspect = f64::from(src_w) / f64::from(src_h);
    let target_aspect = config.output.aspect_ratio.ratio().unwrap_or(src_aspect);

    let (w, h) = if config.scaling.enabled {
        let target_w = config.scaling.width.ok_or_else(|| {
            ReefShaderError::Message(
                "Scaling is enabled but no target width was specified".to_string(),
            )
        })?;
        if target_w == 0 {
            return Err(ReefShaderError::Message(
                "Scaling target width must be greater than 0".to_string(),
            ));
        }
        let target_h = (f64::from(target_w) / target_aspect).round() as u32;
        if target_h == 0 {
            return Err(ReefShaderError::Message(format!(
                "Computed output height is 0 for source {src_w}x{src_h} scaled to width {target_w}"
            )));
        }
        (target_w, target_h)
    } else if config.output.aspect_ratio.ratio().is_none() {
        (src_w, src_h)
    } else if src_aspect >= target_aspect {
        let target_w = (f64::from(src_h) * target_aspect).round() as u32;
        if target_w == 0 {
            return Err(ReefShaderError::Message(format!(
                "Computed output width is 0 for source {src_w}x{src_h} with aspect ratio {}",
                config.output.aspect_ratio.label()
            )));
        }
        (target_w, src_h)
    } else {
        let target_h = (f64::from(src_w) / target_aspect).round() as u32;
        if target_h == 0 {
            return Err(ReefShaderError::Message(format!(
                "Computed output height is 0 for source {src_w}x{src_h} with aspect ratio {}",
                config.output.aspect_ratio.label()
            )));
        }
        (src_w, target_h)
    };
    // YUV420P requires even dimensions.
    let even_w = (w + 1) & !1;
    let even_h = (h + 1) & !1;
    Ok((even_w, even_h))
}

#[cfg(feature = "ffmpeg")]
const ENCODER_CANDIDATES: &[(&str, &str, bool)] = &[
    ("hevc_videotoolbox", "HEVC (Apple VideoToolbox)", true),
    ("h264_videotoolbox", "H.264 (Apple VideoToolbox)", true),
    ("hevc_nvenc", "HEVC (NVIDIA NVENC)", true),
    ("h264_nvenc", "H.264 (NVIDIA NVENC)", true),
    ("hevc_vaapi", "HEVC (VA-API)", true),
    ("h264_vaapi", "H.264 (VA-API)", true),
    ("hevc_qsv", "HEVC (Intel QuickSync)", true),
    ("h264_qsv", "H.264 (Intel QuickSync)", true),
    ("libx265", "HEVC (libx265 Software)", false),
    ("libx264", "H.264 (libx264 Software)", false),
];

#[cfg(feature = "ffmpeg")]
fn open_video_encoder(
    encode: &crate::config::EncodeConfig,
    width: u32,
    height: u32,
    fps_rational: ffmpeg_next::Rational,
    enc_time_base: ffmpeg_next::Rational,
    global_header: bool,
) -> Result<(String, ffmpeg_next::encoder::Video)> {
    use crate::config::{RateControlMode, encoder_quality_spec};

    if width == 0 || height == 0 {
        return Err(ReefShaderError::Message(format!(
            "Invalid encoder dimensions: {width}x{height}"
        )));
    }
    if encode.rate_control == RateControlMode::Bitrate && encode.bitrate_mbps == 0 {
        return Err(ReefShaderError::Message(
            "Target bitrate must be greater than 0 Mbps".to_string(),
        ));
    }

    let candidates: Vec<&str> = if let Some(ref name) = encode.codec {
        vec![name.as_str()]
    } else {
        ENCODER_CANDIDATES.iter().map(|&(name, _, _)| name).collect()
    };

    let mut last_err: Option<String> = None;
    for name in candidates {
        let Some(codec) = ffmpeg_next::encoder::find_by_name(name) else {
            last_err = Some(format!("Encoder '{name}' not found in FFmpeg"));
            continue;
        };

        let ctx = ffmpeg_next::codec::context::Context::new_with_codec(codec);
        let mut video = match ctx.encoder().video() {
            Ok(v) => v,
            Err(e) => {
                last_err = Some(format!("Failed to create video encoder '{name}': {e}"));
                continue;
            }
        };

        let pix_fmt = match encode.bit_depth {
            crate::config::OutputBitDepth::Bit8 => ffmpeg_next::format::Pixel::YUV420P,
            crate::config::OutputBitDepth::Bit10 => match name {
                "libx264" | "libx265" => ffmpeg_next::format::Pixel::YUV420P10LE,
                _ => ffmpeg_next::format::Pixel::P010LE,
            },
        };
        if encode.bit_depth == crate::config::OutputBitDepth::Bit10
            && crate::config::is_h264_encoder(name)
        {
            log::warn!(
                "10-bit H.264 ({name}) is not well supported by most players or hardware encoders; consider HEVC for 10-bit output"
            );
        }

        video.set_width(width);
        video.set_height(height);
        video.set_format(pix_fmt);
        video.set_colorspace(ffmpeg_next::color::Space::BT709);
        video.set_color_range(ffmpeg_next::color::Range::MPEG);
        unsafe {
            let ptr = video.as_mut_ptr();
            (*ptr).color_primaries = ffmpeg_next::ffi::AVColorPrimaries::AVCOL_PRI_BT709;
            (*ptr).color_trc = ffmpeg_next::ffi::AVColorTransferCharacteristic::AVCOL_TRC_BT709;
        }
        video.set_frame_rate(Some(fps_rational));
        video.set_time_base(enc_time_base);
        if global_header {
            video.set_flags(ffmpeg_next::codec::Flags::GLOBAL_HEADER);
        }

        let mut opts = ffmpeg_next::Dictionary::new();
        if encode.bit_depth == crate::config::OutputBitDepth::Bit10 {
            if name.contains("hevc") || name == "libx265" {
                opts.set("profile", "main10");
            } else if name == "libx264" {
                opts.set("profile", "high10");
            }
        }
        if name == "libx264" || name == "libx265" {
            opts.set("preset", "medium");
        }
        if name == "libx265" {
            opts.set("x265-params", "log-level=error");
        }

        match encode.rate_control {
            RateControlMode::Bitrate => {
                video.set_bit_rate((encode.bitrate_mbps as usize) * 1_000_000);
            }
            RateControlMode::Quality => {
                let Some(spec) = encoder_quality_spec(name) else {
                    return Err(ReefShaderError::Message(format!(
                        "Quality-based rate control is not configured for encoder '{name}'"
                    )));
                };
                let q = encode.quality.unwrap_or(spec.default);
                if q < spec.min || q > spec.max {
                    return Err(ReefShaderError::Message(format!(
                        "Quality value {q} is out of range for encoder '{name}' ({}: {}..={})",
                        spec.param_label, spec.min, spec.max
                    )));
                }
                video.set_bit_rate(0);
                match name {
                    // videotoolboxenc.c divides global_quality by 100.0 when AV_CODEC_FLAG_QSCALE is unset.
                    "hevc_videotoolbox" | "h264_videotoolbox" => unsafe {
                        (*video.as_mut_ptr()).global_quality = q as i32;
                    },
                    // qsvenc.c selects MFX_RATECONTROL_ICQ when global_quality > 0 and QSCALE is unset.
                    "hevc_qsv" | "h264_qsv" => unsafe {
                        (*video.as_mut_ptr()).global_quality = q as i32;
                    },
                    "hevc_nvenc" | "h264_nvenc" => {
                        opts.set("rc", "vbr");
                        opts.set("cq", &q.to_string());
                    }
                    "hevc_vaapi" | "h264_vaapi" => {
                        opts.set("rc_mode", "CQP");
                        opts.set("qp", &q.to_string());
                    }
                    "libx265" | "libx264" => {
                        opts.set("crf", &q.to_string());
                    }
                    _ => unreachable!("encoder_quality_spec returned Some for unknown encoder"),
                }
            }
        }

        match video.open_with(opts) {
            Ok(opened) => return Ok((name.to_string(), opened)),
            Err(e) => {
                last_err = Some(format!("Failed to open encoder '{name}': {e}"));
            }
        }
    }

    Err(ReefShaderError::Message(last_err.unwrap_or_else(|| {
        "No usable video encoder found".to_string()
    })))
}

#[cfg(feature = "ffmpeg")]
pub fn available_encoders() -> Vec<EncoderInfo> {
    let fps = ffmpeg_next::Rational(30, 1);
    let tb = ffmpeg_next::Rational(1, 30);
    let mut result = Vec::new();
    for &(name, display_name, hardware) in ENCODER_CANDIDATES {
        let probe_cfg = crate::config::EncodeConfig {
            codec: Some(name.to_string()),
            bit_depth: crate::config::OutputBitDepth::Bit8,
            rate_control: crate::config::RateControlMode::Bitrate,
            bitrate_mbps: 5,
            quality: None,
        };
        if open_video_encoder(&probe_cfg, 320, 240, fps, tb, false).is_ok() {
            result.push(EncoderInfo {
                name: name.to_string(),
                display_name: display_name.to_string(),
                hardware,
            });
        }
    }
    result
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn configure_sws_bt709(
    scaler: &mut ffmpeg_next::software::scaling::Context,
    src_full_range: bool,
    dst_full_range: bool,
) {
    unsafe {
        let coeffs = ffmpeg_next::ffi::sws_getCoefficients(ffmpeg_next::ffi::SWS_CS_ITU709);
        ffmpeg_next::ffi::sws_setColorspaceDetails(
            scaler.as_mut_ptr(),
            coeffs,
            i32::from(src_full_range),
            coeffs,
            i32::from(dst_full_range),
            0,
            1 << 16,
            1 << 16,
        );
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn copy_frame_to_rgba16_buf(
    frame: &ffmpeg_next::frame::Video,
    width: u32,
    height: u32,
    dst: &mut Vec<u16>,
) {
    let w = width as usize;
    let h = height as usize;
    let row_u16s = w * 4;
    dst.resize(h * row_u16s, 0);
    let stride = frame.stride(0);
    let src_bytes = frame.data(0);
    for y in 0..h {
        let src_row = &src_bytes[y * stride..y * stride + row_u16s * 2];
        let dst_row = &mut dst[y * row_u16s..(y + 1) * row_u16s];
        bytemuck::cast_slice_mut(dst_row).copy_from_slice(src_row);
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn overlay_left_half_rgba16(raw_src: &[u16], dst: &mut [u16], width: u32, height: u32) {
    let w = width as usize;
    let h = height as usize;
    let half_u16s = (w / 2) * 4;
    let row_u16s = w * 4;
    for y in 0..h {
        let row_start = y * row_u16s;
        dst[row_start..row_start + half_u16s]
            .copy_from_slice(&raw_src[row_start..row_start + half_u16s]);
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn rgba16_to_rgba8_downsampled(
    src: &[u16],
    src_w: u32,
    src_h: u32,
    max_w: u32,
    max_h: u32,
) -> ProgressFrame {
    let scale = (f64::from(max_w) / f64::from(src_w))
        .min(f64::from(max_h) / f64::from(src_h))
        .min(1.0);
    let dst_w = ((f64::from(src_w) * scale).round() as u32).max(1);
    let dst_h = ((f64::from(src_h) * scale).round() as u32).max(1);
    let mut rgba8 = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];

    if dst_w == src_w && dst_h == src_h {
        for (dst, &s) in rgba8.iter_mut().zip(src.iter()) {
            *dst = (s >> 8) as u8;
        }
    } else {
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
                rgba8[d_off] = (src[s_off] >> 8) as u8;
                rgba8[d_off + 1] = (src[s_off + 1] >> 8) as u8;
                rgba8[d_off + 2] = (src[s_off + 2] >> 8) as u8;
                rgba8[d_off + 3] = 255;
            }
        }
    }

    ProgressFrame {
        width: dst_w,
        height: dst_h,
        rgba8,
    }
}

#[cfg(feature = "ffmpeg")]
pub fn transcode_video(
    input: &Path,
    output: &Path,
    config: &ProcessingConfig,
    pipeline: &mut ColourPipeline,
    stabilizer: Option<&Stabilizer>,
) -> Result<ProcessSummary> {
    transcode_video_with_progress(input, output, config, pipeline, stabilizer, None, None, None)
}

#[cfg(feature = "ffmpeg")]
#[allow(clippy::too_many_arguments)]
pub fn transcode_video_with_progress(
    input: &Path,
    output: &Path,
    config: &ProcessingConfig,
    pipeline: &mut ColourPipeline,
    stabilizer: Option<&Stabilizer>,
    mut overlay: Option<&mut DiveOverlayRenderer>,
    cancel: Option<&AtomicBool>,
    mut on_progress: Option<&mut dyn FnMut(TranscodeProgress)>,
) -> Result<ProcessSummary> {
    use ffmpeg_next::{Packet, Rational, Rescale, codec, encoder, format, frame, media, picture, software::scaling};

    let start = Instant::now();
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    pipeline.set_detected_colour_profile(Some(detect_colour_profile(input)));

    let mut ictx = format::input(input)?;
    let mut octx = format::output(output)?;
    let global_header = octx.format().flags().contains(format::Flags::GLOBAL_HEADER);

    let best_video_idx = ictx
        .streams()
        .best(media::Type::Video)
        .map(|s| s.index())
        .ok_or_else(|| {
            ReefShaderError::Message(format!("No video stream found in {}", input.display()))
        })?;

    let mut stream_mapping: Vec<isize> = vec![-1; ictx.nb_streams() as usize];
    let mut ist_time_bases: Vec<Rational> = vec![Rational(0, 1); ictx.nb_streams() as usize];
    let mut ost_time_bases: Vec<Rational> = Vec::new();

    struct VideoStreamState {
        decoder: ffmpeg_next::decoder::Video,
        encoder: ffmpeg_next::encoder::Video,
        encoder_name: String,
        out_video_idx: usize,
        in_video_tb: Rational,
        enc_time_base: Rational,
        out_w: u32,
        out_h: u32,
    }

    let mut video_state: Option<VideoStreamState> = None;

    let mut ost_index = 0usize;
    for (ist_idx, ist) in ictx.streams().enumerate() {
        ist_time_bases[ist_idx] = ist.time_base();
        let medium = ist.parameters().medium();

        if ist_idx == best_video_idx {
            let mut dec_ctx = codec::context::Context::from_parameters(ist.parameters())?;
            dec_ctx.set_threading(ffmpeg_next::threading::Config {
                kind: ffmpeg_next::threading::Type::Frame,
                count: 0,
            });
            let dec = dec_ctx.decoder().video()?;
            let (out_w, out_h) = compute_output_dimensions(dec.width(), dec.height(), config)?;

            let fps_rational = stream_frame_rate(&ist, input)?;
            let enc_time_base = fps_rational.invert();
            let in_video_tb = ist.time_base();

            let (name, opened_enc) = open_video_encoder(
                &config.encode,
                out_w,
                out_h,
                fps_rational,
                enc_time_base,
                global_header,
            )?;

            let mut ost = octx.add_stream(encoder::find_by_name(&name))?;
            ost.set_parameters(&opened_enc);
            ost.set_time_base(enc_time_base);
            ost.set_avg_frame_rate(fps_rational);
            if name.contains("hevc") || name.contains("265") {
                unsafe {
                    (*ost.parameters().as_mut_ptr()).codec_tag = u32::from_le_bytes(*b"hvc1");
                }
            }

            stream_mapping[ist_idx] = ost_index as isize;
            let out_video_idx = ost_index;
            ost_index += 1;
            video_state = Some(VideoStreamState {
                decoder: dec,
                encoder: opened_enc,
                encoder_name: name,
                out_video_idx,
                in_video_tb,
                enc_time_base,
                out_w,
                out_h,
            });
        } else if medium == media::Type::Audio {
            let mut ost = octx.add_stream(encoder::find(codec::Id::None))?;
            ost.set_parameters(ist.parameters());
            unsafe {
                (*ost.parameters().as_mut_ptr()).codec_tag = 0;
            }
            stream_mapping[ist_idx] = ost_index as isize;
            ost_index += 1;
        }
    }

    let VideoStreamState {
        mut decoder,
        mut encoder,
        encoder_name,
        out_video_idx,
        in_video_tb,
        enc_time_base,
        out_w,
        out_h,
    } = video_state.ok_or_else(|| {
        ReefShaderError::Message(format!(
            "Failed to initialize video stream for {}",
            input.display()
        ))
    })?;

    octx.set_metadata(ictx.metadata().to_owned());
    let is_mp4_family = output
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "mov" | "m4v"));
    if is_mp4_family {
        let mut mux_opts = ffmpeg_next::Dictionary::new();
        mux_opts.set("movflags", "faststart");
        octx.write_header_with(mux_opts)?;
    } else {
        octx.write_header()?;
    }

    for ost in octx.streams() {
        ost_time_bases.push(ost.time_base());
    }
    let out_video_tb = ost_time_bases[out_video_idx];

    let mut to_rgba_scaler: Option<scaling::Context> = None;
    let mut to_rgba_src: Option<(ffmpeg_next::format::Pixel, u32, u32)> = None;

    let mut decoded = frame::Video::empty();
    let mut src_rgba_frame: Option<frame::Video> = None;
    let mut yuv_frame = frame::Video::new(encoder.format(), out_w, out_h);
    yuv_frame.set_color_space(ffmpeg_next::color::Space::BT709);
    yuv_frame.set_color_range(ffmpeg_next::color::Range::MPEG);
    unsafe {
        let ptr = yuv_frame.as_mut_ptr();
        (*ptr).color_primaries = ffmpeg_next::ffi::AVColorPrimaries::AVCOL_PRI_BT709;
        (*ptr).color_trc = ffmpeg_next::ffi::AVColorTransferCharacteristic::AVCOL_TRC_BT709;
    }
    config.crop.validate()?;

    let mut src_rgba_buf: Vec<u16> = Vec::new();
    let mut full_rgba_buf: Vec<u16> = Vec::new();
    let mut out_rgba_buf: Vec<u16> = vec![0u16; (out_w as usize) * (out_h as usize) * 4];
    let mut raw_sbs_buf: Vec<u16> = Vec::new();

    // Always run colour correction on the full frame without side-by-side splitting so white
    // balance and exposure match the uncropped preview; overlay the raw left half after crop.
    let mut colour_config = config.clone();
    if config.output.side_by_side {
        colour_config.output.side_by_side = false;
    }

    let meta_total_frames = {
        let stream = ictx.stream(best_video_idx).ok_or_else(|| {
            ReefShaderError::Message(format!("No video stream found in {}", input.display()))
        })?;
        if stream.frames() > 0 {
            stream.frames() as usize
        } else {
            let rate = stream_frame_rate(&stream, input)?;
            let fps = f64::from(rate.numerator()) / f64::from(rate.denominator());
            let duration_secs = ictx.duration() as f64 / f64::from(ffmpeg_next::ffi::AV_TIME_BASE);
            ((duration_secs * fps).round() as usize).max(1)
        }
    };

    let mut frames_processed = 0usize;
    let mut last_pts: Option<i64> = None;
    let mut first_pts_us: Option<i64> = None;
    let mut last_progress_emit = Instant::now() - Duration::from_secs(1);

    let do_prof = std::env::var("REEFSHADER_PROFILE")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false);
    let mut prof_sws_in_ms = 0.0f64;
    let mut prof_stab_ms = 0.0f64;
    let mut prof_colour_ms = 0.0f64;
    let mut prof_overlay_ms = 0.0f64;
    let mut prof_sws_out_ms = 0.0f64;
    let mut prof_encode_ms = 0.0f64;

    let drain_encoded = |enc: &mut ffmpeg_next::encoder::Video,
                         octx: &mut format::context::Output|
     -> Result<()> {
        let mut encoded = Packet::empty();
        while enc.receive_packet(&mut encoded).is_ok() {
            encoded.set_stream(out_video_idx);
            if encoded.duration() <= 0 {
                encoded.set_duration(1);
            }
            encoded.rescale_ts(enc_time_base, out_video_tb);
            encoded.write_interleaved(octx)?;
        }
        Ok(())
    };

    let mut process_decoded = |dec: &mut ffmpeg_next::decoder::Video,
                               enc: &mut ffmpeg_next::encoder::Video,
                               octx: &mut format::context::Output|
     -> Result<()> {
        while dec.receive_frame(&mut decoded).is_ok() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(ReefShaderError::Cancelled);
            }
            let src_fmt = decoded.format();
            let src_w = decoded.width();
            let src_h = decoded.height();

            let src_ts = decoded.timestamp().ok_or_else(|| {
                ReefShaderError::Message(format!(
                    "Decoded video frame {frames_processed} in {} has no timestamp",
                    input.display()
                ))
            })?;

            let crop_rect = crate::crop::compute_crop_rect(
                src_w,
                src_h,
                config.output.aspect_ratio,
                &config.crop,
            )?;

            let can_use_gpu_yuv = !config.force_cpu
                && !config.output.side_by_side
                && pipeline.backend() == ColourBackend::Wgpu;
            let stride_aligned =
                (src_w as usize * 8) % (wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize) == 0;

            let mut handled_on_gpu = false;
            if can_use_gpu_yuv {
                if let Some(stab) = stabilizer {
                    if stride_aligned {
                        let us = src_ts.rescale(in_video_tb, Rational(1, 1_000_000));
                        let base = *first_pts_us.get_or_insert(us);
                        if us < base {
                            return Err(ReefShaderError::Message(format!(
                                "Non-monotonic frame timestamp at frame {frames_processed}: {us} us < initial {base} us"
                            )));
                        }
                        let frame_ts_us = us - base;

                        let t_sws_in = Instant::now();
                        if let Some((device, queue, src_tex, dst_buf)) =
                            pipeline.upload_yuv_for_stabilizer(&decoded)
                        {
                            if do_prof {
                                prof_sws_in_ms += t_sws_in.elapsed().as_secs_f64() * 1000.0;
                            }
                            let t_stab = Instant::now();
                            stab.stabilize_wgpu_texture_to_wgpu_buffer(
                                frame_ts_us,
                                frames_processed,
                                src_tex,
                                (src_w, src_h),
                                dst_buf,
                                (src_w, src_h),
                                device,
                                queue,
                            )?;
                            if do_prof {
                                prof_stab_ms += t_stab.elapsed().as_secs_f64() * 1000.0;
                            }
                            let t_col = Instant::now();
                            pipeline.process_gpu_input_and_crop_rgba16(
                                src_w,
                                src_h,
                                crop_rect,
                                &mut out_rgba_buf,
                                out_w,
                                out_h,
                                &colour_config,
                            )?;
                            if do_prof {
                                prof_colour_ms += t_col.elapsed().as_secs_f64() * 1000.0;
                            }
                            handled_on_gpu = true;
                        }
                    }
                } else {
                    let t_sws_in = Instant::now();
                    if pipeline.upload_yuv_to_gpu_input(&decoded) {
                        if do_prof {
                            prof_sws_in_ms += t_sws_in.elapsed().as_secs_f64() * 1000.0;
                        }
                        let t_col = Instant::now();
                        pipeline.process_gpu_input_and_crop_rgba16(
                            src_w,
                            src_h,
                            crop_rect,
                            &mut out_rgba_buf,
                            out_w,
                            out_h,
                            &colour_config,
                        )?;
                        if do_prof {
                            prof_colour_ms += t_col.elapsed().as_secs_f64() * 1000.0;
                        }
                        handled_on_gpu = true;
                    }
                }
            }

            if !handled_on_gpu {
                let t_sws_in = Instant::now();
                if !crate::yuv::yuv_frame_to_rgba16(&decoded, &mut src_rgba_buf) {
                    if to_rgba_src != Some((src_fmt, src_w, src_h)) {
                        let mut scaler = scaling::Context::get(
                            src_fmt,
                            src_w,
                            src_h,
                            ffmpeg_next::format::Pixel::RGBA64LE,
                            src_w,
                            src_h,
                            scaling::Flags::BILINEAR,
                        )?;
                        let src_full = decoded.color_range() == ffmpeg_next::color::Range::JPEG;
                        configure_sws_bt709(&mut scaler, src_full, true);
                        to_rgba_scaler = Some(scaler);
                        src_rgba_frame =
                            Some(frame::Video::new(ffmpeg_next::format::Pixel::RGBA64LE, src_w, src_h));
                        to_rgba_src = Some((src_fmt, src_w, src_h));
                    }

                    let src_frame = src_rgba_frame.as_mut().unwrap();
                    to_rgba_scaler
                        .as_mut()
                        .unwrap()
                        .run(&decoded, src_frame)?;
                    copy_frame_to_rgba16_buf(src_frame, src_w, src_h, &mut src_rgba_buf);
                }
                if do_prof {
                    prof_sws_in_ms += t_sws_in.elapsed().as_secs_f64() * 1000.0;
                }

                if let Some(stab) = stabilizer {
                    let us = src_ts.rescale(in_video_tb, Rational(1, 1_000_000));
                    let base = *first_pts_us.get_or_insert(us);
                    if us < base {
                        return Err(ReefShaderError::Message(format!(
                            "Non-monotonic frame timestamp at frame {frames_processed}: {us} us < initial {base} us"
                        )));
                    }
                    let frame_ts_us = us - base;

                    let use_gpu_handoff = !config.force_cpu
                        && pipeline.backend() == ColourBackend::Wgpu
                        && stride_aligned;

                    if use_gpu_handoff {
                        let t_stab = Instant::now();
                        let (device, queue, in_buf) = pipeline
                            .gpu_input_target(src_w, src_h)
                            .expect("Wgpu colour pipeline must provide GPU input target");
                        stab.stabilize_rgba16_to_wgpu_buffer(
                            frame_ts_us,
                            frames_processed,
                            &mut src_rgba_buf,
                            (src_w, src_h),
                            in_buf,
                            (src_w, src_h),
                            device,
                            queue,
                        )?;
                        if do_prof {
                            prof_stab_ms += t_stab.elapsed().as_secs_f64() * 1000.0;
                        }
                        let t_col = Instant::now();
                        pipeline.process_gpu_input_and_crop_rgba16(
                            src_w,
                            src_h,
                            crop_rect,
                            &mut out_rgba_buf,
                            out_w,
                            out_h,
                            &colour_config,
                        )?;
                        if do_prof {
                            prof_colour_ms += t_col.elapsed().as_secs_f64() * 1000.0;
                        }
                    } else {
                        let t_stab = Instant::now();
                        full_rgba_buf.resize(src_rgba_buf.len(), 0);
                        stab.stabilize_rgba16(
                            frame_ts_us,
                            frames_processed,
                            &mut src_rgba_buf,
                            (src_w, src_h),
                            &mut full_rgba_buf,
                            (src_w, src_h),
                        )?;
                        if do_prof {
                            prof_stab_ms += t_stab.elapsed().as_secs_f64() * 1000.0;
                        }
                        let t_col = Instant::now();
                        pipeline.process_and_crop_rgba16(
                            &full_rgba_buf,
                            src_w,
                            src_h,
                            crop_rect,
                            &mut out_rgba_buf,
                            out_w,
                            out_h,
                            &colour_config,
                        )?;
                        if do_prof {
                            prof_colour_ms += t_col.elapsed().as_secs_f64() * 1000.0;
                        }
                    }
                } else {
                    let t_col = Instant::now();
                    pipeline.process_and_crop_rgba16(
                        &src_rgba_buf,
                        src_w,
                        src_h,
                        crop_rect,
                        &mut out_rgba_buf,
                        out_w,
                        out_h,
                        &colour_config,
                    )?;
                    if do_prof {
                        prof_colour_ms += t_col.elapsed().as_secs_f64() * 1000.0;
                    }
                }
            }

            if config.output.side_by_side {
                crate::crop::crop_and_resize_rgba16(
                    &src_rgba_buf,
                    src_w,
                    src_h,
                    crop_rect,
                    &mut raw_sbs_buf,
                    out_w,
                    out_h,
                )?;
                overlay_left_half_rgba16(&raw_sbs_buf, &mut out_rgba_buf, out_w, out_h);
            }

            if let Some(ov) = overlay.as_deref_mut() {
                let t_ov = Instant::now();
                let us = src_ts.rescale(in_video_tb, Rational(1, 1_000_000));
                let base = *first_pts_us.get_or_insert(us);
                let frame_time_secs = ((us - base).max(0) as f64) / 1_000_000.0;
                ov.composite_rgba16(&mut out_rgba_buf, out_w, out_h, frame_time_secs)?;
                if do_prof {
                    prof_overlay_ms += t_ov.elapsed().as_secs_f64() * 1000.0;
                }
            }

            let t_sws_out = Instant::now();
            crate::yuv::rgba16_to_yuv_frame(&out_rgba_buf, out_w, out_h, &mut yuv_frame);
            if do_prof {
                prof_sws_out_ms += t_sws_out.elapsed().as_secs_f64() * 1000.0;
            }

            let mut pts = src_ts.rescale(in_video_tb, enc_time_base);
            if let Some(prev) = last_pts {
                if pts <= prev {
                    pts = prev + 1;
                }
            }
            last_pts = Some(pts);

            yuv_frame.set_pts(Some(pts));
            unsafe {
                (*yuv_frame.as_mut_ptr()).duration = 1;
            }
            yuv_frame.set_kind(picture::Type::None);

            let t_enc = Instant::now();
            enc.send_frame(&yuv_frame)?;
            drain_encoded(enc, octx)?;
            if do_prof {
                prof_encode_ms += t_enc.elapsed().as_secs_f64() * 1000.0;
            }

            frames_processed += 1;
            if frames_processed % 100 == 0 {
                log::info!("Processed {} frames...", frames_processed);
            }

            if let Some(cb) = on_progress.as_deref_mut() {
                let now = Instant::now();
                if now.duration_since(last_progress_emit) >= Duration::from_millis(100)
                    || frames_processed == 1
                {
                    last_progress_emit = now;
                    let elapsed = start.elapsed().as_secs_f64().max(1e-6);
                    let us = src_ts.rescale(in_video_tb, Rational(1, 1_000_000));
                    let base = *first_pts_us.get_or_insert(us);
                    let frame_time_secs = ((us - base).max(0) as f64) / 1_000_000.0;
                    let preview = Some(rgba16_to_rgba8_downsampled(
                        &out_rgba_buf,
                        out_w,
                        out_h,
                        960,
                        540,
                    ));
                    cb(TranscodeProgress {
                        frames_processed,
                        total_frames: meta_total_frames,
                        frame_time_secs,
                        fps: frames_processed as f64 / elapsed,
                        preview,
                    });
                }
            }
        }
        Ok(())
    };

    let run_result: Result<()> = (|| {
        for (stream, mut packet) in ictx.packets() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(ReefShaderError::Cancelled);
            }
            let ist_idx = stream.index();
            let ost_idx = stream_mapping[ist_idx];
            if ost_idx < 0 {
                continue;
            }
            if ist_idx == best_video_idx {
                decoder.send_packet(&packet)?;
                process_decoded(&mut decoder, &mut encoder, &mut octx)?;
            } else {
                let ost_tb = ost_time_bases[ost_idx as usize];
                packet.rescale_ts(ist_time_bases[ist_idx], ost_tb);
                packet.set_position(-1);
                packet.set_stream(ost_idx as usize);
                packet.write_interleaved(&mut octx)?;
            }
        }

        decoder.send_eof()?;
        process_decoded(&mut decoder, &mut encoder, &mut octx)?;

        encoder.send_eof()?;
        drain_encoded(&mut encoder, &mut octx)?;

        octx.write_trailer()?;
        Ok(())
    })();

    drop(octx);

    if let Err(err) = run_result {
        if matches!(err, ReefShaderError::Cancelled) {
            let _ = std::fs::remove_file(output);
        }
        return Err(err);
    }

    if let Some(cb) = on_progress.as_deref_mut() {
        let elapsed = start.elapsed().as_secs_f64().max(1e-6);
        cb(TranscodeProgress {
            frames_processed,
            total_frames: frames_processed.max(meta_total_frames),
            frame_time_secs: 0.0,
            fps: frames_processed as f64 / elapsed,
            preview: None,
        });
    }

    if frames_processed == 0 {
        return Err(ReefShaderError::Message(format!(
            "No video frames decoded from {}",
            input.display()
        )));
    }

    let elapsed_secs = start.elapsed().as_secs_f64();
    if do_prof {
        let n = frames_processed as f64;
        let total_ms = elapsed_secs * 1000.0 / n;
        let accounted = (prof_sws_in_ms
            + prof_stab_ms
            + prof_colour_ms
            + prof_overlay_ms
            + prof_sws_out_ms
            + prof_encode_ms)
            / n;
        eprintln!(
            "\n=== Video Pipeline Profile (avg over {} frames, {}x{}) ===",
            frames_processed, out_w, out_h
        );
        eprintln!("  sws_scale in + copy:  {:6.2} ms", prof_sws_in_ms / n);
        eprintln!("  Gyroflow stabilize:   {:6.2} ms", prof_stab_ms / n);
        eprintln!("  Colour + GPU resize:  {:6.2} ms", prof_colour_ms / n);
        if prof_overlay_ms > 0.0 {
            eprintln!("  Dive overlay:         {:6.2} ms", prof_overlay_ms / n);
        }
        eprintln!("  copy + sws_scale out: {:6.2} ms", prof_sws_out_ms / n);
        eprintln!("  FFmpeg encode + mux:  {:6.2} ms", prof_encode_ms / n);
        eprintln!("  Decode + misc:        {:6.2} ms", (total_ms - accounted).max(0.0));
        eprintln!("  TOTAL per frame:      {:6.2} ms ({:.1} fps)", total_ms, 1000.0 / total_ms);
        eprintln!("==========================================================");
    }

    Ok(ProcessSummary {
        frames_processed,
        width: out_w,
        height: out_h,
        encoder_name,
        colour_backend: pipeline.backend(),
        stabilized: stabilizer.is_some(),
        elapsed_secs,
    })
}

#[cfg(not(feature = "ffmpeg"))]
pub fn init_ffmpeg() -> Result<()> {
    Ok(())
}

#[cfg(not(feature = "ffmpeg"))]
pub fn probe_video(_path: &Path) -> Result<VideoMetadata> {
    Err(ReefShaderError::Message(
        "Built without ffmpeg feature".to_string(),
    ))
}

#[cfg(not(feature = "ffmpeg"))]
pub fn available_encoders() -> Vec<EncoderInfo> {
    Vec::new()
}

#[cfg(not(feature = "ffmpeg"))]
pub fn transcode_video(
    _input: &Path,
    _output: &Path,
    _config: &ProcessingConfig,
    _pipeline: &mut ColourPipeline,
    _stabilizer: Option<&Stabilizer>,
) -> Result<ProcessSummary> {
    Err(ReefShaderError::Message(
        "Built without ffmpeg feature".to_string(),
    ))
}

#[cfg(not(feature = "ffmpeg"))]
#[allow(clippy::too_many_arguments)]
pub fn transcode_video_with_progress(
    _input: &Path,
    _output: &Path,
    _config: &ProcessingConfig,
    _pipeline: &mut ColourPipeline,
    _stabilizer: Option<&Stabilizer>,
    _overlay: Option<&mut DiveOverlayRenderer>,
    _cancel: Option<&AtomicBool>,
    _on_progress: Option<&mut dyn FnMut(TranscodeProgress)>,
) -> Result<ProcessSummary> {
    Err(ReefShaderError::Message(
        "Built without ffmpeg feature".to_string(),
    ))
}

#[cfg(all(test, feature = "ffmpeg"))]
mod tests {
    use std::path::PathBuf;

    use crate::config::ProcessingConfig;
    use crate::process_video;
    use crate::video::{init_ffmpeg, probe_video};

    fn test_file(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_files")
            .join(name)
    }

    #[test]
    fn transcode_wobbegong_with_stabilization() {
        init_ffmpeg().unwrap();
        let input = test_file("wobbegong.mp4");
        let output = std::env::temp_dir().join("reefshader_test_wobbegong_stab.mp4");
        let _ = std::fs::remove_file(&output);

        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gyroflow.enabled = true;
        cfg.encode.codec = Some("libx264".to_string());

        let summary = process_video(&input, &output, &cfg).unwrap();
        assert!(summary.stabilized);
        assert_eq!(summary.width, 640);
        assert_eq!(summary.height, 480);
        assert!(summary.frames_processed >= 350);

        let out_meta = probe_video(&output).unwrap();
        assert_eq!(out_meta.width, 640);
        assert_eq!(out_meta.height, 480);

        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn process_video_errors_without_imu_when_gyroflow_enabled() {
        init_ffmpeg().unwrap();
        let src = test_file("wobbegong.mp4");
        let no_imu = std::env::temp_dir().join("reefshader_test_video_no_imu_in.mp4");
        let output = std::env::temp_dir().join("reefshader_test_video_no_imu_out.mp4");
        let _ = std::fs::remove_file(&no_imu);
        let _ = std::fs::remove_file(&output);

        // Produce a valid MP4 without IMU/data tracks.
        let mut strip_cfg = ProcessingConfig::default();
        strip_cfg.force_cpu = true;
        strip_cfg.gyroflow.enabled = false;
        strip_cfg.scaling.enabled = true;
        strip_cfg.scaling.width = Some(160);
        strip_cfg.encode.codec = Some("libx264".to_string());
        process_video(&src, &no_imu, &strip_cfg).unwrap();

        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gyroflow.enabled = true;

        let err = process_video(&no_imu, &output, &cfg)
            .expect_err("process_video must fail when gyroflow is enabled and input has no IMU");
        assert!(
            matches!(
                err,
                crate::error::ReefShaderError::Gyroflow(_)
                    | crate::error::ReefShaderError::Message(_)
            ),
            "expected Gyroflow/missing-IMU error, got: {err:?}"
        );

        let _ = std::fs::remove_file(&no_imu);
        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn compute_output_dimensions_fails_on_invalid_inputs() {
        use crate::video::compute_output_dimensions;

        let default_cfg = ProcessingConfig::default();
        assert!(compute_output_dimensions(0, 480, &default_cfg).is_err());
        assert!(compute_output_dimensions(640, 0, &default_cfg).is_err());

        let mut missing_width = ProcessingConfig::default();
        missing_width.scaling.enabled = true;
        missing_width.scaling.width = None;
        assert!(compute_output_dimensions(640, 480, &missing_width).is_err());

        let mut zero_width = ProcessingConfig::default();
        zero_width.scaling.enabled = true;
        zero_width.scaling.width = Some(0);
        assert!(compute_output_dimensions(640, 480, &zero_width).is_err());
    }

    #[test]
    fn compute_output_dimensions_respects_aspect_ratio_and_scaling() {
        use crate::config::AspectRatio;
        use crate::video::compute_output_dimensions;

        let mut cfg = ProcessingConfig::default();
        assert_eq!(compute_output_dimensions(3840, 2880, &cfg).unwrap(), (3840, 2880));

        cfg.output.aspect_ratio = AspectRatio::Ratio16x9;
        assert_eq!(compute_output_dimensions(3840, 2880, &cfg).unwrap(), (3840, 2160));
        assert_eq!(compute_output_dimensions(640, 480, &cfg).unwrap(), (640, 360));

        cfg.output.aspect_ratio = AspectRatio::Ratio4x3;
        assert_eq!(compute_output_dimensions(3840, 2160, &cfg).unwrap(), (2880, 2160));
        assert_eq!(compute_output_dimensions(1920, 1080, &cfg).unwrap(), (1440, 1080));

        cfg.scaling.enabled = true;
        cfg.scaling.width = Some(1920);
        cfg.output.aspect_ratio = AspectRatio::Ratio16x9;
        assert_eq!(compute_output_dimensions(3840, 2880, &cfg).unwrap(), (1920, 1080));
        cfg.output.aspect_ratio = AspectRatio::Ratio4x3;
        assert_eq!(compute_output_dimensions(3840, 2160, &cfg).unwrap(), (1920, 1440));
    }

    #[test]
    fn transcode_with_aspect_ratio_and_crop_outputs_target_dimensions() {
        use crate::config::AspectRatio;

        init_ffmpeg().unwrap();
        let input = test_file("wobbegong.mp4");
        let output = std::env::temp_dir().join("reefshader_test_wobbegong_16x9_crop.mp4");
        let _ = std::fs::remove_file(&output);

        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gyroflow.enabled = false;
        cfg.output.aspect_ratio = AspectRatio::Ratio16x9;
        cfg.crop.zoom = 1.5;
        cfg.crop.pan_x = 0.05;
        cfg.crop.pan_y = -0.05;
        cfg.encode.codec = Some("libx264".to_string());

        let summary = process_video(&input, &output, &cfg).unwrap();
        assert_eq!(summary.width, 640);
        assert_eq!(summary.height, 360);

        let out_meta = probe_video(&output).unwrap();
        assert_eq!(out_meta.width, 640);
        assert_eq!(out_meta.height, 360);

        let _ = std::fs::remove_file(&output);
    }

    #[test]
    fn quality_rate_control_validates_range_and_opens_encoders() {
        use crate::config::{EncodeConfig, OutputBitDepth, RateControlMode};

        init_ffmpeg().unwrap();
        let fps = ffmpeg_next::Rational(30, 1);
        let tb = ffmpeg_next::Rational(1, 30);

        // libx264 CRF quality mode should open cleanly.
        let x264_ok = EncodeConfig {
            codec: Some("libx264".to_string()),
            bit_depth: OutputBitDepth::Bit8,
            rate_control: RateControlMode::Quality,
            bitrate_mbps: 20,
            quality: Some(23),
        };
        let (name, _enc) = super::open_video_encoder(&x264_ok, 320, 240, fps, tb, false).unwrap();
        assert_eq!(name, "libx264");

        // Out-of-range CRF must fail early.
        let x264_bad = EncodeConfig {
            codec: Some("libx264".to_string()),
            bit_depth: OutputBitDepth::Bit8,
            rate_control: RateControlMode::Quality,
            bitrate_mbps: 20,
            quality: Some(99),
        };
        assert!(super::open_video_encoder(&x264_bad, 320, 240, fps, tb, false).is_err());

        // On macOS, verify VideoToolbox 8-bit and 10-bit quality modes open and reject out-of-range values.
        if ffmpeg_next::encoder::find_by_name("hevc_videotoolbox").is_some() {
            let vt_ok = EncodeConfig {
                codec: Some("hevc_videotoolbox".to_string()),
                bit_depth: OutputBitDepth::Bit8,
                rate_control: RateControlMode::Quality,
                bitrate_mbps: 20,
                quality: Some(65),
            };
            let (name, _enc) = super::open_video_encoder(&vt_ok, 320, 240, fps, tb, false).unwrap();
            assert_eq!(name, "hevc_videotoolbox");

            let vt_10bit = EncodeConfig {
                codec: Some("hevc_videotoolbox".to_string()),
                bit_depth: OutputBitDepth::Bit10,
                rate_control: RateControlMode::Quality,
                bitrate_mbps: 20,
                quality: Some(65),
            };
            let (name10, enc10) =
                super::open_video_encoder(&vt_10bit, 320, 240, fps, tb, false).unwrap();
            assert_eq!(name10, "hevc_videotoolbox");
            assert_eq!(enc10.format(), ffmpeg_next::format::Pixel::P010LE);

            let vt_bad = EncodeConfig {
                codec: Some("hevc_videotoolbox".to_string()),
                bit_depth: OutputBitDepth::Bit8,
                rate_control: RateControlMode::Quality,
                bitrate_mbps: 20,
                quality: Some(0),
            };
            assert!(super::open_video_encoder(&vt_bad, 320, 240, fps, tb, false).is_err());
        }
    }

    #[test]
    fn available_encoders_returns_at_least_one() {
        init_ffmpeg().unwrap();
        let encoders = crate::video::available_encoders();
        assert!(!encoders.is_empty(), "expected at least one usable encoder");
    }

    #[test]
    fn process_video_with_progress_supports_cancellation() {
        use std::sync::atomic::{AtomicBool, Ordering};

        init_ffmpeg().unwrap();
        let input = test_file("wobbegong.mp4");
        let output = std::env::temp_dir().join("reefshader_test_cancel.mp4");
        let _ = std::fs::remove_file(&output);

        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gyroflow.enabled = false;
        cfg.encode.codec = Some("libx264".to_string());

        let cancel = AtomicBool::new(false);
        let mut seen_progress = 0usize;
        let mut on_progress = |_p: crate::video::TranscodeProgress| {
            seen_progress += 1;
            cancel.store(true, Ordering::Relaxed);
        };

        let err = crate::process_video_with_progress(
            &input,
            &output,
            &cfg,
            Some(&cancel),
            Some(&mut on_progress),
        )
        .expect_err("cancelled export must return Cancelled");

        assert!(
            matches!(err, crate::error::ReefShaderError::Cancelled),
            "expected Cancelled, got {err:?}"
        );
        assert!(seen_progress >= 1);
        assert!(!output.exists(), "partial output file should be cleaned up");
    }

    #[test]
    fn probe_video_detects_dji_dlogm_from_djmd_stream() {
        use super::{ColourProfile, detect_dji_colour_profile_from_djmd};

        init_ffmpeg().unwrap();
        let meta = probe_video(&test_file("wobbegong.mp4")).unwrap();
        assert_eq!(meta.detected_colour_profile, ColourProfile::DjiDLogM);
        // Synthetic protobuf: field 2 -> field 4 -> field 1 = 0 (Normal Rec.709)
        let normal_pkt = [0x12, 0x04, 0x22, 0x02, 0x08, 0x00];
        assert_eq!(
            detect_dji_colour_profile_from_djmd(&normal_pkt),
            Some(ColourProfile::Rec709)
        );
        // Synthetic protobuf: field 2 -> field 4 -> field 1 = 19 (D-Log M)
        let dlogm_pkt = [0x12, 0x04, 0x22, 0x02, 0x08, 0x13];
        assert_eq!(
            detect_dji_colour_profile_from_djmd(&dlogm_pkt),
            Some(ColourProfile::DjiDLogM)
        );
    }

    /// Extracts `(sample_count, sample_delta)` entries from the `stts` atom of the MP4 `vide` track.
    fn mp4_video_stts_entries(path: &std::path::Path) -> Vec<(u32, u32)> {
        fn find_box<'a>(data: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
            let mut pos = 0;
            while pos + 8 <= data.len() {
                let mut size =
                    u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                let tag = &data[pos + 4..pos + 8];
                let mut hdr = 8;
                if size == 1 {
                    size = u64::from_be_bytes(data[pos + 8..pos + 16].try_into().unwrap()) as usize;
                    hdr = 16;
                } else if size == 0 {
                    size = data.len() - pos;
                }
                if size < hdr || pos + size > data.len() {
                    break;
                }
                if tag == target {
                    return Some(&data[pos + hdr..pos + size]);
                }
                pos += size;
            }
            None
        }

        let bytes = std::fs::read(path).unwrap();
        let moov = find_box(&bytes, b"moov").expect("missing moov atom");
        let mut pos = 0;
        while pos + 8 <= moov.len() {
            let mut size = u32::from_be_bytes(moov[pos..pos + 4].try_into().unwrap()) as usize;
            let tag = &moov[pos + 4..pos + 8];
            let mut hdr = 8;
            if size == 1 {
                size = u64::from_be_bytes(moov[pos + 8..pos + 16].try_into().unwrap()) as usize;
                hdr = 16;
            } else if size == 0 {
                size = moov.len() - pos;
            }
            if tag == b"trak" {
                let trak = &moov[pos + hdr..pos + size];
                if let Some(mdia) = find_box(trak, b"mdia") {
                    if let Some(hdlr) = find_box(mdia, b"hdlr") {
                        if hdlr.len() >= 12 && &hdlr[8..12] == b"vide" {
                            let minf = find_box(mdia, b"minf").expect("missing minf");
                            let stbl = find_box(minf, b"stbl").expect("missing stbl");
                            let stts = find_box(stbl, b"stts").expect("missing stts");
                            let count = u32::from_be_bytes(stts[4..8].try_into().unwrap()) as usize;
                            let mut entries = Vec::with_capacity(count);
                            for i in 0..count {
                                let off = 8 + i * 8;
                                let n = u32::from_be_bytes(stts[off..off + 4].try_into().unwrap());
                                let d =
                                    u32::from_be_bytes(stts[off + 4..off + 8].try_into().unwrap());
                                entries.push((n, d));
                            }
                            return entries;
                        }
                    }
                }
            }
            pos += size;
        }
        panic!("no vide track found in {}", path.display());
    }

    fn assert_strictly_cfr_mp4(
        path: &std::path::Path,
        expected_fps: ffmpeg_next::Rational,
        expected_frames: usize,
    ) {
        let stts = mp4_video_stts_entries(path);
        assert_eq!(
            stts.len(),
            1,
            "expected single constant stts entry (CFR) in {}, got {:?}",
            path.display(),
            stts
        );
        assert_eq!(stts[0].0 as usize, expected_frames);
        assert!(stts[0].1 > 0, "stts sample delta must be > 0");

        let mut ictx = ffmpeg_next::format::input(path).unwrap();
        let stream = ictx
            .streams()
            .best(ffmpeg_next::media::Type::Video)
            .unwrap();
        let video_idx = stream.index();
        assert_eq!(stream.avg_frame_rate(), expected_fps);
        assert_eq!(stream.rate(), expected_fps);

        let mut durations = Vec::new();
        for (s, pkt) in ictx.packets() {
            if s.index() == video_idx {
                durations.push(pkt.duration());
            }
        }
        assert_eq!(durations.len(), expected_frames);
        assert!(
            durations.iter().all(|&d| d == durations[0] && d > 0),
            "expected uniform positive packet durations, got {:?}",
            durations
        );
    }

    fn generate_synthetic_cfr_mp4(
        path: &std::path::Path,
        width: u32,
        height: u32,
        fps: ffmpeg_next::Rational,
        num_frames: usize,
    ) {
        use ffmpeg_next::{Packet, encoder, format, frame};

        let mut octx = format::output(path).unwrap();
        let global_header = octx.format().flags().contains(format::Flags::GLOBAL_HEADER);
        let enc_tb = fps.invert();
        let enc_cfg = crate::config::EncodeConfig {
            codec: Some("libx264".to_string()),
            bit_depth: crate::config::OutputBitDepth::Bit8,
            rate_control: crate::config::RateControlMode::Bitrate,
            bitrate_mbps: 2,
            quality: None,
        };
        let (name, mut enc) = super::open_video_encoder(
            &enc_cfg,
            width,
            height,
            fps,
            enc_tb,
            global_header,
        )
        .unwrap();
        let mut ost = octx.add_stream(encoder::find_by_name(&name)).unwrap();
        ost.set_parameters(&enc);
        ost.set_time_base(enc_tb);
        ost.set_avg_frame_rate(fps);
        octx.write_header().unwrap();
        let out_tb = octx.stream(0).unwrap().time_base();

        let mut yuv = frame::Video::new(format::Pixel::YUV420P, width, height);
        for i in 0..num_frames {
            yuv.data_mut(0).fill(((i * 11) % 200 + 20) as u8);
            yuv.data_mut(1).fill(128);
            yuv.data_mut(2).fill(128);
            yuv.set_pts(Some(i as i64));
            unsafe {
                (*yuv.as_mut_ptr()).duration = 1;
            }
            enc.send_frame(&yuv).unwrap();
            let mut pkt = Packet::empty();
            while enc.receive_packet(&mut pkt).is_ok() {
                pkt.set_stream(0);
                if pkt.duration() <= 0 {
                    pkt.set_duration(1);
                }
                pkt.rescale_ts(enc_tb, out_tb);
                pkt.write_interleaved(&mut octx).unwrap();
            }
        }
        enc.send_eof().unwrap();
        let mut pkt = Packet::empty();
        while enc.receive_packet(&mut pkt).is_ok() {
            pkt.set_stream(0);
            if pkt.duration() <= 0 {
                pkt.set_duration(1);
            }
            pkt.rescale_ts(enc_tb, out_tb);
            pkt.write_interleaved(&mut octx).unwrap();
        }
        octx.write_trailer().unwrap();
    }

    #[test]
    fn transcode_preserves_strict_cfr_for_integer_and_ntsc_frame_rates() {
        init_ffmpeg().unwrap();

        // 1. 50 fps DJI input using default encoder (exercises VideoToolbox on macOS).
        let out_50 = std::env::temp_dir().join("reefshader_test_cfr_50fps.mp4");
        let _ = std::fs::remove_file(&out_50);
        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gyroflow.enabled = false;
        cfg.scaling.enabled = true;
        cfg.scaling.width = Some(160);
        let summary_50 = process_video(&test_file("wobbegong.mp4"), &out_50, &cfg).unwrap();
        assert_strictly_cfr_mp4(
            &out_50,
            ffmpeg_next::Rational(50, 1),
            summary_50.frames_processed,
        );
        let _ = std::fs::remove_file(&out_50);

        // 2. 59.94 fps (60000/1001) NTSC input — previously produced alternating 1501/1502 stts
        //    durations under the 1/90000 default timescale.
        let in_5994 = std::env::temp_dir().join("reefshader_test_cfr_5994_in.mp4");
        let out_5994 = std::env::temp_dir().join("reefshader_test_cfr_5994_out.mp4");
        let _ = std::fs::remove_file(&in_5994);
        let _ = std::fs::remove_file(&out_5994);
        let fps_5994 = ffmpeg_next::Rational(60000, 1001);
        generate_synthetic_cfr_mp4(&in_5994, 160, 120, fps_5994, 30);

        let mut cfg_5994 = ProcessingConfig::default();
        cfg_5994.force_cpu = true;
        cfg_5994.gyroflow.enabled = false;
        let summary_5994 = process_video(&in_5994, &out_5994, &cfg_5994).unwrap();
        assert_strictly_cfr_mp4(&out_5994, fps_5994, summary_5994.frames_processed);
        let _ = std::fs::remove_file(&in_5994);
        let _ = std::fs::remove_file(&out_5994);
    }
}
