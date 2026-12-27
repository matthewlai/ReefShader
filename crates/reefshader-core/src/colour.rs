use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use crate::ancuti::{AncutiTemporalState, apply_ancuti_rgb, build_pow_lut, sample_lut_01};
use crate::ancuti_gpu::{GpuAncutiEngine, PixelIo};
use crate::dehaze_gpu::GpuUdcpEngine;
use crate::config::{
    AUTO_WB_B_MAX, AUTO_WB_B_MIN, AUTO_WB_R_MIN, ColourNormConfig, ColourNormMethod,
    ColourProfile, FixedColourNorm, LinearMapping, LutSource, ProcessingConfig,
};
use crate::crop::{CropRect, crop_and_resize_rgba16};
use crate::error::{ReefShaderError, Result};
use crate::gpu::GpuContext;
use crate::lut::Lut3D;
use crate::resize_gpu::GpuResizeEngine;
use crate::yuv_gpu::GpuYuvEngine;

const HIST_BINS: usize = 4096;
const HIST_LEN: usize = 4 * HIST_BINS;

// ITU-R BT.709-6 continuous transfer function constants (matching colour_correct.wgsl).
const REC709_ALPHA: f32 = 1.0992968;
const REC709_BETA: f32 = 0.01805397;
const REC709_BETA_OETF: f32 = 0.08124286; // 4.5 * REC709_BETA

#[inline]
pub fn rec709_to_linear(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x < REC709_BETA_OETF {
        x / 4.5
    } else {
        ((x + (REC709_ALPHA - 1.0)) / REC709_ALPHA).powf(1.0 / 0.45)
    }
}

#[inline]
pub fn linear_to_rec709(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x < REC709_BETA {
        4.5 * x
    } else {
        REC709_ALPHA * x.powf(0.45) - (REC709_ALPHA - 1.0)
    }
}

/// Smooth C1 rational filmic highlight roll-off in linear light with gentle highlight
/// desaturation (AgX-style) so bright torches, sand, and bubbles roll off to clean white
/// instead of salmon/cyan clipped hues.
#[inline]
pub fn soft_shoulder_rgb(rgb: [f32; 3], knee: f32) -> [f32; 3] {
    let k = knee.clamp(0.05, 1.0);
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    if k >= 0.9999 {
        return [r.min(1.0), g.min(1.0), b.min(1.0)];
    }

    let max_c = r.max(g).max(b);
    let headroom = 1.0 - k;
    let desat = if max_c > k {
        let over = max_c - k;
        0.45 * (over / (over + headroom))
    } else {
        0.0
    };
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let mixed = [
        r + (luma - r) * desat,
        g + (luma - g) * desat,
        b + (luma - b) * desat,
    ];

    [
        soft_shoulder(mixed[0], k),
        soft_shoulder(mixed[1], k),
        soft_shoulder(mixed[2], k),
    ]
}

/// Smooth C1 rational filmic highlight roll-off for a single linear channel.
#[inline]
pub fn soft_shoulder(v: f32, knee: f32) -> f32 {
    let x = v.max(0.0);
    let k = knee.clamp(0.05, 1.0);
    if k >= 0.9999 || x <= k {
        x.min(1.0)
    } else {
        let over = x - k;
        let headroom = 1.0 - k;
        k + headroom * (over / (over + headroom))
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ShaderParams {
    width: u32,
    height: u32,
    downsample_win: u32,
    ds_width: u32,
    ds_height: u32,
    colour_norm_enabled: u32,
    gamma_enabled: u32,
    gamma: f32,
    lut_enabled: u32,
    lut_size: u32,
    dehaze_enabled: u32,
    dehaze_w: u32,
    dehaze_h: u32,
    highlight_rolloff: f32,
    luma_min_lin: f32,
    exposure_gain: f32,
    gains_lin: [f32; 4],
    lut_domain_min: [f32; 4],
    lut_domain_max: [f32; 4],
    veiling_light: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct ColourState {
    prev_mins: Option<[f32; 3]>,
    prev_maxs: Option<[f32; 3]>,
    prev_wb: Option<[f32; 3]>,
    prev_luma_bounds: Option<[f32; 2]>,
    last_mins: [f32; 3],
    last_maxs: [f32; 3],
    last_gains: [f32; 3],
    last_colour_params: FixedColourNorm,
    last_exposure_gain: f32,
    ancuti_state: AncutiTemporalState,
}

impl Default for ColourState {
    fn default() -> Self {
        Self {
            prev_mins: None,
            prev_maxs: None,
            prev_wb: None,
            prev_luma_bounds: None,
            last_mins: [0.0; 3],
            last_maxs: [1.0; 3],
            last_gains: [1.0; 3],
            last_colour_params: FixedColourNorm::default(),
            last_exposure_gain: 1.0,
            ancuti_state: AncutiTemporalState::default(),
        }
    }
}

impl ColourState {
    pub fn reset(&mut self) {
        self.prev_mins = None;
        self.prev_maxs = None;
        self.prev_wb = None;
        self.prev_luma_bounds = None;
        self.ancuti_state.reset();
    }

    pub fn last_mins(&self) -> [f32; 3] {
        self.last_mins
    }

    pub fn last_maxs(&self) -> [f32; 3] {
        self.last_maxs
    }

    pub fn last_gains(&self) -> [f32; 3] {
        self.last_gains
    }

    pub fn last_colour_params(&self) -> FixedColourNorm {
        self.last_colour_params
    }

    pub fn last_exposure_gain(&self) -> f32 {
        self.last_exposure_gain
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColourBackend {
    Wgpu,
    Cpu,
}

impl ColourBackend {
    pub fn name(self) -> &'static str {
        match self {
            ColourBackend::Wgpu => "wgpu",
            ColourBackend::Cpu => "cpu",
        }
    }
}

pub struct ColourPipeline {
    backend: PipelineBackend,
    state: ColourState,
    lut_cache: Option<(LutSource, Lut3D)>,
    detected_colour_profile: Option<ColourProfile>,
}

enum PipelineBackend {
    Gpu(GpuColourEngine),
    Cpu,
}

impl ColourPipeline {
    pub fn new(force_cpu: bool) -> Result<Self> {
        if force_cpu {
            log::info!("Using CPU colour pipeline (--cpu requested)");
            return Ok(Self {
                backend: PipelineBackend::Cpu,
                state: ColourState::default(),
                lut_cache: None,
                detected_colour_profile: None,
            });
        }

        let engine = GpuContext::new()
            .and_then(GpuColourEngine::new)
            .map_err(|err| {
                ReefShaderError::Message(format!(
                    "Failed to initialize wgpu GPU colour pipeline ({err}); pass --cpu to run on CPU"
                ))
            })?;
        Ok(Self {
            backend: PipelineBackend::Gpu(engine),
            state: ColourState::default(),
            lut_cache: None,
            detected_colour_profile: None,
        })
    }

    pub fn set_detected_colour_profile(&mut self, profile: Option<ColourProfile>) {
        self.detected_colour_profile = profile;
    }

    pub fn backend(&self) -> ColourBackend {
        match &self.backend {
            PipelineBackend::Gpu(_) => ColourBackend::Wgpu,
            PipelineBackend::Cpu => ColourBackend::Cpu,
        }
    }

    pub fn reset_temporal_state(&mut self) {
        self.state.reset();
    }

    pub fn last_mins(&self) -> [f32; 3] {
        self.state.last_mins()
    }

    pub fn last_maxs(&self) -> [f32; 3] {
        self.state.last_maxs()
    }

    pub fn last_gains(&self) -> [f32; 3] {
        self.state.last_gains()
    }

    pub fn last_colour_params(&self) -> FixedColourNorm {
        self.state.last_colour_params()
    }

    pub fn last_exposure_gain(&self) -> f32 {
        self.state.last_exposure_gain()
    }

    /// Processes a tightly-packed `RGBA64LE` frame (`width * height * 4` `u16`s) in place.
    pub fn process_rgba16(
        &mut self,
        pixels: &mut [u16],
        width: u32,
        height: u32,
        config: &ProcessingConfig,
    ) -> Result<()> {
        let expected_len = (width as usize) * (height as usize) * 4;
        if pixels.len() != expected_len {
            return Err(ReefShaderError::Message(format!(
                "Pixel buffer length mismatch: got {}, expected {} ({}x{} RGBA16)",
                pixels.len(),
                expected_len,
                width,
                height
            )));
        }
        if width == 0 || height == 0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid image dimensions for colour processing: {width}x{height}"
            )));
        }

        let mapping = config
            .lut
            .resolve_mapping(self.detected_colour_profile)
            .map_err(ReefShaderError::Message)?;
        let active_lut: Option<(&LutSource, &Lut3D)> = match mapping {
            LinearMapping::Rec709Linearize => None,
            LinearMapping::LutThenRec709Linearize(source) => {
                let needs_load = self
                    .lut_cache
                    .as_ref()
                    .is_none_or(|(cached_src, _)| cached_src != &source);
                if needs_load {
                    let lut = Lut3D::load_source(&source)?;
                    self.lut_cache = Some((source, lut));
                }
                self.lut_cache.as_ref().map(|(s, l)| (s, l))
            }
        };

        if config.colour_norm.enabled && config.colour_norm.method == ColourNormMethod::Ancuti {
            return match &mut self.backend {
                PipelineBackend::Gpu(engine) => engine.process_rgba16_ancuti_inplace(
                    pixels,
                    width,
                    height,
                    config,
                    active_lut,
                    &mut self.state,
                ),
                PipelineBackend::Cpu => process_rgba16_ancuti(
                    pixels,
                    width,
                    height,
                    config,
                    active_lut.map(|(_, l)| l),
                    &mut self.state,
                ),
            };
        }

        match &mut self.backend {
            PipelineBackend::Gpu(engine) => engine.process_rgba16_inplace(
                pixels,
                width,
                height,
                config,
                active_lut,
                &mut self.state,
            ),
            PipelineBackend::Cpu => process_rgba16_cpu(
                pixels,
                width,
                height,
                config,
                active_lut.map(|(_, l)| l),
                &mut self.state,
            ),
        }
    }

    /// Ensures the GPU input `Rgba16Uint` texture is allocated for `(width, height)` and returns
    /// `(device, queue, in_tex)` so an upstream GPU stage (e.g. Gyroflow `WgpuTexture`) can
    /// render directly into it with zero copies and no row-alignment constraints.
    ///
    /// Returns `None` if this pipeline is running on the CPU backend.
    pub fn gpu_input_target(
        &mut self,
        width: u32,
        height: u32,
    ) -> Option<(&wgpu::Device, &wgpu::Queue, &wgpu::Texture)> {
        match &mut self.backend {
            PipelineBackend::Gpu(engine) => {
                let _ = engine.ensure_buffers(width, height, false);
                let bufs = engine.buffers.as_ref().unwrap();
                Some((&engine.ctx.device, &engine.ctx.queue, &bufs.in_tex))
            }
            PipelineBackend::Cpu => None,
        }
    }

    /// Uploads a decoded FFmpeg 4:2:0 YUV frame (`YUV420P`, `YUV420P10LE`, `NV12`, `P010LE`)
    /// onto the GPU and converts it into an `Rgba16Uint` `wgpu::Texture` for zero-copy Gyroflow
    /// `WgpuTexture` input, while also ensuring `in_tex` is allocated as Gyroflow's
    /// zero-copy `WgpuTexture` render target.
    ///
    /// Returns `None` if running on CPU or if the frame's pixel format is unsupported.
    #[cfg(feature = "ffmpeg")]
    pub fn upload_yuv_for_stabilizer(
        &mut self,
        frame: &ffmpeg_next::frame::Video,
    ) -> Option<(&wgpu::Device, &wgpu::Queue, &wgpu::Texture, &wgpu::Texture)> {
        let (fmt, w, h, full_range, y_data, y_stride, u_data, u_stride, v_data) =
            crate::yuv_gpu::extract_ffmpeg_yuv_planes(frame)?;
        match &mut self.backend {
            PipelineBackend::Gpu(engine) => {
                let _ = engine.ensure_buffers(w, h, false);
                let yuv = engine
                    .yuv
                    .get_or_insert_with(|| GpuYuvEngine::new(&engine.ctx.device));
                let tex = yuv.convert_to_texture(
                    &engine.ctx.device,
                    &engine.ctx.queue,
                    w,
                    h,
                    fmt,
                    full_range,
                    y_data,
                    y_stride,
                    u_data,
                    u_stride,
                    v_data,
                );
                let bufs = engine.buffers.as_ref().unwrap();
                Some((&engine.ctx.device, &engine.ctx.queue, tex, &bufs.in_tex))
            }
            PipelineBackend::Cpu => None,
        }
    }

    /// Uploads a decoded FFmpeg 4:2:0 YUV frame onto the GPU and converts it directly into this
    /// pipeline's `in_tex` `Rgba16Uint` texture (for use when stabilization is disabled).
    ///
    /// Returns `true` if uploaded and converted on GPU, or `false` if running on CPU or the
    /// pixel format is unsupported.
    #[cfg(feature = "ffmpeg")]
    pub fn upload_yuv_to_gpu_input(&mut self, frame: &ffmpeg_next::frame::Video) -> bool {
        let Some((fmt, w, h, full_range, y_data, y_stride, u_data, u_stride, v_data)) =
            crate::yuv_gpu::extract_ffmpeg_yuv_planes(frame)
        else {
            return false;
        };
        match &mut self.backend {
            PipelineBackend::Gpu(engine) => {
                let _ = engine.ensure_buffers(w, h, false);
                let yuv = engine
                    .yuv
                    .get_or_insert_with(|| GpuYuvEngine::new(&engine.ctx.device));
                let bufs = engine.buffers.as_ref().unwrap();
                yuv.convert_into_texture(
                    &engine.ctx.device,
                    &engine.ctx.queue,
                    w,
                    h,
                    fmt,
                    full_range,
                    y_data,
                    y_stride,
                    u_data,
                    u_stride,
                    v_data,
                    &bufs.in_tex_view,
                );
                true
            }
            PipelineBackend::Cpu => false,
        }
    }

    /// Processes a full-resolution `RGBA16` frame that is already resident in this pipeline's
    /// GPU input buffer (populated via [`Self::gpu_input_target`]) through colour correction
    /// and antialiased Catmull-Rom crop/resize into `dst`.
    #[allow(clippy::too_many_arguments)]
    pub fn process_gpu_input_and_crop_rgba16(
        &mut self,
        src_w: u32,
        src_h: u32,
        crop: CropRect,
        dst: &mut Vec<u16>,
        dst_w: u32,
        dst_h: u32,
        config: &ProcessingConfig,
    ) -> Result<()> {
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid image dimensions for GPU colour/crop processing: src={src_w}x{src_h}, dst={dst_w}x{dst_h}"
            )));
        }
        if !crop.x0.is_finite()
            || !crop.y0.is_finite()
            || !crop.width.is_finite()
            || !crop.height.is_finite()
            || crop.width <= 0.0
            || crop.height <= 0.0
        {
            return Err(ReefShaderError::Message(format!(
                "Invalid crop rectangle: {crop:?}"
            )));
        }

        let dst_len = (dst_w as usize) * (dst_h as usize) * 4;
        dst.resize(dst_len, 0);

        let needs_resize = !crop.is_identity() || src_w != dst_w || src_h != dst_h;
        let resize_target = needs_resize.then_some((crop, dst_w, dst_h));

        let mapping = config
            .lut
            .resolve_mapping(self.detected_colour_profile)
            .map_err(ReefShaderError::Message)?;
        let active_lut: Option<(&LutSource, &Lut3D)> = match mapping {
            LinearMapping::Rec709Linearize => None,
            LinearMapping::LutThenRec709Linearize(source) => {
                let needs_load = self
                    .lut_cache
                    .as_ref()
                    .is_none_or(|(cached_src, _)| cached_src != &source);
                if needs_load {
                    let lut = Lut3D::load_source(&source)?;
                    self.lut_cache = Some((source, lut));
                }
                self.lut_cache.as_ref().map(|(s, l)| (s, l))
            }
        };

        let is_ancuti =
            config.colour_norm.enabled && config.colour_norm.method == ColourNormMethod::Ancuti;

        match &mut self.backend {
            PipelineBackend::Gpu(engine) => {
                let matches = engine
                    .buffers
                    .as_ref()
                    .is_some_and(|b| b.width == src_w && b.height == src_h);
                if !matches {
                    return Err(ReefShaderError::Message(format!(
                        "GPU input buffer was not prepared for {src_w}x{src_h}; call gpu_input_target() first"
                    )));
                }
                if is_ancuti {
                    engine.process_rgba16_ancuti_io(
                        PixelIo::GpuInput(dst),
                        src_w,
                        src_h,
                        resize_target,
                        config,
                        active_lut,
                        &mut self.state,
                    )
                } else {
                    engine.process_rgba16_inner(
                        PixelIo::GpuInput(dst),
                        src_w,
                        src_h,
                        resize_target,
                        config,
                        active_lut,
                        &mut self.state,
                    )
                }
            }
            PipelineBackend::Cpu => Err(ReefShaderError::Message(
                "process_gpu_input_and_crop_rgba16 called on CPU colour pipeline".to_string(),
            )),
        }
    }

    /// Processes a full-resolution `RGBA16` frame (`src`, `src_w × src_h`) through colour
    /// correction and then crops + resizes to `(dst_w × dst_h)` into `dst` using antialiased
    /// Catmull-Rom filtering.
    ///
    /// On the GPU backend, the crop/resize runs directly on GPU memory before readback so only
    /// the output dimensions are read back to CPU. On CPU, it uses `fast_image_resize` (NEON +
    /// rayon).
    #[allow(clippy::too_many_arguments)]
    pub fn process_and_crop_rgba16(
        &mut self,
        src: &[u16],
        src_w: u32,
        src_h: u32,
        crop: CropRect,
        dst: &mut Vec<u16>,
        dst_w: u32,
        dst_h: u32,
        config: &ProcessingConfig,
    ) -> Result<()> {
        let expected_src = (src_w as usize) * (src_h as usize) * 4;
        if src.len() != expected_src {
            return Err(ReefShaderError::Message(format!(
                "Pixel buffer length mismatch: got {}, expected {} ({}x{} RGBA16)",
                src.len(),
                expected_src,
                src_w,
                src_h
            )));
        }
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid image dimensions for colour/crop processing: src={src_w}x{src_h}, dst={dst_w}x{dst_h}"
            )));
        }
        if !crop.x0.is_finite()
            || !crop.y0.is_finite()
            || !crop.width.is_finite()
            || !crop.height.is_finite()
            || crop.width <= 0.0
            || crop.height <= 0.0
        {
            return Err(ReefShaderError::Message(format!(
                "Invalid crop rectangle: {crop:?}"
            )));
        }

        let dst_len = (dst_w as usize) * (dst_h as usize) * 4;
        dst.resize(dst_len, 0);

        let needs_resize = !crop.is_identity() || src_w != dst_w || src_h != dst_h;
        let resize_target = needs_resize.then_some((crop, dst_w, dst_h));

        let mapping = config
            .lut
            .resolve_mapping(self.detected_colour_profile)
            .map_err(ReefShaderError::Message)?;
        let active_lut: Option<(&LutSource, &Lut3D)> = match mapping {
            LinearMapping::Rec709Linearize => None,
            LinearMapping::LutThenRec709Linearize(source) => {
                let needs_load = self
                    .lut_cache
                    .as_ref()
                    .is_none_or(|(cached_src, _)| cached_src != &source);
                if needs_load {
                    let lut = Lut3D::load_source(&source)?;
                    self.lut_cache = Some((source, lut));
                }
                self.lut_cache.as_ref().map(|(s, l)| (s, l))
            }
        };

        let is_ancuti =
            config.colour_norm.enabled && config.colour_norm.method == ColourNormMethod::Ancuti;

        match &mut self.backend {
            PipelineBackend::Gpu(engine) => {
                if is_ancuti {
                    engine.process_rgba16_ancuti(
                        src,
                        dst,
                        src_w,
                        src_h,
                        resize_target,
                        config,
                        active_lut,
                        &mut self.state,
                    )
                } else {
                    engine.process_rgba16(
                        src,
                        dst,
                        src_w,
                        src_h,
                        resize_target,
                        config,
                        active_lut,
                        &mut self.state,
                    )
                }
            }
            PipelineBackend::Cpu => {
                if !needs_resize {
                    dst.copy_from_slice(src);
                    if is_ancuti {
                        process_rgba16_ancuti(
                            dst,
                            src_w,
                            src_h,
                            config,
                            active_lut.map(|(_, l)| l),
                            &mut self.state,
                        )
                    } else {
                        process_rgba16_cpu(
                            dst,
                            src_w,
                            src_h,
                            config,
                            active_lut.map(|(_, l)| l),
                            &mut self.state,
                        )
                    }
                } else {
                    let mut full = src.to_vec();
                    if is_ancuti {
                        process_rgba16_ancuti(
                            &mut full,
                            src_w,
                            src_h,
                            config,
                            active_lut.map(|(_, l)| l),
                            &mut self.state,
                        )?;
                    } else {
                        process_rgba16_cpu(
                            &mut full,
                            src_w,
                            src_h,
                            config,
                            active_lut.map(|(_, l)| l),
                            &mut self.state,
                        )?;
                    }
                    crop_and_resize_rgba16(&full, src_w, src_h, crop, dst, dst_w, dst_h)
                }
            }
        }
    }
}

fn quantile_from_hist(hist: &[u32], total: u32, q: f32) -> Result<f32> {
    if total == 0 {
        return Err(ReefShaderError::Message(
            "Cannot compute quantile from empty histogram".to_string(),
        ));
    }
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Err(ReefShaderError::Message(format!(
            "Quantile must be within [0.0, 1.0], got {q}"
        )));
    }
    let target = ((total as f64 - 1.0) * f64::from(q)).round() as u32;
    let mut cumulative = 0u32;
    for (bin, &count) in hist.iter().enumerate() {
        cumulative = cumulative.saturating_add(count);
        if cumulative > target {
            return Ok(bin as f32 / (HIST_BINS - 1) as f32);
        }
    }
    Err(ReefShaderError::Message(format!(
        "Histogram total mismatch: expected {total} samples, counted {cumulative}"
    )))
}

/// Compute the trimmed mean in linear light from a Rec.709-binned histogram,
/// ignoring the bottom `trim_low` fraction (dark noise) and top `trim_high` fraction (torches/sun).
fn trimmed_linear_mean_from_hist(hist: &[u32], total: u32, trim_low: f32, trim_high: f32) -> f32 {
    if total == 0 {
        return 0.0;
    }
    let lo_idx = ((total as f64) * f64::from(trim_low)).floor() as u32;
    let hi_idx = ((total as f64) * f64::from(trim_high)).ceil() as u32;
    let inv_max = 1.0 / (HIST_BINS - 1) as f32;

    let mut cum = 0u32;
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for (bin, &c) in hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let next = cum.saturating_add(c);
        let overlap_lo = cum.max(lo_idx);
        let overlap_hi = next.min(hi_idx);
        if overlap_hi > overlap_lo {
            let take = (overlap_hi - overlap_lo) as u64;
            let val_709 = bin as f32 * inv_max;
            let val_lin = rec709_to_linear(val_709);
            sum += f64::from(val_lin) * (take as f64);
            count += take;
        }
        cum = next;
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

struct AutoColourParams {
    /// Per-channel Rec.709 quantiles (for diagnostics).
    mins_709: [f32; 3],
    maxs_709: [f32; 3],
    /// Pure multiplicative white-balance gains `[wb_r, wb_g=1.0, wb_b]`.
    wb_gains: [f32; 3],
    /// Shared luminance black-floor in linear light.
    luma_min_lin: f32,
    /// Shared luminance exposure gain in linear light.
    exposure_gain: f32,
    /// Effective total linear gain per channel (`wb_gains[c] * exposure_gain`) for diagnostics.
    display_gains: [f32; 3],
    /// Equivalent fixed 3-stage parameters (`wb_r`, `wb_b`, post-WB `luma_min`/`luma_max` in Rec.709).
    fixed_params: FixedColourNorm,
}

fn compute_auto_colour_params(
    hist: &[u32; HIST_LEN],
    total_samples: u32,
    cfg: &ColourNormConfig,
    state: &mut ColourState,
) -> Result<AutoColourParams> {
    if !cfg.temporal_smoothing.is_finite() || !(0.0..1.0).contains(&cfg.temporal_smoothing) {
        return Err(ReefShaderError::Message(format!(
            "temporal_smoothing must be in [0.0, 1.0), got {}",
            cfg.temporal_smoothing
        )));
    }
    if !cfg.max_gain.is_finite() || cfg.max_gain <= 0.0 {
        return Err(ReefShaderError::Message(format!(
            "max_gain must be positive and finite, got {}",
            cfg.max_gain
        )));
    }

    let mut curr_mins = [0.0f32; 3];
    let mut curr_maxs = [1.0f32; 3];
    let mut means_lin = [0.0f32; 3];
    for c in 0..3 {
        let ch_hist = &hist[c * HIST_BINS..(c + 1) * HIST_BINS];
        curr_mins[c] = quantile_from_hist(ch_hist, total_samples, cfg.quantile_low)?;
        curr_maxs[c] = quantile_from_hist(ch_hist, total_samples, cfg.quantile_high)?;
        means_lin[c] = trimmed_linear_mean_from_hist(ch_hist, total_samples, 0.05, 0.98);
    }

    let luma_hist = &hist[3 * HIST_BINS..4 * HIST_BINS];
    let mut luma_min_709 = quantile_from_hist(luma_hist, total_samples, cfg.quantile_low)?;
    let mut luma_max_709 = quantile_from_hist(luma_hist, total_samples, cfg.quantile_high)?;

    // Stage 2: Pure multiplicative white balance normalized to Green (wb_g = 1.0).
    // Blend Gray-World (trimmed linear means, 5th..98th pct) with White-Patch (quantile_high)
    // via geometric mean so large blue-water backgrounds don't pull WB too pink/lavender,
    // while small red torch hotspots don't starve the surrounding reef of red recovery.
    let max_r_ratio = cfg.auto_wb_r_max();
    let g_mean = means_lin[1].max(1e-4);
    let r_mean = means_lin[0].max(1e-4);
    let b_mean = means_lin[2].max(1e-4);
    let g_hi = rec709_to_linear(curr_maxs[1]).max(1e-4);
    let r_hi = rec709_to_linear(curr_maxs[0]).max(1e-4);
    let gw_r = (g_mean / r_mean).clamp(AUTO_WB_R_MIN, max_r_ratio);
    let wp_r = (g_hi / r_hi).clamp(AUTO_WB_R_MIN, max_r_ratio);
    // Weight White-Patch (65%) higher than Gray-World (35%) so large blue-water
    // backgrounds don't push water/surface highlights past G into lavender/pink.
    let raw_wb_r = (gw_r.powf(0.35) * wp_r.powf(0.65)).clamp(AUTO_WB_R_MIN, max_r_ratio);
    // Gentle blue balance ([0.88, 1.08]) keeps R < G < B in open ocean water (clean blue, not lavender).
    let raw_wb_b = (g_mean / b_mean).clamp(AUTO_WB_B_MIN, AUTO_WB_B_MAX);
    let mut wb_gains = [raw_wb_r, 1.0, raw_wb_b];

    let smoothing = cfg.temporal_smoothing;
    let alpha = 1.0 - smoothing;
    if let (Some(pm), Some(px)) = (state.prev_mins, state.prev_maxs) {
        for c in 0..3 {
            curr_mins[c] = curr_mins[c] * alpha + pm[c] * smoothing;
            curr_maxs[c] = curr_maxs[c] * alpha + px[c] * smoothing;
        }
    }
    if let Some(prev_wb) = state.prev_wb {
        for c in 0..3 {
            wb_gains[c] = wb_gains[c] * alpha + prev_wb[c] * smoothing;
        }
    }
    if let Some([pl_min, pl_max]) = state.prev_luma_bounds {
        luma_min_709 = luma_min_709 * alpha + pl_min * smoothing;
        luma_max_709 = luma_max_709 * alpha + pl_max * smoothing;
    }
    state.prev_mins = Some(curr_mins);
    state.prev_maxs = Some(curr_maxs);
    state.prev_wb = Some(wb_gains);
    state.prev_luma_bounds = Some([luma_min_709, luma_max_709]);

    // Stage 3: Shared luminance exposure & black-floor (preserves neutral shadows & hues).
    let luma_min_lin = rec709_to_linear(luma_min_709);
    let luma_max_lin = rec709_to_linear(luma_max_709);
    // Estimate the actual luminance lift from Stage 2's WB using the scene's linear channel means.
    let luma_before = 0.2126 * means_lin[0] + 0.7152 * means_lin[1] + 0.0722 * means_lin[2];
    let luma_after = 0.2126 * (means_lin[0] * wb_gains[0])
        + 0.7152 * (means_lin[1] * wb_gains[1])
        + 0.0722 * (means_lin[2] * wb_gains[2]);
    let wb_luma_scale = (luma_after / luma_before.max(1e-5)).clamp(0.8, 1.5);
    let adj_luma_min = luma_min_lin * wb_luma_scale;
    let adj_luma_max = luma_max_lin * wb_luma_scale;
    let exposure_gain = (1.0 / (adj_luma_max - adj_luma_min).max(1e-5)).clamp(0.5, cfg.max_gain);

    let display_gains = [
        wb_gains[0] * exposure_gain,
        wb_gains[1] * exposure_gain,
        wb_gains[2] * exposure_gain,
    ];

    let fixed_params = FixedColourNorm {
        wb_r: wb_gains[0],
        wb_b: wb_gains[2],
        luma_min: linear_to_rec709(adj_luma_min),
        luma_max: linear_to_rec709(adj_luma_max).max(linear_to_rec709(adj_luma_min) + 1e-4),
    };

    Ok(AutoColourParams {
        mins_709: curr_mins,
        maxs_709: curr_maxs,
        wb_gains,
        luma_min_lin: adj_luma_min,
        exposure_gain,
        display_gains,
        fixed_params,
    })
}

fn compute_fixed_colour_params(
    fixed: FixedColourNorm,
    cfg: &ColourNormConfig,
) -> Result<([f32; 3], f32, f32, [f32; 3])> {
    if !cfg.max_gain.is_finite() || cfg.max_gain <= 0.0 {
        return Err(ReefShaderError::Message(format!(
            "max_gain must be positive and finite, got {}",
            cfg.max_gain
        )));
    }
    if !fixed.wb_r.is_finite() || fixed.wb_r <= 0.0 {
        return Err(ReefShaderError::Message(format!(
            "fixed colour_norm wb_r must be positive and finite, got {}",
            fixed.wb_r
        )));
    }
    if !fixed.wb_b.is_finite() || fixed.wb_b <= 0.0 {
        return Err(ReefShaderError::Message(format!(
            "fixed colour_norm wb_b must be positive and finite, got {}",
            fixed.wb_b
        )));
    }
    if !fixed.luma_min.is_finite() || !fixed.luma_max.is_finite() {
        return Err(ReefShaderError::Message(format!(
            "fixed colour_norm luminance bounds must be finite (got {}..{})",
            fixed.luma_min, fixed.luma_max
        )));
    }
    if fixed.luma_max <= fixed.luma_min {
        return Err(ReefShaderError::Message(format!(
            "fixed colour_norm luma_max ({}) must be greater than luma_min ({})",
            fixed.luma_max, fixed.luma_min
        )));
    }
    let wb_gains = [fixed.wb_r, 1.0, fixed.wb_b];
    let luma_min_lin = rec709_to_linear(fixed.luma_min);
    let luma_max_lin = rec709_to_linear(fixed.luma_max);
    let exposure_gain = (1.0 / (luma_max_lin - luma_min_lin).max(1e-5)).clamp(0.5, cfg.max_gain);
    let display_gains = [
        wb_gains[0] * exposure_gain,
        wb_gains[1] * exposure_gain,
        wb_gains[2] * exposure_gain,
    ];
    Ok((wb_gains, luma_min_lin, exposure_gain, display_gains))
}

pub fn process_rgba16_ancuti(
    pixels: &mut [u16],
    width: u32,
    height: u32,
    config: &ProcessingConfig,
    lut: Option<&Lut3D>,
    state: &mut ColourState,
) -> Result<()> {
    let w = width as usize;
    let h = height as usize;
    let len = w * h;
    let inv_65535 = 1.0 / 65535.0;

    let mut rgb = std::mem::take(&mut state.ancuti_state.scratch.rgb_work);
    rgb.resize(len, [0.0; 3]);

    let chunk_px = 65_536usize.max(w * 8);
    rgb.par_chunks_mut(chunk_px)
        .zip(pixels.par_chunks(chunk_px * 4))
        .for_each(|(rgb_chunk, px_chunk)| {
            if let Some(l) = lut {
                for (dst, src) in rgb_chunk.iter_mut().zip(px_chunk.chunks_exact(4)) {
                    let px = [
                        src[0] as f32 * inv_65535,
                        src[1] as f32 * inv_65535,
                        src[2] as f32 * inv_65535,
                    ];
                    *dst = l.sample(px);
                }
            } else {
                for (dst, src) in rgb_chunk.iter_mut().zip(px_chunk.chunks_exact(4)) {
                    *dst = [
                        src[0] as f32 * inv_65535,
                        src[1] as f32 * inv_65535,
                        src[2] as f32 * inv_65535,
                    ];
                }
            }
        });

    let res = apply_ancuti_rgb(&mut rgb, w, h, &config.colour_norm, &mut state.ancuti_state);
    let wb_gains = match res {
        Ok(g) => g,
        Err(e) => {
            state.ancuti_state.scratch.rgb_work = rgb;
            return Err(e);
        }
    };
    state.last_gains = wb_gains;
    state.last_mins = [0.0; 3];
    state.last_maxs = [1.0; 3];
    state.last_colour_params = FixedColourNorm::default();
    state.last_exposure_gain = 1.0;

    let apply_gamma = config.gamma.enabled && (config.gamma.gamma - 1.0).abs() >= 1e-6;
    let out_gamma_lut = apply_gamma.then(|| build_pow_lut(config.gamma.gamma));

    pixels
        .par_chunks_mut(w * 4)
        .zip(rgb.par_chunks(w))
        .for_each(|(px_row, rgb_row)| {
            if let Some(ref glut) = out_gamma_lut {
                for x in 0..w {
                    let off = x * 4;
                    let p = rgb_row[x];
                    px_row[off] = (sample_lut_01(glut, p[0]) * 65535.0).round() as u16;
                    px_row[off + 1] = (sample_lut_01(glut, p[1]) * 65535.0).round() as u16;
                    px_row[off + 2] = (sample_lut_01(glut, p[2]) * 65535.0).round() as u16;
                }
            } else {
                for x in 0..w {
                    let off = x * 4;
                    let p = rgb_row[x];
                    px_row[off] = (p[0].clamp(0.0, 1.0) * 65535.0).round() as u16;
                    px_row[off + 1] = (p[1].clamp(0.0, 1.0) * 65535.0).round() as u16;
                    px_row[off + 2] = (p[2].clamp(0.0, 1.0) * 65535.0).round() as u16;
                }
            }
        });

    state.ancuti_state.scratch.rgb_work = rgb;
    Ok(())
}

pub fn process_rgba16_cpu(
    pixels: &mut [u16],
    width: u32,
    height: u32,
    config: &ProcessingConfig,
    lut: Option<&Lut3D>,
    state: &mut ColourState,
) -> Result<()> {
    let w = width as usize;
    let h = height as usize;
    let norm = &config.colour_norm;
    let inv_65535 = 1.0 / 65535.0;

    // 1. Convert input -> optional LUT -> Rec.709 EOTF (linear light).
    let mut lin_rgb = vec![[0.0f32; 3]; w * h];
    for i in 0..(w * h) {
        let off = i * 4;
        let mut rgb = [
            pixels[off] as f32 * inv_65535,
            pixels[off + 1] as f32 * inv_65535,
            pixels[off + 2] as f32 * inv_65535,
        ];
        if let Some(l) = lut {
            rgb = l.sample(rgb);
        }
        lin_rgb[i] = [
            rec709_to_linear(rgb[0]),
            rec709_to_linear(rgb[1]),
            rec709_to_linear(rgb[2]),
        ];
    }

    // 2. Optional linear-light UDCP backscatter dehazing.
    if norm.dehaze > 1e-4 {
        crate::dehaze::apply_udcp_dehaze_linear(&mut lin_rgb, w, h, norm.dehaze, 0.30);
    }

    let (wb_gains, luma_min_lin, exposure_gain) = if norm.enabled {
        if let Some(fixed) = norm.fixed {
            let (wb, l_min, exp_gain, display_gains) = compute_fixed_colour_params(fixed, norm)?;
            state.last_mins = [fixed.luma_min; 3];
            state.last_maxs = [fixed.luma_max; 3];
            state.last_gains = display_gains;
            state.last_colour_params = fixed;
            state.last_exposure_gain = exp_gain;
            (wb, l_min, exp_gain)
        } else {
            if norm.downsample_win == 0 {
                return Err(ReefShaderError::Message(
                    "colour_norm.downsample_win must be greater than 0".to_string(),
                ));
            }
            let win = norm.downsample_win as usize;
            let ds_w = w.div_ceil(win);
            let ds_h = h.div_ceil(win);
            let mut hist = [0u32; HIST_LEN];
            let block_area = (win * win) as f32;
            let bin_scale = (HIST_BINS - 1) as f32;

            for by in 0..ds_h {
                let base_y = by * win;
                for bx in 0..ds_w {
                    let base_x = bx * win;
                    let mut sum = [0.0f32; 3];
                    for dy in 0..win {
                        let cy = (base_y + dy).min(h - 1);
                        for dx in 0..win {
                            let cx = (base_x + dx).min(w - 1);
                            let p = lin_rgb[cy * w + cx];
                            sum[0] += p[0];
                            sum[1] += p[1];
                            sum[2] += p[2];
                        }
                    }
                    let avg_lin = [
                        (sum[0] / block_area).clamp(0.0, 1.0),
                        (sum[1] / block_area).clamp(0.0, 1.0),
                        (sum[2] / block_area).clamp(0.0, 1.0),
                    ];
                    for c in 0..3 {
                        let avg_709 = linear_to_rec709(avg_lin[c]);
                        let bin = (avg_709 * bin_scale).round() as usize;
                        hist[c * HIST_BINS + bin.min(HIST_BINS - 1)] += 1;
                    }
                    let luma_lin =
                        0.2126 * avg_lin[0] + 0.7152 * avg_lin[1] + 0.0722 * avg_lin[2];
                    let luma_709 = linear_to_rec709(luma_lin);
                    let bin_l = (luma_709 * bin_scale).round() as usize;
                    hist[3 * HIST_BINS + bin_l.min(HIST_BINS - 1)] += 1;
                }
            }

            let auto = compute_auto_colour_params(&hist, (ds_w * ds_h) as u32, norm, state)?;
            state.last_mins = auto.mins_709;
            state.last_maxs = auto.maxs_709;
            state.last_gains = auto.display_gains;
            state.last_colour_params = auto.fixed_params;
            state.last_exposure_gain = auto.exposure_gain;
            (auto.wb_gains, auto.luma_min_lin, auto.exposure_gain)
        }
    } else {
        state.last_mins = [0.0; 3];
        state.last_maxs = [1.0; 3];
        state.last_gains = [1.0; 3];
        state.last_colour_params = FixedColourNorm::default();
        state.last_exposure_gain = 1.0;
        ([1.0; 3], 0.0, 1.0)
    };

    let gamma = config.gamma.gamma;
    let gamma_enabled = config.gamma.enabled;
    let norm_enabled = norm.enabled;
    let shoulder_knee = norm.highlight_rolloff;

    for y in 0..h {
        let row_off = y * w * 4;
        for x in 0..w {
            let off = row_off + x * 4;
            let mut rgb = lin_rgb[y * w + x];
            if norm_enabled {
                // Stage 2: Pure Multiplicative White Balance (green WB fixed at 1.0).
                for c in 0..3 {
                    rgb[c] *= wb_gains[c];
                }
                // Stage 3: Luminance-only Exposure & Black-Floor.
                let luma_wb = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
                if luma_wb > 1e-6 {
                    let luma_out = ((luma_wb - luma_min_lin) * exposure_gain).max(0.0);
                    let scale = luma_out / luma_wb;
                    for c in 0..3 {
                        rgb[c] *= scale;
                    }
                }
            }
            rgb = soft_shoulder_rgb(rgb, shoulder_knee);
            for c in 0..3 {
                let mut v = linear_to_rec709(rgb[c]);
                if gamma_enabled {
                    v = v.max(0.0).powf(gamma);
                }
                pixels[off + c] = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
            }
        }
    }

    Ok(())
}

struct GpuBuffers {
    width: u32,
    height: u32,
    in_tex: wgpu::Texture,
    in_tex_view: wgpu::TextureView,
    out_pixels: wgpu::Buffer,
    out_staging: wgpu::Buffer,
    hist_buf: wgpu::Buffer,
    hist_staging: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct GpuColourEngine {
    ctx: GpuContext,
    hist_pipeline: wgpu::ComputePipeline,
    apply_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    lut_buf: wgpu::Buffer,
    lut_key: Option<LutSource>,
    t_map_buf: wgpu::Buffer,
    t_map_cap: usize,
    buffers: Option<GpuBuffers>,
    ancuti: Option<GpuAncutiEngine>,
    udcp: Option<GpuUdcpEngine>,
    resize: Option<GpuResizeEngine>,
    yuv: Option<GpuYuvEngine>,
}

impl GpuColourEngine {
    fn new(ctx: GpuContext) -> Result<Self> {
        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("reefshader-colour-correct"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/colour_correct.wgsl").into(),
                ),
            });

        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("colour-correct-bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Uint,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

        let pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("colour-correct-layout"),
                    bind_group_layouts: &[Some(&bind_group_layout)],
                    immediate_size: 0,
                });

        let hist_pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("colour-histogram-pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("histogram_pass"),
                compilation_options: Default::default(),
                cache: None,
            });

        let apply_pipeline =
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("colour-apply-pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("apply_pass"),
                    compilation_options: Default::default(),
                    cache: None,
                });

        let lut_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lut-dummy"),
            size: std::mem::size_of::<[f32; 4]>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let t_map_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dehaze-tmap-dummy"),
            size: std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            ctx,
            hist_pipeline,
            apply_pipeline,
            bind_group_layout,
            lut_buf,
            lut_key: None,
            t_map_buf,
            t_map_cap: 1,
            buffers: None,
            ancuti: None,
            udcp: None,
            resize: None,
            yuv: None,
        })
    }

    fn process_rgba16_ancuti_inplace(
        &mut self,
        pixels: &mut [u16],
        width: u32,
        height: u32,
        config: &ProcessingConfig,
        active_lut: Option<(&LutSource, &Lut3D)>,
        state: &mut ColourState,
    ) -> Result<()> {
        self.process_rgba16_ancuti_io(PixelIo::InPlace(pixels), width, height, None, config, active_lut, state)
    }

    #[allow(clippy::too_many_arguments)]
    fn process_rgba16_ancuti(
        &mut self,
        src_pixels: &[u16],
        dst_pixels: &mut [u16],
        width: u32,
        height: u32,
        resize_target: Option<(CropRect, u32, u32)>,
        config: &ProcessingConfig,
        active_lut: Option<(&LutSource, &Lut3D)>,
        state: &mut ColourState,
    ) -> Result<()> {
        self.process_rgba16_ancuti_io(
            PixelIo::Separate(src_pixels, dst_pixels),
            width,
            height,
            resize_target,
            config,
            active_lut,
            state,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn process_rgba16_ancuti_io(
        &mut self,
        io: PixelIo<'_>,
        width: u32,
        height: u32,
        resize_target: Option<(CropRect, u32, u32)>,
        config: &ProcessingConfig,
        active_lut: Option<(&LutSource, &Lut3D)>,
        state: &mut ColourState,
    ) -> Result<()> {
        let lut_rebound = self.ensure_lut(active_lut);
        let _ = self.ensure_buffers(width, height, lut_rebound);
        let ancuti = self
            .ancuti
            .get_or_insert_with(|| GpuAncutiEngine::new(&self.ctx.device));
        let resize = match resize_target {
            Some((crop, dst_w, dst_h)) => {
                let r = self
                    .resize
                    .get_or_insert_with(|| GpuResizeEngine::new(&self.ctx.device));
                Some((r, crop, dst_w, dst_h))
            }
            None => None,
        };
        let bufs = self.buffers.as_ref().unwrap();
        let (wb_gains, fixed_params) = ancuti.process_rgba16(
            &self.ctx.device,
            &self.ctx.queue,
            &bufs.in_tex,
            &bufs.in_tex_view,
            &bufs.out_pixels,
            &bufs.out_staging,
            &self.lut_buf,
            io,
            width,
            height,
            resize,
            config,
            active_lut.map(|(_, l)| l),
            &mut state.ancuti_state,
        )?;
        state.last_gains = wb_gains;
        state.last_mins = [0.0; 3];
        state.last_maxs = [1.0; 3];
        state.last_colour_params = fixed_params;
        state.last_exposure_gain = 1.0;
        Ok(())
    }

    fn ensure_t_map_cap(&mut self, needed: usize) -> bool {
        if needed > self.t_map_cap {
            let new_cap = needed.next_power_of_two();
            self.t_map_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dehaze-tmap"),
                size: (new_cap * std::mem::size_of::<f32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.t_map_cap = new_cap;
            true
        } else {
            false
        }
    }

    fn ensure_lut(&mut self, active_lut: Option<(&LutSource, &Lut3D)>) -> bool {
        let Some((source, lut)) = active_lut else {
            return false;
        };
        if self.lut_key.as_ref() == Some(source) {
            return false;
        }
        let byte_len = (lut.table.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        let new_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lut-3d-table"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.ctx
            .queue
            .write_buffer(&new_buf, 0, bytemuck::cast_slice(&lut.table));
        self.lut_buf = new_buf;
        self.lut_key = Some(source.clone());
        true
    }

    fn make_bind_group(
        &self,
        params_buf: &wgpu::Buffer,
        in_tex_view: &wgpu::TextureView,
        out_pixels: &wgpu::Buffer,
        hist_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("colour-correct-bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(in_tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_pixels.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: hist_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.lut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.t_map_buf.as_entire_binding(),
                    },
                ],
            })
    }

    fn ensure_buffers(&mut self, width: u32, height: u32, lut_rebound: bool) -> &GpuBuffers {
        let needs_alloc = match &self.buffers {
            Some(b) => b.width != width || b.height != height,
            None => true,
        };

        if needs_alloc {
            let pixel_bytes = (width as u64) * (height as u64) * 8;
            let hist_bytes = (HIST_LEN * std::mem::size_of::<u32>()) as u64;
            let params_bytes = std::mem::size_of::<ShaderParams>() as u64;

            let in_tex = self.ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("in-pixels-tex"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST,
                texture_binding_view_dimension: None,
                view_formats: &[],
            });
            let in_tex_view = in_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let out_pixels = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out-pixels"),
                size: pixel_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let out_staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out-staging"),
                size: pixel_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let hist_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hist-buf"),
                size: hist_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let hist_staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hist-staging"),
                size: hist_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let params_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("colour-params"),
                size: params_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bind_group =
                self.make_bind_group(&params_buf, &in_tex_view, &out_pixels, &hist_buf);

            self.buffers = Some(GpuBuffers {
                width,
                height,
                in_tex,
                in_tex_view,
                out_pixels,
                out_staging,
                hist_buf,
                hist_staging,
                params_buf,
                bind_group,
            });
        } else if lut_rebound {
            let b = self.buffers.as_ref().unwrap();
            let new_bg =
                self.make_bind_group(&b.params_buf, &b.in_tex_view, &b.out_pixels, &b.hist_buf);
            self.buffers.as_mut().unwrap().bind_group = new_bg;
        }

        self.buffers.as_ref().unwrap()
    }

    fn read_buffer_device<T: Pod>(
        device: &wgpu::Device,
        staging: &wgpu::Buffer,
        dst: &mut [T],
    ) -> Result<()> {
        let slice = staging.slice(..);
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready_cb = Arc::clone(&ready);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            if res.is_ok() {
                ready_cb.store(true, std::sync::atomic::Ordering::Release);
            }
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| ReefShaderError::Message(format!("GPU device poll failed: {e}")))?;
        if !ready.load(std::sync::atomic::Ordering::Acquire) {
            return Err(ReefShaderError::Message(
                "Failed to map GPU staging buffer".to_string(),
            ));
        }
        {
            let data = slice.get_mapped_range().map_err(|e| {
                ReefShaderError::Message(format!("Failed to get mapped GPU buffer range: {e}"))
            })?;
            let src: &[T] = bytemuck::cast_slice(&data);
            dst.copy_from_slice(src);
        }
        staging.unmap();
        Ok(())
    }

    fn read_buffer<T: Pod>(&self, staging: &wgpu::Buffer, dst: &mut [T]) -> Result<()> {
        Self::read_buffer_device(&self.ctx.device, staging, dst)
    }

    fn process_rgba16_inplace(
        &mut self,
        pixels: &mut [u16],
        width: u32,
        height: u32,
        config: &ProcessingConfig,
        active_lut: Option<(&LutSource, &Lut3D)>,
        state: &mut ColourState,
    ) -> Result<()> {
        self.process_rgba16_inner(PixelIo::InPlace(pixels), width, height, None, config, active_lut, state)
    }

    #[allow(clippy::too_many_arguments)]
    fn process_rgba16(
        &mut self,
        src_pixels: &[u16],
        dst_pixels: &mut [u16],
        width: u32,
        height: u32,
        resize_target: Option<(CropRect, u32, u32)>,
        config: &ProcessingConfig,
        active_lut: Option<(&LutSource, &Lut3D)>,
        state: &mut ColourState,
    ) -> Result<()> {
        self.process_rgba16_inner(
            PixelIo::Separate(src_pixels, dst_pixels),
            width,
            height,
            resize_target,
            config,
            active_lut,
            state,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn process_rgba16_inner(
        &mut self,
        mut io: PixelIo<'_>,
        width: u32,
        height: u32,
        resize_target: Option<(CropRect, u32, u32)>,
        config: &ProcessingConfig,
        active_lut: Option<(&LutSource, &Lut3D)>,
        state: &mut ColourState,
    ) -> Result<()> {
        if config.colour_norm.enabled && config.colour_norm.downsample_win == 0 {
            return Err(ReefShaderError::Message(
                "colour_norm.downsample_win must be greater than 0".to_string(),
            ));
        }
        let win = if config.colour_norm.enabled {
            config.colour_norm.downsample_win
        } else {
            1
        };
        let ds_width = width.div_ceil(win);
        let ds_height = height.div_ceil(win);

        let (lut_enabled, lut_size, lut_domain_min, lut_domain_max) = match active_lut {
            Some((_, lut)) => (
                1u32,
                lut.size,
                [lut.domain_min[0], lut.domain_min[1], lut.domain_min[2], 0.0],
                [lut.domain_max[0], lut.domain_max[1], lut.domain_max[2], 0.0],
            ),
            None => (0u32, 2u32, [0.0; 4], [1.0, 1.0, 1.0, 0.0]),
        };

        let lut_rebound = self.ensure_lut(active_lut);
        let dehaze_active = config.colour_norm.dehaze > 1e-4;
        let t_map_rebound = if dehaze_active {
            let dw = width.div_ceil(4).max(1) as usize;
            let dh = height.div_ceil(4).max(1) as usize;
            self.ensure_t_map_cap(dw * dh)
        } else {
            false
        };
        let _ = self.ensure_buffers(width, height, lut_rebound || t_map_rebound);
        let bufs = self.buffers.as_ref().unwrap();

        if let Some(src) = io.src() {
            self.ctx.queue.write_texture(
                bufs.in_tex.as_image_copy(),
                bytemuck::cast_slice(src),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 8),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }

        let (dehaze_enabled, dehaze_w, dehaze_h, veiling_light) = if dehaze_active {
            let udcp = self
                .udcp
                .get_or_insert_with(|| GpuUdcpEngine::new(&self.ctx.device));
            let (veiling, dw, dh) = udcp.estimate_into_t_map(
                &self.ctx.device,
                &self.ctx.queue,
                &bufs.in_tex_view,
                &self.lut_buf,
                &self.t_map_buf,
                width,
                height,
                active_lut.map(|(_, l)| l),
                config.colour_norm.dehaze,
                0.30,
            )?;
            (1u32, dw, dh, veiling)
        } else {
            (0u32, 1u32, 1u32, [0.0; 4])
        };

        let mut params = ShaderParams {
            width,
            height,
            downsample_win: win,
            ds_width,
            ds_height,
            colour_norm_enabled: u32::from(config.colour_norm.enabled),
            gamma_enabled: u32::from(config.gamma.enabled),
            gamma: config.gamma.gamma,
            lut_enabled,
            lut_size,
            dehaze_enabled,
            dehaze_w,
            dehaze_h,
            highlight_rolloff: config.colour_norm.highlight_rolloff,
            luma_min_lin: 0.0,
            exposure_gain: 1.0,
            gains_lin: [1.0; 4],
            lut_domain_min,
            lut_domain_max,
            veiling_light,
        };

        let bufs = self.buffers.as_ref().unwrap();

        if config.colour_norm.enabled {
            if let Some(fixed) = config.colour_norm.fixed {
                let (wb, l_min, exp_gain, display_gains) =
                    compute_fixed_colour_params(fixed, &config.colour_norm)?;
                params.gains_lin = [wb[0], wb[1], wb[2], 1.0];
                params.luma_min_lin = l_min;
                params.exposure_gain = exp_gain;
                state.last_mins = [fixed.luma_min; 3];
                state.last_maxs = [fixed.luma_max; 3];
                state.last_gains = display_gains;
                state.last_colour_params = fixed;
                state.last_exposure_gain = exp_gain;
            } else {
                self.ctx
                    .queue
                    .write_buffer(&bufs.params_buf, 0, bytemuck::bytes_of(&params));

                let mut encoder =
                    self.ctx
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("hist-encoder"),
                        });
                encoder.clear_buffer(&bufs.hist_buf, 0, None);
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("hist-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.hist_pipeline);
                    cpass.set_bind_group(0, &bufs.bind_group, &[]);
                    cpass.dispatch_workgroups(ds_width.div_ceil(16), ds_height.div_ceil(16), 1);
                }
                encoder.copy_buffer_to_buffer(
                    &bufs.hist_buf,
                    0,
                    &bufs.hist_staging,
                    0,
                    (HIST_LEN * std::mem::size_of::<u32>()) as u64,
                );
                self.ctx.queue.submit(Some(encoder.finish()));

                let mut hist = [0u32; HIST_LEN];
                self.read_buffer(&bufs.hist_staging, &mut hist)?;
                let auto = compute_auto_colour_params(
                    &hist,
                    ds_width * ds_height,
                    &config.colour_norm,
                    state,
                )?;
                params.gains_lin = [auto.wb_gains[0], auto.wb_gains[1], auto.wb_gains[2], 1.0];
                params.luma_min_lin = auto.luma_min_lin;
                params.exposure_gain = auto.exposure_gain;
                state.last_mins = auto.mins_709;
                state.last_maxs = auto.maxs_709;
                state.last_gains = auto.display_gains;
                state.last_colour_params = auto.fixed_params;
                state.last_exposure_gain = auto.exposure_gain;
            }
        } else {
            state.last_mins = [0.0; 3];
            state.last_maxs = [1.0; 3];
            state.last_gains = [1.0; 3];
            state.last_colour_params = FixedColourNorm::default();
            state.last_exposure_gain = 1.0;
        }

        self.ctx
            .queue
            .write_buffer(&bufs.params_buf, 0, bytemuck::bytes_of(&params));

        let mut encoder =
            self.ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("apply-encoder"),
                });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("apply-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.apply_pipeline);
            cpass.set_bind_group(0, &bufs.bind_group, &[]);
            cpass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        if let Some((crop, dst_w, dst_h)) = resize_target {
            let out_buf_ref = &self.buffers.as_ref().unwrap().out_pixels;
            let resizer = self
                .resize
                .get_or_insert_with(|| GpuResizeEngine::new(&self.ctx.device));
            let staging = resizer.encode_crop_and_resize(
                &self.ctx.device,
                &self.ctx.queue,
                &mut encoder,
                out_buf_ref,
                width,
                height,
                crop,
                dst_w,
                dst_h,
            );
            self.ctx.queue.submit(Some(encoder.finish()));
            Self::read_buffer_device(&self.ctx.device, staging, io.dst_mut())?;
        } else {
            encoder.copy_buffer_to_buffer(
                &bufs.out_pixels,
                0,
                &bufs.out_staging,
                0,
                (width as u64) * (height as u64) * 8,
            );
            self.ctx.queue.submit(Some(encoder.finish()));
            self.read_buffer(&bufs.out_staging, io.dst_mut())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_colour_norm_recovers_underwater_red() {
        let w = 16u32;
        let h = 16u32;
        let mut pixels = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let t = x as f32 / (w - 1) as f32;
                let off = ((y * w + x) * 4) as usize;
                // Simulated underwater tint: very weak red [0.02..0.10], strong green/blue.
                pixels[off] = ((0.02 + 0.08 * t) * 65535.0) as u16;
                pixels[off + 1] = ((0.20 + 0.50 * t) * 65535.0) as u16;
                pixels[off + 2] = ((0.30 + 0.60 * t) * 65535.0) as u16;
                pixels[off + 3] = 65535;
            }
        }
        let original = pixels.clone();

        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gamma.enabled = false;
        cfg.colour_norm.method = ColourNormMethod::Udcp;
        cfg.colour_norm.downsample_win = 1;
        cfg.colour_norm.dehaze = 0.0;
        cfg.colour_norm.highlight_rolloff = 1.0;
        cfg.colour_norm.max_channel_ratio = 10.0;
        cfg.colour_norm.max_gain = 10.0;

        let mut pipeline = ColourPipeline::new(true).unwrap();
        pipeline.process_rgba16(&mut pixels, w, h, &cfg).unwrap();

        // Red gain is clamped at max_gain (10.0), boosting red across the full frame.
        let left_bright_off = (7 * 4) as usize;
        assert!(pixels[left_bright_off] > original[left_bright_off] * 4);
        let right_off = (8 * 4) as usize;
        assert!(pixels[right_off] > original[right_off] * 4);
    }

    #[test]
    fn cpu_lut_runs_as_first_stage_before_colour_norm() {
        let lut_path = std::env::temp_dir().join("reefshader_test_swap_rb.cube");
        let cube = "\
TITLE \"Swap RB\"
LUT_3D_SIZE 2
0.0 0.0 0.0
0.0 0.0 1.0
0.0 1.0 0.0
0.0 1.0 1.0
1.0 0.0 0.0
1.0 0.0 1.0
1.0 1.0 0.0
1.0 1.0 1.0
";
        std::fs::write(&lut_path, cube).unwrap();

        let w = 4u32;
        let h = 4u32;
        let mut pixels = vec![0u16; (w * h * 4) as usize];
        for px in pixels.chunks_exact_mut(4) {
            px[0] = (0.2 * 65535.0) as u16;
            px[1] = (0.5 * 65535.0) as u16;
            px[2] = (0.8 * 65535.0) as u16;
            px[3] = 65535;
        }

        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.lut.profile = crate::config::InputColourConfig::Explicit(
            crate::config::ColourProfile::CustomLut,
        );
        cfg.lut.custom_path = Some(lut_path.clone());
        cfg.colour_norm.enabled = false;
        cfg.colour_norm.dehaze = 0.0;
        cfg.colour_norm.highlight_rolloff = 1.0;
        cfg.gamma.enabled = false;

        let mut pipeline = ColourPipeline::new(true).unwrap();
        pipeline.process_rgba16(&mut pixels, w, h, &cfg).unwrap();

        let _ = std::fs::remove_file(&lut_path);

        // R and B should be swapped by the LUT.
        let r = pixels[0] as f32 / 65535.0;
        let g = pixels[1] as f32 / 65535.0;
        let b = pixels[2] as f32 / 65535.0;
        assert!((r - 0.8).abs() < 1e-3, "expected R~0.8, got {r}");
        assert!((g - 0.5).abs() < 1e-3, "expected G~0.5, got {g}");
        assert!((b - 0.2).abs() < 1e-3, "expected B~0.2, got {b}");
    }

    #[test]
    fn rec709_eotf_oetf_roundtrips_cleanly() {
        for i in 0..=1000 {
            let v = i as f32 / 1000.0;
            let lin = rec709_to_linear(v);
            let back = linear_to_rec709(lin);
            assert!(
                (back - v).abs() < 1e-5,
                "Rec.709 round-trip error at {v}: lin={lin}, back={back}"
            );
        }
    }

    #[test]
    fn temporal_smoothing_interpolates_gains() {
        let mut cfg = ColourNormConfig::default();
        cfg.temporal_smoothing = 0.5;
        let mut state = ColourState::default();

        let mut hist1 = [0u32; HIST_LEN];
        hist1[100] = 10;
        hist1[1000] = 10;
        hist1[HIST_BINS + 100] = 20;
        hist1[2 * HIST_BINS + 100] = 20;
        hist1[3 * HIST_BINS + 100] = 20;
        let auto1 = compute_auto_colour_params(&hist1, 20, &cfg, &mut state).unwrap();

        let mut hist2 = [0u32; HIST_LEN];
        hist2[2000] = 20;
        hist2[HIST_BINS + 2000] = 20;
        hist2[2 * HIST_BINS + 2000] = 20;
        hist2[3 * HIST_BINS + 2000] = 20;
        let auto2 = compute_auto_colour_params(&hist2, 20, &cfg, &mut state).unwrap();

        assert!(auto2.mins_709[0] > auto1.mins_709[0]);
        assert!(auto2.mins_709[0] < (2000.0 / 4095.0));
    }

    #[test]
    fn fixed_colour_norm_applies_exact_bounds_and_records_metrics() {
        let mut pixels = vec![16384u16, 16384, 16384, 65535]; // ~0.25 Rec.709 grey
        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gamma.enabled = false;
        cfg.colour_norm.method = ColourNormMethod::Udcp;
        cfg.colour_norm.dehaze = 0.0;
        cfg.colour_norm.highlight_rolloff = 1.0;
        let fixed = FixedColourNorm {
            wb_r: 1.5,
            wb_b: 0.95,
            luma_min: 0.0,
            luma_max: 0.8,
        };
        cfg.colour_norm.fixed = Some(fixed);

        let mut pipeline = ColourPipeline::new(true).unwrap();
        pipeline.process_rgba16(&mut pixels, 1, 1, &cfg).unwrap();

        let expected_exp = 1.0 / rec709_to_linear(0.8);
        assert!((pipeline.last_exposure_gain() - expected_exp).abs() < 1e-4);
        assert_eq!(pipeline.last_colour_params(), fixed);
        // Green WB is fixed at 1.0, so total green gain equals exposure_gain.
        assert!((pipeline.last_gains()[1] - expected_exp).abs() < 1e-4);
        assert!((pipeline.last_gains()[0] - 1.5 * expected_exp).abs() < 1e-4);
        assert!((pipeline.last_gains()[2] - 0.95 * expected_exp).abs() < 1e-4);

        let in_lin = rec709_to_linear(16384.0 / 65535.0);
        let wb = [1.5f32, 1.0, 0.95];
        for c in 0..3 {
            let expected_709 = linear_to_rec709((in_lin * wb[c] * expected_exp).clamp(0.0, 1.0));
            let actual_709 = pixels[c] as f32 / 65535.0;
            assert!((actual_709 - expected_709).abs() < 1e-3);
        }
    }

    #[test]
    fn cpu_ancuti_boosts_red_and_applies_gamma() {
        let w = 64u32;
        let h = 48u32;
        let mut pixels = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let tx = x as f32 / (w - 1) as f32;
                let ty = y as f32 / (h - 1) as f32;
                pixels[off] = ((0.04 + 0.08 * tx) * 65535.0) as u16;
                pixels[off + 1] = ((0.22 + 0.45 * ty) * 65535.0) as u16;
                pixels[off + 2] = ((0.30 + 0.50 * (1.0 - tx)) * 65535.0) as u16;
                pixels[off + 3] = 65535;
            }
        }
        let orig = pixels.clone();
        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.colour_norm.method = ColourNormMethod::Ancuti;
        cfg.colour_norm.temporal_smoothing = 0.0;
        cfg.gamma.enabled = true;
        cfg.gamma.gamma = 1.1;

        let mut pipeline = ColourPipeline::new(true).unwrap();
        pipeline.process_rgba16(&mut pixels, w, h, &cfg).unwrap();

        // Red channel should be boosted across the full frame.
        let mid_left = ((h / 2) * w + w / 4) as usize * 4;
        assert!(pixels[mid_left] > orig[mid_left] * 2);
        let mid_right = ((h / 2) * w + 3 * w / 4) as usize * 4;
        assert!(pixels[mid_right] > orig[mid_right] * 2);
    }

    #[test]
    #[ignore = "requires GPU adapter"]
    fn gpu_ancuti_matches_cpu_ancuti() {
        let w = 130u32; // non-multiple of 16 to exercise boundary & odd pyramid dims
        let h = 98u32;
        let mut base_pixels = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let tx = x as f32 / (w - 1) as f32;
                let ty = y as f32 / (h - 1) as f32;
                let wave = ((x as f32 * 0.25).sin() * (y as f32 * 0.2).cos()) * 0.08;
                base_pixels[off] = ((0.05 + 0.10 * tx + wave).clamp(0.0, 1.0) * 65535.0) as u16;
                base_pixels[off + 1] = ((0.25 + 0.45 * ty + wave).clamp(0.0, 1.0) * 65535.0) as u16;
                base_pixels[off + 2] =
                    ((0.35 + 0.45 * (1.0 - tx) - wave).clamp(0.0, 1.0) * 65535.0) as u16;
                base_pixels[off + 3] = 65535;
            }
        }

        let mut cfg = ProcessingConfig::default();
        cfg.colour_norm.method = ColourNormMethod::Ancuti;
        cfg.colour_norm.temporal_smoothing = 0.0;
        cfg.colour_norm.ancuti.pyramid_levels = 3;
        cfg.gamma.enabled = true;
        cfg.gamma.gamma = 1.0;

        let mut cpu_px = base_pixels.clone();
        let mut gpu_px = base_pixels.clone();

        let mut cpu_pipe = ColourPipeline::new(true).unwrap();
        let mut gpu_pipe = ColourPipeline::new(false).unwrap();

        cpu_pipe.process_rgba16(&mut cpu_px, w, h, &cfg).unwrap();
        gpu_pipe.process_rgba16(&mut gpu_px, w, h, &cfg).unwrap();

        for c in 0..3 {
            let dg = (cpu_pipe.last_gains()[c] - gpu_pipe.last_gains()[c]).abs();
            assert!(
                dg < 2e-3,
                "WB gain mismatch on channel {c}: cpu={:?} vs gpu={:?}",
                cpu_pipe.last_gains(),
                gpu_pipe.last_gains()
            );
        }

        let mut max_diff = 0.0f32;
        let mut sum_diff = 0.0f64;
        let mut count = 0usize;
        for (c, g) in cpu_px.chunks_exact(4).zip(gpu_px.chunks_exact(4)) {
            assert_eq!(c[3], g[3], "alpha channel should be preserved");
            for ch in 0..3 {
                let d = (c[ch] as f32 - g[ch] as f32).abs() / 65535.0;
                if d > max_diff {
                    max_diff = d;
                }
                sum_diff += f64::from(d);
                count += 1;
            }
        }
        let mean_diff = sum_diff / count as f64;
        assert!(
            mean_diff < 0.005 && max_diff < 0.025,
            "GPU vs CPU Ancuti mismatch: mean_diff={mean_diff:.6}, max_diff={max_diff:.6}"
        );
    }

    #[test]
    #[ignore = "requires GPU adapter"]
    fn gpu_udcp_matches_cpu_udcp() {
        let w = 512u32;
        let h = 384u32;
        let mut base_pixels = vec![0u16; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let tx = x as f32 / (w - 1) as f32;
                let ty = y as f32 / (h - 1) as f32;
                let wave = ((x as f32 * 0.15).sin() * (y as f32 * 0.12).cos()) * 0.06;
                base_pixels[off] = ((0.06 + 0.12 * tx + wave).clamp(0.0, 1.0) * 65535.0) as u16;
                base_pixels[off + 1] = ((0.25 + 0.45 * ty + wave).clamp(0.0, 1.0) * 65535.0) as u16;
                base_pixels[off + 2] =
                    ((0.35 + 0.45 * (1.0 - tx) - wave).clamp(0.0, 1.0) * 65535.0) as u16;
                base_pixels[off + 3] = 65535;
            }
        }

        let mut cfg = ProcessingConfig::default();
        cfg.colour_norm.method = ColourNormMethod::Udcp;
        cfg.colour_norm.dehaze = 0.50;
        cfg.colour_norm.temporal_smoothing = 0.0;
        cfg.gamma.enabled = true;
        cfg.gamma.gamma = 1.0;

        let mut cpu_px = base_pixels.clone();
        let mut gpu_px = base_pixels.clone();

        let mut cpu_pipe = ColourPipeline::new(true).unwrap();
        let mut gpu_pipe = ColourPipeline::new(false).unwrap();

        cpu_pipe.process_rgba16(&mut cpu_px, w, h, &cfg).unwrap();
        gpu_pipe.process_rgba16(&mut gpu_px, w, h, &cfg).unwrap();

        let mut max_diff = 0.0f32;
        let mut sum_diff = 0.0f64;
        let mut count = 0usize;
        for (c, g) in cpu_px.chunks_exact(4).zip(gpu_px.chunks_exact(4)) {
            assert_eq!(c[3], g[3], "alpha channel should be preserved");
            for ch in 0..3 {
                let d = (c[ch] as f32 - g[ch] as f32).abs() / 65535.0;
                if d > max_diff {
                    max_diff = d;
                }
                sum_diff += f64::from(d);
                count += 1;
            }
        }
        let mean_diff = sum_diff / count as f64;
        assert!(
            mean_diff < 0.005 && max_diff < 0.015,
            "GPU vs CPU UDCP mismatch: mean_diff={mean_diff:.6}, max_diff={max_diff:.6}"
        );
    }
}
