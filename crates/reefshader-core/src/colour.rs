use std::path::PathBuf;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::config::{ColourNormConfig, FixedColourNorm, ProcessingConfig};
use crate::error::{ReefShaderError, Result};
use crate::gpu::GpuContext;
use crate::lut::Lut3D;

const HIST_BINS: usize = 4096;
const HIST_LEN: usize = 3 * HIST_BINS;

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
    side_by_side: u32,
    gamma: f32,
    blackpoint_lin: f32,
    lut_enabled: u32,
    lut_size: u32,
    mins_lin: [f32; 4],
    gains_lin: [f32; 4],
    lut_domain_min: [f32; 4],
    lut_domain_max: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct ColourState {
    prev_mins: Option<[f32; 3]>,
    prev_maxs: Option<[f32; 3]>,
    last_mins: [f32; 3],
    last_maxs: [f32; 3],
    last_gains: [f32; 3],
}

impl Default for ColourState {
    fn default() -> Self {
        Self {
            prev_mins: None,
            prev_maxs: None,
            last_mins: [0.0; 3],
            last_maxs: [1.0; 3],
            last_gains: [1.0; 3],
        }
    }
}

impl ColourState {
    pub fn reset(&mut self) {
        self.prev_mins = None;
        self.prev_maxs = None;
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
    lut_cache: Option<(PathBuf, Lut3D)>,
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
        })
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

        let active_lut: Option<(&PathBuf, &Lut3D)> = if config.lut.enabled {
            let path = config.lut.path.as_ref().ok_or_else(|| {
                ReefShaderError::Message(
                    "Input LUT is enabled, but no .cube LUT file was selected".to_string(),
                )
            })?;
            let needs_load = self
                .lut_cache
                .as_ref()
                .is_none_or(|(cached_path, _)| cached_path != path);
            if needs_load {
                let lut = Lut3D::load_cube(path)?;
                self.lut_cache = Some((path.clone(), lut));
            }
            self.lut_cache.as_ref().map(|(p, l)| (p, l))
        } else {
            None
        };

        match &mut self.backend {
            PipelineBackend::Gpu(engine) => {
                engine.process_rgba16(pixels, width, height, config, active_lut, &mut self.state)
            }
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

fn compute_mins_and_gains(
    hist: &[u32; HIST_LEN],
    total_samples: u32,
    cfg: &ColourNormConfig,
    state: &mut ColourState,
) -> Result<([f32; 3], [f32; 3], [f32; 3])> {
    if !cfg.temporal_smoothing.is_finite() || !(0.0..1.0).contains(&cfg.temporal_smoothing) {
        return Err(ReefShaderError::Message(format!(
            "temporal_smoothing must be in [0.0, 1.0), got {}",
            cfg.temporal_smoothing
        )));
    }
    if !cfg.blackpoint.is_finite()
        || !cfg.whitepoint.is_finite()
        || cfg.whitepoint <= cfg.blackpoint
    {
        return Err(ReefShaderError::Message(format!(
            "whitepoint ({}) must be greater than blackpoint ({})",
            cfg.whitepoint, cfg.blackpoint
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

    for c in 0..3 {
        let channel_hist = &hist[c * HIST_BINS..(c + 1) * HIST_BINS];
        curr_mins[c] = quantile_from_hist(channel_hist, total_samples, cfg.quantile_low)?;
        curr_maxs[c] = quantile_from_hist(channel_hist, total_samples, cfg.quantile_high)?;
    }

    let smoothing = cfg.temporal_smoothing;
    let alpha = 1.0 - smoothing;
    if let (Some(prev_mins), Some(prev_maxs)) = (state.prev_mins, state.prev_maxs) {
        for c in 0..3 {
            curr_mins[c] = curr_mins[c] * alpha + prev_mins[c] * smoothing;
            curr_maxs[c] = curr_maxs[c] * alpha + prev_maxs[c] * smoothing;
        }
    }
    state.prev_mins = Some(curr_mins);
    state.prev_maxs = Some(curr_maxs);

    let black_lin = rec709_to_linear(cfg.blackpoint);
    let white_lin = rec709_to_linear(cfg.whitepoint);
    let span_lin = white_lin - black_lin;
    let mut gains = [1.0f32; 3];
    for c in 0..3 {
        let min_lin = rec709_to_linear(curr_mins[c]);
        let max_lin = rec709_to_linear(curr_maxs[c]);
        let range_lin = (max_lin - min_lin).max(1e-6);
        gains[c] = (span_lin / range_lin).min(cfg.max_gain);
    }

    Ok((curr_mins, curr_maxs, gains))
}

fn compute_fixed_mins_and_gains(
    fixed: FixedColourNorm,
    cfg: &ColourNormConfig,
) -> Result<([f32; 3], [f32; 3], [f32; 3])> {
    if !cfg.blackpoint.is_finite()
        || !cfg.whitepoint.is_finite()
        || cfg.whitepoint <= cfg.blackpoint
    {
        return Err(ReefShaderError::Message(format!(
            "whitepoint ({}) must be greater than blackpoint ({})",
            cfg.whitepoint, cfg.blackpoint
        )));
    }
    let black_lin = rec709_to_linear(cfg.blackpoint);
    let white_lin = rec709_to_linear(cfg.whitepoint);
    let span_lin = white_lin - black_lin;
    let mut gains = [1.0f32; 3];
    for c in 0..3 {
        if !fixed.mins[c].is_finite() || !fixed.maxs[c].is_finite() {
            return Err(ReefShaderError::Message(format!(
                "fixed colour_norm channel {c} bounds must be finite (got {}..{})",
                fixed.mins[c], fixed.maxs[c]
            )));
        }
        if fixed.maxs[c] <= fixed.mins[c] {
            return Err(ReefShaderError::Message(format!(
                "fixed colour_norm channel {c} max ({}) must be greater than min ({})",
                fixed.maxs[c], fixed.mins[c]
            )));
        }
        let min_lin = rec709_to_linear(fixed.mins[c]);
        let max_lin = rec709_to_linear(fixed.maxs[c]);
        gains[c] = span_lin / (max_lin - min_lin).max(1e-6);
    }
    Ok((fixed.mins, fixed.maxs, gains))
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

    let (mins, maxs, gains) = if norm.enabled {
        if let Some(fixed) = norm.fixed {
            compute_fixed_mins_and_gains(fixed, norm)?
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
            let inv_65535 = 1.0 / 65535.0;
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
                            let off = (cy * w + cx) * 4;
                            let mut rgb = [
                                pixels[off] as f32 * inv_65535,
                                pixels[off + 1] as f32 * inv_65535,
                                pixels[off + 2] as f32 * inv_65535,
                            ];
                            if let Some(l) = lut {
                                rgb = l.sample(rgb);
                            }
                            sum[0] += rec709_to_linear(rgb[0]);
                            sum[1] += rec709_to_linear(rgb[1]);
                            sum[2] += rec709_to_linear(rgb[2]);
                        }
                    }
                    for c in 0..3 {
                        let avg_709 = linear_to_rec709((sum[c] / block_area).clamp(0.0, 1.0));
                        let bin = (avg_709 * bin_scale).round() as usize;
                        hist[c * HIST_BINS + bin.min(HIST_BINS - 1)] += 1;
                    }
                }
            }

            compute_mins_and_gains(&hist, (ds_w * ds_h) as u32, norm, state)?
        }
    } else {
        ([0.0; 3], [1.0; 3], [1.0; 3])
    };
    state.last_mins = mins;
    state.last_maxs = maxs;
    state.last_gains = gains;

    let mins_lin = [
        rec709_to_linear(mins[0]),
        rec709_to_linear(mins[1]),
        rec709_to_linear(mins[2]),
    ];
    let blackpoint_lin = rec709_to_linear(norm.blackpoint);

    let inv_65535 = 1.0 / 65535.0;
    let half_w = w / 2;
    let gamma = config.gamma.gamma;
    let gamma_enabled = config.gamma.enabled;
    let norm_enabled = norm.enabled;
    let side_by_side = config.output.side_by_side;

    for y in 0..h {
        let row_off = y * w * 4;
        for x in 0..w {
            if side_by_side && x >= half_w {
                continue;
            }
            let off = row_off + x * 4;
            let mut rgb = [
                pixels[off] as f32 * inv_65535,
                pixels[off + 1] as f32 * inv_65535,
                pixels[off + 2] as f32 * inv_65535,
            ];
            if let Some(l) = lut {
                rgb = l.sample(rgb);
            }
            for c in 0..3 {
                // Rec.709 EOTF -> linear-light colour norm -> Rec.709 OETF -> optional gamma
                let mut v = rec709_to_linear(rgb[c]);
                if norm_enabled {
                    v = ((v - mins_lin[c]) * gains[c] + blackpoint_lin).clamp(0.0, 1.0);
                }
                v = linear_to_rec709(v);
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
    in_pixels: wgpu::Buffer,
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
    lut_key: Option<PathBuf>,
    buffers: Option<GpuBuffers>,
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
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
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

        Ok(Self {
            ctx,
            hist_pipeline,
            apply_pipeline,
            bind_group_layout,
            lut_buf,
            lut_key: None,
            buffers: None,
        })
    }

    fn ensure_lut(&mut self, active_lut: Option<(&PathBuf, &Lut3D)>) -> bool {
        let Some((path, lut)) = active_lut else {
            return false;
        };
        if self.lut_key.as_ref() == Some(path) {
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
        self.lut_key = Some(path.clone());
        true
    }

    fn make_bind_group(
        &self,
        params_buf: &wgpu::Buffer,
        in_pixels: &wgpu::Buffer,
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
                        resource: in_pixels.as_entire_binding(),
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

            let in_pixels = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("in-pixels"),
                size: pixel_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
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
                self.make_bind_group(&params_buf, &in_pixels, &out_pixels, &hist_buf);

            self.buffers = Some(GpuBuffers {
                width,
                height,
                in_pixels,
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
                self.make_bind_group(&b.params_buf, &b.in_pixels, &b.out_pixels, &b.hist_buf);
            self.buffers.as_mut().unwrap().bind_group = new_bg;
        }

        self.buffers.as_ref().unwrap()
    }

    fn read_buffer<T: Pod>(&self, staging: &wgpu::Buffer, dst: &mut [T]) -> Result<()> {
        let slice = staging.slice(..);
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready_cb = Arc::clone(&ready);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            if res.is_ok() {
                ready_cb.store(true, std::sync::atomic::Ordering::Release);
            }
        });
        self.ctx
            .device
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

    fn process_rgba16(
        &mut self,
        pixels: &mut [u16],
        width: u32,
        height: u32,
        config: &ProcessingConfig,
        active_lut: Option<(&PathBuf, &Lut3D)>,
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

        let mut params = ShaderParams {
            width,
            height,
            downsample_win: win,
            ds_width,
            ds_height,
            colour_norm_enabled: u32::from(config.colour_norm.enabled),
            gamma_enabled: u32::from(config.gamma.enabled),
            side_by_side: u32::from(config.output.side_by_side),
            gamma: config.gamma.gamma,
            blackpoint_lin: rec709_to_linear(config.colour_norm.blackpoint),
            lut_enabled,
            lut_size,
            mins_lin: [0.0; 4],
            gains_lin: [1.0; 4],
            lut_domain_min,
            lut_domain_max,
        };

        let lut_rebound = self.ensure_lut(active_lut);
        let _ = self.ensure_buffers(width, height, lut_rebound);
        let bufs = self.buffers.as_ref().unwrap();

        self.ctx
            .queue
            .write_buffer(&bufs.in_pixels, 0, bytemuck::cast_slice(pixels));

        if config.colour_norm.enabled {
            if let Some(fixed) = config.colour_norm.fixed {
                let (mins, maxs, gains) = compute_fixed_mins_and_gains(fixed, &config.colour_norm)?;
                params.mins_lin = [
                    rec709_to_linear(mins[0]),
                    rec709_to_linear(mins[1]),
                    rec709_to_linear(mins[2]),
                    0.0,
                ];
                params.gains_lin = [gains[0], gains[1], gains[2], 1.0];
                state.last_mins = mins;
                state.last_maxs = maxs;
                state.last_gains = gains;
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
                let (mins, maxs, gains) = compute_mins_and_gains(
                    &hist,
                    ds_width * ds_height,
                    &config.colour_norm,
                    state,
                )?;
                params.mins_lin = [
                    rec709_to_linear(mins[0]),
                    rec709_to_linear(mins[1]),
                    rec709_to_linear(mins[2]),
                    0.0,
                ];
                params.gains_lin = [gains[0], gains[1], gains[2], 1.0];
                state.last_mins = mins;
                state.last_maxs = maxs;
                state.last_gains = gains;
            }
        } else {
            state.last_mins = [0.0; 3];
            state.last_maxs = [1.0; 3];
            state.last_gains = [1.0; 3];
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
        encoder.copy_buffer_to_buffer(
            &bufs.out_pixels,
            0,
            &bufs.out_staging,
            0,
            (width as u64) * (height as u64) * 8,
        );
        self.ctx.queue.submit(Some(encoder.finish()));

        self.read_buffer(&bufs.out_staging, pixels)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_colour_norm_recovers_underwater_red_and_preserves_sbs() {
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
        cfg.output.side_by_side = true;
        cfg.colour_norm.downsample_win = 1;
        cfg.colour_norm.max_gain = 10.0;

        let mut pipeline = ColourPipeline::new(true).unwrap();
        pipeline.process_rgba16(&mut pixels, w, h, &cfg).unwrap();

        // Left half should be stretched: red gain is clamped at max_gain (10.0), boosting red.
        let left_bright_off = (7 * 4) as usize;
        assert!(pixels[left_bright_off] > original[left_bright_off] * 4);

        // Right half (x >= w / 2) should be untouched in side-by-side mode.
        let right_off = (8 * 4) as usize;
        assert_eq!(
            &pixels[right_off..right_off + 4],
            &original[right_off..right_off + 4]
        );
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
        cfg.lut.enabled = true;
        cfg.lut.path = Some(lut_path.clone());
        cfg.colour_norm.enabled = false;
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
        let (mins1, _, _) = compute_mins_and_gains(&hist1, 20, &cfg, &mut state).unwrap();

        let mut hist2 = [0u32; HIST_LEN];
        hist2[2000] = 20;
        hist2[HIST_BINS + 2000] = 20;
        hist2[2 * HIST_BINS + 2000] = 20;
        let (mins2, _, _) = compute_mins_and_gains(&hist2, 20, &cfg, &mut state).unwrap();

        assert!(mins2[0] > mins1[0]);
        assert!(mins2[0] < (2000.0 / 4095.0));
    }

    #[test]
    fn fixed_colour_norm_applies_exact_bounds_and_records_metrics() {
        let mut pixels = vec![16384u16, 16384, 16384, 65535]; // ~0.25 Rec.709 grey
        let mut cfg = ProcessingConfig::default();
        cfg.force_cpu = true;
        cfg.gamma.enabled = false;
        cfg.colour_norm.blackpoint = 0.0;
        cfg.colour_norm.whitepoint = 1.0;
        cfg.colour_norm.fixed = Some(FixedColourNorm {
            mins: [0.0, 0.0, 0.0],
            maxs: [0.5, 1.0, 0.8],
        });

        let mut pipeline = ColourPipeline::new(true).unwrap();
        pipeline.process_rgba16(&mut pixels, 1, 1, &cfg).unwrap();

        let expected_gains = [
            1.0 / rec709_to_linear(0.5),
            1.0 / rec709_to_linear(1.0),
            1.0 / rec709_to_linear(0.8),
        ];
        for c in 0..3 {
            assert!((pipeline.last_gains()[c] - expected_gains[c]).abs() < 1e-4);
        }
        assert_eq!(pipeline.last_mins(), [0.0, 0.0, 0.0]);
        assert_eq!(pipeline.last_maxs(), [0.5, 1.0, 0.8]);

        let in_lin = rec709_to_linear(16384.0 / 65535.0);
        for c in 0..3 {
            let expected_709 = linear_to_rec709((in_lin * expected_gains[c]).clamp(0.0, 1.0));
            let actual_709 = pixels[c] as f32 / 65535.0;
            assert!((actual_709 - expected_709).abs() < 1e-3);
        }
    }
}
