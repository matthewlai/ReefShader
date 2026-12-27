//! wgpu GPU compute backend for Ancuti et al. (2018) underwater enhancement.

use std::sync::{Arc, OnceLock};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};

use crate::config::{AncutiConfig, ColourNormConfig, FixedColourNorm, ProcessingConfig};
use crate::crop::CropRect;
use crate::error::{ReefShaderError, Result};
use crate::lut::Lut3D;
use crate::resize_gpu::GpuResizeEngine;

/// Temporal EMA state for video-stable Ancuti white balance.
#[derive(Debug, Clone, Default)]
pub struct AncutiTemporalState {
    prev_raw_means: Option<[f32; 3]>,
    prev_wb_gains: Option<[f32; 3]>,
}

impl AncutiTemporalState {
    pub fn reset(&mut self) {
        self.prev_raw_means = None;
        self.prev_wb_gains = None;
    }

    pub(crate) fn smooth_raw_means(
        &mut self,
        mut raw_means: [f32; 3],
        temporal_smoothing: f32,
    ) -> [f32; 3] {
        let alpha_ema = 1.0 - temporal_smoothing;
        if let Some(prev) = self.prev_raw_means {
            for c in 0..3 {
                raw_means[c] = raw_means[c] * alpha_ema + prev[c] * temporal_smoothing;
            }
        }
        self.prev_raw_means = Some(raw_means);
        raw_means
    }

    pub(crate) fn smooth_wb_gains(
        &mut self,
        comp_means: [f32; 3],
        max_gain: f32,
        temporal_smoothing: f32,
    ) -> [f32; 3] {
        let cm = [
            comp_means[0].max(1e-4),
            comp_means[1].max(1e-4),
            comp_means[2].max(1e-4),
        ];
        let avg_mean = (cm[0] + cm[1] + cm[2]) / 3.0;
        let mut wb_gains = [
            (avg_mean / cm[0]).clamp(0.5, max_gain),
            (avg_mean / cm[1]).clamp(0.5, max_gain),
            (avg_mean / cm[2]).clamp(0.5, max_gain),
        ];
        let alpha_ema = 1.0 - temporal_smoothing;
        if let Some(prev) = self.prev_wb_gains {
            for c in 0..3 {
                wb_gains[c] = wb_gains[c] * alpha_ema + prev[c] * temporal_smoothing;
            }
        }
        self.prev_wb_gains = Some(wb_gains);
        wb_gains
    }
}

fn validate_ancuti_config(cfg: &AncutiConfig, norm: &ColourNormConfig) -> Result<()> {
    if !cfg.compensation.is_finite() || !(0.0..=2.0).contains(&cfg.compensation) {
        return Err(ReefShaderError::Message(format!(
            "ancuti.compensation must be in [0.0, 2.0], got {}",
            cfg.compensation
        )));
    }
    if !cfg.gamma_contrast.is_finite() || !(0.5..=3.5).contains(&cfg.gamma_contrast) {
        return Err(ReefShaderError::Message(format!(
            "ancuti.gamma_contrast must be in [0.5, 3.5], got {}",
            cfg.gamma_contrast
        )));
    }
    if !cfg.sharpen_strength.is_finite() || !(0.0..=3.0).contains(&cfg.sharpen_strength) {
        return Err(ReefShaderError::Message(format!(
            "ancuti.sharpen_strength must be in [0.0, 3.0], got {}",
            cfg.sharpen_strength
        )));
    }
    if !(1..=8).contains(&cfg.pyramid_levels) {
        return Err(ReefShaderError::Message(format!(
            "ancuti.pyramid_levels must be in [1, 8], got {}",
            cfg.pyramid_levels
        )));
    }
    if !norm.temporal_smoothing.is_finite() || !(0.0..1.0).contains(&norm.temporal_smoothing) {
        return Err(ReefShaderError::Message(format!(
            "temporal_smoothing must be in [0.0, 1.0), got {}",
            norm.temporal_smoothing
        )));
    }
    if !norm.max_gain.is_finite() || norm.max_gain <= 0.0 {
        return Err(ReefShaderError::Message(format!(
            "max_gain must be positive and finite, got {}",
            norm.max_gain
        )));
    }
    Ok(())
}

fn compute_luma_stretch_from_hist(hist: &[u32; 1024], total: u32, max_gain: f32) -> (f32, f32) {
    let lo_target = ((total as f64) * 0.005).round() as u32;
    let hi_target = ((total as f64) * 0.995).round() as u32;
    let (mut l_min, mut l_max) = (0.0f32, 1.0f32);
    let mut cum = 0u32;
    let mut got_lo = false;
    for (bin, &c) in hist.iter().enumerate() {
        cum = cum.saturating_add(c);
        if !got_lo && cum >= lo_target {
            l_min = bin as f32 / 1023.0;
            got_lo = true;
        }
        if cum >= hi_target {
            l_max = bin as f32 / 1023.0;
            break;
        }
    }
    let stretch_gain = (1.0 / (l_max - l_min).max(1e-4)).clamp(1.0, max_gain);
    (l_min, stretch_gain)
}

fn max_pyramid_levels(w: usize, h: usize) -> usize {
    let mut min_dim = w.min(h);
    let mut levels = 1usize;
    while min_dim >= 8 && levels < 8 {
        min_dim = min_dim.div_ceil(2);
        levels += 1;
    }
    levels
}

const HIST_BINS: usize = 1024;
const MAX_PARAM_SLOTS: usize = 96;
const TS_SLOTS: u32 = 32;

fn profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("REEFSHADER_PROFILE")
            .map(|v| !v.is_empty() && v != "0")
            .unwrap_or(false)
    })
}

#[derive(Default)]
struct AncutiProfileAccum {
    frames: usize,
    wall_upload_ms: f64,
    wall_sync1_ms: f64,
    wall_sync2_ms: f64,
    wall_sync3_ms: f64,
    wall_stage345_encode_ms: f64,
    wall_stage345_submit_readback_ms: f64,
    wall_total_ms: f64,
    // GPU hardware timestamps (when TIMESTAMP_QUERY is available)
    gpu_pass1_unpack_lut_ms: f64,
    gpu_pass2_compensate_ms: f64,
    gpu_pass3_wb_hist_ms: f64,
    gpu_stage3_ms: f64,
    gpu_stage4_w1_ms: f64,
    gpu_stage4_w2_ms: f64,
    gpu_stage4_norm_ms: f64,
    gpu_stage5_ds_ms: f64,
    gpu_stage5_base_ms: f64,
    gpu_stage5_rec_ms: f64,
    gpu_resize_ms: f64,
}

impl Drop for AncutiProfileAccum {
    fn drop(&mut self) {
        if self.frames == 0 || !profile_enabled() {
            return;
        }
        let n = self.frames as f64;
        eprintln!(
            "\n=== Ancuti GPU Profile (avg over {} frames) ===",
            self.frames
        );
        eprintln!("  Wall-clock breakdown:");
        eprintln!("    Upload src_pixels:       {:6.2} ms", self.wall_upload_ms / n);
        eprintln!("    Sync 1 (unpack+LUT):     {:6.2} ms", self.wall_sync1_ms / n);
        eprintln!("    Sync 2 (compensate):     {:6.2} ms", self.wall_sync2_ms / n);
        eprintln!("    Sync 3 (WB + hist):      {:6.2} ms", self.wall_sync3_ms / n);
        eprintln!("    Stage 3-5 CPU encode:    {:6.2} ms", self.wall_stage345_encode_ms / n);
        eprintln!("    Stage 3-5 GPU+readback:  {:6.2} ms", self.wall_stage345_submit_readback_ms / n);
        eprintln!("    TOTAL Ancuti+resize:     {:6.2} ms", self.wall_total_ms / n);
        let gpu_sum = (self.gpu_pass1_unpack_lut_ms
            + self.gpu_pass2_compensate_ms
            + self.gpu_pass3_wb_hist_ms
            + self.gpu_stage3_ms
            + self.gpu_stage4_w1_ms
            + self.gpu_stage4_w2_ms
            + self.gpu_stage4_norm_ms
            + self.gpu_stage5_ds_ms
            + self.gpu_stage5_base_ms
            + self.gpu_stage5_rec_ms
            + self.gpu_resize_ms)
            / n;
        if gpu_sum > 0.0 {
            eprintln!("  GPU hardware timestamps:");
            eprintln!("    Pass 1 (unpack + LUT):   {:6.2} ms", self.gpu_pass1_unpack_lut_ms / n);
            eprintln!("    Pass 2 (compensate):     {:6.2} ms", self.gpu_pass2_compensate_ms / n);
            eprintln!("    Pass 3 (WB + hist):      {:6.2} ms", self.gpu_pass3_wb_hist_ms / n);
            eprintln!("    Stage 3 (stretch+blur+USM): {:5.2} ms", self.gpu_stage3_ms / n);
            eprintln!("    Stage 4a (weight map 1): {:6.2} ms", self.gpu_stage4_w1_ms / n);
            eprintln!("    Stage 4b (weight map 2): {:6.2} ms", self.gpu_stage4_w2_ms / n);
            eprintln!("    Stage 4c (normalize):    {:6.2} ms", self.gpu_stage4_norm_ms / n);
            eprintln!("    Stage 5a (downsample):   {:6.2} ms", self.gpu_stage5_ds_ms / n);
            eprintln!("    Stage 5b (base blend):   {:6.2} ms", self.gpu_stage5_base_ms / n);
            eprintln!("    Stage 5c (reconstruct):  {:6.2} ms", self.gpu_stage5_rec_ms / n);
            if self.gpu_resize_ms > 0.0 {
                eprintln!("    GPU Catmull-Rom resize:  {:6.2} ms", self.gpu_resize_ms / n);
            }
            eprintln!("    TOTAL GPU compute:       {:6.2} ms", gpu_sum);
        }
        eprintln!("===============================================\n");
    }
}

struct TimestampProfiler {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AncutiParams {
    wb_gains: [f32; 4],
    lut_domain_min: [f32; 4],
    lut_domain_max: [f32; 4],
    width: u32,
    height: u32,
    dst_w: u32,
    dst_h: u32,
    lut_enabled: u32,
    lut_size: u32,
    gamma_enabled: u32,
    gamma: f32,
    gamma_contrast: f32,
    sharpen_strength: f32,
    l_min: f32,
    stretch_gain: f32,
    dr: f32,
    db: f32,
    num_partials: u32,
}

struct PyramidLevelBuffers {
    w: u32,
    h: u32,
    g1: wgpu::Buffer,
    g2: wgpu::Buffer,
    gw1: wgpu::Buffer,
}

struct AncutiGpuBuffers {
    width: u32,
    height: u32,
    levels: usize,
    rgb_buf: wgpu::Buffer,
    input1_buf: wgpu::Buffer,
    input2_buf: wgpu::Buffer,
    tmp_rgb_a: wgpu::Buffer,
    tmp_rgb_b: wgpu::Buffer,
    w_buf_a: wgpu::Buffer,
    w_buf_b: wgpu::Buffer,
    w_tmp: wgpu::Buffer,
    partials_buf: wgpu::Buffer,
    num_partials: u32,
    sub_levels: Vec<PyramidLevelBuffers>,
    acc_a: wgpu::Buffer,
    acc_b: wgpu::Buffer,
}

pub(crate) struct GpuAncutiEngine {
    params_stride: u32,
    params_buf: wgpu::Buffer,
    params_bg: wgpu::BindGroup,
    stats_buf: wgpu::Buffer,
    stats_staging: wgpu::Buffer,
    hist_buf: wgpu::Buffer,
    hist_staging: wgpu::Buffer,
    max_sal_buf: wgpu::Buffer,

    // Compute pipelines (using auto-derived or explicit layouts per entry point).
    unpack_lut_and_sum: wgpu::ComputePipeline,
    reduce_partials: wgpu::ComputePipeline,
    compensate_and_sum: wgpu::ComputePipeline,
    wb_and_hist: wgpu::ComputePipeline,
    stretch_and_input1: wgpu::ComputePipeline,
    blur9_rgb_h: wgpu::ComputePipeline,
    blur9_v_and_unsharp: wgpu::ComputePipeline,
    lab_and_sum: wgpu::ComputePipeline,
    saliency_and_max: wgpu::ComputePipeline,
    combine_weight: wgpu::ComputePipeline,
    combine_weight_and_normalize: wgpu::ComputePipeline,
    downsample_rgb_h: wgpu::ComputePipeline,
    downsample_rgb_v: wgpu::ComputePipeline,
    downsample_scalar_h: wgpu::ComputePipeline,
    downsample_scalar_v: wgpu::ComputePipeline,
    pyramid_base_blend: wgpu::ComputePipeline,
    pyramid_single_pack: wgpu::ComputePipeline,
    pyramid_reconstruct: wgpu::ComputePipeline,
    pyramid_reconstruct_and_pack: wgpu::ComputePipeline,

    buffers: Option<AncutiGpuBuffers>,
    ts_prof: Option<TimestampProfiler>,
    prof: AncutiProfileAccum,
}

fn uint_tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    params_bgl: &wgpu::BindGroupLayout,
    group1_entries: &[wgpu::BindGroupLayoutEntry],
    entry_point: &str,
) -> wgpu::ComputePipeline {
    let g1_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(entry_point),
        entries: group1_entries,
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry_point),
        bind_group_layouts: &[Some(params_bgl), Some(&g1_bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn make_bg(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buf.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(1),
        entries: &entries,
    })
}

fn create_storage_buf(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub(crate) enum PixelIo<'a> {
    InPlace(&'a mut [u16]),
    Separate(&'a [u16], &'a mut [u16]),
    /// Input pixels are already resident in `in_pixels` on the GPU; skip CPU upload and read back into `dst`.
    GpuInput(&'a mut [u16]),
}

impl<'a> PixelIo<'a> {
    pub(crate) fn src(&self) -> Option<&[u16]> {
        match self {
            Self::InPlace(buf) => Some(buf),
            Self::Separate(src, _) => Some(src),
            Self::GpuInput(_) => None,
        }
    }

    pub(crate) fn dst_mut(&mut self) -> &mut [u16] {
        match self {
            Self::InPlace(buf) => buf,
            Self::Separate(_, dst) => dst,
            Self::GpuInput(dst) => dst,
        }
    }
}

impl GpuAncutiEngine {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reefshader-ancuti"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ancuti.wgsl").into()),
        });

        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        // WGSL rounds uniform struct size up to a multiple of its 16-byte alignment (vec4).
        let binding_size = (std::mem::size_of::<AncutiParams>() as u32).next_multiple_of(16);
        let params_stride = binding_size.div_ceil(align) * align;

        let params_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ancuti-params-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(binding_size as u64),
                },
                count: None,
            }],
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ancuti-params-ring"),
            size: (params_stride as u64) * (MAX_PARAM_SLOTS as u64),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ancuti-params-bg"),
            layout: &params_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &params_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(binding_size as u64),
                }),
            }],
        });

        let stats_buf = create_storage_buf(device, "ancuti-stats", 16);
        let stats_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ancuti-stats-staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hist_bytes = (HIST_BINS * std::mem::size_of::<u32>()) as u64;
        let hist_buf = create_storage_buf(device, "ancuti-hist", hist_bytes);
        let hist_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ancuti-hist-staging"),
            size: hist_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let max_sal_buf = create_storage_buf(device, "ancuti-max-sal", 4);

        let unpack_lut_and_sum = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                uint_tex_entry(0),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
            "unpack_lut_and_sum",
        );
        let reduce_partials = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "reduce_partials",
        );
        let compensate_and_sum = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, false), storage_entry(1, false)],
            "compensate_and_sum",
        );
        let wb_and_hist = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, false), storage_entry(1, false)],
            "wb_and_hist",
        );
        let stretch_and_input1 = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, false), storage_entry(1, false)],
            "stretch_and_input1",
        );
        let blur9_rgb_h = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "blur9_rgb_h",
        );
        let blur9_v_and_unsharp = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
            "blur9_v_and_unsharp",
        );
        let lab_and_sum = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, false),
                storage_entry(2, false),
            ],
            "lab_and_sum",
        );
        let saliency_and_max = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
            "saliency_and_max",
        );
        let combine_weight = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
            "combine_weight",
        );
        let combine_weight_and_normalize = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
            "combine_weight_and_normalize",
        );
        let downsample_rgb_h = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "downsample_rgb_h",
        );
        let downsample_rgb_v = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "downsample_rgb_v",
        );
        let downsample_scalar_h = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "downsample_scalar_h",
        );
        let downsample_scalar_v = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "downsample_scalar_v",
        );
        let pyramid_base_blend = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
            "pyramid_base_blend",
        );
        let pyramid_single_pack = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
            "pyramid_single_pack",
        );
        let pyramid_reconstruct = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
            "pyramid_reconstruct",
        );
        let pyramid_reconstruct_and_pack = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
            "pyramid_reconstruct_and_pack",
        );

        let ts_prof = if profile_enabled() && device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("ancuti-ts-queries"),
                ty: wgpu::QueryType::Timestamp,
                count: TS_SLOTS,
            });
            let bytes = u64::from(TS_SLOTS) * 8;
            let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ancuti-ts-resolve"),
                size: bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ancuti-ts-staging"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Some(TimestampProfiler {
                query_set,
                resolve_buf,
                staging_buf,
            })
        } else {
            None
        };

        Self {
            params_stride,
            params_buf,
            params_bg,
            stats_buf,
            stats_staging,
            hist_buf,
            hist_staging,
            max_sal_buf,
            unpack_lut_and_sum,
            reduce_partials,
            compensate_and_sum,
            wb_and_hist,
            stretch_and_input1,
            blur9_rgb_h,
            blur9_v_and_unsharp,
            lab_and_sum,
            saliency_and_max,
            combine_weight,
            combine_weight_and_normalize,
            downsample_rgb_h,
            downsample_rgb_v,
            downsample_scalar_h,
            downsample_scalar_v,
            pyramid_base_blend,
            pyramid_single_pack,
            pyramid_reconstruct,
            pyramid_reconstruct_and_pack,
            buffers: None,
            ts_prof,
            prof: AncutiProfileAccum::default(),
        }
    }

    fn ensure_buffers(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        levels: usize,
    ) -> &AncutiGpuBuffers {
        let needs_alloc = match &self.buffers {
            Some(b) => b.width != width || b.height != height || b.levels < levels,
            None => true,
        };

        if needs_alloc {
            let rgb_bytes = (width as u64) * (height as u64) * 8;
            let w_bytes = (width as u64) * (height as u64) * 4;
            let w_tmp_bytes = (width.div_ceil(2) as u64) * (height as u64) * 4;
            let num_partials = width.div_ceil(16) * height.div_ceil(16);
            let partials_bytes = (num_partials as u64) * 16;

            let mut sub_levels = Vec::with_capacity(levels.saturating_sub(1));
            let mut cw = width;
            let mut ch = height;
            for l in 1..levels {
                cw = cw.div_ceil(2);
                ch = ch.div_ceil(2);
                let l_rgb = (cw as u64) * (ch as u64) * 8;
                let l_w = (cw as u64) * (ch as u64) * 4;
                sub_levels.push(PyramidLevelBuffers {
                    w: cw,
                    h: ch,
                    g1: create_storage_buf(device, &format!("ancuti-g1-{l}"), l_rgb),
                    g2: create_storage_buf(device, &format!("ancuti-g2-{l}"), l_rgb),
                    gw1: create_storage_buf(device, &format!("ancuti-gw1-{l}"), l_w),
                });
            }

            let acc_bytes = if let Some(l1) = sub_levels.first() {
                (l1.w as u64) * (l1.h as u64) * 8
            } else {
                16
            };

            self.buffers = Some(AncutiGpuBuffers {
                width,
                height,
                levels,
                rgb_buf: create_storage_buf(device, "ancuti-rgb", rgb_bytes),
                input1_buf: create_storage_buf(device, "ancuti-in1", rgb_bytes),
                input2_buf: create_storage_buf(device, "ancuti-in2", rgb_bytes),
                tmp_rgb_a: create_storage_buf(device, "ancuti-tmp-a", rgb_bytes),
                tmp_rgb_b: create_storage_buf(device, "ancuti-tmp-b", rgb_bytes),
                w_buf_a: create_storage_buf(device, "ancuti-w-a", w_bytes),
                w_buf_b: create_storage_buf(device, "ancuti-w-b", w_bytes),
                w_tmp: create_storage_buf(device, "ancuti-w-tmp", w_tmp_bytes),
                partials_buf: create_storage_buf(device, "ancuti-partials", partials_bytes),
                num_partials,
                sub_levels,
                acc_a: create_storage_buf(device, "ancuti-acc-a", acc_bytes),
                acc_b: create_storage_buf(device, "ancuti-acc-b", acc_bytes),
            });
        }

        self.buffers.as_ref().unwrap()
    }

    fn read_buffer<T: Pod>(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_rgba16(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        in_tex: &wgpu::Texture,
        in_tex_view: &wgpu::TextureView,
        out_pixels: &wgpu::Buffer,
        out_staging: &wgpu::Buffer,
        lut_buf: &wgpu::Buffer,
        mut io: PixelIo<'_>,
        width: u32,
        height: u32,
        resize: Option<(&mut GpuResizeEngine, CropRect, u32, u32)>,
        config: &ProcessingConfig,
        lut: Option<&Lut3D>,
        temporal: &mut AncutiTemporalState,
    ) -> Result<([f32; 3], FixedColourNorm)> {
        let cfg = &config.colour_norm.ancuti;
        validate_ancuti_config(cfg, &config.colour_norm)?;

        let max_levels = max_pyramid_levels(width as usize, height as usize);
        let levels = (cfg.pyramid_levels as usize).clamp(1, max_levels);

        let _ = self.ensure_buffers(device, width, height, levels);
        let bufs = self.buffers.as_ref().unwrap();

        let (lut_enabled, lut_size, lut_domain_min, lut_domain_max) = match lut {
            Some(l) => (
                1u32,
                l.size,
                [l.domain_min[0], l.domain_min[1], l.domain_min[2], 0.0],
                [l.domain_max[0], l.domain_max[1], l.domain_max[2], 0.0],
            ),
            None => (0u32, 2u32, [0.0; 4], [1.0, 1.0, 1.0, 0.0]),
        };

        let apply_gamma = config.gamma.enabled && (config.gamma.gamma - 1.0).abs() >= 1e-6;
        let mut base_params = AncutiParams {
            wb_gains: [1.0; 4],
            lut_domain_min,
            lut_domain_max,
            width,
            height,
            dst_w: width,
            dst_h: height,
            lut_enabled,
            lut_size,
            gamma_enabled: u32::from(apply_gamma),
            gamma: config.gamma.gamma,
            gamma_contrast: cfg.gamma_contrast,
            sharpen_strength: cfg.sharpen_strength,
            l_min: 0.0,
            stretch_gain: 1.0,
            dr: 0.0,
            db: 0.0,
            num_partials: bufs.num_partials,
        };

        let wg_x = width.div_ceil(16);
        let wg_y = height.div_ceil(16);

        let do_prof = profile_enabled();
        let t_total = Instant::now();
        let ts_writes = |begin: u32, end: u32| -> Option<wgpu::ComputePassTimestampWrites<'_>> {
            self.ts_prof.as_ref().map(|tp| wgpu::ComputePassTimestampWrites {
                query_set: &tp.query_set,
                beginning_of_pass_write_index: Some(begin),
                end_of_pass_write_index: Some(end),
            })
        };

        // Upload RGBA16 input pixels (unless already resident on GPU, e.g. from Gyroflow/YUV WgpuTexture).
        let t0 = Instant::now();
        if let Some(src) = io.src() {
            queue.write_texture(
                in_tex.as_image_copy(),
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
        let dt_upload = t0.elapsed().as_secs_f64() * 1000.0;

        // --------------------------------------------------------------------
        // Sync 1: Unpack + LUT + raw_means reduction
        // --------------------------------------------------------------------
        let t0 = Instant::now();
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&base_params));
        let bg_unpack = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ancuti-unpack-bg"),
            layout: &self.unpack_lut_and_sum.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(in_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bufs.rgb_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bufs.partials_buf.as_entire_binding(),
                },
            ],
        });
        let bg_reduce = make_bg(
            device,
            &self.reduce_partials,
            &[&bufs.partials_buf, &self.stats_buf],
        );
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ancuti-pass1"),
            });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ancuti-unpack-sum"),
                    timestamp_writes: ts_writes(0, 1),
                });
                cp.set_pipeline(&self.unpack_lut_and_sum);
                cp.set_bind_group(0, &self.params_bg, &[0]);
                cp.set_bind_group(1, &bg_unpack, &[]);
                cp.dispatch_workgroups(wg_x, wg_y, 1);

                cp.set_pipeline(&self.reduce_partials);
                cp.set_bind_group(0, &self.params_bg, &[0]);
                cp.set_bind_group(1, &bg_reduce, &[]);
                cp.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.stats_buf, 0, &self.stats_staging, 0, 16);
            queue.submit(Some(enc.finish()));
        }
        let mut raw_stats = [0.0f32; 4];
        Self::read_buffer(device, &self.stats_staging, &mut raw_stats)?;
        let dt_sync1 = t0.elapsed().as_secs_f64() * 1000.0;
        let raw_means = temporal.smooth_raw_means(
            [raw_stats[0], raw_stats[1], raw_stats[2]],
            config.colour_norm.temporal_smoothing,
        );
        base_params.dr = (raw_means[1] - raw_means[0]).max(0.0) * cfg.compensation;
        base_params.db = (raw_means[1] - raw_means[2]).max(0.0) * cfg.compensation;

        // --------------------------------------------------------------------
        // Sync 2: Channel compensation + comp_means reduction
        // --------------------------------------------------------------------
        let t0 = Instant::now();
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&base_params));
        let bg_comp = make_bg(
            device,
            &self.compensate_and_sum,
            &[&bufs.rgb_buf, &bufs.partials_buf],
        );
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ancuti-pass2"),
            });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ancuti-comp-sum"),
                    timestamp_writes: ts_writes(2, 3),
                });
                cp.set_pipeline(&self.compensate_and_sum);
                cp.set_bind_group(0, &self.params_bg, &[0]);
                cp.set_bind_group(1, &bg_comp, &[]);
                cp.dispatch_workgroups(wg_x, wg_y, 1);

                cp.set_pipeline(&self.reduce_partials);
                cp.set_bind_group(0, &self.params_bg, &[0]);
                cp.set_bind_group(1, &bg_reduce, &[]);
                cp.dispatch_workgroups(1, 1, 1);
            }
            enc.copy_buffer_to_buffer(&self.stats_buf, 0, &self.stats_staging, 0, 16);
            queue.submit(Some(enc.finish()));
        }
        let mut comp_stats = [0.0f32; 4];
        Self::read_buffer(device, &self.stats_staging, &mut comp_stats)?;
        let dt_sync2 = t0.elapsed().as_secs_f64() * 1000.0;
        let wb_gains = temporal.smooth_wb_gains(
            [comp_stats[0], comp_stats[1], comp_stats[2]],
            config.colour_norm.max_gain,
            config.colour_norm.temporal_smoothing,
        );
        base_params.wb_gains = [wb_gains[0], wb_gains[1], wb_gains[2], 1.0];

        // --------------------------------------------------------------------
        // Sync 3: Gray-World WB + 1024-bin luminance histogram
        // --------------------------------------------------------------------
        let t0 = Instant::now();
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&base_params));
        let bg_wb = make_bg(
            device,
            &self.wb_and_hist,
            &[&bufs.rgb_buf, &self.hist_buf],
        );
        {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ancuti-pass3"),
            });
            enc.clear_buffer(&self.hist_buf, 0, None);
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ancuti-wb-hist"),
                    timestamp_writes: ts_writes(4, 5),
                });
                cp.set_pipeline(&self.wb_and_hist);
                cp.set_bind_group(0, &self.params_bg, &[0]);
                cp.set_bind_group(1, &bg_wb, &[]);
                cp.dispatch_workgroups(wg_x, wg_y, 1);
            }
            enc.copy_buffer_to_buffer(
                &self.hist_buf,
                0,
                &self.hist_staging,
                0,
                (HIST_BINS * std::mem::size_of::<u32>()) as u64,
            );
            queue.submit(Some(enc.finish()));
        }
        let mut hist = [0u32; HIST_BINS];
        Self::read_buffer(device, &self.hist_staging, &mut hist)?;
        let (l_min, stretch_gain) =
            compute_luma_stretch_from_hist(&hist, width * height, config.colour_norm.max_gain);
        let dt_sync3 = t0.elapsed().as_secs_f64() * 1000.0;
        base_params.l_min = l_min;
        base_params.stretch_gain = stretch_gain;

        // --------------------------------------------------------------------
        // Single CommandEncoder for Stages 3, 4, 5 + Output Pack (zero CPU syncs!)
        // --------------------------------------------------------------------
        let t_encode345 = Instant::now();
        let stride = self.params_stride as usize;
        let mut param_bytes = vec![0u8; MAX_PARAM_SLOTS * stride];
        let mut next_slot = 0usize;
        let mut push_params = |p: &AncutiParams| -> Result<u32> {
            if next_slot >= MAX_PARAM_SLOTS {
                return Err(ReefShaderError::Message(
                    "Exceeded Ancuti GPU uniform parameter slots".to_string(),
                ));
            }
            let off = next_slot * stride;
            let raw = bytemuck::bytes_of(p);
            param_bytes[off..off + raw.len()].copy_from_slice(raw);
            next_slot += 1;
            Ok(off as u32)
        };

        let full_off = push_params(&base_params)?;

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ancuti-main"),
        });

        // Stage 3a: Stretch + Input 1 (gamma)
        let bg_stretch = make_bg(
            device,
            &self.stretch_and_input1,
            &[&bufs.rgb_buf, &bufs.input1_buf],
        );
        // Stage 3b: Single 9-tap separable Gaussian blur (exact equivalent of 2x 5-tap) fused into unsharp_mask -> input2
        let bg_blur9_h = make_bg(device, &self.blur9_rgb_h, &[&bufs.rgb_buf, &bufs.tmp_rgb_a]);
        let bg_usm = make_bg(
            device,
            &self.blur9_v_and_unsharp,
            &[&bufs.rgb_buf, &bufs.tmp_rgb_a, &bufs.input2_buf],
        );

        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ancuti-stage3"),
                timestamp_writes: ts_writes(6, 7),
            });
            cp.set_pipeline(&self.stretch_and_input1);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_stretch, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.blur9_rgb_h);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_blur9_h, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.blur9_v_and_unsharp);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_usm, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Stage 4: Half-resolution saliency (reusing pyramid level-1 blurred g1/g2 when levels >= 2)
        // + full-resolution Laplacian/saturation weight maps (Input 1 -> w_buf_a, Input 2 -> normalized w_buf_a).
        let sw = width.div_ceil(2).max(1);
        let sh = height.div_ceil(2).max(1);
        let sw_wg_x = sw.div_ceil(16);
        let sw_wg_y = sh.div_ceil(16);

        let mut ds0_p = base_params;
        ds0_p.width = width;
        ds0_p.height = height;
        ds0_p.dst_w = sw;
        ds0_p.dst_h = sh;
        let ds0_off = push_params(&ds0_p)?;

        let mut sal_p = base_params;
        sal_p.width = sw;
        sal_p.height = sh;
        sal_p.num_partials = sw_wg_x * sw_wg_y;
        let sal_off = push_params(&sal_p)?;

        let mut cw_p = base_params;
        cw_p.width = width;
        cw_p.height = height;
        cw_p.dst_w = sw;
        cw_p.dst_h = sh;
        let cw_off = push_params(&cw_p)?;

        let bg_sal = make_bg(
            device,
            &self.saliency_and_max,
            &[
                &bufs.tmp_rgb_a,
                &self.stats_buf,
                &bufs.w_buf_b,
                &self.max_sal_buf,
            ],
        );

        for (w_idx, input_buf) in [&bufs.input1_buf, &bufs.input2_buf].into_iter().enumerate() {
            // Downsample 2x with 5-tap Gaussian blur into pyramid level-1 g1/g2 (or tmp_rgb_b if levels == 1).
            let half_buf = if levels >= 2 {
                if w_idx == 0 {
                    &bufs.sub_levels[0].g1
                } else {
                    &bufs.sub_levels[0].g2
                }
            } else {
                &bufs.tmp_rgb_b
            };
            let bg_ds_h = make_bg(device, &self.downsample_rgb_h, &[input_buf, &bufs.tmp_rgb_a]);
            let bg_ds_v = make_bg(device, &self.downsample_rgb_v, &[&bufs.tmp_rgb_a, half_buf]);
            let bg_lab = make_bg(
                device,
                &self.lab_and_sum,
                &[half_buf, &bufs.tmp_rgb_a, &bufs.partials_buf],
            );
            let cw_pipeline = if w_idx == 0 {
                &self.combine_weight
            } else {
                &self.combine_weight_and_normalize
            };
            let bg_cw = make_bg(
                device,
                cw_pipeline,
                &[input_buf, &bufs.w_buf_b, &self.max_sal_buf, &bufs.w_buf_a],
            );

            enc.clear_buffer(&self.max_sal_buf, 0, None);
            let ts_b = 8 + (w_idx as u32) * 2;
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ancuti-stage4-weight"),
                timestamp_writes: ts_writes(ts_b, ts_b + 1),
            });
            cp.set_pipeline(&self.downsample_rgb_h);
            cp.set_bind_group(0, &self.params_bg, &[ds0_off]);
            cp.set_bind_group(1, &bg_ds_h, &[]);
            cp.dispatch_workgroups(sw_wg_x, wg_y, 1);

            cp.set_pipeline(&self.downsample_rgb_v);
            cp.set_bind_group(0, &self.params_bg, &[ds0_off]);
            cp.set_bind_group(1, &bg_ds_v, &[]);
            cp.dispatch_workgroups(sw_wg_x, sw_wg_y, 1);

            cp.set_pipeline(&self.lab_and_sum);
            cp.set_bind_group(0, &self.params_bg, &[sal_off]);
            cp.set_bind_group(1, &bg_lab, &[]);
            cp.dispatch_workgroups(sw_wg_x, sw_wg_y, 1);

            cp.set_pipeline(&self.reduce_partials);
            cp.set_bind_group(0, &self.params_bg, &[sal_off]);
            cp.set_bind_group(1, &bg_reduce, &[]);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(&self.saliency_and_max);
            cp.set_bind_group(0, &self.params_bg, &[sal_off]);
            cp.set_bind_group(1, &bg_sal, &[]);
            cp.dispatch_workgroups(sw_wg_x, sw_wg_y, 1);

            cp.set_pipeline(cw_pipeline);
            cp.set_bind_group(0, &self.params_bg, &[cw_off]);
            cp.set_bind_group(1, &bg_cw, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Stage 5: Pyramid Downsample + Reconstruction + Final Pack
        if levels == 1 {
            let bg_s1 = make_bg(
                device,
                &self.pyramid_single_pack,
                &[
                    &bufs.input1_buf,
                    &bufs.input2_buf,
                    &bufs.w_buf_a,
                    out_pixels,
                ],
            );
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ancuti-single-pack"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.pyramid_single_pack);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_s1, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);
        } else {
            let sub_count = levels - 1;

            // 5a. Build Gaussian pyramids for levels 1..levels.
            for idx in 0..sub_count {
                let (src_w, src_h, src_g1, src_g2, src_gw1) = if idx == 0 {
                    (
                        width,
                        height,
                        &bufs.input1_buf,
                        &bufs.input2_buf,
                        &bufs.w_buf_a,
                    )
                } else {
                    let prev = &bufs.sub_levels[idx - 1];
                    (prev.w, prev.h, &prev.g1, &prev.g2, &prev.gw1)
                };
                let dst = &bufs.sub_levels[idx];
                let mut ds_p = base_params;
                ds_p.width = src_w;
                ds_p.height = src_h;
                ds_p.dst_w = dst.w;
                ds_p.dst_h = dst.h;
                let ds_off = push_params(&ds_p)?;

                let bg_g1_h = make_bg(device, &self.downsample_rgb_h, &[src_g1, &bufs.tmp_rgb_a]);
                let bg_g1_v = make_bg(device, &self.downsample_rgb_v, &[&bufs.tmp_rgb_a, &dst.g1]);
                let bg_g2_h = make_bg(device, &self.downsample_rgb_h, &[src_g2, &bufs.tmp_rgb_a]);
                let bg_g2_v = make_bg(device, &self.downsample_rgb_v, &[&bufs.tmp_rgb_a, &dst.g2]);
                let bg_w_h =
                    make_bg(device, &self.downsample_scalar_h, &[src_gw1, &bufs.w_tmp]);
                let bg_w_v =
                    make_bg(device, &self.downsample_scalar_v, &[&bufs.w_tmp, &dst.gw1]);

                let ds_ts = if idx == 0 {
                    ts_writes(14, 15)
                } else {
                    None
                };
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ancuti-downsample"),
                    timestamp_writes: ds_ts,
                });
                let h_wg_x = dst.w.div_ceil(16);
                let h_wg_y = src_h.div_ceil(16);
                let v_wg_y = dst.h.div_ceil(16);

                if idx > 0 {
                    // Level 1 (idx == 0) g1/g2 were already downsampled in Stage 4!
                    cp.set_pipeline(&self.downsample_rgb_h);
                    cp.set_bind_group(0, &self.params_bg, &[ds_off]);
                    cp.set_bind_group(1, &bg_g1_h, &[]);
                    cp.dispatch_workgroups(h_wg_x, h_wg_y, 1);

                    cp.set_pipeline(&self.downsample_rgb_v);
                    cp.set_bind_group(0, &self.params_bg, &[ds_off]);
                    cp.set_bind_group(1, &bg_g1_v, &[]);
                    cp.dispatch_workgroups(h_wg_x, v_wg_y, 1);

                    cp.set_pipeline(&self.downsample_rgb_h);
                    cp.set_bind_group(0, &self.params_bg, &[ds_off]);
                    cp.set_bind_group(1, &bg_g2_h, &[]);
                    cp.dispatch_workgroups(h_wg_x, h_wg_y, 1);

                    cp.set_pipeline(&self.downsample_rgb_v);
                    cp.set_bind_group(0, &self.params_bg, &[ds_off]);
                    cp.set_bind_group(1, &bg_g2_v, &[]);
                    cp.dispatch_workgroups(h_wg_x, v_wg_y, 1);
                }

                cp.set_pipeline(&self.downsample_scalar_h);
                cp.set_bind_group(0, &self.params_bg, &[ds_off]);
                cp.set_bind_group(1, &bg_w_h, &[]);
                cp.dispatch_workgroups(h_wg_x, h_wg_y, 1);

                cp.set_pipeline(&self.downsample_scalar_v);
                cp.set_bind_group(0, &self.params_bg, &[ds_off]);
                cp.set_bind_group(1, &bg_w_v, &[]);
                cp.dispatch_workgroups(h_wg_x, v_wg_y, 1);
            }

            // 5b. Coarsest base level blend -> acc_a.
            let last_sub = &bufs.sub_levels[sub_count - 1];
            let mut base_p = base_params;
            base_p.width = last_sub.w;
            base_p.height = last_sub.h;
            let base_off = push_params(&base_p)?;
            let bg_base = make_bg(
                device,
                &self.pyramid_base_blend,
                &[&last_sub.g1, &last_sub.g2, &last_sub.gw1, &bufs.acc_a],
            );
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ancuti-base-blend"),
                    timestamp_writes: ts_writes(16, 17),
                });
                cp.set_pipeline(&self.pyramid_base_blend);
                cp.set_bind_group(0, &self.params_bg, &[base_off]);
                cp.set_bind_group(1, &bg_base, &[]);
                cp.dispatch_workgroups(last_sub.w.div_ceil(16), last_sub.h.div_ceil(16), 1);
            }

            // 5c. Reconstruct from coarsest to finest.
            let mut cur_acc_in_a = true;
            for l in (0..sub_count).rev() {
                let (cw, ch, cur1, cur2, cur_w1) = if l == 0 {
                    (
                        width,
                        height,
                        &bufs.input1_buf,
                        &bufs.input2_buf,
                        &bufs.w_buf_a,
                    )
                } else {
                    let s = &bufs.sub_levels[l - 1];
                    (s.w, s.h, &s.g1, &s.g2, &s.gw1)
                };
                let next = &bufs.sub_levels[l];
                let mut rec_p = base_params;
                rec_p.width = cw;
                rec_p.height = ch;
                rec_p.dst_w = next.w;
                rec_p.dst_h = next.h;
                let rec_off = push_params(&rec_p)?;

                let (src_acc, dst_acc) = if cur_acc_in_a {
                    (&bufs.acc_a, &bufs.acc_b)
                } else {
                    (&bufs.acc_b, &bufs.acc_a)
                };

                if l == 0 {
                    let bg_pack = make_bg(
                        device,
                        &self.pyramid_reconstruct_and_pack,
                        &[
                            cur1,
                            cur2,
                            cur_w1,
                            &next.g1,
                            &next.g2,
                            src_acc,
                            out_pixels,
                        ],
                    );
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ancuti-reconstruct-pack"),
                        timestamp_writes: ts_writes(18, 19),
                    });
                    cp.set_pipeline(&self.pyramid_reconstruct_and_pack);
                    cp.set_bind_group(0, &self.params_bg, &[rec_off]);
                    cp.set_bind_group(1, &bg_pack, &[]);
                    cp.dispatch_workgroups(wg_x, wg_y, 1);
                } else {
                    let bg_rec = make_bg(
                        device,
                        &self.pyramid_reconstruct,
                        &[cur1, cur2, cur_w1, &next.g1, &next.g2, src_acc, dst_acc],
                    );
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ancuti-reconstruct"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&self.pyramid_reconstruct);
                    cp.set_bind_group(0, &self.params_bg, &[rec_off]);
                    cp.set_bind_group(1, &bg_rec, &[]);
                    cp.dispatch_workgroups(cw.div_ceil(16), ch.div_ceil(16), 1);
                    cur_acc_in_a = !cur_acc_in_a;
                }
            }
        }

        // Write all parameter slots in one upload, optionally fuse GPU crop+resize, then submit.
        let dt_encode345 = t_encode345.elapsed().as_secs_f64() * 1000.0;
        let t_submit = Instant::now();
        queue.write_buffer(&self.params_buf, 0, &param_bytes[..next_slot * stride]);
        let had_resize = resize.is_some();
        let staging_to_read = if let Some((resizer, crop, dst_w, dst_h)) = resize {
            resizer.encode_crop_and_resize(
                device, queue, &mut enc, out_pixels, width, height, crop, dst_w, dst_h,
            )
        } else {
            enc.copy_buffer_to_buffer(
                out_pixels,
                0,
                out_staging,
                0,
                (width as u64) * (height as u64) * 8,
            );
            out_staging
        };
        if let Some(tp) = &self.ts_prof {
            enc.resolve_query_set(&tp.query_set, 0..TS_SLOTS, &tp.resolve_buf, 0);
            enc.copy_buffer_to_buffer(&tp.resolve_buf, 0, &tp.staging_buf, 0, u64::from(TS_SLOTS) * 8);
        }
        queue.submit(Some(enc.finish()));
        Self::read_buffer(device, staging_to_read, io.dst_mut())?;
        let dt_submit = t_submit.elapsed().as_secs_f64() * 1000.0;

        if do_prof {
            self.prof.frames += 1;
            self.prof.wall_upload_ms += dt_upload;
            self.prof.wall_sync1_ms += dt_sync1;
            self.prof.wall_sync2_ms += dt_sync2;
            self.prof.wall_sync3_ms += dt_sync3;
            self.prof.wall_stage345_encode_ms += dt_encode345;
            self.prof.wall_stage345_submit_readback_ms += dt_submit;
            self.prof.wall_total_ms += t_total.elapsed().as_secs_f64() * 1000.0;

            if let Some(tp) = &self.ts_prof {
                let mut ts = [0u64; TS_SLOTS as usize];
                if Self::read_buffer(device, &tp.staging_buf, &mut ts).is_ok() {
                    let period_ms = f64::from(queue.get_timestamp_period()) * 1e-6;
                    let delta = |a: usize, b: usize| -> f64 {
                        ts[b].saturating_sub(ts[a]) as f64 * period_ms
                    };
                    self.prof.gpu_pass1_unpack_lut_ms += delta(0, 1);
                    self.prof.gpu_pass2_compensate_ms += delta(2, 3);
                    self.prof.gpu_pass3_wb_hist_ms += delta(4, 5);
                    self.prof.gpu_stage3_ms += delta(6, 7);
                    self.prof.gpu_stage4_w1_ms += delta(8, 9);
                    self.prof.gpu_stage4_w2_ms += delta(10, 11);
                    self.prof.gpu_stage4_norm_ms += delta(12, 13);
                    self.prof.gpu_stage5_ds_ms += delta(14, 15);
                    self.prof.gpu_stage5_base_ms += delta(16, 17);
                    self.prof.gpu_stage5_rec_ms += delta(18, 19);
                    let _ = had_resize;
                }
            }
        }
        Ok((wb_gains, FixedColourNorm::default()))
    }
}
