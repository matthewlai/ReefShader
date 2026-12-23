//! wgpu GPU compute backend for Ancuti et al. (2018) underwater enhancement.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::ancuti::{
    AncutiTemporalState, compute_luma_stretch_from_hist, max_pyramid_levels,
    validate_ancuti_config,
};
use crate::config::{FixedColourNorm, ProcessingConfig};
use crate::error::{ReefShaderError, Result};
use crate::lut::Lut3D;

const HIST_BINS: usize = 1024;
const MAX_PARAM_SLOTS: usize = 96;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AncutiParams {
    width: u32,
    height: u32,
    dst_w: u32,
    dst_h: u32,
    lut_enabled: u32,
    lut_size: u32,
    side_by_side: u32,
    gamma_enabled: u32,
    gamma: f32,
    gamma_contrast: f32,
    sharpen_strength: f32,
    l_min: f32,
    stretch_gain: f32,
    dr: f32,
    db: f32,
    num_partials: u32,
    wb_gains: [f32; 4],
    lut_domain_min: [f32; 4],
    lut_domain_max: [f32; 4],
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
    blur_rgb_h: wgpu::ComputePipeline,
    blur_rgb_v: wgpu::ComputePipeline,
    unsharp_mask: wgpu::ComputePipeline,
    lab_and_sum: wgpu::ComputePipeline,
    saliency_and_max: wgpu::ComputePipeline,
    combine_weight: wgpu::ComputePipeline,
    normalize_weights: wgpu::ComputePipeline,
    downsample_rgb_h: wgpu::ComputePipeline,
    downsample_rgb_v: wgpu::ComputePipeline,
    downsample_scalar_h: wgpu::ComputePipeline,
    downsample_scalar_v: wgpu::ComputePipeline,
    pyramid_base_blend: wgpu::ComputePipeline,
    pyramid_single_pack: wgpu::ComputePipeline,
    pyramid_reconstruct: wgpu::ComputePipeline,
    pyramid_reconstruct_and_pack: wgpu::ComputePipeline,

    buffers: Option<AncutiGpuBuffers>,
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

impl GpuAncutiEngine {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reefshader-ancuti"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/ancuti.wgsl").into()),
        });

        let align = device.limits().min_uniform_buffer_offset_alignment.max(256);
        let raw_size = std::mem::size_of::<AncutiParams>() as u32;
        let params_stride = raw_size.div_ceil(align) * align;

        let params_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ancuti-params-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(raw_size as u64),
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
                    size: wgpu::BufferSize::new(raw_size as u64),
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
                storage_entry(0, true),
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
        let blur_rgb_h = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "blur_rgb_h",
        );
        let blur_rgb_v = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "blur_rgb_v",
        );
        let unsharp_mask = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
            "unsharp_mask",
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
        let normalize_weights = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, false), storage_entry(1, true)],
            "normalize_weights",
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
                storage_entry(3, true),
                storage_entry(4, false),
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
                storage_entry(7, true),
            ],
            "pyramid_reconstruct_and_pack",
        );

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
            blur_rgb_h,
            blur_rgb_v,
            unsharp_mask,
            lab_and_sum,
            saliency_and_max,
            combine_weight,
            normalize_weights,
            downsample_rgb_h,
            downsample_rgb_v,
            downsample_scalar_h,
            downsample_scalar_v,
            pyramid_base_blend,
            pyramid_single_pack,
            pyramid_reconstruct,
            pyramid_reconstruct_and_pack,
            buffers: None,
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
        in_pixels: &wgpu::Buffer,
        out_pixels: &wgpu::Buffer,
        out_staging: &wgpu::Buffer,
        lut_buf: &wgpu::Buffer,
        pixels: &mut [u16],
        width: u32,
        height: u32,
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
            width,
            height,
            dst_w: width,
            dst_h: height,
            lut_enabled,
            lut_size,
            side_by_side: u32::from(config.output.side_by_side),
            gamma_enabled: u32::from(apply_gamma),
            gamma: config.gamma.gamma,
            gamma_contrast: cfg.gamma_contrast,
            sharpen_strength: cfg.sharpen_strength,
            l_min: 0.0,
            stretch_gain: 1.0,
            dr: 0.0,
            db: 0.0,
            num_partials: bufs.num_partials,
            wb_gains: [1.0; 4],
            lut_domain_min,
            lut_domain_max,
        };

        let wg_x = width.div_ceil(16);
        let wg_y = height.div_ceil(16);

        // Upload RGBA16 input pixels.
        queue.write_buffer(in_pixels, 0, bytemuck::cast_slice(pixels));

        // --------------------------------------------------------------------
        // Sync 1: Unpack + LUT + raw_means reduction
        // --------------------------------------------------------------------
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&base_params));
        let bg_unpack = make_bg(
            device,
            &self.unpack_lut_and_sum,
            &[in_pixels, lut_buf, &bufs.rgb_buf, &bufs.partials_buf],
        );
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
                    timestamp_writes: None,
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
        let raw_means = temporal.smooth_raw_means(
            [raw_stats[0], raw_stats[1], raw_stats[2]],
            config.colour_norm.temporal_smoothing,
        );
        base_params.dr = (raw_means[1] - raw_means[0]).max(0.0) * cfg.compensation;
        base_params.db = (raw_means[1] - raw_means[2]).max(0.0) * cfg.compensation;

        // --------------------------------------------------------------------
        // Sync 2: Channel compensation + comp_means reduction
        // --------------------------------------------------------------------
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
                    timestamp_writes: None,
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
        let wb_gains = temporal.smooth_wb_gains(
            [comp_stats[0], comp_stats[1], comp_stats[2]],
            config.colour_norm.max_gain,
            config.colour_norm.temporal_smoothing,
        );
        base_params.wb_gains = [wb_gains[0], wb_gains[1], wb_gains[2], 1.0];

        // --------------------------------------------------------------------
        // Sync 3: Gray-World WB + 1024-bin luminance histogram
        // --------------------------------------------------------------------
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
                    timestamp_writes: None,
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
        base_params.l_min = l_min;
        base_params.stretch_gain = stretch_gain;

        // --------------------------------------------------------------------
        // Single CommandEncoder for Stages 3, 4, 5 + Output Pack (zero CPU syncs!)
        // --------------------------------------------------------------------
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
        // Stage 3b: 2x Gaussian blur on rgb -> tmp_rgb_b, then unsharp mask -> input2
        let bg_blur1_h = make_bg(device, &self.blur_rgb_h, &[&bufs.rgb_buf, &bufs.tmp_rgb_a]);
        let bg_blur1_v = make_bg(
            device,
            &self.blur_rgb_v,
            &[&bufs.tmp_rgb_a, &bufs.tmp_rgb_b],
        );
        let bg_blur2_h = make_bg(
            device,
            &self.blur_rgb_h,
            &[&bufs.tmp_rgb_b, &bufs.tmp_rgb_a],
        );
        let bg_usm = make_bg(
            device,
            &self.unsharp_mask,
            &[&bufs.rgb_buf, &bufs.tmp_rgb_b, &bufs.input2_buf],
        );

        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ancuti-stage3"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.stretch_and_input1);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_stretch, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.blur_rgb_h);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_blur1_h, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.blur_rgb_v);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_blur1_v, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.blur_rgb_h);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_blur2_h, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.blur_rgb_v);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_blur1_v, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.unsharp_mask);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_usm, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Stage 4: Weight map for Input 1 -> w_buf_a, then Input 2 -> w_buf_b.
        // We reuse tmp_rgb_a (blur H / lab), tmp_rgb_b (blur V), w_tmp (w_sal) for both.
        // Note: w_tmp is only half-width, so use rgb_buf (no longer needed!) or w_buf_b?
        // Wait: for Input 1, w_buf_b is unused so we can use w_buf_b as w_sal!
        // For Input 2, w_buf_a holds raw_w1, and we can use rgb_buf (which is w*h*8 bytes,
        // >= w*h*4 bytes) as w_sal! That needs ZERO extra VRAM!
        let bg_lab = make_bg(
            device,
            &self.lab_and_sum,
            &[&bufs.tmp_rgb_b, &bufs.tmp_rgb_a, &bufs.partials_buf],
        );

        for (input_buf, sal_buf, raw_w_out) in [
            (&bufs.input1_buf, &bufs.w_buf_b, &bufs.w_buf_a),
            (&bufs.input2_buf, &bufs.rgb_buf, &bufs.w_buf_b),
        ] {
            let bg_bh = make_bg(device, &self.blur_rgb_h, &[input_buf, &bufs.tmp_rgb_a]);
            let bg_sal = make_bg(
                device,
                &self.saliency_and_max,
                &[&bufs.tmp_rgb_a, &self.stats_buf, sal_buf, &self.max_sal_buf],
            );
            let bg_cw = make_bg(
                device,
                &self.combine_weight,
                &[input_buf, sal_buf, &self.max_sal_buf, raw_w_out],
            );

            enc.clear_buffer(&self.max_sal_buf, 0, None);
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ancuti-stage4-weight"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.blur_rgb_h);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_bh, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.blur_rgb_v);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_blur1_v, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.lab_and_sum);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_lab, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.reduce_partials);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_reduce, &[]);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(&self.saliency_and_max);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_sal, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.combine_weight);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_cw, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Normalize weights in-place on w_buf_a -> w1 (level 0 gw1).
        let bg_norm = make_bg(
            device,
            &self.normalize_weights,
            &[&bufs.w_buf_a, &bufs.w_buf_b],
        );
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ancuti-stage4-norm"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.normalize_weights);
            cp.set_bind_group(0, &self.params_bg, &[full_off]);
            cp.set_bind_group(1, &bg_norm, &[]);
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
                    in_pixels,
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

                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ancuti-downsample"),
                    timestamp_writes: None,
                });
                let h_wg_x = dst.w.div_ceil(16);
                let h_wg_y = src_h.div_ceil(16);
                let v_wg_y = dst.h.div_ceil(16);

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
                    timestamp_writes: None,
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
                            in_pixels,
                        ],
                    );
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("ancuti-reconstruct-pack"),
                        timestamp_writes: None,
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

        // Write all parameter slots in one upload, then submit the entire Stage 3+4+5 command buffer.
        queue.write_buffer(&self.params_buf, 0, &param_bytes[..next_slot * stride]);
        enc.copy_buffer_to_buffer(
            out_pixels,
            0,
            out_staging,
            0,
            (width as u64) * (height as u64) * 8,
        );
        queue.submit(Some(enc.finish()));

        Self::read_buffer(device, out_staging, pixels)?;
        Ok((wb_gains, FixedColourNorm::default()))
    }
}
