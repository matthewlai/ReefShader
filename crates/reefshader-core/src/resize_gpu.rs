//! wgpu GPU compute backend for antialiased separable Catmull-Rom crop + resize on packed RGBA16.

use bytemuck::{Pod, Zeroable};

use crate::crop::CropRect;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ResizeParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    crop_x0_px: f32,
    crop_y0_px: f32,
    crop_w_px: f32,
    crop_h_px: f32,
    scale_x: f32,
    scale_y: f32,
    band_y0: u32,
    band_h: u32,
    copy_x0: u32,
    copy_y0: u32,
    _pad0: u32,
    _pad1: u32,
}

struct ResizeGpuBuffers {
    tmp_bytes: u64,
    dst_w: u32,
    dst_h: u32,
    tmp_buf: wgpu::Buffer,
    dst_buf: wgpu::Buffer,
    dst_staging: wgpu::Buffer,
}

pub(crate) struct GpuResizeEngine {
    bgl: wgpu::BindGroupLayout,
    params_buf: wgpu::Buffer,
    crop_copy_pipeline: wgpu::ComputePipeline,
    resize_h_pipeline: wgpu::ComputePipeline,
    resize_v_pipeline: wgpu::ComputePipeline,
    buffers: Option<ResizeGpuBuffers>,
}

impl GpuResizeEngine {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("resize-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/resize.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resize-bgl"),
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
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("resize-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resize-params"),
            size: std::mem::size_of::<ResizeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            bgl,
            params_buf,
            crop_copy_pipeline: make_pipe("crop_copy"),
            resize_h_pipeline: make_pipe("resize_h"),
            resize_v_pipeline: make_pipe("resize_v"),
            buffers: None,
        }
    }

    /// Encodes antialiased GPU Catmull-Rom crop + resize (or 1-pass `crop_copy` for integer-aligned
    /// pure crops) from `src_pixels` (`src_w × src_h` packed `RGBA16`) into internal `dst_buf`
    /// (`dst_w × dst_h` packed `RGBA16`) and copies the result into `dst_staging`.
    ///
    /// Returns a reference to `dst_staging` for readback after the caller submits `encoder`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_crop_and_resize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_pixels: &wgpu::Buffer,
        src_w: u32,
        src_h: u32,
        crop: CropRect,
        dst_w: u32,
        dst_h: u32,
    ) -> &wgpu::Buffer {
        let fx0 = crop.x0 * f64::from(src_w);
        let fy0 = crop.y0 * f64::from(src_h);
        let fcrop_w = crop.width * f64::from(src_w);
        let fcrop_h = crop.height * f64::from(src_h);

        let is_pure_copy = (fcrop_w - f64::from(dst_w)).abs() < 1e-3
            && (fcrop_h - f64::from(dst_h)).abs() < 1e-3
            && (fx0 - fx0.round()).abs() < 1e-3
            && (fy0 - fy0.round()).abs() < 1e-3;

        let scale_x = (fcrop_w / f64::from(dst_w)) as f32;
        let scale_y = (fcrop_h / f64::from(dst_h)) as f32;
        let inv_sy = 1.0f32.min(1.0 / scale_y);
        let radius_y = (2.0 / inv_sy).ceil() as i32;

        let band_y0 = (fy0.floor() as i32 - radius_y).clamp(0, (src_h as i32) - 1) as u32;
        let band_y1 = ((fy0 + fcrop_h).ceil() as i32 + radius_y)
            .clamp((band_y0 as i32) + 1, src_h as i32) as u32;
        let band_h = band_y1 - band_y0;

        let copy_x0 = fx0.round().clamp(0.0, f64::from(src_w.saturating_sub(dst_w))) as u32;
        let copy_y0 = fy0.round().clamp(0.0, f64::from(src_h.saturating_sub(dst_h))) as u32;

        let params = ResizeParams {
            src_w,
            src_h,
            dst_w,
            dst_h,
            crop_x0_px: fx0 as f32,
            crop_y0_px: fy0 as f32,
            crop_w_px: fcrop_w as f32,
            crop_h_px: fcrop_h as f32,
            scale_x,
            scale_y,
            band_y0,
            band_h,
            copy_x0,
            copy_y0,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        let needed_tmp_bytes = if is_pure_copy {
            8u64
        } else {
            (dst_w as u64) * (band_h as u64) * 8
        };
        let dst_bytes = (dst_w as u64) * (dst_h as u64) * 8;

        let needs_alloc = match &self.buffers {
            Some(b) => b.dst_w != dst_w || b.dst_h != dst_h || b.tmp_bytes < needed_tmp_bytes,
            None => true,
        };
        if needs_alloc {
            let tmp_bytes = needed_tmp_bytes.max(8);
            let tmp_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resize-tmp"),
                size: tmp_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resize-dst"),
                size: dst_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let dst_staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("resize-dst-staging"),
                size: dst_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.buffers = Some(ResizeGpuBuffers {
                tmp_bytes,
                dst_w,
                dst_h,
                tmp_buf,
                dst_buf,
                dst_staging,
            });
        }

        let bufs = self.buffers.as_ref().unwrap();

        let make_bg = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resize-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst.as_entire_binding(),
                    },
                ],
            })
        };

        if is_pure_copy {
            let bg = make_bg(src_pixels, &bufs.dst_buf);
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resize-crop-copy"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.crop_copy_pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(dst_w.div_ceil(16), dst_h.div_ceil(16), 1);
        } else {
            let bg_h = make_bg(src_pixels, &bufs.tmp_buf);
            let bg_v = make_bg(&bufs.tmp_buf, &bufs.dst_buf);
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resize-catmull-rom"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.resize_h_pipeline);
            cp.set_bind_group(0, &bg_h, &[]);
            cp.dispatch_workgroups(dst_w.div_ceil(16), band_h.div_ceil(16), 1);

            cp.set_pipeline(&self.resize_v_pipeline);
            cp.set_bind_group(0, &bg_v, &[]);
            cp.dispatch_workgroups(dst_w.div_ceil(16), dst_h.div_ceil(16), 1);
        }

        encoder.copy_buffer_to_buffer(&bufs.dst_buf, 0, &bufs.dst_staging, 0, dst_bytes);
        &bufs.dst_staging
    }
}
