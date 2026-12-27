//! wgpu GPU compute backend for linear-light Underwater Dark Channel Prior (UDCP)
//! veiling light and guided-filtered transmission map estimation.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::error::{ReefShaderError, Result};
use crate::lut::Lut3D;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DehazeParams {
    src_w: u32,
    src_h: u32,
    dw: u32,
    dh: u32,
    lut_enabled: u32,
    lut_size: u32,
    patch_r: u32,
    guide_r: u32,
    omega: f32,
    t_min: f32,
    eps: f32,
    num_partials: u32,
    lut_domain_min: [f32; 4],
    lut_domain_max: [f32; 4],
}

struct UdcpGpuBuffers {
    dw: u32,
    dh: u32,
    num_partials: u32,
    ds_rgb: wgpu::Buffer,
    f32_a: wgpu::Buffer,
    f32_b: wgpu::Buffer,
    vec4_a: wgpu::Buffer,
    vec4_b: wgpu::Buffer,
    partials: wgpu::Buffer,
}

pub(crate) struct GpuUdcpEngine {
    params_buf: wgpu::Buffer,
    params_bg: wgpu::BindGroup,
    hist_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    veiling_buf: wgpu::Buffer,
    veiling_staging: wgpu::Buffer,

    downsample_and_gb_min: wgpu::ComputePipeline,
    min_filter_h: wgpu::ComputePipeline,
    min_filter_v: wgpu::ComputePipeline,
    dark_channel_hist: wgpu::ComputePipeline,
    find_veiling_thresh: wgpu::ComputePipeline,
    accum_veiling: wgpu::ComputePipeline,
    reduce_veiling: wgpu::ComputePipeline,
    compute_norm_gb: wgpu::ComputePipeline,
    pack_guided_input: wgpu::ComputePipeline,
    box_filter_vec4_h: wgpu::ComputePipeline,
    box_filter_vec4_v: wgpu::ComputePipeline,
    guided_compute_ab: wgpu::ComputePipeline,
    guided_apply: wgpu::ComputePipeline,

    buffers: Option<UdcpGpuBuffers>,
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
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

impl GpuUdcpEngine {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("reefshader-udcp-dehaze"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/dehaze.wgsl").into()),
        });

        let params_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("udcp-params-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("udcp-params"),
            size: std::mem::size_of::<DehazeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("udcp-params-bg"),
            layout: &params_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            }],
        });

        let hist_buf = create_storage_buf(device, "udcp-dark-hist", (2048 * 4) as u64);
        let meta_buf = create_storage_buf(device, "udcp-meta", 16);
        let veiling_buf = create_storage_buf(device, "udcp-veiling", 16);
        let veiling_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("udcp-veiling-staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let downsample_and_gb_min = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
            "downsample_and_gb_min",
        );
        let min_filter_h = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "min_filter_h",
        );
        let min_filter_v = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "min_filter_v",
        );
        let dark_channel_hist = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
            "dark_channel_hist",
        );
        let find_veiling_thresh = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "find_veiling_thresh",
        );
        let accum_veiling = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
            "accum_veiling",
        );
        let reduce_veiling = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "reduce_veiling",
        );
        let compute_norm_gb = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
            "compute_norm_gb",
        );
        let pack_guided_input = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
            "pack_guided_input",
        );
        let box_filter_vec4_h = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "box_filter_vec4_h",
        );
        let box_filter_vec4_v = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "box_filter_vec4_v",
        );
        let guided_compute_ab = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[storage_entry(0, true), storage_entry(1, false)],
            "guided_compute_ab",
        );
        let guided_apply = make_pipeline(
            device,
            &shader,
            &params_bgl,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
            ],
            "guided_apply",
        );

        Self {
            params_buf,
            params_bg,
            hist_buf,
            meta_buf,
            veiling_buf,
            veiling_staging,
            downsample_and_gb_min,
            min_filter_h,
            min_filter_v,
            dark_channel_hist,
            find_veiling_thresh,
            accum_veiling,
            reduce_veiling,
            compute_norm_gb,
            pack_guided_input,
            box_filter_vec4_h,
            box_filter_vec4_v,
            guided_compute_ab,
            guided_apply,
            buffers: None,
        }
    }

    fn ensure_buffers(&mut self, device: &wgpu::Device, dw: u32, dh: u32) -> &UdcpGpuBuffers {
        let needs_alloc = match &self.buffers {
            Some(b) => b.dw != dw || b.dh != dh,
            None => true,
        };
        if needs_alloc {
            let n = (dw as u64) * (dh as u64);
            let num_partials = dw.div_ceil(16) * dh.div_ceil(16);
            self.buffers = Some(UdcpGpuBuffers {
                dw,
                dh,
                num_partials,
                ds_rgb: create_storage_buf(device, "udcp-ds-rgb", n * 16),
                f32_a: create_storage_buf(device, "udcp-f32-a", n * 4),
                f32_b: create_storage_buf(device, "udcp-f32-b", n * 4),
                vec4_a: create_storage_buf(device, "udcp-vec4-a", n * 16),
                vec4_b: create_storage_buf(device, "udcp-vec4-b", n * 16),
                partials: create_storage_buf(
                    device,
                    "udcp-partials",
                    (num_partials as u64) * 16,
                ),
            });
        }
        self.buffers.as_ref().unwrap()
    }

    /// Runs the full UDCP veiling light + guided-filtered transmission map estimation on GPU,
    /// writing `t_map` directly into `t_map_buf` (which must hold at least `dw * dh` f32s)
    /// and returning `(veiling_light, dw, dh)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn estimate_into_t_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        in_tex_view: &wgpu::TextureView,
        lut_buf: &wgpu::Buffer,
        t_map_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
        lut: Option<&Lut3D>,
        strength: f32,
        t_min: f32,
    ) -> Result<([f32; 4], u32, u32)> {
        let dw = width.div_ceil(4).max(1);
        let dh = height.div_ceil(4).max(1);
        let patch_r = (dw.min(dh) / 40).clamp(3, 9);
        let guide_r = (dw.min(dh) / 14).clamp(6, 20);
        let omega = (0.85 * strength).clamp(0.0, 0.95);

        let _ = self.ensure_buffers(device, dw, dh);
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

        let params = DehazeParams {
            src_w: width,
            src_h: height,
            dw,
            dh,
            lut_enabled,
            lut_size,
            patch_r,
            guide_r,
            omega,
            t_min,
            eps: 0.01,
            num_partials: bufs.num_partials,
            lut_domain_min,
            lut_domain_max,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        let wg_x = dw.div_ceil(16);
        let wg_y = dh.div_ceil(16);

        let bg_ds = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("udcp-ds-bg"),
            layout: &self.downsample_and_gb_min.get_bind_group_layout(1),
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
                    resource: bufs.ds_rgb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bufs.f32_a.as_entire_binding(),
                },
            ],
        });
        let bg_mf_h = make_bg(device, &self.min_filter_h, &[&bufs.f32_a, &bufs.f32_b]);
        let bg_mf_v = make_bg(device, &self.min_filter_v, &[&bufs.f32_b, &bufs.f32_a]);
        let bg_hist = make_bg(
            device,
            &self.dark_channel_hist,
            &[&bufs.f32_a, &bufs.ds_rgb, &self.hist_buf],
        );
        let bg_thresh = make_bg(
            device,
            &self.find_veiling_thresh,
            &[&self.hist_buf, &self.meta_buf],
        );
        let bg_accum = make_bg(
            device,
            &self.accum_veiling,
            &[&bufs.f32_a, &bufs.ds_rgb, &self.meta_buf, &bufs.partials],
        );
        let bg_reduce = make_bg(
            device,
            &self.reduce_veiling,
            &[&bufs.partials, &self.veiling_buf],
        );
        let bg_norm = make_bg(
            device,
            &self.compute_norm_gb,
            &[&bufs.ds_rgb, &self.veiling_buf, &bufs.f32_a],
        );
        let bg_pack = make_bg(
            device,
            &self.pack_guided_input,
            &[&bufs.ds_rgb, &bufs.f32_a, &bufs.vec4_a],
        );
        let bg_bf_h = make_bg(
            device,
            &self.box_filter_vec4_h,
            &[&bufs.vec4_a, &bufs.vec4_b],
        );
        let bg_bf_v = make_bg(
            device,
            &self.box_filter_vec4_v,
            &[&bufs.vec4_b, &bufs.vec4_a],
        );
        let bg_ab = make_bg(
            device,
            &self.guided_compute_ab,
            &[&bufs.vec4_a, &bufs.vec4_b],
        );
        let bg_bf2_h = make_bg(
            device,
            &self.box_filter_vec4_h,
            &[&bufs.vec4_b, &bufs.vec4_a],
        );
        let bg_bf2_v = make_bg(
            device,
            &self.box_filter_vec4_v,
            &[&bufs.vec4_a, &bufs.vec4_b],
        );
        let bg_apply = make_bg(
            device,
            &self.guided_apply,
            &[&bufs.ds_rgb, &bufs.vec4_b, t_map_buf],
        );

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("udcp-estimate"),
        });
        enc.clear_buffer(&self.hist_buf, 0, None);
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("udcp-passes"),
                timestamp_writes: None,
            });
            cp.set_bind_group(0, &self.params_bg, &[]);

            // 1. Downsample + Rec.709 EOTF + min(G, B)
            cp.set_pipeline(&self.downsample_and_gb_min);
            cp.set_bind_group(1, &bg_ds, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            // 2. Dark channel 2D min filter (f32_a -> f32_b -> f32_a)
            cp.set_pipeline(&self.min_filter_h);
            cp.set_bind_group(1, &bg_mf_h, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.min_filter_v);
            cp.set_bind_group(1, &bg_mf_v, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            // 3. Veiling light B from top 0.5% dark channel
            cp.set_pipeline(&self.dark_channel_hist);
            cp.set_bind_group(1, &bg_hist, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.find_veiling_thresh);
            cp.set_bind_group(1, &bg_thresh, &[]);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(&self.accum_veiling);
            cp.set_bind_group(1, &bg_accum, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.reduce_veiling);
            cp.set_bind_group(1, &bg_reduce, &[]);
            cp.dispatch_workgroups(1, 1, 1);

            // 4. Normalized G/B + 2D min filter -> pack guided filter input
            cp.set_pipeline(&self.compute_norm_gb);
            cp.set_bind_group(1, &bg_norm, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.min_filter_h);
            cp.set_bind_group(1, &bg_mf_h, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.min_filter_v);
            cp.set_bind_group(1, &bg_mf_v, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.pack_guided_input);
            cp.set_bind_group(1, &bg_pack, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            // 5. Guided filter: box(I, p, II, Ip) -> (a, b) -> box(a, b) -> t_map
            cp.set_pipeline(&self.box_filter_vec4_h);
            cp.set_bind_group(1, &bg_bf_h, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.box_filter_vec4_v);
            cp.set_bind_group(1, &bg_bf_v, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.guided_compute_ab);
            cp.set_bind_group(1, &bg_ab, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.box_filter_vec4_h);
            cp.set_bind_group(1, &bg_bf2_h, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.box_filter_vec4_v);
            cp.set_bind_group(1, &bg_bf2_v, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);

            cp.set_pipeline(&self.guided_apply);
            cp.set_bind_group(1, &bg_apply, &[]);
            cp.dispatch_workgroups(wg_x, wg_y, 1);
        }

        enc.copy_buffer_to_buffer(&self.veiling_buf, 0, &self.veiling_staging, 0, 16);
        queue.submit(Some(enc.finish()));

        // Read back the 16-byte veiling light vector.
        let slice = self.veiling_staging.slice(..);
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
                "Failed to map UDCP veiling staging buffer".to_string(),
            ));
        }
        let mut veiling = [0.0f32; 4];
        {
            let data = slice.get_mapped_range().map_err(|e| {
                ReefShaderError::Message(format!("Failed to get mapped veiling buffer range: {e}"))
            })?;
            veiling.copy_from_slice(bytemuck::cast_slice(&data));
        }
        self.veiling_staging.unmap();

        Ok((veiling, dw, dh))
    }
}
