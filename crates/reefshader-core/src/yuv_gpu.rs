//! wgpu GPU compute converter for ITU-R BT.709 4:2:0 YUV (`YUV420P`, `YUV420P10LE`, `NV12`,
//! `P010LE`) directly into either:
//! - an `Rgba16Uint` `wgpu::Texture` (for zero-copy Gyroflow `BufferSource::WgpuTexture` input), or
//! - a packed `RGBA16` `wgpu::Buffer` (for direct `ColourPipeline` input when stabilization is off).

use bytemuck::{Pod, Zeroable};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum YuvFormat {
    Yuv420p,
    Yuv420p10le,
    Nv12,
    P010le,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct YuvParams {
    width: u32,
    height: u32,
    cw: u32,
    ch: u32,
    semi_planar: u32,
    shift: u32,
    _pad0: u32,
    _pad1: u32,
    y_off: f32,
    y_scale: f32,
    uv_mid: f32,
    uv_scale: f32,
}

struct PlaneTextures {
    width: u32,
    height: u32,
    format: YuvFormat,
    y_tex: wgpu::Texture,
    u_tex: wgpu::Texture,
    v_tex: wgpu::Texture,
    input_bg: wgpu::BindGroup,
}

struct OutputTexture {
    width: u32,
    height: u32,
    tex: wgpu::Texture,
    bg: wgpu::BindGroup,
}

pub(crate) struct GpuYuvEngine {
    params_buf: wgpu::Buffer,
    input_bgl: wgpu::BindGroupLayout,
    tex_out_bgl: wgpu::BindGroupLayout,
    buf_out_bgl: wgpu::BindGroupLayout,
    to_texture_pipeline: wgpu::ComputePipeline,
    to_buffer_pipeline: wgpu::ComputePipeline,
    planes: Option<PlaneTextures>,
    out_tex: Option<OutputTexture>,
}

impl GpuYuvEngine {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("yuv-to-rgba16-shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/yuv_to_rgba16.wgsl").into()),
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv-params"),
            size: std::mem::size_of::<YuvParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let input_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv-input-bgl"),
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
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
            ],
        });

        let tex_out_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv-tex-out-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }],
        });

        let buf_out_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yuv-buf-out-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let to_tex_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("yuv-to-tex-layout"),
            bind_group_layouts: &[Some(&input_bgl), Some(&tex_out_bgl)],
            immediate_size: 0,
        });
        let to_texture_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("yuv-to-texture"),
                layout: Some(&to_tex_layout),
                module: &shader,
                entry_point: Some("yuv_to_texture"),
                compilation_options: Default::default(),
                cache: None,
            });

        let to_buf_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("yuv-to-buf-layout"),
            bind_group_layouts: &[Some(&input_bgl), Some(&buf_out_bgl)],
            immediate_size: 0,
        });
        let to_buffer_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("yuv-to-buffer"),
                layout: Some(&to_buf_layout),
                module: &shader,
                entry_point: Some("yuv_to_buffer"),
                compilation_options: Default::default(),
                cache: None,
            });

        Self {
            params_buf,
            input_bgl,
            tex_out_bgl,
            buf_out_bgl,
            to_texture_pipeline,
            to_buffer_pipeline,
            planes: None,
            out_tex: None,
        }
    }

    fn ensure_planes(&mut self, device: &wgpu::Device, width: u32, height: u32, format: YuvFormat) {
        let needs_alloc = match &self.planes {
            Some(p) => p.width != width || p.height != height || p.format != format,
            None => true,
        };
        if !needs_alloc {
            return;
        }

        let cw = width / 2;
        let ch = height / 2;
        let (y_fmt, u_fmt, v_fmt, v_size) = match format {
            YuvFormat::Yuv420p => (
                wgpu::TextureFormat::R8Uint,
                wgpu::TextureFormat::R8Uint,
                wgpu::TextureFormat::R8Uint,
                (cw, ch),
            ),
            YuvFormat::Yuv420p10le => (
                wgpu::TextureFormat::R16Uint,
                wgpu::TextureFormat::R16Uint,
                wgpu::TextureFormat::R16Uint,
                (cw, ch),
            ),
            YuvFormat::Nv12 => (
                wgpu::TextureFormat::R8Uint,
                wgpu::TextureFormat::Rg8Uint,
                wgpu::TextureFormat::R8Uint,
                (1, 1),
            ),
            YuvFormat::P010le => (
                wgpu::TextureFormat::R16Uint,
                wgpu::TextureFormat::Rg16Uint,
                wgpu::TextureFormat::R16Uint,
                (1, 1),
            ),
        };

        let make_tex = |label: &str, w: u32, h: u32, fmt: wgpu::TextureFormat| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                texture_binding_view_dimension: None,
                view_formats: &[],
            })
        };

        let y_tex = make_tex("yuv-plane-y", width, height, y_fmt);
        let u_tex = make_tex("yuv-plane-u", cw, ch, u_fmt);
        let v_tex = make_tex("yuv-plane-v", v_size.0, v_size.1, v_fmt);

        let y_view = y_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let u_view = u_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let v_view = v_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let input_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv-input-bg"),
            layout: &self.input_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&u_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&v_view),
                },
            ],
        });

        self.planes = Some(PlaneTextures {
            width,
            height,
            format,
            y_tex,
            u_tex,
            v_tex,
            input_bg,
        });
    }

    fn ensure_out_texture(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let needs_alloc = match &self.out_tex {
            Some(t) => t.width != width || t.height != height,
            None => true,
        };
        if !needs_alloc {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("yuv-rgba16-out-tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Uint,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv-tex-out-bg"),
            layout: &self.tex_out_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        self.out_tex = Some(OutputTexture {
            width,
            height,
            tex,
            bg,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_planes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        format: YuvFormat,
        full_range: bool,
        y_data: &[u8],
        y_stride: u32,
        u_data: &[u8],
        u_stride: u32,
        v_data: Option<(&[u8], u32)>,
    ) {
        self.ensure_planes(device, width, height, format);
        let p = self.planes.as_ref().unwrap();
        let cw = width / 2;
        let ch = height / 2;

        queue.write_texture(
            p.y_tex.as_image_copy(),
            y_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(y_stride),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.write_texture(
            p.u_tex.as_image_copy(),
            u_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(u_stride),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: cw,
                height: ch,
                depth_or_array_layers: 1,
            },
        );
        if let Some((vd, vs)) = v_data {
            queue.write_texture(
                p.v_tex.as_image_copy(),
                vd,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(vs),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: cw,
                    height: ch,
                    depth_or_array_layers: 1,
                },
            );
        }

        let (semi_planar, shift, is_10bit) = match format {
            YuvFormat::Yuv420p => (0u32, 0u32, false),
            YuvFormat::Yuv420p10le => (0u32, 0u32, true),
            YuvFormat::Nv12 => (1u32, 0u32, false),
            YuvFormat::P010le => (1u32, 6u32, true),
        };
        let (y_off, y_scale, uv_mid, uv_scale) = match (is_10bit, full_range) {
            (true, true) => (0.0f32, 1.0 / 1023.0, 512.0, 1.0 / 1023.0),
            (true, false) => (64.0f32, 1.0 / 876.0, 512.0, 1.0 / 896.0),
            (false, true) => (0.0f32, 1.0 / 255.0, 128.0, 1.0 / 255.0),
            (false, false) => (16.0f32, 1.0 / 219.0, 128.0, 1.0 / 224.0),
        };

        let params = YuvParams {
            width,
            height,
            cw,
            ch,
            semi_planar,
            shift,
            _pad0: 0,
            _pad1: 0,
            y_off,
            y_scale,
            uv_mid,
            uv_scale,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
    }

    /// Uploads YUV planes and dispatches `yuv_to_texture` into an internal `Rgba16Uint`
    /// `wgpu::Texture` (`TEXTURE_BINDING | STORAGE_BINDING`), returning a reference to it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_to_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        format: YuvFormat,
        full_range: bool,
        y_data: &[u8],
        y_stride: u32,
        u_data: &[u8],
        u_stride: u32,
        v_data: Option<(&[u8], u32)>,
    ) -> &wgpu::Texture {
        self.upload_planes(
            device, queue, width, height, format, full_range, y_data, y_stride, u_data, u_stride,
            v_data,
        );
        self.ensure_out_texture(device, width, height);
        let p = self.planes.as_ref().unwrap();
        let out = self.out_tex.as_ref().unwrap();

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yuv-to-tex-enc"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("yuv-to-tex-pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.to_texture_pipeline);
            cp.set_bind_group(0, &p.input_bg, &[]);
            cp.set_bind_group(1, &out.bg, &[]);
            cp.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        queue.submit(Some(enc.finish()));
        &out.tex
    }

    /// Uploads YUV planes and dispatches `yuv_to_buffer` directly into `dst_buf`
    /// (packed `u16x4`, `width * height * 8` bytes).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_to_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        format: YuvFormat,
        full_range: bool,
        y_data: &[u8],
        y_stride: u32,
        u_data: &[u8],
        u_stride: u32,
        v_data: Option<(&[u8], u32)>,
        dst_buf: &wgpu::Buffer,
    ) {
        self.upload_planes(
            device, queue, width, height, format, full_range, y_data, y_stride, u_data, u_stride,
            v_data,
        );
        let p = self.planes.as_ref().unwrap();
        let out_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("yuv-buf-out-bg"),
            layout: &self.buf_out_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: dst_buf.as_entire_binding(),
            }],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yuv-to-buf-enc"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("yuv-to-buf-pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.to_buffer_pipeline);
            cp.set_bind_group(0, &p.input_bg, &[]);
            cp.set_bind_group(1, &out_bg, &[]);
            cp.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        queue.submit(Some(enc.finish()));
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn extract_ffmpeg_yuv_planes<'a>(
    frame: &'a ffmpeg_next::frame::Video,
) -> Option<(YuvFormat, u32, u32, bool, &'a [u8], u32, &'a [u8], u32, Option<(&'a [u8], u32)>)> {
    use ffmpeg_next::format::Pixel;
    let w = frame.width();
    let h = frame.height();
    if w < 2 || h < 2 || (w & 1) != 0 || (h & 1) != 0 {
        return None;
    }
    let full_range = frame.color_range() == ffmpeg_next::color::Range::JPEG;
    let fmt = match frame.format() {
        Pixel::YUV420P => YuvFormat::Yuv420p,
        Pixel::YUV420P10LE => YuvFormat::Yuv420p10le,
        Pixel::NV12 => YuvFormat::Nv12,
        Pixel::P010LE => YuvFormat::P010le,
        _ => return None,
    };
    let y_data = frame.data(0);
    let y_stride = frame.stride(0) as u32;
    let u_data = frame.data(1);
    let u_stride = frame.stride(1) as u32;
    let v_data = match fmt {
        YuvFormat::Yuv420p | YuvFormat::Yuv420p10le => Some((frame.data(2), frame.stride(2) as u32)),
        YuvFormat::Nv12 | YuvFormat::P010le => None,
    };
    Some((fmt, w, h, full_range, y_data, y_stride, u_data, u_stride, v_data))
}

#[cfg(all(test, feature = "ffmpeg"))]
mod tests {
    use super::*;
    use crate::gpu::GpuContext;

    fn read_gpu_buf(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, len_u16: usize) -> Vec<u16> {
        let byte_len = (len_u16 * 2) as u64;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv-test-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yuv-test-copy"),
        });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let out: Vec<u16> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }

    #[test]
    fn gpu_yuv_matches_cpu_yuv_across_formats() {
        use ffmpeg_next::format::Pixel;
        use ffmpeg_next::frame;

        let ctx = GpuContext::new().expect("GPU adapter required");
        let mut gpu = GpuYuvEngine::new(&ctx.device);

        let w = 64u32;
        let h = 48u32;
        let dst_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("yuv-test-dst"),
            size: u64::from(w) * u64::from(h) * 8,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        for (pix_fmt, full_range) in [
            (Pixel::YUV420P, false),
            (Pixel::YUV420P, true),
            (Pixel::YUV420P10LE, false),
            (Pixel::YUV420P10LE, true),
            (Pixel::NV12, false),
            (Pixel::P010LE, false),
        ] {
            let mut f = frame::Video::new(pix_fmt, w, h);
            f.set_color_range(if full_range {
                ffmpeg_next::color::Range::JPEG
            } else {
                ffmpeg_next::color::Range::MPEG
            });

            // Fill synthetic YUV gradient data.
            let y_stride = f.stride(0);
            for y in 0..h as usize {
                let row = &mut f.data_mut(0)[y * y_stride..];
                for x in 0..w as usize {
                    match pix_fmt {
                        Pixel::YUV420P | Pixel::NV12 => {
                            row[x] = (20 + (x * 3 + y * 2) % 200) as u8;
                        }
                        Pixel::YUV420P10LE => {
                            let val = (80 + (x * 11 + y * 7) % 850) as u16;
                            row[x * 2..x * 2 + 2].copy_from_slice(&val.to_le_bytes());
                        }
                        Pixel::P010LE => {
                            let val = ((80 + (x * 11 + y * 7) % 850) as u16) << 6;
                            row[x * 2..x * 2 + 2].copy_from_slice(&val.to_le_bytes());
                        }
                        _ => unreachable!(),
                    }
                }
            }
            let cw = (w / 2) as usize;
            let ch = (h / 2) as usize;
            let u_stride = f.stride(1);
            for y in 0..ch {
                let row = &mut f.data_mut(1)[y * u_stride..];
                for x in 0..cw {
                    match pix_fmt {
                        Pixel::YUV420P => {
                            row[x] = (64 + (x * 5 + y * 3) % 128) as u8;
                        }
                        Pixel::YUV420P10LE => {
                            let val = (256 + (x * 17 + y * 13) % 512) as u16;
                            row[x * 2..x * 2 + 2].copy_from_slice(&val.to_le_bytes());
                        }
                        Pixel::NV12 => {
                            row[x * 2] = (64 + (x * 5 + y * 3) % 128) as u8;
                            row[x * 2 + 1] = (192 - (x * 3 + y * 5) % 128) as u8;
                        }
                        Pixel::P010LE => {
                            let u = ((256 + (x * 17 + y * 13) % 512) as u16) << 6;
                            let v = ((768 - (x * 13 + y * 17) % 512) as u16) << 6;
                            row[x * 4..x * 4 + 2].copy_from_slice(&u.to_le_bytes());
                            row[x * 4 + 2..x * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                        _ => unreachable!(),
                    }
                }
            }
            if matches!(pix_fmt, Pixel::YUV420P | Pixel::YUV420P10LE) {
                let v_stride = f.stride(2);
                for y in 0..ch {
                    let row = &mut f.data_mut(2)[y * v_stride..];
                    for x in 0..cw {
                        match pix_fmt {
                            Pixel::YUV420P => {
                                row[x] = (192 - (x * 3 + y * 5) % 128) as u8;
                            }
                            Pixel::YUV420P10LE => {
                                let val = (768 - (x * 13 + y * 17) % 512) as u16;
                                row[x * 2..x * 2 + 2].copy_from_slice(&val.to_le_bytes());
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }

            let mut cpu_out = Vec::new();
            assert!(crate::yuv::yuv_frame_to_rgba16(&f, &mut cpu_out));

            let (fmt, fw, fh, fr, yd, ys, ud, us, vd) = extract_ffmpeg_yuv_planes(&f).unwrap();
            gpu.convert_to_buffer(&ctx.device, &ctx.queue, fw, fh, fmt, fr, yd, ys, ud, us, vd, &dst_buf);
            let gpu_out = read_gpu_buf(&ctx.device, &ctx.queue, &dst_buf, (w * h * 4) as usize);

            let max_diff = cpu_out
                .iter()
                .zip(gpu_out.iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 2,
                "GPU YUV mismatch for {pix_fmt:?} (full={full_range}): max_diff={max_diff}"
            );
        }
    }
}
