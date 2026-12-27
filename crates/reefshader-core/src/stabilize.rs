use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Once};

use gyroflow_core::StabilizationManager;
use gyroflow_core::gpu::{BufferDescription, BufferSource, Buffers};
use gyroflow_core::gyro_source::FileLoadOptions;
use gyroflow_core::stabilization::RGBA16;
use gyroflow_core::stabilization_params::ReadoutDirection;

use crate::config::GyroflowConfig;
use crate::error::{ReefShaderError, Result};

static GYROFLOW_GPU_INIT: Once = Once::new();

/// Wrapper around `gyroflow_core::StabilizationManager` configured for underwater refraction
/// and full 16-bit (`RGBA16`) per-frame stabilization.
pub struct Stabilizer {
    manager: StabilizationManager,
    loaded_lens_profile: Option<PathBuf>,
}

impl Stabilizer {
    pub fn new(config: &GyroflowConfig, force_cpu: bool) -> Result<Self> {
        if !force_cpu {
            GYROFLOW_GPU_INIT.call_once(|| {
                if let Some((api, device)) = gyroflow_core::gpu::initialize_contexts() {
                    log::info!("Initialized Gyroflow GPU backend: {api} ({device})");
                } else {
                    log::warn!(
                        "No standalone Gyroflow hardware GPU adapter found; WgpuTexture calls will use ReefShader's wgpu device"
                    );
                }
            });
        }

        let manager = StabilizationManager::default();
        if force_cpu {
            manager.set_device(-1);
        }

        Self::apply_config(&manager, config)?;
        Ok(Self {
            manager,
            loaded_lens_profile: config.lens_profile.clone(),
        })
    }

    fn apply_config(manager: &StabilizationManager, config: &GyroflowConfig) -> Result<()> {
        if !config.light_refraction_coefficient.is_finite()
            || config.light_refraction_coefficient <= 0.0
        {
            return Err(ReefShaderError::Message(format!(
                "light_refraction_coefficient must be positive and finite, got {}",
                config.light_refraction_coefficient
            )));
        }

        if !config.smoothness.is_finite() || !(0.0..=1.0).contains(&config.smoothness) {
            return Err(ReefShaderError::Message(format!(
                "gyroflow.smoothness must be in [0.0, 1.0], got {}",
                config.smoothness
            )));
        }

        if let Some(lock_percent) = config.horizon_lock {
            if !lock_percent.is_finite() || !(0.0..=100.0).contains(&lock_percent) {
                return Err(ReefShaderError::Message(format!(
                    "gyroflow.horizon_lock must be in [0.0, 100.0], got {lock_percent}"
                )));
            }
        }

        {
            let mut params = manager.params.write();
            params.light_refraction_coefficient = config.light_refraction_coefficient;
            if config.adaptive_zoom < 0.0 {
                params.adaptive_zoom_method = 0;
                params.adaptive_zoom_window = 0.0;
            } else if config.adaptive_zoom == 0.0 {
                params.adaptive_zoom_method = 2; // Static zoom
                params.adaptive_zoom_window = 0.0;
            } else {
                params.adaptive_zoom_method = 1; // Dynamic zoom
                params.adaptive_zoom_window = config.adaptive_zoom;
            }
        }

        manager.set_smoothing_param("smoothness", config.smoothness);

        if let Some(lock_percent) = config.horizon_lock {
            manager.set_horizon_lock(lock_percent, 0.0, false, 0.0, false, 0.0, 500.0, 1.0, 0.0);
            manager.set_use_gravity_vectors(true);
        } else {
            manager.set_horizon_lock(0.0, 0.0, false, 0.0, false, 0.0, 500.0, 1.0, 0.0);
            manager.set_use_gravity_vectors(false);
        }

        Ok(())
    }

    /// Loads IMU telemetry and lens profile for `video_path`, configures input/output sizes,
    /// and precomputes smoothing and adaptive zoom curves.
    ///
    /// Returns an error if the video does not contain usable IMU/gyro telemetry.
    pub fn prepare(
        &self,
        video_path: &Path,
        duration_ms: f64,
        fps: f64,
        frame_count: usize,
        src_size: (usize, usize),
        out_size: (usize, usize),
        config: &GyroflowConfig,
    ) -> Result<()> {
        if !duration_ms.is_finite() || duration_ms <= 0.0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid video duration for stabilization: {duration_ms} ms"
            )));
        }
        if !fps.is_finite() || fps <= 0.0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid video frame rate for stabilization: {fps} fps"
            )));
        }
        if frame_count == 0 {
            return Err(ReefShaderError::Message(
                "Invalid video frame count for stabilization: 0".to_string(),
            ));
        }
        if src_size.0 == 0 || src_size.1 == 0 || out_size.0 == 0 || out_size.1 == 0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid dimensions for stabilization: src={}x{}, out={}x{}",
                src_size.0, src_size.1, out_size.0, out_size.1
            )));
        }

        self.manager
            .init_from_video_data(duration_ms, fps, frame_count, src_size);
        self.manager.set_output_size(out_size.0, out_size.1);
        *self.manager.camera_id.write() = None;

        let mut file = File::open(video_path)?;
        let filesize = file.metadata()?.len();
        let url = video_path.to_string_lossy();
        let cancel = Arc::new(AtomicBool::new(false));
        let options = FileLoadOptions::default();

        self.manager
            .load_gyro_data(&mut file, filesize, &url, true, &options, |_| {}, cancel)?;

        if !self.has_gyro_data() {
            return Err(ReefShaderError::Message(format!(
                "No IMU/gyro telemetry found in {}",
                video_path.display()
            )));
        }

        if let Some(ref profile_path) = config.lens_profile {
            let profile_str = profile_path.to_string_lossy();
            self.manager.load_lens_profile(&profile_str)?;
            self.apply_lens_readout_time();
        } else {
            self.autoload_lens_profile()?;
        }

        // Re-apply user config after init_from_video_data / lens loading so nothing is overwritten.
        Self::apply_config(&self.manager, config)?;
        self.manager.recompute_blocking();

        Ok(())
    }

    fn autoload_lens_profile(&self) -> Result<()> {
        let has_builtin_profile = {
            let gyro = self.manager.gyro.read();
            let file_metadata = gyro.file_metadata.read();
            file_metadata
                .lens_profile
                .as_ref()
                .map(|v| v.is_object())
                .unwrap_or(false)
        };

        let id_str = self
            .manager
            .camera_id
            .read()
            .as_ref()
            .map(|id| id.get_identifier_for_autoload())
            .unwrap_or_default();

        if !id_str.is_empty() && !has_builtin_profile {
            if !self.manager.lens_profile_db.read().loaded {
                let mut db = self.manager.lens_profile_db.write();
                db.load_all();
            }
            let in_db = self.manager.lens_profile_db.read().contains_id(&id_str);
            if in_db {
                self.manager.load_lens_profile(&id_str)?;
                self.apply_lens_readout_time();
            } else {
                log::info!(
                    "No bundled lens profile matched camera id '{id_str}'; stabilizing with gyro only"
                );
            }
        }

        Ok(())
    }

    fn apply_lens_readout_time(&self) {
        let (fr, frd) = {
            let lens = self.manager.lens.read();
            (lens.frame_readout_time, lens.frame_readout_direction)
        };
        if let Some(fr) = fr {
            let mut params = self.manager.params.write();
            params.frame_readout_time = fr.abs();
            params.frame_readout_direction = frd.unwrap_or(if fr < 0.0 {
                ReadoutDirection::BottomToTop
            } else {
                ReadoutDirection::TopToBottom
            });
        }
    }

    /// Updates stabilization parameters and output dimensions on an already-prepared
    /// `Stabilizer` without reloading IMU telemetry from disk.
    pub fn update_config(
        &mut self,
        config: &GyroflowConfig,
        out_size: (usize, usize),
    ) -> Result<()> {
        if out_size.0 == 0 || out_size.1 == 0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid output dimensions for stabilization: {}x{}",
                out_size.0, out_size.1
            )));
        }

        self.manager.set_output_size(out_size.0, out_size.1);

        if self.loaded_lens_profile != config.lens_profile {
            if let Some(ref profile_path) = config.lens_profile {
                let profile_str = profile_path.to_string_lossy();
                self.manager.load_lens_profile(&profile_str)?;
                self.apply_lens_readout_time();
            } else {
                self.autoload_lens_profile()?;
            }
            self.loaded_lens_profile = config.lens_profile.clone();
        }

        Self::apply_config(&self.manager, config)?;
        self.manager.recompute_blocking();
        Ok(())
    }

    /// Stabilizes a single tightly-packed `RGBA64LE` (`RGBA16`) frame from `src` into `dst`,
    /// preserving full 16-bit per-channel precision.
    pub fn stabilize_rgba16(
        &self,
        timestamp_us: i64,
        frame_idx: usize,
        src: &mut [u16],
        src_size: (u32, u32),
        dst: &mut [u16],
        dst_size: (u32, u32),
    ) -> Result<()> {
        let (src_w, src_h) = (src_size.0 as usize, src_size.1 as usize);
        let (dst_w, dst_h) = (dst_size.0 as usize, dst_size.1 as usize);
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid frame dimensions for stabilization: src={src_w}x{src_h}, dst={dst_w}x{dst_h}"
            )));
        }

        let expected_src = src_w * src_h * 4;
        if src.len() != expected_src {
            return Err(ReefShaderError::Message(format!(
                "Stabilizer input buffer mismatch: got {}, expected {} ({}x{} RGBA16)",
                src.len(),
                expected_src,
                src_w,
                src_h
            )));
        }

        let expected_dst = dst_w * dst_h * 4;
        if dst.len() != expected_dst {
            return Err(ReefShaderError::Message(format!(
                "Stabilizer output buffer mismatch: got {}, expected {} ({}x{} RGBA16)",
                dst.len(),
                expected_dst,
                dst_w,
                dst_h
            )));
        }

        let mut buffers = Buffers {
            input: BufferDescription {
                size: (src_w, src_h, src_w * 8),
                data: BufferSource::Cpu {
                    buffer: bytemuck::cast_slice_mut(src),
                },
                ..Default::default()
            },
            output: BufferDescription {
                size: (dst_w, dst_h, dst_w * 8),
                data: BufferSource::Cpu {
                    buffer: bytemuck::cast_slice_mut(dst),
                },
                ..Default::default()
            },
        };

        self.manager
            .process_pixels::<RGBA16>(timestamp_us, Some(frame_idx), &mut buffers)?;

        Ok(())
    }

    /// Stabilizes a single tightly-packed `RGBA64LE` (`RGBA16`) frame from CPU `src`
    /// directly into a caller-owned `Rgba16Uint` `wgpu::Texture` (`RENDER_ATTACHMENT`) on
    /// `(device, queue)`, avoiding any GPU→CPU readback and working for any width.
    #[allow(clippy::too_many_arguments)]
    pub fn stabilize_rgba16_to_wgpu_texture(
        &self,
        timestamp_us: i64,
        frame_idx: usize,
        src: &mut [u16],
        src_size: (u32, u32),
        dst_tex: &wgpu::Texture,
        dst_size: (u32, u32),
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<()> {
        let (src_w, src_h) = (src_size.0 as usize, src_size.1 as usize);
        let (dst_w, dst_h) = (dst_size.0 as usize, dst_size.1 as usize);
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid frame dimensions for stabilization: src={src_w}x{src_h}, dst={dst_w}x{dst_h}"
            )));
        }

        let expected_src = src_w * src_h * 4;
        if src.len() != expected_src {
            return Err(ReefShaderError::Message(format!(
                "Stabilizer input buffer mismatch: got {}, expected {} ({}x{} RGBA16)",
                src.len(),
                expected_src,
                src_w,
                src_h
            )));
        }

        let mut buffers = Buffers {
            input: BufferDescription {
                size: (src_w, src_h, src_w * 8),
                data: BufferSource::Cpu {
                    buffer: bytemuck::cast_slice_mut(src),
                },
                ..Default::default()
            },
            output: BufferDescription {
                size: (dst_w, dst_h, dst_w * 8),
                data: BufferSource::WgpuTexture {
                    texture: dst_tex,
                    device,
                    queue,
                },
                texture_copy: false,
                ..Default::default()
            },
        };

        self.manager
            .process_pixels::<RGBA16>(timestamp_us, Some(frame_idx), &mut buffers)?;

        Ok(())
    }

    /// Stabilizes a GPU-resident `Rgba16Uint` `wgpu::Texture` (`TEXTURE_BINDING`) directly into
    /// a caller-owned `Rgba16Uint` `wgpu::Texture` (`RENDER_ATTACHMENT`) on `(device, queue)`
    /// with zero CPU transfers and zero intermediate GPU texture copies.
    #[allow(clippy::too_many_arguments)]
    pub fn stabilize_wgpu_texture_to_wgpu_texture(
        &self,
        timestamp_us: i64,
        frame_idx: usize,
        src_tex: &wgpu::Texture,
        src_size: (u32, u32),
        dst_tex: &wgpu::Texture,
        dst_size: (u32, u32),
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<()> {
        let (src_w, src_h) = (src_size.0 as usize, src_size.1 as usize);
        let (dst_w, dst_h) = (dst_size.0 as usize, dst_size.1 as usize);
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return Err(ReefShaderError::Message(format!(
                "Invalid frame dimensions for stabilization: src={src_w}x{src_h}, dst={dst_w}x{dst_h}"
            )));
        }

        let mut buffers = Buffers {
            input: BufferDescription {
                size: (src_w, src_h, src_w * 8),
                data: BufferSource::WgpuTexture {
                    texture: src_tex,
                    device,
                    queue,
                },
                texture_copy: false,
                ..Default::default()
            },
            output: BufferDescription {
                size: (dst_w, dst_h, dst_w * 8),
                data: BufferSource::WgpuTexture {
                    texture: dst_tex,
                    device,
                    queue,
                },
                texture_copy: false,
                ..Default::default()
            },
        };

        self.manager
            .process_pixels::<RGBA16>(timestamp_us, Some(frame_idx), &mut buffers)?;

        Ok(())
    }

    pub fn has_gyro_data(&self) -> bool {
        !self.manager.gyro.read().quaternions.is_empty()
    }

    pub fn lens_profile_name(&self) -> Option<String> {
        let lens = self.manager.lens.read();
        let name = lens.get_display_name();
        if name.trim().is_empty() {
            None
        } else {
            Some(name)
        }
    }

    pub fn inner(&self) -> &StabilizationManager {
        &self.manager
    }
}

#[cfg(all(test, feature = "ffmpeg"))]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::video::{init_ffmpeg, probe_video};

    fn test_file(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_files")
            .join(name)
    }

    #[test]
    fn loads_dji_imu_from_wobbegong() {
        init_ffmpeg().unwrap();
        let path = test_file("wobbegong.mp4");
        let meta = probe_video(&path).unwrap();
        let cfg = GyroflowConfig::default();

        let stab = Stabilizer::new(&cfg, true).unwrap();
        stab.prepare(
            &path,
            meta.duration_ms,
            meta.fps,
            meta.frame_count,
            (meta.width as usize, meta.height as usize),
            (meta.width as usize, meta.height as usize),
            &cfg,
        )
        .expect("wobbegong.mp4 should contain valid DJI IMU data");

        assert!(stab.has_gyro_data());
        assert!((stab.inner().params.read().light_refraction_coefficient - 1.33).abs() < 1e-6);
        let lens = stab.inner().lens.read();
        assert_eq!(lens.calib_dimension.w, 3840);
        assert_eq!(lens.calib_dimension.h, 2880);
    }

    #[test]
    fn stabilizes_rgba16_frame_preserving_16bit_precision() {
        init_ffmpeg().unwrap();
        let path = test_file("wobbegong.mp4");
        let meta = probe_video(&path).unwrap();
        let cfg = GyroflowConfig::default();

        let stab = Stabilizer::new(&cfg, true).unwrap();
        stab.prepare(
            &path,
            meta.duration_ms,
            meta.fps,
            meta.frame_count,
            (meta.width as usize, meta.height as usize),
            (meta.width as usize, meta.height as usize),
            &cfg,
        )
        .unwrap();

        let (w, h) = (meta.width, meta.height);
        let mut src = vec![0u16; (w as usize) * (h as usize) * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 4;
                // Smooth 16-bit ramp with non-8-bit-quantized low bits + spatial pattern.
                src[idx] = ((x * 97 + y * 13) % 65535) as u16;
                src[idx + 1] = ((y * 131 + x * 7) % 65535) as u16;
                src[idx + 2] = (((x ^ y) * 53) % 65535) as u16;
                src[idx + 3] = 65535;
            }
        }
        let original = src.clone();
        let mut dst = vec![0u16; src.len()];

        stab.stabilize_rgba16(3_000_000, 150, &mut src, (w, h), &mut dst, (w, h))
            .unwrap();

        assert_ne!(dst, original, "stabilization should transform the frame");
        assert!(
            dst.iter().any(|&v| v > 0 && v < 65535 && v % 257 != 0),
            "output should retain full 16-bit precision without 8-bit quantization"
        );
    }

    #[test]
    fn gpu_wgpu_texture_handoff_matches_cpu_handoff() {
        init_ffmpeg().unwrap();
        let path = test_file("wobbegong.mp4");
        let meta = probe_video(&path).unwrap();
        let cfg = GyroflowConfig::default();

        let stab = Stabilizer::new(&cfg, false).unwrap();
        stab.prepare(
            &path,
            meta.duration_ms,
            meta.fps,
            meta.frame_count,
            (meta.width as usize, meta.height as usize),
            (meta.width as usize, meta.height as usize),
            &cfg,
        )
        .unwrap();

        let (w, h) = (meta.width, meta.height);
        let mut src = vec![0u16; (w as usize) * (h as usize) * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 4;
                src[idx] = ((x * 97 + y * 13) % 65535) as u16;
                src[idx + 1] = ((y * 131 + x * 7) % 65535) as u16;
                src[idx + 2] = (((x ^ y) * 53) % 65535) as u16;
                src[idx + 3] = 65535;
            }
        }

        let proc_cfg = crate::config::ProcessingConfig::default();
        let mut pipeline = crate::colour::ColourPipeline::new(false).unwrap();

        // Upload source frame once onto ReefShader's wgpu device so both paths execute
        // Gyroflow's wgpu backend on the exact same device (including software Lavapipe/WARP).
        let src_tex = {
            let (device, queue, _) = pipeline.gpu_input_target(w, h).unwrap();
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("stab-test-src"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                texture_binding_view_dimension: None,
                view_formats: &[],
            });
            queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(&src),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 8),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            tex
        };

        // 1. CPU handoff path: Gyroflow wgpu -> CPU -> Colour wgpu -> CPU
        let mut stab_cpu_out = vec![0u16; src.len()];
        {
            let (device, queue, _) = pipeline.gpu_input_target(w, h).unwrap();
            let mut buffers = Buffers {
                input: BufferDescription {
                    size: (w as usize, h as usize, (w as usize) * 8),
                    data: BufferSource::WgpuTexture {
                        texture: &src_tex,
                        device,
                        queue,
                    },
                    texture_copy: false,
                    ..Default::default()
                },
                output: BufferDescription {
                    size: (w as usize, h as usize, (w as usize) * 8),
                    data: BufferSource::Cpu {
                        buffer: bytemuck::cast_slice_mut(&mut stab_cpu_out),
                    },
                    ..Default::default()
                },
            };
            stab.inner()
                .process_pixels::<RGBA16>(3_000_000, Some(150), &mut buffers)
                .unwrap();
        }
        let mut out_cpu_path = Vec::new();
        pipeline
            .process_and_crop_rgba16(
                &stab_cpu_out,
                w,
                h,
                crate::crop::CropRect::FULL,
                &mut out_cpu_path,
                w,
                h,
                &proc_cfg,
            )
            .unwrap();

        // Reset temporal state so both paths compute identical colour normalization.
        pipeline.reset_temporal_state();

        // 2. Direct GPU handoff path: Gyroflow wgpu -> WgpuTexture -> Colour wgpu -> CPU
        {
            let (device, queue, in_tex) = pipeline.gpu_input_target(w, h).unwrap();
            stab.stabilize_wgpu_texture_to_wgpu_texture(
                3_000_000,
                150,
                &src_tex,
                (w, h),
                in_tex,
                (w, h),
                device,
                queue,
            )
            .unwrap();
        }
        let mut out_gpu_path = Vec::new();
        pipeline
            .process_gpu_input_and_crop_rgba16(
                w,
                h,
                crate::crop::CropRect::FULL,
                &mut out_gpu_path,
                w,
                h,
                &proc_cfg,
            )
            .unwrap();

        assert_eq!(out_gpu_path.len(), out_cpu_path.len());
        let max_diff = out_gpu_path
            .iter()
            .zip(out_cpu_path.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_diff, 0,
            "Direct WgpuTexture handoff should match CPU handoff bit-for-bit, max_diff={max_diff}"
        );
    }

    #[test]
    fn errors_when_imu_missing() {
        init_ffmpeg().unwrap();
        let src = test_file("wobbegong.mp4");
        let no_imu = std::env::temp_dir().join("reefshader_test_stabilize_no_imu.mp4");
        let _ = std::fs::remove_file(&no_imu);

        // Produce a valid MP4 without IMU/data tracks.
        let mut strip_cfg = crate::config::ProcessingConfig::default();
        strip_cfg.force_cpu = true;
        strip_cfg.gyroflow.enabled = false;
        strip_cfg.scaling.enabled = true;
        strip_cfg.scaling.width = Some(160);
        strip_cfg.encode.codec = Some("libx264".to_string());
        crate::process_video(&src, &no_imu, &strip_cfg).unwrap();

        let meta = probe_video(&no_imu).unwrap();
        let cfg = GyroflowConfig::default();

        let stab = Stabilizer::new(&cfg, true).unwrap();
        let err = stab
            .prepare(
                &no_imu,
                meta.duration_ms,
                meta.fps,
                meta.frame_count,
                (meta.width as usize, meta.height as usize),
                (meta.width as usize, meta.height as usize),
                &cfg,
            )
            .expect_err("prepare must fail when video has no IMU data");

        assert!(
            matches!(err, ReefShaderError::Gyroflow(_) | ReefShaderError::Message(_)),
            "expected Gyroflow/missing-IMU error, got: {err:?}"
        );

        let _ = std::fs::remove_file(&no_imu);
    }
}
