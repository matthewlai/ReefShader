use std::sync::Mutex;

use crate::error::{ReefShaderError, Result};

static SHARED_GPU: Mutex<Option<GpuContext>> = Mutex::new(None);

/// Human-readable description of the active `wgpu` adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub is_software_fallback: bool,
}

impl GpuAdapterInfo {
    pub fn display_label(&self) -> String {
        if self.is_software_fallback {
            format!("{} ({}, Software Fallback)", self.name, self.backend)
        } else {
            format!("{} ({})", self.name, self.backend)
        }
    }
}

/// Shared wgpu GPU context used by ReefShader's color-correction compute shaders
/// (and later shared directly with egui).
#[derive(Clone)]
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub is_software_fallback: bool,
}

impl GpuContext {
    /// Returns a handle to the process-wide shared `wgpu` device, initializing it
    /// once on first use. Sharing a single `Instance`/`Device` avoids redundant
    /// adapter enumeration and prevents concurrent DX12/WARP device creation and
    /// teardown races (notably `STATUS_ACCESS_VIOLATION` on Windows CI).
    pub fn new() -> Result<Self> {
        let mut guard = SHARED_GPU.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ctx) = guard.as_ref() {
            return Ok(ctx.clone());
        }
        let ctx = pollster::block_on(Self::new_async())?;
        *guard = Some(ctx.clone());
        Ok(ctx)
    }

    pub fn adapter_info(&self) -> GpuAdapterInfo {
        let info = self.adapter.get_info();
        GpuAdapterInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            is_software_fallback: self.is_software_fallback
                || info.device_type == wgpu::DeviceType::Cpu,
        }
    }

    pub async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let (adapter, used_fallback) = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
        {
            Ok(a) => (a, false),
            Err(_) => {
                log::warn!("No hardware wgpu adapter found; falling back to software adapter");
                let a = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        force_fallback_adapter: true,
                        ..Default::default()
                    })
                    .await
                    .map_err(|_| ReefShaderError::NoGpuAdapter)?;
                (a, true)
            }
        };

        let info = adapter.get_info();
        let is_software_fallback = used_fallback || info.device_type == wgpu::DeviceType::Cpu;
        log::info!(
            "Using wgpu adapter: {} ({:?}, {:?})",
            info.name,
            info.device_type,
            info.backend
        );

        let adapter_limits = adapter.limits();
        let mut limits = wgpu::Limits::default().using_resolution(adapter_limits.clone());
        limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter_limits.max_buffer_size;

        let optional_features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("reefshader-device"),
                required_features: optional_features,
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                ..Default::default()
            })
            .await?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            is_software_fallback,
        })
    }
}
