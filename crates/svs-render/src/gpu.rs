//! wgpu device creation (§10.2): Vulkan forced on Linux, overridable with `WGPU_BACKEND`.
//! In the spike, auto-selection picked NVIDIA's GL/EGL backend, which failed with "Parent
//! device is lost".

use svs_session::GpuInfo;

/// Errors creating a device.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No adapter on the requested backends.
    #[error("no wgpu adapter on {backends:?}: {message}")]
    NoAdapter {
        /// Backends searched.
        backends: wgpu::Backends,
        /// wgpu's message.
        message: String,
    },
    /// The adapter refused the device.
    #[error("request_device failed: {0}")]
    Device(String),
}

/// How to pick an adapter.
#[derive(Debug, Clone)]
pub struct GpuOptions {
    /// Backends; `WGPU_BACKEND` in the environment overrides (default Vulkan).
    pub backends: wgpu::Backends,
    /// Power preference.
    pub power: wgpu::PowerPreference,
}

impl Default for GpuOptions {
    fn default() -> Self {
        GpuOptions {
            backends: wgpu::Backends::VULKAN,
            power: wgpu::PowerPreference::HighPerformance,
        }
    }
}

/// The shared device: `Device` and `Queue` are `Send + Sync` (wgpu 30), so the GUI,
/// residency and screenshot threads share one context (§10.2).
#[derive(Debug, Clone)]
pub struct GpuContext {
    /// Instance.
    pub instance: wgpu::Instance,
    /// Adapter.
    pub adapter: wgpu::Adapter,
    /// Device (requested with the adapter's limits, §15.5).
    pub device: wgpu::Device,
    /// Queue.
    pub queue: wgpu::Queue,
    /// Adapter description for `Status.gpu` and `/health`.
    pub info: GpuInfo,
}

impl GpuContext {
    /// Wraps an existing device (e.g. eframe's, PROVISIONAL R1 fallback).
    pub fn from_parts(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Self {
        let i = adapter.get_info();
        let info = GpuInfo {
            adapter: i.name.clone(),
            backend: i.backend.to_string(),
            driver: format!("{} {}", i.driver, i.driver_info).trim().to_string(),
        };
        GpuContext { instance, adapter, device, queue, info }
    }

    /// A headless device (no surface): the engine's screenshot path, `svs serve`, tests.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn headless(opts: &GpuOptions) -> Result<Self, GpuError> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        if std::env::var_os("WGPU_BACKEND").is_none() {
            desc.backends = opts.backends;
        }
        let backends = desc.backends;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: opts.power,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .map_err(|e| GpuError::NoAdapter { backends, message: e.to_string() })?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("svs"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| GpuError::Device(e.to_string()))?;
        Ok(Self::from_parts(instance, adapter, device, queue))
    }
}
