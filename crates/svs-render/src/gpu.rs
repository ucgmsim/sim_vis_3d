//! wgpu device creation: Vulkan forced on Linux, overridable with `WGPU_BACKEND`.
//! In the spike, auto-selection picked NVIDIA's GL/EGL backend, which failed with "Parent
//! device is lost".

/// The wgpu adapter in use.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GpuInfo {
    /// Adapter name, e.g. "NVIDIA GeForce RTX 2060" or "llvmpipe (LLVM ...)".
    pub adapter: String,
    /// Backend, e.g. "vulkan".
    pub backend: String,
    /// Driver name and version.
    pub driver: String,
}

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
/// residency and screenshot threads share one context.
#[derive(Debug, Clone)]
pub struct GpuContext {
    /// Instance.
    pub instance: wgpu::Instance,
    /// Adapter.
    pub adapter: wgpu::Adapter,
    /// Device (requested with the adapter's limits).
    pub device: wgpu::Device,
    /// Queue.
    pub queue: wgpu::Queue,
    /// Adapter description.
    pub info: GpuInfo,
}

impl GpuContext {
    /// Wraps an existing device (e.g. eframe's).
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

    /// The process's one headless device with the default options, created on
    /// first use and never destroyed (every call returns a clone of it).
    ///
    /// Creating and destroying several Vulkan devices concurrently in one process
    /// deadlocks on the NVIDIA driver: `vkDestroyDevice` holds the Vulkan loader's global
    /// mutex while joining a driver thread, a thread exiting meanwhile blocks in the
    /// driver's thread-local destructor on a priority-inheritance mutex, and every other
    /// device's calls through the loader (e.g. `vkSetDebugUtilsObjectNameEXT` on each
    /// `create_texture`) wait on the loader mutex for ever (watchdog backtraces of the
    /// `svs-render` render tests, `.scratch/mg3/hang/`). One shared device per process
    /// removes device destruction from the process's life entirely; `Device` and `Queue`
    /// are `Send + Sync` and each user creates its own resources. A failed creation is
    /// not cached.
    pub fn shared_headless() -> Result<Self, GpuError> {
        static SHARED: std::sync::Mutex<Option<GpuContext>> = std::sync::Mutex::new(None);
        let mut slot = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(gpu) = slot.as_ref() {
            return Ok(gpu.clone());
        }
        let gpu = Self::headless(&GpuOptions::default())?;
        *slot = Some(gpu.clone());
        Ok(gpu)
    }

    /// Tests' device: [`GpuContext::shared_headless`], its adapter name checked against
    /// `SVS_EXPECT_ADAPTER` when set.
    #[doc(hidden)]
    pub fn for_tests() -> Self {
        let gpu = Self::shared_headless().expect("headless device");
        if let Ok(want) = std::env::var("SVS_EXPECT_ADAPTER") {
            assert!(
                gpu.info.adapter.contains(&want),
                "adapter {:?} lacks {want:?}",
                gpu.info.adapter
            );
        }
        gpu
    }
}
