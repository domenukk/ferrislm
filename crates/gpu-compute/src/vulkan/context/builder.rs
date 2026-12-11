//! Builder for configuring and constructing a Vulkan [`super::Context`].

use std::{path::PathBuf, time::Duration};

use super::{
    Context, DEFAULT_TIMEOUT,
    device::{create_instance, load_entry},
    features::Feature,
};
use crate::vulkan::Result;

/// Configures how a [`Context`] selects and initialises its GPU.
#[derive(Debug, Clone)]
pub struct ContextBuilder {
    pub(crate) app_name: String,
    pub(crate) device_index: Option<usize>,
    pub(crate) timeout: Duration,
    pub(crate) pipeline_cache_enabled: bool,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) pipeline_cache_path: Option<PathBuf>,
    #[cfg(feature = "wgsl")]
    pub(crate) prebaked_spirv_tables:
        Vec<&'static [crate::vulkan::spirv_cache::PrebakedSpirvEntry]>,
    pub(crate) shader_bundle_blake3: Option<[u8; 32]>,
    pub(crate) required_features: Feature,
    pub(crate) instance_extensions: Vec<&'static std::ffi::CStr>,
    pub(crate) device_extensions: Vec<&'static std::ffi::CStr>,
}

impl Default for ContextBuilder {
    fn default() -> Self {
        Self {
            app_name: "gpu-compute".to_owned(),
            device_index: None,
            timeout: DEFAULT_TIMEOUT,
            pipeline_cache_enabled: true,
            cache_dir: None,
            pipeline_cache_path: None,
            #[cfg(feature = "wgsl")]
            prebaked_spirv_tables: Vec::new(),
            shader_bundle_blake3: None,
            required_features: Feature::NONE,
            instance_extensions: Vec::new(),
            device_extensions: Vec::new(),
        }
    }
}

impl ContextBuilder {
    /// Sets the application name reported to the Vulkan driver and to profiling tools.
    #[must_use]
    pub fn app_name(mut self, name: impl Into<String>) -> Self {
        self.app_name = name.into();
        self
    }

    /// Selects a device by its 0-based index in the enumeration order.
    ///
    /// When unset, the highest-ranked device is chosen automatically:
    /// discrete, then integrated, then virtual, then CPU.
    #[must_use]
    pub const fn device_index(mut self, index: usize) -> Self {
        self.device_index = Some(index);
        self
    }

    /// Sets how long a dispatch may run before [`crate::vulkan::Error::Timeout`] is returned.
    ///
    /// Guards against a hung GPU blocking the calling thread forever.
    #[must_use]
    pub const fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Enables or disables disk pipeline caching.
    #[must_use]
    pub const fn enable_pipeline_cache(mut self, enabled: bool) -> Self {
        self.pipeline_cache_enabled = enabled;
        self
    }

    /// Sets the per-context root directory for both the Vulkan driver pipeline cache
    /// (`<dir>/vk_pipeline_cache.bin`, unless overridden by [`Self::pipeline_cache_path`])
    /// and the SPIR-V compilation cache (`<dir>/spirv`).
    #[must_use]
    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// Custom file path for pipeline caching.
    #[must_use]
    pub fn pipeline_cache_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.pipeline_cache_path = Some(path.into());
        self
    }

    /// Registers a sorted slice of build-time compiled [`crate::vulkan::PrebakedSpirvEntry`]
    /// binaries consulted via zero-alloc `O(log N)` binary search before disk cache lookup or
    /// Naga compilation when compiling WGSL kernels on this [`Context`].
    ///
    /// Unsorted slices are logged with a warning and ignored.
    #[cfg(feature = "wgsl")]
    #[must_use]
    pub fn prebaked_spirv(
        mut self,
        table: &'static [crate::vulkan::spirv_cache::PrebakedSpirvEntry],
    ) -> Self {
        if !table.is_empty() {
            if crate::vulkan::spirv_cache::is_prebaked_table_sorted(table) {
                self.prebaked_spirv_tables.push(table);
            } else {
                tracing::warn!(
                    entries = table.len(),
                    "ignoring unsorted prebaked SPIR-V table passed to ContextBuilder::prebaked_spirv"
                );
            }
        }
        self
    }

    /// Sets the BLAKE3 digest of the shader bundle for pipeline cache validation (`L83.G.1`).
    #[must_use]
    pub const fn shader_bundle_blake3(mut self, hash: [u8; 32]) -> Self {
        self.shader_bundle_blake3 = Some(hash);
        self
    }

    /// Requires one or more device features.
    ///
    /// If the selected device does not support any required feature,
    /// [`Self::build`] returns [`crate::vulkan::Error::UnsupportedFeature`].
    #[must_use]
    pub fn require(mut self, features: Feature) -> Self {
        self.required_features |= features;
        self
    }

    /// Requests additional Vulkan instance extensions (e.g. `VK_KHR_surface`, `VK_KHR_android_surface`).
    #[must_use]
    pub fn instance_extensions(
        mut self,
        exts: impl IntoIterator<Item = &'static std::ffi::CStr>,
    ) -> Self {
        self.instance_extensions.extend(exts);
        self
    }

    /// Requests additional Vulkan device extensions (e.g. `VK_KHR_swapchain`, `VK_ANDROID_external_memory_android_hardware_buffer`).
    #[must_use]
    pub fn device_extensions(
        mut self,
        exts: impl IntoIterator<Item = &'static std::ffi::CStr>,
    ) -> Self {
        self.device_extensions.extend(exts);
        self
    }

    /// Creates the Vulkan instance, logical device and compute queue.
    ///
    /// # Errors
    ///
    /// Returns [`crate::vulkan::Error::LoaderUnavailable`] if no Vulkan loader is installed,
    /// [`crate::vulkan::Error::NoDevice`] if the machine has no Vulkan device,
    /// [`crate::vulkan::Error::DeviceIndexOutOfRange`] if [`Self::device_index`] is out of range,
    /// [`crate::vulkan::Error::NoComputeQueue`] if the device cannot run compute work,
    /// [`crate::vulkan::Error::UnsupportedFeature`] if a required feature is unsupported, and
    /// [`crate::vulkan::Error::Vulkan`] if any Vulkan object could not be created.
    pub fn build(self) -> Result<Context> {
        let entry = load_entry()?;
        let instance = create_instance(&entry, &self.app_name, &self.instance_extensions)?;
        Context::finish(entry, instance, self)
    }
}
