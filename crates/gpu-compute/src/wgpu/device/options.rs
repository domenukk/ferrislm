//! Configuration options for initializing a [`super::WgpuDevice`].

use crate::trusted_shader::WgpuShaderBoundsPolicy;

/// Configuration options for configuring and initializing a [`super::WgpuDevice`].
#[derive(Debug, Clone, Default)]
pub struct WgpuDeviceOptions {
    /// Force strict WebGPU downlevel limits (e.g. 8 storage buffers, 128 MB max binding size, 256 invocations).
    pub force_downlevel_limits: bool,
    /// Force disable subgroup extensions even if the underlying hardware supports them.
    pub force_disable_subgroups: bool,
    /// Power preference hint for adapter selection.
    pub power_preference: Option<::wgpu::PowerPreference>,
    /// Programmatic shader runtime bounds-check policy (`Checked` by default; `L192.B`).
    ///
    /// Resolved through [`crate::trusted_shader::resolve_wgpu_shader_bounds_policy`] during device creation so
    /// `GPU_COMPUTE_WGPU_TRUSTED_SHADERS=0|false` overrides `Trusted` back to `Checked`,
    /// `GPU_COMPUTE_WGPU_TRUSTED_SHADERS=1|true` forces `Trusted` on native, and `wasm32`
    /// always enforces [`WgpuShaderBoundsPolicy::Checked`].
    pub shader_bounds_policy: WgpuShaderBoundsPolicy,
    /// Optional explicit on-disk file path for the persistent `wgpu::PipelineCache` (`L169.B.3`).
    #[cfg(not(target_arch = "wasm32"))]
    pub pipeline_cache_path: Option<std::path::PathBuf>,
    /// Optional base directory for `wgpu` persistent cache artifacts (`L184.E`).
    ///
    /// When [`Self::pipeline_cache_path`] is `None`, the pipeline cache defaults to
    /// `<cache_dir>/wgpu_pipeline_cache_<vendor>_<device>_<driver>[_trusted].bin`.
    #[cfg(not(target_arch = "wasm32"))]
    pub cache_dir: Option<std::path::PathBuf>,
    /// Opt-in flag to compile audited first-party WGSL shaders without Naga's runtime bounds
    /// checks and loop-bounding polyfills, matching Vulkan execution (`L188.M`).
    ///
    /// Defaults to `false` (checked). Can always be overridden via
    /// `GPU_COMPUTE_WGPU_TRUSTED_SHADERS=0` or `1`.
    #[cfg(not(target_arch = "wasm32"))]
    pub trusted_shaders: bool,
}

impl WgpuDeviceOptions {
    /// Sets the programmatic [`WgpuShaderBoundsPolicy`] for shaders compiled by this device (`L192.B`).
    #[must_use]
    pub const fn with_shader_bounds_policy(mut self, policy: WgpuShaderBoundsPolicy) -> Self {
        self.shader_bounds_policy = policy;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.trusted_shaders = policy.is_trusted();
        }
        self
    }

    /// Returns the configured programmatic [`WgpuShaderBoundsPolicy`] (`L192.B`).
    #[must_use]
    pub const fn shader_bounds_policy(&self) -> WgpuShaderBoundsPolicy {
        self.shader_bounds_policy
    }

    /// Overrides the base directory used for the default persistent `wgpu::PipelineCache` path.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn cache_dir(mut self, dir: impl Into<std::path::PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// Enables or disables unchecked first-party shader compilation on native `wgpu` (`L188.M`).
    #[must_use]
    pub const fn with_trusted_shaders(mut self, enabled: bool) -> Self {
        self.shader_bounds_policy = if enabled {
            WgpuShaderBoundsPolicy::Trusted
        } else {
            WgpuShaderBoundsPolicy::Checked
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.trusted_shaders = enabled;
        }
        self
    }
}
