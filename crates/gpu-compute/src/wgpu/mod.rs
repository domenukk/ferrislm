//! WebGPU compute backend implementing [`crate::ComputeDevice`].
//!
//! Provides a safe, WebGPU-conformant compute runtime designed for both native execution
//! and `wasm32-unknown-unknown` browser targets. Features include dynamic uniform-buffer
//! push constant emulation, bind group caching, adapter limit negotiation, and subgroup fallback paths.

#![forbid(unsafe_code)]

pub mod bind_group;
pub mod buffer;
pub mod device;
pub mod error;
pub mod kernel;
pub mod limits;
pub mod pipeline_cache;
pub mod recorder;
pub mod submission;
pub mod uniform_ring;

pub use bind_group::{BindGroupCache, BindGroupKey, MAX_CACHED_BIND_GROUPS};
pub use buffer::{
    DEFAULT_WGPU_BUFFER_LABEL, STAGING_READBACK_BUFFER_LABEL, WgpuBuffer, aligned_wgpu_buffer_size,
    lookup_live_wgpu_buffer, normalize_wgpu_buffer_label,
};
pub use device::{WgpuDevice, WgpuDeviceOptions};
pub use error::WgpuError;
pub use kernel::{WgpuKernel, WgpuKernelSourceKind};
pub use limits::{
    DEFAULT_MAX_BUFFER_SIZE, DOWNLEVEL_MAX_BIND_GROUPS, DOWNLEVEL_MAX_BUFFER_SIZE,
    MAX_EMULATED_PUSH_CONSTANT_SIZE, MIN_BUFFER_SIZE, MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP,
    MIN_COMPUTE_WORKGROUP_STORAGE_SIZE, MIN_STORAGE_BUFFER_BINDING_SIZE,
    MIN_STORAGE_BUFFERS_PER_STAGE,
};
pub use pipeline_cache::WgpuPipelineCacheKey;
pub use recorder::{
    MetalHazardTracker, PassHandleSet, ShadowBufferCache, WgpuCommandRecorder, WgpuReplayPlan,
};
pub use submission::WgpuSubmission;
pub use uniform_ring::{MAX_DISPATCHES_PER_SUBMIT, UNIFORM_RING_BUFFER_LABEL, UniformBufferRing};

pub use crate::{
    metal::{
        ENV_DISABLE_WGPU_METAL_MSL, is_wgpu_metal_msl_disabled, is_wgpu_metal_msl_disabled_with_env,
    },
    trusted_shader::{
        ENV_WGPU_TRUSTED_SHADERS, WgpuShaderBoundsPolicy, resolve_wgpu_shader_bounds_policy,
        resolve_wgpu_shader_bounds_policy_with_env,
    },
};
