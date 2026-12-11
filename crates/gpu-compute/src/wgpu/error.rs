//! Strongly typed error types for the WGPU compute backend.

use thiserror::Error;

use crate::{DeviceError, KernelId};

/// Errors produced by the WGPU compute device backend.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum WgpuError {
    /// Failed to request a suitable WGPU adapter.
    #[error("failed to find suitable WGPU adapter: {0}")]
    NoAdapterFound(String),

    /// Adapter limits do not meet the minimum required WebGPU floor.
    #[error(
        "WGPU adapter limit floor not met for '{limit}': required {required}, available {actual}"
    )]
    LimitsFloorNotMet {
        /// Name of the limit that failed the check.
        limit: &'static str,
        /// Required minimum limit value.
        required: u64,
        /// Actual limit reported by the adapter.
        actual: u64,
    },

    /// Failed to create the WGPU device or queue.
    #[error("failed to create WGPU device: {0}")]
    DeviceCreationFailed(String),

    /// Failed to allocate buffer on WGPU device.
    #[error("buffer allocation failed ({size_bytes} bytes): {reason}")]
    BufferAllocationFailed {
        /// Requested allocation size in bytes.
        size_bytes: u64,
        /// Reason for failure.
        reason: String,
    },

    /// Shader compilation or pipeline creation error.
    #[error("kernel compilation failed for '{id}': {reason}")]
    CompilationFailed {
        /// Kernel identifier.
        id: KernelId,
        /// Error message.
        reason: String,
    },

    /// Parameter payload exceeded the push constant emulation uniform buffer capacity.
    #[error("parameter payload {actual} bytes exceeds maximum uniform size {max} bytes")]
    ParamsSizeExceeded {
        /// Provided parameter size in bytes.
        actual: usize,
        /// Device capacity in bytes.
        max: usize,
    },

    /// Number of bindings exceeded device capacity.
    #[error("binding count {actual} exceeds device limit {max}")]
    BindingCountExceeded {
        /// Number of bindings requested.
        actual: usize,
        /// Maximum bindings permitted.
        max: usize,
    },

    /// Buffer access is out of bounds.
    #[error("out of bounds access: offset {offset} + size {size} > buffer size {buffer_size}")]
    OutOfBounds {
        /// Requested start offset.
        offset: u64,
        /// Requested slice length.
        size: u64,
        /// Buffer capacity.
        buffer_size: u64,
    },

    /// Buffer read-back or mapping failure.
    #[error("buffer readback error: {0}")]
    ReadbackFailed(String),

    /// Device execution or poll failure.
    #[error("device execution failed: {0}")]
    ExecutionFailed(String),

    /// Synchronous initialization is unsupported on wasm32.
    #[error("synchronous initialization is unsupported on wasm32; use WgpuDevice::new_async")]
    SyncInitUnsupportedOnWasm,

    /// Generic backend error.
    #[error("wgpu backend error: {0}")]
    Backend(String),
}

impl From<WgpuError> for DeviceError {
    fn from(err: WgpuError) -> Self {
        match err {
            WgpuError::BufferAllocationFailed { size_bytes, reason } => {
                Self::AllocationFailed { size_bytes, reason }
            }
            WgpuError::CompilationFailed { id, reason } => Self::CompilationFailed { id, reason },
            WgpuError::ParamsSizeExceeded { actual, max } => {
                Self::ParamsSizeExceeded { actual, max }
            }
            WgpuError::BindingCountExceeded { actual, max } => {
                Self::BindingCountExceeded { actual, max }
            }
            WgpuError::OutOfBounds {
                offset,
                size,
                buffer_size,
            } => Self::OutOfBounds {
                offset,
                size,
                buffer_size,
            },
            WgpuError::ExecutionFailed(reason) => Self::ExecutionFailed { reason },
            other => Self::Backend {
                message: other.to_string(),
            },
        }
    }
}
