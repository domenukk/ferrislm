//! Strongly typed error types for device operations.

#![forbid(unsafe_code)]

use thiserror::Error;

use crate::kernel::KernelId;

/// Errors that can occur when interacting with a [`crate::ComputeDevice`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum DeviceError {
    /// Failed to allocate a buffer on the device.
    #[error("failed to allocate {size_bytes} bytes: {reason}")]
    AllocationFailed {
        /// Requested allocation size in bytes.
        size_bytes: u64,
        /// Context or backend error message.
        reason: String,
    },

    /// Buffer access is out of bounds.
    #[error("out of bounds access: offset {offset} + size {size} > buffer size {buffer_size}")]
    OutOfBounds {
        /// Requested start offset in bytes.
        offset: u64,
        /// Requested transfer size in bytes.
        size: u64,
        /// Total buffer capacity in bytes.
        buffer_size: u64,
    },

    /// Failed to compile a compute shader or kernel.
    #[error("failed to compile kernel '{id}': {reason}")]
    CompilationFailed {
        /// Kernel identifier.
        id: KernelId,
        /// Reason for failure.
        reason: String,
    },

    /// Kernel push constants or parameters exceeded maximum allowed byte size.
    #[error("params size {actual} bytes exceeds device limit {max} bytes")]
    ParamsSizeExceeded {
        /// Size of provided parameter buffer in bytes.
        actual: usize,
        /// Device limit in bytes.
        max: usize,
    },

    /// The parameter block supplied at dispatch time disagrees with the one the shader declares.
    ///
    /// This is a host/shader contract violation, not a device limit: it means a Rust `Params`
    /// struct and its WGSL counterpart have drifted apart. The kernel is named because the error
    /// otherwise gives no indication of which of the dozens of registry kernels is at fault.
    #[error(
        "kernel '{kernel}' declares a {expected} byte parameter block but {actual} bytes were supplied"
    )]
    ParamsSizeMismatch {
        /// Identifier of the kernel whose contract was violated.
        kernel: String,
        /// Size declared by the shader, in bytes.
        expected: usize,
        /// Size supplied by the caller, in bytes.
        actual: usize,
    },

    /// The number of bound buffers exceeds the device limit.
    #[error("binding count {actual} exceeds device limit {max}")]
    BindingCountExceeded {
        /// Number of bindings provided.
        actual: usize,
        /// Maximum bindings permitted.
        max: usize,
    },

    /// Alignment requirement was not satisfied.
    #[error("offset {offset} is not aligned to required alignment {required_alignment}")]
    UnalignedOffset {
        /// Requested offset in bytes.
        offset: u64,
        /// Required alignment in bytes.
        required_alignment: u64,
    },

    /// Requested feature is unsupported on this device.
    #[error("unsupported device feature: {feature}")]
    UnsupportedFeature {
        /// Name of the unsupported feature.
        feature: &'static str,
    },

    /// Requested operation is unsupported on this backend or target platform.
    #[error("unsupported device operation: {0}")]
    Unsupported(String),

    /// Dispatch grid or launch geometry is invalid (for example, a zero axis).
    #[error("invalid dispatch geometry: {reason}")]
    InvalidDispatch {
        /// Reason the dispatch geometry was rejected.
        reason: String,
    },

    /// Execution or submission failure on the device.
    #[error("device execution failed: {reason}")]
    ExecutionFailed {
        /// Reason for failure.
        reason: String,
    },

    /// The compute device was lost or disconnected.
    #[error("device lost: {reason}")]
    DeviceLost {
        /// Why the device is considered lost.
        reason: String,
    },

    /// An underlying backend driver or platform failure.
    #[error("backend error: {message}")]
    Backend {
        /// Error message from backend.
        message: String,
    },

    /// The requested backend is not available on this platform or host.
    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),

    /// A binding cannot be split into the requested row blocks.
    #[error(
        "cannot slice a binding of {element_count} elements ({size_bytes} bytes) into {rows} rows"
    )]
    InvalidBindingSlice {
        /// Number of elements the sliced binding holds.
        element_count: usize,
        /// Byte size of the sliced binding's range.
        size_bytes: u64,
        /// Number of rows the caller asked the binding to be split into.
        rows: usize,
    },

    /// Every slot of a [`crate::readback::ReadbackRing`] still backs a readback whose bytes have
    /// not been consumed, so handing out another slot would overwrite them.
    #[error("readback ring full: all {slots} slots still back unconsumed readbacks")]
    ReadbackRingFull {
        /// Number of slots in the ring.
        slots: usize,
    },

    /// Android `VmPin` budget cap exceeded when attempting `VK_EXT_external_memory_host` import (`L110.D.2`).
    #[error(
        "Android VmPin cap exceeded: requested {requested_bytes} B + current VmPin {current_vm_pin_bytes} B > cap {cap_bytes} B"
    )]
    AndroidVmPinCapExceeded {
        /// Size of the host memory range requested for import, in bytes.
        requested_bytes: u64,
        /// Current pinned virtual memory (`VmPin`) reported by `/proc/self/status`, in bytes.
        current_vm_pin_bytes: u64,
        /// Configured maximum `VmPin` cap (`MAX_ANDROID_VM_PIN_BYTES`), in bytes.
        cap_bytes: u64,
    },
}

/// Alias for [`DeviceError`] used across host-memory and Vulkan backend guard surfaces (`L110.D.2`).
pub type GpuError = DeviceError;

/// Convenience result alias for compute device operations.
pub type Result<T> = core::result::Result<T, DeviceError>;

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_KERNEL: KernelId = KernelId::new("test_kernel");
    const TEST_REASON: &str = "syntax error";

    #[test]
    fn compilation_error_formats_correctly() {
        let err = DeviceError::CompilationFailed {
            id: TEST_KERNEL,
            reason: TEST_REASON.to_owned(),
        };
        let formatted = format!("{err}");
        assert!(formatted.contains("test_kernel"));
        assert!(formatted.contains("syntax error"));
    }

    #[test]
    fn bounds_error_formats_correctly() {
        let err = DeviceError::OutOfBounds {
            offset: 100,
            size: 50,
            buffer_size: 120,
        };
        let formatted = format!("{err}");
        assert!(formatted.contains("100"));
        assert!(formatted.contains("50"));
        assert!(formatted.contains("120"));
    }
}
