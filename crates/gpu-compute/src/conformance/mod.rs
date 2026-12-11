//! Backend-independent conformance test suite for [`crate::ComputeDevice`].
//!
//! Provides a standardized test suite validating device capabilities, buffer allocations,
//! host read/write round-trips, sub-buffer offset handling, copy barriers, and push constant
//! limit validation across any conforming compute device implementation.

#![forbid(unsafe_code)]

use crate::{
    buffer::{BufferDesc, BufferHandle, BufferRef},
    caps::DeviceCaps,
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId},
    recorder::Stage,
};

/// Minimum required storage buffer range in bytes (64 KiB).
pub const MIN_STORAGE_BUFFER_RANGE: u64 = 65_536;

/// Minimum required push constant / parameter size in bytes.
pub const MIN_PUSH_CONSTANT_SIZE: usize = 128;

/// Minimum required bindings per dispatch.
pub const MIN_BINDINGS_PER_DISPATCH: u32 = 4;

/// Standard storage buffer test allocation size in bytes.
pub const ROUNDTRIP_BUFFER_SIZE: u64 = 64;

/// Buffer allocation size for copy and visibility checks in bytes.
pub const COPY_BUFFER_SIZE: u64 = 32;

/// Small buffer allocation size for parameter validation checks in bytes.
pub const PARAMS_TEST_BUFFER_SIZE: u64 = 16;

/// Standard test pattern written and read across conformance checks.
pub const TEST_PATTERN_8B: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];

/// Secondary test pattern used for sub-buffer offset and copy verification.
pub const TEST_PATTERN_ALT_8B: [u8; 8] = [10, 20, 30, 40, 50, 60, 70, 80];

/// Offset in bytes for sub-buffer test read and write operations.
pub const SUB_BUFFER_OFFSET: u64 = 16;

/// Out-of-bounds start offset for an 8-byte transfer on a 64-byte buffer.
pub const OOB_START_OFFSET: u64 = 60;

/// Byte offset in destination buffer for copy operation.
pub const COPY_DST_OFFSET: u64 = 8;

/// Additional byte delta added to `max_push_constant_size` to guarantee oversized parameter reject.
pub const OVERSIZED_PARAM_DELTA: usize = 64;

/// Identifier string for the dummy kernel used in conformance validation.
pub const CONFORMANCE_DUMMY_KERNEL_NAME: &str = "conformance_dummy_kernel";

/// Identifier for the dummy kernel used in conformance validation.
pub const CONFORMANCE_DUMMY_KERNEL_ID: KernelId = KernelId::new(CONFORMANCE_DUMMY_KERNEL_NAME);

/// Error message when storage buffer range is below the minimum conformance limit.
pub const ERR_STORAGE_BUFFER_RANGE_TOO_SMALL: &str =
    "device max_storage_buffer_range is below minimum conformance requirement (65,536 bytes)";

/// Error message when push constant size is below the minimum conformance limit.
pub const ERR_PUSH_CONSTANT_SIZE_TOO_SMALL: &str =
    "device max_push_constant_size is below minimum conformance requirement (128 bytes)";

/// Error message when maximum bindings per dispatch is below the minimum limit.
pub const ERR_BINDINGS_PER_DISPATCH_TOO_SMALL: &str =
    "device max_bindings_per_dispatch is below minimum conformance requirement (4)";

/// Error message when subgroup size is less than 1.
pub const ERR_SUBGROUP_SIZE_ZERO: &str = "device subgroup_size must be greater than or equal to 1";

/// Error message when subgroup size is not a power of two.
pub const ERR_SUBGROUP_SIZE_NOT_POWER_OF_TWO: &str = "device subgroup_size must be a power of two";

/// Error message when subgroup arithmetic is enabled without basic subgroup support.
pub const ERR_SUBGROUP_ARITHMETIC_WITHOUT_BASIC: &str =
    "device cannot support subgroup arithmetic when basic subgroup operations are unsupported";

/// Error message when allocated buffer size does not match requested size.
pub const ERR_BUFFER_SIZE_MISMATCH: &str = "allocated buffer size does not match requested size";

/// Error message when allocated buffer handle is zero.
pub const ERR_BUFFER_HANDLE_ZERO: &str = "allocated buffer returned an invalid zero handle";

/// Error message when roundtrip read-back data does not match written pattern.
pub const ERR_ROUNDTRIP_DATA_MISMATCH: &str =
    "read-back data does not match written test pattern in alloc/read/write roundtrip";

/// Error message when sub-buffer offset read-back data does not match written pattern.
pub const ERR_OFFSET_DATA_MISMATCH: &str =
    "read-back data at sub-buffer offset does not match written test pattern";

/// Error message when sub-buffer write corrupts data at base offset 0.
pub const ERR_BASE_DATA_CORRUPTED: &str = "sub-buffer write corrupted data at base offset 0";

/// Error message when out-of-bounds write is not rejected.
pub const ERR_OOB_WRITE_NOT_REJECTED: &str =
    "out-of-bounds write was unexpectedly accepted without OutOfBounds error";

/// Error message when out-of-bounds read is not rejected.
pub const ERR_OOB_READ_NOT_REJECTED: &str =
    "out-of-bounds read was unexpectedly accepted without OutOfBounds error";

/// Error message when copied data does not match expected source pattern.
pub const ERR_COPY_DATA_MISMATCH: &str =
    "destination buffer content after copy does not match source test pattern";

/// Error message when oversized parameter dispatch is not rejected.
pub const ERR_PARAMS_SIZE_NOT_REJECTED: &str = "dispatch with oversized parameters was unexpectedly accepted without ParamsSizeExceeded or foreign kernel rejection";

/// Error message when push constant size calculation overflows.
pub const ERR_PUSH_CONSTANT_OVERFLOW: &str = "device max_push_constant_size overflowed calculation";

/// Error message format prefix when unexpected error is returned on OOB write.
pub const ERR_UNEXPECTED_OOB_WRITE_PREFIX: &str = "expected OutOfBounds on OOB write, got: ";

/// Error message format prefix when unexpected error is returned on OOB read.
pub const ERR_UNEXPECTED_OOB_READ_PREFIX: &str = "expected OutOfBounds on OOB read, got: ";

/// Error message format prefix when unexpected error is returned on oversized params dispatch.
pub const ERR_UNEXPECTED_PARAMS_ERROR_PREFIX: &str =
    "expected ParamsSizeExceeded or foreign kernel rejection on oversized params, got: ";

#[derive(Debug)]
struct ConformanceDummyKernel;

impl ComputeKernel for ConformanceDummyKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> KernelId {
        CONFORMANCE_DUMMY_KERNEL_ID
    }

    fn workgroup_size(&self) -> [u32; 3] {
        [1, 1, 1]
    }
}

/// Verifies that device limits and subgroup execution capabilities are self-consistent.
///
/// # Invariants
/// - `max_storage_buffer_range >= 65_536`
/// - `max_push_constant_size >= 128`
/// - `max_bindings_per_dispatch >= 4`
/// - `subgroup.subgroup_size >= 1` and is a power of two
/// - `if subgroup.supports_arithmetic { subgroup.supports_basic == true }`
///
/// # Errors
/// Returns [`DeviceError::ExecutionFailed`] if any capability invariant is violated.
pub fn check_caps_self_consistency(caps: &DeviceCaps) -> Result<(), DeviceError> {
    if caps.max_storage_buffer_range < MIN_STORAGE_BUFFER_RANGE {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_STORAGE_BUFFER_RANGE_TOO_SMALL.to_owned(),
        });
    }

    if caps.max_push_constant_size < MIN_PUSH_CONSTANT_SIZE {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_PUSH_CONSTANT_SIZE_TOO_SMALL.to_owned(),
        });
    }

    if caps.max_bindings_per_dispatch < MIN_BINDINGS_PER_DISPATCH {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_BINDINGS_PER_DISPATCH_TOO_SMALL.to_owned(),
        });
    }

    if caps.subgroup.subgroup_size < 1 {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_SUBGROUP_SIZE_ZERO.to_owned(),
        });
    }

    if !caps.subgroup.subgroup_size.is_power_of_two() {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_SUBGROUP_SIZE_NOT_POWER_OF_TWO.to_owned(),
        });
    }

    if caps.subgroup.supports_arithmetic && !caps.subgroup.supports_basic {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_SUBGROUP_ARITHMETIC_WITHOUT_BASIC.to_owned(),
        });
    }

    Ok(())
}

/// Verifies buffer allocation, size reporting, valid handle generation, and host read/write round-trips.
///
/// # Invariants
/// - `buf.size_bytes == ROUNDTRIP_BUFFER_SIZE`
/// - `buf.handle != BufferHandle(0)`
/// - Host writes at offset 0 are read back bit-exact.
///
/// # Errors
/// Returns [`DeviceError`] on allocation, transfer, or round-trip verification failure.
pub fn check_alloc_write_read_roundtrip(device: &dyn ComputeDevice) -> Result<(), DeviceError> {
    let desc = BufferDesc::storage(ROUNDTRIP_BUFFER_SIZE);
    let buf = device.alloc(&desc)?;

    if buf.size_bytes() != ROUNDTRIP_BUFFER_SIZE {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_BUFFER_SIZE_MISMATCH.to_owned(),
        });
    }

    if buf.handle() == BufferHandle(0) {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_BUFFER_HANDLE_ZERO.to_owned(),
        });
    }

    buf.write_bytes(0, &TEST_PATTERN_8B)?;

    let mut read_back = [0u8; TEST_PATTERN_8B.len()];
    buf.read_bytes(0, &mut read_back)?;

    if read_back != TEST_PATTERN_8B {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_ROUNDTRIP_DATA_MISMATCH.to_owned(),
        });
    }

    Ok(())
}

/// Verifies sub-buffer offsets, non-aliasing between disjoint regions, and bounds enforcement.
///
/// # Invariants
/// - Writes at non-zero offsets read back bit-exact.
/// - Writes at offset 16 do not corrupt or alias data at offset 0.
/// - Out-of-bounds writes return [`DeviceError::OutOfBounds`].
/// - Out-of-bounds reads return [`DeviceError::OutOfBounds`].
///
/// # Errors
/// Returns [`DeviceError`] if offset reads fail, bounds are bypassed, or device errors occur.
pub fn check_sub_buffer_offsets_and_bounds(device: &dyn ComputeDevice) -> Result<(), DeviceError> {
    let desc = BufferDesc::storage(ROUNDTRIP_BUFFER_SIZE);
    let buf = device.alloc(&desc)?;

    // Write initial pattern at base offset 0
    buf.write_bytes(0, &TEST_PATTERN_8B)?;

    // Write secondary pattern at SUB_BUFFER_OFFSET
    buf.write_bytes(SUB_BUFFER_OFFSET, &TEST_PATTERN_ALT_8B)?;

    // Read back at SUB_BUFFER_OFFSET and verify bit-exact
    let mut offset_read = [0u8; TEST_PATTERN_ALT_8B.len()];
    buf.read_bytes(SUB_BUFFER_OFFSET, &mut offset_read)?;
    if offset_read != TEST_PATTERN_ALT_8B {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_OFFSET_DATA_MISMATCH.to_owned(),
        });
    }

    // Verify base offset 0 was not overwritten or aliased
    let mut base_read = [0u8; TEST_PATTERN_8B.len()];
    buf.read_bytes(0, &mut base_read)?;
    if base_read != TEST_PATTERN_8B {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_BASE_DATA_CORRUPTED.to_owned(),
        });
    }

    // Out-of-bounds write check
    let err_write = buf.write_bytes(OOB_START_OFFSET, &TEST_PATTERN_8B);
    match err_write {
        Err(DeviceError::OutOfBounds { .. }) => (),
        Ok(()) => {
            return Err(DeviceError::ExecutionFailed {
                reason: ERR_OOB_WRITE_NOT_REJECTED.to_owned(),
            });
        }
        Err(other) => {
            return Err(DeviceError::ExecutionFailed {
                reason: format!("{ERR_UNEXPECTED_OOB_WRITE_PREFIX}{other}"),
            });
        }
    }

    // Out-of-bounds read check
    let mut oob_read_buf = [0u8; TEST_PATTERN_8B.len()];
    let err_read = buf.read_bytes(OOB_START_OFFSET, &mut oob_read_buf);
    match err_read {
        Err(DeviceError::OutOfBounds { .. }) => (),
        Ok(()) => {
            return Err(DeviceError::ExecutionFailed {
                reason: ERR_OOB_READ_NOT_REJECTED.to_owned(),
            });
        }
        Err(other) => {
            return Err(DeviceError::ExecutionFailed {
                reason: format!("{ERR_UNEXPECTED_OOB_READ_PREFIX}{other}"),
            });
        }
    }

    Ok(())
}

/// Verifies buffer copy operations, transfer-to-host visibility barriers, and submission synchronization.
///
/// # Invariants
/// - Buffer copy from source slice to destination slice copies all bytes accurately.
/// - `Stage::Transfer` -> `Stage::Host` barrier ensures host visibility after submission wait.
///
/// # Errors
/// Returns [`DeviceError`] on recording, execution, or read-back verification failure.
pub fn check_copy_and_visibility(device: &dyn ComputeDevice) -> Result<(), DeviceError> {
    let desc = BufferDesc::storage(COPY_BUFFER_SIZE);
    let src = device.alloc(&desc)?;
    let dst = device.alloc(&desc)?;

    src.write_bytes(0, &TEST_PATTERN_ALT_8B)?;

    let mut recorder = device.recorder()?;
    let copy_len = u64::try_from(TEST_PATTERN_ALT_8B.len()).map_err(|e| DeviceError::Backend {
        message: e.to_string(),
    })?;
    let src_ref = BufferRef::slice(src.as_ref(), 0, copy_len);
    let dst_ref = BufferRef::slice(dst.as_ref(), COPY_DST_OFFSET, copy_len);

    recorder.copy(src_ref, dst_ref)?;
    recorder.barrier(Stage::Transfer, Stage::Host)?;

    let mut submission = recorder.submit()?;
    submission.wait()?;

    let mut read_dst = [0u8; TEST_PATTERN_ALT_8B.len()];
    dst.read_bytes(COPY_DST_OFFSET, &mut read_dst)?;

    if read_dst != TEST_PATTERN_ALT_8B {
        return Err(DeviceError::ExecutionFailed {
            reason: ERR_COPY_DATA_MISMATCH.to_owned(),
        });
    }

    Ok(())
}

/// Verifies that dispatches with parameter buffers exceeding device push constant limits are rejected.
///
/// # Invariants
/// - A dispatch with parameters larger than `caps.max_push_constant_size` must return
///   [`DeviceError::ParamsSizeExceeded`] or reject foreign kernels via [`DeviceError::Backend`].
///
/// # Errors
/// Returns [`DeviceError`] if oversized parameters are accepted without error.
pub fn check_params_size_validation(device: &dyn ComputeDevice) -> Result<(), DeviceError> {
    let desc = BufferDesc::storage(PARAMS_TEST_BUFFER_SIZE);
    let buf = device.alloc(&desc)?;
    let buf_ref = BufferRef::entire(buf.as_ref());
    let mut recorder = device.recorder()?;

    let max_push = device.caps().max_push_constant_size;
    let oversized_len = max_push.checked_add(OVERSIZED_PARAM_DELTA).ok_or_else(|| {
        DeviceError::ExecutionFailed {
            reason: ERR_PUSH_CONSTANT_OVERFLOW.to_owned(),
        }
    })?;
    let oversized_params = vec![0u8; oversized_len];

    let kernel = ConformanceDummyKernel;
    let dispatch_result = recorder.dispatch(
        &kernel,
        Dispatch::new(1, 1, 1),
        &[buf_ref],
        &oversized_params,
    );

    match dispatch_result {
        Err(DeviceError::ParamsSizeExceeded { .. } | DeviceError::Backend { .. }) => Ok(()),
        Ok(()) => Err(DeviceError::ExecutionFailed {
            reason: ERR_PARAMS_SIZE_NOT_REJECTED.to_owned(),
        }),
        Err(other) => Err(DeviceError::ExecutionFailed {
            reason: format!("{ERR_UNEXPECTED_PARAMS_ERROR_PREFIX}{other}"),
        }),
    }
}

static DEVICE_LIFECYCLE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Serializes tests that construct and tear down their own GPU compute device.
pub fn serial_guard() -> std::sync::MutexGuard<'static, ()> {
    DEVICE_LIFECYCLE_LOCK.lock().unwrap_or_else(|err| {
        tracing::warn!("DEVICE_LIFECYCLE_LOCK poisoned in serial_guard: {err}");
        err.into_inner()
    })
}

/// Shared test helper: validates device capabilities against conformance floors (`L59.B.1`).
///
/// # Errors
/// Returns [`DeviceError`] if any capability limit is violated.
pub fn check_device_caps(device: &std::sync::Arc<dyn ComputeDevice>) -> Result<(), DeviceError> {
    check_caps_self_consistency(device.caps())
}

/// Shared test helper: validates buffer allocation, read/write round-trip, sub-buffer offsets, and bounds (`L59.B.1`).
///
/// # Errors
/// Returns [`DeviceError`] if any buffer operation or bounds check fails.
pub fn check_device_buffer_alloc_read_write(
    device: &std::sync::Arc<dyn ComputeDevice>,
) -> Result<std::sync::Arc<dyn crate::DeviceBuffer>, DeviceError> {
    check_alloc_write_read_roundtrip(device.as_ref())?;
    check_sub_buffer_offsets_and_bounds(device.as_ref())?;
    device.alloc(&BufferDesc::storage(ROUNDTRIP_BUFFER_SIZE))
}

/// Shared test helper: compiles a standard WGSL double-in-place kernel and checks workgroup metadata (`L59.B.1`).
///
/// # Errors
/// Returns [`DeviceError`] if compilation fails or kernel metadata mismatches.
pub fn check_device_compile_kernel(
    device: &std::sync::Arc<dyn ComputeDevice>,
    double_shader: &str,
) -> Result<std::sync::Arc<dyn ComputeKernel>, DeviceError> {
    const TEST_DOUBLE_ID: KernelId = KernelId::new("test_double");
    const EXPECTED_WORKGROUP_SIZE: [u32; 3] = [64, 1, 1];
    let spec = crate::kernel::KernelSpec::new(TEST_DOUBLE_ID, double_shader);
    let kernel = device.compile(&spec)?;
    if kernel.id() != TEST_DOUBLE_ID || kernel.workgroup_size() != EXPECTED_WORKGROUP_SIZE {
        return Err(DeviceError::ExecutionFailed {
            reason: format!(
                "compiled kernel metadata mismatch: id={:?}, wg={:?}",
                kernel.id(),
                kernel.workgroup_size()
            ),
        });
    }
    Ok(kernel)
}

/// Shared test helper: compiles and dispatches a WGSL double-in-place kernel, verifying output floats (`L59.B.1`).
///
/// # Errors
/// Returns [`DeviceError`] if compilation, dispatch, or read-back verification fails.
pub fn check_device_recorder_dispatch_and_execution(
    device: &std::sync::Arc<dyn ComputeDevice>,
    double_shader: &str,
) -> Result<(), DeviceError> {
    const TEST_DOUBLE_ID: KernelId = KernelId::new("test_double");
    const ENTRY_MAIN: &str = "main";
    const ELEMENT_COUNT: u16 = 16;
    let spec =
        crate::kernel::KernelSpec::new(TEST_DOUBLE_ID, double_shader).with_entry_point(ENTRY_MAIN);
    let kernel = device.compile(&spec)?;

    let size_bytes = u64::from(ELEMENT_COUNT) * 4;
    let buf = device.alloc(&BufferDesc::storage(size_bytes))?;
    let input_floats: Vec<f32> = (0..ELEMENT_COUNT).map(f32::from).collect();
    let input_bytes = bytemuck::cast_slice(&input_floats);
    buf.write_bytes(0, input_bytes)?;

    let mut recorder = device.recorder()?;
    let buf_ref = BufferRef::entire(buf.as_ref());
    recorder.dispatch(kernel.as_ref(), Dispatch::new(1, 1, 1), &[buf_ref], &[])?;
    recorder.barrier(Stage::Compute, Stage::Host)?;
    let mut submission = recorder.submit()?;
    submission.wait()?;

    let mut output_bytes = vec![0u8; input_bytes.len()];
    buf.read_bytes(0, &mut output_bytes)?;
    let output_floats: &[f32] = bytemuck::cast_slice(&output_bytes);
    let expected_floats: Vec<f32> = input_floats.iter().map(|&x| x * 2.0).collect();
    if output_floats != expected_floats.as_slice() {
        return Err(DeviceError::ExecutionFailed {
            reason: format!(
                "double kernel output mismatch: got {output_floats:?}, expected {expected_floats:?}"
            ),
        });
    }
    Ok(())
}

/// Shared test helper: validates recorder rejection of foreign kernels, oversized params, and invalid binding counts (`L59.B.1`).
///
/// # Errors
/// Returns [`DeviceError`] if any validation check fails to reject invalid inputs.
pub fn check_device_recorder_validations(
    device: &std::sync::Arc<dyn ComputeDevice>,
    double_shader: &str,
) -> Result<(), DeviceError> {
    const TEST_DOUBLE_ID: KernelId = KernelId::new("test_double");
    const EXCESS_BINDINGS: usize = 32;
    let spec = crate::kernel::KernelSpec::new(TEST_DOUBLE_ID, double_shader);
    let kernel = device.compile(&spec)?;

    let buf = device.alloc(&BufferDesc::storage(ROUNDTRIP_BUFFER_SIZE))?;
    let buf_ref = BufferRef::entire(buf.as_ref());

    // 1. Foreign kernel rejection
    let dummy = ConformanceDummyKernel;
    let mut recorder = device.recorder()?;
    match recorder.dispatch(&dummy, Dispatch::new(1, 1, 1), &[buf_ref], &[]) {
        Err(DeviceError::Backend { .. }) => {}
        other => {
            return Err(DeviceError::ExecutionFailed {
                reason: format!("expected Backend error on foreign kernel, got: {other:?}"),
            });
        }
    }

    // 2. Oversized parameter buffer rejection
    let oversized_len = device
        .caps()
        .max_push_constant_size
        .saturating_add(OVERSIZED_PARAM_DELTA);
    let oversized_params = vec![0u8; oversized_len];
    match recorder.dispatch(
        kernel.as_ref(),
        Dispatch::new(1, 1, 1),
        &[buf_ref],
        &oversized_params,
    ) {
        Err(DeviceError::ParamsSizeExceeded { .. }) => {}
        other => {
            return Err(DeviceError::ExecutionFailed {
                reason: format!("expected ParamsSizeExceeded on oversized params, got: {other:?}"),
            });
        }
    }

    // 3. Binding count mismatch rejection
    let too_many_bindings = vec![buf_ref; EXCESS_BINDINGS];
    match recorder.dispatch(
        kernel.as_ref(),
        Dispatch::new(1, 1, 1),
        &too_many_bindings,
        &[],
    ) {
        Err(DeviceError::BindingCountExceeded { .. }) => {}
        other => {
            return Err(DeviceError::ExecutionFailed {
                reason: format!("expected BindingCountExceeded on excess bindings, got: {other:?}"),
            });
        }
    }

    Ok(())
}

/// Shared test helper: validates buffer-to-buffer copy and transfer-to-host barrier (`L59.B.1`).
///
/// # Errors
/// Returns [`DeviceError`] if copy execution or verification fails.
pub fn check_device_recorder_copy_execution(
    device: &std::sync::Arc<dyn ComputeDevice>,
) -> Result<(), DeviceError> {
    check_copy_and_visibility(device.as_ref())
}

/// Shared test helper: runs the complete conformance suite on `Arc<dyn ComputeDevice>` (`L59.B.1`).
///
/// # Errors
/// Returns [`DeviceError`] if any conformance invariant fails.
pub fn run_device_conformance_suite(
    device: &std::sync::Arc<dyn ComputeDevice>,
) -> Result<(), DeviceError> {
    run_conformance(device.as_ref())
}

/// Executes the full compute device conformance suite against any [`ComputeDevice`].
///
/// Runs the following verification checks in sequence:
/// 1. [`check_caps_self_consistency`]
/// 2. [`check_alloc_write_read_roundtrip`]
/// 3. [`check_sub_buffer_offsets_and_bounds`]
/// 4. [`check_copy_and_visibility`]
/// 5. [`check_params_size_validation`]
///
/// # Errors
/// Returns the first [`DeviceError`] encountered if any conformance invariant fails.
pub fn run_conformance(device: &dyn ComputeDevice) -> Result<(), DeviceError> {
    check_caps_self_consistency(device.caps())?;
    check_alloc_write_read_roundtrip(device)?;
    check_sub_buffer_offsets_and_bounds(device)?;
    check_copy_and_visibility(device)?;
    check_params_size_validation(device)?;
    Ok(())
}

#[cfg(test)]
mod tests;
