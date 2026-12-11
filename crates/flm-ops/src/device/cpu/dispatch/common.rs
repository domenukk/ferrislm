//! Shared helper functions and error constants for CPU kernel dispatches.

use gpu_compute::{buffer::BufferRef, error::DeviceError};

pub(super) const ERR_UNKNOWN_KERNEL: &str = "unknown kernel for CpuDevice";
pub(super) const ERR_INSUFFICIENT_PARAMS: &str =
    "insufficient push constant bytes for kernel parameters";
pub(super) const ERR_INSUFFICIENT_BINDINGS: &str = "insufficient bindings provided for kernel";
pub(super) const ERR_BUFFER_LENGTH_MISALIGNED: &str = "buffer length is not a multiple of 4 bytes";
pub(super) const ERR_SLICE_BOUNDS: &str = "slice bounds exceeded in dispatch";

pub(super) fn extract_params<P: bytemuck::AnyBitPattern>(params: &[u8]) -> Result<P, DeviceError> {
    let size = size_of::<P>();
    let slice = params
        .get(..size)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: format!(
                "{ERR_INSUFFICIENT_PARAMS}: expected {size} bytes, got {}",
                params.len()
            ),
        })?;
    Ok(bytemuck::pod_read_unaligned(slice))
}

pub(super) fn get_binding<'a>(
    bindings: &'a [BufferRef<'_>],
    idx: usize,
) -> Result<&'a BufferRef<'a>, DeviceError> {
    bindings
        .get(idx)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: format!(
                "{ERR_INSUFFICIENT_BINDINGS}: index {idx} >= {}",
                bindings.len()
            ),
        })
}

pub(super) fn slice_prefix<T>(slice: &[T], len: usize) -> Result<&[T], DeviceError> {
    slice
        .get(..len)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: format!(
                "{ERR_SLICE_BOUNDS}: length {} < required {len}",
                slice.len()
            ),
        })
}

pub(super) fn slice_prefix_mut<T>(slice: &mut [T], len: usize) -> Result<&mut [T], DeviceError> {
    let actual = slice.len();
    slice
        .get_mut(..len)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: format!("{ERR_SLICE_BOUNDS}: length {actual} < required {len}"),
        })
}

pub(super) fn read_f32_vec(buf_ref: &BufferRef<'_>) -> Result<Vec<f32>, DeviceError> {
    let num_bytes = usize::try_from(buf_ref.len_bytes).map_err(|e| DeviceError::Backend {
        message: format!("{e}"),
    })?;
    if num_bytes % 4 != 0 {
        return Err(DeviceError::ExecutionFailed {
            reason: format!("{ERR_BUFFER_LENGTH_MISALIGNED}: {num_bytes}"),
        });
    }
    let mut out = vec![0.0f32; num_bytes >> 2];
    buf_ref
        .buffer
        .read_bytes(buf_ref.offset_bytes, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

pub(super) fn read_u32_vec(buf_ref: &BufferRef<'_>) -> Result<Vec<u32>, DeviceError> {
    let num_bytes = usize::try_from(buf_ref.len_bytes).map_err(|e| DeviceError::Backend {
        message: format!("{e}"),
    })?;
    if num_bytes % 4 != 0 {
        return Err(DeviceError::ExecutionFailed {
            reason: format!("{ERR_BUFFER_LENGTH_MISALIGNED}: {num_bytes}"),
        });
    }
    let mut out = vec![0u32; num_bytes >> 2];
    buf_ref
        .buffer
        .read_bytes(buf_ref.offset_bytes, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

pub(super) fn write_f32_slice(buf_ref: &BufferRef<'_>, data: &[f32]) -> Result<(), DeviceError> {
    buf_ref
        .buffer
        .write_bytes(buf_ref.offset_bytes, bytemuck::cast_slice(data))
}

pub(super) fn write_u32_slice(buf_ref: &BufferRef<'_>, data: &[u32]) -> Result<(), DeviceError> {
    buf_ref
        .buffer
        .write_bytes(buf_ref.offset_bytes, bytemuck::cast_slice(data))
}

pub(super) fn read_u8_vec(buf_ref: &BufferRef<'_>) -> Result<Vec<u8>, DeviceError> {
    let num_bytes = usize::try_from(buf_ref.len_bytes).map_err(|err| DeviceError::Backend {
        message: format!("{err}"),
    })?;
    let mut out = vec![0u8; num_bytes];
    buf_ref.buffer.read_bytes(buf_ref.offset_bytes, &mut out)?;
    Ok(out)
}
