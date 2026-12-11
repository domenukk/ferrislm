//! Command recording and submission for CPU execution.

use gpu_compute::{
    buffer::BufferRef,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::ComputeKernel,
    recorder::{
        CommandRecorder, INDIRECT_DISPATCH_ALIGNMENT, INDIRECT_DISPATCH_ARGS_BYTES, Stage,
        Submission,
    },
};

use crate::device::cpu::dispatch::{
    CanonicalKernel, CpuKernel, dispatch_cpu_kernel, dispatch_kernel_id,
};

const INDIRECT_ARGS_BYTE_LEN: usize = 3 * size_of::<u32>();
const ERR_COPY_LENGTH_MISMATCH: &str = "source and destination slice lengths do not match in copy";
const ERR_COPY_SRC_OVERFLOW: &str = "source slice bounds overflow in copy";
const ERR_COPY_DST_OVERFLOW: &str = "destination slice bounds overflow in copy";

/// Asynchronous submission handle representing completed CPU work.
#[derive(Debug)]
pub struct CpuSubmission;

impl Submission for CpuSubmission {
    fn wait(&mut self) -> Result<(), DeviceError> {
        Ok(())
    }

    fn is_complete(&self) -> Result<bool, DeviceError> {
        Ok(true)
    }
}

/// Command recorder executing operations directly on host CPU memory.
#[derive(Debug)]
pub struct CpuCommandRecorder {
    max_push_constant_size: usize,
    max_bindings_per_dispatch: u32,
}

impl CpuCommandRecorder {
    /// Creates a new command recorder configured with device limits.
    #[must_use]
    pub const fn new(max_push_constant_size: usize, max_bindings_per_dispatch: u32) -> Self {
        Self {
            max_push_constant_size,
            max_bindings_per_dispatch,
        }
    }
}

impl CommandRecorder for CpuCommandRecorder {
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError> {
        if params.len() > self.max_push_constant_size {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: self.max_push_constant_size,
            });
        }

        if bindings.len() > self.max_bindings_per_dispatch as usize {
            return Err(DeviceError::BindingCountExceeded {
                actual: bindings.len(),
                max: self.max_bindings_per_dispatch as usize,
            });
        }

        if let Some(cpu_kernel) = kernel.as_any().downcast_ref::<CpuKernel>() {
            return dispatch_cpu_kernel(cpu_kernel, grid, bindings, params);
        }
        let kernel_id = kernel.id();
        let canonical = CanonicalKernel::try_from(kernel_id)?;
        dispatch_kernel_id(kernel_id, canonical, grid, bindings, params)
    }

    fn dispatch_indirect(
        &mut self,
        kernel: &dyn ComputeKernel,
        bindings: &[BufferRef<'_>],
        params: &[u8],
        indirect: BufferRef<'_>,
    ) -> Result<(), DeviceError> {
        if params.len() > self.max_push_constant_size {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: self.max_push_constant_size,
            });
        }
        if bindings.len() > self.max_bindings_per_dispatch as usize {
            return Err(DeviceError::BindingCountExceeded {
                actual: bindings.len(),
                max: self.max_bindings_per_dispatch as usize,
            });
        }
        if !indirect
            .offset_bytes
            .is_multiple_of(INDIRECT_DISPATCH_ALIGNMENT)
        {
            return Err(DeviceError::UnalignedOffset {
                offset: indirect.offset_bytes,
                required_alignment: INDIRECT_DISPATCH_ALIGNMENT,
            });
        }
        let buf_size = indirect.buffer.size_bytes();
        if indirect.len_bytes < INDIRECT_DISPATCH_ARGS_BYTES {
            return Err(DeviceError::OutOfBounds {
                offset: indirect.offset_bytes,
                size: INDIRECT_DISPATCH_ARGS_BYTES,
                buffer_size: indirect.len_bytes,
            });
        }
        let end = indirect
            .offset_bytes
            .checked_add(INDIRECT_DISPATCH_ARGS_BYTES)
            .ok_or(DeviceError::OutOfBounds {
                offset: indirect.offset_bytes,
                size: INDIRECT_DISPATCH_ARGS_BYTES,
                buffer_size: buf_size,
            })?;
        if end > buf_size {
            return Err(DeviceError::OutOfBounds {
                offset: indirect.offset_bytes,
                size: INDIRECT_DISPATCH_ARGS_BYTES,
                buffer_size: buf_size,
            });
        }
        let mut raw = [0u8; INDIRECT_ARGS_BYTE_LEN];
        indirect
            .buffer
            .read_bytes(indirect.offset_bytes, &mut raw)?;
        let gx = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let gy = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let gz = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if gx == 0 || gy == 0 || gz == 0 {
            return Ok(());
        }
        self.dispatch(kernel, Dispatch::new(gx, gy, gz), bindings, params)
    }

    fn barrier(&mut self, _src: Stage, _dst: Stage) -> Result<(), DeviceError> {
        // CPU execution is synchronous and host memory is sequentially consistent;
        // barriers are valid no-ops.
        Ok(())
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        if src.len_bytes != dst.len_bytes {
            return Err(DeviceError::ExecutionFailed {
                reason: format!(
                    "{ERR_COPY_LENGTH_MISMATCH}: src {} vs dst {}",
                    src.len_bytes, dst.len_bytes
                ),
            });
        }

        let src_end =
            src.offset_bytes
                .checked_add(src.len_bytes)
                .ok_or_else(|| DeviceError::Backend {
                    message: ERR_COPY_SRC_OVERFLOW.to_owned(),
                })?;
        if src_end > src.buffer.size_bytes() {
            return Err(DeviceError::OutOfBounds {
                offset: src.offset_bytes,
                size: src.len_bytes,
                buffer_size: src.buffer.size_bytes(),
            });
        }

        let dst_end =
            dst.offset_bytes
                .checked_add(dst.len_bytes)
                .ok_or_else(|| DeviceError::Backend {
                    message: ERR_COPY_DST_OVERFLOW.to_owned(),
                })?;
        if dst_end > dst.buffer.size_bytes() {
            return Err(DeviceError::OutOfBounds {
                offset: dst.offset_bytes,
                size: dst.len_bytes,
                buffer_size: dst.buffer.size_bytes(),
            });
        }

        let len_usize = usize::try_from(src.len_bytes).map_err(|e| DeviceError::Backend {
            message: format!("{e}"),
        })?;
        let mut temp = vec![0u8; len_usize];
        src.buffer.read_bytes(src.offset_bytes, &mut temp)?;
        dst.buffer.write_bytes(dst.offset_bytes, &temp)?;
        Ok(())
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        Ok(Box::new(CpuSubmission))
    }
}

#[cfg(test)]
mod tests {
    use gpu_compute::buffer::{BufferDesc, DeviceBuffer};

    use super::*;
    use crate::device::cpu::buffer::CpuBuffer;

    #[test]
    fn test_cpu_command_recorder_copy_and_submit() {
        let mut recorder = CpuCommandRecorder::new(1024, 16);
        let desc = BufferDesc::storage(32);
        let b1 = CpuBuffer::new(&desc);
        let b2 = CpuBuffer::new(&desc);

        let data = [42u8; 8];
        b1.write_bytes(0, &data).unwrap();

        let src_ref = BufferRef::slice(&b1, 0, 8);
        let dst_ref = BufferRef::slice(&b2, 4, 8);
        recorder.copy(src_ref, dst_ref).unwrap();

        let mut sub = Box::new(recorder).submit().unwrap();
        assert!(sub.is_complete().unwrap());
        sub.wait().unwrap();

        let mut read_back = [0u8; 8];
        b2.read_bytes(4, &mut read_back).unwrap();
        assert_eq!(read_back, data);
    }
}
