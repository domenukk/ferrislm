//! Command recording, submission handles, and execution barrier stages.

#![forbid(unsafe_code)]

use core::{any::Any, fmt};

use crate::{buffer::BufferRef, dispatch::Dispatch, error::DeviceError, kernel::ComputeKernel};

const FEATURE_TIMESTAMP_QUERIES: &str = "timestamp queries";
const FEATURE_INDIRECT_DISPATCH: &str = "indirect dispatch";
const ERR_TIMESTAMPS_UNSUPPORTED: &str = "timestamp queries are unsupported on this backend";

/// Byte size of a 3-word `[workgroup_count_x, workgroup_count_y, workgroup_count_z]` indirect
/// compute dispatch argument structure (`3 * size_of::<u32>() == 12`).
pub const INDIRECT_DISPATCH_ARGS_BYTES: u64 = 12;

/// Required byte alignment for indirect compute dispatch offsets across Vulkan and WebGPU.
pub const INDIRECT_DISPATCH_ALIGNMENT: u64 = 4;

/// Execution and access stage for pipeline synchronization barriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Compute shader execution stage.
    Compute,
    /// Transfer / memory copy stage.
    Transfer,
    /// Host CPU access stage.
    Host,
}

/// An asynchronous submission of recorded commands on the device.
pub trait Submission: Send + Sync + fmt::Debug {
    /// Blocks until the submitted work completes on the device.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ExecutionFailed`] or [`DeviceError::Backend`] if execution fails.
    fn wait(&mut self) -> Result<(), DeviceError>;

    /// Polls whether the submitted work has finished execution.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if polling device status fails.
    fn is_complete(&self) -> Result<bool, DeviceError>;

    /// Returns the timestamp results in ms if supported.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if timestamp queries are unsupported or fail.
    fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        Err(DeviceError::Backend {
            message: ERR_TIMESTAMPS_UNSUPPORTED.to_owned(),
        })
    }

    /// Recycles a completed submission back into a recording [`CommandRecorder`] in place, if supported (`L83.A.4`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if resetting the command buffer fails.
    fn recycle(self: Box<Self>) -> Result<Option<Box<dyn CommandRecorder>>, DeviceError> {
        Ok(None)
    }
}

/// Interface for recording compute dispatches, memory barriers, and copies.
pub trait CommandRecorder: Any + Send + Sync + fmt::Debug {
    /// Records a compute dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ParamsSizeExceeded`] or [`DeviceError::BindingCountExceeded`]
    /// if limits are exceeded, or [`DeviceError::Backend`] on recording failure.
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError>;

    /// Records an indirect compute dispatch reading 3 little-endian `u32` workgroup counts
    /// `[x, y, z]` (`12` bytes, `4`-byte aligned) from `indirect` on device without host readback.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::UnsupportedFeature`] if the backend does not support indirect
    /// dispatch, [`DeviceError::UnalignedOffset`] if `indirect.offset_bytes` is not 4-byte aligned,
    /// [`DeviceError::OutOfBounds`] if `indirect` holds fewer than [`INDIRECT_DISPATCH_ARGS_BYTES`]
    /// bytes or leaves its buffer, or parameter/binding/backend errors as in [`Self::dispatch`].
    fn dispatch_indirect(
        &mut self,
        _kernel: &dyn ComputeKernel,
        _bindings: &[BufferRef<'_>],
        _params: &[u8],
        _indirect: BufferRef<'_>,
    ) -> Result<(), DeviceError> {
        Err(DeviceError::UnsupportedFeature {
            feature: FEATURE_INDIRECT_DISPATCH,
        })
    }

    /// Records an execution barrier between two pipeline stages.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if recording the barrier fails.
    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError>;

    /// Records a buffer-to-buffer memory copy.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if slice regions overlap incorrectly or
    /// exceed buffer sizes, or [`DeviceError::Backend`] on recording failure.
    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError>;

    /// Records a timestamp query tagged with `label`, returning its query index.
    ///
    /// Labels are what [`Submission::timestamp_results_ms`] reports results against. Callers
    /// must check [`crate::DeviceCaps::supports_timestamps`] first; backends without timestamp
    /// queries reject the call rather than silently recording nothing.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::UnsupportedFeature`] if the backend has no timestamp queries, or
    /// [`DeviceError::Backend`] if the query pool is exhausted.
    fn timestamp(&mut self, _label: &str) -> Result<u32, DeviceError> {
        Err(DeviceError::UnsupportedFeature {
            feature: FEATURE_TIMESTAMP_QUERIES,
        })
    }

    /// Resets an open recorder in place without reallocating, if supported (`L83.A.4`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if resetting the command buffer fails.
    fn reset_in_place(&mut self) -> Result<bool, DeviceError> {
        Ok(false)
    }

    /// Finalizes recording and submits the command sequence for execution.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ExecutionFailed`] or [`DeviceError::Backend`] on submission failure.
    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError>;

    /// Finalizes recording and submits the command sequence, waiting on a timeline semaphore value.
    ///
    /// On backends without timeline semaphores or when `timeline_semaphore_handle == 0`,
    /// this falls back to [`Self::submit`].
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ExecutionFailed`] or [`DeviceError::Backend`] on submission failure.
    fn submit_with_timeline_wait(
        self: Box<Self>,
        _timeline_semaphore_handle: u64,
        _wait_value: u64,
    ) -> Result<Box<dyn Submission>, DeviceError> {
        self.submit()
    }
}

impl dyn CommandRecorder {
    /// Returns this recorder as a mutable [`Any`], for backend-specific extensions.
    ///
    /// Backend-neutral code never calls this. Tooling that needs a capability outside the
    /// portable surface (for example a Vulkan dispatch trace)
    /// downcasts through it and fails loudly when the running backend is a different one.
    #[must_use]
    pub fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    /// Records a compute dispatch with [`crate::buffer::Binding`] slices and no push constants.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if binding count limits are exceeded or recording fails.
    pub fn dispatch_bindings(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[&dyn crate::buffer::Binding],
    ) -> Result<(), DeviceError> {
        self.dispatch_bindings_with(kernel, grid, bindings, &[])
    }

    /// Records a compute dispatch with [`crate::buffer::Binding`] slices and strongly-typed push constants `P`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if binding or parameter size limits are exceeded or recording fails.
    pub fn dispatch_pushed<P: crate::layout::ShaderType>(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[&dyn crate::buffer::Binding],
        params: &P,
    ) -> Result<(), DeviceError> {
        self.dispatch_bindings_with(kernel, grid, bindings, bytemuck::bytes_of(params))
    }

    /// Records a compute dispatch with [`crate::buffer::Binding`] slices and raw parameter bytes.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if binding or parameter size limits are exceeded or recording fails.
    pub fn dispatch_bindings_with(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[&dyn crate::buffer::Binding],
        params: &[u8],
    ) -> Result<(), DeviceError> {
        const MAX_STACK: usize = crate::stream::MAX_BINDINGS_PER_DISPATCH;
        let Some(&first) = bindings.first() else {
            return self.dispatch(kernel, grid, &[], params);
        };
        if bindings.len() <= MAX_STACK {
            let refs: [BufferRef<'_>; MAX_STACK] = std::array::from_fn(|i| {
                BufferRef::from_binding(*bindings.get(i).unwrap_or(&first))
            });
            self.dispatch(
                kernel,
                grid,
                refs.get(..bindings.len()).unwrap_or(&[]),
                params,
            )
        } else {
            let refs: Vec<BufferRef<'_>> = bindings
                .iter()
                .map(|&b| BufferRef::from_binding(b))
                .collect();
            self.dispatch(kernel, grid, &refs, params)
        }
    }

    /// Records an indirect compute dispatch with [`crate::buffer::Binding`] slices and raw
    /// parameter bytes, reading 3 `u32` workgroup counts from `indirect` at `indirect_offset_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if binding/parameter limits are exceeded, `indirect` is misaligned
    /// or out of bounds, or recording fails.
    pub fn dispatch_indirect_bindings_with(
        &mut self,
        kernel: &dyn ComputeKernel,
        bindings: &[&dyn crate::buffer::Binding],
        params: &[u8],
        indirect: &dyn crate::buffer::Binding,
        indirect_offset_bytes: u64,
    ) -> Result<(), DeviceError> {
        const MAX_STACK: usize = crate::stream::MAX_BINDINGS_PER_DISPATCH;
        let avail = indirect.size_bytes();
        let rel_end = indirect_offset_bytes
            .checked_add(INDIRECT_DISPATCH_ARGS_BYTES)
            .ok_or(DeviceError::OutOfBounds {
                offset: indirect_offset_bytes,
                size: INDIRECT_DISPATCH_ARGS_BYTES,
                buffer_size: avail,
            })?;
        if rel_end > avail {
            return Err(DeviceError::OutOfBounds {
                offset: indirect_offset_bytes,
                size: INDIRECT_DISPATCH_ARGS_BYTES,
                buffer_size: avail,
            });
        }
        let combined_offset = indirect
            .offset_bytes()
            .checked_add(indirect_offset_bytes)
            .ok_or(DeviceError::OutOfBounds {
                offset: indirect_offset_bytes,
                size: INDIRECT_DISPATCH_ARGS_BYTES,
                buffer_size: avail,
            })?;
        if !combined_offset.is_multiple_of(INDIRECT_DISPATCH_ALIGNMENT) {
            return Err(DeviceError::UnalignedOffset {
                offset: combined_offset,
                required_alignment: INDIRECT_DISPATCH_ALIGNMENT,
            });
        }
        let indirect_ref = BufferRef::slice(
            indirect.buffer(),
            combined_offset,
            INDIRECT_DISPATCH_ARGS_BYTES,
        );
        let Some(&first) = bindings.first() else {
            return self.dispatch_indirect(kernel, &[], params, indirect_ref);
        };
        if bindings.len() <= MAX_STACK {
            let refs: [BufferRef<'_>; MAX_STACK] = std::array::from_fn(|i| {
                BufferRef::from_binding(*bindings.get(i).unwrap_or(&first))
            });
            self.dispatch_indirect(
                kernel,
                refs.get(..bindings.len()).unwrap_or(&[]),
                params,
                indirect_ref,
            )
        } else {
            let refs: Vec<BufferRef<'_>> = bindings
                .iter()
                .map(|&b| BufferRef::from_binding(b))
                .collect();
            self.dispatch_indirect(kernel, &refs, params, indirect_ref)
        }
    }

    /// Records a buffer-to-buffer copy between two [`crate::buffer::Binding`] views.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if slice regions are out of bounds or recording fails.
    pub fn copy_binding(
        &mut self,
        src: &dyn crate::buffer::Binding,
        dst: &dyn crate::buffer::Binding,
    ) -> Result<(), DeviceError> {
        self.copy(BufferRef::from_binding(src), BufferRef::from_binding(dst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_are_distinct() {
        assert_ne!(Stage::Compute, Stage::Transfer);
        assert_ne!(Stage::Transfer, Stage::Host);
        assert_ne!(Stage::Compute, Stage::Host);
    }
}
