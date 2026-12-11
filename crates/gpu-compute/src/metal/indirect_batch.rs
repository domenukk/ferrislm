//! Batched / indirect Metal compute command replay (`MTLIndirectCommandBuffer` / single-CB
//! multi-pass replay) matching Vulkan secondary command buffers (`L188.I`).

use super::{MetalComputeKernel, MtlBufferBinding, MtlCommandBufferHandle, MtlCommandQueueHandle};
use crate::{dispatch::Dispatch, error::DeviceError, kernel::ComputeKernel as _};

/// Tuple of `(grid, buffer_bindings, push_constants)` describing one uniform-layout Metal dispatch.
pub type MetalUniformDispatchSpec<'a> = (Dispatch, &'a [MtlBufferBinding], &'a [u8]);

#[derive(Clone, Copy)]
pub(crate) struct RawMetalDispatchSpec<'a> {
    pub(crate) kernel_id: crate::kernel::KernelId,
    pub(crate) pipeline_state: *mut core::ffi::c_void,
    pub(crate) workgroup_size: [u32; 3],
    pub(crate) push_constant_size: u32,
    pub(crate) grid: Dispatch,
    pub(crate) buffers: &'a [MtlBufferBinding],
    pub(crate) push_constants: &'a [u8],
    pub(crate) barrier_before: bool,
}

/// One recorded compute dispatch inside a [`MetalIndirectCommandBatch`].
#[derive(Debug, Clone)]
pub struct MetalIndirectDispatchEntry {
    /// Raw retained `id<MTLComputePipelineState>` handle.
    pub(crate) pipeline_state: *mut core::ffi::c_void,
    /// Threadgroup dimensions `[x, y, z]`.
    pub(crate) workgroup_size: [u32; 3],
    /// Declared inline `setBytes` constant size in bytes.
    pub(crate) push_constant_size: u32,
    /// Dispatch grid in threadgroups `[x, y, z]`.
    pub(crate) grid: Dispatch,
    /// Buffer bindings in ascending `[[buffer(i)]]` order.
    pub(crate) buffers: Vec<MtlBufferBinding>,
    /// Inline constant bytes bound at `[[buffer(buffers.len())]]`.
    pub(crate) push_constants: Vec<u8>,
    /// True when a `MTLBarrierScopeBuffers` barrier must execute before this dispatch (`L196.B`).
    pub(crate) barrier_before: bool,
}

// SAFETY: `id<MTLComputePipelineState>` and `id<MTLBuffer>` are immutable thread-safe Metal handles.
unsafe impl Send for MetalIndirectDispatchEntry {}
// SAFETY: `id<MTLComputePipelineState>` and `id<MTLBuffer>` are immutable thread-safe Metal handles.
unsafe impl Sync for MetalIndirectDispatchEntry {}

impl MetalIndirectDispatchEntry {
    /// Returns the raw `id<MTLComputePipelineState>` handle.
    #[must_use]
    pub const fn pipeline_state(&self) -> *mut core::ffi::c_void {
        self.pipeline_state
    }

    /// Returns the threadgroup `[x, y, z]` dimensions.
    #[must_use]
    pub const fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }

    /// Returns the declared inline constant (`setBytes`) ceiling in bytes.
    #[must_use]
    pub const fn push_constant_size(&self) -> u32 {
        self.push_constant_size
    }

    /// Returns the dispatch grid dimensions.
    #[must_use]
    pub const fn grid(&self) -> Dispatch {
        self.grid
    }

    /// Returns `true` when this entry holds a non-null `MTLComputePipelineState` handle.
    #[must_use]
    pub const fn has_valid_pipeline(&self) -> bool {
        !self.pipeline_state.is_null()
    }

    /// Returns the number of bound Metal buffers.
    #[must_use]
    pub const fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    /// Returns the inline push-constant payload length in bytes.
    #[must_use]
    pub const fn push_constant_bytes(&self) -> usize {
        self.push_constants.len()
    }

    /// Returns `true` when a `MTLBarrierScopeBuffers` barrier is scheduled before this entry (`L196.B`).
    #[must_use]
    pub const fn requires_barrier_before(&self) -> bool {
        self.barrier_before
    }
}

/// Reusable sequence of native Metal compute dispatches replayed in one submission.
///
/// Replaying dispatches inside a single `MTLCommandBuffer` avoids per-dispatch commit/wait stalls
/// and matches Vulkan secondary command buffer replay semantics.
#[derive(Debug, Default, Clone)]
pub struct MetalIndirectCommandBatch {
    entries: Vec<MetalIndirectDispatchEntry>,
    insert_memory_barrier_between_dispatches: bool,
}

impl MetalIndirectCommandBatch {
    /// Creates an empty batch with memory barriers enabled between consecutive dispatches.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            insert_memory_barrier_between_dispatches: true,
        }
    }

    /// Creates an empty batch with pre-allocated capacity for `capacity` dispatches.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            insert_memory_barrier_between_dispatches: true,
        }
    }

    /// Configures whether a compute buffer memory barrier is inserted between consecutive dispatches.
    #[must_use]
    pub const fn with_inter_dispatch_barriers(mut self, enabled: bool) -> Self {
        self.insert_memory_barrier_between_dispatches = enabled;
        self
    }

    /// Returns whether inter-dispatch buffer memory barriers are enabled.
    #[must_use]
    pub const fn has_inter_dispatch_barriers(&self) -> bool {
        self.insert_memory_barrier_between_dispatches
    }

    /// Returns the recorded dispatches in submission order.
    #[must_use]
    pub fn entries(&self) -> &[MetalIndirectDispatchEntry] {
        &self.entries
    }

    /// Returns the number of recorded dispatches.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no dispatches have been recorded yet.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all recorded dispatches while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns the total number of `MTLBarrierScopeBuffers` barriers encoded across this batch (`L196.B`).
    #[must_use]
    pub fn barrier_count(&self) -> usize {
        self.entries
            .iter()
            .enumerate()
            .filter(|(idx, entry)| *idx > 0 && entry.barrier_before)
            .count()
    }

    /// Encodes a static batch of uniform-layout compute dispatches sharing `kernel` (`L196.B`).
    ///
    /// Every dispatch must bind the same number of buffers as the first entry so the batch forms a
    /// uniform Metal compute sequence suitable for single-encoder replay with redundant pipeline
    /// state binds elided automatically.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::BindingCountExceeded`] if a dispatch breaks the uniform binding arity,
    /// or any validation error from [`Self::push_dispatch`].
    pub fn from_uniform_dispatches(
        kernel: &MetalComputeKernel,
        dispatches: &[MetalUniformDispatchSpec<'_>],
        inter_dispatch_barriers: bool,
    ) -> Result<Self, DeviceError> {
        let mut batch = Self::with_capacity(dispatches.len())
            .with_inter_dispatch_barriers(inter_dispatch_barriers);
        let expected_arity = dispatches.first().map_or(0, |(_, bufs, _)| bufs.len());
        for &(grid, buffers, push_constants) in dispatches {
            if buffers.len() != expected_arity {
                return Err(DeviceError::BindingCountExceeded {
                    actual: buffers.len(),
                    max: expected_arity,
                });
            }
            batch.push_dispatch(kernel, grid, buffers, push_constants)?;
        }
        Ok(batch)
    }

    /// Appends one validated compute dispatch to this batch using the batch's default barrier mode.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ExecutionFailed`] if any grid axis is zero or a pipeline/buffer
    /// handle is null, or [`DeviceError::ParamsSizeExceeded`] if push-constant byte length
    /// exceeds the kernel's declared push-constant capacity.
    pub fn push_dispatch(
        &mut self,
        kernel: &MetalComputeKernel,
        grid: Dispatch,
        buffers: &[MtlBufferBinding],
        push_constants: &[u8],
    ) -> Result<(), DeviceError> {
        let barrier_before =
            !self.entries.is_empty() && self.insert_memory_barrier_between_dispatches;
        self.push_dispatch_with_barrier(kernel, grid, buffers, push_constants, barrier_before)
    }

    /// Appends one validated compute dispatch with an explicit hazard-derived `barrier_before` flag (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ExecutionFailed`] if any grid axis is zero or a pipeline/buffer
    /// handle is null, or [`DeviceError::ParamsSizeExceeded`] if push-constant byte length
    /// exceeds the kernel's declared push-constant capacity.
    pub fn push_dispatch_with_barrier(
        &mut self,
        kernel: &MetalComputeKernel,
        grid: Dispatch,
        buffers: &[MtlBufferBinding],
        push_constants: &[u8],
        barrier_before: bool,
    ) -> Result<(), DeviceError> {
        self.push_raw_entry(RawMetalDispatchSpec {
            kernel_id: kernel.id(),
            pipeline_state: kernel.pipeline_state(),
            workgroup_size: kernel.workgroup_size(),
            push_constant_size: kernel.push_constant_size(),
            grid,
            buffers,
            push_constants,
            barrier_before,
        })
    }

    pub(crate) fn push_raw_entry(
        &mut self,
        spec: RawMetalDispatchSpec<'_>,
    ) -> Result<(), DeviceError> {
        let RawMetalDispatchSpec {
            kernel_id,
            pipeline_state,
            workgroup_size,
            push_constant_size,
            grid,
            buffers,
            push_constants,
            barrier_before,
        } = spec;
        if grid.x == 0 || grid.y == 0 || grid.z == 0 {
            return Err(DeviceError::ExecutionFailed {
                reason: format!(
                    "Metal indirect batch dispatch grid {:?} contains zero axis",
                    [grid.x, grid.y, grid.z]
                ),
            });
        }
        if pipeline_state.is_null() {
            return Err(DeviceError::ExecutionFailed {
                reason: format!(
                    "Metal kernel '{kernel_id}' has a null MTLComputePipelineState handle"
                ),
            });
        }
        if let Some((idx, _)) = buffers.iter().enumerate().find(|(_, b)| b.buffer.is_null()) {
            return Err(DeviceError::ExecutionFailed {
                reason: format!("Metal indirect batch buffer binding {idx} is null"),
            });
        }
        let max_push =
            usize::try_from(push_constant_size).map_err(|err| DeviceError::ExecutionFailed {
                reason: format!("Metal push constant size exceeds platform usize: {err}"),
            })?;
        if !push_constants.is_empty() && max_push > 0 && push_constants.len() > max_push {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: push_constants.len(),
                max: max_push,
            });
        }
        let needs_barrier = !self.entries.is_empty() && barrier_before;
        self.entries.push(MetalIndirectDispatchEntry {
            pipeline_state,
            workgroup_size,
            push_constant_size,
            grid,
            buffers: buffers.to_vec(),
            push_constants: push_constants.to_vec(),
            barrier_before: needs_barrier,
        });
        Ok(())
    }

    /// Encodes and commits all recorded dispatches into one `MTLCommandBuffer` on `queue` without
    /// blocking on host completion, returning the retained command buffer handle (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ExecutionFailed`] if `queue` is null or encoding fails, or
    /// [`DeviceError::Unsupported`] on non-Apple targets.
    pub fn submit_async(
        &self,
        queue: MtlCommandQueueHandle,
    ) -> Result<Option<MtlCommandBufferHandle>, DeviceError> {
        if self.entries.is_empty() {
            return Ok(None);
        }
        if queue.is_null() {
            return Err(DeviceError::ExecutionFailed {
                reason: "Metal indirect batch submit called with null MTLCommandQueue".to_owned(),
            });
        }
        #[cfg(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu")))]
        {
            super::apple::submit_batch_metal_apple(queue, &self.entries).map(Some)
        }
        #[cfg(not(all(target_vendor = "apple", any(feature = "vulkan", feature = "wgpu"))))]
        {
            Err(DeviceError::Unsupported(format!(
                "Metal indirect batch replay ({} dispatches, barriers={}, queue={queue:p}) requires macOS or iOS",
                self.entries.len(),
                self.barrier_count()
            )))
        }
    }

    /// Replays every recorded dispatch on `queue` in a single `MTLCommandBuffer` submission and
    /// waits until GPU completion.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ExecutionFailed`] if `queue` is null or execution fails, or
    /// [`DeviceError::Unsupported`] on non-Apple targets.
    pub fn replay(&self, queue: MtlCommandQueueHandle) -> Result<(), DeviceError> {
        if let Some(cmd_buf) = self.submit_async(queue)? {
            cmd_buf.wait_until_completed()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kernel::KernelId,
        metal::{MetalComputeKernel, MtlBufferHandle},
    };

    #[test]
    fn batch_validates_zero_grid_null_handles_and_empty_replay() {
        let mut batch = MetalIndirectCommandBatch::with_capacity(4);
        assert!(batch.is_empty());
        assert!(batch.has_inter_dispatch_barriers());

        // Empty batch replay is a no-op even with null queue.
        assert!(
            batch
                .replay(MtlCommandQueueHandle::from_raw(core::ptr::null_mut()))
                .is_ok()
        );

        let dummy_kernel = MetalComputeKernel {
            id: KernelId::new("test_mtl"),
            mtl_command_queue: MtlCommandQueueHandle::from_raw(core::ptr::null_mut()),
            pipeline_state: core::ptr::null_mut(),
            workgroup_size: [64, 1, 1],
            push_constant_size: 16,
            max_total_threads_per_threadgroup:
                crate::metal::DEFAULT_METAL_MAX_THREADS_PER_THREADGROUP,
            thread_execution_width: crate::metal::DEFAULT_METAL_THREAD_EXECUTION_WIDTH,
        };

        // Zero grid must fail loudly.
        let err_grid = batch
            .push_dispatch(&dummy_kernel, Dispatch::new(0, 1, 1), &[], &[])
            .expect_err("zero grid must fail");
        assert!(matches!(err_grid, DeviceError::ExecutionFailed { .. }));

        // Null pipeline handle must fail loudly.
        let err_null = batch
            .push_dispatch(&dummy_kernel, Dispatch::x(1), &[], &[])
            .expect_err("null pipeline must fail");
        assert!(matches!(err_null, DeviceError::ExecutionFailed { .. }));

        // Non-null synthetic pointers validate push-constant ceiling and buffer null check.
        // `ManuallyDrop` keeps `MetalComputeKernel::drop` from sending Objective-C `release` to
        // the synthetic pipeline handle on Apple hosts.
        let fake_ptr = core::ptr::without_provenance_mut::<core::ffi::c_void>(0x1000);
        let synth_kernel = core::mem::ManuallyDrop::new(MetalComputeKernel {
            id: KernelId::new("test_mtl_nonnull"),
            mtl_command_queue: MtlCommandQueueHandle::from_raw(fake_ptr),
            pipeline_state: fake_ptr,
            workgroup_size: [64, 1, 1],
            push_constant_size: 8,
            max_total_threads_per_threadgroup:
                crate::metal::DEFAULT_METAL_MAX_THREADS_PER_THREADGROUP,
            thread_execution_width: crate::metal::DEFAULT_METAL_THREAD_EXECUTION_WIDTH,
        });
        let err_buf = batch
            .push_dispatch(
                &synth_kernel,
                Dispatch::x(4),
                &[MtlBufferBinding::new(
                    MtlBufferHandle::from_raw(core::ptr::null_mut()),
                    0,
                )],
                &[],
            )
            .expect_err("null buffer binding must fail");
        assert!(matches!(err_buf, DeviceError::ExecutionFailed { .. }));

        let err_push = batch
            .push_dispatch(
                &synth_kernel,
                Dispatch::x(4),
                &[MtlBufferBinding::new(
                    MtlBufferHandle::from_raw(fake_ptr),
                    0,
                )],
                &[0u8; 16],
            )
            .expect_err("oversized push constants must fail");
        assert!(matches!(
            err_push,
            DeviceError::ParamsSizeExceeded { actual: 16, max: 8 }
        ));

        batch
            .push_dispatch(
                &synth_kernel,
                Dispatch::x(4),
                &[MtlBufferBinding::new(
                    MtlBufferHandle::from_raw(fake_ptr),
                    0,
                )],
                &[1u8; 8],
            )
            .expect("valid synthetic dispatch records cleanly");
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.entries()[0].buffer_count(), 1);
        assert_eq!(batch.entries()[0].push_constant_bytes(), 8);

        // Non-Apple replay returns clean Unsupported error.
        #[cfg(not(target_vendor = "apple"))]
        {
            let replay_err = batch
                .replay(MtlCommandQueueHandle::from_raw(fake_ptr))
                .expect_err("non-Apple host must report Unsupported");
            assert!(matches!(replay_err, DeviceError::Unsupported(_)));
        }
    }
}
