//! Implementation of [`CommandRecorder`] and [`Submission`] for Vulkan.

use ash::vk::{self, Handle as _};

use super::{CommandList, sync::Stage as VkStage};
use crate::{
    buffer::BufferRef,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::ComputeKernel,
    recorder::{
        CommandRecorder, INDIRECT_DISPATCH_ALIGNMENT, INDIRECT_DISPATCH_ARGS_BYTES, Stage,
        Submission,
    },
    vulkan::{Binding, BindingType, Kernel},
};

const ERR_FOREIGN_KERNEL: &str = "kernel does not belong to Vulkan backend";
const ERR_NOT_RECORDING: &str =
    "cannot dispatch: command list is not in the recording state; call begin() first";
const ERR_EMPTY_SEGMENT_ALLOC: &str =
    "driver returned zero command buffers for deferred segment split";
const ERR_NO_RAW_MEM_METAL: &str =
    "buffer has no raw_device_memory for VK_EXT_metal_objects export";
const ERR_EXPORT_METAL_BUF: &str = "failed to export MTLBuffer via VK_EXT_metal_objects";
const ERR_SUBMISSION_TIMEOUT: &str = "command submission wait timed out";
const ERR_SUBMISSION_FAILED: &str = "Submission failed";
const ERR_DEVICE_LOST: &str = "device lost";
const TYPE_NAME_U8: &str = "u8";
const MAX_STACK_BINDINGS: usize = 16;

/// Usage flags of the primary command buffers opened by
/// [`CommandList::split_vulkan_segment_if_needed`].
///
/// When a process opts into MoltenVK prefill mode (`MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS`),
/// MoltenVK takes one `MTLCommandBuffer` inside `vkBeginCommandBuffer` and keeps it until the
/// command buffer is submitted, and a Metal queue hands out at most 64 uncommitted ones. A
/// command list holding more sealed-but-unsubmitted segments than that would block forever in
/// `vkBeginCommandBuffer`. MoltenVK never prefills a command buffer begun with
/// `SIMULTANEOUS_USE`, so split segments are always encoded at submit time and each one only
/// occupies a Metal command buffer while `flush_deferred_segments` submits and waits on it.
#[cfg(target_vendor = "apple")]
const SPLIT_SEGMENT_USAGE: vk::CommandBufferUsageFlags =
    vk::CommandBufferUsageFlags::SIMULTANEOUS_USE;
/// Usage flags of the primary command buffers opened by
/// [`CommandList::split_vulkan_segment_if_needed`]; native drivers encode lazily already.
#[cfg(not(target_vendor = "apple"))]
const SPLIT_SEGMENT_USAGE: vk::CommandBufferUsageFlags = vk::CommandBufferUsageFlags::empty();

/// Deferred custom kernel dispatch recorded between split Vulkan command-buffer segments.
pub(crate) struct DeferredMetalDispatch {
    mtl_command_queue: crate::metal::MtlCommandQueueHandle,
    pipeline_state: *mut core::ffi::c_void,
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    grid: Dispatch,
    mtl_buffers: Vec<crate::metal::MtlBufferBinding>,
    params: Vec<u8>,
}

// SAFETY: `id<MTLCommandQueue>`, `id<MTLComputePipelineState>`, and `id<MTLBuffer>` handles are
// thread-safe Metal protocol objects; `params` and `mtl_buffers` are owned buffers.
unsafe impl Send for DeferredMetalDispatch {}
// SAFETY: Shared references never mutate retained Metal handles or owned buffers.
unsafe impl Sync for DeferredMetalDispatch {}

impl core::fmt::Debug for DeferredMetalDispatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DeferredMetalDispatch")
            .field("grid", &self.grid)
            .field("buffer_count", &self.mtl_buffers.len())
            .field("param_bytes", &self.params.len())
            .finish_non_exhaustive()
    }
}

impl Drop for DeferredMetalDispatch {
    fn drop(&mut self) {
        #[cfg(target_vendor = "apple")]
        if !self.pipeline_state.is_null() {
            // SAFETY: `pipeline_state` was retained in `DeferredMetalDispatch::new`.
            unsafe {
                crate::metal::apple::objc_release(self.pipeline_state);
            }
        }
    }
}

impl DeferredMetalDispatch {
    fn new(
        kernel: &crate::metal::MetalComputeKernel,
        grid: Dispatch,
        mtl_buffers: Vec<crate::metal::MtlBufferBinding>,
        params: &[u8],
    ) -> Self {
        let pipeline_state = kernel.pipeline_state();
        #[cfg(target_vendor = "apple")]
        if !pipeline_state.is_null() {
            // SAFETY: `kernel` owns a valid live `id<MTLComputePipelineState>`.
            unsafe {
                crate::metal::apple::retain_objc_object(pipeline_state);
            }
        }
        Self {
            mtl_command_queue: kernel.mtl_command_queue(),
            pipeline_state,
            workgroup_size: kernel.workgroup_size(),
            push_constant_size: kernel.push_constant_size(),
            grid,
            mtl_buffers,
            params: params.to_vec(),
        }
    }

    pub(crate) fn execute(&self) -> crate::vulkan::Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            crate::metal::apple::dispatch_raw_metal_apple(
                self.mtl_command_queue,
                self.pipeline_state,
                self.workgroup_size,
                self.push_constant_size,
                self.grid,
                &self.mtl_buffers,
                &self.params,
            )
            .map_err(|err| crate::vulkan::Error::CommandListState(err.to_string()))
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            Err(crate::vulkan::Error::CommandListState(format!(
                "Metal compute dispatch requires macOS or iOS (grid={:?}, wg={:?}, buffers={}, push_bytes={}/{}, queue={:p}, pipeline={:p})",
                self.grid,
                self.workgroup_size,
                self.mtl_buffers.len(),
                self.params.len(),
                self.push_constant_size,
                self.mtl_command_queue,
                self.pipeline_state,
            )))
        }
    }
}

/// Ordered execution segment collected when foreign custom dispatches interleave with Vulkan work.
pub(crate) enum DeferredSegment {
    /// Sealed primary Vulkan command buffer allocated from `CommandList::command_pool`.
    Vulkan(vk::CommandBuffer),
    /// Deferred Apple Metal compute dispatch executed strictly at submit boundary.
    Metal(DeferredMetalDispatch),
    /// Test-only host callback verifying exact segment ordering and reset/drop cleanup on non-Apple hosts.
    #[cfg(test)]
    HostCallback(Box<dyn FnOnce() -> crate::vulkan::Result<()> + Send + Sync>),
}

impl core::fmt::Debug for DeferredSegment {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Vulkan(cb) => f.debug_tuple("Vulkan").field(cb).finish(),
            Self::Metal(m) => f.debug_tuple("Metal").field(m).finish(),
            #[cfg(test)]
            Self::HostCallback(_) => f.debug_tuple("HostCallback").finish_non_exhaustive(),
        }
    }
}

impl CommandList {
    pub(crate) const fn current_segment_markers(&self) -> (usize, usize, usize) {
        (
            self.recorded_dispatches,
            self.recorded_global_memory_barriers,
            self.timestamp_labels.len(),
        )
    }

    pub(crate) fn current_segment_has_commands(&self) -> bool {
        self.dirty_since_barrier
            || self.dirty_transfer_since_barrier
            || self.dirty_compute_for_transfer
            || self.current_segment_markers() != self.segment_start_markers
    }

    /// Seals the active `self.command_buffer` into `self.deferred_segments` when non-empty and
    /// opens a fresh primary command buffer from `self.command_pool` for subsequent Vulkan work.
    pub(crate) fn split_vulkan_segment_if_needed(&mut self) -> crate::vulkan::Result<()> {
        if !self.current_segment_has_commands() {
            return Ok(());
        }
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `self.command_pool` is live and owned exclusively by `&mut self`.
        let allocated = unsafe { self.ctx.device.allocate_command_buffers(&alloc_info)? };
        let Some(&next_cb) = allocated.first() else {
            return Err(crate::vulkan::Error::CommandListState(
                ERR_EMPTY_SEGMENT_ALLOC.to_owned(),
            ));
        };
        let begin_info = vk::CommandBufferBeginInfo::default().flags(SPLIT_SEGMENT_USAGE);
        // SAFETY: `next_cb` was freshly allocated in Initial state.
        if let Err(err) = unsafe { self.ctx.device.begin_command_buffer(next_cb, &begin_info) } {
            // SAFETY: Free `next_cb` back to `self.command_pool` on begin failure.
            unsafe {
                self.ctx
                    .device
                    .free_command_buffers(self.command_pool, &[next_cb]);
            }
            return Err(err.into());
        }
        let sealed_cb = self.command_buffer;
        // SAFETY: `sealed_cb` is actively recording on `self.ctx.device`.
        if let Err(err) = unsafe { self.ctx.device.end_command_buffer(sealed_cb) } {
            // SAFETY: Close `next_cb` before returning it to `self.command_pool` on error.
            if let Err(close_err) = unsafe { self.ctx.device.end_command_buffer(next_cb) } {
                tracing::trace!(error = %close_err, "failed closing unused split command buffer");
            }
            // SAFETY: `next_cb` was never submitted and belongs to `self.command_pool`.
            unsafe {
                self.ctx
                    .device
                    .free_command_buffers(self.command_pool, &[next_cb]);
            }
            return Err(err.into());
        }
        self.deferred_segments
            .push(DeferredSegment::Vulkan(sealed_cb));
        self.command_buffer = next_cb;
        self.bound_pipeline = vk::Pipeline::null();
        self.dirty_since_barrier = false;
        self.dirty_transfer_since_barrier = false;
        self.dirty_compute_for_transfer = false;
        self.segment_start_markers = self.current_segment_markers();
        Ok(())
    }

    fn record_deferred_segment(
        &mut self,
        segment: DeferredSegment,
        param_bytes: usize,
    ) -> crate::vulkan::Result<()> {
        self.split_vulkan_segment_if_needed()?;
        self.deferred_segments.push(segment);
        self.recorded_dispatches = self.recorded_dispatches.saturating_add(1);
        if param_bytes > 0 {
            self.constant_metrics.constant_dispatches =
                self.constant_metrics.constant_dispatches.saturating_add(1);
            self.constant_metrics.inline_constant_bytes = self
                .constant_metrics
                .inline_constant_bytes
                .saturating_add(param_bytes);
        }
        self.segment_start_markers = self.current_segment_markers();
        Ok(())
    }

    /// Frees any unsubmitted auxiliary Vulkan segment buffers and drops queued custom dispatches.
    pub(crate) fn clear_unsubmitted_segments(&mut self) {
        if self.deferred_segments.is_empty() {
            return;
        }
        let drained = core::mem::take(&mut self.deferred_segments);
        let mut vk_cbs = Vec::new();
        for seg in drained {
            if let DeferredSegment::Vulkan(cb) = seg {
                vk_cbs.push(cb);
            }
        }
        if !vk_cbs.is_empty() {
            // SAFETY: Caller has ensured no segment in `vk_cbs` is in flight on the device and
            // `self.command_pool` has not yet been destroyed.
            unsafe {
                self.ctx
                    .device
                    .free_command_buffers(self.command_pool, &vk_cbs);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn record_deferred_host_callback_for_test<F>(
        &mut self,
        callback: F,
    ) -> crate::vulkan::Result<()>
    where
        F: FnOnce() -> crate::vulkan::Result<()> + Send + Sync + 'static,
    {
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(crate::vulkan::Error::CommandListState(
                ERR_NOT_RECORDING.to_owned(),
            ));
        }
        self.record_deferred_segment(DeferredSegment::HostCallback(Box::new(callback)), 0)
    }
}

#[derive(Clone, Copy)]
struct RefBinding {
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    kind: BindingType,
}

impl Binding for RefBinding {
    fn binding_type(&self) -> BindingType {
        self.kind
    }

    fn raw_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    fn offset_bytes(&self) -> u64 {
        self.offset
    }

    fn size_bytes(&self) -> u64 {
        self.size
    }

    fn element_count(&self) -> usize {
        match usize::try_from(self.size) {
            Ok(count) => count,
            Err(err) => {
                tracing::error!("Raw buffer size does not fit in usize: {err}");
                0
            }
        }
    }

    fn element_type_name(&self) -> &'static str {
        TYPE_NAME_U8
    }
}

impl Submission for CommandList {
    fn wait(&mut self) -> Result<(), DeviceError> {
        if !self.is_submitted()
            || self
                .fence_retired
                .load(std::sync::atomic::Ordering::Acquire)
        {
            self.state = super::CommandListState::Ended;
            return Ok(());
        }
        let timeout_ns = match u64::try_from(self.ctx.timeout.as_nanos()) {
            Ok(ns) => ns,
            Err(err) => {
                tracing::trace!(error = %err, "timeout exceeds u64; clamping to u64::MAX");
                u64::MAX
            }
        };
        // SAFETY: Fence belongs to device and was submitted.
        let res = unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.fence], true, timeout_ns)
        };
        match res {
            Ok(()) => {
                self.fence_retired
                    .store(true, std::sync::atomic::Ordering::Release);
                self.state = super::CommandListState::Ended;
                Ok(())
            }
            Err(vk::Result::TIMEOUT) => {
                self.ctx.mark_lost();
                Err(DeviceError::ExecutionFailed {
                    reason: ERR_SUBMISSION_TIMEOUT.to_owned(),
                })
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.ctx.mark_lost();
                Err(DeviceError::Backend {
                    message: ERR_DEVICE_LOST.to_owned(),
                })
            }
            Err(e) => {
                self.ctx.mark_lost();
                Err(DeviceError::Backend {
                    message: e.to_string(),
                })
            }
        }
    }

    fn is_complete(&self) -> Result<bool, DeviceError> {
        if !self.is_submitted()
            || self
                .fence_retired
                .load(std::sync::atomic::Ordering::Acquire)
        {
            return Ok(true);
        }
        if self.ctx.is_lost() {
            return Err(DeviceError::Backend {
                message: ERR_DEVICE_LOST.to_owned(),
            });
        }
        // SAFETY: Fence belongs to device and is currently tracking an active submission.
        let status = unsafe { self.ctx.device.get_fence_status(self.fence) };
        match status {
            Ok(true) => {
                self.fence_retired
                    .store(true, std::sync::atomic::Ordering::Release);
                Ok(true)
            }
            Ok(false) | Err(vk::Result::NOT_READY) => Ok(false),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.ctx.mark_lost();
                Err(DeviceError::Backend {
                    message: ERR_DEVICE_LOST.to_owned(),
                })
            }
            Err(e) => Err(DeviceError::Backend {
                message: e.to_string(),
            }),
        }
    }

    fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        self.timestamp_results_ms()
            .map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })
    }

    fn recycle(mut self: Box<Self>) -> Result<Option<Box<dyn CommandRecorder>>, DeviceError> {
        self.begin().map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        Ok(Some(self))
    }
}

/// An asynchronous Vulkan submission handle.
#[derive(Debug)]
pub struct VkSubmission {
    cmd: CommandList,
}

impl Submission for VkSubmission {
    fn wait(&mut self) -> Result<(), DeviceError> {
        Submission::wait(&mut self.cmd)
    }

    fn is_complete(&self) -> Result<bool, DeviceError> {
        Submission::is_complete(&self.cmd)
    }

    fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        Submission::timestamp_results_ms(&self.cmd)
    }

    fn recycle(mut self: Box<Self>) -> Result<Option<Box<dyn CommandRecorder>>, DeviceError> {
        self.cmd.begin().map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        Ok(Some(Box::new(self.cmd)))
    }
}

fn convert_vk_error(e: crate::vulkan::Error, max_bindings: usize) -> DeviceError {
    match e {
        crate::vulkan::Error::PushConstantSize {
            kernel,
            actual,
            expected,
        } => DeviceError::ParamsSizeMismatch {
            kernel,
            expected: expected as usize,
            actual: actual as usize,
        },
        crate::vulkan::Error::BindingCount { actual, .. } => DeviceError::BindingCountExceeded {
            actual,
            max: max_bindings,
        },
        crate::vulkan::Error::MisalignedBufferOffset {
            offset, alignment, ..
        } => DeviceError::UnalignedOffset {
            offset,
            required_alignment: alignment,
        },
        other => DeviceError::Backend {
            message: other.to_string(),
        },
    }
}

impl CommandRecorder for CommandList {
    fn timestamp(&mut self, label: &str) -> Result<u32, DeviceError> {
        Self::timestamp(self, label).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })
    }

    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError> {
        let max_push = self.ctx.info.max_push_constant_size as usize;
        if params.len() > max_push {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: max_push,
            });
        }

        let max_bindings = self.ctx.info.max_storage_buffer_bindings as usize;
        if bindings.len() > max_bindings {
            return Err(DeviceError::BindingCountExceeded {
                actual: bindings.len(),
                max: max_bindings,
            });
        }

        for b in bindings {
            let end = b.offset_bytes.checked_add(b.len_bytes).ok_or_else(|| {
                DeviceError::OutOfBounds {
                    offset: b.offset_bytes,
                    size: b.len_bytes,
                    buffer_size: b.buffer.size_bytes(),
                }
            })?;
            if end > b.buffer.size_bytes() {
                return Err(DeviceError::OutOfBounds {
                    offset: b.offset_bytes,
                    size: b.len_bytes,
                    buffer_size: b.buffer.size_bytes(),
                });
            }
        }

        if let Some(metal_kernel) = kernel
            .as_any()
            .downcast_ref::<crate::metal::MetalComputeKernel>()
        {
            self.ctx
                .check_not_lost()
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
            if !self.is_recording() {
                return Err(DeviceError::Backend {
                    message: ERR_NOT_RECORDING.to_owned(),
                });
            }
            let kernel_push = metal_kernel.push_constant_size() as usize;
            if kernel_push > 0 && params.len() > kernel_push {
                return Err(DeviceError::ParamsSizeExceeded {
                    actual: params.len(),
                    max: kernel_push,
                });
            }
            if grid.is_empty() {
                return Ok(());
            }
            let mut mtl_buffers = Vec::with_capacity(bindings.len());
            for b in bindings {
                let raw_mem =
                    b.buffer
                        .raw_device_memory()
                        .ok_or_else(|| DeviceError::ExecutionFailed {
                            reason: ERR_NO_RAW_MEM_METAL.to_owned(),
                        })?;
                let mtl_buf = self
                    .ctx
                    .export_metal_buffer(vk::DeviceMemory::from_raw(raw_mem))
                    .ok_or_else(|| DeviceError::ExecutionFailed {
                        reason: ERR_EXPORT_METAL_BUF.to_owned(),
                    })?;
                let total_off = b
                    .buffer
                    .suballocation_offset_bytes()
                    .saturating_add(b.offset_bytes);
                mtl_buffers.push(crate::metal::MtlBufferBinding::new(mtl_buf, total_off));
            }
            let deferred = DeferredMetalDispatch::new(metal_kernel, grid, mtl_buffers, params);
            return self
                .record_deferred_segment(DeferredSegment::Metal(deferred), params.len())
                .map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                });
        }

        let vk_kernel =
            kernel
                .as_any()
                .downcast_ref::<Kernel>()
                .ok_or_else(|| DeviceError::Backend {
                    message: ERR_FOREIGN_KERNEL.to_owned(),
                })?;

        let kernel_push = vk_kernel.push_constant_size() as usize;
        if params.len() > kernel_push {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: kernel_push,
            });
        }

        if bindings.len() <= MAX_STACK_BINDINGS {
            dispatch_stack(self, vk_kernel, grid, bindings, params, max_bindings)
        } else {
            dispatch_heap(self, vk_kernel, grid, bindings, params, max_bindings)
        }
    }

    fn dispatch_indirect(
        &mut self,
        kernel: &dyn ComputeKernel,
        bindings: &[BufferRef<'_>],
        params: &[u8],
        indirect: BufferRef<'_>,
    ) -> Result<(), DeviceError> {
        let max_push = self.ctx.info.max_push_constant_size as usize;
        if params.len() > max_push {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: max_push,
            });
        }
        let max_bindings = self.ctx.info.max_storage_buffer_bindings as usize;
        if bindings.len() > max_bindings {
            return Err(DeviceError::BindingCountExceeded {
                actual: bindings.len(),
                max: max_bindings,
            });
        }
        for b in bindings {
            let buf_size = b.buffer.size_bytes();
            let end = b
                .offset_bytes
                .checked_add(b.len_bytes)
                .ok_or(DeviceError::OutOfBounds {
                    offset: b.offset_bytes,
                    size: b.len_bytes,
                    buffer_size: buf_size,
                })?;
            if end > buf_size {
                return Err(DeviceError::OutOfBounds {
                    offset: b.offset_bytes,
                    size: b.len_bytes,
                    buffer_size: buf_size,
                });
            }
        }
        if indirect.len_bytes < INDIRECT_DISPATCH_ARGS_BYTES {
            return Err(DeviceError::OutOfBounds {
                offset: indirect.offset_bytes,
                size: INDIRECT_DISPATCH_ARGS_BYTES,
                buffer_size: indirect.len_bytes,
            });
        }
        let indirect_buf_size = indirect.buffer.size_bytes();
        let indirect_end = indirect
            .offset_bytes
            .checked_add(indirect.len_bytes)
            .ok_or(DeviceError::OutOfBounds {
                offset: indirect.offset_bytes,
                size: indirect.len_bytes,
                buffer_size: indirect_buf_size,
            })?;
        if indirect_end > indirect_buf_size {
            return Err(DeviceError::OutOfBounds {
                offset: indirect.offset_bytes,
                size: indirect.len_bytes,
                buffer_size: indirect_buf_size,
            });
        }
        let total_indirect_offset = indirect
            .buffer
            .suballocation_offset_bytes()
            .saturating_add(indirect.offset_bytes);
        if !total_indirect_offset.is_multiple_of(INDIRECT_DISPATCH_ALIGNMENT) {
            return Err(DeviceError::UnalignedOffset {
                offset: total_indirect_offset,
                required_alignment: INDIRECT_DISPATCH_ALIGNMENT,
            });
        }

        let vk_kernel =
            kernel
                .as_any()
                .downcast_ref::<Kernel>()
                .ok_or_else(|| DeviceError::Backend {
                    message: ERR_FOREIGN_KERNEL.to_owned(),
                })?;
        let kernel_push = vk_kernel.push_constant_size() as usize;
        if params.len() > kernel_push {
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params.len(),
                max: kernel_push,
            });
        }

        self.ctx
            .check_not_lost()
            .map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?;
        if !self.is_recording() {
            return Err(DeviceError::Backend {
                message: ERR_NOT_RECORDING.to_owned(),
            });
        }

        let indirect_vk_buf = vk::Buffer::from_raw(indirect.buffer.handle().0);
        let indirect_mem_barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::HOST_WRITE,
            )
            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(indirect_vk_buf)
            .offset(total_indirect_offset)
            .size(INDIRECT_DISPATCH_ARGS_BYTES);
        let src_stages = vk::PipelineStageFlags::COMPUTE_SHADER
            | vk::PipelineStageFlags::TRANSFER
            | vk::PipelineStageFlags::HOST;
        // SAFETY: `self.command_buffer` is actively recording and `indirect_vk_buf` slice was bounds-checked above.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                self.command_buffer,
                src_stages,
                vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &[],
                &[indirect_mem_barrier],
                &[],
            );
        }

        let indirect_binding = RefBinding {
            buffer: indirect_vk_buf,
            offset: total_indirect_offset,
            size: indirect.len_bytes,
            kind: BindingType::Storage,
        };
        if bindings.len() <= MAX_STACK_BINDINGS {
            dispatch_indirect_stack(
                self,
                vk_kernel,
                bindings,
                params,
                &indirect_binding,
                max_bindings,
            )
        } else {
            dispatch_indirect_heap(
                self,
                vk_kernel,
                bindings,
                params,
                &indirect_binding,
                max_bindings,
            )
        }
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
        let src_stage = match src {
            Stage::Compute => VkStage::Compute,
            Stage::Transfer => VkStage::Transfer,
            Stage::Host => VkStage::Host,
        };
        let dst_stage = match dst {
            Stage::Compute => VkStage::Compute,
            Stage::Transfer => VkStage::Transfer,
            Stage::Host => VkStage::Host,
        };
        self.barrier(src_stage, dst_stage)
            .map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        let src_end = src.offset_bytes.checked_add(src.len_bytes).ok_or_else(|| {
            DeviceError::OutOfBounds {
                offset: src.offset_bytes,
                size: src.len_bytes,
                buffer_size: src.buffer.size_bytes(),
            }
        })?;
        if src_end > src.buffer.size_bytes() {
            return Err(DeviceError::OutOfBounds {
                offset: src.offset_bytes,
                size: src.len_bytes,
                buffer_size: src.buffer.size_bytes(),
            });
        }
        let dst_end = dst.offset_bytes.checked_add(dst.len_bytes).ok_or_else(|| {
            DeviceError::OutOfBounds {
                offset: dst.offset_bytes,
                size: dst.len_bytes,
                buffer_size: dst.buffer.size_bytes(),
            }
        })?;
        if dst_end > dst.buffer.size_bytes() {
            return Err(DeviceError::OutOfBounds {
                offset: dst.offset_bytes,
                size: dst.len_bytes,
                buffer_size: dst.buffer.size_bytes(),
            });
        }

        let src_base = src
            .buffer
            .suballocation_offset_bytes()
            .checked_add(src.offset_bytes)
            .ok_or_else(|| DeviceError::OutOfBounds {
                offset: src.offset_bytes,
                size: src.len_bytes,
                buffer_size: src.buffer.size_bytes(),
            })?;
        let dst_base = dst
            .buffer
            .suballocation_offset_bytes()
            .checked_add(dst.offset_bytes)
            .ok_or_else(|| DeviceError::OutOfBounds {
                offset: dst.offset_bytes,
                size: dst.len_bytes,
                buffer_size: dst.buffer.size_bytes(),
            })?;

        let copy_size = src.len_bytes.min(dst.len_bytes);
        if copy_size == 0 {
            return Ok(());
        }

        let src_copy_end =
            src_base
                .checked_add(copy_size)
                .ok_or_else(|| DeviceError::OutOfBounds {
                    offset: src.offset_bytes,
                    size: copy_size,
                    buffer_size: src.buffer.size_bytes(),
                })?;
        let dst_copy_end =
            dst_base
                .checked_add(copy_size)
                .ok_or_else(|| DeviceError::OutOfBounds {
                    offset: dst.offset_bytes,
                    size: copy_size,
                    buffer_size: dst.buffer.size_bytes(),
                })?;

        if src.buffer.handle() == dst.buffer.handle() {
            let overlaps = src_base < dst_copy_end && dst_base < src_copy_end;
            if overlaps {
                return Err(DeviceError::OutOfBounds {
                    offset: src.offset_bytes,
                    size: copy_size,
                    buffer_size: src.buffer.size_bytes(),
                });
            }
        }

        let src_binding = RefBinding {
            buffer: vk::Buffer::from_raw(src.buffer.handle().0),
            offset: src_base,
            size: copy_size,
            kind: BindingType::Storage,
        };
        let dst_binding = RefBinding {
            buffer: vk::Buffer::from_raw(dst.buffer.handle().0),
            offset: dst_base,
            size: copy_size,
            kind: BindingType::Storage,
        };

        self.copy_buffer_offsets(&src_binding, 0, &dst_binding, 0, copy_size)
            .map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })
    }

    fn reset_in_place(&mut self) -> Result<bool, DeviceError> {
        self.begin().map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        Ok(true)
    }

    fn submit(mut self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        self.submit_internal()
            .map_err(|e| DeviceError::ExecutionFailed {
                reason: e.to_string(),
            })?;
        Ok(self)
    }

    fn submit_with_timeline_wait(
        mut self: Box<Self>,
        timeline_semaphore_handle: u64,
        wait_value: u64,
    ) -> Result<Box<dyn Submission>, DeviceError> {
        if timeline_semaphore_handle == 0 {
            return self.submit();
        }
        let sem = vk::Semaphore::from_raw(timeline_semaphore_handle);
        let fence = self
            .submit_synced_raw(&[(sem, wait_value)], &[])
            .map_err(|e| DeviceError::ExecutionFailed {
                reason: e.to_string(),
            })?;
        if fence.cmd.is_submitted() {
            Ok(self)
        } else {
            Err(DeviceError::ExecutionFailed {
                reason: ERR_SUBMISSION_FAILED.to_owned(),
            })
        }
    }
}

fn dispatch_stack(
    cmd: &mut CommandList,
    vk_kernel: &Kernel,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
    max_bindings: usize,
) -> Result<(), DeviceError> {
    let mut ref_bindings = [RefBinding {
        buffer: vk::Handle::from_raw(0),
        offset: 0,
        size: 0,
        kind: BindingType::Storage,
    }; MAX_STACK_BINDINGS];

    for (idx, b) in bindings.iter().enumerate() {
        let kind = vk_kernel
            .binding_kind_at(idx)
            .unwrap_or(BindingType::Storage);
        if let Some(slot) = ref_bindings.get_mut(idx) {
            *slot = RefBinding {
                buffer: vk::Handle::from_raw(b.buffer.handle().0),
                offset: b
                    .buffer
                    .suballocation_offset_bytes()
                    .saturating_add(b.offset_bytes),
                size: b.len_bytes,
                kind,
            };
        }
    }

    let stack_refs: [&dyn Binding; MAX_STACK_BINDINGS] = [
        &ref_bindings[0],
        &ref_bindings[1],
        &ref_bindings[2],
        &ref_bindings[3],
        &ref_bindings[4],
        &ref_bindings[5],
        &ref_bindings[6],
        &ref_bindings[7],
        &ref_bindings[8],
        &ref_bindings[9],
        &ref_bindings[10],
        &ref_bindings[11],
        &ref_bindings[12],
        &ref_bindings[13],
        &ref_bindings[14],
        &ref_bindings[15],
    ];
    let slice = stack_refs.get(..bindings.len()).unwrap_or(&[]);
    cmd.dispatch_with(vk_kernel, grid, slice, params)
        .map_err(|e| convert_vk_error(e, max_bindings))
}

fn dispatch_heap(
    cmd: &mut CommandList,
    vk_kernel: &Kernel,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
    max_bindings: usize,
) -> Result<(), DeviceError> {
    let ref_bindings: Vec<RefBinding> = bindings
        .iter()
        .enumerate()
        .map(|(idx, b)| {
            let kind = vk_kernel
                .binding_kind_at(idx)
                .unwrap_or(BindingType::Storage);
            RefBinding {
                buffer: vk::Handle::from_raw(b.buffer.handle().0),
                offset: b
                    .buffer
                    .suballocation_offset_bytes()
                    .saturating_add(b.offset_bytes),
                size: b.len_bytes,
                kind,
            }
        })
        .collect();

    let binding_refs: Vec<&dyn Binding> =
        ref_bindings.iter().map(|b| -> &dyn Binding { b }).collect();

    cmd.dispatch_with(vk_kernel, grid, &binding_refs, params)
        .map_err(|e| convert_vk_error(e, max_bindings))
}

fn dispatch_indirect_stack(
    cmd: &mut CommandList,
    vk_kernel: &Kernel,
    bindings: &[BufferRef<'_>],
    params: &[u8],
    indirect_binding: &dyn Binding,
    max_bindings: usize,
) -> Result<(), DeviceError> {
    let mut ref_bindings = [RefBinding {
        buffer: vk::Handle::from_raw(0),
        offset: 0,
        size: 0,
        kind: BindingType::Storage,
    }; MAX_STACK_BINDINGS];

    for (idx, b) in bindings.iter().enumerate() {
        let kind = vk_kernel
            .binding_kind_at(idx)
            .unwrap_or(BindingType::Storage);
        if let Some(slot) = ref_bindings.get_mut(idx) {
            *slot = RefBinding {
                buffer: vk::Handle::from_raw(b.buffer.handle().0),
                offset: b
                    .buffer
                    .suballocation_offset_bytes()
                    .saturating_add(b.offset_bytes),
                size: b.len_bytes,
                kind,
            };
        }
    }

    let stack_refs: [&dyn Binding; MAX_STACK_BINDINGS] = [
        &ref_bindings[0],
        &ref_bindings[1],
        &ref_bindings[2],
        &ref_bindings[3],
        &ref_bindings[4],
        &ref_bindings[5],
        &ref_bindings[6],
        &ref_bindings[7],
        &ref_bindings[8],
        &ref_bindings[9],
        &ref_bindings[10],
        &ref_bindings[11],
        &ref_bindings[12],
        &ref_bindings[13],
        &ref_bindings[14],
        &ref_bindings[15],
    ];
    let slice = stack_refs.get(..bindings.len()).unwrap_or(&[]);
    cmd.dispatch_indirect_with(vk_kernel, slice, params, indirect_binding, 0)
        .map_err(|e| convert_vk_error(e, max_bindings))
}

fn dispatch_indirect_heap(
    cmd: &mut CommandList,
    vk_kernel: &Kernel,
    bindings: &[BufferRef<'_>],
    params: &[u8],
    indirect_binding: &dyn Binding,
    max_bindings: usize,
) -> Result<(), DeviceError> {
    let ref_bindings: Vec<RefBinding> = bindings
        .iter()
        .enumerate()
        .map(|(idx, b)| {
            let kind = vk_kernel
                .binding_kind_at(idx)
                .unwrap_or(BindingType::Storage);
            RefBinding {
                buffer: vk::Handle::from_raw(b.buffer.handle().0),
                offset: b
                    .buffer
                    .suballocation_offset_bytes()
                    .saturating_add(b.offset_bytes),
                size: b.len_bytes,
                kind,
            }
        })
        .collect();

    let binding_refs: Vec<&dyn Binding> =
        ref_bindings.iter().map(|b| -> &dyn Binding { b }).collect();

    cmd.dispatch_indirect_with(vk_kernel, &binding_refs, params, indirect_binding, 0)
        .map_err(|e| convert_vk_error(e, max_bindings))
}

#[cfg(test)]
mod tests {
    use crate::{
        buffer::{BufferRef, DeviceBuffer},
        recorder::CommandRecorder,
        vulkan::{Context, MemoryPolicy},
    };

    #[test]
    fn copy_between_disjoint_heap_suballocations_on_same_vk_buffer_succeeds()
    -> crate::vulkan::Result<()> {
        let ctx = Context::new()?;
        let heap = ctx.heap(MemoryPolicy::Upload, 4096)?;
        let src = heap.storage::<u32>(16)?;
        let dst = heap.storage::<u32>(16)?;
        let src_data: Vec<u32> = (1..=16).collect();
        src.write(&src_data)?;
        dst.write(&vec![0_u32; 16])?;

        assert_eq!(
            DeviceBuffer::handle(&src),
            DeviceBuffer::handle(&dst),
            "suballocations share the same underlying VkBuffer handle"
        );
        assert_ne!(
            DeviceBuffer::suballocation_offset_bytes(&src),
            DeviceBuffer::suballocation_offset_bytes(&dst),
        );

        let mut cmd = ctx.command_list()?;
        CommandRecorder::copy(&mut cmd, BufferRef::entire(&src), BufferRef::entire(&dst))
            .expect("disjoint suballocations on same VkBuffer must copy cleanly");
        cmd.submit()?.wait()?;
        assert_eq!(dst.read()?, src_data);

        // Overlapping self-copy on the same suballocation MUST be rejected.
        let mut cmd2 = ctx.command_list()?;
        let overlap_res = CommandRecorder::copy(
            &mut cmd2,
            BufferRef::slice(&src, 0, 32),
            BufferRef::slice(&src, 16, 32),
        );
        assert!(
            overlap_res.is_err(),
            "overlapping self-copy inside the same suballocation must fail"
        );
        Ok(())
    }
}
