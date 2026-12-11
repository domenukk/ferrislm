//! Batched command recording, explicit synchronization, and queue submission.

pub mod image;
pub mod query;
pub mod recorder;
pub mod secondary;
pub mod sync;

use std::sync::Arc;

use ash::vk;
pub mod descriptor_cache;
pub(crate) use descriptor_cache::PersistentDescriptorCache as DescriptorCache;
pub use descriptor_cache::{BufferBindingKey, DescriptorCacheKey, PersistentDescriptorCache};
pub use image::ImageBarrier;
pub use query::QueryPool;
pub use recorder::VkSubmission;
pub use secondary::SecondaryCommandList;
pub use sync::{Fence, Stage, TimelineSemaphore};

use crate::vulkan::{Binding, BindingType, Dispatch, Error, Kernel, Result, context::Inner};

pub(crate) const DEFAULT_MAX_DESCRIPTOR_SETS: u32 = 4096;
pub(crate) const DEFAULT_MAX_STORAGE_BUFFERS: u32 = 16384;
pub(crate) const DEFAULT_MAX_UNIFORM_BUFFERS: u32 = 16384;
const MAX_AUTO_TIMESTAMPS: u32 = 512;
/// Guaranteed Vulkan inline `maxPushConstantsSize` budget before staging spill (`L172.E.1`).
pub const INLINE_PUSH_CONSTANT_BUDGET_BYTES: usize = 128;

mod transfer;
pub mod validate;
pub(crate) use validate::{
    ERR_DRIVER_ALLOCATED_ZERO_SETS, validate_bindings_and_push_constants, validate_dispatch_limits,
};

/// Inline push-constant recording telemetry for a [`CommandList`] pass (`L172.E.1`, `L173.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ConstantRecordingMetrics {
    /// Recorded dispatches carrying non-empty push-constant payloads.
    pub constant_dispatches: usize,
    /// Bytes pushed inline via `vkCmdPushConstants` within [`INLINE_PUSH_CONSTANT_BUDGET_BYTES`].
    pub inline_constant_bytes: usize,
}

/// Determines which queue family the command buffer is allocated from and submitted to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueType {
    /// The main compute queue for general execution.
    Compute,
    /// The dedicated transfer queue, if available. Falls back to compute.
    Transfer,
}

/// Lifecycle state of a recorded command buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CommandListState {
    Initial,
    Recording,
    Ended,
    Submitted,
}

/// A list of recorded GPU dispatches, copies, and barriers for batched execution.
///
/// Unlike [`Kernel::dispatch`], which submits each dispatch individually, a `CommandList`
/// records arbitrarily many dispatches and barriers into a single `VkCommandBuffer`, submits
/// them once, and synchronizes once.
pub struct CommandList {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) command_buffer: vk::CommandBuffer,
    pub(crate) descriptor_cache: DescriptorCache,
    pub(crate) fence: vk::Fence,
    pub(crate) fence_retired: std::sync::atomic::AtomicBool,
    pub(crate) state: CommandListState,
    pub(crate) dirty_since_barrier: bool,
    pub(crate) dirty_transfer_since_barrier: bool,
    pub(crate) dirty_compute_for_transfer: bool,
    pub(crate) bound_pipeline: vk::Pipeline,
    pub(crate) recorded_dispatches: usize,
    pub(crate) recorded_global_memory_barriers: usize,
    pub(crate) recorded_sub_buffer_barriers: Vec<(vk::Buffer, u64, u64)>,
    pub(crate) timestamp_pool: Option<QueryPool>,
    pub(crate) timestamp_labels: Vec<String>,
    pub(crate) target_queue: vk::Queue,
    pub(crate) queue_family: u32,
    pub(crate) queue_type: QueueType,
    pub(crate) trace: Option<crate::vulkan::trace::DispatchTrace>,
    pub(crate) constant_metrics: ConstantRecordingMetrics,
    pub(crate) deferred_segments: Vec<recorder::DeferredSegment>,
    pub(crate) segment_start_markers: (usize, usize, usize),
}

impl std::fmt::Debug for CommandList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommandList")
            .field("state", &self.state)
            .field("recorded_dispatches", &self.recorded_dispatches)
            .field("constant_metrics", &self.constant_metrics)
            .field("timestamps_recorded", &self.timestamp_labels.len())
            .field("queue_family", &self.queue_family)
            .field("queue_type", &self.queue_type)
            .finish_non_exhaustive()
    }
}

#[cfg(target_vendor = "apple")]
fn ensure_apple_interactive_qos() {
    thread_local! {
        static PROMOTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    PROMOTED.with(|done| {
        if !done.get() {
            // SAFETY: `pthread_set_qos_class_self_np` affects only the calling thread and accepts
            // `QOS_CLASS_USER_INTERACTIVE` with relative priority `0`.
            let rc = unsafe {
                libc::pthread_set_qos_class_self_np(
                    libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
                    0,
                )
            };
            if rc != 0 {
                tracing::trace!(rc, "pthread_set_qos_class_self_np returned non-zero");
            }
            done.set(true);
        }
    });
}

impl CommandList {
    pub(crate) fn new(ctx: &Arc<Inner>, queue_type: QueueType) -> Result<Self> {
        let (target_queue, queue_family) = match queue_type {
            QueueType::Compute => (ctx.compute_queue, ctx.queue_family),
            QueueType::Transfer => (
                ctx.transfer_queue.unwrap_or(ctx.compute_queue),
                ctx.transfer_queue_family.unwrap_or(ctx.queue_family),
            ),
        };
        Self::with_queue(ctx, target_queue, queue_family, queue_type)
    }

    pub(crate) fn with_queue(
        ctx: &Arc<Inner>,
        target_queue: vk::Queue,
        queue_family: u32,
        queue_type: QueueType,
    ) -> Result<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

        // SAFETY: Queue family index and device are valid.
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);

        // SAFETY: Pool was just created.
        let command_buffer = match unsafe { ctx.device.allocate_command_buffers(&alloc_info) } {
            Ok(buffers) => {
                if let Some(&buf) = buffers.first() {
                    buf
                } else {
                    // SAFETY: Destroy command pool on empty buffer allocation.
                    unsafe { ctx.device.destroy_command_pool(command_pool, None) };
                    return Err(Error::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED));
                }
            }
            Err(e) => {
                // SAFETY: Destroy command pool on buffer allocation error.
                unsafe { ctx.device.destroy_command_pool(command_pool, None) };
                return Err(e.into());
            }
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(DEFAULT_MAX_STORAGE_BUFFERS),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(DEFAULT_MAX_UNIFORM_BUFFERS),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(4096),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(4096),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(1024),
        ];

        let desc_pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(DEFAULT_MAX_DESCRIPTOR_SETS)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET);

        // SAFETY: Device is valid and pool sizes are valid.
        let descriptor_pool =
            match unsafe { ctx.device.create_descriptor_pool(&desc_pool_info, None) } {
                Ok(p) => p,
                Err(e) => {
                    // SAFETY: Destroy command pool on descriptor pool creation failure.
                    unsafe { ctx.device.destroy_command_pool(command_pool, None) };
                    return Err(e.into());
                }
            };

        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: Device is valid.
        let fence = match unsafe { ctx.device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: Descriptor pool was allocated above and must be destroyed on error.
                unsafe {
                    ctx.device.destroy_descriptor_pool(descriptor_pool, None);
                }
                // SAFETY: Command pool was allocated above and must be destroyed on error.
                unsafe {
                    ctx.device.destroy_command_pool(command_pool, None);
                }
                return Err(e.into());
            }
        };

        let mut descriptor_cache = DescriptorCache::new(descriptor_pool);
        descriptor_cache.set_push_descriptor_device(&ctx.instance, &ctx.device);

        let mut list = Self {
            ctx: Arc::clone(ctx),
            command_pool,
            command_buffer,
            descriptor_cache,
            fence,
            fence_retired: std::sync::atomic::AtomicBool::new(true),
            state: CommandListState::Initial,
            dirty_since_barrier: false,
            dirty_transfer_since_barrier: false,
            dirty_compute_for_transfer: false,
            bound_pipeline: vk::Pipeline::null(),
            recorded_dispatches: 0,
            recorded_global_memory_barriers: 0,
            recorded_sub_buffer_barriers: Vec::with_capacity(128),
            timestamp_pool: None,
            timestamp_labels: Vec::new(),
            target_queue,
            queue_family,
            queue_type,
            trace: None,
            constant_metrics: ConstantRecordingMetrics::default(),
            deferred_segments: Vec::new(),
            segment_start_markers: (0, 0, 0),
        };

        list.begin()?;
        Ok(list)
    }

    /// Returns the target queue this command list submits to.
    #[must_use]
    pub const fn target_queue(&self) -> vk::Queue {
        self.target_queue
    }

    /// Returns the queue family index used by this command list.
    #[must_use]
    pub const fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Returns the queue type of this command list.
    #[must_use]
    pub const fn queue_type(&self) -> QueueType {
        self.queue_type
    }

    /// Resets the command buffer and descriptor pool, opening the list for recording.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if buffer/pool reset
    /// fails.
    pub fn begin(&mut self) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        ensure_apple_interactive_qos();

        self.ctx.check_not_lost()?;

        if self.state == CommandListState::Submitted {
            self.wait_fence_timeout()?;
        }
        self.clear_unsubmitted_segments();

        // SAFETY: Command pool was created with `RESET_COMMAND_BUFFER`; resetting the single
        // command buffer avoids walking pool chunk lists every single-token decode step.
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())?;
        }

        self.descriptor_cache.flush_retired_sets(&self.ctx.device);
        if self.descriptor_cache.should_reset() {
            self.descriptor_cache.reset(&self.ctx.device)?;
        }

        if self.ctx.has_host_query_reset
            && let Some(ref pool) = self.timestamp_pool
        {
            // SAFETY: Logical device enabled `hostQueryReset` (`VkPhysicalDeviceHostQueryResetFeatures`).
            unsafe {
                self.ctx
                    .device
                    .reset_query_pool(pool.raw(), 0, pool.count());
            }
        }

        let begin_info = vk::CommandBufferBeginInfo::default();
        // SAFETY: Command buffer is valid and begin_info is valid.
        unsafe {
            self.ctx
                .device
                .begin_command_buffer(self.command_buffer, &begin_info)?;
        }

        if !self.ctx.has_host_query_reset
            && let Some(ref pool) = self.timestamp_pool
        {
            // SAFETY: Command buffer is recording; resetting via `cmd_reset_query_pool` avoids
            // requiring `VK_EXT_host_query_reset` / Vulkan 1.2 `hostQueryReset`.
            unsafe {
                self.ctx.device.cmd_reset_query_pool(
                    self.command_buffer,
                    pool.raw(),
                    0,
                    pool.count(),
                );
            }
        }

        self.state = CommandListState::Recording;
        self.dirty_since_barrier = false;
        self.dirty_transfer_since_barrier = false;
        self.dirty_compute_for_transfer = false;
        self.bound_pipeline = vk::Pipeline::null();
        self.recorded_dispatches = 0;
        self.recorded_global_memory_barriers = 0;
        self.recorded_sub_buffer_barriers.clear();
        self.constant_metrics = ConstantRecordingMetrics::default();
        self.timestamp_labels.clear();
        self.segment_start_markers = (0, 0, 0);
        if let Some(ref mut t) = self.trace {
            t.events.clear();
        }
        Ok(())
    }

    /// Returns inline push-constant recording metrics accumulated since [`Self::begin`] (`L172.E.1`, `L173.D.2`).
    #[must_use]
    pub const fn constant_recording_metrics(&self) -> ConstantRecordingMetrics {
        self.constant_metrics
    }

    /// Enables or disables structured dispatch tracing (`docs/design/conformance_and_benchmarks.md` §9.10, I4).
    pub fn enable_tracing(&mut self, enable: bool) {
        if enable {
            if self.trace.is_none() {
                self.trace = Some(crate::vulkan::trace::DispatchTrace::new());
            }
        } else {
            self.trace = None;
        }
    }

    /// Returns a reference to the recorded dispatch trace, if tracing was enabled.
    #[must_use]
    pub const fn trace(&self) -> Option<&crate::vulkan::trace::DispatchTrace> {
        self.trace.as_ref()
    }

    /// Takes the recorded dispatch trace out of the command list.
    pub const fn take_trace(&mut self) -> Option<crate::vulkan::trace::DispatchTrace> {
        self.trace.take()
    }

    /// Explicitly resets the descriptor cache and its backing descriptor pool.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if recording is active, or a Vulkan error on failure.
    pub fn reset_descriptor_cache(&mut self) -> Result<()> {
        if self.state == CommandListState::Recording {
            return Err(Error::CommandListState(
                "cannot reset descriptor cache while recording".to_owned(),
            ));
        }
        self.descriptor_cache.reset(&self.ctx.device)
    }

    /// Returns the total number of descriptor set allocations performed by this command list (`L89.B.1`).
    #[must_use]
    pub const fn descriptor_set_allocations(&self) -> u64 {
        self.descriptor_cache.descriptor_set_allocations()
    }

    /// Returns the total number of descriptor pool resets performed by this command list (`L89.B.1`).
    #[must_use]
    pub const fn descriptor_pool_resets(&self) -> u64 {
        self.descriptor_cache.descriptor_pool_resets()
    }

    /// Resets the descriptor allocation and reset counters to zero (`L89.B.1`).
    pub const fn reset_descriptor_allocation_counters(&mut self) {
        self.descriptor_cache.reset_allocation_counters();
    }

    /// Records a kernel dispatch with the given bindings and strongly-typed push constants `P`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost, or a push-constant/binding
    /// validation [`Error`] if `size_of::<P>()` does not match the shader's push constant block.
    pub fn dispatch_pushed<P: crate::layout::ShaderType>(
        &mut self,
        kernel: &Kernel,
        grid: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &P,
    ) -> Result<()> {
        self.dispatch_with(kernel, grid, bindings, bytemuck::bytes_of(push_constants))
    }

    /// Resets the command list back to an empty recording state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if reset fails.
    pub fn reset(&mut self) -> Result<()> {
        self.begin()
    }

    /// Records a kernel dispatch with the provided bindings.
    ///
    /// # Errors
    ///
    /// Returns an error if the list is not recording, bindings are invalid or misaligned,
    /// or descriptor allocation fails.
    pub fn dispatch(
        &mut self,
        kernel: &Kernel,
        dispatch: Dispatch,
        bindings: &[&dyn Binding],
    ) -> Result<()> {
        self.dispatch_with(kernel, dispatch, bindings, &[])
    }

    fn bind_pipeline_and_push_constants(
        &mut self,
        kernel: &Kernel,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
    ) -> Result<()> {
        if self.bound_pipeline != kernel.raw_pipeline() {
            // SAFETY: Command buffer is recording and pipeline is valid.
            unsafe {
                self.ctx.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    kernel.raw_pipeline(),
                );
            }
            self.bound_pipeline = kernel.raw_pipeline();
        }
        self.descriptor_cache.record_push_or_bind_descriptors(
            &self.ctx.instance,
            &self.ctx.device,
            self.command_buffer,
            kernel,
            bindings,
            false,
        )?;
        if !push_constants.is_empty() {
            self.constant_metrics.constant_dispatches += 1;
            self.constant_metrics.inline_constant_bytes = self
                .constant_metrics
                .inline_constant_bytes
                .saturating_add(push_constants.len());
            // SAFETY: Push constants fit within layout limits and match stage flags.
            unsafe {
                self.ctx.device.cmd_push_constants(
                    self.command_buffer,
                    kernel.raw_pipeline_layout(),
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
        }
        Ok(())
    }

    /// Records a kernel dispatch with bindings and push constants.
    ///
    /// # Errors
    ///
    /// Returns an error if the list is not recording, bindings are invalid or misaligned,
    /// push constants are sized incorrectly, or descriptor allocation fails.
    pub fn dispatch_with(
        &mut self,
        kernel: &Kernel,
        dispatch: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
    ) -> Result<()> {
        // No queue-family guard here: `plan_queues` only selects a secondary queue family that
        // supports both TRANSFER and COMPUTE, so dispatches recorded on the transfer list are
        // valid on every family this list can target (`AsyncQueueGraph` relies on that).
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(Error::CommandListState(
                "cannot dispatch: command list is not in the recording state; call begin() first"
                    .to_owned(),
            ));
        }

        validate_bindings_and_push_constants(&self.ctx, kernel, bindings, push_constants)?;
        validate_dispatch_limits(&self.ctx, dispatch)?;

        if dispatch.is_empty() {
            return Ok(());
        }

        self.bind_pipeline_and_push_constants(kernel, bindings, push_constants)?;

        // SAFETY: Dispatch dimensions have been validated against device limits.
        unsafe {
            self.ctx
                .device
                .cmd_dispatch(self.command_buffer, dispatch.x, dispatch.y, dispatch.z);
        }

        if let Some(ref mut trace) = self.trace {
            trace.record_dispatch_with_access(
                kernel.name().to_owned(),
                [dispatch.x, dispatch.y, dispatch.z],
                push_constants,
                bindings,
                |idx| kernel.is_binding_write(idx),
            );
            trace.set_last_dispatch_pipeline(vk::Handle::as_raw(kernel.raw_pipeline()));
        }

        self.dirty_since_barrier = true;
        self.dirty_compute_for_transfer = true;
        self.recorded_dispatches += 1;
        Ok(())
    }

    /// Records an indirect compute dispatch using dispatch parameters read from a GPU buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the list is not recording, bindings are invalid or misaligned,
    /// or the indirect buffer slice is out of bounds.
    pub fn dispatch_indirect(
        &mut self,
        kernel: &Kernel,
        bindings: &[&dyn Binding],
        indirect_buffer: &dyn Binding,
        offset_bytes: u64,
    ) -> Result<()> {
        self.dispatch_indirect_with(kernel, bindings, &[], indirect_buffer, offset_bytes)
    }

    /// Records an indirect compute dispatch with bindings and push constants.
    ///
    /// # Errors
    ///
    /// Returns an error if the list is not recording, bindings are invalid or misaligned,
    /// push constants are sized incorrectly, or the indirect buffer slice is out of bounds.
    pub fn dispatch_indirect_with(
        &mut self,
        kernel: &Kernel,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
        indirect_buffer: &dyn Binding,
        offset_bytes: u64,
    ) -> Result<()> {
        // No queue-family guard here: `plan_queues` only selects a secondary queue family that
        // supports both TRANSFER and COMPUTE, so dispatches recorded on the transfer list are
        // valid on every family this list can target (`AsyncQueueGraph` relies on that).
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(Error::CommandListState(
                "cannot dispatch: command list is not in the recording state; call begin() first"
                    .to_owned(),
            ));
        }

        validate_bindings_and_push_constants(&self.ctx, kernel, bindings, push_constants)?;

        let total_indirect_offset = indirect_buffer.offset_bytes() + offset_bytes;
        if !total_indirect_offset.is_multiple_of(4) {
            return Err(Error::MisalignedBufferOffset {
                offset: total_indirect_offset,
                alignment: 4,
                kind: BindingType::Storage,
            });
        }

        if offset_bytes
            .checked_add(12)
            .is_none_or(|end| end > indirect_buffer.size_bytes())
        {
            let len = usize::try_from(indirect_buffer.size_bytes()).unwrap_or_else(|e| {
                tracing::trace!(error = %e, "indirect buffer size exceeds usize");
                usize::MAX
            });
            let offset = usize::try_from(offset_bytes).unwrap_or_else(|e| {
                tracing::trace!(error = %e, "indirect buffer offset exceeds usize");
                usize::MAX
            });
            return Err(Error::OutOfBounds {
                offset,
                requested: 12,
                len,
            });
        }

        self.bind_pipeline_and_push_constants(kernel, bindings, push_constants)?;

        // SAFETY: Indirect buffer and offset have been validated against device alignment and size.
        unsafe {
            self.ctx.device.cmd_dispatch_indirect(
                self.command_buffer,
                indirect_buffer.raw_buffer(),
                total_indirect_offset,
            );
        }

        if let Some(ref mut trace) = self.trace {
            trace.record_dispatch_with_access(
                format!("{}_indirect", kernel.name()),
                [0, 0, 0],
                push_constants,
                bindings,
                |idx| kernel.is_binding_write(idx),
            );
            trace.set_last_dispatch_pipeline(vk::Handle::as_raw(kernel.raw_pipeline()));
        }

        self.dirty_since_barrier = true;
        self.dirty_compute_for_transfer = true;
        self.recorded_dispatches += 1;
        Ok(())
    }

    /// The number of dispatches recorded in this list so far.
    #[must_use]
    pub const fn recorded_dispatches(&self) -> usize {
        self.recorded_dispatches
    }

    /// Ends recording on this command buffer, sealing it for submission or replay.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if ending fails.
    pub fn end(&mut self) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Ok(());
        }

        // SAFETY: Buffer is valid and currently recording.
        unsafe {
            self.ctx.device.end_command_buffer(self.command_buffer)?;
        }

        self.state = CommandListState::Ended;
        Ok(())
    }

    /// Returns whether this command list is actively recording.
    #[must_use]
    pub const fn is_recording(&self) -> bool {
        matches!(self.state, CommandListState::Recording)
    }

    /// Returns whether this command list has ended recording.
    #[must_use]
    pub const fn is_ended(&self) -> bool {
        matches!(self.state, CommandListState::Ended)
    }

    /// Returns whether this command list has been submitted to a queue.
    #[must_use]
    pub const fn is_submitted(&self) -> bool {
        matches!(self.state, CommandListState::Submitted)
    }

    /// Returns the raw Vulkan command buffer handle.
    #[must_use]
    pub const fn raw_command_buffer(&self) -> vk::CommandBuffer {
        self.command_buffer
    }

    /// Executes recorded secondary command buffers as a batch.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording,
    /// or a Vulkan error if execution fails.
    pub fn execute_commands(&mut self, secondary_lists: &[&SecondaryCommandList]) -> Result<()> {
        if let [single] = secondary_lists {
            return self.execute_secondary(single);
        }
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(Error::CommandListState(
                "cannot execute commands: command list is not in recording state".to_owned(),
            ));
        }
        if secondary_lists.is_empty() {
            return Ok(());
        }
        for s in secondary_lists {
            if !s.is_ended() {
                return Err(Error::CommandListState(
                    "cannot execute secondary command list: recording has not ended".to_owned(),
                ));
            }
        }

        let raw_buffers: Vec<vk::CommandBuffer> = secondary_lists
            .iter()
            .map(|s| s.raw_command_buffer())
            .collect();

        // SAFETY: All secondary command buffers are ended and valid.
        unsafe {
            self.ctx
                .device
                .cmd_execute_commands(self.command_buffer, &raw_buffers);
        }

        // Vulkan Spec §6.7: `vkCmdExecuteCommands` invalidates primary bound pipeline state.
        self.bound_pipeline = vk::Pipeline::null();
        for s in secondary_lists {
            self.recorded_dispatches += s.recorded_dispatches();
        }
        self.dirty_since_barrier = true;
        self.dirty_transfer_since_barrier = true;
        self.dirty_compute_for_transfer = true;

        Ok(())
    }

    /// Executes a single recorded secondary command buffer with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording,
    /// if `secondary` has not ended recording, or a Vulkan error if execution fails.
    pub fn execute_secondary(&mut self, secondary: &SecondaryCommandList) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(Error::CommandListState(
                "cannot execute commands: command list is not in recording state".to_owned(),
            ));
        }
        if !secondary.is_ended() {
            return Err(Error::CommandListState(
                "cannot execute secondary command list: recording has not ended".to_owned(),
            ));
        }

        let raw_buffers = [secondary.raw_command_buffer()];

        // SAFETY: Secondary command buffer is ended and valid while primary list is recording.
        unsafe {
            self.ctx
                .device
                .cmd_execute_commands(self.command_buffer, &raw_buffers);
        }

        // Vulkan Spec §6.7: `vkCmdExecuteCommands` invalidates primary bound pipeline state.
        self.bound_pipeline = vk::Pipeline::null();
        self.recorded_dispatches += secondary.recorded_dispatches();
        self.dirty_since_barrier = true;
        self.dirty_transfer_since_barrier = true;
        self.dirty_compute_for_transfer = true;

        Ok(())
    }
}

impl Drop for CommandList {
    fn drop(&mut self) {
        if self.is_submitted()
            && !self
                .fence_retired
                .load(std::sync::atomic::Ordering::Acquire)
            && !self.ctx.is_lost()
        {
            // Probe non-blocking completion first so dropping an already-signaled submission
            // avoids a blocking kernel fence-wait round-trip.
            // SAFETY: `self.fence` is a valid live handle created on `self.ctx.device`.
            let already_done = matches!(
                unsafe { self.ctx.device.get_fence_status(self.fence) },
                Ok(true)
            );
            if !already_done {
                let timeout_ns = self.timeout_ns();
                // SAFETY: Wait for genuinely in-flight fence before destroying command pool.
                let wait_res = unsafe {
                    self.ctx
                        .device
                        .wait_for_fences(&[self.fence], true, timeout_ns)
                };
                if let Err(e) = wait_res {
                    tracing::warn!(
                        "wait_for_fences failed in CommandList drop ({e}); idling device"
                    );
                    // SAFETY: Device is owned by `self.ctx` and live during `CommandList` drop.
                    let idle_res = unsafe { self.ctx.device.device_wait_idle() };
                    if let Err(idle_err) = idle_res {
                        tracing::error!("device_wait_idle failed in CommandList drop: {idle_err}");
                    }
                }
            }
            self.fence_retired
                .store(true, std::sync::atomic::Ordering::Release);
            self.state = CommandListState::Ended;
        } else if self.is_submitted() {
            self.state = CommandListState::Ended;
        }
        self.clear_unsubmitted_segments();
        // SAFETY: Destroy fence.
        unsafe {
            self.ctx.device.destroy_fence(self.fence, None);
        }
        self.descriptor_cache.destroy(&self.ctx.device);
        // SAFETY: Destroy command pool.
        unsafe {
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::Context;

    #[test]
    fn test_inline_constant_recording_metrics_reset_on_command_list() -> Result<()> {
        const WGSL: &str = include_str!("../../../tests/shaders/write_param.tmpl.wgsl");
        let ctx = Context::new()?;
        let (k, b) = (ctx.kernel(WGSL)?, ctx.storage_from(&[0_u32, 0_u32])?);
        let mut cmd = ctx.command_list()?;
        assert_eq!(
            cmd.constant_recording_metrics(),
            ConstantRecordingMetrics::default()
        );
        cmd.dispatch_pushed(&k, Dispatch::x(1), &[&b], &[0_u32, 11, 0, 0])?;
        cmd.dispatch_pushed(&k, Dispatch::x(1), &[&b], &[1_u32, 29, 0, 0])?;
        assert_eq!(
            cmd.constant_recording_metrics(),
            ConstantRecordingMetrics {
                constant_dispatches: 2,
                inline_constant_bytes: 32,
            }
        );
        cmd.submit()?.wait()?;
        assert_eq!(b.read()?, vec![11_u32, 29_u32]);
        cmd.begin()?;
        assert_eq!(
            cmd.constant_recording_metrics(),
            ConstantRecordingMetrics::default()
        );
        Ok(())
    }

    #[test]
    fn test_deferred_custom_segments_execute_in_recorded_order_and_clear_on_reset() -> Result<()> {
        const WGSL: &str = include_str!("../../../tests/shaders/write_param.tmpl.wgsl");
        let ctx = Context::new()?;
        let kernel = ctx.kernel(WGSL)?;
        let shared = Arc::new(ctx.storage_from(&[0_u32, 0_u32])?);
        let ran = Arc::new(std::sync::atomic::AtomicU32::new(0));

        // 1. Verify Vulkan(write 17) -> Deferred(observe 17, write 55) -> Vulkan(overwrite 99).
        let mut cmd = ctx.command_list()?;
        cmd.dispatch_pushed(&kernel, Dispatch::x(1), &[&*shared], &[0_u32, 17, 0, 0])?;
        let (shared_cb, ran_cb) = (Arc::clone(&shared), Arc::clone(&ran));
        cmd.record_deferred_host_callback_for_test(move || {
            let vals = shared_cb.read()?;
            assert_eq!(
                vals[0], 17,
                "preceding Vulkan segment must finish before deferred custom segment runs"
            );
            shared_cb.write(&[55_u32, vals[0] + 100])?;
            ran_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        })?;
        assert_eq!(
            ran.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "deferred custom segment must not execute during recording"
        );
        assert_eq!(shared.read()?, vec![0_u32, 0_u32]);
        cmd.dispatch_pushed(&kernel, Dispatch::x(1), &[&*shared], &[0_u32, 99, 0, 0])?;
        cmd.submit()?.wait()?;
        assert_eq!(ran.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(
            shared.read()?,
            vec![99_u32, 117_u32],
            "trailing Vulkan segment must overwrite slot 0 after deferred segment, preserving slot 1"
        );

        // 2. Verify reset() and Drop clean up unsubmitted split segments without executing them.
        cmd.begin()?;
        cmd.dispatch_pushed(&kernel, Dispatch::x(1), &[&*shared], &[0_u32, 7, 0, 0])?;
        let ran_reset = Arc::clone(&ran);
        cmd.record_deferred_host_callback_for_test(move || {
            ran_reset.fetch_add(10, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        })?;
        cmd.reset()?;
        assert_eq!(ran.load(std::sync::atomic::Ordering::SeqCst), 1);

        cmd.dispatch_pushed(&kernel, Dispatch::x(1), &[&*shared], &[0_u32, 8, 0, 0])?;
        let ran_drop = Arc::clone(&ran);
        cmd.record_deferred_host_callback_for_test(move || {
            ran_drop.fetch_add(100, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        })?;
        drop(cmd);
        assert_eq!(ran.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(shared.read()?, vec![99_u32, 117_u32]);
        Ok(())
    }

    /// A command list may hold more sealed segments than the 64 uncommitted `MTLCommandBuffer`s
    /// a Metal queue hands out; with MoltenVK prefill mode and without `SPLIT_SEGMENT_USAGE` this
    /// recording blocked forever in `vkBeginCommandBuffer` (`L184.F`).
    #[test]
    fn test_deferred_segments_beyond_metal_command_buffer_budget_do_not_deadlock() -> Result<()> {
        const WGSL: &str = include_str!("../../../tests/shaders/write_param.tmpl.wgsl");
        const SEGMENTS: u32 = 96;
        const TAIL_VALUE: u32 = 4242;
        let ctx = Context::new()?;
        let kernel = ctx.kernel(WGSL)?;
        let shared = Arc::new(ctx.storage_from(&[0_u32, 0_u32])?);
        let ran = Arc::new(std::sync::atomic::AtomicU32::new(0));

        let mut cmd = ctx.command_list()?;
        for seg in 1..=SEGMENTS {
            cmd.dispatch_pushed(&kernel, Dispatch::x(1), &[&*shared], &[0_u32, seg, 0, 0])?;
            let (shared_cb, ran_cb) = (Arc::clone(&shared), Arc::clone(&ran));
            cmd.record_deferred_host_callback_for_test(move || {
                assert_eq!(
                    shared_cb.read()?[0],
                    seg,
                    "every Vulkan segment must finish before its deferred custom segment runs"
                );
                ran_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            })?;
        }
        cmd.dispatch_pushed(
            &kernel,
            Dispatch::x(1),
            &[&*shared],
            &[1_u32, TAIL_VALUE, 0, 0],
        )?;
        cmd.submit()?.wait()?;
        assert_eq!(ran.load(std::sync::atomic::Ordering::SeqCst), SEGMENTS);
        assert_eq!(shared.read()?, vec![SEGMENTS, TAIL_VALUE]);
        Ok(())
    }
}
