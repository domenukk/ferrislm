//! Secondary command buffers for recorded dispatch reuse.

use std::sync::Arc;

use ash::vk::{self, Handle};

use super::{
    DEFAULT_MAX_DESCRIPTOR_SETS, DEFAULT_MAX_STORAGE_BUFFERS, DEFAULT_MAX_UNIFORM_BUFFERS,
    DescriptorCache, sync::Stage, validate_bindings_and_push_constants, validate_dispatch_limits,
};
use crate::vulkan::{
    Binding, BindingType, Context, Dispatch, Error, Kernel, Result, context::Inner,
};

/// A secondary command buffer for recording reusable sequences of dispatches.
pub struct SecondaryCommandList {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) command_buffer: vk::CommandBuffer,
    pub(crate) descriptor_cache: DescriptorCache,
    pub(crate) bound_pipeline: vk::Pipeline,
    pub(crate) is_recording: bool,
    pub(crate) is_ended: bool,
    pub(crate) recorded_dispatches: usize,
}

impl std::fmt::Debug for SecondaryCommandList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecondaryCommandList")
            .field("is_recording", &self.is_recording)
            .field("is_ended", &self.is_ended)
            .field("recorded_dispatches", &self.recorded_dispatches)
            .finish_non_exhaustive()
    }
}

impl SecondaryCommandList {
    /// Creates a new [`SecondaryCommandList`] using the provided context.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if allocation fails.
    pub fn new(ctx: &Context) -> Result<Self> {
        ctx.secondary_command_list()
    }

    pub(crate) fn new_inner(ctx: &Arc<Inner>) -> Result<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

        // SAFETY: Queue family index and device are valid.
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::SECONDARY)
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

        // SAFETY: Device is valid and pool sizes are non-zero.
        let descriptor_pool =
            match unsafe { ctx.device.create_descriptor_pool(&desc_pool_info, None) } {
                Ok(pool) => pool,
                Err(e) => {
                    // SAFETY: Destroy command pool if descriptor pool creation fails.
                    unsafe { ctx.device.destroy_command_pool(command_pool, None) };
                    return Err(e.into());
                }
            };

        let inheritance = vk::CommandBufferInheritanceInfo::default();
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
            .inheritance_info(&inheritance);

        // SAFETY: Buffer was just allocated and begin_info is valid.
        if let Err(e) = unsafe { ctx.device.begin_command_buffer(command_buffer, &begin_info) } {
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

        Ok(Self {
            ctx: Arc::clone(ctx),
            command_pool,
            command_buffer,
            descriptor_cache: DescriptorCache::new(descriptor_pool),
            bound_pipeline: vk::Pipeline::null(),
            is_recording: true,
            is_ended: false,
            recorded_dispatches: 0,
        })
    }

    /// Returns the raw Vulkan secondary command buffer handle.
    #[must_use]
    pub const fn raw_command_buffer(&self) -> vk::CommandBuffer {
        self.command_buffer
    }

    /// Records a compute dispatch into this secondary command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if recording has ended, binding count/alignment is invalid,
    /// or Vulkan allocation fails.
    pub fn dispatch(
        &mut self,
        kernel: &Kernel,
        dispatch: Dispatch,
        bindings: &[&dyn Binding],
    ) -> Result<()> {
        self.dispatch_with_push_constants(kernel, dispatch, bindings, &[])
    }

    /// Records a compute dispatch with push constants into this secondary command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if recording has ended, binding count/alignment is invalid,
    /// push constants size is incorrect, or Vulkan allocation fails.
    pub fn dispatch_with_push_constants(
        &mut self,
        kernel: &Kernel,
        dispatch: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
    ) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording {
            return Err(Error::CommandListState(
                "cannot dispatch: secondary command list is not in recording state".to_owned(),
            ));
        }

        validate_bindings_and_push_constants(&self.ctx, kernel, bindings, push_constants)?;
        validate_dispatch_limits(&self.ctx, dispatch)?;

        let descriptor_set =
            self.descriptor_cache
                .get_or_create(&self.ctx.device, kernel, bindings)?;

        if self.bound_pipeline != kernel.raw_pipeline() {
            // SAFETY: Buffer is currently recording and pipeline is valid.
            unsafe {
                self.ctx.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    kernel.raw_pipeline(),
                );
            }
            self.bound_pipeline = kernel.raw_pipeline();
        }

        let sets = [descriptor_set];
        // SAFETY: Pipeline layout and descriptor set are valid and compatible.
        unsafe {
            self.ctx.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                kernel.raw_pipeline_layout(),
                0,
                &sets,
                &[],
            );
        }

        if !push_constants.is_empty() {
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

        // SAFETY: Dispatch dimensions have been validated against device limits.
        unsafe {
            self.ctx
                .device
                .cmd_dispatch(self.command_buffer, dispatch.x, dispatch.y, dispatch.z);
        }

        self.recorded_dispatches += 1;
        Ok(())
    }

    /// Records an indirect compute dispatch into this secondary command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if recording has ended, binding count/alignment is invalid,
    /// or Vulkan allocation fails.
    pub fn dispatch_indirect(
        &mut self,
        kernel: &Kernel,
        bindings: &[&dyn Binding],
        indirect_buffer: &dyn Binding,
        offset_bytes: u64,
    ) -> Result<()> {
        self.dispatch_indirect_with(kernel, bindings, &[], indirect_buffer, offset_bytes)
    }

    /// Records an indirect compute dispatch with push constants into this secondary command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if recording has ended, bindings are invalid or misaligned,
    /// push constants are sized incorrectly, or the indirect buffer slice is out of bounds.
    pub fn dispatch_indirect_with(
        &mut self,
        kernel: &Kernel,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
        indirect_buffer: &dyn Binding,
        offset_bytes: u64,
    ) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording {
            return Err(Error::CommandListState(
                "cannot dispatch: secondary command list is not in recording state".to_owned(),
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

        let descriptor_set =
            self.descriptor_cache
                .get_or_create(&self.ctx.device, kernel, bindings)?;

        if self.bound_pipeline != kernel.raw_pipeline() {
            // SAFETY: Buffer is currently recording and pipeline is valid.
            unsafe {
                self.ctx.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    kernel.raw_pipeline(),
                );
            }
            self.bound_pipeline = kernel.raw_pipeline();
        }

        let sets = [descriptor_set];
        // SAFETY: Pipeline layout and descriptor set are valid and compatible.
        unsafe {
            self.ctx.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                kernel.raw_pipeline_layout(),
                0,
                &sets,
                &[],
            );
        }

        if !push_constants.is_empty() {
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

        // SAFETY: Indirect buffer and offset have been validated against device alignment and size.
        unsafe {
            self.ctx.device.cmd_dispatch_indirect(
                self.command_buffer,
                indirect_buffer.raw_buffer(),
                total_indirect_offset,
            );
        }

        self.recorded_dispatches += 1;
        Ok(())
    }

    /// Records an execution and memory barrier across all compute writes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording.
    pub fn barrier_compute(&mut self) -> Result<()> {
        self.barrier(Stage::Compute, Stage::Compute)
    }

    /// Records an execution and memory barrier between two pipeline stages.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording.
    pub fn barrier(&mut self, src_stage: Stage, dst_stage: Stage) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording {
            return Err(Error::CommandListState(
                "cannot insert barrier: secondary command list is not in recording state"
                    .to_owned(),
            ));
        }

        let (src_p_stage, src_access) = src_stage.to_vk();
        let (dst_p_stage, dst_access) = dst_stage.to_vk();

        let memory_barrier = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);

        let memory_barriers = [memory_barrier];

        // SAFETY: Buffer is currently recording.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                self.command_buffer,
                src_p_stage,
                dst_p_stage,
                vk::DependencyFlags::empty(),
                &memory_barriers,
                &[],
                &[],
            );
        }

        Ok(())
    }

    /// Records a buffer copy command from `src` to `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording.
    pub fn copy_buffer(
        &mut self,
        src: &dyn Binding,
        dst: &dyn Binding,
        size_bytes: u64,
    ) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording {
            return Err(Error::CommandListState(
                "cannot copy: secondary command list is not in recording state".to_owned(),
            ));
        }

        if size_bytes == 0 {
            return Ok(());
        }

        let region = vk::BufferCopy::default()
            .src_offset(src.offset_bytes())
            .dst_offset(dst.offset_bytes())
            .size(size_bytes);

        // SAFETY: Both buffers are valid and non-overlapping within this copy region.
        unsafe {
            self.ctx.device.cmd_copy_buffer(
                self.command_buffer,
                src.raw_buffer(),
                dst.raw_buffer(),
                &[region],
            );
        }

        Ok(())
    }

    /// Copies data between two bindings using the smaller of their sizes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording.
    pub fn copy(&mut self, src: &dyn Binding, dst: &dyn Binding) -> Result<()> {
        let size = src.size_bytes().min(dst.size_bytes());
        self.copy_buffer(src, dst, size)
    }

    /// Ends recording on this secondary command buffer, sealing it for replay.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if ending fails.
    pub fn end(&mut self) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording {
            return Ok(());
        }

        // SAFETY: Buffer is valid and currently recording.
        unsafe {
            self.ctx.device.end_command_buffer(self.command_buffer)?;
        }

        self.is_recording = false;
        self.is_ended = true;
        Ok(())
    }

    /// Resets this secondary command buffer and its descriptor pool for re-recording.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the context is lost, or a Vulkan error if reset fails.
    pub fn reset(&mut self) -> Result<()> {
        self.ctx.check_not_lost()?;

        // SAFETY: Reset command pool and buffer.
        unsafe {
            self.ctx.device.reset_command_pool(
                self.command_pool,
                vk::CommandPoolResetFlags::RELEASE_RESOURCES,
            )?;
        }

        self.descriptor_cache.flush_retired_sets(&self.ctx.device);
        if self.descriptor_cache.should_reset() {
            self.descriptor_cache.reset(&self.ctx.device)?;
        }

        let inheritance = vk::CommandBufferInheritanceInfo::default();
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
            .inheritance_info(&inheritance);

        // SAFETY: Buffer is valid and ready to begin recording.
        unsafe {
            self.ctx
                .device
                .begin_command_buffer(self.command_buffer, &begin_info)?;
        }

        self.bound_pipeline = vk::Pipeline::null();
        self.is_recording = true;
        self.is_ended = false;
        self.recorded_dispatches = 0;
        Ok(())
    }

    /// Returns whether this secondary command list is actively recording.
    #[must_use]
    pub const fn is_recording(&self) -> bool {
        self.is_recording
    }

    /// Returns whether this secondary command list has ended recording.
    #[must_use]
    pub const fn is_ended(&self) -> bool {
        self.is_ended
    }

    /// The number of dispatches recorded in this secondary command list.
    #[must_use]
    pub const fn recorded_dispatches(&self) -> usize {
        self.recorded_dispatches
    }

    /// Records commands into this secondary command buffer using the provided closure.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if recording is not active, or propagates errors from `f`.
    pub fn record<F, R>(&mut self, f: F) -> Result<R>
    where
        F: FnOnce(&mut Self) -> Result<R>,
    {
        self.ctx.check_not_lost()?;
        if !self.is_recording {
            return Err(Error::CommandListState(
                "cannot record: secondary command list is not in recording state".to_owned(),
            ));
        }
        f(self)
    }

    /// Records a compute dispatch using a generic [`crate::ComputeKernel`] handle and portable [`crate::buffer::Binding`] views.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel cannot be downcast to a Vulkan kernel or dispatch validation fails.
    pub fn dispatch_kernel_with_push_constants(
        &mut self,
        kernel: &dyn crate::ComputeKernel,
        dispatch: Dispatch,
        bindings: &[&dyn crate::buffer::Binding],
        push_constants: &[u8],
    ) -> Result<()> {
        let vk_kernel = kernel.as_any().downcast_ref::<Kernel>().ok_or_else(|| {
            Error::CommandListState(
                "foreign kernel cannot be dispatched on Vulkan secondary command buffer".to_owned(),
            )
        })?;
        let ref_bindings: Vec<SecondaryRefBinding> = bindings
            .iter()
            .map(|b| SecondaryRefBinding {
                buffer: Handle::from_raw(b.buffer().handle().0),
                offset: b
                    .buffer()
                    .suballocation_offset_bytes()
                    .saturating_add(b.offset_bytes()),
                size: b.size_bytes(),
                kind: b.binding_type(),
            })
            .collect();
        let mut dyn_bindings: Vec<&dyn Binding> = Vec::with_capacity(ref_bindings.len());
        for r in &ref_bindings {
            dyn_bindings.push(r);
        }
        self.dispatch_with_push_constants(vk_kernel, dispatch, &dyn_bindings, push_constants)
    }

    /// Records a compute dispatch without push constants using a generic [`crate::ComputeKernel`] handle.
    ///
    /// # Errors
    ///
    /// Returns an error if dispatch recording fails.
    pub fn dispatch_kernel(
        &mut self,
        kernel: &dyn crate::ComputeKernel,
        dispatch: Dispatch,
        bindings: &[&dyn crate::buffer::Binding],
    ) -> Result<()> {
        self.dispatch_kernel_with_push_constants(kernel, dispatch, bindings, &[])
    }
}

#[derive(Clone, Copy)]
struct SecondaryRefBinding {
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    kind: BindingType,
}

impl Binding for SecondaryRefBinding {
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
        "u8"
    }
}

impl Drop for SecondaryCommandList {
    fn drop(&mut self) {
        self.descriptor_cache.destroy(&self.ctx.device);
        // SAFETY: Destroy command pool.
        unsafe {
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
        }
    }
}
