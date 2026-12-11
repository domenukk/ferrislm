//! Pipeline barrier emission and buffer copy operations for [`super::CommandList`].

use ash::vk;

use super::{CommandList, Stage};
use crate::vulkan::{Binding, BindingType, Error, Result};

/// Required byte alignment for Vulkan `vkCmdCopyBuffer` offsets and sizes.
const COPY_BUFFER_ALIGNMENT_BYTES: u64 = 4;

/// Maximum recorded sub-buffer barrier entries retained per command list recording.
const MAX_RECORDED_SUB_BUFFER_BARRIERS: usize = 4_096;

/// Error message when buffer copy is requested while not recording.
const ERR_COPY_NOT_RECORDING: &str =
    "cannot copy buffer: command list is not in the recording state; call begin() first";

fn compute_barrier_src_stage_and_access(
    dirty_transfer_since_barrier: bool,
) -> (vk::PipelineStageFlags, vk::AccessFlags) {
    if dirty_transfer_since_barrier {
        (
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE,
        )
    } else {
        (
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        )
    }
}

impl CommandList {
    /// Records an explicit compute-to-compute memory barrier.
    ///
    /// Ensures previous compute shader writes are visible to subsequent compute shader reads.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost.
    pub fn barrier_compute(&mut self) -> Result<()> {
        if !self.dirty_since_barrier {
            return Ok(());
        }
        let (src_stages, src_access) =
            compute_barrier_src_stage_and_access(self.dirty_transfer_since_barrier);
        let dst_stages = vk::PipelineStageFlags::COMPUTE_SHADER;
        let dst_access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);

        // SAFETY: Command buffer is actively recording.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                self.command_buffer,
                src_stages,
                dst_stages,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        if let Some(ref mut trace) = self.trace {
            trace.record_barrier();
        }
        self.recorded_global_memory_barriers += 1;
        self.dirty_since_barrier = false;
        self.dirty_transfer_since_barrier = false;
        Ok(())
    }

    /// Records a buffer memory barrier targeting a specific sub-buffer byte range (`L152.B.1`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost.
    pub fn barrier_sub_buffer_range(
        &mut self,
        buffer: vk::Buffer,
        offset_bytes: u64,
        size_bytes: u64,
    ) -> Result<()> {
        self.barrier_sub_buffer_ranges(&[(buffer, offset_bytes, size_bytes)])
    }

    /// Records buffer memory barriers targeting specific sub-buffer byte ranges (`L152.B.1`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost.
    pub fn barrier_sub_buffer_ranges(&mut self, ranges: &[(vk::Buffer, u64, u64)]) -> Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        let (src_stages, src_access) =
            compute_barrier_src_stage_and_access(self.dirty_transfer_since_barrier);
        let dst_stages = vk::PipelineStageFlags::COMPUTE_SHADER;
        let dst_access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        let mem_barrier = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        let global_mem = [mem_barrier];
        // SAFETY: Command buffer is actively recording; global VkMemoryBarrier ensures
        // `HazardTracker::clear_stage_pair(Compute, Compute)` never drops visibility for
        // other unbarriered buffers or non-intersecting sub-ranges (`SYNC-HAZARD-READ-AFTER-WRITE`).
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                self.command_buffer,
                src_stages,
                dst_stages,
                vk::DependencyFlags::empty(),
                &global_mem,
                &[],
                &[],
            );
        }
        self.recorded_global_memory_barriers =
            self.recorded_global_memory_barriers.saturating_add(1);
        let remaining_cap = MAX_RECORDED_SUB_BUFFER_BARRIERS
            .saturating_sub(self.recorded_sub_buffer_barriers.len());
        if remaining_cap > 0 {
            let take = ranges.len().min(remaining_cap);
            if let Some(slice) = ranges.get(..take) {
                self.recorded_sub_buffer_barriers.extend_from_slice(slice);
            }
        }
        if let Some(ref mut trace) = self.trace {
            trace.record_barrier();
        }
        self.dirty_since_barrier = false;
        self.dirty_transfer_since_barrier = false;
        Ok(())
    }

    /// Returns recorded sub-buffer memory barrier byte ranges `(buffer, offset, size)` (`L152.B.1`).
    #[must_use]
    pub fn recorded_sub_buffer_barriers(&self) -> &[(vk::Buffer, u64, u64)] {
        &self.recorded_sub_buffer_barriers
    }

    /// Returns the number of global `VkMemoryBarrier` pipeline barriers emitted since [`Self::begin`].
    #[must_use]
    pub const fn recorded_global_memory_barriers(&self) -> usize {
        self.recorded_global_memory_barriers
    }

    /// Returns `true` if a transfer command has been recorded without a subsequent `Transfer -> Compute` barrier.
    #[must_use]
    pub const fn has_pending_transfer_barrier(&self) -> bool {
        self.dirty_transfer_since_barrier
    }

    /// Records an explicit execution and memory barrier between two pipeline stages.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost.
    pub fn barrier(&mut self, src_stage: Stage, dst_stage: Stage) -> Result<()> {
        if src_stage == Stage::Compute && dst_stage == Stage::Compute {
            return self.barrier_compute();
        }
        let (vk_src_stage, src_access) = src_stage.to_vk();
        let (vk_dst_stage, dst_access) = dst_stage.to_vk();

        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);

        // SAFETY: Command buffer is actively recording.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk_src_stage,
                vk_dst_stage,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        if matches!(src_stage, Stage::Transfer) && matches!(dst_stage, Stage::Compute) {
            self.dirty_transfer_since_barrier = false;
        }
        if matches!(src_stage, Stage::Compute) && matches!(dst_stage, Stage::Transfer) {
            self.dirty_compute_for_transfer = false;
        }
        if let Some(ref mut trace) = self.trace {
            trace.record_barrier();
        }
        self.recorded_global_memory_barriers += 1;
        Ok(())
    }

    pub(super) fn flush_compute_for_transfer(&mut self) {
        if !self.dirty_compute_for_transfer {
            return;
        }
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        // SAFETY: Command buffer is actively recording.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        self.recorded_global_memory_barriers += 1;
        self.dirty_compute_for_transfer = false;
    }

    /// Records a buffer copy command from `src` to `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost.
    pub fn copy_buffer(
        &mut self,
        src: &dyn Binding,
        dst: &dyn Binding,
        size_bytes: u64,
    ) -> Result<()> {
        self.copy_buffer_offsets(src, 0, dst, 0, size_bytes)
    }

    /// Records a buffer copy command from `src` to `dst` with explicit offsets.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost.
    pub fn copy_buffer_offsets(
        &mut self,
        src: &dyn Binding,
        src_offset_bytes: u64,
        dst: &dyn Binding,
        dst_offset_bytes: u64,
        size_bytes: u64,
    ) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(Error::CommandListState(ERR_COPY_NOT_RECORDING.to_owned()));
        }
        if size_bytes == 0 {
            return Ok(());
        }
        let total_src_offset = src.offset_bytes() + src_offset_bytes;
        let total_dst_offset = dst.offset_bytes() + dst_offset_bytes;
        if !total_src_offset.is_multiple_of(COPY_BUFFER_ALIGNMENT_BYTES) {
            return Err(Error::MisalignedBufferOffset {
                offset: total_src_offset,
                alignment: COPY_BUFFER_ALIGNMENT_BYTES,
                kind: src.binding_type(),
            });
        }
        if !total_dst_offset.is_multiple_of(COPY_BUFFER_ALIGNMENT_BYTES) {
            return Err(Error::MisalignedBufferOffset {
                offset: total_dst_offset,
                alignment: COPY_BUFFER_ALIGNMENT_BYTES,
                kind: dst.binding_type(),
            });
        }
        if !size_bytes.is_multiple_of(COPY_BUFFER_ALIGNMENT_BYTES) {
            return Err(Error::MisalignedBufferOffset {
                offset: size_bytes,
                alignment: COPY_BUFFER_ALIGNMENT_BYTES,
                kind: BindingType::Storage,
            });
        }
        let region = vk::BufferCopy::default()
            .src_offset(total_src_offset)
            .dst_offset(total_dst_offset)
            .size(size_bytes);

        self.flush_compute_for_transfer();
        // SAFETY: Buffers and command buffer belong to this device.
        unsafe {
            self.ctx.device.cmd_copy_buffer(
                self.command_buffer,
                src.raw_buffer(),
                dst.raw_buffer(),
                &[region],
            );
        }
        if let Some(ref mut trace) = self.trace {
            trace.record_copy(
                vk::Handle::as_raw(src.raw_buffer()),
                total_src_offset,
                vk::Handle::as_raw(dst.raw_buffer()),
                total_dst_offset,
                size_bytes,
            );
        }
        self.dirty_since_barrier = true;
        self.dirty_transfer_since_barrier = true;
        Ok(())
    }

    /// Copies data between two bindings using the smaller of their sizes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DeviceLost`] if the device is lost.
    pub fn copy(&mut self, src: &dyn Binding, dst: &dyn Binding) -> Result<()> {
        let size = src.size_bytes().min(dst.size_bytes());
        self.copy_buffer(src, dst, size)
    }
}
