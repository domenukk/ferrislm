//! Auxiliary Vulkan staging-pool transfer and timeline queue-submit helpers.

use std::sync::atomic::Ordering;

use ash::vk;

use super::{FILL_BUFFER_ALIGNMENT_BYTES, SMALL_ZERO_SCRATCH_BYTES, StagingPool, TransferOrder};
use crate::vulkan::{Error, Result, context::Inner};

impl StagingPool {
    pub(crate) fn zero_range(
        &self,
        ctx: &Inner,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        size_bytes: u64,
        order: TransferOrder,
    ) -> Result<()> {
        if size_bytes == 0 {
            return Ok(());
        }
        let aligned_start = dst_offset
            .checked_next_multiple_of(FILL_BUFFER_ALIGNMENT_BYTES)
            .ok_or(Error::AllocationTooLarge {
                elements: usize::MAX,
                element_size: 1,
            })?;
        let end = dst_offset
            .checked_add(size_bytes)
            .ok_or(Error::AllocationTooLarge {
                elements: usize::MAX,
                element_size: 1,
            })?;
        let aligned_end = end & !(FILL_BUFFER_ALIGNMENT_BYTES - 1);

        if aligned_start >= aligned_end {
            return self.write_small_zeros(ctx, dst_buffer, dst_offset, size_bytes, order);
        }

        if aligned_start > dst_offset {
            self.write_small_zeros(
                ctx,
                dst_buffer,
                dst_offset,
                aligned_start - dst_offset,
                order,
            )?;
        }

        let fill_len = aligned_end - aligned_start;
        let compute_wait = self.resolve_compute_wait(ctx, order)?;
        let (mut slot, sibling_busy) = self.lock_single_slot()?;
        if sibling_busy {
            self.pipelined_overlaps.fetch_add(1, Ordering::Relaxed);
        }
        slot.submit_async(ctx, self, compute_wait, |cmd| {
            // SAFETY: `aligned_start` and `fill_len` are multiples of 4 inside `dst_buffer` on `ctx.device`.
            unsafe {
                ctx.device
                    .cmd_fill_buffer(cmd, dst_buffer, aligned_start, fill_len, 0);
            }
            record_mem_barrier(
                &ctx.device,
                cmd,
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                ),
                (
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                ),
            );
        })?;
        slot.wait_idle(ctx)?;
        drop(slot);

        if end > aligned_end {
            self.write_small_zeros(
                ctx,
                dst_buffer,
                aligned_end,
                end - aligned_end,
                TransferOrder::Independent,
            )?;
        }
        Ok(())
    }

    pub(crate) fn write_slice(
        &self,
        ctx: &Inner,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        slice: &[u8],
        order: TransferOrder,
    ) -> Result<()> {
        let written = self.write_vectored(ctx, dst_buffer, dst_offset, &[slice], order)?;
        debug_assert_eq!(written, slice.len());
        Ok(())
    }

    fn write_small_zeros(
        &self,
        ctx: &Inner,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        byte_len: u64,
        order: TransferOrder,
    ) -> Result<()> {
        let zeros = [0u8; SMALL_ZERO_SCRATCH_BYTES];
        let len = usize::try_from(byte_len).map_err(|_err| Error::AllocationTooLarge {
            elements: usize::MAX,
            element_size: 1,
        })?;
        if let Some(slice) = zeros.get(..len) {
            self.write_slice(ctx, dst_buffer, dst_offset, slice, order)?;
        }
        Ok(())
    }
}

pub(super) fn record_mem_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    (src_stage, dst_stage): (vk::PipelineStageFlags, vk::PipelineStageFlags),
    (src_access, dst_access): (vk::AccessFlags, vk::AccessFlags),
) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access);
    // SAFETY: `cmd` is in recording state on `device`.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

pub(super) fn submit_timeline_queue(
    device: &ash::Device,
    queue: vk::Queue,
    cmd_bufs: &[vk::CommandBuffer],
    fence: vk::Fence,
    (wait_handles, wait_vals, wait_stages): (&[vk::Semaphore], &[u64], &[vk::PipelineStageFlags]),
    (sig_sem, sig_val): (Option<vk::Semaphore>, u64),
) -> Result<()> {
    let sig_handles = [sig_sem.unwrap_or(vk::Semaphore::null())];
    let sig_vals = [sig_val];
    let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default();
    if !wait_vals.is_empty() {
        timeline_info = timeline_info.wait_semaphore_values(wait_vals);
    }
    if sig_sem.is_some() {
        timeline_info = timeline_info.signal_semaphore_values(&sig_vals);
    }
    let mut submit_info = vk::SubmitInfo::default().command_buffers(cmd_bufs);
    if !wait_handles.is_empty() {
        submit_info = submit_info
            .wait_semaphores(wait_handles)
            .wait_dst_stage_mask(wait_stages);
    }
    if sig_sem.is_some() {
        submit_info = submit_info.signal_semaphores(&sig_handles);
    }
    if !wait_vals.is_empty() || sig_sem.is_some() {
        submit_info = submit_info.push_next(&mut timeline_info);
    }
    // SAFETY: Caller holds the queue's external synchronization mutex, all stack slices outlive
    // `queue_submit`, and `fence` has been reset and is idle.
    unsafe {
        device.queue_submit(queue, &[submit_info], fence)?;
    }
    Ok(())
}
