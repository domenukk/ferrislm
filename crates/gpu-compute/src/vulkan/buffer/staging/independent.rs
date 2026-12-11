//! Entry points and callback-backed independent staging transfers for [`StagingPool`] (`L180.D`).

use std::sync::atomic::Ordering;

use ash::vk;

use super::{
    MAX_STAGING_SLOT_BYTES, STAGING_RING_SLOTS, StagingPool, StagingPoolTelemetry, TransferOrder,
    get_or_init_staging_pool,
};
use crate::vulkan::{Error, Result, context::Inner};

/// Combined error returned by [`staged_write_with_independent`] when filling a staging slot via a
/// caller-supplied closure (`L180.D`).
#[derive(Debug)]
pub(crate) enum WriteWithError<E> {
    /// The caller-supplied writer callback failed with `E`.
    Callback(E),
    /// A Vulkan or staging-pool operation failed.
    Vulkan(Error),
}

impl StagingPool {
    pub(super) fn write_with_callback<E>(
        &self,
        ctx: &Inner,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        byte_len: usize,
        order: TransferOrder,
        writer: &mut dyn FnMut(&mut [u8]) -> core::result::Result<(), E>,
    ) -> core::result::Result<(), WriteWithError<E>> {
        if byte_len == 0 {
            return writer(&mut []).map_err(WriteWithError::Callback);
        }
        let total_u64 = u64::try_from(byte_len).map_err(|_err| {
            WriteWithError::Vulkan(Error::AllocationTooLarge {
                elements: byte_len,
                element_size: 1,
            })
        })?;
        let mut first_compute_wait = self
            .resolve_compute_wait(ctx, order)
            .map_err(WriteWithError::Vulkan)?;

        if total_u64 <= MAX_STAGING_SLOT_BYTES {
            let (mut slot, sibling_busy) =
                self.lock_single_slot().map_err(WriteWithError::Vulkan)?;
            if sibling_busy {
                self.pipelined_overlaps.fetch_add(1, Ordering::Relaxed);
            }
            slot.ensure_capacity(ctx, total_u64)
                .map_err(WriteWithError::Vulkan)?;
            // SAFETY: `slot` is idle, exclusively locked, and mapped with capacity `>= byte_len`.
            let dst_slice = unsafe { std::slice::from_raw_parts_mut(slot.staging_ptr, byte_len) };
            writer(dst_slice).map_err(WriteWithError::Callback)?;
            slot.record_copy_to_device(
                ctx,
                self,
                dst_buffer,
                dst_offset,
                total_u64,
                first_compute_wait.take(),
            )
            .map_err(WriteWithError::Vulkan)?;
            slot.wait_idle(ctx).map_err(WriteWithError::Vulkan)?;
            return Ok(());
        }

        let mut scratch = vec![0u8; byte_len];
        writer(&mut scratch).map_err(WriteWithError::Callback)?;
        let written = self
            .write_vectored(ctx, dst_buffer, dst_offset, &[&scratch], order)
            .map_err(WriteWithError::Vulkan)?;
        debug_assert_eq!(written, byte_len);
        Ok(())
    }
}

pub(crate) fn staging_pool_telemetry(ctx: &Inner) -> StagingPoolTelemetry {
    let guard = match ctx.staging_pool.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.as_ref().map_or_else(
        || StagingPoolTelemetry {
            slot_count: 0,
            slot_submissions: [0; STAGING_RING_SLOTS],
            pipelined_overlaps: 0,
            uses_transfer_queue: ctx.transfer_queue.is_some(),
        },
        |pool| pool.telemetry(),
    )
}

pub(crate) fn staged_write_slice(
    ctx: &Inner,
    dst_buffer: vk::Buffer,
    dst_offset: u64,
    bytes: &[u8],
) -> Result<()> {
    let pool = get_or_init_staging_pool(ctx)?;
    pool.write_slice(
        ctx,
        dst_buffer,
        dst_offset,
        bytes,
        TransferOrder::OrderedAfterCompute,
    )
}

pub(crate) fn staged_write_vectored(
    ctx: &Inner,
    dst_buffer: vk::Buffer,
    dst_offset: u64,
    slices: &[&[u8]],
) -> Result<usize> {
    let pool = get_or_init_staging_pool(ctx)?;
    pool.write_vectored(
        ctx,
        dst_buffer,
        dst_offset,
        slices,
        TransferOrder::OrderedAfterCompute,
    )
}

pub(crate) fn staged_write_vectored_independent(
    ctx: &Inner,
    dst_buffer: vk::Buffer,
    dst_offset: u64,
    slices: &[&[u8]],
) -> Result<usize> {
    let pool = get_or_init_staging_pool(ctx)?;
    pool.write_vectored(
        ctx,
        dst_buffer,
        dst_offset,
        slices,
        TransferOrder::Independent,
    )
}

pub(crate) fn staged_write_with_independent<E>(
    ctx: &Inner,
    dst_buffer: vk::Buffer,
    dst_offset: u64,
    byte_len: usize,
    writer: &mut dyn FnMut(&mut [u8]) -> core::result::Result<(), E>,
) -> core::result::Result<(), WriteWithError<E>> {
    let pool = get_or_init_staging_pool(ctx).map_err(WriteWithError::Vulkan)?;
    pool.write_with_callback(
        ctx,
        dst_buffer,
        dst_offset,
        byte_len,
        TransferOrder::Independent,
        writer,
    )
}

pub(crate) fn staged_read_into(
    ctx: &Inner,
    src_buffer: vk::Buffer,
    src_offset: u64,
    out: &mut [u8],
) -> Result<()> {
    let pool = get_or_init_staging_pool(ctx)?;
    pool.read_into(ctx, src_buffer, src_offset, out)
}

pub(crate) fn staged_zero_range(
    ctx: &Inner,
    dst_buffer: vk::Buffer,
    dst_offset: u64,
    size_bytes: u64,
) -> Result<()> {
    let pool = get_or_init_staging_pool(ctx)?;
    pool.zero_range(
        ctx,
        dst_buffer,
        dst_offset,
        size_bytes,
        TransferOrder::OrderedAfterCompute,
    )
}
