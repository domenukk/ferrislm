//! Double-buffered host-visible staging pool with per-slot fences and timeline-semaphore
//! transfer/compute queue chaining for pure `DEVICE_LOCAL` Vulkan buffers (`L180.D`).

use std::{
    ptr,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use ash::vk;

use crate::{
    device::MemoryPriority,
    vulkan::{Error, Result, buffer::find_memory_type, context::Inner},
};

mod independent;
mod ops;

pub(crate) use independent::{
    WriteWithError, staged_read_into, staged_write_slice, staged_write_vectored,
    staged_write_vectored_independent, staged_write_with_independent, staged_zero_range,
    staging_pool_telemetry,
};
use ops::{record_mem_barrier, submit_timeline_queue};

/// Number of independently fence-tracked staging slots in [`StagingPool`] (`2` = double-buffered).
pub(crate) const STAGING_RING_SLOTS: usize = 2;
/// Maximum size of a single staging slot (`8 MiB`; `2 x 8 MiB = 16 MiB` total ring footprint).
pub(crate) const MAX_STAGING_SLOT_BYTES: u64 = 8 * 1024 * 1024;
const MIN_STAGING_SLOT_BYTES: u64 = 256 * 1024;
const FILL_BUFFER_ALIGNMENT_BYTES: u64 = 4;
const FALLBACK_TIMEOUT_NS: u64 = 60_000_000_000;
const SMALL_ZERO_SCRATCH_BYTES: usize = 8;
const MAX_STAGING_WAIT_SEMS: usize = 2;

/// Ordering mode between a staging transfer and prior submissions on the primary compute queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransferOrder {
    /// Wait for any in-flight primary compute submissions before executing the transfer, and
    /// signal the transfer timeline semaphore so subsequent compute submissions wait on the copy.
    OrderedAfterCompute,
    /// Execute immediately on the secondary transfer queue without waiting on the primary compute
    /// queue (which may already be gated on an `UploadTimelineGate` waiting for this upload),
    /// while still signaling the transfer timeline semaphore and retiring the per-slot fence.
    Independent,
}

/// Snapshot of `StagingPool` slot usage and double-buffered overlap counters (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagingPoolTelemetry {
    /// Number of slots in the staging ring (`0` if never initialized, else `2`).
    pub slot_count: usize,
    /// Cumulative GPU submissions issued through each staging slot.
    pub slot_submissions: [u64; STAGING_RING_SLOTS],
    /// Cumulative chunk transfers staged or submitted while a sibling slot had an active in-flight fence.
    pub pipelined_overlaps: u64,
    /// Whether the staging pool dispatches onto a distinct secondary transfer queue.
    pub uses_transfer_queue: bool,
}

/// Single command buffer, fence, and persistently mapped host staging buffer inside [`StagingPool`].
pub(super) struct StagingSlot {
    slot_index: usize,
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
    staging_buffer: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    pub(super) staging_ptr: *mut u8,
    staging_capacity: u64,
    staging_alloc_bytes: u64,
    is_host_coherent: bool,
}

// SAFETY: Every `StagingSlot` lives inside its own `Mutex<StagingSlot>`, serializing host pointer
// writes/reads and Vulkan command-pool / command-buffer / fence mutations for that slot.
unsafe impl Send for StagingSlot {}

fn clamped_timeout_ns(ctx: &Inner) -> u64 {
    let clamped = ctx.timeout.as_nanos().min(u128::from(u64::MAX));
    match u64::try_from(clamped) {
        Ok(ns) => ns,
        Err(err) => {
            tracing::warn!(error = %err, "clamped staging timeout overflowed u64");
            FALLBACK_TIMEOUT_NS
        }
    }
}

fn map_wait_err(ctx: &Inner, err: vk::Result) -> Error {
    ctx.mark_lost();
    match err {
        vk::Result::TIMEOUT => Error::Timeout(ctx.timeout),
        vk::Result::ERROR_DEVICE_LOST => Error::DeviceLost,
        other => Error::Vulkan(other),
    }
}

fn wait_compute_serial_if_pending(ctx: &Inner) -> Result<Option<(vk::Semaphore, u64)>> {
    let Some(comp_sem) = ctx.compute_serial_semaphore else {
        return Ok(None);
    };
    let target = ctx.last_compute_serial.load(Ordering::Acquire);
    if target == 0 {
        return Ok(None);
    }
    // SAFETY: `comp_sem` is a live timeline semaphore created on `ctx.device`.
    let current = unsafe { ctx.device.get_semaphore_counter_value(comp_sem)? };
    if current < target {
        let sems = [comp_sem];
        let vals = [target];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        // SAFETY: `comp_sem` belongs to `ctx.device` and `target` was already submitted.
        unsafe {
            ctx.device
                .wait_semaphores(&wait_info, clamped_timeout_ns(ctx))
        }
        .map_err(|e| map_wait_err(ctx, e))?;
    }
    Ok(Some((comp_sem, target)))
}

impl StagingSlot {
    fn new(ctx: &Inner, queue_family: u32, slot_index: usize) -> Result<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(
                vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
                    | vk::CommandPoolCreateFlags::TRANSIENT,
            );
        // SAFETY: `ctx.device` is valid and `queue_family` was validated at device creation.
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `command_pool` was just created on `ctx.device`.
        let command_buffer = match unsafe { ctx.device.allocate_command_buffers(&alloc_info) } {
            Ok(mut bufs) => {
                if let Some(cb) = bufs.pop() {
                    cb
                } else {
                    // SAFETY: Destroy newly created command pool on empty allocation.
                    unsafe { ctx.device.destroy_command_pool(command_pool, None) };
                    return Err(Error::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED));
                }
            }
            Err(err) => {
                // SAFETY: Destroy newly created command pool on allocation error.
                unsafe { ctx.device.destroy_command_pool(command_pool, None) };
                return Err(err.into());
            }
        };

        // SAFETY: `ctx.device` is valid; fence starts unsignaled.
        let fence = match unsafe {
            ctx.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        } {
            Ok(f) => f,
            Err(err) => {
                // SAFETY: Destroy command pool (freeing `command_buffer`) on fence error.
                unsafe { ctx.device.destroy_command_pool(command_pool, None) };
                return Err(err.into());
            }
        };

        Ok(Self {
            slot_index,
            command_pool,
            command_buffer,
            fence,
            in_flight: false,
            staging_buffer: vk::Buffer::null(),
            staging_memory: vk::DeviceMemory::null(),
            staging_ptr: ptr::null_mut(),
            staging_capacity: 0,
            staging_alloc_bytes: 0,
            is_host_coherent: true,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        self.in_flight = false;
        self.free_staging_buffer(device);
        if self.fence != vk::Fence::null() {
            // SAFETY: `device_wait_idle` completed before `StagingPool::destroy` in `Inner::drop`.
            unsafe { device.destroy_fence(self.fence, None) };
            self.fence = vk::Fence::null();
        }
        if self.command_pool != vk::CommandPool::null() {
            // SAFETY: `command_pool` belongs to `device` and no commands are in flight.
            unsafe { device.destroy_command_pool(self.command_pool, None) };
            self.command_pool = vk::CommandPool::null();
            self.command_buffer = vk::CommandBuffer::null();
        }
    }

    fn free_staging_buffer(&mut self, device: &ash::Device) {
        if !self.staging_ptr.is_null() {
            // SAFETY: `staging_memory` was mapped and no in-flight command references it.
            unsafe { device.unmap_memory(self.staging_memory) };
            self.staging_ptr = ptr::null_mut();
        }
        if self.staging_buffer != vk::Buffer::null() {
            // SAFETY: `staging_buffer` is idle (callers wait on `self.fence` first).
            unsafe { device.destroy_buffer(self.staging_buffer, None) };
            self.staging_buffer = vk::Buffer::null();
        }
        if self.staging_memory != vk::DeviceMemory::null() {
            // SAFETY: `staging_buffer` was destroyed above before freeing its backing memory.
            unsafe { device.free_memory(self.staging_memory, None) };
            self.staging_memory = vk::DeviceMemory::null();
        }
        self.staging_capacity = 0;
        self.staging_alloc_bytes = 0;
    }

    pub(super) fn wait_idle(&mut self, ctx: &Inner) -> Result<()> {
        if !self.in_flight {
            return Ok(());
        }
        // SAFETY: `self.fence` belongs to `ctx.device` and was submitted while `in_flight` was set.
        unsafe {
            ctx.device
                .wait_for_fences(&[self.fence], true, clamped_timeout_ns(ctx))
        }
        .map_err(|e| map_wait_err(ctx, e))?;
        self.in_flight = false;
        Ok(())
    }

    pub(super) fn ensure_capacity(&mut self, ctx: &Inner, needed_bytes: u64) -> Result<u64> {
        self.wait_idle(ctx)?;
        let target_cap = needed_bytes
            .clamp(MIN_STAGING_SLOT_BYTES, MAX_STAGING_SLOT_BYTES)
            .next_power_of_two()
            .min(MAX_STAGING_SLOT_BYTES);
        if self.staging_capacity >= target_cap && !self.staging_ptr.is_null() {
            return Ok(self.staging_capacity);
        }

        self.free_staging_buffer(&ctx.device);

        let buffer_info = vk::BufferCreateInfo::default()
            .size(target_cap)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `buffer_info` is valid for `ctx.device`.
        let buffer = unsafe { ctx.device.create_buffer(&buffer_info, None)? };
        // SAFETY: `buffer` was just created on `ctx.device`.
        let reqs = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };

        // Prefer host-cached / host-coherent system RAM (non-BAR) for staging so scarce 256 MiB
        // PCIe BAR space stays available for latency-critical control and mailbox buffers.
        let required = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let Some(memory_type) =
            find_memory_type(&ctx.memory_properties, reqs.memory_type_bits, required)
        else {
            // SAFETY: Destroy unbound buffer on failure.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            return Err(Error::NoSuitableMemoryType { size: target_cap });
        };
        let is_host_coherent = ctx
            .memory_properties
            .memory_types
            .get(memory_type as usize)
            .is_some_and(|ty| {
                ty.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            });

        let mut priority_info =
            vk::MemoryPriorityAllocateInfoEXT::default().priority(MemoryPriority::Low.as_f32());
        let base_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(memory_type);
        let alloc_info = if ctx.has_memory_priority {
            base_alloc.push_next(&mut priority_info)
        } else {
            base_alloc
        };
        // SAFETY: `memory_type` is valid on `ctx.device` and `priority_info` outlives the call.
        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(err) => {
                // SAFETY: Destroy unbound buffer on allocation failure.
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(err.into());
            }
        };

        // SAFETY: `buffer` and `memory` belong to `ctx.device` and neither is bound yet.
        if let Err(err) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Destroy unbound buffer on `ctx.device`.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            // SAFETY: Free unreferenced memory on `ctx.device`.
            unsafe { ctx.device.free_memory(memory, None) };
            return Err(err.into());
        }

        // SAFETY: `memory` is `HOST_VISIBLE` and bound to `buffer`.
        let mapped_ptr = match unsafe {
            ctx.device
                .map_memory(memory, 0, reqs.size, vk::MemoryMapFlags::empty())
        } {
            Ok(p) => p.cast::<u8>(),
            Err(err) => {
                // SAFETY: Destroy buffer before freeing memory on map failure.
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                // SAFETY: Free backing memory after buffer destruction.
                unsafe { ctx.device.free_memory(memory, None) };
                return Err(err.into());
            }
        };

        self.staging_buffer = buffer;
        self.staging_memory = memory;
        self.staging_ptr = mapped_ptr;
        self.staging_capacity = target_cap;
        self.staging_alloc_bytes = reqs.size;
        self.is_host_coherent = is_host_coherent;
        Ok(self.staging_capacity)
    }

    fn non_coherent_range(&self, ctx: &Inner, byte_len: u64) -> Option<vk::MappedMemoryRange<'_>> {
        if self.is_host_coherent || byte_len == 0 {
            return None;
        }
        let atom = ctx.info.non_coherent_atom_size.max(1);
        let aligned = byte_len
            .div_ceil(atom)
            .saturating_mul(atom)
            .min(self.staging_alloc_bytes);
        Some(
            vk::MappedMemoryRange::default()
                .memory(self.staging_memory)
                .offset(0)
                .size(aligned),
        )
    }

    fn flush(&self, ctx: &Inner, byte_len: u64) -> Result<()> {
        if let Some(range) = self.non_coherent_range(ctx, byte_len) {
            // SAFETY: `range` lies inside mapped `self.staging_memory`.
            unsafe { ctx.device.flush_mapped_memory_ranges(&[range])? };
        }
        Ok(())
    }

    fn invalidate(&self, ctx: &Inner, byte_len: u64) -> Result<()> {
        if let Some(range) = self.non_coherent_range(ctx, byte_len) {
            // SAFETY: `range` lies inside mapped `self.staging_memory`.
            unsafe { ctx.device.invalidate_mapped_memory_ranges(&[range])? };
        }
        Ok(())
    }

    fn submit_async<F>(
        &mut self,
        ctx: &Inner,
        pool: &StagingPool,
        compute_wait: Option<(vk::Semaphore, u64)>,
        record: F,
    ) -> Result<()>
    where
        F: FnOnce(vk::CommandBuffer),
    {
        ctx.check_not_lost()?;
        self.wait_idle(ctx)?;

        // SAFETY: `self.command_buffer` is guaranteed idle after `self.wait_idle(ctx)`.
        unsafe {
            ctx.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())?;
        }
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `self.command_buffer` was just reset.
        unsafe {
            ctx.device
                .begin_command_buffer(self.command_buffer, &begin_info)?;
        }
        record(self.command_buffer);
        // SAFETY: Recording is active on `self.command_buffer`.
        unsafe { ctx.device.end_command_buffer(self.command_buffer)? };
        // SAFETY: `self.fence` is idle and owned exclusively by this `StagingSlot`.
        unsafe { ctx.device.reset_fences(&[self.fence])? };

        let cmd_bufs = [self.command_buffer];
        if pool.use_transfer_queue
            && let Some(tq) = ctx.transfer_queue
        {
            let sig_sem = ctx.transfer_serial_semaphore;
            let mut transfer = ctx.transfer_submit.lock().map_err(|_err| Error::Poisoned)?;
            let prev_serial = transfer.last_serial_value;
            let next_val = prev_serial.saturating_add(1);
            let mut wait_handles = [vk::Semaphore::null(); MAX_STAGING_WAIT_SEMS];
            let mut wait_vals = [0u64; MAX_STAGING_WAIT_SEMS];
            let wait_stages = [vk::PipelineStageFlags::TRANSFER; MAX_STAGING_WAIT_SEMS];
            let mut wait_len = 0usize;

            if let Some((c_sem, c_val)) = compute_wait
                && c_val > 0
                && let (Some(wh), Some(wv)) =
                    (wait_handles.get_mut(wait_len), wait_vals.get_mut(wait_len))
            {
                *wh = c_sem;
                *wv = c_val;
                wait_len += 1;
            }
            if let Some(t_sem) = sig_sem
                && prev_serial > 0
                && let (Some(wh), Some(wv)) =
                    (wait_handles.get_mut(wait_len), wait_vals.get_mut(wait_len))
            {
                *wh = t_sem;
                *wv = prev_serial;
                wait_len += 1;
            }

            let active_wait_handles = wait_handles.get(..wait_len).map_or(&[][..], |s| s);
            let active_wait_vals = wait_vals.get(..wait_len).map_or(&[][..], |s| s);
            let active_wait_stages = wait_stages.get(..wait_len).map_or(&[][..], |s| s);
            submit_timeline_queue(
                &ctx.device,
                tq,
                &cmd_bufs,
                self.fence,
                (active_wait_handles, active_wait_vals, active_wait_stages),
                (sig_sem, next_val),
            )?;
            if sig_sem.is_some() {
                transfer.last_serial_value = next_val;
                ctx.last_transfer_serial.store(next_val, Ordering::Release);
            }
            drop(transfer);
        } else {
            let mut submit = ctx.submit.lock().map_err(|_err| Error::Poisoned)?;
            let prev_serial = submit.last_serial_value;
            let next_val = prev_serial.saturating_add(1);
            let wait_sem = if prev_serial > 0 {
                submit.serial_semaphore
            } else {
                None
            };
            let sig = submit.serial_semaphore;
            let wait_h = [wait_sem.unwrap_or_else(vk::Semaphore::null)];
            let wait_v = [prev_serial];
            let wait_s = [vk::PipelineStageFlags::ALL_COMMANDS];
            let w_len = usize::from(wait_sem.is_some());
            submit_timeline_queue(
                &ctx.device,
                submit.queue,
                &cmd_bufs,
                self.fence,
                (
                    wait_h.get(..w_len).map_or(&[][..], |s| s),
                    wait_v.get(..w_len).map_or(&[][..], |s| s),
                    wait_s.get(..w_len).map_or(&[][..], |s| s),
                ),
                (sig, next_val),
            )?;
            if sig.is_some() {
                submit.last_serial_value = next_val;
                ctx.last_compute_serial.store(next_val, Ordering::Release);
            }
            drop(submit);
        }

        self.in_flight = true;
        if let Some(counter) = pool.slot_submissions.get(self.slot_index) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    pub(super) fn record_copy_to_device(
        &mut self,
        ctx: &Inner,
        pool: &StagingPool,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        byte_len: u64,
        compute_wait: Option<(vk::Semaphore, u64)>,
    ) -> Result<()> {
        self.flush(ctx, byte_len)?;
        let src_buf = self.staging_buffer;
        let region = vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(dst_offset)
            .size(byte_len);
        self.submit_async(ctx, pool, compute_wait, |cmd| {
            // SAFETY: `cmd` is recording on `ctx.device` and both buffers belong to `ctx.device`.
            unsafe {
                ctx.device
                    .cmd_copy_buffer(cmd, src_buf, dst_buffer, &[region]);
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
        })
    }

    fn record_copy_from_device(
        &mut self,
        ctx: &Inner,
        pool: &StagingPool,
        src_buffer: vk::Buffer,
        src_offset: u64,
        byte_len: u64,
        compute_wait: Option<(vk::Semaphore, u64)>,
    ) -> Result<()> {
        let dst_buf = self.staging_buffer;
        let region = vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(0)
            .size(byte_len);
        self.submit_async(ctx, pool, compute_wait, |cmd| {
            record_mem_barrier(
                &ctx.device,
                cmd,
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                ),
                (
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                ),
            );
            // SAFETY: `cmd` is recording on `ctx.device` and both buffers belong to `ctx.device`.
            unsafe {
                ctx.device
                    .cmd_copy_buffer(cmd, src_buffer, dst_buf, &[region]);
            }
            record_mem_barrier(
                &ctx.device,
                cmd,
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                ),
                (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ),
            );
        })
    }
}

fn fill_slot_from_vectored(
    staging_ptr: *mut u8,
    chunk_cap: usize,
    slices: &[&[u8]],
    slice_idx: &mut usize,
    inner_off: &mut usize,
) -> usize {
    let mut staged = 0usize;
    while *slice_idx < slices.len() && staged < chunk_cap {
        let Some(&cur_slice) = slices.get(*slice_idx) else {
            break;
        };
        if *inner_off >= cur_slice.len() {
            *slice_idx += 1;
            *inner_off = 0;
            continue;
        }
        let avail = cur_slice.len() - *inner_off;
        let take = avail.min(chunk_cap - staged);
        if let Some(src_sub) = cur_slice.get(*inner_off..*inner_off + take) {
            // SAFETY: `staged + take <= chunk_cap <= slot.staging_capacity`.
            let dst_ptr = unsafe { staging_ptr.add(staged) };
            // SAFETY: `dst_ptr` points to exclusively locked mapped staging memory disjoint from `src_sub`.
            unsafe {
                ptr::copy_nonoverlapping(src_sub.as_ptr(), dst_ptr, take);
            }
        }
        staged += take;
        *inner_off += take;
        if *inner_off >= cur_slice.len() {
            *slice_idx += 1;
            *inner_off = 0;
        }
    }
    staged
}

fn finish_pair_waits(
    ctx: &Inner,
    slot0: &mut StagingSlot,
    slot1: &mut StagingSlot,
    primary_res: Result<()>,
) -> Result<()> {
    let wait0 = slot0.wait_idle(ctx);
    let wait1 = slot1.wait_idle(ctx);
    primary_res?;
    wait0?;
    wait1
}

/// Double-buffered staging pool owned by [`Inner`] (`L180.D`).
///
/// Single-chunk transfers lock a single idle [`StagingSlot`] (allowing two host threads to fill
/// and submit transfers concurrently with zero pool-wide mutex contention across `vkWaitForFences`),
/// while multi-chunk transfers lock `[slot_0, slot_1]` in canonical order and alternate between
/// them so CPU `memcpy` into slot `(i + 1) % 2` overlaps in-flight GPU DMA on slot `i % 2`.
pub(crate) struct StagingPool {
    use_transfer_queue: bool,
    slots: [Mutex<StagingSlot>; STAGING_RING_SLOTS],
    next_slot: AtomicUsize,
    slot_submissions: [AtomicU64; STAGING_RING_SLOTS],
    pub(super) pipelined_overlaps: AtomicU64,
    destroyed: AtomicBool,
}

impl StagingPool {
    fn new(ctx: &Inner) -> Result<Self> {
        let (queue_family, use_transfer_queue) =
            match (ctx.transfer_queue, ctx.transfer_queue_family) {
                (Some(_), Some(tf)) => (tf, true),
                _ => (ctx.queue_family, false),
            };

        let mut slot0 = StagingSlot::new(ctx, queue_family, 0)?;
        let slot1 = match StagingSlot::new(ctx, queue_family, 1) {
            Ok(slot) => slot,
            Err(err) => {
                slot0.destroy(&ctx.device);
                return Err(err);
            }
        };

        Ok(Self {
            use_transfer_queue,
            slots: [Mutex::new(slot0), Mutex::new(slot1)],
            next_slot: AtomicUsize::new(0),
            slot_submissions: [AtomicU64::new(0), AtomicU64::new(0)],
            pipelined_overlaps: AtomicU64::new(0),
            destroyed: AtomicBool::new(false),
        })
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        if self.destroyed.swap(true, Ordering::AcqRel) {
            return;
        }
        for slot_mu in &self.slots {
            let mut slot = slot_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.destroy(device);
        }
    }

    pub(super) fn telemetry(&self) -> StagingPoolTelemetry {
        StagingPoolTelemetry {
            slot_count: STAGING_RING_SLOTS,
            slot_submissions: [
                self.slot_submissions[0].load(Ordering::Relaxed),
                self.slot_submissions[1].load(Ordering::Relaxed),
            ],
            pipelined_overlaps: self.pipelined_overlaps.load(Ordering::Relaxed),
            uses_transfer_queue: self.use_transfer_queue,
        }
    }

    /// Acquires one staging slot, preferring an uncontended slot so concurrent host threads
    /// overlap on disjoint slots without blocking on each other's fences.
    pub(super) fn lock_single_slot(&self) -> Result<(MutexGuard<'_, StagingSlot>, bool)> {
        let [s0, s1] = &self.slots;
        let preferred = self.next_slot.fetch_add(1, Ordering::Relaxed) % STAGING_RING_SLOTS;
        let (pref_slot, alt_slot) = if preferred == 0 { (s0, s1) } else { (s1, s0) };
        match pref_slot.try_lock() {
            Ok(guard) => {
                let sibling_busy = match alt_slot.try_lock() {
                    Ok(alt_guard) => {
                        tracing::trace!(slot = alt_guard.slot_index, "sibling staging slot idle");
                        false
                    }
                    Err(
                        std::sync::TryLockError::Poisoned(_) | std::sync::TryLockError::WouldBlock,
                    ) => true,
                };
                Ok((guard, sibling_busy))
            }
            Err(std::sync::TryLockError::Poisoned(_)) => Err(Error::Poisoned),
            Err(std::sync::TryLockError::WouldBlock) => match alt_slot.try_lock() {
                Ok(guard) => Ok((guard, true)),
                Err(std::sync::TryLockError::Poisoned(_)) => Err(Error::Poisoned),
                Err(std::sync::TryLockError::WouldBlock) => {
                    let guard = pref_slot.lock().map_err(|_err| Error::Poisoned)?;
                    Ok((guard, false))
                }
            },
        }
    }

    fn lock_and_size_pair(
        &self,
        ctx: &Inner,
        total_elements: usize,
    ) -> Result<(
        MutexGuard<'_, StagingSlot>,
        MutexGuard<'_, StagingSlot>,
        usize,
    )> {
        let [s0, s1] = &self.slots;
        let mut g0 = s0.lock().map_err(|_err| Error::Poisoned)?;
        let mut g1 = s1.lock().map_err(|_err| Error::Poisoned)?;
        let cap = g0
            .ensure_capacity(ctx, MAX_STAGING_SLOT_BYTES)?
            .min(g1.ensure_capacity(ctx, MAX_STAGING_SLOT_BYTES)?);
        let cap_usize = usize::try_from(cap).map_err(|_err| Error::AllocationTooLarge {
            elements: total_elements,
            element_size: 1,
        })?;
        Ok((g0, g1, cap_usize))
    }

    pub(super) fn resolve_compute_wait(
        &self,
        ctx: &Inner,
        order: TransferOrder,
    ) -> Result<Option<(vk::Semaphore, u64)>> {
        if !self.use_transfer_queue || order == TransferOrder::Independent {
            return Ok(None);
        }
        wait_compute_serial_if_pending(ctx)
    }

    pub(super) fn write_vectored(
        &self,
        ctx: &Inner,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        slices: &[&[u8]],
        order: TransferOrder,
    ) -> Result<usize> {
        let total_len: usize = slices.iter().try_fold(0usize, |acc, s| {
            acc.checked_add(s.len()).ok_or(Error::AllocationTooLarge {
                elements: usize::MAX,
                element_size: 1,
            })
        })?;
        if total_len == 0 {
            return Ok(0);
        }
        let total_u64 = u64::try_from(total_len).map_err(|_err| Error::AllocationTooLarge {
            elements: total_len,
            element_size: 1,
        })?;
        let mut first_compute_wait = self.resolve_compute_wait(ctx, order)?;

        if total_u64 <= MAX_STAGING_SLOT_BYTES {
            let (mut slot, sibling_busy) = self.lock_single_slot()?;
            if sibling_busy {
                self.pipelined_overlaps.fetch_add(1, Ordering::Relaxed);
            }
            let cap = slot.ensure_capacity(ctx, total_u64)?;
            let cap_usize = usize::try_from(cap).map_err(|_err| Error::AllocationTooLarge {
                elements: total_len,
                element_size: 1,
            })?;
            let mut slice_idx = 0usize;
            let mut inner_off = 0usize;
            let staged = fill_slot_from_vectored(
                slot.staging_ptr,
                cap_usize,
                slices,
                &mut slice_idx,
                &mut inner_off,
            );
            slot.record_copy_to_device(
                ctx,
                self,
                dst_buffer,
                dst_offset,
                staged as u64,
                first_compute_wait.take(),
            )?;
            slot.wait_idle(ctx)?;
            return Ok(staged);
        }

        let (mut slot0, mut slot1, chunk_cap_usize) = self.lock_and_size_pair(ctx, total_len)?;

        let mut cur_dst_offset = dst_offset;
        let mut slice_idx = 0usize;
        let mut inner_off = 0usize;
        let mut turn = 0usize;

        let loop_res = (|| -> Result<()> {
            while slice_idx < slices.len() {
                let (active, sibling_in_flight) = if turn == 0 {
                    (&mut *slot0, slot1.in_flight)
                } else {
                    (&mut *slot1, slot0.in_flight)
                };
                active.wait_idle(ctx)?;
                let staged = fill_slot_from_vectored(
                    active.staging_ptr,
                    chunk_cap_usize,
                    slices,
                    &mut slice_idx,
                    &mut inner_off,
                );
                if staged == 0 {
                    break;
                }
                if sibling_in_flight {
                    self.pipelined_overlaps.fetch_add(1, Ordering::Relaxed);
                }
                let staged_u64 = staged as u64;
                active.record_copy_to_device(
                    ctx,
                    self,
                    dst_buffer,
                    cur_dst_offset,
                    staged_u64,
                    first_compute_wait.take(),
                )?;
                cur_dst_offset = cur_dst_offset.saturating_add(staged_u64);
                turn ^= 1;
            }
            Ok(())
        })();

        finish_pair_waits(ctx, &mut slot0, &mut slot1, loop_res)?;
        Ok(total_len)
    }

    pub(super) fn read_into(
        &self,
        ctx: &Inner,
        src_buffer: vk::Buffer,
        src_offset: u64,
        out: &mut [u8],
    ) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let total_u64 = u64::try_from(out.len()).map_err(|_err| Error::AllocationTooLarge {
            elements: out.len(),
            element_size: 1,
        })?;
        let mut first_compute_wait =
            self.resolve_compute_wait(ctx, TransferOrder::OrderedAfterCompute)?;

        if total_u64 <= MAX_STAGING_SLOT_BYTES {
            let (mut slot, sibling_busy) = self.lock_single_slot()?;
            if sibling_busy {
                self.pipelined_overlaps.fetch_add(1, Ordering::Relaxed);
            }
            slot.ensure_capacity(ctx, total_u64)?;
            slot.record_copy_from_device(
                ctx,
                self,
                src_buffer,
                src_offset,
                total_u64,
                first_compute_wait.take(),
            )?;
            slot.wait_idle(ctx)?;
            slot.invalidate(ctx, total_u64)?;
            // SAFETY: `out.len() <= slot.staging_capacity` and `out` is disjoint from `staging_ptr`.
            unsafe {
                ptr::copy_nonoverlapping(slot.staging_ptr, out.as_mut_ptr(), out.len());
            }
            return Ok(());
        }

        let (mut slot0, mut slot1, chunk_cap_usize) = self.lock_and_size_pair(ctx, out.len())?;

        let loop_res = (|| -> Result<()> {
            let first_take = out.len().min(chunk_cap_usize);
            slot0.record_copy_from_device(
                ctx,
                self,
                src_buffer,
                src_offset,
                first_take as u64,
                first_compute_wait.take(),
            )?;
            let mut pending_offset = 0usize;
            let mut pending_len = first_take;
            let mut pending_turn = 0usize;
            let mut next_offset = first_take;

            while pending_len > 0 {
                let next_take = (out.len() - next_offset).min(chunk_cap_usize);
                if next_take > 0 {
                    let next_slot = if pending_turn == 0 {
                        &mut *slot1
                    } else {
                        &mut *slot0
                    };
                    self.pipelined_overlaps.fetch_add(1, Ordering::Relaxed);
                    next_slot.record_copy_from_device(
                        ctx,
                        self,
                        src_buffer,
                        src_offset.saturating_add(next_offset as u64),
                        next_take as u64,
                        None,
                    )?;
                }

                let ready_slot = if pending_turn == 0 {
                    &mut *slot0
                } else {
                    &mut *slot1
                };
                ready_slot.wait_idle(ctx)?;
                ready_slot.invalidate(ctx, pending_len as u64)?;
                if let Some(dst_sub) = out.get_mut(pending_offset..pending_offset + pending_len) {
                    // SAFETY: `pending_len <= ready_slot.staging_capacity` and `ready_slot` is idle.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            ready_slot.staging_ptr,
                            dst_sub.as_mut_ptr(),
                            pending_len,
                        );
                    }
                }

                pending_offset = next_offset;
                pending_len = next_take;
                next_offset = next_offset.saturating_add(next_take);
                pending_turn ^= 1;
            }
            Ok(())
        })();

        finish_pair_waits(ctx, &mut slot0, &mut slot1, loop_res)
    }
}

pub(super) fn get_or_init_staging_pool(ctx: &Inner) -> Result<Arc<StagingPool>> {
    let mut guard = ctx.staging_pool.lock().map_err(|_err| Error::Poisoned)?;
    if let Some(existing) = guard.as_ref() {
        return Ok(Arc::clone(existing));
    }
    let created = Arc::new(StagingPool::new(ctx)?);
    *guard = Some(Arc::clone(&created));
    drop(guard);
    Ok(created)
}
