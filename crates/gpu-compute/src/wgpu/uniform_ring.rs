//! Uniform-buffer ring for push constants emulation.
//!
//! WebGPU specification does not support native push constants. This module provides a multi-slab
//! ring buffer and dynamic uniform bind groups to emulate push constants with zero per-dispatch
//! overwrites even when a single command stream records `> 512` dispatches (`MAX_DISPATCHES_PER_SUBMIT`).

use std::{
    collections::BTreeSet,
    num::NonZeroU64,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use super::error::WgpuError;
use crate::DeviceError;

/// Maximum dispatches per individual slab before allocating or advancing to a new uniform slab (`L85.A.1`).
pub const MAX_DISPATCHES_PER_SUBMIT: usize = 512;

/// Standard WebGPU `minUniformBufferOffsetAlignment` in bytes (`256` B, `L180.D`).
pub const DEFAULT_MIN_UNIFORM_ALIGNMENT_BYTES: u64 = 256;

/// Capacity of the default push constant emulation uniform buffer in bytes (`1 MiB` = `4,096` 256-B slots).
pub const UNIFORM_RING_CAPACITY_BYTES: u64 = 1024 * 1024;

/// Maximum payload size for an individual dispatch parameter block (`1 KiB`).
pub const MAX_PARAM_BLOCK_SIZE_BYTES: u64 = 1024;

/// Fallback `usize` ceiling matching [`MAX_PARAM_BLOCK_SIZE_BYTES`].
const MAX_PARAM_BLOCK_SIZE_USIZE: usize = 1024;

/// Non-empty descriptive label applied to uniform ring slab buffers (`L165.E.1`).
pub const UNIFORM_RING_BUFFER_LABEL: &str = "wgpu_uniform_ring";

/// Descriptive label applied to uniform ring bind groups.
const UNIFORM_RING_BIND_GROUP_LABEL: &str = "uniform_ring_bind_group";

/// Descriptive label applied to the uniform ring bind group layout.
const UNIFORM_RING_BGL_LABEL: &str = "uniform_ring_bind_group_layout";

/// Minimum supported dynamic uniform offset alignment (`wgpu::COPY_BUFFER_ALIGNMENT` = `4` B).
const MIN_DYNAMIC_ALIGNMENT_FLOOR_BYTES: u64 = ::wgpu::COPY_BUFFER_ALIGNMENT;

/// Error message when uniform buffer bind group size conversion fails.
const ERR_NON_ZERO_CONVERSION: &str = "failed to create NonZeroU64 for uniform ring buffer";

/// Error message when mutex lock poisoning occurs.
const ERR_MUTEX_POISONED: &str = "uniform ring buffer mutex was poisoned";

/// Error message when active slab index is out of bounds.
const ERR_SLAB_INDEX_OOB: &str = "active uniform slab index out of bounds";

/// A single backing uniform buffer and its bound dynamic-offset [`::wgpu::BindGroup`].
#[derive(Debug, Clone)]
pub struct UniformSlab {
    buffer: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Buffer>,
    bind_group: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::BindGroup>,
    shadow_bytes: Vec<u8>,
    dirty_start: u64,
    dirty_end: u64,
    cursor: u64,
    in_flight_epoch: u64,
    has_unsubmitted_writes: bool,
}

impl UniformSlab {
    fn create(
        device: &::wgpu::Device,
        bind_group_layout: &::wgpu::BindGroupLayout,
        usable_capacity_bytes: u64,
        alignment: u64,
    ) -> Result<Self, WgpuError> {
        let usable = usable_capacity_bytes
            .max(alignment.max(MAX_PARAM_BLOCK_SIZE_BYTES))
            .checked_next_multiple_of(::wgpu::COPY_BUFFER_ALIGNMENT)
            .ok_or_else(|| {
                WgpuError::Backend("uniform slab capacity overflows u64 alignment".to_owned())
            })?;
        // Reserve trailing guard bytes so the last `alignment`-sized slot at
        // `usable - alignment` still satisfies `dynamic_offset + MAX_PARAM_BLOCK_SIZE_BYTES <= size`.
        let tail_guard = MAX_PARAM_BLOCK_SIZE_BYTES.saturating_sub(alignment);
        let size = usable
            .checked_add(tail_guard)
            .and_then(|v| v.checked_next_multiple_of(::wgpu::COPY_BUFFER_ALIGNMENT))
            .ok_or_else(|| {
                WgpuError::Backend("uniform slab allocation size overflows u64".to_owned())
            })?;
        let buffer = device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some(UNIFORM_RING_BUFFER_LABEL),
            size,
            usage: ::wgpu::BufferUsages::UNIFORM | ::wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let binding_size = NonZeroU64::new(MAX_PARAM_BLOCK_SIZE_BYTES)
            .ok_or_else(|| WgpuError::Backend(ERR_NON_ZERO_CONVERSION.to_owned()))?;

        let bind_group = device.create_bind_group(&::wgpu::BindGroupDescriptor {
            label: Some(UNIFORM_RING_BIND_GROUP_LABEL),
            layout: bind_group_layout,
            entries: &[::wgpu::BindGroupEntry {
                binding: 0,
                resource: ::wgpu::BindingResource::Buffer(::wgpu::BufferBinding {
                    buffer: &buffer,
                    offset: 0,
                    size: Some(binding_size),
                }),
            }],
        });

        let shadow_len = usize::try_from(size).map_err(|e| WgpuError::Backend(e.to_string()))?;
        let shadow_bytes = vec![0u8; shadow_len];

        Ok(Self {
            buffer: crate::wgpu_send_sync::SendSyncWgpu::new(buffer),
            bind_group: crate::wgpu_send_sync::SendSyncWgpu::new(bind_group),
            shadow_bytes,
            dirty_start: u64::MAX,
            dirty_end: 0,
            cursor: 0,
            in_flight_epoch: 0,
            has_unsubmitted_writes: false,
        })
    }

    const fn is_idle(&self, completed_epoch: u64) -> bool {
        !self.has_unsubmitted_writes && self.in_flight_epoch <= completed_epoch
    }

    const fn reset_idle(&mut self) {
        self.cursor = 0;
        self.in_flight_epoch = 0;
        self.dirty_start = u64::MAX;
        self.dirty_end = 0;
    }
}

/// Tracks exact in-flight uniform-ring submission epochs so out-of-order concurrent
/// `queue.submit` completion callbacks cannot advance the recycling watermark past an earlier
/// still-pending batch.
#[derive(Debug, Default)]
struct EpochTracker {
    last_issued: u64,
    pending: BTreeSet<u64>,
}

impl EpochTracker {
    fn issue(&mut self) -> u64 {
        let next = self.last_issued.saturating_add(1);
        self.last_issued = next;
        self.pending.insert(next);
        next
    }

    fn complete(&mut self, epoch: u64) {
        self.pending.remove(&epoch);
    }

    fn clear_pending(&mut self) {
        self.pending.clear();
    }

    /// Returns the largest monotonic epoch `W` such that every issued epoch `<= W` has completed.
    fn completed_watermark(&self) -> u64 {
        self.pending
            .first()
            .map_or(self.last_issued, |min_pending| {
                min_pending.saturating_sub(1)
            })
    }
}

#[derive(Debug)]
struct UniformRingState {
    slabs: Vec<UniformSlab>,
    active_slab: usize,
    slab_capacity_bytes: u64,
}

impl UniformRingState {
    fn reserve_slot(
        &mut self,
        device: &::wgpu::Device,
        layout: &::wgpu::BindGroupLayout,
        alignment: u64,
        completed_epoch: u64,
        params: &[u8],
    ) -> Result<(::wgpu::BindGroup, u32), DeviceError> {
        let size = u64::try_from(params.len()).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let step = size.max(1).next_multiple_of(alignment);
        let cur_cursor = self
            .slabs
            .get(self.active_slab)
            .map_or(self.slab_capacity_bytes, |s| s.cursor);
        let raw_aligned = cur_cursor.next_multiple_of(alignment);

        let aligned = if raw_aligned.saturating_add(step) > self.slab_capacity_bytes {
            if let Some(idle_idx) = self.slabs.iter().position(|s| s.is_idle(completed_epoch)) {
                if let Some(reused) = self.slabs.get_mut(idle_idx) {
                    reused.reset_idle();
                }
                self.active_slab = idle_idx;
            } else {
                let new_slab =
                    UniformSlab::create(device, layout, self.slab_capacity_bytes, alignment)
                        .map_err(DeviceError::from)?;
                self.slabs.push(new_slab);
                self.active_slab = self.slabs.len().saturating_sub(1);
            }
            0
        } else {
            raw_aligned
        };

        let slab = self
            .slabs
            .get_mut(self.active_slab)
            .ok_or_else(|| DeviceError::Backend {
                message: ERR_SLAB_INDEX_OOB.to_owned(),
            })?;
        slab.cursor = aligned.saturating_add(step);
        slab.has_unsubmitted_writes = true;

        let start_usize = usize::try_from(aligned).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let end_usize = start_usize.saturating_add(params.len());
        if let Some(dest) = slab.shadow_bytes.get_mut(start_usize..end_usize) {
            dest.copy_from_slice(params);
        }
        slab.dirty_start = slab.dirty_start.min(aligned);
        let end_u64 = u64::try_from(end_usize)
            .map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?
            .next_multiple_of(::wgpu::COPY_BUFFER_ALIGNMENT);
        slab.dirty_end = slab.dirty_end.max(end_u64);

        let offset_u32 = u32::try_from(aligned).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        Ok((slab.bind_group.inner().clone(), offset_u32))
    }

    fn flush_dirty_slabs(&mut self, queue: &::wgpu::Queue) -> Result<u64, DeviceError> {
        let mut queue_writes = 0_u64;
        for slab in &mut self.slabs {
            if slab.dirty_end > slab.dirty_start {
                let slab_buf_bytes =
                    u64::try_from(slab.shadow_bytes.len()).map_err(|e| DeviceError::Backend {
                        message: e.to_string(),
                    })?;
                let start = slab.dirty_start;
                let end = slab
                    .dirty_end
                    .next_multiple_of(::wgpu::COPY_BUFFER_ALIGNMENT)
                    .min(slab_buf_bytes);
                let start_idx = usize::try_from(start).map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
                let end_idx = usize::try_from(end).map_err(|e| DeviceError::Backend {
                    message: e.to_string(),
                })?;
                if let Some(bytes) = slab.shadow_bytes.get(start_idx..end_idx)
                    && !bytes.is_empty()
                {
                    queue.write_buffer(&slab.buffer, start, bytes);
                    queue_writes = queue_writes.saturating_add(1);
                }
                slab.dirty_start = u64::MAX;
                slab.dirty_end = 0;
            }
        }
        Ok(queue_writes)
    }

    fn seal_unsubmitted_slabs(&mut self, epochs: &Mutex<EpochTracker>) -> u64 {
        let has_unsubmitted = self.slabs.iter().any(|slab| slab.has_unsubmitted_writes);
        if !has_unsubmitted {
            return 0;
        }
        let epoch = {
            let mut tracker = epochs
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            tracker.issue()
        };
        for slab in &mut self.slabs {
            if slab.has_unsubmitted_writes {
                slab.has_unsubmitted_writes = false;
                slab.in_flight_epoch = slab.in_flight_epoch.max(epoch);
            }
        }
        epoch
    }

    fn maybe_rewind_to_primary(&mut self, completed_epoch: u64) {
        let half_cap = self.slab_capacity_bytes >> 1;
        let active_past_half = self
            .slabs
            .get(self.active_slab)
            .is_some_and(|s| s.cursor >= half_cap);
        if (self.active_slab > 0 || active_past_half)
            && let Some(primary) = self.slabs.first_mut()
            && primary.is_idle(completed_epoch)
        {
            primary.reset_idle();
            self.active_slab = 0;
        }
    }
}

/// Manages growable slab-allocated uniform buffers and their associated dynamic bind group layout.
#[derive(Debug)]
pub struct UniformBufferRing {
    device: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Device>,
    alignment: u64,
    state: Mutex<UniformRingState>,
    bind_group_layout: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::BindGroupLayout>,
    primary_bind_group: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::BindGroup>,
    queue: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::Queue>,
    epoch_tracker: Arc<Mutex<EpochTracker>>,
    /// Cumulative `queue.write_buffer` uploads executed by this ring (`L188.I`).
    queue_write_calls: AtomicU64,
    /// Cumulative individual dispatch uniform parameter blocks staged into this ring (`L188.I`).
    staged_param_blocks: AtomicU64,
    /// Number of `queue.write_buffer` calls emitted during the most recent batch flush (`L188.I`).
    last_flush_write_calls: AtomicU64,
}

impl UniformBufferRing {
    /// Creates a new uniform buffer ring for the given device and queue with default capacity.
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError`] if buffer or bind group creation fails.
    pub fn new(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        min_uniform_alignment: u64,
    ) -> Result<Self, WgpuError> {
        Self::new_with_slab_capacity(
            device,
            queue,
            min_uniform_alignment,
            UNIFORM_RING_CAPACITY_BYTES,
        )
    }

    /// Creates a new uniform buffer ring with an explicit per-slab byte capacity (`L85.A.1`).
    ///
    /// When a command stream records more dispatches than fit in a single slab, additional
    /// [`UniformSlab`] instances are allocated dynamically rather than wrapping to `0` and
    /// overwriting earlier unsubmitted dispatches.
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError`] if buffer or bind group creation fails.
    pub fn new_with_slab_capacity(
        device: Arc<::wgpu::Device>,
        queue: Arc<::wgpu::Queue>,
        min_uniform_alignment: u64,
        slab_capacity_bytes: u64,
    ) -> Result<Self, WgpuError> {
        let device_min_align = u64::from(device.limits().min_uniform_buffer_offset_alignment);
        let alignment = min_uniform_alignment
            .max(device_min_align)
            .max(MIN_DYNAMIC_ALIGNMENT_FLOOR_BYTES)
            .checked_next_power_of_two()
            .ok_or_else(|| {
                WgpuError::Backend("uniform alignment exceeds u64 power-of-two ceiling".to_owned())
            })?;
        let effective_capacity = slab_capacity_bytes
            .max(alignment.max(MAX_PARAM_BLOCK_SIZE_BYTES))
            .checked_next_multiple_of(::wgpu::COPY_BUFFER_ALIGNMENT)
            .ok_or_else(|| {
                WgpuError::Backend("uniform slab capacity overflows u64 alignment".to_owned())
            })?;

        let bind_group_layout =
            device.create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
                label: Some(UNIFORM_RING_BGL_LABEL),
                entries: &[::wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ::wgpu::ShaderStages::COMPUTE,
                    ty: ::wgpu::BindingType::Buffer {
                        ty: ::wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let first_slab =
            UniformSlab::create(&device, &bind_group_layout, effective_capacity, alignment)?;
        let primary_bind_group = first_slab.bind_group.clone();

        Ok(Self {
            device: crate::wgpu_send_sync::SendSyncWgpu::from_arc(device),
            alignment,
            state: Mutex::new(UniformRingState {
                slabs: vec![first_slab],
                active_slab: 0,
                slab_capacity_bytes: effective_capacity,
            }),
            bind_group_layout: crate::wgpu_send_sync::SendSyncWgpu::new(bind_group_layout),
            primary_bind_group,
            queue: crate::wgpu_send_sync::SendSyncWgpu::from_arc(queue),
            epoch_tracker: Arc::new(Mutex::new(EpochTracker::default())),
            queue_write_calls: AtomicU64::new(0),
            staged_param_blocks: AtomicU64::new(0),
            last_flush_write_calls: AtomicU64::new(0),
        })
    }

    fn completed_watermark(&self) -> u64 {
        self.epoch_tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .completed_watermark()
    }

    fn poll_nonblocking(&self) -> Result<(), DeviceError> {
        match self.device.poll(::wgpu::PollType::Poll) {
            Ok(status) => {
                tracing::trace!(?status, "uniform ring non-blocking device poll");
                Ok(())
            }
            Err(e) => Err(DeviceError::Backend {
                message: format!("Device non-blocking poll failed on uniform ring: {e}"),
            }),
        }
    }

    /// Returns a reference to the uniform bind group layout (Group 1).
    #[must_use]
    pub const fn bind_group_layout(&self) -> &::wgpu::BindGroupLayout {
        self.bind_group_layout.inner()
    }

    /// Returns a reference to the primary cached dynamic bind group (Group 1).
    #[must_use]
    pub const fn bind_group(&self) -> &::wgpu::BindGroup {
        self.primary_bind_group.inner()
    }

    /// Returns the dynamic byte-offset stride derived from `min_uniform_buffer_offset_alignment` (`L180.D`).
    #[must_use]
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Returns the number of allocated uniform buffer slabs (`L85.A.1`).
    #[must_use]
    pub fn slab_count(&self) -> usize {
        self.state.lock().map_or(1, |guard| guard.slabs.len())
    }

    /// Returns cumulative `queue.write_buffer` calls issued by this uniform ring (`L188.I`).
    #[must_use]
    pub fn queue_write_calls_total(&self) -> u64 {
        self.queue_write_calls.load(Ordering::Relaxed)
    }

    /// Returns cumulative dispatch parameter blocks staged into this uniform ring (`L188.I`).
    #[must_use]
    pub fn staged_param_blocks_total(&self) -> u64 {
        self.staged_param_blocks.load(Ordering::Relaxed)
    }

    /// Returns the number of `queue.write_buffer` uploads executed by the most recent flush (`L188.I`).
    #[must_use]
    pub fn last_flush_write_calls(&self) -> u64 {
        self.last_flush_write_calls.load(Ordering::Relaxed)
    }

    /// Resets uniform-ring batch upload telemetry counters (`L188.I`).
    pub fn reset_write_telemetry(&self) {
        self.queue_write_calls.store(0, Ordering::Relaxed);
        self.staged_param_blocks.store(0, Ordering::Relaxed);
        self.last_flush_write_calls.store(0, Ordering::Relaxed);
    }

    /// Validates that `params_len` fits within [`MAX_PARAM_BLOCK_SIZE_BYTES`].
    ///
    /// # Errors
    /// Returns [`DeviceError::ParamsSizeExceeded`] if `params_len` exceeds `MAX_PARAM_BLOCK_SIZE_BYTES`.
    pub fn validate_param_block_size(params_len: usize) -> Result<(), DeviceError> {
        let size = u64::try_from(params_len).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        if size > MAX_PARAM_BLOCK_SIZE_BYTES {
            let max = match usize::try_from(MAX_PARAM_BLOCK_SIZE_BYTES) {
                Ok(v) => v,
                Err(_overflow) => MAX_PARAM_BLOCK_SIZE_USIZE,
            };
            return Err(DeviceError::ParamsSizeExceeded {
                actual: params_len,
                max,
            });
        }
        Ok(())
    }

    /// Writes parameter bytes into the current uniform slab (allocating or recycling an idle slab if full),
    /// returning both the slab's [`::wgpu::BindGroup`] and the aligned dynamic byte offset (`L85.A.1`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ParamsSizeExceeded`] if payload exceeds `MAX_PARAM_BLOCK_SIZE_BYTES`,
    /// or [`DeviceError::Backend`] on mutex synchronization or slab creation failure.
    pub fn write_params_with_bind_group(
        &self,
        params: &[u8],
    ) -> Result<(::wgpu::BindGroup, u32), DeviceError> {
        Self::validate_param_block_size(params.len())?;
        let mut guard = self.state.lock().map_err(|e| DeviceError::Backend {
            message: format!("{ERR_MUTEX_POISONED}: {e}"),
        })?;
        let completed = self.completed_watermark();
        let res = guard.reserve_slot(
            &self.device,
            &self.bind_group_layout,
            self.alignment,
            completed,
            params,
        );
        drop(guard);
        if res.is_ok() {
            self.staged_param_blocks.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    /// Stages a batch of per-dispatch uniform slices into the ring slabs, flushes all dirty
    /// slab ranges in a single contiguous `queue.write_buffer` upload per touched slab, and
    /// seals the slabs under a new submission epoch (`L174.B.2`, `L188.I`).
    ///
    /// # Errors
    /// Returns [`DeviceError`] on size validation, device polling, or mutex synchronization failure.
    pub fn stage_and_flush_batch(
        &self,
        staged_bytes: &[u8],
        spans: &[(usize, usize)],
        out_bindings: &mut Vec<(::wgpu::BindGroup, u32)>,
    ) -> Result<u64, DeviceError> {
        if spans.is_empty() {
            return Ok(0);
        }
        self.poll_nonblocking()?;
        let mut guard = self.state.lock().map_err(|e| DeviceError::Backend {
            message: format!("{ERR_MUTEX_POISONED}: {e}"),
        })?;
        let completed = self.completed_watermark();
        guard.maybe_rewind_to_primary(completed);
        out_bindings.reserve(spans.len());
        for &(start, len) in spans {
            let end = start.checked_add(len).ok_or_else(|| DeviceError::Backend {
                message: "staged uniform slice range overflow".to_owned(),
            })?;
            let params = staged_bytes
                .get(start..end)
                .ok_or_else(|| DeviceError::Backend {
                    message: "staged uniform slice out of bounds".to_owned(),
                })?;
            Self::validate_param_block_size(params.len())?;
            let binding = guard.reserve_slot(
                &self.device,
                &self.bind_group_layout,
                self.alignment,
                completed,
                params,
            )?;
            out_bindings.push(binding);
        }
        let writes = guard.flush_dirty_slabs(&self.queue)?;
        let epoch = guard.seal_unsubmitted_slabs(&self.epoch_tracker);
        drop(guard);
        self.staged_param_blocks
            .fetch_add(spans.len() as u64, Ordering::Relaxed);
        self.queue_write_calls.fetch_add(writes, Ordering::Relaxed);
        self.last_flush_write_calls.store(writes, Ordering::Relaxed);
        Ok(epoch)
    }

    /// Marks an unsubmitted batch epoch as released when submission aborted before reaching
    /// `queue.submit`. Must NOT be called once `queue.submit` has executed.
    pub(super) fn abandon_unsubmitted_epoch(&self, epoch: u64) {
        if epoch == 0 {
            return;
        }
        self.epoch_tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .complete(epoch);
    }

    /// Registers a non-blocking `on_submitted_work_done` callback after `queue.submit` so `epoch`'s
    /// uniform slabs become eligible for cursor rewind once GPU execution completes (`L174.B.2`).
    ///
    /// Out-of-order callbacks from concurrent submissions only retire `epoch` itself; the slab
    /// recycling watermark never advances past any earlier still-pending epoch.
    ///
    /// # Errors
    /// Returns [`DeviceError::Backend`] if non-blocking device polling fails.
    pub(super) fn register_submission_epoch(&self, epoch: u64) -> Result<(), DeviceError> {
        if epoch == 0 {
            return Ok(());
        }
        let tracker = Arc::clone(&self.epoch_tracker);
        self.queue.on_submitted_work_done(move || {
            tracker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .complete(epoch);
        });
        self.poll_nonblocking()?;
        let mut guard = self.state.lock().map_err(|e| DeviceError::Backend {
            message: format!("{ERR_MUTEX_POISONED}: {e}"),
        })?;
        let done = self.completed_watermark();
        guard.maybe_rewind_to_primary(done);
        drop(guard);
        Ok(())
    }

    /// Flushes all batched dirty parameter writes to the backing uniform buffers in a single transfer.
    ///
    /// # Errors
    /// Returns [`DeviceError::Backend`] on mutex synchronization failure.
    pub fn flush_to_queue(&self) -> Result<(), DeviceError> {
        let mut guard = self.state.lock().map_err(|e| DeviceError::Backend {
            message: format!("{ERR_MUTEX_POISONED}: {e}"),
        })?;
        let writes = guard.flush_dirty_slabs(&self.queue)?;
        drop(guard);
        self.queue_write_calls.fetch_add(writes, Ordering::Relaxed);
        self.last_flush_write_calls.store(writes, Ordering::Relaxed);
        Ok(())
    }

    /// Writes parameter bytes into the uniform ring, returning the aligned dynamic byte offset.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::ParamsSizeExceeded`] if payload exceeds `MAX_PARAM_BLOCK_SIZE_BYTES`,
    /// or [`DeviceError::Backend`] on mutex synchronization failure.
    pub fn write_params(&self, params: &[u8]) -> Result<u32, DeviceError> {
        let (_bg, offset) = self.write_params_with_bind_group(params)?;
        Ok(offset)
    }

    /// Marks the submission of unsubmitted direct ring writes without blocking the caller (`L85.A.1`, `L174.B.2`).
    ///
    /// Uses non-blocking [`::wgpu::PollType::Poll`] and `on_submitted_work_done` completion tracking
    /// rather than stalling `CommandStream::submit_async` on a synchronous fence wait.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if mutex locking or non-blocking device polling fails.
    pub fn on_submit(&self) -> Result<(), DeviceError> {
        let (epoch, writes) = {
            let mut guard = self.state.lock().map_err(|e| DeviceError::Backend {
                message: format!("{ERR_MUTEX_POISONED}: {e}"),
            })?;
            let writes = guard.flush_dirty_slabs(&self.queue)?;
            let sealed = guard.seal_unsubmitted_slabs(&self.epoch_tracker);
            drop(guard);
            (sealed, writes)
        };
        if writes > 0 {
            self.queue_write_calls.fetch_add(writes, Ordering::Relaxed);
            self.last_flush_write_calls.store(writes, Ordering::Relaxed);
        }
        if epoch > 0 {
            self.register_submission_epoch(epoch)?;
        } else {
            self.poll_nonblocking()?;
            let mut guard = self.state.lock().map_err(|e| DeviceError::Backend {
                message: format!("{ERR_MUTEX_POISONED}: {e}"),
            })?;
            let done = self.completed_watermark();
            guard.maybe_rewind_to_primary(done);
            drop(guard);
        }
        Ok(())
    }

    /// Resets the uniform ring cursor to `0` and destroys any overflow slabs beyond the primary slab (`L165.E.1`).
    pub fn reset_and_shrink(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active_slab = 0;
        let overflow: Vec<UniformSlab> = if guard.slabs.len() > 1 {
            guard.slabs.drain(1..).collect()
        } else {
            Vec::new()
        };
        for slab in &mut guard.slabs {
            slab.has_unsubmitted_writes = false;
            slab.reset_idle();
        }
        self.epoch_tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear_pending();
        drop(guard);
        for slab in overflow {
            slab.buffer.destroy();
        }
    }
}

impl Drop for UniformBufferRing {
    fn drop(&mut self) {
        let slabs = std::mem::take(
            &mut self
                .state
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .slabs,
        );
        for slab in slabs {
            slab.buffer.destroy();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::EpochTracker;

    #[test]
    fn out_of_order_completion_does_not_advance_watermark_past_pending_epoch() {
        let mut tracker = EpochTracker::default();
        assert_eq!(tracker.completed_watermark(), 0);

        let e1 = tracker.issue();
        let e2 = tracker.issue();
        let e3 = tracker.issue();
        assert_eq!((e1, e2, e3), (1, 2, 3));
        assert_eq!(tracker.completed_watermark(), 0);

        // If submission 2 completes before submission 1 (concurrent out-of-order submit),
        // watermark MUST stay at 0 so slab 1 cannot be recycled while epoch 1 is in flight.
        tracker.complete(e2);
        assert_eq!(tracker.completed_watermark(), 0);

        let e4 = tracker.issue();
        assert_eq!(e4, 4);
        assert_eq!(tracker.completed_watermark(), 0);

        // Once epoch 1 completes, both 1 and already-done 2 are retired; 3 is still pending.
        tracker.complete(e1);
        assert_eq!(tracker.completed_watermark(), 2);

        tracker.complete(e4);
        assert_eq!(tracker.completed_watermark(), 2);

        tracker.complete(e3);
        assert_eq!(tracker.completed_watermark(), 4);
    }
}
