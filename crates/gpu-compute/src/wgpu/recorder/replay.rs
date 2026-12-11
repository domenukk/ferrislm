//! `O(1)` zero-heap-allocation pass hazard tracking ([`PassHandleSet`]) and zero-churn immutable
//! GPU command replay plans ([`WgpuReplayPlan`]) for [`super::WgpuCommandRecorder`] (`L196.B`).

use core::fmt;
use std::{
    collections::BTreeSet,
    num::NonZeroU64,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use super::{
    MAX_COMPUTE_PASSES_PER_ENCODER, RecordedOp, WgpuCommandRecorder,
    metal_exec::{MetalHazardTracker, RecordedMetalBatch},
};
use crate::{
    error::DeviceError,
    recorder::Stage,
    wgpu::{
        buffer::aligned_wgpu_buffer_size,
        submission::{WgpuQueueTracker, WgpuSubmission},
        uniform_ring::MAX_PARAM_BLOCK_SIZE_BYTES,
    },
    wgpu_send_sync::{OwnedSendSyncWgpu, SendSyncWgpu},
};

/// Global cap on uncommitted pre-encoded `wgpu::CommandBuffer`s across all live replay plans
/// (kept well below Metal's default `MAX_COMMAND_BUFFERS = 64` per queue).
const MAX_PRE_ENCODED_COMMAND_BUFFERS: usize = 8;

static PRE_ENCODED_LIVE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// RAII-counted uncommitted pre-encoded `wgpu::CommandBuffer` batch for pure-`wgpu` replay overlap.
struct PreEncodedSlot {
    cmd_bufs: Vec<OwnedSendSyncWgpu<::wgpu::CommandBuffer>>,
    reserved: usize,
}

impl PreEncodedSlot {
    fn try_reserve(cb_count: usize) -> Option<Self> {
        if cb_count == 0 || cb_count > MAX_PRE_ENCODED_COMMAND_BUFFERS {
            return None;
        }
        let mut count = PRE_ENCODED_LIVE_COUNT.load(Ordering::Acquire);
        loop {
            let next = count.checked_add(cb_count)?;
            if next > MAX_PRE_ENCODED_COMMAND_BUFFERS {
                return None;
            }
            match PRE_ENCODED_LIVE_COUNT.compare_exchange_weak(
                count,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_prev) => {
                    return Some(Self {
                        cmd_bufs: Vec::with_capacity(cb_count),
                        reserved: cb_count,
                    });
                }
                Err(actual) => count = actual,
            }
        }
    }

    fn set_cbs(&mut self, cbs: Vec<::wgpu::CommandBuffer>) {
        self.cmd_bufs = cbs.into_iter().map(OwnedSendSyncWgpu::new).collect();
    }

    fn take_cbs(&mut self) -> Vec<::wgpu::CommandBuffer> {
        self.cmd_bufs
            .drain(..)
            .filter_map(OwnedSendSyncWgpu::into_inner)
            .collect()
    }
}

impl Drop for PreEncodedSlot {
    fn drop(&mut self) {
        self.cmd_bufs.clear();
        PRE_ENCODED_LIVE_COUNT.fetch_sub(self.reserved, Ordering::AcqRel);
    }
}

/// Label assigned to immutable uniform slabs owned by a [`WgpuReplayPlan`].
const REPLAY_UNIFORM_BUFFER_LABEL: &str = "wgpu_replay_plan_uniforms";
/// Label assigned to Group-1 uniform bind groups owned by a [`WgpuReplayPlan`].
const REPLAY_UNIFORM_BG_LABEL: &str = "wgpu_replay_plan_uniform_bg";
/// Label assigned to command encoders submitted by [`WgpuReplayPlan::submit`].
const REPLAY_ENCODER_LABEL: &str = "wgpu_replay_plan_encoder";
/// Label assigned to compute passes inside [`WgpuReplayPlan::submit`].
const REPLAY_PASS_LABEL: &str = "wgpu_replay_plan_pass";

/// Power-of-two capacity of the inline open-addressed hash table in [`PassHandleSet`].
const INLINE_TABLE_CAP: usize = 256;
const INLINE_TABLE_MASK: usize = INLINE_TABLE_CAP - 1;
/// Maximum occupancy (`75%`) before new distinct handles spill into the reusable overflow set.
const INLINE_TABLE_MAX_LOAD: usize = 192;
/// Number of 64-bit words in the 256-bit inline Bloom filter (`4 * 64 = 256` bits).
const BLOOM_WORDS: usize = 4;

const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const SPLITMIX_MUL_A: u64 = 0xbf58_476d_1ce4_e5b9;
const SPLITMIX_MUL_B: u64 = 0x94d0_49bb_1331_11eb;

#[inline]
const fn mix_handle(handle: u64) -> u64 {
    let mut z = handle.wrapping_add(SPLITMIX_GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MUL_A);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL_B);
    z ^ (z >> 31)
}

#[inline]
const fn hash_probes(hash: u64) -> (usize, usize, u64, usize, u64) {
    let [slot_byte, probe_b, ..] = hash.to_le_bytes();
    let b0 = slot_byte as usize;
    let b1 = probe_b as usize;
    (
        b0 & INLINE_TABLE_MASK,
        b0 >> 6,
        1u64 << (b0 & 63),
        b1 >> 6,
        1u64 << (b1 & 63),
    )
}

/// Zero-heap-allocation `O(1)` set of non-zero 64-bit [`crate::BufferHandle`] IDs used to split
/// compute passes across 900+ dispatches without linear scans (`L196.B`).
///
/// Combines a 256-bit two-probe Bloom filter for fast negative rejection with a 256-slot inline
/// linear-probed hash table (`0` = empty sentinel) and an occupied-slot index stack so
/// [`Self::clear`] resets only touched slots in `O(len)` time. Distinct counts exceeding `192`
/// spill into `overflow` without losing exactness.
#[derive(Debug, Clone)]
pub struct PassHandleSet {
    bloom: [u64; BLOOM_WORDS],
    slots: [u64; INLINE_TABLE_CAP],
    dirty_indices: [u8; INLINE_TABLE_MAX_LOAD],
    inline_len: usize,
    has_zero: bool,
    overflow: BTreeSet<u64>,
}

impl Default for PassHandleSet {
    fn default() -> Self {
        Self::new()
    }
}

impl PassHandleSet {
    /// Creates an empty handle set with zero heap allocation (`BTreeSet::new` allocates nothing).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bloom: [0; BLOOM_WORDS],
            slots: [0; INLINE_TABLE_CAP],
            dirty_indices: [0; INLINE_TABLE_MAX_LOAD],
            inline_len: 0,
            has_zero: false,
            overflow: BTreeSet::new(),
        }
    }

    /// Returns `true` when no buffer handles are currently recorded.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && !self.has_zero && self.overflow.is_empty()
    }

    /// Returns the exact count of distinct handles in this set.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inline_len
            .saturating_add(usize::from(self.has_zero))
            .saturating_add(self.overflow.len())
    }

    /// Resets the set to empty in `O(touched_slots)` time without allocating or freeing memory.
    #[inline]
    pub fn clear(&mut self) {
        if self.inline_len > 0 {
            for idx in 0..self.inline_len {
                if let Some(&slot_idx) = self.dirty_indices.get(idx)
                    && let Some(slot) = self.slots.get_mut(usize::from(slot_idx))
                {
                    *slot = 0;
                }
            }
            self.inline_len = 0;
        }
        self.bloom = [0; BLOOM_WORDS];
        self.has_zero = false;
        if !self.overflow.is_empty() {
            self.overflow.clear();
        }
    }

    /// Membership query in expected `O(1)` time (two-probe Bloom check + inline probe).
    #[inline]
    #[must_use]
    pub fn contains(&self, handle: u64) -> bool {
        if handle == 0 {
            return self.has_zero;
        }
        let (mut idx, w0, m0, w1, m1) = hash_probes(mix_handle(handle));
        let hit0 = self.bloom.get(w0).is_some_and(|w| (*w & m0) != 0);
        let hit1 = self.bloom.get(w1).is_some_and(|w| (*w & m1) != 0);
        if !hit0 || !hit1 {
            return false;
        }
        for _ in 0..INLINE_TABLE_CAP {
            let cur = self.slots.get(idx).copied().unwrap_or(0);
            if cur == handle {
                return true;
            }
            if cur == 0 {
                return !self.overflow.is_empty() && self.overflow.contains(&handle);
            }
            idx = (idx + 1) & INLINE_TABLE_MASK;
        }
        self.overflow.contains(&handle)
    }

    /// Returns `true` if any handle in `handles` is present in `self`.
    #[inline]
    #[must_use]
    pub fn contains_any(&self, handles: &[u64]) -> bool {
        !self.is_empty() && handles.iter().any(|&h| self.contains(h))
    }

    /// Inserts `handle`, returning `true` if it was newly added.
    #[inline]
    pub fn insert(&mut self, handle: u64) -> bool {
        if handle == 0 {
            let was_new = !self.has_zero;
            self.has_zero = true;
            return was_new;
        }
        let (mut idx, w0, m0, w1, m1) = hash_probes(mix_handle(handle));
        if let Some(word) = self.bloom.get_mut(w0) {
            *word |= m0;
        }
        if let Some(word) = self.bloom.get_mut(w1) {
            *word |= m1;
        }

        for _ in 0..INLINE_TABLE_CAP {
            let cur = self.slots.get(idx).copied().unwrap_or(0);
            if cur == handle {
                return false;
            }
            if cur == 0 {
                if self.inline_len < INLINE_TABLE_MAX_LOAD
                    && let Some(slot_ref) = self.slots.get_mut(idx)
                {
                    *slot_ref = handle;
                    if let Some(dirty_slot) = self.dirty_indices.get_mut(self.inline_len)
                        && let Ok(idx_u8) = u8::try_from(idx)
                    {
                        *dirty_slot = idx_u8;
                    }
                    self.inline_len += 1;
                    return true;
                }
                return self.overflow.insert(handle);
            }
            idx = (idx + 1) & INLINE_TABLE_MASK;
        }
        self.overflow.insert(handle)
    }

    /// Inserts all handles in `handles`.
    #[inline]
    pub fn insert_slice(&mut self, handles: &[u64]) {
        for &h in handles {
            let _inserted = self.insert(h);
        }
    }
}

#[derive(Debug)]
enum ReplayDispatchKind {
    Direct([u32; 3]),
    Indirect {
        buffer: SendSyncWgpu<::wgpu::Buffer>,
        offset: u64,
    },
}

#[derive(Debug)]
struct ReplayDispatchOp {
    /// `Some(pipeline)` only when the pipeline changed since the prior dispatch in this pass.
    set_pipeline: Option<SendSyncWgpu<::wgpu::ComputePipeline>>,
    bind_group_0: SendSyncWgpu<::wgpu::BindGroup>,
    /// `Some((slab_idx, dyn_offset))` only when Group 1 changed since the prior dispatch.
    set_uniform: Option<(usize, u32)>,
    kind: ReplayDispatchKind,
}

#[derive(Debug)]
enum ReplaySegment {
    ComputePass(Vec<ReplayDispatchOp>),
    Copy {
        src: SendSyncWgpu<::wgpu::Buffer>,
        src_offset: u64,
        dst: SendSyncWgpu<::wgpu::Buffer>,
        dst_offset: u64,
        size: u64,
    },
    EncoderSplit,
    MetalNative(RecordedMetalBatch),
}

struct ImmutableUniformPack {
    buffers: Vec<SendSyncWgpu<::wgpu::Buffer>>,
    bind_groups: Vec<SendSyncWgpu<::wgpu::BindGroup>>,
    slot_refs: Vec<(usize, u32)>,
    unique_slots: usize,
    total_bytes: u64,
}

fn build_immutable_uniform_pack(
    device: &::wgpu::Device,
    layout: &::wgpu::BindGroupLayout,
    alignment: u64,
    staged: &[u8],
    spans: &[(usize, usize)],
) -> Result<ImmutableUniformPack, DeviceError> {
    if spans.is_empty() {
        return Ok(ImmutableUniformPack {
            buffers: Vec::new(),
            bind_groups: Vec::new(),
            slot_refs: Vec::new(),
            unique_slots: 0,
            total_bytes: 0,
        });
    }
    let align = alignment.max(::wgpu::COPY_BUFFER_ALIGNMENT);
    let max_binding = device
        .limits()
        .max_uniform_buffer_binding_size
        .max(device.limits().max_buffer_size.min(u64::from(u32::MAX)));
    let max_slab_usable = max_binding
        .saturating_sub(MAX_PARAM_BLOCK_SIZE_BYTES)
        .max(MAX_PARAM_BLOCK_SIZE_BYTES);
    let binding_size =
        NonZeroU64::new(MAX_PARAM_BLOCK_SIZE_BYTES).ok_or_else(|| DeviceError::Backend {
            message: "MAX_PARAM_BLOCK_SIZE_BYTES must be non-zero".to_owned(),
        })?;

    // Deduplicate identical uniform byte slices across the captured plan so repeated constant
    // blocks share one aligned slot and elide redundant `set_bind_group(1)` calls on replay.
    let mut slab_blobs: Vec<Vec<u8>> = Vec::new();
    let mut dedup: std::collections::HashMap<&[u8], (usize, u32)> =
        std::collections::HashMap::with_capacity(spans.len());
    let mut slot_refs = Vec::with_capacity(spans.len());
    let mut unique_slots = 0usize;

    for &(start, len) in spans {
        let end = start.saturating_add(len);
        let bytes = staged.get(start..end).ok_or_else(|| DeviceError::Backend {
            message: format!(
                "replay uniform span {start}..{end} out of bounds ({})",
                staged.len()
            ),
        })?;
        if let Some(&existing) = dedup.get(bytes) {
            slot_refs.push(existing);
            continue;
        }
        let step_u64 = u64::try_from(bytes.len().max(1))
            .map_err(|e| DeviceError::Backend {
                message: e.to_string(),
            })?
            .next_multiple_of(align);
        let need_new_slab = match slab_blobs.last() {
            None => true,
            Some(cur) => (cur.len() as u64).saturating_add(step_u64) > max_slab_usable,
        };
        if need_new_slab {
            slab_blobs.push(Vec::new());
        }
        let slab_idx = slab_blobs.len().saturating_sub(1);
        let blob = slab_blobs
            .get_mut(slab_idx)
            .ok_or_else(|| DeviceError::Backend {
                message: "replay uniform slab index out of bounds".to_owned(),
            })?;
        let offset_usize = blob.len();
        let offset_u32 = u32::try_from(offset_usize).map_err(|e| DeviceError::Backend {
            message: format!("replay uniform dynamic offset overflow: {e}"),
        })?;
        let step_usize = usize::try_from(step_u64).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        blob.resize(offset_usize.saturating_add(step_usize), 0);
        if let Some(dst) = blob.get_mut(offset_usize..offset_usize.saturating_add(bytes.len())) {
            dst.copy_from_slice(bytes);
        }
        let slot = (slab_idx, offset_u32);
        dedup.insert(bytes, slot);
        slot_refs.push(slot);
        unique_slots += 1;
    }

    let tail_guard = MAX_PARAM_BLOCK_SIZE_BYTES.saturating_sub(align);
    let mut buffers = Vec::with_capacity(slab_blobs.len());
    let mut bind_groups = Vec::with_capacity(slab_blobs.len());
    let mut total_bytes = 0u64;

    for blob in &slab_blobs {
        let raw_size = (blob.len() as u64)
            .saturating_add(tail_guard)
            .max(MAX_PARAM_BLOCK_SIZE_BYTES);
        let alloc_size = aligned_wgpu_buffer_size(raw_size);
        let gpu_buf = device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some(REPLAY_UNIFORM_BUFFER_LABEL),
            size: alloc_size,
            usage: ::wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        {
            let mut view = gpu_buf
                .slice(..alloc_size)
                .get_mapped_range_mut()
                .map_err(|e| DeviceError::Backend {
                    message: format!("replay uniform buffer map failed: {e}"),
                })?;
            view.slice(..blob.len()).copy_from_slice(blob);
        }
        gpu_buf.unmap();
        let bg = device.create_bind_group(&::wgpu::BindGroupDescriptor {
            label: Some(REPLAY_UNIFORM_BG_LABEL),
            layout,
            entries: &[::wgpu::BindGroupEntry {
                binding: 0,
                resource: ::wgpu::BindingResource::Buffer(::wgpu::BufferBinding {
                    buffer: &gpu_buf,
                    offset: 0,
                    size: Some(binding_size),
                }),
            }],
        });
        buffers.push(SendSyncWgpu::new(gpu_buf));
        bind_groups.push(SendSyncWgpu::new(bg));
        total_bytes = total_bytes.saturating_add(alloc_size);
    }

    Ok(ImmutableUniformPack {
        buffers,
        bind_groups,
        slot_refs,
        unique_slots,
        total_bytes,
    })
}

/// Domain-agnostic immutable command replay plan captured from [`WgpuCommandRecorder`] (`L196.B`).
///
/// Freezes pre-split compute passes, buffer copies, dedicated immutable `UNIFORM` parameter slabs
/// (uploaded once at creation via `mapped_at_creation`), pre-resolved `ComputePipeline` and
/// Group-0/Group-1 `BindGroup` handles, and pre-elided `set_pipeline` / `set_bind_group(1)` state
/// transitions (plus coalesced native Apple Metal batches when present).
///
/// Each [`Self::submit`] encodes all pre-split segments into a fresh `CommandEncoder` and calls
/// `queue.submit` with **zero** `BindGroupCache` locks, **zero** `UniformBufferRing` writes,
/// **zero** aliased-write checks, and **zero** pass-split hazard scans. Mutable step inputs can be
/// updated between replays via storage buffers (`DeviceBuffer::write_bytes`).
pub struct WgpuReplayPlan {
    device: SendSyncWgpu<::wgpu::Device>,
    queue: SendSyncWgpu<::wgpu::Queue>,
    segments: Vec<ReplaySegment>,
    uniform_buffers: Vec<SendSyncWgpu<::wgpu::Buffer>>,
    uniform_bind_groups: Vec<SendSyncWgpu<::wgpu::BindGroup>>,
    _retained_shadows: Vec<Arc<super::super::buffer::WgpuBuffer>>,
    pass_count: usize,
    dispatch_count: usize,
    copy_count: usize,
    uniform_slot_count: usize,
    uniform_buffer_bytes: u64,
    queue_tracker: Option<Arc<WgpuQueueTracker>>,
    lost: Option<Arc<core::sync::atomic::AtomicBool>>,
    last_error: Option<Arc<Mutex<Option<String>>>>,
    can_pre_encode: bool,
    pre_encode_cb_count: usize,
    pre_encoded: Mutex<Option<PreEncodedSlot>>,
}

impl fmt::Debug for WgpuReplayPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuReplayPlan")
            .field("pass_count", &self.pass_count)
            .field("dispatch_count", &self.dispatch_count)
            .field("copy_count", &self.copy_count)
            .field("uniform_slot_count", &self.uniform_slot_count)
            .field("uniform_buffer_bytes", &self.uniform_buffer_bytes)
            .field("can_pre_encode", &self.can_pre_encode)
            .finish_non_exhaustive()
    }
}

impl Drop for WgpuReplayPlan {
    fn drop(&mut self) {
        // Release any uncommitted pre-encoded CommandBuffer before destroying its uniform slabs.
        let slot = self
            .pre_encoded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        drop(slot);
        for buf in &self.uniform_buffers {
            buf.destroy();
        }
    }
}

impl WgpuReplayPlan {
    pub(super) fn freeze(mut rec: WgpuCommandRecorder) -> Result<Self, DeviceError> {
        let mut spans = Vec::new();
        for op in &rec.ops {
            if let RecordedOp::Dispatch {
                uniform_span: Some(span),
                ..
            }
            | RecordedOp::DispatchIndirect {
                uniform_span: Some(span),
                ..
            } = op
            {
                spans.push(*span);
            }
        }
        let pack = build_immutable_uniform_pack(
            &rec.device,
            rec.uniform_ring.bind_group_layout(),
            rec.uniform_ring.alignment(),
            &rec.staged_uniforms,
            &spans,
        )?;
        rec.staged_uniforms.clear();

        let mut builder = ReplaySegmentBuilder::new(&pack.slot_refs);
        for op in rec.ops.drain(..) {
            builder.push_op(op)?;
        }
        builder.finish();

        let is_non_empty = builder.dispatch_count > 0 || builder.copy_count > 0;
        let pure_wgpu = builder.segments.iter().all(|seg| {
            matches!(
                seg,
                ReplaySegment::ComputePass(_)
                    | ReplaySegment::Copy { .. }
                    | ReplaySegment::EncoderSplit
            )
        });
        let pre_encode_cb_count = builder
            .segments
            .iter()
            .filter(|seg| matches!(seg, ReplaySegment::EncoderSplit))
            .count()
            .saturating_add(1);
        let can_pre_encode = cfg!(not(target_arch = "wasm32"))
            && is_non_empty
            && pure_wgpu
            && pre_encode_cb_count <= MAX_PRE_ENCODED_COMMAND_BUFFERS;

        Ok(Self {
            device: rec.device,
            queue: rec.queue,
            segments: builder.segments,
            uniform_buffers: pack.buffers,
            uniform_bind_groups: pack.bind_groups,
            _retained_shadows: rec.retained_shadows,
            pass_count: builder.pass_count,
            dispatch_count: builder.dispatch_count,
            copy_count: builder.copy_count,
            uniform_slot_count: pack.unique_slots,
            uniform_buffer_bytes: pack.total_bytes,
            queue_tracker: rec.queue_tracker,
            lost: rec.lost,
            last_error: rec.last_error,
            can_pre_encode,
            pre_encode_cb_count,
            pre_encoded: Mutex::new(None),
        })
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn has_pre_encoded_command_buffer(&self) -> bool {
        self.pre_encoded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn live_pre_encoded_command_buffers() -> usize {
        PRE_ENCODED_LIVE_COUNT.load(Ordering::Acquire)
    }

    fn encode_compute_pass(&self, encoder: &mut ::wgpu::CommandEncoder, ops: &[ReplayDispatchOp]) {
        let mut pass = encoder.begin_compute_pass(&::wgpu::ComputePassDescriptor {
            label: Some(REPLAY_PASS_LABEL),
            timestamp_writes: None,
        });
        for op in ops {
            if let Some(ref pipe) = op.set_pipeline {
                pass.set_pipeline(pipe);
            }
            pass.set_bind_group(0, &*op.bind_group_0, &[]);
            if let Some((slab_idx, dyn_off)) = op.set_uniform
                && let Some(bg1) = self.uniform_bind_groups.get(slab_idx)
            {
                pass.set_bind_group(1, &**bg1, &[dyn_off]);
            }
            match &op.kind {
                ReplayDispatchKind::Direct([gx, gy, gz]) => {
                    pass.dispatch_workgroups(*gx, *gy, *gz);
                }
                ReplayDispatchKind::Indirect { buffer, offset } => {
                    pass.dispatch_workgroups_indirect(buffer, *offset);
                }
            }
        }
    }

    fn encode_pure_wgpu_cbs(&self) -> Vec<::wgpu::CommandBuffer> {
        let device: &::wgpu::Device = &self.device;
        let mut cbs = Vec::with_capacity(self.pre_encode_cb_count);
        let mut encoder = device.create_command_encoder(&::wgpu::CommandEncoderDescriptor {
            label: Some(REPLAY_ENCODER_LABEL),
        });
        let mut encoder_has_ops = false;
        for seg in &self.segments {
            match seg {
                ReplaySegment::ComputePass(ops) => {
                    self.encode_compute_pass(&mut encoder, ops);
                    encoder_has_ops = true;
                }
                ReplaySegment::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    encoder.copy_buffer_to_buffer(src, *src_offset, dst, *dst_offset, *size);
                    encoder_has_ops = true;
                }
                ReplaySegment::EncoderSplit => {
                    if encoder_has_ops {
                        let next =
                            device.create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                                label: Some(REPLAY_ENCODER_LABEL),
                            });
                        cbs.push(core::mem::replace(&mut encoder, next).finish());
                        encoder_has_ops = false;
                    }
                }
                ReplaySegment::MetalNative(_) => {}
            }
        }
        if encoder_has_ops || cbs.is_empty() {
            cbs.push(encoder.finish());
        }
        cbs
    }

    fn try_stash_next_pre_encoded_cb(&self) {
        if self
            .lost
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return;
        }
        let already_present = self
            .pre_encoded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some();
        if already_present {
            return;
        }
        let Some(mut slot) = PreEncodedSlot::try_reserve(self.pre_encode_cb_count) else {
            return;
        };
        slot.set_cbs(self.encode_pure_wgpu_cbs());
        let mut guard = self
            .pre_encoded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(slot);
        }
    }

    fn submit_pure_wgpu_pre_encoded(&self) -> Result<WgpuSubmission, DeviceError> {
        let mut stashed = self
            .pre_encoded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let cbs = stashed
            .as_mut()
            .map(PreEncodedSlot::take_cbs)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| self.encode_pure_wgpu_cbs());

        let submit_tracker = self
            .queue_tracker
            .as_ref()
            .map(|t| (Arc::clone(t), t.note_submit()));
        let sub_idx = self.queue.submit(cbs);
        // Release the consumed pre-encode counter slots now that the CBs have been committed.
        drop(stashed);
        crate::wgpu::buffer::reset_pending_write_bytes();
        super::check_recorder_error_state(self.lost.as_ref(), self.last_error.as_ref(), false)?;

        // Overlap CPU `wgpu-core` pass validation + Metal HAL command encoding for token `t + 1`
        // while the GPU executes token `t`.
        self.try_stash_next_pre_encoded_cb();

        let dev_arc = self.device.to_arc();
        let queue_arc = self.queue.to_arc();
        #[cfg(target_arch = "wasm32")]
        let cb_queue = Arc::clone(&queue_arc);
        let submission = WgpuSubmission::new_with_queue(dev_arc, queue_arc, sub_idx)
            .with_queue_tracker(submit_tracker)
            .with_last_error(self.last_error.clone());
        #[cfg(target_arch = "wasm32")]
        submission.register_queue_callback(&cb_queue);
        Ok(submission)
    }

    /// Returns `true` when this replay plan contains neither dispatches nor buffer copies.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.dispatch_count == 0 && self.copy_count == 0
    }

    /// Returns the number of pre-split compute passes in this replay plan.
    #[must_use]
    pub const fn pass_count(&self) -> usize {
        self.pass_count
    }

    /// Returns the total number of compute dispatches recorded in this replay plan.
    #[must_use]
    pub const fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    /// Returns the total number of buffer-to-buffer copy commands in this replay plan.
    #[must_use]
    pub const fn copy_count(&self) -> usize {
        self.copy_count
    }

    /// Returns the number of deduplicated uniform parameter slots stored on device.
    #[must_use]
    pub const fn uniform_slot_count(&self) -> usize {
        self.uniform_slot_count
    }

    /// Returns the byte footprint of immutable uniform buffers owned by this replay plan.
    #[must_use]
    pub const fn uniform_buffer_bytes(&self) -> u64 {
        self.uniform_buffer_bytes
    }

    /// Encodes and submits the frozen replay plan with zero `BindGroupCache` locks, zero uniform
    /// buffer uploads, zero aliased-write checks, and zero hazard scans (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::DeviceLost`] or [`DeviceError::ExecutionFailed`] on submission error.
    pub fn submit(&self) -> Result<WgpuSubmission, DeviceError> {
        super::check_recorder_error_state(self.lost.as_ref(), self.last_error.as_ref(), true)?;
        if self.can_pre_encode {
            return self.submit_pure_wgpu_pre_encoded();
        }
        let device: &::wgpu::Device = &self.device;
        let queue: &::wgpu::Queue = &self.queue;
        let mut encoder = device.create_command_encoder(&::wgpu::CommandEncoderDescriptor {
            label: Some(REPLAY_ENCODER_LABEL),
        });
        let mut encoder_has_ops = false;
        let mut intermediate = Vec::new();
        let mut tail_metal_cb: Option<crate::metal::MtlCommandBufferHandle> = None;

        for seg in &self.segments {
            match seg {
                ReplaySegment::ComputePass(ops) => {
                    tail_metal_cb = None;
                    self.encode_compute_pass(&mut encoder, ops);
                    encoder_has_ops = true;
                }
                ReplaySegment::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    tail_metal_cb = None;
                    encoder.copy_buffer_to_buffer(src, *src_offset, dst, *dst_offset, *size);
                    encoder_has_ops = true;
                }
                ReplaySegment::EncoderSplit => {
                    if encoder_has_ops {
                        let next =
                            device.create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                                label: Some(REPLAY_ENCODER_LABEL),
                            });
                        let finished = core::mem::replace(&mut encoder, next).finish();
                        intermediate.push(queue.submit(Some(finished)));
                        encoder_has_ops = false;
                    }
                }
                ReplaySegment::MetalNative(metal_batch) => {
                    if encoder_has_ops {
                        let next =
                            device.create_command_encoder(&::wgpu::CommandEncoderDescriptor {
                                label: Some(REPLAY_ENCODER_LABEL),
                            });
                        let finished = core::mem::replace(&mut encoder, next).finish();
                        intermediate.push(queue.submit(Some(finished)));
                        encoder_has_ops = false;
                    } else {
                        intermediate.push(queue.submit(None));
                    }
                    tail_metal_cb = metal_batch.submit_async()?;
                }
            }
        }

        let submit_tracker = self
            .queue_tracker
            .as_ref()
            .map(|t| (Arc::clone(t), t.note_submit()));
        let sub_idx = queue.submit(Some(encoder.finish()));
        if let Some(metal_cb) = tail_metal_cb {
            metal_cb.wait_until_completed()?;
        }
        crate::wgpu::buffer::reset_pending_write_bytes();
        super::check_recorder_error_state(self.lost.as_ref(), self.last_error.as_ref(), false)?;

        let dev_arc = self.device.to_arc();
        let queue_arc = self.queue.to_arc();
        #[cfg(target_arch = "wasm32")]
        let cb_queue = Arc::clone(&queue_arc);
        let submission = WgpuSubmission::new_with_queue(dev_arc, queue_arc, sub_idx)
            .with_additional_submissions(intermediate)
            .with_queue_tracker(submit_tracker)
            .with_last_error(self.last_error.clone());
        #[cfg(target_arch = "wasm32")]
        submission.register_queue_callback(&cb_queue);
        Ok(submission)
    }
}

struct ReplaySegmentBuilder<'a> {
    slot_refs: &'a [(usize, u32)],
    segments: Vec<ReplaySegment>,
    cur_pass: Vec<ReplayDispatchOp>,
    cur_metal: RecordedMetalBatch,
    metal_hazards: MetalHazardTracker,
    written_set: PassHandleSet,
    indirect_set: PassHandleSet,
    active_pipeline_uid: Option<u64>,
    active_uniform: Option<(usize, u32)>,
    encoder_passes: usize,
    pass_count: usize,
    dispatch_count: usize,
    copy_count: usize,
    uniform_cursor: usize,
}

impl<'a> ReplaySegmentBuilder<'a> {
    const fn new(slot_refs: &'a [(usize, u32)]) -> Self {
        Self {
            slot_refs,
            segments: Vec::new(),
            cur_pass: Vec::new(),
            cur_metal: RecordedMetalBatch::empty(),
            metal_hazards: MetalHazardTracker::new(),
            written_set: PassHandleSet::new(),
            indirect_set: PassHandleSet::new(),
            active_pipeline_uid: None,
            active_uniform: None,
            encoder_passes: 0,
            pass_count: 0,
            dispatch_count: 0,
            copy_count: 0,
            uniform_cursor: 0,
        }
    }

    fn flush_pass(&mut self) {
        if !self.cur_pass.is_empty() {
            self.segments
                .push(ReplaySegment::ComputePass(core::mem::take(
                    &mut self.cur_pass,
                )));
            self.written_set.clear();
            self.indirect_set.clear();
            self.active_pipeline_uid = None;
            self.active_uniform = None;
            self.encoder_passes += 1;
            self.pass_count += 1;
            if self.encoder_passes >= MAX_COMPUTE_PASSES_PER_ENCODER {
                self.segments.push(ReplaySegment::EncoderSplit);
                self.encoder_passes = 0;
            }
        }
    }

    fn flush_metal(&mut self) {
        if !self.cur_metal.is_empty() {
            self.segments
                .push(ReplaySegment::MetalNative(self.cur_metal.take()));
            self.metal_hazards.clear();
            self.encoder_passes = 0;
        }
    }

    fn record_dispatch(
        &mut self,
        pipeline_uid: u64,
        pipeline: SendSyncWgpu<::wgpu::ComputePipeline>,
        bind_group_0: SendSyncWgpu<::wgpu::BindGroup>,
        has_uniform: bool,
        written: &[u64],
        kind: ReplayDispatchKind,
    ) {
        self.written_set.insert_slice(written);
        let set_pipeline = (self.active_pipeline_uid != Some(pipeline_uid)).then(|| {
            self.active_pipeline_uid = Some(pipeline_uid);
            pipeline
        });
        let set_uniform = resolve_frozen_uniform(
            has_uniform,
            self.slot_refs,
            &mut self.uniform_cursor,
            &mut self.active_uniform,
        );
        self.cur_pass.push(ReplayDispatchOp {
            set_pipeline,
            bind_group_0,
            set_uniform,
            kind,
        });
        self.dispatch_count += 1;
    }

    fn push_op(&mut self, op: RecordedOp) -> Result<(), DeviceError> {
        match op {
            RecordedOp::Dispatch {
                pipeline_uid,
                pipeline,
                bind_group_0,
                uniform_span,
                written_handles,
                workgroups,
            } => {
                self.flush_metal();
                if !self.cur_pass.is_empty()
                    && self.indirect_set.contains_any(written_handles.as_slice())
                {
                    self.flush_pass();
                }
                self.record_dispatch(
                    pipeline_uid,
                    pipeline,
                    bind_group_0,
                    uniform_span.is_some(),
                    written_handles.as_slice(),
                    ReplayDispatchKind::Direct(workgroups),
                );
            }
            RecordedOp::DispatchIndirect {
                pipeline_uid,
                pipeline,
                bind_group_0,
                uniform_span,
                written_handles,
                indirect_buffer,
                indirect_handle,
                indirect_offset,
            } => {
                self.flush_metal();
                if !self.cur_pass.is_empty()
                    && (self.written_set.contains(indirect_handle)
                        || self.indirect_set.contains_any(written_handles.as_slice()))
                {
                    self.flush_pass();
                }
                let _ins = self.indirect_set.insert(indirect_handle);
                self.record_dispatch(
                    pipeline_uid,
                    pipeline,
                    bind_group_0,
                    uniform_span.is_some(),
                    written_handles.as_slice(),
                    ReplayDispatchKind::Indirect {
                        buffer: indirect_buffer,
                        offset: indirect_offset,
                    },
                );
            }
            RecordedOp::Copy {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                self.flush_metal();
                self.flush_pass();
                self.segments.push(ReplaySegment::Copy {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                });
                self.copy_count += 1;
            }
            RecordedOp::Barrier { src, dst } => {
                if !self.cur_metal.is_empty() {
                    self.metal_hazards.force_next_barrier();
                } else if src != Stage::Compute || dst != Stage::Compute {
                    self.flush_pass();
                }
            }
            RecordedOp::MetalNative(metal_op) => {
                self.flush_pass();
                if !self.cur_metal.can_coalesce_queue(metal_op.queue) {
                    self.flush_metal();
                }
                self.cur_metal.push_op(metal_op, &mut self.metal_hazards)?;
                self.dispatch_count += 1;
            }
            RecordedOp::Timestamp { .. } => {}
        }
        Ok(())
    }

    fn finish(&mut self) {
        self.flush_metal();
        self.flush_pass();
    }
}

#[inline]
fn resolve_frozen_uniform(
    has_uniform: bool,
    slot_refs: &[(usize, u32)],
    cursor: &mut usize,
    active_uniform: &mut Option<(usize, u32)>,
) -> Option<(usize, u32)> {
    if !has_uniform {
        return None;
    }
    let slot = slot_refs.get(*cursor).copied();
    *cursor += 1;
    let target = slot?;
    if *active_uniform == Some(target) {
        None
    } else {
        *active_uniform = Some(target);
        Some(target)
    }
}

#[cfg(test)]
mod pre_encode_tests {
    use super::*;
    use crate::{
        buffer::{BufferDesc, BufferRef},
        device::ComputeDevice,
        dispatch::Dispatch,
        kernel::KernelSpec,
        recorder::{CommandRecorder, Submission},
        wgpu::WgpuDevice,
    };

    #[test]
    fn pre_encoded_slot_enforces_global_cap_and_releases_on_drop() {
        let base = WgpuReplayPlan::live_pre_encoded_command_buffers();
        let mut held = Vec::new();
        while let Some(slot) = PreEncodedSlot::try_reserve(1) {
            held.push(slot);
        }
        assert_eq!(
            WgpuReplayPlan::live_pre_encoded_command_buffers(),
            MAX_PRE_ENCODED_COMMAND_BUFFERS
        );
        assert!(PreEncodedSlot::try_reserve(1).is_none());
        drop(held);
        assert_eq!(WgpuReplayPlan::live_pre_encoded_command_buffers(), base);
    }

    #[test]
    fn replay_plan_pre_encodes_next_cb_and_observes_mutated_inputs() -> Result<(), DeviceError> {
        const REPLAY_PRE_ENCODE_WGSL: &str =
            include_str!("../../../tests/shaders/test_metal_shared_double.tmpl.wgsl");
        const REPLAY_PRE_ENCODE_KERNEL_ID: crate::kernel::KernelId =
            crate::kernel::KernelId::new("replay_pre_encode_test");
        let Ok(dev) = WgpuDevice::new() else {
            return Ok(());
        };
        let spec = KernelSpec::new(REPLAY_PRE_ENCODE_KERNEL_ID, REPLAY_PRE_ENCODE_WGSL);
        let kernel = dev.compile(&spec)?;
        let src = dev.alloc(&BufferDesc::storage(16))?;
        let dst = dev.alloc(&BufferDesc::storage(16))?;
        let mut rec = dev.new_recorder()?;
        rec.dispatch(
            kernel.as_ref(),
            Dispatch::new(1, 1, 1),
            &[
                BufferRef::entire(src.as_ref()),
                BufferRef::entire(dst.as_ref()),
            ],
            &[],
        )?;
        let plan = rec.finish_into_replay_plan()?;
        assert!(!plan.has_pre_encoded_command_buffer());

        for step in 1u32..=5u32 {
            let input = [step, step + 1, step + 2, step + 3];
            src.write_bytes(0, bytemuck::cast_slice(&input))?;
            let mut sub = plan.submit()?;
            assert!(plan.has_pre_encoded_command_buffer());
            sub.wait()?;
            let mut raw = [0u8; 16];
            dst.read_bytes(0, &mut raw)?;
            let out: &[u32] = bytemuck::cast_slice(&raw);
            let expected: Vec<u32> = input.iter().map(|v| v * 2 + 1).collect();
            assert_eq!(out, expected.as_slice(), "step {step} mismatch");
        }
        drop(plan);
        assert_eq!(WgpuReplayPlan::live_pre_encoded_command_buffers(), 0);
        Ok(())
    }
}
