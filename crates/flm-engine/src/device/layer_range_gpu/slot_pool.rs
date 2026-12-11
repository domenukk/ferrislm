//! Per-shard GPU `StreamedExperts` slot pool wrapper for [`super::GpuLayerRangeResources`]
//! (`Track L199.B`).
//!
//! Replaces the hardcoded `slot_pool: None` binding in distributed GPU layer-range worker
//! execution with a validated device-resident [`flm_stream::SlotPool`] + per-layer
//! `expert_to_slot_buf` indirection table resolving directly into [`SlotPoolBinding`].

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{Error, ExpertBundleLayout, Result, SlotId};
use flm_model::model::{Model, SlotChunkBinding, SlotPoolBinding};
use flm_stream::{DEVICE_LUT_MISS_BIT, SlotPool};
use gpu_compute::{Binding, ComputeDevice, TypedBuffer, TypedSlice};

const ZERO_USIZE: usize = 0;
const ONE_USIZE: usize = 1;
const WORD_BYTES: usize = size_of::<u32>();

/// Maximum number of chunk buffers supported in a single multi-chunk shard [`SlotPoolBinding`].
pub const MAX_SHARD_SLOT_CHUNKS: usize = 32;

const ERR_ZERO_SLOTS: &str = "shard slot pool must allocate at least 1 assignable slot";
const ERR_INVALID_STRIDE: &str = "shard slot pool stride_bytes must be a positive multiple of 4";
const ERR_NO_BUNDLE_LAYOUT: &str =
    "shard slot pool requires a model exposing an ExpertBundleLayout";
const ERR_SLOT_TOO_SMALL: &str = "shard slot pool slot_bytes is smaller than ExpertBundleLayout";
const ERR_TOO_MANY_CHUNKS: &str = "shard slot pool chunk count exceeds MAX_SHARD_SLOT_CHUNKS";
const ERR_NO_ACTIVE_CHUNKS: &str = "shard slot pool produced zero bindable arena slices";
const ERR_LUT_OOB: &str = "shard slot pool indirection write out of bounds";
const ERR_U32_OVERFLOW: &str = "shard slot pool parameter overflows u32";

/// Validated per-shard GPU `StreamedExperts` slot pool and device indirection table.
#[derive(Debug)]
pub struct ShardSlotPool {
    pool: Arc<dyn SlotPool>,
    expert_to_slot_buf: TypedBuffer<u32>,
    bundle: ExpertBundleLayout,
    stride_words: u32,
    total_slots_u32: u32,
    layer_count: usize,
    num_routed_experts: usize,
}

impl ShardSlotPool {
    /// Constructs a validated [`ShardSlotPool`] for `model`, deriving its [`ExpertBundleLayout`]
    /// and allocating its device `expert_to_slot_buf` initialized to [`DEVICE_LUT_MISS_BIT`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `model` exposes no [`ExpertBundleLayout`] or `pool` geometry
    /// is incompatible, or [`Error::Compute`] if allocating/initializing the device LUT fails.
    pub fn new(model: &Model, pool: Arc<dyn SlotPool>) -> Result<Self> {
        let bundle = model
            .spec()
            .expert_bundle_layout()?
            .ok_or_else(|| Error::Config(ERR_NO_BUNDLE_LAYOUT.to_owned()))?;
        let layer_count = model.layers.len();
        let num_routed_experts = model.spec().max_routed_experts_per_layer();
        Self::with_bundle_layout(
            model.context.as_ref(),
            pool,
            bundle,
            layer_count,
            num_routed_experts,
        )
    }

    /// Constructs a validated [`ShardSlotPool`] with an explicit [`ExpertBundleLayout`] and
    /// indirection table dimensions `(layer_count, num_routed_experts)`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] on zero capacity, unaligned stride, undersized slots, excessive
    /// chunk count, or `u32` overflow, or [`Error::Compute`] if device allocation fails.
    pub fn with_bundle_layout(
        ctx: &dyn ComputeDevice,
        pool: Arc<dyn SlotPool>,
        bundle: ExpertBundleLayout,
        layer_count: usize,
        num_routed_experts: usize,
    ) -> Result<Self> {
        if pool.num_slots() == ZERO_USIZE || pool.total_slots() == ZERO_USIZE {
            return Err(Error::Config(ERR_ZERO_SLOTS.to_owned()));
        }
        let stride_bytes = pool.stride_bytes();
        if stride_bytes == ZERO_USIZE || !stride_bytes.is_multiple_of(WORD_BYTES) {
            return Err(Error::Config(format!(
                "{ERR_INVALID_STRIDE}: got {stride_bytes}"
            )));
        }
        let bundle_bytes = usize::try_from(bundle.total_bytes)
            .map_err(|err| Error::Config(format!("bundle.total_bytes exceeds usize: {err}")))?;
        if pool.slot_bytes() < bundle_bytes {
            return Err(Error::Config(format!(
                "{ERR_SLOT_TOO_SMALL}: slot_bytes={} < bundle.total_bytes={bundle_bytes}",
                pool.slot_bytes(),
            )));
        }
        if pool.num_chunks() > MAX_SHARD_SLOT_CHUNKS {
            return Err(Error::Config(format!(
                "{ERR_TOO_MANY_CHUNKS}: got {}, max {MAX_SHARD_SLOT_CHUNKS}",
                pool.num_chunks()
            )));
        }
        let stride_words = u32::try_from(stride_bytes.div_euclid(WORD_BYTES))
            .map_err(|err| Error::Config(format!("{ERR_U32_OVERFLOW} (stride_words): {err}")))?;
        let total_slots_u32 = u32::try_from(pool.total_slots())
            .map_err(|err| Error::Config(format!("{ERR_U32_OVERFLOW} (total_slots): {err}")))?;

        let lut_entries = layer_count
            .saturating_mul(num_routed_experts)
            .max(ONE_USIZE);
        let expert_to_slot_buf = TypedBuffer::<u32>::storage(ctx, lut_entries).map_err(|err| {
            Error::Compute(format!(
                "layer-range GPU expert_to_slot_buf alloc failed: {err}"
            ))
        })?;
        expert_to_slot_buf
            .write(&vec![DEVICE_LUT_MISS_BIT; lut_entries])
            .map_err(|err| {
                Error::Compute(format!(
                    "layer-range GPU expert_to_slot_buf init failed: {err}"
                ))
            })?;

        Ok(Self {
            pool,
            expert_to_slot_buf,
            bundle,
            stride_words,
            total_slots_u32,
            layer_count,
            num_routed_experts,
        })
    }

    /// Assignable expert slot capacity (excluding the overflow zero slot).
    #[must_use]
    pub fn num_slots(&self) -> usize {
        self.pool.num_slots()
    }

    /// Total allocated slot count including the overflow zero slot.
    #[must_use]
    pub fn total_slots(&self) -> usize {
        self.pool.total_slots()
    }

    /// Usable byte size of each slot.
    #[must_use]
    pub fn slot_bytes(&self) -> usize {
        self.pool.slot_bytes()
    }

    /// Aligned stride in bytes between consecutive slots.
    #[must_use]
    pub fn stride_bytes(&self) -> usize {
        self.pool.stride_bytes()
    }

    /// Number of backing chunk buffers in the underlying pool.
    #[must_use]
    pub fn num_chunks(&self) -> usize {
        self.pool.num_chunks()
    }

    /// Packed expert bundle layout bound for dispatches using this pool.
    #[must_use]
    pub const fn bundle_layout(&self) -> ExpertBundleLayout {
        self.bundle
    }

    /// Layer dimension of the indirection LUT (`expert_to_slot_buf`).
    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layer_count
    }

    /// Routed-expert row stride of the indirection LUT (`expert_to_slot_buf`).
    #[must_use]
    pub const fn num_routed_experts(&self) -> usize {
        self.num_routed_experts
    }

    /// Total `u32` entries in `expert_to_slot_buf`.
    #[must_use]
    pub const fn indirection_len(&self) -> usize {
        self.expert_to_slot_buf.len()
    }

    /// Borrows the underlying [`SlotPool`].
    #[must_use]
    pub const fn pool(&self) -> &Arc<dyn SlotPool> {
        &self.pool
    }

    /// Borrows the device-resident `expert_to_slot_buf` indirection table.
    #[must_use]
    pub const fn expert_to_slot_buf(&self) -> &TypedBuffer<u32> {
        &self.expert_to_slot_buf
    }

    /// Copies the host `DeviceResidencyLut` mappings into `expert_to_slot_buf` so preloaded
    /// per-shard `SlotPool` experts are immediately addressable by GPU worker dispatches
    /// (`Track L199.B` / `L199.C`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] or [`Error::Compute`] if writing the LUT fails.
    pub fn sync_from_residency_lut(&self, lut: &flm_stream::DeviceResidencyLut) -> Result<usize> {
        let slice = lut.as_slice();
        let cap = self.expert_to_slot_buf.len();
        if slice.is_empty() || cap == ZERO_USIZE {
            return Ok(ZERO_USIZE);
        }
        let write_len = slice.len().min(cap);
        let sub = slice
            .get(..write_len)
            .ok_or_else(|| Error::InvalidArgument(ERR_LUT_OOB.to_owned()))?;
        self.write_indirection_entries(ZERO_USIZE, sub)?;
        Ok(write_len)
    }

    /// Writes `entries` into `expert_to_slot_buf` starting at `offset_words`, validating bounds.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `offset_words + entries.len()` exceeds LUT capacity,
    /// or [`Error::Compute`] if the device write fails.
    pub fn write_indirection_entries(&self, offset_words: usize, entries: &[u32]) -> Result<()> {
        let end = offset_words
            .checked_add(entries.len())
            .ok_or_else(|| Error::InvalidArgument(ERR_LUT_OOB.to_owned()))?;
        if end > self.expert_to_slot_buf.len() {
            return Err(Error::InvalidArgument(format!(
                "{ERR_LUT_OOB}: {offset_words}..{end} > len {}",
                self.expert_to_slot_buf.len()
            )));
        }
        self.expert_to_slot_buf
            .write_at(offset_words, entries)
            .map_err(|err| {
                Error::Compute(format!(
                    "layer-range GPU expert_to_slot_buf write failed: {err}"
                ))
            })
    }

    /// Acquires borrowed device slices covering either the single contiguous arena or every chunk
    /// of a multi-chunk pool.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if the pool is host-only or cannot produce device slices.
    pub fn prepare_slices(&self) -> Result<ShardSlotSlices<'_>> {
        let num_chunks = self.pool.num_chunks();
        if num_chunks <= ONE_USIZE {
            let total = self.pool.total_slots();
            let assignable = self.pool.num_slots();
            let (slice, bound_count) = if total <= self.pool.slots_per_chunk() {
                match self.pool.window_slice(SlotId::new(ZERO_USIZE), total) {
                    Ok(full) => (full, total),
                    Err(flm_stream::StreamError::WindowCrossesChunk { .. }) => {
                        let assign_slice = self
                            .pool
                            .window_slice(SlotId::new(ZERO_USIZE), assignable)
                            .map_err(|err| {
                                Error::Compute(format!(
                                    "layer-range GPU slot window_slice({assignable}) failed: {err}"
                                ))
                            })?;
                        (assign_slice, assignable)
                    }
                    Err(err) => {
                        return Err(Error::Compute(format!(
                            "layer-range GPU slot window_slice({total}) failed: {err}"
                        )));
                    }
                }
            } else {
                let assign_slice = self
                    .pool
                    .window_slice(SlotId::new(ZERO_USIZE), assignable)
                    .map_err(|err| {
                        Error::Compute(format!(
                            "layer-range GPU slot window_slice({assignable}) failed: {err}"
                        ))
                    })?;
                (assign_slice, assignable)
            };
            let bound_u32 = u32::try_from(bound_count).map_err(|err| {
                Error::Config(format!("{ERR_U32_OVERFLOW} (window_slot_count): {err}"))
            })?;
            return Ok(ShardSlotSlices {
                single: Some((slice, bound_u32)),
                chunks: Vec::new(),
            });
        }
        if num_chunks > MAX_SHARD_SLOT_CHUNKS {
            return Err(Error::Config(format!(
                "{ERR_TOO_MANY_CHUNKS}: got {num_chunks}, max {MAX_SHARD_SLOT_CHUNKS}"
            )));
        }
        let mut chunks = Vec::with_capacity(num_chunks);
        for chunk_idx in ZERO_USIZE..num_chunks {
            let slice = self.pool.chunk_slice(chunk_idx).map_err(|err| {
                Error::Compute(format!(
                    "layer-range GPU slot chunk_slice({chunk_idx}) failed: {err}"
                ))
            })?;
            chunks.push((chunk_idx, slice));
        }
        Ok(ShardSlotSlices {
            single: None,
            chunks,
        })
    }

    /// Creates a stack-allocated placeholder array for [`ShardSlotSlices::resolve_binding`].
    #[must_use]
    pub fn empty_chunk_bindings(&self) -> [SlotChunkBinding<'_>; MAX_SHARD_SLOT_CHUNKS] {
        let placeholder: &dyn Binding = &self.expert_to_slot_buf;
        [SlotChunkBinding {
            chunk_idx: ZERO_USIZE,
            arena: placeholder,
            window_base_slot: 0,
            window_slot_count: 0,
        }; MAX_SHARD_SLOT_CHUNKS]
    }
}

/// Borrowed device arena slices obtained from [`ShardSlotPool::prepare_slices`].
pub struct ShardSlotSlices<'a> {
    single: Option<(TypedSlice<'a, u8>, u32)>,
    chunks: Vec<(usize, TypedSlice<'a, u8>)>,
}

impl std::fmt::Debug for ShardSlotSlices<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardSlotSlices")
            .field("has_single", &self.single.is_some())
            .field("num_chunks", &self.chunks.len())
            .finish()
    }
}

impl<'a> ShardSlotSlices<'a> {
    /// Resolves a [`SlotPoolBinding`] suitable for [`flm_model::model::ForwardParams::slot_pool`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::Compute`] if chunk metadata overflows `u32` or no
    /// bindable slice is present.
    pub fn resolve_binding<'b>(
        &'b self,
        owner: &'b ShardSlotPool,
        chunk_storage: &'b mut [SlotChunkBinding<'b>; MAX_SHARD_SLOT_CHUNKS],
    ) -> Result<SlotPoolBinding<'b>>
    where
        'a: 'b,
    {
        if let Some((ref single_slice, window_slot_count)) = self.single {
            let arena: &'b dyn Binding = single_slice;
            return Ok(SlotPoolBinding {
                arena,
                indirection: &owner.expert_to_slot_buf,
                slot_stride_words: owner.stride_words,
                total_slots: owner.total_slots_u32,
                bundle: owner.bundle,
                window_base_slot: 0,
                window_slot_count,
                chunks: &[],
            });
        }
        let spc = owner.pool.slots_per_chunk().max(ONE_USIZE);
        let n_chunks = owner.pool.num_chunks();
        let assignable_slots = owner.pool.num_slots();
        let mut active = ZERO_USIZE;
        for (chunk_idx, slice) in &self.chunks {
            let slot_ref = chunk_storage
                .get_mut(active)
                .ok_or_else(|| Error::Config(ERR_TOO_MANY_CHUNKS.to_owned()))?;
            let base_usize = chunk_idx.saturating_mul(spc);
            let count_usize = if chunk_idx + ONE_USIZE >= n_chunks {
                assignable_slots.saturating_sub(base_usize)
            } else {
                spc
            };
            let base_u32 = u32::try_from(base_usize)
                .map_err(|err| Error::Config(format!("{ERR_U32_OVERFLOW} (chunk base): {err}")))?;
            let count_u32 = u32::try_from(count_usize)
                .map_err(|err| Error::Config(format!("{ERR_U32_OVERFLOW} (chunk count): {err}")))?;
            *slot_ref = SlotChunkBinding {
                chunk_idx: *chunk_idx,
                arena: slice,
                window_base_slot: base_u32,
                window_slot_count: count_u32,
            };
            active += ONE_USIZE;
        }
        let active_chunks = chunk_storage
            .get(..active)
            .ok_or_else(|| Error::Compute(ERR_NO_ACTIVE_CHUNKS.to_owned()))?;
        let first = active_chunks
            .first()
            .ok_or_else(|| Error::Compute(ERR_NO_ACTIVE_CHUNKS.to_owned()))?;
        Ok(SlotPoolBinding {
            arena: first.arena,
            indirection: &owner.expert_to_slot_buf,
            slot_stride_words: owner.stride_words,
            total_slots: owner.total_slots_u32,
            bundle: owner.bundle,
            window_base_slot: first.window_base_slot,
            window_slot_count: first.window_slot_count,
            chunks: active_chunks,
        })
    }
}

/// Wire `Q8_0` activation encoding, decoding, and `f32 -> i8` helper extracted from `mod.rs`.
pub(super) fn encode_q8_0_blocks(values: &[f32], block_elems: usize, out: &mut Vec<u8>) {
    const Q8_MAX_F32: f32 = 127.0;
    const ZERO_F32: f32 = 0.0;
    const ONE_F32: f32 = 1.0;
    for block in values.chunks(block_elems) {
        let max_abs = block.iter().fold(ZERO_F32, |m, &v| m.max(v.abs()));
        let scale_f16 = if max_abs > ZERO_F32 && max_abs.is_finite() {
            half::f16::from_f32(max_abs / Q8_MAX_F32)
        } else {
            half::f16::ZERO
        };
        let scale = scale_f16.to_f32();
        let inv_scale = if scale > ZERO_F32 && scale.is_finite() {
            ONE_F32 / scale
        } else {
            ZERO_F32
        };
        out.extend_from_slice(&scale_f16.to_le_bytes());
        for &v in block {
            let [q_byte] = round_clamped_f32_to_i8(v * inv_scale).to_le_bytes();
            out.push(q_byte);
        }
    }
}

/// Decodes wire `Q8_0` activation blocks into `out`.
pub(super) fn decode_q8_0_blocks(bytes: &[u8], block_elems: usize, out: &mut [f32]) -> Result<()> {
    const F16_SCALE_BYTES: usize = 2;
    let mut cursor = ZERO_USIZE;
    for block in out.chunks_mut(block_elems) {
        let Some(&[sb0, sb1]) = bytes.get(cursor..cursor + F16_SCALE_BYTES) else {
            return Err(Error::InvalidShape("truncated q8_0 block scale".to_owned()));
        };
        let scale = half::f16::from_le_bytes([sb0, sb1]).to_f32();
        cursor += F16_SCALE_BYTES;
        let Some(q_bytes) = bytes.get(cursor..cursor + block.len()) else {
            return Err(Error::InvalidShape(
                "truncated q8_0 block payload".to_owned(),
            ));
        };
        cursor += block.len();
        for (dst, &qb) in block.iter_mut().zip(q_bytes.iter()) {
            *dst = f32::from(i8::from_le_bytes([qb])) * scale;
        }
    }
    Ok(())
}

/// Converts a finite, rounded `f32` clamped to `[-127.0, 127.0]` into an `i8` in $O(1)$
/// using IEEE-754 bit extraction with zero loops and zero lossy `as` casts (`L162.E.3`).
#[must_use]
pub const fn round_clamped_f32_to_i8(v: f32) -> i8 {
    if !v.is_finite() {
        return 0;
    }
    let rounded = v.round().clamp(-127.0, 127.0);
    let bits = rounded.to_bits();
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits < 0x3f80_0000 {
        return 0;
    }
    let exp_biased = (abs_bits >> 23) & 0xff;
    let exp = exp_biased.saturating_sub(127);
    let mag_u32 = if exp >= 7 {
        127
    } else {
        let mantissa_with_hidden = (abs_bits & 0x007f_ffff) | 0x0080_0000;
        mantissa_with_hidden >> (23 - exp)
    };
    let mag_bytes = mag_u32.to_le_bytes();
    let mag_i8 = i8::from_le_bytes([mag_bytes[0] & 0x7f]);
    if (bits >> 31) != 0 {
        mag_i8.saturating_neg()
    } else {
        mag_i8
    }
}

#[derive(Debug)]
struct SessionLruSlot<T> {
    session: Arc<std::sync::Mutex<T>>,
    last_access_tick: u64,
}

#[derive(Debug)]
pub(in super::super) struct SessionLruMap<T> {
    entries: BTreeMap<String, SessionLruSlot<T>>,
    clock: u64,
}

impl<T> Default for SessionLruMap<T> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            clock: 0,
        }
    }
}

impl<T> SessionLruMap<T> {
    #[must_use]
    pub(in super::super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub(in super::super) fn get(&self, key: &str) -> Option<Arc<std::sync::Mutex<T>>> {
        self.entries.get(key).map(|slot| Arc::clone(&slot.session))
    }

    pub(in super::super) fn get_or_insert_with(
        &mut self,
        key: String,
        max_sessions: usize,
        init: impl FnOnce() -> T,
    ) -> Arc<std::sync::Mutex<T>> {
        let cap = max_sessions.max(ONE_USIZE);
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.last_access_tick = tick;
            return Arc::clone(&existing.session);
        }
        self.evict_idle_down_to(cap.saturating_sub(ONE_USIZE));
        let session = Arc::new(std::sync::Mutex::new(init()));
        let out = Arc::clone(&session);
        self.entries.insert(
            key,
            SessionLruSlot {
                session,
                last_access_tick: tick,
            },
        );
        out
    }

    pub(in super::super) fn evict_idle_down_to(&mut self, target_len: usize) {
        while self.entries.len() > target_len {
            let victim = self
                .entries
                .iter()
                .filter(|(_, slot)| Arc::strong_count(&slot.session) == ONE_USIZE)
                .min_by_key(|(_, slot)| slot.last_access_tick)
                .map(|(id, _)| id.clone());
            let Some(victim_key) = victim else { break };
            self.entries.remove(&victim_key);
        }
    }
}

pub(super) fn sync_and_clone_kda_snapshot(
    layer_state: &mut flm_model::model::LayerState,
    step_idx: usize,
) -> Result<Option<flm_model::modules::kda::KdaSpeculativeStepSnapshot>> {
    let flm_model::model::LayerState::Kda {
        conv_q,
        conv_k,
        conv_v,
        ssm,
    } = layer_state
    else {
        return Ok(None);
    };
    if conv_q.device_buffer.is_some() {
        conv_q.sync_from_device()?;
    }
    if conv_k.device_buffer.is_some() {
        conv_k.sync_from_device()?;
    }
    if conv_v.device_buffer.is_some() {
        conv_v.sync_from_device()?;
    }
    if ssm.device_state.is_some() {
        ssm.sync_from_device()?;
    }
    Ok(Some(flm_model::modules::kda::KdaSpeculativeStepSnapshot {
        step_idx,
        h: ssm.state.clone(),
        conv_q: conv_q.buffer.clone(),
        conv_k: conv_k.buffer.clone(),
        conv_v: conv_v.buffer.clone(),
    }))
}

pub(super) fn capture_kda_snapshots_for_layers(
    layers: &mut [flm_model::model::LayerState],
    local_start: usize,
    seq_pos: usize,
    step_idx: usize,
    out: &mut Vec<(
        usize,
        usize,
        flm_model::modules::kda::KdaSpeculativeStepSnapshot,
    )>,
) -> Result<()> {
    for (sub_offset, layer_state) in layers.iter_mut().enumerate() {
        if let Some(snap) = sync_and_clone_kda_snapshot(layer_state, step_idx)? {
            out.push((local_start.saturating_add(sub_offset), seq_pos, snap));
        }
    }
    Ok(())
}

impl super::super::layer_range::LocalLayerRangeExecutor {
    /// Creates a [`Self`] executor with an optional pre-allocated per-shard
    /// `StreamedExperts` [`SlotPool`] and optional pre-populated [`flm_stream::DeviceResidencyLut`]
    /// (`Track L199.B` / `L199.C`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] on invalid/inactive range or incompatible `slot_pool`, or
    /// [`Error::Compute`] if GPU resource setup or LUT upload fails.
    pub fn new_with_slot_pool(
        model: Arc<Model>,
        range: super::super::LayerRange,
        policy: flm_common::policy::ExecutionPolicy,
        slot_pool: Option<Arc<dyn SlotPool>>,
        residency_lut: Option<&flm_stream::DeviceResidencyLut>,
    ) -> Result<Self> {
        Self::new_with_streaming_internal(
            model,
            range,
            policy,
            slot_pool,
            residency_lut,
            None,
            None,
        )
    }

    /// Creates a [`Self`] executor with an optional pre-allocated per-shard
    /// `StreamedExperts` [`SlotPool`], cloned [`flm_stream::ResidencyManager`] template, and
    /// [`flm_stream::IoPool`] for on-demand GPU expert demand-paging when `range` is only
    /// partially preloaded (`Track L199.D`).
    ///
    /// When every active `StreamedMoe` expert in `range` is already mapped (`unmapped == 0`), the
    /// executor stays on the zero-overhead single-`CommandStream` fast path. When `unmapped > 0`
    /// and both `residency_template` and `io_pool` are present, a [`super::ShardDemandPager`] is
    /// attached; if either is absent, construction fails loudly with [`Error::Config`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] on invalid/inactive range, incompatible `slot_pool`, or unmapped
    /// `StreamedMoe` experts without an `IoPool`, or [`Error::Compute`] if GPU setup fails.
    pub fn new_with_streaming(
        model: Arc<Model>,
        range: super::super::LayerRange,
        policy: flm_common::policy::ExecutionPolicy,
        slot_pool: Option<Arc<dyn SlotPool>>,
        residency_template: Option<flm_stream::ResidencyManager>,
        io_pool: Option<Arc<flm_stream::IoPool>>,
    ) -> Result<Self> {
        Self::new_with_streaming_internal(
            model,
            range,
            policy,
            slot_pool,
            None,
            residency_template,
            io_pool,
        )
    }

    fn new_with_streaming_internal(
        model: Arc<Model>,
        range: super::super::LayerRange,
        policy: flm_common::policy::ExecutionPolicy,
        slot_pool: Option<Arc<dyn SlotPool>>,
        residency_lut: Option<&flm_stream::DeviceResidencyLut>,
        residency_template: Option<flm_stream::ResidencyManager>,
        io_pool: Option<Arc<flm_stream::IoPool>>,
    ) -> Result<Self> {
        let num_layers = model.layers.len();
        if range.is_empty() || range.end > num_layers {
            return Err(Error::Config(format!(
                "layer range [{}, {}) is not a non-empty sub-range of 0..{num_layers}",
                range.start, range.end
            )));
        }
        for layer_idx in range.start..range.end {
            if let Some(layer) = model.layers.get(layer_idx)
                && !layer.is_active()
            {
                return Err(Error::Config(format!(
                    "layer {layer_idx} is inactive on this node (loaded with sparse ActiveLayerMask)"
                )));
            }
        }
        let mut gpu =
            super::GpuLayerRangeResources::try_new_with_slot_pool(&model, range, slot_pool)?;
        let effective_lut = residency_lut.or_else(|| {
            residency_template
                .as_ref()
                .map(flm_stream::ResidencyManager::device_lut)
        });
        let mut is_all_resident_gpu = gpu.is_some();
        if let (Some(gpu_res), Some(lut)) = (gpu.as_mut(), effective_lut)
            && let Some(shard_pool) = gpu_res.slot_pool()
        {
            let (unmapped, expected) = count_unmapped_streamed_experts(
                &model,
                range.start..range.end,
                lut.as_slice(),
                shard_pool.num_routed_experts(),
            )?;
            let synced = shard_pool.sync_from_residency_lut(lut)?;
            let num_slots = shard_pool.num_slots();
            let pool_arc = Arc::clone(shard_pool.pool());
            if unmapped > ZERO_USIZE {
                is_all_resident_gpu = false;
                if let (Some(residency), Some(io)) = (residency_template, io_pool) {
                    let pager = super::ShardDemandPager::new(
                        model.context.as_ref(),
                        residency,
                        io,
                        pool_arc,
                        model.config.num_experts_per_tok,
                    )?;
                    gpu_res.set_demand_pager(pager);
                    tracing::info!(
                        start = range.start,
                        end = range.end,
                        unmapped_experts = unmapped,
                        total_streamed_experts = expected,
                        synced_lut_entries = synced,
                        slots = num_slots,
                        "Attached on-demand IoPool ShardDemandPager for partially resident GPU worker"
                    );
                } else {
                    return Err(Error::Config(format!(
                        "layer-range GPU worker [{}..{}) has {unmapped}/{expected} unmapped StreamedMoe experts in ShardSlotPool (slots={num_slots}) and no IoPool/ResidencyManager attached; refusing silent zero-expert truncation — free device RAM, assign fewer layers per phone, or wire IoPool via new_with_streaming",
                        range.start, range.end,
                    )));
                }
            } else {
                tracing::info!(
                    start = range.start,
                    end = range.end,
                    synced_lut_entries = synced,
                    slots = num_slots,
                    "Synced preloaded residency LUT into per-shard GPU ShardSlotPool"
                );
            }
        }
        if is_all_resident_gpu {
            evict_all_resident_shard_mmap_pages(&model);
        }
        Ok(Self {
            model,
            range,
            policy,
            gpu,
            gpu_prewake_enabled: std::sync::atomic::AtomicBool::new(false),
            max_sessions: flm_config::placement::DEFAULT_MAX_WORKER_SESSIONS,
            sessions: std::sync::Mutex::new(SessionLruMap::default()),
        })
    }
}

fn count_unmapped_streamed_experts(
    model: &Model,
    layers: std::ops::Range<usize>,
    lut_entries: &[u32],
    lut_stride: usize,
) -> Result<(usize, usize)> {
    let weights = model.ensure_graph_weights()?;
    let mut unmapped = ZERO_USIZE;
    let mut expected = ZERO_USIZE;
    for layer_idx in layers {
        let lw = weights.layer(flm_common::LayerIdx::new(layer_idx))?;
        if !matches!(&lw.mlp, flm_model::model::graph_weights::MlpWeights::Moe(moe) if moe.is_streaming)
        {
            continue;
        }
        let n_routed = match model.layers.get(layer_idx).map(|layer| &layer.mlp) {
            Some(flm_model::model::MlpModule::Moe(moe)) => {
                moe.num_experts.max(moe.experts.len()).min(lut_stride)
            }
            _ => lut_stride,
        };
        let row_start = layer_idx.saturating_mul(lut_stride);
        expected = expected.saturating_add(n_routed);
        for expert_idx in ZERO_USIZE..n_routed {
            let entry = lut_entries
                .get(row_start.saturating_add(expert_idx))
                .copied()
                .unwrap_or(DEVICE_LUT_MISS_BIT);
            if (entry & DEVICE_LUT_MISS_BIT) != 0 {
                unmapped = unmapped.saturating_add(ONE_USIZE);
            }
        }
    }
    Ok((unmapped, expected))
}

/// Advises the OS to drop clean file-backed mmap pages (`Advice::DontNeed`) for an All-Resident
/// GPU `LayerRange` shard whose trunk and expert weights are already resident in Vulkan VRAM.
pub(in crate::device) fn evict_all_resident_shard_mmap_pages(model: &Model) {
    model.lm_head.advise_archive_dontneed();
    if let Some(store) = &model.expert_store
        && let Err(err) = store
            .safetensors()
            .advise_all(flm_safetensors::Advice::DontNeed)
    {
        tracing::debug!(
            error = %err,
            "Advisory DontNeed after all-resident shard GPU upload returned warning"
        );
    }
    for layer in &model.layers {
        if !layer.is_active() {
            continue;
        }
        match &layer.attention {
            flm_model::model::AttentionModule::Mla(mla) => {
                mla.q_a_proj.advise_archive_dontneed();
                mla.q_b_proj.advise_archive_dontneed();
                mla.kv_a_proj_with_mqa.advise_archive_dontneed();
                mla.kv_b_proj.advise_archive_dontneed();
                mla.dense.advise_archive_dontneed();
            }
            flm_model::model::AttentionModule::Gqa(gqa) => {
                gqa.q_proj.advise_archive_dontneed();
                gqa.k_proj.advise_archive_dontneed();
                gqa.v_proj.advise_archive_dontneed();
                gqa.o_proj.advise_archive_dontneed();
            }
            flm_model::model::AttentionModule::Kda(kda) => {
                kda.q_proj.advise_archive_dontneed();
                kda.k_proj.advise_archive_dontneed();
                kda.v_proj.advise_archive_dontneed();
                kda.o_proj.advise_archive_dontneed();
            }
            flm_model::model::AttentionModule::Mamba2(_)
            | flm_model::model::AttentionModule::Rwkv7(_) => {}
        }
    }
}
