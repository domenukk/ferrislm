//! Slot pool binding and window resolution helpers for the decode state machine.

use flm_common::{LayerIdx, MlpKind, SlotId};
use flm_model::model::{SlotChunkBinding, SlotPoolBinding};

use crate::{
    decode::helpers::{MAX_STACK_ROUTER_READBACK, map_compute_error},
    state::{GpuDecodeState, SessionState},
};

/// The slot window bound for a layer's execution.
///
/// A layer's experts must be addressable by one binding, and a partitioned pool gives each layer
/// its own range. Pools that are bindable in full report the whole arena as the window.
#[derive(Debug, Clone, Copy)]
pub struct SlotWindow {
    /// Starting slot index within the arena.
    pub base: SlotId,
    /// Number of slots spanning this window.
    pub count: usize,
}

/// Resolve the slot window a layer's dispatches should bind.
pub fn resolve_slot_window(state: &SessionState, layer_idx: LayerIdx) -> SlotWindow {
    if let Some(partition) = state
        .residency()
        .and_then(|res| res.layer_partition(layer_idx))
    {
        return SlotWindow {
            base: partition.base(),
            count: partition.len(),
        };
    }
    let whole_arena = state.slot_pool().map_or(0, |pool| {
        let total = pool.total_slots();
        if total > 0
            && total <= pool.slots_per_chunk()
            && pool.window_slice(SlotId::new(0), total).is_ok()
        {
            total
        } else {
            pool.num_slots()
        }
    });
    SlotWindow {
        base: SlotId::new(0),
        count: whole_arena,
    }
}

/// Return `true` when the [`SlotWindow`] for `layer_idx` can be bound on-device in a single
/// window slice or across at most `MAX_SCOPED_WINDOW_CHUNKS` chunk slices.
#[must_use]
pub fn is_state_layer_window_bindable(state: &SessionState, layer_idx: LayerIdx) -> bool {
    let Some(pool) = state.slot_pool() else {
        return true;
    };
    if pool.num_chunks() <= 1 {
        return true;
    }
    let window = resolve_slot_window(state, layer_idx);
    let spc = pool.slots_per_chunk().max(1);
    let start_chunk = window.base.get().div_euclid(spc);
    let end_slot = window
        .base
        .get()
        .saturating_add(window.count)
        .saturating_sub(1);
    let end_chunk = end_slot
        .div_euclid(spc)
        .min(pool.num_chunks().saturating_sub(1));
    if start_chunk == end_chunk && pool.window_slice(window.base, window.count).is_ok() {
        return true;
    }
    let chunks_needed = end_chunk.saturating_sub(start_chunk).saturating_add(1);
    chunks_needed <= MAX_SCOPED_WINDOW_CHUNKS
}

/// Resolve the slot pool binding for a layer's dispatch.
pub fn resolve_slot_binding<'a>(
    state: &'a SessionState,
    gpu: &'a GpuDecodeState,
    layer_idx: LayerIdx,
    arena_slice: Option<&'a gpu_compute::TypedSlice<'a, u8>>,
    chunks: &'a [SlotChunkBinding<'a>],
) -> Option<SlotPoolBinding<'a>> {
    let pool = state.slot_pool()?;
    let stride_words = match u32::try_from(pool.stride_bytes().div_euclid(4)) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "SlotPool stride words overflow u32");
            return None;
        }
    };
    let total_slots = match u32::try_from(pool.total_slots()) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "SlotPool total slots overflow u32");
            return None;
        }
    };
    let Some(bundle) = gpu.expert_bundle else {
        tracing::error!(
            "streaming slot pool is active but the model exposes no expert bundle layout"
        );
        return None;
    };

    let (arena, window_base_slot, window_slot_count) = if let Some(slice) = arena_slice {
        let window = resolve_slot_window(state, layer_idx);
        let window_base_slot = match u32::try_from(window.base.get()) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "Slot window base overflows u32");
                return None;
            }
        };
        let window_slot_count = match u32::try_from(window.count) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "Slot window count overflows u32");
                return None;
            }
        };
        let arena_binding: &'a dyn gpu_compute::Binding = slice;
        (arena_binding, window_base_slot, window_slot_count)
    } else if let Some(first) = chunks.first() {
        (first.arena, first.window_base_slot, first.window_slot_count)
    } else {
        tracing::error!("streaming slot pool is active but no arena window or chunks were bound");
        return None;
    };

    Some(SlotPoolBinding {
        arena,
        indirection: &gpu.expert_to_slot_buf,
        slot_stride_words: stride_words,
        total_slots,
        bundle,
        window_base_slot,
        window_slot_count,
        chunks,
    })
}

pub(crate) const MAX_SCOPED_WINDOW_CHUNKS: usize = 32;

/// Stack-allocated holder for either a single-chunk window slice or multi-chunk slices
/// covering a layer's [`SlotWindow`].
pub(crate) struct ScopedSlotWindowSlices<'a> {
    single_arena_slice: Option<gpu_compute::TypedSlice<'a, u8>>,
    chunk_slices: [Option<gpu_compute::TypedSlice<'a, u8>>; MAX_SCOPED_WINDOW_CHUNKS],
}

impl<'a> ScopedSlotWindowSlices<'a> {
    /// Slices the [`SlotPool`] for `layer_idx`, falling back to per-chunk slices when
    /// a multi-chunk window crosses a chunk boundary.
    pub(crate) fn new(state: &'a SessionState, layer_idx: LayerIdx) -> Self {
        let mut single_arena_slice = None;
        let mut chunk_slices: [Option<gpu_compute::TypedSlice<'a, u8>>; MAX_SCOPED_WINDOW_CHUNKS] =
            Default::default();

        if let Some(pool) = state.slot_pool() {
            let window = resolve_slot_window(state, layer_idx);
            let can_single_slice = if pool.num_chunks() <= 1 {
                true
            } else if window.count > 0 {
                let spc = pool.slots_per_chunk().max(1);
                let start_chunk = match window.base.get().checked_div(spc).as_ref() {
                    Some(&val) => val,
                    None => 0,
                };
                let end_slot = window
                    .base
                    .get()
                    .saturating_add(window.count)
                    .saturating_sub(1);
                let end_chunk = match end_slot.checked_div(spc).as_ref() {
                    Some(&val) => val,
                    None => 0,
                };
                start_chunk == end_chunk
            } else {
                false
            };
            if can_single_slice {
                match pool.window_slice(window.base, window.count) {
                    Ok(slice) => {
                        single_arena_slice = Some(slice);
                    }
                    Err(err) => {
                        tracing::trace!(%err, "Single window slice unavailable");
                    }
                }
            } else if pool.num_chunks() > 1 && window.count > 0 {
                let spc = pool.slots_per_chunk().max(1);
                let start_chunk = window.base.get().div_euclid(spc);
                let end_slot = window
                    .base
                    .get()
                    .saturating_add(window.count)
                    .saturating_sub(1);
                let end_chunk = end_slot
                    .div_euclid(spc)
                    .min(pool.num_chunks().saturating_sub(1));
                let mut idx = 0usize;
                for c in start_chunk..=end_chunk {
                    let Some(slot_ref) = chunk_slices.get_mut(idx) else {
                        break;
                    };
                    match pool.chunk_slice(c) {
                        Ok(slice) => {
                            *slot_ref = Some(slice);
                            idx += 1;
                        }
                        Err(chunk_err) => {
                            tracing::trace!(%chunk_err, chunk = c, "Failed to get chunk slice");
                        }
                    }
                }
            }
        }

        Self {
            single_arena_slice,
            chunk_slices,
        }
    }

    /// Populates `out_bindings` from any multi-chunk slices and resolves the [`SlotPoolBinding`].
    pub(crate) fn resolve_binding<'b>(
        &'b self,
        state: &'b SessionState,
        gpu: &'b GpuDecodeState,
        layer_idx: LayerIdx,
        out_bindings: &'b mut [SlotChunkBinding<'b>; MAX_SCOPED_WINDOW_CHUNKS],
    ) -> Option<SlotPoolBinding<'b>>
    where
        'a: 'b,
    {
        if self.single_arena_slice.is_some() {
            return resolve_slot_binding(
                state,
                gpu,
                layer_idx,
                self.single_arena_slice.as_ref(),
                &[],
            );
        }

        let mut num_active = 0usize;
        if let Some(pool) = state.slot_pool() {
            let window = resolve_slot_window(state, layer_idx);
            let spc = pool.slots_per_chunk().max(1);
            let start_chunk = window.base.get().div_euclid(spc);
            let n_chunks = pool.num_chunks();
            for (offset, maybe_slice) in self.chunk_slices.iter().enumerate() {
                let Some(slice) = maybe_slice else {
                    break;
                };
                let Some(out_slot) = out_bindings.get_mut(num_active) else {
                    break;
                };
                let c = start_chunk + offset;
                let Ok(base) = u32::try_from(c.saturating_mul(spc)) else {
                    tracing::warn!(chunk = c, "Slot chunk base overflows u32");
                    return None;
                };
                let count = if c + 1 >= n_chunks {
                    pool.num_slots().saturating_sub(c.saturating_mul(spc))
                } else {
                    spc
                };
                let Ok(count_u32) = u32::try_from(count) else {
                    tracing::warn!(count, "Slot chunk count overflows u32");
                    return None;
                };
                *out_slot = SlotChunkBinding {
                    chunk_idx: c,
                    arena: slice,
                    window_base_slot: base,
                    window_slot_count: count_u32,
                };
                num_active += 1;
            }
        }

        let active_bindings = out_bindings.get(..num_active)?;
        resolve_slot_binding(state, gpu, layer_idx, None, active_bindings)
    }

    /// Creates a zeroed stack array of [`SlotChunkBinding`]s for [`Self::resolve_binding`].
    pub(crate) fn empty_bindings(
        gpu: &GpuDecodeState,
    ) -> [SlotChunkBinding<'_>; MAX_SCOPED_WINDOW_CHUNKS] {
        let dummy_arena: &dyn gpu_compute::Binding = &gpu.expert_to_slot_buf;
        [SlotChunkBinding {
            chunk_idx: 0,
            arena: dummy_arena,
            window_base_slot: 0,
            window_slot_count: 0,
        }; MAX_SCOPED_WINDOW_CHUNKS]
    }
}

const WEIGHT_RENORM_EPSILON: f32 = 1e-6;

/// Compacts resident slots (`slot != overflow_slot`) to the front (`0..active_k`),
/// L1-renormalizes their weights to preserve the original routing sum, and pads
/// inactive entries (`active_k..top_k`) with the first active slot (`weight = 0.0`)
/// so the GPU kernel skips duplicate padded slots with zero memory reads and never
/// dispatches `overflow_pool` (`L83.A.6`).
pub(crate) fn compact_and_renormalize_mapped_slots(
    mapped_slice: &mut [u32],
    w_slice: &mut [f32],
    overflow_slot: u32,
    fallback_window_slot: u32,
) {
    let orig_sum: f32 = w_slice.iter().copied().sum();
    let mut compacted_slots = [0u32; MAX_STACK_ROUTER_READBACK];
    let mut compacted_weights = [0.0f32; MAX_STACK_ROUTER_READBACK];
    let mut active_k = 0usize;
    for (&slot, &w) in mapped_slice.iter().zip(w_slice.iter()) {
        if slot != overflow_slot
            && let (Some(dst_s), Some(dst_w)) = (
                compacted_slots.get_mut(active_k),
                compacted_weights.get_mut(active_k),
            )
        {
            *dst_s = slot;
            *dst_w = w;
            active_k += 1;
        }
    }
    let kept_sum: f32 = compacted_weights
        .get(..active_k)
        .map_or(0.0, |s| s.iter().copied().sum());
    let scale = if kept_sum > WEIGHT_RENORM_EPSILON {
        orig_sum / kept_sum
    } else {
        1.0
    };
    let pad_slot = if active_k > 0 {
        compacted_slots[0]
    } else {
        fallback_window_slot
    };
    for (i, (slot_out, w_out)) in mapped_slice.iter_mut().zip(w_slice.iter_mut()).enumerate() {
        if i < active_k
            && let (Some(&s), Some(&w)) = (compacted_slots.get(i), compacted_weights.get(i))
        {
            *slot_out = s;
            *w_out = w * scale;
        } else {
            *slot_out = pad_slot;
            *w_out = 0.0;
        }
    }
}

pub(crate) fn populate_multi_chunk_bindings<'a>(
    pool: &'a dyn flm_stream::SlotPool,
    mapped_slots: &[u32],
    dummy_arena: &'a dyn gpu_compute::Binding,
    stack_chunk_slices: &mut [Option<gpu_compute::TypedSlice<'a, u8>>; MAX_STACK_ROUTER_READBACK],
    stack_chunk_bindings: &mut [SlotChunkBinding<'a>; MAX_STACK_ROUTER_READBACK],
) -> flm_common::Result<usize> {
    let (n_chunks, spc) = (pool.num_chunks(), pool.slots_per_chunk());
    let top_k = mapped_slots.len().min(MAX_STACK_ROUTER_READBACK);
    let mut active_mask: u64 = 0;
    for &slot in mapped_slots.get(..top_k).unwrap_or(mapped_slots) {
        let chunk_idx = match pool.locate_slot(SlotId::new(slot as usize)) {
            Ok(loc) => loc.chunk_idx,
            Err(_err) if (slot as usize) == pool.overflow_slot().get() => n_chunks,
            Err(_err) => (slot as usize).checked_div(spc).unwrap_or(n_chunks),
        };
        if chunk_idx < 64 {
            active_mask |= 1u64 << chunk_idx;
        }
    }
    if active_mask == 0 && mapped_slots.is_empty() {
        let chunks_to_bind = (n_chunks + 1).min(64);
        active_mask = if chunks_to_bind >= 64 {
            u64::MAX
        } else {
            (1u64 << chunks_to_bind) - 1
        };
    }
    let mut num_active_chunks = 0usize;
    for c in 0..=n_chunks {
        if (active_mask & (1u64 << c)) == 0 || num_active_chunks >= MAX_STACK_ROUTER_READBACK {
            continue;
        }
        let slice = match pool.chunk_slice(c) {
            Ok(s) => s,
            Err(_err) if c == n_chunks => continue,
            Err(err) => {
                return Err(flm_common::Error::Compute(format!(
                    "Chunk {c} slice: {err}"
                )));
            }
        };
        let (base_slot, count_u32) = if c == n_chunks {
            let ob = u32::try_from(pool.overflow_slot().get())
                .map_err(|e| flm_common::Error::Compute(format!("Overflow base: {e}")))?;
            (ob, 1u32)
        } else {
            let base = u32::try_from(c.saturating_mul(spc))
                .map_err(|e| flm_common::Error::Compute(format!("Chunk base: {e}")))?;
            let count = if c == n_chunks - 1 {
                pool.num_slots().saturating_sub(c.saturating_mul(spc))
            } else {
                spc
            };
            let count_u32 = u32::try_from(count)
                .map_err(|e| flm_common::Error::Compute(format!("Chunk count: {e}")))?;
            (base, count_u32)
        };
        if let (Some(ss), Some(bs)) = (
            stack_chunk_slices.get_mut(num_active_chunks),
            stack_chunk_bindings.get_mut(num_active_chunks),
        ) {
            *ss = Some(slice);
            *bs = SlotChunkBinding {
                chunk_idx: c,
                arena: dummy_arena,
                window_base_slot: base_slot,
                window_slot_count: count_u32,
            };
            num_active_chunks += 1;
        }
    }
    Ok(num_active_chunks)
}

/// Canonical 3 speculative verification windows (`W0 = 1..=7`, `W1 = 8..=15`, `W2 = 16..=23`) for `StreamMode::Verify` (`L103.B.1`).
pub const VERIFY_SPECULATIVE_WINDOWS: [(usize, usize); 3] = [(1, 7), (8, 15), (16, 23)];

/// Extract the `window_miss_mask` for speculative window `window_idx` (`0..3`) and return the earliest missed layer $l^*$ (`L103.B.1`).
#[must_use]
pub fn evaluate_verify_window_miss_mask(
    layer_miss_mask: u32,
    window_idx: usize,
) -> (u32, Option<usize>) {
    let Some(&(start_layer, end_layer)) = VERIFY_SPECULATIVE_WINDOWS.get(window_idx) else {
        return (0, None);
    };
    let mut window_miss_mask = 0u32;
    for l in start_layer..=end_layer {
        if (layer_miss_mask & (1u32 << l)) != 0 {
            window_miss_mask |= 1u32 << (l - start_layer);
        }
    }
    let earliest = if window_miss_mask != 0 {
        Some(start_layer + (window_miss_mask.trailing_zeros() as usize))
    } else {
        None
    };
    (window_miss_mask, earliest)
}

/// Harvest soft-miss token routing summaries across layers and promote corresponding experts.
///
/// # Errors
/// Returns [`flm_common::Error`] if buffer readback, background `IoPool` promotion, or LUT sync fails.
pub fn harvest_soft_miss_routing_summary_and_promote(
    state: &mut SessionState,
    model: &flm_model::model::Model,
    gpu: &GpuDecodeState,
) -> flm_common::Result<usize> {
    const MAX_SUMMARY_WORDS: usize = 1 + 128 * 9;
    if !state
        .coordinator()
        .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss)
    {
        return Ok(0);
    }
    let target_words = gpu
        .token_routing_summary_buf
        .len()
        .clamp(1, MAX_SUMMARY_WORDS);
    let mut summary_words = [0u32; MAX_SUMMARY_WORDS];
    if let Some(dst) = summary_words.get_mut(..target_words) {
        gpu.token_routing_summary_buf
            .read_into(dst)
            .map_err(|err| map_compute_error(model, &err))?;
    }
    let active = summary_words.get(..target_words).unwrap_or(&summary_words);
    harvest_soft_miss_routing_summary_words_and_promote(state, model, gpu, active)
}

/// Harvest soft-miss token routing summaries from an already-read `summary_words` slice and promote corresponding experts.
///
/// # Errors
/// Returns [`flm_common::Error`] if background `IoPool` promotion or LUT sync fails.
pub fn harvest_soft_miss_routing_summary_words_and_promote(
    state: &mut SessionState,
    model: &flm_model::model::Model,
    gpu: &GpuDecodeState,
    summary_words: &[u32],
) -> flm_common::Result<usize> {
    const SUMMARY_FIRST_IDS_OFFSET: usize = 2;
    const SUMMARY_WORDS_PER_LAYER: usize = 9;
    const MAX_SUMMARY_TOP_K: usize = flm_stream::COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K;

    if !state
        .coordinator()
        .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss)
    {
        return Ok(0);
    }
    let top_k = model.config.num_experts_per_tok.min(MAX_SUMMARY_TOP_K);
    let max_layers = model.layers.len();
    let max_moe_summaries = summary_words
        .len()
        .saturating_sub(1)
        .div_euclid(SUMMARY_WORDS_PER_LAYER);
    if top_k == 0 || max_layers == 0 || max_moe_summaries == 0 {
        return Ok(0);
    }
    let num_experts_u32 = u32::try_from(model.config.num_experts)
        .map_err(|err| flm_common::Error::Compute(format!("num_experts overflows u32: {err}")))?;
    let mut layer_pairs: Vec<(LayerIdx, &[u32])> = Vec::with_capacity(max_layers);
    let mut moe_idx = 0usize;
    for l in 0..max_layers {
        if !matches!(model.plans.get(l).map(|p| p.mlp), Some(MlpKind::Moe)) {
            continue;
        }
        if moe_idx >= max_moe_summaries {
            break;
        }
        let start = SUMMARY_FIRST_IDS_OFFSET + moe_idx * SUMMARY_WORDS_PER_LAYER;
        moe_idx += 1;
        if let Some(slice) = summary_words.get(start..start.saturating_add(top_k))
            && slice.iter().any(|&v| v < num_experts_u32)
        {
            layer_pairs.push((LayerIdx::new(l), slice));
        }
    }
    let mut promoted = 0;
    if let Some(coord) = state.coordinator_mut() {
        promoted = coord
            .record_and_promote_soft_miss_token_routing(&layer_pairs)
            .map_err(|err| flm_common::Error::Compute(format!("SoftMiss promote failed: {err}")))?;
        if coord.io_pool().is_none() {
            let retired = coord.complete_all_soft_miss_repairs().map_err(|err| {
                flm_common::Error::Compute(format!("SoftMiss complete failed: {err}"))
            })?;
            tracing::trace!(retired, "Retired soft-miss repairs inline without IoPool");
        }
    }
    if let Some(residency) = state.residency() {
        gpu.sync_residency_lut(residency.device_lut())?;
    }
    Ok(promoted)
}

#[cfg(test)]
mod tests {
    use super::compact_and_renormalize_mapped_slots;

    #[test]
    fn test_compact_and_renormalize_mapped_slots_eliminates_overflow() {
        let overflow_slot = 1299u32;
        let fallback_slot = 72u32;
        let mut slots = [1299u32, 14, 1299, 25, 1299, 1299, 31, 1299];
        let mut weights = [0.20f32, 0.15, 0.15, 0.12, 0.10, 0.10, 0.10, 0.08];
        let orig_sum: f32 = weights.iter().copied().sum();

        compact_and_renormalize_mapped_slots(
            &mut slots,
            &mut weights,
            overflow_slot,
            fallback_slot,
        );

        assert_eq!(slots, [14, 25, 31, 14, 14, 14, 14, 14]);
        assert!(!slots.contains(&overflow_slot));
        let new_sum: f32 = weights.iter().copied().sum();
        assert!((new_sum - orig_sum).abs() < 1e-5);
        assert!(weights[3..].iter().all(|&w| w == 0.0));
    }

    #[test]
    fn test_compact_and_renormalize_mapped_slots_all_overflow_uses_fallback() {
        let overflow_slot = 1299u32;
        let fallback_slot = 72u32;
        let mut slots = [1299u32; 4];
        let mut weights = [0.25f32; 4];

        compact_and_renormalize_mapped_slots(
            &mut slots,
            &mut weights,
            overflow_slot,
            fallback_slot,
        );

        assert_eq!(slots, [72, 72, 72, 72]);
        assert!(weights.iter().all(|&w| w == 0.0));
    }
}
