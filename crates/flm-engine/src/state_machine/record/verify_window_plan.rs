//! Window partitioning and stateless helpers for 3-window `StreamMode::Verify` (`L180.D`, `L195.B`).

use flm_common::{AttentionKind, ExpertId, LayerIdx, LayerPlan, MlpKind};
use flm_stream::COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K;
use gpu_compute::Stage;

use crate::{
    decode::helpers::{MAX_STACK_ROUTER_READBACK, map_compute_error},
    state::SessionState,
    stream_init::{BROWSER_CLASS_S_VERIFY_WINDOWS, MIN_LAYERS_PER_VERIFY_WINDOW},
};

/// Number of `u32` words per MoE layer entry inside `token_routing_summary_buf`
/// (`1` `miss_mask` word + `8` routed `top_k` expert ID words = `36 B`).
pub const SUMMARY_WORDS_PER_MOE_LAYER: usize = 1 + COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K;

/// Maximum number of active MoE layers decoded inline on stack for a single verify window (`L180.D`).
pub const MAX_WINDOW_MOE_LAYERS: usize = 32;

/// Leading header word count in `token_routing_summary_buf` (`sampled_token_id`).
pub(super) const SUMMARY_HEADER_WORDS: usize = 1;

/// Inclusive multi-layer verification window within a token's forward pass (`L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyLayerWindow {
    /// Zero-based window index (`0..BROWSER_CLASS_S_VERIFY_WINDOWS`).
    pub window_idx: usize,
    /// Inclusive first model layer index in this window (always an active MoE layer).
    pub start_layer: usize,
    /// Inclusive last model layer index in this window (always an active MoE layer).
    pub end_layer: usize,
    /// Zero-based ordinal of `start_layer` inside `token_routing_summary_buf`.
    pub first_moe_ordinal: usize,
    /// Number of active MoE layers inside `start_layer..=end_layer` (`>= 2`).
    pub moe_count: usize,
}

impl VerifyLayerWindow {
    pub(super) const EMPTY: Self = Self {
        window_idx: 0,
        start_layer: 0,
        end_layer: 0,
        first_moe_ordinal: 0,
        moe_count: 0,
    };

    /// Byte offset in `token_routing_summary_buf` for `self.first_moe_ordinal`.
    #[must_use]
    pub const fn summary_offset_bytes(self) -> usize {
        (SUMMARY_HEADER_WORDS + self.first_moe_ordinal * SUMMARY_WORDS_PER_MOE_LAYER)
            * size_of::<u32>()
    }

    /// Total `u32` words covering all `self.moe_count` MoE entries of this window.
    #[must_use]
    pub const fn summary_word_count(self) -> usize {
        self.moe_count * SUMMARY_WORDS_PER_MOE_LAYER
    }

    /// Total byte length covering all `self.moe_count` MoE entries of this window.
    #[must_use]
    pub const fn summary_byte_len(self) -> usize {
        self.summary_word_count() * size_of::<u32>()
    }
}

/// Returns `true` when `kind` is state-idempotent on single-token replay at a fixed `state.step` (`L180.D`).
///
/// Standard `Gqa` and `Mla` attention overwrite the token's single KV slot at `state.step`, whereas
/// recurrent attention (`Kda` / linear state) mutates in-place recurrent state and must not replay
/// without explicit snapshot rollback.
#[must_use]
pub const fn is_replay_idempotent_attention(kind: AttentionKind) -> bool {
    matches!(kind, AttentionKind::Gqa | AttentionKind::Mla)
}

/// Partition `plans`'s MoE layers into up to [`BROWSER_CLASS_S_VERIFY_WINDOWS`] replay-safe windows (`L180.D`).
///
/// Requires `max_window_moe <= MAX_WINDOW_MOE_LAYERS`, `max_window_moe * top_k <= pool_slots`, and
/// supported window attention on every layer within each emitted window. On a 24-layer GQA or MLA
/// MoE with dense layer `0` and MoE layers `1..=23`, emits `[(1, 7), (8, 15), (16, 23)]`.
#[must_use]
pub fn plan_verify_layer_windows(
    plans: &[LayerPlan],
    pool_slots: usize,
    top_k: usize,
) -> ([VerifyLayerWindow; BROWSER_CLASS_S_VERIFY_WINDOWS], usize) {
    let mut out = [VerifyLayerWindow::EMPTY; BROWSER_CLASS_S_VERIFY_WINDOWS];
    if top_k == 0 || top_k > COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K {
        return (out, 0);
    }
    let total_moe = plans
        .iter()
        .filter(|p| matches!(p.mlp, MlpKind::Moe))
        .count();
    if total_moe < MIN_LAYERS_PER_VERIFY_WINDOW {
        return (out, 0);
    }
    let window_count =
        BROWSER_CLASS_S_VERIFY_WINDOWS.min(total_moe.div_euclid(MIN_LAYERS_PER_VERIFY_WINDOW));
    if window_count == 0 {
        return (out, 0);
    }
    let max_window_moe = total_moe.div_ceil(window_count);
    if max_window_moe > MAX_WINDOW_MOE_LAYERS {
        return (out, 0);
    }
    if pool_slots < max_window_moe.saturating_mul(top_k) {
        return (out, 0);
    }

    let base_moe = total_moe.div_euclid(window_count);
    let rem_moe = total_moe % window_count;
    let mut written = 0usize;
    let mut target_start_ord = 0usize;

    for w_idx in 0..window_count {
        let extra = usize::from(w_idx >= window_count.saturating_sub(rem_moe));
        let w_moe = base_moe + extra;
        let target_end_ord = target_start_ord + w_moe - 1;

        let mut start_layer: Option<usize> = None;
        let mut end_layer: Option<usize> = None;
        let mut ord = 0usize;
        for (layer_i, plan) in plans.iter().enumerate() {
            if matches!(plan.mlp, MlpKind::Moe) {
                if ord == target_start_ord {
                    start_layer = Some(layer_i);
                }
                if ord == target_end_ord {
                    end_layer = Some(layer_i);
                    break;
                }
                ord += 1;
            }
        }

        if let (Some(s_layer), Some(e_layer)) = (start_layer, end_layer) {
            let window_supported = plans.get(s_layer..=e_layer).is_some_and(|slice| {
                slice
                    .iter()
                    .all(|p| super::kda_snapshot::is_verify_window_supported_attention(p.attention))
            });
            if window_supported && let Some(dst) = out.get_mut(written) {
                *dst = VerifyLayerWindow {
                    window_idx: written,
                    start_layer: s_layer,
                    end_layer: e_layer,
                    first_moe_ordinal: target_start_ord,
                    moe_count: w_moe,
                };
                written += 1;
            }
        }
        target_start_ord += w_moe;
    }

    (out, written)
}

pub(super) fn copy_hidden_buffer(
    model: &flm_model::model::Model,
    cmd: &mut gpu_compute::CommandStream,
    src: &gpu_compute::TypedBuffer<f32>,
    dst: &gpu_compute::TypedBuffer<f32>,
) -> flm_common::Result<()> {
    let h_bytes = u64::try_from(src.len().saturating_mul(size_of::<f32>()))
        .map_err(|e| flm_common::Error::InvalidShape(format!("h_buf byte length overflow: {e}")))?;
    if h_bytes == 0 {
        return Ok(());
    }
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|err| map_compute_error(model, &err))?;
    cmd.copy_buffer_offsets(src, 0, dst, 0, h_bytes)
        .map_err(|err| map_compute_error(model, &err))?;
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .map_err(|err| map_compute_error(model, &err))
}

pub(super) fn can_stage_speculative_suffix_layer(
    state: &SessionState,
    layer: LayerIdx,
    top_k: usize,
    pinned_global_slots: usize,
    pool_slots: usize,
) -> bool {
    if let Some(partition) = state.residency().and_then(|r| r.layer_partition(layer)) {
        return partition.len() >= top_k;
    }
    pinned_global_slots.saturating_add(top_k) <= pool_slots
}

pub(super) fn unpin_staged_layer_ids(
    state: &mut SessionState,
    layer: LayerIdx,
    topk_ids: &[u32; COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K],
    top_k: usize,
) {
    let Some(coord) = state.coordinator_mut() else {
        return;
    };
    let mut exp_buf = [ExpertId::new(0); MAX_STACK_ROUTER_READBACK];
    let count = top_k
        .min(COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K)
        .min(MAX_STACK_ROUTER_READBACK);
    if let (Some(src), Some(dst)) = (topk_ids.get(..count), exp_buf.get_mut(..count)) {
        for (d, &raw) in dst.iter_mut().zip(src.iter()) {
            *d = ExpertId::new(raw as usize);
        }
        coord.unpin_layer(layer, dst);
    }
}

pub(super) fn apply_staged_timeline_lut_overrides(
    model: &flm_model::model::Model,
    state: &SessionState,
    gpu: &crate::state::GpuDecodeState,
    overrides: &[(LayerIdx, u32, flm_common::SlotId)],
) -> flm_common::Result<()> {
    if overrides.is_empty() {
        return Ok(());
    }
    let Some(residency) = state.residency() else {
        return Ok(());
    };
    let lut = residency.device_lut();
    let stride = lut.stride();
    if stride == 0 {
        return Ok(());
    }
    let cap = gpu.expert_to_slot_buf.len();
    for &(layer, exp_raw, slot_id) in overrides {
        let exp = ExpertId::new(exp_raw as usize);
        if lut.get_slot(layer, exp) == Some(slot_id) {
            continue;
        }
        let idx = layer
            .get()
            .saturating_mul(stride)
            .saturating_add(exp_raw as usize);
        if idx >= cap {
            continue;
        }
        let slot_u32 = u32::try_from(slot_id.get())
            .map_err(|e| flm_common::Error::InvalidShape(format!("slot id overflow: {e}")))?;
        gpu.expert_to_slot_buf
            .write_at(idx, &[slot_u32])
            .map_err(|err| map_compute_error(model, &err))?;
    }
    Ok(())
}

pub(super) fn clear_speculative_misses_in_range(
    state: &mut SessionState,
    speculative_misses: &mut [u8],
    start_layer: usize,
    end_layer: usize,
) {
    let mut refund = 0u64;
    if let Some(slice) = speculative_misses.get_mut(start_layer..=end_layer) {
        for slot in slice {
            refund = refund.saturating_add(u64::from(core::mem::replace(slot, 0)));
        }
    }
    if refund > 0
        && let Some(residency) = state.residency_mut()
    {
        let m = residency.metrics_mut();
        m.cache_misses = m.cache_misses.saturating_sub(refund);
    }
}
