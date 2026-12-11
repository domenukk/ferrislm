//! Multi-layer 3-window speculative `StreamMode::Verify` batching, activation-checkpoint
//! rollback (`h_a_checkpoint_buf`), and batched multi-layer expert repair (`L103.B.1`, `L180.D`).
//!
//! Eliminates the 23-per-layer `queue.submit` + `mapAsync` round-trips per token on browser
//! `wasm32` / `WebGPU` and Vulkan `Class S` pools by executing up to
//! [`BROWSER_CLASS_S_VERIFY_WINDOWS`](crate::stream_init::BROWSER_CLASS_S_VERIFY_WINDOWS) (`3`)
//! contiguous MoE layer windows per token, reading back a single compact window slice of
//! `token_routing_summary_buf` per window, and replaying from `h_a_checkpoint_buf` only when a
//! window incurs a cold miss (while batch-repairing all observed misses in that window together).

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, MlpKind};
use flm_stream::{COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K, PendingLayerRepair, StreamMode};
use gpu_compute::{BackendKind, Stage};

pub use super::verify_window_plan::{
    MAX_WINDOW_MOE_LAYERS, SUMMARY_WORDS_PER_MOE_LAYER, VerifyLayerWindow,
    is_replay_idempotent_attention, plan_verify_layer_windows,
};
use super::{
    copy_prev_token_topk_if_prerouter,
    verify_window_plan::{
        SUMMARY_HEADER_WORDS, apply_staged_timeline_lut_overrides,
        can_stage_speculative_suffix_layer, clear_speculative_misses_in_range, copy_hidden_buffer,
        unpin_staged_layer_ids,
    },
};
use crate::{
    decode::helpers::{
        begin_layer_residency_repairs, complete_layer_residency_repairs,
        complete_layer_residency_repairs_async, forward_params, map_compute_error,
        mark_cmd_stream_idle, poll_ticket_blocking,
    },
    state::{GpuDecodeState, SessionState},
    state_machine::{
        adapter::GpuCompletion, machine::DecodeStateMachine, step::DecodeStep,
        sync::decode_readback_u32_words,
    },
};

/// Bitmask mapping a layer index onto the 32-bit `DecodeStateMachine::layer_miss_mask` (`0..32`).
const LAYER_MISS_MASK_BIT_MODULO: usize = (u32::BITS as usize) - 1;

/// Maximum replay passes inside one window before falling back to per-layer verification for the
/// remaining unverified tail of that window (resuming 3-window batching on the next window).
const MAX_WINDOW_REPLAY_PASSES: u8 = 2;

/// Maximum word count of a single window's routing summary readback on stack (`32 * 9 = 288` words).
const MAX_STACK_WINDOW_SUMMARY_WORDS: usize = MAX_WINDOW_MOE_LAYERS * SUMMARY_WORDS_PER_MOE_LAYER;

/// Maximum prerouter head bitmask width (`64`).
const HEAD_BITMASK_BITS: usize = u64::BITS as usize;

/// Per-step multi-layer speculative `StreamMode::Verify` window execution state stored directly on
/// [`DecodeStateMachine`] (thread-migration-safe across `.await`, zero raw pointers, `L180.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ActiveWindowExec {
    window: VerifyLayerWindow,
    /// Verified replay floor layer: all routing summaries from `checkpoint_layer..=window.end_layer`
    /// are checked on completion before this floor ever advances.
    checkpoint_layer: usize,
    restore_at_checkpoint: bool,
    /// Candidate layer `L` (`checkpoint_layer <= L < window.end_layer`) after which the current
    /// replay pass snapshots `h_buf` into `h_a_checkpoint_buf`; promoted to `checkpoint_layer = L + 1`
    /// only after every MoE layer in `checkpoint_layer..=L` verifies clean (`miss_mask == 0`).
    pending_checkpoint_after: Option<usize>,
    replay_count: u8,
    fallback_through_layer: Option<usize>,
}

#[derive(Clone, Copy)]
struct DecodedWindowLayer {
    layer_idx: usize,
    miss_mask: u32,
    topk_ids: [u32; COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K],
}

impl DecodedWindowLayer {
    const EMPTY: Self = Self {
        layer_idx: 0,
        miss_mask: 0,
        topk_ids: [0; COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K],
    };
}

/// Staged repair work and pinned routed `top_k` IDs for one MoE layer in a failed verify window (`L180.D`).
struct StagedWindowRepair {
    layer: LayerIdx,
    topk_ids: [u32; COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K],
    pending: Option<PendingLayerRepair>,
}

struct PendingWindowReplay {
    exec: ActiveWindowExec,
    earliest_miss_layer: usize,
    top_k: usize,
    prefix_end_pos: usize,
    prefix_entries: Vec<DecodedWindowLayer>,
    staged: Vec<StagedWindowRepair>,
}

enum WindowReadbackDecision {
    VerifiedClean,
    NeedsRepair(PendingWindowReplay),
}

fn unpin_staged_repairs(state: &mut SessionState, staged: &[StagedWindowRepair], top_k: usize) {
    for item in staged {
        unpin_staged_layer_ids(state, item.layer, &item.topk_ids, top_k);
    }
}

fn prefix_all_resident_in_lut(
    state: &SessionState,
    prefix: &[DecodedWindowLayer],
    staged: &[StagedWindowRepair],
    top_k: usize,
) -> bool {
    let Some(residency) = state.residency() else {
        return false;
    };
    let lut = residency.device_lut();
    if lut.stride() == 0 {
        return false;
    }
    let overflow_slot = state
        .slot_pool()
        .map_or(usize::MAX, |p| p.overflow_slot().get());
    for entry in prefix {
        let Some(ids) = entry.topk_ids.get(..top_k) else {
            return false;
        };
        let layer = LayerIdx::new(entry.layer_idx);
        let staged_pending = staged
            .iter()
            .find(|s| s.layer == layer)
            .and_then(|s| s.pending.as_ref());
        for (pos, &exp_raw) in ids.iter().enumerate() {
            if lut
                .get_slot(layer, ExpertId::new(exp_raw as usize))
                .is_some()
            {
                continue;
            }
            let staged_valid = staged_pending
                .and_then(|p| p.resolved_slots.get(..p.slot_count))
                .and_then(|slots| slots.get(pos))
                .is_some_and(|slot| slot.get() < overflow_slot);
            if !staged_valid {
                return false;
            }
        }
    }
    true
}

fn maybe_record_window_prerouter_head(
    model: &flm_model::model::Model,
    cmd: &mut gpu_compute::CommandStream,
    gpu: &GpuDecodeState,
    prerouter_enabled: bool,
    (layer_idx, top_k_usize): (usize, usize),
) -> flm_common::Result<()> {
    if !prerouter_enabled {
        return Ok(());
    }
    let Some(prerouter) = gpu.prerouter.as_ref() else {
        return Ok(());
    };
    let Some(head_idx) = prerouter
        .owner_layers()
        .iter()
        .position(|&ol| ol == layer_idx)
    else {
        return Ok(());
    };
    prerouter.bind_live_topk_history(cmd, &gpu.moe_topk_idx, &gpu.prev_token_topk_idx)?;
    let m_in_buf = model.layer_m_in_buffer(&gpu.arena, Some(&gpu.scratch_regions))?;
    let pred_dst_off = u64::try_from(
        head_idx
            .saturating_mul(top_k_usize)
            .saturating_mul(size_of::<u32>()),
    )
    .map_err(|e| flm_common::Error::InvalidShape(format!("window pred dst offset: {e}")))?;
    prerouter.record_single_head(
        cmd,
        &gpu.kernels,
        layer_idx,
        &m_in_buf,
        &gpu.router.indices,
        (prerouter.predictions(), pred_dst_off),
    )
}

impl DecodeStateMachine<'_> {
    fn resolve_active_or_new_window(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
    ) -> Option<ActiveWindowExec> {
        let mode = self
            .state
            .coordinator()
            .map(flm_stream::PrefetchCoordinator::mode);
        if mode != Some(StreamMode::Verify) {
            return None;
        }
        let backend_kind = self.model.context.backend_kind();
        if !matches!(backend_kind, BackendKind::Wgpu | BackendKind::Vulkan) {
            return None;
        }
        let pool = self.state.slot_pool()?;
        let residency = self.state.residency()?;
        if residency.device_lut().stride() == 0 {
            return None;
        }
        if gpu.h_a_checkpoint_buf.len() < gpu.h_buf.len() {
            return None;
        }
        if let Some(existing) = self.active_verify_window {
            if let Some(fb_end) = existing.fallback_through_layer {
                if layer_idx.get() <= fb_end {
                    return None;
                }
                self.active_verify_window = None;
            } else if layer_idx.get() >= existing.checkpoint_layer
                && layer_idx.get() <= existing.window.end_layer
            {
                return Some(existing);
            } else {
                self.active_verify_window = None;
            }
        }

        let pool_slots = pool.num_slots();
        let total_routed = self.model.spec().total_routed_experts();
        // On native `wgpu` (without timeline-gated background uploads), avoid speculative
        // multi-layer window replay storms when less than 25% of routed experts fit in the pool;
        // Vulkan with `UploadTimelineGate` and `wasm32` coalesce across all `plan_verify_layer_windows`-eligible pools.
        let min_coverage_divisor = 4usize;
        if cfg!(not(target_arch = "wasm32")) && backend_kind == BackendKind::Wgpu {
            if self.model.has_prerouter() {
                return None;
            }
            if total_routed > 0
                && self
                    .state
                    .coordinator()
                    .is_some_and(|c| c.io_pool().is_some())
                && pool_slots.saturating_mul(min_coverage_divisor) < total_routed
            {
                return None;
            }
        }
        let top_k = self.model.config.num_experts_per_tok;
        let (windows, count) = plan_verify_layer_windows(&self.model.plans, pool_slots, top_k);
        let window = windows
            .get(..count)?
            .iter()
            .copied()
            .find(|w| w.start_layer == layer_idx.get())?;

        let end_summary_words = SUMMARY_HEADER_WORDS
            + (window.first_moe_ordinal + window.moe_count) * SUMMARY_WORDS_PER_MOE_LAYER;
        if gpu.token_routing_summary_buf.len() < end_summary_words {
            return None;
        }
        let mut any_needs_verify = false;
        for l in window.start_layer..=window.end_layer {
            if matches!(self.model.plans.get(l).map(|p| p.mlp), Some(MlpKind::Moe)) {
                let lid = LayerIdx::new(l);
                if !self.is_layer_window_bindable(lid) {
                    return None;
                }
                if !self.state.is_layer_hit_guaranteed(self.model, lid) {
                    any_needs_verify = true;
                }
            }
        }
        if !any_needs_verify {
            return None;
        }
        let created = ActiveWindowExec {
            window,
            checkpoint_layer: window.start_layer,
            restore_at_checkpoint: false,
            pending_checkpoint_after: None,
            replay_count: 0,
            fallback_through_layer: None,
        };
        self.active_verify_window = Some(created);
        Some(created)
    }

    fn sync_verify_window_entry(
        &mut self,
        gpu: &GpuDecodeState,
        start_layer: usize,
        end_layer: usize,
    ) -> flm_common::Result<()> {
        if self.has_upload_timeline_gate() {
            if let Some(coord) = self.state.coordinator_mut() {
                let settled = coord.try_complete_all_prefetches().map_err(|err| {
                    flm_common::Error::Compute(format!(
                        "Window timeline prefetch poll failed: {err}"
                    ))
                })?;
                tracing::trace!(settled, "Polled timeline prefetches at verify window entry");
            }
        } else if let Some(coord) = self.state.coordinator_mut() {
            for wl in start_layer..=end_layer {
                coord
                    .complete_layer_prefetches(LayerIdx::new(wl))
                    .map_err(|err| {
                        flm_common::Error::Compute(format!(
                            "Window layer prefetch completion failed: {err}"
                        ))
                    })?;
            }
        }
        if let Some(residency) = self.state.residency() {
            gpu.sync_residency_lut(residency.device_lut())?;
        }
        if self.has_upload_timeline_gate() {
            Self::with_staged_window_lut_entries(|overrides| {
                apply_staged_timeline_lut_overrides(self.model, self.state, gpu, overrides)
            })?;
        }
        Ok(())
    }

    /// Attempts to record `layer_idx` inside a multi-layer speculative `StreamMode::Verify` window
    /// (`L180.D`).
    ///
    /// Returns `Ok(true)` if handled by windowed execution, or `Ok(false)` to use the standard
    /// single-layer path.
    pub(super) fn try_record_windowed_verify_moe_layer(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<bool> {
        let Some(mut exec) = self.resolve_active_or_new_window(gpu, layer_idx) else {
            return Ok(false);
        };
        let l = layer_idx.get();
        let is_window_entry = l == exec.checkpoint_layer;
        let is_window_end = l == exec.window.end_layer;

        if is_window_entry {
            self.sync_verify_window_entry(gpu, l, exec.window.end_layer)?;
        }

        let top_k_usize = self.model.config.num_experts_per_tok;
        let top_k = u32::try_from(top_k_usize)
            .map_err(|e| flm_common::Error::Config(format!("num_experts_per_tok: {e}")))?;
        let lut_stride = match self
            .state
            .residency()
            .map(|r| u32::try_from(r.device_lut().stride()))
            .transpose()
            .map_err(|e| flm_common::Error::Config(format!("lut_stride: {e}")))?
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        let spc = match self
            .state
            .slot_pool()
            .map(|p| u32::try_from(p.slots_per_chunk()))
            .transpose()
            .map_err(|e| flm_common::Error::Config(format!("slots_per_chunk: {e}")))?
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        let layer_u32 =
            u32::try_from(l).map_err(|e| flm_common::Error::Config(format!("layer_idx: {e}")))?;
        let moe_idx = self
            .model
            .plans
            .iter()
            .take(l)
            .filter(|p| matches!(p.mlp, MlpKind::Moe))
            .count();

        {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in try_record_windowed_verify_moe_layer".into(),
                )
            })?;
            if is_window_entry {
                cmd.barrier(Stage::Host, Stage::Compute)
                    .map_err(|err| map_compute_error(self.model, &err))?;
                cmd.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|err| map_compute_error(self.model, &err))?;
                if exec.restore_at_checkpoint {
                    copy_hidden_buffer(self.model, cmd, &gpu.h_a_checkpoint_buf, &gpu.h_buf)?;
                    let pool = gpu.kda_window_snapshot_pool.lock().map_err(|err| {
                        flm_common::Error::Compute(format!(
                            "KDA window snapshot pool lock poisoned: {err}"
                        ))
                    })?;
                    pool.record_rollback(
                        self.model,
                        &self.state.model_state,
                        cmd,
                        exec.checkpoint_layer,
                    )?;
                    drop(pool);
                    exec.restore_at_checkpoint = false;
                    self.active_verify_window = Some(exec);
                } else {
                    copy_hidden_buffer(self.model, cmd, &gpu.h_buf, &gpu.h_a_checkpoint_buf)?;
                    let mut pool = gpu.kda_window_snapshot_pool.lock().map_err(|err| {
                        flm_common::Error::Compute(format!(
                            "KDA window snapshot pool lock poisoned: {err}"
                        ))
                    })?;
                    pool.record_snapshot(
                        self.model,
                        &self.state.model_state,
                        cmd,
                        l,
                        exec.window.end_layer,
                    )?;
                }
            }

            let params_router = forward_params(
                gpu,
                &self.state.model_state,
                self.model.hidden_clip,
                None,
                self.profiler.as_ref(),
            );
            self.model.record_layer_router(
                cmd,
                &params_router,
                layer_idx,
                &gpu.router.indices,
                &gpu.router.weights,
            )?;
            crate::state_machine::routing_history::record_routed_topk_history_copy(
                self.model, cmd, gpu, layer_idx,
            )?;
            let prerouter_enabled = self
                .state
                .coordinator()
                .is_none_or(|c| c.strategy() != flm_stream::MoePrefetchStrategy::Disabled);
            maybe_record_window_prerouter_head(
                self.model,
                cmd,
                gpu,
                prerouter_enabled,
                (l, top_k_usize),
            )?;

            cmd.barrier_compute()
                .map_err(|err| map_compute_error(self.model, &err))?;
            let resolve_params = flm_ops::kernels::sampling::RouterResolveParams {
                layer_idx: layer_u32,
                top_k,
                lut_stride,
                slots_per_chunk: spc,
            };
            let resolve_buffers: [&dyn gpu_compute::Binding; 5] = [
                &gpu.router.indices,
                &gpu.expert_to_slot_buf,
                &gpu.router_slots_buf,
                &gpu.router_masks_buf,
                &gpu.router.weights,
            ];
            cmd.dispatch_with(
                gpu.router_resolve_kernel.as_ref(),
                gpu_compute::Dispatch::linear(1),
                &resolve_buffers,
                bytemuck::bytes_of(&resolve_params),
            )
            .map_err(|err| map_compute_error(self.model, &err))?;
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|err| map_compute_error(self.model, &err))?;

            let summary_off = ((SUMMARY_HEADER_WORDS + moe_idx * SUMMARY_WORDS_PER_MOE_LAYER)
                * size_of::<u32>()) as u64;
            let mask_bytes = size_of::<u32>() as u64;
            let ids_bytes =
                (top_k_usize.min(COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K) * size_of::<u32>()) as u64;
            cmd.copy_buffer_offsets(
                &gpu.router_masks_buf,
                0,
                &gpu.token_routing_summary_buf,
                summary_off,
                mask_bytes,
            )
            .map_err(|err| map_compute_error(self.model, &err))?;
            cmd.copy_buffer_offsets(
                &gpu.router.indices,
                0,
                &gpu.token_routing_summary_buf,
                summary_off + mask_bytes,
                ids_bytes,
            )
            .map_err(|err| map_compute_error(self.model, &err))?;
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|err| map_compute_error(self.model, &err))?;
        }

        // Never attach LM head inside the unverified window submit; `finish_verified_window` emits
        // LM head + inline sampling once the final window is verified clean.
        self.record_moe_finish_inline(gpu, layer_idx, false)?;

        // Snapshot candidate activation checkpoint after `l`, keeping `exec.checkpoint_layer` at
        // the prior floor until `evaluate_verify_window_readback` confirms `checkpoint_layer..=l`
        // executed with zero misses (`miss_mask == 0`).
        if exec.pending_checkpoint_after == Some(l)
            && let Some(cmd) = self.cmd_stream.as_mut()
        {
            copy_hidden_buffer(self.model, cmd, &gpu.h_buf, &gpu.h_a_checkpoint_buf)?;
        }

        if is_window_end {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute("Missing CommandStream at verify window boundary".into())
            })?;
            cmd.barrier(Stage::Compute, Stage::Host)
                .map_err(|err| map_compute_error(self.model, &err))?;
            cmd.barrier(Stage::Transfer, Stage::Host)
                .map_err(|err| map_compute_error(self.model, &err))?;
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
            self.step = DecodeStep::AwaitRouting(layer_idx);
        } else {
            self.current_layer = l + 1;
            self.step = DecodeStep::Record(LayerIdx::new(self.current_layer));
        }
        Ok(true)
    }

    /// Restores `h_a_checkpoint_buf` before an interleaved dense layer when scheduled (`L180.D`).
    pub(super) fn maybe_restore_verify_window_checkpoint_at(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<()> {
        let Some(mut exec) = self.active_verify_window else {
            return Ok(());
        };
        if exec.restore_at_checkpoint
            && exec.fallback_through_layer.is_none()
            && exec.checkpoint_layer == layer_idx.get()
        {
            if let Some(cmd) = self.cmd_stream.as_mut() {
                copy_hidden_buffer(self.model, cmd, &gpu.h_a_checkpoint_buf, &gpu.h_buf)?;
            }
            exec.restore_at_checkpoint = false;
            self.active_verify_window = Some(exec);
        }
        Ok(())
    }

    #[must_use]
    pub(crate) fn has_pending_verify_window_at(&self, layer: LayerIdx) -> bool {
        self.active_verify_window.is_some_and(|exec| {
            exec.fallback_through_layer.is_none() && exec.window.end_layer == layer.get()
        })
    }

    fn decode_window_entries(
        &self,
        window: VerifyLayerWindow,
        min_layer: usize,
        words: &[u32],
        out: &mut [DecodedWindowLayer; MAX_WINDOW_MOE_LAYERS],
    ) -> flm_common::Result<usize> {
        let top_k = self
            .model
            .config
            .num_experts_per_tok
            .min(COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K);
        let mut rel_ord = 0usize;
        let mut count = 0usize;
        for l in window.start_layer..=window.end_layer {
            if !matches!(self.model.plans.get(l).map(|p| p.mlp), Some(MlpKind::Moe)) {
                continue;
            }
            let base = rel_ord * SUMMARY_WORDS_PER_MOE_LAYER;
            rel_ord += 1;
            if l < min_layer {
                continue;
            }
            let entry_words = words.get(base..base + 1 + top_k).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "Window routing summary truncated at layer {l} (got {} words)",
                    words.len()
                ))
            })?;
            let miss_mask = entry_words.first().copied().ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "Window routing summary missing miss_mask word at layer {l}"
                ))
            })?;
            let mut ids = [0u32; COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K];
            if let (Some(dst), Some(src)) = (ids.get_mut(..top_k), entry_words.get(1..1 + top_k)) {
                dst.copy_from_slice(src);
            }
            if let Some(slot) = out.get_mut(count) {
                *slot = DecodedWindowLayer {
                    layer_idx: l,
                    miss_mask,
                    topk_ids: ids,
                };
                count += 1;
            }
        }
        Ok(count)
    }

    fn record_verified_hit_layer(
        &mut self,
        gpu: &GpuDecodeState,
        layer: LayerIdx,
        topk_ids: &[u32],
    ) -> flm_common::Result<()> {
        let prerouter_enabled = self
            .state
            .coordinator()
            .is_none_or(|c| c.strategy() != flm_stream::MoePrefetchStrategy::Disabled);
        if prerouter_enabled
            && let Some(prerouter) = gpu.prerouter.as_ref()
            && let Some(head_idx) = prerouter
                .owner_layers()
                .iter()
                .position(|&ol| ol == layer.get())
            && head_idx < HEAD_BITMASK_BITS
        {
            self.replace_head_predictions_mask |= 1u64 << head_idx;
        }
        let already_recorded = self.routed_layers.contains(layer.get())?;
        super::routing::record_prerouter_layer_overlap(self.model, self.state, layer, topk_ids);
        self.state
            .model_state
            .record_layer_topk(layer.get(), topk_ids);
        self.routed_layers.insert(layer.get())?;
        if already_recorded {
            return Ok(());
        }
        let spec_misses = usize::from(
            self.window_speculative_misses
                .get_mut(layer.get())
                .map_or(0u8, |slot| core::mem::replace(slot, 0)),
        );
        if let Some(coord) = self.state.coordinator_mut() {
            coord.record_device_lut_hits(layer, topk_ids);
            if spec_misses > 0 {
                let m = coord.residency_mut().metrics_mut();
                m.cache_hits = m.cache_hits.saturating_sub(spec_misses as u64);
            }
        } else if let Some(residency) = self.state.residency_mut() {
            for &exp_id in topk_ids {
                let res_state = residency.lookup(layer, ExpertId::new(exp_id as usize));
                tracing::trace!(layer = layer.get(), exp_id, ?res_state, "window hit lookup");
            }
            if spec_misses > 0 {
                let m = residency.metrics_mut();
                m.cache_hits = m.cache_hits.saturating_sub(spec_misses as u64);
            }
        }
        Ok(())
    }

    fn finish_verified_window(
        &mut self,
        gpu: &Arc<GpuDecodeState>,
        window: VerifyLayerWindow,
    ) -> flm_common::Result<()> {
        self.active_verify_window = None;
        match gpu.kda_window_snapshot_pool.lock() {
            Ok(mut pool) => pool.disarm(),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "KDA window snapshot pool poisoned on finish");
                poisoned.into_inner().disarm();
            }
        }
        {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute("Missing CommandStream in finish_verified_window".into())
            })?;
            cmd.reset()
                .map_err(|err| map_compute_error(self.model, &err))?;
        }
        self.current_layer = window.end_layer + 1;
        if self.current_layer < self.model.layers.len() {
            self.step = DecodeStep::Record(LayerIdx::new(self.current_layer));
            return Ok(());
        }

        if !self.output.is_prefill_intermediate() {
            {
                let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                    flm_common::Error::Compute("Missing CommandStream for windowed head".into())
                })?;
                Self::record_head_for_inline_sampling(
                    self.model,
                    &self.state.model_state,
                    self.profiler.as_ref(),
                    cmd,
                    gpu,
                )?;
            }
            self.record_inline_gpu_sampling(gpu)?;
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute("Missing CommandStream for windowed token submit".into())
            })?;
            copy_prev_token_topk_if_prerouter(self.model, cmd, gpu)?;
            if self.replace_head_predictions_mask != 0 {
                cmd.barrier(Stage::Transfer, Stage::Host)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
        } else if gpu.prerouter.is_some() {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing CommandStream for prefill prerouter copy".into(),
                )
            })?;
            copy_prev_token_topk_if_prerouter(self.model, cmd, gpu)?;
            if self.replace_head_predictions_mask != 0 {
                cmd.barrier(Stage::Transfer, Stage::Host)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
        }
        self.step = DecodeStep::AwaitToken;
        Ok(())
    }

    fn stage_window_repair_batch(
        &mut self,
        entries: &[DecodedWindowLayer],
        first_miss_pos: usize,
        top_k: usize,
    ) -> flm_common::Result<Vec<StagedWindowRepair>> {
        let pool_slots = self.state.slot_pool().map_or(0, |p| p.num_slots());
        let overflow_slot = self
            .state
            .slot_pool()
            .map_or(usize::MAX, |p| p.overflow_slot().get());
        let has_timeline = self.has_upload_timeline_gate();
        let mut staged = Vec::with_capacity(entries.len());
        let mut pinned_global = 0usize;

        for (pos, entry) in entries.iter().enumerate() {
            let layer = LayerIdx::new(entry.layer_idx);
            let Some(topk_slice) = entry.topk_ids.get(..top_k) else {
                continue;
            };
            if pos > first_miss_pos
                && (entry.miss_mask == 0
                    || !can_stage_speculative_suffix_layer(
                        self.state,
                        layer,
                        top_k,
                        pinned_global,
                        pool_slots,
                    ))
            {
                continue;
            }
            if pos >= first_miss_pos
                && let Some(slot) = self.window_speculative_misses.get_mut(layer.get())
            {
                let prev_spec = core::mem::replace(slot, 0);
                if prev_spec > 0
                    && let Some(res) = self.state.residency_mut()
                {
                    let m = res.metrics_mut();
                    m.cache_misses = m.cache_misses.saturating_sub(u64::from(prev_spec));
                }
            }
            let saved_hits_misses = self
                .state
                .residency()
                .map(|r| (r.metrics().cache_hits, r.metrics().cache_misses));
            let pending = begin_layer_residency_repairs(self.state, layer, topk_slice)?;
            if pos < first_miss_pos {
                // Already recorded once via `record_verified_hit_layer`; only hold the slot pins.
                if let (Some((h0, m0)), Some(res)) = (saved_hits_misses, self.state.residency_mut())
                {
                    let m = res.metrics_mut();
                    m.cache_hits = h0;
                    m.cache_misses = m0;
                }
            } else if pos > first_miss_pos {
                // Speculative suffix repair: retain real cold-miss count, defer hit accounting to
                // the verified replay pass so `hits + misses == top_k` exactly per layer.
                if let (Some((h0, m0)), Some(res)) = (saved_hits_misses, self.state.residency_mut())
                {
                    let m = res.metrics_mut();
                    let delta_miss = m.cache_misses.saturating_sub(m0);
                    m.cache_hits = h0;
                    if let Some(slot) = self.window_speculative_misses.get_mut(layer.get()) {
                        let clamped = delta_miss.min(u64::from(u8::MAX));
                        match u8::try_from(clamped) {
                            Ok(add) => *slot = slot.saturating_add(add),
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    clamped,
                                    "speculative miss count exceeded u8::MAX"
                                );
                                *slot = u8::MAX;
                            }
                        }
                    }
                }
            }
            if has_timeline && let Some(ref pend) = pending {
                if pend.repair_count > 0 || pend.deferred_hit_count > 0 {
                    self.stage_timeline_repair(layer, topk_slice, pend)?;
                }
                if let Some(slots) = pend.resolved_slots.get(..pend.slot_count) {
                    for (&exp_id, &slot_id) in topk_slice.iter().zip(slots.iter()) {
                        if slot_id.get() < overflow_slot {
                            Self::push_staged_window_lut_entry(layer, exp_id, slot_id);
                        }
                    }
                }
            }
            pinned_global = pinned_global.saturating_add(top_k);
            staged.push(StagedWindowRepair {
                layer,
                topk_ids: entry.topk_ids,
                pending,
            });
        }
        Ok(staged)
    }

    fn begin_verify_window_readback(
        &self,
    ) -> flm_common::Result<
        Option<(
            ActiveWindowExec,
            Arc<GpuDecodeState>,
            gpu_compute::ReadbackTicket,
        )>,
    > {
        let Some(exec) = self.active_verify_window else {
            return Ok(None);
        };
        let gpu = self.gpu.as_ref().map(Arc::clone).ok_or_else(|| {
            flm_common::Error::Compute("Missing GPU state in verify window readback".into())
        })?;
        let ticket = self
            .model
            .context
            .enqueue_read(
                gpu.token_routing_summary_buf.device_buffer().as_ref(),
                exec.window.summary_offset_bytes(),
                exec.window.summary_byte_len(),
            )
            .map_err(|err| map_compute_error(self.model, &err))?;
        Ok(Some((exec, gpu, ticket)))
    }

    fn evaluate_verify_window_readback(
        &mut self,
        mut exec: ActiveWindowExec,
        gpu: &Arc<GpuDecodeState>,
        bytes: &[u8],
        collect_timestamps: bool,
    ) -> flm_common::Result<WindowReadbackDecision> {
        if let Some(cmd) = self.cmd_stream.as_mut() {
            if collect_timestamps && let Some(profiler) = &self.profiler {
                match cmd.timestamp_results_ms() {
                    Ok(results) => profiler.accumulate_command_results(&results),
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed to query window GPU timestamps");
                    }
                }
            }
            mark_cmd_stream_idle(cmd);
        }
        Self::clear_unretired_timeline_wait();
        self.retire_in_flight_streams_into_pool()?;
        if self.has_upload_timeline_gate()
            && let Some(coord) = self.state.coordinator_mut()
        {
            let settled = coord.poll_timeline_repairs().map_err(|err| {
                flm_common::Error::Compute(format!("Window timeline repair poll failed: {err}"))
            })?;
            tracing::trace!(
                settled,
                "Retired completed timeline repairs after window fence"
            );
        }
        self.fences = self.fences.saturating_add(1);
        self.readbacks = self.readbacks.saturating_add(1);
        self.flush_pending_unpin();

        let word_count = exec.window.summary_word_count();
        let mut word_scratch = [0u32; MAX_STACK_WINDOW_SUMMARY_WORDS];
        let words = decode_readback_u32_words(bytes, &mut word_scratch, word_count);
        let mut decoded = [DecodedWindowLayer::EMPTY; MAX_WINDOW_MOE_LAYERS];
        let entry_count =
            self.decode_window_entries(exec.window, exec.checkpoint_layer, words, &mut decoded)?;
        let entries = decoded.get(..entry_count).map_or(&[][..], |s| s);
        let top_k = self
            .model
            .config
            .num_experts_per_tok
            .min(COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K);

        let Some(miss_pos) = entries.iter().position(|e| e.miss_mask != 0) else {
            for e in entries {
                if let Some(ids) = e.topk_ids.get(..top_k) {
                    self.record_verified_hit_layer(gpu, LayerIdx::new(e.layer_idx), ids)?;
                }
            }
            self.finish_verified_window(gpu, exec.window)?;
            return Ok(WindowReadbackDecision::VerifiedClean);
        };

        let earliest_entry = entries.get(miss_pos).copied().ok_or_else(|| {
            flm_common::Error::InvalidShape(format!(
                "Window miss index {miss_pos} out of bounds for {entry_count} entries"
            ))
        })?;
        let earliest_miss_layer = earliest_entry.layer_idx;

        // Verify replayed prefix `old_checkpoint..=pending_layer` BEFORE advancing `checkpoint_layer`.
        let mut active_start_pos = 0usize;
        if let Some(pending_layer) = exec.pending_checkpoint_after.take() {
            if earliest_miss_layer <= pending_layer {
                return Err(flm_common::Error::Compute(format!(
                    "Window replay missed at layer {earliest_miss_layer} at or before staged checkpoint layer {pending_layer}"
                )));
            }
            for (pos, e) in entries.iter().enumerate() {
                if e.layer_idx <= pending_layer {
                    if let Some(ids) = e.topk_ids.get(..top_k) {
                        self.record_verified_hit_layer(gpu, LayerIdx::new(e.layer_idx), ids)?;
                    }
                    active_start_pos = pos + 1;
                }
            }
            exec.checkpoint_layer = pending_layer + 1;
            self.active_verify_window = Some(exec);
        }

        let active_entries = entries.get(active_start_pos..).map_or(&[][..], |s| s);
        let rel_miss_pos = miss_pos.saturating_sub(active_start_pos);

        for e in active_entries.iter().take(rel_miss_pos) {
            if let Some(ids) = e.topk_ids.get(..top_k) {
                self.record_verified_hit_layer(gpu, LayerIdx::new(e.layer_idx), ids)?;
            }
        }
        if let Some(ids) = earliest_entry.topk_ids.get(..top_k) {
            super::routing::record_prerouter_layer_overlap(
                self.model,
                self.state,
                LayerIdx::new(earliest_miss_layer),
                ids,
            );
            self.state
                .model_state
                .record_layer_topk(earliest_miss_layer, ids);
            self.routed_layers.insert(earliest_miss_layer)?;
        }

        self.per_layer_waits = self.per_layer_waits.saturating_add(1);
        for e in active_entries {
            if e.miss_mask != 0 {
                self.layer_miss_mask |= 1u32 << (e.layer_idx & LAYER_MISS_MASK_BIT_MODULO);
            }
        }

        let prefix_entries = active_entries
            .get(..=rel_miss_pos)
            .map_or_else(Vec::new, <[DecodedWindowLayer]>::to_vec);
        let staged = self.stage_window_repair_batch(active_entries, rel_miss_pos, top_k)?;
        Ok(WindowReadbackDecision::NeedsRepair(PendingWindowReplay {
            exec,
            earliest_miss_layer,
            top_k,
            prefix_end_pos: rel_miss_pos,
            prefix_entries,
            staged,
        }))
    }

    fn finalize_verify_window_replay(
        &mut self,
        gpu: &GpuDecodeState,
        replay: &PendingWindowReplay,
    ) -> flm_common::Result<()> {
        unpin_staged_repairs(self.state, &replay.staged, replay.top_k);
        if let Some(residency) = self.state.residency() {
            gpu.sync_residency_lut(residency.device_lut())?;
        }
        if self.has_upload_timeline_gate() {
            Self::with_staged_window_lut_entries(|overrides| {
                apply_staged_timeline_lut_overrides(self.model, self.state, gpu, overrides)
            })?;
        }
        let can_advance_checkpoint = replay.earliest_miss_layer < replay.exec.window.end_layer
            && replay.prefix_entries.len() == replay.prefix_end_pos + 1
            && prefix_all_resident_in_lut(
                self.state,
                &replay.prefix_entries,
                &replay.staged,
                replay.top_k,
            );

        let mut exec = replay.exec;
        let restart = exec.checkpoint_layer;
        let next_replay = exec.replay_count.saturating_add(1);
        if next_replay > MAX_WINDOW_REPLAY_PASSES {
            clear_speculative_misses_in_range(
                self.state,
                &mut self.window_speculative_misses,
                restart,
                exec.window.end_layer,
            );
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing CommandStream in finalize_verify_window_replay".into(),
                )
            })?;
            cmd.reset()
                .map_err(|err| map_compute_error(self.model, &err))?;
            copy_hidden_buffer(self.model, cmd, &gpu.h_a_checkpoint_buf, &gpu.h_buf)?;
            let pool = gpu.kda_window_snapshot_pool.lock().map_err(|err| {
                flm_common::Error::Compute(format!("KDA window snapshot pool lock poisoned: {err}"))
            })?;
            pool.record_rollback(self.model, &self.state.model_state, cmd, restart)?;
            drop(pool);
            exec.restore_at_checkpoint = false;
            exec.pending_checkpoint_after = None;
            exec.replay_count = next_replay;
            exec.fallback_through_layer = Some(exec.window.end_layer);
            self.active_verify_window = Some(exec);
            self.current_layer = restart;
            self.step = DecodeStep::Record(LayerIdx::new(restart));
            return Ok(());
        }

        let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
            flm_common::Error::Compute(
                "Missing CommandStream in finalize_verify_window_replay".into(),
            )
        })?;
        cmd.reset()
            .map_err(|err| map_compute_error(self.model, &err))?;
        exec.restore_at_checkpoint = true;
        exec.pending_checkpoint_after =
            can_advance_checkpoint.then_some(replay.earliest_miss_layer);
        exec.replay_count = next_replay;
        self.active_verify_window = Some(exec);
        self.current_layer = restart;
        self.step = DecodeStep::Record(LayerIdx::new(restart));
        Ok(())
    }

    /// Synchronous completion handler for a multi-layer `StreamMode::Verify` window (`L180.D`).
    pub(crate) fn wait_verify_window_sync(&mut self) -> flm_common::Result<()> {
        let Some((exec, gpu, ticket)) = self.begin_verify_window_readback()? else {
            return Ok(());
        };
        let bytes = poll_ticket_blocking(self.model.context.as_ref(), ticket)?;
        let replay = match self.evaluate_verify_window_readback(exec, &gpu, &bytes, false)? {
            WindowReadbackDecision::VerifiedClean => return Ok(()),
            WindowReadbackDecision::NeedsRepair(replay) => replay,
        };
        if !self.has_upload_timeline_gate() {
            for item in &replay.staged {
                if let Some(slice) = item.topk_ids.get(..replay.top_k) {
                    complete_layer_residency_repairs(
                        self.model,
                        self.state,
                        item.layer,
                        slice,
                        item.pending.as_ref(),
                    )?;
                }
            }
        }
        self.finalize_verify_window_replay(&gpu, &replay)
    }

    /// Asynchronous (`mapAsync`) completion handler for a multi-layer `StreamMode::Verify` window (`L180.D`).
    pub(crate) async fn wait_verify_window_async<W: GpuCompletion>(
        &mut self,
        waiter: &W,
    ) -> flm_common::Result<()> {
        let Some((exec, gpu, ticket)) = self.begin_verify_window_readback()? else {
            return Ok(());
        };
        let bytes = waiter
            .await_readback(self.model.context.as_ref(), ticket)
            .await?;
        let replay = match self.evaluate_verify_window_readback(exec, &gpu, &bytes, true)? {
            WindowReadbackDecision::VerifiedClean => return Ok(()),
            WindowReadbackDecision::NeedsRepair(replay) => replay,
        };
        if !self.has_upload_timeline_gate() {
            for item in &replay.staged {
                if let Some(slice) = item.topk_ids.get(..replay.top_k) {
                    complete_layer_residency_repairs_async(
                        self.model,
                        self.state,
                        item.layer,
                        slice,
                        item.pending.as_ref(),
                    )
                    .await?;
                }
            }
        }
        self.finalize_verify_window_replay(&gpu, &replay)
    }
}
