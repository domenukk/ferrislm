//! On-device KV capacity growth, zero-copy `GraphWeights` `LoRA` rebinding, and device state
//! detachment for [`super::SessionState`] (`L179.A`).

use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use flm_common::memory_budget::DEFAULT_ANCHOR_RING_CAPACITY;
use flm_model::model::{
    AttentionModule, GraphWeights, LayerState, Model, ScratchRegionPool,
    graph_weights::ExpertResidency,
};
use gpu_compute::CommandStream;

use super::{
    CommandStreamSlot, DeviceSyncState, ERR_CPU_MODE_FORCED, GpuDecodeState, RouterReadbackState,
    SessionState, validate_full_vocab_out_logits_buf,
};
use crate::device_anchor_ring::DeviceAnchorRing;

mod gtt_slicing;
mod runtime_cache;

pub use gtt_slicing::{
    MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES,
    compute_discrete_gtt_max_layer_steps_for_sequential_stream,
    compute_discrete_gtt_max_layers_per_submit, compute_discrete_gtt_max_prefill_chunk_tokens,
    is_discrete_non_unified_gpu, prefill_weight_passes_for_chunk,
    resolve_discrete_gtt_max_layer_steps_for_range, resolve_discrete_gtt_max_layers_per_submit,
    resolve_discrete_gtt_max_prefill_chunk_tokens,
};
pub(crate) use runtime_cache::{
    CachedModelStreamingResources, lookup_cached_model_streaming_resources,
    restore_shared_or_session_prefill_scratch, seed_cached_model_streaming_resources,
    take_shared_or_session_prefill_scratch,
};
pub use runtime_cache::{
    ModelGpuCacheStats, is_device_vram_oversubscribed, is_vram_oversubscribed_for_budget,
    model_gpu_cache_stats, probe_device_vram_bytes, reclaim_idle_prefill_vram_if_oversubscribed,
    reclaim_idle_prefill_vram_with_budget,
};
use runtime_cache::{
    cache_gpu_decode_state, get_or_init_model_gpu_cache, restore_to_model_cache,
    seed_cached_shared_cascade, seed_cached_shared_prerouter,
};

const MAX_CACHED_GPU_DECODE_STATES: usize = 4;
const IDLE_DECODE_STATE_STRONG_COUNT: usize = 1;
const BOUNDARY_FALLBACK_MAX_TICKETS: usize =
    flm_stream::prefetch::boundary::MAX_BOUNDARY_PREFETCH_TICKETS
        - flm_stream::DEFAULT_ROUTING_TOP_K * 2;

impl SessionState {
    /// Per-layer token-boundary lookahead for full per-layer partitions (`L183.C`, `L188.B`).
    ///
    /// Evaluates fullness independently for every consumer layer so a single free slot in one
    /// layer never suppresses speculative prerouter lookahead on full layers, and scales the
    /// per-boundary ticket ceiling to the attached `IoPool` queue capacity.
    pub(crate) fn issue_full_partition_boundary_lookahead(
        coord: &mut flm_stream::PrefetchCoordinator,
        targets: &[(flm_common::LayerIdx, flm_common::ExpertId)],
        already_issued: usize,
    ) -> flm_common::Result<usize> {
        use flm_stream::{MAX_STACK_LAYER_EXPERTS as MAX_K, Residency, StreamMode};
        if matches!(coord.mode(), StreamMode::Resident | StreamMode::SoftMiss)
            || coord.prefetch_depth() == 0
            || coord.residency().is_fully_resident()
        {
            return Ok(0);
        }
        coord.sync_from_shared_residency();
        let mut issued_total = 0usize;
        if coord.io_pool().is_none() {
            if already_issued > 0 {
                return Ok(0);
            }
            for group in targets
                .chunk_by(|a, b| a.0 == b.0)
                .take(coord.prefetch_depth())
            {
                issued_total += coord.issue_lookahead_prefetch(group).map_err(|e| {
                    flm_common::Error::Compute(format!("Prefetch request failed: {e}"))
                })?;
            }
            return Ok(issued_total);
        }
        let demand_headroom = coord.routing_top_k().saturating_mul(2);
        let max_tickets = coord
            .io_pool()
            .map_or(BOUNDARY_FALLBACK_MAX_TICKETS, |io| {
                io.queue_capacity()
                    .saturating_sub(demand_headroom)
                    .max(BOUNDARY_FALLBACK_MAX_TICKETS)
            })
            .saturating_sub(already_issued);
        let is_replace_mode = coord.mode() == StreamMode::Replace;
        let min_res = coord.routing_top_k().max(1);
        for group in targets.chunk_by(|a, b| a.0 == b.0) {
            let rem = max_tickets.saturating_sub(issued_total);
            if rem == 0 {
                break;
            }
            let Some(&(layer, _)) = group.first() else {
                continue;
            };
            let is_partitioned = coord.residency().layer_partition(layer).is_some();
            if !is_partitioned && already_issued > 0 {
                continue;
            }
            let region_len = coord.residency().layer_partition(layer).map_or_else(
                || coord.residency().num_slots(),
                flm_stream::LayerSlotPartition::len,
            );
            if coord.residency().is_layer_fully_resident(layer.get())
                || coord.has_active_prefetch_for_layer(layer)
                || coord.residency().layer_resident_count(layer.get()) < region_len
            {
                continue;
            }
            let pinned_in_region = if is_partitioned {
                coord.residency().layer_pinned_count(layer)
            } else {
                coord.residency().num_pinned()
            };
            let claimable = region_len.saturating_sub(pinned_in_region);
            let cap = if is_replace_mode && is_partitioned {
                // In `StreamMode::Replace`, only the predicted `top_k` execute on this consumer
                // layer (zero extra demand repairs), so stage every absent predicted expert that
                // fits alongside already-resident predicted experts in the layer partition.
                claimable.min(coord.routing_top_k()).min(rem).min(MAX_K)
            } else {
                let reserve = if region_len >= min_res.saturating_mul(2) {
                    min_res
                } else {
                    0
                };
                claimable
                    .saturating_sub(reserve)
                    .min(region_len >> 1)
                    .min(coord.routing_top_k())
                    .min(rem)
                    .min(MAX_K)
            };
            if cap == 0 {
                continue;
            }
            let (mut absent, mut absent_len) = ([flm_common::ExpertId::new(0); MAX_K], 0usize);
            let (mut held, mut held_len) = ([flm_common::ExpertId::new(0); MAX_K], 0usize);
            for &(_, exp) in group.iter().take(MAX_K) {
                if matches!(coord.residency().peek(layer, exp), Residency::Absent) {
                    if absent_len < cap
                        && !absent.get(..absent_len).is_some_and(|s| s.contains(&exp))
                        && let Some(dst) = absent.get_mut(absent_len)
                    {
                        *dst = exp;
                        absent_len += 1;
                    }
                } else if !coord.residency().is_pinned(layer, exp)
                    && let Some(dst) = held.get_mut(held_len)
                {
                    coord.residency_mut().pin_single(layer, exp);
                    *dst = exp;
                    held_len += 1;
                }
            }
            let res = match absent.get(..absent_len).filter(|s| !s.is_empty()) {
                Some(slice) => {
                    let submitted = coord.submit_speculative_bundles(&[(layer, slice)]);
                    if submitted.is_ok() {
                        coord.residency_mut().unpin_layer_experts(layer, slice);
                    }
                    submitted
                }
                None => Ok(0),
            };
            if let Some(h) = held.get(..held_len).filter(|s| !s.is_empty()) {
                coord.residency_mut().unpin_layer_experts(layer, h);
            }
            coord.sync_to_shared_residency();
            match res {
                Ok(n) => issued_total = issued_total.saturating_add(n),
                Err(flm_stream::StreamError::AllSlotsPinned { .. }) => {}
                Err(e) => {
                    return Err(flm_common::Error::Compute(format!(
                        "Prefetch request failed: {e}"
                    )));
                }
            }
        }
        Ok(issued_total)
    }
}

fn clone_gpu_state_with_weights(
    old: &GpuDecodeState,
    model: &Model,
    weights: Arc<GraphWeights>,
) -> flm_common::Result<GpuDecodeState> {
    let ord = Ordering::Relaxed;
    let sampling_ws = old
        .sampling_workspace
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    let sampling_opts = *old
        .sampling_options
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let unpin_stack = *old
        .pending_unpin_stack
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let replacement_ring =
        DeviceAnchorRing::new(&model.context, model, DEFAULT_ANCHOR_RING_CAPACITY)?;
    let live_anchor_ring = {
        let mut ring_guard = old
            .anchor_ring
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        std::mem::replace(&mut *ring_guard, replacement_ring)
    };
    let router = RouterReadbackState {
        indices: old.router.indices.clone(),
        weights: old.router.weights.clone(),
        stride: old.router.stride,
    };

    let prerouter = match old.prerouter.as_ref() {
        Some(stage) => {
            let shared = Arc::clone(stage.shared_weights());
            seed_cached_shared_prerouter(model, &old.kernels, &shared);
            Some(Arc::new(
                crate::prerouter_device::DevicePrerouterStage::from_shared(&model.context, shared)?,
            ))
        }
        None => None,
    };
    let residual_gate_cascade = match old.residual_gate_cascade.as_ref() {
        Some(cascade) => {
            let shared = Arc::clone(cascade.shared_weights());
            seed_cached_shared_cascade(model, &shared);
            Some(Arc::new(
                crate::prerouter_device::DeviceResidualGateCascade::from_shared(shared)?,
            ))
        }
        None => None,
    };

    Ok(GpuDecodeState {
        cmd_primary: CommandStreamSlot::new(CommandStream::new(Arc::clone(&model.context))),
        cmd_secondary: CommandStreamSlot::new(CommandStream::new(Arc::clone(&model.context))),
        kernels: Arc::clone(&old.kernels),
        weights,
        h_buf: old.h_buf.clone(),
        arena: old.arena.clone(),
        scratch_regions: ScratchRegionPool::new(),
        out_logits_buf: old.out_logits_buf.clone(),
        router,
        router_resident_indices: old.router_resident_indices.clone(),
        router_resident_weights: old.router_resident_weights.clone(),
        router_missing_indices: old.router_missing_indices.clone(),
        router_missing_weights: old.router_missing_weights.clone(),
        clip_counter_buf: old.clip_counter_buf.clone(),
        in_token_id_buf: old.in_token_id_buf.clone(),
        out_token_id_buf: old.out_token_id_buf.clone(),
        expert_to_slot_buf: old.expert_to_slot_buf.clone(),
        expert_bundle: old.expert_bundle,
        sampling_workspace: Mutex::new(sampling_ws),
        pending_unpin_stack: Mutex::new(unpin_stack),
        greedy_decode: AtomicBool::new(old.greedy_decode.load(ord)),
        debug_introspect_logits: AtomicBool::new(old.debug_introspect_logits.load(ord)),
        last_fast_logits_ptr: AtomicUsize::new(old.last_fast_logits_ptr.load(ord)),
        last_fast_logits_len: AtomicUsize::new(old.last_fast_logits_len.load(ord)),
        last_fast_argmax_idx: AtomicUsize::new(old.last_fast_argmax_idx.load(ord)),
        history_tokens_buf: old.history_tokens_buf.clone(),
        stochastic_sample_kernel: Arc::clone(&old.stochastic_sample_kernel),
        router_slots_buf: old.router_slots_buf.clone(),
        router_masks_buf: old.router_masks_buf.clone(),
        device_token_state_buf: old.device_token_state_buf.clone(),
        router_resolve_kernel: Arc::clone(&old.router_resolve_kernel),
        synced_lut_generation: AtomicU64::new(old.synced_lut_generation.load(Ordering::Acquire)),
        sampling_options: Mutex::new(sampling_opts),
        cpu_logits_required: AtomicBool::new(old.cpu_logits_required.load(ord)),
        prerouter,
        token_routing_summary_buf: old.token_routing_summary_buf.clone(),
        window_miss_mask_buf: old.window_miss_mask_buf.clone(),
        h_a_checkpoint_buf: old.h_a_checkpoint_buf.clone(),
        moe_topk_idx: old.moe_topk_idx.clone(),
        prev_token_topk_idx: old.prev_token_topk_idx.clone(),
        residual_gate_cascade,
        prefill_scratch: Mutex::new(None),
        lockstep_scratch: Mutex::new(old.take_lockstep_scratch()),
        spec_verify_scratch: Mutex::new(old.take_spec_verify_scratch()),
        anchor_ring: Mutex::new(live_anchor_ring),
        kda_window_snapshot_pool: Mutex::new(
            crate::state_machine::record::kda_snapshot::KdaWindowSnapshotPool::new(),
        ),
    })
}

impl SessionState {
    fn sync_shared_residency_to_session_gpu(&mut self) {
        let Some(coord) = self.coordinator.as_mut() else {
            return;
        };
        if coord.shared_residency().is_none() {
            return;
        }
        let sync_gen_before = coord.residency().sync_generation();
        let lut_gen_before = coord.residency().device_lut().generation();
        coord.sync_from_shared_residency();
        let sync_gen_after = coord.residency().sync_generation();
        let lut_gen_after = coord.residency().device_lut().generation();
        if sync_gen_after != sync_gen_before || lut_gen_after != lut_gen_before {
            self.prerecorded_decode_step = None;
            if let Some(cmd) = &mut self.cmd_secondary_owned
                && cmd.is_recording()
                && let Err(err) = cmd.reset()
            {
                tracing::warn!(
                    error = %err,
                    "Failed resetting cmd_secondary_owned after shared_residency sync"
                );
            }
            if let Some(ref gpu) = self.gpu_state {
                gpu.synced_lut_generation.store(0, Ordering::Release);
            }
        }
    }

    fn rebind_gpu_weights_if_needed(
        &mut self,
        model: &Model,
        residency_mode: ExpertResidency,
    ) -> flm_common::Result<()> {
        let needs_rebind = match (self.gpu_state.as_ref(), model.cached_graph_weights.get()) {
            (Some(gpu), Some(cached_gw)) => !Arc::ptr_eq(&gpu.weights, cached_gw),
            (Some(_), None) => true,
            (None, _) => return Ok(()),
        };
        if !needs_rebind {
            return Ok(());
        }
        let target_weights = model.ensure_graph_weights_with_residency(residency_mode)?;
        let already_bound = self
            .gpu_state
            .as_ref()
            .is_some_and(|gpu| Arc::ptr_eq(&gpu.weights, &target_weights));
        if already_bound {
            return Ok(());
        }

        // Invalidate any pre-recorded next-step command stream and cached matmul plans that bound
        // descriptors from the previous `GraphWeights` instance.
        self.prerecorded_decode_step = None;
        if let Some(cmd) = &mut self.cmd_secondary_owned
            && cmd.is_recording()
            && let Err(err) = cmd.reset()
        {
            tracing::warn!(
                error = %err,
                "Failed resetting cmd_secondary_owned during GPU GraphWeights rebind"
            );
        }
        self.clear_cached_matmul_plans();

        let Some(mut gpu_arc) = self.gpu_state.take() else {
            return Ok(());
        };
        let old_gpu_ptr = Arc::as_ptr(&gpu_arc) as usize;
        crate::decode::replay::invalidate_replay_for_adapter_switch(old_gpu_ptr);

        if let Some(gpu_mut) = Arc::get_mut(&mut gpu_arc) {
            gpu_mut.weights = target_weights;
            *gpu_mut
                .prefill_scratch
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = None;
            self.replay_evict_guard.0 = Arc::as_ptr(&gpu_arc) as usize;
            self.gpu_state = Some(gpu_arc);
            return Ok(());
        }

        let rebound = match clone_gpu_state_with_weights(&gpu_arc, model, target_weights) {
            Ok(next) => Arc::new(next),
            Err(err) => {
                self.replay_evict_guard.0 = Arc::as_ptr(&gpu_arc) as usize;
                self.gpu_state = Some(gpu_arc);
                return Err(err);
            }
        };
        if self.gpu_origin_keepalive.is_none() {
            // Preserve the strong-count reservation on `base.cached_gpu_decode_state` so no
            // concurrent session can treat the shared live activation buffers as idle until this
            // session detaches or drops.
            self.gpu_origin_keepalive = Some(gpu_arc);
        }
        self.replay_evict_guard.0 = Arc::as_ptr(&rebound) as usize;
        self.gpu_state = Some(rebound);
        Ok(())
    }

    fn expert_residency_mode(&self) -> ExpertResidency {
        if self
            .slot_pool
            .as_ref()
            .is_some_and(|pool| pool.chunk_slice(0).is_ok())
        {
            ExpertResidency::Streaming
        } else {
            ExpertResidency::Static
        }
    }

    fn ensure_streaming_with_prerouter_depth(&mut self, model: &Model) -> flm_common::Result<()> {
        let had_coordinator = self.coordinator.is_some();
        crate::decode::helpers::try_ensure_streaming_resources(model, self)?;
        if !had_coordinator
            && let Some(coord) = self.coordinator.as_mut()
            && !coord.residency().is_fully_resident()
            && coord.mode() != flm_stream::StreamMode::Resident
            && model.has_prerouter()
            && coord.prefetch_depth()
                < crate::stream_init::STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH
        {
            coord.set_prefetch_depth(crate::stream_init::STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH);
        }
        Ok(())
    }

    /// Ensure GPU KV cache and decode state have capacity for `additional_tokens` beyond `self.step`,
    /// growing device KV caches geometrically on demand up to `model.config.max_position_embeddings`
    /// and seamlessly rebinding `GraphWeights` across base and `LoRA`/`aLoRA` overlays (`L179.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `self.step + additional_tokens` exceeds `max_position_embeddings`
    /// or if GPU buffer allocation/synchronization fails.
    pub fn ensure_gpu_capacity(
        &mut self,
        model: &Model,
        additional_tokens: usize,
    ) -> flm_common::Result<&Arc<GpuDecodeState>> {
        if model.context.is_lost() {
            return Err(flm_common::Error::DeviceLost("Device lost".to_owned()));
        }
        if self.force_cpu {
            return Err(flm_common::Error::Compute(ERR_CPU_MODE_FORCED.to_owned()));
        }
        if model.config.vocab_size == 0 || model.lm_head.out_features != model.config.vocab_size {
            return Err(flm_common::Error::InvalidShape(format!(
                "ensure_gpu_capacity requires full-vocabulary lm_head: config.vocab_size={}, lm_head.out_features={}",
                model.config.vocab_size, model.lm_head.out_features
            )));
        }
        let max_context = model.config.max_position_embeddings.max(1);
        let kv_tokens = self
            .model_state
            .layers
            .iter()
            .find_map(|ls| match ls {
                LayerState::Mla(m) => Some(m.len()),
                LayerState::Gqa(g) => Some(g.len()),
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => None,
            })
            .unwrap_or(self.step)
            .max(self.step);
        let required_seq_len = kv_tokens
            .saturating_add(additional_tokens.max(1))
            .min(max_context);
        if self.gpu_state.is_none() {
            let t_init = flm_common::Clock::now();
            for (layer_def, layer_state) in
                model.layers.iter().zip(self.model_state.layers.iter_mut())
            {
                if let (AttentionModule::Mla(mla), LayerState::Mla(cache)) =
                    (&layer_def.attention, layer_state)
                    && cache.is_empty()
                    && cache.token_dims() != mla.token_dims()
                {
                    let precision = cache.precision;
                    *cache = flm_model::modules::mla::MlaKvCache::for_dims(mla.token_dims());
                    cache.set_precision(precision);
                }
            }
            let prev_kv_cap = self.model_state.device_kv_capacity();
            if prev_kv_cap.is_some_and(|cap| required_seq_len > cap) {
                self.prerecorded_decode_step = None;
                if let Some(cmd) = &mut self.cmd_secondary_owned
                    && cmd.is_recording()
                    && let Err(err) = cmd.reset()
                {
                    tracing::warn!(error = %err, "Failed resetting cmd_secondary_owned before KV growth");
                }
                crate::decode::replay::check_capacity_growth_and_invalidate(
                    prev_kv_cap,
                    Some(required_seq_len),
                );
            }
            self.model_state.ensure_device_capacity(
                model.context.as_ref(),
                required_seq_len,
                kv_tokens,
                max_context,
            )?;
            if kv_tokens > 0 {
                self.model_state.sync_to_device()?;
            }
            let t_alloc = t_init.elapsed();
            self.ensure_streaming_with_prerouter_depth(model)?;
            let kernels = model.ensure_kernels()?;
            let weights =
                model.ensure_graph_weights_with_residency(self.expert_residency_mode())?;
            let model_cache = get_or_init_model_gpu_cache(model);
            let mut reused_gpu: Option<Arc<GpuDecodeState>> = None;
            {
                let guard = model_cache
                    .decode_states
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                for cached_gpu in guard.iter() {
                    if Arc::strong_count(cached_gpu) == IDLE_DECODE_STATE_STRONG_COUNT
                        && Arc::ptr_eq(&cached_gpu.kernels, &kernels)
                        && Arc::ptr_eq(&cached_gpu.weights, &weights)
                    {
                        match cached_gpu.reset_for_session_reuse() {
                            Ok(()) => {
                                reused_gpu = Some(Arc::clone(cached_gpu));
                                break;
                            }
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    "Failed resetting cached GpuDecodeState for session reuse; skipping slot"
                                );
                            }
                        }
                    }
                }
            }
            let gpu_arc = if let Some(gpu) = reused_gpu {
                gpu
            } else {
                let should_prewarm = !model_cache.pipelines_prewarmed.swap(true, Ordering::AcqRel);
                let gpu = Arc::new(GpuDecodeState::with_shared_resources_inner(
                    kernels,
                    weights,
                    model,
                    should_prewarm,
                )?);
                if let Some(initial_scratch) = gpu.take_prefill_scratch()
                    && !is_device_vram_oversubscribed(model.context.as_ref())
                {
                    restore_to_model_cache(&model_cache, initial_scratch);
                }
                cache_gpu_decode_state(&model_cache, &gpu);
                gpu
            };
            validate_full_vocab_out_logits_buf(model, &gpu_arc)?;
            let _cached_plans = self.ensure_cached_matmul_plans(model, &gpu_arc.kernels);
            gpu_arc.cpu_logits_required.store(
                self.cpu_logits_required.load(Ordering::Relaxed),
                Ordering::Relaxed,
            );
            if self.step > 0
                && let Some(hidden) = self
                    .model_state
                    .current_hidden_slice(model.config.hidden_size)
                && !hidden.is_empty()
                && let Err(err) = gpu_arc.h_buf.write(hidden)
            {
                tracing::error!("Failed to initialize GPU h_buf from host hidden state: {err}");
            }
            let t_total = t_init.elapsed();
            tracing::info!(
                "ensure_gpu_state initialized in {:?} (allocate_device={:?})",
                t_total,
                t_alloc
            );
            self.replay_evict_guard.0 = Arc::as_ptr(&gpu_arc) as usize;
            self.gpu_state = Some(gpu_arc);
        } else {
            self.rebind_gpu_weights_if_needed(model, self.expert_residency_mode())?;
            if let Some(gpu) = self.gpu_state.as_ref() {
                validate_full_vocab_out_logits_buf(model, gpu)?;
                let _cached_plans = self.ensure_cached_matmul_plans(model, &gpu.kernels);
                gpu.cpu_logits_required.store(
                    self.cpu_logits_required.load(Ordering::Relaxed),
                    Ordering::Relaxed,
                );
            }
            let prev_kv_cap = self.model_state.device_kv_capacity();
            if prev_kv_cap.is_some_and(|cap| required_seq_len > cap) {
                self.prerecorded_decode_step = None;
                if let Some(cmd) = &mut self.cmd_secondary_owned
                    && cmd.is_recording()
                    && let Err(err) = cmd.reset()
                {
                    tracing::warn!(error = %err, "Failed resetting cmd_secondary_owned before KV growth");
                }
                crate::decode::replay::check_capacity_growth_and_invalidate(
                    prev_kv_cap,
                    Some(required_seq_len),
                );
            }
            self.model_state.ensure_device_capacity(
                model.context.as_ref(),
                required_seq_len,
                kv_tokens,
                max_context,
            )?;
        }
        if self.cmd_primary_owned.is_none() {
            self.cmd_primary_owned = Some(CommandStream::new(Arc::clone(&model.context)));
        }
        if self.cmd_secondary_owned.is_none() {
            self.cmd_secondary_owned = Some(CommandStream::new(Arc::clone(&model.context)));
        }
        self.sync_shared_residency_to_session_gpu();
        self.gpu_state.as_ref().ok_or_else(|| {
            flm_common::Error::Compute("GPU decode state initialization failed".to_owned())
        })
    }

    /// Ensure GPU decode state is initialized for this session and has capacity for the next token.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer device allocation or GPU state creation fails,
    /// or if this session is pinned to the CPU reference path via [`Self::force_cpu`].
    pub fn ensure_gpu_state(&mut self, model: &Model) -> flm_common::Result<&Arc<GpuDecodeState>> {
        self.ensure_gpu_capacity(model, 1)
    }

    /// Release per-session GPU buffers (`gpu_state` and layer device buffers) while preserving host state.
    pub fn detach_device_state(&mut self) {
        if let Err(err) = self.sync_device_to_host_if_dirty() {
            tracing::error!(
                error = %err,
                "Failed to sync dirty device state to host before detaching device state"
            );
        }
        self.clear_cached_matmul_plans();
        self.model_state.detach_device();
        if let Some(ref gpu) = self.gpu_state {
            crate::decode::replay::evict_replay_for_gpu_state_ptr(Arc::as_ptr(gpu) as usize);
        }
        self.replay_evict_guard.0 = 0;
        self.gpu_state = None;
        self.gpu_origin_keepalive = None;
        self.device_state_dirty = DeviceSyncState::Clean;
        self.prerecorded_decode_step = None;
        self.cmd_primary_owned = None;
        self.cmd_secondary_owned = None;
        self.cmd_recycled_pool.clear();
        self.pending_unpin_stack_owned = None;
        if let Some(ref mut coord) = self.coordinator {
            coord.clear_pins_for_session(self.session_pin_id);
        }
        self.coordinator = None;
        self.residency = None;
        self.slot_pool = None;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_model::{Model, modules::lora::LoraDelta};
    use flm_testkit::gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip};

    use crate::state_machine::finalize::FAST_ARGMAX_SELECTED_LOGIT;

    const ERR_NO_LOADER: &str = "could not load the Vulkan loader";
    const ERR_NO_DEVICE: &str = "no Vulkan physical device is available";
    const ERR_INCOMPATIBLE_DRIVER: &str = "ERROR_INCOMPATIBLE_DRIVER";
    const ERR_FEATURE_DISABLED: &str = "Vulkan feature is not enabled";
    const H_A_PATTERN: [f32; 7] = [-0.75, -0.5, -0.25, 0.35, 0.25, 0.5, 0.75];
    const H_B_PRIMARY: f32 = 3.0;
    const H_B_SECONDARY: f32 = 2.0;
    const REP_PENALTY_STRONG: f32 = 16.0;

    fn is_vulkan_loader_or_icd_absent(reason: &str) -> bool {
        reason.contains(ERR_NO_LOADER)
            || reason.contains(ERR_NO_DEVICE)
            || reason.contains(ERR_INCOMPATIBLE_DRIVER)
            || reason.contains(ERR_FEATURE_DISABLED)
    }

    fn build_gpu_and_host_lora_pair() -> Option<(Model, Model, Model, Model)> {
        let model_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("workspace root")
            .join("models")
            .join("flm-tiny");
        let gpu_dev =
            match crate::device::select_compute_device(crate::device::DevicePreference::Vulkan) {
                Ok(dev) => dev,
                Err(err) => {
                    let reason = err.to_string();
                    assert!(
                        !require_gpu_env() && is_vulkan_loader_or_icd_absent(&reason),
                        "Vulkan compute device required (FLM_REQUIRE_GPU={}) failed: {reason}",
                        require_gpu_env()
                    );
                    warn_gpu_skip(DEVICE_NAME_VULKAN, &reason);
                    return None;
                }
            };
        assert_eq!(
            gpu_dev.backend_kind(),
            gpu_compute::BackendKind::Vulkan,
            "expected Vulkan compute backend, got {:?}",
            gpu_dev.backend_kind()
        );
        assert!(
            !gpu_dev.as_any().is::<flm_ops::CpuDevice>(),
            "Vulkan selection must not fall back to CpuDevice"
        );
        let host_dev = crate::device::select_compute_device(crate::device::DevicePreference::Cpu)
            .expect("select CPU device");

        let device_base = Model::from_dir_base(gpu_dev, &model_dir).expect("load gpu model");
        let host_base = Model::from_dir_base(host_dev, &model_dir).expect("load cpu model");

        let mut device_bound = device_base.rebind_context(Arc::clone(&device_base.context));
        device_bound.cached_kernels = Arc::clone(&device_base.cached_kernels);
        device_bound.lora_base_graph_weights =
            Some(Arc::downgrade(&device_base.cached_graph_weights));
        let mut host_bound = host_base.rebind_context(Arc::clone(&host_base.context));

        let d = device_base.config.hidden_size;
        let v = device_base.config.vocab_size;
        let q_a: Vec<f32> = (0..(4 * d))
            .map(|i| if i % 2 == 0 { 0.3_f32 } else { -0.25_f32 })
            .collect();
        let q_b: Vec<f32> = (0..(d * 4))
            .map(|i| if i % 3 == 0 { 0.4_f32 } else { -0.2_f32 })
            .collect();
        let h_a: Vec<f32> = (0..(4 * d))
            .map(|i| H_A_PATTERN[i % H_A_PATTERN.len()])
            .collect();
        let mut h_b = vec![0.0_f32; v * 4];
        h_b[42 * 4] = H_B_PRIMARY;
        h_b[43 * 4] = -H_B_PRIMARY;
        h_b[44 * 4] = H_B_SECONDARY;
        h_b[45 * 4] = -H_B_SECONDARY;

        for m in [&mut device_bound, &mut host_bound] {
            if let flm_model::AttentionModule::Gqa(ref mut gqa) = m.layers[0].attention {
                gqa.q_lora = Some(
                    LoraDelta::new_with_scale(
                        "model.layers.0.self_attn.q_proj",
                        d,
                        d,
                        1.5,
                        q_a.clone(),
                        q_b.clone(),
                    )
                    .expect("q_lora"),
                );
            }
            m.lm_head_lora = Some(
                LoraDelta::new_with_scale("lm_head", d, v, 2.0, h_a.clone(), h_b.clone())
                    .expect("lm_head_lora"),
            );
        }
        Some((device_base, device_bound, host_base, host_bound))
    }

    #[test]
    fn test_lora_gpu_weights_overlay_rebind_and_lm_head_lora_parity() {
        let _serial = serial_guard();
        let Some((device_base, device_bound, host_base, host_bound)) =
            build_gpu_and_host_lora_pair()
        else {
            return;
        };
        let v = device_base.config.vocab_size;

        let mut gpu_sess = crate::SessionState::for_model(&device_base);
        let base_gw = Arc::clone(
            &gpu_sess
                .ensure_gpu_state(&device_base)
                .expect("gpu init")
                .weights,
        );
        crate::prefill_intermediate_chunk(&device_base, &[10, 20, 30], &mut gpu_sess, None)
            .expect("gpu base pre-chunk");
        assert!(gpu_sess.gpu_state.is_some() && !gpu_sess.force_cpu);

        let mut gpu_logits = vec![0.0_f32; v];
        crate::prefill(
            &device_bound,
            &[40, 50],
            &mut gpu_sess,
            None,
            &mut gpu_logits,
        )
        .expect("gpu bound post-chunk");
        let bound_gw = Arc::clone(&gpu_sess.gpu_state.as_ref().expect("gpu").weights);
        assert!(
            !Arc::ptr_eq(&base_gw, &bound_gw),
            "weights must rebind to bound overlay"
        );
        assert!(
            Arc::ptr_eq(&base_gw.lm_head().w_q, &bound_gw.lm_head().w_q),
            "overlay must zero-copy share immutable base lm_head.w_q buffer"
        );

        let mut host_sess = crate::SessionState::for_model(&host_base);
        let mut host_logits = vec![0.0_f32; v];
        flm_quant::q8_act::with_exact_f32_activations(|| {
            crate::prefill_intermediate_chunk(&host_base, &[10, 20, 30], &mut host_sess, None)
                .expect("cpu base pre-chunk");
            crate::prefill(
                &host_bound,
                &[40, 50],
                &mut host_sess,
                None,
                &mut host_logits,
            )
            .expect("cpu bound post-chunk");
        });

        let max_diff = gpu_logits
            .iter()
            .zip(&host_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-3,
            "GPU vs CPU LoRA+lm_head parity failed: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_lora_gpu_decode_replay_invalidation_and_inline_rep_penalty_fast_argmax() {
        let _serial = serial_guard();
        let Some((device_base, device_bound, host_base, host_bound)) =
            build_gpu_and_host_lora_pair()
        else {
            return;
        };
        let v = device_base.config.vocab_size;

        let mut gpu_sess = crate::SessionState::for_model(&device_base);
        let base_gw = Arc::clone(
            &gpu_sess
                .ensure_gpu_state(&device_base)
                .expect("gpu init")
                .weights,
        );
        let mut gpu_logits = vec![0.0_f32; v];
        crate::prefill(
            &device_bound,
            &[10, 20, 30],
            &mut gpu_sess,
            None,
            &mut gpu_logits,
        )
        .expect("gpu prefill");

        let mut host_sess = crate::SessionState::for_model(&host_base);
        let mut host_logits = vec![0.0_f32; v];
        crate::prefill(
            &host_bound,
            &[10, 20, 30],
            &mut host_sess,
            None,
            &mut host_logits,
        )
        .expect("cpu prefill");

        crate::decode::replay::set_decode_replay_enabled(true);
        crate::decode::replay::reset_decode_replay_cache();
        crate::decode::replay::reset_decode_replay_invalidations_total();
        gpu_sess.set_cpu_logits_required(false);
        gpu_sess.set_sampling_options(crate::sampling::SamplingOptions::greedy());

        crate::decode_step(&device_bound, 65, &mut gpu_sess, &mut gpu_logits).expect("gpu step 1");
        crate::decode_step(&host_bound, 65, &mut host_sess, &mut host_logits).expect("cpu step 1");
        assert!(crate::decode::replay::dispatches_recorded_last_step() > 0);

        crate::decode_step(&device_bound, 66, &mut gpu_sess, &mut gpu_logits).expect("gpu step 2");
        crate::decode_step(&host_bound, 66, &mut host_sess, &mut host_logits).expect("cpu step 2");
        assert_eq!(
            crate::decode::replay::dispatches_recorded_last_step(),
            0,
            "steady-state LoRA decode step on Vulkan GPU must replay with 0 host dispatches"
        );
        let greedy = crate::sampling::SamplingOptions::greedy();
        let gpu_tok = gpu_sess
            .sample_token_step_with_workspace(
                &mut gpu_logits,
                &gpu_sess.token_history,
                &greedy,
                None,
                None,
            )
            .expect("gpu fast argmax sample");
        let host_tok = host_sess
            .sample_token_step_with_workspace(
                &mut host_logits,
                &host_sess.token_history,
                &greedy,
                None,
                None,
            )
            .expect("cpu greedy sample");
        assert_eq!(gpu_tok, host_tok);

        let inv_before = crate::decode::replay::decode_replay_invalidations_total();
        crate::decode_step(&device_base, 67, &mut gpu_sess, &mut gpu_logits)
            .expect("gpu rebind back to base");
        crate::decode_step(&host_base, 67, &mut host_sess, &mut host_logits)
            .expect("cpu step on base");
        assert_eq!(
            crate::decode::replay::decode_replay_invalidations_total(),
            inv_before + 1,
            "switching device_bound -> device_base must invalidate replay cache exactly once"
        );
        assert!(Arc::ptr_eq(
            &gpu_sess.gpu_state.as_ref().expect("gpu").weights,
            &base_gw
        ));

        // Verify GPU lm_head DeviceLoraWeights executes BEFORE inline repetition_penalty & FAST_GPU_ARGMAX:
        gpu_sess.token_history.push(gpu_tok);
        host_sess.token_history.push(host_tok);
        let rep_opts = crate::sampling::SamplingOptions {
            repetition_penalty: Some(REP_PENALTY_STRONG),
            ..greedy
        };
        gpu_sess.set_sampling_options(rep_opts);
        gpu_sess.set_cpu_logits_required(false);
        crate::decode_step(&device_bound, 66, &mut gpu_sess, &mut gpu_logits)
            .expect("gpu rep-penalty decode");
        crate::decode_step(&host_bound, 66, &mut host_sess, &mut host_logits)
            .expect("cpu rep-penalty decode");
        assert_eq!(
            gpu_logits
                .iter()
                .filter(|&&x| x.to_bits() == FAST_ARGMAX_SELECTED_LOGIT.to_bits())
                .count(),
            1,
            "GPU decode with cpu_logits_required=false must take 4-byte FAST_GPU_ARGMAX path"
        );
        let gpu_penalized = gpu_sess
            .sample_token_step_with_workspace(
                &mut gpu_logits,
                &gpu_sess.token_history,
                &rep_opts,
                None,
                None,
            )
            .expect("gpu penalized sample");
        let host_before_penalty_tok_logit = host_logits[gpu_tok as usize];
        let host_penalized = host_sess
            .sample_token_step_with_workspace(
                &mut host_logits,
                &host_sess.token_history,
                &rep_opts,
                None,
                None,
            )
            .expect("cpu penalized sample");
        assert_eq!(
            gpu_penalized, host_penalized,
            "GPU and CPU penalized tokens must match (unpenalized={gpu_tok}, raw_logit={host_before_penalty_tok_logit}, penalized_logit={})",
            host_logits[gpu_tok as usize]
        );
        assert_ne!(
            gpu_penalized, gpu_tok,
            "repetition_penalty={REP_PENALTY_STRONG} should change top token (raw_logit={host_before_penalty_tok_logit}, penalized_logit={}, host_penalized={host_penalized})",
            host_logits[gpu_tok as usize]
        );
    }
}
