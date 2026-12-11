//! Routing slice remapping, prerouter staging, and bounded residency repair scheduling (`L103.E.1`, `L164.D.3`).

use flm_common::{LayerIdx, Result};
use flm_model::model::SlotChunkBinding;

use super::{DecodeStateMachine, RemappedRouting};
use crate::{
    decode::helpers::{
        MAX_STACK_ROUTER_READBACK, begin_layer_residency_repairs, complete_layer_residency_repairs,
        complete_layer_residency_repairs_async, forward_params, map_compute_error,
        map_resident_slots, trigger_lookahead_prefetch_with_model,
    },
    state::GpuDecodeState,
    state_machine::slots::{
        compact_and_renormalize_mapped_slots, populate_multi_chunk_bindings, resolve_slot_binding,
        resolve_slot_window,
    },
};

/// Record exact `|pred ∩ actual|` and `top_k` onto `StreamingMetrics` when `layer_idx` is a
/// prerouter-owned consumer layer (`owner = layer_idx - 1` has a trained head, `L188.B`).
pub(crate) fn record_prerouter_layer_overlap(
    model: &flm_model::model::Model,
    state: &mut crate::state::SessionState,
    layer_idx: LayerIdx,
    actual_topk: &[u32],
) {
    let layer = layer_idx.get();
    if actual_topk.is_empty()
        || layer == 0
        || model
            .layers
            .get(layer - 1)
            .is_none_or(|owner| owner.prerouter.is_none())
    {
        return;
    }
    let (hits, total) = match state
        .predicted_experts
        .get(&layer)
        .filter(|p| !p.is_empty())
    {
        Some(predicted) => {
            let mut seen = [u32::MAX; MAX_STACK_ROUTER_READBACK];
            let mut seen_len = 0usize;
            let mut overlap = 0u64;
            let mut eval_total = 0u64;
            for &act in actual_topk.iter().take(MAX_STACK_ROUTER_READBACK) {
                if seen.get(..seen_len).is_some_and(|s| s.contains(&act)) {
                    continue;
                }
                if let Some(dst) = seen.get_mut(seen_len) {
                    *dst = act;
                    seen_len += 1;
                }
                eval_total += 1;
                if predicted.contains(&(act as usize)) {
                    overlap += 1;
                }
            }
            (overlap, eval_total)
        }
        None => return,
    };
    if total == 0 {
        return;
    }
    if let Some(res) = state.residency_mut() {
        let m = res.metrics_mut();
        m.prerouter_overlap_hits = m.prerouter_overlap_hits.saturating_add(hits);
        m.prerouter_overlap_total = m.prerouter_overlap_total.saturating_add(total);
    }
}

impl DecodeStateMachine<'_> {
    fn stage_prerouter_from_readback(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        readback_slice: &[u32],
        top_k: usize,
        valid_indices: &[u32],
    ) -> Result<()> {
        if self
            .state
            .coordinator()
            .is_some_and(|c| c.strategy() == flm_stream::MoePrefetchStrategy::Disabled)
        {
            self.state
                .model_state
                .record_layer_topk(layer_idx.get(), valid_indices);
            return Ok(());
        }
        self.state
            .model_state
            .record_layer_topk(layer_idx.get(), valid_indices);
        self.routed_layers.insert(layer_idx.get())?;
        let gpu_has_head = gpu
            .prerouter
            .as_ref()
            .is_some_and(|p| p.owner_layers().contains(&layer_idx.get()));
        let cpu_has_head = self.model.batched_prerouter.is_some()
            || self
                .model
                .layers
                .get(layer_idx.get())
                .is_some_and(|l| l.prerouter.is_some());
        if gpu_has_head || cpu_has_head {
            if gpu_has_head && let Some(predicted_slice) = readback_slice.get(top_k..2 * top_k) {
                let consumer_layer = layer_idx.get() + 1;
                let next_entry = self
                    .state
                    .next_predicted_experts
                    .entry(consumer_layer)
                    .or_default();
                next_entry.clear();
                next_entry.extend(predicted_slice.iter().map(|&idx| idx as usize));
                let need_stage = self
                    .state
                    .predicted_experts
                    .get(&consumer_layer)
                    .is_none_or(Vec::is_empty);
                if need_stage {
                    let cur_entry = self
                        .state
                        .predicted_experts
                        .entry(consumer_layer)
                        .or_default();
                    cur_entry.clear();
                    cur_entry.extend(predicted_slice.iter().map(|&idx| idx as usize));
                    if let Some(oracle) = &mut self.state.oracle {
                        let predicted_indices: Vec<usize> =
                            predicted_slice.iter().map(|&idx| idx as usize).collect();
                        oracle.submit_and_stage_prediction(
                            consumer_layer,
                            &[],
                            Vec::new(),
                            predicted_indices,
                        );
                    }
                    if !self.has_upload_timeline_gate() {
                        trigger_lookahead_prefetch_with_model(
                            Some(self.model),
                            self.state,
                            consumer_layer,
                        )?;
                    }
                }
            } else if self.is_cpu_fallback {
                if let Some(ref batched) = self.model.batched_prerouter {
                    self.state.stage_all_prerouter(self.model, batched);
                } else {
                    self.state
                        .stage_single_layer_prerouter(self.model, layer_idx.get());
                }
                if !self.has_upload_timeline_gate() {
                    trigger_lookahead_prefetch_with_model(
                        Some(self.model),
                        self.state,
                        layer_idx.get() + 1,
                    )?;
                }
            } else if !gpu_has_head && !self.has_upload_timeline_gate() {
                trigger_lookahead_prefetch_with_model(
                    Some(self.model),
                    self.state,
                    layer_idx.get() + 1,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn remap_routing_slice(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        readback_slice: &[u32],
    ) -> Result<RemappedRouting> {
        let top_k = self.model.config.num_experts_per_tok;
        let valid_indices = readback_slice.get(..top_k).ok_or_else(|| {
            flm_common::Error::InvalidShape("Router readback buffer shorter than top_k".to_owned())
        })?;
        record_prerouter_layer_overlap(self.model, self.state, layer_idx, valid_indices);
        self.stage_prerouter_from_readback(gpu, layer_idx, readback_slice, top_k, valid_indices)?;
        let mut repair_buf = [0u32; MAX_STACK_ROUTER_READBACK];
        let repair_len =
            self.select_bounded_decode_repair_indices(layer_idx, valid_indices, &mut repair_buf);
        let repair_indices = repair_buf.get(..repair_len).unwrap_or(valid_indices);
        let has_missing_before_repair = repair_indices.len() == valid_indices.len()
            && self
                .state
                .coordinator()
                .is_some_and(|c| c.has_missing_experts(layer_idx, repair_indices));
        let pending_repairs = begin_layer_residency_repairs(self.state, layer_idx, repair_indices)?;
        let overflow_slot = self
            .state
            .slot_pool()
            .map_or(usize::MAX, |p| p.overflow_slot().get());
        let should_overlap_shared = has_missing_before_repair
            && !self.router_shared_overlapped
            && pending_repairs.as_ref().is_some_and(|p| {
                p.slot_count == valid_indices.len()
                    && p.resolved_slots
                        .get(..p.slot_count)
                        .is_some_and(|slots| slots.iter().all(|s| s.get() < overflow_slot))
            });
        if should_overlap_shared {
            self.record_overlapped_resident_and_shared(
                gpu,
                layer_idx,
                valid_indices,
                repair_indices,
                pending_repairs.as_ref(),
            )?;
        }
        if self.has_upload_timeline_gate() {
            if let Some(ref pending) = pending_repairs
                && (pending.repair_count > 0 || pending.deferred_hit_count > 0)
            {
                self.stage_timeline_repair(layer_idx, repair_indices, pending)?;
            }
        } else {
            complete_layer_residency_repairs(
                self.model,
                self.state,
                layer_idx,
                repair_indices,
                pending_repairs.as_ref(),
            )?;
        }
        self.finalize_remapped_routing(
            gpu,
            layer_idx,
            valid_indices,
            repair_indices,
            pending_repairs.as_ref(),
        )
    }

    pub(crate) async fn remap_routing_slice_async(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        readback_slice: &[u32],
    ) -> Result<RemappedRouting> {
        let top_k = self.model.config.num_experts_per_tok;
        let valid_indices = readback_slice.get(..top_k).ok_or_else(|| {
            flm_common::Error::InvalidShape("Router readback buffer shorter than top_k".to_owned())
        })?;
        record_prerouter_layer_overlap(self.model, self.state, layer_idx, valid_indices);
        self.stage_prerouter_from_readback(gpu, layer_idx, readback_slice, top_k, valid_indices)?;
        let mut repair_buf = [0u32; MAX_STACK_ROUTER_READBACK];
        let repair_len =
            self.select_bounded_decode_repair_indices(layer_idx, valid_indices, &mut repair_buf);
        let repair_indices = repair_buf.get(..repair_len).unwrap_or(valid_indices);
        let has_missing_before_repair = cfg!(not(target_arch = "wasm32"))
            && repair_indices.len() == valid_indices.len()
            && self
                .state
                .coordinator()
                .is_some_and(|c| c.has_missing_experts(layer_idx, repair_indices));
        let pending_repairs =
            begin_layer_residency_repairs(self.state, layer_idx, repair_indices)?.map(Box::new);
        let overflow_slot = self
            .state
            .slot_pool()
            .map_or(usize::MAX, |p| p.overflow_slot().get());
        let overlap_compatible_moe =
            self.model
                .layers
                .get(layer_idx.get())
                .is_some_and(|layer| match &layer.mlp {
                    flm_model::model::MlpModule::Moe(moe) => {
                        !moe.is_mxfp4_experts()
                            && !moe.has_expert_biases()
                            && !moe.effective_swiglu_variant().is_custom()
                    }
                    flm_model::model::MlpModule::Dense(_) => false,
                });
        let should_overlap_shared = overlap_compatible_moe
            && has_missing_before_repair
            && !self.router_shared_overlapped
            && pending_repairs.as_deref().is_some_and(|p| {
                p.slot_count == valid_indices.len()
                    && p.resolved_slots
                        .get(..p.slot_count)
                        .is_some_and(|slots| slots.iter().all(|s| s.get() < overflow_slot))
            });
        if should_overlap_shared {
            self.record_overlapped_resident_and_shared(
                gpu,
                layer_idx,
                valid_indices,
                repair_indices,
                pending_repairs.as_deref(),
            )?;
        }
        complete_layer_residency_repairs_async(
            self.model,
            self.state,
            layer_idx,
            repair_indices,
            pending_repairs.as_deref(),
        )
        .await?;
        self.finalize_remapped_routing(
            gpu,
            layer_idx,
            valid_indices,
            repair_indices,
            pending_repairs.as_deref(),
        )
    }

    fn select_bounded_decode_repair_indices(
        &self,
        layer_idx: LayerIdx,
        valid_indices: &[u32],
        out_repair: &mut [u32; MAX_STACK_ROUTER_READBACK],
    ) -> usize {
        const MAX_STREAMING_DECODE_DISK_REPAIRS_PER_LAYER: usize = MAX_STACK_ROUTER_READBACK;
        if self.model.expert_store.is_none()
            || self.state.is_fully_resident
            || !self.state.is_streaming_active()
            || valid_indices.len() <= MAX_STREAMING_DECODE_DISK_REPAIRS_PER_LAYER
        {
            let count = valid_indices.len().min(MAX_STACK_ROUTER_READBACK);
            if let (Some(dst), Some(src)) =
                (out_repair.get_mut(..count), valid_indices.get(..count))
            {
                dst.copy_from_slice(src);
            }
            return count;
        }
        let mut repair_len = 0usize;
        let mut disk_repairs = 0usize;
        for &exp_id in valid_indices.iter().take(MAX_STACK_ROUTER_READBACK) {
            let is_res = self.state.residency().is_some_and(|res| {
                matches!(
                    res.peek(layer_idx, flm_common::ExpertId::new(exp_id as usize)),
                    flm_stream::Residency::Resident(_) | flm_stream::Residency::Loading(_)
                )
            });
            if is_res || disk_repairs < MAX_STREAMING_DECODE_DISK_REPAIRS_PER_LAYER {
                if let Some(dst) = out_repair.get_mut(repair_len) {
                    *dst = exp_id;
                    repair_len += 1;
                }
                if !is_res {
                    disk_repairs += 1;
                }
            }
        }
        repair_len
    }

    fn finalize_remapped_routing(
        &self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        valid_indices: &[u32],
        repair_indices: &[u32],
        pending_repairs: Option<&flm_stream::PendingLayerRepair>,
    ) -> Result<RemappedRouting> {
        let mut mapped_slots = [0u32; MAX_STACK_ROUTER_READBACK];
        let mapped_count = if repair_indices.len() == valid_indices.len()
            && let Some(pending) = pending_repairs
        {
            let count = pending.slot_count.min(MAX_STACK_ROUTER_READBACK);
            for (dst, &slot_id) in mapped_slots
                .iter_mut()
                .zip(pending.resolved_slots.iter().take(count))
            {
                *dst = u32::try_from(slot_id.get()).map_err(|err| {
                    flm_common::Error::InvalidShape(format!("Slot ID exceeds u32: {err}"))
                })?;
            }
            count
        } else {
            map_resident_slots(self.state, layer_idx, valid_indices, &mut mapped_slots)
        };
        if mapped_count > 0 {
            let overflow_slot = match self.state.slot_pool() {
                Some(p) => u32::try_from(p.overflow_slot().get()).map_err(|e| {
                    flm_common::Error::InvalidShape(format!("overflow slot u32 conversion: {e}"))
                })?,
                None => u32::MAX,
            };
            let fallback_window_slot = u32::try_from(
                resolve_slot_window(self.state, layer_idx).base.get(),
            )
            .map_err(|e| {
                flm_common::Error::InvalidShape(format!("fallback window slot u32 conversion: {e}"))
            })?;
            if mapped_slots
                .get(..mapped_count)
                .is_some_and(|s| s.contains(&overflow_slot))
            {
                let mut stack_weights = [0.0f32; MAX_STACK_ROUTER_READBACK];
                if let (Some(mapped_slice), Some(w_slice)) = (
                    mapped_slots.get_mut(..mapped_count),
                    stack_weights.get_mut(..mapped_count),
                ) {
                    gpu.router
                        .weights
                        .read_into(w_slice)
                        .map_err(|err| map_compute_error(self.model, &err))?;
                    compact_and_renormalize_mapped_slots(
                        mapped_slice,
                        w_slice,
                        overflow_slot,
                        fallback_window_slot,
                    );
                    gpu.router
                        .weights
                        .write(w_slice)
                        .map_err(|err| map_compute_error(self.model, &err))?;
                }
            }
            let mapped_slice = mapped_slots.get(..mapped_count).ok_or_else(|| {
                flm_common::Error::InvalidShape("Mapped slots out of bounds".to_owned())
            })?;
            gpu.router
                .indices
                .write(mapped_slice)
                .map_err(|err| map_compute_error(self.model, &err))?;
            if self.state.slot_pool().is_some() {
                gpu.router_slots_buf
                    .write(mapped_slice)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
        }
        if self
            .state
            .coordinator()
            .is_some_and(|c| c.mode() == flm_stream::StreamMode::Resident)
        {
            return Ok(RemappedRouting {
                routed_experts: [flm_common::ExpertId::new(0); MAX_STACK_ROUTER_READBACK],
                expert_count: 0,
                mapped_slots,
                slot_count: mapped_count,
            });
        }
        let mut routed_experts = [flm_common::ExpertId::new(0); MAX_STACK_ROUTER_READBACK];
        let count = repair_indices.len().min(MAX_STACK_ROUTER_READBACK);
        for (dst, &idx) in routed_experts
            .iter_mut()
            .zip(repair_indices.iter().take(count))
        {
            *dst = flm_common::ExpertId::new(idx as usize);
        }
        Ok(RemappedRouting {
            routed_experts,
            expert_count: count,
            mapped_slots,
            slot_count: mapped_count,
        })
    }

    fn partition_overlapped_routed_slots(
        &mut self,
        gpu: &GpuDecodeState,
        valid_indices: &[u32],
        repair_indices: &[u32],
        pending_repairs: Option<&flm_stream::PendingLayerRepair>,
        resident_slots: &mut [u32; MAX_STACK_ROUTER_READBACK],
        resident_weights: &mut [f32; MAX_STACK_ROUTER_READBACK],
    ) -> Result<(usize, bool)> {
        let mut slot_order = [(false, 0usize); MAX_STACK_ROUTER_READBACK];
        let mut resident_count = 0usize;
        let mut active_count = 0usize;
        self.miss_expert_count = 0;
        let top_k = valid_indices.len().min(MAX_STACK_ROUTER_READBACK);
        if let Some(pending) = pending_repairs {
            let overflow_slot = self
                .state
                .slot_pool()
                .map_or(usize::MAX, |p| p.overflow_slot().get());
            let repair_tickets = pending
                .repair_tickets
                .get(..pending.repair_count)
                .unwrap_or(&pending.repair_tickets);
            let deferred_hits = pending
                .deferred_prefetch_hits
                .get(..pending.deferred_hit_count)
                .unwrap_or(&[]);
            for (i, &idx) in repair_indices
                .iter()
                .enumerate()
                .take(pending.slot_count.min(top_k))
            {
                let Some(&slot_id) = pending.resolved_slots.get(i) else {
                    continue;
                };
                if slot_id.get() >= overflow_slot {
                    continue;
                }
                let exp_usize = idx as usize;
                let is_miss = repair_tickets.iter().any(|t| t.expert.get() == exp_usize)
                    || deferred_hits.iter().any(|e| e.get() == exp_usize);
                let slot_u32 = u32::try_from(slot_id.get()).map_err(|e| {
                    flm_common::Error::InvalidShape(format!("resolved slot u32 conversion: {e}"))
                })?;
                if is_miss {
                    let local = self.miss_expert_count;
                    if let (Some(ms), Some(ord)) = (
                        self.miss_slots.get_mut(local),
                        slot_order.get_mut(active_count),
                    ) {
                        *ms = slot_u32;
                        *ord = (true, local);
                        self.miss_expert_count += 1;
                        active_count += 1;
                    }
                } else {
                    let local = resident_count;
                    if let (Some(rs), Some(ord)) = (
                        resident_slots.get_mut(local),
                        slot_order.get_mut(active_count),
                    ) {
                        *rs = slot_u32;
                        *ord = (false, local);
                        resident_count += 1;
                        active_count += 1;
                    }
                }
            }
        }
        self.resident_expert_count = resident_count;
        let min_align = self
            .model
            .context
            .caps()
            .min_storage_buffer_offset_alignment
            .max(4);
        let res_bytes = (resident_count
            .saturating_mul(self.model.config.hidden_size)
            .saturating_mul(size_of::<u32>())) as u64;
        let use_ordered =
            top_k <= 16 && active_count == top_k && res_bytes.is_multiple_of(min_align);
        self.use_ordered_split_combine = use_ordered;
        if use_ordered {
            let mut perm_nibbles = 0u64;
            for (i, &(is_miss, local_idx)) in slot_order.iter().enumerate().take(active_count) {
                let compact_row = if is_miss {
                    resident_count.saturating_add(local_idx)
                } else {
                    local_idx
                };
                perm_nibbles |= ((compact_row as u64) & 0xFu64) << (i * 4);
            }
            self.row_perm_nibbles = perm_nibbles;
        } else {
            self.row_perm_nibbles = 0;
            let mut router_weights_stack = [0.0f32; MAX_STACK_ROUTER_READBACK];
            if let Some(w_dst) = router_weights_stack.get_mut(..top_k) {
                gpu.router
                    .weights
                    .read_into_at(0, w_dst)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
            for (i, &(is_miss, local_idx)) in slot_order.iter().enumerate().take(active_count) {
                let w = router_weights_stack.get(i).copied().unwrap_or(0.0);
                if is_miss {
                    if let Some(mw) = self.miss_weights.get_mut(local_idx) {
                        *mw = w;
                    }
                } else if let Some(rw) = resident_weights.get_mut(local_idx) {
                    *rw = w;
                }
            }
        }
        Ok((resident_count, use_ordered))
    }

    pub(crate) fn record_overlapped_resident_and_shared(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        valid_indices: &[u32],
        repair_indices: &[u32],
        pending_repairs: Option<&flm_stream::PendingLayerRepair>,
    ) -> Result<()> {
        let mut resident_slots = [0u32; MAX_STACK_ROUTER_READBACK];
        let mut resident_weights = [0.0f32; MAX_STACK_ROUTER_READBACK];
        let (resident_count, use_ordered) = self.partition_overlapped_routed_slots(
            gpu,
            valid_indices,
            repair_indices,
            pending_repairs,
            &mut resident_slots,
            &mut resident_weights,
        )?;
        let resident_slice = resident_slots.get(..resident_count).unwrap_or(&[]);
        if resident_count > 0 {
            gpu.router_resident_indices
                .write(resident_slice)
                .map_err(|err| map_compute_error(self.model, &err))?;
            if !use_ordered && let Some(w_slice) = resident_weights.get(..resident_count) {
                gpu.router_resident_weights
                    .write(w_slice)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
        }
        let mut single_arena_slice = None;
        let mut stack_chunk_slices: [Option<gpu_compute::TypedSlice<'_, u8>>;
            MAX_STACK_ROUTER_READBACK] = Default::default();
        let dummy_arena: &dyn gpu_compute::Binding = &gpu.expert_to_slot_buf;
        let mut stack_chunk_bindings = [SlotChunkBinding {
            chunk_idx: 0,
            arena: dummy_arena,
            window_base_slot: 0,
            window_slot_count: 0,
        }; MAX_STACK_ROUTER_READBACK];
        let mut num_active_chunks = 0usize;
        if let Some(pool) = self.state.slot_pool() {
            let window = resolve_slot_window(self.state, layer_idx);
            let any_outside_window = resident_slice.iter().any(|&s| {
                let slot = s as usize;
                slot < window.base.get() || slot >= window.base.get().saturating_add(window.count)
            });
            let window_res = if any_outside_window {
                Err(flm_stream::StreamError::IoTask(
                    "resident slot outside single window".to_owned(),
                ))
            } else {
                pool.window_slice(window.base, window.count)
            };
            match window_res {
                Ok(slice) => {
                    single_arena_slice = Some(slice);
                }
                Err(window_err) if pool.num_chunks() > 1 || pool.total_slots() > window.count => {
                    tracing::trace!(error = %window_err, "resident window spans multiple chunks; populating multi-chunk bindings");
                    num_active_chunks = populate_multi_chunk_bindings(
                        pool.as_ref(),
                        resident_slice,
                        dummy_arena,
                        &mut stack_chunk_slices,
                        &mut stack_chunk_bindings,
                    )?;
                    for (slice_opt, binding) in stack_chunk_slices
                        .iter()
                        .zip(stack_chunk_bindings.iter_mut())
                        .take(num_active_chunks)
                    {
                        if let Some(slice) = slice_opt {
                            binding.arena = slice;
                        }
                    }
                }
                Err(flm_stream::StreamError::HostOnlyStorage)
                    if self.model.expert_store.is_none() =>
                {
                    tracing::trace!("Host-only SlotPool; executing static device MoE weights");
                }
                Err(err) => {
                    return Err(flm_common::Error::Compute(format!(
                        "Failed to slice SlotPool arena window for resident experts: {err}"
                    )));
                }
            }
        }
        let chunk_bindings = if single_arena_slice.is_some() {
            &[][..]
        } else {
            stack_chunk_bindings
                .get(..num_active_chunks)
                .unwrap_or(&stack_chunk_bindings)
        };
        let slot_pool = resolve_slot_binding(
            self.state,
            gpu,
            layer_idx,
            single_arena_slice.as_ref(),
            chunk_bindings,
        );
        let params_shared = forward_params(
            gpu,
            &self.state.model_state,
            self.model.hidden_clip,
            slot_pool,
            self.profiler.as_ref(),
        );
        {
            let cmd = self.cmd_secondary.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing secondary CommandStream in record_overlapped_resident_and_shared"
                        .to_owned(),
                )
            })?;
            cmd.wait()
                .map_err(|err| map_compute_error(self.model, &err))?;
            if let Some(profiler) = &self.profiler
                && let Ok(results) = cmd.timestamp_results_ms()
                && !results.is_empty()
            {
                profiler.accumulate_command_results(&results);
            }
            cmd.reset()
                .map_err(|err| map_compute_error(self.model, &err))?;
            if use_ordered {
                self.model
                    .record_layer_resident_routed_and_shared_uncombined(
                        cmd,
                        &params_shared,
                        layer_idx,
                        &gpu.router_resident_indices,
                        resident_count,
                    )?;
            } else {
                self.model.record_layer_resident_routed_and_shared_expert(
                    cmd,
                    &params_shared,
                    layer_idx,
                    &gpu.router_resident_indices,
                    &gpu.router_resident_weights,
                    resident_count,
                )?;
            }
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
        }
        self.shared_expert_dispatched = true;
        Ok(())
    }
}
