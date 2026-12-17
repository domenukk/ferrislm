//! Zero-per-layer-sync `StreamMode::Replace` execution for prerouter-covered MoE layers (`L188.C`).
//!
//! On consumer layers owned by a trained per-layer prerouter head (`L8..=23` on `edge0-8b`,
//! `L7..=39` on `edge0-35b`), binds token `t - 1`'s GPU-computed predicted expert IDs and
//! normalized routing weights directly inside the open `CommandStream` with **zero** per-layer
//! `cmd.submit()` and **zero** `AwaitRouting` host synchronizations, reducing per-token GPU
//! submissions from `23 -> 7 + 1` (`8B`) and `40 -> 7 + 1` (`35B`).
#![forbid(unsafe_code)]

use core::mem::size_of;
use std::sync::atomic::Ordering;

use flm_common::LayerIdx;
use flm_stream::StreamMode;
use gpu_compute::{Dispatch, Stage};

use super::DecodeStateMachine;
#[cfg(not(target_arch = "wasm32"))]
use super::routing::record_prerouter_layer_overlap;
use crate::{
    decode::helpers::{
        MAX_STACK_ROUTER_READBACK, begin_layer_residency_repairs, complete_layer_residency_repairs,
        forward_params, map_compute_error,
    },
    state::GpuDecodeState,
    state_machine::{routing_history::record_routed_topk_history_copy, step::DecodeStep},
};

const SINGLE_RESOLVE_WG: u32 = 1;
const ZERO_BUFFER_OFFSET: u64 = 0;
const CONSUMER_OWNER_OFFSET: usize = 1;
const HEAD_BITMASK_BITS: usize = u64::BITS as usize;
const MAX_STACK_CONSUMER_LAYERS: usize = 64;
const MAX_STACK_CONSUMER_PREDS: usize = 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_STACK_REPLACE_READBACK_WORDS: usize = 1024;

#[cfg(not(target_arch = "wasm32"))]
fn read_typed_words_into_stack_or_vec(
    model: &flm_model::model::Model,
    buf: &gpu_compute::TypedBuffer<u32>,
    stack: &mut [u32; MAX_STACK_REPLACE_READBACK_WORDS],
    fallback_vec: &mut Vec<u32>,
) -> flm_common::Result<usize> {
    let word_len = buf.len();
    if let Some(dst) = stack.get_mut(..word_len) {
        buf.read_into(dst)
            .map_err(|err| map_compute_error(model, &err))?;
    } else {
        fallback_vec.resize(word_len, 0);
        buf.read_into(fallback_vec)
            .map_err(|err| map_compute_error(model, &err))?;
    }
    Ok(word_len)
}

impl DecodeStateMachine<'_> {
    fn consumer_layer_prediction<const CAP: usize>(
        &self,
        layer: usize,
        top_k: usize,
        num_experts: usize,
    ) -> Option<(LayerIdx, [flm_stream::ExpertId; CAP], usize)> {
        let has_owner_head = self
            .model
            .layers
            .get(layer - CONSUMER_OWNER_OFFSET)
            .is_some_and(|owner| owner.prerouter.is_some());
        let lid = LayerIdx::new(layer);
        if !has_owner_head || !self.is_layer_window_bindable(lid) {
            return None;
        }
        let preds = self.state.predicted_experts.get(&layer)?;
        if preds.len() < top_k {
            return None;
        }
        let mut arr = [flm_stream::ExpertId::new(0); CAP];
        for (dst, &exp) in arr.iter_mut().zip(preds.iter().take(top_k)) {
            if exp >= num_experts {
                return None;
            }
            *dst = flm_stream::ExpertId::new(exp);
        }
        Some((lid, arr, top_k))
    }

    /// Pre-scan `state.predicted_experts` across all prerouter-owned consumer layers (`L7..=39` /
    /// `L8..=23`) at token start (`l == 0`) and batch-submit missing expert `IoPool` tickets up
    /// front so page-cache/disk reads and staging uploads overlap `L0..=6` GPU compute (`L195.B`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if polling settled timeline prefetches or queuing
    /// speculative bundle tickets fails.
    pub fn prefetch_replace_consumer_layers_at_token_start(&mut self) -> flm_common::Result<usize> {
        use flm_stream::{ExpertId, MAX_STACK_LAYER_EXPERTS as MAX_K, Residency};

        if self.output.is_prefill_intermediate() {
            return Ok(0);
        }
        let is_replace = self
            .state
            .coordinator()
            .is_some_and(|c| c.mode() == StreamMode::Replace && !c.residency().is_fully_resident());
        if !is_replace {
            return Ok(0);
        }
        let top_k = self.model.config.num_experts_per_tok;
        let num_experts = self.model.config.num_experts;
        if top_k == 0 || top_k > MAX_K {
            return Ok(0);
        }
        let use_timeline = self.has_upload_timeline_gate();
        if use_timeline && let Some(coord) = self.state.coordinator_mut() {
            let settled = coord.try_complete_all_prefetches().map_err(|e| {
                flm_common::Error::Compute(format!("Replace token-start prefetch poll failed: {e}"))
            })?;
            tracing::trace!(
                settled,
                "Settled timeline prefetches at Replace token start"
            );
        }

        let num_layers = self.model.layers.len();
        let use_stack = num_layers <= MAX_STACK_CONSUMER_LAYERS
            && num_layers.saturating_mul(top_k) <= MAX_STACK_CONSUMER_PREDS;
        let mut stack_layers = [(LayerIdx::new(0), 0usize, 0usize); MAX_STACK_CONSUMER_LAYERS];
        let mut stack_preds = [ExpertId::new(0); MAX_STACK_CONSUMER_PREDS];
        let mut stack_layer_count = 0usize;
        let mut stack_pred_count = 0usize;
        let mut heap_layers: Vec<(LayerIdx, usize, usize)> = if use_stack {
            Vec::new()
        } else {
            Vec::with_capacity(num_layers)
        };
        let mut heap_preds: Vec<ExpertId> = if use_stack {
            Vec::new()
        } else {
            Vec::with_capacity(num_layers.saturating_mul(top_k))
        };
        for layer in CONSUMER_OWNER_OFFSET..num_layers {
            let Some((lid, arr, len)) =
                self.consumer_layer_prediction::<MAX_K>(layer, top_k, num_experts)
            else {
                continue;
            };
            let Some(src) = arr.get(..len) else {
                continue;
            };
            if use_stack {
                let start = stack_pred_count;
                let end = start.saturating_add(len);
                if let (Some(dst_preds), Some(dst_layer)) = (
                    stack_preds.get_mut(start..end),
                    stack_layers.get_mut(stack_layer_count),
                ) {
                    dst_preds.copy_from_slice(src);
                    *dst_layer = (lid, start, len);
                    stack_pred_count = end;
                    stack_layer_count += 1;
                }
            } else {
                let start = heap_preds.len();
                heap_preds.extend_from_slice(src);
                heap_layers.push((lid, start, len));
            }
        }
        let (layers_meta, all_preds): (&[(LayerIdx, usize, usize)], &[ExpertId]) = if use_stack {
            (
                stack_layers.get(..stack_layer_count).unwrap_or(&[]),
                stack_preds.get(..stack_pred_count).unwrap_or(&[]),
            )
        } else {
            (&heap_layers, &heap_preds)
        };
        if layers_meta.is_empty() {
            return Ok(0);
        }

        let Some(coord) = self.state.coordinator_mut() else {
            return Ok(0);
        };
        if coord.io_pool().is_none() {
            return Ok(0);
        }
        coord.sync_from_shared_residency();
        let unpartitioned_cap = coord.residency().num_slots().div_euclid(2);
        let mut unpartitioned_issued = 0usize;
        let mut total_submitted = 0usize;

        for &(lid, offset, len) in layers_meta {
            let Some(pred_slice) = all_preds.get(offset..offset.saturating_add(len)) else {
                continue;
            };
            let part_opt = coord.residency().layer_partition(lid);
            if let Some(part) = part_opt
                && part.len() < top_k
            {
                continue;
            }
            if part_opt.is_none() && unpartitioned_issued.saturating_add(top_k) > unpartitioned_cap
            {
                break;
            }
            let (mut absent, mut absent_len) = ([ExpertId::new(0); MAX_K], 0usize);
            let (mut held, mut held_len) = ([ExpertId::new(0); MAX_K], 0usize);
            for &exp in pred_slice {
                match coord.residency().peek(lid, exp) {
                    Residency::Absent => {
                        if !absent.get(..absent_len).is_some_and(|s| s.contains(&exp))
                            && let Some(dst) = absent.get_mut(absent_len)
                        {
                            *dst = exp;
                            absent_len += 1;
                        }
                    }
                    Residency::Resident(_) | Residency::Loading(_) => {
                        if !coord.residency().is_pinned(lid, exp)
                            && let Some(dst) = held.get_mut(held_len)
                        {
                            coord.residency_mut().pin_single(lid, exp);
                            *dst = exp;
                            held_len += 1;
                        }
                    }
                }
            }
            let submit_res = match absent.get(..absent_len).filter(|s| !s.is_empty()) {
                Some(slice) => {
                    let res = coord.submit_speculative_bundles(&[(lid, slice)]);
                    match &res {
                        Ok(queued) => {
                            tracing::trace!(
                                layer = %lid,
                                queued = *queued,
                                "Unpinning Replace consumer speculative bundle after submit"
                            );
                            coord.residency_mut().unpin_layer_experts(lid, slice);
                        }
                        Err(err) => {
                            tracing::trace!(
                                layer = %lid,
                                error = %err,
                                "Replace consumer speculative bundle submit deferred"
                            );
                        }
                    }
                    res
                }
                None => Ok(0),
            };
            if let Some(h) = held.get(..held_len).filter(|s| !s.is_empty()) {
                coord.residency_mut().unpin_layer_experts(lid, h);
            }
            match submit_res {
                Ok(n) => {
                    total_submitted = total_submitted.saturating_add(n);
                    if part_opt.is_none() {
                        unpartitioned_issued = unpartitioned_issued.saturating_add(n);
                    }
                }
                Err(flm_stream::StreamError::AllSlotsPinned { .. }) => {}
                Err(err) => {
                    coord.sync_to_shared_residency();
                    return Err(flm_common::Error::Compute(format!(
                        "Replace upfront consumer prefetch failed: {err}"
                    )));
                }
            }
        }
        if total_submitted > 0 {
            coord.sync_to_shared_residency();
            tracing::trace!(
                total_submitted,
                "Submitted upfront Replace consumer-layer prefetch batch at token start"
            );
        }
        Ok(total_submitted)
    }

    /// Snapshot token `t - 1`'s `next_predicted_{indices,weights}_buf` into
    /// `cur_predicted_{indices,weights}_buf` once before the first owner head runs on token `t`.
    pub(crate) fn maybe_promote_replace_routing(
        &mut self,
        gpu: &GpuDecodeState,
    ) -> flm_common::Result<()> {
        if self.replace_routing_promoted || self.output.is_prefill_intermediate() {
            return Ok(());
        }
        let is_replace = self
            .state
            .coordinator()
            .is_some_and(|c| c.mode() == StreamMode::Replace);
        if !is_replace {
            return Ok(());
        }
        let Some(prerouter) = gpu.prerouter.as_ref() else {
            return Ok(());
        };
        if !prerouter.has_gpu_predicted_routing.load(Ordering::Acquire) {
            return Ok(());
        }
        let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
            flm_common::Error::Compute(
                "Missing CommandStream in maybe_promote_replace_routing".into(),
            )
        })?;
        prerouter.record_promote_predicted_routing(cmd)?;
        self.replace_routing_promoted = true;
        Ok(())
    }

    /// Execute `layer_idx` in-stream under `StreamMode::Replace` with zero per-layer GPU submit or
    /// host routing wait when covered by a staged prerouter prediction (`L188.C`).
    ///
    /// Returns `Ok(true)` when recorded inline, or `Ok(false)` to use verified router execution
    /// (headless layers `L1..=7` / `L0..=6` and token 0 before GPU predictions are primed).
    pub(super) fn try_record_replace_consumer_moe_layer(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<bool> {
        if self.output.is_prefill_intermediate() || !self.replace_routing_promoted {
            return Ok(false);
        }
        let Some(prerouter) = gpu.prerouter.as_ref() else {
            return Ok(false);
        };
        let layer = layer_idx.get();
        if layer < CONSUMER_OWNER_OFFSET
            || self
                .model
                .layers
                .get(layer - CONSUMER_OWNER_OFFSET)
                .is_none_or(|owner| owner.prerouter.is_none())
        {
            return Ok(false);
        }
        if !self.is_layer_window_bindable(layer_idx) {
            return Ok(false);
        }
        let top_k = self.model.config.num_experts_per_tok;
        let num_experts = self.model.config.num_experts;
        if top_k == 0 || top_k > MAX_STACK_ROUTER_READBACK {
            return Ok(false);
        }
        if let Some(part) = self
            .state
            .residency()
            .and_then(|r| r.layer_partition(layer_idx))
            && part.len() < top_k
        {
            return Ok(false);
        }
        let mut pred_u32 = [0u32; MAX_STACK_ROUTER_READBACK];
        {
            let Some(preds) = self.state.predicted_experts.get(&layer) else {
                return Ok(false);
            };
            if preds.len() < top_k {
                return Ok(false);
            }
            for (dst, &exp) in pred_u32.iter_mut().zip(preds.iter().take(top_k)) {
                if exp >= num_experts {
                    return Ok(false);
                }
                let Ok(val) = u32::try_from(exp) else {
                    return Ok(false);
                };
                *dst = val;
            }
        }
        let pred_slice = pred_u32.get(..top_k).ok_or_else(|| {
            flm_common::Error::InvalidShape("predicted slice shorter than top_k".to_owned())
        })?;

        self.ensure_replace_predictions_resident(gpu, layer_idx, pred_slice)?;

        let is_last = self.current_layer + 1 >= self.model.layers.len();
        {
            let model = self.model;
            let map_err = |err: gpu_compute::DeviceError| map_compute_error(model, &err);
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in Replace MoE layer".into(),
                )
            })?;
            let params_router = forward_params(
                gpu,
                &self.state.model_state,
                model.hidden_clip,
                None,
                self.profiler.as_ref(),
            );
            model.record_layer_router(
                cmd,
                &params_router,
                layer_idx,
                &gpu.router.indices,
                &gpu.router.weights,
            )?;

            let topk_bytes = u64::try_from(top_k.saturating_mul(size_of::<u32>()))
                .map_err(|e| flm_common::Error::InvalidShape(format!("top_k bytes: {e}")))?;
            let teacher_off =
                u64::try_from(layer.saturating_mul(top_k).saturating_mul(size_of::<u32>()))
                    .map_err(|e| flm_common::Error::InvalidShape(format!("teacher offset: {e}")))?;
            let pred_src_off = u64::try_from(
                layer
                    .saturating_mul(prerouter.router_scratch_stride)
                    .saturating_mul(size_of::<u32>()),
            )
            .map_err(|e| flm_common::Error::InvalidShape(format!("replace src offset: {e}")))?;

            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(map_err)?;
            // Preserve true teacher top-k in `teacher_topk_buf` for honest end-of-token overlap accuracy.
            if teacher_off.saturating_add(topk_bytes) <= prerouter.teacher_topk_buf.size_bytes() {
                cmd.copy_buffer_offsets(
                    &gpu.router.indices,
                    ZERO_BUFFER_OFFSET,
                    &prerouter.teacher_topk_buf,
                    teacher_off,
                    topk_bytes,
                )
                .map_err(map_err)?;
                if layer < HEAD_BITMASK_BITS {
                    self.replace_layers_mask |= 1u64 << layer;
                }
            }
            // Bind GPU-computed predicted expert indices and normalized weights directly on device.
            cmd.copy_buffer_offsets(
                &prerouter.cur_predicted_indices_buf,
                pred_src_off,
                &gpu.router.indices,
                ZERO_BUFFER_OFFSET,
                topk_bytes,
            )
            .map_err(map_err)?;
            cmd.copy_buffer_offsets(
                &prerouter.cur_predicted_weights_buf,
                pred_src_off,
                &gpu.router.weights,
                ZERO_BUFFER_OFFSET,
                topk_bytes,
            )
            .map_err(map_err)?;
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(map_err)?;

            record_routed_topk_history_copy(model, cmd, gpu, layer_idx)?;

            // Evaluate this consumer layer's own head (`layer -> layer + 1` for token `t + 1`)
            // in-stream, writing into `predictions_buf[head_idx]` + `next_predicted_*[layer + 1]`.
            if let Some(head_idx) = prerouter.owner_layers().iter().position(|&ol| ol == layer) {
                prerouter.bind_live_topk_history(
                    cmd,
                    &gpu.moe_topk_idx,
                    &gpu.prev_token_topk_idx,
                )?;
                let m_in_buf = model.layer_m_in_buffer(&gpu.arena, Some(&gpu.scratch_regions))?;
                let pred_dst_off = u64::try_from(
                    head_idx
                        .saturating_mul(top_k)
                        .saturating_mul(size_of::<u32>()),
                )
                .map_err(|e| flm_common::Error::InvalidShape(format!("pred dst offset: {e}")))?;
                prerouter.record_single_head(
                    cmd,
                    &gpu.kernels,
                    layer,
                    &m_in_buf,
                    &gpu.router.indices,
                    (prerouter.predictions(), pred_dst_off),
                )?;
                if head_idx < HEAD_BITMASK_BITS {
                    self.replace_head_predictions_mask |= 1u64 << head_idx;
                }
            }

            if let Some(residency) = self.state.residency() {
                cmd.barrier_compute().map_err(map_err)?;
                let top_k_u32 = u32::try_from(top_k)
                    .map_err(|e| flm_common::Error::Config(format!("top_k u32: {e}")))?;
                let lut_stride = u32::try_from(residency.device_lut().stride())
                    .map_err(|e| flm_common::Error::Config(format!("lut_stride u32: {e}")))?;
                let spc = match self.state.slot_pool() {
                    Some(p) => u32::try_from(p.slots_per_chunk())
                        .map_err(|e| flm_common::Error::Config(format!("slots_per_chunk: {e}")))?,
                    None => 0,
                };
                let layer_u32 = u32::try_from(layer)
                    .map_err(|e| flm_common::Error::Config(format!("layer_idx u32: {e}")))?;
                let resolve_params = flm_ops::kernels::sampling::RouterResolveParams {
                    layer_idx: layer_u32,
                    top_k: top_k_u32,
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
                    Dispatch::linear(SINGLE_RESOLVE_WG),
                    &resolve_buffers,
                    bytemuck::bytes_of(&resolve_params),
                )
                .map_err(map_err)?;
                cmd.barrier_compute().map_err(map_err)?;
            }
        }

        self.record_moe_finish_inline(gpu, layer_idx, is_last)?;
        self.current_layer += 1;
        self.step = if is_last {
            DecodeStep::AwaitToken
        } else {
            DecodeStep::Record(LayerIdx::new(self.current_layer))
        };
        Ok(true)
    }

    fn ensure_replace_predictions_resident(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        pred_slice: &[u32],
    ) -> flm_common::Result<()> {
        let use_timeline = self.has_upload_timeline_gate();
        if use_timeline {
            if let Some(coord) = self.state.coordinator_mut() {
                let completed = coord.try_complete_all_prefetches().map_err(|err| {
                    flm_common::Error::Compute(format!("Replace prefetch poll failed: {err}"))
                })?;
                tracing::trace!(completed, "polled prefetches before Replace layer");
            }
        } else if let Some(coord) = self.state.coordinator_mut() {
            coord.complete_layer_prefetches(layer_idx).map_err(|err| {
                flm_common::Error::Compute(format!("Replace prefetch completion failed: {err}"))
            })?;
        }

        let has_missing = self
            .state
            .coordinator()
            .is_some_and(|c| c.has_missing_experts(layer_idx, pred_slice));
        if has_missing {
            let pending = begin_layer_residency_repairs(self.state, layer_idx, pred_slice)?;
            if use_timeline {
                if let Some(ref p) = pending {
                    self.stage_timeline_repair(layer_idx, pred_slice, p)?;
                }
            } else {
                complete_layer_residency_repairs(
                    self.model,
                    self.state,
                    layer_idx,
                    pred_slice,
                    pending.as_ref(),
                )?;
            }
            if let Some(coord) = self.state.coordinator_mut() {
                let mut exps = [flm_common::ExpertId::new(0); MAX_STACK_ROUTER_READBACK];
                let count = pred_slice.len().min(MAX_STACK_ROUTER_READBACK);
                for (dst, &id) in exps.iter_mut().zip(pred_slice.iter().take(count)) {
                    *dst = flm_common::ExpertId::new(id as usize);
                }
                if let Some(active) = exps.get(..count) {
                    coord.residency_mut().unpin_layer_experts(layer_idx, active);
                }
            }
        } else if let Some(coord) = self.state.coordinator_mut() {
            coord.record_device_lut_hits(layer_idx, pred_slice);
        }

        self.state
            .model_state
            .record_layer_topk(layer_idx.get(), pred_slice);
        self.routed_layers.insert(layer_idx.get())?;
        if let Some(residency) = self.state.residency() {
            gpu.sync_residency_lut(residency.device_lut())?;
        }
        Ok(())
    }

    /// Harvest in-stream `StreamMode::Replace` next-token head predictions and true teacher-router
    /// set-overlap telemetry once the single final token fence completes (`L188.B`, `L188.C`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn harvest_replace_token_outputs(
        &mut self,
        gpu: &GpuDecodeState,
    ) -> flm_common::Result<()> {
        let layers_mask = self.replace_layers_mask;
        let heads_mask = self.replace_head_predictions_mask;
        if layers_mask == 0 && heads_mask == 0 {
            return Ok(());
        }
        let Some(prerouter) = gpu.prerouter.as_ref() else {
            return Ok(());
        };
        let top_k = self.model.config.num_experts_per_tok;
        if top_k == 0 {
            return Ok(());
        }
        #[cfg(feature = "wgpu")]
        let host_mapped = prerouter.are_replace_outputs_host_mapped();
        let mut stack_teacher = [0u32; MAX_STACK_REPLACE_READBACK_WORDS];
        let mut stack_preds = [0u32; MAX_STACK_REPLACE_READBACK_WORDS];
        let mut vec_teacher = Vec::new();
        let mut vec_preds = Vec::new();
        #[cfg(feature = "wgpu")]
        let mut wgpu_coalesced = false;
        #[cfg(not(feature = "wgpu"))]
        let wgpu_coalesced = false;

        #[cfg(feature = "wgpu")]
        if !host_mapped
            && layers_mask != 0
            && heads_mask != 0
            && prerouter.teacher_topk_buf.len() <= MAX_STACK_REPLACE_READBACK_WORDS
            && prerouter.predictions().len() <= MAX_STACK_REPLACE_READBACK_WORDS
            && let (Some(t_wgpu), Some(p_wgpu)) = (
                prerouter
                    .teacher_topk_buf
                    .device_buffer()
                    .as_any()
                    .downcast_ref::<gpu_compute::wgpu::WgpuBuffer>(),
                prerouter
                    .predictions()
                    .device_buffer()
                    .as_any()
                    .downcast_ref::<gpu_compute::wgpu::WgpuBuffer>(),
            )
            && let (Some(t_dst), Some(p_dst)) = (
                stack_teacher.get_mut(..prerouter.teacher_topk_buf.len()),
                stack_preds.get_mut(..prerouter.predictions().len()),
            )
        {
            match t_wgpu.read_pair_bytes(
                0,
                bytemuck::cast_slice_mut(t_dst),
                p_wgpu,
                0,
                bytemuck::cast_slice_mut(p_dst),
            ) {
                Ok(()) => wgpu_coalesced = true,
                Err(err) => {
                    tracing::debug!(error = %err, "wgpu coalesced Replace output readback fell back");
                }
            }
        }

        if layers_mask != 0 {
            let t_len = if wgpu_coalesced {
                prerouter.teacher_topk_buf.len()
            } else {
                read_typed_words_into_stack_or_vec(
                    self.model,
                    &prerouter.teacher_topk_buf,
                    &mut stack_teacher,
                    &mut vec_teacher,
                )?
            };
            let teacher_words = stack_teacher.get(..t_len).unwrap_or(vec_teacher.as_slice());
            for (layer, row) in teacher_words.chunks_exact(top_k).enumerate() {
                if layer < HEAD_BITMASK_BITS
                    && (layers_mask & (1u64 << layer)) != 0
                    && row
                        .iter()
                        .all(|&id| (id as usize) < self.model.config.num_experts)
                {
                    record_prerouter_layer_overlap(
                        self.model,
                        self.state,
                        LayerIdx::new(layer),
                        row,
                    );
                }
            }
        }
        if heads_mask != 0 {
            let p_len = if wgpu_coalesced {
                prerouter.predictions().len()
            } else {
                read_typed_words_into_stack_or_vec(
                    self.model,
                    prerouter.predictions(),
                    &mut stack_preds,
                    &mut vec_preds,
                )?
            };
            let pred_words = stack_preds.get(..p_len).unwrap_or(vec_preds.as_slice());
            for (head_idx, (&owner, row)) in prerouter
                .owner_layers()
                .iter()
                .zip(pred_words.chunks_exact(top_k))
                .enumerate()
            {
                if head_idx < HEAD_BITMASK_BITS && (heads_mask & (1u64 << head_idx)) != 0 {
                    let consumer = owner.saturating_add(CONSUMER_OWNER_OFFSET);
                    let entry = self
                        .state
                        .next_predicted_experts
                        .entry(consumer)
                        .or_default();
                    entry.clear();
                    entry.extend(row.iter().map(|&id| id as usize));
                }
            }
        }
        Ok(())
    }
}
