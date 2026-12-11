//! Recording and routing resolution passes for the decode state machine.

use std::sync::Arc;

use flm_common::{LayerIdx, MlpKind};

use crate::{
    decode::helpers::{
        MAX_STACK_ROUTER_READBACK, forward_params, map_compute_error,
        trigger_lookahead_prefetch_with_model,
    },
    state::GpuDecodeState,
    state_machine::{machine::DecodeStateMachine, step::DecodeStep},
};

/// Execution tier for model decoding (`L89.B.2`, `L89.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecodeExecTier {
    /// Full GPU execution tier where all layers, `RMSNorm`, LM head, and sampling run on GPU in a single submission.
    FullGpu,
    /// Hybrid execution tier where attention runs on GPU and MoE runs on CPU.
    HybridGpuAttentionCpuMoe,
    /// Pure CPU fallback execution tier.
    CpuFallback,
}

pub mod token_ring;
pub use token_ring::{DEFAULT_AUTONOMOUS_RING_STEPS, DeviceTokenRing};
pub mod verify_window;
mod verify_window_plan;
pub use verify_window::{
    MAX_WINDOW_MOE_LAYERS, SUMMARY_WORDS_PER_MOE_LAYER, VerifyLayerWindow,
    is_replay_idempotent_attention, plan_verify_layer_windows,
};
pub(crate) mod kda_snapshot;
mod moe_finish;
mod prerecord;
pub(crate) mod replace;
pub(crate) mod routing;

pub(crate) use prerecord::prerecord_state_fingerprints;
use prerecord::{copy_prev_token_topk_if_prerouter, record_soft_miss_layer_summary};

pub(crate) struct RemappedRouting {
    pub(crate) routed_experts: [flm_common::ExpertId; MAX_STACK_ROUTER_READBACK],
    pub(crate) expert_count: usize,
    pub(crate) mapped_slots: [u32; MAX_STACK_ROUTER_READBACK],
    pub(crate) slot_count: usize,
}

impl DecodeStateMachine<'_> {
    fn can_skip_prefill_intermediate_wait(&self, gpu: &GpuDecodeState) -> flm_common::Result<bool> {
        if !self.output.is_prefill_intermediate() {
            return Ok(false);
        }
        if self.model.context.backend_kind() != gpu_compute::BackendKind::Wgpu
            || self.model.context.caps().mailbox_support
                != gpu_compute::MailboxSupport::FenceFallback
        {
            return Ok(false);
        }
        if self.profiler.is_some()
            || self.pending_unpin_stack.is_some()
            || self
                .cmd_stream
                .as_ref()
                .is_some_and(|cmd| cmd.retained_transient_buffer_count() > 0)
        {
            return Ok(false);
        }
        if self.has_unrecorded_moe_layers()? {
            return Ok(false);
        }
        let is_soft_miss = self
            .state
            .coordinator()
            .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss);
        if is_soft_miss {
            return Ok(false);
        }
        let has_cascade = self.cascade_layer0_recorded
            && self.cascade_recorded_mask != 0
            && !self.model.has_prerouter()
            && self.state.coordinator.is_some()
            && !self.state.is_resident_mode_fully_resident()
            && gpu.residual_gate_cascade.is_some();
        Ok(!has_cascade)
    }

    pub(super) fn finish_recorded_token(&mut self, gpu: &GpuDecodeState) -> flm_common::Result<()> {
        if self.can_skip_prefill_intermediate_wait(gpu)? {
            self.flush_pending_unpin();
            if self.model.hidden_clip.is_some() {
                gpu.clip_counter_buf
                    .write(&crate::state::CLIP_COUNTER_INIT)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
            if let Some(cmd) = self.cmd_stream.as_mut() {
                crate::decode::helpers::mark_cmd_stream_idle(cmd);
            }
            self.advance_session_after_finalize()?;
            self.state.last_stage_profile = Some(self.stage_profile());
            self.state
                .decode_telemetry
                .update_in_place(flm_stream::DecodeTelemetry {
                    step: self.state.step,
                    per_layer_waits: self.per_layer_waits,
                    layer_miss_mask: self.layer_miss_mask,
                    submissions: self.submissions.max(1),
                });
            return Ok(());
        }
        self.step = DecodeStep::AwaitToken;
        Ok(())
    }

    /// Returns the active execution tier for this token decode step (`L89.B.2`, `L103.B.1`).
    #[must_use]
    pub fn exec_tier(&self) -> DecodeExecTier {
        let is_soft_miss_single_submit = self
            .state
            .coordinator()
            .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss)
            && self.per_layer_waits == 0;
        if self.is_cpu_fallback {
            DecodeExecTier::CpuFallback
        } else if !is_soft_miss_single_submit
            && (self.state.is_streaming_active() || self.per_layer_waits > 0)
        {
            DecodeExecTier::HybridGpuAttentionCpuMoe
        } else {
            DecodeExecTier::FullGpu
        }
    }

    /// Returns the number of queue submissions issued for this token step (`L89.B.2`).
    #[must_use]
    pub const fn queue_submissions_per_token(&self) -> u32 {
        self.submissions
    }

    /// Record dense layer forward execution dispatches.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on command recording or GPU submission failure.
    pub fn record_dense_layer(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<()> {
        if self.current_layer == 0
            && layer_idx.get() == 0
            && gpu.residual_gate_cascade.is_none()
            && self.gtt_max_layers_per_submit.is_none()
            && self
                .model
                .layers
                .iter()
                .all(|l| matches!(l.mlp, flm_model::model::MlpModule::Dense(_)))
        {
            let include_head = !self.output.is_prefill_intermediate();
            {
                let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                    flm_common::Error::Compute("Missing CommandStream".to_owned())
                })?;
                let mut params = forward_params(
                    gpu,
                    &self.state.model_state,
                    self.model.hidden_clip,
                    None,
                    self.profiler.as_ref(),
                );
                params.out_token_id = None;
                self.model
                    .record_all_dense_layers(cmd, &params, include_head)?;
            }
            if include_head {
                self.record_inline_gpu_sampling(gpu)?;
            }
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in record_dense_layer".to_owned(),
                )
            })?;
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
            self.gtt_layers_since_submit = 0;
            self.current_layer = self.model.layers.len();
            return self.finish_recorded_token(gpu);
        }

        self.maybe_restore_verify_window_checkpoint_at(gpu, layer_idx)?;
        let is_last = self.current_layer + 1 >= self.model.layers.len();
        if layer_idx.get() == 0 {
            self.maybe_promote_replace_routing(gpu)?;
        }
        {
            let cmd = self
                .cmd_stream
                .as_mut()
                .ok_or_else(|| flm_common::Error::Compute("Missing CommandStream".to_owned()))?;
            let params = forward_params(
                gpu,
                &self.state.model_state,
                self.model.hidden_clip,
                None,
                self.profiler.as_ref(),
            );
            self.model.record_layer_dense(cmd, &params, layer_idx)?;
            if is_last {
                copy_prev_token_topk_if_prerouter(self.model, cmd, gpu)?;
                if !self.output.is_prefill_intermediate() {
                    Self::record_head_for_inline_sampling(
                        self.model,
                        &self.state.model_state,
                        self.profiler.as_ref(),
                        cmd,
                        gpu,
                    )?;
                }
            }
            if !is_last
                && !self.model.has_prerouter()
                && (layer_idx.get() == 0 || (layer_idx.get() == 3 && self.cascade_layer0_recorded))
                && let Some(cascade) = &gpu.residual_gate_cascade
            {
                let range = if layer_idx.get() == 0 { 1..=3 } else { 4..=7 };
                for target_layer in range.clone() {
                    self.cascade_recorded_mask |= 1u16 << target_layer;
                }
                if layer_idx.get() == 0 {
                    self.cascade_layer0_recorded = true;
                }
                let lookahead_tickets =
                    cascade.record_and_submit_lookahead(cmd, &gpu.h_buf, self.state, range)?;
                tracing::trace!(
                    tickets = lookahead_tickets,
                    "submitted residual gate cascade lookahead"
                );
            }
        }
        if is_last {
            if !self.output.is_prefill_intermediate() {
                self.record_inline_gpu_sampling(gpu)?;
            }
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in record_dense_layer".to_owned(),
                )
            })?;
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
            self.gtt_layers_since_submit = 0;
        } else {
            self.maybe_flush_discrete_gtt_slice(false)?;
        }
        self.current_layer += 1;
        if is_last {
            return self.finish_recorded_token(gpu);
        }
        self.step = DecodeStep::Record(LayerIdx::new(self.current_layer));
        Ok(())
    }

    pub(crate) fn is_layer_window_bindable(&self, layer_idx: LayerIdx) -> bool {
        is_state_layer_window_bindable(self.state, layer_idx)
    }

    fn prepare_moe_router_residency(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
        is_soft_miss_mode: bool,
        bypass_per_layer_wait: bool,
    ) -> flm_common::Result<()> {
        let is_first_moe_layer = self.routed_layers.is_empty();
        if is_soft_miss_mode
            && is_first_moe_layer
            && let Some(coord) = self.state.coordinator_mut()
            && coord.io_pool().is_none()
        {
            coord.complete_all_soft_miss_repairs().map_err(|err| {
                flm_common::Error::Compute(format!(
                    "SoftMiss background repair completion failed: {err}"
                ))
            })?;
        }
        if !bypass_per_layer_wait {
            if self.has_upload_timeline_gate() {
                if is_first_moe_layer && let Some(coord) = self.state.coordinator_mut() {
                    let completed = coord.try_complete_all_prefetches().map_err(|err| {
                        flm_common::Error::Compute(format!(
                            "Layer prefetch non-blocking poll failed: {err}"
                        ))
                    })?;
                    tracing::trace!(
                        completed,
                        "Retired timeline-gated prefetches at first MoE layer"
                    );
                }
            } else if let Some(coord) = self.state.coordinator_mut() {
                coord.complete_layer_prefetches(layer_idx).map_err(|err| {
                    flm_common::Error::Compute(format!("Layer prefetch completion failed: {err}"))
                })?;
            }
        }
        if let Some(residency) = self.state.residency()
            && (!bypass_per_layer_wait || is_first_moe_layer)
        {
            gpu.sync_residency_lut(residency.device_lut())?;
        }
        if !bypass_per_layer_wait {
            const ROUTER_MASKS_RESET_SENTINEL: [u32; 4] = [u32::MAX; 4];
            gpu.router_masks_buf
                .write(&ROUTER_MASKS_RESET_SENTINEL)
                .map_err(|err| map_compute_error(self.model, &err))?;
        }
        Ok(())
    }

    /// Record `MoE` router dispatches and either resolve on-device via `DeviceResidencyLut` (`miss_mask == 0`
    /// zero-wait path, `StreamMode::SoftMiss` single-submit path `L103.B.1`) or submit asynchronously for cold-miss repair.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on command recording or GPU submission failure.
    pub fn record_moe_router(
        &mut self,
        gpu: &GpuDecodeState,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<()> {
        if layer_idx.get() == 0 {
            self.maybe_promote_replace_routing(gpu)?;
        }
        let mode = self
            .state
            .coordinator()
            .map(flm_stream::PrefetchCoordinator::mode);
        if self.gtt_max_layers_per_submit.is_none()
            && mode == Some(flm_stream::StreamMode::Replace)
            && self.try_record_replace_consumer_moe_layer(gpu, layer_idx)?
        {
            return Ok(());
        }
        if self.gtt_max_layers_per_submit.is_none()
            && mode == Some(flm_stream::StreamMode::Verify)
            && self.try_record_windowed_verify_moe_layer(gpu, layer_idx)?
        {
            return Ok(());
        }
        let is_soft_miss_mode = mode == Some(flm_stream::StreamMode::SoftMiss);
        let is_verify_mode = mode == Some(flm_stream::StreamMode::Verify);
        let layer_hit_guaranteed = self.state.is_layer_hit_guaranteed(self.model, layer_idx);
        let static_non_streaming = !self.state.is_streaming_active();
        let bypass_per_layer_wait =
            static_non_streaming || layer_hit_guaranteed || is_soft_miss_mode;
        self.prepare_moe_router_residency(
            gpu,
            layer_idx,
            is_soft_miss_mode,
            bypass_per_layer_wait,
        )?;
        let is_last = self.current_layer + 1 >= self.model.layers.len();
        {
            let model = self.model;
            let map_err = |err| map_compute_error(model, &err);
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in record_moe_router".into(),
                )
            })?;
            if is_verify_mode && matches!(layer_idx.get(), 1 | 8 | 16) {
                let h_bytes = (gpu.h_buf.len() * size_of::<f32>()) as u64;
                cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
                    .map_err(map_err)?;
                cmd.copy_buffer_offsets(&gpu.h_buf, 0, &gpu.h_a_checkpoint_buf, 0, h_bytes)
                    .map_err(map_err)?;
                cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
                    .map_err(map_err)?;
            }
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
            let top_k_usize = model.config.num_experts_per_tok;
            crate::state_machine::routing_history::record_routed_topk_history_copy(
                model, cmd, gpu, layer_idx,
            )?;
            let prerouter_enabled = self
                .state
                .coordinator()
                .is_none_or(|c| c.strategy() != flm_stream::MoePrefetchStrategy::Disabled);
            if !bypass_per_layer_wait
                && prerouter_enabled
                && let Some(prerouter) = &gpu.prerouter
            {
                prerouter.bind_live_topk_history(
                    cmd,
                    &gpu.moe_topk_idx,
                    &gpu.prev_token_topk_idx,
                )?;
                cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
                    .map_err(map_err)?;
                let m_in_buf = model.layer_m_in_buffer(&gpu.arena, Some(&gpu.scratch_regions))?;
                let pred_off = u64::try_from(top_k_usize.saturating_mul(size_of::<u32>()))
                    .map_err(|e| {
                        flm_common::Error::InvalidShape(format!("prediction offset: {e}"))
                    })?;
                prerouter.record_single_head(
                    cmd,
                    &gpu.kernels,
                    layer_idx.get(),
                    &m_in_buf,
                    &gpu.router.indices,
                    (&gpu.router.indices, pred_off),
                )?;
            }
            if let Some(residency) = self.state.residency() {
                cmd.barrier_compute().map_err(map_err)?;
                let top_k = u32::try_from(self.model.config.num_experts_per_tok)
                    .map_err(|e| flm_common::Error::Config(format!("num_experts_per_tok: {e}")))?;
                let lut_stride = u32::try_from(residency.device_lut().stride())
                    .map_err(|e| flm_common::Error::Config(format!("lut_stride: {e}")))?;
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
                let layer_u32 = u32::try_from(layer_idx.get())
                    .map_err(|e| flm_common::Error::Config(format!("layer_idx: {e}")))?;
                let resolve_top_k = if is_soft_miss_mode {
                    top_k | flm_ops::kernels::sampling::ROUTER_RESOLVE_SOFT_MISS_BIT
                } else {
                    top_k
                };
                let resolve_params = flm_ops::kernels::sampling::RouterResolveParams {
                    layer_idx: layer_u32,
                    top_k: resolve_top_k,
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
                cmd.barrier_compute()
                    .map_err(|err| map_compute_error(self.model, &err))?;
                if is_soft_miss_mode {
                    record_soft_miss_layer_summary(self.model, cmd, gpu, layer_idx, top_k_usize)?;
                }
                if !bypass_per_layer_wait {
                    cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Host)
                        .map_err(|err| map_compute_error(self.model, &err))?;
                }
            } else if !bypass_per_layer_wait && gpu.prerouter.is_some() {
                cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Host)
                    .map_err(|err| map_compute_error(self.model, &err))?;
            }
            if !bypass_per_layer_wait {
                // L183.C: Dispatch the shared expert (`m_in -> mlp_out`) before submitting the
                // router command buffer so GPU shared-expert execution overlaps host routing
                // readback and residency resolution without touching router outputs or `m_in`.
                model.record_layer_shared_expert(cmd, &params_router, layer_idx)?;
                self.router_shared_overlapped = true;
                Self::submit_cmd_stream_ordered(self.model, cmd)?;
                self.submissions = self.submissions.saturating_add(1);
                self.gtt_layers_since_submit = 0;
            }
        }
        if bypass_per_layer_wait {
            self.record_moe_finish_inline(gpu, layer_idx, is_last)?;
            if !is_last
                && !self.model.has_prerouter()
                && (layer_idx.get() == 0 || (layer_idx.get() == 3 && self.cascade_layer0_recorded))
                && let Some(cascade) = &gpu.residual_gate_cascade
                && let Some(cmd) = self.cmd_stream.as_mut()
            {
                let range = if layer_idx.get() == 0 { 1..=3 } else { 4..=7 };
                for target_layer in range.clone() {
                    self.cascade_recorded_mask |= 1u16 << target_layer;
                }
                if layer_idx.get() == 0 {
                    self.cascade_layer0_recorded = true;
                }
                let lookahead_tickets =
                    cascade.record_and_submit_lookahead(cmd, &gpu.h_buf, self.state, range)?;
                tracing::trace!(
                    tickets = lookahead_tickets,
                    "submitted residual gate cascade lookahead"
                );
            }
            self.maybe_flush_discrete_gtt_slice(is_last)?;
            self.current_layer += 1;
            if is_last {
                return self.finish_recorded_token(gpu);
            }
            self.step = DecodeStep::Record(LayerIdx::new(self.current_layer));
            return Ok(());
        }
        self.step = DecodeStep::AwaitRouting(layer_idx);
        Ok(())
    }

    fn advance_non_streaming_full_forward(
        &mut self,
        gpu: &Arc<GpuDecodeState>,
    ) -> flm_common::Result<()> {
        if !self.cmd_is_prerecorded {
            if self.gtt_max_layers_per_submit.is_some() {
                let num_layers = self.model.layers.len();
                for l in 0..num_layers {
                    let is_last = l + 1 >= num_layers;
                    {
                        let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                            flm_common::Error::Compute(
                                "Missing owned CommandStream in advance_record".to_owned(),
                            )
                        })?;
                        let params = forward_params(
                            gpu,
                            &self.state.model_state,
                            self.model.hidden_clip,
                            None,
                            self.profiler.as_ref(),
                        );
                        let routing_sink = flm_model::model::record::RoutingHistorySink {
                            buffer: &gpu.moe_topk_idx,
                            row_stride: self.model.config.num_experts_per_tok,
                        };
                        self.model.record_layer_with_routing_history(
                            cmd,
                            &params,
                            LayerIdx::new(l),
                            routing_sink,
                        )?;
                        if is_last && !self.output.is_prefill_intermediate() {
                            Self::record_head_for_inline_sampling(
                                self.model,
                                &self.state.model_state,
                                self.profiler.as_ref(),
                                cmd,
                                gpu,
                            )?;
                        }
                    }
                    if !is_last {
                        self.maybe_flush_discrete_gtt_slice(false)?;
                    }
                }
            } else {
                let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                    flm_common::Error::Compute(
                        "Missing owned CommandStream in advance_record".to_owned(),
                    )
                })?;
                let params = forward_params(
                    gpu,
                    &self.state.model_state,
                    self.model.hidden_clip,
                    None,
                    self.profiler.as_ref(),
                );
                let routing_sink = flm_model::model::record::RoutingHistorySink {
                    buffer: &gpu.moe_topk_idx,
                    row_stride: self.model.config.num_experts_per_tok,
                };
                if self.output.is_prefill_intermediate() {
                    for l in 0..self.model.layers.len() {
                        self.model.record_layer_with_routing_history(
                            cmd,
                            &params,
                            LayerIdx::new(l),
                            routing_sink,
                        )?;
                    }
                } else {
                    self.model
                        .record_forward_with_routing_history(cmd, &params, routing_sink)?;
                }
            }
            if !self.output.is_prefill_intermediate() {
                self.record_inline_gpu_sampling(gpu)?;
            }
            {
                let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                    flm_common::Error::Compute(
                        "Missing owned CommandStream in advance_record".to_owned(),
                    )
                })?;
                copy_prev_token_topk_if_prerouter(self.model, cmd, gpu)?;
            }
        }
        {
            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                flm_common::Error::Compute(
                    "Missing owned CommandStream in advance_record".to_owned(),
                )
            })?;
            Self::submit_cmd_stream_ordered(self.model, cmd)?;
            self.submissions = self.submissions.saturating_add(1);
            self.gtt_layers_since_submit = 0;
        }
        self.try_prerecord_next_step(gpu);
        self.current_layer = self.model.layers.len();
        self.finish_recorded_token(gpu)
    }

    /// Advance the state machine through the next layer recording step.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on command recording or GPU submission failure.
    pub fn advance_record(&mut self) -> flm_common::Result<()> {
        if self.is_cpu_fallback || self.is_done() {
            return Ok(());
        }
        crate::decode::stage_profile::timed(
            crate::decode::stage_profile::DecodeStage::RecordLayer,
            || {
                let Some(gpu) = self.gpu.as_ref().map(Arc::clone) else {
                    return Ok(());
                };
                if self.current_layer == 0
                    && !self.state.is_streaming_active()
                    && (self.gtt_max_layers_per_submit.is_none() || self.model.gemma4_ext.is_some())
                {
                    return self.advance_non_streaming_full_forward(&gpu);
                }
                if self.current_layer >= self.model.layers.len() {
                    if !self.output.is_prefill_intermediate() {
                        {
                            let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                                flm_common::Error::Compute(
                                    "Missing owned CommandStream in advance_record".to_owned(),
                                )
                            })?;
                            Self::record_head_for_inline_sampling(
                                self.model,
                                &self.state.model_state,
                                self.profiler.as_ref(),
                                cmd,
                                &gpu,
                            )?;
                        }
                        self.record_inline_gpu_sampling(&gpu)?;
                    }
                    {
                        let cmd = self.cmd_stream.as_mut().ok_or_else(|| {
                            flm_common::Error::Compute(
                                "Missing owned CommandStream in advance_record".to_owned(),
                            )
                        })?;
                        copy_prev_token_topk_if_prerouter(self.model, cmd, &gpu)?;
                        Self::submit_cmd_stream_ordered(self.model, cmd)?;
                        self.submissions = self.submissions.saturating_add(1);
                        self.gtt_layers_since_submit = 0;
                    }
                    return self.finish_recorded_token(&gpu);
                }
                let l = self.current_layer;
                let layer_idx = LayerIdx::new(l);
                if l == 0 && !self.output.is_prefill_intermediate() {
                    let reclaimed_vram = crate::state::reclaim_idle_prefill_vram_if_oversubscribed(
                        self.model, self.state,
                    );
                    if reclaimed_vram {
                        tracing::trace!("Reclaimed oversubscribed prefill VRAM at decode layer 0");
                    }
                    let upfront_replace_prefetches =
                        self.prefetch_replace_consumer_layers_at_token_start()?;
                    if upfront_replace_prefetches > 0 {
                        tracing::trace!(
                            upfront_replace_prefetches,
                            "Queued upfront Replace consumer-layer prefetches at layer 0"
                        );
                    }
                }
                let is_soft_miss_mode = self
                    .state
                    .coordinator()
                    .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss);
                if self.has_upload_timeline_gate() {
                    if l == 0
                        && !is_soft_miss_mode
                        && let Some(coord) = self.state.coordinator_mut()
                    {
                        let completed = coord.try_complete_all_prefetches().map_err(|e| {
                            flm_common::Error::Compute(format!("Layer prefetch poll failed: {e}"))
                        })?;
                        tracing::trace!(completed, "Retired timeline-gated prefetches at layer 0");
                    }
                } else if is_soft_miss_mode {
                    if l == 0
                        && let Some(coord) = self.state.coordinator_mut()
                        && coord.io_pool().is_none()
                    {
                        let completed = coord.complete_all_soft_miss_repairs().map_err(|e| {
                            flm_common::Error::Compute(format!("SoftMiss complete failed: {e}"))
                        })?;
                        tracing::trace!(completed, "Retired soft-miss repairs at layer 0");
                    }
                } else {
                    self.state.complete_layer_prefetches(layer_idx)?;
                }
                if !is_soft_miss_mode
                    && !self.has_upload_timeline_gate()
                    && let Some(coord) = self.state.coordinator.as_ref()
                {
                    let depth = coord.prefetch_depth();
                    for offset in 1..=depth {
                        let consumer = l + offset;
                        if consumer < self.model.layers.len()
                            && self.state.in_token_lookahead_pending(self.model, consumer)
                        {
                            trigger_lookahead_prefetch_with_model(
                                Some(self.model),
                                self.state,
                                consumer,
                            )?;
                        }
                    }
                }
                let plan = self.model.plans.get(l).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!("Missing plan for layer {l}"))
                })?;
                match plan.mlp {
                    MlpKind::Dense => self.record_dense_layer(&gpu, layer_idx),
                    MlpKind::Moe => self.record_moe_router(&gpu, layer_idx),
                }
            },
        )
    }
}

pub(crate) use super::slots::{
    ScopedSlotWindowSlices, harvest_soft_miss_routing_summary_words_and_promote,
    is_state_layer_window_bindable,
};
pub use super::slots::{
    evaluate_verify_window_miss_mask, harvest_soft_miss_routing_summary_and_promote,
};
