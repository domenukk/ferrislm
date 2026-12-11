//! Prerecorded next-step command buffer helpers, head recording, and routing summary transfers
//! for [`DecodeStateMachine`].

use std::sync::Arc;

use flm_common::{LayerIdx, MlpKind};

use crate::{
    decode::helpers::{MAX_STACK_ROUTER_READBACK, forward_params, map_compute_error},
    state::GpuDecodeState,
    state_machine::machine::DecodeStateMachine,
};

pub(super) fn record_soft_miss_layer_summary(
    model: &flm_model::model::Model,
    cmd: &mut gpu_compute::CommandStream,
    gpu: &GpuDecodeState,
    layer_idx: LayerIdx,
    top_k_usize: usize,
) -> flm_common::Result<()> {
    let moe_idx = model
        .plans
        .iter()
        .take(layer_idx.get())
        .filter(|p| matches!(p.mlp, MlpKind::Moe))
        .count();
    let summary_layer_cap = gpu
        .token_routing_summary_buf
        .len()
        .saturating_sub(1)
        .div_euclid(9);
    if moe_idx >= summary_layer_cap {
        return Ok(());
    }
    let summary_off = u64::try_from(4usize.saturating_add(moe_idx.saturating_mul(36)))
        .map_err(|e| flm_common::Error::InvalidShape(format!("summary offset: {e}")))?;
    let copy_k_bytes = u64::try_from(top_k_usize.min(8).saturating_mul(size_of::<u32>()))
        .map_err(|e| flm_common::Error::InvalidShape(format!("summary top_k bytes: {e}")))?;
    let summary_buf = &gpu.token_routing_summary_buf;
    cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
        .map_err(|err| map_compute_error(model, &err))?;
    cmd.copy_buffer_offsets(&gpu.router_masks_buf, 0, summary_buf, summary_off, 4)
        .map_err(|err| map_compute_error(model, &err))?;
    if copy_k_bytes > 0 {
        cmd.copy_buffer_offsets(
            &gpu.router.indices,
            0,
            summary_buf,
            summary_off + 4,
            copy_k_bytes,
        )
        .map_err(|err| map_compute_error(model, &err))?;
    }
    cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
        .map_err(|err| map_compute_error(model, &err))
}

pub(super) fn sync_canonical_router_indices(
    model: &flm_model::model::Model,
    model_state: &flm_model::model::ModelState,
    gpu: &GpuDecodeState,
    layer_idx: LayerIdx,
) -> flm_common::Result<()> {
    let Some(canonical_topk) = model_state
        .prev_topk
        .get(layer_idx.get())
        .and_then(Option::as_deref)
    else {
        return Ok(());
    };
    let count = canonical_topk.len().min(MAX_STACK_ROUTER_READBACK);
    let mut stack_exp = [0u32; MAX_STACK_ROUTER_READBACK];
    for (dst, &exp) in stack_exp.iter_mut().zip(canonical_topk.iter().take(count)) {
        *dst = u32::try_from(exp)
            .map_err(|e| flm_common::Error::InvalidShape(format!("expert id u32 overflow: {e}")))?;
    }
    if let Some(exp_slice) = stack_exp.get(..count)
        && !exp_slice.is_empty()
    {
        gpu.router
            .indices
            .write(exp_slice)
            .map_err(|err| map_compute_error(model, &err))?;
    }
    Ok(())
}

pub(super) fn copy_prev_token_topk_if_prerouter(
    model: &flm_model::model::Model,
    cmd: &mut gpu_compute::CommandStream,
    gpu: &GpuDecodeState,
) -> flm_common::Result<()> {
    if gpu.prerouter.is_some() {
        let copy_words = gpu.moe_topk_idx.len().min(gpu.prev_token_topk_idx.len());
        if copy_words > 0 {
            let copy_bytes = (copy_words.saturating_mul(size_of::<u32>())) as u64;
            cmd.barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
                .map_err(|err| map_compute_error(model, &err))?;
            cmd.copy_buffer(&gpu.moe_topk_idx, &gpu.prev_token_topk_idx, copy_bytes)
                .map_err(|err| map_compute_error(model, &err))?;
            cmd.barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
                .map_err(|err| map_compute_error(model, &err))?;
        }
    }
    Ok(())
}

pub(crate) fn prerecord_state_fingerprints(
    model_state: &flm_model::model::ModelState,
    gpu: &Arc<GpuDecodeState>,
) -> (u64, u64) {
    let mut len_fp = 0x9E37_79B9_7F4A_7C15_u64;
    let mut buf_fp = Arc::as_ptr(gpu) as u64;
    for layer in &model_state.layers {
        if let flm_model::model::LayerState::Gqa(cache) = layer {
            len_fp = len_fp
                .rotate_left(7)
                .wrapping_add(cache.len as u64)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let ptr = cache
                .device_buffer
                .as_ref()
                .map_or(0u64, |b| Arc::as_ptr(b) as u64);
            buf_fp = buf_fp
                .rotate_left(11)
                .wrapping_add(ptr)
                .wrapping_mul(0x94D0_49BB_1331_11EB);
        }
    }
    (len_fp, buf_fp)
}

struct GqaLenBumpGuard<'s>(&'s mut flm_model::model::ModelState);

impl<'s> GqaLenBumpGuard<'s> {
    fn bump(state: &'s mut flm_model::model::ModelState) -> Self {
        for layer in &mut state.layers {
            if let flm_model::model::LayerState::Gqa(cache) = layer {
                cache.len = cache.len.saturating_add(1);
            }
        }
        Self(state)
    }
}

impl Drop for GqaLenBumpGuard<'_> {
    fn drop(&mut self) {
        for layer in &mut self.0.layers {
            if let flm_model::model::LayerState::Gqa(cache) = layer {
                cache.len = cache.len.saturating_sub(1);
            }
        }
    }
}

impl DecodeStateMachine<'_> {
    /// Returns `true` when this decode step is eligible for single-submission
    /// pre-recorded full-GPU execution (disabled under discrete GTT slicing,
    /// streaming MoE, oracle/profiling modes, or quantized KV caches).
    #[must_use]
    pub fn can_prerecord_full_gpu(&self, gpu: &GpuDecodeState) -> bool {
        self.gtt_max_layers_per_submit.is_none()
            && !self.state.is_streaming_active()
            && self.state.oracle.is_none()
            && !self.output.is_prefill_intermediate()
            && self.profiler.is_none()
            && !flm_model::model::record::is_poisoning_enabled()
            && !self.state.model_state.layers.iter().any(|l| {
                matches!(
                    l,
                    flm_model::model::LayerState::Gqa(c)
                        if matches!(
                            c.gqa_precision,
                            flm_model::modules::gqa::cache::GqaKvPrecision::Q8_0
                                | flm_model::modules::gqa::cache::GqaKvPrecision::Q4_0
                                | flm_model::modules::gqa::cache::GqaKvPrecision::Iq4Nl
                                | flm_model::modules::gqa::cache::GqaKvPrecision::WhtKv4
                        )
                )
            })
            && !self
                .model
                .layers
                .iter()
                .any(|l| matches!(l.attention, flm_model::model::AttentionModule::Mla(_)))
            && crate::sampling::InlineSamplingPlan::for_gpu(gpu).is_ok_and(|plan| {
                plan.repetition_penalty.is_none()
                    && matches!(
                        plan.sampler,
                        crate::sampling::InlineSampler::DeviceArgmax
                            | crate::sampling::InlineSampler::HostChain(_)
                    )
            })
    }

    pub(super) fn try_prerecord_next_step(&mut self, gpu: &Arc<GpuDecodeState>) {
        if !self.can_prerecord_full_gpu(gpu) {
            return;
        }
        let max_pos = self.model.config.max_position_embeddings;
        let next_step = self.state.step.saturating_add(1);
        if max_pos > 0 && next_step >= max_pos {
            return;
        }
        for layer in &self.state.model_state.layers {
            if let flm_model::model::LayerState::Gqa(cache) = layer
                && (cache.device_buffer.is_none()
                    || cache.len.saturating_add(2) > cache.max_seq_len)
            {
                return;
            }
        }
        let vocab_size = match u32::try_from(self.model.config.vocab_size) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "vocab_size overflow prevented prerecord");
                return;
            }
        };
        let Some(cmd_sec) = self.cmd_secondary.as_mut() else {
            return;
        };
        if let Err(err) = cmd_sec.reset() {
            tracing::debug!(error = %err, "cmd_secondary reset failed during prerecord");
            return;
        }
        if let Err(err) =
            crate::state_machine::machine::record_gpu_embed_gather(self.model, gpu, cmd_sec)
        {
            tracing::debug!(error = %err, "prerecord embed_gather skipped");
            if let Err(reset_err) = cmd_sec.reset() {
                tracing::debug!(error = %reset_err, "cmd_secondary reset failed after prerecord embed error");
            }
            return;
        }
        let guard = GqaLenBumpGuard::bump(&mut self.state.model_state);
        let (len_fp, buf_fp) = prerecord_state_fingerprints(guard.0, gpu);
        let record_res = (|| -> flm_common::Result<()> {
            let mut params = forward_params(gpu, guard.0, self.model.hidden_clip, None, None);
            params.out_token_id = None;
            let routing_sink = flm_model::model::record::RoutingHistorySink {
                buffer: &gpu.moe_topk_idx,
                row_stride: self.model.config.num_experts_per_tok,
            };
            self.model
                .record_forward_with_routing_history(cmd_sec, &params, routing_sink)?;
            let sample_params = flm_ops::kernels::sampling::SampleReduceParams {
                num_candidates: vocab_size,
                temperature: 0.0,
                random_u: 0.0,
                ring_slot: 0,
            };
            self.model.record_sample_reduce(
                cmd_sec,
                &params,
                &flm_model::model::record::SampleReduceBindings {
                    kernel: gpu.kernels.sample_reduce.as_ref(),
                    candidate_logits: &gpu.out_logits_buf,
                    candidate_indices: params.weights.zero_index(),
                    readback_ring_tokens: &gpu.out_token_id_buf,
                    device_token_state: &gpu.device_token_state_buf,
                    sample_params: &sample_params,
                },
            )?;
            copy_prev_token_topk_if_prerouter(self.model, cmd_sec, gpu)
        })();
        drop(guard);
        match record_res {
            Ok(()) => {
                self.state.prerecorded_decode_step = Some((next_step, len_fp, buf_fp));
            }
            Err(err) => {
                tracing::debug!(error = %err, "prerecord next decode step skipped");
                if let Err(reset_err) = cmd_sec.reset() {
                    tracing::debug!(error = %reset_err, "cmd_secondary reset failed after prerecord error");
                }
            }
        }
    }

    pub(super) fn record_head_for_inline_sampling(
        model: &flm_model::model::Model,
        model_state: &flm_model::model::ModelState,
        profiler: Option<&flm_model::model::DecodeProfiler>,
        cmd: &mut gpu_compute::CommandStream,
        gpu: &GpuDecodeState,
    ) -> flm_common::Result<()> {
        let mut params_head = forward_params(gpu, model_state, model.hidden_clip, None, profiler);
        params_head.out_token_id = None;
        model.record_head(cmd, &params_head)
    }
}
