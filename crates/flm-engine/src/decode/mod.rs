//! Single-token decode step.

/// Automatic context shift at `max_position_embeddings`, surfaced as per-session events (`L164.E.2`).
pub mod context_limit;
pub mod cpu;
/// Batched GPU multi-session lockstep decode across shared linear/MoE weights (`L172.C.2`).
pub mod lockstep_gpu;
/// Real weight-traffic accounting for lockstep $M$-branch decode (`L164.E.1`).
pub mod lockstep_metrics;
/// Real `Model` GPU/CPU `gather_qmm_small_m` MoE expert-union wave evaluation (`L172.C.2`).
pub mod lockstep_wave;

/// Internal helpers for prefetching, residency resolution, embeddings, and error mapping.
pub mod helpers;
/// Decode command replay cache and parameter buffer decoupling (`L142.A.1`).
pub mod replay;
/// Host-side wall-clock accounting for the phases of the decode loop.
pub mod stage_profile;

use std::collections::BTreeMap;

pub use context_limit::{
    AutoShiftPlan, ContextShiftEvent, ContextShiftLog, ContextShiftTrigger, DECODE_STEP_TOKENS,
    shift_context_at_position_limit,
};
use flm_model::model::Model;
pub use flm_model::model::profile::{
    DecodeKernelCategory, DecodeProfiler, DecodeSpan, GPU_ARGMAX_INVALID_TOKEN, KEY_ATTENTION,
    KEY_COMBINE, KEY_DENSE, KEY_EXPERT_GATHER, KEY_GATHER_QMV_4BIT, KEY_HEAD,
    KEY_NORM_AND_ELEMENTWISE, KEY_QMV_4BIT, KEY_ROUTER, KEY_SHARED_EXPERT, KEY_TOTAL_GPU_MS,
    KEY_UNATTRIBUTED_MS, STACK_ROUTER_INDICES_CAP, TS_ATTN_END, TS_ATTN_START, TS_COMBINE_END,
    TS_COMBINE_START, TS_DECODE_END, TS_DECODE_START, TS_DENSE_END, TS_DENSE_START,
    TS_EXPERT_GATHER_END, TS_EXPERT_GATHER_START, TS_HEAD_END, TS_HEAD_START, TS_MOE_END,
    TS_MOE_START, TS_ROUTER_END, TS_ROUTER_START, TS_SHARED_EXPERT_END, TS_SHARED_EXPERT_START,
};
pub use helpers::KernelStage;
pub use lockstep_metrics::{LockstepDecodeMetrics, LockstepExecution};
pub use replay::{
    AdapterSet, DecodeReplayCache, DecodeReplayKey, DecodeTokenParams, ModelId, SlotLayout,
    decode_replay_invalidations_total, dispatches_recorded_last_step, is_decode_replay_enabled,
    record_submissions_for_step, reset_decode_replay_cache,
    reset_decode_replay_invalidations_total, set_decode_replay_enabled, submissions_last_step,
};
pub use stage_profile::DecodeStageProfile;

use crate::state::SessionState;
pub use crate::state_machine::{
    AsyncTokenGenerator, DecodeStateMachine, DecodeStep, DeviceAsyncCompletion, GpuCompletion,
    NativePollCompletion, NativePoller, YieldBudget, YieldNow, decode_step_async,
    decode_step_async_with_waiter, decode_step_native,
};

/// Execute a single decode step with GPU timestamp profiling enabled.
///
/// Returns a map of strongly-typed [`KernelStage`] keys to elapsed milliseconds measured by GPU
/// timestamp queries, or `None` if the compute device does not support `Feature::TIMESTAMPS`.
///
/// # Errors
/// Returns [`flm_common::Error`] if model forward execution fails or device is lost.
pub fn decode_step_profiled(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<Option<BTreeMap<KernelStage, f64>>> {
    if !model.context.caps().supports_timestamps {
        decode_step(model, token, state, out_logits)?;
        return Ok(None);
    }
    state.profile_timestamps = true;
    let res = decode_step(model, token, state, out_logits);
    state.profile_timestamps = false;
    res?;
    Ok(state.last_kernel_breakdown.clone())
}

/// Execute a single decode step for one token and update session state.
///
/// Returns output logits of length `vocab_size`.
///
/// # Errors
/// Returns [`flm_common::Error`] if model forward execution fails or device is lost.
pub fn decode_step(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<()> {
    state.model_state.decode_input_token = Some(token);
    shift_context_at_position_limit(
        model,
        state,
        ContextShiftTrigger::Decode,
        DECODE_STEP_TOKENS,
    )?;
    let reclaimed_vram = crate::state::reclaim_idle_prefill_vram_if_oversubscribed(model, state);
    if reclaimed_vram {
        tracing::trace!("Reclaimed oversubscribed prefill VRAM before decode_step");
    }
    let gpu_router_readback_active = !state.force_cpu && state.gpu_state.is_some();

    let gtt_slicing_active = state.gpu_state.as_ref().is_some_and(|gpu| {
        crate::state::resolve_discrete_gtt_max_layers_per_submit(
            model,
            &gpu.weights,
            state.slot_pool(),
            1,
        )
        .is_some()
    });
    if is_decode_replay_enabled()
        && !gtt_slicing_active
        && !state.force_cpu
        && !model.has_runtime_extensions()
        && !replay::is_webgpu_context(model.context.as_ref())
        && replay::context_supports_decode_replay(model.context.as_ref())
    {
        replay::decode_step_with_replay(model, token, state, out_logits)?;
    } else {
        let submissions = crate::state_machine::drivers::decode_step_native_returning_submissions(
            model, token, state, out_logits,
        )?;
        let count = match usize::try_from(submissions.max(1)) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "submission count overflowed usize");
                1
            }
        };
        record_submissions_for_step(count);
    }

    record_real_moe_routing_after_step(model, state, gpu_router_readback_active);
    Ok(())
}

/// Execute a single decode step and return its [`DecodeStageProfile`] (`L80.D.10`).
///
/// # Errors
/// Returns [`flm_common::Error`] if model forward execution fails or device is lost.
pub fn decode_step_with_stage_profile(
    model: &Model,
    token: u32,
    state: &mut SessionState,
    out_logits: &mut [f32],
) -> flm_common::Result<DecodeStageProfile> {
    decode_step(model, token, state, out_logits)?;
    state.last_stage_profile().ok_or_else(|| {
        flm_common::Error::Compute("stage profile unavailable after decode step".to_owned())
    })
}

/// Position assignment mode for lockstep micro-batch decode (`L112.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionVectorMode {
    /// Production heterogeneous position vector `p_vec = [p_1, ..., p_M]` and `seq_len = [L_1, ..., L_M]`.
    HeterogeneousVector,
    /// Uniform scalar position override (used to prove `Gate R` Red-Before-Green failure when `$p_A \ne p_B$`).
    ScalarUniform(u32),
}

/// Active branch slot participating in a lockstep $M$-branch decode step (`L112.A.1`, `L112.A.2`).
#[derive(Debug)]
pub struct HeterogeneousBranchSlot<'a> {
    /// Logical branch index ($0..K$).
    pub branch_idx: usize,
    /// Input token ID for this branch at the current step.
    pub token: u32,
    /// Branch-specific RoPE position offset `$p_m$` (`Heterogeneous Position Vector p_vec`).
    pub pos_offset: u32,
    /// Branch-specific KV cache sequence length `$L_m$`.
    pub seq_len: u32,
    /// Mutable reference to this branch's isolated [`SessionState`].
    pub state: &'a mut SessionState,
    /// Output logits slice of length `model.config.vocab_size`.
    pub out_logits: &'a mut [f32],
}

/// Saturating `usize` to `u32` conversion for expert ids, logging the (impossible in practice)
/// overflow.
fn usize_to_u32_clamped(val: usize) -> u32 {
    match u32::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "expert index overflowed u32");
            u32::MAX
        }
    }
}

fn record_real_moe_routing_after_step(
    model: &Model,
    state: &mut SessionState,
    gpu_router_readback_active: bool,
) {
    let num_layers = model.layers.len();
    if state.model_state.prev_topk.len() < num_layers {
        state.model_state.prev_topk.resize(num_layers, None);
    }
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if matches!(layer.mlp, flm_model::MlpModule::Dense(_))
            && let Some(slot) = state.model_state.prev_topk.get_mut(layer_idx)
        {
            *slot = None;
        }
    }
    if gpu_router_readback_active {
        return;
    }
    let ran_cpu_forward = state.force_cpu || state.gpu_state.is_none();
    if ran_cpu_forward {
        let last_idx = num_layers.saturating_sub(1);
        let hidden_dim = model.config.hidden_size;
        let already_recorded = state
            .model_state
            .prev_topk
            .get(last_idx)
            .is_some_and(|slot| slot.as_ref().is_some_and(|v| !v.is_empty()));
        if !already_recorded && let Some(layer) = model.layers.get(last_idx) {
            let flm_model::model::ModelState {
                ref m_in,
                ref mut layer_m_in,
                ref mut prev_topk,
                ref mut prev_prev_topk,
                ref mut topk_recycle_pool,
                ..
            } = state.model_state;
            if let Some(m_in_slice) = m_in.get(..hidden_dim) {
                flm_model::model::record_cpu_layer_moe_routing(
                    &layer.mlp,
                    last_idx,
                    m_in_slice,
                    (1, hidden_dim),
                    (layer_m_in, topk_recycle_pool),
                    prev_topk,
                    prev_prev_topk,
                );
            }
        }
    }
}

/// Append the real routed MoE expert IDs recorded on `state` for `layer_idx` during the last
/// decode step into `out` without allocating an intermediate `Vec` (`L149.C.2`, `L174.C.1`).
///
/// Appends nothing if `layer_idx` is a dense layer (`MlpModule::Dense`), out of bounds,
/// or if no real MoE routing occurred for that layer. Never fabricates pseudo-routed expert IDs.
pub fn extend_routed_experts_for_session_layer(
    model: &Model,
    state: &SessionState,
    layer_idx: usize,
    out: &mut Vec<u32>,
) {
    let Some(layer) = model.layers.get(layer_idx) else {
        return;
    };
    let flm_model::MlpModule::Moe(ref moe) = layer.mlp else {
        return;
    };
    if let Some(Some(recorded)) = state.model_state.prev_topk.get(layer_idx)
        && !recorded.is_empty()
    {
        out.extend(recorded.iter().map(|&idx| usize_to_u32_clamped(idx)));
        return;
    }
    if let Some(layer_m_in) = state.model_state.layer_m_in.get(layer_idx)
        && layer_m_in.len() == moe.hidden_size
        && moe.hidden_size > 0
        && layer_m_in.iter().any(|&v| v != 0.0)
    {
        out.extend(
            moe.route_expert_ids(layer_m_in)
                .into_iter()
                .map(|eid| usize_to_u32_clamped(eid.get())),
        );
    }
}

/// Return the real routed MoE expert IDs recorded on `state` for `layer_idx` during the last decode step (`L149.C.2`).
///
/// Returns an empty `Vec` if `layer_idx` is a dense layer (`MlpModule::Dense`), out of bounds,
/// or if no real MoE routing occurred for that layer. Never fabricates pseudo-routed expert IDs.
#[must_use]
pub fn routed_experts_for_session_layer(
    model: &Model,
    state: &SessionState,
    layer_idx: usize,
) -> Vec<u32> {
    let mut out = Vec::new();
    extend_routed_experts_for_session_layer(model, state, layer_idx, &mut out);
    out
}

/// Synchronize device-resident KV/recurrent state to host if needed and validate that every
/// attention layer in `state` has at least `target_step` cached tokens before a lockstep step (`L149.C.1`).
///
/// Never fabricates synthetic `±0.125` MLA or GQA KV entries when the host cache is shorter than
/// `target_step`.
///
/// # Errors
/// Returns [`flm_common::Error`] if device-to-host synchronization fails or if any MLA/GQA layer's
/// host cache remains shorter than `target_step`.
pub fn sync_or_validate_slot_kv_for_lockstep(
    branch_idx: usize,
    state: &mut SessionState,
    target_step: usize,
) -> flm_common::Result<()> {
    state.prerecorded_decode_step = None;
    let synced_dirty = state.has_gpu_state() && state.is_device_state_dirty();
    if state.has_gpu_state() {
        state.sync_device_to_host_if_dirty()?;
    }
    for (layer_idx, layer) in state.model_state.layers.iter_mut().enumerate() {
        match layer {
            flm_model::model::LayerState::Mla(mla) => {
                let unsealed_placeholder = mla
                    .entries
                    .last()
                    .is_some_and(|e| e.latent.is_empty() && e.k_pe.is_empty())
                    && (mla.prefix_pages().is_empty() || mla.tail_entries().is_empty());
                if (mla.len() < target_step || unsealed_placeholder)
                    && mla.device_buffer().is_some()
                {
                    mla.sync_from_device(target_step)?;
                }
                if mla.len() < target_step {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "decode_step_heterogeneous_lockstep branch {branch_idx} layer {layer_idx} MLA KV cache length ({}) is shorter than target position ({target_step})",
                        mla.len()
                    )));
                }
                if mla.len() > target_step {
                    mla.truncate_tokens(target_step);
                }
            }
            flm_model::model::LayerState::Gqa(gqa) => {
                let empty_shadow = target_step > 0 && gqa.k.is_empty();
                if (gqa.len() < target_step || empty_shadow) && gqa.device_buffer().is_some() {
                    gqa.sync_from_device(target_step)?;
                }
                if gqa.len() < target_step {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "decode_step_heterogeneous_lockstep branch {branch_idx} layer {layer_idx} GQA KV cache length ({}) is shorter than target position ({target_step})",
                        gqa.len()
                    )));
                }
                if gqa.len() > target_step {
                    gqa.truncate_tokens(target_step);
                }
            }
            flm_model::model::LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                if !synced_dirty && (conv_q.device_buffer.is_some() || ssm.device_state.is_some()) {
                    conv_q.sync_from_device()?;
                    conv_k.sync_from_device()?;
                    conv_v.sync_from_device()?;
                    ssm.sync_from_device()?;
                }
            }
            flm_model::model::LayerState::Mamba2(m2) => {
                if !synced_dirty && m2.has_device_allocation() {
                    m2.sync_from_device()?;
                }
            }
            flm_model::model::LayerState::Rwkv7(r7) => {
                if !synced_dirty && r7.has_device_allocation() {
                    r7.sync_from_device()?;
                }
            }
        }
    }
    Ok(())
}

fn validate_steady_gpu_slot_kv_for_lockstep(
    branch_idx: usize,
    state: &mut SessionState,
    target_step: usize,
) -> flm_common::Result<()> {
    state.prerecorded_decode_step = None;
    for (layer_idx, layer) in state.model_state.layers.iter().enumerate() {
        match layer {
            flm_model::model::LayerState::Mla(mla) => {
                if mla.device_buffer().is_none() {
                    return Err(flm_common::Error::Compute(format!(
                        "decode_step_heterogeneous_lockstep branch {branch_idx} layer {layer_idx} MLA missing device buffer"
                    )));
                }
                if mla.len() < target_step {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "decode_step_heterogeneous_lockstep branch {branch_idx} layer {layer_idx} MLA KV cache length ({}) is shorter than target position ({target_step})",
                        mla.len()
                    )));
                }
            }
            flm_model::model::LayerState::Gqa(gqa) => {
                if gqa.device_buffer().is_none() {
                    return Err(flm_common::Error::Compute(format!(
                        "decode_step_heterogeneous_lockstep branch {branch_idx} layer {layer_idx} GQA missing device buffer"
                    )));
                }
                if gqa.len() < target_step {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "decode_step_heterogeneous_lockstep branch {branch_idx} layer {layer_idx} GQA KV cache length ({}) is shorter than target position ({target_step})",
                        gqa.len()
                    )));
                }
            }
            flm_model::model::LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                if conv_q.device_buffer.is_none()
                    || conv_k.device_buffer.is_none()
                    || conv_v.device_buffer.is_none()
                    || ssm.device_state.is_none()
                {
                    return Err(flm_common::Error::Compute(format!(
                        "decode_step_heterogeneous_lockstep branch {branch_idx} layer {layer_idx} KDA missing device buffer"
                    )));
                }
            }
            flm_model::model::LayerState::Mamba2(_) | flm_model::model::LayerState::Rwkv7(_) => {
                return Err(flm_common::Error::Compute(format!(
                    "decode_step_heterogeneous_lockstep branch {branch_idx} layer {layer_idx} Mamba2/RWKV7 does not support batched GPU lockstep"
                )));
            }
        }
    }
    Ok(())
}

/// Strictly positive lower bound enabling final logit soft-capping.
const SOFTCAP_MIN_POSITIVE: f32 = 0.0;

fn batch_lockstep_shared_embeddings(
    model: &Model,
    slots: &mut [HeterogeneousBranchSlot<'_>],
) -> flm_common::Result<()> {
    let active_m = slots.len();
    let hidden_dim = model.config.hidden_size;
    if active_m <= 1 || hidden_dim == 0 {
        return Ok(());
    }
    let batch_tokens: Vec<u32> = slots.iter().map(|s| s.token).collect();
    let mut batch_embeds = vec![0.0_f32; active_m.saturating_mul(hidden_dim)];
    model
        .word_embeddings
        .embed_gather(&batch_tokens, None, &mut batch_embeds)?;
    for (slot_idx, slot) in slots.iter_mut().enumerate() {
        if let Some(src) = batch_embeds.get(slot_idx * hidden_dim..(slot_idx + 1) * hidden_dim) {
            if slot.state.model_state.h.len() < hidden_dim {
                slot.state.model_state.h.resize(hidden_dim, 0.0);
            }
            if let Some(dst) = slot.state.model_state.h.get_mut(..hidden_dim) {
                dst.copy_from_slice(src);
            }
        }
    }
    Ok(())
}

fn batch_lockstep_shared_lm_head(model: &Model, slots: &mut [HeterogeneousBranchSlot<'_>]) {
    let active_m = slots.len();
    let hidden_dim = model.config.hidden_size;
    let vocab_size = model.config.vocab_size;
    if active_m <= 1 || hidden_dim == 0 || vocab_size == 0 {
        return;
    }
    let mut normed_batch = vec![0.0_f32; active_m.saturating_mul(hidden_dim)];
    for (slot_idx, slot) in slots.iter_mut().enumerate() {
        if let (Some(last_h), Some(dst_norm)) = (
            slot.state.model_state.last_hidden.get(..hidden_dim),
            normed_batch.get_mut(slot_idx * hidden_dim..(slot_idx + 1) * hidden_dim),
        ) {
            model.norm.forward(last_h, dst_norm);
            if slot.state.model_state.final_normed.len() < hidden_dim {
                slot.state.model_state.final_normed.resize(hidden_dim, 0.0);
            }
            if let Some(slot_norm) = slot.state.model_state.final_normed.get_mut(..hidden_dim) {
                slot_norm.copy_from_slice(dst_norm);
            }
        }
    }
    let mut batch_logits = vec![0.0_f32; active_m.saturating_mul(vocab_size)];
    model
        .lm_head
        .forward_batch(&normed_batch, active_m, &mut batch_logits);
    if let Some(lscale) = model.logit_scale() {
        for v in &mut batch_logits {
            *v *= lscale;
        }
    }
    if let Some(softcap) = model
        .final_logit_softcapping
        .filter(|&c| c.is_finite() && c > SOFTCAP_MIN_POSITIVE)
        .or_else(|| {
            model
                .gemma4_ext
                .as_deref()
                .and_then(|ext| ext.final_logit_softcap)
                .filter(|&c| c.is_finite() && c > SOFTCAP_MIN_POSITIVE)
        })
    {
        let inv_cap = 1.0 / softcap;
        for v in &mut batch_logits {
            *v = (*v * inv_cap).tanh() * softcap;
        }
    }
    for (slot_idx, slot) in slots.iter_mut().enumerate() {
        if slot.state.last_sampled_token.is_none()
            && slot.out_logits.len() == vocab_size
            && let Some(src_logits) =
                batch_logits.get(slot_idx * vocab_size..(slot_idx + 1) * vocab_size)
        {
            slot.out_logits.copy_from_slice(src_logits);
        }
    }
}

fn prepare_slot_for_lockstep(
    model: &Model,
    slot: &mut HeterogeneousBranchSlot<'_>,
    requested_pos: u32,
    run_gpu_multi_slot_batch: bool,
) -> flm_common::Result<u32> {
    let target_step = requested_pos as usize;
    let history_len = slot.state.token_history.len();
    if history_len < target_step {
        return Err(flm_common::Error::InvalidShape(format!(
            "decode_step_heterogeneous_lockstep branch {} token history length \
             ({history_len}) is shorter than target position ({target_step})",
            slot.branch_idx
        )));
    }
    let is_steady_gpu_slot = run_gpu_multi_slot_batch
        && target_step == slot.state.step
        && history_len == target_step
        && slot.state.has_gpu_state()
        && slot.state.model_state.layers.iter().all(|ls| match ls {
            flm_model::model::LayerState::Mla(mla) => {
                mla.device_buffer().is_some() && mla.len() <= target_step
            }
            flm_model::model::LayerState::Gqa(gqa) => {
                gqa.device_buffer().is_some() && gqa.len() <= target_step
            }
            flm_model::model::LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                conv_q.device_buffer.is_some()
                    && conv_k.device_buffer.is_some()
                    && conv_v.device_buffer.is_some()
                    && ssm.device_state.is_some()
            }
            flm_model::model::LayerState::Mamba2(_) | flm_model::model::LayerState::Rwkv7(_) => {
                false
            }
        });
    if is_steady_gpu_slot {
        validate_steady_gpu_slot_kv_for_lockstep(slot.branch_idx, slot.state, target_step)?;
    } else {
        rewind_branch_to_position(slot.branch_idx, slot.state, target_step)?;
    }
    shift_context_at_position_limit(
        model,
        slot.state,
        ContextShiftTrigger::Decode,
        DECODE_STEP_TOKENS,
    )?;
    u32::try_from(slot.state.step).map_err(|err| {
        flm_common::Error::InvalidShape(format!(
            "lockstep branch {} position {} exceeds u32: {err}",
            slot.branch_idx, slot.state.step
        ))
    })
}

/// Execute a lockstep $M$-branch decode step with heterogeneous positions `p_vec = [p_1, ..., p_M]`
/// (`L112.A.1`, `L112.A.2`).
///
/// Each branch is first rewound to its position `p_m` (KV caches and token history truncated to
/// `p_m`, never padded) and shifted at `max_position_embeddings` like a regular decode step. On
/// the host, with more than one branch, the embedding gather and the `lm_head` projection run once
/// for the whole batch while the decoder layers run per branch
/// ([`LockstepExecution::SharedEmbeddingAndHead`]); otherwise every branch runs an independent
/// [`decode_step`] ([`LockstepExecution::PerBranchDecode`]). The returned metrics account the
/// weight traffic of the path that actually ran.
///
/// # Errors
/// Returns [`flm_common::Error`] if `slots` is empty, a branch's token history or KV cache is shorter
/// than its position, a context shift fails, or any branch forward step fails.
pub fn decode_step_heterogeneous_lockstep(
    model: &Model,
    slots: &mut [HeterogeneousBranchSlot<'_>],
    pos_mode: PositionVectorMode,
) -> flm_common::Result<LockstepDecodeMetrics> {
    if slots.is_empty() {
        return Err(flm_common::Error::InvalidShape(
            "decode_step_heterogeneous_lockstep requires at least 1 active branch slot".to_owned(),
        ));
    }
    let active_m = slots.len();
    let hidden_dim = model.config.hidden_size;
    let is_cpu_device = model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some();
    let use_batched_cpu_lockstep = active_m > 1
        && hidden_dim > 0
        && model.config.vocab_size > 0
        && model.lm_head_lora.is_none()
        && slots.iter().all(|s| {
            (is_cpu_device || s.state.force_cpu)
                && crate::control_vector::active_control_vectors(model, s.state).is_none()
                && s.out_logits.len() == model.config.vocab_size
        });
    let run_gpu_multi_slot_batch = !use_batched_cpu_lockstep
        && lockstep_gpu::can_use_batched_gpu_lockstep(model, slots, is_cpu_device);

    let mut pos_offsets = Vec::with_capacity(active_m);
    for slot in slots.iter_mut() {
        let requested_pos = match pos_mode {
            PositionVectorMode::HeterogeneousVector => slot.pos_offset,
            PositionVectorMode::ScalarUniform(scalar_p) => scalar_p,
        };
        let pos = prepare_slot_for_lockstep(model, slot, requested_pos, run_gpu_multi_slot_batch)?;
        pos_offsets.push(pos);
    }

    let execution = if run_gpu_multi_slot_batch {
        LockstepExecution::BatchedGpuAllWeights
    } else if use_batched_cpu_lockstep {
        LockstepExecution::SharedEmbeddingAndHead
    } else {
        LockstepExecution::PerBranchDecode
    };

    if run_gpu_multi_slot_batch {
        lockstep_gpu::decode_step_heterogeneous_lockstep_gpu(model, slots, &pos_offsets)?;
    } else if use_batched_cpu_lockstep {
        batch_lockstep_shared_embeddings(model, slots)?;
        for slot in slots.iter_mut() {
            slot.state.model_state.ensure_scratch_capacity(hidden_dim);
            model.run_layers_on_state_h(&[slot.token], 1, &mut slot.state.model_state)?;
            slot.state.step = slot.state.step.saturating_add(1);
            slot.state.token_history.push(slot.token);
            slot.state.last_sampled_token = None;
            slot.state.stage_prerouter(model);
            record_real_moe_routing_after_step(model, slot.state, false);
        }
        batch_lockstep_shared_lm_head(model, slots);
    } else {
        for slot in slots.iter_mut() {
            decode_step(model, slot.token, slot.state, slot.out_logits)?;
        }
    }

    lockstep_metrics::account_lockstep_weight_traffic(model, slots, execution, pos_offsets)
}

/// Rewind `state` to `target_step` cached tokens before a lockstep step.
///
/// Truncates the token history and syncs/validates the KV caches; a branch whose history is
/// shorter than `target_step` is rejected instead of being padded with a fabricated history.
fn rewind_branch_to_position(
    branch_idx: usize,
    state: &mut SessionState,
    target_step: usize,
) -> flm_common::Result<()> {
    let history_len = state.token_history.len();
    if history_len < target_step {
        return Err(flm_common::Error::InvalidShape(format!(
            "decode_step_heterogeneous_lockstep branch {branch_idx} token history length \
             ({history_len}) is shorter than target position ({target_step})"
        )));
    }
    state.token_history.truncate(target_step);
    state.step = target_step;
    state.bump_history_epoch();
    sync_or_validate_slot_kv_for_lockstep(branch_idx, state, target_step)
}
