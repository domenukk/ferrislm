//! Batched speculative draft verification, `Class S` MoE expert-union verification,
//! and [`Engine`] speculative generator constructors (`L110.E.1`, `L120.G.1`, `L137.D.1`).

use flm_common::Result;
use flm_model::{
    model::{LayerState, Model},
    modules::kda::{KdaConvState, KdaRecurrentState},
};

use super::{
    DEFAULT_CLASS_S_MAX_MISS_POPCOUNT, DEFAULT_SPECULATIVE_MAX_DRAFT_TOKENS,
    KdaStateAnchorController, SpeculativeEngineMetrics, SpeculativeKvCache,
    cap_draft_depth_by_miss_mask, rewind_session_tokens,
};
use crate::{
    decode::decode_step,
    sampling::SamplingOptions,
    speculative::{SpeculativeRoundResult, prompt_lookup::Drafter},
    state::SessionState,
};

/// Rollback policy flags for [`verify_speculative_draft_batch`] (`L110.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeRollbackPolicy {
    /// Maximum draft tokens per verification pass (`default = 6`).
    pub max_draft_tokens: usize,
    /// Optional `Class S` expert `miss_mask` popcount budget.
    pub class_s_max_miss_popcount: Option<u32>,
    /// Whether to execute `kv_cache.truncate(accepted_seq_len)` on partial draft rejection.
    pub truncate_kv_cache_on_reject: bool,
    /// Whether to execute `kda_state.restore_anchor(accepted_seq_len)` on partial draft rejection.
    pub restore_kda_anchor_on_reject: bool,
}

impl Default for SpeculativeRollbackPolicy {
    fn default() -> Self {
        Self {
            max_draft_tokens: DEFAULT_SPECULATIVE_MAX_DRAFT_TOKENS,
            class_s_max_miss_popcount: Some(DEFAULT_CLASS_S_MAX_MISS_POPCOUNT),
            truncate_kv_cache_on_reject: true,
            restore_kda_anchor_on_reject: true,
        }
    }
}

/// Execution context for a single speculative verification round (`L110.E.1`).
#[derive(Debug)]
pub struct SpeculativeVerifyContext<'a> {
    /// Target model used for verification.
    pub model: &'a Model,
    /// Active session state (`KV` + `KDA` recurrent states).
    pub state: &'a mut SessionState,
    /// Frontier logits buffer (`[vocab_size]`).
    pub current_logits: &'a mut [f32],
    /// Sampling parameters for verification.
    pub sampling_options: &'a SamplingOptions,
    /// Speculative KV cache cursor controller.
    pub kv_cache: &'a mut SpeculativeKvCache,
    /// KDA recurrent state anchor controller.
    pub kda_state: &'a mut KdaStateAnchorController,
    /// Rollback policy on partial draft rejection.
    pub policy: &'a SpeculativeRollbackPolicy,
    /// Forward pass and acceptance telemetry counters.
    pub engine_metrics: &'a mut SpeculativeEngineMetrics,
}

fn execute_gpu_resident_speculative_round(
    ctx: &mut SpeculativeVerifyContext<'_>,
    active_drafts: &[u32],
    draft_probs: &[Option<f32>],
    history_scratch: &mut Vec<u32>,
    step0: (bool, u32, Option<f32>),
) -> Result<SpeculativeRoundResult> {
    let prev_cpu_logits_required = ctx.state.is_cpu_logits_required();
    let is_stochastic = !ctx.sampling_options.to_sampling_params().is_greedy()
        && ctx.sampling_options.top_k != Some(1);
    if is_stochastic {
        ctx.state.set_cpu_logits_required(true);
    }
    let res = execute_gpu_resident_speculative_round_inner(
        ctx,
        active_drafts,
        draft_probs,
        history_scratch,
        step0,
    );
    if is_stochastic {
        ctx.state.set_cpu_logits_required(prev_cpu_logits_required);
    }
    res
}

fn execute_gpu_resident_speculative_round_inner(
    ctx: &mut SpeculativeVerifyContext<'_>,
    active_drafts: &[u32],
    draft_probs: &[Option<f32>],
    history_scratch: &mut Vec<u32>,
    (accepted_0, target_tok_0, first_prob_0): (bool, u32, Option<f32>),
) -> Result<SpeculativeRoundResult> {
    const DEFAULT_DRAFT_PROB_F64: f64 = 1.0;
    use crate::speculative::ModelGpuSpeculativeExt as _;

    let SpeculativeVerifyContext {
        model,
        state,
        current_logits,
        sampling_options,
        kv_cache,
        engine_metrics,
        ..
    } = ctx;

    let first_prob_f64 = match first_prob_0 {
        Some(p) => f64::from(p),
        None => DEFAULT_DRAFT_PROB_F64,
    };

    if !accepted_0 || active_drafts.first().copied() != Some(target_tok_0) {
        engine_metrics.partial_rejection_rounds =
            engine_metrics.partial_rejection_rounds.saturating_add(1);
        let emitted_tokens = vec![target_tok_0];
        decode_step(model, target_tok_0, state, current_logits)?;
        kv_cache.refresh(state);
        engine_metrics.draft_tokens_proposed = engine_metrics
            .draft_tokens_proposed
            .saturating_add(active_drafts.len());
        engine_metrics.total_tokens_generated =
            engine_metrics.total_tokens_generated.saturating_add(1);
        engine_metrics
            .speculative
            .record_round(active_drafts.len(), 0, Some(first_prob_f64));
        return Ok(SpeculativeRoundResult {
            tokens: emitted_tokens,
            drafts_accepted: 0,
            drafts_proposed: active_drafts.len(),
        });
    }

    let base_seq_len = state.step;
    let vocab_size = model.config.vocab_size;
    crate::speculative::inc_speculative_batched_verify_calls();
    let (flat_logits, snapshot_guard) =
        model.forward_batch_all_logits_gpu(active_drafts, base_seq_len, state)?;
    let mut draft_step_logits: Vec<Vec<f32>> = flat_logits
        .chunks_exact(vocab_size)
        .map(<[f32]>::to_vec)
        .collect();

    let (drafts_accepted, emitted_tokens) = verify_draft_prefix_with_probs(
        state,
        active_drafts,
        draft_probs,
        &mut draft_step_logits,
        history_scratch,
        sampling_options,
        (accepted_0, target_tok_0),
    )?;
    let bonus_or_correction_tok = match emitted_tokens.last().copied() {
        Some(tok) => tok,
        None => target_tok_0,
    };

    if drafts_accepted < active_drafts.len() {
        engine_metrics.partial_rejection_rounds =
            engine_metrics.partial_rejection_rounds.saturating_add(1);
        if drafts_accepted == 2 && active_drafts.len() == 6 {
            engine_metrics.two_of_six_rejection_rounds =
                engine_metrics.two_of_six_rejection_rounds.saturating_add(1);
        }
        state.truncate_to(base_seq_len.saturating_add(drafts_accepted))?;
    }
    snapshot_guard.finish();

    decode_step(model, bonus_or_correction_tok, state, current_logits)?;
    kv_cache.refresh(state);

    engine_metrics.draft_tokens_proposed = engine_metrics
        .draft_tokens_proposed
        .saturating_add(active_drafts.len());
    engine_metrics.draft_tokens_accepted = engine_metrics
        .draft_tokens_accepted
        .saturating_add(drafts_accepted);
    engine_metrics.total_tokens_generated = engine_metrics
        .total_tokens_generated
        .saturating_add(emitted_tokens.len());
    engine_metrics.speculative.record_round(
        active_drafts.len(),
        drafts_accepted,
        Some(first_prob_f64),
    );

    Ok(SpeculativeRoundResult {
        tokens: emitted_tokens,
        drafts_accepted,
        drafts_proposed: active_drafts.len(),
    })
}

/// Verify a batch of candidate draft tokens `[accepted_token, draft_0, ..., draft_{K-1}]` (`M = K + 1`)
/// in a single batched forward verification pass (`L110.E.1`).
///
/// Evaluates all `K` draft tokens against the target model, accepts the longest matching prefix
/// plus `1` bonus/correction token, and on partial rejection (`accepted_drafts < K`) rolls back
/// both the KV cache cursor (`kv_cache.truncate(accepted_seq_len)`) and the KDA recurrent state
/// (`kda_state.restore_anchor(accepted_seq_len)`) in $O(1)$ time before committing the bonus/correction token.
///
/// # Errors
/// Returns [`flm_common::Error`] if model evaluation or token sampling fails.
pub fn verify_speculative_draft_batch(
    ctx: &mut SpeculativeVerifyContext<'_>,
    drafts: &[u32],
    miss_mask: u128,
) -> Result<SpeculativeRoundResult> {
    verify_speculative_draft_batch_with_probs(ctx, drafts, &[], miss_mask)
}

fn evaluate_speculative_draft_batch_cpu(
    model: &Model,
    state: &mut SessionState,
    kv_cache: &mut SpeculativeKvCache,
    active_drafts: &[u32],
    is_gpu_session: bool,
    accepted_0: bool,
    full_rollback: bool,
) -> Result<(Vec<Vec<f32>>, bool, usize)> {
    let mut draft_step_logits = Vec::with_capacity(active_drafts.len());
    if !accepted_0 && full_rollback {
        kv_cache.refresh(state);
        return Ok((draft_step_logits, false, 0));
    }
    crate::speculative::inc_speculative_batched_verify_calls();
    if is_gpu_session && state.has_gpu_state() && state.step > 0 {
        state.model_state.sync_from_device(state.step)?;
    }
    let vocab_size = model.config.vocab_size;
    let mut flat_logits = vec![0.0_f32; active_drafts.len().saturating_mul(vocab_size)];
    model.forward_batch_all_logits(active_drafts, &mut state.model_state, &mut flat_logits)?;
    state.step += active_drafts.len();
    state.token_history.extend_from_slice(active_drafts);
    draft_step_logits.extend(flat_logits.chunks_exact(vocab_size).map(<[f32]>::to_vec));
    kv_cache.refresh(state);
    Ok((draft_step_logits, true, active_drafts.len()))
}

fn verify_draft_prefix_with_probs(
    state: &SessionState,
    active_drafts: &[u32],
    draft_probs: &[Option<f32>],
    draft_step_logits: &mut [Vec<f32>],
    history_scratch: &mut Vec<u32>,
    sampling_options: &SamplingOptions,
    (accepted_0, target_tok_0): (bool, u32),
) -> Result<(usize, Vec<u32>)> {
    let mut drafts_accepted = 0usize;
    let mut emitted_tokens = Vec::with_capacity(active_drafts.len() + 1);
    let mut expected_tok = target_tok_0;
    let mut step_accepted = accepted_0;

    for (idx, &draft_tok) in active_drafts.iter().enumerate() {
        if step_accepted && draft_tok == expected_tok {
            emitted_tokens.push(draft_tok);
            history_scratch.push(draft_tok);
            drafts_accepted = drafts_accepted.saturating_add(1);
            if let Some(logits_after_draft) = draft_step_logits.get_mut(idx) {
                if let Some(&next_draft) = active_drafts.get(idx + 1) {
                    let next_prob = draft_probs.get(idx + 1).copied().flatten();
                    let (acc_next, tok_next) = crate::speculative::leviathan_verify_or_resample(
                        state,
                        logits_after_draft,
                        history_scratch,
                        next_draft,
                        next_prob,
                        sampling_options,
                    )?;
                    step_accepted = acc_next;
                    expected_tok = if acc_next { next_draft } else { tok_next };
                } else {
                    expected_tok = state.sample_token_step_with_workspace(
                        logits_after_draft,
                        history_scratch,
                        sampling_options,
                        None,
                        None,
                    )?;
                }
            }
        } else {
            break;
        }
    }
    emitted_tokens.push(expected_tok);
    Ok((drafts_accepted, emitted_tokens))
}

fn rollback_rejected_draft_batch(
    ctx: &mut SpeculativeVerifyContext<'_>,
    active_drafts: &[u32],
    drafts_accepted: usize,
    committed_drafts: usize,
    base_seq_len: usize,
    has_kda: bool,
    used_batched_forward: bool,
) -> Result<()> {
    let SpeculativeVerifyContext {
        model,
        state,
        kv_cache,
        kda_state,
        policy,
        engine_metrics,
        ..
    } = ctx;
    let accepted_seq_len = base_seq_len.saturating_add(drafts_accepted);
    let full_rollback = policy.truncate_kv_cache_on_reject && policy.restore_kda_anchor_on_reject;
    engine_metrics.partial_rejection_rounds =
        engine_metrics.partial_rejection_rounds.saturating_add(1);
    if drafts_accepted == 2 && active_drafts.len() == 6 {
        engine_metrics.two_of_six_rejection_rounds =
            engine_metrics.two_of_six_rejection_rounds.saturating_add(1);
    }
    if used_batched_forward && has_kda && full_rollback {
        kv_cache.truncate(state, base_seq_len);
        rewind_session_tokens(state, committed_drafts)?;
        kda_state.restore_anchor(state, base_seq_len)?;
        if drafts_accepted > 0 {
            let accepted_slice = match active_drafts.get(..drafts_accepted) {
                Some(slice) => slice,
                None => active_drafts,
            };
            model.forward_layers_only(accepted_slice, &mut state.model_state)?;
            state.step += drafts_accepted;
            state.token_history.extend_from_slice(accepted_slice);
            kv_cache.refresh(state);
        }
        kda_state.capture_anchor(state, accepted_seq_len);
        kda_state.restore_anchor(state, accepted_seq_len)?;
    } else if used_batched_forward {
        if policy.truncate_kv_cache_on_reject {
            kv_cache.truncate(state, accepted_seq_len);
        }
        rewind_session_tokens(state, committed_drafts - drafts_accepted)?;
        if has_kda && policy.restore_kda_anchor_on_reject {
            kda_state.restore_anchor(state, base_seq_len)?;
        }
    }
    Ok(())
}

/// Verify a batch of candidate draft tokens `[accepted_token, draft_0, ..., draft_{K-1}]` (`M = K + 1`)
/// with optional per-token proposal probabilities `draft_probs` (`L164.E.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if model evaluation or token sampling fails.
pub fn verify_speculative_draft_batch_with_probs(
    ctx: &mut SpeculativeVerifyContext<'_>,
    drafts: &[u32],
    draft_probs: &[Option<f32>],
    miss_mask: u128,
) -> Result<SpeculativeRoundResult> {
    ctx.state.set_sampling_options(*ctx.sampling_options);
    let capped_k = cap_draft_depth_by_miss_mask(
        drafts.len().min(ctx.policy.max_draft_tokens),
        miss_mask,
        ctx.policy.class_s_max_miss_popcount,
    );
    let active_drafts = match drafts.get(..capped_k) {
        Some(slice) => slice,
        None => drafts,
    };
    ctx.engine_metrics.total_forward_passes =
        ctx.engine_metrics.total_forward_passes.saturating_add(1);

    if active_drafts.is_empty() {
        let token = ctx.state.sample_token_step_with_workspace(
            ctx.current_logits,
            &ctx.state.token_history,
            ctx.sampling_options,
            None,
            None,
        )?;
        decode_step(ctx.model, token, ctx.state, ctx.current_logits)?;
        ctx.kv_cache.refresh(ctx.state);
        ctx.engine_metrics.total_tokens_generated =
            ctx.engine_metrics.total_tokens_generated.saturating_add(1);
        ctx.engine_metrics.speculative.record_round(0, 0, Some(1.0));
        return Ok(SpeculativeRoundResult {
            tokens: vec![token],
            drafts_accepted: 0,
            drafts_proposed: 0,
        });
    }

    let is_gpu_session = ctx.state.has_gpu_state()
        || (!ctx.state.force_cpu
            && !ctx
                .model
                .context
                .as_ref()
                .as_any()
                .is::<flm_ops::CpuDevice>());
    if is_gpu_session {
        let gpu = ctx
            .state
            .ensure_gpu_capacity(ctx.model, active_drafts.len().saturating_add(1))?;
        tracing::trace!(h_len = gpu.h_buf.len(), "Ensured GPU capacity");
    }
    let saved_prev_topk = ctx.state.model_state.prev_topk.clone();
    let saved_prev_prev_topk = ctx.state.model_state.prev_prev_topk.clone();

    let base_seq_len = SpeculativeKvCache::inspect_session_seq_len(ctx.state);
    ctx.kda_state.begin_round(ctx.state, base_seq_len);

    let mut history_scratch = ctx.state.token_history.clone();
    let first_draft_0 = match active_drafts.first() {
        Some(&d) => d,
        None => 0,
    };
    let first_prob_0 = draft_probs.first().copied().flatten();
    let (accepted_0, target_tok_0) = crate::speculative::leviathan_verify_or_resample(
        ctx.state,
        ctx.current_logits,
        &history_scratch,
        first_draft_0,
        first_prob_0,
        ctx.sampling_options,
    )?;

    let full_rollback =
        ctx.policy.truncate_kv_cache_on_reject && ctx.policy.restore_kda_anchor_on_reject;
    if is_gpu_session && full_rollback {
        return execute_gpu_resident_speculative_round(
            ctx,
            active_drafts,
            draft_probs,
            &mut history_scratch,
            (accepted_0, target_tok_0, first_prob_0),
        );
    }

    let has_kda = ctx
        .state
        .model_state
        .layers
        .iter()
        .any(|l| matches!(l, LayerState::Kda { .. }));
    let (mut draft_step_logits, used_batched_forward, committed_drafts) =
        evaluate_speculative_draft_batch_cpu(
            ctx.model,
            ctx.state,
            ctx.kv_cache,
            active_drafts,
            is_gpu_session,
            accepted_0,
            full_rollback,
        )?;

    let (drafts_accepted, emitted_tokens) = verify_draft_prefix_with_probs(
        ctx.state,
        active_drafts,
        draft_probs,
        &mut draft_step_logits,
        &mut history_scratch,
        ctx.sampling_options,
        (accepted_0, target_tok_0),
    )?;
    let bonus_or_correction_tok = match emitted_tokens.last() {
        Some(&tok) => tok,
        None => target_tok_0,
    };

    if drafts_accepted < active_drafts.len() {
        rollback_rejected_draft_batch(
            ctx,
            active_drafts,
            drafts_accepted,
            committed_drafts,
            base_seq_len,
            has_kda,
            used_batched_forward,
        )?;
    }

    if used_batched_forward && is_gpu_session {
        crate::speculative::sync_gpu_session_after_batched_verify(
            ctx.state,
            saved_prev_topk,
            saved_prev_prev_topk,
        )?;
    }

    decode_step(
        ctx.model,
        bonus_or_correction_tok,
        ctx.state,
        ctx.current_logits,
    )?;
    ctx.kv_cache.refresh(ctx.state);

    ctx.engine_metrics.draft_tokens_proposed = ctx
        .engine_metrics
        .draft_tokens_proposed
        .saturating_add(active_drafts.len());
    ctx.engine_metrics.draft_tokens_accepted = ctx
        .engine_metrics
        .draft_tokens_accepted
        .saturating_add(drafts_accepted);
    ctx.engine_metrics.total_tokens_generated = ctx
        .engine_metrics
        .total_tokens_generated
        .saturating_add(emitted_tokens.len());
    ctx.engine_metrics
        .speculative
        .record_round(active_drafts.len(), drafts_accepted, Some(1.0));

    Ok(SpeculativeRoundResult {
        tokens: emitted_tokens,
        drafts_accepted,
        drafts_proposed: active_drafts.len(),
    })
}

/// Complete outcome of a speculative generation run (`L110.E.1`).
#[derive(Debug)]
pub struct SpeculativeGenerationOutput {
    /// Generated token IDs (exact length `max_new_tokens`).
    pub generated_tokens: Vec<u32>,
    /// Final session state after generation.
    pub session: SessionState,
    /// KV cache controller holding final `seq_len()` (`prompt_len + max_new_tokens`).
    pub kv_cache: SpeculativeKvCache,
    /// KDA recurrent state anchor controller.
    pub kda_state: KdaStateAnchorController,
    /// Recorded engine forward-pass and speculative acceptance metrics.
    pub engine_metrics: SpeculativeEngineMetrics,
}

/// Complete telemetry and state-rollback outcome of a `Class S` MoE expert-union speculative verification round (`L120.G.1`).
#[derive(Debug, Clone)]
pub struct ClassSMoeUnionVerifyReport {
    /// Recommended speculative draft depth $N^*(t)$ from `StreamingHealthSnapshot`.
    pub recommended_depth: usize,
    /// Selected drafter tier from `recommend_depth_with_streaming_health`.
    pub drafter_choice: crate::speculative::ev_controller::SpeculativeDrafterChoice,
    /// 3-tier cascade draft proposal (`PromptLookup` -> `MtpDrafter` -> `DFlash`/`DSpark`).
    pub cascade_draft: crate::speculative::cascade::CascadeDraftResult,
    /// LBA-sorted `IoPool` prefetch tickets generated by `plan_draft_guided_prerouter_prefetch`.
    pub prefetch_batch: crate::speculative::moe_union_verify::DraftPrefetchBatch,
    /// Deduplicated `Class S` MoE expert union $\mathcal{U}_\ell(N)$ and transient quarantine assignments.
    pub union_plan: crate::speculative::moe_union_verify::MoeSpeculativeUnionPlan,
    /// Per-position `StreamMode::SoftMiss` shared-expert and hit-expert compensation scales.
    pub soft_miss_compensations:
        Vec<crate::speculative::moe_union_verify::SoftMissCompensationFactors>,
    /// Dual-state (`KdaRecurrentState` + `KdaConvState` + KV cache) rollback summary.
    pub dual_rollback: crate::speculative::moe_union_verify::DualHybridRollbackOutcome,
    /// Verified token batch result (`[accepted_drafts..., bonus_or_correction_token]`).
    pub round: SpeculativeRoundResult,
}

fn topk_softmax_routes(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|&(i1, s1), &(i2, s2)| s2.total_cmp(&s1).then_with(|| i1.cmp(&i2)));
    let take_k = k.min(indexed.len());
    let Some(top_slice) = indexed.get(..take_k) else {
        return Vec::new();
    };
    let max_score = top_slice
        .iter()
        .map(|&(_, s)| s)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0_f32;
    for &(_, s) in top_slice {
        sum_exp += (s - max_score).exp();
    }
    let inv_sum = if sum_exp > 0.0_f32 {
        1.0_f32 / sum_exp
    } else {
        1.0_f32
    };
    top_slice
        .iter()
        .map(|&(idx, s)| {
            let exp_id = usize_to_u32_zero_fallback(idx);
            let prob = if sum_exp > 0.0_f32 {
                (s - max_score).exp() * inv_sum
            } else {
                1.0_f32
            };
            (exp_id, prob)
        })
        .collect()
}

#[inline]
fn usize_to_u32_zero_fallback(val: usize) -> u32 {
    match u32::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, val, "u32 conversion fallback to 0");
            0
        }
    }
}

#[inline]
fn usize_to_u16_zero_fallback(val: usize) -> u16 {
    match u16::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, val, "u16 conversion fallback to 0");
            0
        }
    }
}

#[inline]
fn u32_to_usize_zero_fallback(val: u32) -> usize {
    match usize::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, val, "usize conversion fallback to 0");
            0
        }
    }
}

pub(in crate::speculative) fn gather_projected_embedding(
    model: &Model,
    token: u32,
    feat_hidden: usize,
) -> Result<Vec<f32>> {
    let embed_dim = model.word_embeddings.in_features.max(1);
    let vocab_rows = model.word_embeddings.out_features.max(1);
    let bounded_tok = usize_to_u32_zero_fallback((token as usize) % vocab_rows);
    let mut emb_row = vec![0.0_f32; embed_dim];
    model
        .word_embeddings
        .embed_gather(&[bounded_tok], None, &mut emb_row)?;
    let mut feat_vec = Vec::with_capacity(feat_hidden);
    for d_idx in 0..feat_hidden {
        let val = match emb_row.get(d_idx % embed_dim) {
            Some(&v) => v,
            None => 0.0,
        };
        feat_vec.push(val);
    }
    Ok(feat_vec)
}

fn finalize_class_s_dual_hybrid_rollback(
    ctx: &mut SpeculativeVerifyContext<'_>,
    anchor_seq_len: usize,
    round: &SpeculativeRoundResult,
    kda_anchor_snapshot: Option<(KdaRecurrentState, KdaConvState, KdaConvState, KdaConvState)>,
) -> crate::speculative::moe_union_verify::DualHybridRollbackOutcome {
    use flm_model::modules::kda::state::KdaSpeculativeStateRing;

    use crate::speculative::moe_union_verify::{
        rollback_dual_hybrid_qkv_state, rollback_dual_hybrid_state,
    };

    if let Some((snap_ssm, snap_q, snap_k, snap_v)) = kda_anchor_snapshot
        && let Some(LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        }) = ctx
            .state
            .model_state
            .layers
            .iter_mut()
            .find(|l| matches!(l, LayerState::Kda { .. }))
    {
        let qkv_conv_len = snap_q.buffer.len() + snap_k.buffer.len() + snap_v.buffer.len();
        let mut kda_ring =
            KdaSpeculativeStateRing::new(round.drafts_proposed, snap_ssm.state.len(), qkv_conv_len);
        for step_idx in 0..=round.drafts_proposed {
            let src_ssm = if step_idx == 0 { &snap_ssm } else { &*ssm };
            let src_q = if step_idx == 0 { &snap_q } else { &*conv_q };
            let src_k = if step_idx == 0 { &snap_k } else { &*conv_k };
            let src_v = if step_idx == 0 { &snap_v } else { &*conv_v };
            let saved = kda_ring.capture_step_qkv(step_idx, src_ssm, src_q, src_k, src_v);
            debug_assert!(saved, "kda_ring must have capacity for step_idx");
        }
        rollback_dual_hybrid_qkv_state(
            (anchor_seq_len, round.drafts_proposed, round.drafts_accepted),
            ssm,
            (conv_q, conv_k, conv_v),
            &kda_ring,
            None,
            None,
        )
    } else {
        let mut ssm = KdaRecurrentState::with_dim(
            ctx.model.config.num_attention_heads.max(1),
            ctx.model.config.head_dim.max(1),
        );
        let mut conv = KdaConvState::with_dim(ctx.model.config.hidden_size.max(1));
        let mut kda_ring = KdaSpeculativeStateRing::for_states(round.drafts_proposed, &ssm, &conv);
        for step_idx in 0..=round.drafts_proposed {
            let saved = kda_ring.capture_step(step_idx, &ssm, &conv);
            debug_assert!(saved, "kda_ring must have capacity for step_idx");
        }
        rollback_dual_hybrid_state(
            (anchor_seq_len, round.drafts_proposed, round.drafts_accepted),
            &mut ssm,
            &mut conv,
            &kda_ring,
            None,
            None,
        )
    }
}

/// Execute a co-designed `Class S` hybrid MoE speculative draft-and-verify round (`L120.G.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if target model verification or sampling fails.
pub fn verify_speculative_draft_batch_with_class_s_moe_union(
    ctx: &mut SpeculativeVerifyContext<'_>,
    cascade: &mut crate::speculative::cascade::SpeculativeCascadeDrafter,
    depth_controller: &mut crate::speculative::ev_controller::SpeculativeDepthController,
    health: &crate::speculative::ev_controller::StreamingHealthSnapshot,
    tapped_hidden: &[&[f32]],
    prerouter: &flm_model::modules::prerouter::BatchedPrerouter,
) -> Result<ClassSMoeUnionVerifyReport> {
    verify_class_s_moe_union_with_optional_frontier(
        ctx,
        cascade,
        depth_controller,
        (health, prerouter),
        tapped_hidden,
        None,
    )
}

fn resolve_class_s_resident_experts(
    state: &SessionState,
    primary_layer: usize,
    num_experts: usize,
) -> (Vec<bool>, Vec<(u16, u16)>) {
    let primary_layer_u16 = usize_to_u16_zero_fallback(primary_layer);
    let mut resident_mask = vec![false; num_experts];
    let mut resident_pairs = Vec::new();
    if let Some(residency) = state.residency() {
        for (exp_idx, slot) in resident_mask.iter_mut().enumerate() {
            if matches!(
                residency.peek(
                    flm_common::LayerIdx::new(primary_layer),
                    flm_common::ExpertId::new(exp_idx),
                ),
                flm_stream::Residency::Resident(_)
            ) {
                *slot = true;
                resident_pairs.push((primary_layer_u16, usize_to_u16_zero_fallback(exp_idx)));
            }
        }
    }
    if resident_pairs.is_empty() {
        if let Some(Some(prev)) = state.model_state.prev_topk.get(primary_layer) {
            for &exp_idx in prev {
                if let Some(slot) = resident_mask.get_mut(exp_idx) {
                    *slot = true;
                    resident_pairs.push((primary_layer_u16, usize_to_u16_zero_fallback(exp_idx)));
                }
            }
        }
        if resident_pairs.is_empty()
            && let Some(slot0) = resident_mask.get_mut(0)
        {
            *slot0 = true;
            resident_pairs.push((primary_layer_u16, 0));
        }
    }
    (resident_mask, resident_pairs)
}

fn execute_class_s_deferred_frontier_round(
    ctx: &mut SpeculativeVerifyContext<'_>,
    frontier_slot: &mut Option<u32>,
    draft_tokens: &[u32],
    draft_probs: &[Option<f32>],
) -> Result<SpeculativeRoundResult> {
    let capped_k = cap_draft_depth_by_miss_mask(
        draft_tokens.len().min(ctx.policy.max_draft_tokens),
        0,
        ctx.policy.class_s_max_miss_popcount,
    );
    let active_drafts = draft_tokens.get(..capped_k).unwrap_or(draft_tokens);
    let active_probs = draft_probs.get(..capped_k).unwrap_or(draft_probs);
    ctx.engine_metrics.total_forward_passes =
        ctx.engine_metrics.total_forward_passes.saturating_add(1);
    let outcome = if let Some(t_front) = frontier_slot.take() {
        let base_seq_len = ctx.state.step;
        if active_probs.iter().all(Option::is_none) {
            let (round, next_frontier_tok) =
                crate::speculative::execute_speculative_round_m_plus_1_gpu(
                    ctx.model,
                    t_front,
                    active_drafts,
                    ctx.state,
                    ctx.current_logits,
                    ctx.sampling_options,
                    &mut ctx.engine_metrics.speculative,
                )?;
            crate::speculative::DeferredFrontierRoundOutcome {
                round,
                next_frontier_tok,
                base_seq_len,
            }
        } else {
            crate::speculative::execute_speculative_round_m_plus_1_with_probs(
                ctx.model,
                (t_front, active_drafts, active_probs),
                ctx.state,
                ctx.current_logits,
                ctx.sampling_options,
                &mut ctx.engine_metrics.speculative,
            )?
        }
    } else {
        crate::speculative::deferred_frontier::execute_initial_round_deferred_frontier(
            ctx.model,
            active_drafts,
            active_probs,
            ctx.state,
            ctx.current_logits,
            ctx.sampling_options,
            &mut ctx.engine_metrics.speculative,
        )?
    };
    *frontier_slot = Some(outcome.next_frontier_tok);
    ctx.kv_cache.refresh(ctx.state);
    if outcome.round.drafts_accepted < outcome.round.drafts_proposed {
        ctx.engine_metrics.partial_rejection_rounds = ctx
            .engine_metrics
            .partial_rejection_rounds
            .saturating_add(1);
        if outcome.round.drafts_accepted == 2 && outcome.round.drafts_proposed == 6 {
            ctx.engine_metrics.two_of_six_rejection_rounds = ctx
                .engine_metrics
                .two_of_six_rejection_rounds
                .saturating_add(1);
        }
    }
    ctx.engine_metrics.draft_tokens_proposed = ctx
        .engine_metrics
        .draft_tokens_proposed
        .saturating_add(outcome.round.drafts_proposed);
    ctx.engine_metrics.draft_tokens_accepted = ctx
        .engine_metrics
        .draft_tokens_accepted
        .saturating_add(outcome.round.drafts_accepted);
    ctx.engine_metrics.total_tokens_generated = ctx
        .engine_metrics
        .total_tokens_generated
        .saturating_add(outcome.round.tokens.len());
    Ok(outcome.round)
}

pub(in crate::speculative) fn verify_class_s_moe_union_with_optional_frontier(
    ctx: &mut SpeculativeVerifyContext<'_>,
    cascade: &mut crate::speculative::cascade::SpeculativeCascadeDrafter,
    depth_controller: &mut crate::speculative::ev_controller::SpeculativeDepthController,
    (health, prerouter): (
        &crate::speculative::ev_controller::StreamingHealthSnapshot,
        &flm_model::modules::prerouter::BatchedPrerouter,
    ),
    tapped_hidden: &[&[f32]],
    mut pending_frontier: Option<&mut Option<u32>>,
) -> Result<ClassSMoeUnionVerifyReport> {
    use flm_model::modules::prerouter::PrerouterHead;

    use crate::speculative::moe_union_verify::{
        DEFAULT_SHARED_EXPERT_ALPHA_LAYER, DEFAULT_SOFT_MISS_EPS_0, DEFAULT_SOFT_MISS_GAMMA,
        DEFAULT_SOFT_MISS_NORM_EPS, compute_moe_speculative_expert_union,
        compute_soft_miss_shared_expert_compensation, plan_draft_guided_prerouter_prefetch,
    };
    const FALLBACK_SLOT_BYTES_U32: u32 = 1_327_104;
    const DEFAULT_DRAFT_CONFIDENCE: f32 = 0.5;
    const NOMINAL_TARGET_STEP_COST_MS: f64 = 1.0;
    const NOMINAL_DRAFT_TOKEN_COST_MS: f64 = 0.2;

    let (recommended_depth, drafter_choice) =
        depth_controller.recommend_depth_with_streaming_health(health, true, true);
    let max_k = recommended_depth.min(ctx.policy.max_draft_tokens);
    let held_frontier = pending_frontier.as_deref().and_then(|opt| *opt);
    let mut history_buf;
    let draft_history: &[u32] = if let Some(t_front) = held_frontier {
        history_buf = Vec::with_capacity(ctx.state.token_history.len() + 1);
        history_buf.extend_from_slice(&ctx.state.token_history);
        history_buf.push(t_front);
        &history_buf
    } else {
        &ctx.state.token_history
    };
    let cascade_draft = cascade.draft_with_tier_report(draft_history, tapped_hidden, max_k, true);

    let num_experts = prerouter.num_experts.max(2);
    let feat_hidden = prerouter.feat_dim.saturating_sub(2 * num_experts).max(1);
    let mut draft_embeddings = Vec::with_capacity(cascade_draft.tokens.len());
    for &tok in &cascade_draft.tokens {
        draft_embeddings.push(gather_projected_embedding(ctx.model, tok, feat_hidden)?);
    }
    let primary_layer = match prerouter.owner_layers.first() {
        Some(&v) => v,
        None => 0,
    };
    let (resident_mask, resident_pairs) =
        resolve_class_s_resident_experts(ctx.state, primary_layer, num_experts);

    let slot_bytes = match u32::try_from(flm_model::modules::prerouter::EDGE0_EXPERT_SLOT_BYTES) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "EDGE0_EXPERT_SLOT_BYTES u32 conversion fallback");
            FALLBACK_SLOT_BYTES_U32
        }
    };
    let top_k = 2usize.min(num_experts);
    let prefetch_batch = plan_draft_guided_prerouter_prefetch(
        &draft_embeddings,
        prerouter,
        top_k,
        &resident_pairs,
        slot_bytes,
    );

    let total_batch_tokens = 1 + cascade_draft.tokens.len();
    let num_heads = prerouter.num_heads().max(1);
    let mut stacked_feats = vec![0.0_f32; num_heads.saturating_mul(prerouter.feat_dim)];
    let mut prerouter_logits = vec![0.0_f32; num_heads.saturating_mul(num_experts)];
    let anchor_tok = match ctx.state.token_history.last() {
        Some(&v) => v,
        None => 0,
    };
    let anchor_emb = if let Some(h_slice) = ctx
        .state
        .model_state
        .current_hidden_slice(ctx.model.config.hidden_size)
        .or_else(|| tapped_hidden.last().copied())
        && !h_slice.is_empty()
    {
        (0..feat_hidden)
            .map(|i| match h_slice.get(i % h_slice.len()) {
                Some(&v) => v,
                None => 0.0,
            })
            .collect()
    } else {
        gather_projected_embedding(ctx.model, anchor_tok, feat_hidden)?
    };

    let mut per_token_topk = Vec::with_capacity(total_batch_tokens);
    let mut prev_topk_ids: Option<Vec<usize>> = ctx
        .state
        .model_state
        .prev_topk
        .get(primary_layer)
        .and_then(Clone::clone);
    for emb in std::iter::once(&anchor_emb).chain(draft_embeddings.iter()) {
        let feat_vec = PrerouterHead::build_features_with_experts(
            emb,
            num_experts,
            prev_topk_ids.as_deref(),
            None,
        );
        for head_idx in 0..num_heads {
            let dst_start = head_idx.saturating_mul(prerouter.feat_dim);
            let dst_end = dst_start.saturating_add(prerouter.feat_dim);
            if let Some(dst) = stacked_feats.get_mut(dst_start..dst_end)
                && dst.len() == feat_vec.len()
            {
                dst.copy_from_slice(&feat_vec);
            }
        }
        prerouter.forward(&stacked_feats, &mut prerouter_logits);
        let head0_logits: &[f32] = match prerouter_logits.get(..num_experts) {
            Some(slice) => slice,
            None => &[],
        };
        let routes = topk_softmax_routes(head0_logits, top_k);
        prev_topk_ids = Some(
            routes
                .iter()
                .map(|&(id, _)| u32_to_usize_zero_fallback(id))
                .collect(),
        );
        per_token_topk.push(routes);
    }

    let union_plan = compute_moe_speculative_expert_union(
        &per_token_topk,
        &resident_mask,
        &cascade_draft.confidences,
        depth_controller.quarantine_mut(),
    );

    let mut soft_miss_compensations = Vec::with_capacity(total_batch_tokens);
    for (pos_idx, routes) in per_token_topk.iter().enumerate() {
        let conf = if pos_idx == 0 {
            1.0_f32
        } else {
            match cascade_draft.confidences.get(pos_idx - 1) {
                Some(&c) => c,
                None => DEFAULT_DRAFT_CONFIDENCE,
            }
        };
        soft_miss_compensations.push(compute_soft_miss_shared_expert_compensation(
            pos_idx,
            conf,
            routes,
            &resident_mask,
            (
                DEFAULT_SOFT_MISS_EPS_0,
                DEFAULT_SOFT_MISS_GAMMA,
                DEFAULT_SHARED_EXPERT_ALPHA_LAYER,
                DEFAULT_SOFT_MISS_NORM_EPS,
            ),
        ));
    }

    let anchor_seq_len = SpeculativeKvCache::inspect_session_seq_len(ctx.state);
    let kda_anchor_snapshot = ctx.state.model_state.layers.iter().find_map(|l| match l {
        LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        } => Some((ssm.clone(), conv_q.clone(), conv_k.clone(), conv_v.clone())),
        _ => None,
    });
    let draft_probs: Vec<Option<f32>> = cascade_draft
        .confidences
        .iter()
        .copied()
        .map(Some)
        .collect();
    let round = if let Some(ref mut frontier_slot) = pending_frontier {
        execute_class_s_deferred_frontier_round(
            ctx,
            frontier_slot,
            &cascade_draft.tokens,
            &draft_probs,
        )?
    } else {
        verify_speculative_draft_batch_with_probs(ctx, &cascade_draft.tokens, &draft_probs, 0)?
    };
    cascade.on_verification_round(round.drafts_accepted, round.drafts_proposed);
    let recorded = depth_controller.record_round(
        round.drafts_proposed,
        round.drafts_accepted,
        NOMINAL_TARGET_STEP_COST_MS,
        NOMINAL_DRAFT_TOKEN_COST_MS,
    );
    tracing::trace!(next_depth = recorded, "Recorded adaptive speculative depth");
    let dual_rollback =
        finalize_class_s_dual_hybrid_rollback(ctx, anchor_seq_len, &round, kda_anchor_snapshot);

    Ok(ClassSMoeUnionVerifyReport {
        recommended_depth,
        drafter_choice,
        cascade_draft,
        prefetch_batch,
        union_plan,
        soft_miss_compensations,
        dual_rollback,
        round,
    })
}

impl crate::constrained::JsonAutomaton {
    /// Returns `true` if `text` is a valid transition from `state`.
    #[must_use]
    pub fn is_token_allowed(&self, state: &crate::constrained::AutomatonState, text: &str) -> bool {
        self.transition_str(state, text).is_some()
    }
}
