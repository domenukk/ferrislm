//! Speculative decoding, verification, and prompt lookup drafter (`docs/design/numerics_and_quant.md` §6.10, L24.6–L24.9).
//!
//! Provides the [`Drafter`] trait, [`PromptLookupDrafter`], [`SpeculativeMetrics`],
//! and speculative verification with deferred commit for KDA recurrent state.

pub mod cascade;
pub mod deferred_frontier;
pub mod dispatch;
pub mod drafters;
pub mod ev_controller;
pub mod external_drafter;
pub mod generate;
pub mod governor;
pub mod gpu_verify;
pub mod moe_union_verify;
pub mod ngram_index;
pub mod prompt_lookup;
pub mod sampler_grammar_rollback;
pub mod tier0;
pub mod tree_verifier;

pub use cascade::*;
pub use deferred_frontier::{
    DeferredFrontierRoundOutcome, execute_speculative_round_m_plus_1_gpu,
    execute_speculative_round_m_plus_1_with_probs,
};
pub use dispatch::*;
pub use drafters::{
    MTP_PENDING_FLUSH_TOKENS, MtpDrafter, MtpLookaheadPair, StagedSpeculativePrerouterRoutes,
    encode_mtp_lookahead_key,
};
pub use ev_controller::{
    AcceptanceModel, BASE_PROBE_INTERVAL, CostModel, DEFAULT_ACCEPTANCE_EWMA_ALPHA,
    DEFAULT_ACCEPTANCE_MIN_SAMPLES, DEFAULT_COST_CLAMP_FRACTION, DEFAULT_COST_EWMA_ALPHA,
    DEFAULT_INITIAL_ACCEPTANCE_RATE, MAX_PROBE_INTERVAL, QuarantinedExpertEntry,
    SpeculativeDepthController, SpeculativeSlotQuarantine, compute_class_s_max_depth,
};
pub use external_drafter::{
    DEFAULT_EXTERNAL_DRAFT_K, DEFAULT_EXTERNAL_DRAFT_MIN, DEFAULT_EXTERNAL_DRAFT_P_MIN,
    ExternalDraftConfig, ExternalModelDrafter, compute_tokenizer_digest, tokenizer_digest,
    verify_tokenizer_digest,
};
use flm_common::Result;
pub use flm_common::policy::SlotPinClass;
use flm_model::model::Model;
pub use generate::{
    DEFAULT_CLASS_S_MAX_MISS_POPCOUNT, DEFAULT_SPECULATIVE_MAX_DRAFT_TOKENS, KdaLayerAnchor,
    KdaSequenceAnchor, KdaStateAnchorController, NGRAM_SESSION_CACHE_BUCKETS,
    NGRAM_SESSION_CACHE_BYTES, NgramSessionCache, SpeculativeEngineMetrics, SpeculativeKvCache,
    SpeculativeRollbackPolicy, SpeculativeVerifyContext, cap_draft_depth_by_miss_mask,
    verify_speculative_draft_batch, verify_speculative_draft_batch_with_probs,
};
pub use governor::{
    AdaptiveDraftGovernor, GovernorConfig, compute_shannon_entropy, last_governor_draft_len,
};
pub use gpu_verify::{
    ActiveGpuSpecSnapshotGuard, GpuSpeculativeRoundSnapshots, ModelGpuSpeculativeExt,
    forward_batch_all_logits_gpu_into, gpu_speculative_verify_scratch_allocations_total,
    reset_gpu_speculative_verify_scratch_allocations_total,
};
pub use moe_union_verify::*;
pub use ngram_index::{NgramFingerprintTable, hash_3gram};
pub use prompt_lookup::*;
pub use sampler_grammar_rollback::*;
pub use tier0::{
    DEFAULT_TIER0_SPECULATIVE_MAX_K, ENV_NO_SPECULATIVE, Tier0PromptNgramDrafter,
    is_tier0_speculative_default_enabled, set_tier0_speculative_default_enabled,
    tier0_depth_controller,
};

use crate::{decode::decode_step, sampling::SamplingOptions, state::SessionState};

/// Verify a single draft token using Leviathan et al. (2023) rejection sampling.
///
/// Accepts `draft_tok` when $u < \min(1, p(\text{draft\_tok}) / q(\text{draft\_tok}))$,
/// and on rejection resamples a correction token from the normalized residual distribution
/// $p'(x) = \text{norm}(\max(0, p(x) - q(x)))$.
///
/// # Errors
/// Returns [`flm_common::Error`] if all logits are NaN or $-\infty$.
pub fn leviathan_verify_or_resample(
    state: &SessionState,
    logits: &mut [f32],
    history: &[u32],
    draft_tok: u32,
    draft_prob_override: Option<f32>,
    sampling_options: &SamplingOptions,
) -> Result<(bool, u32)> {
    use fast_rands::{Rand as _, RomuDuoJrRand};
    const MIN_DRAFT_PROB: f32 = 1e-9;
    const MAX_DRAFT_PROB: f32 = 1.0;
    const RNG_SHIFT_BITS: u32 = 40;
    const RNG_MANTISSA_DIVISOR: f64 = 16_777_216.0;

    let is_greedy = sampling_options.greedy
        || sampling_options.temperature <= 0.0
        || !sampling_options.temperature.is_finite()
        || sampling_options.top_k == Some(1);
    if is_greedy {
        let sampled = state.sample_token_step_with_workspace(
            logits,
            history,
            sampling_options,
            None,
            None,
        )?;
        return Ok((sampled == draft_tok, sampled));
    }

    state.apply_sampling_chain_with_workspace(logits, history, sampling_options)?;

    let mut max_val = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if !v.is_nan() && v > max_val {
            max_val = v;
        }
    }
    if max_val <= f32::NEG_INFINITY {
        return Err(flm_common::Error::NanPoisoning(
            "All logits are NaN or -infinity during speculative verification".to_owned(),
        ));
    }

    let draft_idx = draft_tok as usize;
    let mut sum_exp = 0.0_f64;
    let mut p_draft_unnorm = 0.0_f64;
    let mut valid_count = 0usize;
    for (idx, v) in logits.iter_mut().enumerate() {
        let exp_val = if !v.is_nan() && *v > f32::NEG_INFINITY {
            let e = (*v - max_val).exp();
            if e.is_finite() && e > 0.0 { e } else { 0.0 }
        } else {
            0.0
        };
        *v = exp_val;
        if exp_val > 0.0 {
            valid_count = valid_count.saturating_add(1);
            let e_f64 = f64::from(exp_val);
            sum_exp += e_f64;
            if idx == draft_idx {
                p_draft_unnorm = e_f64;
            }
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return Err(flm_common::Error::NanPoisoning(
            "Invalid target probability mass during speculative verification".to_owned(),
        ));
    }

    let inv_sum_exp = 1.0 / sum_exp;
    let p_draft = p_draft_unnorm * inv_sum_exp;
    let raw_draft_prob = match draft_prob_override {
        Some(p) => p,
        None => MAX_DRAFT_PROB,
    };
    let q_draft = f64::from(raw_draft_prob.clamp(MIN_DRAFT_PROB, MAX_DRAFT_PROB));
    let other_support = valid_count.saturating_sub(usize::from(p_draft_unnorm > 0.0));
    let q_other = if other_support > 0 && q_draft < 1.0 {
        let other_f64 = match u32::try_from(other_support) {
            Ok(n) => f64::from(n),
            Err(err) => {
                tracing::debug!(%err, other_support, "other_support exceeded u32::MAX");
                f64::from(u32::MAX)
            }
        };
        (1.0 - q_draft) / other_f64
    } else {
        0.0_f64
    };

    let accept_ratio = (p_draft / q_draft).min(1.0);
    let step_seed = crate::sampling::resolve_step_seed(sampling_options.seed, history.len());
    let mut rng = RomuDuoJrRand::with_seed(step_seed);
    let u_accept_u32 = match u32::try_from(rng.next() >> RNG_SHIFT_BITS) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "rng u32 conversion fallback");
            0
        }
    };
    let u_accept = f64::from(u_accept_u32) / RNG_MANTISSA_DIVISOR;
    if u_accept < accept_ratio {
        return Ok((true, draft_tok));
    }

    // Reuse cached in-place exp weights from Pass 1 (zero redundant exp() calls, zero heap allocations).
    let mut residual_sum = 0.0_f64;
    for (idx, &exp_val) in logits.iter().enumerate() {
        if exp_val > 0.0 {
            let p_x = f64::from(exp_val) * inv_sum_exp;
            let q_x = if idx == draft_idx { q_draft } else { q_other };
            residual_sum += (p_x - q_x).max(0.0);
        }
    }
    if residual_sum <= 0.0 || !residual_sum.is_finite() {
        return Ok((true, draft_tok));
    }

    let u_resample_u32 = match u32::try_from(rng.next() >> RNG_SHIFT_BITS) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "rng u32 conversion fallback");
            0
        }
    };
    let u_resample = f64::from(u_resample_u32) / RNG_MANTISSA_DIVISOR;
    let threshold = u_resample * residual_sum;
    let mut cumsum = 0.0_f64;
    let mut chosen_idx = draft_idx;
    for (idx, &exp_val) in logits.iter().enumerate() {
        if exp_val > 0.0 {
            let p_x = f64::from(exp_val) * inv_sum_exp;
            let q_x = if idx == draft_idx { q_draft } else { q_other };
            let res = (p_x - q_x).max(0.0);
            if res > 0.0 {
                chosen_idx = idx;
                cumsum += res;
                if cumsum >= threshold {
                    break;
                }
            }
        }
    }
    let resampled_tok =
        u32::try_from(chosen_idx).map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    Ok((false, resampled_tok))
}

/// Execute one speculative verification round over candidate draft tokens (`docs/design/numerics_and_quant.md` §6.10, L24.6, L24.8).
///
/// Uses deferred commit to guarantee that KDA recurrent state is updated *only* over
/// the accepted prefix plus the correction token, preserving bit-exact equivalence to serial
/// execution without requiring recurrent state rewinds or snapshots.
///
/// # Errors
/// Returns [`flm_common::Error`] if decode step forward evaluation fails.
pub fn execute_speculative_round(
    model: &Model,
    drafts: &[u32],
    state: &mut SessionState,
    current_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<SpeculativeRoundResult> {
    execute_speculative_round_with_probs(
        model,
        drafts,
        &[],
        state,
        current_logits,
        sampling_options,
        metrics,
    )
}

/// Execute one speculative verification round over candidate draft tokens with optional per-token
/// proposal probabilities `draft_probs` ($`q(y_i)`$) (`L164.E.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if decode step forward evaluation fails.
pub fn execute_speculative_round_with_probs(
    model: &Model,
    drafts: &[u32],
    draft_probs: &[Option<f32>],
    state: &mut SessionState,
    current_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<SpeculativeRoundResult> {
    let prev_cpu_logits_required = state.is_cpu_logits_required();
    let is_stochastic =
        !sampling_options.to_sampling_params().is_greedy() && sampling_options.top_k != Some(1);
    if is_stochastic {
        state.set_cpu_logits_required(true);
    }
    let res = execute_speculative_round_with_probs_inner(
        model,
        drafts,
        draft_probs,
        state,
        current_logits,
        sampling_options,
        metrics,
    );
    if is_stochastic {
        state.set_cpu_logits_required(prev_cpu_logits_required);
    }
    res
}

fn execute_gpu_speculative_round_inner(
    model: &Model,
    drafts: &[u32],
    draft_probs: &[Option<f32>],
    state: &mut SessionState,
    current_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<SpeculativeRoundResult> {
    const DEFAULT_DRAFT_PROB_F64: f64 = 1.0;
    let first_draft = match drafts.first() {
        Some(&d) => d,
        None => 0,
    };
    let first_prob_f64 = match draft_probs.first().copied().flatten() {
        Some(p) => f64::from(p),
        None => DEFAULT_DRAFT_PROB_F64,
    };
    let vocab_size = model.config.vocab_size;
    let base_seq_len = state.step;
    inc_speculative_batched_verify_calls();
    let (mut batch_logits, snapshot_guard) =
        model.forward_batch_all_logits_gpu(drafts, base_seq_len, state)?;
    let effective_base_seq_len = state.step.saturating_sub(drafts.len());
    let pre_verify_history_len = state.token_history.len().saturating_sub(drafts.len());

    let CpuBatchedDraftVerification {
        mut emitted_tokens,
        drafts_accepted,
        mut correction_or_bonus_tok,
        history_scratch,
        mut staged_routes,
    } = verify_cpu_batched_drafts(
        state,
        pre_verify_history_len,
        (drafts, draft_probs),
        &mut batch_logits,
        vocab_size,
        sampling_options,
        first_draft,
    )?;

    if drafts_accepted == drafts.len() {
        let last_start = (drafts.len() - 1).saturating_mul(vocab_size);
        let last_end = drafts.len().saturating_mul(vocab_size);
        if let Some(logits_last) = batch_logits.get_mut(last_start..last_end) {
            correction_or_bonus_tok = state.sample_token_step_with_workspace(
                logits_last,
                &history_scratch,
                sampling_options,
                None,
                None,
            )?;
        }
    } else {
        let accepted_seq_len = effective_base_seq_len.saturating_add(drafts_accepted);
        state.truncate_to(accepted_seq_len)?;
    }
    snapshot_guard.finish();

    decode_step(model, correction_or_bonus_tok, state, current_logits)?;
    staged_routes.rewind_to_accepted(drafts_accepted, state, Some(model));
    state.stage_prerouter(model);
    emitted_tokens.push(correction_or_bonus_tok);
    metrics.record_round(drafts.len(), drafts_accepted, Some(first_prob_f64));
    Ok(SpeculativeRoundResult {
        tokens: emitted_tokens,
        drafts_accepted,
        drafts_proposed: drafts.len(),
    })
}

struct CpuBatchedDraftVerification {
    emitted_tokens: Vec<u32>,
    drafts_accepted: usize,
    correction_or_bonus_tok: u32,
    history_scratch: Vec<u32>,
    staged_routes: StagedSpeculativePrerouterRoutes,
}

fn verify_cpu_batched_drafts(
    state: &SessionState,
    pre_verify_history_len: usize,
    (drafts, draft_probs): (&[u32], &[Option<f32>]),
    batch_logits: &mut [f32],
    vocab_size: usize,
    sampling_options: &SamplingOptions,
    first_draft: u32,
) -> Result<CpuBatchedDraftVerification> {
    let mut staged_routes = StagedSpeculativePrerouterRoutes::with_capacity(drafts.len());
    staged_routes.record_position(state);

    let mut emitted_tokens = Vec::with_capacity(drafts.len() + 1);
    emitted_tokens.push(first_draft);
    let mut drafts_accepted = 1usize;
    let mut history_scratch = state
        .token_history
        .get(..pre_verify_history_len)
        .unwrap_or(&state.token_history)
        .to_vec();
    history_scratch.push(first_draft);

    let mut correction_or_bonus_tok = 0u32;
    for (idx, &draft_tok) in drafts.iter().enumerate().skip(1) {
        let row_start = (idx - 1).saturating_mul(vocab_size);
        let row_end = idx.saturating_mul(vocab_size);
        let Some(logits_prev) = batch_logits.get_mut(row_start..row_end) else {
            break;
        };
        let step_prob = draft_probs.get(idx).copied().flatten();
        let (accepted_step, sampled_tok) = leviathan_verify_or_resample(
            state,
            logits_prev,
            &history_scratch,
            draft_tok,
            step_prob,
            sampling_options,
        )?;
        if accepted_step {
            emitted_tokens.push(draft_tok);
            history_scratch.push(draft_tok);
            staged_routes.record_position(state);
            drafts_accepted += 1;
        } else {
            correction_or_bonus_tok = sampled_tok;
            break;
        }
    }
    Ok(CpuBatchedDraftVerification {
        emitted_tokens,
        drafts_accepted,
        correction_or_bonus_tok,
        history_scratch,
        staged_routes,
    })
}

fn execute_speculative_round_with_probs_inner(
    model: &Model,
    drafts: &[u32],
    draft_probs: &[Option<f32>],
    state: &mut SessionState,
    current_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<SpeculativeRoundResult> {
    const DEFAULT_FIRST_PROB: f32 = 1.0;
    state.set_sampling_options(*sampling_options);
    if drafts.is_empty() {
        let token = state.sample_token_step_with_workspace(
            current_logits,
            &state.token_history,
            sampling_options,
            None,
            None,
        )?;
        decode_step(model, token, state, current_logits)?;
        state.stage_prerouter(model);
        metrics.record_round(0, 0, None);
        return Ok(SpeculativeRoundResult {
            tokens: vec![token],
            drafts_accepted: 0,
            drafts_proposed: 0,
        });
    }

    let first_draft = match drafts.first() {
        Some(&d) => d,
        None => 0,
    };
    let first_prob = draft_probs.first().copied().flatten();
    let (accepted_0, expected_tok_0) = leviathan_verify_or_resample(
        state,
        current_logits,
        &state.token_history,
        first_draft,
        first_prob,
        sampling_options,
    )?;
    let first_prob_val = match first_prob {
        Some(p) => p,
        None => DEFAULT_FIRST_PROB,
    };
    if !accepted_0 {
        decode_step(model, expected_tok_0, state, current_logits)?;
        state.stage_prerouter(model);
        metrics.record_round(drafts.len(), 0, Some(f64::from(first_prob_val)));
        return Ok(SpeculativeRoundResult {
            tokens: vec![expected_tok_0],
            drafts_accepted: 0,
            drafts_proposed: drafts.len(),
        });
    }

    let is_gpu_session = !state.force_cpu
        && model
            .context
            .as_ref()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none();
    if is_gpu_session {
        return execute_gpu_speculative_round_inner(
            model,
            drafts,
            draft_probs,
            state,
            current_logits,
            sampling_options,
            metrics,
        );
    }

    let vocab_size = model.config.vocab_size;
    let mut kv_cache = SpeculativeKvCache::from_session(state);
    let base_seq_len = kv_cache.seq_len();
    let has_kda = state
        .model_state
        .layers
        .iter()
        .any(|l| matches!(l, flm_model::LayerState::Kda { .. }));
    let mut kda_state = KdaStateAnchorController::new();
    if has_kda {
        kda_state.capture_anchor(state, base_seq_len);
    }

    inc_speculative_batched_verify_calls();
    let mut batch_logits = vec![0.0_f32; drafts.len().saturating_mul(vocab_size)];
    model.forward_batch_all_logits(drafts, &mut state.model_state, &mut batch_logits)?;
    kv_cache.refresh(state);

    let CpuBatchedDraftVerification {
        mut emitted_tokens,
        drafts_accepted,
        mut correction_or_bonus_tok,
        history_scratch,
        mut staged_routes,
    } = verify_cpu_batched_drafts(
        state,
        state.token_history.len(),
        (drafts, draft_probs),
        &mut batch_logits,
        vocab_size,
        sampling_options,
        first_draft,
    )?;

    if drafts_accepted == drafts.len() {
        let last_start = (drafts.len() - 1).saturating_mul(vocab_size);
        let last_end = drafts.len().saturating_mul(vocab_size);
        if let Some(logits_last) = batch_logits.get_mut(last_start..last_end) {
            correction_or_bonus_tok = state.sample_token_step_with_workspace(
                logits_last,
                &history_scratch,
                sampling_options,
                None,
                None,
            )?;
        }
        state.step += drafts.len();
        state.token_history.extend_from_slice(drafts);
    } else {
        let accepted_seq_len = base_seq_len.saturating_add(drafts_accepted);
        let accepted_prefix = match drafts.get(..drafts_accepted) {
            Some(slice) => slice,
            None => drafts,
        };
        if has_kda {
            kv_cache.truncate(state, base_seq_len);
            kda_state.restore_anchor(state, base_seq_len)?;
            model.forward_layers_only(accepted_prefix, &mut state.model_state)?;
            kv_cache.refresh(state);
        } else {
            kv_cache.truncate(state, accepted_seq_len);
        }
        state.step += drafts_accepted;
        state.token_history.extend_from_slice(accepted_prefix);
    }

    decode_step(model, correction_or_bonus_tok, state, current_logits)?;
    staged_routes.rewind_to_accepted(drafts_accepted, state, Some(model));
    state.stage_prerouter(model);
    emitted_tokens.push(correction_or_bonus_tok);
    metrics.record_round(
        drafts.len(),
        drafts_accepted,
        Some(f64::from(first_prob_val)),
    );
    Ok(SpeculativeRoundResult {
        tokens: emitted_tokens,
        drafts_accepted,
        drafts_proposed: drafts.len(),
    })
}

/// Speculative token generator yielding tokens one at a time while executing single-pass
/// `M = k + 1` deferred-frontier speculative rounds (`docs/design/numerics_and_quant.md` §6.10, `L180.E`).
#[derive(Debug)]
pub struct SpeculativeTokenGenerator<'a> {
    engine: &'a crate::Engine,
    session: SessionState,
    workspace: SpeculativeVerifyWorkspace,
    drafter: Box<dyn Drafter + 'a>,
    max_k: usize,
    sampling_options: SamplingOptions,
    eos_id: u32,
    remaining_tokens: usize,
    finished: bool,
    buffer: Vec<u32>,
    buffer_idx: usize,
    pending_frontier_tok: Option<u32>,
    round_committed_base: usize,
    history_scratch: Vec<u32>,
    depth_controller: Option<SpeculativeDepthController>,
    flush_on_exhaustion: bool,
}

/// Generation options for speculative token streaming (`docs/design/numerics_and_quant.md` §6.10).
#[derive(Debug, Default, Clone, Copy)]
pub struct SpeculativeOptions<'a> {
    /// Optional generation config override.
    pub cfg_override: Option<&'a flm_common::GenerationConfig>,
    /// Maximum new tokens to generate.
    pub max_tokens: Option<usize>,
    /// Random seed for sampling.
    pub seed: Option<u64>,
    /// Whether to force greedy sampling.
    pub greedy: bool,
}

/// Execution parameters for [`SpeculativeTokenGenerator`] (`docs/design/numerics_and_quant.md` §6.10).
#[derive(Debug)]
pub struct SpeculativeExecutionParams<'a> {
    /// Token drafter implementation.
    pub drafter: Box<dyn Drafter + 'a>,
    /// Maximum lookahead draft tokens per round ($K$).
    pub max_k: usize,
    /// Sampling parameters.
    pub sampling_options: SamplingOptions,
    /// End-of-sequence token ID.
    pub eos_id: u32,
    /// Maximum tokens to generate.
    pub max_gen: usize,
}

impl<'a> SpeculativeTokenGenerator<'a> {
    /// Create a new speculative token generator.
    #[must_use]
    pub fn new(
        engine: &'a crate::Engine,
        session: SessionState,
        logits: Vec<f32>,
        params: SpeculativeExecutionParams<'a>,
    ) -> Self {
        let initial_k = params.max_k.max(1);
        let governor = AdaptiveDraftGovernor::new(GovernorConfig {
            min_draft_len: 1,
            max_draft_len: initial_k,
            initial_draft_len: initial_k,
            ..GovernorConfig::default()
        });
        let sampling_scratch = Vec::with_capacity(logits.len());
        Self {
            engine,
            session,
            workspace: SpeculativeVerifyWorkspace {
                logits,
                sampling_scratch,
                metrics: SpeculativeMetrics::default(),
                governor,
            },
            drafter: params.drafter,
            max_k: params.max_k,
            sampling_options: params.sampling_options,
            eos_id: params.eos_id,
            remaining_tokens: params.max_gen,
            finished: false,
            buffer: Vec::new(),
            buffer_idx: 0,
            pending_frontier_tok: None,
            round_committed_base: 0,
            history_scratch: Vec::new(),
            depth_controller: None,
            flush_on_exhaustion: true,
        }
    }

    /// Attach an online [`SpeculativeDepthController`] so zero-hit / creative prompts auto-park to
    /// `depth = 0` and repetitive prompts run full single-pass `M = K + 1` verification (`L190.C`).
    #[must_use]
    pub fn with_depth_controller(mut self, controller: SpeculativeDepthController) -> Self {
        self.depth_controller = Some(controller);
        self
    }

    /// Control whether exhausting `remaining_tokens` runs a trailing `decode_step` to commit the
    /// final deferred frontier token (`false` for fire-and-drop streaming calls, `L190.C`).
    #[must_use]
    pub const fn with_flush_on_exhaustion(mut self, flush: bool) -> Self {
        self.flush_on_exhaustion = flush;
        self
    }

    /// Borrow the attached [`SpeculativeDepthController`], if configured (`L190.C`).
    #[must_use]
    pub const fn depth_controller(&self) -> Option<&SpeculativeDepthController> {
        self.depth_controller.as_ref()
    }

    /// Return the buffered deferred frontier token (`Some(tok)`) pending for the next `M = k + 1` round.
    #[must_use]
    pub const fn pending_frontier_token(&self) -> Option<u32> {
        self.pending_frontier_tok
    }

    /// Commit any pending deferred frontier token into `self.session`.
    ///
    /// Ensures `session.step == session.token_history.len()` (`L180.E`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if stepping or truncating session state fails.
    pub fn flush_pending_frontier(&mut self) -> Result<()> {
        if self.buffer_idx < self.buffer.len() {
            let target_step = self.round_committed_base.saturating_add(self.buffer_idx);
            if self.session.step > target_step {
                self.session.truncate_to(target_step)?;
            }
            self.pending_frontier_tok = None;
            return Ok(());
        }
        if let Some(tok) = self.pending_frontier_token() {
            self.pending_frontier_tok = None;
            decode_step(
                &self.engine.model,
                tok,
                &mut self.session,
                &mut self.workspace.logits,
            )?;
            self.session.stage_prerouter(&self.engine.model);
        }
        Ok(())
    }

    /// Reference to current session state.
    #[must_use]
    pub const fn session(&self) -> &SessionState {
        &self.session
    }

    /// Mutable reference to current session state.
    pub const fn session_mut(&mut self) -> &mut SessionState {
        &mut self.session
    }

    /// Reference to accumulated speculative metrics.
    #[must_use]
    pub const fn metrics(&self) -> &SpeculativeMetrics {
        &self.workspace.metrics
    }

    /// Reference to the entropy-adaptive draft length governor (`L152.C.2`).
    #[must_use]
    pub const fn governor(&self) -> &AdaptiveDraftGovernor {
        &self.workspace.governor
    }
}

impl Iterator for SpeculativeTokenGenerator<'_> {
    type Item = Result<u32>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished || self.remaining_tokens == 0 {
            return None;
        }

        while self.buffer_idx >= self.buffer.len() {
            const MILLIS_PER_SEC: f64 = 1_000.0;
            let governed_k = self
                .workspace
                .governor
                .current_draft_length()
                .min(self.max_k);
            let controlled_k = match self.depth_controller.as_mut() {
                Some(ctrl) => ctrl.next_depth().min(self.max_k),
                None => governed_k,
            };
            let round_max_k = controlled_k
                .min(governed_k)
                .min(self.remaining_tokens.saturating_sub(1));
            let round_start = flm_common::Instant::now();
            let outcome = if let Some(t_front) = self.pending_frontier_tok.take() {
                self.history_scratch.clear();
                self.history_scratch
                    .extend_from_slice(&self.session.token_history);
                self.history_scratch.push(t_front);
                let drafts = if round_max_k == 0 {
                    Vec::new()
                } else {
                    self.drafter.draft(&self.history_scratch, round_max_k)
                };
                let draft_probs: Vec<Option<f32>> = (0..drafts.len())
                    .map(|i| self.drafter.draft_prob(i))
                    .collect();
                match self.workspace.verify_draft_tokens_m_plus_1(
                    &self.engine.model,
                    (t_front, &drafts, &draft_probs),
                    &mut self.session,
                    &self.sampling_options,
                ) {
                    Ok(mut out) => {
                        out.base_seq_len = out.base_seq_len.saturating_add(1);
                        out
                    }
                    Err(e) => {
                        self.finished = true;
                        return Some(Err(e));
                    }
                }
            } else {
                let drafts = if round_max_k == 0 {
                    Vec::new()
                } else {
                    self.drafter.draft(&self.session.token_history, round_max_k)
                };
                let draft_probs: Vec<Option<f32>> = (0..drafts.len())
                    .map(|i| self.drafter.draft_prob(i))
                    .collect();
                let out =
                    match deferred_frontier::execute_initial_round_deferred_frontier_with_scratch(
                        &self.engine.model,
                        (&drafts, &draft_probs),
                        &mut self.session,
                        (
                            &mut self.workspace.logits,
                            &mut self.workspace.sampling_scratch,
                        ),
                        &self.sampling_options,
                        &mut self.workspace.metrics,
                    ) {
                        Ok(out) => out,
                        Err(e) => {
                            self.finished = true;
                            return Some(Err(e));
                        }
                    };
                self.workspace.governor.record_draft_step(
                    out.round.drafts_proposed,
                    out.round.drafts_accepted,
                    &self.workspace.logits,
                );
                out
            };
            if let Some(ctrl) = self.depth_controller.as_mut() {
                let elapsed_ms = round_start.elapsed().as_secs_f64() * MILLIS_PER_SEC;
                if round_max_k > 0 && outcome.round.drafts_proposed == 0 {
                    ctrl.record_zero_hit_round(round_max_k, elapsed_ms);
                } else {
                    ctrl.record_round(
                        outcome.round.drafts_proposed,
                        outcome.round.drafts_accepted,
                        elapsed_ms,
                        0.0,
                    );
                }
            }
            self.drafter.on_verification_round(
                outcome.round.drafts_accepted,
                outcome.round.drafts_proposed,
            );
            self.round_committed_base = outcome.base_seq_len;
            self.pending_frontier_tok = Some(outcome.next_frontier_tok);
            self.buffer = outcome.round.tokens;
            self.buffer_idx = 0;
            if self.buffer.is_empty() {
                self.pending_frontier_tok = None;
                self.finished = true;
                return None;
            }
        }

        let idx_in_round = self.buffer_idx;
        let token = self.buffer.get(idx_in_round).copied()?;
        self.buffer_idx += 1;
        self.remaining_tokens -= 1;

        if token == self.eos_id || self.engine.tokenizer.is_eos(token) {
            let target_step = self.round_committed_base.saturating_add(idx_in_round);
            if self.session.step > target_step
                && let Err(err) = self.session.truncate_to(target_step)
            {
                tracing::warn!(error = %err, "Failed truncating post-EOS speculative drafts");
            }
            self.pending_frontier_tok = None;
            self.finished = true;
            return None;
        }

        if self.remaining_tokens == 0
            && self.flush_on_exhaustion
            && let Err(err) = self.flush_pending_frontier()
        {
            self.finished = true;
            return Some(Err(err));
        }

        Some(Ok(token))
    }
}

impl Drop for SpeculativeTokenGenerator<'_> {
    fn drop(&mut self) {
        self.engine.update_live_residency(&self.session);
    }
}

/// Pre-allocated workspace for speculative draft verification rounds (`L76.C.3`).
#[derive(Debug, Clone)]
pub struct SpeculativeVerifyWorkspace {
    /// Pre-allocated buffer for draft verification logits.
    pub logits: Vec<f32>,
    sampling_scratch: Vec<f32>,
    /// Accumulated verification telemetry metrics.
    pub metrics: SpeculativeMetrics,
    /// Dynamic entropy-adaptive speculative draft length governor (`L152.C.2`).
    pub governor: AdaptiveDraftGovernor,
}

impl SpeculativeVerifyWorkspace {
    /// Create a new workspace sized for `vocab_size`.
    #[must_use]
    pub fn new(vocab_size: usize) -> Self {
        Self {
            logits: vec![0.0f32; vocab_size],
            sampling_scratch: Vec::with_capacity(vocab_size),
            metrics: SpeculativeMetrics::default(),
            governor: AdaptiveDraftGovernor::default(),
        }
    }

    /// Verify candidate draft tokens against the target model using deferred commit.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if decode step forward evaluation fails.
    pub fn verify_draft_tokens(
        &mut self,
        model: &Model,
        drafts: &[u32],
        state: &mut SessionState,
        sampling_options: &SamplingOptions,
    ) -> Result<SpeculativeRoundResult> {
        let res = execute_speculative_round(
            model,
            drafts,
            state,
            &mut self.logits,
            sampling_options,
            &mut self.metrics,
        )?;
        self.governor
            .record_draft_step(res.drafts_proposed, res.drafts_accepted, &self.logits);
        Ok(res)
    }

    /// Verify candidate draft tokens in a single `M = k + 1` (`[frontier_tok, drafts...]`) pass
    /// without running a trailing `M = 1` `decode_step` (`L180.E`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if batched forward evaluation or sampling fails.
    pub fn verify_draft_tokens_m_plus_1(
        &mut self,
        model: &Model,
        (frontier_tok, drafts, draft_probs): (u32, &[u32], &[Option<f32>]),
        state: &mut SessionState,
        sampling_options: &SamplingOptions,
    ) -> Result<DeferredFrontierRoundOutcome> {
        let base_seq_len = state.step;
        let active_probs: &[Option<f32>] = if draft_probs.iter().all(Option::is_none) {
            &[]
        } else {
            draft_probs
        };
        let out = deferred_frontier::execute_speculative_round_m_plus_1_with_scratch(
            model,
            (frontier_tok, drafts, active_probs),
            state,
            (&mut self.logits, &mut self.sampling_scratch),
            sampling_options,
            &mut self.metrics,
        )?;
        let governor_logits: &[f32] = if out.round.drafts_proposed == 0
            && deferred_frontier::uses_device_inline_sampling(state, sampling_options)
        {
            &[]
        } else {
            &self.logits
        };
        self.governor.record_draft_step(
            out.round.drafts_proposed,
            out.round.drafts_accepted,
            governor_logits,
        );
        Ok(DeferredFrontierRoundOutcome {
            round: out.round,
            next_frontier_tok: out.next_frontier_tok,
            base_seq_len,
        })
    }

    /// Access accumulated telemetry metrics.
    #[must_use]
    pub const fn metrics(&self) -> &SpeculativeMetrics {
        &self.metrics
    }

    /// Access the entropy-adaptive draft length governor (`L152.C.2`).
    #[must_use]
    pub const fn governor(&self) -> &AdaptiveDraftGovernor {
        &self.governor
    }
}

/// Default closing tag for reasoning blocks (`L106.A.2`).
pub const DEFAULT_THINKING_CLOSE_TAG: &str = "</think>";

/// Thinking-gate state machine delaying structured grammar activation until after `</think>` (`L106.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarGateState {
    /// No structured output grammar is configured, or grammar masking is disabled.
    Unconstrained,
    /// Inside `<think>...</think>` reasoning (or eating trailing whitespace immediately after `</think>`).
    WaitingForThinkingClose {
        /// Closing tag delimiter (`"</think>"` or `"</thought>"`).
        close_tag: &'static str,
        /// Number of prefix bytes of `close_tag` matched so far (`0..=close_tag.len()`).
        matched_bytes: usize,
        /// True once `close_tag` has been matched and trailing whitespace is being consumed.
        eat_trailing_ws: bool,
    },
    /// Grammar bitmask is active and constrains all subsequent assistant content tokens.
    Active,
}

impl GrammarGateState {
    /// Construct the initial [`GrammarGateState`] for a request (`L106.A.2`).
    #[must_use]
    pub const fn for_request(
        has_structured_grammar: bool,
        thinking_enabled: bool,
        close_tag: &'static str,
    ) -> Self {
        if !has_structured_grammar {
            Self::Unconstrained
        } else if thinking_enabled {
            Self::WaitingForThinkingClose {
                close_tag,
                matched_bytes: 0,
                eat_trailing_ws: false,
            }
        } else {
            Self::Active
        }
    }

    /// Returns `true` if the grammar bitmask constraint is currently [`Self::Active`].
    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self, Self::Active)
    }

    /// Returns `true` if the gate is currently waiting for `</think>` or its trailing whitespace.
    #[must_use]
    pub const fn is_waiting_for_thinking_close(&self) -> bool {
        matches!(self, Self::WaitingForThinkingClose { .. })
    }

    /// Advance the thinking-close state machine with a newly emitted token piece (`L106.A.2`).
    ///
    /// Returns the suffix of `piece` that belongs to the post-`</think>` assistant content (after
    /// stripping `</think>` and its trailing whitespace), or `""` while still inside `<think>...</think>`.
    pub fn observe_token_piece<'a>(&mut self, piece: &'a str) -> &'a str {
        match *self {
            Self::Unconstrained | Self::Active => piece,
            Self::WaitingForThinkingClose {
                close_tag,
                mut matched_bytes,
                mut eat_trailing_ws,
            } => {
                let tag_bytes = close_tag.as_bytes();
                let bytes = piece.as_bytes();
                let mut idx = 0usize;

                while idx < bytes.len() && !eat_trailing_ws {
                    let b = match bytes.get(idx) {
                        Some(&b) => b,
                        None => 0,
                    };
                    if matched_bytes < tag_bytes.len()
                        && Some(b) == tag_bytes.get(matched_bytes).copied()
                    {
                        matched_bytes += 1;
                    } else {
                        matched_bytes = usize::from(Some(b) == tag_bytes.first().copied());
                    }
                    idx += 1;
                    if matched_bytes == tag_bytes.len() {
                        eat_trailing_ws = true;
                    }
                }

                if eat_trailing_ws {
                    while bytes.get(idx).is_some_and(u8::is_ascii_whitespace) {
                        idx += 1;
                    }
                    *self = Self::Active;
                    if let Some(tail) = piece.get(idx..) {
                        return tail;
                    }
                    return "";
                }

                *self = Self::WaitingForThinkingClose {
                    close_tag,
                    matched_bytes,
                    eat_trailing_ws,
                };
                ""
            }
        }
    }

    /// Apply a packed 32-bit token bitmask to `logits` if and only if [`Self::is_active`] is `true` (`L106.A.2`).
    ///
    /// Returns `true` if the bitmask was applied (`Self::Active`), or `false` if `logits` were left unmasked.
    pub fn apply_grammar_bitmask_if_active(
        &self,
        logits: &mut [f32],
        vocab_bitmask: &[u32],
    ) -> bool {
        if !self.is_active() {
            return false;
        }
        for (token_id, logit) in logits.iter_mut().enumerate() {
            let word_idx = token_id.div_euclid(32);
            let bit_idx = token_id % 32;
            let allowed = vocab_bitmask
                .get(word_idx)
                .is_some_and(|&word| (word & (1u32 << bit_idx)) != 0);
            if !allowed {
                *logit = f32::NEG_INFINITY;
            }
        }
        true
    }
}
