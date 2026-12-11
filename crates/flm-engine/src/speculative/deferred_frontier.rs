//! Single-pass `M = k + 1` (`[frontier_tok, d_0, ..., d_{k-1}]`) speculative verification with
//! deferred frontier token (`L180.E`).
//!
//! Eliminates the redundant trailing `M = 1` `decode_step` across multi-round streaming speculative
//! generation by folding each round's previously emitted `frontier_tok` (`correction_or_bonus_tok`)
//! into row `0` of the next round's batched `M = k + 1` GPU/CPU forward pass.

use std::sync::atomic::Ordering;

use flm_common::Result;
use flm_model::model::Model;

use super::{
    KdaStateAnchorController, ModelGpuSpeculativeExt as _, SpeculativeKvCache, SpeculativeMetrics,
    SpeculativeRoundResult, StagedSpeculativePrerouterRoutes, inc_speculative_batched_verify_calls,
    leviathan_verify_or_resample,
};
use crate::{decode::decode_step, sampling::SamplingOptions, state::SessionState};

const DEFAULT_DRAFT_PROB_F64: f64 = 1.0;

/// Returns `true` when `decode_step` uses GPU inline sampling (`DeviceArgmax` / `DeviceStochastic`)
/// without requiring full host logits readback (`L190.C`).
#[must_use]
pub(super) fn uses_device_inline_sampling(
    state: &SessionState,
    sampling_options: &SamplingOptions,
) -> bool {
    !state.is_cpu_logits_required()
        && !state.force_cpu
        && !crate::sampling::InlineSamplingPlan::requires_host_logits(sampling_options)
        && state
            .gpu_state
            .as_ref()
            .is_some_and(|gpu| !gpu.debug_introspect_logits.load(Ordering::Relaxed))
}

fn copy_full_logits_into(state: &SessionState, src: &[f32], out_last_logits: &mut [f32]) {
    if out_last_logits.len() == src.len() {
        out_last_logits.copy_from_slice(src);
        crate::sampling::invalidate_fast_gpu_argmax_for_ptr(out_last_logits.as_ptr() as usize);
        if let Some(gpu) = &state.gpu_state {
            gpu.last_fast_logits_ptr.store(0, Ordering::Relaxed);
        }
    }
}

fn sample_preserving_logits(
    state: &SessionState,
    logits: &mut [f32],
    sampling_scratch: &mut Vec<f32>,
    sampling_options: &SamplingOptions,
    device_inline_sampled: bool,
) -> Result<u32> {
    if device_inline_sampled {
        return state.sample_token_step_with_workspace(
            logits,
            &state.token_history,
            sampling_options,
            None,
            None,
        );
    }
    sampling_scratch.clear();
    sampling_scratch.extend_from_slice(logits);
    state.sample_token_step_with_workspace(
        sampling_scratch,
        &state.token_history,
        sampling_options,
        None,
        None,
    )
}

/// Outcome of a deferred-frontier speculative round (`L180.E`).
#[derive(Debug, Clone)]
pub struct DeferredFrontierRoundOutcome {
    /// Emitted tokens for this round (`[accepted_drafts..., next_frontier_tok]`).
    pub round: SpeculativeRoundResult,
    /// Unstepped frontier token (`correction_or_bonus_tok`, equal to `round.tokens.last()`) to pass
    /// as `frontier_tok` into the next round or commit via `decode_step` on flush.
    pub next_frontier_tok: u32,
    /// Sequence `step` at the start of the round prior to stepping `frontier_tok` + accepted drafts.
    pub base_seq_len: usize,
}

/// Execute one single-pass `M = k + 1` (`[frontier_tok, d_0, ..., d_{k-1}]`) speculative round
/// without running a trailing `M = 1` `decode_step` (`L180.E`).
///
/// `frontier_tok` must already have been sampled/emitted from the prior step (not yet stepped into
/// `state`). `drafts` contains `k` candidate continuations proposed after `token_history + [frontier_tok]`.
///
/// On return:
/// - `state` has committed `[frontier_tok, d_0, ..., d_{drafts_accepted - 1}]` (`1 + drafts_accepted` tokens).
/// - `round.tokens` contains `[d_0, ..., d_{drafts_accepted - 1}, next_frontier_tok]`.
/// - `next_frontier_tok` (`correction_or_bonus_tok`) is returned unstepped for the next `M = k + 1` round.
/// - `out_last_logits` receives the unmutated target logit distribution at the bonus/rejection row.
///
/// # Errors
/// Returns [`flm_common::Error`] if batched forward evaluation, rollback, or sampling fails.
pub fn execute_speculative_round_m_plus_1_gpu(
    model: &Model,
    frontier_tok: u32,
    drafts: &[u32],
    state: &mut SessionState,
    out_last_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<(SpeculativeRoundResult, u32)> {
    let outcome = execute_speculative_round_m_plus_1_with_probs(
        model,
        (frontier_tok, drafts, &[]),
        state,
        out_last_logits,
        sampling_options,
        metrics,
    )?;
    Ok((outcome.round, outcome.next_frontier_tok))
}

/// Execute one single-pass `M = k + 1` (`[frontier_tok, d_0, ..., d_{k-1}]`) speculative round.
///
/// Accepts optional per-draft proposal probabilities `draft_probs` (`L180.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if batched forward evaluation, rollback, or sampling fails.
pub fn execute_speculative_round_m_plus_1_with_probs(
    model: &Model,
    (frontier_tok, drafts, draft_probs): (u32, &[u32], &[Option<f32>]),
    state: &mut SessionState,
    out_last_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<DeferredFrontierRoundOutcome> {
    let mut sampling_scratch = Vec::new();
    execute_speculative_round_m_plus_1_with_scratch(
        model,
        (frontier_tok, drafts, draft_probs),
        state,
        (out_last_logits, &mut sampling_scratch),
        sampling_options,
        metrics,
    )
}

/// Execute one single-pass `M = k + 1` speculative round reusing caller-provided `sampling_scratch`
/// (`0` per-token heap allocations on zero-hit / parked `depth = 0` steps, `L190.C`).
///
/// # Errors
/// Returns [`flm_common::Error`] if batched forward evaluation, rollback, or sampling fails.
pub(super) fn execute_speculative_round_m_plus_1_with_scratch(
    model: &Model,
    (frontier_tok, drafts, draft_probs): (u32, &[u32], &[Option<f32>]),
    state: &mut SessionState,
    (out_last_logits, sampling_scratch): (&mut [f32], &mut Vec<f32>),
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<DeferredFrontierRoundOutcome> {
    let prev_cpu_logits_required = state.is_cpu_logits_required();
    let is_stochastic =
        !sampling_options.to_sampling_params().is_greedy() && sampling_options.top_k != Some(1);
    let force_host_logits = !drafts.is_empty() && is_stochastic;
    if force_host_logits {
        state.set_cpu_logits_required(true);
    }
    let res = execute_m_plus_1_inner(
        model,
        (frontier_tok, drafts, draft_probs),
        state,
        (out_last_logits, sampling_scratch),
        sampling_options,
        metrics,
    );
    if force_host_logits {
        state.set_cpu_logits_required(prev_cpu_logits_required);
    }
    res
}

fn execute_m_plus_1_inner(
    model: &Model,
    (frontier_tok, drafts, draft_probs): (u32, &[u32], &[Option<f32>]),
    state: &mut SessionState,
    (out_last_logits, sampling_scratch): (&mut [f32], &mut Vec<f32>),
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<DeferredFrontierRoundOutcome> {
    state.set_sampling_options(*sampling_options);
    let base_seq_len = state.step;

    if drafts.is_empty() {
        let prev_req = state.is_cpu_logits_required();
        let needs_host_logits =
            prev_req || crate::sampling::InlineSamplingPlan::requires_host_logits(sampling_options);
        if needs_host_logits != prev_req {
            state.set_cpu_logits_required(needs_host_logits);
        }
        let step_res = decode_step(model, frontier_tok, state, out_last_logits);
        if needs_host_logits != prev_req {
            state.set_cpu_logits_required(prev_req);
        }
        step_res?;
        state.stage_prerouter(model);
        let device_inline_sampled =
            !needs_host_logits && uses_device_inline_sampling(state, sampling_options);
        let next_tok = sample_preserving_logits(
            state,
            out_last_logits,
            sampling_scratch,
            sampling_options,
            device_inline_sampled,
        )?;
        metrics.record_round(0, 0, None);
        return Ok(DeferredFrontierRoundOutcome {
            round: SpeculativeRoundResult {
                tokens: vec![next_tok],
                drafts_accepted: 0,
                drafts_proposed: 0,
            },
            next_frontier_tok: next_tok,
            base_seq_len,
        });
    }

    let first_prob_f64 = match draft_probs.first().copied().flatten() {
        Some(p) => f64::from(p),
        None => DEFAULT_DRAFT_PROB_F64,
    };

    let mut verify_batch = Vec::with_capacity(1 + drafts.len());
    verify_batch.push(frontier_tok);
    verify_batch.extend_from_slice(drafts);

    let is_gpu_session = !state.force_cpu
        && model
            .context
            .as_ref()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none();

    let batch_args = MPlus1BatchArgs {
        frontier_tok,
        drafts,
        draft_probs,
        verify_batch: &verify_batch,
        first_prob_f64,
    };
    if is_gpu_session {
        return execute_gpu_m_plus_1_impl(
            model,
            batch_args,
            state,
            out_last_logits,
            sampling_options,
            metrics,
        );
    }

    execute_cpu_m_plus_1_impl(
        model,
        batch_args,
        state,
        out_last_logits,
        sampling_options,
        metrics,
    )
}

#[derive(Clone, Copy)]
struct MPlus1BatchArgs<'a> {
    frontier_tok: u32,
    drafts: &'a [u32],
    draft_probs: &'a [Option<f32>],
    verify_batch: &'a [u32],
    first_prob_f64: f64,
}

fn execute_gpu_m_plus_1_impl(
    model: &Model,
    args: MPlus1BatchArgs<'_>,
    state: &mut SessionState,
    out_last_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<DeferredFrontierRoundOutcome> {
    let vocab_size = model.config.vocab_size;
    let start_pos = state.step;
    inc_speculative_batched_verify_calls();
    let (mut batch_logits, snapshot_guard) =
        model.forward_batch_all_logits_gpu(args.verify_batch, start_pos, state)?;
    let effective_base = state.step.saturating_sub(args.verify_batch.len());
    let pre_hist_len = state
        .token_history
        .len()
        .saturating_sub(args.verify_batch.len());
    let prefix_copy: Vec<u32> = state
        .token_history
        .get(..pre_hist_len)
        .unwrap_or(&state.token_history)
        .to_vec();

    let (emitted_tokens, drafts_accepted, next_frontier_tok, mut staged_routes) =
        verify_m_plus_1_rows_inner(
            state,
            &prefix_copy,
            args.frontier_tok,
            (args.drafts, args.draft_probs),
            (&mut batch_logits, out_last_logits, vocab_size),
            sampling_options,
        )?;

    if drafts_accepted < args.drafts.len() {
        let accepted_seq_len = effective_base.saturating_add(1 + drafts_accepted);
        state.truncate_to(accepted_seq_len)?;
    }
    snapshot_guard.finish();
    staged_routes.rewind_to_accepted(1 + drafts_accepted, state, Some(model));
    state.stage_prerouter(model);
    metrics.record_round(
        args.drafts.len(),
        drafts_accepted,
        Some(args.first_prob_f64),
    );
    Ok(DeferredFrontierRoundOutcome {
        round: SpeculativeRoundResult {
            tokens: emitted_tokens,
            drafts_accepted,
            drafts_proposed: args.drafts.len(),
        },
        next_frontier_tok,
        base_seq_len: effective_base,
    })
}

fn execute_cpu_m_plus_1_impl(
    model: &Model,
    args: MPlus1BatchArgs<'_>,
    state: &mut SessionState,
    out_last_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<DeferredFrontierRoundOutcome> {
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
    let mut batch_logits = vec![0.0_f32; args.verify_batch.len().saturating_mul(vocab_size)];
    model.forward_batch_all_logits(args.verify_batch, &mut state.model_state, &mut batch_logits)?;
    kv_cache.refresh(state);

    let prefix_copy = state.token_history.clone();
    let (emitted_tokens, drafts_accepted, next_frontier_tok, mut staged_routes) =
        verify_m_plus_1_rows_inner(
            state,
            &prefix_copy,
            args.frontier_tok,
            (args.drafts, args.draft_probs),
            (&mut batch_logits, out_last_logits, vocab_size),
            sampling_options,
        )?;

    let valid_count = 1 + drafts_accepted;
    if drafts_accepted == args.drafts.len() {
        state.step += args.verify_batch.len();
        state.token_history.extend_from_slice(args.verify_batch);
    } else {
        let accepted_seq_len = base_seq_len.saturating_add(valid_count);
        let accepted_prefix = args
            .verify_batch
            .get(..valid_count)
            .unwrap_or(args.verify_batch);
        if has_kda {
            kv_cache.truncate(state, base_seq_len);
            kda_state.restore_anchor(state, base_seq_len)?;
            model.forward_layers_only(accepted_prefix, &mut state.model_state)?;
            kv_cache.refresh(state);
        } else {
            kv_cache.truncate(state, accepted_seq_len);
        }
        state.step += valid_count;
        state.token_history.extend_from_slice(accepted_prefix);
    }
    staged_routes.rewind_to_accepted(valid_count, state, Some(model));
    state.stage_prerouter(model);
    metrics.record_round(
        args.drafts.len(),
        drafts_accepted,
        Some(args.first_prob_f64),
    );
    Ok(DeferredFrontierRoundOutcome {
        round: SpeculativeRoundResult {
            tokens: emitted_tokens,
            drafts_accepted,
            drafts_proposed: args.drafts.len(),
        },
        next_frontier_tok,
        base_seq_len,
    })
}

fn verify_m_plus_1_rows_inner(
    state: &SessionState,
    history_prefix: &[u32],
    frontier_tok: u32,
    (drafts, draft_probs): (&[u32], &[Option<f32>]),
    (batch_logits, out_last_logits, vocab_size): (&mut [f32], &mut [f32], usize),
    sampling_options: &SamplingOptions,
) -> Result<(Vec<u32>, usize, u32, StagedSpeculativePrerouterRoutes)> {
    let mut staged_routes = StagedSpeculativePrerouterRoutes::with_capacity(drafts.len() + 1);
    staged_routes.record_position(state);

    let mut history_scratch = Vec::with_capacity(history_prefix.len() + 1 + drafts.len());
    history_scratch.extend_from_slice(history_prefix);
    history_scratch.push(frontier_tok);

    let mut emitted_tokens = Vec::with_capacity(drafts.len() + 1);
    let mut drafts_accepted = 0usize;
    let mut next_frontier_tok = 0u32;

    for (idx, &draft_tok) in drafts.iter().enumerate() {
        let row_start = idx.saturating_mul(vocab_size);
        let row_end = (idx + 1).saturating_mul(vocab_size);
        let Some(logits_row) = batch_logits.get_mut(row_start..row_end) else {
            break;
        };
        if idx == drafts_accepted {
            copy_full_logits_into(state, logits_row, out_last_logits);
        }
        let step_prob = draft_probs.get(idx).copied().flatten();
        let (accepted_step, sampled_tok) = leviathan_verify_or_resample(
            state,
            logits_row,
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
            next_frontier_tok = sampled_tok;
            break;
        }
    }

    if drafts_accepted == drafts.len() {
        let bonus_start = drafts.len().saturating_mul(vocab_size);
        let bonus_end = (drafts.len() + 1).saturating_mul(vocab_size);
        if let Some(logits_bonus) = batch_logits.get_mut(bonus_start..bonus_end) {
            copy_full_logits_into(state, logits_bonus, out_last_logits);
            next_frontier_tok = state.sample_token_step_with_workspace(
                logits_bonus,
                &history_scratch,
                sampling_options,
                None,
                None,
            )?;
        }
    }

    emitted_tokens.push(next_frontier_tok);
    Ok((
        emitted_tokens,
        drafts_accepted,
        next_frontier_tok,
        staged_routes,
    ))
}

/// Execute Round 0 (initial post-prefill logits) with deferred frontier commit (`0` trailing `decode_step`) (`L180.E`).
pub(super) fn execute_initial_round_deferred_frontier(
    model: &Model,
    drafts: &[u32],
    draft_probs: &[Option<f32>],
    state: &mut SessionState,
    current_logits: &mut [f32],
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<DeferredFrontierRoundOutcome> {
    let mut sampling_scratch = Vec::new();
    execute_initial_round_deferred_frontier_with_scratch(
        model,
        (drafts, draft_probs),
        state,
        (current_logits, &mut sampling_scratch),
        sampling_options,
        metrics,
    )
}

/// Execute Round 0 (initial post-prefill logits) reusing `sampling_scratch` (`L180.E`, `L190.C`).
pub(super) fn execute_initial_round_deferred_frontier_with_scratch(
    model: &Model,
    (drafts, draft_probs): (&[u32], &[Option<f32>]),
    state: &mut SessionState,
    (current_logits, sampling_scratch): (&mut [f32], &mut Vec<f32>),
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<DeferredFrontierRoundOutcome> {
    let prev_cpu_logits_required = state.is_cpu_logits_required();
    let is_stochastic =
        !sampling_options.to_sampling_params().is_greedy() && sampling_options.top_k != Some(1);
    if is_stochastic {
        state.set_cpu_logits_required(true);
    }
    let res = execute_initial_round_inner(
        model,
        (drafts, draft_probs),
        state,
        (current_logits, sampling_scratch),
        sampling_options,
        metrics,
    );
    if is_stochastic {
        state.set_cpu_logits_required(prev_cpu_logits_required);
    }
    res
}

fn execute_initial_round_inner(
    model: &Model,
    (drafts, draft_probs): (&[u32], &[Option<f32>]),
    state: &mut SessionState,
    (current_logits, sampling_scratch): (&mut [f32], &mut Vec<f32>),
    sampling_options: &SamplingOptions,
    metrics: &mut SpeculativeMetrics,
) -> Result<DeferredFrontierRoundOutcome> {
    const DEFAULT_FIRST_PROB: f32 = 1.0;
    state.set_sampling_options(*sampling_options);
    let base_seq_len = state.step;

    if drafts.is_empty() {
        let token = sample_preserving_logits(
            state,
            current_logits,
            sampling_scratch,
            sampling_options,
            false,
        )?;
        metrics.record_round(0, 0, None);
        return Ok(DeferredFrontierRoundOutcome {
            round: SpeculativeRoundResult {
                tokens: vec![token],
                drafts_accepted: 0,
                drafts_proposed: 0,
            },
            next_frontier_tok: token,
            base_seq_len,
        });
    }

    let Some(&first_draft) = drafts.first() else {
        return Err(flm_common::Error::InvalidShape(
            "execute_initial_round_deferred_frontier expected non-empty drafts".to_owned(),
        ));
    };
    let first_prob = draft_probs.first().copied().flatten();
    sampling_scratch.clear();
    sampling_scratch.extend_from_slice(current_logits);
    let (accepted_0, expected_tok_0) = leviathan_verify_or_resample(
        state,
        sampling_scratch,
        &state.token_history,
        first_draft,
        first_prob,
        sampling_options,
    )?;
    let first_prob_val = first_prob.unwrap_or(DEFAULT_FIRST_PROB);

    if !accepted_0 {
        metrics.record_round(drafts.len(), 0, Some(f64::from(first_prob_val)));
        return Ok(DeferredFrontierRoundOutcome {
            round: SpeculativeRoundResult {
                tokens: vec![expected_tok_0],
                drafts_accepted: 0,
                drafts_proposed: drafts.len(),
            },
            next_frontier_tok: expected_tok_0,
            base_seq_len,
        });
    }

    if drafts.len() == 1 {
        metrics.record_round(1, 1, Some(f64::from(first_prob_val)));
        return Ok(DeferredFrontierRoundOutcome {
            round: SpeculativeRoundResult {
                tokens: vec![first_draft],
                drafts_accepted: 1,
                drafts_proposed: 1,
            },
            next_frontier_tok: first_draft,
            base_seq_len,
        });
    }

    let tail_drafts = drafts.get(1..).unwrap_or(&[]);
    let tail_probs = draft_probs.get(1..).unwrap_or(&[]);
    let mut sub_metrics = SpeculativeMetrics::default();
    let mut sub_out = execute_speculative_round_m_plus_1_with_scratch(
        model,
        (first_draft, tail_drafts, tail_probs),
        state,
        (current_logits, sampling_scratch),
        sampling_options,
        &mut sub_metrics,
    )?;
    let total_accepted = 1 + sub_out.round.drafts_accepted;
    let mut full_tokens = Vec::with_capacity(1 + sub_out.round.tokens.len());
    full_tokens.push(first_draft);
    full_tokens.append(&mut sub_out.round.tokens);
    metrics.record_round(
        drafts.len(),
        total_accepted,
        Some(f64::from(first_prob_val)),
    );
    Ok(DeferredFrontierRoundOutcome {
        round: SpeculativeRoundResult {
            tokens: full_tokens,
            drafts_accepted: total_accepted,
            drafts_proposed: drafts.len(),
        },
        next_frontier_tok: sub_out.next_frontier_tok,
        base_seq_len,
    })
}

impl crate::Engine {
    /// Create a [`crate::SpeculativeTokenGenerator`] backed by [`crate::speculative::SpeculativeCascadeDrafter`] (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if tokenizer digests mismatch or session prefill fails.
    pub fn speculative_cascade_generator<'a>(
        &'a self,
        prompt_tokens: &[u32],
        static_cache: Option<crate::speculative::StaticNgramCache>,
        external_drafter: Option<crate::speculative::ExternalModelDrafter>,
        max_k: usize,
        options: crate::SpeculativeOptions<'_>,
    ) -> Result<crate::SpeculativeTokenGenerator<'a>> {
        let target_digest = crate::speculative::tokenizer_digest(self.tokenizer.as_ref());
        let mut cascade = crate::speculative::SpeculativeCascadeDrafter::new();
        if let Some(cache) = static_cache {
            cascade = cascade.with_static_ngram_cache(cache);
        }
        if let Some(ext) = external_drafter {
            ext.verify_tokenizer_digest(target_digest)?;
            cascade = cascade.with_external_drafter(ext);
        }
        self.speculative_generator(prompt_tokens, Box::new(cascade), max_k, options)
    }

    /// Create a [`crate::SpeculativeTokenGenerator`] backed by [`crate::speculative::NgramCascadeDrafter`] (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if session creation or prompt prefill fails.
    pub fn speculative_ngram_cascade_generator<'a>(
        &'a self,
        prompt_tokens: &[u32],
        static_cache: crate::speculative::StaticNgramCache,
        max_k: usize,
        options: crate::SpeculativeOptions<'_>,
    ) -> Result<crate::SpeculativeTokenGenerator<'a>> {
        let drafter =
            crate::speculative::NgramCascadeDrafter::new(max_k).with_static_cache(static_cache);
        self.speculative_generator(prompt_tokens, Box::new(drafter), max_k, options)
    }

    /// Create a [`crate::SpeculativeTokenGenerator`] backed by [`crate::speculative::ExternalModelDrafter`] (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if target and draft tokenizer digests mismatch or prefill fails.
    pub fn speculative_external_model_generator<'a>(
        &'a self,
        prompt_tokens: &[u32],
        draft_engine: &Self,
        draft_cfg: crate::speculative::ExternalDraftConfig,
        options: crate::SpeculativeOptions<'_>,
    ) -> Result<crate::SpeculativeTokenGenerator<'a>> {
        let drafter = crate::speculative::ExternalModelDrafter::from_engines(
            self,
            draft_engine,
            draft_cfg.draft_k,
            draft_cfg.draft_min,
            draft_cfg.draft_p_min,
        )?;
        self.speculative_generator(prompt_tokens, Box::new(drafter), draft_cfg.draft_k, options)
    }

    /// Run speculative generation with [`crate::speculative::SpeculativeCascadeDrafter`] and
    /// single-pass `M = k + 1` deferred-frontier `Class S` MoE union verification (`L137.D.1`, `L180.E`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if prompt prefill or verification fails.
    pub fn generate_speculative_cascade_with_moe_union(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        cascade: &mut crate::speculative::SpeculativeCascadeDrafter,
        depth_controller: &mut crate::speculative::ev_controller::SpeculativeDepthController,
        (health, prerouter): (
            &crate::speculative::StreamingHealthSnapshot,
            &flm_model::modules::prerouter::BatchedPrerouter,
        ),
        (sampling_options, policy): (
            &SamplingOptions,
            &crate::speculative::SpeculativeRollbackPolicy,
        ),
    ) -> Result<(
        crate::speculative::generate::SpeculativeGenerationOutput,
        Vec<crate::speculative::generate::ClassSMoeUnionVerifyReport>,
    )> {
        use crate::{
            prefill::prefill,
            speculative::generate::{
                SpeculativeEngineMetrics, SpeculativeGenerationOutput, SpeculativeVerifyContext,
                gather_projected_embedding, verify_class_s_moe_union_with_optional_frontier,
            },
        };

        let mut session = self.create_session()?;
        let mut logits = vec![0.0_f32; self.model.config.vocab_size];
        prefill(&self.model, prompt_tokens, &mut session, None, &mut logits)?;
        let mut kv_cache = SpeculativeKvCache::from_session(&session);
        let mut kda_state = KdaStateAnchorController::new();
        let mut engine_metrics = SpeculativeEngineMetrics::default();
        let mut generated_tokens = Vec::with_capacity(max_new_tokens);
        let mut reports = Vec::new();
        let hidden_dim = self.model.config.hidden_size.max(1);
        let mut pending_frontier: Option<u32> = None;

        while generated_tokens.len() < max_new_tokens {
            let tapped_buf = if let Some(h_slice) =
                session.model_state.current_hidden_slice(hidden_dim)
                && !h_slice.is_empty()
            {
                h_slice.to_vec()
            } else {
                let last_tok = pending_frontier
                    .or_else(|| session.token_history.last().copied())
                    .unwrap_or(0);
                gather_projected_embedding(&self.model, last_tok, hidden_dim)?
            };
            let tapped_refs: [&[f32]; 1] = [tapped_buf.as_slice()];
            let mut round_policy = *policy;
            round_policy.max_draft_tokens = policy
                .max_draft_tokens
                .min((max_new_tokens - generated_tokens.len()).saturating_sub(1));
            let mut verify_ctx = SpeculativeVerifyContext {
                model: &self.model,
                state: &mut session,
                current_logits: &mut logits,
                sampling_options,
                kv_cache: &mut kv_cache,
                kda_state: &mut kda_state,
                policy: &round_policy,
                engine_metrics: &mut engine_metrics,
            };
            let report = verify_class_s_moe_union_with_optional_frontier(
                &mut verify_ctx,
                cascade,
                depth_controller,
                (health, prerouter),
                &tapped_refs,
                Some(&mut pending_frontier),
            )?;
            for &tok in &report.round.tokens {
                if generated_tokens.len() < max_new_tokens {
                    generated_tokens.push(tok);
                }
            }
            reports.push(report);
        }

        if let Some(last_tok) = pending_frontier.take()
            && session.token_history.len() < prompt_tokens.len() + generated_tokens.len()
        {
            decode_step(&self.model, last_tok, &mut session, &mut logits)?;
            session.stage_prerouter(&self.model);
            kv_cache.refresh(&session);
        }

        Ok((
            SpeculativeGenerationOutput {
                generated_tokens,
                session,
                kv_cache,
                kda_state,
                engine_metrics,
            },
            reports,
        ))
    }
}
