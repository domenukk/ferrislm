//! Self-healing guard for first-step logits after any session reuse, restore, or resume.
//!
//! Multi-turn prefix reuse, anchor restores, cold-spill restores, shared radix-cache hits across
//! conversations, and in-flight turn resume all hand the first decode step a logits buffer that
//! was *not* produced by a prefill in this request. If that buffer is stale (zeros left by a
//! restore that skipped the final prefill, or a one-hot fast-argmax buffer captured while CPU
//! logits were not materialized), first-step sampling has nothing meaningful to choose from.
//!
//! Instead of failing the turn, this guard discards the restored state and recomputes the whole
//! context from its tokens on a fresh session. Only if a clean recompute is *also* degenerate is
//! the turn failed loudly, because then the model itself is broken and retrying cannot help.

use std::sync::{Arc, atomic::AtomicBool};

use flm_engine::{Engine, SessionState};
use tokio::sync::mpsc;

use crate::{
    error::RuntimeError,
    types::{GenerateRequest, TokenEvent},
    worker::{
        chat_conv::{build_inline_multimodal_plan_for_request, prefill_multimodal_prompt_plan},
        decode::{
            LoraSlicePrefill, emit_failed_error, prefill_prompt_slice,
            prefill_prompt_slice_with_lora,
        },
        prepare::fresh_session_state,
    },
};

/// Outcome of [`ensure_usable_first_step_logits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FirstStepLogits {
    /// The existing logits were already usable; session state was left untouched.
    Usable,
    /// The existing logits were unusable; the session was rebuilt and fully re-prefilled.
    Recovered,
    /// Recovery was cancelled or failed; a [`TokenEvent::Failed`] was already emitted when
    /// appropriate and the caller must finish the turn.
    Failed,
}

/// Returns `true` when first-step sampling can make a meaningful choice: at least two distinct
/// finite logits among tokens that are not EOS/stop tokens (the exact set first-step EOS
/// suppression leaves eligible).
///
/// This deliberately rejects all-zero buffers, uniform buffers, and one-hot fast-argmax buffers
/// (`-inf` everywhere except a single selected token), all of which can survive a restore.
#[must_use]
pub(crate) fn first_step_logits_usable(
    logits: &[f32],
    engine: &Engine,
    eos_id: u32,
    stop_tokens: &[u32],
) -> bool {
    logits_offer_a_choice(logits, |tok| {
        tok == eos_id || stop_tokens.contains(&tok) || engine.tokenizer.is_eos(tok)
    })
}

/// Engine-free core of [`first_step_logits_usable`]: at least two distinct finite logits among
/// tokens for which `is_excluded` returns `false`.
#[must_use]
pub(crate) fn logits_offer_a_choice(logits: &[f32], is_excluded: impl Fn(u32) -> bool) -> bool {
    let mut first: Option<f32> = None;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let Ok(tok) = u32::try_from(idx) else {
            tracing::debug!(
                idx,
                "vocab index exceeds u32::MAX; skipping in logits usability check"
            );
            continue;
        };
        if is_excluded(tok) {
            continue;
        }
        match first {
            None => first = Some(val),
            Some(prev) if (val - prev).abs() > f32::EPSILON => return true,
            Some(_) => {}
        }
    }
    false
}

/// Source of the authoritative context token sequence for first-step logits recovery (`L176.C.1`).
#[derive(Debug, Clone, Copy)]
pub(crate) enum ContextTokenSource<'a> {
    /// Explicit external prompt slice provided by the caller.
    Explicit(&'a [u32]),
    /// Deferred extraction from `session.token_history` only when `first_step_logits_usable` is `false`.
    SessionHistory,
}

/// Inputs for [`ensure_usable_first_step_logits`].
pub(crate) struct FirstStepLogitsGuard<'a> {
    /// Loaded engine (model, tokenizer, prefill chunking).
    pub(crate) engine: &'a Engine,
    /// Full generation request (`messages`, `tools`, `scoped_tools`, `tool_choice`, `enable_thinking`),
    /// preserved verbatim during multimodal recovery re-prefill (`P1-3`).
    pub(crate) req: &'a GenerateRequest,
    /// Authoritative full context token sequence the first sampled token must follow.
    pub(crate) context_tokens: ContextTokenSource<'a>,
    /// EOS token id resolved for this request.
    pub(crate) eos_id: u32,
    /// Request stop tokens.
    pub(crate) stop_tokens: &'a [u32],
    /// Client event channel (progress / failure events).
    pub(crate) event_tx: &'a mpsc::Sender<TokenEvent>,
    /// Cancellation flag checked between prefill chunks.
    pub(crate) cancel_token: &'a Arc<AtomicBool>,
    /// Optional validated per-turn `LoRA`/`aLoRA` binding preserved across recovery re-prefill.
    pub(crate) lora_binding: Option<&'a crate::lora::LoraTurnBinding>,
}

/// Verify the logits handed to the first decode step and self-heal if they are unusable.
///
/// On unusable logits the session is replaced by a fresh one and `context_tokens` (plus any
/// attached media) are prefilled from scratch. `logits` is overwritten with the recomputed values.
pub(crate) fn ensure_usable_first_step_logits(
    guard: &FirstStepLogitsGuard<'_>,
    session: &mut SessionState,
    logits: &mut [f32],
) -> FirstStepLogits {
    ensure_usable_first_step_logits_with_plan(guard, None, session, logits)
}

fn replay_tokens_on_session(
    guard: &FirstStepLogitsGuard<'_>,
    full_prompt_tokens: &[u32],
    slice_start_pos: usize,
    tokens: &[u32],
    session: &mut SessionState,
    logits: &mut [f32],
) -> bool {
    if let Some(binding) = guard.lora_binding {
        let mut scratch = crate::lora::LoraEvalScratch::new();
        binding.prepare_scratch(guard.engine.model.config.hidden_size, &mut scratch);
        prefill_prompt_slice_with_lora(
            guard.engine,
            LoraSlicePrefill {
                binding,
                full_prompt_tokens,
                slice_start_pos,
                tokens,
            },
            session,
            logits,
            &mut scratch,
            guard.event_tx,
            guard.cancel_token,
        )
    } else {
        prefill_prompt_slice(
            guard.engine,
            tokens,
            session,
            logits,
            guard.event_tx,
            guard.cancel_token,
        )
    }
}

fn ensure_usable_first_step_logits_with_plan(
    guard: &FirstStepLogitsGuard<'_>,
    explicit_multimodal_plan: Option<&flm_tokenizer::PromptPlan>,
    session: &mut SessionState,
    logits: &mut [f32],
) -> FirstStepLogits {
    let FirstStepLogitsGuard {
        engine,
        req,
        context_tokens,
        eos_id,
        stop_tokens,
        event_tx,
        ..
    } = *guard;

    if first_step_logits_usable(logits, engine, eos_id, stop_tokens) {
        return FirstStepLogits::Usable;
    }

    let deferred_history;
    let resolved_tokens: &[u32] = match context_tokens {
        ContextTokenSource::Explicit(tokens) => tokens,
        ContextTokenSource::SessionHistory => {
            deferred_history = std::mem::take(&mut session.token_history);
            &deferred_history
        }
    };

    if resolved_tokens.is_empty() {
        emit_failed_error(
            event_tx,
            RuntimeError::Engine(
                "first-step logits are unusable and there is no context to recompute them from"
                    .to_owned(),
            ),
        );
        return FirstStepLogits::Failed;
    }

    tracing::warn!(
        context_len = resolved_tokens.len(),
        session_step = session.step,
        "First-step logits unusable after session reuse/restore/resume; discarding restored state \
         and recomputing the full context from scratch"
    );

    let (fresh, fresh_logits) = match fresh_session_state(engine) {
        Ok(pair) => pair,
        Err(err) => {
            tracing::error!(error = %err, "Failed to build a fresh session for logits recovery");
            emit_failed_error(event_tx, RuntimeError::from(err));
            return FirstStepLogits::Failed;
        }
    };
    *session = fresh;
    session.set_cpu_logits_required(true);
    if fresh_logits.len() == logits.len() {
        logits.copy_from_slice(&fresh_logits);
    } else {
        logits.fill(0.0);
    }

    let derived_plan_owned = if explicit_multimodal_plan.is_some() {
        None
    } else {
        match build_inline_multimodal_plan_for_request(engine, req) {
            Ok(plan) => plan,
            Err(err) => {
                emit_failed_error(event_tx, err);
                return FirstStepLogits::Failed;
            }
        }
    };
    let effective_multimodal_plan = explicit_multimodal_plan.or(derived_plan_owned.as_ref());

    if let Some(plan) = effective_multimodal_plan {
        if let Err(err) = prefill_multimodal_prompt_plan(engine, plan, session, logits) {
            emit_failed_error(event_tx, err);
            return FirstStepLogits::Failed;
        }
        // Preserve already-generated continuation tokens when recovering mid-turn from
        // `ContextTokenSource::SessionHistory` (`P1-3`).
        let prompt_len = session.token_history.len();
        if resolved_tokens.len() > prompt_len
            && resolved_tokens.starts_with(&session.token_history)
            && let Some(extra_generated) = resolved_tokens.get(prompt_len..)
            && !extra_generated.is_empty()
        {
            if !replay_tokens_on_session(
                guard,
                resolved_tokens,
                prompt_len,
                extra_generated,
                session,
                logits,
            ) {
                return FirstStepLogits::Failed;
            }
            if session.token_history.len() != resolved_tokens.len() {
                session.token_history.clear();
                session.token_history.extend_from_slice(resolved_tokens);
            }
        }
    } else {
        if !replay_tokens_on_session(guard, resolved_tokens, 0, resolved_tokens, session, logits) {
            // prefill_prompt_slice already emitted a failure event (or the turn was cancelled).
            return FirstStepLogits::Failed;
        }
        session.token_history.clear();
        session.token_history.extend_from_slice(resolved_tokens);
    }

    if first_step_logits_usable(logits, engine, eos_id, stop_tokens) {
        tracing::info!(
            context_len = session.token_history.len(),
            "Recovered usable first-step logits via full fresh re-prefill"
        );
        return FirstStepLogits::Recovered;
    }

    tracing::error!(
        context_len = session.token_history.len(),
        "Model produced unusable first-step logits even after a clean full re-prefill"
    );
    emit_failed_error(
        event_tx,
        RuntimeError::Engine(format!(
            "model produced degenerate first-step logits even after recomputing all {} context \
             tokens on a fresh session (the model or its weights are broken, not the cache)",
            session.token_history.len()
        )),
    );
    FirstStepLogits::Failed
}

pub(crate) fn heal_first_step_logits(
    ctx: &super::types::WorkerContext<'_>,
    req: &GenerateRequest,
    (prompt_tokens, multimodal_plan): (&[u32], Option<&flm_tokenizer::PromptPlan>),
    session: &mut SessionState,
    logits: &mut [f32],
    event_tx: &mpsc::Sender<TokenEvent>,
    cancel_token: &Arc<AtomicBool>,
) -> Option<bool> {
    let eos_id = match ctx.engine.eos_token_id() {
        Ok(id) => id,
        Err(err) => {
            emit_failed_error(event_tx, RuntimeError::Engine(err.to_string()));
            return None;
        }
    };
    let resolved_binding = if req.lora_adapters.is_some() || ctx.lora_manager.active_count() > 0 {
        match ctx
            .lora_manager
            .bind_for_request(&ctx.engine.model, req.lora_adapters.as_deref())
        {
            Ok(binding) => Some(binding),
            Err(err) => {
                emit_failed_error(event_tx, RuntimeError::Engine(err.to_string()));
                return None;
            }
        }
    } else {
        None
    };
    let guard = FirstStepLogitsGuard {
        engine: ctx.engine,
        req,
        context_tokens: ContextTokenSource::Explicit(prompt_tokens),
        eos_id,
        stop_tokens: &req.stop_tokens,
        event_tx,
        cancel_token,
        lora_binding: resolved_binding.as_ref(),
    };
    match ensure_usable_first_step_logits_with_plan(&guard, multimodal_plan, session, logits) {
        FirstStepLogits::Usable => Some(false),
        FirstStepLogits::Recovered => Some(true),
        FirstStepLogits::Failed => None,
    }
}

#[cfg(test)]
mod tests;
