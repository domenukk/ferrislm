//! Unpinned and initial session state resolution for worker turn preparation.
#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use flm_agent::{TokenCount, TurnId};

use super::{
    EphemeralPrefixPolicy, ResolvedInitialState, ResolvedSessionWithMetrics, WorkerContext,
    attach_engine_resources, fresh_session_state, resolve_decision_reused_len,
    resolve_pinned_session_state, saturate_u32,
};
use crate::{
    prefix_cache::{ConfigFingerprint, PrefixMatchDecision},
    types::{GenerateRequest, PrefixLookup, ReuseOutcome, SessionId},
};

/// Demotes every other hot session before `keep` allocates device state, unless `req` is an
/// ephemeral request that is never persisted in the registry (title synthesis, anonymous
/// triage). Those never occupy a hot-session slot, so demoting the still-live conversation for
/// them only forces its next turn to rebuild state (a full re-prefill on recurrent models).
pub(in crate::worker) fn demote_other_hot_sessions_for(
    ctx: &mut WorkerContext<'_>,
    req: &GenerateRequest,
    keep: &SessionId,
) {
    if EphemeralPrefixPolicy::for_request(req.session_id.as_ref(), req.mode).persist_session {
        ctx.session_registry.demote_other_hot_sessions(Some(keep));
    }
}

fn resolve_unpinned_session_state(
    ctx: &mut WorkerContext<'_>,
    req: &GenerateRequest,
    turn_id: &TurnId,
    fp: ConfigFingerprint,
    prompt_tokens: &[u32],
) -> flm_common::Result<ResolvedSessionWithMetrics> {
    let target_sid = SessionId::new(turn_id.as_str());
    let (interleaved_outcome, _) = ctx
        .session_registry
        .check_pinned_session_match_take_for_spec(
            ctx.engine.model.spec(),
            &target_sid,
            &req.scope,
            fp,
            prompt_tokens,
            TokenCount::new(1),
        );
    if interleaved_outcome.decision.is_extension()
        && let Some((mut state, logits)) = interleaved_outcome.state
    {
        let reused = resolve_decision_reused_len(
            ctx.engine.model.spec(),
            interleaved_outcome.decision,
            &mut state,
            prompt_tokens.len(),
        );
        attach_engine_resources(&mut state, ctx.engine)?;
        ctx.stats.record_prefix_reuse(reused as u64);
        return Ok(ResolvedSessionWithMetrics::new(
            ResolvedInitialState::new(state, logits, reused, target_sid, Vec::new(), fp),
            Duration::ZERO,
            Duration::ZERO,
            ReuseOutcome::Extension,
        ));
    }
    if ctx.options.prefix_cache.lookup == PrefixLookup::PinnedOnly {
        demote_other_hot_sessions_for(ctx, req, &target_sid);
        let (fresh, logits) = fresh_session_state(ctx.engine)?;
        ctx.stats.record_prefix_miss();
        return Ok(ResolvedSessionWithMetrics::new(
            ResolvedInitialState::new(fresh, logits, 0, target_sid, Vec::new(), fp),
            Duration::ZERO,
            Duration::ZERO,
            ReuseOutcome::Cold,
        ));
    }

    let lookup_start = Instant::now();
    let outcome = ctx.session_registry.find_prefix_match_for_spec(
        ctx.engine.model.spec(),
        &req.scope,
        fp,
        prompt_tokens,
        ctx.options.prefix_cache.min_reused_tokens,
    );
    let lookup_dur = lookup_start.elapsed().max(Duration::from_nanos(1));
    if (outcome.decision.is_extension() || outcome.decision.is_truncatable())
        && let Some((mut state, logits)) = outcome.state
    {
        let restore_start = Instant::now();
        state.detach_device_state();
        demote_other_hot_sessions_for(ctx, req, &target_sid);
        let reused = resolve_decision_reused_len(
            ctx.engine.model.spec(),
            outcome.decision,
            &mut state,
            prompt_tokens.len(),
        );
        attach_engine_resources(&mut state, ctx.engine)?;
        let restore_dur = restore_start.elapsed().max(Duration::from_nanos(1));
        ctx.stats.record_prefix_reuse(reused as u64);
        let reuse_kind = if let PrefixMatchDecision::Truncatable { common } = outcome.decision {
            ReuseOutcome::Truncated {
                common: saturate_u32(common),
            }
        } else if reused > 0 {
            ReuseOutcome::CrossSessionFork
        } else {
            ReuseOutcome::Cold
        };
        Ok(ResolvedSessionWithMetrics::new(
            ResolvedInitialState::new(state, logits, reused, target_sid, Vec::new(), fp),
            lookup_dur,
            restore_dur,
            reuse_kind,
        ))
    } else {
        let restore_start = Instant::now();
        demote_other_hot_sessions_for(ctx, req, &target_sid);
        let (fresh, logits) = fresh_session_state(ctx.engine)?;
        let restore_dur = restore_start.elapsed().max(Duration::from_nanos(1));
        ctx.stats.record_prefix_miss();
        Ok(ResolvedSessionWithMetrics::new(
            ResolvedInitialState::new(fresh, logits, 0, target_sid, Vec::new(), fp),
            lookup_dur,
            restore_dur,
            ReuseOutcome::Cold,
        ))
    }
}

fn try_reuse_alora_base_prefix(
    ctx: &mut WorkerContext<'_>,
    req: &GenerateRequest,
    target_sid: SessionId,
    active_fp: ConfigFingerprint,
    pre_base_tokens: &[u32],
) -> flm_common::Result<Option<ResolvedSessionWithMetrics>> {
    let base_fp = ConfigFingerprint::from_config_with_adapter(
        &ctx.engine.model.config,
        crate::prefix_cache::AdapterIdentity::none(),
        None,
        ctx.engine.model.config.max_position_embeddings,
    );
    let lookup_start = Instant::now();
    let outcome = ctx.session_registry.find_prefix_match_for_spec(
        ctx.engine.model.spec(),
        &req.scope,
        base_fp,
        pre_base_tokens,
        ctx.options.prefix_cache.min_reused_tokens,
    );
    let lookup_dur = lookup_start.elapsed().max(Duration::from_nanos(1));
    let (Some((mut state, logits)), true) = (
        outcome.state,
        outcome.decision.is_extension() || outcome.decision.is_truncatable(),
    ) else {
        return Ok(None);
    };
    let restore_start = Instant::now();
    state.detach_device_state();
    demote_other_hot_sessions_for(ctx, req, &target_sid);
    let reused = match outcome.decision {
        PrefixMatchDecision::Truncatable { common } => {
            let capped = common.min(pre_base_tokens.len());
            if state.step > capped {
                crate::prefix_cache::truncate_pure_attention_session_to_prefix(
                    ctx.engine.model.spec(),
                    &mut state,
                    capped,
                );
            }
            capped
        }
        _ => outcome
            .decision
            .reused_tokens()
            .map_or(0, |t| t.get() as usize)
            .min(pre_base_tokens.len()),
    };
    if reused == 0 {
        return Ok(None);
    }
    attach_engine_resources(&mut state, ctx.engine)?;
    let restore_dur = restore_start.elapsed().max(Duration::from_nanos(1));
    ctx.stats.record_prefix_reuse(reused as u64);
    Ok(Some(ResolvedSessionWithMetrics::new(
        ResolvedInitialState::new(state, logits, reused, target_sid, Vec::new(), active_fp),
        lookup_dur,
        restore_dur,
        ReuseOutcome::CrossSessionFork,
    )))
}

pub(crate) fn resolve_request_config_fingerprint(
    ctx: &WorkerContext<'_>,
    req: &GenerateRequest,
    prompt_tokens: &[u32],
) -> flm_common::Result<(ConfigFingerprint, crate::prefix_cache::AdapterIdentity)> {
    let resolved_lora = ctx
        .lora_manager
        .resolve_effective_adapters(req.lora_adapters.as_deref())?;
    if !resolved_lora.is_empty() {
        crate::lora::validate_resolved_for_model(&ctx.engine.model, &resolved_lora)?;
    }
    let active_adapter =
        crate::lora::adapter_identity_for_resolved(&resolved_lora, Some(prompt_tokens));
    let fp = match req.config_fingerprint {
        Some(explicit_fp) => explicit_fp.with_mixed_adapter(active_adapter),
        None => ConfigFingerprint::from_config_with_adapter(
            &ctx.engine.model.config,
            active_adapter,
            None,
            ctx.engine.model.config.max_position_embeddings,
        ),
    };
    Ok((fp, active_adapter))
}

pub(crate) fn resolve_initial_session_state(
    ctx: &mut WorkerContext<'_>,
    req: &GenerateRequest,
    turn_id: &TurnId,
    prompt_tokens: &[u32],
    message_boundaries: &[usize],
) -> flm_common::Result<ResolvedSessionWithMetrics> {
    let (fp, active_adapter) = resolve_request_config_fingerprint(ctx, req, prompt_tokens)?;

    let policy = EphemeralPrefixPolicy::for_request(req.session_id.as_ref(), req.mode);
    if !policy.lookup_prefix_cache || !ctx.options.prefix_cache.reuse.is_enabled() {
        let sid = req
            .session_id
            .clone()
            .unwrap_or_else(|| SessionId::new(turn_id.as_str()));
        let restore_start = Instant::now();
        demote_other_hot_sessions_for(ctx, req, &sid);
        let (fresh, logits) = fresh_session_state(ctx.engine)?;
        let restore_dur = restore_start.elapsed().max(Duration::from_nanos(1));
        ctx.stats.record_prefix_miss();
        return Ok(ResolvedSessionWithMetrics::new(
            ResolvedInitialState::new(fresh, logits, 0, sid, Vec::new(), fp),
            Duration::ZERO,
            restore_dur,
            ReuseOutcome::Cold,
        ));
    }

    let mut res = if !policy.persist_session {
        resolve_unpinned_session_state(ctx, req, turn_id, fp, prompt_tokens)?
    } else if let Some(pinned_id) = &req.session_id {
        resolve_pinned_session_state(ctx, req, pinned_id, fp, prompt_tokens, message_boundaries)?
    } else {
        resolve_unpinned_session_state(ctx, req, turn_id, fp, prompt_tokens)?
    };

    if res.state.reused_len == 0
        && active_adapter.is_active()
        && ctx.options.prefix_cache.lookup != PrefixLookup::PinnedOnly
    {
        let pre_base = ctx
            .lora_manager
            .pre_invocation_base_tokens(prompt_tokens, req.lora_adapters.as_deref())?;
        if !pre_base.is_empty() && pre_base.len() < prompt_tokens.len() {
            let sid = res.state.session_id.clone();
            if let Some(alora_reused) = try_reuse_alora_base_prefix(ctx, req, sid, fp, pre_base)? {
                res = alora_reused;
            }
        }
    }

    if res.state.reused_len >= prompt_tokens.len()
        && !prompt_tokens.is_empty()
        && !crate::checkpoint::has_non_uniform_finite_logits(&res.state.logits)
    {
        let spec = ctx.engine.model.spec();
        if crate::prefix_cache::supports_truncatable_prefix_recovery(spec)
            && prompt_tokens.len() > 1
        {
            let target = prompt_tokens.len().saturating_sub(1);
            tracing::warn!(
                session_id = %res.state.session_id,
                reused_len = res.state.reused_len,
                target_len = target,
                "Cached session matched full prompt with uniform/zero logits; stepping back one token to recompute logits"
            );
            if res.state.session.step > target {
                crate::prefix_cache::truncate_pure_attention_session_to_prefix(
                    spec,
                    &mut res.state.session,
                    target,
                );
            }
            res.state.reused_len = target;
        } else {
            tracing::warn!(
                session_id = %res.state.session_id,
                reused_len = res.state.reused_len,
                "Cached session matched full prompt with uniform/zero logits; resetting to fresh session state"
            );
            let (fresh, fresh_logits) = fresh_session_state(ctx.engine)?;
            res.state.session = fresh;
            res.state.logits = fresh_logits;
            res.state.reused_len = 0;
            res.state.existing_anchors.clear();
            res.reuse_outcome = ReuseOutcome::Cold;
        }
    }

    Ok(res)
}
