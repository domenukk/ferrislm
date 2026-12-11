//! Relaunch and divergent pinned-session checkpoint restoration (`L145.A.2`, `L153.H.3`).

#![forbid(unsafe_code)]

use flm_engine::SessionState;

use crate::{
    checkpoint::{
        fp_scoped_spill_session_id, has_non_uniform_finite_logits, load_checkpoint_from_disk,
        pregen_anchor_store_for_spill, select_checkpoint_at_or_before,
        store_scoped_session_ctx_checkpoints, take_scoped_session_ctx_checkpoints,
    },
    prefix_cache::{
        ConfigFingerprint, PrefixMatchDecision, classify_prefix_match, common_prefix_length,
    },
    types::{PrincipalScope, SessionId},
    worker::{
        prepare::{ResolvedInitialState, attach_engine_resources, fresh_session_state},
        types::WorkerContext,
    },
};

fn finalize_relaunch_restore(
    ctx: &mut WorkerContext<'_>,
    mut state: SessionState,
    logits: Vec<f32>,
    step: usize,
    pinned_id: &SessionId,
    fp: ConfigFingerprint,
) -> flm_common::Result<Option<ResolvedInitialState>> {
    attach_engine_resources(&mut state, ctx.engine)?;
    ctx.session_registry.clear_yield(pinned_id);
    ctx.stats.record_prefix_reuse(step as u64);
    Ok(Some(ResolvedInitialState::new(
        state,
        logits,
        step,
        pinned_id.clone(),
        Vec::new(),
        fp,
    )))
}

fn try_restore_relaunch_pinned_session(
    ctx: &mut WorkerContext<'_>,
    pinned_id: &SessionId,
    fp: ConfigFingerprint,
    prompt_tokens: &[u32],
    min_reused: usize,
) -> flm_common::Result<Option<ResolvedInitialState>> {
    if ctx.session_registry.get(pinned_id).is_some() {
        return Ok(None);
    }
    let spill_store = ctx.session_registry.spill_store().clone();
    let pregen_store = pregen_anchor_store_for_spill(&spill_store, fp);
    if pregen_store.anchor_path(pinned_id).is_file() {
        let (mut fresh_pregen, _) = fresh_session_state(ctx.engine)?;
        match crate::prefix_cache::resume_session_from_persisted_pregen_anchor(
            &pregen_store,
            pinned_id,
            &mut fresh_pregen,
            prompt_tokens,
            flm_agent::Role::User,
        ) {
            Ok(outcome) => {
                if let crate::types::ReuseOutcome::AnchorRestore { anchor_position } =
                    outcome.reuse_outcome
                    && (anchor_position as usize) >= min_reused
                    && let Some(logits) = outcome.restored_logits
                    && has_non_uniform_finite_logits(&logits)
                {
                    return finalize_relaunch_restore(
                        ctx,
                        fresh_pregen,
                        logits,
                        anchor_position as usize,
                        pinned_id,
                        fp,
                    );
                }
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    session_id = %pinned_id,
                    "Ignoring unreadable/corrupted persisted pregen anchor on relaunch; falling back"
                );
            }
        }
    }
    let scoped_spill_id = fp_scoped_spill_session_id(pinned_id, fp);
    if let Some(payload) = spill_store
        .load_anchor(&scoped_spill_id)
        .map_err(|err| flm_common::Error::Compute(err.to_string()))?
    {
        let step = payload.step;
        if step >= min_reused && prompt_tokens.starts_with(&payload.token_history) {
            let (state, logits) = payload.into_session_state();
            if has_non_uniform_finite_logits(&logits) {
                return finalize_relaunch_restore(ctx, state, logits, step, pinned_id, fp);
            }
        }
    }
    if let Some(ckpt) = load_checkpoint_from_disk(spill_store.spill_dir(), &scoped_spill_id)? {
        let target_pos = if prompt_tokens.starts_with(&ckpt.token_prefix) {
            Some(ckpt.position)
        } else if ckpt.can_truncate_to_prefix() {
            let lcp = common_prefix_length(&ckpt.token_prefix, prompt_tokens).min(ckpt.position);
            Some(if lcp == prompt_tokens.len() {
                lcp.saturating_sub(1)
            } else {
                lcp
            })
        } else {
            None
        };
        if let Some(step) = target_pos
            && step >= min_reused
        {
            let (mut fresh, _) = fresh_session_state(ctx.engine)?;
            match ckpt.restore_restarted_session_to_prefix(&mut fresh, step) {
                Ok(logits) if has_non_uniform_finite_logits(&logits) => {
                    return finalize_relaunch_restore(ctx, fresh, logits, step, pinned_id, fp);
                }
                Ok(_uniform_logits) => {
                    tracing::debug!(step, "Skipped non-finite or uniform relaunch checkpoint");
                }
                Err(err) => {
                    tracing::debug!(step, error = %err, "Failed to restore restarted session checkpoint");
                }
            }
        }
    }
    Ok(None)
}

fn find_matching_device_anchor(
    ctx: &WorkerContext<'_>,
    pinned_id: &SessionId,
    prompt_tokens: &[u32],
    divergence_pos: usize,
    min_reused: usize,
) -> Option<(usize, usize)> {
    let entry = ctx.session_registry.get(pinned_id)?;
    if entry.anchors.windows(2).all(|w| {
        w.first()
            .zip(w.get(1))
            .is_some_and(|(a, b)| a.token_history.len() <= b.token_history.len())
    }) && let Some(idx) = crate::prefix_cache::select_deepest_anchor_binary_search(
        &entry.anchors,
        divergence_pos,
        min_reused,
        |a| a.token_history.len(),
    ) && let Some(a) = entry.anchors.get(idx)
        && let Some(slot_idx) = a.device_slot
        && prompt_tokens.starts_with(&a.token_history)
    {
        return Some((a.token_history.len(), slot_idx));
    }
    entry
        .anchors
        .iter()
        .filter_map(|a| {
            let slot_idx = a.device_slot?;
            let len = a.token_history.len();
            (len >= min_reused
                && len <= divergence_pos
                && prompt_tokens.starts_with(&a.token_history))
            .then_some((len, slot_idx))
        })
        .max_by_key(|(len, _)| *len)
}

fn take_or_fork_pinned_session_state(
    ctx: &mut WorkerContext<'_>,
    pinned_id: &SessionId,
    scope: &PrincipalScope,
    fp: ConfigFingerprint,
) -> Option<(SessionState, Vec<f32>)> {
    let spill_store = ctx.session_registry.spill_store().clone();
    let entry = ctx.session_registry.get_mut(pinned_id)?;
    if entry.scope != *scope || entry.config_fingerprint != fp {
        return None;
    }
    match entry.tiered_state.take_hot_state_with_metrics(&spill_store) {
        Ok(Some((state, logits, _metrics))) => Some((state, logits)),
        Ok(None) => match entry.tiered_state.fork_snapshot(&spill_store) {
            Ok(Some((state, logits))) => Some((state, logits)),
            Ok(None) => None,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    session_id = %pinned_id,
                    "Failed to fork snapshot for divergent session restore"
                );
                None
            }
        },
        Err(err) => {
            tracing::warn!(
                error = %err,
                session_id = %pinned_id,
                "Failed to take hot state for divergent session restore"
            );
            None
        }
    }
}

/// Attempt to recover a divergent pinned session by restoring the newest [`ContextCheckpoint`](crate::checkpoint::ContextCheckpoint)
/// at or before the divergence position $p$ (`L145.A.2`).
pub(crate) fn try_restore_divergent_pinned_session(
    ctx: &mut WorkerContext<'_>,
    pinned_id: &SessionId,
    scope: &PrincipalScope,
    fp: ConfigFingerprint,
    prompt_tokens: &[u32],
    decision: PrefixMatchDecision,
) -> flm_common::Result<Option<ResolvedInitialState>> {
    let (divergence_pos, is_relaunch) = match decision {
        PrefixMatchDecision::Divergent { matched, .. } => (matched.get() as usize, false),
        PrefixMatchDecision::Miss => (prompt_tokens.len(), true),
        _ => return Ok(None),
    };
    let min_reused = ctx.options.prefix_cache.min_reused_tokens.get() as usize;
    if !is_relaunch && divergence_pos < min_reused {
        return Ok(None);
    }
    if is_relaunch {
        return try_restore_relaunch_pinned_session(ctx, pinned_id, fp, prompt_tokens, min_reused);
    }

    if let Some((anchor_pos, slot_idx)) =
        find_matching_device_anchor(ctx, pinned_id, prompt_tokens, divergence_pos, min_reused)
    {
        tracing::debug!(
            session_id = %pinned_id,
            divergence_pos,
            anchor_pos,
            slot_idx,
            "Restoring device-resident anchor for divergent pinned session"
        );
        let Some((mut state, mut logits)) =
            take_or_fork_pinned_session_state(ctx, pinned_id, scope, fp)
        else {
            return Ok(None);
        };
        if state.gpu_state.is_some() {
            state.restore_device_anchor(slot_idx, &mut logits)?;
        }
        attach_engine_resources(&mut state, ctx.engine)?;
        ctx.session_registry.clear_yield(pinned_id);
        ctx.stats.record_prefix_reuse(anchor_pos as u64);
        let mut anchors = ctx.session_registry.take_anchors(pinned_id);
        anchors.retain(|a| {
            matches!(
                classify_prefix_match(&a.token_history, prompt_tokens),
                PrefixMatchDecision::Extension { .. }
            )
        });
        let reg_id = ctx.session_registry.registry_id();
        let mut checkpoints = take_scoped_session_ctx_checkpoints(reg_id, scope, pinned_id);
        checkpoints.retain(|c| c.position <= anchor_pos);
        store_scoped_session_ctx_checkpoints(reg_id, scope, pinned_id, checkpoints);
        return Ok(Some(ResolvedInitialState {
            session: state,
            logits,
            reused_len: anchor_pos,
            session_id: pinned_id.clone(),
            existing_anchors: anchors,
            fingerprint: fp,
        }));
    }

    let reg_id = ctx.session_registry.registry_id();
    let mut checkpoints = take_scoped_session_ctx_checkpoints(reg_id, scope, pinned_id);
    let Some(ckpt) = select_checkpoint_at_or_before(&checkpoints, divergence_pos).cloned() else {
        store_scoped_session_ctx_checkpoints(reg_id, scope, pinned_id, checkpoints);
        return Ok(None);
    };
    if ckpt.position < min_reused || !prompt_tokens.starts_with(&ckpt.token_prefix) {
        tracing::debug!(
            session_id = %pinned_id,
            divergence_pos,
            ckpt_pos = ckpt.position,
            "Context checkpoint prefix mismatch or below min_reused"
        );
        store_scoped_session_ctx_checkpoints(reg_id, scope, pinned_id, checkpoints);
        return Ok(None);
    }
    tracing::debug!(
        session_id = %pinned_id,
        divergence_pos,
        restored_pos = ckpt.position,
        "Restoring context checkpoint for divergent pinned session"
    );

    let Some((mut state, _logits)) = take_or_fork_pinned_session_state(ctx, pinned_id, scope, fp)
    else {
        store_scoped_session_ctx_checkpoints(reg_id, scope, pinned_id, checkpoints);
        return Ok(None);
    };
    let logits = ckpt.restore_into(&mut state)?;
    let reused = ckpt.position;
    checkpoints.retain(|c| c.position <= reused);
    store_scoped_session_ctx_checkpoints(reg_id, scope, pinned_id, checkpoints);

    attach_engine_resources(&mut state, ctx.engine)?;
    ctx.session_registry.clear_yield(pinned_id);
    ctx.stats.record_prefix_reuse(reused as u64);
    let mut anchors = ctx.session_registry.take_anchors(pinned_id);
    anchors.retain(|a| {
        matches!(
            classify_prefix_match(&a.token_history, prompt_tokens),
            PrefixMatchDecision::Extension { .. }
        )
    });
    Ok(Some(ResolvedInitialState {
        session: state,
        logits,
        reused_len: reused,
        session_id: pinned_id.clone(),
        existing_anchors: anchors,
        fingerprint: fp,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, atomic::AtomicUsize};

    use flm_agent::types::TokenCount;

    use super::*;
    use crate::{
        checkpoint::{
            ContextCheckpoint, get_scoped_session_ctx_checkpoints,
            store_scoped_session_ctx_checkpoints, take_scoped_session_ctx_checkpoints,
        },
        config::RuntimeOptions,
        lora::AdapterHotSwapManager,
        session::SessionRegistry,
        stats::StatsCollector,
        telemetry::FlightRecorder,
    };

    #[test]
    fn try_restore_divergent_pinned_session_preserves_checkpoints_when_divergence_precedes_all() {
        let Ok(vk_ctx) = gpu_compute::vulkan::Context::new() else {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan context required"
            );
            flm_testkit::gpu::warn_no_gpu();
            return;
        };
        let spec = flm_testkit::tiny_model::TinyModelSpec {
            num_layers: 1,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 1024,
        };
        let config =
            flm_model::ModelConfig::from_json_str(&spec.config_json_string()).expect("config");
        let engine = flm_engine::Engine::with_dummy(
            Arc::new(vk_ctx),
            &config,
            Arc::new(flm_tokenizer::BpeTokenizer::dummy()),
        )
        .expect("dummy engine");

        let mut options = RuntimeOptions::default();
        options.prefix_cache.min_reused_tokens = TokenCount::new(4);
        let mut session_registry =
            SessionRegistry::new(options.effective_max_sessions(), options.session_idle_ttl);
        let stats = StatsCollector::new();
        let in_flight = Arc::new(AtomicUsize::new(0));
        let flight_recorder = Arc::new(FlightRecorder::new(16));
        let lora_manager = Arc::new(AdapterHotSwapManager::new());

        let pinned_id = SessionId::new("sess-divergent-preserve-ckpts");
        let mut session_state = SessionState::for_model_with_policy(&engine.model, &engine.policy);
        session_state.step = 32;
        session_state.token_history = (1..=32).collect();
        let reg_id = session_registry.registry_id();
        let ckpt_at_32 = ContextCheckpoint::capture(&session_state, &[0.1, 0.9]);
        store_scoped_session_ctx_checkpoints(
            reg_id,
            &PrincipalScope::default(),
            &pinned_id,
            vec![ckpt_at_32],
        );

        let mut worker_ctx = WorkerContext {
            engine: &engine,
            cached_base_template: None,
            session_registry: &mut session_registry,
            options: &options,
            stats: &stats,
            stats_hz: options.stats_hz,
            in_flight: &in_flight,
            flight_recorder: &flight_recorder,
            lora_manager: &lora_manager,
        };

        let fp = ConfigFingerprint::from_config(
            &engine.model.config,
            None,
            None,
            engine.model.config.max_position_embeddings,
        );
        let prompt_tokens: Vec<u32> = (1..=16).collect();
        // Divergence at token 8 (>= min_reused=4, but < checkpoint position 32).
        let decision = PrefixMatchDecision::Divergent {
            matched: TokenCount::new(8),
            total: TokenCount::new(16),
        };
        let restored = try_restore_divergent_pinned_session(
            &mut worker_ctx,
            &pinned_id,
            &PrincipalScope::default(),
            fp,
            &prompt_tokens,
            decision,
        )
        .expect("try_restore_divergent_pinned_session should not error");
        assert!(restored.is_none());

        let preserved =
            get_scoped_session_ctx_checkpoints(reg_id, &PrincipalScope::default(), &pinned_id);
        assert_eq!(
            preserved.len(),
            1,
            "stored context checkpoints must not be lost when select_checkpoint_at_or_before returns None"
        );
        assert_eq!(preserved[0].position, 32);

        // Clean up global map entry for this test session id.
        let cleaned =
            take_scoped_session_ctx_checkpoints(reg_id, &PrincipalScope::default(), &pinned_id);
        assert_eq!(cleaned.len(), 1);
    }
}
