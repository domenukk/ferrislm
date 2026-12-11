//! Round-robin quantum scheduling, slice completion, and queue execution for the runtime worker.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use flm_engine::{SessionState, prefill::chunked::release_session_slot_pins};
use tokio::sync::mpsc;

use super::{
    branch_group::{EnsembleForkMode, MultiBranchDecodeGroup},
    slice::{
        ABORTED_DECODE_COUNT, PRUNED_PREFILL_QUEUE_COUNT, cleanup_cancelled_session,
        coerce_lost_context_slice_outcome, has_pending_worker_commands, has_usable_host_anchor,
        is_usable_device_anchor_slot, is_usable_host_anchor_entry, prepare_turn_cancellable,
        try_restore_gpu_rollback_anchor, update_registry_stats,
    },
};
use crate::{
    config::Scheduling,
    error::RuntimeError,
    prefix_cache::ConfigFingerprint,
    recovery::perform_device_loss_recovery,
    scheduler::{QuantumPolicy, ResidencyGate},
    session::AnchorSnapshot,
    types::{FinishReason, ResidencySignature, SessionId, SessionTier, TokenEvent},
    worker::{
        decode::{
            DecodeSliceArgs, DecodeTelemetry, emit_cancelled_done, emit_decoder_tail,
            emit_done_event, emit_failed_error, run_decode_loop_with_lora, run_decode_slice,
        },
        prepare::{self, render_prompt_once_with_cache},
        types::{
            ActiveSliceTask, GenerationTask, PreparedSlicedTurn, WorkerCommand, WorkerContext,
            WorkerState,
        },
    },
};

pub(crate) struct SliceOutcome {
    pub(crate) session_id: SessionId,
    pub(crate) prompt_tokens_len: usize,
    pub(crate) generated_count: u32,
    pub(crate) reused_tokens: usize,
    pub(crate) fp: ConfigFingerprint,
    pub(crate) max_gen: usize,
    pub(crate) finish_reason: FinishReason,
    pub(crate) is_quantum_yield: bool,
    pub(crate) stream_decoder: crate::worker::reasoning_governor::DecodeStream,
    pub(crate) credits: isize,
    pub(crate) lease_acquired: bool,
    pub(crate) prior_snapshot: Option<crate::worker::types::PriorSessionSnapshot>,
    pub(crate) prior_gpu_meta: Option<crate::worker::types::PriorGpuRollbackMeta>,
}

/// Executes a shared `[0..T_shared]` prefill once and schedules $K \in \{2, 3\}$ ensemble branches
/// in lockstep $M=K$ micro-batches using [`MultiBranchDecodeGroup`] (`L112.A.1`, `L112.A.2`).
///
/// # Errors
/// Returns [`RuntimeError`] if shared prefill or lockstep decode fails.
pub fn run_ensemble_group_in_worker_slice(
    engine: &flm_engine::Engine,
    radix_cache: &mut crate::prefix_cache::RadixKvCache,
    shared_tokens: &[u32],
    role_suffixes: &[Vec<u32>],
    decode_steps: usize,
) -> Result<MultiBranchDecodeGroup, RuntimeError> {
    let branch_count_k = role_suffixes.len().max(2);
    let mut group = MultiBranchDecodeGroup::from_shared_prefill_with_role_suffixes(
        engine,
        radix_cache,
        shared_tokens,
        role_suffixes,
        branch_count_k,
        EnsembleForkMode::CowZeroCopy,
    )?;
    for step in 0..decode_steps {
        let metrics = group.step_lockstep(engine)?;
        tracing::trace!(
            step,
            active_branches = metrics.active_branches_m,
            "stepped MultiBranchDecodeGroup lockstep"
        );
    }
    Ok(group)
}

pub(crate) fn handle_slice_completion(
    worker_state: &mut WorkerState<'_>,
    event_tx: mpsc::Sender<TokenEvent>,
    cancel_token: Arc<AtomicBool>,
    req: Box<crate::types::GenerateRequest>,
    outcome: SliceOutcome,
) {
    if outcome.is_quantum_yield && (outcome.generated_count as usize) < outcome.max_gen {
        let lease_acquired = if outcome.lease_acquired {
            true
        } else {
            worker_state
                .session_registry
                .acquire_lease(&outcome.session_id)
        };
        worker_state.round_robin_queue.push_back(ActiveSliceTask {
            req,
            event_tx,
            cancel_token,
            session_id: outcome.session_id,
            prompt_tokens_len: outcome.prompt_tokens_len,
            generated_count: outcome.generated_count,
            reused_tokens: outcome.reused_tokens,
            fp: outcome.fp,
            max_tokens: outcome.max_gen,
            stream_decoder: outcome.stream_decoder,
            credits: outcome.credits,
            lease_acquired,
            prior_snapshot: outcome.prior_snapshot,
            prior_gpu_meta: outcome.prior_gpu_meta,
        });
    } else {
        let mut decoder = outcome.stream_decoder;
        emit_decoder_tail(
            worker_state.engine,
            decoder.finish(),
            &event_tx,
            &cancel_token,
        );
        if outcome.lease_acquired {
            worker_state
                .session_registry
                .release_lease(&outcome.session_id);
        }
        worker_state.finish_task_in_flight();
        emit_done_event(
            &event_tx,
            outcome.finish_reason,
            outcome.prompt_tokens_len,
            outcome.generated_count,
            outcome.reused_tokens,
        );
    }
}

fn select_next_slice_task(
    worker_state: &mut WorkerState<'_>,
    last_active_sig: &ResidencySignature,
) -> Option<ActiveSliceTask> {
    if matches!(
        worker_state.options.scheduling,
        Scheduling::ResidencyAffinity { .. }
    ) && worker_state.round_robin_queue.len() > 1
        && !last_active_sig.is_empty()
    {
        let mut best_idx = None;
        let mut best_overlap = -1.0f32;
        for (idx, task) in worker_state.round_robin_queue.iter().enumerate() {
            if task.credits <= 0 {
                continue;
            }
            let sig = worker_state
                .session_registry
                .get(&task.session_id)
                .map_or_else(ResidencySignature::empty, |e| e.residency_signature);
            let overlap = if sig.is_empty() {
                0.0
            } else {
                sig.jaccard_overlap(last_active_sig)
            };
            if overlap > best_overlap {
                best_overlap = overlap;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            return worker_state.round_robin_queue.remove(idx);
        }
    }
    worker_state.round_robin_queue.pop_front()
}

pub(crate) fn rollback_cancelled_round_robin_tasks(worker_state: &mut WorkerState<'_>) {
    let mut idx = 0;
    while idx < worker_state.round_robin_queue.len() {
        let is_cancelled = worker_state
            .round_robin_queue
            .get(idx)
            .is_some_and(|task| task.cancel_token.load(Ordering::Acquire));
        if is_cancelled {
            if let Some(cancelled_task) = worker_state.round_robin_queue.remove(idx) {
                rollback_queued_slice_task(worker_state, cancelled_task);
            }
        } else {
            idx += 1;
        }
    }
}

enum RoundRobinAdmissionOutcome {
    Shutdown,
    Admitted(usize),
    Idle,
}

fn try_admit_round_robin_work(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> RoundRobinAdmissionOutcome {
    let can_admit_more = worker_state.round_robin_queue.is_empty()
        || ResidencyGate::can_interleave(
            worker_state.engine,
            worker_state.options,
            worker_state.thermal_state,
            worker_state.round_robin_queue.len(),
        );
    if !can_admit_more {
        return RoundRobinAdmissionOutcome::Idle;
    }
    if worker_state.prefill_queue.has_available_slot()
        && !worker_state.prefill_queue.is_empty()
        && crate::worker::can_admit_prefill_to_execution(worker_state)
    {
        let Some(admitted_count) = crate::worker::admit_prefill_wave(worker_state, command_rx)
        else {
            return RoundRobinAdmissionOutcome::Shutdown;
        };
        if admitted_count > 0 {
            return RoundRobinAdmissionOutcome::Admitted(admitted_count);
        }
    }
    RoundRobinAdmissionOutcome::Idle
}

fn recover_if_device_lost(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> bool {
    if !worker_state.engine.model.context.is_lost() {
        return false;
    }
    if !perform_device_loss_recovery(worker_state, command_rx) {
        tracing::error!(
            "Device loss recovery failed during round-robin; continuing with lost context"
        );
    }
    true
}

pub(crate) fn process_round_robin_queue(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> bool {
    let quantum_policy = QuantumPolicy::from_scheduling(worker_state.options.scheduling);
    let quantum = quantum_policy.quantum_tokens();
    let mut last_active_sig = worker_state
        .round_robin_queue
        .back()
        .and_then(|t| worker_state.session_registry.get(&t.session_id))
        .map_or_else(ResidencySignature::empty, |e| e.residency_signature);

    while !worker_state.round_robin_queue.is_empty() || has_pending_worker_commands() {
        if !crate::worker::drain_incoming_commands(worker_state, command_rx) {
            return false;
        }
        crate::worker::prune_cancelled_prefill_tasks(worker_state);
        rollback_cancelled_round_robin_tasks(worker_state);

        match try_admit_round_robin_work(worker_state, command_rx) {
            RoundRobinAdmissionOutcome::Shutdown => return false,
            RoundRobinAdmissionOutcome::Admitted(admitted_count) => {
                tracing::trace!(
                    admitted_count,
                    active_rr_len = worker_state.round_robin_queue.len(),
                    "Admitted eligible prefill wave before stepping decode quantum"
                );
            }
            RoundRobinAdmissionOutcome::Idle => {}
        }

        if worker_state.round_robin_queue.is_empty() {
            let recovered = recover_if_device_lost(worker_state, command_rx);
            tracing::trace!(recovered, "Exiting empty round-robin queue");
            break;
        }

        let all_exhausted = worker_state
            .round_robin_queue
            .iter()
            .all(|t| t.credits <= 0);
        if all_exhausted {
            for task in &mut worker_state.round_robin_queue {
                let w = task.req.priority.weight();
                let add_credits = match isize::try_from(w.saturating_mul(quantum)).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => isize::MAX,
                };
                task.credits = task.credits.saturating_add(add_credits);
            }
        }

        let coalesced_sig =
            super::coalesced_batch::try_execute_coalesced_round_robin_wave(worker_state, quantum);
        if recover_if_device_lost(worker_state, command_rx) {
            break;
        }
        if let Some(updated_sig) = coalesced_sig {
            if !updated_sig.is_empty() {
                last_active_sig = updated_sig;
            }
            continue;
        }

        let Some(slice_task) = select_next_slice_task(worker_state, &last_active_sig) else {
            let recovered = recover_if_device_lost(worker_state, command_rx);
            tracing::trace!(recovered, "No next slice task selected in round-robin");
            break;
        };

        if slice_task.cancel_token.load(Ordering::Acquire) {
            rollback_queued_slice_task(worker_state, slice_task);
            continue;
        }

        if slice_task.credits <= 0 {
            worker_state.round_robin_queue.push_back(slice_task);
            continue;
        }

        let task_credits_unsigned = usize::try_from(slice_task.credits).unwrap_or(1);
        let slice_tokens = task_credits_unsigned.min(quantum).max(1);
        let updated_sig = execute_slice_task(worker_state, slice_task, slice_tokens);
        if !updated_sig.is_empty() {
            last_active_sig = updated_sig;
        }

        if recover_if_device_lost(worker_state, command_rx) {
            break;
        }
    }
    true
}

pub(crate) fn acquire_hot_session(
    worker_state: &mut WorkerState<'_>,
    session_id: &SessionId,
) -> Result<
    (
        SessionState,
        Vec<f32>,
        Vec<AnchorSnapshot>,
        ResidencySignature,
    ),
    RuntimeError,
> {
    let spill_store = worker_state.session_registry.spill_store().clone();
    worker_state
        .session_registry
        .promote_session_to_hot(session_id, worker_state.engine)?;
    let entry = worker_state
        .session_registry
        .get_mut(session_id)
        .ok_or_else(|| {
            RuntimeError::Internal("Session lost during round-robin execution".to_owned())
        })?;
    let anchors = std::mem::take(&mut entry.anchors);
    let sig = entry.residency_signature;
    let (session, logits) = entry
        .tiered_state
        .take_hot_state(&spill_store)?
        .ok_or_else(|| {
            RuntimeError::Internal("Hot state missing after ensure_hot promotion".to_owned())
        })?;
    Ok((session, logits, anchors, sig))
}

fn release_entry_hot_pins_and_maybe_evict(
    registry: &mut crate::session::SessionRegistry,
    stats: &crate::StatsCollector,
    session_id: &SessionId,
    force_evict: bool,
) {
    if let Some(entry) = registry.get_mut(session_id)
        && let Some((st, _)) = entry.hot_state_mut()
    {
        release_session_slot_pins(st);
    }
    let is_evicted_zombie = registry
        .get(session_id)
        .is_some_and(|e| e.tier() == SessionTier::Evicted);
    if force_evict || is_evicted_zombie {
        let evicted = registry.evict(session_id);
        tracing::trace!(session_id = %session_id, evicted, "Evicted rolled-back or failed slice session");
    }
    update_registry_stats(registry, stats);
}

pub(crate) fn fail_popped_slice_task(
    worker_state: &mut WorkerState<'_>,
    mut task: ActiveSliceTask,
    mut taken_session: Option<SessionState>,
    error_to_emit: Option<RuntimeError>,
) {
    if let Some(ref mut st) = taken_session {
        release_session_slot_pins(st);
    }
    if let Some(entry) = worker_state.session_registry.get_mut(&task.session_id)
        && let Some((st, _)) = entry.hot_state_mut()
    {
        release_session_slot_pins(st);
    }

    if !worker_state.engine.model.context.is_lost() {
        let has_host_gpu_anchor = task
            .prior_gpu_meta
            .as_ref()
            .is_some_and(|(reused_len, _, anchors)| has_usable_host_anchor(*reused_len, anchors));
        if task.prior_snapshot.is_some() || task.prior_gpu_meta.is_some() {
            let rollback_session_opt = match taken_session.take() {
                Some(st) => Some(st),
                None if task.prior_snapshot.is_some() || has_host_gpu_anchor => {
                    Some(SessionState::from_config(&worker_state.engine.model.config))
                }
                None => None,
            };
            if let Some(rollback_session) = rollback_session_opt {
                restore_cancelled_gpu_or_cpu_session(
                    worker_state.session_registry,
                    worker_state.stats,
                    CancelledSessionRollback {
                        session_id: &task.session_id,
                        scope: task.req.scope.clone(),
                        fp: task.fp,
                        session: rollback_session,
                        prior_snapshot: task.prior_snapshot.take(),
                        prior_gpu_meta: task.prior_gpu_meta.take(),
                    },
                );
            } else {
                release_entry_hot_pins_and_maybe_evict(
                    worker_state.session_registry,
                    worker_state.stats,
                    &task.session_id,
                    true,
                );
            }
        } else {
            release_entry_hot_pins_and_maybe_evict(
                worker_state.session_registry,
                worker_state.stats,
                &task.session_id,
                task.reused_tokens == 0,
            );
        }
    }

    if task.lease_acquired {
        worker_state
            .session_registry
            .release_lease(&task.session_id);
    }
    worker_state.finish_task_in_flight();
    if let Some(err) = error_to_emit {
        let tail = task.stream_decoder.finish();
        if !tail.is_empty() {
            emit_decoder_tail(
                worker_state.engine,
                tail,
                &task.event_tx,
                &task.cancel_token,
            );
        }
        emit_failed_error(&task.event_tx, err);
    }
    emit_done_event(
        &task.event_tx,
        FinishReason::Error,
        task.prompt_tokens_len,
        task.generated_count,
        task.reused_tokens,
    );
}

pub(crate) fn execute_slice_task(
    worker_state: &mut WorkerState<'_>,
    mut task: ActiveSliceTask,
    quantum: usize,
) -> ResidencySignature {
    let (mut session, mut logits, existing_anchors, sig) =
        match acquire_hot_session(worker_state, &task.session_id) {
            Ok(quad) => quad,
            Err(err) => {
                fail_popped_slice_task(worker_state, task, None, Some(err));
                return ResidencySignature::empty();
            }
        };

    let prev_generated = task.generated_count;
    let slice_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_decode_slice(
            &mut DecodeSliceArgs {
                engine: worker_state.engine,
                req: &task.req,
                session: &mut session,
                logits: &mut logits,
                event_tx: &task.event_tx,
                cancel_token: &task.cancel_token,
                slice_tokens: quantum,
                max_tokens: task.max_tokens,
                stream_decoder: &mut task.stream_decoder,
                lora_manager: Some(worker_state.lora_manager),
            },
            &mut task.generated_count,
            DecodeTelemetry::enabled(worker_state.stats, worker_state.options.stats_hz),
        )
    }));
    let (raw_finish_reason, raw_is_quantum_yield) = match slice_outcome {
        Ok(pair) => pair,
        Err(panic_payload) => {
            let message = crate::worker::extract_panic_message(panic_payload.as_ref());
            tracing::error!(
                session_id = %task.session_id,
                panic = %message,
                "Runtime worker caught panic during round-robin decode slice; evicting session"
            );
            crate::worker::cleanup_panicked_slice_task(worker_state, session, &task, message);
            return ResidencySignature::empty();
        }
    };
    let newly_generated = task.generated_count.saturating_sub(prev_generated);
    let newly_gen_isize = match isize::try_from(newly_generated) {
        Ok(v) => v,
        Err(err) => {
            tracing::error!("newly_generated count overflowed isize: {err}");
            isize::MAX
        }
    };
    let remaining_credits = task.credits.saturating_sub(newly_gen_isize);
    let mut final_sig = sig;

    let context_lost = worker_state.engine.model.context.is_lost();
    let (finish_reason, is_quantum_yield) = coerce_lost_context_slice_outcome(
        context_lost,
        &task.event_tx,
        raw_finish_reason,
        raw_is_quantum_yield,
    );
    let mut out_prior_snapshot = task.prior_snapshot.take();
    let mut out_prior_gpu_meta = task.prior_gpu_meta.take();

    if !context_lost
        && (finish_reason == FinishReason::Cancelled || finish_reason == FinishReason::Error)
    {
        if finish_reason == FinishReason::Cancelled {
            ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
        }
        restore_cancelled_gpu_or_cpu_session(
            worker_state.session_registry,
            worker_state.stats,
            CancelledSessionRollback {
                session_id: &task.session_id,
                scope: task.req.scope.clone(),
                fp: task.fp,
                session,
                prior_snapshot: out_prior_snapshot.take(),
                prior_gpu_meta: out_prior_gpu_meta.take(),
            },
        );
    } else if finish_reason != FinishReason::Error
        && !context_lost
        && prepare::EphemeralPrefixPolicy::for_request(task.req.session_id.as_ref(), task.req.mode)
            .persist_session
    {
        release_session_slot_pins(&mut session);
        match worker_state.lora_manager.compute_adapter_identity(
            task.req.lora_adapters.as_deref(),
            Some(&session.token_history),
        ) {
            Ok(post_id) => {
                task.fp = task.fp.with_mixed_adapter(post_id);
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed computing post-slice LoRA identity");
            }
        }
        let yields_more = is_quantum_yield && (task.generated_count as usize) < task.max_tokens;
        if yields_more && let Some(entry) = worker_state.session_registry.get_mut(&task.session_id)
        {
            entry.config_fingerprint = task.fp;
            entry.tiered_state = crate::tiered_state::TieredSessionState::new_hot(session, logits);
            entry.anchors = existing_anchors;
            entry.prefix_hash = crate::prefix_cache::PrefixHash::from_tokens(entry.token_history());
            let mut next_sig = sig;
            if let Some((st, _)) = entry.hot_state() {
                next_sig.update_from_model_state(&st.model_state);
            }
            entry.residency_signature = next_sig;
            entry.recompute_estimated_memory();
            final_sig = next_sig;
            if !task.lease_acquired {
                task.lease_acquired = worker_state
                    .session_registry
                    .acquire_lease(&task.session_id);
            }
            update_registry_stats(worker_state.session_registry, worker_state.stats);
        } else {
            if !yields_more {
                out_prior_snapshot = None;
                out_prior_gpu_meta = None;
            }
            worker_state.session_registry.insert_or_update_scoped(
                &task.session_id,
                task.req.scope.clone(),
                task.fp,
                session,
                logits,
                existing_anchors,
            );
            if let Some(entry) = worker_state.session_registry.get_mut(&task.session_id) {
                entry.residency_signature = sig;
            }
            if yields_more && !task.lease_acquired {
                task.lease_acquired = worker_state
                    .session_registry
                    .acquire_lease(&task.session_id);
            }
            update_registry_stats(worker_state.session_registry, worker_state.stats);
        }
    } else {
        if finish_reason == FinishReason::Cancelled {
            ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
        }
        out_prior_snapshot = None;
        out_prior_gpu_meta = None;
        release_session_slot_pins(&mut session);
    }

    handle_slice_completion(
        worker_state,
        task.event_tx,
        task.cancel_token,
        task.req,
        SliceOutcome {
            session_id: task.session_id,
            prompt_tokens_len: task.prompt_tokens_len,
            generated_count: task.generated_count,
            reused_tokens: task.reused_tokens,
            fp: task.fp,
            max_gen: task.max_tokens,
            finish_reason,
            is_quantum_yield,
            stream_decoder: task.stream_decoder,
            credits: remaining_credits,
            lease_acquired: task.lease_acquired,
            prior_snapshot: out_prior_snapshot,
            prior_gpu_meta: out_prior_gpu_meta,
        },
    );
    final_sig
}

pub(crate) fn rollback_queued_slice_task(
    worker_state: &mut WorkerState<'_>,
    mut task: ActiveSliceTask,
) {
    ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
    let has_host_gpu_anchor = task
        .prior_gpu_meta
        .as_ref()
        .is_some_and(|(reused_len, _, anchors)| has_usable_host_anchor(*reused_len, anchors));
    if task.prior_snapshot.is_some() || task.prior_gpu_meta.is_some() {
        let taken_session_opt = match acquire_hot_session(worker_state, &task.session_id) {
            Ok((st, _, _, _)) => Some(st),
            Err(err) if task.prior_snapshot.is_some() || has_host_gpu_anchor => {
                tracing::debug!(
                    error = %err,
                    session = %task.session_id,
                    "Session not hot during slice rollback; constructing base SessionState for host snapshot/anchor"
                );
                Some(SessionState::from_config(&worker_state.engine.model.config))
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    session = %task.session_id,
                    "Session not hot and lacks host rollback anchor; evicting instead of inserting empty session"
                );
                None
            }
        };
        if let Some(taken_session) = taken_session_opt {
            restore_cancelled_gpu_or_cpu_session(
                worker_state.session_registry,
                worker_state.stats,
                CancelledSessionRollback {
                    session_id: &task.session_id,
                    scope: task.req.scope.clone(),
                    fp: task.fp,
                    session: taken_session,
                    prior_snapshot: task.prior_snapshot.take(),
                    prior_gpu_meta: task.prior_gpu_meta.take(),
                },
            );
        } else {
            release_entry_hot_pins_and_maybe_evict(
                worker_state.session_registry,
                worker_state.stats,
                &task.session_id,
                true,
            );
        }
    } else {
        release_entry_hot_pins_and_maybe_evict(
            worker_state.session_registry,
            worker_state.stats,
            &task.session_id,
            task.reused_tokens == 0,
        );
    }
    if task.lease_acquired {
        worker_state
            .session_registry
            .release_lease(&task.session_id);
    }
    worker_state.finish_task_in_flight();
    emit_cancelled_done(&task.event_tx);
}

pub(crate) fn execute_generation_with_queue(
    ctx: &mut WorkerContext<'_>,
    command_rx: Option<&mut mpsc::Receiver<WorkerCommand>>,
    task: &GenerationTask<'_>,
) {
    tracing::debug!(turn_id = ?task.turn_id, "Executing generation request");

    let gen_start = Instant::now();
    let Some(prepared) = (if command_rx.is_some() {
        prepare_turn_cancellable(ctx, command_rx, task)
    } else {
        if task.cancel_token.load(Ordering::Acquire) {
            PRUNED_PREFILL_QUEUE_COUNT.fetch_add(1, Ordering::Release);
            ctx.finish_in_flight();
            emit_cancelled_done(task.event_tx);
            return;
        }
        let prepare_start = Instant::now();
        let rendered_prompt =
            match render_prompt_once_with_cache(ctx.engine, ctx.cached_base_template, task.req) {
                Ok(rendered) => rendered,
                Err(err) => {
                    ctx.finish_in_flight();
                    emit_failed_error(task.event_tx, RuntimeError::InvalidRequest(err));
                    return;
                }
            };
        if task.cancel_token.load(Ordering::Acquire) {
            PRUNED_PREFILL_QUEUE_COUNT.fetch_add(1, Ordering::Release);
            ctx.finish_in_flight();
            emit_cancelled_done(task.event_tx);
            return;
        }
        let prepare_dur = prepare_start
            .elapsed()
            .max(std::time::Duration::from_nanos(1));
        prepare::prepare_session_state(
            ctx,
            task.req,
            task.turn_id,
            &rendered_prompt,
            prepare_dur,
            task.event_tx,
            task.cancel_token,
        )
        .map(|p| PreparedSlicedTurn {
            prompt_tokens: rendered_prompt.tokens,
            session: p.session,
            logits: p.logits,
            session_id: p.session_id,
            anchors: p.anchors,
            reused_len: p.reused_len,
            fp: p.fp,
            prior_snapshot: p.prior_snapshot,
            prior_gpu_meta: p.prior_gpu_meta,
        })
    }) else {
        return;
    };
    ctx.flight_recorder
        .record(crate::telemetry::FlightEventKind::TurnStarted {
            prompt_tokens: prepared.prompt_tokens.len(),
        });

    let prompt_tokens = prepared.prompt_tokens;
    let mut session = prepared.session;
    let mut logits = prepared.logits;
    let session_id = prepared.session_id;
    let anchors = prepared.anchors;
    let reused_len = prepared.reused_len;
    let fp = prepared.fp;
    let prior_snapshot = prepared.prior_snapshot;
    let prior_gpu_meta = prepared.prior_gpu_meta;

    let lease_acquired = ctx.session_registry.acquire_lease(&session_id);

    let (raw_finish_reason, generated_count) = run_decode_loop_with_lora(
        ctx.engine,
        Some(ctx.lora_manager),
        task.req,
        &mut session,
        &mut logits,
        (task.event_tx, task.cancel_token),
        DecodeTelemetry::enabled(ctx.stats, ctx.stats_hz),
    );
    let context_lost = ctx.engine.model.context.is_lost();
    let (finish_reason, _yields) =
        coerce_lost_context_slice_outcome(context_lost, task.event_tx, raw_finish_reason, false);

    if !context_lost
        && (finish_reason == FinishReason::Cancelled || finish_reason == FinishReason::Error)
    {
        if finish_reason == FinishReason::Cancelled {
            ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
        }
        restore_cancelled_gpu_or_cpu_session(
            ctx.session_registry,
            ctx.stats,
            CancelledSessionRollback {
                session_id: &session_id,
                scope: task.req.scope.clone(),
                fp,
                session,
                prior_snapshot,
                prior_gpu_meta,
            },
        );
    } else if finish_reason != FinishReason::Error
        && !context_lost
        && prepare::EphemeralPrefixPolicy::for_request(task.req.session_id.as_ref(), task.req.mode)
            .persist_session
    {
        release_session_slot_pins(&mut session);
        ctx.engine.update_live_residency(&session);
        let persist_fp = match ctx.lora_manager.compute_adapter_identity(
            task.req.lora_adapters.as_deref(),
            Some(&session.token_history),
        ) {
            Ok(post_id) => fp.with_mixed_adapter(post_id),
            Err(err) => {
                tracing::debug!(error = %err, "Failed computing post-decode LoRA identity");
                fp
            }
        };
        ctx.session_registry.insert_or_update_scoped(
            &session_id,
            task.req.scope.clone(),
            persist_fp,
            session,
            logits,
            anchors,
        );
        update_registry_stats(ctx.session_registry, ctx.stats);
    } else {
        if finish_reason == FinishReason::Cancelled {
            ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
        }
        release_session_slot_pins(&mut session);
        ctx.engine.update_live_residency(&session);
    }

    if lease_acquired {
        ctx.session_registry.release_lease(&session_id);
    }
    ctx.finish_in_flight();
    emit_done_event(
        task.event_tx,
        finish_reason,
        prompt_tokens.len(),
        generated_count,
        reused_len,
    );

    let elapsed_ms = match u64::try_from(gen_start.elapsed().as_millis()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    ctx.flight_recorder
        .record(crate::telemetry::FlightEventKind::TurnCompleted {
            generated_tokens: generated_count as usize,
            elapsed_ms,
        });
}

pub(crate) fn capture_prior_gpu_rollback_meta(
    session: &mut SessionState,
    reused_len: usize,
    logits: &[f32],
    existing_anchors: &[AnchorSnapshot],
) -> Option<(usize, Vec<f32>, Vec<AnchorSnapshot>)> {
    if session.force_cpu || session.gpu_state.is_none() || reused_len == 0 {
        return None;
    }
    let mut prior_anchors = existing_anchors.to_vec();
    let has_rollback_anchor = prior_anchors.iter().rev().any(|a| {
        is_usable_device_anchor_slot(session, a, reused_len)
            || is_usable_host_anchor_entry(a, reused_len)
    });
    if !has_rollback_anchor {
        if session.step != reused_len || session.token_history.len() < reused_len {
            tracing::debug!(
                session_step = session.step,
                history_len = session.token_history.len(),
                reused_len,
                "Skipping live GPU rollback anchor capture because session step does not match reused_len"
            );
            return None;
        }
        let prefix = session
            .token_history
            .get(..reused_len)
            .unwrap_or(&session.token_history)
            .to_vec();
        let saved_history = if session.token_history.len() > reused_len {
            Some(std::mem::replace(
                &mut session.token_history,
                prefix.clone(),
            ))
        } else {
            None
        };
        let capture_res = session.capture_device_anchor(logits);
        if let Some(full_history) = saved_history {
            session.token_history = full_history;
        }
        match capture_res {
            Ok(slot_idx) => {
                prior_anchors.push(AnchorSnapshot::new_device(
                    prefix,
                    slot_idx,
                    logits.to_vec(),
                    session,
                ));
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    reused_len,
                    "Falling back to hot snapshot for GPU rollback anchor"
                );
                match session.try_snapshot_mut() {
                    Ok(mut snap) if snap.step == reused_len => {
                        snap.token_history = prefix;
                        prior_anchors.push(AnchorSnapshot::new_hot(snap, logits.to_vec()));
                    }
                    Ok(snap) => {
                        tracing::warn!(
                            snap_step = snap.step,
                            reused_len,
                            "Skipping hot GPU rollback anchor because snapshot step mismatched reused_len"
                        );
                        return None;
                    }
                    Err(sync_err) => {
                        tracing::warn!(
                            error = %sync_err,
                            reused_len,
                            "Skipping GPU rollback anchor because device sync failed"
                        );
                        return None;
                    }
                }
            }
        }
    }
    Some((reused_len, logits.to_vec(), prior_anchors))
}

pub(crate) struct CancelledSessionRollback<'a> {
    pub(crate) session_id: &'a SessionId,
    pub(crate) scope: crate::types::PrincipalScope,
    pub(crate) fp: ConfigFingerprint,
    pub(crate) session: SessionState,
    pub(crate) prior_snapshot: Option<(SessionState, Vec<f32>, Vec<AnchorSnapshot>)>,
    pub(crate) prior_gpu_meta: Option<(usize, Vec<f32>, Vec<AnchorSnapshot>)>,
}

pub(crate) fn restore_cancelled_gpu_or_cpu_session(
    registry: &mut crate::session::SessionRegistry,
    stats: &crate::StatsCollector,
    mut rollback: CancelledSessionRollback<'_>,
) {
    if rollback.prior_snapshot.is_none()
        && let Some((reused_len, mut prior_logits, mut prior_anchors)) = rollback.prior_gpu_meta
    {
        release_session_slot_pins(&mut rollback.session);
        if try_restore_gpu_rollback_anchor(
            &mut rollback.session,
            reused_len,
            &mut prior_logits,
            &prior_anchors,
        ) {
            if rollback.session.gpu_state.is_none() {
                prior_anchors.retain(|a| !a.is_device());
            }
            registry.insert_or_update_scoped(
                rollback.session_id,
                rollback.scope,
                rollback.fp,
                rollback.session,
                prior_logits,
                prior_anchors,
            );
        } else {
            let evicted = registry.evict(rollback.session_id);
            tracing::debug!(
                session_id = %rollback.session_id,
                evicted,
                reused_len,
                "Evicted cancelled GPU session because rollback anchor could not be restored"
            );
        }
        update_registry_stats(registry, stats);
    } else {
        cleanup_cancelled_session(
            registry,
            stats,
            rollback.session_id,
            rollback.scope,
            rollback.fp,
            rollback.session,
            rollback.prior_snapshot,
        );
    }
}
