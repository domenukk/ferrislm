//! Sliced turn execution, round-robin queuing, and dispatching.

#![forbid(unsafe_code)]

mod prefill_exec;

use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use flm_engine::{SessionState, prefill::chunked::release_session_slot_pins};
pub(crate) use prefill_exec::prepare_turn_cancellable;
use prefill_exec::{PrefillEnv, prepare_turn_with_env};
use tokio::sync::mpsc;

use super::{
    decode::{DecodeSliceArgs, DecodeTelemetry, emit_cancelled_done, run_decode_slice},
    types::{GenerationTask, PreparedSlicedTurn, WorkerCommand, WorkerState},
};
use crate::{
    config::{DEFAULT_MAX_NEW_TOKENS, Scheduling},
    prefix_cache::ConfigFingerprint,
    recovery::perform_device_loss_recovery,
    scheduler::{QuantumPolicy, ResidencyGate},
    session::{AnchorSnapshot, SessionRegistry},
    stats::StatsCollector,
    types::{FinishReason, ResidencySignature, SessionId, TokenEvent},
};

pub(super) static PRUNED_PREFILL_QUEUE_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static ABORTED_CHUNKED_PREFILL_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static ABORTED_DECODE_COUNT: AtomicU64 = AtomicU64::new(0);
pub(crate) static PREFILL_TOKENS_EXECUTED_COUNT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static PENDING_WORKER_COMMANDS: RefCell<VecDeque<WorkerCommand>> = const { RefCell::new(VecDeque::new()) };
}

/// Return the number of queued prefill requests pruned before prefill execution (`L76.F.3`).
#[must_use]
pub fn pruned_prefill_queue_count() -> u64 {
    PRUNED_PREFILL_QUEUE_COUNT.load(Ordering::Acquire)
}

/// Record that a queued prefill request was pruned before prefill execution (`L76.F.3`).
pub(crate) fn record_pruned_prefill_task() {
    PRUNED_PREFILL_QUEUE_COUNT.fetch_add(1, Ordering::Release);
}

/// Return the number of in-flight chunked prefills aborted and rolled back at chunk boundaries (`L76.F.3`).
#[must_use]
pub fn aborted_chunked_prefill_count() -> u64 {
    ABORTED_CHUNKED_PREFILL_COUNT.load(Ordering::Acquire)
}

/// Return the number of active decode turns halted on cancellation (`L76.F.3`).
#[must_use]
pub fn aborted_decode_count() -> u64 {
    ABORTED_DECODE_COUNT.load(Ordering::Acquire)
}

/// Return the cumulative number of prompt tokens executed across prefill chunks (`L76.F.3`).
#[must_use]
pub fn prefill_tokens_executed_count() -> u64 {
    PREFILL_TOKENS_EXECUTED_COUNT.load(Ordering::Acquire)
}

/// Reset cancellation and prefill pruning counters for deterministic test verification (`L76.F.3`).
pub fn reset_cancellation_telemetry() {
    PRUNED_PREFILL_QUEUE_COUNT.store(0, Ordering::Release);
    ABORTED_CHUNKED_PREFILL_COUNT.store(0, Ordering::Release);
    ABORTED_DECODE_COUNT.store(0, Ordering::Release);
    PREFILL_TOKENS_EXECUTED_COUNT.store(0, Ordering::Release);
}

fn decrement_in_flight(in_flight: &Arc<AtomicUsize>, stats: &StatsCollector) {
    let prev = in_flight.try_update(Ordering::SeqCst, Ordering::SeqCst, |curr| {
        Some(curr.saturating_sub(1))
    });
    let remaining = match prev {
        Ok(val) | Err(val) => val.saturating_sub(1),
    };
    stats.set_queue_depth(remaining);
}

fn notify_queued_position_updates(queue: &VecDeque<WorkerCommand>, stats: &StatsCollector) {
    let snap = stats.snapshot();
    let per_req_ms = if snap.ttft_ms > 1.0 && snap.ttft_ms.is_finite() {
        let dur = std::time::Duration::from_secs_f32((snap.ttft_ms / 1000.0).clamp(0.0, 86_400.0));
        let ms = match u64::try_from(dur.as_millis()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 86_400_000,
        };
        ms.max(crate::types::DEFAULT_ESTIMATED_WAIT_PER_REQUEST_MS)
    } else {
        crate::types::DEFAULT_ESTIMATED_WAIT_PER_REQUEST_MS
    };
    for (idx, cmd) in queue.iter().enumerate() {
        if let WorkerCommand::Generate { ref event_tx, .. } = *cmd {
            let queue_pos = match u32::try_from(idx.saturating_add(1)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            };
            let estimated_wait_ms = u64::from(queue_pos).saturating_mul(per_req_ms);
            if let Err(send_err) = event_tx.try_send(TokenEvent::queue_position_update(
                queue_pos,
                estimated_wait_ms,
            )) {
                tracing::trace!(
                    error = %send_err,
                    queue_pos,
                    "Client channel full or dropped on QueuePositionUpdate"
                );
            }
        }
    }
}

/// Immediately drain `command_rx` into the worker's pending buffer and prune any queued
/// `WorkerCommand::Generate` whose cancellation flag has fired (`0` prefill tokens executed) (`L76.F.3`).
pub(crate) fn prune_cancelled_prefill_queue_raw(
    in_flight: &Arc<AtomicUsize>,
    stats: &StatsCollector,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> usize {
    PENDING_WORKER_COMMANDS.with(|cell| {
        let mut queue = cell.borrow_mut();
        while let Ok(cmd) = command_rx.try_recv() {
            queue.push_back(cmd);
        }
        let initial_len = queue.len();
        if initial_len == 0 {
            return 0;
        }
        let mut pruned = 0usize;
        for _ in 0..initial_len {
            let Some(cmd) = queue.pop_front() else {
                break;
            };
            match cmd {
                WorkerCommand::Generate {
                    ref cancel_token,
                    ref event_tx,
                    ..
                } if cancel_token.load(Ordering::Acquire) => {
                    PRUNED_PREFILL_QUEUE_COUNT.fetch_add(1, Ordering::Release);
                    decrement_in_flight(in_flight, stats);
                    emit_cancelled_done(event_tx);
                    pruned = pruned.saturating_add(1);
                }
                other => queue.push_back(other),
            }
        }
        if pruned > 0 {
            notify_queued_position_updates(&queue, stats);
        }
        pruned
    })
}

pub(crate) fn has_pending_worker_commands() -> bool {
    PENDING_WORKER_COMMANDS.with(|cell| !cell.borrow().is_empty())
}

pub(crate) fn drain_pending_thread_local_commands() -> VecDeque<WorkerCommand> {
    PENDING_WORKER_COMMANDS.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
}

pub(crate) fn requeue_shutdown_command() {
    PENDING_WORKER_COMMANDS.with(|cell| {
        cell.borrow_mut().push_front(WorkerCommand::Shutdown);
    });
}

pub(crate) fn pop_next_pending_command(
    in_flight: &Arc<AtomicUsize>,
    stats: &StatsCollector,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> Option<WorkerCommand> {
    let pruned = prune_cancelled_prefill_queue_raw(in_flight, stats, command_rx);
    if pruned > 0 {
        tracing::trace!(pruned, "Pruned cancelled prefill queue items before pop");
    }
    PENDING_WORKER_COMMANDS.with(|cell| {
        let mut queue = cell.borrow_mut();
        let next = queue.pop_front();
        if next.is_some() && !queue.is_empty() {
            notify_queued_position_updates(&queue, stats);
        }
        next
    })
}

pub(crate) fn update_registry_stats(registry: &SessionRegistry, stats: &StatsCollector) {
    stats.set_active_sessions(registry.active_count());
    stats.set_memory_bytes(registry.total_memory_bytes());
    stats.set_tier_counts(registry.tier_counts());
    stats.set_anchor_count(registry.total_anchor_count());
}

pub(crate) fn is_usable_host_anchor_entry(anchor: &AnchorSnapshot, reused_len: usize) -> bool {
    if anchor.token_history.len() != reused_len {
        return false;
    }
    match &anchor.tiered_state {
        crate::tiered_state::TieredSessionState::Hot { state, .. } => {
            state.step == reused_len && state.token_history == anchor.token_history
        }
        crate::tiered_state::TieredSessionState::Warm { payload } => {
            payload.step == reused_len && payload.token_history == anchor.token_history
        }
        crate::tiered_state::TieredSessionState::Cold { .. }
        | crate::tiered_state::TieredSessionState::Evicted { .. } => false,
    }
}

pub(crate) fn is_usable_device_anchor_slot(
    session: &SessionState,
    anchor: &AnchorSnapshot,
    reused_len: usize,
) -> bool {
    if anchor.token_history.len() != reused_len {
        return false;
    }
    let (Some(slot_idx), Some(gpu)) = (anchor.device_slot, session.gpu_state.as_ref()) else {
        return false;
    };
    match gpu.anchor_ring() {
        Ok(ring) => ring.slot(slot_idx).is_some_and(|s| {
            s.is_valid && s.step == reused_len && s.token_history == anchor.token_history
        }),
        Err(err) => {
            tracing::warn!(
                error = %err,
                reused_len,
                "Failed to lock anchor_ring while validating device anchor slot"
            );
            false
        }
    }
}

pub(crate) fn has_usable_host_anchor(reused_len: usize, anchors: &[AnchorSnapshot]) -> bool {
    anchors
        .iter()
        .rev()
        .any(|a| is_usable_host_anchor_entry(a, reused_len))
}

fn restore_host_anchor_state(
    anchor: &AnchorSnapshot,
    reused_len: usize,
    session: &mut SessionState,
    logits: &mut [f32],
) -> bool {
    if !is_usable_host_anchor_entry(anchor, reused_len) {
        return false;
    }
    let restored_logits: Option<Vec<f32>> = match &anchor.tiered_state {
        crate::tiered_state::TieredSessionState::Hot {
            state: hot_state,
            last_logits: hot_logits,
            ..
        } => match session.try_restore(hot_state) {
            Ok(()) => Some(hot_logits.clone()),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    reused_len,
                    "Failed to restore hot anchor on session rollback"
                );
                None
            }
        },
        crate::tiered_state::TieredSessionState::Warm { payload } => {
            let (warm_state, warm_logits) = (**payload).clone().into_session_state();
            match session.try_restore(&warm_state) {
                Ok(()) => Some(warm_logits),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        reused_len,
                        "Failed to restore warm anchor on session rollback"
                    );
                    None
                }
            }
        }
        crate::tiered_state::TieredSessionState::Cold { .. }
        | crate::tiered_state::TieredSessionState::Evicted { .. } => None,
    };
    let Some(src_logits) = restored_logits else {
        return false;
    };
    if session.step != reused_len {
        tracing::warn!(
            session_step = session.step,
            reused_len,
            "Restored host anchor step mismatched reused_len; rejecting rollback"
        );
        return false;
    }
    session.token_history.clone_from(&anchor.token_history);
    let copy_len = logits.len().min(src_logits.len());
    if let (Some(dst), Some(src)) = (logits.get_mut(..copy_len), src_logits.get(..copy_len)) {
        dst.copy_from_slice(src);
    }
    if session.gpu_state.is_some()
        && let Err(err) = session.model_state.sync_to_device()
    {
        tracing::warn!(
            error = %err,
            reused_len,
            "Failed to sync restored host anchor to device; detaching device state"
        );
        session.detach_device_state();
    }
    true
}

pub(crate) fn try_restore_gpu_rollback_anchor(
    session: &mut SessionState,
    reused_len: usize,
    logits: &mut [f32],
    anchors: &[AnchorSnapshot],
) -> bool {
    let mut restored = false;
    if let Some((device_anchor, slot_idx)) = anchors.iter().rev().find_map(|a| {
        is_usable_device_anchor_slot(session, a, reused_len)
            .then_some(a.device_slot.map(|slot| (a, slot)))
            .flatten()
    }) {
        match session.restore_device_anchor(slot_idx, logits) {
            Ok(()) => {
                session
                    .token_history
                    .clone_from(&device_anchor.token_history);
                restored = true;
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    reused_len,
                    "Failed to restore device anchor on GPU session rollback; trying host fallback"
                );
            }
        }
    }
    if !restored
        && let Some(host_anchor) = anchors
            .iter()
            .rev()
            .find(|a| is_usable_host_anchor_entry(a, reused_len))
    {
        restored = restore_host_anchor_state(host_anchor, reused_len, session, logits);
    }
    if !restored || session.step != reused_len || session.token_history.len() < reused_len {
        return false;
    }
    let lens = vec![Some(reused_len); session.model_state.layers.len()];
    session.model_state.truncate_attention_caches(&lens);
    session.token_history.truncate(reused_len);
    session.step == reused_len && session.token_history.len() == reused_len
}

pub(crate) fn truncate_gpu_session_to_reused_len(
    session: &mut SessionState,
    reused_len: usize,
    logits: &mut [f32],
    anchors: &[AnchorSnapshot],
) -> bool {
    let has_matching_anchor = anchors.iter().any(|a| a.token_history.len() == reused_len);
    if has_matching_anchor {
        return try_restore_gpu_rollback_anchor(session, reused_len, logits, anchors);
    }
    if session.step < reused_len || session.token_history.len() < reused_len {
        return false;
    }
    let has_recurrent_layer = session.model_state.layers.iter().any(|layer| match layer {
        flm_model::model::LayerState::Gqa(_) | flm_model::model::LayerState::Mla(_) => false,
        flm_model::model::LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        } => {
            session.gpu_state.is_some()
                || session.model_state.has_device_allocation()
                || conv_q.buffer.iter().any(|&v| v != 0.0)
                || conv_k.buffer.iter().any(|&v| v != 0.0)
                || conv_v.buffer.iter().any(|&v| v != 0.0)
                || ssm.state.iter().any(|&v| v != 0.0)
        }
        flm_model::model::LayerState::Mamba2(_) | flm_model::model::LayerState::Rwkv7(_) => true,
    });
    if has_recurrent_layer {
        return false;
    }
    let lens = vec![Some(reused_len); session.model_state.layers.len()];
    session.model_state.truncate_attention_caches(&lens);
    session.token_history.truncate(reused_len);
    session.step = reused_len;
    true
}

pub(crate) fn cleanup_cancelled_session(
    registry: &mut SessionRegistry,
    stats: &StatsCollector,
    session_id: &SessionId,
    scope: crate::types::PrincipalScope,
    fp: ConfigFingerprint,
    mut session: SessionState,
    prior_snapshot: Option<(SessionState, Vec<f32>, Vec<AnchorSnapshot>)>,
) {
    release_session_slot_pins(&mut session);
    if let Some((mut prior_session, prior_logits, prior_anchors)) = prior_snapshot {
        release_session_slot_pins(&mut prior_session);
        registry.insert_or_update_scoped(
            session_id,
            scope,
            fp,
            prior_session,
            prior_logits,
            prior_anchors,
        );
    } else {
        let reused_len = registry
            .get(session_id)
            .map_or(0, |e| e.tiered_state.history_len())
            .min(session.token_history.len());
        if !session.force_cpu && reused_len > 0 && session.token_history.len() >= reused_len {
            let mut prior_anchors = registry.take_anchors(session_id);
            let vocab_size = session
                .gpu_state
                .as_ref()
                .map_or(0, |g| g.out_logits_buf.len());
            let mut prior_logits = vec![0.0_f32; vocab_size];
            if truncate_gpu_session_to_reused_len(
                &mut session,
                reused_len,
                &mut prior_logits,
                &prior_anchors,
            ) {
                if session.gpu_state.is_none() {
                    prior_anchors.retain(|a| !a.is_device());
                }
                registry.insert_or_update_scoped(
                    session_id,
                    scope,
                    fp,
                    session,
                    prior_logits,
                    prior_anchors,
                );
                tracing::trace!(
                    session_id = %session_id,
                    reused_len,
                    "Truncated and preserved cancelled GPU session at reused_len"
                );
            } else {
                let evicted = registry.evict(session_id);
                tracing::trace!(
                    session_id = %session_id,
                    evicted,
                    "Evicted cancelled GPU session after anchor rollback failure"
                );
            }
        } else {
            let evicted = registry.evict(session_id);
            tracing::trace!(session_id = %session_id, evicted, "Evicted cancelled session without prior snapshot");
        }
    }
    update_registry_stats(registry, stats);
}

pub(crate) fn dispatch_generation_turn(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
    task: &GenerationTask<'_>,
) {
    let pruned =
        prune_cancelled_prefill_queue_raw(worker_state.in_flight, worker_state.stats, command_rx);
    if pruned > 0 {
        tracing::trace!(pruned, "Pruned cancelled prefill tasks before dispatch");
    }
    if task.cancel_token.load(Ordering::Acquire) {
        PRUNED_PREFILL_QUEUE_COUNT.fetch_add(1, Ordering::Release);
        worker_state.finish_task_in_flight();
        emit_cancelled_done(task.event_tx);
        return;
    }

    let quantum_policy = QuantumPolicy::from_scheduling(worker_state.options.scheduling);
    let can_interleave = ResidencyGate::can_interleave(
        worker_state.engine,
        worker_state.options,
        worker_state.thermal_state,
        worker_state.round_robin_queue.len(),
    );
    let allows_affinity = match worker_state.options.scheduling {
        Scheduling::ResidencyAffinity { .. } => {
            if worker_state.round_robin_queue.is_empty() {
                true
            } else {
                let candidate_sig = task
                    .req
                    .session_id
                    .as_ref()
                    .and_then(|sid| worker_state.session_registry.get(sid))
                    .map_or_else(ResidencySignature::empty, |e| e.residency_signature);
                let active_sigs = worker_state
                    .round_robin_queue
                    .iter()
                    .filter_map(|t| worker_state.session_registry.get(&t.session_id))
                    .map(|e| &e.residency_signature);
                ResidencyGate::allows_affinity_iter(
                    worker_state.options.scheduling,
                    &candidate_sig,
                    active_sigs,
                )
            }
        }
        _ => true,
    };

    if quantum_policy.is_time_sliced() && can_interleave && allows_affinity {
        dispatch_sliced_turn(
            worker_state,
            command_rx,
            task,
            quantum_policy.quantum_tokens(),
        );
    } else {
        dispatch_exclusive_turn(worker_state, command_rx, task);
    }
}

pub(crate) fn dispatch_exclusive_turn(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
    task: &GenerationTask<'_>,
) {
    let mut ctx = worker_state.as_context();
    execute_generation_with_queue(&mut ctx, Some(command_rx), task);
    if worker_state.engine.model.context.is_lost()
        && !perform_device_loss_recovery(worker_state, command_rx)
    {
        tracing::error!("Device loss recovery failed; continuing with lost context");
    }
}

struct SliceArgs<'a> {
    quantum_tokens: usize,
    max_gen: usize,
    stream_decoder: &'a mut crate::worker::reasoning_governor::DecodeStream,
    generated_count: &'a mut u32,
}

fn execute_and_record_slice(
    worker_state: &WorkerState<'_>,
    task: &GenerationTask<'_>,
    session: &mut SessionState,
    logits: &mut [f32],
    args: &mut SliceArgs<'_>,
) -> (FinishReason, bool) {
    run_decode_slice(
        &mut DecodeSliceArgs {
            engine: worker_state.engine,
            req: task.req,
            session,
            logits,
            event_tx: task.event_tx,
            cancel_token: task.cancel_token,
            slice_tokens: args.quantum_tokens,
            max_tokens: args.max_gen,
            stream_decoder: args.stream_decoder,
            lora_manager: Some(worker_state.lora_manager),
        },
        args.generated_count,
        DecodeTelemetry::enabled(worker_state.stats, worker_state.options.stats_hz),
    )
}

#[derive(Clone, Copy)]
struct InitialSliceCommit {
    finish_reason: FinishReason,
    is_quantum_yield: bool,
    generated_count: u32,
    max_gen: usize,
    persist_session: bool,
}

pub(crate) fn coerce_lost_context_slice_outcome(
    context_lost: bool,
    event_tx: &mpsc::Sender<TokenEvent>,
    finish_reason: FinishReason,
    is_quantum_yield: bool,
) -> (FinishReason, bool) {
    if !context_lost {
        return (finish_reason, is_quantum_yield);
    }
    if finish_reason != FinishReason::Error && finish_reason != FinishReason::Cancelled {
        crate::worker::decode::emit_failed_error(
            event_tx,
            crate::error::RuntimeError::DeviceLost(
                "Compute device lost during decode slice".to_owned(),
            ),
        );
    }
    let coerced_reason = if finish_reason == FinishReason::Cancelled {
        FinishReason::Cancelled
    } else {
        FinishReason::Error
    };
    (coerced_reason, false)
}

fn commit_or_rollback_initial_slice(
    worker_state: &mut WorkerState<'_>,
    task: &GenerationTask<'_>,
    mut prepared: PreparedSlicedTurn,
    commit: InitialSliceCommit,
    lease_acquired: &mut bool,
) -> (
    Option<crate::worker::types::PriorSessionSnapshot>,
    Option<crate::worker::types::PriorGpuRollbackMeta>,
) {
    let context_lost = worker_state.engine.model.context.is_lost();
    if !context_lost
        && (commit.finish_reason == FinishReason::Cancelled
            || commit.finish_reason == FinishReason::Error)
    {
        if commit.finish_reason == FinishReason::Cancelled {
            ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
        }
        restore_cancelled_gpu_or_cpu_session(
            worker_state.session_registry,
            worker_state.stats,
            CancelledSessionRollback {
                session_id: &prepared.session_id,
                scope: task.req.scope.clone(),
                fp: prepared.fp,
                session: prepared.session,
                prior_snapshot: prepared.prior_snapshot,
                prior_gpu_meta: prepared.prior_gpu_meta,
            },
        );
        (None, None)
    } else if commit.finish_reason != FinishReason::Error && !context_lost && commit.persist_session
    {
        release_session_slot_pins(&mut prepared.session);
        worker_state.engine.update_live_residency(&prepared.session);
        let prior_snapshot = prepared.prior_snapshot;
        let prior_gpu_meta = prepared.prior_gpu_meta;
        match worker_state.lora_manager.compute_adapter_identity(
            task.req.lora_adapters.as_deref(),
            Some(&prepared.session.token_history),
        ) {
            Ok(post_id) => {
                prepared.fp = prepared.fp.with_mixed_adapter(post_id);
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed computing post-slice LoRA identity");
            }
        }
        worker_state.session_registry.insert_or_update_scoped(
            &prepared.session_id,
            task.req.scope.clone(),
            prepared.fp,
            prepared.session,
            prepared.logits,
            prepared.anchors,
        );
        if commit.is_quantum_yield && (commit.generated_count as usize) < commit.max_gen {
            if !*lease_acquired {
                *lease_acquired = worker_state
                    .session_registry
                    .acquire_lease(&prepared.session_id);
            }
            update_registry_stats(worker_state.session_registry, worker_state.stats);
            return (prior_snapshot, prior_gpu_meta);
        }
        update_registry_stats(worker_state.session_registry, worker_state.stats);
        (None, None)
    } else {
        if commit.finish_reason == FinishReason::Cancelled {
            ABORTED_DECODE_COUNT.fetch_add(1, Ordering::Release);
        }
        release_session_slot_pins(&mut prepared.session);
        worker_state.engine.update_live_residency(&prepared.session);
        (None, None)
    }
}

pub(crate) fn dispatch_sliced_turn(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
    task: &GenerationTask<'_>,
    quantum_tokens: usize,
) {
    let prepared_opt = {
        let mut env = PrefillEnv::Worker(worker_state);
        prepare_turn_with_env(&mut env, Some(command_rx), task)
    };
    let Some(mut prepared) = prepared_opt else {
        if worker_state.engine.model.context.is_lost()
            && !perform_device_loss_recovery(worker_state, command_rx)
        {
            tracing::error!("Device loss recovery failed after turn prepare failure");
        }
        return;
    };
    let mut lease_acquired = worker_state
        .session_registry
        .acquire_lease(&prepared.session_id);
    let max_gen = task.req.max_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);
    let mut generated_count: u32 = 0;
    let mut stream_decoder = crate::worker::reasoning_governor::DecodeStream::new();
    let persist_session = crate::worker::prepare::EphemeralPrefixPolicy::for_request(
        task.req.session_id.as_ref(),
        task.req.mode,
    )
    .persist_session;
    let has_concurrent_demand = !worker_state.prefill_queue.is_empty()
        || !worker_state.round_robin_queue.is_empty()
        || worker_state.options.max_active_prefill_slots > 1;
    let weighted_quantum = (task.req.priority.weight().saturating_mul(quantum_tokens)).max(1);
    let initial_slice_tokens = if !persist_session {
        max_gen.max(1)
    } else if has_concurrent_demand {
        1
    } else {
        quantum_tokens.max(1)
    };
    let raw_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        execute_and_record_slice(
            worker_state,
            task,
            &mut prepared.session,
            &mut prepared.logits,
            &mut SliceArgs {
                quantum_tokens: initial_slice_tokens,
                max_gen,
                stream_decoder: &mut stream_decoder,
                generated_count: &mut generated_count,
            },
        )
    }));
    let (raw_finish_reason, raw_is_quantum_yield) = match raw_outcome {
        Ok(pair) => pair,
        Err(panic_payload) => {
            let message = crate::worker::extract_panic_message(panic_payload.as_ref());
            tracing::error!(
                turn_id = %task.turn_id,
                session_id = %prepared.session_id,
                panic = %message,
                "Runtime worker caught panic during initial sliced decode; evicting session"
            );
            release_session_slot_pins(&mut prepared.session);
            if lease_acquired {
                worker_state
                    .session_registry
                    .release_lease(&prepared.session_id);
            }
            crate::worker::evict_panicked_turn_sessions(
                worker_state,
                task.turn_id,
                Some(&prepared.session_id),
                &task.req.scope,
            );
            worker_state.finish_task_in_flight();
            crate::worker::decode::emit_worker_panic_error(task.event_tx, message);
            return;
        }
    };
    let (finish_reason, is_quantum_yield) = coerce_lost_context_slice_outcome(
        worker_state.engine.model.context.is_lost(),
        task.event_tx,
        raw_finish_reason,
        raw_is_quantum_yield,
    );
    let session_id = prepared.session_id.clone();
    let prompt_tokens_len = prepared.prompt_tokens.len();
    let reused_tokens = prepared.reused_len;
    let fp = prepared.fp;
    let credit_budget = if persist_session {
        weighted_quantum
    } else {
        initial_slice_tokens
    };
    let remaining_credits = (match isize::try_from(credit_budget).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    })
    .saturating_sub(match isize::try_from(generated_count).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });

    let (prior_snapshot, prior_gpu_meta) = commit_or_rollback_initial_slice(
        worker_state,
        task,
        prepared,
        InitialSliceCommit {
            finish_reason,
            is_quantum_yield,
            generated_count,
            max_gen,
            persist_session,
        },
        &mut lease_acquired,
    );
    handle_slice_completion(
        worker_state,
        task.event_tx.clone(),
        Arc::clone(task.cancel_token),
        Box::new(task.req.clone()),
        SliceOutcome {
            session_id,
            prompt_tokens_len,
            generated_count,
            reused_tokens,
            fp,
            max_gen,
            finish_reason,
            is_quantum_yield,
            stream_decoder,
            credits: remaining_credits,
            lease_acquired,
            prior_snapshot,
            prior_gpu_meta,
        },
    );
    if worker_state.engine.model.context.is_lost() {
        let recovered = perform_device_loss_recovery(worker_state, command_rx);
        if !recovered {
            tracing::error!("Device loss recovery failed; continuing with lost context");
        }
    }
}

pub use branch_group::*;
pub use coalesced_batch::{
    BatchCoalescingWindow, CoalescedWaveComparisonReport, CoalescedWaveExecutionReport,
    ContinuousBatchScheduler, DEFAULT_MOE_TOP_K, DecodeBatch, GATHER_QMM_SMALL_M_SHADER_NAME,
    InlineBatchArray, KERNEL_CPU_MOE_REFERENCE, KERNEL_UNBOUND_SYNTHETIC, KvSlotView, KvViewTable,
    MAX_COALESCED_BATCH_M, MAX_DECODE_BATCH, MIN_COALESCED_BATCH_M, MultiSessionDecodeBatchReport,
    MultiSessionDecodeInPlaceReport, MultiSessionDecodeSlot, SmallVec, coalesced_decode_rows_count,
    coalesced_decode_wave_count, execute_multi_session_decode_batch, step_coalesced_decode_batch,
};
pub use slice_queue::run_ensemble_group_in_worker_slice;
pub(crate) use slice_queue::{
    CancelledSessionRollback, SliceOutcome, acquire_hot_session, capture_prior_gpu_rollback_meta,
    execute_generation_with_queue, fail_popped_slice_task, handle_slice_completion,
    process_round_robin_queue, restore_cancelled_gpu_or_cpu_session,
    rollback_cancelled_round_robin_tasks, rollback_queued_slice_task,
};

pub(crate) use super::slice_queue;
pub use super::{branch_group, coalesced_batch};
