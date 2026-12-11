//! Dedicated synchronous OS worker thread executing inference without `.await`.

#![forbid(unsafe_code)]

pub mod branch_group;
pub mod breakdown;
pub mod chat_conv;
pub mod coalesced_batch;
pub mod decode;
pub mod decode_batch;
pub(crate) mod logits_guard;
pub mod overlap;
pub mod policy;
pub mod prepare;
pub mod reasoning_governor;
pub mod slice;
pub(crate) mod slice_queue;
pub mod staged_tools;
pub mod types;

use std::{
    collections::VecDeque,
    sync::{Arc, RwLock, atomic::AtomicUsize},
};

pub use decode::{
    DecodeTelemetry, EosSuppressionError, extract_panic_message, run_decode_loop,
    run_decode_loop_instrumented, set_decode_step_panic_fault_once, suppress_first_step_eos,
    take_decode_step_panic_fault,
};
pub use decode_batch::{
    DecodeBatchSizeSnapshot, decode_batch_size_snapshot, get_max_batch_size,
    record_decode_batch_size, reset_decode_batch_size_histogram, reset_max_batch_size,
    set_max_batch_size, step_multi_session_decode_batch, step_multi_session_decode_batch_in_place,
};
use flm_engine::Engine;
pub use policy::EphemeralPrefixPolicy;
pub use slice::{
    BatchCoalescingWindow, ContinuousBatchScheduler, DecodeBatch, InlineBatchArray, KvSlotView,
    KvViewTable, MAX_DECODE_BATCH, MultiSessionDecodeBatchReport, MultiSessionDecodeInPlaceReport,
    MultiSessionDecodeSlot, SmallVec, execute_multi_session_decode_batch,
    step_coalesced_decode_batch,
};

/// Build a [`BatchCoalescingWindow`] bound to the active worker `engine`'s loaded [`flm_model::Model`] (`L172.C.2`).
#[must_use]
pub fn coalescing_window_for_engine(engine: &Engine) -> BatchCoalescingWindow {
    BatchCoalescingWindow::for_engine(engine)
}
use slice::{dispatch_generation_turn, process_round_robin_queue};
use tokio::sync::mpsc;
use types::{GenerationTask, WorkerState};
pub use types::{
    PrefillAdmissionQueue, PrefillAdmissionStats, PrefillAdmissionTracker, QueuedPrefillTask,
    WorkerCommand,
};

use crate::{
    config::RuntimeOptions,
    memory_pressure::RuntimeMemoryController,
    scheduler::{QuantumPolicy, ResidencyGate},
    session::SessionRegistry,
    stats::StatsCollector,
    types::{MemoryPressure, ThermalState, TokenEvent, YieldRequest},
};

const MIN_QUANTUM_TOKENS: usize = 1;
const MAX_QUANTUM_TOKENS: usize = 64;

static WORKER_UNEXPECTED_EXIT_FAULT_ONCE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Arm or disarm a one-shot fault that causes the worker thread to exit unexpectedly on the next command (`L149.B.1`).
pub fn set_worker_unexpected_exit_fault_once(armed: bool) {
    WORKER_UNEXPECTED_EXIT_FAULT_ONCE.store(armed, std::sync::atomic::Ordering::SeqCst);
}

/// Take the armed one-shot unexpected worker exit fault (`L149.B.1`).
#[must_use]
pub fn take_worker_unexpected_exit_fault() -> bool {
    WORKER_UNEXPECTED_EXIT_FAULT_ONCE.swap(false, std::sync::atomic::Ordering::SeqCst)
}

/// Launch parameters passed when starting the dedicated worker thread.
#[derive(Debug)]
pub struct WorkerLaunchParams<'a> {
    /// Unique identifier for this runtime's [`SessionRegistry`].
    pub registry_id: u64,
    /// Shared active engine handle.
    pub shared_engine: &'a Arc<RwLock<Arc<Engine>>>,
    /// Incoming command channel receiver.
    pub command_rx: mpsc::Receiver<WorkerCommand>,
    /// Runtime options.
    pub options: &'a RuntimeOptions,
    /// Shared stats collector.
    pub stats: &'a StatsCollector,
    /// In-flight request counter.
    pub in_flight: &'a Arc<AtomicUsize>,
    /// Memory pressure controller.
    pub memory_controller: &'a Arc<RuntimeMemoryController>,
    /// High-frequency flight recorder.
    pub flight_recorder: &'a Arc<crate::telemetry::FlightRecorder>,
    /// Prefill admission tracker.
    pub prefill_tracker: &'a Arc<PrefillAdmissionTracker>,
    /// Live `LoRA` adapter hot-swap manager.
    pub lora_manager: &'a Arc<crate::lora::AdapterHotSwapManager>,
}

/// Run the dedicated worker execution loop.
///
/// This function runs synchronously on a dedicated OS thread and does NOT
/// use `.await` inside the inference or token decode loops.
pub fn run_worker(params: WorkerLaunchParams<'_>) {
    let WorkerLaunchParams {
        registry_id,
        shared_engine,
        mut command_rx,
        options,
        stats,
        in_flight,
        memory_controller,
        flight_recorder,
        prefill_tracker,
        lora_manager,
    } = params;
    tracing::debug!("Runtime worker thread started");
    let mut engine = match shared_engine.read() {
        Ok(guard) => Arc::clone(&guard),
        Err(poison) => {
            tracing::error!(error = %poison, "Worker initial engine lock poisoned");
            Arc::clone(&poison.into_inner())
        }
    };
    let mut session_registry =
        SessionRegistry::new(options.effective_max_sessions(), options.session_idle_ttl)
            .with_registry_id(registry_id)
            .with_tiering(options.state_tiering.clone())
            .with_memory_controller(Arc::clone(memory_controller));

    let prefill_queue = PrefillAdmissionQueue::new(
        options.effective_prefill_slots(),
        Arc::clone(prefill_tracker),
    );

    let cached_base_template = types::CachedBaseChatTemplate::for_engine(&engine);
    let mut worker_state = WorkerState {
        engine: &mut engine,
        shared_engine,
        cached_base_template,
        session_registry: &mut session_registry,
        options,
        stats,
        in_flight,
        memory_pressure: MemoryPressure::Normal,
        thermal_state: ThermalState::Nominal,
        prefill_queue,
        round_robin_queue: VecDeque::new(),
        flight_recorder,
        lora_manager,
    };

    while let Some(command) =
        slice::pop_next_pending_command(worker_state.in_flight, worker_state.stats, &mut command_rx)
            .or_else(|| command_rx.blocking_recv())
    {
        if take_worker_unexpected_exit_fault() {
            tracing::error!("Runtime worker exiting unexpectedly due to injected exit fault");
            if let WorkerCommand::Generate { event_tx, .. } = command {
                worker_state.finish_task_in_flight();
                decode::emit_worker_panic_error(
                    &event_tx,
                    "runtime worker exited unexpectedly".to_owned(),
                );
            }
            break;
        }
        if !enqueue_or_handle_command(command, &mut worker_state, &mut command_rx) {
            break;
        }
        if !drain_incoming_commands(&mut worker_state, &mut command_rx) {
            break;
        }
        if !process_prefill_and_decode_queues(&mut worker_state, &mut command_rx) {
            break;
        }
    }

    set_decode_step_panic_fault_once("");
    set_worker_unexpected_exit_fault_once(false);
    tracing::debug!("Runtime worker thread finished");
}

pub(crate) fn enqueue_or_handle_command(
    command: WorkerCommand,
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> bool {
    match command {
        WorkerCommand::Shutdown => {
            tracing::debug!("Runtime worker received shutdown command");
            false
        }
        WorkerCommand::Generate {
            turn_id,
            req,
            event_tx,
            cancel_token,
            emitted_accepted,
        } => {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                handle_accepted_notification(&event_tx, emitted_accepted);
                worker_state.prefill_queue.enqueue(
                    turn_id.clone(),
                    req.clone(),
                    event_tx.clone(),
                    Arc::clone(&cancel_token),
                );
            }));
            if let Err(panic_payload) = outcome {
                let message = extract_panic_message(panic_payload.as_ref());
                tracing::error!(
                    turn_id = %turn_id,
                    panic = %message,
                    "Runtime worker caught panic while enqueuing Generate command"
                );
                evict_panicked_turn_sessions(
                    worker_state,
                    &turn_id,
                    req.session_id.as_ref(),
                    &req.scope,
                );
                worker_state.finish_task_in_flight();
                decode::emit_worker_panic_error(&event_tx, message);
            }
            true
        }
        other_cmd => {
            let outcome =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match other_cmd {
                    WorkerCommand::SnapshotAnchor {
                        session_id,
                        reply_tx,
                    } => {
                        if let Err(e) = reply_tx
                            .send(worker_state.session_registry.snapshot_anchor(&session_id))
                        {
                            tracing::error!("Failed to send anchor: {}", e);
                        }
                    }
                    WorkerCommand::TrimMemory { level, reply_tx } => {
                        let demoted = worker_state
                            .session_registry
                            .demote_unleased_sessions_for_trim(level);
                        handle_memory_pressure_command(
                            worker_state,
                            level.to_runtime_memory_pressure(),
                        );
                        if let Some(tx) = reply_tx
                            && let Err(send_err) = tx.send(demoted)
                        {
                            tracing::debug!(
                                error = %send_err,
                                "Caller dropped trim memory reply channel"
                            );
                        }
                    }
                    WorkerCommand::YieldSlot { req } => {
                        handle_yield_command(worker_state, command_rx, &req);
                    }
                    WorkerCommand::SetMemoryPressure { level }
                    | WorkerCommand::MemoryPressure(level) => {
                        handle_memory_pressure_command(worker_state, level);
                    }
                    WorkerCommand::SetThermalState { state } => {
                        handle_thermal_state_command(worker_state, state);
                    }
                    WorkerCommand::Shutdown | WorkerCommand::Generate { .. } => {}
                }));
            if let Err(panic_payload) = outcome {
                let message = extract_panic_message(panic_payload.as_ref());
                tracing::error!(
                    panic = %message,
                    "Runtime worker caught panic while handling control command"
                );
            }
            true
        }
    }
}

pub(crate) fn drain_incoming_commands(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> bool {
    while let Some(cmd) =
        slice::pop_next_pending_command(worker_state.in_flight, worker_state.stats, command_rx)
    {
        if !enqueue_or_handle_command(cmd, worker_state, command_rx) {
            return false;
        }
    }
    true
}

pub(crate) fn prune_cancelled_prefill_tasks(worker_state: &mut WorkerState<'_>) {
    let cancelled = worker_state.prefill_queue.drain_cancelled();
    for task in cancelled {
        slice::record_pruned_prefill_task();
        worker_state.finish_task_in_flight();
        decode::emit_cancelled_done(&task.event_tx);
    }
}

/// Worker state consulted when deciding whether a queued request may start prefill now.
#[derive(Clone, Copy)]
struct PrefillEligibility<'a> {
    round_robin_queue: &'a VecDeque<types::ActiveSliceTask>,
    session_registry: &'a SessionRegistry,
    scheduling: crate::config::Scheduling,
    admission: crate::config::InterleaveAdmission,
    memory_pressure: MemoryPressure,
}

impl<'a> PrefillEligibility<'a> {
    const fn of(worker_state: &'a WorkerState<'_>) -> Self {
        Self {
            round_robin_queue: &worker_state.round_robin_queue,
            session_registry: worker_state.session_registry,
            scheduling: worker_state.options.scheduling,
            admission: worker_state.options.interleave_admission,
            memory_pressure: worker_state.memory_pressure,
        }
    }
}

/// Whether `candidate` passes [`crate::config::InterleaveAdmission`] while other generations run.
fn passes_interleave_admission(
    admission: crate::config::InterleaveAdmission,
    running_streams: usize,
    memory_pressure: MemoryPressure,
    candidate: &QueuedPrefillTask,
) -> bool {
    match admission {
        crate::config::InterleaveAdmission::Any => true,
        crate::config::InterleaveAdmission::ShortToolFree { max_prompt_bytes } => {
            running_streams == 0
                || (running_streams == 1
                    && matches!(memory_pressure, MemoryPressure::Normal)
                    && candidate.req.tools.is_empty()
                    && request_prompt_bytes(&candidate.req) <= max_prompt_bytes)
        }
    }
}

/// Text size of a request's prompt in bytes, saturating (cheap proxy for its prefill cost).
fn request_prompt_bytes(req: &crate::types::GenerateRequest) -> usize {
    let token_bytes = req
        .prompt_tokens
        .as_ref()
        .map_or(0, |tokens| tokens.len().saturating_mul(4));
    let prompt_bytes = req.prompt.as_ref().map_or(0, String::len);
    req.messages
        .iter()
        .flat_map(|message| &message.content)
        .map(|part| match part {
            flm_agent::ContentPart::Text(text) => text.len(),
            _ => 0,
        })
        .fold(
            token_bytes.saturating_add(prompt_bytes),
            usize::saturating_add,
        )
}

fn is_prefill_candidate_eligible(
    ctx: PrefillEligibility<'_>,
    candidate: &QueuedPrefillTask,
) -> bool {
    let PrefillEligibility {
        round_robin_queue,
        session_registry,
        scheduling,
        admission,
        memory_pressure,
    } = ctx;
    if !passes_interleave_admission(
        admission,
        round_robin_queue.len(),
        memory_pressure,
        candidate,
    ) {
        return false;
    }
    let target_session_key = candidate.req.session_id.as_ref().map_or_else(
        || candidate.turn_id.as_str(),
        crate::types::SessionId::as_str,
    );
    let has_active_same_session = round_robin_queue.iter().any(|active| {
        active.session_id.as_str() == target_session_key
            || active
                .req
                .session_id
                .as_ref()
                .map(crate::types::SessionId::as_str)
                == Some(target_session_key)
    });
    if has_active_same_session {
        return false;
    }
    if !round_robin_queue.is_empty()
        && matches!(
            scheduling,
            crate::config::Scheduling::ResidencyAffinity { .. }
        )
    {
        let affinity_signature = candidate
            .req
            .session_id
            .as_ref()
            .and_then(|sid| session_registry.get(sid))
            .map_or_else(crate::types::ResidencySignature::empty, |e| {
                e.residency_signature
            });
        let active_sigs = round_robin_queue
            .iter()
            .filter_map(|t| session_registry.get(&t.session_id))
            .map(|e| &e.residency_signature);
        if !ResidencyGate::allows_affinity_iter(scheduling, &affinity_signature, active_sigs) {
            return false;
        }
    }
    true
}

pub(crate) fn can_admit_prefill_to_execution(worker_state: &WorkerState<'_>) -> bool {
    if worker_state.round_robin_queue.is_empty() {
        return true;
    }
    let quantum_policy = QuantumPolicy::from_scheduling(worker_state.options.scheduling);
    if !quantum_policy.is_time_sliced() {
        return false;
    }
    if !ResidencyGate::can_interleave(
        worker_state.engine,
        worker_state.options,
        worker_state.thermal_state,
        worker_state.round_robin_queue.len(),
    ) {
        return false;
    }
    let eligibility = PrefillEligibility::of(worker_state);
    worker_state.prefill_queue.is_empty()
        || worker_state
            .prefill_queue
            .has_eligible(|cand| is_prefill_candidate_eligible(eligibility, cand))
}

/// Phase recorded on the worker execution timeline (`L83.D.6`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterleavedPhase {
    /// A session signaled `WorkerCommand::YieldSlot` and opened a tool gap.
    YieldSlotGapFill,
    /// A prefill chunk `(chunk_idx, tokens)` was evaluated on the worker engine.
    PrefillChunk {
        /// Zero-based chunk index within the prompt.
        chunk_idx: usize,
        /// Number of tokens evaluated in this chunk.
        tokens: usize,
    },
    /// A decode slice executed during a tool gap or between prefill chunks.
    DecodeSlice {
        /// Number of tokens generated in this slice.
        generated_tokens: usize,
    },
}

/// Maximum number of chronological `(SessionId, InterleavedPhase)` events retained in `INTERLEAVED_TIMELINE` (`L174.C.2`).
pub const MAX_INTERLEAVED_TIMELINE_EVENTS: usize = 1024;

static YIELD_SLOT_GAP_FILL_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static CHUNKED_PREFILL_INTERLEAVED_DECODE_STEPS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static INTERLEAVED_TIMELINE: std::sync::LazyLock<
    std::sync::Mutex<VecDeque<(crate::types::SessionId, InterleavedPhase)>>,
> = std::sync::LazyLock::new(|| {
    std::sync::Mutex::new(VecDeque::with_capacity(MAX_INTERLEAVED_TIMELINE_EVENTS))
});

/// Number of `WorkerCommand::YieldSlot` tool gaps actively filled by the worker (`L83.D.6`).
#[must_use]
pub fn yield_slot_gap_fills_count() -> u64 {
    YIELD_SLOT_GAP_FILL_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// Number of decode slices interleaved between prefill chunks (`L83.D.6`).
#[must_use]
pub fn chunked_prefill_interleaved_decode_steps_count() -> u64 {
    CHUNKED_PREFILL_INTERLEAVED_DECODE_STEPS.load(std::sync::atomic::Ordering::Acquire)
}

/// Drain and return the chronological `(SessionId, InterleavedPhase)` timeline recorded by the worker (`L83.D.6`, `L174.C.2`).
#[must_use]
pub fn take_interleaved_timeline() -> Vec<(crate::types::SessionId, InterleavedPhase)> {
    let mut guard = INTERLEAVED_TIMELINE.lock().unwrap_or_else(|poison| {
        tracing::warn!(error = %poison, "INTERLEAVED_TIMELINE mutex poisoned in take_interleaved_timeline; recovering inner timeline");
        poison.into_inner()
    });
    guard.drain(..).collect()
}

pub(crate) fn record_interleaved_event(
    session_id: crate::types::SessionId,
    phase: InterleavedPhase,
) {
    let mut guard = INTERLEAVED_TIMELINE.lock().unwrap_or_else(|poison| {
        tracing::warn!(error = %poison, "INTERLEAVED_TIMELINE mutex poisoned in record_interleaved_event; recovering inner timeline");
        poison.into_inner()
    });
    while guard.len() >= MAX_INTERLEAVED_TIMELINE_EVENTS {
        drop(guard.pop_front());
    }
    guard.push_back((session_id, phase));
}

pub(crate) fn evict_panicked_session(
    worker_state: &mut WorkerState<'_>,
    sid: &crate::types::SessionId,
    fallback_scope: Option<&crate::types::PrincipalScope>,
) {
    let reg_id = worker_state.session_registry.registry_id();
    let entry_scope = worker_state.session_registry.get_mut(sid).map(|entry| {
        let scope = entry.scope.clone();
        if let Some((st, _)) = entry.hot_state_mut() {
            flm_engine::prefill::chunked::release_session_slot_pins(st);
        }
        scope
    });
    if let Some(ref scope) = entry_scope {
        drop(crate::checkpoint::take_scoped_session_ctx_checkpoints(
            reg_id, scope, sid,
        ));
    }
    if let Some(scope) = fallback_scope
        && entry_scope.as_ref() != Some(scope)
    {
        drop(crate::checkpoint::take_scoped_session_ctx_checkpoints(
            reg_id, scope, sid,
        ));
    }
    let evicted = worker_state.session_registry.evict(sid);
    tracing::debug!(session_id = %sid, evicted, "Evicted panicked session from registry");
    worker_state
        .round_robin_queue
        .retain(|t| &t.session_id != sid);
}

pub(crate) fn cleanup_panicked_slice_task(
    worker_state: &mut WorkerState<'_>,
    mut session: flm_engine::SessionState,
    task: &types::ActiveSliceTask,
    message: String,
) {
    flm_engine::prefill::chunked::release_session_slot_pins(&mut session);
    if task.lease_acquired {
        worker_state
            .session_registry
            .release_lease(&task.session_id);
    }
    evict_panicked_session(worker_state, &task.session_id, Some(&task.req.scope));
    slice::update_registry_stats(worker_state.session_registry, worker_state.stats);
    worker_state.finish_task_in_flight();
    decode::emit_worker_panic_error(&task.event_tx, message);
}

pub(crate) fn evict_panicked_turn_sessions(
    worker_state: &mut WorkerState<'_>,
    turn_id: &flm_agent::TurnId,
    req_session_id: Option<&crate::types::SessionId>,
    req_scope: &crate::types::PrincipalScope,
) {
    if let Some(pinned_sid) = req_session_id {
        evict_panicked_session(worker_state, pinned_sid, Some(req_scope));
    }
    let session_for_turn = crate::types::SessionId::new(turn_id.as_str());
    evict_panicked_session(worker_state, &session_for_turn, Some(req_scope));
    let prefixed_turn_sid = crate::types::SessionId::new(format!("turn-{turn_id}"));
    evict_panicked_session(worker_state, &prefixed_turn_sid, Some(req_scope));
    slice::update_registry_stats(worker_state.session_registry, worker_state.stats);
}

fn commit_or_rollback_interleaved_slice(
    worker_state: &mut WorkerState<'_>,
    slice_task: &mut types::ActiveSliceTask,
    mut session: flm_engine::SessionState,
    logits: Vec<f32>,
    anchors: Vec<crate::session::AnchorSnapshot>,
    finish_reason: crate::types::FinishReason,
    is_quantum_yield: bool,
) {
    let context_lost = worker_state.engine.model.context.is_lost();
    let mut out_prior_snapshot = slice_task.prior_snapshot.take();
    let mut out_prior_gpu_meta = slice_task.prior_gpu_meta.take();
    if !context_lost
        && (finish_reason == crate::types::FinishReason::Cancelled
            || finish_reason == crate::types::FinishReason::Error)
    {
        if finish_reason == crate::types::FinishReason::Cancelled {
            slice::ABORTED_DECODE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        slice::restore_cancelled_gpu_or_cpu_session(
            worker_state.session_registry,
            worker_state.stats,
            slice::CancelledSessionRollback {
                session_id: &slice_task.session_id,
                scope: slice_task.req.scope.clone(),
                fp: slice_task.fp,
                session,
                prior_snapshot: out_prior_snapshot.take(),
                prior_gpu_meta: out_prior_gpu_meta.take(),
            },
        );
    } else if finish_reason != crate::types::FinishReason::Error
        && !context_lost
        && EphemeralPrefixPolicy::for_request(
            slice_task.req.session_id.as_ref(),
            slice_task.req.mode,
        )
        .persist_session
    {
        flm_engine::prefill::chunked::release_session_slot_pins(&mut session);
        worker_state.engine.update_live_residency(&session);
        let yields_more =
            is_quantum_yield && (slice_task.generated_count as usize) < slice_task.max_tokens;
        if !yields_more {
            out_prior_snapshot = None;
            out_prior_gpu_meta = None;
        }
        worker_state.session_registry.insert_or_update_scoped(
            &slice_task.session_id,
            slice_task.req.scope.clone(),
            slice_task.fp,
            session,
            logits,
            anchors,
        );
        if yields_more && !slice_task.lease_acquired {
            slice_task.lease_acquired = worker_state
                .session_registry
                .acquire_lease(&slice_task.session_id);
        }
        slice::update_registry_stats(worker_state.session_registry, worker_state.stats);
    } else {
        if finish_reason == crate::types::FinishReason::Cancelled {
            slice::ABORTED_DECODE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        out_prior_snapshot = None;
        out_prior_gpu_meta = None;
        flm_engine::prefill::chunked::release_session_slot_pins(&mut session);
        worker_state.engine.update_live_residency(&session);
    }
    slice_task.prior_snapshot = out_prior_snapshot;
    slice_task.prior_gpu_meta = out_prior_gpu_meta;
}

fn step_one_interleaved_decode_slice(worker_state: &mut WorkerState<'_>) -> bool {
    slice::rollback_cancelled_round_robin_tasks(worker_state);
    let quantum_policy = QuantumPolicy::from_scheduling(worker_state.options.scheduling);
    let quantum = quantum_policy
        .quantum_tokens()
        .clamp(MIN_QUANTUM_TOKENS, MAX_QUANTUM_TOKENS);
    let queue_len = worker_state.round_robin_queue.len();
    let mut selected_idx = None;
    for idx in 0..queue_len {
        if let Some(candidate) = worker_state.round_robin_queue.get(idx)
            && !worker_state
                .session_registry
                .is_yielding(&candidate.session_id)
        {
            selected_idx = Some(idx);
            break;
        }
    }
    let Some(idx) = selected_idx else {
        return false;
    };
    let Some(mut slice_task) = worker_state.round_robin_queue.remove(idx) else {
        return false;
    };
    if slice_task
        .cancel_token
        .load(std::sync::atomic::Ordering::Acquire)
    {
        slice::rollback_queued_slice_task(worker_state, slice_task);
        return false;
    }
    if slice_task.credits <= 0 {
        let add =
            isize::try_from(slice_task.req.priority.weight().saturating_mul(quantum)).unwrap_or(1);
        slice_task.credits = slice_task.credits.saturating_add(add.max(1));
    }
    let (mut session, mut logits, anchors, _sig) =
        match slice::acquire_hot_session(worker_state, &slice_task.session_id) {
            Ok(quad) => quad,
            Err(err) => {
                tracing::error!(
                    %err,
                    session_id = %slice_task.session_id,
                    "Failed to acquire hot state for interleaved decode slice"
                );
                slice::fail_popped_slice_task(worker_state, slice_task, None, Some(err));
                return false;
            }
        };
    let prev_gen = slice_task.generated_count;
    let slice_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decode::run_decode_slice(
            &mut decode::DecodeSliceArgs {
                engine: worker_state.engine,
                req: &slice_task.req,
                session: &mut session,
                logits: &mut logits,
                event_tx: &slice_task.event_tx,
                cancel_token: &slice_task.cancel_token,
                slice_tokens: quantum,
                max_tokens: slice_task.max_tokens,
                stream_decoder: &mut slice_task.stream_decoder,
                lora_manager: Some(worker_state.lora_manager),
            },
            &mut slice_task.generated_count,
            DecodeTelemetry::enabled(worker_state.stats, worker_state.options.stats_hz),
        )
    }));
    let (raw_finish_reason, raw_is_quantum_yield) = match slice_outcome {
        Ok(pair) => pair,
        Err(panic_payload) => {
            let message = extract_panic_message(panic_payload.as_ref());
            tracing::error!(
                session_id = %slice_task.session_id,
                panic = %message,
                "Runtime worker caught panic during interleaved decode slice; evicting session"
            );
            cleanup_panicked_slice_task(worker_state, session, &slice_task, message);
            return false;
        }
    };
    let (finish_reason, is_quantum_yield) = slice::coerce_lost_context_slice_outcome(
        worker_state.engine.model.context.is_lost(),
        &slice_task.event_tx,
        raw_finish_reason,
        raw_is_quantum_yield,
    );
    let generated_delta = slice_task.generated_count.saturating_sub(prev_gen);
    record_interleaved_event(
        slice_task.session_id.clone(),
        InterleavedPhase::DecodeSlice {
            generated_tokens: generated_delta as usize,
        },
    );
    let delta_credits = isize::try_from(generated_delta).unwrap_or(1);
    let remaining_credits = slice_task.credits.saturating_sub(delta_credits);
    commit_or_rollback_interleaved_slice(
        worker_state,
        &mut slice_task,
        session,
        logits,
        anchors,
        finish_reason,
        is_quantum_yield,
    );
    slice::handle_slice_completion(
        worker_state,
        slice_task.event_tx,
        slice_task.cancel_token,
        slice_task.req,
        slice::SliceOutcome {
            session_id: slice_task.session_id,
            prompt_tokens_len: slice_task.prompt_tokens_len,
            generated_count: slice_task.generated_count,
            reused_tokens: slice_task.reused_tokens,
            fp: slice_task.fp,
            max_gen: slice_task.max_tokens,
            finish_reason,
            is_quantum_yield,
            stream_decoder: slice_task.stream_decoder,
            credits: remaining_credits,
            lease_acquired: slice_task.lease_acquired,
            prior_snapshot: slice_task.prior_snapshot,
            prior_gpu_meta: slice_task.prior_gpu_meta,
        },
    );
    true
}

pub(crate) fn can_interleave_prefill_chunks(
    worker_state: &WorkerState<'_>,
    chunk_policy: &crate::scheduler::ChunkedPrefillPolicy,
    unprefilled_tokens: usize,
) -> bool {
    if !overlap::is_overlap_enabled() || worker_state.round_robin_queue.is_empty() {
        return false;
    }
    if unprefilled_tokens <= chunk_policy.prefill_chunk_tokens.max(1) {
        return false;
    }
    let tier = if worker_state.engine.is_fully_resident() {
        crate::scheduler::HardwareTier::Tier1Resident
    } else if worker_state.engine.model.expert_store.is_some() {
        crate::scheduler::HardwareTier::Tier3Streaming
    } else {
        crate::scheduler::HardwareTier::Tier2Staged
    };
    chunk_policy.allows_interleaving(tier)
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static IN_INTERLEAVED_PREFILL_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct InterleavedPrefillScope(usize);

impl InterleavedPrefillScope {
    fn enter() -> Self {
        let prev = IN_INTERLEAVED_PREFILL_DEPTH.with(|depth| {
            let current = depth.get();
            depth.set(current.saturating_add(1));
            current
        });
        Self(prev)
    }
}

impl Drop for InterleavedPrefillScope {
    fn drop(&mut self) {
        IN_INTERLEAVED_PREFILL_DEPTH.with(|depth| depth.set(self.0));
    }
}

fn in_interleaved_prefill() -> bool {
    IN_INTERLEAVED_PREFILL_DEPTH.with(|depth| depth.get() > 0)
}

pub(crate) fn after_interleaved_prefill_chunk(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
    session_id: &crate::types::SessionId,
    chunk_idx: usize,
    chunk_tokens: usize,
    has_more_turn_chunks: bool,
) -> bool {
    record_interleaved_event(
        session_id.clone(),
        InterleavedPhase::PrefillChunk {
            chunk_idx,
            tokens: chunk_tokens,
        },
    );
    let prefill_scope = InterleavedPrefillScope::enter();
    let drained_ok = drain_incoming_commands(worker_state, command_rx);
    drop(prefill_scope);
    if !drained_ok {
        slice::requeue_shutdown_command();
        return false;
    }
    if worker_state.engine.model.context.is_lost() {
        return false;
    }
    if has_more_turn_chunks {
        if step_one_interleaved_decode_slice(worker_state) {
            overlap::record_interleaved_decode_step();
            CHUNKED_PREFILL_INTERLEAVED_DECODE_STEPS
                .fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        if worker_state.engine.model.context.is_lost() {
            return false;
        }
    }
    true
}

pub(crate) fn admit_prefill_wave(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> Option<usize> {
    prune_cancelled_prefill_tasks(worker_state);
    slice::rollback_cancelled_round_robin_tasks(worker_state);
    let mut slots_held_in_wave = 0usize;
    let mut wave_event_senders = Vec::new();
    while worker_state.prefill_queue.has_available_slot()
        && can_admit_prefill_to_execution(worker_state)
    {
        let eligibility = PrefillEligibility {
            round_robin_queue: &worker_state.round_robin_queue,
            session_registry: worker_state.session_registry,
            scheduling: worker_state.options.scheduling,
            admission: worker_state.options.interleave_admission,
            memory_pressure: worker_state.memory_pressure,
        };
        let Some(queued_task) = worker_state
            .prefill_queue
            .try_acquire_next_eligible(|cand| is_prefill_candidate_eligible(eligibility, cand))
        else {
            break;
        };
        slots_held_in_wave = slots_held_in_wave.saturating_add(1);
        let QueuedPrefillTask {
            turn_id,
            req,
            event_tx,
            cancel_token,
            ..
        } = queued_task;
        let turn_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let gen_task = GenerationTask {
                turn_id: &turn_id,
                req: &req,
                event_tx: &event_tx,
                cancel_token: &cancel_token,
            };
            dispatch_generation_turn(worker_state, command_rx, &gen_task);
        }));
        if let Err(panic_payload) = turn_outcome {
            let message = extract_panic_message(panic_payload.as_ref());
            tracing::error!(
                turn_id = %turn_id,
                session_id = ?req.session_id,
                panic = %message,
                "Runtime worker caught panic during admitted turn execution; evicting session and continuing worker loop"
            );
            evict_panicked_turn_sessions(
                worker_state,
                &turn_id,
                req.session_id.as_ref(),
                &req.scope,
            );
            worker_state.finish_task_in_flight();
            decode::emit_worker_panic_error(&event_tx, message);
        }
        wave_event_senders.push(event_tx);
        if !drain_incoming_commands(worker_state, command_rx) {
            for _ in 0..slots_held_in_wave {
                worker_state.prefill_queue.release_slot();
            }
            drop(wave_event_senders);
            return None;
        }
        prune_cancelled_prefill_tasks(worker_state);
        slice::rollback_cancelled_round_robin_tasks(worker_state);
    }
    for _ in 0..slots_held_in_wave {
        worker_state.prefill_queue.release_slot();
    }
    drop(wave_event_senders);
    Some(slots_held_in_wave)
}

fn process_prefill_and_decode_queues(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
) -> bool {
    while !worker_state.prefill_queue.is_empty()
        || !worker_state.round_robin_queue.is_empty()
        || slice::has_pending_worker_commands()
    {
        if !drain_incoming_commands(worker_state, command_rx) {
            return false;
        }
        let Some(admitted_count) = admit_prefill_wave(worker_state, command_rx) else {
            return false;
        };
        tracing::trace!(admitted_count, "Processed prefill admission wave");
        if !process_round_robin_queue(worker_state, command_rx) {
            return false;
        }
    }
    true
}

fn handle_yield_command(
    worker_state: &mut WorkerState<'_>,
    command_rx: &mut mpsc::Receiver<WorkerCommand>,
    req: &YieldRequest,
) {
    worker_state
        .session_registry
        .register_yield(&req.session_id, req.expected_idle);
    if let Some(yielding_task) = worker_state
        .round_robin_queue
        .iter_mut()
        .find(|t| t.session_id == req.session_id && t.lease_acquired)
    {
        yielding_task.lease_acquired = false;
        worker_state.session_registry.release_lease(&req.session_id);
    }
    // `RuntimeOptions::schedule_in_tool_gap` turns the gap fill off; the yield itself still frees
    // the session's lease for the tool's duration.
    let stepped_interleaved = worker_state.options.schedule_in_tool_gap
        && !worker_state.engine.model.context.is_lost()
        && {
            record_interleaved_event(req.session_id.clone(), InterleavedPhase::YieldSlotGapFill);
            YIELD_SLOT_GAP_FILL_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
            step_one_interleaved_decode_slice(worker_state)
        };
    if !in_interleaved_prefill()
        && worker_state.engine.model.context.is_lost()
        && !crate::recovery::perform_device_loss_recovery(worker_state, command_rx)
    {
        tracing::error!(
            "Device loss recovery failed during tool-gap yield decode slice; continuing with lost context"
        );
    }
    tracing::debug!(
        session_id = %req.session_id,
        ?req.expected_idle,
        stepped_interleaved,
        "Worker handled YieldSlot command with active tool-gap scheduling"
    );
}

fn handle_memory_pressure_command(worker_state: &mut WorkerState<'_>, level: MemoryPressure) {
    worker_state.memory_pressure = level;
    let now_ms = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(dur) => match u64::try_from(dur.as_millis()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u64::MAX,
        },
        Err(err) => {
            tracing::debug!(error = %err, "system clock before UNIX_EPOCH in worker memory pressure update; defaulting to 0");
            0
        }
    };

    let admitted = worker_state
        .engine
        .apply_memory_pressure_at(level.to_core_pressure(), now_ms);
    tracing::debug!(
        ?level,
        admitted,
        "Applied memory pressure to engine slot pool"
    );

    for entry in worker_state.session_registry.values_mut() {
        if let Some((session, _)) = entry.hot_state_mut() {
            session.set_memory_pressure(level.to_core_pressure(), now_ms);
        }
    }

    worker_state.session_registry.apply_memory_pressure(level);
    worker_state.stats.set_memory_pressure(level);
    worker_state
        .stats
        .set_tier_counts(worker_state.session_registry.tier_counts());
    worker_state
        .stats
        .set_memory_bytes(worker_state.session_registry.total_memory_bytes());
}

fn handle_thermal_state_command(worker_state: &mut WorkerState<'_>, state: ThermalState) {
    worker_state.thermal_state = state;
    worker_state.stats.set_thermal_state(state);
}

fn handle_accepted_notification(event_tx: &mpsc::Sender<TokenEvent>, emitted_accepted: bool) {
    let ev = if emitted_accepted {
        TokenEvent::queue_position_update(0, 0)
    } else {
        TokenEvent::accepted(0, 0)
    };
    if let Err(send_err) = event_tx.try_send(ev) {
        tracing::trace!(
            error = %send_err,
            "Client channel full or closed on accepted/queue notification"
        );
    }
}

#[cfg(test)]
mod wave3c_tests;
