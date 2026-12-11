//! Worker data structures, task definitions, and context handles.

#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{TokenCount, TurnId};
use flm_engine::Engine;
use tokio::sync::mpsc;

use crate::{
    config::RuntimeOptions,
    prefix_cache::ConfigFingerprint,
    session::SessionRegistry,
    stats::StatsCollector,
    types::{GenerateRequest, MemoryPressure, SessionId, ThermalState, TokenEvent, YieldRequest},
};

/// Snapshot of prefill slot admission and queueing metrics (`docs/design/serve.md` §16.4, `L76.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct PrefillAdmissionStats {
    /// Maximum concurrent active prefill execution slots configured (`max_active_prefill_slots`).
    pub max_active_slots: usize,
    /// Number of currently occupied prefill slots.
    pub active_slots: usize,
    /// Peak simultaneously occupied prefill slots observed (`<= max_active_slots`).
    pub peak_active_slots: usize,
    /// Number of requests currently waiting in the prefill admission queue.
    pub queued_requests: usize,
    /// Peak depth of the prefill admission queue observed.
    pub peak_queued_requests: usize,
    /// Total requests that entered the prefill admission queue.
    pub total_enqueued: u64,
    /// Total requests admitted into a prefill execution slot.
    pub total_admitted: u64,
}

/// Shared atomic telemetry tracker for prefill slot gating and admission queueing (`L76.F.1`).
#[derive(Debug)]
pub struct PrefillAdmissionTracker {
    max_active_slots: AtomicUsize,
    active_slots: AtomicUsize,
    peak_active_slots: AtomicUsize,
    queued_requests: AtomicUsize,
    peak_queued_requests: AtomicUsize,
    total_enqueued: AtomicU64,
    total_admitted: AtomicU64,
    admitted_sessions: Mutex<Vec<SessionId>>,
}

impl PrefillAdmissionTracker {
    /// Create a new tracker for the given `max_active_slots`.
    #[must_use]
    pub fn new(max_active_slots: usize) -> Self {
        let effective = max_active_slots.max(1);
        Self {
            max_active_slots: AtomicUsize::new(effective),
            active_slots: AtomicUsize::new(0),
            peak_active_slots: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            peak_queued_requests: AtomicUsize::new(0),
            total_enqueued: AtomicU64::new(0),
            total_admitted: AtomicU64::new(0),
            admitted_sessions: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn record_enqueued(&self, queue_len: usize) {
        self.queued_requests.store(queue_len, Ordering::SeqCst);
        self.peak_queued_requests
            .fetch_max(queue_len, Ordering::SeqCst);
        self.total_enqueued.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn record_admitted(
        &self,
        active_slots: usize,
        queue_len: usize,
        session_id: SessionId,
    ) {
        self.active_slots.store(active_slots, Ordering::SeqCst);
        self.peak_active_slots
            .fetch_max(active_slots, Ordering::SeqCst);
        self.queued_requests.store(queue_len, Ordering::SeqCst);
        self.total_admitted.fetch_add(1, Ordering::SeqCst);
        let mut guard = self
            .admitted_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(session_id);
    }

    pub(crate) fn record_pruned(&self, queue_len: usize) {
        self.queued_requests.store(queue_len, Ordering::SeqCst);
    }

    pub(crate) fn record_released(&self, active_slots: usize) {
        self.active_slots.store(active_slots, Ordering::SeqCst);
    }

    /// Snapshot current prefill admission statistics.
    #[must_use]
    pub fn snapshot(&self) -> PrefillAdmissionStats {
        PrefillAdmissionStats {
            max_active_slots: self.max_active_slots.load(Ordering::SeqCst),
            active_slots: self.active_slots.load(Ordering::SeqCst),
            peak_active_slots: self.peak_active_slots.load(Ordering::SeqCst),
            queued_requests: self.queued_requests.load(Ordering::SeqCst),
            peak_queued_requests: self.peak_queued_requests.load(Ordering::SeqCst),
            total_enqueued: self.total_enqueued.load(Ordering::SeqCst),
            total_admitted: self.total_admitted.load(Ordering::SeqCst),
        }
    }

    /// Return the ordered sequence of [`SessionId`]s admitted to prefill slots.
    #[must_use]
    pub fn admitted_sessions(&self) -> Vec<SessionId> {
        match self.admitted_sessions.lock() {
            Ok(guard) => guard.clone(),
            Err(poison) => poison.into_inner().clone(),
        }
    }
}

/// A generation request queued waiting for an available prefill execution slot (`L76.F.1`).
#[derive(Debug)]
pub struct QueuedPrefillTask {
    /// Turn identifier.
    pub turn_id: TurnId,
    /// Generation parameters and prompt data.
    pub req: Box<GenerateRequest>,
    /// Channel to stream token events back to async caller.
    pub event_tx: mpsc::Sender<TokenEvent>,
    /// Atomic cancellation token.
    pub cancel_token: Arc<AtomicBool>,
    /// Monotonic arrival sequence number for FIFO ordering within the same priority class.
    pub enqueue_seq: u64,
}

/// FIFO/priority admission queue gating active prefill execution slots (`docs/design/serve.md` §16.4, `L76.F.1`).
#[derive(Debug)]
pub struct PrefillAdmissionQueue {
    max_active_slots: usize,
    active_slots: usize,
    next_seq: u64,
    queue: VecDeque<QueuedPrefillTask>,
    tracker: Arc<PrefillAdmissionTracker>,
}

impl PrefillAdmissionQueue {
    /// Create a new `PrefillAdmissionQueue` enforcing `max_active_slots`.
    #[must_use]
    pub fn new(max_active_slots: usize, tracker: Arc<PrefillAdmissionTracker>) -> Self {
        let effective = max_active_slots.max(1);
        Self {
            max_active_slots: effective,
            active_slots: 0,
            next_seq: 0,
            queue: VecDeque::new(),
            tracker,
        }
    }

    /// Maximum concurrent active prefill slots.
    #[must_use]
    pub const fn max_active_slots(&self) -> usize {
        self.max_active_slots
    }

    /// Currently occupied prefill slots.
    #[must_use]
    pub const fn active_slots(&self) -> usize {
        self.active_slots
    }

    /// Number of waiting tasks in the admission queue.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Whether the admission queue is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Whether at least one prefill execution slot is currently free.
    #[must_use]
    pub const fn has_available_slot(&self) -> bool {
        self.active_slots < self.max_active_slots
    }

    /// Enqueue a request ordered by descending priority weight and FIFO sequence within equal priority (`L76.F.1`).
    pub fn enqueue(
        &mut self,
        turn_id: TurnId,
        req: Box<GenerateRequest>,
        event_tx: mpsc::Sender<TokenEvent>,
        cancel_token: Arc<AtomicBool>,
    ) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let target_weight = req.priority.weight();
        let insert_idx = self
            .queue
            .iter()
            .position(|item| item.req.priority.weight() < target_weight)
            .unwrap_or(self.queue.len());
        self.queue.insert(
            insert_idx,
            QueuedPrefillTask {
                turn_id,
                req,
                event_tx,
                cancel_token,
                enqueue_seq: seq,
            },
        );
        self.tracker.record_enqueued(self.queue.len());
    }

    /// Prune and return any cancelled requests currently waiting in the queue without occupying a prefill slot.
    pub fn drain_cancelled(&mut self) -> Vec<QueuedPrefillTask> {
        let mut cancelled = Vec::new();
        let mut idx = 0;
        while idx < self.queue.len() {
            if self
                .queue
                .get(idx)
                .is_some_and(|t| t.cancel_token.load(Ordering::Relaxed))
            {
                if let Some(removed) = self.queue.remove(idx) {
                    cancelled.push(removed);
                }
            } else {
                idx += 1;
            }
        }
        if !cancelled.is_empty() {
            self.tracker.record_pruned(self.queue.len());
        }
        cancelled
    }

    fn acquire_at_index(&mut self, idx: usize) -> Option<QueuedPrefillTask> {
        if !self.has_available_slot() {
            return None;
        }
        let task = self.queue.remove(idx)?;
        self.active_slots = self.active_slots.saturating_add(1);
        let admitted_sid = task
            .req
            .session_id
            .clone()
            .unwrap_or_else(|| SessionId::new(task.turn_id.as_str()));
        self.tracker
            .record_admitted(self.active_slots, self.queue.len(), admitted_sid);
        Some(task)
    }

    /// Whether at least one waiting task in the queue satisfies `is_eligible`.
    pub fn has_eligible<F>(&self, is_eligible: F) -> bool
    where
        F: FnMut(&QueuedPrefillTask) -> bool,
    {
        self.queue.iter().any(is_eligible)
    }

    /// Attempt to acquire an execution slot for the highest-priority FIFO waiting request
    /// satisfying `is_eligible` (`L76.F.1`).
    pub fn try_acquire_next_eligible<F>(&mut self, mut is_eligible: F) -> Option<QueuedPrefillTask>
    where
        F: FnMut(&QueuedPrefillTask) -> bool,
    {
        if !self.has_available_slot() {
            return None;
        }
        let idx = self.queue.iter().position(&mut is_eligible)?;
        self.acquire_at_index(idx)
    }

    /// Attempt to acquire an execution slot for the highest-priority FIFO waiting request (`L76.F.1`).
    pub fn try_acquire_next(&mut self) -> Option<QueuedPrefillTask> {
        self.acquire_at_index(0)
    }

    /// Release an occupied prefill execution slot.
    pub fn release_slot(&mut self) {
        self.active_slots = self.active_slots.saturating_sub(1);
        self.tracker.record_released(self.active_slots);
    }
}

/// Worker-owned cache for the active [`Engine`]'s resolved base [`flm_tokenizer::ChatTemplate`].
///
/// Resolved once at worker init and refreshed only when the active engine instance is swapped
/// (such as during device-loss recovery), avoiding repeated template resolution on every turn.
#[derive(Debug, Clone)]
pub(crate) struct CachedBaseChatTemplate {
    engine_ptr: usize,
    resolved: Result<flm_tokenizer::ChatTemplate, String>,
}

impl CachedBaseChatTemplate {
    pub(crate) fn for_engine(engine: &Engine) -> Self {
        let resolved = crate::worker::prepare::resolve_base_chat_template(engine);
        if let Err(ref err) = resolved {
            tracing::debug!(
                error = %err,
                "Base chat template unresolved at worker init; will surface if chat messages are rendered"
            );
        }
        Self {
            engine_ptr: std::ptr::from_ref(engine) as usize,
            resolved,
        }
    }

    pub(crate) fn refresh_for_engine(&mut self, engine: &Engine) {
        *self = Self::for_engine(engine);
    }

    pub(crate) fn get_for_engine(
        &self,
        engine: &Engine,
    ) -> Option<Result<flm_tokenizer::ChatTemplate, String>> {
        (self.engine_ptr == std::ptr::from_ref(engine) as usize).then(|| self.resolved.clone())
    }
}

/// Context parameters passed during generation execution.
pub(crate) struct WorkerContext<'a> {
    pub(crate) engine: &'a Engine,
    pub(crate) cached_base_template: Option<&'a CachedBaseChatTemplate>,
    pub(crate) session_registry: &'a mut SessionRegistry,
    pub(crate) options: &'a RuntimeOptions,
    pub(crate) stats: &'a StatsCollector,
    pub(crate) stats_hz: u32,
    pub(crate) in_flight: &'a Arc<AtomicUsize>,
    pub(crate) flight_recorder: &'a Arc<crate::telemetry::FlightRecorder>,
    pub(crate) lora_manager: &'a Arc<crate::lora::AdapterHotSwapManager>,
}

impl WorkerContext<'_> {
    pub(crate) fn finish_in_flight(&self) {
        let prev = self
            .in_flight
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |curr| {
                Some(curr.saturating_sub(1))
            });
        let remaining = match prev {
            Ok(val) | Err(val) => val.saturating_sub(1),
        };
        self.stats.set_queue_depth(remaining);
    }
}

/// Generation task parameters for a single turn.
pub(crate) struct GenerationTask<'a> {
    pub(crate) turn_id: &'a TurnId,
    pub(crate) req: &'a GenerateRequest,
    pub(crate) event_tx: &'a mpsc::Sender<TokenEvent>,
    pub(crate) cancel_token: &'a Arc<AtomicBool>,
}

/// Active in-flight task slice for round-robin scheduling.
pub(crate) struct ActiveSliceTask {
    pub(crate) req: Box<GenerateRequest>,
    pub(crate) event_tx: mpsc::Sender<TokenEvent>,
    pub(crate) cancel_token: Arc<AtomicBool>,
    pub(crate) session_id: SessionId,
    pub(crate) prompt_tokens_len: usize,
    pub(crate) generated_count: u32,
    pub(crate) reused_tokens: usize,
    pub(crate) fp: ConfigFingerprint,
    pub(crate) max_tokens: usize,
    pub(crate) stream_decoder: crate::worker::reasoning_governor::DecodeStream,
    pub(crate) credits: isize,
    pub(crate) lease_acquired: bool,
    pub(crate) prior_snapshot: Option<PriorSessionSnapshot>,
    pub(crate) prior_gpu_meta: Option<PriorGpuRollbackMeta>,
}

/// Commands sent to the runtime worker thread across the async boundary.
#[derive(Debug)]
pub enum WorkerCommand {
    /// Execute a generation request.
    Generate {
        /// Turn identifier.
        turn_id: TurnId,
        /// Generation parameters and prompt data.
        req: Box<GenerateRequest>,
        /// Channel to stream token events back to async caller.
        event_tx: mpsc::Sender<TokenEvent>,
        /// Atomic cancellation token checked at every token boundary.
        cancel_token: Arc<AtomicBool>,
        /// Whether `Accepted { queue_pos }` was already emitted at submission.
        emitted_accepted: bool,
    },
    /// Explicit tool-gap yield request.
    YieldSlot {
        /// Yield request parameters.
        req: YieldRequest,
    },
    /// Set the current memory pressure level.
    SetMemoryPressure {
        /// Memory pressure status level.
        level: MemoryPressure,
    },
    /// Immediate memory pressure update (`L80.C.2`).
    MemoryPressure(MemoryPressure),
    /// Set the current thermal throttling state.
    SetThermalState {
        /// Thermal throttling state.
        state: ThermalState,
    },
    /// Gracefully shutdown the worker loop and terminate the thread.
    Shutdown,
    /// Snapshot anchor.
    SnapshotAnchor {
        /// session id
        session_id: SessionId,
        /// reply channel
        reply_tx: std::sync::mpsc::SyncSender<Option<crate::session::AnchorSnapshot>>,
    },
    /// Android `onTrimMemory` lifecycle notification (`L43.3`).
    TrimMemory {
        /// Android trim level.
        level: crate::memory_pressure::MemoryTrimLevel,
        /// Optional synchronous reply channel receiving the number of unleased sessions demoted.
        reply_tx: Option<std::sync::mpsc::SyncSender<usize>>,
    },
}

pub(crate) struct WorkerState<'a> {
    pub(crate) engine: &'a mut Arc<Engine>,
    pub(crate) shared_engine: &'a Arc<RwLock<Arc<Engine>>>,
    pub(crate) cached_base_template: CachedBaseChatTemplate,
    pub(crate) session_registry: &'a mut SessionRegistry,
    pub(crate) options: &'a RuntimeOptions,
    pub(crate) stats: &'a StatsCollector,
    pub(crate) in_flight: &'a Arc<AtomicUsize>,
    pub(crate) memory_pressure: MemoryPressure,
    pub(crate) thermal_state: ThermalState,
    pub(crate) prefill_queue: PrefillAdmissionQueue,
    pub(crate) round_robin_queue: VecDeque<ActiveSliceTask>,
    pub(crate) flight_recorder: &'a Arc<crate::telemetry::FlightRecorder>,
    pub(crate) lora_manager: &'a Arc<crate::lora::AdapterHotSwapManager>,
}

impl WorkerState<'_> {
    pub(crate) fn as_context(&mut self) -> WorkerContext<'_> {
        WorkerContext {
            engine: self.engine,
            cached_base_template: Some(&self.cached_base_template),
            session_registry: self.session_registry,
            options: self.options,
            stats: self.stats,
            stats_hz: self.options.stats_hz,
            in_flight: self.in_flight,
            flight_recorder: self.flight_recorder,
            lora_manager: self.lora_manager,
        }
    }

    pub(crate) fn finish_task_in_flight(&self) {
        let prev = self
            .in_flight
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |curr| {
                Some(curr.saturating_sub(1))
            });
        let remaining = match prev {
            Ok(val) | Err(val) => val.saturating_sub(1),
        };
        self.stats.set_queue_depth(remaining);
    }
}

pub(crate) type PriorSessionSnapshot = (
    flm_engine::state::SessionState,
    Vec<f32>,
    Vec<crate::session::AnchorSnapshot>,
);
pub(crate) type PriorGpuRollbackMeta = (usize, Vec<f32>, Vec<crate::session::AnchorSnapshot>);

/// Outcome of preparing session state and prefix reuse.
pub(crate) struct PreparedSessionOutcome {
    pub(crate) session: flm_engine::state::SessionState,
    pub(crate) logits: Vec<f32>,
    pub(crate) session_id: SessionId,
    pub(crate) anchors: Vec<crate::session::AnchorSnapshot>,
    pub(crate) reused_len: usize,
    pub(crate) fp: ConfigFingerprint,
    pub(crate) prior_snapshot: Option<PriorSessionSnapshot>,
    pub(crate) prior_gpu_meta: Option<PriorGpuRollbackMeta>,
}

/// Parameters for anchor prefilling across message boundaries.
pub(crate) struct AnchorPrefillParams<'a> {
    pub(crate) prompt_tokens: &'a [u32],
    pub(crate) boundary_indices: &'a [usize],
    pub(crate) max_anchors: usize,
    pub(crate) reused_len: usize,
    pub(crate) lora_binding: &'a crate::lora::LoraTurnBinding,
    pub(crate) event_tx: &'a mpsc::Sender<TokenEvent>,
    pub(crate) cancel_token: &'a Arc<AtomicBool>,
}

/// State prepared for a sliced turn.
pub(crate) struct PreparedSlicedTurn {
    pub(crate) prompt_tokens: Vec<u32>,
    pub(crate) session: flm_engine::state::SessionState,
    pub(crate) logits: Vec<f32>,
    pub(crate) session_id: SessionId,
    pub(crate) anchors: Vec<crate::session::AnchorSnapshot>,
    pub(crate) reused_len: usize,
    pub(crate) fp: ConfigFingerprint,
    pub(crate) prior_snapshot: Option<PriorSessionSnapshot>,
    pub(crate) prior_gpu_meta: Option<PriorGpuRollbackMeta>,
}

pub(crate) struct ResolvedInitialState {
    pub(crate) session: flm_engine::state::SessionState,
    pub(crate) logits: Vec<f32>,
    pub(crate) reused_len: usize,
    pub(crate) session_id: SessionId,
    pub(crate) existing_anchors: Vec<crate::session::AnchorSnapshot>,
    pub(crate) fingerprint: ConfigFingerprint,
}

impl ResolvedInitialState {
    pub(crate) const fn new(
        session: flm_engine::state::SessionState,
        logits: Vec<f32>,
        reused_len: usize,
        session_id: SessionId,
        existing_anchors: Vec<crate::session::AnchorSnapshot>,
        fingerprint: ConfigFingerprint,
    ) -> Self {
        Self {
            session,
            logits,
            reused_len,
            session_id,
            existing_anchors,
            fingerprint,
        }
    }
}

pub(crate) struct ResolvedSessionWithMetrics {
    pub(crate) state: ResolvedInitialState,
    pub(crate) prefix_lookup_dur: Duration,
    pub(crate) restore_dur: Duration,
    pub(crate) reuse_outcome: crate::types::ReuseOutcome,
}

impl ResolvedSessionWithMetrics {
    pub(crate) const fn new(
        state: ResolvedInitialState,
        prefix_lookup_dur: Duration,
        restore_dur: Duration,
        reuse_outcome: crate::types::ReuseOutcome,
    ) -> Self {
        Self {
            state,
            prefix_lookup_dur,
            restore_dur,
            reuse_outcome,
        }
    }
}

pub(crate) use super::breakdown::BreakdownParams;

pub(crate) fn emit_prefill_and_breakdown_events(
    task: &GenerationTask<'_>,
    _boundary_indices_len: usize,
    params: BreakdownParams,
) -> bool {
    let ttft = params.ttft;
    let breakdown = super::breakdown::construct_ttft_breakdown(params);
    let prefilled_ev = TokenEvent::prefilled(
        TokenCount::new(breakdown.prompt_tokens),
        breakdown.reused_tokens,
        ttft,
    );
    if !super::decode::send_event_bounded(task.event_tx, prefilled_ev, Some(task.cancel_token))
        || task.cancel_token.load(Ordering::Acquire)
    {
        return false;
    }
    let breakdown_ev = TokenEvent::ttft_breakdown(breakdown);
    super::decode::send_event_bounded(task.event_tx, breakdown_ev, Some(task.cancel_token))
        && !task.cancel_token.load(Ordering::Acquire)
}
