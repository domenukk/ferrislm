#![forbid(unsafe_code)]
//! Asynchronous Tool Runtime (`PendingAsync`) and Persistent Reactive `AgentInbox` (`TODO L55.1 & L55.2`).
//!
//! Provides `2.5s` auto-backgrounding promotion and zero-polling reactive inbox wakeup.

use std::{
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use flm_common::Instant;
/// Default automatic backgrounding threshold in milliseconds (`L55.1`), owned by `flm-config`
/// (`[agent].async_upgrade_threshold_ms`, `L75.J.5`) and re-exported here.
pub use flm_config::DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS;
use serde::{Deserialize, Serialize};
pub use taint::{TaintedHeadlessAutoApprover, TurnTaint as LatticeTurnTaint};

/// 5-Tier `TurnTaint` Join-Semilattice and [`TaintedHeadlessAutoApprover`] (`L83.C.2`, `L83.D.4`).
pub use crate::taint;
use crate::{
    durable::{
        AsyncTaskId, DurableAsyncTaskRecord, DurableAsyncTaskState, DurableInboxPayload,
        DurableMsgId, DurableOrchestrator, TimerId, ToolIdempotencyClass,
    },
    log_ring::{InboxActivitySnapshot, LogRingBuffer, RunInboxSlot, RunParkState},
    subagent::{CancellationToken, SubagentCompletedEvent, SubagentOutcomeStatus},
    tool::ToolError,
    tools::schedule::{AsyncHandle, ParkedTurn, manage::WakePolicy, summary::NonEmptyVec},
};

pub mod executor;
pub use executor::{SideEffectClass, ToolExecutionWave, ToolExecutor, classify_tool_side_effect};

const DEFAULT_SUBAGENT_MODEL_ID: &str = "edge0-8b";
const SENDER_MODEL_USER: &str = "user";
const SENDER_MODEL_SUPERVISOR: &str = "supervisor";
const SENDER_MODEL_RUNTIME: &str = "runtime";
const DEFAULT_SUBAGENT_ROLE: &str = "subagent";
const SENDER_MODEL_EVENT_BROKER: &str = "event_broker";
const SENDER_MODEL_USER_QUESTION_BROKER: &str = "user_question_broker";
const SENDER_MODEL_HOST_DEVICE_BRIDGE: &str = "host_device_bridge";
const DBG_AGENT_INBOX: &str = "AgentInbox";
const DBG_ASYNC_TOOL_RUNTIME: &str = "AsyncToolRuntime";
const FIELD_ASYNC_UPGRADE_THRESHOLD_MS: &str = "async_upgrade_threshold_ms";
const FIELD_PROGRESS_ALARM_INTERVAL: &str = "progress_alarm_interval";
const MILLIS_PER_SEC: u64 = 1000;

/// Dual-mode outcome of a tool call executed through [`AsyncToolRuntime`] (`L55.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum ToolCallOutcome {
    /// Tool finished synchronously within `async_upgrade_threshold_ms`.
    Completed {
        /// Structured JSON output value.
        output: serde_json::Value,
        /// True if execution resulted in an error.
        is_error: bool,
        /// Elapsed execution duration in milliseconds.
        duration_ms: u64,
    },
    /// Tool either had `run_async: true` or exceeded `async_upgrade_threshold_ms` (`2,500 ms`)
    /// and was promoted into a tracked background task.
    PendingAsync {
        /// Unique background task identifier (`task_0001`).
        task_id: AsyncTaskId,
        /// Canonical tool name.
        tool_name: String,
        /// Human/LLM-readable status summary.
        status_summary: String,
    },
}

/// Session state when an agent yields its turn awaiting background tasks, subagents, or timers (`L55.1`, `L55.2`, `L72.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleAwaitingInbox {
    /// Agent run identifier currently suspended in `IdleAwaitingInbox`.
    pub run_id: String,
    /// Non-empty set of typed [`AsyncHandle`]s this turn is awaiting (`L72.B.1`).
    pub pending_handles: NonEmptyVec<AsyncHandle>,
    /// Active background `AsyncTaskId`s the session is awaiting.
    pub pending_task_ids: Vec<AsyncTaskId>,
    /// Armed `TimerId`s the session is awaiting.
    pub armed_timer_ids: Vec<TimerId>,
    /// Wakeup policy governing when the parked turn should resume (`L72.B.1`).
    pub wake_policy: WakePolicy,
    /// Watchdog deadline timestamp (`now_ms + timeout_ms`) for checking in (`L72.B.1`).
    pub next_check_in_at_ms: u64,
    /// Optional `RadixKvCache` snapshot ID for `<15 ms` hot wakeup.
    pub radix_kv_snapshot_id: Option<String>,
    /// Timestamp (ms) when the session yielded to `IdleAwaitingInbox`.
    pub entered_idle_at_ms: u64,
}

impl IdleAwaitingInbox {
    /// Converts this idle registration into a [`ParkedTurn`] descriptor for [`crate::agent_loop::StepControl::Park`].
    #[must_use]
    pub fn to_parked_turn(&self) -> ParkedTurn {
        ParkedTurn {
            run_id: self.run_id.clone(),
            pending_handles: self.pending_handles.clone(),
            wake_policy: self.wake_policy,
            next_check_in_at_ms: self.next_check_in_at_ms,
            radix_kv_snapshot_id: self.radix_kv_snapshot_id.clone(),
            entered_idle_at_ms: self.entered_idle_at_ms,
        }
    }

    /// Associates a `radix_kv_snapshot_id` with this parked turn.
    #[must_use]
    pub fn with_radix_kv_snapshot_id(mut self, snapshot_id: impl Into<String>) -> Self {
        self.radix_kv_snapshot_id = Some(snapshot_id.into());
        self
    }
}

/// Strongly typed message variants delivered into [`AgentInbox`] (`L55.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AgentInboxMessage {
    /// A background tool (`run_async: true` or auto-promoted at 2.5s) finished execution.
    AsyncToolCompleted {
        /// Background task identifier.
        task_id: AsyncTaskId,
        /// Canonical tool name.
        tool_name: String,
        /// Execution duration in milliseconds.
        duration_ms: u64,
        /// True if the tool returned an error.
        is_error: bool,
        /// Output payload string.
        output_text: String,
    },
    /// A spawned subagent concluded via `report_to_parent` or was stopped.
    SubagentReported {
        /// Subagent run identifier.
        subagent_run_id: String,
        /// Role assigned to the subagent.
        role: String,
        /// Final outcome status.
        status: SubagentOutcomeStatus,
        /// Concise summary.
        summary: String,
        /// Full structured completion report (boxed to keep `AgentInboxMessage` compact inside `ArrayQueue`).
        report: Box<SubagentCompletedEvent>,
    },
    /// Follow-up message sent by the user while the agent was idle or working.
    UserFollowUpMessage {
        /// Message identifier.
        message_id: String,
        /// User message text.
        content: String,
    },
    /// Steering message sent by a peer or parent agent via `send_message`.
    PeerAgentMessage {
        /// Sender run ID.
        sender_id: String,
        /// Sender model ID.
        sender_model_id: String,
        /// Steering mode governing how and when this message takes effect (`L158.A.1`).
        #[serde(default)]
        mode: mailbox::SteerMode,
        /// True if this message preempts in-flight generation.
        interrupt: bool,
        /// Message markdown content.
        content: String,
    },
    /// A scheduled one-shot or recurring cron timer expired (`L56.1`).
    TimerFired {
        /// Timer identifier.
        timer_id: TimerId,
        /// Wakeup instruction prompt.
        prompt: String,
        /// Originally scheduled timestamp (ms since epoch).
        scheduled_at_ms: u64,
        /// Actual firing timestamp (ms since epoch).
        fired_at_ms: u64,
        /// Overdue duration in milliseconds (`0` when on time; `> 0` on cold-start recovery).
        overdue_by_ms: u64,
    },
    /// Mandatory 15-minute supervisor check-in digest (`MAX_UNSUPERVISED_PARK_MS = 900_000`, `L72.B.6`).
    SupervisorCheckInDue {
        /// Run identifier receiving the check-in.
        owner_run_id: String,
        /// Timestamp (ms) when the check-in fired.
        check_in_at_ms: u64,
        /// Bounded `<= 2 KiB` health digest of running tasks and subagents.
        digest: Box<crate::task_lease::SupervisorCheckInDigest>,
    },
    /// Intermediate streaming stdout/stderr watermark milestone for a background task (`L72.B.9`).
    AsyncToolMilestone {
        /// Background task identifier.
        task_id: AsyncTaskId,
        /// Canonical tool name.
        tool_name: String,
        /// Total bytes emitted when the watermark crossed.
        bytes_emitted: u64,
        /// Latest preview line.
        preview: String,
    },
    /// Intermediate step heartbeat from a running subagent (`L72.B.9`).
    SubagentHeartbeat {
        /// Subagent run identifier.
        subagent_run_id: crate::durable::SubagentRunId,
        /// Steps completed so far.
        steps_completed: u32,
        /// Most recent tool invoked by the subagent.
        last_tool: Option<String>,
    },
    /// Continuous event subscription trigger (`evt_*`, `L72.B.9`).
    EventSubscriptionTriggered {
        /// Subscription handle (`evt_0001`).
        subscription_id: crate::durable::SubscriptionId,
        /// Topic name.
        topic: String,
        /// Trigger timestamp (ms).
        triggered_at_ms: u64,
        /// Event payload JSON/text.
        payload: String,
    },
    /// Interactive `ask_question` resolved by the user (`qst_*`, `L72.B.7`).
    UserQuestionResolved {
        /// Question handle (`qst_0001`).
        question_id: crate::durable::QuestionId,
        /// Options selected by the user.
        selected_options: Vec<String>,
        /// Optional custom write-in answer.
        write_in_text: Option<String>,
        /// True if the user skipped the question.
        skipped: bool,
    },
    /// External OS intent (`ActivityResultLauncher` / iOS picker) result received (`int_*`, `L72.B.7`).
    IntentResultReceived {
        /// Intent handle (`int_0001`).
        intent_id: crate::durable::IntentId,
        /// Target URI or handler package that resolved the intent.
        resolved_handler: String,
        /// Returned JSON/text payload from the external activity.
        result_payload: String,
        /// True if the user cancelled the external picker/activity.
        cancelled: bool,
    },
}

impl AgentInboxMessage {
    /// Converts this [`AgentInboxMessage`] into its durable journal representation [`DurableInboxPayload`].
    #[must_use]
    pub fn to_durable_payload(&self) -> DurableInboxPayload {
        match self {
            Self::AsyncToolCompleted {
                task_id,
                tool_name,
                duration_ms,
                is_error,
                output_text,
            } => DurableInboxPayload::AsyncToolCompleted {
                task_id: *task_id,
                tool_name: tool_name.clone(),
                duration_ms: *duration_ms,
                is_error: *is_error,
                output_text: output_text.clone(),
            },
            Self::SubagentReported {
                subagent_run_id,
                role,
                summary,
                ..
            } => DurableInboxPayload::SubagentReport {
                subagent_run_id: subagent_run_id.clone(),
                role: role.clone(),
                model_id: DEFAULT_SUBAGENT_MODEL_ID.to_owned(),
                is_final: true,
                content: summary.clone(),
            },
            Self::UserFollowUpMessage {
                message_id,
                content,
            } => DurableInboxPayload::PeerAgentMessage {
                sender_id: format!("user:{message_id}"),
                sender_model_id: SENDER_MODEL_USER.to_owned(),
                interrupt: false,
                content: content.clone(),
            },
            Self::PeerAgentMessage {
                sender_id,
                sender_model_id,
                interrupt,
                content,
                ..
            } => DurableInboxPayload::PeerAgentMessage {
                sender_id: sender_id.clone(),
                sender_model_id: sender_model_id.clone(),
                interrupt: *interrupt,
                content: content.clone(),
            },
            Self::TimerFired {
                timer_id,
                prompt,
                scheduled_at_ms,
                fired_at_ms,
                overdue_by_ms,
            } => DurableInboxPayload::TimerFired {
                timer_id: *timer_id,
                prompt: prompt.clone(),
                scheduled_at_ms: *scheduled_at_ms,
                fired_at_ms: *fired_at_ms,
                overdue_by_ms: *overdue_by_ms,
            },
            Self::SupervisorCheckInDue {
                owner_run_id,
                digest,
                ..
            } => DurableInboxPayload::PeerAgentMessage {
                sender_id: format!("supervisor:{owner_run_id}"),
                sender_model_id: SENDER_MODEL_SUPERVISOR.to_owned(),
                interrupt: false,
                content: digest.rendered_digest.clone(),
            },
            Self::AsyncToolMilestone {
                task_id,
                tool_name,
                preview,
                ..
            } => DurableInboxPayload::PeerAgentMessage {
                sender_id: format!("milestone:{task_id}:{tool_name}"),
                sender_model_id: SENDER_MODEL_RUNTIME.to_owned(),
                interrupt: false,
                content: preview.clone(),
            },
            Self::SubagentHeartbeat {
                subagent_run_id,
                steps_completed,
                ..
            } => DurableInboxPayload::SubagentReport {
                subagent_run_id: subagent_run_id.to_string(),
                role: DEFAULT_SUBAGENT_ROLE.to_owned(),
                model_id: DEFAULT_SUBAGENT_MODEL_ID.to_owned(),
                is_final: false,
                content: format!("heartbeat step {steps_completed}"),
            },
            Self::EventSubscriptionTriggered {
                subscription_id,
                topic,
                payload,
                ..
            } => DurableInboxPayload::PeerAgentMessage {
                sender_id: format!("subscription:{subscription_id}:{topic}"),
                sender_model_id: SENDER_MODEL_EVENT_BROKER.to_owned(),
                interrupt: false,
                content: payload.clone(),
            },
            Self::UserQuestionResolved {
                question_id,
                selected_options,
                write_in_text,
                skipped,
            } => DurableInboxPayload::PeerAgentMessage {
                sender_id: format!("question:{question_id}"),
                sender_model_id: SENDER_MODEL_USER_QUESTION_BROKER.to_owned(),
                interrupt: false,
                content: format!(
                    "selected={selected_options:?} write_in={write_in_text:?} skipped={skipped}"
                ),
            },
            Self::IntentResultReceived {
                intent_id,
                resolved_handler,
                result_payload,
                cancelled,
            } => DurableInboxPayload::PeerAgentMessage {
                sender_id: format!("intent:{intent_id}:{resolved_handler}"),
                sender_model_id: SENDER_MODEL_HOST_DEVICE_BRIDGE.to_owned(),
                interrupt: false,
                content: format!("cancelled={cancelled} payload={result_payload}"),
            },
        }
    }

    /// Returns `true` if this message variant should wake an idle conversation to execute an
    /// autonomous continuation turn (`L158.A.3`).
    #[must_use]
    pub const fn triggers_idle_conversation_wakeup(&self) -> bool {
        matches!(
            self,
            Self::TimerFired { .. }
                | Self::SubagentReported { .. }
                | Self::PeerAgentMessage { .. }
                | Self::IntentResultReceived { .. }
                | Self::AsyncToolCompleted { .. }
                | Self::EventSubscriptionTriggered { .. }
                | Self::UserQuestionResolved { .. }
        )
    }
}

/// Persistent event-driven inbox with per-run lock-free [`RunInboxSlot`] queues and atomic CAS wakeup (`L55.2`, `L72.F.5`, `L139.D.1`).
#[derive(Clone)]
pub struct AgentInbox {
    pub(crate) orchestrator: Arc<Mutex<DurableOrchestrator>>,
    pub(crate) slots: Arc<std::sync::RwLock<BTreeMap<String, Arc<RunInboxSlot>>>>,
    pub(crate) idle_sessions: Arc<std::sync::RwLock<BTreeMap<String, IdleAwaitingInbox>>>,
    pub(crate) armed_timers_count: Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) msg_seq: Arc<AtomicU64>,
    pub(crate) drain_calls: Arc<AtomicU64>,
    pub(crate) subscription_engine: Arc<subscription_engine::EventSubscriptionEngine>,
}

impl std::fmt::Debug for AgentInbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(DBG_AGENT_INBOX).finish_non_exhaustive()
    }
}

impl Default for AgentInbox {
    fn default() -> Self {
        Self::new(Arc::new(Mutex::new(DurableOrchestrator::new())))
    }
}

impl AgentInbox {
    /// Creates a new [`AgentInbox`] backed by the given [`DurableOrchestrator`].
    #[must_use]
    pub fn new(orchestrator: Arc<Mutex<DurableOrchestrator>>) -> Self {
        let armed_timers_count = match orchestrator.lock() {
            Ok(g) => g.armed_timers_count_handle(),
            Err(p) => p.into_inner().armed_timers_count_handle(),
        };
        let slots = Arc::new(std::sync::RwLock::new(BTreeMap::new()));
        let idle_sessions = Arc::new(std::sync::RwLock::new(BTreeMap::new()));
        let msg_seq = Arc::new(AtomicU64::new(0));
        let drain_calls = Arc::new(AtomicU64::new(0));
        let subscription_engine = Arc::new(
            subscription_engine::EventSubscriptionEngine::from_inbox_parts(
                subscription_engine::InboxSubscriptionParts {
                    orchestrator: Arc::clone(&orchestrator),
                    slots: Arc::clone(&slots),
                    idle_sessions: Arc::clone(&idle_sessions),
                    armed_timers_count: Arc::clone(&armed_timers_count),
                    msg_seq: Arc::clone(&msg_seq),
                    drain_calls: Arc::clone(&drain_calls),
                },
            ),
        );
        Self {
            orchestrator,
            slots,
            idle_sessions,
            armed_timers_count,
            msg_seq,
            drain_calls,
            subscription_engine,
        }
    }

    /// Returns a reference to the attached [`crate::subscription_engine::EventSubscriptionEngine`] (`L139.D.1`).
    #[must_use]
    pub const fn subscription_engine(&self) -> &Arc<subscription_engine::EventSubscriptionEngine> {
        &self.subscription_engine
    }

    /// Returns the total number of [`Self::drain_messages`] invocations across this inbox (`L72.B.1`).
    #[must_use]
    pub fn drain_call_count(&self) -> u64 {
        self.drain_calls.load(Ordering::Acquire)
    }

    /// Returns `true` when at least one durable timer is currently armed in this inbox.
    #[must_use]
    pub fn has_armed_timers(&self) -> bool {
        self.armed_timers_count.load(Ordering::Acquire) > 0
    }

    /// Returns a reference to the shared handle of the underlying [`DurableOrchestrator`].
    #[must_use]
    pub const fn orchestrator(&self) -> &Arc<Mutex<DurableOrchestrator>> {
        &self.orchestrator
    }

    /// Returns the lock-free [`RunInboxSlot`] for `run_id`, creating it on first access.
    #[must_use]
    pub fn slot_for_run(&self, run_id: &str) -> Arc<RunInboxSlot> {
        {
            let read_guard = match self.slots.read() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(existing) = read_guard.get(run_id) {
                return Arc::clone(existing);
            }
        }
        let mut write_guard = match self.slots.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        Arc::clone(
            write_guard
                .entry(run_id.to_owned())
                .or_insert_with(|| Arc::new(RunInboxSlot::new())),
        )
    }

    /// Returns a wait-free [`InboxActivitySnapshot`] for `run_id` (`L72.F.5`).
    #[must_use]
    pub fn activity_snapshot(&self, run_id: &str) -> InboxActivitySnapshot {
        self.slot_for_run(run_id).activity_snapshot()
    }

    /// Transitions `run_id` into [`IdleAwaitingInbox`] (`RunParkState::Parked`) while awaiting background work.
    ///
    /// Race immunity (`L72.B.2`): if a wakeup message is already present in `run_id`'s [`RunInboxSlot`]
    /// (`slot.park_state != RunParkState::Parked` after `mark_parked`), the idle registration is cleared
    /// so the loop will not park on an already-delivered event.
    pub fn set_idle_awaiting(&self, idle: IdleAwaitingInbox) {
        let run_id = idle.run_id.clone();
        let slot = self.slot_for_run(&run_id);
        {
            let mut guard = match self.idle_sessions.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.insert(run_id.clone(), idle);
        }
        slot.mark_parked();
        if slot.park_state().load(Ordering::Acquire) != RunParkState::Parked {
            let mut guard = match self.idle_sessions.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.remove(&run_id);
        }
    }

    /// Returns the [`IdleAwaitingInbox`] descriptor for `run_id` if the session is currently parked
    /// (`RunParkState::Parked`) and no wakeup message has transitioned the slot to `Waking` (`L72.B.2`).
    #[must_use]
    pub fn idle_state(&self, run_id: &str) -> Option<IdleAwaitingInbox> {
        let slot = self.slot_for_run(run_id);
        if slot.park_state().load(Ordering::Acquire) != RunParkState::Parked {
            return None;
        }
        let guard = match self.idle_sessions.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.get(run_id).cloned()
    }

    /// Returns whether `run_id` is currently parked in an idle-awaiting state (`L72.E.6`).
    #[must_use]
    pub fn is_run_idle_awaiting(&self, run_id: &str) -> bool {
        self.idle_state(run_id).is_some()
    }

    /// Explicitly clears any parked [`IdleAwaitingInbox`] state for `run_id` and transitions
    /// its [`RunInboxSlot`] back to `Active` (`L72.E.3`).
    #[must_use]
    pub fn clear_idle_awaiting(&self, run_id: &str) -> bool {
        let slot = self.slot_for_run(run_id);
        slot.park_state()
            .store(RunParkState::Active, Ordering::Release);
        let mut guard = match self.idle_sessions.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.remove(run_id).is_some()
    }

    /// Delivers a message into `recipient_run_id`'s lock-free [`RunInboxSlot`] (`ArrayQueue` + CAS wakeup),
    /// waking only the single winning producer thread when parked (`L72.F.5`, `L72.B.2`).
    pub fn deliver(
        &self,
        recipient_run_id: impl Into<String>,
        message: AgentInboxMessage,
        now_ms: u64,
    ) -> DurableMsgId {
        let recipient = recipient_run_id.into();
        let durable_id = if self.armed_timers_count.load(Ordering::Acquire) > 0 {
            let mut orch = match self.orchestrator.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            orch.enqueue_inbox_message(&recipient, message.to_durable_payload(), now_ms)
        } else {
            let seq = self.msg_seq.fetch_add(1, Ordering::Relaxed) + 1;
            format!("msg_{seq:06}")
        };

        let slot = self.slot_for_run(&recipient);
        let won_wakeup = slot.deliver(message);
        if won_wakeup {
            let mut guard = match self.idle_sessions.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.remove(&recipient);
        }
        durable_id
    }

    /// Delivers a terminal handle event into `recipient_run_id` and removes `handle` from
    /// `idle.pending_handles` (`L72.B.5`).
    ///
    /// If `idle.wake_policy == WakePolicy::Any` or `pending_handles` reaches `0` live items
    /// (empty wake set), clears the idle registration and wakes `RunInboxSlot` immediately (`0 ms`).
    #[must_use]
    pub fn deliver_terminal_handle(
        &self,
        recipient_run_id: &str,
        handle: AsyncHandle,
        message: AgentInboxMessage,
        now_ms: u64,
    ) -> DurableMsgId {
        let should_wake_immediately = {
            let mut guard = match self.idle_sessions.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(idle) = guard.get_mut(recipient_run_id) {
                let is_now_empty = idle.pending_handles.remove_item_and_is_empty(&handle);
                match handle {
                    AsyncHandle::Task(tid) => idle.pending_task_ids.retain(|t| *t != tid),
                    AsyncHandle::Timer(tmr) => idle.armed_timer_ids.retain(|t| *t != tmr),
                    _ => {}
                }
                if idle.wake_policy == WakePolicy::Any || is_now_empty {
                    guard.remove(recipient_run_id);
                    true
                } else {
                    false
                }
            } else {
                true
            }
        };

        if should_wake_immediately {
            self.deliver(recipient_run_id, message, now_ms)
        } else {
            let durable_id = if self.armed_timers_count.load(Ordering::Acquire) > 0 {
                let mut orch = match self.orchestrator.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                orch.enqueue_inbox_message(recipient_run_id, message.to_durable_payload(), now_ms)
            } else {
                let seq = self.msg_seq.fetch_add(1, Ordering::Relaxed) + 1;
                format!("msg_{seq:06}")
            };
            self.slot_for_run(recipient_run_id)
                .enqueue_without_waking(message);
            durable_id
        }
    }

    fn has_unsatisfied_all_wake_handles(&self, recipient_run_id: &str) -> bool {
        let guard = match self.idle_sessions.read() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.get(recipient_run_id).is_some_and(|idle| {
            idle.wake_policy == WakePolicy::All && !idle.pending_handles.as_slice().is_empty()
        })
    }

    /// Drains all currently queued messages for `recipient_run_id` from its [`RunInboxSlot`]
    /// and claims any durable journal entries in [`DurableOrchestrator`].
    #[must_use]
    pub fn drain_messages(
        &self,
        recipient_run_id: &str,
        turn_id: &str,
        now_ms: u64,
    ) -> Vec<AgentInboxMessage> {
        self.drain_calls.fetch_add(1, Ordering::Relaxed);
        let flushed = self.subscription_engine.flush_ready(now_ms);
        if !flushed.is_empty() {
            tracing::trace!(
                recipient_run_id,
                flushed_count = flushed.len(),
                "flushed ready subscription triggers before drain"
            );
        }
        if self.armed_timers_count.load(Ordering::Acquire) > 0 {
            let claimed = {
                let mut orch = match self.orchestrator.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                orch.claim_pending_inbox_messages(recipient_run_id, turn_id, now_ms)
            };
            if !claimed.is_empty() {
                tracing::trace!(
                    recipient_run_id,
                    turn_id,
                    claimed_count = claimed.len(),
                    "claimed durable inbox messages during drain"
                );
            }
        }

        let drained = self.slot_for_run(recipient_run_id).drain();
        if !drained.is_empty() {
            let mut guard = match self.idle_sessions.write() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.remove(recipient_run_id);
        }
        drained
    }

    /// Waits reactively (zero polling, zero spin) until the next message is delivered to `recipient_run_id`.
    pub async fn wait_for_delivery(&self, recipient_run_id: &str) {
        let slot = self.slot_for_run(recipient_run_id);
        slot.notify().notified().await;
    }

    /// Waits reactively (zero polling) on `recipient_run_id`'s per-run [`RunInboxSlot`] until at least one message arrives,
    /// then drains and returns the batch.
    pub async fn await_next_wakeup(
        &self,
        recipient_run_id: &str,
        turn_id: &str,
        now_ms: u64,
    ) -> Vec<AgentInboxMessage> {
        let slot = self.slot_for_run(recipient_run_id);
        loop {
            let mut notified = std::pin::pin!(slot.notify().notified());
            notified.as_mut().enable();
            if self.has_unsatisfied_all_wake_handles(recipient_run_id) {
                slot.park_state()
                    .store(RunParkState::Parked, Ordering::Release);
            } else {
                slot.mark_parked();
                if slot.activity_snapshot().queued_messages > 0 {
                    let drained = self.drain_messages(recipient_run_id, turn_id, now_ms);
                    if !drained.is_empty() {
                        return drained;
                    }
                }
                slot.mark_parked();
            }
            notified.await;
        }
    }
}

fn elapsed_millis_u64(start: Instant) -> u64 {
    let d = start.elapsed();
    d.as_secs()
        .saturating_mul(MILLIS_PER_SEC)
        .saturating_add(u64::from(d.subsec_millis()))
}

/// Launch descriptor for executing or promoting a tool call in [`AsyncToolRuntime`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncToolLaunchSpec {
    /// Spawning agent run identifier.
    pub owner_run_id: String,
    /// Canonical tool name.
    pub tool_name: String,
    /// Serialized JSON arguments.
    pub args_json: String,
    /// Idempotency class governing crash recovery.
    pub idempotency: ToolIdempotencyClass,
    /// Explicit immediate backgrounding flag (`run_async: true`).
    pub run_async: bool,
    /// Start timestamp in milliseconds.
    pub started_at_ms: u64,
}

#[derive(Default)]
pub(crate) struct RuntimeTaskHandles {
    pub(crate) cancel_tokens: BTreeMap<AsyncTaskId, CancellationToken>,
    pub(crate) committed_flags: BTreeMap<AsyncTaskId, Arc<std::sync::atomic::AtomicBool>>,
    pub(crate) stdin_buffers: BTreeMap<AsyncTaskId, Vec<String>>,
    pub(crate) task_records: BTreeMap<AsyncTaskId, DurableAsyncTaskRecord>,
    pub(crate) log_buffers: BTreeMap<AsyncTaskId, Arc<LogRingBuffer>>,
    pub(crate) leases: BTreeMap<AsyncHandle, crate::task_lease::TaskLease>,
    pub(crate) run_tree: BTreeMap<String, std::collections::BTreeSet<AsyncHandle>>,
    pub(crate) process_groups: BTreeMap<AsyncTaskId, crate::process_group::ProcessGroupHandle>,
    pub(crate) active_nested_tools: BTreeMap<AsyncTaskId, String>,
    pub(crate) ram_metrics: BTreeMap<AsyncTaskId, (Option<u64>, Option<String>)>,
}

/// Asynchronous tool runtime with automatic `2,500 ms` promotion connected to [`AgentInbox`].
#[derive(Clone)]
pub struct AsyncToolRuntime {
    pub(crate) async_upgrade_threshold_ms: u64,
    pub(crate) progress_alarm_interval: Duration,
    pub(crate) inbox: AgentInbox,
    pub(crate) handles: Arc<Mutex<RuntimeTaskHandles>>,
    pub(crate) task_seq: Arc<AtomicU64>,
    pub(crate) task_state_notify: Arc<tokio::sync::Notify>,
}

impl std::fmt::Debug for AsyncToolRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(DBG_ASYNC_TOOL_RUNTIME)
            .field(
                FIELD_ASYNC_UPGRADE_THRESHOLD_MS,
                &self.async_upgrade_threshold_ms,
            )
            .field(FIELD_PROGRESS_ALARM_INTERVAL, &self.progress_alarm_interval)
            .finish_non_exhaustive()
    }
}

mod inbox_tail;

pub mod inbox_compaction;
/// Unified async event bus and runtime log/cancellation methods (`L72.B.7`).
pub mod inbox_sources;
pub mod log_ring;
pub mod mailbox;
/// OS notification bridge interfaces and receipts.
pub mod notification_bridge;
/// Typed event subscription (`evt_<hex>`) and 300ms debounce trigger engine (`L72.E.7`).
pub mod subscription_engine;
