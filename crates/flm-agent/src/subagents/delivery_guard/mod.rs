//! Consuming RAII [`TerminalDeliveryGuard`] (`complete(self) -> DeliveredReceipt + Drop`),
//! empty-wake-set immunity, and unified per-run [`AsyncExecutionContext`] (`L72.B.3`, `L72.B.5`).

#![forbid(unsafe_code)]

use std::{
    mem::ManuallyDrop,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use serde::{Deserialize, Serialize};

use crate::{
    durable::{AsyncHandle, DurableMsgId, DurableOrchestrator},
    inbox::{AgentInbox, AgentInboxMessage, AsyncToolRuntime},
    mailbox::AgentMailboxHub,
    subagent::{SubagentCompletedEvent, SubagentOutcomeStatus, SubagentSupervisor},
    tools::{TimerWheelService, UserQuestionBroker, schedule::UnixTimestampMs},
};

/// Default run identifier used when constructing a default [`AsyncExecutionContext`].
pub const DEFAULT_EXECUTION_CONTEXT_RUN_ID: &str = "app_root";

/// Sequence used for the fallback [`crate::durable::QuestionId`] when a broker-minted question id
/// unexpectedly fails to round-trip through `QuestionId::parse` (logged at error level).
const QUESTION_ID_ROUNDTRIP_FALLBACK_SEQ: u64 = 1;

/// Shared per-run asynchronous execution context replacing disjoint `::default` inboxes (`L72.B.3`, `L72.E.1`, `L72.E.5`).
#[derive(Debug, Clone)]
pub struct AsyncExecutionContext {
    /// Run identifier owning this execution context.
    pub run_id: String,
    /// Wall-clock time provider (`SystemClock` in production, `VirtualClock` in deterministic tests, `L80.I.1`).
    pub clock: Arc<dyn crate::tools::Clock>,
    /// Unified reactive `AgentInbox` backed by a single `DurableOrchestrator`.
    pub inbox: AgentInbox,
    /// Shared `AsyncToolRuntime` backed by `inbox`.
    pub runtime: AsyncToolRuntime,
    /// Shared `TimerWheelService` backed by `inbox`.
    pub timer_wheel: TimerWheelService,
    /// Shared `SubagentSupervisor` connected to `inbox`.
    pub subagent_supervisor: SubagentSupervisor,
    /// Shared `AgentMailboxHub` for peer/parent messaging.
    pub mailbox_hub: AgentMailboxHub,
    /// Shared `UserQuestionBroker` for interactive user questions.
    pub question_broker: UserQuestionBroker,
    /// Shared `UserNoticeBroker` for non-blocking `notify_user` emissions (`L107.A.1`).
    pub notice_broker: crate::tools::UserNoticeBroker,
    /// Wait-free `ArcSwap<AgentActivitySnapshot>` publishing O(1) read snapshots (`L72.E.1`).
    pub activity_snapshot_store:
        Arc<crate::activity_snapshot::ArcSwap<crate::activity_snapshot::AgentActivitySnapshot>>,
    /// Active `/goal` loop records included in `AgentActivitySnapshot` (`L72.E.1`, `L72.E.4`).
    pub goals: Arc<Mutex<Vec<crate::activity_snapshot::GoalSummary>>>,
    /// Optional crash-safe [`crate::goal_persistence::DurableGoalLedger`] (`L72.E.4`).
    pub goal_ledger: Option<crate::goal_persistence::DurableGoalLedger>,
    /// Currently open interactive user questions (`qst_<hex>`, `L72.E.6`).
    pub open_questions: Arc<Mutex<Vec<crate::activity_snapshot::OpenQuestionSummary>>>,
    /// Currently pending host OS / UI intents (`int_<hex>`, `L72.E.6`).
    pub pending_intents: Arc<Mutex<Vec<crate::activity_snapshot::PendingIntentSummary>>>,
    /// Typed event subscription engine (`evt_<hex>`, `L72.E.7`).
    pub subscription_engine: crate::subscription_engine::EventSubscriptionEngine,
    /// Currently parked turn summary included in `AgentActivitySnapshot` (`L72.E.1`).
    pub parked_turn: Arc<Mutex<Option<crate::activity_snapshot::ParkedTurnSummary>>>,
    /// Shared advisor model configuration, per-turn limit, and token spend tracker (`L78.B.1`).
    pub advisor_tracker: Arc<crate::tools::AdvisorConsultationTracker>,
    /// Per-conversation `RadixKvCache` snapshots for zero-footprint `/btw` and `/side` prefix forking (`L78.A.2`, `L78.A.3`).
    pub radix_kv_caches:
        Arc<Mutex<std::collections::HashMap<String, crate::prompt_zones::RadixKvCache>>>,
    /// Shared in-session conversation turn search index backing `conversation_search`.
    pub history_index: crate::tools::ConversationHistoryIndex,
    /// Shared mobile/OS intent, broadcast subscription (`evt_*`), and bidirectional AI-intent (`int_*`) runtime handle.
    pub mobile_intent_runtime: crate::tools::MobileIntentRuntimeHandle,
    /// Optional terminal execution sink for live mirroring of shell/python executions (`L92.B.1`).
    pub terminal_sink: Arc<std::sync::RwLock<Option<Arc<dyn TerminalExecutionSink>>>>,
}

pub use crate::terminal::TerminalExecutionSink;

impl AsyncExecutionContext {
    /// Builds a single shared [`AsyncExecutionContext`] for `run_id` where all services share one
    /// [`AgentInbox`] and [`DurableOrchestrator`] (`L72.B.3`).
    #[must_use]
    pub fn new(run_id: impl Into<String>) -> Self {
        let run_id = run_id.into();
        let orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
        let inbox = AgentInbox::new(orchestrator);
        let runtime = AsyncToolRuntime::new(inbox.clone());
        let timer_wheel = TimerWheelService::new(inbox.clone()).with_async_runtime(runtime.clone());
        let subagent_supervisor = SubagentSupervisor::new().with_inbox(inbox.clone());
        let _root_token = subagent_supervisor.register_root_run(run_id.as_str());
        let mailbox_hub =
            AgentMailboxHub::new(crate::ToolOutputBudgetGuard::default()).with_inbox(inbox.clone());
        subagent_supervisor.set_mailbox_hub(mailbox_hub.clone());
        let question_broker = UserQuestionBroker::new().with_inbox(inbox.clone(), run_id.clone());
        let subscription_engine =
            crate::subscription_engine::EventSubscriptionEngine::new(inbox.clone());
        let clock: Arc<dyn crate::tools::Clock> = Arc::new(crate::tools::SystemClock);
        let mobile_intent_runtime = crate::tools::MobileIntentRuntimeHandle::new()
            .with_inbox(inbox.clone(), run_id.clone())
            .with_clock(Arc::clone(&clock));
        Self {
            run_id,
            clock,
            inbox,
            runtime,
            timer_wheel,
            subagent_supervisor,
            mailbox_hub,
            question_broker,
            notice_broker: crate::tools::UserNoticeBroker::new(),
            activity_snapshot_store: Arc::new(crate::activity_snapshot::ArcSwap::default()),
            goals: Arc::new(Mutex::new(Vec::new())),
            goal_ledger: None,
            open_questions: Arc::new(Mutex::new(Vec::new())),
            pending_intents: Arc::new(Mutex::new(Vec::new())),
            subscription_engine,
            parked_turn: Arc::new(Mutex::new(None)),
            advisor_tracker: Arc::new(crate::tools::AdvisorConsultationTracker::new()),
            radix_kv_caches: Arc::new(Mutex::new(std::collections::HashMap::new())),
            history_index: crate::tools::ConversationHistoryIndex::new(),
            mobile_intent_runtime,
            terminal_sink: Arc::new(std::sync::RwLock::new(None)),
        }
    }

    /// Builds a single shared [`AsyncExecutionContext`] sharing an existing [`DurableOrchestrator`] (`L73.D.2`).
    #[must_use]
    pub fn with_orchestrator(
        run_id: impl Into<String>,
        orchestrator: Arc<Mutex<DurableOrchestrator>>,
    ) -> Self {
        let run_id = run_id.into();
        let inbox = AgentInbox::new(orchestrator);
        let runtime = AsyncToolRuntime::new(inbox.clone());
        let timer_wheel = TimerWheelService::new(inbox.clone()).with_async_runtime(runtime.clone());
        let subagent_supervisor = SubagentSupervisor::new().with_inbox(inbox.clone());
        let _root_token = subagent_supervisor.register_root_run(run_id.as_str());
        let mailbox_hub =
            AgentMailboxHub::new(crate::ToolOutputBudgetGuard::default()).with_inbox(inbox.clone());
        subagent_supervisor.set_mailbox_hub(mailbox_hub.clone());
        let question_broker = UserQuestionBroker::new().with_inbox(inbox.clone(), run_id.clone());
        let subscription_engine =
            crate::subscription_engine::EventSubscriptionEngine::new(inbox.clone());
        let clock: Arc<dyn crate::tools::Clock> = Arc::new(crate::tools::SystemClock);
        let mobile_intent_runtime = crate::tools::MobileIntentRuntimeHandle::shared()
            .with_inbox(inbox.clone(), run_id.clone())
            .with_clock(Arc::clone(&clock));
        Self {
            run_id,
            clock,
            inbox,
            runtime,
            timer_wheel,
            subagent_supervisor,
            mailbox_hub,
            question_broker,
            notice_broker: crate::tools::UserNoticeBroker::new(),
            activity_snapshot_store: Arc::new(crate::activity_snapshot::ArcSwap::default()),
            goals: Arc::new(Mutex::new(Vec::new())),
            goal_ledger: None,
            open_questions: Arc::new(Mutex::new(Vec::new())),
            pending_intents: Arc::new(Mutex::new(Vec::new())),
            subscription_engine,
            parked_turn: Arc::new(Mutex::new(None)),
            advisor_tracker: Arc::new(crate::tools::AdvisorConsultationTracker::new()),
            radix_kv_caches: Arc::new(Mutex::new(std::collections::HashMap::new())),
            history_index: crate::tools::ConversationHistoryIndex::new(),
            mobile_intent_runtime,
            terminal_sink: Arc::new(std::sync::RwLock::new(None)),
        }
    }

    /// Returns the attached [`TerminalExecutionSink`] if configured (`L92.B.1`).
    #[must_use]
    pub fn terminal_sink(&self) -> Option<Arc<dyn TerminalExecutionSink>> {
        match self.terminal_sink.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Sets the attached [`TerminalExecutionSink`] (`L92.B.1`).
    pub fn set_terminal_sink(&self, sink: Option<Arc<dyn TerminalExecutionSink>>) {
        let mut guard = match self.terminal_sink.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = sink;
    }

    /// Configures this execution context with a [`TerminalExecutionSink`] (`L92.B.1`).
    #[must_use]
    pub fn with_terminal_sink(self, sink: Arc<dyn TerminalExecutionSink>) -> Self {
        self.set_terminal_sink(Some(sink));
        self
    }

    /// Overrides the [`crate::tools::Clock`] provider used by this execution context (`L80.I.1`).
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn crate::tools::Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Attaches a persistent [`crate::goal_persistence::DurableGoalLedger`], immediately recovering
    /// any persisted goals (statement, verdict history, and iteration count) into `AgentActivitySnapshot.goals` (`L72.E.4`).
    #[must_use]
    pub fn with_goal_ledger(
        mut self,
        ledger: crate::goal_persistence::DurableGoalLedger,
        now_ms: u64,
    ) -> Self {
        let recovered = ledger.list_summaries();
        {
            let mut guard = match self.goals.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *guard = recovered;
        }
        self.goal_ledger = Some(ledger);
        let _snap = self.refresh_activity_snapshot(now_ms);
        self
    }

    /// Starts a persistent `/goal`, writing to [`crate::goal_persistence::DurableGoalLedger`] (if attached)
    /// and updating `AgentActivitySnapshot.goals` (`L72.E.4`).
    ///
    /// # Errors
    /// Returns an [`std::io::Error`] if writing to the attached [`crate::goal_persistence::DurableGoalLedger`] fails.
    pub fn start_persistent_goal(
        &self,
        goal_id: impl Into<String>,
        statement: impl Into<String>,
        max_iterations: u32,
        now_ms: u64,
    ) -> std::io::Result<crate::activity_snapshot::GoalSummary> {
        let goal_id_str = goal_id.into();
        let statement_str = statement.into();
        let summary = if let Some(ref ledger) = self.goal_ledger {
            ledger
                .register_goal(
                    goal_id_str,
                    self.run_id.clone(),
                    statement_str,
                    max_iterations,
                    now_ms,
                )?
                .to_summary()
        } else {
            crate::activity_snapshot::GoalSummary {
                goal_id: goal_id_str,
                statement: statement_str,
                iteration_count: 0,
                max_iterations,
                status: "active".to_owned(),
                latest_verdict: None,
                verdict_history: Vec::new(),
            }
        };
        self.upsert_goal(summary.clone(), now_ms);
        Ok(summary)
    }

    /// Records a judge verdict for `goal_id`, persisting the updated iteration count and verdict history
    /// to [`crate::goal_persistence::DurableGoalLedger`] and refreshing `AgentActivitySnapshot.goals` (`L72.E.4`).
    ///
    /// # Errors
    /// Returns an [`std::io::Error`] if `goal_id` is unknown or if flushing the ledger fails.
    pub fn record_goal_verdict(
        &self,
        goal_id: &str,
        status: impl Into<String>,
        met: bool,
        reason: impl Into<String>,
        now_ms: u64,
    ) -> std::io::Result<crate::activity_snapshot::GoalSummary> {
        if let Some(ref ledger) = self.goal_ledger {
            let rec = ledger.record_verdict(goal_id, status, met, reason, now_ms)?;
            let summary = rec.to_summary();
            self.upsert_goal(summary.clone(), now_ms);
            return Ok(summary);
        }
        let status_str = status.into();
        let reason_str = reason.into();
        let updated = {
            let mut guard = match self.goals.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let existing = guard
                .iter_mut()
                .find(|g| g.goal_id == goal_id)
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("goal '{goal_id}' not found"),
                    )
                })?;
            existing.iteration_count = existing.iteration_count.saturating_add(1);
            let verdict = crate::goal_persistence::GoalJudgeVerdict {
                iteration: existing.iteration_count,
                status: status_str.clone(),
                met,
                reason: reason_str.clone(),
                evaluated_at_ms: now_ms,
            };
            existing.verdict_history.push(verdict);
            existing.latest_verdict = Some(format!(
                "[iter {} {}] {}",
                existing.iteration_count, status_str, reason_str
            ));
            existing.status = if met {
                "satisfied".to_owned()
            } else if existing.iteration_count >= existing.max_iterations {
                "exhausted".to_owned()
            } else {
                "active".to_owned()
            };
            let cloned = existing.clone();
            drop(guard);
            cloned
        };
        let _snap = self.refresh_activity_snapshot(now_ms);
        Ok(updated)
    }

    /// Registers an interactive user question (`qst_<hex>`), populates `AgentActivitySnapshot.open_questions`,
    /// and parks the turn waiting on `AsyncHandle::Question(question_id)` when `park_turn` is `true` (`L72.E.6`).
    pub fn register_open_question(
        &self,
        question: impl Into<String>,
        options: Vec<String>,
        allow_multiple: bool,
        context_why: Option<String>,
        park_turn: bool,
        now_ms: u64,
    ) -> crate::durable::QuestionId {
        let (req, _rx) = self
            .question_broker
            .request_question(crate::tools::AskQuestionArgs {
                question: question.into(),
                options,
                allow_multiple,
                context_why,
                questions: Vec::new(),
            });
        let qid = match crate::durable::QuestionId::parse(&req.question_id) {
            Ok(qid) => qid,
            Err(err) => {
                tracing::error!(
                    error = %err,
                    raw_question_id = %req.question_id,
                    "question broker minted an id that does not round-trip through QuestionId::parse; using fallback sequence"
                );
                crate::durable::QuestionId::from_seq(QUESTION_ID_ROUNDTRIP_FALLBACK_SEQ)
            }
        };
        let summary = crate::activity_snapshot::OpenQuestionSummary {
            question_id: qid,
            question: req.question,
            options: req.options,
            allow_multiple: req.allow_multiple,
            context_why: req.context_why,
            asked_at_ms: now_ms,
        };
        {
            let mut guard = match self.open_questions.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.push(summary);
        }
        if park_turn {
            self.set_parked_turn(
                Some(crate::activity_snapshot::ParkedTurnSummary {
                    run_id: self.run_id.clone(),
                    parked_since_ms: now_ms,
                    wake_policy: crate::tools::schedule::WakePolicy::Any,
                    awaited_handles: Arc::from([AsyncHandle::Question(qid)]),
                }),
                now_ms,
            );
        } else {
            let _snap = self.refresh_activity_snapshot(now_ms);
        }
        qid
    }

    /// Answers a pending user question (`qst_<hex>`), depositing [`AgentInboxMessage::UserQuestionResolved`]
    /// into [`crate::log_ring::RunInboxSlot`], immediately waking any `Parked` turn waiting on `question_id`,
    /// and removing it from `AgentActivitySnapshot.open_questions` (`L72.E.6`).
    ///
    /// # Errors
    /// Returns an error if `question_id` is not found in `open_questions`.
    pub fn answer_open_question(
        &self,
        question_id: crate::durable::QuestionId,
        selected_options: Vec<String>,
        write_in_text: Option<String>,
        skipped: bool,
        now_ms: u64,
    ) -> Result<DurableMsgId, String> {
        {
            let mut guard = match self.open_questions.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let before = guard.len();
            guard.retain(|q| q.question_id != question_id);
            if guard.len() == before {
                return Err(format!("open question '{question_id}' not found"));
            }
        }
        let msg_id = self.inbox.deliver_question_resolved(
            &self.run_id,
            question_id,
            selected_options,
            write_in_text,
            skipped,
            now_ms,
        );
        if self.inbox.is_run_idle_awaiting(&self.run_id) {
            let _snap = self.refresh_activity_snapshot(now_ms);
        } else {
            self.set_parked_turn(None, now_ms);
        }
        Ok(msg_id)
    }

    /// Registers a pending host OS / UI intent (`int_<hex>`), populates `AgentActivitySnapshot.pending_intents`,
    /// and optionally parks the turn waiting on `AsyncHandle::Intent(intent_id)` (`L72.E.6`).
    pub fn register_host_intent(
        &self,
        intent_kind: impl Into<String>,
        target_uri_or_action: impl Into<String>,
        park_turn: bool,
        now_ms: u64,
    ) -> crate::durable::IntentId {
        let intent_id = crate::durable::IntentId::random_hex16();
        let summary = crate::activity_snapshot::PendingIntentSummary {
            intent_id,
            intent_kind: intent_kind.into(),
            target_uri_or_action: target_uri_or_action.into(),
            requested_at_ms: now_ms,
        };
        {
            let mut guard = match self.pending_intents.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.push(summary);
        }
        if park_turn {
            self.inbox
                .set_idle_awaiting(crate::inbox::IdleAwaitingInbox {
                    run_id: self.run_id.clone(),
                    pending_task_ids: Vec::new(),
                    armed_timer_ids: Vec::new(),
                    pending_handles: crate::tools::schedule::NonEmptyVec::singleton(
                        AsyncHandle::Intent(intent_id),
                    ),
                    wake_policy: crate::tools::schedule::WakePolicy::Any,
                    next_check_in_at_ms: now_ms
                        .saturating_add(crate::tools::schedule::manage::MAX_UNSUPERVISED_PARK_MS),
                    radix_kv_snapshot_id: None,
                    entered_idle_at_ms: now_ms,
                });
            self.set_parked_turn(
                Some(crate::activity_snapshot::ParkedTurnSummary {
                    run_id: self.run_id.clone(),
                    parked_since_ms: now_ms,
                    wake_policy: crate::tools::schedule::WakePolicy::Any,
                    awaited_handles: Arc::from([AsyncHandle::Intent(intent_id)]),
                }),
                now_ms,
            );
        } else {
            let _snap = self.refresh_activity_snapshot(now_ms);
        }
        intent_id
    }

    /// Resolves a pending host intent (`int_<hex>`), depositing [`AgentInboxMessage::IntentResultReceived`]
    /// into [`crate::log_ring::RunInboxSlot`] and immediately waking any `Parked` turn waiting on `intent_id` (`L72.E.6`).
    ///
    /// # Errors
    /// Returns an error if `intent_id` is not found in `pending_intents`.
    pub fn resolve_host_intent(
        &self,
        intent_id: crate::durable::IntentId,
        resolved_handler: impl Into<String>,
        result_payload: impl Into<String>,
        cancelled: bool,
        now_ms: u64,
    ) -> Result<DurableMsgId, String> {
        {
            let mut guard = match self.pending_intents.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let before = guard.len();
            guard.retain(|i| i.intent_id != intent_id);
            if guard.len() == before {
                return Err(format!("pending intent '{intent_id}' not found"));
            }
        }
        let msg_id = self.inbox.deliver_intent_result(
            &self.run_id,
            intent_id,
            resolved_handler,
            result_payload,
            cancelled,
            now_ms,
        );
        if self.inbox.is_run_idle_awaiting(&self.run_id) {
            let _snap = self.refresh_activity_snapshot(now_ms);
        } else {
            self.set_parked_turn(None, now_ms);
        }
        Ok(msg_id)
    }

    /// Creates a [`crate::task_lease::RunScopeGuard`] that sweeps and cancels this run's entire child tree on drop (`L72.B.6`).
    pub fn run_scope_guard(&self) -> crate::task_lease::RunScopeGuard {
        crate::task_lease::RunScopeGuard::new(
            self.runtime.clone(),
            Some(self.timer_wheel.clone()),
            self.run_id.clone(),
        )
    }

    /// Returns the latest immutable [`crate::activity_snapshot::AgentActivitySnapshot`] in $O(1)$
    /// with **0 locks on the active slot and 0 heap allocations** (`L72.E.1`).
    #[must_use]
    pub fn activity_snapshot(&self) -> Arc<crate::activity_snapshot::AgentActivitySnapshot> {
        self.activity_snapshot_store.load_full()
    }

    /// Returns a reference to the underlying [`crate::activity_snapshot::ArcSwap`] (`L72.E.1`).
    #[must_use]
    pub const fn activity_snapshot_swap(
        &self,
    ) -> &Arc<crate::activity_snapshot::ArcSwap<crate::activity_snapshot::AgentActivitySnapshot>>
    {
        &self.activity_snapshot_store
    }

    /// Materializes and atomically publishes a fresh [`crate::activity_snapshot::AgentActivitySnapshot`]
    /// across tasks, subagents, timers, goals, open questions, pending intents, and parked turns (`L72.E.1`, `L72.E.6`).
    pub fn refresh_activity_snapshot(
        &self,
        now_ms: u64,
    ) -> Arc<crate::activity_snapshot::AgentActivitySnapshot> {
        let subagents = self.subagent_supervisor.list_summaries(now_ms);
        let mut tasks: Vec<crate::tools::schedule::TaskSummary> = self
            .runtime
            .list_tasks()
            .iter()
            .map(crate::tools::schedule::TaskSummary::from_record)
            .collect();
        for task in &mut tasks {
            task.elapsed_ms = now_ms.saturating_sub(task.started_at_unix_ms);
            task.active_nested_tool = self.runtime.get_active_nested_tool(task.task_id);
            let (ram_bytes, ram_cls) = self.runtime.get_ram_metrics(task.task_id);
            task.ram_used_bytes = ram_bytes;
            task.ram_budget_class = ram_cls;
            task.child_subagent_runs = subagents
                .iter()
                .filter(|s| s.parent_task_id == Some(task.task_id))
                .cloned()
                .collect();
        }
        let timers: Vec<crate::activity_snapshot::TimerSummary> = self
            .timer_wheel
            .list_timers()
            .into_iter()
            .map(|rec| {
                let timer_id = match crate::tools::schedule::TimerId::parse(&rec.timer_id) {
                    Ok(id) => id,
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            raw_timer_id = %rec.timer_id,
                            "timer record id is not a canonical TimerId; deriving a synthetic handle for the activity snapshot"
                        );
                        let mut hash_bytes = [0u8; 8];
                        for chunk in rec.timer_id.as_bytes().chunks(hash_bytes.len()) {
                            for (slot, b) in hash_bytes.iter_mut().zip(chunk) {
                                *slot ^= *b;
                            }
                        }
                        crate::tools::schedule::TimerId::from_seq(u64::from_le_bytes(hash_bytes))
                    }
                };
                let state = match rec.state {
                    crate::durable::DurableTimerState::Armed => "armed",
                    crate::durable::DurableTimerState::Fired { .. } => "fired",
                    crate::durable::DurableTimerState::Disarmed { .. } => "disarmed",
                }
                .to_owned();
                let is_armed = rec.state == crate::durable::DurableTimerState::Armed;
                let payload_kind = match rec.payload() {
                    crate::tools::schedule::ScheduledPayload::PythonScript { .. }
                    | crate::tools::schedule::ScheduledPayload::WorkspaceScript { .. } => {
                        "PythonScript"
                    }
                    crate::tools::schedule::ScheduledPayload::AgentWakeupPrompt { .. } => "Prompt",
                };
                let desc = if rec.prompt.is_empty() {
                    match rec.payload() {
                        crate::tools::schedule::ScheduledPayload::PythonScript {
                            code,
                            description,
                        } => {
                            description.unwrap_or_else(|| code.chars().take(80).collect::<String>())
                        }
                        crate::tools::schedule::ScheduledPayload::WorkspaceScript { request } => {
                            format!("{}:{}", request.root_id, request.rel_path)
                        }
                        crate::tools::schedule::ScheduledPayload::AgentWakeupPrompt { prompt } => {
                            prompt
                        }
                    }
                } else {
                    rec.prompt.clone()
                };
                let is_enabled = self
                    .timer_wheel
                    .is_scheduled_task_enabled(&rec.timer_id)
                    .unwrap_or(is_armed);
                crate::activity_snapshot::TimerSummary {
                    timer_id,
                    owner_run_id: rec.owner_run_id,
                    prompt: rec.prompt,
                    state,
                    fire_at_unix_ms: rec.fire_at_unix_ms,
                    repeat_interval_ms: rec.repeat_interval_ms,
                    cron_expr: None,
                    schedule_spec: rec.repeat_interval_ms.map(|ms| format!("every {ms}ms")),
                    payload_kind: payload_kind.to_owned(),
                    description: desc,
                    next_fire_at_unix_ms: rec.fire_at_unix_ms,
                    last_fired_at_unix_ms: match rec.state {
                        crate::durable::DurableTimerState::Fired { fired_at_ms } => {
                            Some(fired_at_ms)
                        }
                        _ => None,
                    },
                    iterations_remaining: None,
                    enabled: is_enabled,
                    os_alarm_registered: is_armed && is_enabled,
                }
            })
            .collect();
        let goals = match self.goals.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        };
        let open_questions = match self.open_questions.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        };
        let pending_intents = match self.pending_intents.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        };
        let parked = {
            let explicit = match self.parked_turn.lock() {
                Ok(g) => g.clone(),
                Err(p) => p.into_inner().clone(),
            };
            explicit.or_else(|| {
                self.inbox.idle_state(&self.run_id).map(|idle| {
                    crate::activity_snapshot::ParkedTurnSummary {
                        run_id: idle.run_id,
                        parked_since_ms: idle.entered_idle_at_ms,
                        wake_policy: idle.wake_policy,
                        awaited_handles: Arc::from(idle.pending_handles.as_slice().to_vec()),
                    }
                })
            })
        };
        let next_seq = self.activity_snapshot_store.version();
        let snap = Arc::new(crate::activity_snapshot::AgentActivitySnapshot {
            sequence: next_seq,
            captured_at_ms: now_ms,
            tasks: Arc::from(tasks),
            subagents: Arc::from(subagents),
            timers: Arc::from(timers),
            goals: Arc::from(goals),
            open_questions: Arc::from(open_questions),
            pending_intents: Arc::from(pending_intents),
            parked,
        });
        self.activity_snapshot_store.store(Arc::clone(&snap));
        snap
    }

    /// Registers or updates a `/goal` summary and immediately publishes a fresh [`crate::activity_snapshot::AgentActivitySnapshot`] (`L72.E.1`).
    pub fn upsert_goal(&self, goal: crate::activity_snapshot::GoalSummary, now_ms: u64) {
        {
            let mut guard = match self.goals.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if let Some(existing) = guard.iter_mut().find(|g| g.goal_id == goal.goal_id) {
                *existing = goal;
            } else {
                guard.push(goal);
            }
        }
        let _snap = self.refresh_activity_snapshot(now_ms);
    }

    /// Sets or clears the parked turn wake-set summary and immediately publishes a fresh [`crate::activity_snapshot::AgentActivitySnapshot`] (`L72.E.1`).
    pub fn set_parked_turn(
        &self,
        parked: Option<crate::activity_snapshot::ParkedTurnSummary>,
        now_ms: u64,
    ) {
        {
            let mut guard = match self.parked_turn.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *guard = parked;
        }
        let _snap = self.refresh_activity_snapshot(now_ms);
    }

    /// Attaches an [`crate::backend::InferenceBackend`] to `subagent_supervisor` (`L75.D.2`).
    ///
    /// Spawned subagents run child [`crate::agent_loop::AgentLoop`] futures on
    /// [`crate::ownership::TaskOwnershipTree::spawn_owned`].
    pub fn set_backend(&self, backend: Arc<dyn crate::backend::InferenceBackend>) {
        self.advisor_tracker.set_backend(Arc::clone(&backend));
        self.subagent_supervisor.set_backend(backend);
    }

    /// Releases any attached [`crate::backend::InferenceBackend`] from `advisor_tracker` and `subagent_supervisor`.
    pub fn clear_backend(&self) {
        self.advisor_tracker.clear_backend();
        self.subagent_supervisor.clear_backend();
    }

    /// Builder helper attaching an [`crate::backend::InferenceBackend`] (`L75.D.2`).
    #[must_use]
    pub fn with_backend(self, backend: Arc<dyn crate::backend::InferenceBackend>) -> Self {
        self.set_backend(backend);
        self
    }

    /// Spawns a subagent under `self.run_id` with a fresh `sub_<16-hex>` [`crate::durable::SubagentRunId`].
    ///
    /// Registers it in `AsyncToolRuntime` + `DurableOrchestrator` + `SubagentSupervisor` sharing a
    /// dedicated 64 KiB [`crate::log_ring::LogRingBuffer`], and refreshes [`crate::activity_snapshot::AgentActivitySnapshot`] (`L72.E.5`, `L75.D.2`).
    pub fn spawn_subagent(
        &self,
        role: impl Into<String>,
        model_tier: impl Into<String>,
        max_steps: u32,
        started_at_ms: u64,
    ) -> (
        crate::durable::AsyncTaskId,
        crate::durable::SubagentRunId,
        crate::subagent::CancellationToken,
        String,
    ) {
        let role_str = role.into();
        let (task_id, sub_id, tok, identity_prompt) = self.subagent_supervisor.spawn_subagent(
            &self.runtime,
            crate::subagent::SubagentSpawnRequest {
                parent_run_id: self.run_id.clone(),
                prompt: role_str.clone(),
                role: role_str,
                model_tier: crate::subagent::ResolvedModelId::new(model_tier),
                max_steps,
                parent_task_id: None,
                started_at_ms,
            },
        );
        let _snap = self.refresh_activity_snapshot(started_at_ms);
        (task_id, sub_id, tok, identity_prompt)
    }

    /// Cascades cancellation from `parent_run_id` to all child and descendant subagents and tasks,
    /// then publishes a refreshed [`crate::activity_snapshot::AgentActivitySnapshot`] (`L72.E.5`).
    #[must_use]
    pub fn cancel_parent_run(
        &self,
        parent_run_id: &str,
        now_ms: u64,
    ) -> Vec<SubagentCompletedEvent> {
        let events = self.subagent_supervisor.cancel_children_of(parent_run_id);
        for ev in &events {
            let _cancelled = self.runtime.cancel_task(&ev.subagent_id, now_ms);
        }
        let _swept = self
            .runtime
            .sweep_run_tree(Some(&self.timer_wheel), parent_run_id, now_ms);
        let _snap = self.refresh_activity_snapshot(now_ms);
        events
    }

    /// Cancels, stops, or unregisters any live background activity handle (`task_<hex>`, `sub_<hex>`,
    /// `tmr_<hex>`, `qst_<hex>`, `int_<hex>`, or `"parked"` / `run_id`) and immediately publishes a
    /// refreshed [`crate::activity_snapshot::AgentActivitySnapshot`] (`L72.E.3`).
    ///
    /// # Errors
    /// Returns an error string if `handle_id` is malformed.
    pub fn cancel_activity_handle(&self, handle_id: &str, now_ms: u64) -> Result<bool, String> {
        let trimmed = handle_id.trim();
        let cancelled = if trimmed == "parked" || trimmed == self.run_id.as_str() {
            let had_explicit = {
                let mut guard = match self.parked_turn.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                guard.take().is_some()
            };
            let had_idle = self.inbox.clear_idle_awaiting(&self.run_id);
            had_explicit || had_idle
        } else if trimmed.starts_with(crate::tools::schedule::TASK_ID_PREFIX) {
            self.runtime.cancel_task(trimmed, now_ms)
        } else if trimmed.starts_with(crate::tools::schedule::SUBAGENT_ID_PREFIX) {
            let sub_cancelled = self.subagent_supervisor.cancel(trimmed);
            let runtime_cancelled = self.runtime.cancel_task(trimmed, now_ms);
            sub_cancelled || runtime_cancelled
        } else if trimmed.starts_with(crate::tools::schedule::TIMER_ID_PREFIX) {
            self.timer_wheel.cancel_timer(trimmed, now_ms)
        } else if trimmed.starts_with(crate::tools::schedule::QUESTION_ID_PREFIX) {
            let qid = crate::durable::QuestionId::parse(trimmed)
                .map_err(|e| format!("invalid question handle '{trimmed}': {e}"))?;
            match self.answer_open_question(qid, Vec::new(), None, true, now_ms) {
                Ok(_receipt) => true,
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        handle = trimmed,
                        "open question could not be cancelled from the activity panel"
                    );
                    false
                }
            }
        } else if trimmed.starts_with(crate::tools::schedule::INTENT_ID_PREFIX) {
            let iid = crate::durable::IntentId::parse(trimmed)
                .map_err(|e| format!("invalid intent handle '{trimmed}': {e}"))?;
            match self.resolve_host_intent(
                iid,
                "ActivityPanelCancel",
                "cancelled".to_owned(),
                true,
                now_ms,
            ) {
                Ok(_receipt) => true,
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        handle = trimmed,
                        "pending intent could not be cancelled from the activity panel"
                    );
                    false
                }
            }
        } else {
            return Err(format!("unrecognized activity handle '{trimmed}'"));
        };
        let _snap = self.refresh_activity_snapshot(now_ms);
        Ok(cancelled)
    }
}

/// Reason a background handle was cancelled (`L72.B.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancellationReason {
    /// Explicitly cancelled via `manage_tasks(cancel)` or `cancel_timer`.
    ExplicitCancel,
    /// The background future was dropped or panicked before calling `TerminalDeliveryGuard::complete`.
    FutureDroppedOrCancelled,
    /// Parent run aborted and cascaded cancellation.
    ParentAborted,
    /// Supervisor lease expired without heartbeat renewal.
    LeaseExpired,
}

mod delivery_guard_tail;
pub use delivery_guard_tail::{
    DeliveredReceipt, TerminalDeliveryGuard, TerminalOutcome, build_terminal_inbox_message,
};
