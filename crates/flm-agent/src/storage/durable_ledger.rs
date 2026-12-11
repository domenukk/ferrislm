#![forbid(unsafe_code)]
//! `DurableLedgerStore` trait and `DurableLedgerSnapshot` for transactional persistence (`L72.D.1`).
//!
//! Persists `async_tasks`, `scheduled_timers`, `open_questions`, `pending_intents`, `active_subscriptions`,
//! `inbox_log`, and `gen_checkpoints`.

use std::{collections::BTreeMap, sync::atomic::Ordering};

use serde::{Deserialize, Serialize};

use crate::durable::{
    AsyncTaskId, DurableAsyncTaskRecord, DurableGenerationCheckpoint, DurableInboxEntry,
    DurableMsgId, DurableOrchestrator, DurableTimerRecord, DurableTimerState,
};

/// Durable record of an interactive question awaiting user or parent answer (`L72.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DurableOpenQuestionRecord {
    /// Question identifier (`qst_0001` or `q_0001`).
    pub question_id: String,
    /// Owning agent run identifier.
    pub owner_run_id: String,
    /// Question prompt displayed to the user or parent agent.
    pub prompt: String,
    /// Optional structured options.
    pub options: Vec<String>,
    /// Unix timestamp in milliseconds when the question was opened.
    pub created_at_ms: u64,
}

/// Durable record of a pending tool or permission intent (`L72.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DurablePendingIntentRecord {
    /// Intent identifier (`int_0001`).
    pub intent_id: String,
    /// Owning agent run identifier.
    pub owner_run_id: String,
    /// Tool name requesting permission or execution.
    pub tool_name: String,
    /// Serialized JSON arguments.
    pub args_json: String,
    /// Unix timestamp in milliseconds when the intent was registered.
    pub created_at_ms: u64,
}

/// Durable record of an active event/topic subscription (`L72.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DurableSubscriptionRecord {
    /// Subscription identifier (`evt_0001`).
    pub subscription_id: String,
    /// Subscriber agent run identifier.
    pub subscriber_run_id: String,
    /// Subscribed topic or source channel name.
    pub topic: String,
    /// Unix timestamp in milliseconds when subscribed.
    pub created_at_ms: u64,
}

/// Complete serializable snapshot of the `DurableOrchestrator` ledgers (`L72.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DurableLedgerSnapshot {
    /// Transactional two-phase commit inbox log (`msg_id -> DurableInboxEntry`).
    pub inbox_log: BTreeMap<DurableMsgId, DurableInboxEntry>,
    /// Durable async task ledger (`task_id -> DurableAsyncTaskRecord`, including `AsyncTaskKind::Subagent`).
    pub async_tasks: BTreeMap<AsyncTaskId, DurableAsyncTaskRecord>,
    /// Durable scheduled timers (`timer_id -> DurableTimerRecord`).
    pub scheduled_timers: BTreeMap<String, DurableTimerRecord>,
    /// Fine-grained generation checkpoints (`run_id -> DurableGenerationCheckpoint`).
    pub gen_checkpoints: BTreeMap<String, DurableGenerationCheckpoint>,
    /// Open interactive questions (`question_id -> DurableOpenQuestionRecord`).
    pub open_questions: BTreeMap<String, DurableOpenQuestionRecord>,
    /// Pending approval/tool intents (`intent_id -> DurablePendingIntentRecord`).
    pub pending_intents: BTreeMap<String, DurablePendingIntentRecord>,
    /// Active event subscriptions (`subscription_id -> DurableSubscriptionRecord`).
    pub active_subscriptions: BTreeMap<String, DurableSubscriptionRecord>,
    /// Monotonic inbox sequence counter.
    pub next_msg_seq: u64,
}

/// Storage backend trait for transactional persistence of [`DurableLedgerSnapshot`],
/// `TABLE_ASYNC_TASKS`, and `TABLE_SCHEDULED_TIMERS` across `RedbTrajectoryStore` and
/// Web OPFS/IndexedDB (`L72.D.1`).
pub trait DurableLedgerStore: Send + Sync + std::fmt::Debug {
    /// Atomically commits the full [`DurableLedgerSnapshot`] on a turn/park boundary.
    ///
    /// # Errors
    /// Returns an error string if serialization or the underlying storage transaction fails.
    fn save_ledger_snapshot(&self, snapshot: &DurableLedgerSnapshot) -> Result<(), String>;

    /// Loads the most recently committed [`DurableLedgerSnapshot`], if present.
    ///
    /// # Errors
    /// Returns an error string if reading or deserializing the ledger fails.
    fn load_ledger_snapshot(&self) -> Result<Option<DurableLedgerSnapshot>, String>;

    /// Upserts a single [`DurableAsyncTaskRecord`] in `TABLE_ASYNC_TASKS`.
    ///
    /// # Errors
    /// Returns an error string if the storage write fails.
    fn upsert_async_task(&self, task: &DurableAsyncTaskRecord) -> Result<(), String>;

    /// Upserts a single [`DurableTimerRecord`] in `TABLE_SCHEDULED_TIMERS`.
    ///
    /// # Errors
    /// Returns an error string if the storage write fails.
    fn upsert_scheduled_timer(&self, timer: &DurableTimerRecord) -> Result<(), String>;

    /// Removes a scheduled timer from `TABLE_SCHEDULED_TIMERS`.
    ///
    /// # Errors
    /// Returns an error string if the storage write fails.
    fn remove_scheduled_timer(&self, timer_id: &str) -> Result<(), String>;

    /// Loads all [`DurableTimerRecord`] entries from `TABLE_SCHEDULED_TIMERS`.
    ///
    /// # Errors
    /// Returns an error string if reading or deserializing the table fails.
    fn load_scheduled_timers(&self) -> Result<BTreeMap<String, DurableTimerRecord>, String>;
}

impl DurableOrchestrator {
    /// Records an open interactive question in the durable ledger (`L72.D.1`).
    pub fn record_open_question(&mut self, question: DurableOpenQuestionRecord) {
        self.open_questions
            .insert(question.question_id.clone(), question);
    }

    /// Resolves and removes an open interactive question from the durable ledger (`L72.D.1`).
    pub fn resolve_open_question(
        &mut self,
        question_id: &str,
    ) -> Option<DurableOpenQuestionRecord> {
        self.open_questions.remove(question_id)
    }

    /// Records a pending permission or tool intent in the durable ledger (`L72.D.1`).
    pub fn record_pending_intent(&mut self, intent: DurablePendingIntentRecord) {
        self.pending_intents
            .insert(intent.intent_id.clone(), intent);
    }

    /// Resolves and removes a pending permission or tool intent from the durable ledger (`L72.D.1`).
    pub fn resolve_pending_intent(
        &mut self,
        intent_id: &str,
    ) -> Option<DurablePendingIntentRecord> {
        self.pending_intents.remove(intent_id)
    }

    /// Records an active event subscription in the durable ledger (`L72.D.1`).
    pub fn record_subscription(&mut self, subscription: DurableSubscriptionRecord) {
        self.active_subscriptions
            .insert(subscription.subscription_id.clone(), subscription);
    }

    /// Removes an active event subscription from the durable ledger (`L72.D.1`).
    pub fn remove_subscription(
        &mut self,
        subscription_id: &str,
    ) -> Option<DurableSubscriptionRecord> {
        self.active_subscriptions.remove(subscription_id)
    }

    /// Returns a read-only view of all durable inbox entries (`L72.D.1`).
    #[must_use]
    pub const fn inbox_entries(&self) -> &BTreeMap<DurableMsgId, DurableInboxEntry> {
        &self.inbox_log
    }

    /// Returns a read-only view of all durable async task records (`L72.D.1`).
    #[must_use]
    pub const fn async_task_records(&self) -> &BTreeMap<AsyncTaskId, DurableAsyncTaskRecord> {
        &self.async_tasks
    }

    /// Returns a read-only view of all durable scheduled timer records (`L72.D.1`).
    #[must_use]
    pub const fn timer_records(&self) -> &BTreeMap<String, DurableTimerRecord> {
        &self.timers
    }

    /// Returns a read-only view of all open interactive questions (`L72.D.1`).
    #[must_use]
    pub const fn open_question_records(&self) -> &BTreeMap<String, DurableOpenQuestionRecord> {
        &self.open_questions
    }

    /// Returns a read-only view of all pending approval/tool intents (`L72.D.1`).
    #[must_use]
    pub const fn pending_intent_records(&self) -> &BTreeMap<String, DurablePendingIntentRecord> {
        &self.pending_intents
    }

    /// Returns a read-only view of all active subscriptions (`L72.D.1`).
    #[must_use]
    pub const fn active_subscription_records(
        &self,
    ) -> &BTreeMap<String, DurableSubscriptionRecord> {
        &self.active_subscriptions
    }

    /// Exports a complete serializable [`DurableLedgerSnapshot`] of all ledgers (`L72.D.1`).
    #[must_use]
    pub fn export_ledger_snapshot(&self) -> DurableLedgerSnapshot {
        DurableLedgerSnapshot {
            inbox_log: self.inbox_log.clone(),
            async_tasks: self.async_tasks.clone(),
            scheduled_timers: self.timers.clone(),
            gen_checkpoints: self.gen_checkpoints.clone(),
            open_questions: self.open_questions.clone(),
            pending_intents: self.pending_intents.clone(),
            active_subscriptions: self.active_subscriptions.clone(),
            next_msg_seq: self.next_msg_seq,
        }
    }

    /// Restores all orchestrator ledgers from a committed [`DurableLedgerSnapshot`] (`L72.D.1`).
    pub fn restore_ledger_snapshot(&mut self, snapshot: DurableLedgerSnapshot) {
        self.inbox_log = snapshot.inbox_log;
        self.async_tasks = snapshot.async_tasks;
        self.log_buffers.clear();
        for (task_id, record) in &self.async_tasks {
            let ring = std::sync::Arc::new(crate::log_ring::LogRingBuffer::new());
            if !record.live_output_tail.is_empty() {
                ring.append(&record.live_output_tail);
            }
            self.log_buffers.insert(*task_id, ring);
        }
        self.timers = snapshot.scheduled_timers;
        let armed_count = self
            .timers
            .values()
            .filter(|t| t.state == DurableTimerState::Armed)
            .count();
        self.armed_timers_count
            .store(armed_count, Ordering::Release);
        self.gen_checkpoints = snapshot.gen_checkpoints;
        self.open_questions = snapshot.open_questions;
        self.pending_intents = snapshot.pending_intents;
        self.active_subscriptions = snapshot.active_subscriptions;
        self.next_msg_seq = snapshot.next_msg_seq;
    }

    /// Commits the current orchestrator ledgers transactionally to a [`DurableLedgerStore`] (`L72.D.1`).
    ///
    /// # Errors
    /// Returns an error string if the ledger store fails to persist the snapshot.
    pub fn commit_to_ledger_store(&self, store: &dyn DurableLedgerStore) -> Result<(), String> {
        let snapshot = self.export_ledger_snapshot();
        store.save_ledger_snapshot(&snapshot)
    }

    /// Loads and restores the orchestrator ledgers from a [`DurableLedgerStore`] (`L72.D.1`).
    ///
    /// # Errors
    /// Returns an error string if reading from the ledger store fails.
    pub fn load_from_ledger_store(
        &mut self,
        store: &dyn DurableLedgerStore,
    ) -> Result<bool, String> {
        if let Some(snapshot) = store.load_ledger_snapshot()? {
            self.restore_ledger_snapshot(snapshot);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use crate::{
        durable::{ASYNC_HANDLE_SCHEMA_PATTERN, AsyncHandle, AsyncTaskId, HandleError, TimerId},
        inbox::{AgentInbox, AsyncToolRuntime},
        tool::{Tool, ToolError},
        tools::{ManageTasksTool, ScheduleTool, TimerWheelService},
    };

    #[test]
    fn test_malformed_and_foreign_prefixed_handles_rejected() {
        let invalid = [
            "",
            "0001",
            "foo_0001",
            "run_0001",
            "task_",
            "task_0123456789abcdef0",
            "task_ABCD",
            "task_zzzz",
            "tmr_bad-char",
        ];
        for bad in invalid {
            let err = AsyncHandle::from_str(bad).expect_err("must reject bad handle");
            assert!(matches!(err, HandleError::MalformedHandle { .. }));
        }
        assert!(AsyncTaskId::from_str("0001").is_err());
        assert!(TimerId::from_str("deadbeef").is_err());
        assert!(AsyncTaskId::from_str("sub_0001").is_err());
        assert!(TimerId::from_str("task_0001").is_err());
    }

    #[test]
    fn test_single_pattern_json_schema() {
        let schema = schemars::schema_for!(AsyncHandle);
        let value = serde_json::to_value(&schema).expect("serialize schema");
        assert_eq!(value.get("type").and_then(|v| v.as_str()), Some("string"));
        assert_eq!(
            value.get("pattern").and_then(|v| v.as_str()),
            Some(ASYNC_HANDLE_SCHEMA_PATTERN)
        );
        assert!(value.get("oneOf").is_none());
        assert!(value.get("anyOf").is_none());
    }

    #[tokio::test]
    async fn test_direct_async_handle_dispatch_in_manage_tasks() {
        let inbox = AgentInbox::default();
        let runtime = AsyncToolRuntime::new(inbox.clone());
        let wheel = TimerWheelService::new(inbox);
        let schedule_tool = ScheduleTool::new("run_test", wheel.clone());
        let manage_tool = ManageTasksTool::new(runtime, wheel);

        let scheduled = schedule_tool
            .execute(&serde_json::json!({
                "prompt": "Direct handle check",
                "delay_seconds": 10
            }))
            .await
            .expect("schedule timer");
        let timer_id = scheduled
            .get("timer_id")
            .and_then(|v| v.as_str())
            .expect("timer_id string");

        let status = manage_tool
            .execute(&serde_json::json!({
                "action": "status",
                "id": timer_id
            }))
            .await
            .expect("direct timer status");
        assert_eq!(status.get("kind").and_then(|v| v.as_str()), Some("timer"));
        assert_eq!(status.get("id").and_then(|v| v.as_str()), Some(timer_id));

        let bad_err = manage_tool
            .execute(&serde_json::json!({
                "action": "status",
                "id": "bad_0001"
            }))
            .await
            .expect_err("foreign prefix must fail");
        assert!(matches!(bad_err, ToolError::InvalidArgs { .. }));
    }
}
