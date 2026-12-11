#![forbid(unsafe_code)]
//! Durable agent execution, transactional inbox/outbox, async task ledger, and crash recovery.
//!
//! Provides `DurableInboxJournal`, `DurableAsyncTaskLedger`, `DurableGenerationCheckpoint`, and
//! `DurableTimerLedger` so restarting at any arbitrary millisecond loses zero state or messages.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    names::{TOOL_NAME_FILE_WRITE, TOOL_NAME_HTTP_FETCH},
    tools::{HttpMethod, TOOL_NAME_HTTP_REQUEST, TOOL_NAME_SPAWN_SUBAGENT},
};

/// Unique identifier for a durable inbox message entry.
pub type DurableMsgId = String;

pub use crate::tools::schedule::{
    ids::{
        ASYNC_HANDLE_SCHEMA_PATTERN, AsyncHandle, AsyncTaskId, COMPACT_ID_MAX_BYTES,
        COMPACT_ID_MAX_SUFFIX_BYTES, CompactId, Error as HandleError, INTENT_ID_PREFIX, IntentId,
        QUESTION_ID_PREFIX, QuestionId, SUBAGENT_ID_PREFIX, SUBSCRIPTION_ID_PREFIX, SubagentRunId,
        SubscriptionId, TASK_ID_PREFIX, TIMER_ID_PREFIX, TimerId,
    },
    manage::{AsyncTaskKind, ExternalIntentKind, NetworkTaintState},
};

/// Two-phase commit delivery state for every message in `DurableInboxJournal`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum InboxDeliveryState {
    /// Message is persisted in the journal and awaiting delivery to the recipient run.
    Pending,
    /// Message was claimed by an active turn (`turn_id`) at turn start, but the turn has not yet committed.
    /// If the app restarts before `turn_id` commits, this state automatically rolls back to `Pending`.
    ClaimedByTurn {
        /// Turn identifier that claimed this message.
        turn_id: String,
        /// Wall-clock timestamp (ms) when claimed.
        claimed_at_ms: u64,
    },
    /// Message was durably committed into the conversation transcript as part of `turn_id`.
    CommittedInTranscript {
        /// Turn identifier where this message was committed.
        turn_id: String,
        /// Wall-clock timestamp (ms) when committed.
        committed_at_ms: u64,
    },
}

/// Kind of asynchronous event or inter-agent message stored in `DurableInboxJournal`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DurableInboxPayload {
    /// Background tool call (`run_async: true` or auto-promoted after 2.5s) finished.
    AsyncToolCompleted {
        /// Tracked task identifier.
        task_id: AsyncTaskId,
        /// Canonical tool name (e.g. `"http_request"`, `"run_command"`).
        tool_name: String,
        /// Execution duration in milliseconds.
        duration_ms: u64,
        /// True if tool returned an error.
        is_error: bool,
        /// Output payload (capped via `ToolOutputBudgetGuard`).
        output_text: String,
    },
    /// Background non-idempotent tool call was interrupted by an app restart and requires agent/user review.
    AsyncToolInterrupted {
        /// Tracked task identifier.
        task_id: AsyncTaskId,
        /// Canonical tool name.
        tool_name: String,
        /// Diagnostic reason explaining why automatic retry was skipped.
        reason: String,
    },
    /// Subagent completed or sent an intermediate report to its parent.
    SubagentReport {
        /// Subagent run identifier.
        subagent_run_id: String,
        /// Role title assigned to the subagent.
        role: String,
        /// Model used by the subagent (e.g. `"edge0-8b"` or `"edge0-35b"`).
        model_id: String,
        /// True if this is the final `report_to_parent` handoff.
        is_final: bool,
        /// Report markdown content.
        content: String,
    },
    /// Peer-to-peer or parent-to-child steering message sent via `#[llm_tool] send_message`.
    PeerAgentMessage {
        /// Sender run or trajectory ID.
        sender_id: String,
        /// Sender model identifier.
        sender_model_id: String,
        /// True if this message should preemptively interrupt in-flight token generation.
        interrupt: bool,
        /// Message markdown content.
        content: String,
    },
    /// Scheduled timer expired (`#[llm_tool] schedule`).
    TimerFired {
        /// Scheduled timer identifier.
        timer_id: TimerId,
        /// Wakeup prompt instruction specified when scheduling.
        prompt: String,
        /// Originally scheduled timestamp (ms since epoch).
        scheduled_at_ms: u64,
        /// Actual firing timestamp (ms since epoch).
        fired_at_ms: u64,
        /// Exact overdue duration in milliseconds (`0` if fired on time; `> 0` if recovered on cold start).
        overdue_by_ms: u64,
    },
}

/// Durable entry stored in `DurableInboxJournal`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DurableInboxEntry {
    /// Unique monotonic message ID.
    pub msg_id: DurableMsgId,
    /// Recipient agent run ID.
    pub recipient_run_id: String,
    /// Structured event or message payload.
    pub payload: DurableInboxPayload,
    /// Two-phase commit delivery state.
    pub state: InboxDeliveryState,
    /// Creation timestamp (ms since epoch).
    pub created_at_ms: u64,
}

/// JSON argument key carrying the HTTP verb of an `http_request` / `http_fetch` call.
const ARG_HTTP_METHOD: &str = "method";

/// Idempotency classification governing how an in-flight async tool call is recovered after an app restart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolIdempotencyClass {
    /// Pure or read-only tool (`file_read`, `list_dir`, `wikipedia`, `http_request(GET)`).
    /// Safe to automatically re-execute cleanly from scratch upon restart.
    IdempotentRetryable,
    /// Workspace-mutating tool (`file_write`, mutating `shell` in `flm-box`)
    /// paired with a pre-execution `BoxVfs` Copy-on-Write snapshot ID (`pre_edit_vfs_snapshot_id`).
    /// On restart, `BoxVfs` rolls back to `pre_edit_vfs_snapshot_id` and re-executes cleanly.
    MutatingWithVfsSnapshot,
    /// Child subagent run (`spawn_subagent`). On restart, re-attaches to the child `AgentRun` in the database.
    SubagentExecution,
    /// External network/system side-effect (`http_request(POST/PUT/DELETE)` without idempotency key).
    /// Must NOT be blindly re-sent; synthesizes an `AsyncToolInterrupted` inbox notice instead.
    ExternalSideEffect,
}

impl ToolIdempotencyClass {
    /// Classifies a tool call by its name, read-only permission status, and arguments.
    ///
    /// Tool names are matched against the canonical registered constants, never string literals:
    /// the registered writer is [`TOOL_NAME_FILE_WRITE`] (`file_write`), so matching a
    /// hand-written `"write_file"` here silently demotes every workspace write out of
    /// [`Self::MutatingWithVfsSnapshot`].
    ///
    /// An unrecognised tool name is classified conservatively — [`Self::IdempotentRetryable`]
    /// only when the tool is read-only, otherwise [`Self::ExternalSideEffect`], which is never
    /// auto-replayed.
    #[must_use]
    pub fn from_tool_metadata(
        tool_name: &str,
        is_read_only: bool,
        args: &serde_json::Value,
    ) -> Self {
        match tool_name {
            TOOL_NAME_SPAWN_SUBAGENT => Self::SubagentExecution,
            TOOL_NAME_FILE_WRITE => Self::MutatingWithVfsSnapshot,
            TOOL_NAME_HTTP_REQUEST | TOOL_NAME_HTTP_FETCH => {
                let method = args
                    .get(ARG_HTTP_METHOD)
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_else(|| HttpMethod::Get.as_str());
                if method.eq_ignore_ascii_case(HttpMethod::Get.as_str())
                    || method.eq_ignore_ascii_case(HttpMethod::Head.as_str())
                {
                    Self::IdempotentRetryable
                } else {
                    Self::ExternalSideEffect
                }
            }
            _ => {
                if is_read_only {
                    Self::IdempotentRetryable
                } else {
                    Self::ExternalSideEffect
                }
            }
        }
    }
}

/// Lifecycle state of a tracked async tool execution in `DurableAsyncTaskLedger`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DurableAsyncTaskState {
    /// Task is currently running in the background.
    Running,
    /// Task completed successfully or with a tool error.
    Completed {
        /// Output text delivered to inbox.
        output_text: String,
        /// True if tool returned an error.
        is_error: bool,
        /// Completion timestamp (ms).
        completed_at_ms: u64,
    },
    /// Task was explicitly cancelled by the agent (`manage_tasks(cancel)`) or user.
    Cancelled {
        /// Cancellation timestamp (ms).
        cancelled_at_ms: u64,
    },
    /// Task was interrupted by an app restart and marked for manual review (`ExternalSideEffect`).
    InterruptedByRestart {
        /// Timestamp when interruption was recorded (ms).
        interrupted_at_ms: u64,
    },
}

/// Durable record of a background tool execution or child subagent (`L72.A.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DurableAsyncTaskRecord {
    /// Unique task identifier (`task_0001`).
    pub task_id: AsyncTaskId,
    /// Spawning agent run ID.
    pub owner_run_id: String,
    /// Canonical tool name.
    pub tool_name: String,
    /// Strongly-typed asynchronous task kind (`ToolCall`, `Subagent`, `PythonScript`, ...).
    #[serde(default)]
    pub kind: AsyncTaskKind,
    /// Serialized JSON arguments.
    pub args_json: String,
    /// Idempotency class governing crash recovery behavior.
    pub idempotency: ToolIdempotencyClass,
    /// Optional `BoxVfs` `CoW` snapshot ID recorded immediately before tool execution started.
    pub pre_edit_vfs_snapshot_id: Option<String>,
    /// Optional child subagent run ID (when `idempotency == SubagentExecution`).
    pub child_subagent_run_id: Option<String>,
    /// Live incremental tail buffer of `stdout`/`stderr` (bounded to 64 KiB) for `manage_tasks(status)`.
    pub live_output_tail: String,
    /// Current task state.
    pub state: DurableAsyncTaskState,
    /// Start timestamp (ms).
    pub started_at_ms: u64,
    /// Optional workspace context under which the asynchronous task runs (`L73.A.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_context: Option<crate::sandbox::WorkspaceContext>,
}

impl DurableAsyncTaskRecord {
    /// Returns the parent [`AsyncTaskId`] if this task (e.g. a Python-spawned subagent) was spawned as a child (`L73.D.1`).
    #[must_use]
    pub fn parent(&self) -> Option<AsyncTaskId> {
        let args = match serde_json::from_str::<serde_json::Value>(&self.args_json) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    task_id = %self.task_id,
                    "task args_json is not valid JSON; no parent task can be derived"
                );
                return None;
            }
        };
        let raw_parent = args
            .get("parent_task_id")
            .and_then(serde_json::Value::as_str)?;
        match AsyncTaskId::parse(raw_parent) {
            Ok(parent) => Some(parent),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    task_id = %self.task_id,
                    raw_parent_task_id = raw_parent,
                    "task args carry a malformed parent_task_id; treating the task as a root task"
                );
                None
            }
        }
    }
}

/// Action determined by [`DurableOrchestrator`] when recovering an in-flight async task on startup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AsyncTaskRecoveryAction {
    /// Re-execute the idempotent tool call immediately in `AsyncToolRuntime`.
    ReExecuteCleanly {
        /// Task identifier.
        task_id: AsyncTaskId,
        /// Tool name.
        tool_name: String,
        /// Arguments JSON.
        args_json: String,
    },
    /// Roll back `BoxVfs` to `pre_edit_vfs_snapshot_id` to erase any partial file writes, then re-execute.
    RollbackVfsAndReExecute {
        /// Task identifier.
        task_id: AsyncTaskId,
        /// Tool name.
        tool_name: String,
        /// Arguments JSON.
        args_json: String,
        /// VFS snapshot ID to restore prior to re-execution.
        vfs_snapshot_id: String,
    },
    /// Re-attach to a durable child subagent run that is itself being resumed by `DurableOrchestrator`.
    ReAttachSubagentRun {
        /// Task identifier.
        task_id: AsyncTaskId,
        /// Child subagent run ID.
        subagent_run_id: String,
    },
    /// Do not re-execute; deliver an `AsyncToolInterrupted` notice into the owner run's `DurableInboxJournal`.
    DeliverInterruptedNotice {
        /// Task identifier.
        task_id: AsyncTaskId,
        /// Owner run ID.
        owner_run_id: String,
        /// Diagnostic reason.
        reason: String,
    },
}

/// Fine-grained checkpoint of an active LLM generation step, saved at every 16-token page boundary
/// alongside `RadixKvCache` (`HybridPrefixNode` GQA pages + KDA recurrent state).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DurableGenerationCheckpoint {
    /// Agent run identifier.
    pub run_id: String,
    /// Parent conversation trajectory identifier.
    pub trajectory_id: String,
    /// Active turn index within the trajectory.
    pub turn_index: usize,
    /// Model identifier (`"edge0-8b"`, `"edge0-35b"`).
    pub model_id: String,
    /// Number of tokens generated and committed to `RadixKvCache` at this checkpoint (multiple of 16).
    pub committed_token_count: usize,
    /// Assistant visible text accumulated up to `committed_token_count`.
    pub partial_assistant_text: String,
    /// Internal `<think>` reasoning text accumulated up to `committed_token_count`.
    pub partial_thinking_text: String,
    /// Snapshot ID in `KvSnapshotStore` holding the GQA KV pages + KDA recurrent state at `committed_token_count`.
    pub radix_kv_snapshot_id: String,
    /// Deterministic PRNG state (`fast_rands` seed state) at `committed_token_count` for bit-exact continuation.
    pub rng_seed_state: u64,
    /// Explicit token sequence generated up to `committed_token_count`.
    #[serde(default)]
    pub partial_token_ids: Vec<u32>,
    /// Timestamp when checkpoint was flushed (ms).
    pub checkpointed_at_ms: u64,
}

/// Conditional early auto-cancellation rule for a scheduled timer (`#[llm_tool] schedule`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimerCancelCondition {
    /// Timer always fires when time expires unless explicitly cancelled via `manage_tasks(cancel)`.
    Never,
    /// Watchdog/liveness timer: disarms automatically if *any* inbox message arrives for `owner_run_id` before expiry.
    OnAnyInboxMessage,
    /// Task timeout guard: disarms automatically if `target_task_id` completes before expiry.
    OnTaskCompleted {
        /// Target background task ID.
        target_task_id: AsyncTaskId,
    },
}

/// Lifecycle state of a scheduled timer in `DurableTimerLedger`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DurableTimerState {
    /// Timer is armed and waiting for `fire_at_unix_ms`.
    Armed,
    /// Timer expired and delivered `TimerFired` into `DurableInboxJournal`.
    Fired {
        /// Timestamp when fired (ms).
        fired_at_ms: u64,
    },
    /// Timer was disarmed early because its `TimerCancelCondition` was satisfied or via `manage_tasks(cancel)`.
    Disarmed {
        /// Reason for disarming.
        reason: String,
    },
}

pub use crate::tools::schedule::types::{ScheduledPayload, ScheduledWorkspaceScriptRequest};

/// Durable record of a scheduled timer or recurring cron job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DurableTimerRecord {
    /// Unique timer identifier (`tmr_0001`).
    pub timer_id: String,
    /// Target agent run ID that will receive `TimerFired`.
    pub owner_run_id: String,
    /// Next scheduled firing timestamp (ms since Unix epoch).
    pub fire_at_unix_ms: u64,
    /// Optional repeat interval in milliseconds (for recurring timers).
    pub repeat_interval_ms: Option<u64>,
    /// Wakeup instruction or encoded [`ScheduledPayload`] delivered in `TimerFired`.
    pub prompt: String,
    /// Early cancellation policy.
    pub cancel_condition: TimerCancelCondition,
    /// True if native OS notification (`UNUserNotificationCenter` / `AlarmManager`) should fire.
    pub notify_user_os: bool,
    /// Current timer state.
    pub state: DurableTimerState,
}

impl DurableTimerRecord {
    /// Decodes the strongly-typed [`ScheduledPayload`] (`AgentWakeupPrompt`, `PythonScript`, or `WorkspaceScript`, `L73.C.1`).
    #[must_use]
    pub fn payload(&self) -> ScheduledPayload {
        ScheduledPayload::from_wire_prompt(&self.prompt)
    }

    /// Attaches a strongly-typed [`ScheduledPayload`] (`L73.C.1`).
    #[must_use]
    pub fn with_payload(mut self, payload: &ScheduledPayload) -> Self {
        self.prompt = payload.to_wire_prompt();
        self
    }
}

/// Comprehensive cold-start recovery plan produced by [`DurableOrchestrator::recover_system_state`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ColdStartRecoveryReport {
    /// Number of claimed-but-uncommitted inbox messages rolled back to `Pending`.
    pub rolled_back_inbox_messages: usize,
    /// Recovery actions computed for in-flight async tasks.
    pub task_recovery_actions: Vec<AsyncTaskRecoveryAction>,
    /// Mid-generation runs ready for zero-re-prefill KV checkpoint continuation.
    pub generation_resumptions: Vec<DurableGenerationCheckpoint>,
    /// Overdue timers that fired immediately during cold-start recovery.
    pub fired_overdue_timers: Vec<TimerId>,
    /// Future timers that were re-armed with remaining delay.
    pub rearmed_future_timers: Vec<(TimerId, u64)>,
}

/// Transactional in-memory & persistent state coordinator guaranteeing zero data loss across restarts.
#[derive(Debug, Default)]
pub struct DurableOrchestrator {
    pub(crate) inbox_log: BTreeMap<DurableMsgId, DurableInboxEntry>,
    pub(crate) async_tasks: BTreeMap<AsyncTaskId, DurableAsyncTaskRecord>,
    pub(crate) log_buffers: BTreeMap<AsyncTaskId, std::sync::Arc<crate::log_ring::LogRingBuffer>>,
    pub(crate) gen_checkpoints: BTreeMap<String, DurableGenerationCheckpoint>,
    pub(crate) timers: BTreeMap<String, DurableTimerRecord>,
    pub(crate) open_questions: BTreeMap<String, crate::durable_ledger::DurableOpenQuestionRecord>,
    pub(crate) pending_intents: BTreeMap<String, crate::durable_ledger::DurablePendingIntentRecord>,
    pub(crate) active_subscriptions:
        BTreeMap<String, crate::durable_ledger::DurableSubscriptionRecord>,
    pub(crate) armed_timers_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) next_msg_seq: u64,
}

mod durable_tail;
