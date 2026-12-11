#![forbid(unsafe_code)]
//! Strongly-typed `AsyncTaskKind` and `ManageTasksRequest` (`TODO L72.A.4` & `L72.A.5`).

use serde::{Deserialize, Serialize};

use crate::tools::schedule::ids::{
    AsyncHandle, IntentId, QuestionId, SubagentRunId, SubscriptionId,
};
pub use crate::tools::schedule::summary::{
    ByteCountWatermark, CancellationReason, EventSubscriptionSpec, LogWindow, ManageTasksResponse,
    NonEmptyString, NonEmptyVec, PaginationCursor, TaskSummary,
};

/// Maximum serialized byte size of a single [`TaskSummary`] row in `manage_tasks(list)` (`384 B`).
pub const MAX_TASK_SUMMARY_ROW_BYTES: usize = 384;
/// Maximum headline preview length inside a [`TaskSummary`] row (`120 B`).
pub const MAX_TASK_HEADLINE_BYTES: usize = 120;
/// Default log window slice size (`4 KiB`).
pub const DEFAULT_LOG_WINDOW_MAX_BYTES: usize = 4_096;
/// Hard ceiling on a single paginated `logs` response (`12 KiB`).
pub const MAX_LOG_WINDOW_BYTES: usize = 12_288;
/// Inline completeness threshold (`768 B`) below which logs return `CompleteInline`.
pub const INLINE_LOG_COMPLETENESS_BYTES: usize = 768;
/// Maximum unsupervised park budget (`15 minutes = 900_000 ms`).
pub const MAX_UNSUPERVISED_PARK_MS: u64 = 900_000;
/// Maximum number of asynchronous handles a single parked turn may wait on (`L72.F.1`).
pub const MAX_PARK_WAKE_HANDLES: usize = 32;

/// Network taint state for embedded `monty` Python script execution.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NetworkTaintState {
    /// No outbound network access.
    #[default]
    Untainted,
    /// Outbound HTTP/socket access occurred.
    TaintedByOutboundAccess,
}

/// Kind of native OS / Android / iOS external intent launched on behalf of the agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExternalIntentKind {
    /// OS share sheet.
    ShareSheet,
    /// Native file picker.
    FilePicker,
    /// Camera capture intent.
    CameraCapture,
    /// Browser OAuth redirect flow.
    OAuthRedirect,
    /// Custom platform action URI.
    CustomAction {
        /// Target platform action URI.
        action_uri: String,
    },
}

/// First-class asynchronous execution kind stored on [`crate::durable::DurableAsyncTaskRecord`] (`L72.A.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AsyncTaskKind {
    /// Backgrounded tool call (`shell`, `http_request`, ...).
    ToolCall {
        /// Canonical tool wire name.
        tool_name: String,
    },
    /// Embedded `monty` Python script.
    PythonScript {
        /// VM yield count.
        suspensions_count: u32,
        /// Outbound network taint state.
        network_taint: NetworkTaintState,
    },
    /// Spawned child subagent run (`spawn_subagent`).
    Subagent {
        /// Subagent handle (`sub_<hex>`).
        subagent_run_id: SubagentRunId,
        /// Child trajectory ID.
        trajectory_id: String,
        /// Subagent role.
        role: String,
        /// Model tier/ID.
        model_id: String,
        /// Steps completed.
        steps_completed: u32,
        /// Maximum step budget.
        max_steps: u32,
        /// Last tool called.
        last_tool_called: Option<String>,
    },
    /// Pending user clarification prompt (`ask_question`).
    UserQuestion {
        /// Question handle (`qst_<hex>`).
        question_id: QuestionId,
        /// Question preview.
        question_preview: String,
    },
    /// Pending external intent (`external_intent`).
    ExternalIntent {
        /// Intent handle (`int_<hex>`).
        intent_id: IntentId,
        /// Intent kind.
        intent_kind: ExternalIntentKind,
    },
    /// Continuous event subscription (`evt_<hex>`).
    EventSubscription {
        /// Subscription handle (`evt_<hex>`).
        subscription_id: SubscriptionId,
        /// Events delivered count.
        events_delivered: u32,
    },
}

impl Default for AsyncTaskKind {
    fn default() -> Self {
        Self::ToolCall {
            tool_name: String::new(),
        }
    }
}

/// Delivery policy when steering a running subagent or sending input (`L72.A.4`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SteeringDeliveryMode {
    /// Enqueue for the start of the next turn.
    #[default]
    QueueForNextTurn,
    /// Preempt in-flight generation at the next step boundary.
    PreemptInFlightTurn,
}

/// Cancellation cascade scope (`L72.A.4`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CancellationScope {
    /// Cancel target and all descendants.
    #[default]
    CascadeDescendants,
    /// Cancel target only.
    TargetOnly,
}

/// Explicit completeness representation for `logs` and terminal envelopes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum OutputWindowCompleteness {
    /// Entire output fits within the inline window budget.
    CompleteInline {
        /// Full UTF-8 output slice.
        body: String,
    },
    /// Output exceeded the inline window and was truncated.
    TruncatedWithPointer {
        /// Head preview.
        head_preview: String,
        /// Tail preview.
        tail_preview: String,
        /// Next byte offset cursor.
        next_offset: u64,
    },
}

/// Filter applied to `ManageTasksRequest::List`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ListFilter {
    /// All tracked entries.
    #[default]
    All,
    /// Only active/running entries.
    ActiveOnly,
    /// Only subagent runs.
    SubagentsOnly,
    /// Only background tasks.
    TasksOnly,
    /// Only timers.
    TimersOnly,
}

impl ListFilter {
    /// Returns `true` if `rec` matches this list filter.
    #[must_use]
    pub const fn matches_task(&self, rec: &crate::durable::DurableAsyncTaskRecord) -> bool {
        match self {
            Self::All => true,
            Self::ActiveOnly => matches!(rec.state, crate::durable::DurableAsyncTaskState::Running),
            Self::SubagentsOnly => matches!(rec.kind, AsyncTaskKind::Subagent { .. }),
            Self::TasksOnly => !matches!(rec.kind, AsyncTaskKind::Subagent { .. }),
            Self::TimersOnly => false,
        }
    }
}

/// Wakeup condition for `ManageTasksRequest::WaitFor`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum WakePolicy {
    /// Wake when any handle settles.
    #[default]
    Any,
    /// Wake when all handles settle.
    All,
}

/// Clamped park timeout budget (`<= MAX_UNSUPERVISED_PARK_MS = 15 min`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct ParkTimeoutBudget(pub u64);

impl Default for ParkTimeoutBudget {
    fn default() -> Self {
        Self(MAX_UNSUPERVISED_PARK_MS)
    }
}

/// Discriminated-union request schema for `manage_tasks` (`L72.A.4` & `L72.A.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum ManageTasksRequest {
    /// List tasks, subagents, and timers.
    List {
        /// Category/state filter.
        #[serde(default)]
        filter: ListFilter,
        /// Optional pagination cursor.
        #[serde(default)]
        cursor: Option<PaginationCursor>,
    },
    /// Inspect live status of one handle.
    Status {
        /// Target handle.
        id: AsyncHandle,
    },
    /// Read a bounded log/transcript window.
    Logs {
        /// Target handle.
        id: AsyncHandle,
        /// Byte offset and window size.
        #[serde(default)]
        window: LogWindow,
    },
    /// Send stdin to a task or steer a subagent.
    SendInput {
        /// Target handle.
        id: AsyncHandle,
        /// Non-empty input or steering instruction.
        input: NonEmptyString,
        /// Delivery mode.
        #[serde(default)]
        delivery_mode: SteeringDeliveryMode,
    },
    /// Declare handles the turn is waiting on (`wait_for`).
    #[serde(alias = "await_tasks", alias = "wait")]
    WaitFor {
        /// Non-empty set of handles.
        #[serde(alias = "task_ids", alias = "ids")]
        handles: NonEmptyVec<AsyncHandle>,
        /// Wake policy.
        #[serde(default)]
        wake: WakePolicy,
        /// Park timeout budget.
        #[serde(default, alias = "timeout_ms")]
        timeout: ParkTimeoutBudget,
        /// Optional log watermark.
        #[serde(default)]
        log_watermark: Option<ByteCountWatermark>,
    },
    /// Subscribe to edge-triggered events.
    Subscribe {
        /// Subscription specification.
        spec: EventSubscriptionSpec,
    },
    /// Cancel a task, subagent, or timer.
    Cancel {
        /// Target handle.
        id: AsyncHandle,
        /// Optional cancellation reason.
        #[serde(default)]
        reason: Option<CancellationReason>,
        /// Cascade scope.
        #[serde(default)]
        cascade: CancellationScope,
    },
}

impl ManageTasksRequest {
    /// Canonical list of all `action` tag names in [`ManageTasksRequest`] (`L72.A.5`).
    pub const ACTION_NAMES: &'static [&'static str] = &[
        "list",
        "status",
        "logs",
        "send_input",
        "wait_for",
        "subscribe",
        "cancel",
    ];

    /// Normalizes common `manage_tasks` action and field aliases (`await_tasks`/`wait` -> `wait_for`,
    /// `task_ids`/`ids` -> `handles`, `timeout_ms` -> `timeout`) prior to JSON Schema validation.
    #[must_use]
    pub fn normalize_json_aliases(
        args: &serde_json::Value,
    ) -> std::borrow::Cow<'_, serde_json::Value> {
        let Some(obj) = args.as_object() else {
            return std::borrow::Cow::Borrowed(args);
        };
        let needs_action_norm = matches!(
            obj.get("action").and_then(serde_json::Value::as_str),
            Some("await_tasks" | "wait")
        );
        let needs_handles_norm = !obj.contains_key("handles")
            && (obj.contains_key("task_ids") || obj.contains_key("ids"));
        let needs_timeout_norm = !obj.contains_key("timeout") && obj.contains_key("timeout_ms");
        if !needs_action_norm && !needs_handles_norm && !needs_timeout_norm {
            return std::borrow::Cow::Borrowed(args);
        }
        let mut cloned = obj.clone();
        if needs_action_norm {
            cloned.insert(
                "action".to_owned(),
                serde_json::Value::String("wait_for".to_owned()),
            );
        }
        if !cloned.contains_key("handles")
            && let Some(v) = cloned.remove("task_ids").or_else(|| cloned.remove("ids"))
        {
            cloned.insert("handles".to_owned(), v);
        }
        if !cloned.contains_key("timeout")
            && let Some(v) = cloned.remove("timeout_ms")
        {
            cloned.insert("timeout".to_owned(), v);
        }
        std::borrow::Cow::Owned(serde_json::Value::Object(cloned))
    }
}
