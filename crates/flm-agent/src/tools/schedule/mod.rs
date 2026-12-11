#![forbid(unsafe_code)]
//! Deferred Timer & Cron Scheduling Engine (`TimerWheelService`, `TODO L56.1 & L56.2`).
//!
//! Implements `#[llm_tool] schedule`, native OS notification bridging, and unified `#[llm_tool] manage_tasks`.

pub mod driver;
pub mod ids;
pub mod manage;
pub mod summary;
pub mod tool;
pub mod types;
pub mod wait_for;
pub mod wheel;

pub use driver::TimerWheelDriver;
pub use ids::{
    ASYNC_HANDLE_SCHEMA_PATTERN, AsyncHandle, AsyncTaskId, COMPACT_ID_MAX_BYTES,
    COMPACT_ID_MAX_SUFFIX_BYTES, CompactId, Error as HandleError, INTENT_ID_PREFIX, IntentId,
    QUESTION_ID_PREFIX, QuestionId, SUBAGENT_ID_PREFIX, SUBSCRIPTION_ID_PREFIX, SubagentRunId,
    SubscriptionId, TASK_ID_PREFIX, TIMER_ID_PREFIX, TimerId,
};
pub use types as cron;

#[cfg(test)]
mod tests;

/// Canonical tool name for deferred scheduling.
pub const TOOL_NAME_SCHEDULE: &str = "schedule";

/// Canonical tool name for unified background task and timer management.
pub const TOOL_NAME_MANAGE_TASKS: &str = "manage_tasks";

pub(crate) const MS_PER_SECOND: u64 = 1_000;
pub(crate) const MS_PER_MINUTE: u64 = 60_000;
pub(crate) const SECONDS_PER_DAY: i64 = 86_400;

pub use manage::{
    MAX_PARK_WAKE_HANDLES, ManageTasksRequest, ManageTasksResponse, TaskSummary, WakePolicy,
};
pub use summary::{LogWindow, NonEmptyVec};
pub use tool::{ManageTasksTool, ScheduleTool};
pub use types::{
    CronSchedule, LifecycleTransition, MonotonicInstant, OsNotificationRecord, ScheduleToolArgs,
    ScheduledPayload, ScheduledTimerRecord, ScheduledWorkspaceScriptRequest, UnixTimestampMs,
};
pub use wait_for::{
    ParkedTurn, SettledHandleResult, StackWakeHandleSet, WaitForArgs, WaitForOutcome,
    execute_wait_for,
};
pub use wheel::TimerWheelService;
