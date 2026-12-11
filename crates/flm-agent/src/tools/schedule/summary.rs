#![forbid(unsafe_code)]
//! `NonEmptyString`, `NonEmptyVec`, `LogWindow`, `TaskSummary`, and `ManageTasksResponse` (`TODO L72.A.4`).

use std::ops::Deref;

use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    durable::{DurableAsyncTaskRecord, DurableAsyncTaskState},
    tools::schedule::{
        ids::{AsyncTaskId, SubagentRunId},
        manage::{
            AsyncTaskKind, DEFAULT_LOG_WINDOW_MAX_BYTES, INLINE_LOG_COMPLETENESS_BYTES,
            MAX_LOG_WINDOW_BYTES, MAX_TASK_HEADLINE_BYTES, OutputWindowCompleteness,
        },
    },
};

/// Non-empty trimmed UTF-8 string (`minLength: 1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct NonEmptyString(String);

impl NonEmptyString {
    /// Constructs a [`NonEmptyString`] if `raw` contains non-whitespace characters.
    ///
    /// # Errors
    /// Returns an error if `raw` is empty or whitespace-only.
    pub fn new(raw: impl Into<String>) -> Result<Self, &'static str> {
        let s = raw.into();
        if s.trim().is_empty() {
            Err("input string cannot be empty")
        } else {
            Ok(Self(s))
        }
    }
    /// Borrows the inner string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}
impl Deref for NonEmptyString {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}
impl<'de> Deserialize<'de> for NonEmptyString {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}
impl schemars::JsonSchema for NonEmptyString {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("NonEmptyString")
    }
    fn inline_schema() -> bool {
        true
    }
    fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({ "type": "string", "minLength": 1 })
    }
}
/// Non-empty vector (`minItems: 1`) rejecting `[]` at both JSON Schema validation and serde boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct NonEmptyVec<T>(Vec<T>);
impl<T> NonEmptyVec<T> {
    /// Wraps `items` if non-empty.
    ///
    /// # Errors
    /// Returns an error if `items` is empty.
    pub fn new(items: Vec<T>) -> Result<Self, &'static str> {
        if items.is_empty() {
            Err("list must contain at least one element")
        } else {
            Ok(Self(items))
        }
    }
    /// Creates a [`NonEmptyVec`] containing a single item.
    #[must_use]
    pub fn singleton(item: T) -> Self {
        Self(vec![item])
    }
    /// Borrows the underlying slice.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }
    /// Removes `target` from the pending set (when `T: PartialEq`) and returns `true` if `0` items remain (`L72.B.5`).
    pub fn remove_item_and_is_empty(&mut self, target: &T) -> bool
    where
        T: PartialEq,
    {
        self.0.retain(|item| item != target);
        self.0.is_empty()
    }
    /// Appends an item to the non-empty vector.
    pub fn push(&mut self, item: T) {
        self.0.push(item);
    }
}
impl<T> Deref for NonEmptyVec<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}
impl<'de, T: Deserialize<'de>> Deserialize<'de> for NonEmptyVec<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(Vec::<T>::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}
impl<T: schemars::JsonSchema> schemars::JsonSchema for NonEmptyVec<T> {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(format!("NonEmptyVec_{}", T::schema_name()))
    }
    fn inline_schema() -> bool {
        true
    }
    fn json_schema(r#gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let item_schema = r#gen.subschema_for::<T>();
        schemars::json_schema!({ "type": "array", "minItems": 1, "items": item_schema })
    }
}
const fn default_log_window_max_bytes() -> usize {
    DEFAULT_LOG_WINDOW_MAX_BYTES
}
/// Bounded pagination window for `ManageTasksRequest::Logs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LogWindow {
    /// Starting byte offset in the output stream.
    #[serde(default)]
    pub since_byte_offset: u64,
    /// Maximum bytes to return (`<= 12 KiB`).
    #[serde(default = "default_log_window_max_bytes")]
    pub max_bytes: usize,
    /// Optional trailing line count filter (`TailLines`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_lines: Option<usize>,
}
impl Default for LogWindow {
    fn default() -> Self {
        Self {
            since_byte_offset: 0,
            max_bytes: DEFAULT_LOG_WINDOW_MAX_BYTES,
            tail_lines: None,
        }
    }
}
impl LogWindow {
    /// Creates a `LogWindow` slicing the last `lines` lines from the 64 KiB ring buffer.
    #[must_use]
    pub const fn tail_lines(lines: usize) -> Self {
        Self {
            since_byte_offset: 0,
            max_bytes: MAX_LOG_WINDOW_BYTES,
            tail_lines: Some(lines),
        }
    }

    /// Creates a `LogWindow` slicing `[since_byte_offset .. since_byte_offset + max_bytes]`.
    #[must_use]
    pub const fn byte_range(since_byte_offset: u64, max_bytes: usize) -> Self {
        Self {
            since_byte_offset,
            max_bytes,
            tail_lines: None,
        }
    }
}
impl LogWindow {
    /// Slices `raw_output` according to this window and computes [`OutputWindowCompleteness`].
    #[must_use]
    pub fn slice_output(&self, raw_output: &str) -> (String, OutputWindowCompleteness) {
        let raw = raw_output.as_bytes();
        let start = match usize::try_from(self.since_byte_offset) {
            Ok(offset) => offset.min(raw.len()),
            Err(err) => {
                tracing::debug!(
                    ?err,
                    since_byte_offset = self.since_byte_offset,
                    "since_byte_offset overflowed usize; clamping to raw.len()"
                );
                raw.len()
            }
        };
        let cap = self.max_bytes.min(MAX_LOG_WINDOW_BYTES);
        let end = start.saturating_add(cap).min(raw.len());
        let slice_str = String::from_utf8_lossy(raw.get(start..end).unwrap_or(&[])).into_owned();
        let completeness = if slice_str.len() <= INLINE_LOG_COMPLETENESS_BYTES && end == raw.len() {
            OutputWindowCompleteness::CompleteInline {
                body: slice_str.clone(),
            }
        } else {
            let head: String = slice_str.chars().take(256).collect();
            let tail: String = slice_str
                .chars()
                .rev()
                .take(512)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            OutputWindowCompleteness::TruncatedWithPointer {
                head_preview: head,
                tail_preview: tail,
                next_offset: end as u64,
            }
        };
        (slice_str, completeness)
    }
}

/// Compact `<= 384 B` summary projection for `manage_tasks(list)` (zero `args_json`, zero `live_output_tail`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskSummary {
    /// Primary task handle (`task_0001`).
    pub task_id: AsyncTaskId,
    /// Optional parent task handle (`task_0001`) when spawned as a child subagent or nested task (`L73.D.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<AsyncTaskId>,
    /// Subagent run handle (`sub_0001`) if `kind == Subagent`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subagent_run_id: Option<SubagentRunId>,
    /// Execution kind tag (`"tool_call"`, `"subagent"`, `"python_script"`, ...).
    pub kind: String,
    /// Subagent role if `kind == Subagent`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Subagent model tier if `kind == Subagent`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Steps completed (`Subagent`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps_completed: Option<u32>,
    /// Max steps (`Subagent`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    /// Lifecycle state tag (`"running"`, `"completed"`, `"cancelled"`, `"interrupted"`).
    pub state: String,
    /// Total output bytes accumulated out-of-band.
    pub total_output_bytes: usize,
    /// Single-line headline capped at `MAX_TASK_HEADLINE_BYTES` (`120 B`).
    pub headline: String,
    /// Canonical tool wire name (`"python"`, `"shell"`, ...).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tool_name: String,
    /// Script or task description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_description: Option<String>,
    /// Working directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Active nested tool currently executing inside this task (`L73.D.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_nested_tool: Option<String>,
    /// Start timestamp in Unix milliseconds.
    #[serde(default, skip_serializing_if = "is_default")]
    pub started_at_unix_ms: u64,
    /// Elapsed runtime in milliseconds.
    #[serde(default, skip_serializing_if = "is_default")]
    pub elapsed_ms: u64,
    /// RAM used by this task in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_used_bytes: Option<u64>,
    /// RAM budget class (`"foreground"` or `"background_service"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_budget_class: Option<String>,
    /// Child subagents spawned by this task (`L73.D.2`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub child_subagent_runs: Vec<crate::activity_snapshot::SubagentRunSummary>,
    /// Live output preview text (`L73.D.2`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub live_output_preview: String,
}

fn is_default<T: Default + PartialEq>(val: &T) -> bool {
    *val == T::default()
}

impl TaskSummary {
    /// Projects a [`DurableAsyncTaskRecord`] into a bounded `<= 384 B` [`TaskSummary`].
    #[must_use]
    pub fn from_record(rec: &DurableAsyncTaskRecord) -> Self {
        let state_str = match rec.state {
            DurableAsyncTaskState::Running => "running",
            DurableAsyncTaskState::Completed {
                is_error: false, ..
            } => "completed",
            DurableAsyncTaskState::Completed { is_error: true, .. } => "failed",
            DurableAsyncTaskState::Cancelled { .. } => "cancelled",
            DurableAsyncTaskState::InterruptedByRestart { .. } => "interrupted",
        };
        let mut headline: String = rec
            .live_output_tail
            .lines()
            .next_back()
            .unwrap_or(rec.tool_name.as_str())
            .chars()
            .take(MAX_TASK_HEADLINE_BYTES)
            .collect();
        while headline.len() > MAX_TASK_HEADLINE_BYTES {
            headline.pop();
        }
        let (subagent_run_id, kind, role, model_id, steps_completed, max_steps) = match &rec.kind {
            AsyncTaskKind::Subagent {
                subagent_run_id,
                role,
                model_id,
                steps_completed,
                max_steps,
                ..
            } => (
                Some(*subagent_run_id),
                "subagent",
                Some(role.clone()),
                Some(model_id.clone()),
                Some(*steps_completed),
                Some(*max_steps),
            ),
            AsyncTaskKind::PythonScript { .. } => (None, "python_script", None, None, None, None),
            _ => (None, "tool_call", None, None, None, None),
        };
        let tool_name = rec.tool_name.clone();
        let started_at_unix_ms = rec.started_at_ms;
        let mut cwd = rec
            .workspace_context
            .as_ref()
            .map(|w| w.root.path.display().to_string());
        if cwd.is_none()
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&rec.args_json)
            && let Some(c) = v.get("cwd").and_then(serde_json::Value::as_str)
        {
            cwd = Some(c.to_owned());
        }
        let script_description = if kind == "python_script" || rec.tool_name == "python" {
            match serde_json::from_str::<serde_json::Value>(&rec.args_json) {
                Ok(v) => v
                    .get("description")
                    .or_else(|| v.get("script_description"))
                    .or_else(|| v.get("code"))
                    .or_else(|| v.get("prompt"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned),
                Err(err) => {
                    tracing::debug!(
                        ?err,
                        "failed to parse python task args_json for script_description"
                    );
                    None
                }
            }
        } else {
            None
        };
        let mut summary = Self {
            task_id: rec.task_id,
            parent_task_id: rec.parent(),
            subagent_run_id,
            kind: kind.to_owned(),
            role,
            model_id,
            steps_completed,
            max_steps,
            state: state_str.to_owned(),
            total_output_bytes: rec.live_output_tail.len(),
            headline,
            tool_name,
            script_description,
            cwd,
            active_nested_tool: None,
            started_at_unix_ms,
            elapsed_ms: 0,
            ram_used_bytes: None,
            ram_budget_class: None,
            child_subagent_runs: Vec::new(),
            live_output_preview: rec.live_output_tail.clone(),
        };
        crate::task_lease::clamp_task_summary_row(&mut summary);
        summary
    }
}

/// Byte count watermark for log-driven wakeup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct ByteCountWatermark(pub u64);

/// Specification for `ManageTasksRequest::Subscribe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EventSubscriptionSpec {
    /// Event topic.
    pub topic: String,
    /// Optional filter expression.
    #[serde(default)]
    pub filter_expr: Option<String>,
}

/// Opaque pagination cursor for `ManageTasksRequest::List`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct PaginationCursor(pub String);

/// Human-readable cancellation reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct CancellationReason(pub String);
pub use super::wait_for::ManageTasksResponse;
