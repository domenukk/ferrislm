//! Structured per-session `todowrite` and `todoread` checklist tools (`L130.D.1`).
//!
//! Provides an in-memory per-session task checklist store ([`SharedTodoStore`]) and two
//! first-class tools ([`TodoWriteTool`] and [`TodoReadTool`]) returning a structured
//! [`TodoListSummary`] (`total`, `completed`, `in_progress`, `pending`, `cancelled`, `todos`)
//! rendered by the CLI TUI and Flutter/Web workbench Todo Dock (`Ctrl+T`).

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
};

/// Canonical wire name for the `todowrite` tool.
pub const TOOL_NAME_TODOWRITE: &str = "todowrite";

/// Canonical wire name for the `todoread` tool.
pub const TOOL_NAME_TODOREAD: &str = "todoread";

/// Default session key used when `session_id` is omitted.
pub const DEFAULT_TODO_SESSION_ID: &str = "default";

/// Description for `todowrite`.
pub const TODOWRITE_DESCRIPTION: &str = "Update session task checklist (`todos`: `id`, `content`, `status` in `pending`|`in_progress`|`completed`|`cancelled`). Optional: `session_id`.";

/// Description for `todoread`.
pub const TODOREAD_DESCRIPTION: &str =
    "Read session task checklist (`todos`). Optional: `session_id`.";

const ERR_EMPTY_TODO_ID: &str = "todo item 'id' must not be empty";
const ERR_EMPTY_TODO_CONTENT: &str = "todo item 'content' must not be empty";

/// Lifecycle status of a [`TodoItem`] (`L130.D.1`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    /// Task has not yet been started.
    #[default]
    Pending,
    /// Task is actively being worked on.
    InProgress,
    /// Task has been completed and verified.
    Completed,
    /// Task is no longer needed and has been cancelled.
    Cancelled,
}

impl TodoStatus {
    /// Canonical `snake_case` wire string for this status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        }
    }

    /// Compact TUI/UI checkbox glyph for this status.
    #[must_use]
    pub const fn checkbox_glyph(self) -> &'static str {
        match self {
            Self::Pending => "[ ]",
            Self::InProgress => "[▸]",
            Self::Completed => "[✓]",
            Self::Cancelled => "[×]",
        }
    }
}

impl fmt::Display for TodoStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Relative priority of a [`TodoItem`] (`L130.D.1`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TodoPriority {
    /// High priority item.
    High,
    /// Medium (default) priority item.
    #[default]
    Medium,
    /// Low priority item.
    Low,
}

impl TodoPriority {
    /// Canonical `snake_case` wire string for this priority.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
        }
    }
}

impl fmt::Display for TodoPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single structured checklist item in a session's todo list (`L130.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TodoItem {
    /// Stable identifier for this task within the session (e.g. `"1"`, `"step-auth"`).
    pub id: String,
    /// Concise, actionable description of the task.
    pub content: String,
    /// Current lifecycle status (`pending`, `in_progress`, `completed`, `cancelled`).
    pub status: TodoStatus,
    /// Relative task priority (`high`, `medium`, `low`).
    #[serde(default)]
    pub priority: TodoPriority,
}

/// Arguments for [`TodoWriteTool`] (`todowrite`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TodoWriteArgs {
    /// Complete updated list of todo items for the session.
    pub todos: Vec<TodoItem>,
    /// Optional session/conversation identifier (defaults to the active session).
    #[serde(default)]
    pub session_id: Option<String>,
}

/// Arguments for [`TodoReadTool`] (`todoread`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TodoReadArgs {
    /// Optional session/conversation identifier (defaults to the active session).
    #[serde(default)]
    pub session_id: Option<String>,
}

/// Structured checklist rollup returned by `todowrite` and `todoread` (`L130.D.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TodoListSummary {
    /// Total number of items in the checklist.
    pub total: usize,
    /// Number of items with [`TodoStatus::Completed`].
    pub completed: usize,
    /// Number of items with [`TodoStatus::InProgress`].
    pub in_progress: usize,
    /// Number of items with [`TodoStatus::Pending`].
    pub pending: usize,
    /// Number of items with [`TodoStatus::Cancelled`].
    pub cancelled: usize,
    /// Ordered checklist items.
    pub todos: Vec<TodoItem>,
}

impl TodoListSummary {
    /// Computes a [`TodoListSummary`] from a list of [`TodoItem`]s.
    #[must_use]
    pub fn from_todos(todos: Vec<TodoItem>) -> Self {
        let mut completed = 0usize;
        let mut in_progress = 0usize;
        let mut pending = 0usize;
        let mut cancelled = 0usize;
        for item in &todos {
            match item.status {
                TodoStatus::Completed => completed += 1,
                TodoStatus::InProgress => in_progress += 1,
                TodoStatus::Pending => pending += 1,
                TodoStatus::Cancelled => cancelled += 1,
            }
        }
        Self {
            total: todos.len(),
            completed,
            in_progress,
            pending,
            cancelled,
            todos,
        }
    }
}

/// Thread-safe per-session checklist store (`Arc<RwLock<BTreeMap<String, Vec<TodoItem>>>>`)
/// shared between [`TodoWriteTool`], [`TodoReadTool`], and UI/CLI renderers (`L130.D.1`).
#[derive(Debug, Clone)]
pub struct SharedTodoStore {
    by_session: Arc<RwLock<BTreeMap<String, Vec<TodoItem>>>>,
    active_session_id: Arc<RwLock<String>>,
}

impl Default for SharedTodoStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedTodoStore {
    /// Creates a new empty [`SharedTodoStore`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            by_session: Arc::new(RwLock::new(BTreeMap::new())),
            active_session_id: Arc::new(RwLock::new(DEFAULT_TODO_SESSION_ID.to_owned())),
        }
    }

    /// Sets the default session key used when tool arguments omit `session_id`.
    pub fn set_active_session_id(&self, session_id: impl Into<String>) {
        let clean = session_id.into();
        let resolved = if clean.trim().is_empty() {
            DEFAULT_TODO_SESSION_ID.to_owned()
        } else {
            clean.trim().to_owned()
        };
        let mut guard = match self.active_session_id.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = resolved;
    }

    /// Returns the currently active default session key.
    #[must_use]
    pub fn active_session_id(&self) -> String {
        match self.active_session_id.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn resolve_session_key(&self, session_id: Option<&str>) -> String {
        if let Some(raw) = session_id
            && !raw.trim().is_empty()
        {
            return raw.trim().to_owned();
        }
        if let Some(run_id) = crate::tool_outcome::current_tool_ctx().and_then(|ctx| ctx.run_id) {
            let trimmed = run_id.trim();
            if !trimmed.is_empty() && trimmed != "app_root" {
                return trimmed.to_owned();
            }
        }
        self.active_session_id()
    }

    /// Replaces the checklist for `session_id` (or the active session) and returns its [`TodoListSummary`].
    #[must_use]
    pub fn write_todos(&self, session_id: Option<&str>, todos: Vec<TodoItem>) -> TodoListSummary {
        let key = self.resolve_session_key(session_id);
        {
            let mut guard = match self.by_session.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert(key, todos.clone());
        }
        TodoListSummary::from_todos(todos)
    }

    /// Reads the checklist for `session_id` (or the active session) and returns its [`TodoListSummary`].
    #[must_use]
    pub fn read_todos(&self, session_id: Option<&str>) -> TodoListSummary {
        let key = self.resolve_session_key(session_id);
        let todos = {
            let guard = match self.by_session.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            match guard.get(&key) {
                Some(items) => items.clone(),
                None => Vec::new(),
            }
        };
        TodoListSummary::from_todos(todos)
    }

    /// Returns a clone of the raw [`TodoItem`] list for `session_id`.
    #[must_use]
    pub fn todos_for_session(&self, session_id: &str) -> Vec<TodoItem> {
        self.read_todos(Some(session_id)).todos
    }
}

/// Built-in `todowrite` tool updating the current session's structured checklist (`L130.D.1`).
#[derive(Debug, Clone)]
pub struct TodoWriteTool {
    spec: ToolSpec,
    store: SharedTodoStore,
}

impl Default for TodoWriteTool {
    fn default() -> Self {
        Self::new(SharedTodoStore::new())
    }
}

impl TodoWriteTool {
    /// Creates a new [`TodoWriteTool`] backed by `store`.
    #[must_use]
    pub fn new(store: SharedTodoStore) -> Self {
        let desc = crate::prompts::tool_prompts::render_tool_todowrite_description();
        let spec = ToolSpec::for_rust_tool::<Self>(&desc).with_idempotent(true);
        Self { spec, store }
    }

    /// Returns a reference to the backing [`SharedTodoStore`].
    #[must_use]
    pub const fn store(&self) -> &SharedTodoStore {
        &self.store
    }
}

crate::impl_stateful_llm_tool!(
    TodoWriteTool,
    TodoWriteArgs,
    TOOL_NAME_TODOWRITE,
    TODOWRITE_DESCRIPTION,
    crate::prompts::tool_prompts::render_tool_todowrite_description
);

impl Tool for TodoWriteTool {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: TodoWriteArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: format!("invalid todowrite arguments: {err}"),
            })?;
        for item in &parsed.todos {
            if item.id.trim().is_empty() {
                return Err(ToolError::InvalidArgs {
                    name: self.spec.name.clone(),
                    reason: ERR_EMPTY_TODO_ID.to_owned(),
                });
            }
            if item.content.trim().is_empty() {
                return Err(ToolError::InvalidArgs {
                    name: self.spec.name.clone(),
                    reason: ERR_EMPTY_TODO_CONTENT.to_owned(),
                });
            }
        }
        let summary = self
            .store
            .write_todos(parsed.session_id.as_deref(), parsed.todos);
        serde_json::to_value(summary).map_err(|err| ToolError::Internal {
            name: self.spec.name.clone(),
            message: format!("failed to serialize TodoListSummary: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Built-in `todoread` tool reading the current session's structured checklist (`L130.D.1`).
#[derive(Debug, Clone)]
pub struct TodoReadTool {
    spec: ToolSpec,
    store: SharedTodoStore,
}

impl Default for TodoReadTool {
    fn default() -> Self {
        Self::new(SharedTodoStore::new())
    }
}

impl TodoReadTool {
    /// Creates a new [`TodoReadTool`] backed by `store`.
    #[must_use]
    pub fn new(store: SharedTodoStore) -> Self {
        let desc = crate::prompts::tool_prompts::render_tool_todoread_description();
        let spec = ToolSpec::for_rust_tool::<Self>(&desc).with_idempotent(true);
        Self { spec, store }
    }

    /// Returns a reference to the backing [`SharedTodoStore`].
    #[must_use]
    pub const fn store(&self) -> &SharedTodoStore {
        &self.store
    }
}

crate::impl_stateful_llm_tool!(
    TodoReadTool,
    TodoReadArgs,
    TOOL_NAME_TODOREAD,
    TODOREAD_DESCRIPTION,
    crate::prompts::tool_prompts::render_tool_todoread_description
);

impl Tool for TodoReadTool {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: TodoReadArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: format!("invalid todoread arguments: {err}"),
            })?;
        let summary = self.store.read_todos(parsed.session_id.as_deref());
        serde_json::to_value(summary).map_err(|err| ToolError::Internal {
            name: self.spec.name.clone(),
            message: format!("failed to serialize TodoListSummary: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}
