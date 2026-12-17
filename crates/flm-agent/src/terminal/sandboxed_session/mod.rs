//! Zero-subprocess sandboxed terminal & VFS tool session backed by `FlmBoxEngine` and `MontyReplEngine` (`L92.E.1`).
//!
//! Provides zero-subprocess POSIX pipeline execution (`FlmBox`), stateful Python REPL (`MontyRepl`),
//! and 28+ built-in workspace/agent tools inside sandboxed environments (`WebWasm`, iOS, embedded tests)
//! where `HostCapabilities::has_native_subprocess == false`.

use std::path::{Path, PathBuf};

use flm_box::{BoxVfs, normalize_vfs_path};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    HostCapabilities,
    terminal::{
        FlmBoxEngine, MontyReplEngine, TerminalCommandBlock, TerminalEngine, TerminalEngineKind,
        TerminalError,
    },
};

mod agentic_tools;
#[cfg(test)]
mod tests;
mod tools;
mod wire;

pub use wire::{
    advance_shared_web_terminal_timers, clear_shared_web_terminal_backend,
    clear_shared_web_terminal_turn_taint, count_bpe_tokens, dispatch_web_terminal_rpc,
    drain_shared_web_terminal_trajectory_messages, remove_shared_web_terminal_trajectory,
    set_shared_web_terminal_backend, sync_shared_web_terminal_trajectory,
    tick_shared_web_terminal_timers, try_dispatch_web_terminal_rpc,
};

/// Default sandboxed workspace directory path (`L92.E.1`).
pub const DEFAULT_WEB_WORKSPACE_CWD: &str = "/workspace";

/// URI prefix used by the browser OPFS workspace virtual root.
pub const OPFS_WORKSPACE_URI_PREFIX: &str = "opfs://workspace";

const SANDBOX_TURN_ID: &str = "sandbox_turn";

const RPC_KEY_PATH: &str = "path";
const RPC_KEY_CONTENT: &str = "content";
const RPC_KEY_CODE: &str = "code";
const RPC_KEY_SCRIPT: &str = "script";
const RPC_KEY_COMMAND: &str = "command";
const RPC_KEY_CMD: &str = "cmd";
const RPC_KEY_ENGINE: &str = "engine";
const RPC_KEY_ARGS: &str = "args";
const RPC_KEY_RUNNER: &str = "runner";
const SCRIPT_RUNNER_SYSTEM_SHELL: &str = "systemShell";
const RPC_KEY_FILE_PATH: &str = "file_path";
const RPC_KEY_TARGET_FILE: &str = "target_file";
const RPC_KEY_TEXT: &str = "text";
const RPC_KEY_CODE_CONTENT: &str = "code_content";
const RPC_KEY_OLD_STRING: &str = "old_string";
const RPC_KEY_OLD_TEXT: &str = "old_text";
const RPC_KEY_TARGET_CONTENT: &str = "target_content";
const RPC_KEY_NEW_STRING: &str = "new_string";
const RPC_KEY_NEW_TEXT: &str = "new_text";
const RPC_KEY_REPLACEMENT_CONTENT: &str = "replacement_content";
const RPC_KEY_DIR_PATH: &str = "dir_path";
const WEB_RPC_TERMINAL_ERROR: &str = "terminal_rpc_error";

const BPE_SHORT_ASCII_TOKEN_MAX_BYTES: usize = 6;
const BPE_SUBWORD_BYTES_PER_TOKEN: usize = 4;
const BPE_SUBWORD_CEIL_OFFSET: usize = 3;

const DEFAULT_EXIT_CODE: i32 = 0;
const DEFAULT_REQUEST_ID: u64 = 0;

const STATUS_OK: &str = "ok";
const STATUS_ERROR: &str = "error";

/// RPC type tag for executing an agent tool call inside the web worker / WASM runtime.
pub const WEB_RPC_TOOL_CALL: &str = "tool_call";
/// RPC response tag for a completed agent tool call.
pub const WEB_RPC_TOOL_CALL_RESULT: &str = "tool_call_result";
/// RPC type tag for executing an embedded `MontyRepl` Python script.
pub const WEB_RPC_RUN_SCRIPT: &str = "run_script";
/// RPC type tag for executing a terminal command (`flm-box` shell or `MontyRepl` Python).
pub const WEB_RPC_TERMINAL_EXEC: &str = "terminal_exec";
/// RPC type tag for counting BPE tokens via `flm-tokenizer` on Web/sandboxed targets.
pub const WEB_RPC_COUNT_TOKENS: &str = "count_tokens";
/// RPC type tag for querying workspace roots.
pub const WEB_RPC_WORKSPACE_ROOTS: &str = "workspace_roots";
/// RPC type tag for listing a workspace directory.
pub const WEB_RPC_WORKSPACE_LIST_DIR: &str = "workspace_list_dir";
/// RPC type tag for reading a UTF-8 file from the workspace VFS.
pub const WEB_RPC_WORKSPACE_READ_FILE: &str = "workspace_read_file";
/// RPC type tag for writing a UTF-8 file to the workspace VFS.
pub const WEB_RPC_WORKSPACE_WRITE_FILE: &str = "workspace_write_file";
/// RPC type tag for feeding raw ANSI/VT100 bytes into the session's [`crate::terminal::Vt100Emulator`].
pub const WEB_RPC_VT100_FEED: &str = "vt100_feed";
/// RPC type tag for encoding a structured [`crate::terminal::Vt100InputEvent`] against the session's [`crate::terminal::Vt100Emulator`].
pub const WEB_RPC_VT100_INPUT: &str = "vt100_input";
/// RPC type tag for resizing the session's [`crate::terminal::Vt100Emulator`].
pub const WEB_RPC_VT100_RESIZE: &str = "vt100_resize";
/// RPC type tag for snapshotting the session's [`crate::terminal::Vt100Emulator`].
pub const WEB_RPC_VT100_SNAPSHOT: &str = "vt100_snapshot";

const DEFAULT_WEB_VT100_COLS: u16 = 80;
const DEFAULT_WEB_VT100_ROWS: u16 = 24;

const TOOL_SHELL: &str = "shell";
const TOOL_BASH: &str = "bash";
const TOOL_FLM_BOX: &str = "flm_box";
const TOOL_PYTHON: &str = "python";
const TOOL_MONTY_REPL: &str = "monty_repl";
const TOOL_READ_FILE: &str = "read_file";
const TOOL_FILE_READ: &str = "file_read";
const TOOL_WRITE_FILE: &str = "write_file";
const TOOL_FILE_WRITE: &str = "file_write";
const TOOL_EDIT_FILE: &str = "edit_file";
const TOOL_MULTIEDIT: &str = "multiedit";
const TOOL_LIST_DIR: &str = "list_dir";
const TOOL_GREP: &str = "grep";
const TOOL_SEARCH_FILES: &str = "search_files";
const RPC_KEY_PATTERN: &str = "pattern";
const RPC_KEY_QUERY: &str = "query";

/// Strongly-typed VFS directory entry returned by [`WebTerminalSession::list_dir_entries_typed`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxedVfsDirEntry {
    /// Entry file or directory basename.
    pub name: String,
    /// Path relative to `/workspace`.
    pub path: String,
    /// Full canonical VFS path (`/workspace/...`).
    pub vfs_path: String,
    /// `true` when the entry is a directory.
    pub is_dir: bool,
    /// Size of the file in bytes (`0` for directories).
    pub size_bytes: u64,
}

/// Strongly-typed command block tool result serialized for `shell`, `python`, `grep`, and `vcs_*` tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxedCommandBlockResult {
    /// Execution status (`"ok"` or `"error"`).
    pub status: String,
    /// Normalized tool name.
    pub tool: String,
    /// Process / applet exit code (`0` on success).
    pub exit_code: i32,
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
    /// Combined output stream (`stdout` and `stderr`).
    pub output: String,
    /// Active working directory after command execution.
    pub cwd: String,
}

/// Canonical alias for [`WebTerminalSession`] across platform-agnostic sandboxed targets.
pub type SandboxedToolSession = WebTerminalSession;

/// Returns the default [`TerminalEngineKind`] for browser (`WebWasm`) sessions (`TerminalEngineKind::FlmBox`, `L92.E.1`).
#[must_use]
pub const fn default_web_terminal_engine() -> TerminalEngineKind {
    TerminalEngineKind::FlmBox
}

/// Returns the allowed zero-subprocess [`TerminalEngineKind`]s available on `WebWasm` (`FlmBox` and `MontyRepl`, `L92.E.1`).
#[must_use]
pub fn available_web_terminal_engines() -> Vec<TerminalEngineKind> {
    vec![TerminalEngineKind::FlmBox, TerminalEngineKind::MontyRepl]
}

/// Pending peer-agent message drained from a browser trajectory queue for OPFS enqueueing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebPendingTrajectoryMessage {
    /// Target persisted trajectory/conversation identifier.
    pub trajectory_id: String,
    /// Unique mailbox message identifier.
    pub message_id: String,
    /// Model identifier that originated the peer message.
    pub sender_model_id: String,
    /// Message text payload to inject into the target conversation.
    pub content: String,
    /// Unix epoch timestamp in milliseconds when the message was queued.
    pub timestamp_ms: u64,
}

impl WebPendingTrajectoryMessage {
    /// Formats this pending message using the canonical `<peer_agent_message>` wire envelope.
    #[must_use]
    pub fn format_peer_agent_prompt(&self) -> String {
        format!(
            r#"<peer_agent_message id="{}" sender_model="{}">{}</peer_agent_message>"#,
            self.message_id, self.sender_model_id, self.content
        )
    }
}

/// Stateful zero-subprocess terminal and tool session supporting both `FlmBox` POSIX pipelines and `MontyRepl` Python evaluation (`L92.E.1`).
#[derive(Debug)]
pub struct WebTerminalSession {
    active_engine: TerminalEngineKind,
    pub(crate) flm_box: FlmBoxEngine,
    pub(crate) monty_repl: MontyReplEngine,
    pub(crate) vt100: crate::terminal::Vt100Emulator,
    pub(crate) todo_store: crate::tools::SharedTodoStore,
    pub(crate) memory_store: crate::tools::MemoryStore,
    pub(crate) bookmark_store: crate::bookmarks::BookmarkStore,
    pub(crate) execution_ctx: crate::delivery_guard::AsyncExecutionContext,
    pub(crate) scheduled_python_tool: crate::tools::PythonTool,
    pub(crate) introspection: crate::tools::RuntimeIntrospectionHandle,
    pub(crate) tool_group_state: crate::tools::SharedToolGroupState,
    pub(crate) observation_store: crate::observation::ObservationStore,
    pub(crate) wikipedia_tool: std::sync::Arc<std::sync::RwLock<crate::tools::WikipediaTool>>,
    pub(crate) plan_mode_enabled: bool,
    pub(crate) turn_taint: crate::taint::TurnTaint,
    pub(crate) tainted_vfs_paths: std::collections::HashSet<String>,
    blocks: Vec<TerminalCommandBlock>,
    cwd: PathBuf,
}

impl Default for WebTerminalSession {
    fn default() -> Self {
        Self::new()
    }
}

impl WebTerminalSession {
    /// Creates a new [`WebTerminalSession`] defaulting to [`TerminalEngineKind::FlmBox`].
    #[must_use]
    pub fn new() -> Self {
        let host = HostCapabilities::web_wasm();
        let active_engine = if host.has_native_subprocess {
            TerminalEngineKind::SandboxedShell
        } else {
            default_web_terminal_engine()
        };
        let flm_box = FlmBoxEngine::new();
        let monty_repl = MontyReplEngine::with_shared_vfs(flm_box.vfs().clone());
        let vt100 =
            crate::terminal::Vt100Emulator::new(DEFAULT_WEB_VT100_COLS, DEFAULT_WEB_VT100_ROWS);
        let execution_ctx = crate::delivery_guard::AsyncExecutionContext::new("sandbox_session");
        let introspection =
            crate::tools::RuntimeIntrospectionHandle::new(execution_ctx.history_index.clone())
                .with_supervisor(execution_ctx.subagent_supervisor.clone())
                .with_async_runtime(execution_ctx.runtime.clone())
                .with_mailbox_hub(execution_ctx.mailbox_hub.clone());
        let scheduled_tool_list: [std::sync::Arc<dyn crate::tool::Tool>; 11] = [
            std::sync::Arc::new(crate::mailbox::ListTrajectoriesTool::new(
                execution_ctx.mailbox_hub.clone(),
            )),
            std::sync::Arc::new(crate::mailbox::GrepTrajectoriesTool::new(
                execution_ctx.mailbox_hub.clone(),
            )),
            std::sync::Arc::new(crate::mailbox::ReadTrajectorySliceTool::new(
                execution_ctx.mailbox_hub.clone(),
            )),
            std::sync::Arc::new(
                crate::mailbox::SendAgentMessageTool::new(execution_ctx.mailbox_hub.clone())
                    .with_subagent_supervisor(execution_ctx.subagent_supervisor.clone())
                    .with_runtime(execution_ctx.runtime.clone())
                    .with_sender_id(execution_ctx.run_id.clone()),
            ),
            std::sync::Arc::new(
                crate::mailbox::ListAgentsTool::new(execution_ctx.mailbox_hub.clone())
                    .with_subagent_supervisor(execution_ctx.subagent_supervisor.clone())
                    .with_runtime(execution_ctx.runtime.clone())
                    .with_parent_id(execution_ctx.run_id.clone()),
            ),
            std::sync::Arc::new(crate::tools::ConversationSearchTool::new(
                execution_ctx.history_index.clone(),
            )),
            std::sync::Arc::new(crate::tools::TrajectorySearchTool::new(
                introspection.clone(),
            )),
            std::sync::Arc::new(crate::tools::RuntimeStatusTool::new(introspection.clone())),
            std::sync::Arc::new(
                crate::tools::ManageTasksTool::new(
                    execution_ctx.runtime.clone(),
                    execution_ctx.timer_wheel.clone(),
                )
                .with_subagent_supervisor(execution_ctx.subagent_supervisor.clone())
                .with_mailbox_hub(execution_ctx.mailbox_hub.clone())
                .with_owner_run_id(execution_ctx.run_id.clone())
                .with_clock(std::sync::Arc::clone(&execution_ctx.clock)),
            ),
            std::sync::Arc::new(
                crate::tools::ScheduleTool::new(
                    execution_ctx.run_id.clone(),
                    execution_ctx.timer_wheel.clone(),
                )
                .with_clock(std::sync::Arc::clone(&execution_ctx.clock)),
            ),
            std::sync::Arc::new(
                crate::tools::SpawnSubagentTool::new(
                    crate::policy::Policy::default_desktop(),
                    [
                        crate::permission::Permission::Pure,
                        crate::permission::Permission::ReadLocal,
                    ]
                    .into_iter()
                    .collect(),
                )
                .with_execution_context(execution_ctx.clone()),
            ),
        ];
        let scheduled_py_tools: std::collections::HashMap<
            crate::types::ToolName,
            std::sync::Arc<dyn crate::tool::Tool>,
        > = scheduled_tool_list
            .into_iter()
            .map(|tool| (tool.name().clone(), tool))
            .collect();
        let scheduled_py_tool = crate::tools::PythonTool::new()
            .with_session_store(crate::tools::python::PythonSessionStore::new_isolated())
            .with_subagent_supervisor(execution_ctx.subagent_supervisor.clone())
            .with_async_runtime(execution_ctx.runtime.clone(), execution_ctx.run_id.clone());
        scheduled_py_tool.update_bridge_state(
            scheduled_py_tools,
            crate::policy::Policy::default_desktop(),
            None,
            None,
            false,
        );
        execution_ctx
            .timer_wheel
            .set_python_tool(scheduled_py_tool.clone());
        let observation_store = crate::observation::ObservationStore::default();
        let tool_group_state =
            agentic_tools::build_sandboxed_tool_group_state(&execution_ctx, &observation_store);
        let wikipedia_tool =
            std::sync::Arc::new(std::sync::RwLock::new(crate::tools::WikipediaTool::new()));
        Self {
            active_engine,
            flm_box,
            monty_repl,
            vt100,
            todo_store: crate::tools::SharedTodoStore::new(),
            memory_store: crate::tools::MemoryStore::new(),
            bookmark_store: crate::bookmarks::BookmarkStore::new(),
            execution_ctx,
            scheduled_python_tool: scheduled_py_tool,
            introspection,
            tool_group_state,
            observation_store,
            wikipedia_tool,
            plan_mode_enabled: false,
            turn_taint: crate::taint::TurnTaint::Trusted,
            tainted_vfs_paths: std::collections::HashSet::new(),
            blocks: Vec::new(),
            cwd: PathBuf::from(DEFAULT_WEB_WORKSPACE_CWD),
        }
    }

    /// Attaches an [`crate::backend::InferenceBackend`] to both the session subagent supervisor
    /// and its scheduled Python bridge (`agent.run`/`agent.spawn`/`llm.*`).
    pub fn set_backend(&self, backend: std::sync::Arc<dyn crate::backend::InferenceBackend>) {
        self.execution_ctx
            .set_backend(std::sync::Arc::clone(&backend));
        self.scheduled_python_tool
            .set_inference_backend(Some(backend));
    }

    /// Detaches any [`crate::backend::InferenceBackend`] held by this session and its scheduled
    /// Python bridge.
    pub fn clear_backend(&self) {
        self.execution_ctx.clear_backend();
        self.scheduled_python_tool.set_inference_backend(None);
    }

    /// Hydrates or updates a persisted trajectory in both `history_index` (`conversation_search`)
    /// and `mailbox_hub` (`list_trajectories`, `grep_trajectories`, `read_trajectory_slice`,
    /// `send_message`).
    pub fn sync_trajectory(&self, record: crate::mailbox::IntrospectedTrajectoryRecord) {
        self.execution_ctx.history_index.replace_trajectory_turns(
            record.trajectory_id.clone(),
            record
                .turns
                .iter()
                .map(|t| (t.role.as_str().into(), t.content.clone(), t.timestamp_ms)),
        );
        self.execution_ctx.mailbox_hub.register_trajectory(record);
    }

    /// Removes a deleted trajectory from both `history_index` and `mailbox_hub`.
    pub fn remove_trajectory(&self, trajectory_id: &str) {
        self.execution_ctx
            .history_index
            .replace_trajectory_turns(trajectory_id.to_owned(), std::iter::empty());
        let removed = self
            .execution_ctx
            .mailbox_hub
            .remove_trajectory(trajectory_id);
        tracing::trace!(
            trajectory_id,
            removed,
            "removed trajectory from sandboxed session mailbox hub"
        );
    }

    /// Drains all pending peer-agent messages addressed to persisted browser trajectories.
    #[must_use]
    pub fn drain_pending_trajectory_messages(&self) -> Vec<WebPendingTrajectoryMessage> {
        let now_ms = self.execution_ctx.clock.now_ms();
        let drained = self.execution_ctx.mailbox_hub.drain_all_trajectory_queues();
        let mut cleared_inboxes = std::collections::HashSet::new();
        let mut pending = Vec::with_capacity(drained.len());
        for (trajectory_id, queued) in drained {
            if cleared_inboxes.insert(trajectory_id.clone()) {
                let batch = self.execution_ctx.inbox.drain_messages_bounded(
                    &trajectory_id,
                    SANDBOX_TURN_ID,
                    now_ms,
                );
                tracing::trace!(
                    trajectory_id = %trajectory_id,
                    drained_inbox_items = batch.items.len(),
                    "cleared duplicate trajectory inbox slot during web wakeup drain"
                );
            }
            pending.push(WebPendingTrajectoryMessage {
                trajectory_id,
                message_id: queued.id,
                sender_model_id: queued.sender_model_id,
                content: queued.content,
                timestamp_ms: now_ms,
            });
        }
        pending
    }

    /// Returns whether `/plan` read-only mode (`plan_enter`) is currently active.
    #[must_use]
    pub const fn is_plan_mode_enabled(&self) -> bool {
        self.plan_mode_enabled
    }

    /// Returns the active Biba [`crate::taint::TurnTaint`] tier for this session.
    #[must_use]
    pub const fn turn_taint(&self) -> crate::taint::TurnTaint {
        self.turn_taint
    }

    /// Resets the dynamic [`crate::taint::TurnTaint`] to [`crate::taint::TurnTaint::Trusted`] for a new user turn,
    /// while preserving persistent VFS file taint provenance (`tainted_vfs_paths`) against cross-turn save-then-read laundering.
    pub const fn clear_turn_taint(&mut self) {
        self.turn_taint = crate::taint::TurnTaint::Trusted;
    }

    /// Returns the shared [`crate::delivery_guard::AsyncExecutionContext`] backing timers, background tasks, and subagents.
    #[must_use]
    pub const fn execution_context(&self) -> &crate::delivery_guard::AsyncExecutionContext {
        &self.execution_ctx
    }

    /// Returns the shared [`crate::tools::RuntimeIntrospectionHandle`] backing `runtime_status` and `trajectory_search`.
    #[must_use]
    pub const fn introspection(&self) -> &crate::tools::RuntimeIntrospectionHandle {
        &self.introspection
    }

    /// Returns the shared [`crate::tools::SharedToolGroupState`] backing `discover_tools` and `read_skill`.
    #[must_use]
    pub const fn tool_group_state(&self) -> &crate::tools::SharedToolGroupState {
        &self.tool_group_state
    }

    /// Returns the shared [`crate::observation::ObservationStore`] backing `read_observation`.
    #[must_use]
    pub const fn observation_store(&self) -> &crate::observation::ObservationStore {
        &self.observation_store
    }

    /// Configures a custom HTTP GET transport for the session's `wikipedia` tool.
    pub fn set_wikipedia_transport(&mut self, transport: crate::tools::WikipediaHttpTransport) {
        let mut guard = match self.wikipedia_tool.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = crate::tools::WikipediaTool::new().with_transport(transport);
    }

    /// Advances the session's [`crate::tools::TimerWheelService`] to `override_now_ms` (or current
    /// clock time if `None`) without draining pending inbox messages, returning the evaluated timestamp.
    pub fn advance_timers(&self, override_now_ms: Option<u64>) -> u64 {
        let now_ms = override_now_ms.unwrap_or_else(|| self.execution_ctx.clock.now_ms());
        let fired = self.execution_ctx.timer_wheel.tick(now_ms);
        if !fired.is_empty() {
            tracing::debug!(
                run_id = %self.execution_ctx.run_id,
                fired_count = fired.len(),
                now_ms,
                "sandboxed session timer wheel fired due timers"
            );
        }
        now_ms
    }

    /// Advances the session's [`crate::tools::TimerWheelService`] to `now_ms` (or current clock time if `None`)
    /// and drains all fired timer/task/subagent [`crate::inbox::AgentInboxMessage`] notifications from the inbox.
    #[must_use]
    pub fn tick_timers(
        &self,
        override_now_ms: Option<u64>,
    ) -> Vec<crate::inbox::AgentInboxMessage> {
        let now_ms = self.advance_timers(override_now_ms);
        self.execution_ctx
            .inbox
            .drain_messages(&self.execution_ctx.run_id, SANDBOX_TURN_ID, now_ms)
    }

    /// Advances the session's [`crate::tools::TimerWheelService`] to `override_now_ms` (or current
    /// clock time if `None`) and drains a priority-sorted, budget-bounded
    /// [`crate::inbox_compaction::BoundedInboxBatch`] ready for prompt injection.
    #[must_use]
    pub fn tick_timers_bounded(
        &self,
        override_now_ms: Option<u64>,
    ) -> crate::inbox_compaction::BoundedInboxBatch {
        let now_ms = self.advance_timers(override_now_ms);
        self.execution_ctx.inbox.drain_messages_bounded(
            &self.execution_ctx.run_id,
            SANDBOX_TURN_ID,
            now_ms,
        )
    }

    /// Returns the active [`TerminalEngineKind`].
    #[must_use]
    pub const fn engine_kind(&self) -> TerminalEngineKind {
        self.active_engine
    }

    /// Returns the list of available engines in the browser (`FlmBox`, `MontyRepl`).
    #[must_use]
    pub fn available_engines(&self) -> Vec<TerminalEngineKind> {
        available_web_terminal_engines()
    }

    /// Switches the active terminal engine between [`TerminalEngineKind::FlmBox`] and [`TerminalEngineKind::MontyRepl`].
    ///
    /// # Errors
    /// Returns [`TerminalError::ExecutionFailed`] if an OS subprocess engine (`SandboxedShell` or `PtyHost`) is requested on `WebWasm`.
    pub fn switch_engine(&mut self, kind: TerminalEngineKind) -> Result<(), TerminalError> {
        match kind {
            TerminalEngineKind::FlmBox | TerminalEngineKind::MontyRepl => {
                self.active_engine = kind;
                Ok(())
            }
            TerminalEngineKind::SandboxedShell
            | TerminalEngineKind::PtyHost
            | TerminalEngineKind::TermuxBridge => Err(TerminalError::ExecutionFailed(format!(
                "engine '{kind}' requires OS subprocess support unavailable on WebWasm"
            ))),
        }
    }

    /// Returns the current virtual working directory.
    #[must_use]
    pub fn cwd(&self) -> &Path {
        &self.cwd
    }

    /// Fallibly updates the virtual working directory for both `FlmBox` and `MontyRepl`,
    /// rejecting `\0`, `\r`, `\n`, and paths escaping `/workspace` (`L181.B`).
    ///
    /// # Errors
    /// Returns [`TerminalError::InvalidCwd`] if `raw_cwd` contains control characters or escapes `/workspace`.
    pub(crate) fn apply_rpc_cwd(&mut self, raw_cwd: &str) -> Result<PathBuf, TerminalError> {
        super::error::validate_terminal_cwd_path(Path::new(raw_cwd))?;
        if raw_cwd.is_empty() {
            return Ok(self.cwd.clone());
        }
        let unified = raw_cwd.replace('\\', "/");
        let target = if let Some(rest) = unified.strip_prefix(OPFS_WORKSPACE_URI_PREFIX) {
            let suffix = rest.trim_start_matches('/');
            if suffix.is_empty() {
                DEFAULT_WEB_WORKSPACE_CWD.to_owned()
            } else {
                normalize_vfs_path(DEFAULT_WEB_WORKSPACE_CWD, suffix)
                    .map_err(|err| TerminalError::InvalidCwd(err.to_string()))?
            }
        } else if unified.starts_with('/') {
            normalize_vfs_path(flm_box::ROOT_SLASH, &unified)
                .map_err(|err| TerminalError::InvalidCwd(err.to_string()))?
        } else {
            let base = self.cwd.to_string_lossy();
            normalize_vfs_path(&base, &unified)
                .map_err(|err| TerminalError::InvalidCwd(err.to_string()))?
        };
        let escaped = target != DEFAULT_WEB_WORKSPACE_CWD
            && !target
                .strip_prefix(DEFAULT_WEB_WORKSPACE_CWD)
                .is_some_and(|rest| rest.starts_with('/'));
        if escaped {
            return Err(TerminalError::InvalidCwd(format!(
                "path '{raw_cwd}' escapes workspace root '{DEFAULT_WEB_WORKSPACE_CWD}'"
            )));
        }
        let path = PathBuf::from(&target);
        let applied = self.flm_box.try_set_cwd(&path)?;
        let _py_applied = self.monty_repl.try_set_cwd(&applied)?;
        self.cwd.clone_from(&applied);
        Ok(applied)
    }

    /// Returns all executed [`TerminalCommandBlock`]s in chronological order.
    #[must_use]
    pub fn blocks(&self) -> &[TerminalCommandBlock] {
        &self.blocks
    }

    /// Feeds raw ANSI/`VT100` bytes into the session's [`crate::terminal::Vt100Emulator`],
    /// returning `(pending_replies, frame_snapshot)`.
    #[must_use]
    pub fn vt100_feed(&mut self, bytes: &[u8]) -> (Vec<u8>, crate::terminal::Vt100FrameSnapshot) {
        let replies = self.vt100.process(bytes);
        (replies, self.vt100.take_snapshot())
    }

    /// Encodes a structured [`crate::terminal::Vt100InputEvent`] against live `VT100` modes.
    #[must_use]
    pub fn vt100_input(&mut self, event: &crate::terminal::Vt100InputEvent) -> Vec<u8> {
        self.vt100.encode_input(event)
    }

    /// Resizes the session's [`crate::terminal::Vt100Emulator`] viewport and returns the updated snapshot.
    #[must_use]
    pub fn vt100_resize(&mut self, cols: u16, rows: u16) -> crate::terminal::Vt100FrameSnapshot {
        self.vt100.resize(cols, rows);
        self.vt100.snapshot()
    }

    /// Returns the latest [`crate::terminal::Vt100FrameSnapshot`] when `seq > since_seq`, draining one-shot `OSC 52` payloads.
    #[must_use]
    pub fn vt100_snapshot(
        &mut self,
        since_seq: u64,
    ) -> Option<crate::terminal::Vt100FrameSnapshot> {
        if self.vt100.seq() > since_seq {
            Some(self.vt100.take_snapshot())
        } else {
            None
        }
    }

    /// Executes a command or Python snippet under the currently active engine with zero OS subprocess calls.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if execution fails.
    pub fn exec(&mut self, command: &str) -> Result<TerminalCommandBlock, TerminalError> {
        match self.active_engine {
            TerminalEngineKind::FlmBox => self.exec_shell(command),
            TerminalEngineKind::MontyRepl => self.exec_python(command),
            other => Err(TerminalError::ExecutionFailed(format!(
                "unsupported web terminal engine: {other}"
            ))),
        }
    }

    /// Explicitly executes a POSIX shell pipeline using the `flm-box` engine and updates `cwd`.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if pipeline execution fails.
    pub fn exec_shell(&mut self, command: &str) -> Result<TerminalCommandBlock, TerminalError> {
        let block = self.flm_box.exec(command)?;
        self.cwd = PathBuf::from(&self.flm_box.env().cwd);
        self.blocks.push(block.clone());
        Ok(block)
    }

    /// Explicitly executes a stateful Python snippet using the `MontyRepl` engine
    /// sharing the `/workspace` `InMemoryBoxVfs`, `python_stdlib` modules, and `tools.<name>` agent tools.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if Python evaluation fails.
    pub fn exec_python(&mut self, code: &str) -> Result<TerminalCommandBlock, TerminalError> {
        self.monty_repl.set_cwd(&self.cwd);
        let mut repl_engine = std::mem::replace(
            &mut self.monty_repl,
            MontyReplEngine::empty_placeholder(self.flm_box.vfs().clone()),
        );
        let block = repl_engine.exec_with_tool_dispatcher(
            code,
            Some(&mut |tool_name, params| self.execute_tool_call(tool_name, params)),
        );
        self.cwd = repl_engine.cwd().to_path_buf();
        self.monty_repl = repl_engine;
        self.flm_box.set_cwd(&self.cwd);
        self.blocks.push(block.clone());
        Ok(block)
    }

    /// Normalizes a workspace path (`"notes.txt"`, `"/workspace/notes.txt"`, or `"opfs://workspace/notes.txt"`)
    /// into a canonical VFS path rooted under `/workspace`.
    ///
    /// # Errors
    /// Returns an error string if path normalization fails or escapes the root.
    pub fn resolve_workspace_path(&self, raw_path: &str) -> Result<String, String> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty()
            || trimmed == "/"
            || trimmed == DEFAULT_WEB_WORKSPACE_CWD
            || trimmed == OPFS_WORKSPACE_URI_PREFIX
        {
            return Ok(DEFAULT_WEB_WORKSPACE_CWD.to_owned());
        }
        let stripped = if let Some(rest) = trimmed.strip_prefix(OPFS_WORKSPACE_URI_PREFIX) {
            rest.trim_start_matches('/')
        } else if let Some(rest) = trimmed.strip_prefix(DEFAULT_WEB_WORKSPACE_CWD) {
            rest.trim_start_matches('/')
        } else {
            trimmed.trim_start_matches('/')
        };
        if stripped.is_empty() {
            return Ok(DEFAULT_WEB_WORKSPACE_CWD.to_owned());
        }
        let base_cwd = self.cwd.to_string_lossy();
        let norm = normalize_vfs_path(&base_cwd, stripped).map_err(|err| err.to_string())?;
        if norm != DEFAULT_WEB_WORKSPACE_CWD
            && !norm.starts_with(&format!("{DEFAULT_WEB_WORKSPACE_CWD}/"))
        {
            return Err(format!(
                "path '{raw_path}' escapes workspace root '{DEFAULT_WEB_WORKSPACE_CWD}'"
            ));
        }
        Ok(norm)
    }

    /// Reads a UTF-8 file from the in-memory `BoxVfs`.
    ///
    /// # Errors
    /// Returns a descriptive error string if the file does not exist or is not UTF-8.
    pub fn read_file_utf8(&self, raw_path: &str) -> Result<String, String> {
        let norm_path = self.resolve_workspace_path(raw_path)?;
        self.flm_box
            .vfs()
            .read_to_string(&norm_path)
            .map_err(|err| err.to_string())
    }

    /// Writes a UTF-8 file into the in-memory `BoxVfs`, creating parent directories automatically.
    ///
    /// # Errors
    /// Returns a descriptive error string if the path is invalid or refers to a directory.
    pub fn write_file_utf8(&mut self, raw_path: &str, content: &str) -> Result<usize, String> {
        let norm_path = self.resolve_workspace_path(raw_path)?;
        let bytes = content.as_bytes();
        self.flm_box
            .vfs()
            .write_file(&norm_path, bytes)
            .map_err(|err| err.to_string())?;
        if self.turn_taint.is_tainted() {
            self.tainted_vfs_paths.insert(norm_path);
        }
        Ok(bytes.len())
    }

    /// Replaces `old_text` with `new_text` inside a UTF-8 file in the `BoxVfs`.
    ///
    /// # Errors
    /// Returns an error string if the file cannot be read or `old_text` is not found.
    pub fn edit_file_utf8(
        &mut self,
        raw_path: &str,
        old_text: &str,
        new_text: &str,
    ) -> Result<usize, String> {
        self.apply_text_edits(raw_path, &[(old_text.to_owned(), new_text.to_owned())])
    }

    /// Applies one or more `(old_text, new_text)` replacements atomically to `raw_path` in the `BoxVfs`.
    ///
    /// # Errors
    /// Returns an error string if the file cannot be read or any non-empty `old_text` is missing.
    pub fn apply_text_edits(
        &mut self,
        raw_path: &str,
        edits: &[(String, String)],
    ) -> Result<usize, String> {
        let mut working = self.read_file_utf8(raw_path)?;
        for (old_text, new_text) in edits {
            if !old_text.is_empty() && !working.contains(old_text.as_str()) {
                return Err(format!(
                    "target snippet not found in '{raw_path}' ({} chars)",
                    old_text.len()
                ));
            }
            working = if old_text.is_empty() {
                format!("{working}{new_text}")
            } else {
                working.replacen(old_text.as_str(), new_text.as_str(), 1)
            };
        }
        self.write_file_utf8(raw_path, &working)
    }

    /// Lists strongly-typed directory entries at `raw_path` from the `BoxVfs`.
    ///
    /// # Errors
    /// Returns an error string if path normalization fails.
    pub fn list_dir_entries_typed(
        &self,
        raw_path: &str,
    ) -> Result<Vec<SandboxedVfsDirEntry>, String> {
        let norm_path = self.resolve_workspace_path(raw_path)?;
        let vfs = self.flm_box.vfs();
        if !vfs.exists(&norm_path) {
            return Ok(Vec::new());
        }
        let entries = vfs.list_dir(&norm_path).map_err(|err| err.to_string())?;
        let prefix = format!("{DEFAULT_WEB_WORKSPACE_CWD}/");
        Ok(entries
            .into_iter()
            .map(|entry| {
                let rel_path = entry
                    .path
                    .strip_prefix(&prefix)
                    .unwrap_or(&entry.name)
                    .to_owned();
                let is_dir = entry.is_dir();
                SandboxedVfsDirEntry {
                    name: entry.name,
                    path: rel_path,
                    vfs_path: entry.path,
                    is_dir,
                    size_bytes: entry.size_bytes,
                }
            })
            .collect())
    }

    /// Lists directory entries at `raw_path` from the `BoxVfs` as JSON values.
    ///
    /// # Errors
    /// Returns an error string if path normalization fails.
    pub fn list_dir_entries(&self, raw_path: &str) -> Result<Vec<Value>, String> {
        let typed = self.list_dir_entries_typed(raw_path)?;
        typed
            .into_iter()
            .map(|entry| serde_json::to_value(entry).map_err(|err| err.to_string()))
            .collect()
    }

    /// Executes a structured agent tool call against the live `FlmBoxEngine`, `MontyReplEngine`, and `BoxVfs`.
    #[must_use]
    pub fn execute_tool_call(&mut self, tool_name: &str, params: &Value) -> Value {
        let normalized = tool_name.trim().to_ascii_lowercase();
        if self.plan_mode_enabled && tools::is_denied_in_plan_mode(&normalized) {
            return tools::denied_in_plan_mode_json(&normalized);
        }
        if let Some(taint_err) = self.check_taint_gate(&normalized, params) {
            return taint_err;
        }
        let raw_result = match normalized.as_str() {
            TOOL_SHELL | TOOL_BASH | TOOL_FLM_BOX | WEB_RPC_TERMINAL_EXEC => {
                let cmd = extract_str_param_or_empty(
                    params,
                    &[RPC_KEY_COMMAND, RPC_KEY_CMD, RPC_KEY_CODE],
                );
                let engine_override = extract_str_param(params, &[RPC_KEY_ENGINE]);
                let exec_res = if engine_override.as_deref().is_some_and(|e| {
                    e.eq_ignore_ascii_case(TOOL_PYTHON) || e.eq_ignore_ascii_case(TOOL_MONTY_REPL)
                }) {
                    self.exec_python(&cmd)
                } else {
                    self.exec_shell(&cmd)
                }
                .map(|block| format_block_tool_result(&normalized, &block, self.cwd()));
                match exec_res {
                    Ok(res) => res,
                    Err(err) => wire::serialize_wire_value(&wire::ToolErrorWire {
                        status: STATUS_ERROR,
                        tool: &normalized,
                        error: err.to_string(),
                    }),
                }
            }
            TOOL_PYTHON | WEB_RPC_RUN_SCRIPT | TOOL_MONTY_REPL => {
                self.execute_script_or_python_tool(&normalized, params)
            }
            _ => self.execute_vfs_tool_call(&normalized, params),
        };
        tools::sanitize_tool_result_value(raw_result)
    }

    fn execute_script_or_python_tool(&mut self, normalized: &str, params: &Value) -> Value {
        let raw_code =
            extract_str_param_or_empty(params, &[RPC_KEY_CODE, RPC_KEY_SCRIPT, RPC_KEY_COMMAND]);
        let code = if normalized == WEB_RPC_RUN_SCRIPT
            && !raw_code.contains('\n')
            && !raw_code.trim().is_empty()
        {
            match self.read_file_utf8(raw_code.trim()) {
                Ok(file_source) => file_source,
                Err(err) => {
                    tracing::debug!(
                        path = raw_code.trim(),
                        error = %err,
                        "run_script target is inline source rather than an existing VFS file"
                    );
                    raw_code
                }
            }
        } else {
            raw_code
        };
        let use_shell = normalized == WEB_RPC_RUN_SCRIPT
            && params
                .get(RPC_KEY_ARGS)
                .and_then(|a| a.get(RPC_KEY_RUNNER))
                .and_then(Value::as_str)
                == Some(SCRIPT_RUNNER_SYSTEM_SHELL);
        let exec_res = if use_shell {
            self.exec_shell(&code)
        } else {
            self.exec_python(&code)
        };
        match exec_res {
            Ok(block) => format_block_tool_result(normalized, &block, self.cwd()),
            Err(err) => wire::serialize_wire_value(&wire::ToolErrorWire {
                status: STATUS_ERROR,
                tool: normalized,
                error: err.to_string(),
            }),
        }
    }

    fn execute_vfs_tool_call(&mut self, normalized: &str, params: &Value) -> Value {
        match normalized {
            TOOL_READ_FILE | TOOL_FILE_READ | WEB_RPC_WORKSPACE_READ_FILE => {
                let path = extract_str_param_or_empty(
                    params,
                    &[RPC_KEY_PATH, RPC_KEY_FILE_PATH, RPC_KEY_TARGET_FILE],
                );
                let is_tainted_path = self
                    .resolve_workspace_path(&path)
                    .is_ok_and(|norm| self.tainted_vfs_paths.contains(&norm));
                match self.read_file_utf8(&path) {
                    Ok(content) => {
                        let effective_content = if is_tainted_path {
                            let tier = if crate::hardening::has_injection_delimiters(&content) {
                                crate::taint::TurnTaint::HostileQuarantined
                            } else {
                                crate::taint::TurnTaint::UntrustedNetwork
                            };
                            self.turn_taint.escalate(tier);
                            crate::quarantine::quarantine_output_idempotent(&content)
                        } else {
                            content
                        };
                        wire::serialize_wire_value(&wire::ReadFileOkWire {
                            status: STATUS_OK,
                            tool: normalized,
                            path: &path,
                            content: effective_content,
                            tainted: is_tainted_path,
                        })
                    }
                    Err(err) => wire::serialize_wire_value(&wire::PathToolErrorWire {
                        status: STATUS_ERROR,
                        tool: normalized,
                        path: &path,
                        error: &err,
                    }),
                }
            }
            TOOL_WRITE_FILE | TOOL_FILE_WRITE | WEB_RPC_WORKSPACE_WRITE_FILE => {
                let path = extract_str_param_or_empty(
                    params,
                    &[RPC_KEY_PATH, RPC_KEY_FILE_PATH, RPC_KEY_TARGET_FILE],
                );
                let content = extract_str_param_or_empty(
                    params,
                    &[RPC_KEY_CONTENT, RPC_KEY_TEXT, RPC_KEY_CODE_CONTENT],
                );
                match self.write_file_utf8(&path, &content) {
                    Ok(bytes_written) => wire::serialize_wire_value(&wire::BytesWrittenOkWire {
                        status: STATUS_OK,
                        tool: normalized,
                        path: &path,
                        bytes_written,
                    }),
                    Err(err) => wire::serialize_wire_value(&wire::PathToolErrorWire {
                        status: STATUS_ERROR,
                        tool: normalized,
                        path: &path,
                        error: &err,
                    }),
                }
            }
            TOOL_EDIT_FILE => {
                let path = extract_str_param_or_empty(
                    params,
                    &[RPC_KEY_PATH, RPC_KEY_FILE_PATH, RPC_KEY_TARGET_FILE],
                );
                let old_text = extract_str_param_or_empty(
                    params,
                    &[RPC_KEY_OLD_STRING, RPC_KEY_OLD_TEXT, RPC_KEY_TARGET_CONTENT],
                );
                let new_text = extract_str_param_or_empty(
                    params,
                    &[
                        RPC_KEY_NEW_STRING,
                        RPC_KEY_NEW_TEXT,
                        RPC_KEY_REPLACEMENT_CONTENT,
                        RPC_KEY_CONTENT,
                    ],
                );
                match self.edit_file_utf8(&path, &old_text, &new_text) {
                    Ok(bytes_written) => wire::serialize_wire_value(&wire::BytesWrittenOkWire {
                        status: STATUS_OK,
                        tool: normalized,
                        path: &path,
                        bytes_written,
                    }),
                    Err(err) => wire::serialize_wire_value(&wire::PathToolErrorWire {
                        status: STATUS_ERROR,
                        tool: normalized,
                        path: &path,
                        error: &err,
                    }),
                }
            }
            TOOL_MULTIEDIT => self.execute_multiedit_tool_call(normalized, params),
            TOOL_GREP | TOOL_SEARCH_FILES => self.execute_grep_tool_call(normalized, params),
            TOOL_LIST_DIR | WEB_RPC_WORKSPACE_LIST_DIR => {
                let path = extract_str_param(params, &[RPC_KEY_PATH, RPC_KEY_DIR_PATH])
                    .unwrap_or_else(|| DEFAULT_WEB_WORKSPACE_CWD.to_owned());
                match self.list_dir_entries_typed(&path) {
                    Ok(entries) => wire::serialize_wire_value(&wire::ListDirOkWire {
                        status: STATUS_OK,
                        tool: normalized,
                        path: &path,
                        entries,
                    }),
                    Err(err) => wire::serialize_wire_value(&wire::PathToolErrorWire {
                        status: STATUS_ERROR,
                        tool: normalized,
                        path: &path,
                        error: &err,
                    }),
                }
            }
            WEB_RPC_WORKSPACE_ROOTS => {
                let cwd_str = self.cwd.to_string_lossy();
                wire::serialize_wire_value(&wire::WorkspaceRootsToolWire {
                    status: STATUS_OK,
                    tool: normalized,
                    roots: [OPFS_WORKSPACE_URI_PREFIX, DEFAULT_WEB_WORKSPACE_CWD],
                    cwd: &cwd_str,
                })
            }
            other => self.execute_extended_tool_call(other, params),
        }
    }
}

pub(crate) fn extract_str_param(params: &Value, keys: &[&str]) -> Option<String> {
    let obj = params.as_object()?;
    for key in keys {
        if let Some(val) = obj.get(*key) {
            if let Some(s) = val.as_str() {
                return Some(s.to_owned());
            }
            if !val.is_null() {
                return Some(val.to_string());
            }
        }
    }
    None
}

pub(crate) fn extract_str_param_or_empty(params: &Value, keys: &[&str]) -> String {
    if let Some(val) = extract_str_param(params, keys) {
        return val;
    }
    String::new()
}

pub(super) const fn resolve_block_exit_code(block: &TerminalCommandBlock) -> i32 {
    match block.exit_code {
        Some(code) => code,
        None => DEFAULT_EXIT_CODE,
    }
}

/// Formats a [`TerminalCommandBlock`] into a strongly-typed [`SandboxedCommandBlockResult`].
#[must_use]
pub fn format_block_tool_result_typed(
    tool: &str,
    block: &TerminalCommandBlock,
    cwd: &Path,
) -> SandboxedCommandBlockResult {
    let stdout = block.stdout_lossy().into_owned();
    let stderr = block.stderr_lossy().into_owned();
    let exit_code = resolve_block_exit_code(block);
    let combined = if stderr.is_empty() {
        stdout.clone()
    } else if stdout.is_empty() {
        stderr.clone()
    } else {
        format!("{stdout}\n{stderr}")
    };
    SandboxedCommandBlockResult {
        status: if exit_code == 0 {
            STATUS_OK.to_owned()
        } else {
            STATUS_ERROR.to_owned()
        },
        tool: tool.to_owned(),
        exit_code,
        stdout,
        stderr,
        output: combined,
        cwd: cwd.to_string_lossy().into_owned(),
    }
}

pub(crate) fn format_block_tool_result(
    tool: &str,
    block: &TerminalCommandBlock,
    cwd: &Path,
) -> Value {
    let typed = format_block_tool_result_typed(tool, block, cwd);
    wire::serialize_wire_value(&typed)
}
