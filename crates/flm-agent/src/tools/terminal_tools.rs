#![forbid(unsafe_code)]
//! First-class `#[llm_tool]` bidirectional terminal tools (`terminal_read`, `terminal_exec`, `terminal_send_input`)
//! with per-session `share_with_agent: bool` privacy gate (`L92.C.1`).

use std::{
    path::PathBuf,
    sync::{Arc, RwLock},
};

use flm_common::terminal::TerminalEngineKind;
use serde::{Deserialize, Serialize};

pub use crate::{
    names::{TOOL_NAME_TERMINAL_EXEC, TOOL_NAME_TERMINAL_READ, TOOL_NAME_TERMINAL_SEND_INPUT},
    terminal::{
        CommandBlockId, DEFAULT_TERMINAL_SESSION_ID, DiagnosticSlice, TerminalBlockStatus,
        TerminalCommandBlock, TerminalControlSignal, TerminalExecutionOrigin,
        TerminalExecutionSink, TerminalSendInputOutcome, UserTerminalSession,
    },
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    types::ToolName,
};

/// Default number of recent command blocks returned by `terminal_read` when `last_n_blocks` is omitted.
pub const DEFAULT_TERMINAL_READ_LAST_N_BLOCKS: usize = 10;

/// Maximum number of command blocks returned in a single `terminal_read` call.
pub const MAX_TERMINAL_READ_LAST_N_BLOCKS: usize = 50;

const PRIVACY_GATE_DENIED_REASON: &str =
    "terminal session privacy gate (share_with_agent == false) blocks agent access";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
enum TerminalEngineJsonSchema {
    FlmBox,
    MontyRepl,
    SandboxedShell,
    PtyHost,
}

/// Shared handle resolving either the active [`TerminalExecutionSink`] on [`crate::delivery_guard::AsyncExecutionContext`]
/// or a shared per-registry [`UserTerminalSession`] fallback (`L92.C.1`).
#[derive(Debug, Clone)]
pub struct SharedTerminalSinkHandle {
    sink_slot: Arc<RwLock<Option<Arc<dyn TerminalExecutionSink>>>>,
    fallback_session: Arc<UserTerminalSession>,
}

impl Default for SharedTerminalSinkHandle {
    fn default() -> Self {
        Self::new(
            Arc::new(RwLock::new(None)),
            Arc::new(UserTerminalSession::new()),
        )
    }
}

impl SharedTerminalSinkHandle {
    /// Creates a new [`SharedTerminalSinkHandle`] backed by `sink_slot` and `fallback_session`.
    #[must_use]
    pub const fn new(
        sink_slot: Arc<RwLock<Option<Arc<dyn TerminalExecutionSink>>>>,
        fallback_session: Arc<UserTerminalSession>,
    ) -> Self {
        Self {
            sink_slot,
            fallback_session,
        }
    }

    /// Resolves the active [`TerminalExecutionSink`].
    #[must_use]
    pub fn resolve(&self) -> Arc<dyn TerminalExecutionSink> {
        let slot_opt = match self.sink_slot.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        slot_opt.unwrap_or_else(|| self.fallback_session.clone())
    }

    /// Returns a reference to the fallback [`UserTerminalSession`].
    #[must_use]
    pub const fn fallback_session(&self) -> &Arc<UserTerminalSession> {
        &self.fallback_session
    }

    /// Returns `true` if the active terminal session permits agent access (`share_with_agent == true`).
    #[must_use]
    pub fn is_shared_with_agent(&self) -> bool {
        self.resolve().is_shared_with_agent() && self.fallback_session.is_shared_with_agent()
    }

    /// Sets `share_with_agent` on both the active sink and the fallback session.
    pub fn set_share_with_agent(&self, share: bool) {
        self.fallback_session.set_share_with_agent(share);
        let active_sink = match self.sink_slot.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        if let Some(sink) = active_sink {
            sink.set_share_with_agent(share);
        }
    }
}

fn ensure_privacy_gate_open(
    handle: &SharedTerminalSinkHandle,
    tool_name: &str,
    permission: Permission,
) -> Result<Arc<dyn TerminalExecutionSink>, ToolError> {
    let sink = handle.resolve();
    if !sink.is_shared_with_agent() || !handle.fallback_session.is_shared_with_agent() {
        return Err(ToolError::PermissionDenied {
            name: ToolName::new(tool_name),
            permission,
            reason: PRIVACY_GATE_DENIED_REASON.to_owned(),
        });
    }
    Ok(sink)
}

fn format_block_status(status: TerminalBlockStatus) -> String {
    match status {
        TerminalBlockStatus::Running => "running".to_owned(),
        TerminalBlockStatus::Succeeded => "succeeded".to_owned(),
        TerminalBlockStatus::Failed { .. } => "failed".to_owned(),
        TerminalBlockStatus::Cancelled => "cancelled".to_owned(),
    }
}

fn slice_lines_1_indexed(text: &str, start_line: Option<usize>, end_line: Option<usize>) -> String {
    if start_line.is_none() && end_line.is_none() {
        return text.to_owned();
    }
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return String::new();
    }
    let start_idx = start_line.unwrap_or(1).saturating_sub(1).min(lines.len());
    let end_idx = end_line.unwrap_or(lines.len()).min(lines.len());
    if start_idx >= end_idx {
        return String::new();
    }
    lines.get(start_idx..end_idx).unwrap_or(&[]).join("\n")
}

/// Strongly-typed arguments for `#[llm_tool] terminal_read` (`L92.C.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TerminalReadArgs {
    /// Optional target terminal session ID (defaults to `"workspace_default"`).
    #[serde(default)]
    pub session_id: Option<String>,
    /// Specific command block ID (`CommandBlockId`) to inspect.
    #[serde(default)]
    pub block_id: Option<u64>,
    /// Optional 1-indexed inclusive start line when reading a block's output range.
    #[serde(default)]
    pub start_line: Option<usize>,
    /// Optional 1-indexed inclusive end line when reading a block's output range.
    #[serde(default)]
    pub end_line: Option<usize>,
    /// Number of recent command blocks to return when `block_id` is omitted (default `10`, max `50`).
    #[serde(default)]
    pub last_n_blocks: Option<usize>,
    /// When `true`, returns only failing blocks (`exit_code != 0`) or blocks containing parsed diagnostics.
    #[serde(default, alias = "errors_only")]
    pub diagnostics_only: Option<bool>,
}

/// Summary view of a single [`TerminalCommandBlock`] returned by `terminal_read` (`L92.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalBlockSummary {
    /// Monotonic block identifier.
    pub block_id: u64,
    /// Execution engine (`flm_box`, `monty_repl`, `sandboxed_shell`, `pty_host`).
    pub engine: TerminalEngineKind,
    /// Executed command or Python snippet.
    pub command: String,
    /// Provenance label (`user_interactive`, `agent_shell`, `agent_python`, `subagent`).
    pub origin: String,
    /// Lifecycle status (`running`, `succeeded`, `failed`, `cancelled`).
    pub status: String,
    /// Exit status code if finished.
    pub exit_code: Option<i32>,
    /// Duration in milliseconds.
    pub duration_ms: u64,
    /// Sanitized output text (or line range slice).
    pub output: String,
    /// Parsed compiler and traceback diagnostics extracted from this block.
    pub diagnostics: Vec<DiagnosticSlice>,
}

/// Structured result returned by `#[llm_tool] terminal_read` (`L92.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalReadResult {
    /// Active terminal session identifier.
    pub session_id: String,
    /// Current working directory of the terminal session.
    pub cwd: String,
    /// Whether `share_with_agent` is enabled.
    pub share_with_agent: bool,
    /// Number of blocks returned.
    pub block_count: usize,
    /// Returned command blocks.
    pub blocks: Vec<TerminalBlockSummary>,
    /// Flattened list of parsed diagnostics across the returned blocks.
    pub diagnostics: Vec<DiagnosticSlice>,
}

/// First-class `#[llm_tool] terminal_read` tool (`Permission::ReadLocal`, `L92.C.1`).
#[derive(Debug, Clone)]
pub struct TerminalReadTool {
    spec: ToolSpec,
    handle: SharedTerminalSinkHandle,
}

/// Compatibility type alias matching `ReadTerminalTool` in architecture docs (`L92.C.1`).
pub type ReadTerminalTool = TerminalReadTool;

impl Default for TerminalReadTool {
    fn default() -> Self {
        Self::new(SharedTerminalSinkHandle::default())
    }
}

impl TerminalReadTool {
    /// Creates a new [`TerminalReadTool`] bound to `handle`.
    #[must_use]
    pub fn new(handle: SharedTerminalSinkHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_terminal_read_description(),
        )
        .with_idempotent(true);
        Self { spec, handle }
    }

    /// Creates a [`TerminalReadTool`] backed directly by a [`TerminalExecutionSink`].
    #[must_use]
    pub fn with_sink(sink: Arc<dyn TerminalExecutionSink>) -> Self {
        let handle = SharedTerminalSinkHandle::new(
            Arc::new(RwLock::new(Some(sink))),
            Arc::new(UserTerminalSession::new()),
        );
        Self::new(handle)
    }

    /// Returns the shared terminal sink handle.
    #[must_use]
    pub const fn handle(&self) -> &SharedTerminalSinkHandle {
        &self.handle
    }
}

crate::impl_rust_tool_for!(
    TerminalReadTool,
    TerminalReadArgs,
    TOOL_NAME_TERMINAL_READ,
    "Read recent user terminal command blocks, specific block output line ranges, or parsed diagnostics",
    crate::prompts::render_tool_terminal_read_description
);

impl Tool for TerminalReadTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: TerminalReadArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: format!("invalid terminal_read arguments: {err}"),
            })?;

        let sink =
            ensure_privacy_gate_open(&self.handle, TOOL_NAME_TERMINAL_READ, Permission::ReadLocal)?;
        let diagnostics_only = parsed.diagnostics_only.is_some_and(|v| v);

        let selected_blocks: Vec<TerminalCommandBlock> = if let Some(target_id) = parsed.block_id {
            let block =
                sink.block(CommandBlockId::new(target_id))
                    .ok_or_else(|| ToolError::NotFound {
                        name: self.spec.name.clone(),
                        detail: format!("terminal command block #{target_id} not found"),
                    })?;
            vec![block]
        } else {
            let limit = parsed
                .last_n_blocks
                .unwrap_or(DEFAULT_TERMINAL_READ_LAST_N_BLOCKS)
                .clamp(1, MAX_TERMINAL_READ_LAST_N_BLOCKS);
            let all = sink.blocks();
            let filtered: Vec<TerminalCommandBlock> = all
                .into_iter()
                .filter(|b| {
                    if diagnostics_only {
                        !b.is_success() || !b.diagnostics.is_empty()
                    } else {
                        true
                    }
                })
                .collect();
            let skip = filtered.len().saturating_sub(limit);
            filtered.into_iter().skip(skip).collect()
        };

        let mut summaries = Vec::with_capacity(selected_blocks.len());
        let mut all_diagnostics = Vec::new();
        for b in selected_blocks {
            let raw_out = b.combined_output();
            let sliced = slice_lines_1_indexed(&raw_out, parsed.start_line, parsed.end_line);
            let sanitized_out = crate::hardening::neutralize_chatml_delimiters(&sliced);
            for diag in &b.diagnostics {
                all_diagnostics.push(diag.clone());
            }
            summaries.push(TerminalBlockSummary {
                block_id: b.id.as_u64(),
                engine: b.engine,
                command: b.command.clone(),
                origin: b.origin.kind_label().to_owned(),
                status: format_block_status(b.status()),
                exit_code: b.exit_code,
                duration_ms: b.duration_ms,
                output: sanitized_out,
                diagnostics: b.diagnostics,
            });
        }

        let res = TerminalReadResult {
            session_id: parsed
                .session_id
                .unwrap_or_else(|| sink.session_id().to_owned()),
            cwd: sink.current_cwd().display().to_string(),
            share_with_agent: true,
            block_count: summaries.len(),
            blocks: summaries,
            diagnostics: all_diagnostics,
        };

        serde_json::to_value(res).map_err(|err| ToolError::Internal {
            name: self.spec.name.clone(),
            message: format!("failed serializing terminal_read result: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Strongly-typed arguments for `#[llm_tool] terminal_exec` (`L92.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TerminalExecArgs {
    /// Command, shell pipeline, or Python snippet to execute visibly in `UserTerminalSession`.
    pub command: String,
    /// Optional terminal execution engine (`flm_box`, `monty_repl`, `sandboxed_shell`, `pty_host`).
    #[serde(default)]
    #[schemars(with = "Option<TerminalEngineJsonSchema>")]
    pub engine: Option<TerminalEngineKind>,
    /// Optional working directory override.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Whether to wait for command completion before returning (default `true`).
    #[serde(default)]
    pub await_completion: Option<bool>,
}

/// Structured result returned by `#[llm_tool] terminal_exec` (`L92.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalExecResult {
    /// Assigned command block identifier (`CommandBlockId`).
    pub block_id: u64,
    /// Engine that executed the command (`flm_box`, `monty_repl`, `sandboxed_shell`, `pty_host`).
    pub engine: TerminalEngineKind,
    /// Command or Python snippet executed.
    pub command: String,
    /// Lifecycle status (`succeeded`, `failed`, `running`, `cancelled`).
    pub status: String,
    /// Exit status code (`0` on success).
    pub exit_code: Option<i32>,
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
    /// Combined output stream.
    pub combined_output: String,
    /// Execution duration in milliseconds.
    pub duration_ms: u64,
    /// Parsed compiler or runtime error diagnostics.
    pub diagnostics: Vec<DiagnosticSlice>,
}

/// First-class `#[llm_tool] terminal_exec` tool (`Permission::SHELL_EXEC`, `L92.C.1`).
#[derive(Debug, Clone)]
pub struct TerminalExecTool {
    spec: ToolSpec,
    handle: SharedTerminalSinkHandle,
}

/// Compatibility type alias matching `ExecuteInTerminalTool` in architecture docs (`L92.C.1`).
pub type ExecuteInTerminalTool = TerminalExecTool;

impl Default for TerminalExecTool {
    fn default() -> Self {
        Self::new(SharedTerminalSinkHandle::default())
    }
}

impl TerminalExecTool {
    /// Creates a new [`TerminalExecTool`] bound to `handle`.
    #[must_use]
    pub fn new(handle: SharedTerminalSinkHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_terminal_exec_description(),
        );
        Self { spec, handle }
    }

    /// Creates a [`TerminalExecTool`] backed directly by a [`TerminalExecutionSink`].
    #[must_use]
    pub fn with_sink(sink: Arc<dyn TerminalExecutionSink>) -> Self {
        let handle = SharedTerminalSinkHandle::new(
            Arc::new(RwLock::new(Some(sink))),
            Arc::new(UserTerminalSession::new()),
        );
        Self::new(handle)
    }
}

crate::impl_rust_tool_for!(
    TerminalExecTool,
    TerminalExecArgs,
    TOOL_NAME_TERMINAL_EXEC,
    "Execute a shell command, flm-box pipeline, or Python snippet visibly inside the active user terminal session",
    crate::prompts::render_tool_terminal_exec_description
);

impl Tool for TerminalExecTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::SHELL_EXEC
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: TerminalExecArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: format!("invalid terminal_exec arguments: {err}"),
            })?;

        if parsed.command.trim().is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: "command must not be empty".to_owned(),
            });
        }

        let sink = ensure_privacy_gate_open(
            &self.handle,
            TOOL_NAME_TERMINAL_EXEC,
            Permission::SHELL_EXEC,
        )?;
        let default_engine = if cfg!(any(target_os = "android", target_os = "ios")) {
            TerminalEngineKind::FlmBox
        } else {
            TerminalEngineKind::SandboxedShell
        };
        let engine = parsed.engine.unwrap_or(default_engine);
        let origin = if engine == TerminalEngineKind::MontyRepl {
            TerminalExecutionOrigin::AgentPython {
                tool_call_id: TOOL_NAME_TERMINAL_EXEC.to_owned(),
            }
        } else {
            TerminalExecutionOrigin::AgentShell {
                tool_call_id: TOOL_NAME_TERMINAL_EXEC.to_owned(),
            }
        };
        let cwd_buf = parsed.cwd.as_deref().map(PathBuf::from);
        if parsed.await_completion == Some(false) {
            tracing::debug!(command = %parsed.command, "terminal_exec invoked with await_completion=false");
        }

        let block = sink
            .exec_in_terminal(origin, engine, &parsed.command, cwd_buf.as_deref())
            .map_err(|err| ToolError::ExecutionFailed {
                name: self.spec.name.clone(),
                message: err.to_string(),
            })?;

        let stdout = crate::hardening::neutralize_chatml_delimiters(&block.stdout_lossy());
        let stderr = crate::hardening::neutralize_chatml_delimiters(&block.stderr_lossy());
        let combined = crate::hardening::neutralize_chatml_delimiters(&block.combined_output());

        let res = TerminalExecResult {
            block_id: block.id.as_u64(),
            engine: block.engine,
            command: block.command.clone(),
            status: format_block_status(block.status()),
            exit_code: block.exit_code,
            stdout,
            stderr,
            combined_output: combined,
            duration_ms: block.duration_ms,
            diagnostics: block.diagnostics,
        };

        serde_json::to_value(res).map_err(|err| ToolError::Internal {
            name: self.spec.name.clone(),
            message: format!("failed serializing terminal_exec result: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Strongly-typed arguments for `#[llm_tool] terminal_send_input` (`L92.C.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TerminalSendInputArgs {
    /// Optional target running block ID (`CommandBlockId`); defaults to the latest running block.
    #[serde(default)]
    pub block_id: Option<u64>,
    /// Stdin text payload to write to the running process or PTY.
    #[serde(default, alias = "stdin", alias = "text")]
    pub input: Option<String>,
    /// Control signal (`SIGINT`, `SIGTERM`, `SIGKILL`, `EOF`) to deliver to the block or PTY.
    #[serde(default)]
    pub signal: Option<TerminalControlSignal>,
}

/// First-class `#[llm_tool] terminal_send_input` tool (`Permission::SHELL_EXEC`, `L92.C.1`).
#[derive(Debug, Clone)]
pub struct TerminalSendInputTool {
    spec: ToolSpec,
    handle: SharedTerminalSinkHandle,
}

/// Compatibility type alias matching `SendTerminalInputTool` in architecture docs (`L92.C.1`).
pub type SendTerminalInputTool = TerminalSendInputTool;

impl Default for TerminalSendInputTool {
    fn default() -> Self {
        Self::new(SharedTerminalSinkHandle::default())
    }
}

impl TerminalSendInputTool {
    /// Creates a new [`TerminalSendInputTool`] bound to `handle`.
    #[must_use]
    pub fn new(handle: SharedTerminalSinkHandle) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_terminal_send_input_description(),
        );
        Self { spec, handle }
    }

    /// Creates a [`TerminalSendInputTool`] backed directly by a [`TerminalExecutionSink`].
    #[must_use]
    pub fn with_sink(sink: Arc<dyn TerminalExecutionSink>) -> Self {
        let handle = SharedTerminalSinkHandle::new(
            Arc::new(RwLock::new(Some(sink))),
            Arc::new(UserTerminalSession::new()),
        );
        Self::new(handle)
    }
}

crate::impl_rust_tool_for!(
    TerminalSendInputTool,
    TerminalSendInputArgs,
    TOOL_NAME_TERMINAL_SEND_INPUT,
    "Send stdin text or control signals (SIGINT, SIGTERM, SIGKILL, EOF) to a running terminal block or PTY",
    crate::prompts::render_tool_terminal_send_input_description
);

impl Tool for TerminalSendInputTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::SHELL_EXEC
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: TerminalSendInputArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: format!("invalid terminal_send_input arguments: {err}"),
            })?;

        if parsed.input.is_none() && parsed.signal.is_none() {
            return Err(ToolError::InvalidArgs {
                name: self.spec.name.clone(),
                reason: "terminal_send_input requires at least one of 'input' or 'signal'"
                    .to_owned(),
            });
        }

        let sink = ensure_privacy_gate_open(
            &self.handle,
            TOOL_NAME_TERMINAL_SEND_INPUT,
            Permission::SHELL_EXEC,
        )?;

        let outcome = sink
            .send_terminal_input(
                parsed.block_id.map(CommandBlockId::new),
                parsed.input.as_deref(),
                parsed.signal,
            )
            .map_err(|err| ToolError::ExecutionFailed {
                name: self.spec.name.clone(),
                message: err.to_string(),
            })?;

        serde_json::to_value(outcome).map_err(|err| ToolError::Internal {
            name: self.spec.name.clone(),
            message: format!("failed serializing terminal_send_input result: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move { self.execute_sync(args) })
    }
}

/// Hard upper bound on tokens (`128`) for the ambient `Zone 2` `<recent_terminal_activity>` digest (`L92.C.2`).
pub const MAX_RECENT_TERMINAL_ACTIVITY_TOKENS: usize = 128;

/// Compatibility alias matching `MAX_TERMINAL_DIGEST_TOKENS` in architecture docs (`L92.C.2`).
pub const MAX_TERMINAL_DIGEST_TOKENS: usize = MAX_RECENT_TERMINAL_ACTIVITY_TOKENS;

/// Maximum byte budget (`460` bytes -> `<= 115` tokens at 4 chars/token) guaranteeing `<= 128` tokens.
const MAX_RECENT_TERMINAL_ACTIVITY_BYTES: usize = 460;

fn truncate_clean_single_line(raw: &str, max_chars: usize) -> String {
    let neutralized_raw = crate::hardening::neutralize_chatml_delimiters(raw);
    let single_line: String = neutralized_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let mut out = String::new();
    for (idx, ch) in single_line.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    let post_neutralized = crate::hardening::neutralize_chatml_delimiters(&out);
    crate::hardening::escape_xml_text(&post_neutralized)
}

fn format_single_block_xml(
    block: &TerminalCommandBlock,
    cmd_max_chars: usize,
    diag_max_chars: usize,
) -> String {
    let status = format_block_status(block.status());
    let exit_code_str = block
        .exit_code
        .map_or_else(|| "running".to_owned(), |c| c.to_string());
    let clean_cmd = truncate_clean_single_line(&block.command, cmd_max_chars);

    let mut diags = block.diagnostics.clone();
    if diags.is_empty() && !block.is_success() {
        diags = crate::terminal::TerminalTracebackSlicer::slice(&block.combined_output());
    }

    let diag_xml = if let Some(d) = diags.first() {
        let file_attr = d.file_path.as_deref().map_or_else(String::new, |f| {
            format!(" file=\"{}\"", truncate_clean_single_line(f, 36))
        });
        let line_attr = d
            .line
            .map_or_else(String::new, |l| format!(" line=\"{l}\""));
        let col_attr = d
            .column
            .map_or_else(String::new, |c| format!(" col=\"{c}\""));
        let code_attr = d.error_code.as_deref().map_or_else(String::new, |c| {
            format!(" code=\"{}\"", truncate_clean_single_line(c, 16))
        });
        let msg = truncate_clean_single_line(&d.message, diag_max_chars);
        format!(
            "\n    <diagnostic{file_attr}{line_attr}{col_attr} severity=\"{}\"{code_attr}>{msg}</diagnostic>",
            d.severity.as_str()
        )
    } else if !block.is_success() {
        let fallback_err = block.stderr_lossy();
        let raw_err = if fallback_err.trim().is_empty() {
            block.stdout_lossy()
        } else {
            fallback_err
        };
        let msg = truncate_clean_single_line(&raw_err, diag_max_chars);
        if msg.is_empty() {
            String::new()
        } else {
            format!("\n    <diagnostic severity=\"error\">{msg}</diagnostic>")
        }
    } else {
        String::new()
    };

    if diag_xml.is_empty() {
        format!(
            "  <block id=\"{}\" engine=\"{}\" cmd=\"{}\" status=\"{}\" exit_code=\"{}\" duration_ms=\"{}\"/>",
            block.id.as_u64(),
            block.engine.as_str(),
            clean_cmd,
            status,
            exit_code_str,
            block.duration_ms
        )
    } else {
        format!(
            "  <block id=\"{}\" engine=\"{}\" cmd=\"{}\" status=\"{}\" exit_code=\"{}\" duration_ms=\"{}\">{diag_xml}\n  </block>",
            block.id.as_u64(),
            block.engine.as_str(),
            clean_cmd,
            status,
            exit_code_str,
            block.duration_ms
        )
    }
}

fn fits_digest_token_cap(xml: &str, counter: &dyn crate::context::TokenCounter) -> bool {
    let token_count = counter.count_tokens(xml) as usize;
    let estimated = crate::tool_prompts::estimate_tool_description_tokens(xml);
    xml.len() <= MAX_RECENT_TERMINAL_ACTIVITY_BYTES
        && token_count <= MAX_RECENT_TERMINAL_ACTIVITY_TOKENS
        && estimated <= MAX_RECENT_TERMINAL_ACTIVITY_TOKENS
}

/// Renders a compact `Zone 2` `<recent_terminal_activity>` XML block (`<= 128` tokens) summarizing
/// user-executed commands in `UserTerminalSession` since `last_agent_seen_block_id` (`L92.C.2`).
///
/// Returns `None` when `share_with_agent == false` or when no new user-interactive blocks exist.
#[must_use]
pub fn render_recent_terminal_activity_digest(
    sink: &dyn TerminalExecutionSink,
    counter: &dyn crate::context::TokenCounter,
) -> Option<String> {
    if !sink.is_shared_with_agent() {
        return None;
    }
    let since_id = sink.last_agent_seen_block_id();
    let user_blocks: Vec<TerminalCommandBlock> = sink
        .blocks()
        .into_iter()
        .filter(|b| {
            b.origin == TerminalExecutionOrigin::UserInteractive && b.id.as_u64() > since_id
        })
        .collect();
    if user_blocks.is_empty() {
        return None;
    }

    let cwd_str = truncate_clean_single_line(&sink.current_cwd().display().to_string(), 36);
    let open_tag = format!("<recent_terminal_activity cwd=\"{cwd_str}\">");
    let close_tag = "</recent_terminal_activity>";

    // Prioritize failing blocks and most recent blocks so errors are never dropped when capped.
    let mut prioritized: Vec<&TerminalCommandBlock> = user_blocks.iter().collect();
    prioritized.sort_by(|a, b| {
        let a_failed = !a.is_success();
        let b_failed = !b.is_success();
        b_failed
            .cmp(&a_failed)
            .then_with(|| b.id.as_u64().cmp(&a.id.as_u64()))
    });

    let mut chosen: Vec<&TerminalCommandBlock> = Vec::new();
    for candidate_block in prioritized {
        let mut trial = chosen.clone();
        trial.push(candidate_block);
        trial.sort_by_key(|b| b.id.as_u64());
        let inner = trial
            .iter()
            .map(|b| format_single_block_xml(b, 44, 52))
            .collect::<Vec<_>>()
            .join("\n");
        let full = format!("{open_tag}\n{inner}\n{close_tag}");
        if fits_digest_token_cap(&full, counter) {
            chosen.push(candidate_block);
        }
    }

    if chosen.is_empty() {
        // Fallback ultra-compact single block for the top-priority failing/recent block
        let top = user_blocks
            .iter()
            .rev()
            .find(|b| !b.is_success())
            .or_else(|| user_blocks.last())?;
        let compact_inner = format_single_block_xml(top, 24, 28);
        let compact_full = format!("{open_tag}\n{compact_inner}\n{close_tag}");
        return Some(compact_full);
    }

    chosen.sort_by_key(|b| b.id.as_u64());
    let rendered_blocks = chosen
        .iter()
        .map(|b| format_single_block_xml(b, 44, 52))
        .collect::<Vec<_>>()
        .join("\n");
    Some(format!("{open_tag}\n{rendered_blocks}\n{close_tag}"))
}

/// Injects the `Zone 2` `<recent_terminal_activity>` digest (`<= 128` tokens) into `messages`
/// when `share_with_agent == true` and user commands have run since the previous assistant turn (`L92.C.2`).
pub fn inject_recent_terminal_activity_into_messages(
    messages: &mut Vec<crate::message::Message>,
    sink: &dyn TerminalExecutionSink,
    counter: &dyn crate::context::TokenCounter,
) -> Option<String> {
    let digest = render_recent_terminal_activity_digest(sink, counter)?;
    if let Some(max_id) = sink.blocks().iter().map(|b| b.id.as_u64()).max() {
        sink.advance_agent_seen_block_id(max_id);
    }

    // Strip any prior <recent_terminal_activity> block from the tail user message before injecting fresh digest
    if let Some(last_user) = messages
        .iter_mut()
        .rev()
        .find(|m| m.role == crate::message::Role::User)
    {
        for part in &mut last_user.content {
            if let crate::message::ContentPart::Text(text) = part
                && let Some(start_idx) = text.find("<recent_terminal_activity")
                && let Some(end_rel) = text[start_idx..].find("</recent_terminal_activity>")
            {
                let end_idx = start_idx + end_rel + "</recent_terminal_activity>".len();
                let prefix = text[..start_idx].trim_end();
                let suffix = text[end_idx..].trim_start();
                *text = if prefix.is_empty() {
                    format!("{digest}\n\n{suffix}")
                } else if suffix.is_empty() {
                    format!("{prefix}\n\n{digest}")
                } else {
                    format!("{prefix}\n\n{suffix}\n\n{digest}")
                };
                return Some(digest);
            }
        }
        if let Some(crate::message::ContentPart::Text(text)) = last_user.content.last_mut() {
            if text.is_empty() {
                text.clone_from(&digest);
            } else {
                text.push_str("\n\n");
                text.push_str(&digest);
            }
            return Some(digest);
        }
        last_user
            .content
            .push(crate::message::ContentPart::Text(digest.clone()));
        return Some(digest);
    }

    messages.push(crate::message::Message {
        id: crate::types::MessageId::new("zone2_recent_terminal_activity"),
        role: crate::message::Role::User,
        content: vec![crate::message::ContentPart::Text(digest.clone())],
        meta: crate::message::MessageMeta::default(),
    });
    Some(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_terminal_exec_await_completion_false_executes_and_finishes_block()
    -> Result<(), Box<dyn std::error::Error>> {
        let tool = TerminalExecTool::default();
        let val = tool.execute_sync(&serde_json::json!({
            "command": "echo async_ok",
            "engine": "flm_box",
            "await_completion": false
        }))?;
        let res: TerminalExecResult = serde_json::from_value(val)?;
        assert_eq!(res.status, "succeeded");
        assert_eq!(res.exit_code, Some(0));
        assert!(res.stdout.contains("async_ok"));
        Ok(())
    }
}
