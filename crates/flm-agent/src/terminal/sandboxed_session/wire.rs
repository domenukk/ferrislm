//! Strongly-typed wire DTOs and Web Worker / WASM terminal RPC dispatcher for [`super::WebTerminalSession`].

use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    BPE_SHORT_ASCII_TOKEN_MAX_BYTES, BPE_SUBWORD_BYTES_PER_TOKEN, BPE_SUBWORD_CEIL_OFFSET,
    DEFAULT_REQUEST_ID, DEFAULT_WEB_VT100_COLS, DEFAULT_WEB_VT100_ROWS, DEFAULT_WEB_WORKSPACE_CWD,
    OPFS_WORKSPACE_URI_PREFIX, STATUS_ERROR, STATUS_OK, SandboxedVfsDirEntry, TOOL_BASH,
    TOOL_FLM_BOX, TOOL_MONTY_REPL, TOOL_PYTHON, TOOL_SHELL, WEB_RPC_COUNT_TOKENS,
    WEB_RPC_RUN_SCRIPT, WEB_RPC_TERMINAL_ERROR, WEB_RPC_TERMINAL_EXEC, WEB_RPC_TOOL_CALL,
    WEB_RPC_TOOL_CALL_RESULT, WEB_RPC_VT100_FEED, WEB_RPC_VT100_INPUT, WEB_RPC_VT100_RESIZE,
    WEB_RPC_VT100_SNAPSHOT, WEB_RPC_WORKSPACE_LIST_DIR, WEB_RPC_WORKSPACE_READ_FILE,
    WEB_RPC_WORKSPACE_ROOTS, WEB_RPC_WORKSPACE_WRITE_FILE, WebTerminalSession,
    resolve_block_exit_code,
};

#[derive(Serialize)]
pub(super) struct ToolErrorWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) error: String,
}

#[derive(Serialize)]
pub(super) struct PathToolErrorWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) path: &'a str,
    pub(super) error: &'a str,
}

#[derive(Serialize)]
pub(super) struct ReadFileOkWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) path: &'a str,
    pub(super) content: String,
    pub(super) tainted: bool,
}

#[derive(Serialize)]
pub(super) struct BytesWrittenOkWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) path: &'a str,
    pub(super) bytes_written: usize,
}

#[derive(Serialize)]
pub(super) struct ListDirOkWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) path: &'a str,
    pub(super) entries: Vec<SandboxedVfsDirEntry>,
}

#[derive(Serialize)]
pub(super) struct WorkspaceRootsToolWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) roots: [&'static str; 2],
    pub(super) cwd: &'a str,
}

#[derive(Serialize)]
pub(super) struct DeniedPlanModeWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) code: &'static str,
    pub(super) error: String,
}

#[derive(Serialize)]
pub(super) struct TaintGateDeniedWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) code: &'static str,
    pub(super) taint: String,
    pub(super) error: String,
}

#[derive(Serialize)]
pub(super) struct PlanModeToggleWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) plan_mode: bool,
}

#[derive(Serialize)]
pub(super) struct FindFilesOkWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) path: String,
    pub(super) files: Vec<String>,
    pub(super) count: usize,
}

#[derive(Serialize)]
pub(super) struct FsStatMissingWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) path: String,
    pub(super) exists: bool,
    pub(super) error: String,
}

#[derive(Serialize)]
pub(super) struct FsStatOkWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) path: String,
    pub(super) exists: bool,
    pub(super) is_dir: bool,
    pub(super) size_bytes: usize,
    pub(super) sha256: String,
}

#[derive(Serialize)]
pub(super) struct FsCopyOkWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) src: String,
    pub(super) dst: String,
    pub(super) bytes_copied: usize,
}

#[derive(Serialize)]
pub(super) struct FsDeleteOkWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) path: String,
    pub(super) deleted: bool,
}

#[derive(Serialize)]
pub(super) struct BatchToolResultWire<'a> {
    pub(super) status: &'static str,
    pub(super) tool: &'a str,
    pub(super) count: usize,
    pub(super) results: Vec<Value>,
}

#[derive(Serialize)]
struct WebRpcToolCallResultWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    tool_name: &'a str,
    tool: &'a str,
    status: String,
    result: Value,
}

#[derive(Serialize)]
struct WebRpcCountTokensWire {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    tokens: u32,
}

#[derive(Serialize)]
struct WebRpcRunScriptOkInner<'a> {
    executed: bool,
    exit_code: i32,
    stdout: &'a str,
    stderr: &'a str,
    code_len: usize,
    elapsed_ms: u64,
    block_id: u64,
    cwd: &'a str,
    diagnostics: &'a [crate::terminal::DiagnosticSlice],
}

#[derive(Serialize)]
struct WebRpcRunScriptOkWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    stdout: &'a str,
    stderr: &'a str,
    exit_code: i32,
    elapsed_ms: u64,
    block_id: u64,
    cwd: &'a str,
    diagnostics: &'a [crate::terminal::DiagnosticSlice],
    result: WebRpcRunScriptOkInner<'a>,
}

#[derive(Serialize)]
struct WebRpcRunScriptErrInner<'a> {
    executed: bool,
    exit_code: i32,
    error: &'a str,
    code_len: usize,
    elapsed_ms: u64,
    cwd: &'a str,
}

#[derive(Serialize)]
struct WebRpcRunScriptErrWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    exit_code: i32,
    elapsed_ms: u64,
    cwd: &'a str,
    stdout: &'static str,
    stderr: &'a str,
    error: &'a str,
    diagnostics: &'a [crate::terminal::DiagnosticSlice],
    result: WebRpcRunScriptErrInner<'a>,
}

#[derive(Serialize)]
struct WebRpcTerminalExecWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    exit_code: i32,
    elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    block_id: Option<u64>,
    stdout: &'a str,
    stderr: &'a str,
    cwd: &'a str,
    diagnostics: &'a [crate::terminal::DiagnosticSlice],
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
}

#[derive(Serialize)]
struct WebRpcWorkspaceRootsWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    roots: [&'static str; 2],
    cwd: &'a str,
}

#[derive(Serialize)]
struct WebRpcWorkspaceListDirWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    path: &'a str,
    entries: Vec<SandboxedVfsDirEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Serialize)]
struct WebRpcWorkspaceReadFileWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    path: &'a str,
    content: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
}

#[derive(Serialize)]
struct WebRpcWorkspaceWriteFileWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    path: &'a str,
    bytes_written: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<&'a str>,
}

#[derive(Serialize)]
struct WebRpcTerminalErrorWire<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    status: &'static str,
    error: &'a str,
}

#[derive(Serialize)]
struct WebRpcVt100FeedWire {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    replies_utf8: String,
    replies_bytes: Vec<u8>,
    frame: crate::terminal::Vt100FrameSnapshot,
}

#[derive(Serialize)]
struct WebRpcVt100InputWire {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    encoded_utf8: String,
    encoded_bytes: Vec<u8>,
    frame: crate::terminal::Vt100FrameSnapshot,
}

#[derive(Serialize)]
struct WebRpcVt100SnapshotWire {
    #[serde(rename = "type")]
    msg_type: &'static str,
    request_id: u64,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    frame: Option<crate::terminal::Vt100FrameSnapshot>,
}

#[derive(Deserialize)]
struct WebRpcStatusProbeWire {
    #[serde(default)]
    status: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct WebRpcToolOkEnvelopeWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    action_status: Option<Value>,
    #[serde(flatten)]
    rest: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct WebTerminalRpcRequestWire {
    #[serde(rename = "type")]
    msg_type: String,
    #[serde(default)]
    request_id: Option<u64>,
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool: Option<String>,
    #[serde(default)]
    params: Option<Value>,
    #[serde(default)]
    arguments: Option<Value>,
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    script: Option<String>,
    #[serde(default)]
    command: Option<String>,
    #[serde(default)]
    cmd: Option<String>,
    #[serde(default)]
    engine: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    cols: Option<u16>,
    #[serde(default)]
    rows: Option<u16>,
    #[serde(default)]
    since_seq: u64,
    #[serde(default)]
    event: Option<crate::terminal::Vt100InputEvent>,
}

impl WebTerminalRpcRequestWire {
    fn request_id(&self) -> u64 {
        self.request_id.unwrap_or(DEFAULT_REQUEST_ID)
    }

    fn resolved_tool_name(&self) -> &str {
        self.tool_name
            .as_deref()
            .or(self.name.as_deref())
            .or(self.tool.as_deref())
            .unwrap_or("")
    }

    fn resolved_params(&self) -> Value {
        self.params
            .clone()
            .or_else(|| self.arguments.clone())
            .unwrap_or_else(empty_json_object)
    }

    fn resolved_script_code(&self) -> &str {
        self.code
            .as_deref()
            .or(self.script.as_deref())
            .unwrap_or("")
    }

    fn resolved_terminal_command(&self) -> &str {
        self.command
            .as_deref()
            .or(self.cmd.as_deref())
            .or(self.code.as_deref())
            .unwrap_or("")
    }

    fn resolved_token_text(&self) -> &str {
        self.text
            .as_deref()
            .or(self.content.as_deref())
            .unwrap_or("")
    }

    fn resolved_path(&self) -> &str {
        self.path.as_deref().unwrap_or("")
    }

    fn resolved_write_content(&self) -> &str {
        self.content.as_deref().unwrap_or("")
    }
}

#[must_use]
pub(super) fn empty_json_object() -> Value {
    Value::Object(serde_json::Map::new())
}

#[must_use]
pub(super) fn serialize_wire_value<T: Serialize>(dto: &T) -> Value {
    match serde_json::to_value(dto) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(error = %err, "Failed serializing sandboxed session wire DTO");
            empty_json_object()
        }
    }
}

#[must_use]
pub(super) fn probe_wire_status(val: &Value) -> Option<String> {
    match serde_json::from_value::<WebRpcStatusProbeWire>(val.clone()) {
        Ok(probe) => probe.status,
        Err(_err) => None,
    }
}

#[must_use]
pub(super) fn wrap_tool_ok_envelope_wire(normalized: &str, val: Value) -> Value {
    match serde_json::from_value::<WebRpcToolOkEnvelopeWire>(val.clone()) {
        Ok(mut env) => {
            if let Some(existing_status) = env.status.take()
                && existing_status != STATUS_OK
            {
                env.action_status = Some(Value::String(existing_status));
            }
            env.status = Some(STATUS_OK.to_owned());
            if env.tool.is_none() {
                env.tool = Some(normalized.to_owned());
            }
            serialize_wire_value(&env)
        }
        Err(err) => {
            tracing::debug!(error = %err, "Tool returned non-object Value; returning raw value");
            val
        }
    }
}

fn shared_web_terminal_session() -> &'static Mutex<WebTerminalSession> {
    static SESSION: OnceLock<Mutex<WebTerminalSession>> = OnceLock::new();
    SESSION.get_or_init(|| Mutex::new(WebTerminalSession::new()))
}

fn with_shared_session<F, R>(f: F) -> R
where
    F: FnOnce(&mut WebTerminalSession) -> R,
{
    let mutex = shared_web_terminal_session();
    match mutex.lock() {
        Ok(mut guard) => f(&mut guard),
        Err(poisoned) => {
            tracing::warn!("web terminal session mutex was poisoned; recovering state");
            let mut guard = poisoned.into_inner();
            f(&mut guard)
        }
    }
}

/// Attaches an [`crate::backend::InferenceBackend`] to the shared [`WebTerminalSession`].
///
/// Enables `spawn_subagent` waves, scheduled Python `agent.spawn`/`llm.*`, and `/advisor`
/// consultations to execute live child turns on Web/sandboxed hosts.
pub fn set_shared_web_terminal_backend(
    backend: std::sync::Arc<dyn crate::backend::InferenceBackend>,
) {
    with_shared_session(|session| {
        session.set_backend(backend);
    });
}

/// Releases any [`crate::backend::InferenceBackend`] held by the shared [`WebTerminalSession`]
/// so OPFS `FileSystemSyncAccessHandle` locks drop deterministically before model eviction.
pub fn clear_shared_web_terminal_backend() {
    with_shared_session(|session| {
        session.clear_backend();
    });
}

/// Hydrates or updates a persisted trajectory in the shared [`WebTerminalSession`].
///
/// Populates both `mailbox_hub` and `history_index` so browser tools and scheduled Python scripts
/// can discover, read, and message persisted conversations.
pub fn sync_shared_web_terminal_trajectory(record: crate::mailbox::IntrospectedTrajectoryRecord) {
    with_shared_session(|session| {
        session.sync_trajectory(record);
    });
}

/// Removes a deleted trajectory from the shared [`WebTerminalSession`]'s `mailbox_hub` and
/// `history_index`.
pub fn remove_shared_web_terminal_trajectory(trajectory_id: &str) {
    with_shared_session(|session| {
        session.remove_trajectory(trajectory_id);
    });
}

/// Drains pending peer-agent messages addressed to persisted browser trajectories.
#[must_use]
pub fn drain_shared_web_terminal_trajectory_messages() -> Vec<super::WebPendingTrajectoryMessage> {
    with_shared_session(|session| session.drain_pending_trajectory_messages())
}

/// Resets dynamic turn taint on the shared [`WebTerminalSession`] for a new user turn.
///
/// Preserves persistent VFS file taint provenance (`tainted_vfs_paths`).
pub fn clear_shared_web_terminal_turn_taint() {
    with_shared_session(WebTerminalSession::clear_turn_taint);
}

struct SharedTimerHandles {
    timer_wheel: crate::tools::TimerWheelService,
    inbox: crate::inbox::AgentInbox,
    clock: std::sync::Arc<dyn crate::tools::Clock>,
    run_id: String,
}

fn clone_shared_timer_handles() -> SharedTimerHandles {
    with_shared_session(|session| SharedTimerHandles {
        timer_wheel: session.execution_ctx.timer_wheel.clone(),
        inbox: session.execution_ctx.inbox.clone(),
        clock: std::sync::Arc::clone(&session.execution_ctx.clock),
        run_id: session.execution_ctx.run_id.clone(),
    })
}

fn tick_cloned_timer_handles(handles: &SharedTimerHandles, override_now_ms: Option<u64>) -> u64 {
    let now_ms = override_now_ms.unwrap_or_else(|| handles.clock.now_ms());
    let fired = handles.timer_wheel.tick(now_ms);
    if !fired.is_empty() {
        tracing::debug!(
            run_id = %handles.run_id,
            fired_count = fired.len(),
            now_ms,
            "sandboxed session timer wheel fired due timers"
        );
    }
    now_ms
}

/// Advances the shared [`WebTerminalSession`] timer wheel without draining inbox wakeups.
///
/// Returns `true` if any timer/task/subagent wakeup is queued in the session inbox afterward.
#[must_use]
pub fn advance_shared_web_terminal_timers(override_now_ms: Option<u64>) -> bool {
    let handles = clone_shared_timer_handles();
    if handles.inbox.has_armed_timers() {
        let now_ms = tick_cloned_timer_handles(&handles, override_now_ms);
        tracing::trace!(
            run_id = %handles.run_id,
            now_ms,
            "advanced shared web terminal timers"
        );
    }
    handles
        .inbox
        .slot_for_run(&handles.run_id)
        .activity_snapshot()
        .queued_messages
        > 0
}

/// Advances the shared [`WebTerminalSession`] timer wheel and drains due bounded wakeups.
///
/// Uses `override_now_ms` when provided, or the session clock otherwise.
#[must_use]
pub fn tick_shared_web_terminal_timers(
    override_now_ms: Option<u64>,
) -> crate::inbox_compaction::BoundedInboxBatch {
    let handles = clone_shared_timer_handles();
    let now_ms = tick_cloned_timer_handles(&handles, override_now_ms);
    handles
        .inbox
        .drain_messages_bounded(&handles.run_id, super::SANDBOX_TURN_ID, now_ms)
}

/// Attempts to dispatch a browser terminal, tool-call, Python script, or workspace VFS JSON RPC message.
///
/// Returns `Some(response_json)` if `request_json` has a recognized terminal/workspace RPC `type`,
/// or `None` if the message belongs to another subsystem (e.g. `WorkerRequest` inference or `WebControlRequest`).
#[must_use]
pub fn try_dispatch_web_terminal_rpc(request_json: &str) -> Option<String> {
    let req: WebTerminalRpcRequestWire = match serde_json::from_str(request_json) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, "Ignoring non-terminal-RPC JSON payload");
            return None;
        }
    };
    let msg_type = req.msg_type.as_str();
    let request_id = req.request_id();

    let response = match msg_type {
        WEB_RPC_TOOL_CALL => {
            let tool_name = req.resolved_tool_name();
            let params = req.resolved_params();
            let result =
                with_shared_session(|session| session.execute_tool_call(tool_name, &params));
            let status = probe_wire_status(&result).unwrap_or_else(|| STATUS_OK.to_owned());
            serialize_wire_value(&WebRpcToolCallResultWire {
                msg_type: WEB_RPC_TOOL_CALL_RESULT,
                request_id,
                tool_name,
                tool: tool_name,
                status,
                result,
            })
        }
        WEB_RPC_RUN_SCRIPT => dispatch_run_script_rpc(request_id, &req),
        WEB_RPC_TERMINAL_EXEC => dispatch_terminal_exec_rpc(request_id, &req),
        WEB_RPC_COUNT_TOKENS => {
            let text = req.resolved_token_text();
            let tokens = count_bpe_tokens(text);
            serialize_wire_value(&WebRpcCountTokensWire {
                msg_type: WEB_RPC_COUNT_TOKENS,
                request_id,
                status: STATUS_OK,
                tokens,
            })
        }
        WEB_RPC_VT100_FEED => {
            let raw = req.resolved_token_text();
            let (replies, frame) =
                with_shared_session(|session| session.vt100_feed(raw.as_bytes()));
            let replies_utf8 = String::from_utf8_lossy(&replies).into_owned();
            serialize_wire_value(&WebRpcVt100FeedWire {
                msg_type: WEB_RPC_VT100_FEED,
                request_id,
                status: STATUS_OK,
                replies_utf8,
                replies_bytes: replies,
                frame,
            })
        }
        WEB_RPC_VT100_INPUT => {
            let ev = match req.event.as_ref() {
                Some(parsed) => parsed.clone(),
                None => crate::terminal::Vt100InputEvent::Raw {
                    data: req.resolved_token_text().to_owned(),
                },
            };
            let (encoded, frame) = with_shared_session(|session| {
                let bytes = session.vt100_input(&ev);
                (bytes, session.vt100.snapshot())
            });
            let encoded_utf8 = String::from_utf8_lossy(&encoded).into_owned();
            serialize_wire_value(&WebRpcVt100InputWire {
                msg_type: WEB_RPC_VT100_INPUT,
                request_id,
                status: STATUS_OK,
                encoded_utf8,
                encoded_bytes: encoded,
                frame,
            })
        }
        WEB_RPC_VT100_RESIZE => {
            let cols = req.cols.unwrap_or(DEFAULT_WEB_VT100_COLS);
            let rows = req.rows.unwrap_or(DEFAULT_WEB_VT100_ROWS);
            let frame = with_shared_session(|session| session.vt100_resize(cols, rows));
            serialize_wire_value(&WebRpcVt100SnapshotWire {
                msg_type: WEB_RPC_VT100_RESIZE,
                request_id,
                status: STATUS_OK,
                frame: Some(frame),
            })
        }
        WEB_RPC_VT100_SNAPSHOT => {
            let frame = with_shared_session(|session| session.vt100_snapshot(req.since_seq));
            serialize_wire_value(&WebRpcVt100SnapshotWire {
                msg_type: WEB_RPC_VT100_SNAPSHOT,
                request_id,
                status: STATUS_OK,
                frame,
            })
        }
        _ => dispatch_workspace_vfs_rpc(msg_type, request_id, &req)?,
    };

    Some(response.to_string())
}

/// Counts BPE tokens for `text` using [`flm_tokenizer::PreTokenizerKind::Qwen`],
/// matching `flm_ffi::api::diagnostics::count_tokens` (`L150.D.1`, `L168.A.1`).
#[must_use]
pub fn count_bpe_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    let mut total: u32 = 0;
    for piece in flm_tokenizer::PreTokenizerKind::Qwen.pre_tokens(text) {
        let trimmed = piece.trim();
        if trimmed.is_empty() {
            continue;
        }
        let byte_len = trimmed.len();
        let piece_tokens = if trimmed.is_ascii() && byte_len <= BPE_SHORT_ASCII_TOKEN_MAX_BYTES {
            1usize
        } else {
            byte_len
                .saturating_add(BPE_SUBWORD_CEIL_OFFSET)
                .checked_div(BPE_SUBWORD_BYTES_PER_TOKEN)
                .map_or(1, |n| n.max(1))
        };
        let piece_u32 = match u32::try_from(piece_tokens).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        total = total.saturating_add(piece_u32);
    }
    total
}

const TOOL_SH: &str = "sh";
const TOOL_PYTHON3: &str = "python3";
const TOOL_SANDBOXED_SHELL: &str = "sandboxed_shell";
const TOOL_PTY_HOST: &str = "pty_host";
const TOOL_TERMUX_BRIDGE: &str = "termux_bridge";
const ENGINE_UNKNOWN: &str = "unknown";
const EXIT_CODE_ENGINE_UNAVAILABLE: i32 = 126;
const EXIT_CODE_INVALID_CWD: i32 = 2;
const EXIT_CODE_RPC_ERROR: i32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WebRpcTargetEngine {
    SessionActive,
    FlmBox,
    MontyRepl,
}

fn parse_web_rpc_engine(
    raw: Option<&str>,
    default_engine: WebRpcTargetEngine,
) -> Result<WebRpcTargetEngine, crate::terminal::TerminalError> {
    let Some(provided) = raw else {
        return Ok(default_engine);
    };
    let trimmed = provided.trim();
    if trimmed.eq_ignore_ascii_case(TOOL_MONTY_REPL)
        || trimmed.eq_ignore_ascii_case(TOOL_PYTHON)
        || trimmed.eq_ignore_ascii_case(TOOL_PYTHON3)
    {
        Ok(WebRpcTargetEngine::MontyRepl)
    } else if trimmed.eq_ignore_ascii_case(TOOL_FLM_BOX)
        || trimmed.eq_ignore_ascii_case(TOOL_SHELL)
        || trimmed.eq_ignore_ascii_case(TOOL_BASH)
        || trimmed.eq_ignore_ascii_case(TOOL_SH)
    {
        Ok(WebRpcTargetEngine::FlmBox)
    } else if trimmed.eq_ignore_ascii_case(TOOL_SANDBOXED_SHELL) {
        Err(crate::terminal::TerminalError::EngineUnavailable {
            engine: TOOL_SANDBOXED_SHELL,
            reason: "OS subprocess shell is unavailable in WebTerminalSession; use 'flm_box' or 'monty_repl'".to_owned(),
        })
    } else if trimmed.eq_ignore_ascii_case(TOOL_PTY_HOST) {
        Err(crate::terminal::TerminalError::EngineUnavailable {
            engine: TOOL_PTY_HOST,
            reason:
                "OS PTY engine is unavailable in WebTerminalSession; use 'flm_box' or 'monty_repl'"
                    .to_owned(),
        })
    } else if trimmed.eq_ignore_ascii_case(TOOL_TERMUX_BRIDGE) {
        Err(crate::terminal::TerminalError::EngineUnavailable {
            engine: TOOL_TERMUX_BRIDGE,
            reason:
                "Termux bridge is unavailable in WebTerminalSession; use 'flm_box' or 'monty_repl'"
                    .to_owned(),
        })
    } else {
        Err(crate::terminal::TerminalError::EngineUnavailable {
            engine: ENGINE_UNKNOWN,
            reason: format!(
                "unknown web terminal engine '{provided}'; expected 'flm_box' or 'monty_repl'"
            ),
        })
    }
}

const fn rpc_error_exit_code(err: &crate::terminal::TerminalError) -> i32 {
    match err {
        crate::terminal::TerminalError::EngineUnavailable { .. } => EXIT_CODE_ENGINE_UNAVAILABLE,
        crate::terminal::TerminalError::InvalidCwd(_) => EXIT_CODE_INVALID_CWD,
        crate::terminal::TerminalError::ExecutionFailed(_)
        | crate::terminal::TerminalError::Box(_)
        | crate::terminal::TerminalError::Python(_)
        | crate::terminal::TerminalError::Io(_)
        | crate::terminal::TerminalError::Cancelled => EXIT_CODE_RPC_ERROR,
    }
}

fn elapsed_millis_u64(started: flm_common::Instant) -> u64 {
    match u64::try_from(started.elapsed().as_millis()) {
        Ok(ms) => ms,
        Err(err) => {
            tracing::debug!(error = %err, "web terminal RPC elapsed millis overflowed u64");
            u64::MAX
        }
    }
}

fn exec_on_web_session(
    session: &mut WebTerminalSession,
    target: WebRpcTargetEngine,
    requested_cwd: Option<&str>,
    input: &str,
) -> Result<crate::terminal::TerminalCommandBlock, crate::terminal::TerminalError> {
    if let Some(raw_cwd) = requested_cwd {
        let _applied = session.apply_rpc_cwd(raw_cwd)?;
    }
    match target {
        WebRpcTargetEngine::SessionActive => session.exec(input),
        WebRpcTargetEngine::FlmBox => session.exec_shell(input),
        WebRpcTargetEngine::MontyRepl => session.exec_python(input),
    }
}

fn dispatch_run_script_rpc(request_id: u64, req: &WebTerminalRpcRequestWire) -> Value {
    let started = flm_common::Instant::now();
    let code = req.resolved_script_code();
    let engine_res = parse_web_rpc_engine(req.engine.as_deref(), WebRpcTargetEngine::MontyRepl);
    let requested_cwd = req.cwd.as_deref();
    let (exec_res, cwd) = with_shared_session(|session| {
        let res =
            engine_res.and_then(|target| exec_on_web_session(session, target, requested_cwd, code));
        (res, session.cwd().to_string_lossy().into_owned())
    });
    let wall_ms = elapsed_millis_u64(started);
    match exec_res {
        Ok(block) => {
            let stdout = block.stdout_lossy().into_owned();
            let stderr = block.stderr_lossy().into_owned();
            let exit_code = resolve_block_exit_code(&block);
            let elapsed_ms = block.duration_ms.max(wall_ms);
            let block_id = block.id.as_u64();
            let diagnostics = block.diagnostics.as_slice();
            serialize_wire_value(&WebRpcRunScriptOkWire {
                msg_type: WEB_RPC_RUN_SCRIPT,
                request_id,
                status: if exit_code == 0 {
                    STATUS_OK
                } else {
                    STATUS_ERROR
                },
                stdout: &stdout,
                stderr: &stderr,
                exit_code,
                elapsed_ms,
                block_id,
                cwd: &cwd,
                diagnostics,
                result: WebRpcRunScriptOkInner {
                    executed: exit_code == 0,
                    exit_code,
                    stdout: &stdout,
                    stderr: &stderr,
                    code_len: code.len(),
                    elapsed_ms,
                    block_id,
                    cwd: &cwd,
                    diagnostics,
                },
            })
        }
        Err(err) => {
            let exit_code = rpc_error_exit_code(&err);
            let err_str = err.to_string();
            serialize_wire_value(&WebRpcRunScriptErrWire {
                msg_type: WEB_RPC_RUN_SCRIPT,
                request_id,
                status: STATUS_ERROR,
                exit_code,
                elapsed_ms: wall_ms,
                cwd: &cwd,
                stdout: "",
                stderr: &err_str,
                error: &err_str,
                diagnostics: &[],
                result: WebRpcRunScriptErrInner {
                    executed: false,
                    exit_code,
                    error: &err_str,
                    code_len: code.len(),
                    elapsed_ms: wall_ms,
                    cwd: &cwd,
                },
            })
        }
    }
}

fn dispatch_terminal_exec_rpc(request_id: u64, req: &WebTerminalRpcRequestWire) -> Value {
    let started = flm_common::Instant::now();
    let command = req.resolved_terminal_command();
    let engine_res = parse_web_rpc_engine(req.engine.as_deref(), WebRpcTargetEngine::SessionActive);
    let requested_cwd = req.cwd.as_deref();
    let (exec_res, cwd) = with_shared_session(|session| {
        let res = engine_res
            .and_then(|target| exec_on_web_session(session, target, requested_cwd, command));
        (res, session.cwd().to_string_lossy().into_owned())
    });
    let wall_ms = elapsed_millis_u64(started);
    match exec_res {
        Ok(block) => {
            let stdout = block.stdout_lossy().into_owned();
            let stderr = block.stderr_lossy().into_owned();
            let exit_code = resolve_block_exit_code(&block);
            let elapsed_ms = block.duration_ms.max(wall_ms);
            serialize_wire_value(&WebRpcTerminalExecWire {
                msg_type: WEB_RPC_TERMINAL_EXEC,
                request_id,
                status: if exit_code == 0 {
                    STATUS_OK
                } else {
                    STATUS_ERROR
                },
                exit_code,
                elapsed_ms,
                block_id: Some(block.id.as_u64()),
                stdout: &stdout,
                stderr: &stderr,
                cwd: &cwd,
                diagnostics: block.diagnostics.as_slice(),
                error: None,
            })
        }
        Err(err) => {
            let exit_code = rpc_error_exit_code(&err);
            let err_str = err.to_string();
            serialize_wire_value(&WebRpcTerminalExecWire {
                msg_type: WEB_RPC_TERMINAL_EXEC,
                request_id,
                status: STATUS_ERROR,
                exit_code,
                elapsed_ms: wall_ms,
                block_id: None,
                stdout: "",
                stderr: &err_str,
                cwd: &cwd,
                diagnostics: &[],
                error: Some(&err_str),
            })
        }
    }
}

fn dispatch_workspace_vfs_rpc(
    msg_type: &str,
    request_id: u64,
    req: &WebTerminalRpcRequestWire,
) -> Option<Value> {
    let response = match msg_type {
        WEB_RPC_WORKSPACE_ROOTS => {
            let cwd = with_shared_session(|session| session.cwd().to_string_lossy().into_owned());
            serialize_wire_value(&WebRpcWorkspaceRootsWire {
                msg_type: WEB_RPC_WORKSPACE_ROOTS,
                request_id,
                roots: [OPFS_WORKSPACE_URI_PREFIX, DEFAULT_WEB_WORKSPACE_CWD],
                cwd: &cwd,
            })
        }
        WEB_RPC_WORKSPACE_LIST_DIR => {
            let raw_path = req.resolved_path();
            match with_shared_session(|session| session.list_dir_entries_typed(raw_path)) {
                Ok(entries) => serialize_wire_value(&WebRpcWorkspaceListDirWire {
                    msg_type: WEB_RPC_WORKSPACE_LIST_DIR,
                    request_id,
                    status: STATUS_OK,
                    path: raw_path,
                    entries,
                    error: None,
                }),
                Err(err) => serialize_wire_value(&WebRpcWorkspaceListDirWire {
                    msg_type: WEB_RPC_WORKSPACE_LIST_DIR,
                    request_id,
                    status: STATUS_ERROR,
                    path: raw_path,
                    entries: Vec::new(),
                    error: Some(err),
                }),
            }
        }
        WEB_RPC_WORKSPACE_READ_FILE => {
            let raw_path = req.resolved_path();
            let clean_key = raw_path.trim_start_matches('/');
            match with_shared_session(|session| session.read_file_utf8(raw_path)) {
                Ok(content) => serialize_wire_value(&WebRpcWorkspaceReadFileWire {
                    msg_type: WEB_RPC_WORKSPACE_READ_FILE,
                    request_id,
                    status: STATUS_OK,
                    path: clean_key,
                    content: &content,
                    error: None,
                }),
                Err(err) => serialize_wire_value(&WebRpcWorkspaceReadFileWire {
                    msg_type: WEB_RPC_WORKSPACE_READ_FILE,
                    request_id,
                    status: STATUS_ERROR,
                    path: clean_key,
                    content: "",
                    error: Some(&err),
                }),
            }
        }
        WEB_RPC_WORKSPACE_WRITE_FILE => {
            let raw_path = req.resolved_path();
            let clean_key = raw_path.trim_start_matches('/');
            let content = req.resolved_write_content();
            match with_shared_session(|session| session.write_file_utf8(raw_path, content)) {
                Ok(bytes_written) => serialize_wire_value(&WebRpcWorkspaceWriteFileWire {
                    msg_type: WEB_RPC_WORKSPACE_WRITE_FILE,
                    request_id,
                    status: STATUS_OK,
                    path: clean_key,
                    bytes_written,
                    error: None,
                }),
                Err(err) => serialize_wire_value(&WebRpcWorkspaceWriteFileWire {
                    msg_type: WEB_RPC_WORKSPACE_WRITE_FILE,
                    request_id,
                    status: STATUS_ERROR,
                    path: clean_key,
                    bytes_written: 0,
                    error: Some(&err),
                }),
            }
        }
        _ => return None,
    };
    Some(response)
}

/// Dispatches a terminal, tool-call, Python script, or workspace VFS JSON RPC request,
/// returning a structured JSON error object if the request is unrecognized or malformed.
#[must_use]
pub fn dispatch_web_terminal_rpc(request_json: &str) -> String {
    if let Some(resp) = try_dispatch_web_terminal_rpc(request_json) {
        return resp;
    }
    serialize_wire_value(&WebRpcTerminalErrorWire {
        msg_type: WEB_RPC_TERMINAL_ERROR,
        status: STATUS_ERROR,
        error: "unrecognized or malformed web terminal RPC request",
    })
    .to_string()
}
