#![forbid(unsafe_code)]
//! Thin FFI boundary for concurrent terminal, `Monty` `IPython` REPL, and live `VT100` PTY sessions (`L75.E.1`, `L181.B`).

mod session_bridge;

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use flm_agent::terminal::{
    CompletionBadgeKind, CompletionCandidate, DEFAULT_PTY_COLS, DEFAULT_PTY_ROWS,
    DiagnosticSeverity, DiagnosticSlice, HighlightedSpan, InteractivePtyConfig,
    InteractivePtySession, MontyHostBridgeProvider, ProcessGroupRegistry, TerminalCompletionResult,
    TerminalEngineKind, TerminalHighlightKind, Vt100FrameSnapshot, Vt100InputEvent,
    complete_terminal_input as rust_complete_terminal_input,
    highlight_terminal_input as rust_highlight_terminal_input,
};
use flm_chat::{
    SharedWorkspaceCwd, TerminalId,
    terminal::{
        ChatAppMontyHostBridge, ConcurrentTerminalSession, RequestedTerminalKind,
        StructuredTerminalExecOutput, TerminalOpenSpec,
    },
};
use serde::Deserialize;
use session_bridge::{
    ConcurrentStreamTracker, FfiLiveTerminalBridge, ManagedTerminalEntry, ManagedTerminalInner,
    collect_concurrent_stream_chunks, has_initialized_registry, lookup_entry,
    recompute_hub_share_gate, record_completed_exec_chunk, record_completed_write_chunk,
    teardown_entry, terminal_registry,
};

use crate::{names, state::get_app};

static NEXT_TERMINAL_ID: AtomicU64 = AtomicU64::new(1);

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Deserialize)]
struct TerminalOpenEnvelope {
    engine: Option<String>,
    kind: Option<String>,
    mode: Option<String>,
    cwd: Option<String>,
    share_with_agent: Option<bool>,
    cols: Option<u16>,
    rows: Option<u16>,
    program: Option<String>,
    #[serde(default)]
    args: Vec<String>,
}

fn is_vt100_tag(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.eq_ignore_ascii_case(names::TERM_MODE_VT100)
        || trimmed.eq_ignore_ascii_case(names::TERM_MODE_LIVE)
        || trimmed.eq_ignore_ascii_case(names::TERM_KIND_VT100)
        || trimmed.eq_ignore_ascii_case(names::TERM_KIND_PTY_VT100)
}

fn parse_requested_kind_or_alias(raw: &str) -> Result<RequestedTerminalKind, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case(names::TERM_KIND_CONTAINER) {
        return Ok(RequestedTerminalKind::FlmBox);
    }
    if trimmed.eq_ignore_ascii_case(names::TERM_KIND_SANDBOX) {
        return Ok(RequestedTerminalKind::SandboxedShell);
    }
    if trimmed.eq_ignore_ascii_case(names::TERM_KIND_FULL_PTY) {
        return Ok(RequestedTerminalKind::PtyHost);
    }
    RequestedTerminalKind::from_str(trimmed).map_err(|err| err.to_string())
}

fn parse_requested_engine_for_intelligence(kind: &str) -> Result<TerminalEngineKind, String> {
    if is_vt100_tag(kind) {
        return Ok(TerminalEngineKind::PtyHost);
    }
    let parsed = parse_requested_kind_or_alias(kind)?;
    Ok(match parsed {
        RequestedTerminalKind::MontyRepl => TerminalEngineKind::MontyRepl,
        RequestedTerminalKind::FlmBox | RequestedTerminalKind::Bash => TerminalEngineKind::FlmBox,
        RequestedTerminalKind::PtyHost => TerminalEngineKind::PtyHost,
        RequestedTerminalKind::SandboxedShell => TerminalEngineKind::SandboxedShell,
        RequestedTerminalKind::TermuxBridge => TerminalEngineKind::TermuxBridge,
    })
}

/// Severity classification for a structured terminal diagnostic slice (`L181.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalDiagnosticSeverityDto {
    /// Fatal compile or runtime error.
    Error,
    /// Non-fatal compiler or linter warning.
    Warning,
    /// Informational note or traceback context frame.
    Note,
}

impl From<DiagnosticSeverity> for TerminalDiagnosticSeverityDto {
    fn from(value: DiagnosticSeverity) -> Self {
        match value {
            DiagnosticSeverity::Error => Self::Error,
            DiagnosticSeverity::Warning => Self::Warning,
            DiagnosticSeverity::Note => Self::Note,
        }
    }
}

/// Structured file/line diagnostic extracted from command or REPL output (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalDiagnosticDto {
    /// Optional source file path.
    pub file_path: Option<String>,
    /// Optional 1-based line number.
    pub line: Option<u32>,
    /// Optional 1-based column number.
    pub column: Option<u32>,
    /// Strongly-typed diagnostic severity.
    pub severity: TerminalDiagnosticSeverityDto,
    /// Optional compiler/exception code (`E0432`, `NameError`).
    pub error_code: Option<String>,
    /// Diagnostic summary message.
    pub message: String,
}

impl From<DiagnosticSlice> for TerminalDiagnosticDto {
    fn from(slice: DiagnosticSlice) -> Self {
        Self {
            file_path: slice.file_path,
            line: slice.line.and_then(|v| match u32::try_from(v) {
                Ok(n) => Some(n),
                Err(overflow) => {
                    tracing::debug!(line = v, error = %overflow, "Diagnostic line exceeded u32::MAX");
                    None
                }
            }),
            column: slice.column.and_then(|v| match u32::try_from(v) {
                Ok(n) => Some(n),
                Err(overflow) => {
                    tracing::debug!(column = v, error = %overflow, "Diagnostic column exceeded u32::MAX");
                    None
                }
            }),
            severity: TerminalDiagnosticSeverityDto::from(slice.severity),
            error_code: slice.error_code,
            message: slice.message,
        }
    }
}

/// Full-fidelity structured execution result returned by [`terminal_exec`] (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalExecResultDto {
    /// Monotonic block ID within the session.
    pub block_id: u64,
    /// Canonical engine wire ID (`monty_repl`, `flm_box`, `pty_host`, `sandboxed_shell`, `termux_bridge`).
    pub engine_id: String,
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
    /// Real process or Python REPL exit code (`0` success, `130` interrupted).
    pub exit_code: i32,
    /// Measured wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
    /// Active working directory after the command completed.
    pub cwd: String,
    /// Structured compiler/traceback diagnostics sliced from output.
    pub diagnostics: Vec<TerminalDiagnosticDto>,
}

impl From<StructuredTerminalExecOutput> for TerminalExecResultDto {
    fn from(out: StructuredTerminalExecOutput) -> Self {
        Self {
            block_id: out.block_id,
            engine_id: out.engine.as_str().to_owned(),
            stdout: out.stdout,
            stderr: out.stderr,
            exit_code: out.exit_code,
            elapsed_ms: out.elapsed_ms,
            cwd: out.cwd.to_string_lossy().into_owned(),
            diagnostics: out
                .diagnostics
                .into_iter()
                .map(TerminalDiagnosticDto::from)
                .collect(),
        }
    }
}

/// Strongly-typed completion category returned by [`terminal_complete_session_input`] (`L181.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalCompletionKindDto {
    /// Built-in shell applet.
    Applet,
    /// CLI flag (`-n`, `--help`).
    Flag,
    /// CLI subcommand (`cargo check`, `jj status`).
    Subcommand,
    /// Manual topic.
    ManPage,
    /// Directory path.
    Directory,
    /// File path.
    File,
    /// Environment variable.
    EnvVar,
    /// `IPython` `%magic`.
    Magic,
    /// Dynamic host or agent tool bridge method.
    Bridge,
    /// Dynamic bridge namespace (`llm.*`, `tools.*`, `agent.*`, `mobile.*`).
    Namespace,
    /// Python 3.12 built-in function.
    Builtin,
    /// Shell or Python language keyword.
    Keyword,
    /// Live interactive REPL session variable.
    Variable,
}

impl From<CompletionBadgeKind> for TerminalCompletionKindDto {
    fn from(value: CompletionBadgeKind) -> Self {
        match value {
            CompletionBadgeKind::Applet => Self::Applet,
            CompletionBadgeKind::Flag => Self::Flag,
            CompletionBadgeKind::Subcommand => Self::Subcommand,
            CompletionBadgeKind::ManPage => Self::ManPage,
            CompletionBadgeKind::Directory => Self::Directory,
            CompletionBadgeKind::File => Self::File,
            CompletionBadgeKind::EnvVar => Self::EnvVar,
            CompletionBadgeKind::Magic => Self::Magic,
            CompletionBadgeKind::Bridge => Self::Bridge,
            CompletionBadgeKind::Namespace => Self::Namespace,
            CompletionBadgeKind::Builtin => Self::Builtin,
            CompletionBadgeKind::Keyword => Self::Keyword,
            CompletionBadgeKind::Variable => Self::Variable,
        }
    }
}

/// Single completion candidate returned by [`terminal_complete_session_input`] (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalCompletionItemDto {
    /// Replacement token text to insert into `[replace_start..replace_end)`.
    pub insert_text: String,
    /// Display label in the autocomplete popup.
    pub display_label: String,
    /// Strongly-typed completion kind.
    pub kind: TerminalCompletionKindDto,
    /// Badge text (runtime Python type for variables, or category name).
    pub kind_badge: String,
    /// Documentation or value preview.
    pub detail: String,
}

impl From<CompletionCandidate> for TerminalCompletionItemDto {
    fn from(cand: CompletionCandidate) -> Self {
        let kind = TerminalCompletionKindDto::from(cand.badge_kind());
        Self {
            insert_text: cand.insert_text,
            display_label: cand.display_label,
            kind,
            kind_badge: cand.kind_badge,
            detail: cand.detail,
        }
    }
}

/// Structured completion response returned by [`terminal_complete_session_input`] (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalCompletionResultDto {
    /// Inclusive UTF-8 start byte offset in `line`.
    pub replace_start: usize,
    /// Exclusive UTF-8 end byte offset in `line`.
    pub replace_end: usize,
    /// Longest common prefix across all candidates.
    pub common_prefix: String,
    /// Ranked completion items.
    pub candidates: Vec<TerminalCompletionItemDto>,
}

impl From<TerminalCompletionResult> for TerminalCompletionResultDto {
    fn from(res: TerminalCompletionResult) -> Self {
        Self {
            replace_start: res.replace_start,
            replace_end: res.replace_end,
            common_prefix: res.common_prefix,
            candidates: res
                .candidates
                .into_iter()
                .map(TerminalCompletionItemDto::from)
                .collect(),
        }
    }
}

/// Semantic syntax token kind returned by [`highlight_terminal_input`] (`L181.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalHighlightKindDto {
    /// Shell applet or Python built-in function.
    CommandOrBuiltin,
    /// Language keyword (`if`, `for`, `def`, `import`).
    Keyword,
    /// CLI flag, `IPython` `%magic`, `?` introspection, or `!cmd`.
    FlagOrMagic,
    /// Quoted string literal.
    StringLiteral,
    /// `$ENV` variable or `llm.*`/`tools.*`/`agent.*`/`mobile.*` namespace.
    VariableOrNamespace,
    /// Pipe, redirection, comparison, or arithmetic operator.
    Operator,
    /// Comment (`# ...`).
    Comment,
    /// Numeric literal.
    Number,
    /// Identifier or path argument.
    Identifier,
}

impl From<TerminalHighlightKind> for TerminalHighlightKindDto {
    fn from(value: TerminalHighlightKind) -> Self {
        match value {
            TerminalHighlightKind::CommandOrBuiltin => Self::CommandOrBuiltin,
            TerminalHighlightKind::Keyword => Self::Keyword,
            TerminalHighlightKind::FlagOrMagic => Self::FlagOrMagic,
            TerminalHighlightKind::StringLiteral => Self::StringLiteral,
            TerminalHighlightKind::VariableOrNamespace => Self::VariableOrNamespace,
            TerminalHighlightKind::Operator => Self::Operator,
            TerminalHighlightKind::Comment => Self::Comment,
            TerminalHighlightKind::Number => Self::Number,
            TerminalHighlightKind::Identifier => Self::Identifier,
        }
    }
}

/// Contiguous UTF-8 byte span classified by [`highlight_terminal_input`] (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TerminalHighlightSpanDto {
    /// Inclusive start UTF-8 byte offset.
    pub start_byte: usize,
    /// Exclusive end UTF-8 byte offset.
    pub end_byte: usize,
    /// Semantic token classification.
    pub kind: TerminalHighlightKindDto,
}

impl From<HighlightedSpan> for TerminalHighlightSpanDto {
    fn from(span: HighlightedSpan) -> Self {
        Self {
            start_byte: span.start_byte,
            end_byte: span.end_byte,
            kind: TerminalHighlightKindDto::from(span.kind),
        }
    }
}

/// Closes and evicts all active terminal sessions on app reset or shutdown (`[S-04]`).
#[flutter_rust_bridge::frb(ignore)]
pub(crate) fn close_and_clear_all_terminal_sessions() {
    let Some(registry) = has_initialized_registry() else {
        return;
    };
    let drained: Vec<(TerminalId, Arc<ManagedTerminalEntry>)> = {
        let mut guard = match registry.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let items: Vec<(TerminalId, Arc<ManagedTerminalEntry>)> = guard.drain().collect();
        guard.shrink_to_fit();
        items
    };
    for (term_id, entry) in drained {
        teardown_entry(&term_id, &entry);
    }
}

/// Returns the number of currently tracked terminal sessions (for lifecycle leak tests).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn active_terminal_session_count() -> usize {
    let Some(registry) = has_initialized_registry() else {
        return 0;
    };
    match registry.lock() {
        Ok(g) => g.len(),
        Err(poisoned) => poisoned.into_inner().len(),
    }
}

/// Captures the latest [`Vt100FrameSnapshot`] from a live `VT100` terminal session.
///
/// # Errors
/// Returns an error if `id` is unknown or is not a live `VT100` PTY session.
#[flutter_rust_bridge::frb(ignore)]
pub fn terminal_vt100_snapshot(id: &str) -> Result<Vt100FrameSnapshot, String> {
    let entry = lookup_entry(id)?;
    match &entry.inner {
        ManagedTerminalInner::LiveVt100(pty) => Ok(pty.snapshot()),
        ManagedTerminalInner::Concurrent { .. } => {
            Err(format!("terminal session '{id}' is not in live VT100 mode"))
        }
    }
}

/// Dispatches a structured [`Vt100InputEvent`] to a live `VT100` terminal session.
///
/// # Errors
/// Returns an error if `id` is unknown, not in `VT100` mode, or PTY delivery fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn terminal_vt100_input(id: &str, event: &Vt100InputEvent) -> Result<usize, String> {
    let entry = lookup_entry(id)?;
    match &entry.inner {
        ManagedTerminalInner::LiveVt100(pty) => {
            pty.dispatch_input(event).map_err(|e| e.to_string())
        }
        ManagedTerminalInner::Concurrent { .. } => {
            Err(format!("terminal session '{id}' is not in live VT100 mode"))
        }
    }
}

/// Updates the `share_with_agent` privacy gate on an open terminal session.
///
/// # Errors
/// Returns an error if `id` does not match an active session.
#[flutter_rust_bridge::frb(ignore)]
pub fn terminal_set_shared_with_agent(id: &str, shared: bool) -> Result<(), String> {
    let entry = lookup_entry(id)?;
    entry.share_with_agent.store(shared, Ordering::SeqCst);
    recompute_hub_share_gate(shared);
    Ok(())
}

/// Returns the current `share_with_agent` privacy state of an open terminal session.
///
/// # Errors
/// Returns an error if `id` does not match an active session.
#[flutter_rust_bridge::frb(ignore)]
pub fn terminal_is_shared_with_agent(id: &str) -> Result<bool, String> {
    let entry = lookup_entry(id)?;
    Ok(entry.share_with_agent.load(Ordering::SeqCst))
}

fn open_live_vt100_session(
    cwd: Option<&str>,
    cols: u16,
    rows: u16,
    program: Option<String>,
    args: Vec<String>,
    share_with_agent: bool,
) -> Result<String, String> {
    let app = get_app().map_err(|err| {
        format!("Cannot open terminal session: application context unavailable ({err})")
    })?;
    let shared_cwd = SharedWorkspaceCwd::new(app.workdir());
    if let Some(raw_cwd) = cwd {
        let trimmed = raw_cwd.trim();
        if !trimmed.is_empty()
            && trimmed != names::TERM_VIRTUAL_WORKSPACE_CWD
            && trimmed != names::TERM_ROOT_SLASH
            && trimmed != names::TERM_TILDE
        {
            let candidate =
                if let Some(rel) = trimmed.strip_prefix(names::TERM_VIRTUAL_WORKSPACE_SLASH) {
                    shared_cwd.root().join(rel)
                } else {
                    PathBuf::from(trimmed)
                };
            if candidate.exists()
                && let Err(err) = shared_cwd.set(&candidate)
            {
                tracing::debug!(requested = %trimmed, error = %err, "ignoring initial VT100 cwd outside workspace");
            }
        }
    }
    let mut cfg = InteractivePtyConfig::shell(shared_cwd.get(), cols, rows);
    cfg.program = program;
    cfg.args = args;
    let pty = InteractivePtySession::spawn(cfg, ProcessGroupRegistry::new())
        .map_err(|e| e.to_string())?;
    let seq = NEXT_TERMINAL_ID.fetch_add(1, Ordering::Relaxed);
    let id = TerminalId::new(format!("term_{seq:04}"));
    let id_str = id.as_str().to_owned();
    app.terminal_hub()
        .set_live_bridge(Some(Arc::new(FfiLiveTerminalBridge)));
    let entry = Arc::new(ManagedTerminalEntry {
        share_with_agent: AtomicBool::new(share_with_agent),
        inner: ManagedTerminalInner::LiveVt100(Arc::new(pty)),
    });
    terminal_registry()
        .lock()
        .map_err(|err| format!("terminal registry mutex poisoned: {err}"))?
        .insert(id, entry);
    recompute_hub_share_gate(share_with_agent);
    Ok(id_str)
}

fn open_concurrent_session(
    requested_kind: RequestedTerminalKind,
    cwd: Option<String>,
    cols: Option<u16>,
    rows: Option<u16>,
    share_with_agent: bool,
) -> Result<String, String> {
    let app = get_app().map_err(|err| {
        format!("Cannot open terminal session: application context unavailable ({err})")
    })?;
    let workdir = app.workdir();
    let store_dir = Some(app.store_dir().to_path_buf());
    let shared_cwd = SharedWorkspaceCwd::new(workdir);
    let (full_shell, anonymous_mode, termux_configured) = match app.config_service().snapshot() {
        Ok(snap) => (
            snap.config.shell.full_shell,
            snap.config.execution.default_mode.is_anonymous(),
            snap.config.shell.is_termux_bridge_active(),
        ),
        Err(snap_err) => {
            tracing::debug!(
                "failed to read config snapshot in terminal_open_with_options: {snap_err}"
            );
            (false, false, false)
        }
    };
    let host_bridge: Option<Arc<dyn MontyHostBridgeProvider>> =
        if requested_kind == RequestedTerminalKind::MontyRepl {
            Some(Arc::new(ChatAppMontyHostBridge::new((*app).clone())))
        } else {
            None
        };
    let initial_cwd = match cwd {
        Some(raw) => {
            let candidate = PathBuf::from(&raw);
            flm_agent::terminal::validate_terminal_cwd_path(&candidate)
                .map_err(|err| err.to_string())?;
            if raw.trim().is_empty() {
                None
            } else {
                Some(candidate)
            }
        }
        None => None,
    };
    let seq = NEXT_TERMINAL_ID.fetch_add(1, Ordering::Relaxed);
    let id = TerminalId::new(format!("term_{seq:04}"));
    let id_str = id.as_str().to_owned();
    let mut spec =
        TerminalOpenSpec::for_current_platform(id.clone(), requested_kind, shared_cwd, store_dir);
    spec.initial_cwd = initial_cwd;
    spec.initial_cols = cols;
    spec.initial_rows = rows;
    spec.full_shell = full_shell || requested_kind == RequestedTerminalKind::PtyHost;
    spec.anonymous_mode = anonymous_mode;
    spec.termux_configured = termux_configured;
    spec.host_bridge = host_bridge;

    let session = ConcurrentTerminalSession::open(spec).map_err(|err| err.to_string())?;
    app.terminal_hub()
        .set_live_bridge(Some(Arc::new(FfiLiveTerminalBridge)));
    let entry = Arc::new(ManagedTerminalEntry {
        share_with_agent: AtomicBool::new(share_with_agent),
        inner: ManagedTerminalInner::Concurrent {
            session: Arc::new(session),
            stream_tracker: Mutex::new(ConcurrentStreamTracker::new()),
        },
    });
    terminal_registry()
        .lock()
        .map_err(|err| format!("terminal registry mutex poisoned: {err}"))?
        .insert(id, entry);
    recompute_hub_share_gate(share_with_agent);
    Ok(id_str)
}

/// Opens a new terminal session for a validated engine kind or JSON spec (`L75.E.1`, `L181.B`).
///
/// Accepts `monty_repl`, `flm_box`, `pty_host`, `sandboxed_shell`, `bash`, `termux_bridge`,
/// `vt100`, or a JSON open envelope sharing `WorkspaceContext.cwd`.
///
/// # Errors
/// Returns a typed error string if `kind` is unknown, disallowed, or app state is uninitialized.
pub fn terminal_open(kind: String) -> Result<String, String> {
    let trimmed = kind.trim();
    if trimmed.starts_with(names::TERM_JSON_OPEN_BRACE) {
        let env: TerminalOpenEnvelope = serde_json::from_str(trimmed)
            .map_err(|err| format!("invalid terminal_open JSON spec: {err}"))?;
        let selector = env.engine.or(env.kind);
        let is_vt100 = env.mode.as_deref().is_some_and(is_vt100_tag)
            || selector.as_deref().is_some_and(is_vt100_tag);
        if is_vt100 {
            let share = env.share_with_agent != Some(false);
            return open_live_vt100_session(
                env.cwd.as_deref(),
                env.cols.unwrap_or(DEFAULT_PTY_COLS),
                env.rows.unwrap_or(DEFAULT_PTY_ROWS),
                env.program,
                env.args,
                share,
            );
        }
        let requested_kind = match selector.as_deref() {
            Some(sel) => parse_requested_kind_or_alias(sel)?,
            None => RequestedTerminalKind::Bash,
        };
        return open_concurrent_session(
            requested_kind,
            env.cwd,
            env.cols,
            env.rows,
            env.share_with_agent != Some(false),
        );
    }
    if is_vt100_tag(trimmed) {
        return open_live_vt100_session(
            None,
            DEFAULT_PTY_COLS,
            DEFAULT_PTY_ROWS,
            None,
            Vec::new(),
            true,
        );
    }
    terminal_open_with_options(kind, None, None, None)
}

/// Opens a terminal session with explicit injection-safe `cwd` and initial dimensions (`L181.B`).
///
/// # Errors
/// Returns a typed error string if `kind` is unknown, `cwd` is invalid, or app state is unavailable.
pub fn terminal_open_with_options(
    kind: String,
    cwd: Option<String>,
    cols: Option<u16>,
    rows: Option<u16>,
) -> Result<String, String> {
    let requested_kind = parse_requested_kind_or_alias(&kind)?;
    drop(kind);
    open_concurrent_session(requested_kind, cwd, cols, rows, true)
}

/// Executes `command` with preserved indentation and returns full structured result metadata (`L181.B`).
///
/// # Errors
/// Returns an error if `id` is unknown, closed, in live `VT100` mode, or engine execution fails.
pub fn terminal_exec(id: String, command: String) -> Result<TerminalExecResultDto, String> {
    let entry = lookup_entry(&id)?;
    drop(id);
    match &entry.inner {
        ManagedTerminalInner::Concurrent {
            session,
            stream_tracker,
        } => {
            let output = session.exec(&command).map_err(|err| err.to_string())?;
            drop(command);
            record_completed_exec_chunk(session, stream_tracker, &output);
            Ok(TerminalExecResultDto::from(output))
        }
        ManagedTerminalInner::LiveVt100(_) => Err(
            "terminal_exec is unavailable for live VT100 PTY sessions; use terminal_write"
                .to_owned(),
        ),
    }
}

/// Writes an input line, `\x03` `SIGINT` byte, raw PTY bytes, or `\0`-prefixed [`Vt100InputEvent`]
/// JSON control packet to an open terminal session (`L75.E.1`, `L181.B`).
///
/// # Errors
/// Returns an error if the terminal ID is not found or command/PTY execution fails.
pub fn terminal_write(id: String, input: String) -> Result<String, String> {
    let entry = lookup_entry(&id)?;
    drop(id);
    if let Some(ctrl_json) = input.strip_prefix(names::TERM_VT100_CTRL_PREFIX) {
        let ev: Vt100InputEvent = serde_json::from_str(ctrl_json)
            .map_err(|e| format!("invalid Vt100InputEvent payload: {e}"))?;
        if let Vt100InputEvent::SetShare { shared } = ev {
            entry.share_with_agent.store(shared, Ordering::SeqCst);
            recompute_hub_share_gate(shared);
            drop(input);
            return Ok(String::new());
        }
        if let ManagedTerminalInner::LiveVt100(pty) = &entry.inner {
            let _bytes_written = pty.dispatch_input(&ev).map_err(|e| e.to_string())?;
            drop(input);
            return Ok(String::new());
        }
    }
    match &entry.inner {
        ManagedTerminalInner::LiveVt100(pty) => {
            pty.write_raw(input.as_bytes()).map_err(|e| e.to_string())?;
            drop(input);
            Ok(String::new())
        }
        ManagedTerminalInner::Concurrent {
            session,
            stream_tracker,
        } => {
            if input == names::TERM_SIGINT_BYTE {
                let _interrupted = session.interrupt();
                drop(input);
                return Ok(String::new());
            }
            let chunk = session.write_line(&input).map_err(|err| err.to_string())?;
            drop(input);
            let rendered_text = chunk.text.clone();
            record_completed_write_chunk(session, stream_tracker, chunk);
            Ok(rendered_text)
        }
    }
}

/// Updates an open session's working directory directly without shell `cd` interpolation (`L181.B`).
///
/// # Errors
/// Returns an error if `id` is unknown, in `VT100` mode, or `cwd` violates sandbox boundaries.
pub fn terminal_set_cwd(id: String, cwd: String) -> Result<String, String> {
    let entry = lookup_entry(&id)?;
    drop(id);
    match &entry.inner {
        ManagedTerminalInner::Concurrent { session, .. } => {
            let updated = session
                .set_cwd(&PathBuf::from(&cwd))
                .map_err(|err| err.to_string())?;
            drop(cwd);
            Ok(updated.to_string_lossy().into_owned())
        }
        ManagedTerminalInner::LiveVt100(_) => {
            Err("terminal_set_cwd is unavailable for live VT100 PTY sessions".to_owned())
        }
    }
}

/// Delivers immediate non-blocking `Ctrl+C` (`SIGINT` / `KeyboardInterrupt`) to session `id` (`L181.B`).
///
/// # Errors
/// Returns an error if the terminal ID is not found or PTY write fails.
pub fn terminal_interrupt(id: String) -> Result<bool, String> {
    let entry = lookup_entry(&id)?;
    drop(id);
    match &entry.inner {
        ManagedTerminalInner::Concurrent { session, .. } => Ok(session.interrupt()),
        ManagedTerminalInner::LiveVt100(pty) => {
            pty.write_raw(names::TERM_SIGINT_BYTE.as_bytes())
                .map_err(|e| e.to_string())?;
            Ok(true)
        }
    }
}

/// Returns incremental streamed output chunks (or latest [`Vt100FrameSnapshot`] JSON) with `seq > since_seq`
/// without blocking on in-flight execution (`L75.E.1`, `L181.B`).
///
/// # Errors
/// Returns an error if the terminal ID is not found or serialization fails.
pub fn terminal_stream(id: String, since_seq: u64) -> Result<Vec<String>, String> {
    let entry = lookup_entry(&id)?;
    drop(id);
    match &entry.inner {
        ManagedTerminalInner::LiveVt100(pty) => match pty.snapshot_if_newer(since_seq) {
            Some(snap) => {
                let json = serde_json::to_string(&snap).map_err(|e| e.to_string())?;
                Ok(vec![json])
            }
            None => Ok(Vec::new()),
        },
        ManagedTerminalInner::Concurrent {
            session,
            stream_tracker,
        } => {
            let chunks = collect_concurrent_stream_chunks(session, stream_tracker, since_seq);
            let mut out = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                let json = serde_json::to_string(&chunk).map_err(|err| err.to_string())?;
                out.push(json);
            }
            Ok(out)
        }
    }
}

/// Resizes an open terminal session viewport without blocking on in-flight execution (`L181.B`).
///
/// # Errors
/// Returns an error if the terminal ID is not found or PTY `TIOCSWINSZ` fails.
pub fn terminal_resize(id: String, cols: u16, rows: u16) -> Result<(), String> {
    let entry = lookup_entry(&id)?;
    drop(id);
    match &entry.inner {
        ManagedTerminalInner::Concurrent { session, .. } => {
            session.resize(cols, rows).map_err(|err| err.to_string())
        }
        ManagedTerminalInner::LiveVt100(pty) => {
            pty.resize(cols, rows).map_err(|err| err.to_string())
        }
    }
}

/// Closes an open terminal session, interrupting any running command and persisting state (`L181.B`).
///
/// # Errors
/// Returns an error if the terminal ID is not found or persistence fails.
pub fn terminal_close(id: String) -> Result<(), String> {
    let term_id = TerminalId::new(id);
    let entry = {
        let mut guard = terminal_registry()
            .lock()
            .map_err(|err| format!("terminal registry mutex poisoned: {err}"))?;
        guard
            .remove(&term_id)
            .ok_or_else(|| format!("terminal session '{}' not found", term_id.as_str()))?
    };
    match &entry.inner {
        ManagedTerminalInner::Concurrent { session, .. } => {
            let _persisted = session.close().map_err(|err| err.to_string())?;
        }
        ManagedTerminalInner::LiveVt100(pty) => {
            pty.shutdown();
        }
    }
    recompute_hub_share_gate(true);
    Ok(())
}

fn format_completion_candidates(line: &str, res: TerminalCompletionResult) -> Vec<String> {
    let prefix = line.get(..res.replace_start).unwrap_or(names::EMPTY_STR);
    res.candidates
        .into_iter()
        .map(|cand| format!("{prefix}{}", cand.insert_text))
        .collect()
}

fn try_complete_from_session_id(
    session_id: &str,
    line: &str,
    cursor_byte_pos: usize,
) -> Option<Vec<String>> {
    if session_id.is_empty() {
        return None;
    }
    let entry = match lookup_entry(session_id) {
        Ok(found) => found,
        Err(err) => {
            tracing::trace!(error = %err, session_id, "completion hint is not an active session id");
            return None;
        }
    };
    match &entry.inner {
        ManagedTerminalInner::Concurrent { session, .. } => {
            let res = session.complete_input(line, cursor_byte_pos);
            Some(format_completion_candidates(line, res))
        }
        ManagedTerminalInner::LiveVt100(pty) => {
            let live_dir = pty.live_cwd();
            let res = flm_agent::terminal::complete_against_host_dir(
                TerminalEngineKind::PtyHost,
                &live_dir,
                &live_dir,
                line,
                cursor_byte_pos,
            );
            Some(format_completion_candidates(line, res))
        }
    }
}

/// Computes context-aware `Tab` completions using either a live terminal session (`"term_0001"` or
/// `"term_0001|monty_repl"`) or the active engine kind against the application workspace directory.
#[must_use]
pub(crate) fn complete_terminal_input_ffi(
    engine_or_session: &str,
    line: &str,
    cursor_byte_pos: usize,
) -> Vec<String> {
    let (session_hint, engine_hint) = match engine_or_session.split_once(names::TERM_SESSION_SEP) {
        Some((sid, eng)) => (Some(sid.trim()), eng.trim()),
        None => (None, engine_or_session.trim()),
    };
    if let Some(items) =
        session_hint.and_then(|sid| try_complete_from_session_id(sid, line, cursor_byte_pos))
    {
        return items;
    }
    if let Some(items) = try_complete_from_session_id(engine_hint, line, cursor_byte_pos) {
        return items;
    }
    let resolved_engine =
        parse_requested_engine_for_intelligence(engine_hint).unwrap_or(TerminalEngineKind::FlmBox);
    if let Some(registry) = has_initialized_registry() {
        let matching: Option<Arc<ConcurrentTerminalSession>> = match registry.lock() {
            Ok(reg_guard) => reg_guard
                .values()
                .find_map(|candidate| match &candidate.inner {
                    ManagedTerminalInner::Concurrent { session, .. }
                        if session.engine_kind() == resolved_engine =>
                    {
                        Some(Arc::clone(session))
                    }
                    ManagedTerminalInner::Concurrent { .. }
                    | ManagedTerminalInner::LiveVt100(_) => None,
                }),
            Err(err) => {
                tracing::warn!(error = %err, "terminal registry poisoned during completion");
                None
            }
        };
        if let Some(sess) = matching {
            let res = sess.complete_input(line, cursor_byte_pos);
            return format_completion_candidates(line, res);
        }
    }
    let res = match get_app() {
        Ok(app) => {
            let wd = app.workdir();
            flm_agent::terminal::complete_against_host_dir(
                resolved_engine,
                &wd,
                &wd,
                line,
                cursor_byte_pos,
            )
        }
        Err(err) => {
            tracing::trace!(error = %err, "complete_terminal_input_ffi standalone fallback");
            flm_agent::terminal::complete_against_host_dir(
                resolved_engine,
                Path::new(names::TERM_VIRTUAL_WORKSPACE_CWD),
                Path::new(names::TERM_VIRTUAL_WORKSPACE_CWD),
                line,
                cursor_byte_pos,
            )
        }
    };
    format_completion_candidates(line, res)
}

/// Computes Rust SSOT context-aware `Tab` completions (live session state when `id` is provided, `L181.B`).
///
/// # Errors
/// Returns a typed error string if `engine_id` is unknown (or `id` is provided and not found).
#[flutter_rust_bridge::frb(sync)]
pub fn terminal_complete_session_input(
    id: Option<String>,
    engine_id: String,
    line: String,
    cursor_byte_pos: usize,
) -> Result<TerminalCompletionResultDto, String> {
    let engine_kind = parse_requested_engine_for_intelligence(&engine_id)?;
    drop(engine_id);
    let result = if let Some(session_id) = id {
        let entry = lookup_entry(&session_id)?;
        match &entry.inner {
            ManagedTerminalInner::Concurrent { session, .. }
                if session.engine_kind() == engine_kind =>
            {
                session.complete_input(&line, cursor_byte_pos)
            }
            ManagedTerminalInner::LiveVt100(pty) => {
                let live_dir = pty.live_cwd();
                flm_agent::terminal::complete_against_host_dir(
                    TerminalEngineKind::PtyHost,
                    &live_dir,
                    &live_dir,
                    &line,
                    cursor_byte_pos,
                )
            }
            ManagedTerminalInner::Concurrent { .. } => rust_complete_terminal_input(
                engine_kind,
                &line,
                cursor_byte_pos,
                None,
                None,
                &BTreeMap::new(),
            ),
        }
    } else {
        rust_complete_terminal_input(
            engine_kind,
            &line,
            cursor_byte_pos,
            None,
            None,
            &BTreeMap::new(),
        )
    };
    drop(line);
    Ok(TerminalCompletionResultDto::from(result))
}

/// Tokenizes and classifies terminal or `Monty` REPL input via Rust SSOT syntax highlighting (`L181.B`).
///
/// # Errors
/// Returns a typed error string if `engine_id` is not a recognized terminal kind.
#[flutter_rust_bridge::frb(sync)]
pub fn highlight_terminal_input(
    engine_id: String,
    line: String,
) -> Result<Vec<TerminalHighlightSpanDto>, String> {
    let engine_kind = parse_requested_engine_for_intelligence(&engine_id)?;
    drop(engine_id);
    let spans = rust_highlight_terminal_input(engine_kind, &line);
    drop(line);
    Ok(spans
        .into_iter()
        .map(TerminalHighlightSpanDto::from)
        .collect())
}
