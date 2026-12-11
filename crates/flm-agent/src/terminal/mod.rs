//! 4-Engine Terminal subsystem with structured command block framing and diagnostic slicing (`L92.A.1`, `L92.A.2`).
pub mod completion;

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Command block types, IDs, and execution provenance.
pub mod block;
/// Terminal engine errors.
pub mod error;
/// Pure-Rust in-process POSIX applet engine.
pub mod flm_box;
/// Live streaming full-duplex OS PTY session backed by `Vt100Emulator` (native targets).
#[cfg(not(target_arch = "wasm32"))]
pub mod live_pty;
/// Embedded stateful Python REPL engine.
///
/// Stateful embedded Python REPL terminal engine powered by `monty` (`L92.A.1`).
pub mod monty_repl;
/// Host PTY and system shell execution engine.
pub mod pty_host;
/// Zero-subprocess sandboxed terminal & VFS tool session (`FlmBox` + `MontyRepl`).
pub mod sandboxed_session;
pub mod sandboxed_shell;
/// Compiler diagnostic and Python traceback slicer.
pub mod sink;
pub mod slicer;
pub mod termux_bridge;
/// Shared cross-platform `VT100` / xterm cell-grid emulator (`vim`, `htop`, `less`, alternate screen, DEC modes).
pub mod vt100_emulator;

pub use block::{
    CommandBlockId, CommandBlockIdGenerator, TerminalBlockId, TerminalBlockStatus,
    TerminalCommandBlock, TerminalExecutionOrigin,
};
pub use error::{TerminalError, validate_terminal_cwd_path};
pub use flm_box::{
    FlmBoxEngine, MontyAgentBridgeMethod, MontyHostBridgeError, MontyHostBridgeProvider,
    MontyLlmBridgeMethod, MontyMobileBridgeMethod, MontyModelDescriptor, complete_against_host_dir,
    create_shared_box_and_repl_engines,
};
pub use flm_common::terminal::{ParseTerminalEngineError, TerminalEngineKind, TerminalKind};
pub use flm_config::security::normalize_shell_path;
#[cfg(not(target_arch = "wasm32"))]
pub use live_pty::{InteractivePtyConfig, InteractivePtySession};
pub use monty_repl::MontyReplEngine;
pub use pty_host::{
    DEFAULT_PTY_COLS, DEFAULT_PTY_ROWS, ProcessGroupRegistry, PtyHostEngine, PtyLiveControl,
};
pub use sandboxed_session::{
    DEFAULT_WEB_WORKSPACE_CWD, OPFS_WORKSPACE_URI_PREFIX, SandboxedCommandBlockResult,
    SandboxedToolSession, SandboxedVfsDirEntry, WEB_RPC_RUN_SCRIPT, WEB_RPC_TERMINAL_EXEC,
    WEB_RPC_TOOL_CALL, WEB_RPC_TOOL_CALL_RESULT, WEB_RPC_VT100_FEED, WEB_RPC_VT100_INPUT,
    WEB_RPC_VT100_RESIZE, WEB_RPC_VT100_SNAPSHOT, WEB_RPC_WORKSPACE_LIST_DIR,
    WEB_RPC_WORKSPACE_READ_FILE, WEB_RPC_WORKSPACE_ROOTS, WEB_RPC_WORKSPACE_WRITE_FILE,
    WebTerminalSession, available_web_terminal_engines, default_web_terminal_engine,
    dispatch_web_terminal_rpc, format_block_tool_result_typed, try_dispatch_web_terminal_rpc,
};
pub use sandboxed_shell::{EngineInterruptHandle, SandboxedShellControl, SandboxedShellEngine};
pub use sink::{
    DEFAULT_TERMINAL_SESSION_ID, TerminalControlSignal, TerminalExecutionSink,
    TerminalSendInputOutcome, UserTerminalSession,
};
pub use slicer::{DiagnosticSeverity, DiagnosticSlice, TerminalTracebackSlicer};
pub use termux_bridge::{
    TERMUX_APT_BINARY, TERMUX_BASH_BINARY, TERMUX_PKG_BINARY, TermuxBridgeEngine,
    TermuxCommandRunner, TermuxIpcOutput, build_termux_env_pairs, build_termux_path_env,
    clear_global_termux_ipc_runner, global_termux_ipc_runner, is_termux_prefix_available,
    register_global_termux_ipc_runner, translate_pkg_command,
};
pub use vt100_emulator::{
    DEFAULT_VT100_SCROLLBACK_ROWS, FRAME_TYPE_VT100, VT100_FLAG_BOLD, VT100_FLAG_DIM,
    VT100_FLAG_INVERSE, VT100_FLAG_ITALIC, VT100_FLAG_UNDERLINE, Vt100Color, Vt100CursorShape,
    Vt100Emulator, Vt100FrameSnapshot, Vt100InputEvent, Vt100Key, Vt100Modifiers, Vt100MouseAction,
    Vt100MouseButton, Vt100MouseMode, Vt100Span, encode_vt100_key, encode_vt100_mouse,
    encode_vt100_paste,
};

/// Streamed terminal execution event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TerminalEvent {
    /// Text emitted on stdout or stderr.
    Output {
        /// True if emitted on standard error.
        is_stderr: bool,
        /// Chunk text payload.
        text: String,
    },
    /// Process or execution pipeline completed with an exit code.
    Exit {
        /// Exit code (0 for success).
        exit_code: i32,
    },
    /// Active working directory changed as a result of execution (`cd`).
    CwdChanged {
        /// New canonical working directory.
        new_cwd: PathBuf,
    },
}

/// Unified interface for terminal execution backends (`L92.A.1`).
pub trait TerminalEngine: Send + Sync {
    /// Returns the engine kind variant.
    fn engine_kind(&self) -> TerminalEngineKind;

    /// Initializes or resets the engine session state.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if engine initialization or reset fails.
    fn init(&mut self) -> Result<(), TerminalError>;

    /// Executes a command and frames the execution into a [`TerminalCommandBlock`].
    ///
    /// # Errors
    /// Returns [`TerminalError`] if command execution fails.
    fn exec(&mut self, command: &str) -> Result<TerminalCommandBlock, TerminalError>;

    /// Streams pending output bytes accumulated since the last stream call.
    fn stream_output(&mut self) -> Vec<u8>;

    /// Sends input (stdin or control character) to the engine.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if sending input to the session fails.
    fn send_input(&mut self, input: &str) -> Result<(), TerminalError>;

    /// Kills or cancels any active command execution.
    ///
    /// # Errors
    /// Returns [`TerminalError`] if terminating the active execution fails.
    fn kill(&mut self) -> Result<(), TerminalError>;

    /// Executes a command while delivering incremental `(is_stderr, chunk)` output in real time (`L181.B`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if command execution fails.
    fn exec_streaming(
        &mut self,
        command: &str,
        on_chunk: &mut dyn FnMut(bool, &str),
    ) -> Result<TerminalCommandBlock, TerminalError> {
        let block = self.exec(command)?;
        if !block.stdout_bytes.is_empty() {
            on_chunk(false, &block.stdout_lossy());
        }
        if !block.stderr_bytes.is_empty() {
            on_chunk(true, &block.stderr_lossy());
        }
        Ok(block)
    }

    /// Updates the active working directory directly without unquoted shell `cd` interpolation (`L181.B`).
    fn set_cwd(&mut self, _cwd: &std::path::Path) {}

    /// Returns the active working directory tracked by this engine, if available (`L181.B`).
    fn current_cwd(&self) -> Option<PathBuf> {
        None
    }

    /// Computes context-aware `Tab` completions using the engine's live state (`L181.B`).
    fn complete_input(&self, line: &str, cursor_byte_pos: usize) -> TerminalCompletionResult {
        complete_terminal_input(
            self.engine_kind(),
            line,
            cursor_byte_pos,
            None,
            None,
            &std::collections::BTreeMap::new(),
        )
    }

    /// Resizes the terminal viewport (`cols`, `rows`) (`L92.A.3`).
    ///
    /// # Errors
    /// Returns [`TerminalError`] if resizing the underlying PTY or terminal fails.
    fn resize(&mut self, _cols: u16, _rows: u16) -> Result<(), TerminalError> {
        Ok(())
    }

    /// Drains all pending terminal events.
    fn drain_events(&mut self) -> Vec<TerminalEvent>;

    /// Computes context-aware `Tab` completions using this engine's live VFS, env, and variables.
    fn complete_session_input(
        &self,
        line: &str,
        cursor_byte_pos: usize,
    ) -> TerminalCompletionResult {
        complete_terminal_input(
            self.engine_kind(),
            line,
            cursor_byte_pos,
            None,
            None,
            &std::collections::BTreeMap::new(),
        )
    }

    /// Synchronizes the engine's active working directory when supported.
    fn sync_cwd(&mut self, _cwd: &std::path::Path) {}
}

/// Factory function to create an engine instance for a given [`TerminalEngineKind`].
#[must_use]
pub fn create_engine(kind: TerminalEngineKind) -> Box<dyn TerminalEngine + Send + Sync> {
    match kind {
        TerminalEngineKind::FlmBox => Box::new(FlmBoxEngine::new()),
        TerminalEngineKind::MontyRepl => Box::new(MontyReplEngine::new()),
        TerminalEngineKind::SandboxedShell => Box::new(SandboxedShellEngine::default()),
        TerminalEngineKind::PtyHost => Box::new(PtyHostEngine::default()),
        TerminalEngineKind::TermuxBridge => Box::new(TermuxBridgeEngine::default()),
    }
}

/// Factory function creating a terminal engine rooted directly at `cwd` with zero `cd` injection (`L181.B`).
#[must_use]
pub fn create_engine_with_cwd(
    kind: TerminalEngineKind,
    cwd: &std::path::Path,
) -> Box<dyn TerminalEngine + Send + Sync> {
    match kind {
        TerminalEngineKind::FlmBox => Box::new(FlmBoxEngine::with_cwd(cwd)),
        TerminalEngineKind::MontyRepl => Box::new(MontyReplEngine::with_cwd(cwd)),
        TerminalEngineKind::SandboxedShell => Box::new(SandboxedShellEngine::new(cwd)),
        TerminalEngineKind::PtyHost => Box::new(PtyHostEngine::new(cwd)),
        TerminalEngineKind::TermuxBridge => Box::new(TermuxBridgeEngine::new(cwd)),
    }
}

pub use completion::{
    CompletionBadgeKind, CompletionCandidate, HighlightedSpan, IpythonEnvAction,
    IpythonEnvDirective, IpythonPreprocessOutcome, TerminalCompletionResult, TerminalHighlightKind,
    complete_terminal_input, highlight_terminal_input, is_hidden_ipython_var,
    preprocess_ipython_command,
};
