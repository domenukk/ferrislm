#![forbid(unsafe_code)]
//! Strongly-typed terminal kind parser, open options, and structured execution result (`L181.B`).

use std::{fmt, path::PathBuf, str::FromStr, sync::Arc};

use flm_agent::{
    ProcessGroupRegistry,
    terminal::{MontyHostBridgeProvider, TerminalEngineKind},
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::{
    SharedWorkspaceCwd, TerminalId, TerminalKind, available_terminal_engines,
    select_default_terminal_engine,
};
use crate::error::ChatError;

const KIND_MONTY_REPL: &str = "monty_repl";
const KIND_FLM_BOX: &str = "flm_box";
const KIND_PTY_HOST: &str = "pty_host";
const KIND_SANDBOXED_SHELL: &str = "sandboxed_shell";
const KIND_BASH: &str = "bash";
const KIND_TERMUX_BRIDGE: &str = "termux_bridge";

/// Typed error returned when an unknown terminal kind wire string is supplied (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error(
    "unknown terminal kind '{input}': expected one of monty_repl, flm_box, pty_host, sandboxed_shell, bash, termux_bridge"
)]
pub struct ParseTerminalKindError {
    /// Rejected raw wire string.
    pub input: String,
}

/// Strongly-typed terminal kind requested when opening a terminal session (`L181.B`).
///
/// Rejects unknown wire strings rather than silently defaulting to `Bash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestedTerminalKind {
    /// Stateful in-process `Monty` `IPython` 3.12 REPL (`monty_repl`, `monty`, `python`).
    MontyRepl,
    /// Pure-Rust in-process POSIX container shell (`flm_box`).
    FlmBox,
    /// Persistent host pseudoterminal (`pty_host`).
    PtyHost,
    /// Workspace-sandboxed host shell (`sandboxed_shell`).
    SandboxedShell,
    /// Platform-default POSIX shell (`bash`, `sh`).
    Bash,
    /// Android Termux `$PREFIX` & `RUN_COMMAND` IPC bridge (`termux_bridge`, `termux`).
    TermuxBridge,
}

impl RequestedTerminalKind {
    /// Returns the canonical `snake_case` wire identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MontyRepl => KIND_MONTY_REPL,
            Self::FlmBox => KIND_FLM_BOX,
            Self::PtyHost => KIND_PTY_HOST,
            Self::SandboxedShell => KIND_SANDBOXED_SHELL,
            Self::Bash => KIND_BASH,
            Self::TermuxBridge => KIND_TERMUX_BRIDGE,
        }
    }

    /// Maps this requested kind onto the persistence `TerminalKind` (`Bash | Python`).
    #[must_use]
    pub const fn persisted_kind(self) -> TerminalKind {
        match self {
            Self::MontyRepl => TerminalKind::Python,
            Self::FlmBox
            | Self::PtyHost
            | Self::SandboxedShell
            | Self::Bash
            | Self::TermuxBridge => TerminalKind::Bash,
        }
    }

    /// Resolves the concrete [`TerminalEngineKind`] for the given platform and privacy profile.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if the requested engine is forbidden on `host`
    /// or under `anonymous_mode`.
    pub fn resolve_engine(
        self,
        host: flm_agent::HostCapabilities,
        full_shell: bool,
        anonymous_mode: bool,
        termux_configured: bool,
    ) -> Result<TerminalEngineKind, ChatError> {
        let effective_full_shell = full_shell || matches!(self, Self::PtyHost);
        let mut allowed = available_terminal_engines(host, effective_full_shell, anonymous_mode);
        if matches!(self, Self::TermuxBridge)
            && !anonymous_mode
            && (matches!(host.target_family, flm_agent::TargetFamily::Android)
                || flm_agent::terminal::global_termux_ipc_runner().is_some())
            && !allowed.contains(&TerminalEngineKind::TermuxBridge)
        {
            allowed.push(TerminalEngineKind::TermuxBridge);
        }

        let target = match self {
            Self::MontyRepl => TerminalEngineKind::MontyRepl,
            Self::FlmBox => TerminalEngineKind::FlmBox,
            Self::PtyHost => TerminalEngineKind::PtyHost,
            Self::SandboxedShell => TerminalEngineKind::SandboxedShell,
            Self::TermuxBridge => TerminalEngineKind::TermuxBridge,
            Self::Bash => {
                if !anonymous_mode
                    && termux_configured
                    && (allowed.contains(&TerminalEngineKind::TermuxBridge)
                        || flm_agent::terminal::global_termux_ipc_runner().is_some())
                {
                    return Ok(TerminalEngineKind::TermuxBridge);
                }
                select_default_terminal_engine(host, full_shell, anonymous_mode, TerminalKind::Bash)
            }
        };

        if !allowed.contains(&target) {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "terminal engine '{target}' (requested '{self}') is unavailable on target_family={:?} (anonymous_mode={anonymous_mode})",
                    host.target_family
                ),
            });
        }
        Ok(target)
    }
}

impl fmt::Display for RequestedTerminalKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RequestedTerminalKind {
    type Err = ParseTerminalKindError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "monty_repl" | "montyrepl" | "monty" | "python" | "python3" | "py" | "ipython" => {
                Ok(Self::MontyRepl)
            }
            "flm_box" | "flmbox" | "box" => Ok(Self::FlmBox),
            "pty_host" | "ptyhost" | "pty" => Ok(Self::PtyHost),
            "sandboxed_shell" | "sandboxedshell" | "sandboxed" => Ok(Self::SandboxedShell),
            "bash" | "sh" => Ok(Self::Bash),
            "termux_bridge" | "termuxbridge" | "termux" | "termux_apt" => Ok(Self::TermuxBridge),
            _ => Err(ParseTerminalKindError {
                input: raw.to_owned(),
            }),
        }
    }
}

/// Structured command execution result preserving full fidelity across `flm-chat` and FFI (`L181.B`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredTerminalExecOutput {
    /// Monotonic command block identifier.
    pub block_id: u64,
    /// Engine that executed the command.
    pub engine: TerminalEngineKind,
    /// Captured standard output.
    pub stdout: String,
    /// Captured standard error.
    pub stderr: String,
    /// Real process or interpreter exit code (`0` for success, `130` for `SIGINT`).
    pub exit_code: i32,
    /// Measured wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
    /// Updated working directory after the command finished.
    pub cwd: PathBuf,
    /// Structured compiler/traceback diagnostics sliced from command output.
    pub diagnostics: Vec<flm_agent::DiagnosticSlice>,
}

impl StructuredTerminalExecOutput {
    /// Combines non-empty stdout and stderr for line-oriented legacy consumers (`terminal_write`).
    #[must_use]
    pub fn combined_text(&self) -> String {
        let out = self.stdout.trim_end_matches('\n');
        let err = self.stderr.trim_end_matches('\n');
        match (out.is_empty(), err.is_empty()) {
            (true, true) => String::new(),
            (false, true) => out.to_owned(),
            (true, false) => err.to_owned(),
            (false, false) => format!("{out}\n{err}"),
        }
    }
}

/// Parameters for opening a [`super::ConcurrentTerminalSession`] (`L181.B`).
pub struct TerminalOpenSpec {
    /// Unique terminal session ID.
    pub id: TerminalId,
    /// Strongly-typed requested terminal kind.
    pub requested_kind: RequestedTerminalKind,
    /// Shared workspace `cwd` tracker.
    pub shared_cwd: SharedWorkspaceCwd,
    /// Optional explicit initial `cwd` (passed directly into the engine with zero `cd` injection).
    pub initial_cwd: Option<PathBuf>,
    /// Optional initial column count.
    pub initial_cols: Option<u16>,
    /// Optional initial row count.
    pub initial_rows: Option<u16>,
    /// Optional persistence directory (`TABLE_TERMINAL_SESSIONS`).
    pub store_dir: Option<PathBuf>,
    /// Platform capability descriptor.
    pub host_capabilities: flm_agent::HostCapabilities,
    /// Whether `[shell].full_shell = true` is configured.
    pub full_shell: bool,
    /// Whether `[privacy].anonymous_mode = true` is configured.
    pub anonymous_mode: bool,
    /// Whether Android Termux bridge is active in config.
    pub termux_configured: bool,
    /// Process group registry for PTY child management.
    pub registry: ProcessGroupRegistry,
    /// Optional dynamic host bridge provider for `llm.*`, `agent.*`, and `mobile.*` in `MontyRepl`.
    pub host_bridge: Option<Arc<dyn MontyHostBridgeProvider>>,
}

impl fmt::Debug for TerminalOpenSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TerminalOpenSpec")
            .field("id", &self.id)
            .field("requested_kind", &self.requested_kind)
            .field("initial_cwd", &self.initial_cwd)
            .field("initial_cols", &self.initial_cols)
            .field("initial_rows", &self.initial_rows)
            .field("host_bridge_attached", &self.host_bridge.is_some())
            .finish_non_exhaustive()
    }
}

impl TerminalOpenSpec {
    /// Creates a default [`TerminalOpenSpec`] for the current host platform.
    #[must_use]
    pub fn for_current_platform(
        id: TerminalId,
        requested_kind: RequestedTerminalKind,
        shared_cwd: SharedWorkspaceCwd,
        store_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            id,
            requested_kind,
            shared_cwd,
            initial_cwd: None,
            initial_cols: None,
            initial_rows: None,
            store_dir,
            host_capabilities: flm_agent::HostCapabilities::for_current_platform(),
            full_shell: false,
            anonymous_mode: false,
            termux_configured: false,
            registry: ProcessGroupRegistry::global().clone(),
            host_bridge: None,
        }
    }
}
