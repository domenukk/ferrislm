//! Structured execution block framing for terminal commands (`L92.A.2`).

use std::{
    borrow::Cow,
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};

use flm_common::terminal::TerminalEngineKind;
use serde::{Deserialize, Serialize};

use super::slicer::DiagnosticSlice;

/// Monotonic block identifier for a discrete command execution (`L92.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CommandBlockId(pub u64);

impl CommandBlockId {
    /// Creates a new [`CommandBlockId`] with the given integer value.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Returns the raw `u64` identifier.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Returns the monotonically next block identifier.
    #[must_use]
    pub const fn next(&self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

impl fmt::Display for CommandBlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Compatibility alias for [`CommandBlockId`] (`L92.A.2`, `L92.B.1`).
pub type TerminalBlockId = CommandBlockId;

/// Lifecycle execution status for a command block (`L92.A.2`, `L92.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalBlockStatus {
    /// Currently executing; streaming live output deltas.
    Running,
    /// Completed with exit code 0 or successful evaluation.
    Succeeded,
    /// Completed with non-zero exit code or error.
    Failed {
        /// Process exit status or error code.
        exit_code: i32,
    },
    /// Execution was cancelled or interrupted.
    Cancelled,
}

impl TerminalBlockStatus {
    /// Returns `true` if the block is currently running.
    #[must_use]
    pub const fn is_running(&self) -> bool {
        matches!(self, Self::Running)
    }

    /// Returns `true` if the block completed successfully.
    #[must_use]
    pub const fn is_succeeded(&self) -> bool {
        matches!(self, Self::Succeeded)
    }

    /// Returns `true` if the block failed.
    #[must_use]
    pub const fn is_failed(&self) -> bool {
        matches!(self, Self::Failed { .. })
    }

    /// Returns `true` if the block was cancelled.
    #[must_use]
    pub const fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }

    /// Returns the exit code if applicable.
    #[must_use]
    pub const fn exit_code(&self) -> Option<i32> {
        match self {
            Self::Succeeded => Some(0),
            Self::Failed { exit_code } => Some(*exit_code),
            Self::Running | Self::Cancelled => None,
        }
    }
}

/// Monotonic generator for consecutive [`CommandBlockId`] instances.
#[derive(Debug, Default)]
pub struct CommandBlockIdGenerator {
    seq: AtomicU64,
}

impl CommandBlockIdGenerator {
    /// Creates a new generator starting at `1`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            seq: AtomicU64::new(1),
        }
    }

    /// Allocates the next monotonic block ID.
    #[must_use]
    pub fn allocate_next(&self) -> CommandBlockId {
        CommandBlockId(self.seq.fetch_add(1, Ordering::Relaxed))
    }
}

/// Provenance indicating who initiated a terminal execution block (`L92.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TerminalExecutionOrigin {
    /// Typed directly by the human user.
    #[default]
    UserInteractive,
    /// Dispatched by the primary agent shell tool.
    AgentShell {
        /// Associated tool invocation ID.
        tool_call_id: String,
    },
    /// Dispatched by the primary agent Python tool.
    AgentPython {
        /// Associated tool invocation ID.
        tool_call_id: String,
    },
    /// Dispatched by a delegated child subagent.
    Subagent {
        /// Subagent run identifier.
        run_id: String,
        /// Role assigned to the subagent.
        role: String,
        /// Tool call identifier.
        tool_call_id: String,
    },
}

const STR_USER_INTERACTIVE: &str = "user_interactive";
const STR_AGENT_SHELL: &str = "agent_shell";
const STR_AGENT_PYTHON: &str = "agent_python";
const STR_SUBAGENT: &str = "subagent";

impl TerminalExecutionOrigin {
    /// Returns the short string kind label for this execution origin.
    #[must_use]
    pub const fn kind_label(&self) -> &'static str {
        match self {
            Self::UserInteractive => STR_USER_INTERACTIVE,
            Self::AgentShell { .. } => STR_AGENT_SHELL,
            Self::AgentPython { .. } => STR_AGENT_PYTHON,
            Self::Subagent { .. } => STR_SUBAGENT,
        }
    }
}

/// Structured record framing a single command or script execution (`L92.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerminalCommandBlock {
    /// Monotonic unique identifier for this command block.
    pub id: CommandBlockId,
    /// Engine that executed this block.
    pub engine: TerminalEngineKind,
    /// Command or script source text executed.
    pub command: String,
    /// Execution provenance.
    pub origin: TerminalExecutionOrigin,
    /// Epoch timestamp in milliseconds when execution started.
    pub started_at: u64,
    /// Duration of execution in milliseconds.
    pub duration_ms: u64,
    /// Exit status code (0 = success, non-zero = failure, None = cancelled/running).
    pub exit_code: Option<i32>,
    /// Raw stdout byte stream.
    pub stdout_bytes: Vec<u8>,
    /// Raw stderr byte stream.
    pub stderr_bytes: Vec<u8>,
    /// Parsed compiler and runtime error diagnostic slices.
    pub diagnostics: Vec<DiagnosticSlice>,
}

impl TerminalCommandBlock {
    /// Creates a newly completed [`TerminalCommandBlock`].
    #[must_use]
    pub fn new(
        id: CommandBlockId,
        engine: TerminalEngineKind,
        command: impl Into<String>,
        origin: TerminalExecutionOrigin,
        timing: (u64, u64),
        streams: (Vec<u8>, Vec<u8>),
        outcome: (Option<i32>, Vec<DiagnosticSlice>),
    ) -> Self {
        let (started_at, duration_ms) = timing;
        let (stdout_bytes, stderr_bytes) = streams;
        let (exit_code, diagnostics) = outcome;
        Self {
            id,
            engine,
            command: command.into(),
            origin,
            started_at,
            duration_ms,
            exit_code,
            stdout_bytes,
            stderr_bytes,
            diagnostics,
        }
    }

    /// Returns `true` if the block completed with a zero exit code.
    #[must_use]
    pub const fn is_success(&self) -> bool {
        matches!(self.exit_code, Some(0))
    }

    /// Returns lossy UTF-8 representation of stdout.
    #[must_use]
    pub fn stdout_lossy(&self) -> Cow<'_, str> {
        String::from_utf8_lossy(&self.stdout_bytes)
    }

    /// Returns the stdout text as a string reference.
    #[must_use]
    pub fn stdout_text(&self) -> Cow<'_, str> {
        self.stdout_lossy()
    }

    /// Returns lossy UTF-8 representation of stderr.
    #[must_use]
    pub fn stderr_lossy(&self) -> Cow<'_, str> {
        String::from_utf8_lossy(&self.stderr_bytes)
    }

    /// Returns the stderr text as a string reference.
    #[must_use]
    pub fn stderr_text(&self) -> Cow<'_, str> {
        self.stderr_lossy()
    }

    /// Returns the combined stdout and stderr as lossy text.
    #[must_use]
    pub fn combined_output(&self) -> String {
        let stdout = self.stdout_lossy();
        let stderr = self.stderr_lossy();
        if stderr.is_empty() {
            stdout.into_owned()
        } else if stdout.is_empty() {
            stderr.into_owned()
        } else {
            format!("{stdout}\n{stderr}")
        }
    }

    /// Returns the execution status of this command block (`L92.B.1`).
    #[must_use]
    pub const fn status(&self) -> TerminalBlockStatus {
        match self.exit_code {
            Some(0) => TerminalBlockStatus::Succeeded,
            Some(code) => TerminalBlockStatus::Failed { exit_code: code },
            None => TerminalBlockStatus::Running,
        }
    }

    /// Returns the block identifier as [`TerminalBlockId`].
    #[must_use]
    pub const fn block_id(&self) -> TerminalBlockId {
        self.id
    }
}
