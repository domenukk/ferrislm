#![forbid(unsafe_code)]
//! Studio workspace inspection and terminal block history hydration (`StudioSnapshot`,
//! `WireTerminalCommandBlock`, `L92.B.2`).

pub use flm_agent::{
    CommandBlockId, DiagnosticSlice, TerminalBlockStatus, TerminalCommandBlock,
    TerminalExecutionOrigin, terminal::TerminalEngineKind,
};
pub use flm_chat::TerminalSessionHub;
use serde::{Deserialize, Serialize};

/// Wire-serializable snapshot of a single [`TerminalCommandBlock`] (`L92.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireTerminalCommandBlock {
    /// Monotonic command block identifier (`CommandBlockId`).
    pub id: u64,
    /// Alias for `id` (`block_id`) for wire consumers.
    pub block_id: u64,
    /// Execution engine (`FlmBox`, `MontyRepl`, `SandboxedShell`, `PtyHost`).
    pub engine: TerminalEngineKind,
    /// Execution origin (`UserInteractive`, `AgentShell`, `AgentPython`, `Subagent`).
    pub origin: TerminalExecutionOrigin,
    /// Command string or Python snippet executed.
    pub command: String,
    /// Captured standard output text.
    pub stdout: String,
    /// Captured standard error text.
    pub stderr: String,
    /// Lifecycle status (`Running`, `Succeeded`, `Failed`, `Cancelled`).
    pub status: TerminalBlockStatus,
    /// Exit status code (`Some(0)` on success, `Some(code)` on failure, `None` while running/cancelled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    /// Wall-clock start timestamp in milliseconds since Unix epoch.
    pub started_at_ms: u64,
    /// Total execution duration in milliseconds.
    pub duration_ms: u64,
    /// Structured traceback / compiler diagnostic slices extracted upon completion.
    #[serde(default)]
    pub diagnostic_slices: Vec<DiagnosticSlice>,
}

impl WireTerminalCommandBlock {
    /// Converts a domain [`TerminalCommandBlock`] into a [`WireTerminalCommandBlock`].
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn from_domain(block: &TerminalCommandBlock) -> Self {
        Self {
            id: block.id.0,
            block_id: block.id.0,
            engine: block.engine,
            origin: block.origin.clone(),
            command: block.command.clone(),
            stdout: block.stdout_lossy().into_owned(),
            stderr: block.stderr_lossy().into_owned(),
            status: block.status(),
            exit_code: block.exit_code,
            started_at_ms: block.started_at,
            duration_ms: block.duration_ms,
            diagnostic_slices: block.diagnostics.clone(),
        }
    }

    /// Reconstructs a domain [`TerminalCommandBlock`] from this wire representation.
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn to_domain(&self) -> TerminalCommandBlock {
        TerminalCommandBlock::new(
            CommandBlockId(self.block_id.max(self.id)),
            self.engine,
            self.command.clone(),
            self.origin.clone(),
            (self.started_at_ms, self.duration_ms),
            (
                self.stdout.as_bytes().to_vec(),
                self.stderr.as_bytes().to_vec(),
            ),
            (self.exit_code, self.diagnostic_slices.clone()),
        )
    }
}

#[flutter_rust_bridge::frb(ignore)]
impl From<&TerminalCommandBlock> for WireTerminalCommandBlock {
    fn from(block: &TerminalCommandBlock) -> Self {
        Self::from_domain(block)
    }
}

#[flutter_rust_bridge::frb(ignore)]
impl From<TerminalCommandBlock> for WireTerminalCommandBlock {
    fn from(block: TerminalCommandBlock) -> Self {
        Self::from_domain(&block)
    }
}

/// Complete Studio workspace & terminal history snapshot for hydrating late-joining clients or restarted views (`L92.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudioSnapshot {
    /// Canonical workspace root path.
    pub workspace_root: String,
    /// Current shared working directory (`WorkspaceContext.cwd`).
    pub active_cwd: String,
    /// Ordered list of terminal command blocks (`UserInteractive`, `AgentShell`, `AgentPython`, `Subagent`).
    pub terminal_blocks: Vec<WireTerminalCommandBlock>,
    /// Combined terminal scrollback ring buffer text.
    pub scrollback: String,
}

impl StudioSnapshot {
    /// Captures a [`StudioSnapshot`] directly from a [`TerminalSessionHub`] (`L92.B.2`).
    #[must_use]
    pub fn from_terminal_hub(hub: &TerminalSessionHub) -> Self {
        let blocks = hub.blocks();
        let terminal_blocks = blocks
            .iter()
            .map(WireTerminalCommandBlock::from_domain)
            .collect();
        Self {
            workspace_root: hub.shared_cwd().root().to_string_lossy().into_owned(),
            active_cwd: hub.shared_cwd().get().to_string_lossy().into_owned(),
            terminal_blocks,
            scrollback: hub.scrollback_text(),
        }
    }

    /// Constructs a [`StudioSnapshot`] from explicit workspace paths and a slice of [`TerminalCommandBlock`]s.
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn from_blocks(
        workspace_root: impl Into<String>,
        active_cwd: impl Into<String>,
        blocks: &[TerminalCommandBlock],
    ) -> Self {
        let terminal_blocks = blocks
            .iter()
            .map(WireTerminalCommandBlock::from_domain)
            .collect();
        Self {
            workspace_root: workspace_root.into(),
            active_cwd: active_cwd.into(),
            terminal_blocks,
            scrollback: String::new(),
        }
    }
}

/// Captures the current [`StudioSnapshot`] from the mounted [`flm_chat::ChatApp`] (`L92.B.2`).
///
/// # Errors
/// Returns an error string if the application state is not mounted.
pub fn inspect_studio_snapshot() -> Result<StudioSnapshot, String> {
    let app = crate::state::get_app().map_err(|err| err.to_string())?;
    Ok(StudioSnapshot::from_terminal_hub(app.terminal_hub()))
}

/// Serializes a [`StudioSnapshot`] from `hub` into a wire JSON string (`L92.B.2`).
///
/// # Errors
/// Returns an error string if JSON serialization fails.
pub fn inspect_studio_snapshot_json(hub: &TerminalSessionHub) -> Result<String, String> {
    let snapshot = StudioSnapshot::from_terminal_hub(hub);
    serde_json::to_string(&snapshot).map_err(|e| e.to_string())
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WorkspaceInspectRpcRequest {
    InspectStudioSnapshot,
    InspectStudioSnapshotJson,
}

/// Dispatches a JSON-encoded workspace inspect request and returns the serialized [`StudioSnapshot`] JSON (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the JSON payload is invalid or the application state is not mounted.
#[flutter_rust_bridge::frb(ignore)]
pub fn handle_workspace_inspect_rpc_json(payload: &str) -> Result<String, String> {
    let trimmed = payload.trim();
    if !trimmed.is_empty() && trimmed != "{}" {
        let _request: WorkspaceInspectRpcRequest = serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid workspace_inspect JSON payload: {e}"))?;
    }
    let snap = inspect_studio_snapshot()?;
    serde_json::to_string(&snap).map_err(|e| e.to_string())
}
