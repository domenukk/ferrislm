//! Workspace file access & mutation provenance ledger (`Track L98`).
//!
//! Tracks every sandboxed file read and write across main agents, subagents, and
//! embedded Python (`monty`) scripts, linking each operation to the exact actor
//! (`agent_id`, `role`, `tool_name`, and optional `ScriptProvenance`) and content
//! SHA-256 digest. Powers `expected_sha256` optimistic concurrency preconditions,
//! conflict diagnostics that name the conflicting agent/script, and user-facing
//! CLI (`/files`) and Flutter (`FileProvenanceBadge`) surfaces.

#![forbid(unsafe_code)]

use std::{
    cell::RefCell,
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{tool::ToolError, types::ToolName};

/// Number of leading hex characters shown in compact SHA-256 badges.
pub const SHORT_SHA256_HEX_LEN: usize = 8;

/// Maximum length of the first-line preview stored for a Python script.
const MAX_SCRIPT_PREVIEW_CHARS: usize = 64;

/// Default agent identifier when no subagent context is active.
pub const DEFAULT_MAIN_AGENT_ID: &str = "main";

/// Default human-readable role label for the primary agent.
pub const DEFAULT_MAIN_AGENT_ROLE: &str = "Main Agent";

/// Classification of the execution context that performed a file operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FileActorKind {
    /// Direct built-in tool call issued by the main agent or a subagent.
    Agent,
    /// Executed inside the embedded `monty` Python runtime (`open`, `replace_file_content`, or `tools.*`).
    PythonScript,
    /// Executed by a background automation or workflow runner.
    Automation,
}

/// Attribution details when a file operation originates inside a script (`L98.C.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScriptProvenance {
    /// Entrypoint inside the script (e.g. `"open('src/lib.rs', 'w')"` or `"replace_file_content"`).
    pub entrypoint: String,
    /// Short 8-character hex SHA-256 of the script source code.
    pub script_digest: String,
    /// First meaningful non-comment line of the script for quick human identification.
    pub script_preview: String,
    /// Whether the script had already consumed network data when this file access occurred.
    pub network_tainted: bool,
}

impl ScriptProvenance {
    /// Constructs a [`ScriptProvenance`] from raw Python code and entrypoint description.
    #[must_use]
    pub fn from_script(
        entrypoint: impl Into<String>,
        script_code: &str,
        network_tainted: bool,
    ) -> Self {
        let full_hash = compute_sha256_hex(script_code.as_bytes());
        let script_digest = short_sha256(&full_hash).to_owned();
        let preview_raw = script_code
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty() && !line.starts_with('#'))
            .unwrap_or("python");
        let script_preview: String = preview_raw.chars().take(MAX_SCRIPT_PREVIEW_CHARS).collect();
        Self {
            entrypoint: entrypoint.into(),
            script_digest,
            script_preview,
            network_tainted,
        }
    }
}

/// Complete attribution of the agent and/or script that read or modified a file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileAccessActor {
    /// Identifier of the owning agent (`"main"` or `"subagent:<id>"`).
    pub agent_id: String,
    /// Human-readable role of the owning agent (`"Main Agent"`, `"Explorer"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_role: Option<String>,
    /// Execution surface classification.
    pub kind: FileActorKind,
    /// Tool or builtin surface that performed the access (`"file_read"`, `"edit_file"`, `"python"`, etc.).
    pub tool_name: String,
    /// Optional tool call correlation ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Present when the operation was performed by a script (`open`, `replace_file_content`, or `tools.*`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<ScriptProvenance>,
    /// Optional ensemble branch identifier (`L112.B.2`) partitioning optimistic concurrency preconditions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_id: Option<String>,
}

impl Default for FileAccessActor {
    fn default() -> Self {
        Self::main_agent("fs")
    }
}

impl FileAccessActor {
    /// Creates an actor representing the main orchestrator agent invoking `tool_name`.
    #[must_use]
    pub fn main_agent(tool_name: impl Into<String>) -> Self {
        Self {
            agent_id: DEFAULT_MAIN_AGENT_ID.to_owned(),
            agent_role: Some(DEFAULT_MAIN_AGENT_ROLE.to_owned()),
            kind: FileActorKind::Agent,
            tool_name: tool_name.into(),
            tool_call_id: None,
            script: None,
            branch_id: None,
        }
    }

    /// Creates an actor representing a subagent with `agent_id` and `role`.
    #[must_use]
    pub fn subagent(
        agent_id: impl Into<String>,
        role: impl Into<String>,
        tool_name: impl Into<String>,
    ) -> Self {
        Self {
            agent_id: agent_id.into(),
            agent_role: Some(role.into()),
            kind: FileActorKind::Agent,
            tool_name: tool_name.into(),
            tool_call_id: None,
            script: None,
            branch_id: None,
        }
    }

    /// Creates an actor representing an agent with optional role.
    #[must_use]
    pub fn agent(
        agent_id: impl Into<String>,
        role: Option<String>,
        tool_name: impl Into<String>,
    ) -> Self {
        Self {
            agent_id: agent_id.into(),
            agent_role: role,
            kind: FileActorKind::Agent,
            tool_name: tool_name.into(),
            tool_call_id: None,
            script: None,
            branch_id: None,
        }
    }

    /// Attaches an ensemble branch identifier (`L112.B.2`) to this actor.
    #[must_use]
    pub fn with_branch_id(mut self, branch_id: impl Into<String>) -> Self {
        self.branch_id = Some(branch_id.into());
        self
    }

    /// Creates an actor representing a Python script running on behalf of `parent_actor`.
    #[must_use]
    pub fn python_script(
        parent_actor: &Self,
        entrypoint: impl Into<String>,
        script_code: &str,
        network_tainted: bool,
    ) -> Self {
        let entry_str = entrypoint.into();
        Self {
            agent_id: parent_actor.agent_id.clone(),
            agent_role: parent_actor.agent_role.clone(),
            kind: FileActorKind::PythonScript,
            tool_name: format!("python:{entry_str}"),
            tool_call_id: parent_actor.tool_call_id.clone(),
            script: Some(ScriptProvenance::from_script(
                entry_str,
                script_code,
                network_tainted,
            )),
            branch_id: parent_actor.branch_id.clone(),
        }
    }

    /// Returns a copy of this actor with `tool_name` updated (preserving script attribution if active).
    #[must_use]
    pub fn with_tool_name(&self, tool_name: impl Into<String>) -> Self {
        let tn = tool_name.into();
        let mut copy = self.clone();
        if let Some(ref mut script) = copy.script {
            if script.entrypoint == "script" || script.entrypoint == "python" {
                script.entrypoint.clone_from(&tn);
            }
            copy.tool_name = format!("python:{tn}");
        } else {
            copy.tool_name = tn;
        }
        copy
    }

    /// Converts this [`FileAccessActor`] into a [`flm_vcs::VcsAttribution`] record for Jujutsu commits.
    #[must_use]
    pub fn to_vcs_attribution(&self, script_override: Option<String>) -> flm_vcs::VcsAttribution {
        let actor_kind = match self.kind {
            FileActorKind::Automation => flm_vcs::VcsActorKind::ScheduledTask,
            FileActorKind::Agent | FileActorKind::PythonScript => {
                if self.agent_id == DEFAULT_MAIN_AGENT_ID {
                    flm_vcs::VcsActorKind::PrimaryAgent
                } else {
                    flm_vcs::VcsActorKind::Subagent
                }
            }
        };
        let script_or_command = script_override.or_else(|| {
            self.script.as_ref().map(|s| {
                format!(
                    "{} [sha256:{}] {}",
                    s.entrypoint, s.script_digest, s.script_preview
                )
            })
        });
        flm_vcs::VcsAttribution {
            actor_kind,
            agent_id: self.agent_id.clone(),
            agent_role: self
                .agent_role
                .clone()
                .unwrap_or_else(|| DEFAULT_MAIN_AGENT_ROLE.to_owned()),
            conversation_id: None,
            turn_id: None,
            tool_name: Some(self.tool_name.clone()),
            tool_call_id: self.tool_call_id.clone(),
            script_or_command,
            timestamp_epoch_secs: current_unix_ms().wrapping_div(1000),
        }
    }

    /// Formats a concise user-facing badge suitable for Flutter cards and CLI banners.
    #[must_use]
    pub fn display_badge(&self) -> String {
        let role_label = self.agent_role.as_deref().unwrap_or(self.agent_id.as_str());
        if let Some(ref script) = self.script {
            let taint_suffix = if script.network_tainted {
                " [tainted]"
            } else {
                ""
            };
            format!(
                "🐍 Python #{digest} ({role_label} · {entry}){taint_suffix}",
                digest = script.script_digest,
                entry = script.entrypoint
            )
        } else if self.agent_id != DEFAULT_MAIN_AGENT_ID {
            format!("🕵️ Subagent [{role_label}] · {}", self.tool_name)
        } else {
            format!("🤖 {role_label} · {}", self.tool_name)
        }
    }

    /// Returns `true` if this actor was network-tainted when performing the file access.
    #[must_use]
    pub fn is_network_tainted(&self) -> bool {
        self.script.as_ref().is_some_and(|s| s.network_tainted)
            || matches!(
                self.tool_name.as_str(),
                "web_fetch" | "wget" | "http_request" | "http_fetch" | "vcs_clone"
            )
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static SCOPED_FILE_ACTOR: RefCell<Option<FileAccessActor>> = const { RefCell::new(None) };
}

/// Runs `f` with `actor` installed as the thread-scoped file access actor.
///
/// Used by `PythonTool` and subagent runners so any file tool or VFS call invoked inside `f`
/// is automatically linked to the calling script and agent.
pub fn with_scoped_file_actor<R>(actor: FileAccessActor, f: impl FnOnce() -> R) -> R {
    let _guard = enter_scoped_file_actor(actor);
    f()
}

/// RAII guard restoring the previous thread-scoped [`FileAccessActor`] when dropped.
#[derive(Debug)]
pub struct ScopedFileActorGuard {
    previous: Option<FileAccessActor>,
}

impl Drop for ScopedFileActorGuard {
    fn drop(&mut self) {
        let prev = self.previous.take();
        SCOPED_FILE_ACTOR.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Sets a thread-scoped [`FileAccessActor`] and returns a [`ScopedFileActorGuard`] that restores
/// the previous actor when dropped.
#[must_use]
pub fn enter_scoped_file_actor(actor: FileAccessActor) -> ScopedFileActorGuard {
    let previous = SCOPED_FILE_ACTOR.with(|slot| slot.borrow_mut().replace(actor));
    ScopedFileActorGuard { previous }
}

/// Returns the currently active thread-scoped [`FileAccessActor`], if any.
#[must_use]
pub fn current_scoped_file_actor() -> Option<FileAccessActor> {
    SCOPED_FILE_ACTOR.with(|slot| slot.borrow().clone())
}

/// Marks the currently active thread-scoped [`FileAccessActor`]'s script provenance as `network_tainted = true` in place.
pub fn mark_scoped_file_actor_network_tainted() {
    update_scoped_file_actor(|actor| {
        if let Some(ref mut script) = actor.script {
            script.network_tainted = true;
        }
    });
}

/// Marks the currently active thread-scoped [`FileAccessActor`] as network-tainted in place.
pub fn mark_current_scoped_actor_network_tainted() {
    mark_scoped_file_actor_network_tainted();
}

/// Mutates the active thread-scoped [`FileAccessActor`] in place using `f`.
pub fn update_scoped_file_actor(f: impl FnOnce(&mut FileAccessActor)) {
    SCOPED_FILE_ACTOR.with(|slot| {
        if let Some(ref mut actor) = *slot.borrow_mut() {
            f(actor);
        }
    });
}

/// Sets or replaces the current thread-scoped [`FileAccessActor`] in place without returning a drop guard.
pub fn set_current_scoped_file_actor(actor: Option<FileAccessActor>) {
    SCOPED_FILE_ACTOR.with(|slot| {
        *slot.borrow_mut() = actor;
    });
}

/// Specific class of file write operation recorded in the ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "write_kind", rename_all = "snake_case")]
pub enum FileWriteKind {
    /// Newly created file (`file_write` or `apply_patch` add).
    Create,
    /// Full-file replacement (`file_write` with `append == false`).
    Overwrite,
    /// Appended bytes (`file_write` with `append == true` or Python `open(..., 'a')`).
    Append,
    /// Exact/windowed substring edit (`edit_file` or Python `replace_file_content`).
    Edit,
    /// Python VFS `replace_file_content` helper edit.
    PythonReplaceFileContent,
    /// Python VFS `open(..., 'w')` write.
    PythonOpenWrite,
    /// Unified diff hunk application (`apply_patch`).
    Patch,
    /// File deletion (`fs_delete` or `os.remove`).
    Delete,
    /// File move/rename (`fs_move`).
    Move {
        /// Original workspace-relative path prior to the move.
        from_path: String,
    },
}

impl FileWriteKind {
    /// Short label for CLI and UI badges.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Create => "CREATE",
            Self::Overwrite | Self::PythonOpenWrite => "WRITE",
            Self::Append => "APPEND",
            Self::Edit | Self::PythonReplaceFileContent => "EDIT",
            Self::Patch => "PATCH",
            Self::Delete => "DELETE",
            Self::Move { .. } => "MOVE",
        }
    }
}

/// Read or write payload recorded inside a [`FileAccessEvent`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum FileLedgerOperation {
    /// File read observation.
    Read {
        /// 1-indexed first line read.
        start_line: usize,
        /// 1-indexed last line read.
        end_line: usize,
        /// Total lines in the file at read time.
        total_lines: usize,
        /// Total bytes returned.
        bytes_read: usize,
        /// Full hex SHA-256 of the file at read time.
        sha256: String,
    },
    /// File mutation event.
    Write {
        /// Specific write operation class.
        kind: FileWriteKind,
        /// Full hex SHA-256 of the file immediately before the write (`None` if created).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        before_sha256: Option<String>,
        /// Full hex SHA-256 of the file immediately after the write.
        after_sha256: String,
        /// Bytes written.
        bytes_written: usize,
        /// Lines added in the unified diff.
        lines_added: usize,
        /// Lines removed in the unified diff.
        lines_removed: usize,
        /// Preserved Unix permission mode bits (`0o755`, `0o644`, etc.), when available.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mode: Option<u32>,
    },
}

/// Single immutable entry in the [`FileAccessLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileAccessEvent {
    /// 1-indexed monotonic sequence number across the workspace session.
    pub seq: u64,
    /// Unix epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Normalized workspace-relative path.
    pub path: String,
    /// Read or write operation details.
    pub operation: FileLedgerOperation,
    /// Attribution of the agent and/or script that performed the operation.
    pub actor: FileAccessActor,
}

impl FileAccessEvent {
    /// Returns the primary post-operation content SHA-256 hex digest.
    #[must_use]
    pub const fn sha256(&self) -> &str {
        match &self.operation {
            FileLedgerOperation::Read { sha256, .. } => sha256.as_str(),
            FileLedgerOperation::Write { after_sha256, .. } => after_sha256.as_str(),
        }
    }

    /// Returns the compact 8-character SHA-256 prefix.
    #[must_use]
    pub fn short_sha256(&self) -> &str {
        short_sha256(self.sha256())
    }

    /// Returns true if this event is a write/mutation.
    #[must_use]
    pub const fn is_write(&self) -> bool {
        matches!(self.operation, FileLedgerOperation::Write { .. })
    }
}

/// Aggregated per-file provenance snapshot for UI and CLI summaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileProvenanceRollup {
    /// Normalized workspace-relative path.
    pub path: String,
    /// Latest known SHA-256 hex digest.
    pub latest_sha256: String,
    /// Total number of reads recorded for this path.
    pub read_count: usize,
    /// Total number of writes recorded for this path.
    pub write_count: usize,
    /// Actor badge of the most recent reader, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_reader_badge: Option<String>,
    /// Actor badge of the most recent writer, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_writer_badge: Option<String>,
    /// Sequence number of the most recent event on this path.
    pub last_seq: u64,
}

/// Summary of all file reads and writes across the workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileLedgerSummary {
    /// Total read operations recorded.
    pub total_reads: usize,
    /// Total write operations recorded.
    pub total_writes: usize,
    /// Per-file provenance rollups keyed by path.
    pub files: Vec<FileProvenanceRollup>,
    /// Chronological list of events.
    pub events: Vec<FileAccessEvent>,
}

/// Thread-safe workspace ledger recording every file read and write with actor & script provenance.
#[derive(Debug)]
pub struct FileAccessLedger {
    next_seq: AtomicU64,
    events: Mutex<Vec<FileAccessEvent>>,
    branch_digests: Mutex<BTreeMap<(Option<String>, std::path::PathBuf), String>>,
    partition_by_branch: std::sync::atomic::AtomicBool,
}

impl Default for FileAccessLedger {
    fn default() -> Self {
        Self::new()
    }
}

mod ledger_tail;
use ledger_tail::current_unix_ms;
pub use ledger_tail::{
    compute_sha256_hex, perform_atomic_write_bytes, read_file_mode, short_sha256,
};
