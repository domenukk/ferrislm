#![forbid(unsafe_code)]
//! Agent-Driven Storage, Database, Config & Trajectory Recovery Tool (`storage_recovery`).
//!
//! Allows the agent to diagnose and recover from broken `trajectories.redb` files,
//! `.corrupt*` quarantine copies, `trajectories.redb.bak` shadow backups,
//! `trajectories_journal.jsonl` sidecars, corrupted `agent.toml` / `agent.toml.bak.{1..3}` /
//! `mcp.json` files, or arbitrary user-copied `.flmstate` / `.redb` / `.jsonl` files when the
//! user asks.

use std::{
    fs,
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
};

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::ConfigHandle,
    types::ToolName,
};

/// Canonical tool name for diagnosing and recovering corrupted DBs, configs, and trajectories.
pub const TOOL_NAME_STORAGE_RECOVERY: &str = "storage_recovery";

/// Strongly-typed recovery operation requested by the agent.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum StorageRecoveryAction {
    /// Inspect `store_dir` and config layers for quarantined `.corrupt*` files, `.bak*` backups,
    /// journals, and boot-time recovery reports without mutating live state.
    #[default]
    Status,
    /// Execute a full recovery and salvage pass across all `.corrupt*` files, `.bak*` backups,
    /// sidecar journals, and config files, merging recovered conversations, events, checkpoints,
    /// drafts, and config keys into the active runtime.
    RepairAll,
    /// Carve and salvage all recoverable conversations, events, checkpoints, state, and config
    /// keys from a specific broken file (`target_path`) copied by the user.
    SalvageFile,
}

/// Strongly-typed arguments for [`StorageRecoveryTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct StorageRecoveryArgs {
    /// Recovery action to perform (`status`, `repair_all`, or `salvage_file`).
    #[serde(default)]
    pub action: StorageRecoveryAction,
    /// Optional path to a specific broken `.redb`, `.flmstate`, `.jsonl`, `.json`, or `.toml`
    /// file to salvage when `action = "salvage_file"` or `action = "repair_all"`.
    #[serde(default)]
    pub target_path: Option<String>,
}

/// Summary of an individual quarantined or backup artifact discovered on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DiscoveredRecoveryArtifact {
    /// File name or relative path.
    pub file_name: String,
    /// Full path on disk.
    pub path: String,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Kind of recovery artifact (`quarantined_db`, `shadow_db_backup`, `recovery_journal`, `quarantined_config`, `config_backup`, `state_bundle`).
    pub kind: String,
}

/// Strongly-typed output returned by [`StorageRecoveryTool`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct StorageRecoveryOutput {
    /// Action that was executed.
    pub action: StorageRecoveryAction,
    /// Active storage root directory inspected.
    pub store_dir: String,
    /// Quarantined `.corrupt*`, `.bak*`, and journal files discovered on disk.
    pub discovered_artifacts: Vec<DiscoveredRecoveryArtifact>,
    /// Number of conversations salvaged or verified in the active store.
    pub conversations_recovered: usize,
    /// Total messages preserved across recovered conversations.
    pub messages_recovered: usize,
    /// Number of delta event records salvaged.
    pub events_recovered: usize,
    /// Number of mid-stream generation checkpoints salvaged.
    pub checkpoints_recovered: usize,
    /// Dotted configuration keys (`section.key`) salvaged from broken or backup TOML/JSON files.
    pub config_keys_salvaged: Vec<String>,
    /// Whether `SessionState` or `AppStateSnapshot` (drafts, prompt history, memory) was recovered.
    pub state_snapshot_recovered: bool,
    /// Human-readable summary of recovery actions taken.
    pub summary: String,
}

/// Asynchronous callback hook allowing `flm-chat`'s `ChatApp` to plug its full `RedbTrajectoryStore`
/// binary carver and DAG merger directly into [`StorageRecoveryTool`].
pub type StorageRecoveryCallback = Arc<
    dyn Fn(
            StorageRecoveryAction,
            Option<PathBuf>,
        ) -> Pin<Box<dyn Future<Output = Result<StorageRecoveryOutput, String>> + Send>>
        + Send
        + Sync,
>;

/// Built-in agent tool (`storage_recovery`) for diagnosing and recovering corrupted databases,
/// configuration files, session state, and trajectories.
#[derive(Clone)]
pub struct StorageRecoveryTool {
    spec: ToolSpec,
    store_dir: PathBuf,
    config_handle: Option<ConfigHandle>,
    callback: Option<StorageRecoveryCallback>,
}

impl std::fmt::Debug for StorageRecoveryTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StorageRecoveryTool")
            .field("store_dir", &self.store_dir)
            .field("has_callback", &self.callback.is_some())
            .finish_non_exhaustive()
    }
}

impl StorageRecoveryTool {
    /// Creates a new [`StorageRecoveryTool`] rooted at `store_dir`.
    #[must_use]
    pub fn new(store_dir: impl Into<PathBuf>) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            &crate::prompts::render_tool_storage_recovery_description(),
        );
        Self {
            spec,
            store_dir: store_dir.into(),
            config_handle: None,
            callback: None,
        }
    }

    /// Attaches a [`ConfigHandle`] so standalone tool invocations can also heal `agent.toml`.
    #[must_use]
    pub fn with_config_handle(mut self, handle: ConfigHandle) -> Self {
        self.config_handle = Some(handle);
        self
    }

    /// Attaches a live `ChatApp` recovery callback (`StorageRecoveryCallback`).
    #[must_use]
    pub fn with_callback(mut self, callback: StorageRecoveryCallback) -> Self {
        self.callback = Some(callback);
        self
    }

    /// Scans `dir` for `.corrupt*`, `.bak*`, `trajectories_journal.jsonl`, and `.flmstate` files.
    #[must_use]
    pub fn scan_recovery_artifacts(dir: &Path) -> Vec<DiscoveredRecoveryArtifact> {
        let mut out = Vec::new();
        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(path = %dir.display(), error = %err, "unable to read directory while scanning recovery artifacts");
                return out;
            }
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::warn!(path = %dir.display(), error = %err, "skipping unreadable dir entry in scan_recovery_artifacts");
                    continue;
                }
            };
            let path = entry.path();
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(err) => {
                    tracing::warn!(path = %path.display(), error = %err, "skipping entry with unreadable metadata in scan_recovery_artifacts");
                    continue;
                }
            };
            if !meta.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let kind = if name.contains(".redb.corrupt") || name.contains(".db.corrupt") {
                Some("quarantined_db")
            } else if name.ends_with(".redb.bak") {
                Some("shadow_db_backup")
            } else if name == "trajectories_journal.jsonl" {
                Some("recovery_journal")
            } else if name.contains("agent.toml.corrupt") || name.contains("mcp.json.corrupt") {
                Some("quarantined_config")
            } else if name.contains("agent.toml.bak") {
                Some("config_backup")
            } else if name.ends_with(".flmstate") {
                Some("state_bundle")
            } else {
                None
            };
            if let Some(k) = kind {
                out.push(DiscoveredRecoveryArtifact {
                    file_name: name,
                    path: path.to_string_lossy().into_owned(),
                    size_bytes: meta.len(),
                    kind: k.to_owned(),
                });
            }
        }
        out.sort_by(|a, b| a.file_name.cmp(&b.file_name));
        out
    }
}

impl StorageRecoveryTool {
    async fn run(&self, args: StorageRecoveryArgs) -> Result<StorageRecoveryOutput, ToolError> {
        let target_path = args.target_path.as_deref().map(PathBuf::from);
        if args.action == StorageRecoveryAction::SalvageFile && target_path.is_none() {
            return Err(ToolError::InvalidArgs {
                name: ToolName::new(TOOL_NAME_STORAGE_RECOVERY),
                reason: "`target_path` is required when `action = \"salvage_file\"`".to_owned(),
            });
        }

        if let Some(cb) = &self.callback {
            let output = cb(args.action, target_path).await.map_err(|message| {
                ToolError::ExecutionFailed {
                    name: ToolName::new(TOOL_NAME_STORAGE_RECOVERY),
                    message,
                }
            })?;
            return Ok(output);
        }

        // Standalone fallback when invoked outside ChatApp (e.g. direct ToolRegistry execution).
        let artifacts = Self::scan_recovery_artifacts(&self.store_dir);
        let mut config_keys_salvaged = Vec::new();
        if let Some(ref extra) = target_path
            && extra.is_file()
            && extra.extension().is_some_and(|e| e == "toml")
            && let Ok(raw_toml) = fs::read_to_string(extra)
        {
            let mut cfg = self
                .config_handle
                .as_ref()
                .map_or_else(flm_config::FlmConfig::default, ConfigHandle::read_config);
            let mut prov = flm_config::ProvenanceTracker::new();
            let mut dropped = Vec::new();
            flm_config::salvage_toml_into_config(
                &raw_toml,
                &extra.to_string_lossy(),
                flm_config::ConfigLayer::User,
                &mut cfg,
                &mut prov,
                &mut config_keys_salvaged,
                &mut dropped,
            );
        }

        let summary = format!(
            "Inspected '{}' ({} recovery artifacts found; {} config keys salvaged).",
            self.store_dir.display(),
            artifacts.len(),
            config_keys_salvaged.len()
        );
        Ok(StorageRecoveryOutput {
            action: args.action,
            store_dir: self.store_dir.to_string_lossy().into_owned(),
            discovered_artifacts: artifacts,
            conversations_recovered: 0,
            messages_recovered: 0,
            events_recovered: 0,
            checkpoints_recovered: 0,
            config_keys_salvaged,
            state_snapshot_recovered: false,
            summary,
        })
    }
}

crate::impl_rust_tool_for!(
    StorageRecoveryTool,
    TOOL_NAME_STORAGE_RECOVERY,
    StorageRecoveryArgs,
    crate::prompts::render_tool_storage_recovery_description()
);

impl Tool for StorageRecoveryTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            let parsed: StorageRecoveryArgs =
                serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                    name: ToolName::new(TOOL_NAME_STORAGE_RECOVERY),
                    reason: err.to_string(),
                })?;
            let out = self.run(parsed).await?;
            serde_json::to_value(out).map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_STORAGE_RECOVERY),
                message: err.to_string(),
            })
        })
    }
}
