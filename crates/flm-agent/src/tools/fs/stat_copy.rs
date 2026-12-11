//! Sandboxed file metadata inspection (`fs_stat`) and copy (`fs_copy`) tools (`L98.C.2`).

#![forbid(unsafe_code)]

use std::{fs, time::UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, EditReceipt, FileWriteKind, FsSandbox,
    is_ferrislm_path, is_protected_config_resolved_path, perform_atomic_write_bytes,
    read_file_mode,
};
use crate::{
    names::{TOOL_NAME_FS_COPY, TOOL_NAME_FS_STAT},
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Strongly-typed arguments for `fs_stat` (`#[llm_tool]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FsStatArgs {
    /// Relative or workspace-scoped path to inspect.
    pub path: String,
}

/// Strongly-typed metadata and provenance result returned by `fs_stat`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsStatResult {
    /// Relative path within the workspace sandbox.
    pub path: String,
    /// Whether the path exists on disk.
    pub exists: bool,
    /// Node kind (`"file"`, `"directory"`, or `"missing"`).
    pub kind: String,
    /// Size in bytes (`0` for directories or missing paths).
    pub size_bytes: u64,
    /// Number of text lines (`None` for directories, binary files, or files > 10 MiB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_count: Option<usize>,
    /// Hex SHA-256 digest of the file bytes (for `expected_sha256` optimistic concurrency).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Whether the file contains NUL bytes in its leading 4 KiB.
    pub is_binary: bool,
    /// Whether the path is a symbolic link on the underlying filesystem.
    pub is_symlink: bool,
    /// Whether the file permissions are read-only.
    pub readonly: Option<bool>,
    /// Last modification timestamp in milliseconds since Unix epoch.
    pub modified_epoch_ms: u64,
    /// Human-readable actor badge from `FileAccessLedger` if this file was accessed in the session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_actor_badge: Option<String>,
    /// Agent or script identifier from `FileAccessLedger` if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_agent_id: Option<String>,
}

/// Sandboxed `#[llm_tool]` for inspecting file size, SHA-256, line count, and ledger provenance (`fs_stat`).
#[derive(Debug, Clone)]
pub struct FsStatTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl FsStatTool {
    /// Creates a new `FsStatTool` bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_fs_stat_description())
                .with_idempotent(true);
        Self { spec, sandbox }
    }
}

crate::impl_rust_tool_for!(
    FsStatTool,
    TOOL_NAME_FS_STAT,
    FsStatArgs,
    crate::prompts::render_tool_fs_stat_description()
);

impl Tool for FsStatTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: FsStatArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid fs_stat arguments: {err}"),
            })?;

        let resolved = self.sandbox.resolve_path(self.name(), &parsed.path)?;
        let rel_path = resolved
            .strip_prefix(self.sandbox.root())
            .map_or_else(
                |_strip_err| parsed.path.clone(),
                |rel| rel.to_string_lossy().into_owned(),
            )
            .replace('\\', "/");

        let is_symlink = match fs::symlink_metadata(&resolved) {
            Ok(m) => m.file_type().is_symlink(),
            Err(err) => {
                tracing::trace!(error = %err, path = %resolved.display(), "symlink_metadata failed in fs_stat");
                false
            }
        };

        let meta = match fs::metadata(&resolved) {
            Ok(m) => m,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let missing = FsStatResult {
                    path: rel_path,
                    exists: false,
                    kind: "missing".to_owned(),
                    size_bytes: 0,
                    line_count: None,
                    sha256: None,
                    is_binary: false,
                    is_symlink,
                    readonly: Some(false),
                    modified_epoch_ms: 0,
                    last_actor_badge: None,
                    last_agent_id: None,
                };
                return serde_json::to_value(missing).map_err(|ser_err| {
                    ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed serializing fs_stat result: {ser_err}"),
                    }
                });
            }
            Err(err) => {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed inspecting '{rel_path}': {err}"),
                });
            }
        };

        let modified_epoch_ms = match meta.modified() {
            Ok(t) => match t.duration_since(UNIX_EPOCH) {
                Ok(d) => match u64::try_from(d.as_millis()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u64::MAX,
                },
                Err(pre_epoch) => {
                    tracing::debug!(error = %pre_epoch, "File mtime is before UNIX_EPOCH in fs_stat");
                    0
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "Failed reading file mtime in fs_stat");
                0
            }
        };
        let readonly = meta.permissions().readonly();

        let (kind, size_bytes, line_count, sha256, is_binary) = if meta.is_dir() {
            ("directory".to_owned(), 0, None, None, false)
        } else {
            let size = meta.len();
            if size <= 10 * 1024 * 1024 {
                match fs::read(&resolved) {
                    Ok(bytes) => {
                        let mut hasher = Sha256::new();
                        hasher.update(&bytes);
                        let digest = hex::encode(hasher.finalize());
                        let bin = bytes
                            .get(..bytes.len().min(4096))
                            .is_some_and(|s| s.contains(&0));
                        let lines = if bin {
                            None
                        } else {
                            match std::str::from_utf8(&bytes) {
                                Ok(s) => Some(s.lines().count()),
                                Err(err) => {
                                    tracing::debug!(error = %err, path = %resolved.display(), "Non-UTF-8 file content in fs_stat line count");
                                    None
                                }
                            }
                        };
                        ("file".to_owned(), size, lines, Some(digest), bin)
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, path = %resolved.display(), "Failed reading file content in fs_stat");
                        ("file".to_owned(), size, None, None, false)
                    }
                }
            } else {
                let mut prefix = [0_u8; 4096];
                let bin = match fs::File::open(&resolved).and_then(|mut f| {
                    use std::io::Read as _;
                    f.read(&mut prefix)
                }) {
                    Ok(n) => prefix.get(..n).is_some_and(|s| s.contains(&0)),
                    Err(err) => {
                        tracing::debug!(error = %err, path = %resolved.display(), "Failed probing large file header in fs_stat");
                        false
                    }
                };
                ("file".to_owned(), size, None, None, bin)
            }
        };

        let latest_ev = self
            .sandbox
            .ledger()
            .entries_for_path(&rel_path)
            .into_iter()
            .last();
        let (last_actor_badge, last_agent_id) = match latest_ev {
            Some(ev) => (Some(ev.actor.display_badge()), Some(ev.actor.agent_id)),
            None => (None, None),
        };

        let result = FsStatResult {
            path: rel_path,
            exists: true,
            kind,
            size_bytes,
            line_count,
            sha256,
            is_binary,
            is_symlink,
            readonly: Some(readonly),
            modified_epoch_ms,
            last_actor_badge,
            last_agent_id,
        };
        serde_json::to_value(result).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing fs_stat result: {err}"),
        })
    }
}

/// Strongly-typed arguments for `fs_copy` (`#[llm_tool]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FsCopyArgs {
    /// Source file path within the workspace sandbox.
    #[serde(alias = "from", alias = "source")]
    pub from_path: String,
    /// Destination file path within the workspace sandbox.
    #[serde(alias = "to", alias = "destination", alias = "dest")]
    pub to_path: String,
    /// Optional SHA-256 optimistic concurrency precondition on the source file.
    #[serde(default)]
    pub expected_sha256: Option<String>,
    /// Whether to overwrite `to_path` if it already exists (`true` by default).
    #[serde(default = "default_true")]
    pub overwrite: bool,
}

const fn default_true() -> bool {
    true
}

/// Sandboxed `#[llm_tool]` for copying files within the workspace with full `FileAccessLedger` attribution (`fs_copy`).
#[derive(Debug, Clone)]
pub struct FsCopyTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl FsCopyTool {
    /// Creates a new `FsCopyTool` bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_fs_copy_description());
        Self { spec, sandbox }
    }
}

crate::impl_rust_tool_for!(
    FsCopyTool,
    TOOL_NAME_FS_COPY,
    FsCopyArgs,
    crate::prompts::render_tool_fs_copy_description()
);

impl Tool for FsCopyTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: FsCopyArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid fs_copy arguments: {err}"),
            })?;

        if is_ferrislm_path(&parsed.from_path) || is_ferrislm_path(&parsed.to_path) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        let resolved_from = self.sandbox.resolve_path(self.name(), &parsed.from_path)?;
        let resolved_to = self.sandbox.resolve_path(self.name(), &parsed.to_path)?;

        if is_protected_config_resolved_path(&resolved_from, self.sandbox.root())
            || is_protected_config_resolved_path(&resolved_to, self.sandbox.root())
        {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        if !resolved_from.exists() {
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("source file '{}' does not exist", parsed.from_path),
            });
        }
        if resolved_from.is_dir() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("source path '{}' is a directory", parsed.from_path),
            });
        }
        if resolved_to.exists() && !parsed.overwrite {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "destination '{}' already exists and overwrite is false",
                    parsed.to_path
                ),
            });
        }

        let bytes = fs::read(&resolved_from).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed reading '{}': {err}", parsed.from_path),
        })?;
        let _verified_sha = self.sandbox.ledger().verify_expected_sha256(
            self.name(),
            &parsed.from_path,
            Some(&bytes),
            parsed.expected_sha256.as_deref(),
        )?;
        let line_count = std::str::from_utf8(&bytes)
            .map_or(0, |s| s.lines().count())
            .max(1);
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let _read_ev = self.sandbox.ledger().record_read(
            &parsed.from_path,
            &bytes,
            1,
            line_count,
            line_count,
            actor.clone(),
        );

        let existed_before = resolved_to.exists();
        let before_bytes = if existed_before {
            match fs::read(&resolved_to) {
                Ok(b) => Some(b),
                Err(err) => {
                    tracing::debug!(error = %err, path = %resolved_to.display(), "Failed reading existing destination before fs_copy");
                    None
                }
            }
        } else {
            None
        };
        let mode = read_file_mode(&resolved_from);
        let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);
        let _written_mode =
            perform_atomic_write_bytes(self.name(), &resolved_to, &bytes, &parsed.to_path)?;
        let revert_handle = self
            .sandbox
            .finish_vcs_tool_step(self.name().as_str(), vcs_guard);

        let write_kind = if existed_before {
            FileWriteKind::Overwrite
        } else {
            FileWriteKind::Create
        };
        let write_ev = self.sandbox.ledger().record_write(
            &parsed.to_path,
            write_kind,
            (before_bytes.as_deref(), &bytes),
            (line_count, 0),
            mode,
            actor,
        );

        let receipt = EditReceipt {
            path: parsed.to_path,
            bytes_written: bytes.len(),
            status: "copied".to_owned(),
            append: false,
            unified_diff: String::new(),
            lines_added: line_count,
            lines_removed: 0,
            sha256: write_ev.sha256().to_owned(),
            ledger_seq: write_ev.seq,
            actor_badge: write_ev.actor.display_badge(),
            observation_key: None,
            files_modified: 1,
            hunks_applied: 1,
            max_line_drift: 0,
            files: Vec::new(),
            visualization: None,
            revert_handle,
        };
        serde_json::to_value(receipt).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing fs_copy receipt: {err}"),
        })
    }
}
