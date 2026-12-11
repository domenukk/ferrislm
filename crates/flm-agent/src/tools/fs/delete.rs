//! Sandboxed file/directory deletion tool (`fs_delete`, `L98.C.1`).

use std::fs;

use serde::{Deserialize, Serialize};

use super::{
    ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, EditReceipt, FileWriteKind, FsSandbox,
    is_ferrislm_path, is_protected_config_resolved_path,
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Strongly typed arguments for the `fs_delete` tool (`L98.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FsDeleteArgs {
    /// Relative or sandbox-prefixed path of the file or directory to delete.
    pub path: String,
    /// Optional optimistic concurrency precondition (`L98.B.1`): full or prefix SHA-256 hex
    /// expected prior to deletion.
    #[serde(default)]
    pub expected_sha256: Option<String>,
    /// Explicit confirmation required if `expected_sha256` is not provided (`L98.C.1`).
    #[serde(default)]
    pub confirm: bool,
    /// If true, recursively delete directories and their contents (`L98.C.1`).
    #[serde(default)]
    pub recursive: bool,
}

/// Sandboxed tool for deleting files or directories within the sandbox root (`L98.C.1`).
#[derive(Debug, Clone)]
pub struct FsDeleteTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

crate::impl_stateful_llm_tool!(
    FsDeleteTool,
    FsDeleteArgs,
    crate::names::TOOL_NAME_FS_DELETE,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_fs_delete_description
);

impl FsDeleteTool {
    /// Creates a new `FsDeleteTool` with `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_fs_delete_description());
        Self { spec, sandbox }
    }

    /// Returns a reference to the underlying [`FsSandbox`].
    #[must_use]
    pub const fn sandbox(&self) -> &FsSandbox {
        &self.sandbox
    }
}

impl Tool for FsDeleteTool {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Dangerous
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            FsDeleteArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing required arguments for fs_delete: {err}"),
            })?;

        let raw_path = &parsed_args.path;
        if is_ferrislm_path(raw_path) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Dangerous,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        if !parsed_args.confirm && parsed_args.expected_sha256.is_none() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "deletion requires either 'expected_sha256' or explicit 'confirm: true'"
                    .to_owned(),
            });
        }

        let resolved_path = self.sandbox.resolve_path(self.name(), raw_path)?;

        if is_protected_config_resolved_path(&resolved_path, self.sandbox.root())
            || resolved_path == self.sandbox.root()
            || self.sandbox.root().starts_with(&resolved_path)
        {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::Dangerous,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        if !resolved_path.exists() {
            let active_cwd = self.sandbox.workspace_context().cwd_relative();
            let detail = if active_cwd.as_str().is_empty() || active_cwd.as_str() == "." {
                format!("path '{raw_path}' does not exist")
            } else {
                let rel_display = resolved_path.strip_prefix(self.sandbox.root()).map_or_else(
                    |_err| resolved_path.display().to_string(),
                    |p| p.to_string_lossy().replace('\\', "/"),
                );
                format!(
                    "path '{raw_path}' does not exist (resolved to '{rel_display}' from active cwd '{}')",
                    active_cwd.as_str()
                )
            };
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail,
            });
        }

        if resolved_path.is_dir() {
            if !parsed_args.recursive {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!(
                        "path '{raw_path}' is a directory; pass 'recursive: true' to delete directories"
                    ),
                });
            }
            let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);
            fs::remove_dir_all(&resolved_path).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed to remove directory '{raw_path}': {err}"),
            })?;
            let revert_handle = self
                .sandbox
                .finish_vcs_tool_step(self.name().as_str(), vcs_guard);

            let actor = self.sandbox.effective_actor(self.name().as_str());
            let event = self.sandbox.ledger().record_write(
                raw_path,
                FileWriteKind::Delete,
                (None, &[]),
                (0, 0),
                None,
                actor,
            );
            let res = EditReceipt {
                path: raw_path.to_owned(),
                bytes_written: 0,
                status: "deleted".to_owned(),
                append: false,
                unified_diff: String::new(),
                lines_added: 0,
                lines_removed: 0,
                sha256: String::new(),
                ledger_seq: event.seq,
                actor_badge: event.actor.display_badge(),
                observation_key: None,
                files_modified: 1,
                hunks_applied: 0,
                max_line_drift: 0,
                files: Vec::new(),
                visualization: None,
                revert_handle,
            };
            return serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing fs_delete result: {err}"),
            });
        }

        let old_bytes = fs::read(&resolved_path).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed reading file '{raw_path}': {err}"),
        })?;

        let _verified_sha = self.sandbox.ledger().verify_expected_sha256(
            self.name(),
            raw_path,
            Some(&old_bytes),
            parsed_args.expected_sha256.as_deref(),
        )?;

        let old_content = String::from_utf8_lossy(&old_bytes).into_owned();
        let lines_removed = old_content.lines().count();
        let unified_diff = flm_config::compute_unified_diff(raw_path, &old_content, "");

        let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);

        fs::remove_file(&resolved_path).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed to remove file '{raw_path}': {err}"),
        })?;

        let revert_handle = self
            .sandbox
            .finish_vcs_tool_step(self.name().as_str(), vcs_guard);

        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            raw_path,
            FileWriteKind::Delete,
            (Some(&old_bytes), &[]),
            (0, lines_removed),
            None,
            actor,
        );

        let res = EditReceipt {
            path: raw_path.to_owned(),
            bytes_written: 0,
            status: "deleted".to_owned(),
            append: false,
            unified_diff,
            lines_added: 0,
            lines_removed,
            sha256: String::new(),
            ledger_seq: event.seq,
            actor_badge: event.actor.display_badge(),
            observation_key: None,
            files_modified: 1,
            hunks_applied: 0,
            max_line_drift: 0,
            files: Vec::new(),
            visualization: None,
            revert_handle,
        };

        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing fs_delete result: {err}"),
        })
    }
}
