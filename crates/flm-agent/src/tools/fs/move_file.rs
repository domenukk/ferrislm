//! Sandboxed file move/rename tool (`fs_move`, `L98.C.1`).

use std::fs;

use serde::{Deserialize, Serialize};

use super::{
    ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, EditReceipt, FileWriteKind, FsSandbox,
    is_ferrislm_path, is_protected_config_resolved_path, read_file_mode,
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Strongly typed arguments for the `fs_move` tool (`L98.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FsMoveArgs {
    /// Source file path.
    #[serde(alias = "from", alias = "source")]
    pub from_path: String,
    /// Destination file path.
    #[serde(alias = "to", alias = "destination", alias = "dest")]
    pub to_path: String,
    /// Optional optimistic concurrency precondition on the source file.
    #[serde(default)]
    pub expected_sha256: Option<String>,
    /// If true, overwrite destination if it exists.
    #[serde(default)]
    pub overwrite: bool,
}

/// Sandboxed tool for moving or renaming files within the sandbox root (`L98.C.1`).
#[derive(Debug, Clone)]
pub struct FsMoveTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

crate::impl_stateful_llm_tool!(
    FsMoveTool,
    FsMoveArgs,
    crate::names::TOOL_NAME_FS_MOVE,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_fs_move_description
);

impl FsMoveTool {
    /// Creates a new `FsMoveTool` with `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(&crate::prompts::render_tool_fs_move_description());
        Self { spec, sandbox }
    }

    /// Returns a reference to the underlying [`FsSandbox`].
    #[must_use]
    pub const fn sandbox(&self) -> &FsSandbox {
        &self.sandbox
    }
}

impl Tool for FsMoveTool {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args = FsMoveArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("missing required arguments for fs_move: {err}"),
        })?;

        let from_raw = &parsed_args.from_path;
        let to_raw = &parsed_args.to_path;

        if is_ferrislm_path(from_raw) || is_ferrislm_path(to_raw) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        let from_resolved = self.sandbox.resolve_path(self.name(), from_raw)?;
        let to_resolved = self.sandbox.resolve_path(self.name(), to_raw)?;

        if is_protected_config_resolved_path(&from_resolved, self.sandbox.root())
            || is_protected_config_resolved_path(&to_resolved, self.sandbox.root())
        {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        if !from_resolved.exists() {
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("source path '{from_raw}' does not exist"),
            });
        }

        if to_resolved.exists() && !parsed_args.overwrite {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!(
                    "destination path '{to_raw}' already exists; set 'overwrite: true' to replace"
                ),
            });
        }

        let from_bytes = if from_resolved.is_file() {
            Some(
                fs::read(&from_resolved).map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed reading source file '{from_raw}': {err}"),
                })?,
            )
        } else {
            None
        };

        let _verified_sha = self.sandbox.ledger().verify_expected_sha256(
            self.name(),
            from_raw,
            from_bytes.as_deref(),
            parsed_args.expected_sha256.as_deref(),
        )?;

        if let Some(parent) = to_resolved.parent()
            && !parent.exists()
        {
            fs::create_dir_all(parent).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed to create destination parent directory: {err}"),
            })?;
        }

        let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);

        fs::rename(&from_resolved, &to_resolved).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed moving '{from_raw}' to '{to_raw}': {err}"),
        })?;

        self.sandbox.verify_post_write(self.name(), &to_resolved)?;
        let revert_handle = self
            .sandbox
            .finish_vcs_tool_step(self.name().as_str(), vcs_guard);

        let mode = read_file_mode(&to_resolved);
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            to_raw,
            FileWriteKind::Move {
                from_path: from_raw.clone(),
            },
            (from_bytes.as_deref(), from_bytes.as_deref().unwrap_or(&[])),
            (0, 0),
            mode,
            actor,
        );

        let res = EditReceipt {
            path: to_raw.to_owned(),
            bytes_written: from_bytes.as_ref().map_or(0, Vec::len),
            status: "moved".to_owned(),
            append: false,
            unified_diff: format!("rename from {from_raw}\nrename to {to_raw}"),
            lines_added: 0,
            lines_removed: 0,
            sha256: event.sha256().to_owned(),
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
            message: format!("failed serializing fs_move result: {err}"),
        })
    }
}
