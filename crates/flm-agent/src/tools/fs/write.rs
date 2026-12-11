#![forbid(unsafe_code)]
//! Sandboxed file write tool implementation (`FileWriteTool`, `L98.D.1`, `L98.D.3`).

use std::{fs, io::Write as _, path::Path};

use serde::Deserialize;

use super::{
    EditReceipt, FileWriteArgs, FileWriteKind, FsSandbox, bound_unified_diff, count_diff_stats,
    is_ferrislm_path, is_protected_config_resolved_path, ledger::perform_atomic_write_bytes,
    read_file_mode,
};
use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    tools::visualization::{FileDiffPayload, ToolVisualizationPayload},
    types::ToolName,
};

/// Sandboxed tool for writing or appending file contents within the sandbox root.
#[derive(Debug, Clone)]
pub struct FileWriteTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl FileWriteTool {
    /// Creates a new `FileWriteTool` with the given sandbox.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_file_write_description());
        Self { spec, sandbox }
    }

    /// Creates a new `FileWriteTool` with the given sandbox under the alias `"fs_write"` (`L73.A.1`).
    #[must_use]
    pub fn new_fs_write(sandbox: FsSandbox) -> Self {
        let mut tool = Self::new(sandbox);
        tool.spec = tool
            .spec
            .with_name(ToolName::new(crate::names::TOOL_NAME_FS_WRITE));
        tool
    }

    fn perform_write(
        &self,
        resolved_path: &Path,
        content: &str,
        append: bool,
        raw_path: &str,
    ) -> Result<Option<u32>, ToolError> {
        if !append {
            return perform_atomic_write_bytes(
                self.name(),
                resolved_path,
                content.as_bytes(),
                raw_path,
            );
        }
        // Pre-write symlink check to prevent TOCTOU symlink overwrite
        match fs::symlink_metadata(resolved_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::WriteLocal,
                        reason: format!(
                            "cannot write to symlink '{raw_path}': symlinks are forbidden in sandbox"
                        ),
                    });
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed to inspect target path metadata '{raw_path}': {e}"),
                });
            }
        }

        let mut options = fs::OpenOptions::new();
        options.create(true).append(true);

        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW);
        }

        let mut file = options.open(resolved_path).map_err(|err| {
            #[cfg(unix)]
            if err.raw_os_error() == Some(libc::ELOOP) {
                return ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::WriteLocal,
                    reason: format!("TOCTOU symlink escape detected on '{raw_path}'"),
                };
            }
            ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("write failed for '{raw_path}': {err}"),
            }
        })?;

        file.write_all(content.as_bytes())
            .map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("write failed for '{raw_path}': {err}"),
            })?;

        Ok(read_file_mode(resolved_path))
    }

    fn verify_post_write(&self, resolved_path: &Path) -> Result<(), ToolError> {
        self.sandbox.verify_post_write(self.name(), resolved_path)
    }

    /// Returns a reference to the underlying [`FsSandbox`].
    #[must_use]
    pub const fn sandbox(&self) -> &FsSandbox {
        &self.sandbox
    }

    fn inspect_existing_target(
        &self,
        read_path: &Path,
        raw_path: &str,
    ) -> Result<(bool, Option<Vec<u8>>), ToolError> {
        match fs::symlink_metadata(read_path) {
            Ok(meta) if meta.file_type().is_symlink() => Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: format!(
                    "cannot write to symlink '{raw_path}': symlinks are forbidden in sandbox"
                ),
            }),
            Ok(meta) if meta.file_type().is_file() => {
                if meta.len() > super::MAX_READABLE_FILE_BYTES {
                    return Err(ToolError::TooLarge {
                        name: self.name().clone(),
                        detail: format!(
                            "existing file '{raw_path}' ({} bytes) exceeds maximum readable size of {} bytes",
                            meta.len(),
                            super::MAX_READABLE_FILE_BYTES
                        ),
                    });
                }
                let existing = super::read::read_file_bytes_bounded(
                    read_path,
                    self.name(),
                    Permission::WriteLocal,
                    raw_path,
                    super::MAX_READABLE_FILE_BYTES,
                )?;
                Ok((true, Some(existing)))
            }
            Ok(_) => Ok((false, None)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok((false, None)),
            Err(err) => Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed to inspect target path metadata '{raw_path}': {err}"),
            }),
        }
    }
}

impl Tool for FileWriteTool {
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
        let normalized_args = self.spec.normalize_arg_aliases(args);

        let parsed_args =
            FileWriteArgs::deserialize(&normalized_args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing required arguments for file_write: {err}"),
            })?;

        let raw_path = &parsed_args.path;
        let content = &parsed_args.content;
        let append = parsed_args.append;

        if is_ferrislm_path(raw_path) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        let read_path = self.sandbox.resolve_read_path(self.name(), raw_path)?;
        let resolved_path = self.sandbox.resolve_write_path(self.name(), raw_path)?;

        if is_protected_config_resolved_path(&resolved_path, self.sandbox.root()) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: crate::tools::fs::ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }

        let (is_existing_file, old_bytes) = self.inspect_existing_target(&read_path, raw_path)?;

        // Overwrite guard: Truncating existing content must be explicit.
        if is_existing_file && !append && !parsed_args.overwrite {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "file '{raw_path}' already exists; pass 'overwrite: true' to truncate or 'append: true' to append content"
                ),
            });
        }

        let active_cwd = self.sandbox.workspace_context().cwd_relative();
        let receipt_path = if active_cwd.as_str().is_empty() || active_cwd.as_str() == "." {
            raw_path.to_owned()
        } else {
            resolved_path.strip_prefix(self.sandbox.root()).map_or_else(
                |_err| raw_path.to_owned(),
                |rel| rel.to_string_lossy().replace('\\', "/"),
            )
        };

        let has_expected_sha256 = parsed_args
            .expected_sha256
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());

        // Read-before-write invariant for existing files (recognizes unmodified untainted prior session writes).
        if is_existing_file
            && !has_expected_sha256
            && !self
                .sandbox
                .ledger()
                .has_path_been_read_or_unmodified_write(
                    self.sandbox.branch_id(),
                    &receipt_path,
                    old_bytes.as_deref(),
                )
            && !self
                .sandbox
                .ledger()
                .has_path_been_read_or_unmodified_write(
                    self.sandbox.branch_id(),
                    raw_path,
                    old_bytes.as_deref(),
                )
        {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "file '{raw_path}' exists on disk but has not been read in this session; read the file with 'file_read' before writing, or provide 'expected_sha256'"
                ),
            });
        }

        if is_existing_file {
            let verify_target = if self
                .sandbox
                .ledger()
                .recorded_sha256(self.sandbox.branch_id(), &receipt_path)
                .is_some()
            {
                receipt_path.as_str()
            } else {
                raw_path
            };
            let _verified_sha = self.sandbox.ledger().verify_expected_sha256_for_branch(
                self.sandbox.branch_id(),
                self.name(),
                verify_target,
                old_bytes.as_deref(),
                parsed_args.expected_sha256.as_deref(),
            )?;
        } else if let Some(ref ignored_sha) = parsed_args.expected_sha256 {
            tracing::debug!(
                path = %raw_path,
                expected_sha256 = %ignored_sha,
                "Ignoring expected_sha256 precondition on brand-new file creation"
            );
        }
        let old_content = match old_bytes.as_deref() {
            Some(b) => match std::str::from_utf8(b) {
                Ok(s) => s.to_owned(),
                Err(err) => {
                    tracing::debug!(error = %err, path = %resolved_path.display(), "Existing file is non-UTF-8 in write tool");
                    String::new()
                }
            },
            None => String::new(),
        };

        let new_content = if append {
            format!("{old_content}{content}")
        } else {
            content.clone()
        };

        // No-op rejection: A call whose result is byte-identical to current content returns an error.
        if old_bytes.as_deref() == Some(new_content.as_bytes()) {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "write produced no change: content is byte-identical to current file '{raw_path}' on disk (no-op write rejected)"
                ),
            });
        }

        if let Some(parent) = resolved_path.parent()
            && !parent.exists()
        {
            fs::create_dir_all(parent).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed to create parent directories: {err}"),
            })?;
        }

        let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);

        let mode = self.perform_write(&resolved_path, content, append, raw_path)?;
        self.verify_post_write(&resolved_path)?;

        let revert_handle = self
            .sandbox
            .finish_vcs_tool_step(self.name().as_str(), vcs_guard);

        let unified_diff = flm_config::compute_unified_diff(raw_path, &old_content, &new_content);
        let (lines_added, lines_removed) = count_diff_stats(&unified_diff);
        let write_kind = if append {
            FileWriteKind::Append
        } else if old_bytes.is_some() {
            FileWriteKind::Overwrite
        } else {
            FileWriteKind::Create
        };
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            &receipt_path,
            write_kind,
            (old_bytes.as_deref(), new_content.as_bytes()),
            (lines_added, lines_removed),
            mode,
            actor,
        );
        let visualization = Some(ToolVisualizationPayload::FileDiff(
            FileDiffPayload::from_snapshots(
                &receipt_path,
                old_content,
                new_content,
                unified_diff.clone(),
            )
            .with_provenance(&event),
        ));

        let (bounded_diff, obs_key) = bound_unified_diff(&unified_diff, &self.sandbox, raw_path);

        let res = EditReceipt {
            path: receipt_path,
            bytes_written: content.len(),
            status: "written".to_owned(),
            append,
            unified_diff: bounded_diff,
            lines_added,
            lines_removed,
            sha256: event.sha256().to_owned(),
            ledger_seq: event.seq,
            actor_badge: event.actor.display_badge(),
            observation_key: obs_key,
            files_modified: 1,
            hunks_applied: 1,
            max_line_drift: 0,
            files: Vec::new(),
            visualization,
            revert_handle,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing file write result: {err}"),
        })
    }
}
