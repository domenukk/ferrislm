//! 9-Tier Fuzzy Replacement Cascade and `PostEditPipeline`-hooked `EditFileTool` (`L130.A.1`, `L130.B.1`).

mod cascade;
use std::{fs, sync::Arc};

pub use cascade::*;
use serde::{Deserialize, Serialize};

/// Strongly-typed wire envelope for [`EditFileTool`] receipts with cascade match metadata (`L130.A.1`).
#[derive(Debug, Clone, Serialize)]
struct CascadeEditReceiptWire {
    #[serde(flatten)]
    receipt: EditReceipt,
    matched_tier: FuzzyReplaceTier,
    #[serde(skip_serializing_if = "Option::is_none")]
    similarity_score: Option<f64>,
}

use crate::{
    permission::Permission,
    post_edit_hook::{LspDiagnosticsTool, PostEditOutcome, PostEditPipeline},
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::{
        FileDiffPayload, ToolVisualizationPayload,
        fs::{
            ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, EditFileArgs, EditReceipt, FileWriteKind,
            FsSandbox, MAX_EDITABLE_FILE_BYTES, bound_unified_diff, count_diff_stats,
            is_ferrislm_path, perform_atomic_write_bytes, read_file_mode,
        },
    },
};

/// [`EditFileTool`] wired with the 9-tier fuzzy replacement cascade and [`PostEditPipeline`] (`L130.A.1`, `L130.B.1`).
#[derive(Debug, Clone)]
pub struct EditFileTool {
    inner: crate::tools::fs::edit::EditFileTool,
    sandbox: FsSandbox,
    pipeline: PostEditPipeline,
}

impl EditFileTool {
    /// Creates a new [`EditFileTool`] bound to `sandbox` with an active [`PostEditPipeline`].
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let pipeline = PostEditPipeline::new(sandbox.clone());
        Self::with_pipeline(sandbox, pipeline)
    }

    /// Creates a new [`EditFileTool`] with an explicit [`PostEditPipeline`].
    #[must_use]
    pub fn with_pipeline(sandbox: FsSandbox, pipeline: PostEditPipeline) -> Self {
        Self {
            inner: crate::tools::fs::edit::EditFileTool::new(sandbox.clone()),
            sandbox,
            pipeline,
        }
    }

    /// Returns a reference to the attached [`PostEditPipeline`].
    #[must_use]
    pub const fn pipeline(&self) -> &PostEditPipeline {
        &self.pipeline
    }

    /// Returns a reference to the shared [`LspDiagnosticsTool`].
    #[must_use]
    pub const fn lsp_tool(&self) -> &Arc<LspDiagnosticsTool> {
        self.pipeline.lsp_tool()
    }

    fn read_and_verify_target(
        &self,
        raw_path: &str,
        expected_sha256: Option<&str>,
    ) -> Result<(std::path::PathBuf, Vec<u8>, String), ToolError> {
        if is_ferrislm_path(raw_path) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }
        let resolved_path = self.sandbox.resolve_read_path(self.name(), raw_path)?;
        let write_path = self.sandbox.resolve_write_path(self.name(), raw_path)?;
        if crate::tools::fs::is_protected_config_resolved_path(&resolved_path, self.sandbox.root())
            || crate::tools::fs::is_protected_config_resolved_path(&write_path, self.sandbox.root())
        {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }
        let metadata = fs::symlink_metadata(&resolved_path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                ToolError::NotFound {
                    name: self.name().clone(),
                    detail: format!("file '{raw_path}' does not exist"),
                }
            } else {
                ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed inspecting '{raw_path}': {err}"),
                }
            }
        })?;
        if metadata.len() > MAX_EDITABLE_FILE_BYTES {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("file '{raw_path}' exceeds maximum editable size"),
            });
        }
        let old_bytes = fs::read(&resolved_path).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed reading '{raw_path}': {err}"),
        })?;
        let old_content = std::str::from_utf8(&old_bytes)
            .map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("non-UTF-8 file '{raw_path}': {err}"),
            })?
            .to_owned();
        self.sandbox.ledger().verify_expected_sha256_for_branch(
            self.sandbox.branch_id(),
            self.name(),
            raw_path,
            Some(&old_bytes),
            expected_sha256,
        )?;
        Ok((write_path, old_bytes, old_content))
    }

    fn execute_fuzzy_fallback(
        &self,
        parsed: &EditFileArgs,
    ) -> Result<serde_json::Value, ToolError> {
        let raw_path = &parsed.path;
        let (write_path, old_bytes, old_content) =
            self.read_and_verify_target(raw_path, parsed.expected_sha256.as_deref())?;
        let line_hint = parsed
            .start_line
            .map(|s| (s, parsed.end_line.unwrap_or(s)))
            .or_else(|| parsed.end_line.map(|e| (e, e)));
        let effective_replace_all =
            parsed.replace_all || parsed.expected_count.is_some_and(|c| c > 1);
        let cascade = apply_9_tier_fuzzy_cascade(
            &old_content,
            &parsed.old_str,
            &parsed.new_str,
            effective_replace_all,
            line_hint,
        )
        .map_err(|msg| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("target content old_str was not found in '{raw_path}': {msg}"),
        })?;
        if cascade.new_content.as_bytes() == old_bytes.as_slice() {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("edit produced no change for '{raw_path}'"),
            });
        }
        let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);
        let write_mode = perform_atomic_write_bytes(
            self.name(),
            &write_path,
            cascade.new_content.as_bytes(),
            raw_path,
        )?;
        tracing::trace!(path = %raw_path, ?write_mode, "completed atomic edit_file write");
        self.sandbox.verify_post_write(self.name(), &write_path)?;
        let revert_handle = self
            .sandbox
            .finish_vcs_tool_step(self.name().as_str(), vcs_guard);
        let unified_diff =
            flm_config::compute_unified_diff(raw_path, &old_content, &cascade.new_content);
        let (lines_added, lines_removed) = count_diff_stats(&unified_diff);
        let event = self.sandbox.ledger().record_write(
            raw_path,
            FileWriteKind::Edit,
            (Some(&old_bytes), cascade.new_content.as_bytes()),
            (lines_added, lines_removed),
            read_file_mode(&write_path),
            self.sandbox.effective_actor(self.name().as_str()),
        );
        let diff_payload = FileDiffPayload::from_snapshots(
            raw_path,
            old_content,
            cascade.new_content.clone(),
            unified_diff.clone(),
        )
        .with_provenance(&event);
        let (bounded_diff, obs_key) = bound_unified_diff(&unified_diff, &self.sandbox, raw_path);
        let receipt = EditReceipt {
            path: raw_path.clone(),
            bytes_written: cascade.new_content.len(),
            status: "edited".to_owned(),
            unified_diff: bounded_diff,
            lines_added,
            lines_removed,
            sha256: event.sha256().to_owned(),
            ledger_seq: event.seq,
            actor_badge: event.actor.display_badge(),
            observation_key: obs_key,
            append: false,
            files_modified: 1,
            hunks_applied: cascade.replacements_made,
            max_line_drift: 0,
            files: Vec::new(),
            visualization: Some(ToolVisualizationPayload::FileDiff(diff_payload)),
            revert_handle,
        };
        let val = serde_json::to_value(CascadeEditReceiptWire {
            receipt,
            matched_tier: cascade.matched_tier,
            similarity_score: Some(cascade.similarity_score),
        })
        .map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing edit receipt: {err}"),
        })?;
        let post = self
            .pipeline
            .execute_post_edit(raw_path, &write_path, self.name().as_str())?;
        Ok(self.pipeline.augment_tool_output(val, &post))
    }
}

crate::impl_stateful_llm_tool!(
    EditFileTool,
    EditFileArgs,
    crate::names::TOOL_NAME_EDIT_FILE,
    "Replace an exact or fuzzy-matched block in a file and run the post-edit formatter and LSP diagnostics pipeline."
);

impl Tool for EditFileTool {
    fn spec(&self) -> &ToolSpec {
        self.inner.spec()
    }
    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(&self.inner)
    }
    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let parsed = EditFileArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid edit_file arguments: {err}"),
        })?;
        if is_ferrislm_path(parsed.path.as_str()) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }
        let check_write_path = self
            .sandbox
            .resolve_write_path(self.name(), parsed.path.as_str())?;
        if crate::tools::fs::is_protected_config_resolved_path(
            &check_write_path,
            self.sandbox.root(),
        ) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::WriteLocal,
                reason: ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED.to_owned(),
            });
        }
        let expected_count_one = parsed.expected_count.is_none_or(|c| c == 1);
        if !parsed.replace_all {
            match self.inner.execute_parsed_receipt(&parsed) {
                Ok(receipt) => {
                    let raw_path = parsed.path.as_str();
                    let write_path = self.sandbox.resolve_write_path(self.name(), raw_path)?;
                    let base_val = serde_json::to_value(CascadeEditReceiptWire {
                        receipt,
                        matched_tier: FuzzyReplaceTier::Exact,
                        similarity_score: None,
                    })
                    .map_err(|err| ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("failed serializing edit receipt: {err}"),
                    })?;
                    let post_outcome = self.pipeline.execute_post_edit(
                        raw_path,
                        &write_path,
                        self.name().as_str(),
                    )?;
                    return Ok(self.pipeline.augment_tool_output(base_val, &post_outcome));
                }
                Err(err) => {
                    let err_msg = err.to_string();
                    if expected_count_one
                        && err_msg.contains("occurs ")
                        && err_msg.contains(" times in ")
                    {
                        return Err(err);
                    }
                }
            }
        }
        self.execute_fuzzy_fallback(&parsed)
    }
    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(std::future::ready(self.execute_sync(args)))
    }
}

impl crate::tools::fs::edit::EditFileTool {
    /// Executes `edit_file` with the 9-tier fuzzy replacement cascade and [`PostEditPipeline`] (`L130.A.1`, `L130.B.1`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if replacement or post-edit pipeline execution fails.
    pub fn execute_with_pipeline(
        &self,
        args: &serde_json::Value,
        pipeline: &PostEditPipeline,
    ) -> Result<serde_json::Value, ToolError> {
        EditFileTool::with_pipeline(pipeline.sandbox_clone(), pipeline.clone()).execute_sync(args)
    }

    /// Runs the [`PostEditPipeline`] on an already-computed `edit_file` output value.
    pub fn run_post_edit_hook(
        &self,
        output: serde_json::Value,
        outcome: &PostEditOutcome,
        pipeline: &PostEditPipeline,
    ) -> serde_json::Value {
        pipeline.augment_tool_output(output, outcome)
    }
}
