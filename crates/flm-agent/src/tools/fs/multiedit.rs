//! Atomic sequential `MultiEditTool` (`multiedit`, `L130.B.1`).
//!
//! Accepts `{ path, edits: [{ old_string, new_string, replace_all? }], expected_sha256? }`,
//! applies all hunks sequentially in memory via the 9-tier fuzzy replacement cascade,
//! verifies zero overlapping conflict between hunks, writes atomically once to disk,
//! and executes [`crate::hardening::post_edit_hook::PostEditPipeline`] once at the end.

use std::{fs, sync::Arc};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::edit_file::{FuzzyReplaceTier, apply_9_tier_fuzzy_cascade};
use crate::{
    permission::Permission,
    post_edit_hook::{LspDiagnosticsTool, PostEditPipeline},
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::{
        FileDiffPayload, ToolVisualizationPayload,
        fs::{
            ERR_MSG_DIRECT_CONFIG_WRITE_PROHIBITED, EditReceipt, FileWriteKind, FsSandbox,
            MAX_EDITABLE_FILE_BYTES, bound_unified_diff, count_diff_stats, is_ferrislm_path,
            perform_atomic_write_bytes, read_file_mode,
        },
    },
};

/// Canonical wire name for `MultiEditTool` (`L130.B.1`).
pub const TOOL_NAME_MULTIEDIT: &str = "multiedit";

/// Single hunk specification within [`MultiEditArgs`] (`L130.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MultiEditHunkSpec {
    /// Target text block to replace (supports both `old_string` and `old_str`).
    #[serde(alias = "old_str")]
    pub old_string: String,
    /// Replacement text block (supports both `new_string` and `new_str`).
    #[serde(alias = "new_str")]
    pub new_string: String,
    /// Whether to replace all occurrences of `old_string` in the file.
    #[serde(default)]
    pub replace_all: bool,
}

/// Arguments for [`MultiEditTool`] (`multiedit`, `L130.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MultiEditArgs {
    /// Relative path to the file inside the workspace sandbox.
    pub path: String,
    /// Ordered list of edits to apply sequentially and atomically.
    pub edits: Vec<MultiEditHunkSpec>,
    /// Optional expected pre-edit SHA-256 hex digest.
    #[serde(default)]
    pub expected_sha256: Option<String>,
}

/// Typed result metadata for [`MultiEditTool`] (`L130.B.1`).
pub type MultiEditResult = EditReceipt;

/// Strongly-typed wire envelope for [`MultiEditTool`] receipts with per-hunk matched tiers (`L130.B.1`).
#[derive(Debug, Clone, Serialize)]
struct MultiEditReceiptWire {
    #[serde(flatten)]
    receipt: EditReceipt,
    matched_tiers: Vec<FuzzyReplaceTier>,
}

/// Atomic sequential multi-hunk file editing tool (`multiedit`, `L130.B.1`).
#[derive(Debug, Clone)]
pub struct MultiEditTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
    pipeline: PostEditPipeline,
}

impl MultiEditTool {
    /// Creates a new [`MultiEditTool`] bound to `sandbox` with an active [`PostEditPipeline`].
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_multiedit_description());
        let pipeline = PostEditPipeline::new(sandbox.clone());
        Self {
            spec,
            sandbox,
            pipeline,
        }
    }

    /// Creates a new [`MultiEditTool`] with an explicit [`PostEditPipeline`].
    #[must_use]
    pub fn with_pipeline(sandbox: FsSandbox, pipeline: PostEditPipeline) -> Self {
        let mut tool = Self::new(sandbox);
        tool.pipeline = pipeline;
        tool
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
}

crate::impl_stateful_llm_tool!(
    MultiEditTool,
    MultiEditArgs,
    TOOL_NAME_MULTIEDIT,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_multiedit_description
);

impl Tool for MultiEditTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let parsed = MultiEditArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid multiedit arguments: {err}"),
        })?;
        if parsed.edits.is_empty() {
            return Err(ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: "edits array cannot be empty".to_owned(),
            });
        }
        let raw_path = &parsed.path;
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
            parsed.expected_sha256.as_deref(),
        )?;

        // Check for overlapping conflicts in original file spans before mutating.
        let mut original_spans: Vec<(usize, usize, usize)> = Vec::new();
        for (hunk_idx, hunk) in parsed.edits.iter().enumerate() {
            if hunk.old_string.is_empty() {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("edit hunk #{hunk_idx} has an empty old_string"),
                });
            }
            match apply_9_tier_fuzzy_cascade(
                &old_content,
                &hunk.old_string,
                &hunk.new_string,
                hunk.replace_all,
                None,
            ) {
                Ok(probe) => {
                    let (s, e) = probe.matched_byte_span;
                    for &(prev_idx, ps, pe) in &original_spans {
                        if s < pe && ps < e {
                            return Err(ToolError::ExecutionFailed {
                                name: self.name().clone(),
                                message: format!(
                                    "overlapping hunk conflict in '{raw_path}': hunk #{hunk_idx} (bytes {s}..{e}) overlaps hunk #{prev_idx} (bytes {ps}..{pe}); aborting atomic multiedit"
                                ),
                            });
                        }
                    }
                    original_spans.push((hunk_idx, s, e));
                }
                Err(probe_err) => {
                    tracing::trace!(
                        path = %raw_path,
                        hunk_idx,
                        error = %probe_err,
                        "pre-flight hunk overlap check deferred error to sequential execution"
                    );
                }
            }
        }

        let mut working_content = old_content.clone();
        let mut matched_tiers: Vec<FuzzyReplaceTier> = Vec::with_capacity(parsed.edits.len());
        let mut total_replacements = 0usize;

        for (hunk_idx, hunk) in parsed.edits.iter().enumerate() {
            let outcome = apply_9_tier_fuzzy_cascade(
                &working_content,
                &hunk.old_string,
                &hunk.new_string,
                hunk.replace_all,
                None,
            )
            .map_err(|msg| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "multiedit aborted at hunk #{hunk_idx} for '{raw_path}' (zero bytes written): {msg}"
                ),
            })?;
            working_content = outcome.new_content;
            matched_tiers.push(outcome.matched_tier);
            total_replacements += outcome.replacements_made;
        }

        if working_content.as_bytes() == old_bytes.as_slice() {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("multiedit produced no net change for '{raw_path}'"),
            });
        }

        let vcs_guard = self.sandbox.begin_vcs_tool_step(self.name().as_str(), None);
        let write_mode = perform_atomic_write_bytes(
            self.name(),
            &write_path,
            working_content.as_bytes(),
            raw_path,
        )?;
        tracing::trace!(path = %raw_path, ?write_mode, "completed atomic multiedit write");
        self.sandbox.verify_post_write(self.name(), &write_path)?;
        let revert_handle = self
            .sandbox
            .finish_vcs_tool_step(self.name().as_str(), vcs_guard);

        let unified_diff =
            flm_config::compute_unified_diff(raw_path, &old_content, &working_content);
        let (lines_added, lines_removed) = count_diff_stats(&unified_diff);
        let mode = read_file_mode(&write_path);
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let event = self.sandbox.ledger().record_write(
            raw_path,
            FileWriteKind::Edit,
            (Some(&old_bytes), working_content.as_bytes()),
            (lines_added, lines_removed),
            mode,
            actor,
        );
        let visualization = Some(ToolVisualizationPayload::FileDiff(
            FileDiffPayload::from_snapshots(
                raw_path,
                old_content,
                working_content.clone(),
                unified_diff.clone(),
            )
            .with_provenance(&event),
        ));
        let (bounded_diff, obs_key) = bound_unified_diff(&unified_diff, &self.sandbox, raw_path);

        let receipt = EditReceipt {
            path: raw_path.clone(),
            bytes_written: working_content.len(),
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
            hunks_applied: total_replacements,
            max_line_drift: 0,
            files: Vec::new(),
            visualization,
            revert_handle,
        };
        let val = serde_json::to_value(MultiEditReceiptWire {
            receipt,
            matched_tiers,
        })
        .map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing multiedit result: {err}"),
        })?;

        let post_outcome =
            self.pipeline
                .execute_post_edit(raw_path, &write_path, self.name().as_str())?;
        Ok(self.pipeline.augment_tool_output(val, &post_outcome))
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let res = self.execute_sync(args);
        Box::pin(std::future::ready(res))
    }
}
