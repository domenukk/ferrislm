//! `PostEditPipeline`-hooked `ApplyPatchTool` (`apply_patch`, `L130.A.1`).
//!
//! Wraps [`crate::tools::fs::patch::ApplyPatchTool`] so that every patch application automatically:
//! 1. Runs the configured language formatter on each modified/added file.
//! 2. Updates the recorded SHA-256 in [`crate::tools::fs::FileAccessLedger`] for every formatted file.
//! 3. Queries [`crate::hardening::post_edit_hook::LspDiagnosticsTool`] across modified files (capped at
//!    [`crate::hardening::post_edit_hook::MAX_DIAGNOSTIC_PROJECT_FILES`]) and appends
//!    `<diagnostics file="...">...</diagnostics>` to the returned `ToolOutput`.

use std::sync::Arc;

use crate::{
    permission::Permission,
    post_edit_hook::{
        FileDiagnostic, LspDiagnosticsTool, MAX_DIAGNOSTIC_PROJECT_FILES, PostEditOutcome,
        PostEditPipeline, render_diagnostics_xml,
    },
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::fs::{ApplyPatchArgs, FsSandbox},
};

/// [`ApplyPatchTool`] wired with [`PostEditPipeline`] (`L130.A.1`).
#[derive(Debug, Clone)]
pub struct ApplyPatchTool {
    inner: crate::tools::fs::patch::ApplyPatchTool,
    sandbox: FsSandbox,
    pipeline: PostEditPipeline,
}

impl ApplyPatchTool {
    /// Creates a new [`ApplyPatchTool`] bound to `sandbox` with an active [`PostEditPipeline`].
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let pipeline = PostEditPipeline::new(sandbox.clone());
        Self {
            inner: crate::tools::fs::patch::ApplyPatchTool::new(sandbox.clone()),
            sandbox,
            pipeline,
        }
    }

    /// Creates a new [`ApplyPatchTool`] with an explicit [`PostEditPipeline`].
    #[must_use]
    pub fn with_pipeline(sandbox: FsSandbox, pipeline: PostEditPipeline) -> Self {
        Self {
            inner: crate::tools::fs::patch::ApplyPatchTool::new(sandbox.clone()),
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
}

crate::impl_stateful_llm_tool!(
    ApplyPatchTool,
    ApplyPatchArgs,
    crate::names::TOOL_NAME_APPLY_PATCH,
    "Apply a unified diff patch within the sandbox root and run the post-edit formatter and LSP diagnostics pipeline."
);

impl Tool for ApplyPatchTool {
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
        let mut base_val = self.inner.execute_sync(args)?;

        let mut target_paths: Vec<String> = Vec::new();
        if let Some(files_arr) = base_val.get("files").and_then(serde_json::Value::as_array) {
            for entry in files_arr {
                let op = entry
                    .get("operation")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("modify");
                if op != "delete"
                    && let Some(p) = entry.get("path").and_then(serde_json::Value::as_str)
                    && !p.is_empty()
                {
                    target_paths.push(p.to_owned());
                }
            }
        }
        if target_paths.is_empty()
            && let Some(primary) = base_val.get("path").and_then(serde_json::Value::as_str)
            && !primary.is_empty()
        {
            target_paths.push(primary.to_owned());
        }

        let mut all_diagnostics: Vec<FileDiagnostic> = Vec::new();
        let mut primary_outcome: Option<PostEditOutcome> = None;
        let mut per_file_shas: Vec<(String, String)> = Vec::new();

        for (idx, raw_path) in target_paths.iter().enumerate() {
            match self.sandbox.resolve_write_path(self.name(), raw_path) {
                Ok(resolved) if resolved.exists() => {
                    match self
                        .pipeline
                        .execute_post_edit(raw_path, &resolved, self.name().as_str())
                    {
                        Ok(outcome) => {
                            per_file_shas
                                .push((raw_path.clone(), outcome.format.updated_sha256.clone()));
                            if idx < MAX_DIAGNOSTIC_PROJECT_FILES {
                                all_diagnostics.extend(outcome.diagnostics.iter().cloned());
                            }
                            if primary_outcome.is_none() {
                                primary_outcome = Some(outcome);
                            }
                        }
                        Err(err) => {
                            tracing::debug!(error = %err, path = %raw_path, "post-edit pipeline skipped for patched file");
                        }
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(error = %err, path = %raw_path, "skipping post-edit pipeline for unresolvable patch path");
                }
            }
        }

        if let Some(files_arr) = base_val
            .get_mut("files")
            .and_then(serde_json::Value::as_array_mut)
        {
            for entry in files_arr {
                if let Some(entry_obj) = entry.as_object_mut()
                    && let Some(p) = entry_obj
                        .get("path")
                        .and_then(serde_json::Value::as_str)
                        .map(ToOwned::to_owned)
                    && let Some((_, sha)) = per_file_shas.iter().find(|(fp, _)| *fp == p)
                {
                    entry_obj.insert(
                        "after_sha256".to_owned(),
                        serde_json::Value::String(sha.clone()),
                    );
                }
            }
        }

        if let Some(mut first_outcome) = primary_outcome {
            first_outcome.diagnostics = all_diagnostics;
            first_outcome.diagnostics_xml = render_diagnostics_xml(&first_outcome.diagnostics);
            base_val = self.pipeline.augment_tool_output(base_val, &first_outcome);
        }

        Ok(base_val)
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let res = self.execute_sync(args);
        Box::pin(std::future::ready(res))
    }
}

impl crate::tools::fs::patch::ApplyPatchTool {
    /// Executes `apply_patch` and runs [`PostEditPipeline`] on all patched files (`L130.A.1`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if applying the patch or running the post-edit pipeline fails.
    pub fn execute_with_pipeline(
        &self,
        args: &serde_json::Value,
        pipeline: &PostEditPipeline,
    ) -> Result<serde_json::Value, ToolError> {
        let hooked = ApplyPatchTool::with_pipeline(pipeline.sandbox_clone(), pipeline.clone());
        hooked.execute_sync(args)
    }
}
