//! `PostEditPipeline`-hooked `WriteFileTool` (`file_write` / `write_file`, `L130.A.1`).
//!
//! Wraps [`crate::tools::fs::write::FileWriteTool`] so that every file write automatically:
//! 1. Executes the configured language formatter (`rustfmt`, `dart format`, `prettier`,
//!    `ruff format`, `gofmt`, `clang-format`, or custom formatter).
//! 2. Synchronizes [`crate::tools::fs::FileAccessLedger`] with the post-format SHA-256.
//! 3. Queries [`crate::hardening::post_edit_hook::LspDiagnosticsTool`] and appends
//!    `<diagnostics file="...">...</diagnostics>` when diagnostics exist.

use std::sync::Arc;

use crate::{
    permission::Permission,
    post_edit_hook::{LspDiagnosticsTool, PostEditPipeline},
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
    tools::fs::{FileWriteArgs, FsSandbox},
};

/// Wire name alias for `write_file` (`L130.A.1`).
pub const TOOL_NAME_WRITE_FILE: &str = "write_file";

/// [`WriteFileTool`] (`file_write` / `write_file`) wired with [`PostEditPipeline`] (`L130.A.1`).
#[derive(Debug, Clone)]
pub struct WriteFileTool {
    inner: crate::tools::fs::write::FileWriteTool,
    spec_override: Option<ToolSpec>,
    sandbox: FsSandbox,
    pipeline: PostEditPipeline,
}

/// Type alias so callers importing either `WriteFileTool` or `FileWriteTool` get the hooked tool.
pub type FileWriteTool = WriteFileTool;

impl WriteFileTool {
    /// Creates a new [`WriteFileTool`] registered under the canonical wire name `"file_write"`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let pipeline = PostEditPipeline::new(sandbox.clone());
        Self {
            inner: crate::tools::fs::write::FileWriteTool::new(sandbox.clone()),
            spec_override: None,
            sandbox,
            pipeline,
        }
    }

    /// Creates a new [`WriteFileTool`] registered under the wire name `"write_file"` (`L130.A.1`).
    /// Creates a new [`WriteFileTool`] registered under `"write_file"` with an explicit [`PostEditPipeline`].
    #[must_use]
    pub fn new_write_file_alias_with_pipeline(
        sandbox: FsSandbox,
        pipeline: PostEditPipeline,
    ) -> Self {
        let mut s = Self::new_write_file_alias(sandbox);
        s.pipeline = pipeline;
        s
    }

    /// Creates a new [`WriteFileTool`] registered under the wire name `"write_file"` (`L130.A.1`).
    #[must_use]
    pub fn new_write_file_alias(sandbox: FsSandbox) -> Self {
        let inner = crate::tools::fs::write::FileWriteTool::new(sandbox.clone());
        let spec_override = Some(ToolSpec::for_rust_tool::<WriteFileAliasTool>(
            crate::prompts::render_tool_write_file_description(),
        ));
        let pipeline = PostEditPipeline::new(sandbox.clone());
        Self {
            inner,
            spec_override,
            sandbox,
            pipeline,
        }
    }

    /// Creates a new [`WriteFileTool`] registered under the wire name `"fs_write"`.
    #[must_use]
    pub fn new_fs_alias(sandbox: FsSandbox) -> Self {
        let pipeline = PostEditPipeline::new(sandbox.clone());
        Self {
            inner: crate::tools::fs::write::FileWriteTool::new_fs_write(sandbox.clone()),
            spec_override: None,
            sandbox,
            pipeline,
        }
    }

    /// Creates a new [`WriteFileTool`] with an explicit [`PostEditPipeline`].
    #[must_use]
    pub fn with_pipeline(sandbox: FsSandbox, pipeline: PostEditPipeline) -> Self {
        Self {
            inner: crate::tools::fs::write::FileWriteTool::new(sandbox.clone()),
            spec_override: None,
            sandbox,
            pipeline,
        }
    }

    /// Returns a reference to the underlying [`FsSandbox`].
    #[must_use]
    pub const fn sandbox(&self) -> &FsSandbox {
        &self.sandbox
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
    WriteFileTool,
    FileWriteArgs,
    crate::names::TOOL_NAME_FILE_WRITE,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_file_write_description
);

impl Tool for WriteFileTool {
    fn spec(&self) -> &ToolSpec {
        self.spec_override
            .as_ref()
            .unwrap_or_else(|| self.inner.spec())
    }

    fn permission(&self) -> Permission {
        Permission::WriteLocal
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(&self.inner)
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let base_val = self.inner.execute_sync(args)?;
        let raw_path = args
            .get("path")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let resolved_path = self.sandbox.resolve_write_path(self.name(), raw_path)?;
        let post_outcome =
            self.pipeline
                .execute_post_edit(raw_path, &resolved_path, self.name().as_str())?;
        Ok(self.pipeline.augment_tool_output(base_val, &post_outcome))
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        let res = self.execute_sync(args);
        Box::pin(std::future::ready(res))
    }
}

impl crate::tools::fs::write::FileWriteTool {
    /// Executes `file_write` and runs [`PostEditPipeline`] on the written file (`L130.A.1`).
    ///
    /// # Errors
    /// Returns [`ToolError`] if writing or running the post-edit pipeline fails.
    pub fn execute_with_pipeline(
        &self,
        args: &serde_json::Value,
        pipeline: &PostEditPipeline,
    ) -> Result<serde_json::Value, ToolError> {
        let hooked = WriteFileTool::with_pipeline(self.sandbox().clone(), pipeline.clone());
        hooked.execute_sync(args)
    }
}

/// Distinct `write_file` wrapper so `llm_tool::ToolRegistry` registers `"write_file"` (`L130.A.1`).
#[derive(Debug, Clone)]
pub struct WriteFileAliasTool(pub WriteFileTool);

impl WriteFileAliasTool {
    /// Creates a new `WriteFileAliasTool` (`"write_file"`).
    #[must_use]
    pub fn new(sandbox: FsSandbox, pipeline: PostEditPipeline) -> Self {
        Self(WriteFileTool::new_write_file_alias_with_pipeline(
            sandbox, pipeline,
        ))
    }
}

impl Tool for WriteFileAliasTool {
    fn spec(&self) -> &ToolSpec {
        self.0.spec()
    }
    fn permission(&self) -> Permission {
        self.0.permission()
    }
    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        self.0.tool_provenance()
    }
    fn output_sanitization(&self) -> llm_tool::OutputSanitization {
        self.0.output_sanitization()
    }
    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        self.0.replayed_provenance(output)
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.0.as_any()
    }
    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.0.execute_sync(args)
    }
    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        self.0.execute(args)
    }
}

crate::impl_stateful_llm_tool!(
    WriteFileAliasTool,
    FileWriteArgs,
    TOOL_NAME_WRITE_FILE,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_write_file_description
);
