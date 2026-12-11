//! Sandboxed directory listing tool (`ListDirTool`).

use super::{
    DEFAULT_MAX_TRAVERSAL_ENTRIES, Deserialize, FileReadTool, FileWriteArgs, FileWriteTool,
    FsSandbox, ListDirArgs, ListDirEntry, ListDirResult, Path, Permission, SearchFilesTool, Tool,
    ToolError, ToolSpec, fs,
};

/// Tool for listing directory contents within the sandbox root.
/// Sandboxed directory listing tool (`ListDirTool`).
#[derive(Debug, Clone)]
pub struct ListDirTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
    execution_control: crate::execution_control::ExecutionControlHandle,
    max_traversal_entries: usize,
}

impl ListDirTool {
    /// Creates a new `ListDirTool` with the given sandbox.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_list_dir_description());

        Self {
            spec,
            sandbox,
            execution_control: crate::execution_control::ExecutionControlHandle::default(),
            max_traversal_entries: DEFAULT_MAX_TRAVERSAL_ENTRIES,
        }
    }

    /// Attaches a shared [`crate::execution_control::ExecutionControlHandle`] so long recursive
    /// directory walks can be paused or cancelled mid-traversal.
    #[must_use]
    pub fn with_execution_control(
        mut self,
        control: crate::execution_control::ExecutionControlHandle,
    ) -> Self {
        self.execution_control = control;
        self
    }

    /// Configures the maximum number of directory entries returned during traversal.
    #[must_use]
    pub const fn with_max_traversal_entries(mut self, max_entries: usize) -> Self {
        self.max_traversal_entries = max_entries;
        self
    }

    fn collect_entries(
        &self,
        base_dir: &Path,
        recursive: bool,
        pattern: Option<&str>,
    ) -> Result<Vec<ListDirEntry>, ToolError> {
        let mut entries = Vec::new();
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(base_dir.to_path_buf());
        let pattern_lower = pattern.map(str::to_lowercase);

        while let Some(current_dir) = queue.pop_front() {
            if !self.execution_control.wait_while_paused_blocking() {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: "execution cancelled by user".to_owned(),
                });
            }

            let read_dir = match fs::read_dir(&current_dir) {
                Ok(rd) => rd,
                Err(err) => {
                    if current_dir == base_dir {
                        return Err(ToolError::ExecutionFailed {
                            name: self.name().clone(),
                            message: format!(
                                "failed to read directory '{}': {err}",
                                base_dir.display()
                            ),
                        });
                    }
                    continue;
                }
            };

            for entry_res in read_dir {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        tracing::debug!(error = %err, "Failed reading directory entry in list_dir");
                        continue;
                    }
                };
                if !self.execution_control.wait_while_paused_blocking() {
                    return Err(ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: "execution cancelled by user".to_owned(),
                    });
                }

                let full_path = entry.path();
                let raw_rel_name = match full_path.strip_prefix(base_dir) {
                    Ok(p) => p.to_string_lossy().replace('\\', "/"),
                    Err(err) => {
                        tracing::trace!(%err, "strip_prefix on directory entry failed; using file_name");
                        entry.file_name().to_string_lossy().into_owned()
                    }
                };
                let rel_name = crate::hardening::neutralize_chatml_delimiters(&raw_rel_name)
                    .replace('\n', "\\n")
                    .replace('\r', "\\r")
                    .replace('\0', "\\0");
                let file_type = match entry.file_type() {
                    Ok(ft) => Some(ft),
                    Err(err) => {
                        tracing::debug!(error = %err, name = %rel_name, "Failed to read entry file type");
                        None
                    }
                };
                let is_dir = file_type.as_ref().is_some_and(fs::FileType::is_dir);
                let is_file = file_type.as_ref().is_some_and(fs::FileType::is_file);
                let is_symlink = file_type.as_ref().is_some_and(fs::FileType::is_symlink);

                let file_name = entry.file_name();
                let file_name_str = file_name.to_string_lossy();
                if recursive
                    && is_dir
                    && flm_box::IGNORED_WALK_DIRS.contains(&file_name_str.as_ref())
                {
                    continue;
                }

                if recursive && is_dir && !is_symlink {
                    queue.push_back(full_path);
                }

                if let Some(ref pat) = pattern_lower {
                    let clean_pat = pat.trim_matches('*');
                    if !clean_pat.is_empty() && !rel_name.to_lowercase().contains(clean_pat) {
                        continue;
                    }
                }

                let size = match entry.metadata() {
                    Ok(m) => m.len(),
                    Err(err) => {
                        tracing::debug!(error = %err, name = %rel_name, "Failed to read entry metadata");
                        0
                    }
                };

                entries.push(ListDirEntry {
                    name: rel_name,
                    is_dir,
                    is_file,
                    is_symlink,
                    size_bytes: size,
                });

                if entries.len() >= self.max_traversal_entries {
                    break;
                }
            }

            if entries.len() >= self.max_traversal_entries {
                break;
            }
        }

        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entries)
    }
}

crate::impl_rust_tool_for!(
    FileWriteTool,
    FileWriteArgs,
    crate::names::TOOL_NAME_FILE_WRITE,
    "Write or append file contents within the sandbox root.",
    crate::prompts::render_tool_file_write_description
);

crate::impl_rust_tool_for!(
    ListDirTool,
    ListDirArgs,
    crate::names::TOOL_NAME_LIST_DIR,
    "List directory entries within the sandbox root.",
    crate::prompts::render_tool_list_dir_description
);

impl Tool for ListDirTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args = ListDirArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("invalid list_dir arguments: {err}"),
        })?;
        let raw_path = parsed_args.path.as_deref().unwrap_or(".");
        let normalized_dir = raw_path.trim_start_matches("./").trim_end_matches('/');

        if normalized_dir == ".ferrislm"
            && let Some(engine) = self.sandbox.hot_reload_engine()
        {
            if !engine.is_agent_edit_enabled() {
                return Err(ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::ReadLocal,
                    reason: "access to virtual directory '.ferrislm' is disabled ([tools].allow_agent_config_edit = false)".to_owned(),
                });
            }
            let entries = vec![
                ListDirEntry {
                    name: "agent.toml".to_owned(),
                    is_dir: false,
                    is_file: true,
                    is_symlink: false,
                    size_bytes: engine.active_toml().len() as u64,
                },
                ListDirEntry {
                    name: "mcp.json".to_owned(),
                    is_dir: false,
                    is_file: true,
                    is_symlink: false,
                    size_bytes: engine.active_mcp_json().len() as u64,
                },
            ];
            let res = ListDirResult {
                path: raw_path,
                count: entries.len(),
                entries,
            };
            return serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing virtual list dir result: {err}"),
            });
        }

        let resolved_path = self.sandbox.resolve_path(self.name(), raw_path)?;

        if !resolved_path.exists() {
            return Err(ToolError::NotFound {
                name: self.name().clone(),
                detail: format!("directory '{raw_path}' does not exist"),
            });
        }

        if !resolved_path.is_dir() {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("path '{raw_path}' is not a directory"),
            });
        }

        let mut entries = self.collect_entries(
            &resolved_path,
            parsed_args.recursive,
            parsed_args.pattern.as_deref(),
        )?;

        if (normalized_dir.is_empty() || normalized_dir == ".")
            && let Some(engine) = self.sandbox.hot_reload_engine()
            && engine.is_agent_edit_enabled()
            && !entries.iter().any(|e| e.name == ".ferrislm")
        {
            entries.push(ListDirEntry {
                name: ".ferrislm".to_owned(),
                is_dir: true,
                is_file: false,
                is_symlink: false,
                size_bytes: 0,
            });
            entries.sort_by(|a, b| a.name.cmp(&b.name));
        }

        let res = ListDirResult {
            path: raw_path,
            count: entries.len(),
            entries,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing list dir result: {err}"),
        })
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> crate::tool::ToolFuture<'a> {
        Box::pin(async move {
            if !self.execution_control.wait_while_paused().await {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: "execution cancelled by user".to_owned(),
                });
            }
            self.execute_sync(args)
        })
    }
}

/// Type alias for [`FileReadTool`] under the `fs_read` moniker (`L73.A.1`).
pub type FsReadTool = FileReadTool;
/// Type alias for [`FileWriteTool`] under the `fs_write` moniker (`L73.A.1`).
pub type FsWriteTool = FileWriteTool;

/// Distinct `read_file` wrapper around [`FileReadTool`] so `llm_tool::ToolRegistry` registers `"read_file"`.
#[derive(Debug, Clone)]
pub struct ReadFileTool(pub FileReadTool);

impl ReadFileTool {
    /// Creates a new `ReadFileTool` (`"read_file"`).
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        Self(FileReadTool::new_read_file(sandbox))
    }
}

impl Tool for ReadFileTool {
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
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.0.as_any()
    }
    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        self.0.replayed_provenance(output)
    }
    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.0.execute_sync(args)
    }
    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> crate::tool::ToolFuture<'a> {
        self.0.execute(args)
    }
}

crate::impl_rust_tool_for!(
    ReadFileTool,
    crate::names::TOOL_NAME_READ_FILE,
    super::FileReadArgs,
    crate::prompts::render_tool_read_file_description()
);

/// Distinct `grep` wrapper around [`SearchFilesTool`] so `llm_tool::ToolRegistry` registers `"grep"`.
#[derive(Debug, Clone)]
pub struct GrepTool(pub SearchFilesTool);

impl GrepTool {
    /// Creates a new `GrepTool` (`"grep"`).
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        Self(SearchFilesTool::new_grep(sandbox))
    }
}

impl Tool for GrepTool {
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
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.0.as_any()
    }
    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        self.0.replayed_provenance(output)
    }
    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.0.execute_sync(args)
    }
    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> crate::tool::ToolFuture<'a> {
        self.0.execute(args)
    }
}

crate::impl_rust_tool_for!(
    GrepTool,
    crate::names::TOOL_NAME_GREP,
    super::SearchFilesArgs,
    crate::prompts::render_tool_grep_description()
);

/// Distinct `glob` wrapper around [`super::FindFilesTool`] so `llm_tool::ToolRegistry` registers `"glob"`.
#[derive(Debug, Clone)]
pub struct GlobTool(pub super::FindFilesTool);

impl GlobTool {
    /// Creates a new `GlobTool` (`"glob"`).
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        Self(super::FindFilesTool::new_glob(sandbox))
    }
}

impl Tool for GlobTool {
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
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        self.0.as_any()
    }
    fn replayed_provenance(
        &self,
        output: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        self.0.replayed_provenance(output)
    }
    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.0.execute_sync(args)
    }
    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> crate::tool::ToolFuture<'a> {
        self.0.execute(args)
    }
}

crate::impl_rust_tool_for!(
    GlobTool,
    crate::names::TOOL_NAME_GLOB,
    super::FindFilesArgs,
    crate::prompts::render_tool_glob_description()
);
