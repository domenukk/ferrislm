#![forbid(unsafe_code)]
//! First-party `read_skill` tool (`L105.A.1`) for loading full `SKILL.md` instructions
//! and `allowed_tools` from the Rust [`crate::skills::SkillLoader`] SSOT.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    skills::SkillLoader,
    tool::{Tool, ToolError, ToolSpec},
};

/// Strongly typed arguments for the `read_skill` tool (`L105.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReadSkillArgs {
    /// Name of the skill to load (e.g., `"code_review"`, `"tdd_red_green"`, `"verification_gate"`, or a workspace/MCP skill name).
    pub name: String,
    /// Optional raw argument string expanded into `$ARGUMENTS` / `$1..$9` placeholders inside `SKILL.md`.
    #[serde(default)]
    pub arguments: Option<String>,
}

/// Strongly typed result returned by the `read_skill` tool (`L105.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadSkillResult {
    /// Canonical name of the loaded skill.
    pub name: String,
    /// Origin of the skill (`built-in`, `.ferrislm/skills/`, `.agents/skills/`, `.claude/skills/`, `plugin`, `mcp`).
    pub source: String,
    /// Summary description from frontmatter.
    pub description: String,
    /// Tools permitted when executing this skill.
    pub allowed_tools: Vec<String>,
    /// Full markdown instruction body (`SKILL.md`).
    pub instructions: String,
    /// Updated invocation count recorded in the Rust `SkillLoader`.
    pub invocation_count: u32,
    /// Execution context declared in frontmatter (`inline` or `fork`).
    #[serde(default)]
    pub execution_context: crate::skills::SkillExecutionContext,
    /// Optional delegated agent profile declared in frontmatter (`agent:`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delegated_agent: Option<String>,
    /// Optional reasoning effort override declared in frontmatter (`effort:`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<flm_config::ReasoningEffortLevel>,
}

/// Built-in tool that loads full skill instructions on demand from [`SkillLoader`] (`L105.A.1`).
#[derive(Debug, Clone)]
pub struct ReadSkillTool {
    spec: ToolSpec,
    skill_loader: Arc<RwLock<SkillLoader>>,
    workspace_root: PathBuf,
    group_state: Option<crate::tools::SharedToolGroupState>,
    consents: Option<Arc<RwLock<HashMap<String, crate::skills::ConsentRecord>>>>,
}

impl ReadSkillTool {
    /// Creates a new [`ReadSkillTool`] sharing an existing `Arc<RwLock<SkillLoader>>` SSOT (`L105.A.1`).
    #[must_use]
    pub fn new(skill_loader: Arc<RwLock<SkillLoader>>) -> Self {
        Self::from_shared_loader(skill_loader, PathBuf::from("."))
    }

    /// Creates a new [`ReadSkillTool`] backed by a fresh [`SkillLoader`] rooted at `workspace_root`.
    #[must_use]
    pub fn with_workspace_root(workspace_root: impl AsRef<Path>) -> Self {
        let root = workspace_root.as_ref().to_path_buf();
        let mut loader = SkillLoader::new(root.to_string_lossy().into_owned());
        let discovered = loader.discover_workspace_skills(&root);
        drop(discovered);
        Self::from_shared_loader(Arc::new(RwLock::new(loader)), root)
    }

    /// Creates a new [`ReadSkillTool`] sharing an existing `Arc<RwLock<SkillLoader>>` SSOT (`L105.A.1`).
    #[must_use]
    pub fn from_shared_loader(
        skill_loader: Arc<RwLock<SkillLoader>>,
        workspace_root: PathBuf,
    ) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::tool_prompts::render_tool_read_skill_description(),
        );
        Self {
            spec,
            skill_loader,
            workspace_root,
            group_state: None,
            consents: None,
        }
    }

    /// Attaches shared verified skill SHA-256 consent records (`L79.A.2`).
    #[must_use]
    pub fn with_consents(
        mut self,
        consents: Arc<RwLock<HashMap<String, crate::skills::ConsentRecord>>>,
    ) -> Self {
        self.consents = Some(consents);
        self
    }

    /// Attaches a [`crate::tools::SharedToolGroupState`] so `read_skill` can dynamically activate
    /// lazy [`crate::catalog::ToolGroup`]s and filter `allowed_tools` / rendered schemas to UI/CLI-enabled tools.
    #[must_use]
    pub fn with_group_state(mut self, group_state: crate::tools::SharedToolGroupState) -> Self {
        self.group_state = Some(group_state);
        self
    }
}

crate::impl_rust_tool_for!(
    ReadSkillTool,
    ReadSkillArgs,
    crate::names::TOOL_NAME_READ_SKILL,
    "Load full markdown instructions and allowed tools for a named skill.",
    crate::tool_prompts::render_tool_read_skill_description
);

impl Default for ReadSkillTool {
    fn default() -> Self {
        let cwd = std::env::current_dir()
            .unwrap_or_else(|_err| flm_config::security::resolve_writable_temp_dir());
        Self::with_workspace_root(cwd)
    }
}

impl Tool for ReadSkillTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn tool_provenance(&self) -> llm_tool::ToolProvenance {
        llm_tool::ToolProvenance::WorkspaceLocal
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn on_catalog_updated(&self, snapshot: &crate::catalog::ToolCatalogSnapshot) {
        if let Some(ref state) = self.group_state {
            state.update_snapshot(snapshot.clone());
        }
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed = ReadSkillArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
            name: self.name().clone(),
            reason: format!("missing required 'name' string argument: {err}"),
        })?;
        let trimmed = parsed.name.trim();
        if !SkillLoader::is_valid_skill_lookup_name(trimmed) {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::ReadLocal,
                reason: format!(
                    "skill name '{trimmed}' rejected: path traversal, separators, and unsafe characters are prohibited"
                ),
            });
        }
        let mut loader = self
            .skill_loader
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let consents = match self.consents.as_ref() {
            Some(lock) => lock
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone(),
            None => HashMap::new(),
        };
        let raw_args = parsed.arguments.as_deref().unwrap_or("");
        let (fm, source, rendered, invocation_count) = loader
            .read_skill_instructions_with_args(
                &self.workspace_root,
                trimmed,
                raw_args,
                &consents,
                crate::skills::SkillPreprocessPolicy {
                    allow_shell_injection: false,
                },
            )
            .map_err(|message| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message,
            })?;
        drop(loader);
        if fm.options.disable_model_invocation {
            return Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::ReadLocal,
                reason: format!(
                    "skill '{trimmed}' has `disable_model_invocation: true` and must be invoked explicitly by the user via `/{trimmed}`"
                ),
            });
        }
        let mut meta = fm.to_skill_metadata();
        let mut instructions = rendered.body;

        if let Some(ref state) = self.group_state {
            let snap = state.snapshot();
            let had_declared_tools = !meta.allowed_tools.is_empty();
            if !snap.specs().is_empty() {
                meta.allowed_tools.retain(|t| snap.is_tool_enabled(t));
            }
            if had_declared_tools && meta.allowed_tools.is_empty() {
                return Err(ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::ReadLocal,
                    reason: format!(
                        "skill '{trimmed}' is disabled because all of its required tools are disabled in UI/CLI configuration"
                    ),
                });
            }

            if let Some(grp) = crate::skill_categories::tool_group_for_skill_name(trimmed) {
                state.enable_group(grp);
                let (group_allowed_tools, group_body) =
                    crate::skill_categories::render_tool_group_skill_instructions(grp, &snap);
                if group_allowed_tools.is_empty() {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::ReadLocal,
                        reason: format!(
                            "tool category skill '{trimmed}' has no enabled tools in the active UI/CLI configuration"
                        ),
                    });
                }
                meta.allowed_tools = group_allowed_tools;
                instructions = group_body;
            } else {
                for tool_name in &meta.allowed_tools {
                    let grp = crate::catalog::ToolGroup::for_tool_name(tool_name);
                    state.enable_group(grp);
                }
            }
        }

        let result = ReadSkillResult {
            name: meta.name,
            source: source.to_string(),
            description: meta.description,
            allowed_tools: meta.allowed_tools,
            instructions,
            invocation_count,
            execution_context: fm.options.context,
            delegated_agent: fm.options.agent,
            effort: fm.options.effort,
        };
        serde_json::to_value(&result).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing read_skill result: {err}"),
        })
    }
}
