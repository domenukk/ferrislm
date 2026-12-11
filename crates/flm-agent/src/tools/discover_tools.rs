//! Group-based tool discovery and dynamic activation (`discover_tools`, `#[llm_tool]`, `L98.E.1`).
//!
//! Enables models to browse available tools organized by semantic [`ToolGroup`] categories
//! (`core`, `filesystem`, `search`, `vcs`, `shell_and_terminal`, `python`, `web_and_network`,
//! `memory_and_history`, `subagents_and_tasks`, `device_and_mobile`, `config_and_introspection`, `mcp`),
//! inspect full JSON Schemas on demand, search tools by keyword, and activate/deactivate tool groups
//! without unconditionally stuffing every tool schema into the initial context window.

#![forbid(unsafe_code)]

use std::{
    collections::HashSet,
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::{
    catalog::{ToolCatalogSnapshot, ToolGroup, ToolGroupSummary},
    host_capabilities::HostCapabilities,
    names::TOOL_NAME_DISCOVER_TOOLS,
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Action performed by [`DiscoverToolsTool`].
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DiscoverToolsAction {
    /// List all semantic tool groups with descriptions, counts, and tool names (default).
    #[default]
    ListGroups,
    /// Return full JSON parameter schemas and descriptions for all tools in `group`.
    InspectGroup,
    /// Return full JSON parameter schema and usage documentation for a specific tool (`query`).
    InspectTool,
    /// Search tools across all groups by keyword (`query`).
    Search,
    /// Dynamically enable all tools in `group` for the current session.
    EnableGroup,
    /// Dynamically disable all tools in `group` for the current session.
    DisableGroup,
}

/// Strongly-typed arguments for `discover_tools` (`#[llm_tool]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DiscoverToolsArgs {
    /// Discovery or activation action (`"list_groups"`, `"inspect_group"`, `"inspect_tool"`, `"search"`, `"enable_group"`, `"disable_group"`).
    #[serde(default)]
    pub action: Option<DiscoverToolsAction>,
    /// Target [`ToolGroup`] when `action` is `"inspect_group"`, `"enable_group"`, or `"disable_group"`.
    #[serde(default)]
    pub group: Option<ToolGroup>,
    /// Tool name, group alias, or search keyword when `action` is `"inspect_tool"` or `"search"`.
    #[serde(default)]
    pub query: Option<String>,
}

/// Detailed schema entry for a single discovered tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredToolSchema {
    /// Wire name of the tool.
    pub name: String,
    /// Semantic group this tool belongs to.
    pub group: ToolGroup,
    /// Whether this tool is currently enabled.
    pub enabled: bool,
    /// Concise tool description.
    pub description: String,
    /// JSON Schema for the tool's parameters.
    pub parameters: serde_json::Value,
}

/// Result returned by `discover_tools`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoverToolsResult {
    /// Action that was executed.
    pub action: DiscoverToolsAction,
    /// Group summaries (populated for `list_groups`, `enable_group`, `disable_group`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<ToolGroupSummary>,
    /// Detailed tool schemas (populated for `inspect_group`, `inspect_tool`, `search`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<DiscoveredToolSchema>,
    /// Human-readable status message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Shared handle recording dynamic group activation/deactivation requests from `discover_tools`.
#[derive(Debug, Clone)]
pub struct SharedToolGroupState {
    snapshot: Arc<RwLock<ToolCatalogSnapshot>>,
    enabled_groups_override: Arc<RwLock<HashSet<ToolGroup>>>,
    disabled_groups_override: Arc<RwLock<HashSet<ToolGroup>>>,
}

impl Default for SharedToolGroupState {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedToolGroupState {
    /// Creates a new [`SharedToolGroupState`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            snapshot: Arc::new(RwLock::new(ToolCatalogSnapshot::new(
                Vec::new(),
                HashSet::new(),
                HostCapabilities::desktop(),
                None,
            ))),
            enabled_groups_override: Arc::new(RwLock::new(HashSet::new())),
            disabled_groups_override: Arc::new(RwLock::new(HashSet::new())),
        }
    }

    /// Updates the cached [`ToolCatalogSnapshot`].
    pub fn update_snapshot(&self, snapshot: ToolCatalogSnapshot) {
        let mut guard = match self.snapshot.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = snapshot;
    }

    /// Reads the current [`ToolCatalogSnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> ToolCatalogSnapshot {
        match self.snapshot.read() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Marks `group` as dynamically enabled.
    pub fn enable_group(&self, group: ToolGroup) {
        match self.disabled_groups_override.write() {
            Ok(mut dis) => {
                dis.remove(&group);
            }
            Err(poisoned) => {
                poisoned.into_inner().remove(&group);
            }
        }
        match self.enabled_groups_override.write() {
            Ok(mut en) => {
                en.insert(group);
            }
            Err(poisoned) => {
                poisoned.into_inner().insert(group);
            }
        }
    }

    /// Marks `group` as dynamically disabled (except `ToolGroup::Core` which remains enabled).
    pub fn disable_group(&self, group: ToolGroup) {
        if group == ToolGroup::Core {
            return;
        }
        match self.enabled_groups_override.write() {
            Ok(mut en) => {
                en.remove(&group);
            }
            Err(poisoned) => {
                poisoned.into_inner().remove(&group);
            }
        }
        match self.disabled_groups_override.write() {
            Ok(mut dis) => {
                dis.insert(group);
            }
            Err(poisoned) => {
                poisoned.into_inner().insert(group);
            }
        }
    }

    /// Returns `Some(true)` if `group` was dynamically enabled, `Some(false)` if dynamically disabled, or `None`.
    #[must_use]
    pub fn group_override(&self, group: ToolGroup) -> Option<bool> {
        let is_disabled = match self.disabled_groups_override.read() {
            Ok(dis) => dis.contains(&group),
            Err(poisoned) => poisoned.into_inner().contains(&group),
        };
        if is_disabled {
            return Some(false);
        }
        let is_enabled = match self.enabled_groups_override.read() {
            Ok(en) => en.contains(&group),
            Err(poisoned) => poisoned.into_inner().contains(&group),
        };
        if is_enabled {
            return Some(true);
        }
        None
    }

    /// Returns `true` if `group` is loaded in the active prompt (`ToolGroup::Core` or dynamically enabled).
    #[must_use]
    pub fn is_group_loaded_in_prompt(&self, group: ToolGroup) -> bool {
        group == ToolGroup::Core || self.group_override(group) == Some(true)
    }
}

/// First-class `#[llm_tool]` for discovering tools by [`ToolGroup`], inspecting JSON Schemas,
/// and dynamically enabling/disabling tool groups (`discover_tools`, `Permission::Pure`).
#[derive(Debug, Clone)]
pub struct DiscoverToolsTool {
    spec: ToolSpec,
    state: SharedToolGroupState,
}

impl Default for DiscoverToolsTool {
    fn default() -> Self {
        Self::new(SharedToolGroupState::new())
    }
}

impl DiscoverToolsTool {
    /// Creates a new `DiscoverToolsTool` backed by `state`.
    #[must_use]
    pub fn new(state: SharedToolGroupState) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            &crate::prompts::render_tool_discover_tools_description(),
        )
        .with_idempotent(true);
        Self { spec, state }
    }

    /// Returns the shared [`SharedToolGroupState`].
    #[must_use]
    pub const fn state(&self) -> &SharedToolGroupState {
        &self.state
    }
}

crate::impl_stateful_llm_tool!(
    DiscoverToolsTool,
    DiscoverToolsArgs,
    TOOL_NAME_DISCOVER_TOOLS,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_discover_tools_description
);

impl Tool for DiscoverToolsTool {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn on_catalog_updated(&self, snapshot: &ToolCatalogSnapshot) {
        self.state.update_snapshot(snapshot.clone());
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: DiscoverToolsArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid discover_tools arguments: {err}"),
            })?;

        let snap = self.state.snapshot();
        let action = parsed.action.unwrap_or_else(|| {
            if parsed.group.is_some() {
                DiscoverToolsAction::InspectGroup
            } else if parsed.query.is_some() {
                DiscoverToolsAction::Search
            } else {
                DiscoverToolsAction::ListGroups
            }
        });

        let resolved_group = parsed
            .group
            .or_else(|| parsed.query.as_deref().and_then(ToolGroup::from_alias));

        let res = match action {
            DiscoverToolsAction::ListGroups => DiscoverToolsResult {
                action,
                groups: snap.groups_summary(),
                tools: Vec::new(),
                message: Some(
                    "Use action=\"inspect_group\" with group=\"<name>\" to view full schemas, or action=\"enable_group\" to activate a group."
                        .to_owned(),
                ),
            },
            DiscoverToolsAction::InspectGroup => {
                let grp = resolved_group.ok_or_else(|| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: "missing `group` parameter for action=\"inspect_group\"".to_owned(),
                })?;
                let specs = snap.tools_in_group(grp);
                let tools: Vec<DiscoveredToolSchema> = specs
                    .into_iter()
                    .map(|s| DiscoveredToolSchema {
                        name: s.name.as_str().to_owned(),
                        group: grp,
                        enabled: self
                            .state
                            .group_override(grp)
                            .unwrap_or_else(|| snap.is_tool_enabled(s.name.as_str())),
                        description: s.description.clone(),
                        parameters: s.parameters.clone(),
                    })
                    .collect();
                DiscoverToolsResult {
                    action,
                    groups: Vec::new(),
                    tools,
                    message: Some(format!("Group '{}': {}", grp.as_str(), grp.description())),
                }
            }
            DiscoverToolsAction::InspectTool | DiscoverToolsAction::Search => {
                let q = parsed
                    .query
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("");
                let q_lower = q.to_ascii_lowercase();
                let mut tools = Vec::new();
                for s in snap.specs() {
                    let name_str = s.name.as_str();
                    let grp = ToolGroup::for_tool_name(name_str);
                    if q.is_empty()
                        || name_str.to_ascii_lowercase().contains(&q_lower)
                        || s.description.to_ascii_lowercase().contains(&q_lower)
                        || grp.as_str().contains(&q_lower)
                    {
                        tools.push(DiscoveredToolSchema {
                            name: name_str.to_owned(),
                            group: grp,
                            enabled: self
                                .state
                                .group_override(grp)
                                .unwrap_or_else(|| snap.is_tool_enabled(name_str)),
                            description: s.description.clone(),
                            parameters: s.parameters.clone(),
                        });
                    }
                }
                DiscoverToolsResult {
                    action,
                    groups: Vec::new(),
                    tools,
                    message: None,
                }
            }
            DiscoverToolsAction::EnableGroup => {
                let grp = resolved_group.ok_or_else(|| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: "missing `group` parameter for action=\"enable_group\"".to_owned(),
                })?;
                self.state.enable_group(grp);
                let specs = snap.tools_in_group(grp);
                let tools: Vec<DiscoveredToolSchema> = specs
                    .into_iter()
                    .map(|s| DiscoveredToolSchema {
                        name: s.name.as_str().to_owned(),
                        group: grp,
                        enabled: true,
                        description: s.description.clone(),
                        parameters: s.parameters.clone(),
                    })
                    .collect();
                DiscoverToolsResult {
                    action,
                    groups: Vec::new(),
                    tools,
                    message: Some(format!(
                        "Enabled tool group '{}' ({} tools active).",
                        grp.as_str(),
                        snap.tools_in_group(grp).len()
                    )),
                }
            }
            DiscoverToolsAction::DisableGroup => {
                let grp = resolved_group.ok_or_else(|| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: "missing `group` parameter for action=\"disable_group\"".to_owned(),
                })?;
                self.state.disable_group(grp);
                DiscoverToolsResult {
                    action,
                    groups: snap.groups_summary(),
                    tools: Vec::new(),
                    message: Some(format!("Disabled tool group '{}'.", grp.as_str())),
                }
            }
        };

        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing discover_tools result: {err}"),
        })
    }
}
