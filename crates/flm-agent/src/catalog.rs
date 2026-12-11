#![forbid(unsafe_code)]
//! Centralized tool catalog snapshot, introspection, and observer traits.
//!
//! Exposes [`ToolCatalogSnapshot`] and [`CatalogAwareTool`] to allow tools (such as
//! [`crate::tools::python::PythonTool`], routing agents, advisors, or subagent orchestrators)
//! to discover available tools, inspect JSON Schemas, format interactive help, and resolve
//! native MCP server tool namespaces.

use std::collections::{HashMap, HashSet};

use crate::{
    host_capabilities::HostCapabilities, sandbox::SharedWorkspaceContext, tool::ToolSpec,
    types::ToolName,
};

/// Information about a discovered MCP tool and its friendly call syntax.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct McpToolCatalogEntry {
    /// Identifier of the MCP server hosting this tool (e.g., `"weather_srv"`).
    pub server_id: String,
    /// Unprefixed tool name as exposed by the server (e.g., `"get_forecast"`).
    pub tool_name: String,
    /// Canonical registry name (e.g., `"mcp__weather_srv__get_forecast"`).
    pub canonical_name: String,
    /// Friendly dotted alias in Python (e.g., `"weather_srv.get_forecast"`).
    pub friendly_alias: String,
    /// Brief description from the MCP server.
    pub description: String,
}

/// Snapshot of the tool registry's current catalog, enablement state, and platform capabilities.
#[derive(Debug, Clone, Default)]
pub struct ToolCatalogSnapshot {
    specs: Vec<ToolSpec>,
    enabled_tools: HashSet<ToolName>,
    host_capabilities: HostCapabilities,
    workspace_context: Option<SharedWorkspaceContext>,
}

impl ToolCatalogSnapshot {
    /// Creates a new catalog snapshot from explicit components.
    #[must_use]
    pub const fn new(
        specs: Vec<ToolSpec>,
        enabled_tools: HashSet<ToolName>,
        host_capabilities: HostCapabilities,
        workspace_context: Option<SharedWorkspaceContext>,
    ) -> Self {
        Self {
            specs,
            enabled_tools,
            host_capabilities,
            workspace_context,
        }
    }

    /// Returns all tool specs in this snapshot.
    #[must_use]
    pub fn specs(&self) -> &[ToolSpec] {
        &self.specs
    }

    /// Returns the active host capabilities.
    #[must_use]
    pub const fn host_capabilities(&self) -> &HostCapabilities {
        &self.host_capabilities
    }

    /// Returns the active shared workspace context, if configured.
    #[must_use]
    pub const fn workspace_context(&self) -> Option<&SharedWorkspaceContext> {
        self.workspace_context.as_ref()
    }

    /// Returns `true` if `tool_name` is enabled in this snapshot.
    #[must_use]
    pub fn is_tool_enabled(&self, tool_name: &str) -> bool {
        self.enabled_tools.contains(&ToolName::new(tool_name))
    }

    /// Returns sorted list of all enabled tool names.
    #[must_use]
    pub fn tool_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .specs
            .iter()
            .map(|s| s.name.as_str().to_owned())
            .filter(|n| self.is_tool_enabled(n))
            .collect();
        names.sort();
        names
    }

    /// Finds a [`ToolSpec`] by exact canonical name, Python alias (`file_edit`, `read_file`, etc.),
    /// friendly MCP alias, or short name.
    #[must_use]
    pub fn find_spec(&self, query: &str) -> Option<&ToolSpec> {
        let raw_query = query.trim();
        let clean_query = raw_query.strip_prefix("tools.").unwrap_or(raw_query);
        for spec in &self.specs {
            if spec.name.as_str() == clean_query {
                return Some(spec);
            }
        }
        for &(alias_with_prefix, canonical) in
            crate::tools::python_bridge::PYTHON_TOOL_NAMESPACE_ALIASES
        {
            let short_alias = alias_with_prefix
                .strip_prefix("tools.")
                .unwrap_or(alias_with_prefix);
            if clean_query == short_alias {
                return self.specs.iter().find(|s| s.name.as_str() == canonical);
            }
        }
        for entry in self.mcp_tools() {
            if entry.friendly_alias == clean_query
                || entry.canonical_name == clean_query
                || entry.tool_name == clean_query
            {
                return self
                    .specs
                    .iter()
                    .find(|s| s.name.as_str() == entry.canonical_name);
            }
        }
        None
    }

    /// Discovers all MCP tools and decomposes them into server IDs, short names, and friendly aliases.
    #[must_use]
    pub fn mcp_tools(&self) -> Vec<McpToolCatalogEntry> {
        let mut entries = Vec::new();
        for spec in &self.specs {
            let name_str = spec.name.as_str();
            if let Some(rest) = name_str.strip_prefix(crate::mcp::MCP_CANONICAL_TOOL_PREFIX)
                && let Some((server_id, tool_name)) = rest.split_once("__")
            {
                entries.push(McpToolCatalogEntry {
                    server_id: server_id.to_owned(),
                    tool_name: tool_name.to_owned(),
                    canonical_name: name_str.to_owned(),
                    friendly_alias: format!("{server_id}.{tool_name}"),
                    description: spec.description.clone(),
                });
            }
        }
        entries.sort_by(|a, b| a.canonical_name.cmp(&b.canonical_name));
        entries
    }

    /// Formats concise interactive documentation for a given tool name or all tools.
    #[must_use]
    pub fn format_help(&self, query: &str) -> String {
        let trimmed = query.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") || trimmed == "*" {
            return self.format_full_index();
        }

        if let Some(spec) = self.find_spec(trimmed) {
            let mut out = format!("Tool: {}\n", spec.name.as_str());
            if let Some(mcp) = self
                .mcp_tools()
                .into_iter()
                .find(|m| m.canonical_name == spec.name.as_str())
            {
                out.push_str("MCP Server: ");
                out.push_str(&mcp.server_id);
                out.push_str("\nCallable as: tools.");
                out.push_str(&mcp.friendly_alias);
                out.push('\n');
            } else {
                out.push_str("Callable as: tools.");
                out.push_str(spec.name.as_str());
                out.push('\n');
            }
            out.push_str("Signature: tools.");
            out.push_str(&spec.format_call_signature());
            out.push('\n');
            out.push_str("Description: ");
            out.push_str(spec.description.trim());
            out.push('\n');
            out.push_str("Parameters schema:\n");
            let params_pretty =
                serde_json::to_string_pretty(&spec.parameters).unwrap_or_else(|err| {
                    tracing::debug!(error = %err, "Failed to serialize parameters schema");
                    "{}".to_owned()
                });
            out.push_str(&params_pretty);
            return out;
        }

        let mut suggestions: Vec<&str> = self
            .specs
            .iter()
            .map(|s| s.name.as_str())
            .filter(|n| n.contains(trimmed))
            .collect();
        suggestions.sort_unstable();

        if suggestions.is_empty() {
            format!(
                "Tool '{trimmed}' not found. Available tools:\n{}",
                self.tool_names().join(", ")
            )
        } else {
            format!(
                "Tool '{trimmed}' not found. Did you mean one of these?\n- {}",
                suggestions.join("\n- ")
            )
        }
    }

    fn format_full_index(&self) -> String {
        let mut out = String::from("Available Agent Tools:\n");
        let mcp_entries = self.mcp_tools();
        let mcp_canonical: HashSet<&str> = mcp_entries
            .iter()
            .map(|m| m.canonical_name.as_str())
            .collect();

        out.push_str("\n[Built-in Tools]\n");
        for spec in &self.specs {
            if !mcp_canonical.contains(spec.name.as_str())
                && self.is_tool_enabled(spec.name.as_str())
            {
                let short_desc = spec
                    .description
                    .lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(80)
                    .collect::<String>();
                out.push_str("- tools.");
                out.push_str(spec.name.as_str());
                for _ in spec.name.as_str().len()..20 {
                    out.push(' ');
                }
                out.push_str(" : ");
                out.push_str(&short_desc);
                out.push('\n');
            }
        }

        if !mcp_entries.is_empty() {
            out.push_str("\n[MCP Server Tools (call via tools.<server>.<tool> or tools.<tool>)]\n");
            for mcp in &mcp_entries {
                if self.is_tool_enabled(&mcp.canonical_name) {
                    let short_desc = mcp
                        .description
                        .lines()
                        .next()
                        .unwrap_or("")
                        .chars()
                        .take(80)
                        .collect::<String>();
                    out.push_str("- tools.");
                    out.push_str(&mcp.friendly_alias);
                    for _ in mcp.friendly_alias.len()..24 {
                        out.push(' ');
                    }
                    out.push_str(" (server: ");
                    out.push_str(&mcp.server_id);
                    out.push_str(") : ");
                    out.push_str(&short_desc);
                    out.push('\n');
                }
            }
        }
        out
    }

    /// Converts the catalog snapshot into a JSON dictionary representation for Python introspection.
    #[must_use]
    pub fn to_catalog_dict(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        let mcp_map: HashMap<String, McpToolCatalogEntry> = self
            .mcp_tools()
            .into_iter()
            .map(|m| (m.canonical_name.clone(), m))
            .collect();

        for spec in &self.specs {
            let name_str = spec.name.as_str();
            let mut tool_info = serde_json::Map::new();
            tool_info.insert(
                "name".to_owned(),
                serde_json::Value::String(name_str.to_owned()),
            );
            tool_info.insert(
                "description".to_owned(),
                serde_json::Value::String(spec.description.clone()),
            );
            tool_info.insert("parameters".to_owned(), spec.parameters.clone());
            tool_info.insert(
                "enabled".to_owned(),
                serde_json::Value::Bool(self.is_tool_enabled(name_str)),
            );
            let grp = ToolGroup::for_tool_name(name_str);
            tool_info.insert(
                "group".to_owned(),
                serde_json::Value::String(grp.as_str().to_owned()),
            );
            if let Some(mcp) = mcp_map.get(name_str) {
                tool_info.insert("is_mcp".to_owned(), serde_json::Value::Bool(true));
                tool_info.insert(
                    "server_id".to_owned(),
                    serde_json::Value::String(mcp.server_id.clone()),
                );
                tool_info.insert(
                    "friendly_alias".to_owned(),
                    serde_json::Value::String(mcp.friendly_alias.clone()),
                );
            } else {
                tool_info.insert("is_mcp".to_owned(), serde_json::Value::Bool(false));
            }
            map.insert(name_str.to_owned(), serde_json::Value::Object(tool_info));
        }
        serde_json::Value::Object(map)
    }

    /// Returns all tool specifications belonging to `group`.
    #[must_use]
    pub fn tools_in_group(&self, group: ToolGroup) -> Vec<&ToolSpec> {
        self.specs
            .iter()
            .filter(|s| ToolGroup::for_tool_name(s.name.as_str()) == group)
            .collect()
    }

    /// Returns a structured summary of all [`ToolGroup`] categories and their registered/enabled tools.
    #[must_use]
    pub fn groups_summary(&self) -> Vec<ToolGroupSummary> {
        let mut out = Vec::with_capacity(ToolGroup::ALL.len());
        for &group in ToolGroup::ALL {
            let group_specs = self.tools_in_group(group);
            if group_specs.is_empty() && group == ToolGroup::Mcp {
                continue;
            }
            let mut tool_names: Vec<String> = group_specs
                .iter()
                .map(|s| s.name.as_str().to_owned())
                .collect();
            tool_names.sort();
            let enabled_count = tool_names
                .iter()
                .filter(|n| self.is_tool_enabled(n))
                .count();
            out.push(ToolGroupSummary {
                group,
                name: group.as_str().to_owned(),
                description: group.description().to_owned(),
                enabled_count,
                total_count: tool_names.len(),
                tools: tool_names,
            });
        }
        out
    }
}

/// Semantic category grouping agent tools for progressive disclosure and scoped discovery (`L98.E.1`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ToolGroup {
    /// Core utilities (`clock`, `calculator`, `random`, `ask_question`, `batch`, `read_observation`, `discover_tools`).
    Core,
    /// Workspace file reading, writing, patching, moving, copying, and stat (`file_read`, `file_write`, `edit_file`, `apply_patch`, `list_dir`, `fs_stat`, `fs_copy`, `fs_move`, `fs_delete`).
    Filesystem,
    /// Fast content and path search (`search_files`, `grep`, `find_files`, `glob`).
    Search,
    /// Version control and provenance (`vcs_status`, `vcs_diff`, `vcs_log`, `vcs_blame`, `vcs_restore`).
    Vcs,
    /// Shell and interactive terminal execution (`shell`, `terminal_read`, `terminal_exec`, `terminal_send_input`).
    ShellAndTerminal,
    /// Embedded `monty` Python VM (`python`).
    Python,
    /// External HTTP and web search (`http_fetch`, `http_request`, `web_fetch`, `web_search`, `wikipedia`, `webview_inspect`).
    WebAndNetwork,
    /// Persistent memory, bookmarks, and conversation history (`memory_get`, `memory_put`, `bookmark_add`, `bookmark_list`, `bookmark_remove`, `conversation_search`).
    MemoryAndHistory,
    /// Subagents, scheduling, and trajectory orchestration (`spawn_subagent`, `report_to_parent`, `schedule`, `manage_tasks`, `consult_advisor`, `list_trajectories`, `grep_trajectories`, `read_trajectory_slice`, `trajectory_search`).
    SubagentsAndTasks,
    /// Host device, mobile OS intents, sensors, and personal data tools.
    ///
    /// Includes `device_info`, `device_status`, `battery`, `media_ocr`, `calendar_query`, `calendar_create`, `contacts_create`, `contacts_search`, `device_location`, `external_intent`, `health_summary`, `android_intent`, `android_broadcast_subscribe`, `ios_shortcut`, `ios_live_activity`, `ai_intent_reply`, and `mobile_events_poll`.
    DeviceAndMobile,
    /// Runtime status and configuration (`runtime_status`, `list_models`, `config_get`, `config_set`).
    ConfigAndIntrospection,
    /// External Model Context Protocol (`mcp__*`) servers.
    Mcp,
}

impl ToolGroup {
    /// All canonical tool groups in display order.
    pub const ALL: &[Self] = &[
        Self::Core,
        Self::Filesystem,
        Self::Search,
        Self::Vcs,
        Self::ShellAndTerminal,
        Self::Python,
        Self::WebAndNetwork,
        Self::MemoryAndHistory,
        Self::SubagentsAndTasks,
        Self::DeviceAndMobile,
        Self::ConfigAndIntrospection,
        Self::Mcp,
    ];

    /// Canonical `snake_case` identifier for this group.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Filesystem => "filesystem",
            Self::Search => "search",
            Self::Vcs => "vcs",
            Self::ShellAndTerminal => "shell_and_terminal",
            Self::Python => "python",
            Self::WebAndNetwork => "web_and_network",
            Self::MemoryAndHistory => "memory_and_history",
            Self::SubagentsAndTasks => "subagents_and_tasks",
            Self::DeviceAndMobile => "device_and_mobile",
            Self::ConfigAndIntrospection => "config_and_introspection",
            Self::Mcp => "mcp",
        }
    }

    /// Concise description of what tools belong to this group.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Core => {
                "Core math, clock, batch execution, observation recall, and tool group discovery"
            }
            Self::Filesystem => {
                "Sandboxed workspace file read, write, edit, patch, stat, copy, move, and delete"
            }
            Self::Search => {
                "Ripgrep-grade content search (search_files/grep) and glob file discovery (find_files/glob)"
            }
            Self::Vcs => {
                "First-class Jujutsu/Git VCS working-copy status, diff, log, blame, and restore"
            }
            Self::ShellAndTerminal => {
                "Sandboxed shell and bidirectional interactive terminal blocks"
            }
            Self::Python => {
                "In-process Monty Python VM with direct access to workspace VFS and tools.*"
            }
            Self::WebAndNetwork => {
                "HTTP/REST requests, web page reader fetch, web search, Wikipedia, and WebView inspection"
            }
            Self::MemoryAndHistory => {
                "Key-value memory store, conversation bookmarks, and history search"
            }
            Self::SubagentsAndTasks => {
                "Subagent spawning, cron/timer scheduling, advisor consultation, and trajectory search"
            }
            Self::DeviceAndMobile => {
                "Android/iOS intents, shortcuts, live activities, OCR, calendar, contacts, location, and battery"
            }
            Self::ConfigAndIntrospection => {
                "Live runtime telemetry, model roster, and agent configuration inspection/updates"
            }
            Self::Mcp => "External Model Context Protocol (MCP) server tools",
        }
    }

    /// Parses a [`ToolGroup`] from a flexible name or alias (`"vcs"`, `"fs"`, `"search"`, `"shell"`, etc.).
    #[must_use]
    pub fn from_alias(raw: &str) -> Option<Self> {
        let clean = raw.trim().trim_start_matches("group:").to_ascii_lowercase();
        match clean.as_str() {
            "core" => Some(Self::Core),
            "filesystem" | "fs" | "files" => Some(Self::Filesystem),
            "search" | "rg" | "grep" | "find" => Some(Self::Search),
            "vcs" | "git" | "jj" => Some(Self::Vcs),
            "shell_and_terminal" | "shell" | "terminal" => Some(Self::ShellAndTerminal),
            "python" | "py" | "monty" => Some(Self::Python),
            "web_and_network" | "web" | "network" | "http" => Some(Self::WebAndNetwork),
            "memory_and_history" | "memory" | "history" | "bookmarks" => {
                Some(Self::MemoryAndHistory)
            }
            "subagents_and_tasks" | "subagents" | "tasks" | "schedule" => {
                Some(Self::SubagentsAndTasks)
            }
            "device_and_mobile" | "device" | "mobile" | "android" | "ios" => {
                Some(Self::DeviceAndMobile)
            }
            "config_and_introspection" | "config" | "introspection" | "runtime" => {
                Some(Self::ConfigAndIntrospection)
            }
            "mcp" => Some(Self::Mcp),
            _ => None,
        }
    }

    /// Classifies any tool wire name into its canonical [`ToolGroup`].
    ///
    /// Resolves through the single canonical [`TOOL_GROUP_TABLE`]; names absent from the table
    /// (including third-party registrations) fall back to [`Self::Core`].
    #[must_use]
    pub fn for_tool_name(name: &str) -> Self {
        if name.starts_with(crate::mcp::MCP_CANONICAL_TOOL_PREFIX) {
            return Self::Mcp;
        }
        TOOL_GROUP_TABLE
            .iter()
            .find_map(|&(tool_name, group)| (tool_name == name).then_some(group))
            .unwrap_or(Self::Core)
    }

    /// Returns the canonical built-in tool wire names belonging to this group, in sorted order.
    ///
    /// Derived from the same [`TOOL_GROUP_TABLE`] that backs [`Self::for_tool_name`], so the
    /// name-to-group and group-to-name directions can never drift apart.
    #[must_use]
    pub fn builtin_tool_names(self) -> Vec<String> {
        TOOL_GROUP_TABLE
            .iter()
            .filter(|&&(_, group)| group == self)
            .map(|&(tool_name, _)| tool_name.to_owned())
            .collect()
    }
}

/// Canonical single-source-of-truth mapping from every built-in tool wire name to its [`ToolGroup`].
///
/// Both directions of the relation are derived from this table — [`ToolGroup::for_tool_name`]
/// (name to group) and [`ToolGroup::builtin_tool_names`] (group to names) — so a tool can never be
/// classified into one group while being advertised under another. Entries are sorted by group
/// (in [`ToolGroup::ALL`] order) and alphabetically within each group.
///
/// [`ToolGroup::Mcp`] is deliberately absent: external Model Context Protocol tools are discovered
/// dynamically at runtime and recognized by their `mcp__<server>__<tool>` prefix instead.
pub const TOOL_GROUP_TABLE: &[(&str, ToolGroup)] = &[
    // Core
    ("ask_question", ToolGroup::Core),
    ("batch", ToolGroup::Core),
    ("calculator", ToolGroup::Core),
    ("clock", ToolGroup::Core),
    ("discover_tools", ToolGroup::Core),
    ("notify_user", ToolGroup::Core),
    ("random", ToolGroup::Core),
    ("read_observation", ToolGroup::Core),
    ("read_skill", ToolGroup::Core),
    ("storage_recovery", ToolGroup::Core),
    // Filesystem
    ("apply_patch", ToolGroup::Filesystem),
    ("edit_file", ToolGroup::Filesystem),
    ("file_read", ToolGroup::Filesystem),
    ("file_write", ToolGroup::Filesystem),
    ("fs_copy", ToolGroup::Filesystem),
    ("fs_delete", ToolGroup::Filesystem),
    ("fs_move", ToolGroup::Filesystem),
    ("fs_read", ToolGroup::Filesystem),
    ("fs_stat", ToolGroup::Filesystem),
    ("fs_write", ToolGroup::Filesystem),
    ("list_dir", ToolGroup::Filesystem),
    ("lsp", ToolGroup::Filesystem),
    ("lsp_diagnostics", ToolGroup::Filesystem),
    ("multiedit", ToolGroup::Filesystem),
    ("read_file", ToolGroup::Filesystem),
    ("write_file", ToolGroup::Filesystem),
    // Search
    ("codesearch", ToolGroup::Search),
    ("find_files", ToolGroup::Search),
    ("glob", ToolGroup::Search),
    ("grep", ToolGroup::Search),
    ("search_files", ToolGroup::Search),
    // Vcs
    ("vcs_blame", ToolGroup::Vcs),
    ("vcs_clone", ToolGroup::Vcs),
    ("vcs_diff", ToolGroup::Vcs),
    ("vcs_log", ToolGroup::Vcs),
    ("vcs_restore", ToolGroup::Vcs),
    ("vcs_status", ToolGroup::Vcs),
    // ShellAndTerminal
    ("shell", ToolGroup::ShellAndTerminal),
    ("terminal_exec", ToolGroup::ShellAndTerminal),
    ("terminal_read", ToolGroup::ShellAndTerminal),
    ("terminal_send_input", ToolGroup::ShellAndTerminal),
    // Python
    ("python", ToolGroup::Python),
    // WebAndNetwork
    ("http_fetch", ToolGroup::WebAndNetwork),
    ("http_request", ToolGroup::WebAndNetwork),
    ("web_fetch", ToolGroup::WebAndNetwork),
    ("web_search", ToolGroup::WebAndNetwork),
    ("webview_inspect", ToolGroup::WebAndNetwork),
    ("wikipedia", ToolGroup::WebAndNetwork),
    // MemoryAndHistory
    ("bookmark_add", ToolGroup::MemoryAndHistory),
    ("bookmark_list", ToolGroup::MemoryAndHistory),
    ("bookmark_remove", ToolGroup::MemoryAndHistory),
    ("conversation_search", ToolGroup::MemoryAndHistory),
    ("memory_condense", ToolGroup::MemoryAndHistory),
    ("memory_get", ToolGroup::MemoryAndHistory),
    ("memory_put", ToolGroup::MemoryAndHistory),
    ("memory_search", ToolGroup::MemoryAndHistory),
    // SubagentsAndTasks
    ("consult_advisor", ToolGroup::SubagentsAndTasks),
    ("grep_trajectories", ToolGroup::SubagentsAndTasks),
    ("list_agents", ToolGroup::SubagentsAndTasks),
    ("list_trajectories", ToolGroup::SubagentsAndTasks),
    ("manage_tasks", ToolGroup::SubagentsAndTasks),
    ("plan_enter", ToolGroup::SubagentsAndTasks),
    ("plan_exit", ToolGroup::SubagentsAndTasks),
    ("read_trajectory_slice", ToolGroup::SubagentsAndTasks),
    ("report_to_parent", ToolGroup::SubagentsAndTasks),
    ("schedule", ToolGroup::SubagentsAndTasks),
    ("send_message", ToolGroup::SubagentsAndTasks),
    ("spawn_subagent", ToolGroup::SubagentsAndTasks),
    ("todoread", ToolGroup::SubagentsAndTasks),
    ("todowrite", ToolGroup::SubagentsAndTasks),
    ("trajectory_search", ToolGroup::SubagentsAndTasks),
    // DeviceAndMobile
    ("ai_intent_reply", ToolGroup::DeviceAndMobile),
    ("android_broadcast_subscribe", ToolGroup::DeviceAndMobile),
    ("android_intent", ToolGroup::DeviceAndMobile),
    ("battery", ToolGroup::DeviceAndMobile),
    ("calendar_create", ToolGroup::DeviceAndMobile),
    ("calendar_query", ToolGroup::DeviceAndMobile),
    ("contacts_create", ToolGroup::DeviceAndMobile),
    ("contacts_search", ToolGroup::DeviceAndMobile),
    ("device_info", ToolGroup::DeviceAndMobile),
    ("device_location", ToolGroup::DeviceAndMobile),
    ("device_status", ToolGroup::DeviceAndMobile),
    ("external_intent", ToolGroup::DeviceAndMobile),
    ("health_summary", ToolGroup::DeviceAndMobile),
    ("ios_live_activity", ToolGroup::DeviceAndMobile),
    ("ios_shortcut", ToolGroup::DeviceAndMobile),
    ("media_ocr", ToolGroup::DeviceAndMobile),
    ("mobile_events_poll", ToolGroup::DeviceAndMobile),
    // ConfigAndIntrospection
    ("config_get", ToolGroup::ConfigAndIntrospection),
    ("config_set", ToolGroup::ConfigAndIntrospection),
    ("hub_search_models", ToolGroup::ConfigAndIntrospection),
    ("list_models", ToolGroup::ConfigAndIntrospection),
    ("propose_model_download", ToolGroup::ConfigAndIntrospection),
    ("runtime_status", ToolGroup::ConfigAndIntrospection),
];

/// Summary of a [`ToolGroup`] returned by catalog introspection and `discover_tools`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ToolGroupSummary {
    /// Strongly-typed group enum.
    pub group: ToolGroup,
    /// Canonical `snake_case` group name.
    pub name: String,
    /// Concise description of the group's capabilities.
    pub description: String,
    /// Number of currently enabled tools in this group.
    pub enabled_count: usize,
    /// Total number of registered tools in this group.
    pub total_count: usize,
    /// Sorted list of tool wire names in this group.
    pub tools: Vec<String>,
}

/// Trait implemented by tools or components that observe catalog changes in [`crate::registry::ToolRegistry`].
pub trait CatalogAwareTool: Send + Sync {
    /// Callback invoked when tools are registered, replaced, disabled, or capabilities change.
    fn on_catalog_updated(&self, snapshot: &ToolCatalogSnapshot);
}
