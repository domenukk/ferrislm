#![forbid(unsafe_code)]
//! Unified built-in tool catalog and `[tools]` execution-scope allowlist/denylist rules (`L85.C.6`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::default_true;

/// Canonical sorted list of all built-in ferrisLM agent tool names (`L85.C.6`).
pub const ALL_BUILTIN_TOOL_NAMES: &[&str] = &[
    "ai_intent_reply",
    "android_broadcast_subscribe",
    "android_intent",
    "apply_patch",
    "ask_question",
    "batch",
    "battery",
    "bookmark_add",
    "bookmark_list",
    "bookmark_remove",
    "calculator",
    "calendar_create",
    "calendar_query",
    "clock",
    "codesearch",
    "config_get",
    "config_set",
    "consult_advisor",
    "contacts_search",
    "conversation_search",
    "device_info",
    "device_location",
    "device_status",
    "discover_tools",
    "edit_file",
    "external_intent",
    "file_read",
    "file_write",
    "find_files",
    "fs_copy",
    "fs_delete",
    "fs_move",
    "fs_read",
    "fs_stat",
    "fs_write",
    "glob",
    "grep",
    "grep_trajectories",
    "health_summary",
    "http_fetch",
    "http_request",
    "inspect_sibling_branch",
    "ios_live_activity",
    "ios_shortcut",
    "list_agents",
    "list_dir",
    "list_models",
    "list_trajectories",
    "lsp",
    "lsp_diagnostics",
    "manage_tasks",
    "media_ocr",
    "memory_condense",
    "memory_get",
    "memory_put",
    "memory_search",
    "mobile_events_poll",
    "multiedit",
    "notify_user",
    "plan_enter",
    "plan_exit",
    "python",
    "random",
    "read_file",
    "read_observation",
    "read_skill",
    "read_trajectory_slice",
    "report_to_parent",
    "runtime_status",
    "schedule",
    "search_files",
    "send_message",
    "shell",
    "spawn_subagent",
    "storage_recovery",
    "terminal_exec",
    "terminal_read",
    "terminal_send_input",
    "todoread",
    "todowrite",
    "trajectory_search",
    "vcs_blame",
    "vcs_clone",
    "vcs_diff",
    "vcs_log",
    "vcs_restore",
    "vcs_status",
    "web_fetch",
    "web_search",
    "webview_inspect",
    "wikipedia",
    "write_file",
];

/// Built-in tools that are redundant in the top-level LLM agent toolset when `python` or `shell` is enabled.
///
/// These tools are either trivially computable in Python/Shell (`calculator`, `random`, `clock`,
/// `fs_stat`, `fs_copy`, `fs_move`, `fs_delete`) or duplicate aliases of canonical tools
/// (`read_file`, `fs_read`, `fs_write`, `glob`, `grep`, `http_fetch`).
///
/// Recommended configuration: disable for `ToolExecutionScope::MainAgent` (`enabled_tools[name] = false`)
/// while keeping enabled for `ToolExecutionScope::Python` (`python_enabled_tools[name] = true`).
pub const REDUNDANT_AGENT_TOOL_NAMES: &[&str] = &[
    "calculator",
    "clock",
    "fs_copy",
    "fs_delete",
    "fs_move",
    "fs_read",
    "fs_stat",
    "fs_write",
    "glob",
    "grep",
    "http_fetch",
    "random",
    "read_file",
];

/// Returns a human-readable explanation if `tool_name` is redundant for the top-level agent
/// when `python` or `shell` is available.
#[must_use]
pub fn tool_redundancy_reason(tool_name: &str) -> Option<&'static str> {
    match tool_name {
        "calculator" => Some(
            "Trivially done in Python (`math` / arithmetic) or Shell (`awk`); keep enabled for Python scripts (`tools.calculator`).",
        ),
        "clock" => Some(
            "Trivially done in Python (`datetime` / `time`) or Shell (`date`); keep enabled for Python scripts (`tools.clock`).",
        ),
        "random" => Some(
            "Trivially done in Python (`random` module) or Shell; keep enabled for Python scripts (`tools.random`).",
        ),
        "read_file" => Some(
            "Redundant alias for `file_read` and Python `open()`; keep enabled for Python scripts (`tools.read_file`).",
        ),
        "fs_read" => Some(
            "Redundant alias for `file_read` and Python `open()`; keep enabled for Python scripts (`tools.fs_read`).",
        ),
        "fs_write" => Some(
            "Redundant alias for `file_write` and Python `open(..., 'w')`; keep enabled for Python scripts (`tools.fs_write`).",
        ),
        "glob" => Some(
            "Redundant alias for `find_files` and Shell `fd`/`find`; keep enabled for Python scripts (`tools.glob`).",
        ),
        "grep" => Some(
            "Redundant alias for `search_files` and Shell `rg`/`grep`; keep enabled for Python scripts (`tools.grep`).",
        ),
        "http_fetch" => Some(
            "Redundant alias for `web_fetch`/`http_request` and Python `requests`; keep enabled for Python scripts (`tools.http_fetch`).",
        ),
        "fs_stat" => Some(
            "Trivially done in Shell (`stat`/`sha256sum`) or Python (`os.path`); keep enabled for Python scripts (`tools.fs_stat`).",
        ),
        "fs_copy" => Some(
            "Trivially done in Shell (`cp`) or Python; keep enabled for Python scripts (`tools.fs_copy`).",
        ),
        "fs_move" => Some(
            "Trivially done in Shell (`mv`) or Python; keep enabled for Python scripts (`tools.fs_move`).",
        ),
        "fs_delete" => Some(
            "Trivially done in Shell (`rm`) or Python (`os.remove`); keep enabled for Python scripts (`tools.fs_delete`).",
        ),
        _ => None,
    }
}

/// Execution scope for evaluating tool allowlists and denylists (`L85.C.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecutionScope {
    /// Top-level interactive or autonomous agent loop.
    MainAgent,
    /// Spawned child subagent (`spawn_subagent` / `SubagentSupervisor`).
    Subagent,
    /// Embedded `monty` Python VM (`python` tool bridge).
    Python,
}

impl ToolExecutionScope {
    /// Returns the wire string for this scope.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MainAgent => "main_agent",
            Self::Subagent => "subagent",
            Self::Python => "python",
        }
    }
}

impl std::fmt::Display for ToolExecutionScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration section `[tools]` in `agent.toml` controlling tool enablement, scoped allowlists/denylists,
/// and agent self-configuration (`L85.C.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolsConfig {
    /// Whether agents are permitted to view and edit `.ferrislm/agent.toml` and `.ferrislm/mcp.json`
    /// via file tools (`read_file`, `write_file`, `edit_file`) with transactional hot-reload validation.
    #[serde(default = "default_true")]
    pub allow_agent_config_edit: bool,
    /// Per-tool enable/disable map for built-in and bridged tools (`tool_name -> enabled`).
    /// Any tool set to `false` is hidden from `ToolRegistry::specs` and rejected on dispatch.
    #[serde(default)]
    pub enabled_tools: BTreeMap<String, bool>,
    /// Optional explicit tool allowlist for the main agent (`[]` = all non-denied tools allowed).
    #[serde(default)]
    pub allowed_tools: Vec<String>,
    /// Explicit tool denylist for the main agent (always overrides `allowed_tools` and `enabled_tools`).
    #[serde(default)]
    pub denied_tools: Vec<String>,
    /// Optional explicit tool allowlist for spawned child subagents (`[]` = inherit main agent tools).
    #[serde(default)]
    pub subagent_allowed_tools: Vec<String>,
    /// Explicit tool denylist for spawned child subagents.
    #[serde(default)]
    pub subagent_denied_tools: Vec<String>,
    /// Optional explicit tool allowlist for the embedded `monty` Python VM (`[]` = inherit main agent tools unless overridden in `python_enabled_tools`).
    #[serde(default)]
    pub python_allowed_tools: Vec<String>,
    /// Explicit tool denylist for the embedded `monty` Python VM.
    #[serde(default)]
    pub python_denied_tools: Vec<String>,
    /// Per-tool enable/disable map specifically for the embedded `monty` Python VM (`[tools.python_enabled_tools]`).
    ///
    /// Allows configuring an independent set of tools for Python (e.g. Python-only tools disabled for `MainAgent`,
    /// or Agent-only tools disabled for `Python`).
    #[serde(default)]
    pub python_enabled_tools: BTreeMap<String, bool>,
    /// Whether the virtual `requests` HTTP client (`import requests`, `requests.get`, `requests.post`, etc.)
    /// is enabled inside the embedded Python sandbox.
    #[serde(default = "default_true")]
    pub python_enable_requests: bool,
    /// Whether sandboxed virtual file & `os`/`os.path` operations are enabled inside the embedded Python sandbox.
    ///
    /// Covers `open`, `os.path.*`, `os.listdir`, `os.remove`, `os.mkdir`, and `replace_file_content`.
    #[serde(default = "default_true")]
    pub python_enable_vfs: bool,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            allow_agent_config_edit: true,
            enabled_tools: BTreeMap::new(),
            allowed_tools: Vec::new(),
            denied_tools: Vec::new(),
            subagent_allowed_tools: Vec::new(),
            subagent_denied_tools: Vec::new(),
            python_allowed_tools: Vec::new(),
            python_denied_tools: Vec::new(),
            python_enabled_tools: BTreeMap::new(),
            python_enable_requests: true,
            python_enable_vfs: true,
        }
    }
}

impl ToolsConfig {
    /// Checks whether a tool is enabled for the main agent (`true` by default unless denied or excluded from a non-empty `allowed_tools`).
    #[must_use]
    pub fn is_tool_enabled(&self, tool_name: &str) -> bool {
        self.is_tool_allowed_for_scope(tool_name, ToolExecutionScope::MainAgent)
    }

    /// Checks whether a tool is enabled for the embedded Python (`monty`) sandbox.
    #[must_use]
    pub fn is_python_tool_enabled(&self, tool_name: &str) -> bool {
        self.is_tool_allowed_for_scope(tool_name, ToolExecutionScope::Python)
    }

    /// Returns `true` if `[tools]` configures an explicit Python-scope rule for `tool_name`
    /// (`python_enabled_tools`, `python_allowed_tools`, or `python_denied_tools`).
    #[must_use]
    pub fn has_explicit_python_override(&self, tool_name: &str) -> bool {
        self.python_enabled_tools.contains_key(tool_name)
            || !self.python_allowed_tools.is_empty()
            || self.python_denied_tools.iter().any(|t| t == tool_name)
    }

    /// Evaluates whether `tool_name` is permitted in the given [`ToolExecutionScope`].
    ///
    /// - `MainAgent`: evaluated against `denied_tools`, `enabled_tools`, and `allowed_tools`.
    /// - `Subagent`: strictly inherits the main agent's enablement boundary (`child ⊆ parent`),
    ///   and then applies `subagent_denied_tools` and `subagent_allowed_tools`.
    /// - `Python`: evaluates `python_denied_tools` and `python_enabled_tools` / `python_allowed_tools`
    ///   first so Python can have a distinct tool set from `MainAgent` (supporting both Python-only
    ///   and Agent-only tools), falling back to `MainAgent` enablement when no explicit Python rule is set.
    #[must_use]
    pub fn is_tool_allowed_for_scope(&self, tool_name: &str, scope: ToolExecutionScope) -> bool {
        if scope == ToolExecutionScope::Python {
            if tool_name == "python" {
                return false;
            }
            if self.python_denied_tools.iter().any(|t| t == tool_name) {
                return false;
            }
            if let Some(&py_enabled) = self.python_enabled_tools.get(tool_name) {
                return py_enabled;
            }
            if !self.python_allowed_tools.is_empty() {
                return self.python_allowed_tools.iter().any(|t| t == tool_name);
            }
        }

        if self.denied_tools.iter().any(|t| t == tool_name) {
            return false;
        }
        if self.enabled_tools.get(tool_name) == Some(&false) {
            return false;
        }
        if !self.allowed_tools.is_empty() && !self.allowed_tools.iter().any(|t| t == tool_name) {
            return false;
        }
        match scope {
            ToolExecutionScope::MainAgent | ToolExecutionScope::Python => true,
            ToolExecutionScope::Subagent => {
                if self.subagent_denied_tools.iter().any(|t| t == tool_name) {
                    return false;
                }
                if !self.subagent_allowed_tools.is_empty()
                    && !self.subagent_allowed_tools.iter().any(|t| t == tool_name)
                {
                    return false;
                }
                true
            }
        }
    }

    /// Returns a complete sorted map of every built-in and configured tool name to its effective
    /// enabled boolean state for the main agent (`L85.C.6`).
    #[must_use]
    pub fn effective_tool_entries(&self) -> BTreeMap<String, bool> {
        let mut map = BTreeMap::new();
        for &builtin in ALL_BUILTIN_TOOL_NAMES {
            map.insert(builtin.to_owned(), self.is_tool_enabled(builtin));
        }
        for name in self
            .enabled_tools
            .keys()
            .chain(self.allowed_tools.iter())
            .chain(self.denied_tools.iter())
            .chain(self.python_enabled_tools.keys())
        {
            map.insert(name.clone(), self.is_tool_enabled(name));
        }
        map
    }

    /// Returns a complete sorted map of every built-in and configured tool name to its effective
    /// enabled boolean state inside the Python sandbox (`ToolExecutionScope::Python`).
    #[must_use]
    pub fn effective_python_tool_entries(&self) -> BTreeMap<String, bool> {
        let mut map = BTreeMap::new();
        for &builtin in ALL_BUILTIN_TOOL_NAMES {
            if builtin != "python" {
                map.insert(builtin.to_owned(), self.is_python_tool_enabled(builtin));
            }
        }
        for name in self
            .enabled_tools
            .keys()
            .chain(self.python_enabled_tools.keys())
            .chain(self.python_allowed_tools.iter())
            .chain(self.python_denied_tools.iter())
        {
            if name != "python" {
                map.insert(name.clone(), self.is_python_tool_enabled(name));
            }
        }
        map
    }

    /// Sets the enabled state for a specific tool for the main agent, clearing any conflicting entry in `denied_tools` when `enabled == true`.
    pub fn set_tool_enabled(&mut self, tool_name: impl Into<String>, enabled: bool) {
        let name = tool_name.into();
        if enabled {
            self.denied_tools.retain(|t| t != &name);
            if !self.allowed_tools.is_empty() && !self.allowed_tools.contains(&name) {
                self.allowed_tools.push(name.clone());
            }
        }
        self.enabled_tools.insert(name, enabled);
    }

    /// Sets the enabled state for a specific tool inside the Python sandbox (`[tools.python_enabled_tools]`).
    pub fn set_python_tool_enabled(&mut self, tool_name: impl Into<String>, enabled: bool) {
        let name = tool_name.into();
        if enabled {
            self.python_denied_tools.retain(|t| t != &name);
            if !self.python_allowed_tools.is_empty() && !self.python_allowed_tools.contains(&name) {
                self.python_allowed_tools.push(name.clone());
            }
        }
        self.python_enabled_tools.insert(name, enabled);
    }

    /// Returns `true` if `tool_name` is in [`REDUNDANT_AGENT_TOOL_NAMES`] (trivially computable
    /// in Python/Shell or a duplicate alias of a canonical built-in tool).
    #[must_use]
    pub fn is_redundant_for_agent(tool_name: &str) -> bool {
        REDUNDANT_AGENT_TOOL_NAMES.contains(&tool_name)
    }

    /// Configures all tools in [`REDUNDANT_AGENT_TOOL_NAMES`] as **Python-only** (`enabled_tools = false`
    /// for `ToolExecutionScope::MainAgent`, `python_enabled_tools = true` for `ToolExecutionScope::Python`)
    /// whenever `python` or `shell` is enabled, keeping the top-level LLM agent tool catalog lean
    /// while preserving full access from Python scripts (`tools.<name>`).
    pub fn prune_redundant_agent_tools(&mut self) {
        for &name in REDUNDANT_AGENT_TOOL_NAMES {
            self.set_tool_enabled(name, false);
            self.set_python_tool_enabled(name, true);
        }
    }

    /// Builder helper returning `self` with [`Self::prune_redundant_agent_tools`] applied.
    #[must_use]
    pub fn with_pruned_redundant_agent_tools(mut self) -> Self {
        self.prune_redundant_agent_tools();
        self
    }
}
