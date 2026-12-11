//! Capability presets, sandbox modes, built-in tool allowlists, and `CapabilitiesConfigBuilder`.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Built-in tool identifiers (`agy-bridge` `BuiltinTools` compatibility mapped to `flm-agent` built-in tools).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuiltinTools {
    /// List directory contents (`list_dir`).
    #[serde(rename = "list_directory")]
    ListDir,
    /// Search directory contents by regex (`grep_search`).
    #[serde(rename = "search_directory")]
    SearchDir,
    /// Find files by glob/name (`glob_files`).
    #[serde(rename = "find_file")]
    FindFile,
    /// Read file contents (`read_file`).
    #[serde(rename = "view_file")]
    ViewFile,
    /// Create or write a file (`write_file`).
    #[serde(rename = "create_file")]
    CreateFile,
    /// Edit an existing file (`edit_file`, `multiedit`, `apply_patch`).
    #[serde(rename = "edit_file")]
    EditFile,
    /// Run a shell command (`shell`, `terminal_exec`).
    #[serde(rename = "run_command")]
    RunCommand,
    /// Ask the user a question (`ask_question`).
    #[serde(rename = "ask_question")]
    AskQuestion,
    /// Spawn a subagent (`spawn_subagent`).
    #[serde(rename = "start_subagent")]
    StartSubagent,
    /// Invoke a subagent (`spawn_subagent`).
    #[serde(rename = "invoke_subagent")]
    InvokeSubagent,
    /// Run a dynamic Python/Monty workflow (`python`).
    #[serde(rename = "run_workflow")]
    RunWorkflow,
    /// Schedule a timer or cron job (`schedule`).
    #[serde(rename = "schedule")]
    Schedule,
    /// Generate images (`generate_image`).
    #[serde(rename = "generate_image")]
    GenerateImage,
    /// Search the web (`web_search`).
    #[serde(rename = "search_web")]
    SearchWeb,
    /// Fetch URL content (`web_fetch`, `http_request`).
    #[serde(rename = "read_url_content")]
    ReadUrlContent,
    /// Signal task completion (`report_to_parent` / `finish`).
    #[serde(rename = "finish")]
    Finish,
}

impl BuiltinTools {
    /// Returns read-only built-in tools.
    #[must_use]
    pub const fn read_only() -> &'static [Self] {
        &[
            Self::ListDir,
            Self::SearchDir,
            Self::FindFile,
            Self::ViewFile,
            Self::ReadUrlContent,
            Self::Finish,
        ]
    }

    /// Returns non-destructive built-in tools (all except `RunCommand`).
    #[must_use]
    pub const fn nondestructive() -> &'static [Self] {
        &[
            Self::ListDir,
            Self::SearchDir,
            Self::FindFile,
            Self::ViewFile,
            Self::CreateFile,
            Self::EditFile,
            Self::AskQuestion,
            Self::StartSubagent,
            Self::InvokeSubagent,
            Self::RunWorkflow,
            Self::Schedule,
            Self::GenerateImage,
            Self::SearchWeb,
            Self::ReadUrlContent,
            Self::Finish,
        ]
    }

    /// Returns all built-in tools.
    #[must_use]
    pub const fn all_tools() -> &'static [Self] {
        &[
            Self::ListDir,
            Self::SearchDir,
            Self::FindFile,
            Self::ViewFile,
            Self::CreateFile,
            Self::EditFile,
            Self::RunCommand,
            Self::AskQuestion,
            Self::StartSubagent,
            Self::InvokeSubagent,
            Self::RunWorkflow,
            Self::Schedule,
            Self::GenerateImage,
            Self::SearchWeb,
            Self::ReadUrlContent,
            Self::Finish,
        ]
    }

    /// Returns built-in file read/write/edit tools.
    #[must_use]
    pub const fn file_tools() -> &'static [Self] {
        &[Self::ViewFile, Self::CreateFile, Self::EditFile]
    }

    /// Returns an empty tool slice.
    #[must_use]
    pub const fn none() -> &'static [Self] {
        &[]
    }

    /// Returns the canonical `agy-bridge` SDK tool name.
    #[must_use]
    pub const fn as_sdk_name(self) -> &'static str {
        match self {
            Self::ListDir => "list_directory",
            Self::SearchDir => "search_directory",
            Self::FindFile => "find_file",
            Self::ViewFile => "view_file",
            Self::CreateFile => "create_file",
            Self::EditFile => "edit_file",
            Self::RunCommand => "run_command",
            Self::AskQuestion => "ask_question",
            Self::StartSubagent => "start_subagent",
            Self::InvokeSubagent => "invoke_subagent",
            Self::RunWorkflow => "run_workflow",
            Self::Schedule => "schedule",
            Self::GenerateImage => "generate_image",
            Self::SearchWeb => "search_web",
            Self::ReadUrlContent => "read_url_content",
            Self::Finish => "finish",
        }
    }

    /// Returns the corresponding `flm-agent` built-in tool names enabled by this enum variant.
    #[must_use]
    pub const fn flm_tool_names(self) -> &'static [&'static str] {
        match self {
            Self::ListDir => &[crate::names::TOOL_NAME_LIST_DIR],
            Self::SearchDir => &[
                crate::names::TOOL_NAME_SEARCH_FILES,
                crate::names::TOOL_NAME_GREP,
            ],
            Self::FindFile => &[
                crate::names::TOOL_NAME_FIND_FILES,
                crate::names::TOOL_NAME_GLOB,
            ],
            Self::ViewFile => &[
                crate::names::TOOL_NAME_FILE_READ,
                crate::names::TOOL_NAME_READ_FILE,
                crate::names::TOOL_NAME_FS_READ,
            ],
            Self::CreateFile => &[
                crate::names::TOOL_NAME_FILE_WRITE,
                crate::names::TOOL_NAME_WRITE_FILE,
                crate::names::TOOL_NAME_FS_WRITE,
            ],
            Self::EditFile => &[
                crate::names::TOOL_NAME_EDIT_FILE,
                crate::names::TOOL_NAME_MULTIEDIT,
                crate::names::TOOL_NAME_APPLY_PATCH,
            ],
            Self::RunCommand => &[
                crate::names::TOOL_NAME_SHELL,
                crate::names::TOOL_NAME_TERMINAL_EXEC,
            ],
            Self::AskQuestion => &[crate::tools::TOOL_NAME_ASK_QUESTION],
            Self::StartSubagent | Self::InvokeSubagent => &[crate::tools::TOOL_NAME_SPAWN_SUBAGENT],
            Self::RunWorkflow => &[crate::tools::TOOL_NAME_PYTHON],
            Self::Schedule => &[crate::tools::TOOL_NAME_SCHEDULE],
            Self::GenerateImage => &["generate_image"],
            Self::SearchWeb => &[crate::names::TOOL_NAME_WEB_SEARCH],
            Self::ReadUrlContent => &[crate::tools::TOOL_NAME_HTTP_REQUEST, "web_fetch"],
            Self::Finish => &[crate::subagents::subagent::TOOL_NAME_REPORT_TO_PARENT],
        }
    }

    /// Human-readable description of this built-in tool.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::ListDir => "List files and subdirectories.",
            Self::SearchDir => "Regex search within directory contents.",
            Self::FindFile => "Find files by name pattern.",
            Self::ViewFile => "Read file contents.",
            Self::CreateFile => "Create a new file.",
            Self::EditFile => "Edit an existing file.",
            Self::RunCommand => "Execute a shell command.",
            Self::AskQuestion => "Ask the user a question.",
            Self::StartSubagent | Self::InvokeSubagent => "Spawn or invoke a subagent.",
            Self::RunWorkflow => "Execute a workflow script.",
            Self::Schedule => "Schedule a timer or recurring task.",
            Self::GenerateImage => "Generate images from text prompts.",
            Self::SearchWeb => "Search the web for information.",
            Self::ReadUrlContent => "Fetch content from a URL via HTTP request.",
            Self::Finish => "Signal task completion.",
        }
    }

    /// Resolves a canonical `agy-bridge` SDK tool name (e.g. `"create_file"`, `"view_file"`)
    /// to its [`BuiltinTools`] variant.
    #[must_use]
    pub fn from_sdk_name(name: &str) -> Option<Self> {
        match name {
            "list_directory" => Some(Self::ListDir),
            "search_directory" => Some(Self::SearchDir),
            "find_file" => Some(Self::FindFile),
            "view_file" => Some(Self::ViewFile),
            "create_file" => Some(Self::CreateFile),
            "edit_file" => Some(Self::EditFile),
            "run_command" => Some(Self::RunCommand),
            "ask_question" => Some(Self::AskQuestion),
            "start_subagent" => Some(Self::StartSubagent),
            "invoke_subagent" => Some(Self::InvokeSubagent),
            "run_workflow" => Some(Self::RunWorkflow),
            "schedule" => Some(Self::Schedule),
            "generate_image" => Some(Self::GenerateImage),
            "search_web" => Some(Self::SearchWeb),
            "read_url_content" => Some(Self::ReadUrlContent),
            "finish" => Some(Self::Finish),
            _ => None,
        }
    }

    /// Resolves an `flm-agent` built-in tool name (e.g. `"write_file"`, `"read_file"`, `"shell"`)
    /// to its corresponding [`BuiltinTools`] variant.
    #[must_use]
    pub fn from_flm_tool_name(name: &str) -> Option<Self> {
        Self::all_tools()
            .iter()
            .copied()
            .find(|builtin| builtin.flm_tool_names().contains(&name))
    }

    /// Visits `raw_name` followed by every `flm-agent` built-in alias when `raw_name` matches an
    /// SDK built-in tool name (`BuiltinTools::as_sdk_name() -> BuiltinTools::flm_tool_names()`).
    pub fn for_each_alias(raw_name: &str, mut visit: impl FnMut(&str)) {
        visit(raw_name);
        if let Some(builtin) = Self::from_sdk_name(raw_name) {
            for &flm_name in builtin.flm_tool_names() {
                if flm_name != raw_name {
                    visit(flm_name);
                }
            }
        }
    }

    /// Resolves SDK tool names and common open-weights model synonyms (e.g. `"bash"`, `"exec"`,
    /// `"run_command"`, `"python3"`, `"replace_in_file"`) to candidate canonical `flm-agent`
    /// built-in tool names.
    #[must_use]
    pub fn resolve_model_tool_candidates(raw_name: &str) -> &'static [&'static str] {
        const ALIAS_BASH: &str = "bash";
        const ALIAS_SH: &str = "sh";
        const ALIAS_EXEC: &str = "exec";
        const ALIAS_RUN_SHELL_COMMAND: &str = "run_shell_command";
        const ALIAS_EXECUTE_COMMAND: &str = "execute_command";
        const ALIAS_PYTHON3: &str = "python3";
        const ALIAS_PY: &str = "py";
        const ALIAS_RUN_PYTHON: &str = "run_python";
        const ALIAS_REPLACE_IN_FILE: &str = "replace_in_file";
        const ALIAS_STR_REPLACE_EDITOR: &str = "str_replace_editor";
        const ALIAS_OPEN_FILE: &str = "open_file";

        if let Some(builtin) = Self::from_sdk_name(raw_name) {
            return builtin.flm_tool_names();
        }
        match raw_name {
            ALIAS_BASH
            | ALIAS_SH
            | ALIAS_EXEC
            | ALIAS_RUN_SHELL_COMMAND
            | ALIAS_EXECUTE_COMMAND => Self::RunCommand.flm_tool_names(),
            ALIAS_PYTHON3 | ALIAS_PY | ALIAS_RUN_PYTHON => Self::RunWorkflow.flm_tool_names(),
            ALIAS_REPLACE_IN_FILE | ALIAS_STR_REPLACE_EDITOR => Self::EditFile.flm_tool_names(),
            ALIAS_OPEN_FILE => Self::ViewFile.flm_tool_names(),
            _ => &[],
        }
    }
}

impl fmt::Display for BuiltinTools {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_sdk_name())
    }
}

/// Behavioral mode of the agent (`Autonomous` vs `Interactive`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum AgentBehavior {
    /// Autonomous execution (default).
    #[default]
    #[serde(alias = "AUTONOMOUS", alias = "autonomous")]
    Autonomous,
    /// Interactive execution requiring confirmation on sensitive operations.
    #[serde(alias = "INTERACTIVE", alias = "interactive")]
    Interactive,
}

impl fmt::Display for AgentBehavior {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Autonomous => f.write_str("autonomous"),
            Self::Interactive => f.write_str("interactive"),
        }
    }
}

/// OS sandbox enforcement mode for built-in command execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    /// Execute commands directly in the host environment (default).
    #[default]
    Disabled,
    /// Execute commands inside the OS sandbox boundary.
    Enabled,
}

impl SandboxMode {
    /// Returns `true` when OS sandboxing is active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Named built-in tool capability preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityPreset {
    /// All built-in tools and subagents enabled.
    #[default]
    Full,
    /// Read-only inspection tools (`list_directory`, `search_directory`, `find_file`, `view_file`, `read_url_content`, `finish`).
    ReadOnly,
    /// Non-destructive tools (all built-ins except `run_command`).
    NonDestructive,
    /// File read/write/edit tools only (`view_file`, `create_file`, `edit_file`).
    FileToolsOnly,
    /// Zero built-in tools — only caller-registered custom tools are exposed.
    CustomToolsOnly,
}

impl CapabilityPreset {
    /// Materializes a [`CapabilitiesConfig`] corresponding to this preset.
    #[must_use]
    pub fn into_capabilities_config(self) -> CapabilitiesConfig {
        match self {
            Self::Full => CapabilitiesConfig::full(),
            Self::ReadOnly => CapabilitiesConfig::read_only(),
            Self::NonDestructive => {
                CapabilitiesConfig::with_tools(BuiltinTools::nondestructive().to_vec())
            }
            Self::FileToolsOnly => {
                CapabilitiesConfig::with_tools(BuiltinTools::file_tools().to_vec())
            }
            Self::CustomToolsOnly => CapabilitiesConfig::custom_tools_only(),
        }
    }
}

/// Configuration for the built-in `run_command` / `shell` tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RunCommandConfig {
    /// Whether the agent is authorized to start long-running background commands.
    #[serde(default)]
    pub enable_daemons: bool,
    /// Maximum execution duration in seconds for commands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<f64>,
    /// When true, terminal commands execute inside the OS sandbox.
    #[serde(default)]
    pub enable_sandbox: bool,
}

impl RunCommandConfig {
    /// Returns the configured [`SandboxMode`].
    #[must_use]
    pub const fn sandbox_mode(&self) -> SandboxMode {
        if self.enable_sandbox {
            SandboxMode::Enabled
        } else {
            SandboxMode::Disabled
        }
    }

    /// Sets the OS [`SandboxMode`] on this command configuration.
    #[must_use]
    pub const fn with_sandbox_mode(mut self, mode: SandboxMode) -> Self {
        self.enable_sandbox = mode.is_enabled();
        self
    }
}

pub(super) const fn default_true() -> bool {
    true
}

/// Agent capability toggles: built-in tool allowlists, subagent support, and compaction thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilitiesConfig {
    /// Whether this agent can spawn subagents.
    #[serde(default = "default_true")]
    pub enable_subagents: bool,
    /// Behavioral mode of the agent (`Autonomous` vs `Interactive`).
    #[serde(default)]
    pub agent_behavior: AgentBehavior,
    /// Maximum depth of nested subagent spawns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_subagent_depth: Option<usize>,
    /// Allowlist of subagent names allowed to be spawned by this agent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_subagents: Option<Vec<String>>,
    /// Execution timeout in milliseconds for command tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_timeout_ms: Option<u64>,
    /// If `Some`, only these built-in tools are enabled (`Some(vec![])` = custom tools only).
    #[serde(default)]
    pub enabled_tools: Option<Vec<BuiltinTools>>,
    /// If `Some`, these built-in tools are disabled.
    #[serde(default)]
    pub disabled_tools: Option<Vec<BuiltinTools>>,
    /// Token threshold that triggers conversation context compaction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction_threshold: Option<usize>,
    /// Maximum byte size for MCP tool outputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp_max_output_bytes: Option<usize>,
    /// Explicit model identifier used for image generation (empty when unconfigured).
    #[serde(default)]
    pub image_model: String,
    /// Optional JSON schema string for the `finish` tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_tool_schema_json: Option<String>,
    /// Configuration for the `run_command` / `shell` tool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_command_config: Option<RunCommandConfig>,
}

impl Default for CapabilitiesConfig {
    fn default() -> Self {
        Self {
            enable_subagents: true,
            agent_behavior: AgentBehavior::Autonomous,
            max_subagent_depth: None,
            allowed_subagents: None,
            command_timeout_ms: None,
            enabled_tools: None,
            disabled_tools: None,
            compaction_threshold: None,
            mcp_max_output_bytes: None,
            image_model: String::new(),
            finish_tool_schema_json: None,
            run_command_config: None,
        }
    }
}

impl CapabilitiesConfig {
    /// Starts building a `CapabilitiesConfig`.
    #[must_use]
    pub fn builder() -> CapabilitiesConfigBuilder {
        CapabilitiesConfigBuilder::default()
    }

    /// Creates a capabilities config from a [`CapabilityPreset`].
    #[must_use]
    pub fn from_preset(preset: CapabilityPreset) -> Self {
        preset.into_capabilities_config()
    }

    /// Creates a capabilities config with only the specified built-in tools enabled.
    #[must_use]
    pub fn with_tools(tools: Vec<BuiltinTools>) -> Self {
        Self {
            enabled_tools: Some(tools),
            ..Self::default()
        }
    }

    /// Creates a capabilities config with all built-in tools and subagents enabled.
    #[must_use]
    pub fn full() -> Self {
        Self::default()
    }

    /// Creates a capabilities config restricted to read-only built-in tools.
    #[must_use]
    pub fn read_only() -> Self {
        Self {
            enabled_tools: Some(BuiltinTools::read_only().to_vec()),
            ..Self::default()
        }
    }

    /// Creates a capabilities config with zero built-in tools — only custom registered tools are exposed.
    #[must_use]
    pub fn custom_tools_only() -> Self {
        Self {
            enabled_tools: Some(Vec::new()),
            ..Self::default()
        }
    }

    /// Validates that `enabled_tools` and `disabled_tools` are not both set simultaneously.
    ///
    /// # Errors
    /// Returns an error string if both `enabled_tools` and `disabled_tools` are `Some`.
    pub const fn validate(&self) -> Result<(), &'static str> {
        if self.enabled_tools.is_some() && self.disabled_tools.is_some() {
            return Err(
                "cannot specify both enabled_tools and disabled_tools in CapabilitiesConfig",
            );
        }
        Ok(())
    }

    /// Returns `true` if `tool` is active under this configuration's `enabled_tools` and
    /// `disabled_tools` filters.
    #[must_use]
    pub fn is_builtin_tool_active(&self, tool: BuiltinTools) -> bool {
        let enabled = self
            .enabled_tools
            .as_ref()
            .is_none_or(|list| list.contains(&tool));
        let disabled = self
            .disabled_tools
            .as_ref()
            .is_some_and(|list| list.contains(&tool));
        enabled && !disabled
    }

    /// Returns `true` if `tool_name` (either an SDK built-in name like `"create_file"` or an
    /// `flm-agent` built-in name like `"write_file"`) is an active built-in tool under `caps`.
    #[must_use]
    pub fn is_active_builtin_tool_name(caps: Option<&Self>, tool_name: &str) -> bool {
        if caps
            .and_then(|c| c.enabled_tools.as_ref())
            .is_some_and(Vec::is_empty)
        {
            return false;
        }
        BuiltinTools::all_tools().iter().copied().any(|builtin| {
            let active = caps.is_none_or(|c| c.is_builtin_tool_active(builtin));
            active
                && (builtin.as_sdk_name() == tool_name
                    || builtin.flm_tool_names().contains(&tool_name))
        })
    }
}

/// Builder for [`CapabilitiesConfig`].
#[derive(Debug, Clone, Default)]
pub struct CapabilitiesConfigBuilder {
    inner: CapabilitiesConfig,
}

impl CapabilitiesConfigBuilder {
    /// Sets whether subagents are enabled.
    #[must_use]
    pub const fn enable_subagents(mut self, enable: bool) -> Self {
        self.inner.enable_subagents = enable;
        self
    }

    /// Sets the agent behavior (`Autonomous` or `Interactive`).
    #[must_use]
    pub const fn agent_behavior(mut self, behavior: AgentBehavior) -> Self {
        self.inner.agent_behavior = behavior;
        self
    }

    /// Sets the maximum subagent nesting depth.
    #[must_use]
    pub const fn max_subagent_depth(mut self, depth: usize) -> Self {
        self.inner.max_subagent_depth = Some(depth);
        self
    }

    /// Sets the enabled built-in tools allowlist.
    #[must_use]
    pub fn enabled_tools(mut self, tools: Vec<BuiltinTools>) -> Self {
        self.inner.enabled_tools = Some(tools);
        self
    }

    /// Sets the disabled built-in tools denylist.
    #[must_use]
    pub fn disabled_tools(mut self, tools: Vec<BuiltinTools>) -> Self {
        self.inner.disabled_tools = Some(tools);
        self
    }

    /// Sets the context compaction token threshold.
    #[must_use]
    pub const fn compaction_threshold(mut self, threshold: usize) -> Self {
        self.inner.compaction_threshold = Some(threshold);
        self
    }

    /// Sets the maximum MCP tool output size in bytes.
    #[must_use]
    pub const fn mcp_max_output_bytes(mut self, max_bytes: usize) -> Self {
        self.inner.mcp_max_output_bytes = Some(max_bytes);
        self
    }

    /// Sets the command execution timeout in milliseconds.
    #[must_use]
    pub const fn command_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.inner.command_timeout_ms = Some(timeout_ms);
        self
    }

    /// Sets the `run_command` tool configuration.
    #[must_use]
    pub const fn run_command_config(mut self, cfg: RunCommandConfig) -> Self {
        self.inner.run_command_config = Some(cfg);
        self
    }

    /// Finalizes the [`CapabilitiesConfig`].
    #[must_use]
    pub fn build(self) -> CapabilitiesConfig {
        self.inner
    }
}
