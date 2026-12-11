//! `agy-bridge`-compatible and Rust-native agent configuration types.
//!
//! Includes `AgentConfig`, `CapabilitiesConfig`, `CapabilityPreset`, `SandboxMode`, `BuiltinTools`,
//! `SystemInstructions`, `PolicyRule`, `Hooks`, `CompactionConfig`, `SubagentConfig`, `InlineSkill`,
//! and `JsonSchema`.

use std::{path::PathBuf, time::Duration};

use serde::{Deserialize, Serialize};

use super::models::{GeminiConfig, ModelSpec};

/// Fluent [`AgentConfigBuilder`] implementation.
pub mod builder;
/// Built-in tool capability presets, sandbox modes, and [`CapabilitiesConfig`].
pub mod capabilities;

pub use builder::AgentConfigBuilder;
use capabilities::default_true;
pub use capabilities::{
    AgentBehavior, BuiltinTools, CapabilitiesConfig, CapabilitiesConfigBuilder, CapabilityPreset,
    RunCommandConfig, SandboxMode,
};

/// Re-exported `models` submodule for `agy_bridge::config::models::*` drop-in compatibility.
pub mod models {
    pub use crate::sdk::models::{
        CANDIDATE_LOCAL_PROXY_PORTS, ComputeDevicePreference, CustomBackendSpec,
        DEFAULT_LOCAL_PROXY_URL, ENV_LOCAL_PROXY_URLS, GeminiConfig, GenerationConfig,
        HubModelSpec, LocalModelSpec, ModelConfig, ModelEntry, ModelSpec, ModelTransport,
        RemoteModelSpec, RemoteProtocol, ServiceTier, ThinkingLevel,
    };
}

/// Alias for [`SdkAgentConfig`] matching `agy_bridge::config::AgentConfig`.
pub type AgentConfig = SdkAgentConfig;

/// Default section title for templated system instructions.
pub const DEFAULT_SYSTEM_INSTRUCTION_SECTION_TITLE: &str = "user_system_instructions";

/// Default 1M-token context compaction threshold (`950,000` tokens).
pub const DEFAULT_COMPACTION_TOKEN_THRESHOLD: usize = 950_000;

/// Default 1M-token maximum context window (`1,000,000` tokens).
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 1_000_000;

const DEFAULT_FALLBACK_BUDGET_TOKENS: u32 = 1_000_000;
const DEFAULT_FALLBACK_WALL_CLOCK_TIMEOUT_MS: u64 = 3_600_000;

/// A labeled section within [`SystemInstructions::Templated`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemInstructionSection {
    /// Body text of the section.
    pub content: String,
    /// Section heading/label.
    #[serde(default = "default_section_title")]
    pub title: String,
}

fn default_section_title() -> String {
    DEFAULT_SYSTEM_INSTRUCTION_SECTION_TITLE.to_owned()
}

/// System instruction configuration (`Custom` replacement or `Templated` identity + sections).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SystemInstructions {
    /// Replace the default system instructions with custom text.
    Custom(String),
    /// Override identity and/or append structured sections to the system prompt.
    Templated {
        /// Optional persona/identity string.
        #[serde(default)]
        identity: Option<String>,
        /// Structured instruction sections appended to the prompt.
        #[serde(default)]
        sections: Vec<SystemInstructionSection>,
    },
}

impl SystemInstructions {
    /// Creates custom system instructions from plain text.
    #[must_use]
    pub fn custom(text: impl Into<String>) -> Self {
        Self::Custom(text.into())
    }

    /// Renders these instructions into a prompt string.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::Custom(text) => text.clone(),
            Self::Templated { identity, sections } => {
                let mut out = String::new();
                if let Some(id) = identity
                    && !id.trim().is_empty()
                {
                    out.push_str(id.trim());
                }
                for sec in sections {
                    if !out.is_empty() {
                        out.push_str("\n\n");
                    }
                    out.push_str("## ");
                    out.push_str(sec.title.trim());
                    out.push('\n');
                    out.push_str(sec.content.trim());
                }
                out
            }
        }
    }
}

impl From<&str> for SystemInstructions {
    fn from(s: &str) -> Self {
        Self::custom(s)
    }
}

impl From<String> for SystemInstructions {
    fn from(s: String) -> Self {
        Self::custom(s)
    }
}

impl From<&String> for SystemInstructions {
    fn from(s: &String) -> Self {
        Self::custom(s.clone())
    }
}

/// Strongly-typed JSON Schema wrapper for structured output (`response_schema`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct JsonSchema(serde_json::Value);

impl JsonSchema {
    /// Wraps a raw `serde_json::Value` as a `JsonSchema`.
    #[must_use]
    pub const fn new(value: serde_json::Value) -> Self {
        Self(value)
    }

    /// Constructs a `JsonSchema` from any type implementing `schemars::JsonSchema`.
    #[must_use]
    pub fn from_schema<T: schemars::JsonSchema>() -> Self {
        let spec = crate::tool::ToolSpec::from_schema::<T>(
            crate::types::ToolName::new("response_schema"),
            "structured output",
        );
        Self(spec.parameters)
    }

    /// Returns a reference to the inner JSON Schema object.
    #[must_use]
    pub const fn as_value(&self) -> &serde_json::Value {
        &self.0
    }

    /// Validates that the schema is a JSON object at the top level.
    ///
    /// # Errors
    /// Returns a static error string if the value is not a JSON object.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.0.is_object() {
            Ok(())
        } else {
            Err("JSON Schema must be a JSON object at the top level")
        }
    }
}

/// Context compaction configuration (`agy-bridge` `CompactionConfig` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionConfig {
    /// Token threshold at which context compaction triggers.
    pub token_threshold: usize,
    /// Maximum context window tokens.
    pub max_context_tokens: usize,
    /// Optional custom summary prompt override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_prompt_override: Option<String>,
    /// Whether to use model-reported token counts.
    #[serde(default = "default_true")]
    pub use_model_reported_token_count: bool,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self::one_million()
    }
}

impl CompactionConfig {
    /// Creates a 1M-token context compaction configuration (`950,000` trigger / `1,000,000` max).
    #[must_use]
    pub const fn one_million() -> Self {
        Self {
            token_threshold: DEFAULT_COMPACTION_TOKEN_THRESHOLD,
            max_context_tokens: DEFAULT_MAX_CONTEXT_TOKENS,
            summary_prompt_override: None,
            use_model_reported_token_count: true,
        }
    }
}

/// Execution budget configuration for an agent turn (`max_steps`, `max_tool_calls`, `token_budget`, `wall_clock_timeout`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetConfig {
    /// Maximum reasoning/tool steps per turn.
    pub max_steps: usize,
    /// Maximum total tool calls per turn.
    pub max_tool_calls: usize,
    /// Maximum tokens generated per turn.
    pub token_budget: u32,
    /// Maximum wall-clock duration per turn in milliseconds.
    pub wall_clock_timeout_ms: u64,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        let def = crate::agent_loop::AgentBudgets::default();
        let token_budget =
            u32::try_from(def.token_budget).unwrap_or(DEFAULT_FALLBACK_BUDGET_TOKENS);
        let wall_clock_timeout_ms = u64::try_from(def.wall_clock_timeout.as_millis())
            .unwrap_or(DEFAULT_FALLBACK_WALL_CLOCK_TIMEOUT_MS);
        Self {
            max_steps: def.max_steps,
            max_tool_calls: def.max_tool_calls,
            token_budget,
            wall_clock_timeout_ms,
        }
    }
}

impl BudgetConfig {
    /// Creates a new default `BudgetConfig`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Converts this `BudgetConfig` into [`crate::agent_loop::AgentBudgets`].
    #[must_use]
    pub fn to_agent_budgets(&self) -> crate::agent_loop::AgentBudgets {
        crate::agent_loop::AgentBudgets {
            max_steps: self.max_steps,
            max_tool_calls: self.max_tool_calls,
            token_budget: self.token_budget as usize,
            wall_clock_timeout: Duration::from_millis(self.wall_clock_timeout_ms),
            ..crate::agent_loop::AgentBudgets::default()
        }
    }
}

/// Inline skill definition (`name`, `description`, `instructions`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineSkill {
    /// Skill identifier slug.
    pub name: String,
    /// Short summary description of when to use the skill.
    pub description: String,
    /// Full markdown instructions body.
    pub instructions: String,
}

impl InlineSkill {
    /// Creates a new `InlineSkill`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        instructions: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            instructions: instructions.into(),
        }
    }
}

/// Skills inheritance configuration for a custom subagent (`Inherit`, `Disabled`, `Override`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentSkillsConfig {
    /// Inherit the parent agent's skills.
    #[default]
    Inherit,
    /// Disable all skills for this subagent.
    Disabled,
    /// Override with a custom list of skill paths and inline skills.
    Override {
        /// Skill file/directory paths.
        #[serde(default)]
        skills_paths: Vec<PathBuf>,
        /// Inline skill definitions.
        #[serde(default)]
        inline_skills: Vec<InlineSkill>,
    },
}

/// Custom subagent definition (`agy-bridge` `SubagentConfig` compatibility).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubagentConfig {
    /// Unique subagent role/type name.
    pub name: String,
    /// Description of what the subagent does.
    pub description: String,
    /// System prompt for the subagent.
    pub system_prompt: String,
    /// Optional model override for the subagent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Optional capability overrides for the subagent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<CapabilitiesConfig>,
    /// Skills inheritance mode.
    #[serde(default)]
    pub skills_config: SubagentSkillsConfig,
}

/// Controls whether an agent session resumes an existing conversation or starts fresh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionContinuationMode {
    /// Resume an existing conversation trajectory.
    Resume,
    /// Resume an existing conversation if found, or create a new one (default).
    #[default]
    CreateOrResume,
    /// Always create a new conversation trajectory.
    CreateOnly,
}

/// API retry configuration (`agy-bridge` compatibility).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelAPIRetryConfig {
    /// Maximum retries for transient API errors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_retries: Option<u32>,
    /// Initial backoff sleep duration in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_sleep_duration_ms: Option<u32>,
    /// Exponential backoff multiplier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exponential_multiplier: Option<f64>,
    /// Jitter range in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jitter_range: Option<f64>,
}

/// Combined model & API retry configuration (`agy-bridge` compatibility).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RetryConfig {
    /// API retry parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_retry: Option<ModelAPIRetryConfig>,
    /// Maximum retries for malformed model outputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_retries: Option<u32>,
}

pub use super::{
    mcp_triggers::{
        McpServer, McpSseServer, McpStdioServer, McpStreamableHttpServer, TriggerConfig,
        TriggerEntry, TriggerSet,
    },
    middleware::{
        AskUserHandler, AsyncAskUserHandler, HookCallback, HookEntry, HookPoint, HookResult,
        HookSet, Hooks, OnCompactionContext, OnInteractionContext, OnSessionEndContext,
        OnSessionStartContext, OnToolErrorContext, PolicyDecision, PolicyRule, PolicySet,
        PostToolCallContext, PostTurnContext, PreToolCallContext, PreToolCallDecideContext,
        PreTurnContext, SessionContext, StopArgs, StopDecision, StopHookResult, ToolErrorContext,
        ask_user, confirm_run_command, safe_defaults,
    },
};

fn default_policies() -> Vec<PolicyRule> {
    vec![confirm_run_command(), PolicyRule::AllowAll]
}

/// Full configuration for creating an embedded [`super::Agent`] (`agy-bridge` `AgentConfig` drop-in
/// + programmatic `ModelSpec` and multi-model failover).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdkAgentConfig {
    /// Explicit model identifier string configured by the caller.
    #[serde(default)]
    pub model: String,
    /// Optional programmatic [`ModelSpec`] (local path, Hugging Face Hub repo, remote SSE URL, or custom backend).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_spec: Option<ModelSpec>,
    /// Optional ordered list of fallback [`ModelSpec`]s used for automatic failover on model/endpoint errors.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_models: Vec<ModelSpec>,
    /// Optional dedicated [`ModelSpec`] used for context compaction summarization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction_model: Option<ModelSpec>,
    /// Optional API key override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Optional system instructions (custom text or templated sections).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_instructions: Option<SystemInstructions>,
    /// Agent capability toggles (built-in tool allowlists, subagent support, compaction threshold).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<CapabilitiesConfig>,
    /// Workspace directories the agent is permitted to access.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workspaces: Vec<PathBuf>,
    /// Custom tool definitions exposed to the agent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<llm_tool::ToolDefinition>,
    /// Policy rules evaluated before each tool call.
    #[serde(default = "default_policies")]
    pub policies: Vec<PolicyRule>,
    /// Lifecycle hook metadata entries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hooks: Vec<HookEntry>,
    /// Configured MCP servers (`Stdio`, `Sse`, `StreamableHttp`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mcp_servers: Vec<McpServer>,
    /// Autonomous triggers (`SubagentWakeup`, `Timer`, `Cron`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<TriggerEntry>,
    /// Paths to `SKILL.md` files or directories loaded into the agent.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        rename = "skills_paths"
    )]
    pub skills: Vec<PathBuf>,
    /// Inline skills injected into the agent's system prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inline_skills: Vec<InlineSkill>,
    /// Optional conversation ID to resume or bind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
    /// Optional directory where conversation trajectory state is persisted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_dir: Option<PathBuf>,
    /// Optional application data directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_data_dir: Option<PathBuf>,
    /// Optional JSON Schema for structured output responses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<JsonSchema>,
    /// Optional Gemini / proxy model backend configuration (`agy-bridge` compatibility).
    #[serde(
        default,
        rename = "gemini_config",
        skip_serializing_if = "Option::is_none"
    )]
    pub gemini: Option<GeminiConfig>,
    /// Optional initial conversation history injected before the first turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_history: Vec<super::types::ConversationMessage>,
    /// Optional retry configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_config: Option<RetryConfig>,
    /// Optional execution budget limits (`max_steps`, `max_tool_calls`, `token_budget`, `wall_clock_timeout`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_config: Option<BudgetConfig>,
    /// Optional context compaction configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction_config: Option<CompactionConfig>,
    /// Custom subagent definitions available to this agent.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subagents: Vec<SubagentConfig>,
    /// Session continuation strategy (`Resume`, `CreateOrResume`, `CreateOnly`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_continuation_mode: Option<SessionContinuationMode>,
}

impl Default for SdkAgentConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            model_spec: None,
            fallback_models: Vec::new(),
            compaction_model: None,
            api_key: None,
            system_instructions: None,
            capabilities: None,
            workspaces: Vec::new(),
            tools: Vec::new(),
            policies: default_policies(),
            hooks: Vec::new(),
            mcp_servers: Vec::new(),
            triggers: Vec::new(),
            skills: Vec::new(),
            inline_skills: Vec::new(),
            conversation_id: None,
            save_dir: None,
            app_data_dir: None,
            response_schema: None,
            gemini: None,
            initial_history: Vec::new(),
            retry_config: None,
            budget_config: None,
            compaction_config: None,
            subagents: Vec::new(),
            session_continuation_mode: None,
        }
    }
}

impl SdkAgentConfig {
    /// Creates an [`AgentConfigBuilder`] for ergonomic chained construction.
    #[must_use]
    pub fn builder() -> AgentConfigBuilder {
        AgentConfigBuilder::default()
    }

    /// Resolves the primary [`ModelSpec`] from `self.model_spec`, `self.gemini`, or `self.model`.
    ///
    /// # Errors
    /// Returns an error string if no model or [`ModelSpec`] was configured.
    pub fn resolved_primary_model_spec(&self) -> Result<ModelSpec, String> {
        if let Some(ref spec) = self.model_spec {
            return Ok(spec.clone());
        }
        ModelSpec::from_gemini_config(self.gemini.as_ref(), &self.model, self.api_key.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_presets_and_sandbox_modes() {
        let ro = CapabilitiesConfig::from_preset(CapabilityPreset::ReadOnly);
        assert_eq!(ro.enabled_tools, Some(BuiltinTools::read_only().to_vec()));
        assert!(ro.validate().is_ok());

        let cmd = RunCommandConfig::default().with_sandbox_mode(SandboxMode::Enabled);
        assert!(cmd.enable_sandbox);
        assert_eq!(cmd.sandbox_mode(), SandboxMode::Enabled);

        let cfg = AgentConfig::builder()
            .remote_model("http://127.0.0.1:8080/v1", "qwen3.5-4b")
            .api_key("sk-test")
            .capabilities(CapabilitiesConfig::from_preset(
                CapabilityPreset::CustomToolsOnly,
            ))
            .build();
        assert_eq!(cfg.model, "qwen3.5-4b");
        if let Some(ModelSpec::Remote(ref r)) = cfg.model_spec {
            assert_eq!(r.api_key.as_deref(), Some("sk-test"));
        } else {
            panic!("expected Remote model_spec");
        }
    }

    #[tokio::test]
    async fn sdk_agent_config_has_no_implicit_cloud_model_default_and_fails_loudly() {
        let default_cfg = SdkAgentConfig::default();
        assert_eq!(default_cfg.model, "");
        assert_eq!(super::super::models::ModelEntry::default().name, "");
        assert_eq!(CapabilitiesConfig::default().image_model, "");
        assert!(
            default_cfg.resolved_primary_model_spec().is_err(),
            "omitting model and model_spec must fail loudly"
        );

        let build_err = super::super::Agent::builder()
            .build()
            .await
            .expect_err("building Agent without model or model_spec must fail loudly");
        assert!(
            matches!(build_err, super::super::Error::InvalidConfig { .. }),
            "expected Error::InvalidConfig, got {build_err:?}"
        );
    }
}
