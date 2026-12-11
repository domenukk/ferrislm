//! Fluent [`AgentConfigBuilder`] for constructing [`SdkAgentConfig`].

use std::path::PathBuf;

use super::{
    super::{
        models::{GeminiConfig, ModelSpec},
        types::ConversationMessage,
    },
    BudgetConfig, CapabilitiesConfig, CompactionConfig, HookEntry, InlineSkill, JsonSchema,
    McpServer, PolicyRule, RetryConfig, SdkAgentConfig, SessionContinuationMode, SubagentConfig,
    SystemInstructions, TriggerEntry,
};

/// Builder for [`SdkAgentConfig`] (`AgentConfig::builder()`).
#[derive(Debug, Clone, Default)]
pub struct AgentConfigBuilder {
    pub(super) config: SdkAgentConfig,
}

impl AgentConfigBuilder {
    /// Sets the model identifier string.
    #[must_use]
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.config.model = model.into();
        self
    }

    /// Sets a programmatic [`ModelSpec`] (local path, Hugging Face Hub repo, remote endpoint, or custom backend).
    #[must_use]
    pub fn model_spec(mut self, spec: ModelSpec) -> Self {
        self.config.model = spec.model_id();
        self.config.model_spec = Some(spec);
        self
    }

    /// Configures a local model loaded from a directory or `.gguf` file on disk.
    #[must_use]
    pub fn local_model_path(self, path: impl Into<PathBuf>) -> Self {
        self.model_spec(ModelSpec::local_path(path))
    }

    /// Configures a model loaded (and auto-downloaded if needed) from Hugging Face Hub or a short alias.
    #[must_use]
    pub fn hub_model(self, repo_or_alias: impl Into<String>) -> Self {
        self.model_spec(ModelSpec::hub(repo_or_alias))
    }

    /// Configures a remote HTTP/HTTPS SSE model endpoint.
    #[must_use]
    pub fn remote_model(
        self,
        endpoint_url: impl Into<String>,
        model_id: impl Into<String>,
    ) -> Self {
        self.model_spec(ModelSpec::remote(endpoint_url, model_id))
    }

    /// Configures ordered fallback [`ModelSpec`]s for automatic failover.
    #[must_use]
    pub fn fallback_models(mut self, fallbacks: impl IntoIterator<Item = ModelSpec>) -> Self {
        self.config.fallback_models = fallbacks.into_iter().collect();
        self
    }

    /// Configures a dedicated [`ModelSpec`] for context compaction summarization.
    #[must_use]
    pub fn compaction_model(mut self, spec: ModelSpec) -> Self {
        self.config.compaction_model = Some(spec);
        self
    }

    /// Sets the API key.
    #[must_use]
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        let key_str = api_key.into();
        if let Some(ref mut spec) = self.config.model_spec {
            spec.set_api_key(key_str.clone());
        }
        self.config.api_key = Some(key_str);
        self
    }

    /// Sets the system instructions.
    #[must_use]
    pub fn system_instructions(mut self, instructions: impl Into<SystemInstructions>) -> Self {
        self.config.system_instructions = Some(instructions.into());
        self
    }

    /// Sets the capabilities configuration.
    #[must_use]
    pub fn capabilities(mut self, capabilities: CapabilitiesConfig) -> Self {
        self.config.capabilities = Some(capabilities);
        self
    }

    /// Sets the permitted workspace directories.
    #[must_use]
    pub fn workspaces(mut self, workspaces: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        self.config.workspaces = workspaces.into_iter().map(Into::into).collect();
        self
    }

    /// Sets tool definitions on the config.
    #[must_use]
    pub fn tools(
        mut self,
        tools: impl IntoIterator<Item = impl Into<llm_tool::ToolDefinition>>,
    ) -> Self {
        self.config.tools = tools.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the policy rules evaluated before tool execution.
    #[must_use]
    pub fn policies(mut self, policies: impl IntoIterator<Item = impl Into<PolicyRule>>) -> Self {
        self.config.policies = policies.into_iter().map(Into::into).collect();
        self
    }

    /// Sets hook metadata entries on the config.
    #[must_use]
    pub fn hooks(mut self, hooks: impl IntoIterator<Item = HookEntry>) -> Self {
        self.config.hooks = hooks.into_iter().collect();
        self
    }

    /// Sets MCP servers (`McpServer::stdio`, `McpServer::sse`, `McpServer::streamable_http`).
    #[must_use]
    pub fn mcp_servers(mut self, servers: impl IntoIterator<Item = McpServer>) -> Self {
        self.config.mcp_servers = servers.into_iter().collect();
        self
    }

    /// Sets autonomous triggers (`TriggerEntry`).
    #[must_use]
    pub fn triggers(mut self, triggers: impl IntoIterator<Item = TriggerEntry>) -> Self {
        self.config.triggers = triggers.into_iter().collect();
        self
    }

    /// Sets the skill paths loaded into the agent.
    #[must_use]
    pub fn skills(mut self, skills: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        self.config.skills = skills.into_iter().map(Into::into).collect();
        self
    }

    /// Sets inline skills injected into the agent's system prompt.
    #[must_use]
    pub fn inline_skills(mut self, skills: impl IntoIterator<Item = InlineSkill>) -> Self {
        self.config.inline_skills = skills.into_iter().collect();
        self
    }

    /// Sets the conversation ID to resume or bind.
    #[must_use]
    pub fn conversation_id(mut self, id: impl Into<String>) -> Self {
        self.config.conversation_id = Some(id.into());
        self
    }

    /// Sets the save directory for conversation persistence.
    #[must_use]
    pub fn save_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.config.save_dir = Some(dir.into());
        self
    }

    /// Sets the structured output JSON Schema.
    #[must_use]
    pub fn response_schema(mut self, schema: JsonSchema) -> Self {
        self.config.response_schema = Some(schema);
        self
    }

    /// Sets the `GeminiConfig`.
    #[must_use]
    pub fn gemini(mut self, gemini: GeminiConfig) -> Self {
        self.config.gemini = Some(gemini);
        self
    }

    /// Sets the initial conversation history.
    #[must_use]
    pub fn initial_history(
        mut self,
        history: impl IntoIterator<Item = impl Into<ConversationMessage>>,
    ) -> Self {
        self.config.initial_history = history.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the retry configuration.
    #[must_use]
    pub const fn retry_config(mut self, retry: RetryConfig) -> Self {
        self.config.retry_config = Some(retry);
        self
    }

    /// Sets the execution budget configuration.
    #[must_use]
    pub const fn budget_config(mut self, budget: BudgetConfig) -> Self {
        self.config.budget_config = Some(budget);
        self
    }

    /// Sets the context compaction configuration.
    #[must_use]
    pub fn compaction_config(mut self, compaction: CompactionConfig) -> Self {
        self.config.compaction_config = Some(compaction);
        self
    }

    /// Sets custom subagent definitions.
    #[must_use]
    pub fn subagents(mut self, subagents: impl IntoIterator<Item = SubagentConfig>) -> Self {
        self.config.subagents = subagents.into_iter().collect();
        self
    }

    /// Sets the session continuation mode.
    #[must_use]
    pub const fn session_continuation_mode(mut self, mode: SessionContinuationMode) -> Self {
        self.config.session_continuation_mode = Some(mode);
        self
    }

    /// Finalizes and returns the [`SdkAgentConfig`].
    #[must_use]
    pub fn build(self) -> SdkAgentConfig {
        self.config
    }
}
