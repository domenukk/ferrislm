//! Fluent [`AgentBuilder`] with in-place [`ModelSpec`] mutation (`L176.D.1`).

use std::{
    collections::HashSet,
    fmt,
    future::{Future, IntoFuture},
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::Duration,
};

use tokio::sync::Notify;

use super::{
    super::{
        config::{
            AskUserHandler, AsyncAskUserHandler, BudgetConfig, CapabilitiesConfig, Hooks,
            InlineSkill, JsonSchema, McpServer, OnSessionStartContext, PolicyRule, SdkAgentConfig,
            SessionContext, SystemInstructions, TriggerEntry,
        },
        models::{
            GeminiConfig, HubModelSpec, LocalModelSpec, ModelSpec, RemoteModelSpec, ThinkingLevel,
        },
        remote_backend::{resolve_model_spec_with_fallbacks, resolve_single_model_spec},
        tools_ext::IntoAgentTools,
        types::{ConversationMessage, Error, UsageMetadata},
    },
    AgentHandle, AgyBridge, allocate_agent_id,
    registry_init::{assemble_agent_tool_registry, load_initial_or_saved_messages},
};
use crate::{
    backend::InferenceBackend, message::Role, permission::Permission, policy::Policy,
    registry::ToolRegistry, tool::Tool,
};

const DEFAULT_FALLBACK_WALL_CLOCK_TIMEOUT_MS: u64 = 3_600_000;

/// Builder for constructing an [`AgentHandle`] (`Agent`).
///
/// Can be created either via [`super::Agent::builder()`] (standalone) or [`AgyBridge::agent`].
/// Implements [`IntoFuture`] so callers can either `.build().await` or `.await` directly.
pub struct AgentBuilder {
    pub(crate) bridge: Option<AgyBridge>,
    pub(crate) config: SdkAgentConfig,
    pub(crate) custom_registry: Option<ToolRegistry>,
    pub(crate) custom_tool_names: HashSet<String>,
    pub(crate) pending_reg_err: Option<Error>,
    pub(crate) hooks: Option<Hooks>,
    pub(crate) policy_handler: Option<Arc<dyn AskUserHandler>>,
}

impl fmt::Debug for AgentBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentBuilder")
            .field("config", &self.config)
            .field("custom_tools_count", &self.custom_tool_names.len())
            .field("has_hooks", &self.hooks.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for AgentBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentBuilder {
    /// Creates a new standalone `AgentBuilder` with default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bridge: None,
            config: SdkAgentConfig::default(),
            custom_registry: None,
            custom_tool_names: HashSet::new(),
            pending_reg_err: None,
            hooks: None,
            policy_handler: None,
        }
    }

    /// Returns a shared reference to the currently configured [`ModelSpec`], if set.
    #[must_use]
    pub const fn configured_model_spec(&self) -> Option<&ModelSpec> {
        self.config.model_spec.as_ref()
    }

    /// Returns a shared reference to the accumulated [`SdkAgentConfig`].
    #[must_use]
    pub const fn configured_agent_config(&self) -> &SdkAgentConfig {
        &self.config
    }

    fn ensure_custom_registry(&mut self) -> &mut ToolRegistry {
        self.custom_registry
            .get_or_insert_with(|| ToolRegistry::new(Policy::default_desktop()))
    }

    /// Attaches a tool registry (accepts either [`crate::ToolRegistry`] or [`llm_tool::ToolRegistry`]).
    #[must_use]
    pub fn tools(mut self, registry: impl IntoAgentTools) -> Self {
        match registry.into_agent_tools() {
            Ok((reg, names)) => {
                self.custom_tool_names.extend(names);
                self.custom_registry = Some(reg);
            }
            Err(err) => {
                self.pending_reg_err = Some(Error::from(err));
            }
        }
        self
    }

    /// Registers a single `#[llm_tool]` / [`llm_tool::RustTool`] directly on this agent.
    #[must_use]
    pub fn tool<T: llm_tool::RustTool + Send + Sync + 'static>(mut self, tool: T) -> Self {
        let name = T::NAME.to_owned();
        if let Err(err) = self.ensure_custom_registry().register_rust_tool(tool) {
            self.pending_reg_err = Some(Error::from(err));
        } else {
            self.custom_tool_names.insert(name);
        }
        self
    }

    /// Alias for [`Self::tool`].
    #[must_use]
    pub fn register_tool<T: llm_tool::RustTool + Send + Sync + 'static>(self, tool: T) -> Self {
        self.tool(tool)
    }

    /// Registers a single `#[llm_tool]` / [`llm_tool::RustTool`] with a custom [`Permission`].
    #[must_use]
    pub fn tool_with_permission<T: llm_tool::RustTool + Send + Sync + 'static>(
        mut self,
        tool: T,
        permission: Permission,
    ) -> Self {
        let name = T::NAME.to_owned();
        if let Err(err) = self
            .ensure_custom_registry()
            .register_inner_with_permission(crate::tool::SharedRustTool(Arc::new(tool)), permission)
        {
            self.pending_reg_err = Some(Error::from(err));
        } else {
            self.custom_tool_names.insert(name);
        }
        self
    }

    /// Registers any [`crate::tool::Tool`] implementation directly on this agent.
    #[must_use]
    pub fn custom_tool<T: Tool + 'static>(mut self, tool: T) -> Self {
        let name = tool.name().as_str().to_owned();
        if let Err(err) = self.ensure_custom_registry().register(tool) {
            self.pending_reg_err = Some(Error::from(err));
        } else {
            self.custom_tool_names.insert(name);
        }
        self
    }

    /// Registers an inline strongly-typed async closure tool with automatic JSON Schema generation.
    #[must_use]
    pub fn tool_fn<Args, Out, F, Fut>(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        handler: F,
    ) -> Self
    where
        Args: serde::de::DeserializeOwned + schemars::JsonSchema + Send + 'static,
        Out: Into<String> + Send + 'static,
        F: Fn(Args) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Out, String>> + Send + 'static,
    {
        let name_str = name.into();
        if let Err(err) =
            self.ensure_custom_registry()
                .register_fn(name_str.clone(), description, handler)
        {
            self.pending_reg_err = Some(Error::from(err));
        } else {
            self.custom_tool_names.insert(name_str);
        }
        self
    }

    /// Attaches [`Hooks`] for pre/post-tool and error middleware callbacks.
    #[must_use]
    pub fn hooks(mut self, hooks: Hooks) -> Self {
        self.hooks = Some(hooks);
        self
    }

    /// Attaches a custom [`AskUserHandler`] for interactive tool confirmations.
    #[must_use]
    pub fn policy_handler(mut self, handler: impl AskUserHandler + 'static) -> Self {
        self.policy_handler = Some(Arc::new(handler));
        self
    }

    /// Attaches an async closure or [`AsyncAskUserHandler`] for `PolicyRule::AskUser`.
    #[must_use]
    pub fn async_policy_handler(
        mut self,
        _handler_id: impl Into<String>,
        handler: impl AsyncAskUserHandler + 'static,
    ) -> Self {
        self.policy_handler = Some(Arc::new(
            super::super::middleware::AsyncAskUserHandlerBridge(Arc::new(handler)),
        ));
        self
    }

    /// Attaches a [`llm_tool::ToolContext`] (`SharedState` + typed extensions) to this agent's tools.
    #[must_use]
    pub fn tool_context(mut self, ctx: llm_tool::ToolContext) -> Self {
        self.ensure_custom_registry().set_tool_context(ctx);
        self
    }

    /// Attaches an [`llm_tool::SharedState`] store shared across all tool invocations on this agent.
    #[must_use]
    pub fn with_shared_state(mut self, state: llm_tool::SharedState) -> Self {
        let reg = self.ensure_custom_registry();
        let next_ctx = reg.tool_context().clone().with_shared_state(state);
        reg.set_tool_context(next_ctx);
        self
    }

    /// Inserts a typed key-value entry into the agent's [`llm_tool::SharedState`].
    #[must_use]
    pub fn with_state<V: serde::Serialize>(mut self, key: &str, value: V) -> Self {
        match serde_json::to_value(value) {
            Ok(json_val) => {
                if let Err(err) = self
                    .ensure_custom_registry()
                    .tool_context()
                    .set_state(key, json_val)
                {
                    tracing::warn!(error = %err, "failed setting SharedState entry in AgentBuilder");
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing SharedState value in AgentBuilder");
            }
        }
        self
    }

    /// Inserts a typed extension `T` into the agent's [`llm_tool::ToolContext`] (`ctx.get_ext::<T>()`).
    #[must_use]
    pub fn with_ext<T: Clone + Send + Sync + 'static>(mut self, value: T) -> Self {
        if let Err(err) = self.ensure_custom_registry().set_ext(value) {
            tracing::warn!(error = %err, "failed attaching extension to ToolContext");
        }
        self
    }

    /// Configures MCP servers on this agent.
    #[must_use]
    pub fn mcp_servers(mut self, servers: impl IntoIterator<Item = McpServer>) -> Self {
        self.config.mcp_servers = servers.into_iter().collect();
        self
    }

    /// Configures autonomous triggers on this agent.
    #[must_use]
    pub fn triggers(mut self, triggers: impl IntoIterator<Item = TriggerEntry>) -> Self {
        self.config.triggers = triggers.into_iter().collect();
        self
    }

    /// Sets the conversation ID to resume or bind.
    #[must_use]
    pub fn conversation_id(mut self, id: impl Into<String>) -> Self {
        self.config.conversation_id = Some(id.into());
        self
    }

    /// Sets the directory where conversation history is persisted.
    #[must_use]
    pub fn save_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.config.save_dir = Some(dir.into());
        self
    }

    /// Sets the model identifier string.
    #[must_use]
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.config.model = model.into();
        self
    }

    /// Sets a programmatic [`ModelSpec`] (local weight path, Hugging Face Hub repo, remote SSE URL, or custom backend).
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

    /// Configures a local model from a detailed [`LocalModelSpec`].
    #[must_use]
    pub fn local_model(self, spec: LocalModelSpec) -> Self {
        self.model_spec(ModelSpec::LocalPath(spec))
    }

    /// Configures a model loaded (and auto-downloaded if needed) from Hugging Face Hub or a short alias.
    #[must_use]
    pub fn hub_model(self, repo_or_alias: impl Into<String>) -> Self {
        self.model_spec(ModelSpec::hub(repo_or_alias))
    }

    /// Configures a Hugging Face Hub model from a detailed [`HubModelSpec`].
    #[must_use]
    pub fn hub_model_spec(self, spec: HubModelSpec) -> Self {
        self.model_spec(ModelSpec::Hub(spec))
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

    /// Configures a remote model from a detailed [`RemoteModelSpec`].
    #[must_use]
    pub fn remote_model_spec(self, spec: RemoteModelSpec) -> Self {
        self.model_spec(ModelSpec::Remote(spec))
    }

    /// Configures an `OpenAI` `/v1/chat/completions` model.
    #[must_use]
    pub fn openai_model(self, model_id: impl Into<String>) -> Self {
        self.model_spec(ModelSpec::openai(model_id))
    }

    /// Alias for [`Self::openai_model`].
    #[must_use]
    pub fn openai(self, model_id: impl Into<String>) -> Self {
        self.openai_model(model_id)
    }

    /// Configures an OpenAI-compatible model at `base_url` (vLLM, Ollama, `flm-serve`, `OpenRouter`, Groq).
    #[must_use]
    pub fn openai_compatible_model(
        self,
        base_url: impl Into<String>,
        model_id: impl Into<String>,
    ) -> Self {
        self.model_spec(ModelSpec::openai_compatible(base_url, model_id))
    }

    /// Alias for [`Self::openai_compatible_model`].
    #[must_use]
    pub fn openai_compatible(
        self,
        base_url: impl Into<String>,
        model_id: impl Into<String>,
    ) -> Self {
        self.openai_compatible_model(base_url, model_id)
    }

    /// Configures a Google Gemini REST/SSE model.
    #[must_use]
    pub fn gemini_model(self, model_id: impl Into<String>) -> Self {
        self.model_spec(ModelSpec::gemini(model_id))
    }

    /// Configures an Anthropic `/v1/messages` model.
    #[must_use]
    pub fn anthropic_model(self, model_id: impl Into<String>) -> Self {
        self.model_spec(ModelSpec::anthropic(model_id))
    }

    /// Alias for [`Self::anthropic_model`].
    #[must_use]
    pub fn anthropic(self, model_id: impl Into<String>) -> Self {
        self.anthropic_model(model_id)
    }

    /// Configures a model routed through a local proxy URL.
    #[must_use]
    pub fn local_proxy(self, endpoint_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        self.model_spec(ModelSpec::local_proxy(endpoint_url, model_id))
    }

    /// Configures a model routed through an auto-discovered local proxy instance.
    #[must_use]
    pub fn local_proxy_model(self, model_id: impl Into<String>) -> Self {
        self.model_spec(ModelSpec::local_proxy_auto(model_id))
    }

    /// Alias for [`Self::local_proxy_model`].
    #[must_use]
    pub fn local_proxy_auto(self, model_id: impl Into<String>) -> Self {
        self.local_proxy_model(model_id)
    }

    /// Attaches a custom `Arc<dyn InferenceBackend>` directly.
    #[must_use]
    pub fn backend(self, backend: Arc<dyn InferenceBackend>) -> Self {
        self.model_spec(ModelSpec::backend(backend))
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

    /// Mutates the remote or Hub endpoint URL in place without cloning [`ModelSpec`].
    #[must_use]
    pub fn endpoint(mut self, url: impl Into<String>) -> Self {
        let url_str = url.into();
        if let Some(ref mut spec) = self.config.model_spec {
            spec.set_base_url(url_str);
        } else {
            self.ensure_gemini_config().base_url = Some(url_str);
        }
        self
    }

    /// Alias for [`Self::endpoint`].
    #[must_use]
    pub fn base_url(self, url: impl Into<String>) -> Self {
        self.endpoint(url)
    }

    /// Sets the API key for remote model requests, mutating `model_spec` in place without cloning.
    #[must_use]
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        let key_str = key.into();
        if let Some(ref mut spec) = self.config.model_spec {
            spec.set_api_key(key_str.clone());
        }
        self.config.api_key = Some(key_str);
        self
    }

    fn ensure_gemini_config(&mut self) -> &mut GeminiConfig {
        self.config.gemini.get_or_insert_with(GeminiConfig::new)
    }

    fn ensure_budget_config(&mut self) -> &mut BudgetConfig {
        self.config
            .budget_config
            .get_or_insert_with(BudgetConfig::new)
    }

    /// Sets the thinking level on the active model spec in place.
    #[must_use]
    pub fn thinking_level(mut self, level: ThinkingLevel) -> Self {
        if let Some(ref mut spec) = self.config.model_spec {
            spec.set_thinking_level(level);
        } else {
            self.ensure_gemini_config()
                .models
                .default
                .generation
                .thinking_level = Some(level);
        }
        self
    }

    /// Sets the sampling temperature on the active model spec in place.
    #[must_use]
    pub fn temperature(mut self, temp: f32) -> Self {
        if let Some(ref mut spec) = self.config.model_spec {
            spec.set_temperature(temp);
        } else {
            self.ensure_gemini_config()
                .models
                .default
                .generation
                .temperature = Some(temp);
        }
        self
    }

    /// Sets the maximum output tokens per generation step on the active model spec in place.
    #[must_use]
    pub fn max_output_tokens(mut self, max_tokens: u32) -> Self {
        if let Some(ref mut spec) = self.config.model_spec {
            spec.set_max_output_tokens(max_tokens);
        } else {
            self.ensure_gemini_config()
                .models
                .default
                .generation
                .max_output_tokens = Some(max_tokens);
        }
        self
    }

    /// Sets the system instructions for the agent.
    #[must_use]
    pub fn system_instructions(mut self, instructions: impl Into<SystemInstructions>) -> Self {
        self.config.system_instructions = Some(instructions.into());
        self
    }

    /// Sets the capabilities configuration for the agent.
    #[must_use]
    pub fn capabilities(mut self, capabilities: CapabilitiesConfig) -> Self {
        self.config.capabilities = Some(capabilities);
        self
    }

    /// Adds a single workspace directory to the agent's permitted filesystem scope.
    #[must_use]
    pub fn workspace(mut self, workspace: impl Into<PathBuf>) -> Self {
        self.config.workspaces.push(workspace.into());
        self
    }

    /// Appends workspace directories to the agent's permitted filesystem scope.
    #[must_use]
    pub fn workspaces(mut self, workspaces: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        self.config
            .workspaces
            .extend(workspaces.into_iter().map(Into::into));
        self
    }

    /// Appends policy rules governing tool execution.
    #[must_use]
    pub fn policies(mut self, policies: impl IntoIterator<Item = impl Into<PolicyRule>>) -> Self {
        self.config.policies = policies.into_iter().map(Into::into).collect();
        self
    }

    /// Appends skill file/directory paths.
    #[must_use]
    pub fn skills(mut self, skills: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        self.config
            .skills
            .extend(skills.into_iter().map(Into::into));
        self
    }

    /// Appends inline skills injected into the system prompt.
    #[must_use]
    pub fn inline_skills(mut self, skills: impl IntoIterator<Item = InlineSkill>) -> Self {
        self.config.inline_skills.extend(skills);
        self
    }

    /// Sets a JSON Schema for structured output responses.
    #[must_use]
    pub fn response_schema(mut self, schema: JsonSchema) -> Self {
        self.config.response_schema = Some(schema);
        self
    }

    /// Sets a structured output JSON Schema derived from type `T`.
    #[must_use]
    pub fn response_schema_for<T: schemars::JsonSchema>(self) -> Self {
        self.response_schema(JsonSchema::from_schema::<T>())
    }

    /// Sets the maximum steps per turn.
    #[must_use]
    pub fn max_steps(mut self, max_steps: usize) -> Self {
        self.ensure_budget_config().max_steps = max_steps;
        self
    }

    /// Sets the maximum tool calls per turn.
    #[must_use]
    pub fn max_tool_calls(mut self, max_calls: usize) -> Self {
        self.ensure_budget_config().max_tool_calls = max_calls;
        self
    }

    /// Sets the per-turn token budget ceiling.
    #[must_use]
    pub fn token_budget(mut self, tokens: u32) -> Self {
        self.ensure_budget_config().token_budget = tokens;
        self
    }

    /// Sets the per-turn wall-clock timeout and mutates any remote [`ModelSpec`] timeout in place.
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        if let Some(ref mut spec) = self.config.model_spec {
            spec.set_timeout(timeout);
        }
        self.ensure_budget_config().wall_clock_timeout_ms =
            u64::try_from(timeout.as_millis()).unwrap_or(DEFAULT_FALLBACK_WALL_CLOCK_TIMEOUT_MS);
        self
    }

    /// Validates configuration, resolves models and tools, and builds the [`AgentHandle`].
    ///
    /// # Errors
    /// Returns [`Error`] if configuration validation, tool registration, or model resolution fails.
    pub async fn build(self) -> Result<AgentHandle, Error> {
        if let Some(err) = self.pending_reg_err {
            return Err(err);
        }
        if let Some(ref caps) = self.config.capabilities {
            caps.validate().map_err(|msg| Error::InvalidConfig {
                message: msg.to_owned(),
            })?;
        }
        if let Some(ref schema) = self.config.response_schema {
            schema.validate().map_err(|msg| Error::InvalidConfig {
                message: msg.to_owned(),
            })?;
        }

        let primary_spec = self
            .config
            .resolved_primary_model_spec()
            .map_err(|message| Error::InvalidConfig { message })?;
        let backend =
            resolve_model_spec_with_fallbacks(&primary_spec, &self.config.fallback_models)
                .await
                .map_err(|message| Error::BackendError { message })?;

        let compaction_backend = if let Some(ref comp_spec) = self.config.compaction_model {
            Some(
                resolve_single_model_spec(comp_spec)
                    .await
                    .map_err(|message| Error::BackendError { message })?,
            )
        } else {
            None
        };

        let id = allocate_agent_id();
        let raw_conv_id = self
            .config
            .conversation_id
            .clone()
            .unwrap_or_else(|| format!("conv_{id}"));
        let conv_id =
            super::registry_init::validate_conversation_id_for_path(&raw_conv_id)?.to_owned();

        let registry = assemble_agent_tool_registry(&self.config, self.custom_registry, &conv_id)?;
        let available_tools = registry.available_tools(&self.custom_tool_names);

        let hooks_arc = self.hooks.map(Arc::new);
        if let Some(ref h) = hooks_arc {
            let start_ctx = OnSessionStartContext {
                session: SessionContext {
                    session_id: conv_id.clone(),
                    agent_id: id,
                    started_at: std::time::SystemTime::now(),
                },
            };
            h.run_on_session_start(&start_ctx);
        }

        let initial_messages = load_initial_or_saved_messages(&self.config, &conv_id)?;

        if let Some(ref b) = self.bridge {
            b.active_count.fetch_add(1, Ordering::SeqCst);
        }

        let initial_turns = initial_messages.iter().fold(0u32, |acc, m| {
            if m.role == Role::User {
                acc.saturating_add(1)
            } else {
                acc
            }
        });
        let initial_last_resp = initial_messages
            .iter()
            .rev()
            .find(|m| m.role == Role::Assistant)
            .map(|m| ConversationMessage::from_flm_message(m).content);

        let handle = AgentHandle {
            id,
            bridge: self.bridge,
            config: self.config,
            backend: Arc::new(RwLock::new(backend)),
            compaction_backend: Arc::new(RwLock::new(compaction_backend)),
            registry: Arc::new(RwLock::new(registry)),
            custom_tool_names: Arc::new(RwLock::new(self.custom_tool_names)),
            available_tools: Arc::new(RwLock::new(available_tools)),
            hooks: hooks_arc,
            policy_handler: self.policy_handler,
            conversation_id: Arc::new(Mutex::new(Some(conv_id))),
            messages: Arc::new(Mutex::new(initial_messages)),
            turn_count: Arc::new(AtomicU32::new(initial_turns)),
            total_usage: Arc::new(Mutex::new(UsageMetadata::default())),
            last_turn_usage: Arc::new(Mutex::new(UsageMetadata::default())),
            last_response: Arc::new(Mutex::new(initial_last_resp)),
            compaction_indices: Arc::new(Mutex::new(Vec::new())),
            last_shared_state: Arc::new(Mutex::new(None)),
            is_started: Arc::new(AtomicBool::new(true)),
            is_shutdown: Arc::new(AtomicBool::new(false)),
            shutdown_notify: Arc::new(Notify::new()),
            is_idle_flag: Arc::new(AtomicBool::new(true)),
            idle_notify: Arc::new(Notify::new()),
            wakeup_notify: Arc::new(Notify::new()),
        };
        spawn_agent_triggers(&handle);
        Ok(handle)
    }
}

#[cfg(target_arch = "wasm32")]
const fn spawn_agent_triggers(_handle: &AgentHandle) {}

#[cfg(not(target_arch = "wasm32"))]
struct WeakAgentTriggerHandle {
    id: super::AgentId,
    bridge: Option<AgyBridge>,
    config: SdkAgentConfig,
    backend: std::sync::Weak<RwLock<Arc<dyn InferenceBackend>>>,
    compaction_backend: Arc<RwLock<Option<Arc<dyn InferenceBackend>>>>,
    registry: Arc<RwLock<ToolRegistry>>,
    custom_tool_names: Arc<RwLock<HashSet<String>>>,
    available_tools: Arc<RwLock<Vec<super::super::tools_ext::AvailableTool>>>,
    hooks: Option<Arc<Hooks>>,
    policy_handler: Option<Arc<dyn AskUserHandler>>,
    conversation_id: Arc<Mutex<Option<String>>>,
    messages: Arc<Mutex<Vec<crate::message::Message>>>,
    turn_count: Arc<AtomicU32>,
    total_usage: Arc<Mutex<UsageMetadata>>,
    last_turn_usage: Arc<Mutex<UsageMetadata>>,
    last_response: Arc<Mutex<Option<String>>>,
    compaction_indices: Arc<Mutex<Vec<u32>>>,
    last_shared_state: Arc<Mutex<Option<super::super::handle::SharedAgentState>>>,
    is_started: Arc<AtomicBool>,
    is_shutdown: Arc<AtomicBool>,
    shutdown_notify: Arc<Notify>,
    is_idle_flag: Arc<AtomicBool>,
    idle_notify: Arc<Notify>,
    wakeup_notify: Arc<Notify>,
}

#[cfg(not(target_arch = "wasm32"))]
impl WeakAgentTriggerHandle {
    fn from_handle(handle: &AgentHandle) -> Self {
        Self {
            id: handle.id,
            bridge: handle.bridge.clone(),
            config: handle.config.clone(),
            backend: Arc::downgrade(&handle.backend),
            compaction_backend: Arc::clone(&handle.compaction_backend),
            registry: Arc::clone(&handle.registry),
            custom_tool_names: Arc::clone(&handle.custom_tool_names),
            available_tools: Arc::clone(&handle.available_tools),
            hooks: handle.hooks.clone(),
            policy_handler: handle.policy_handler.clone(),
            conversation_id: Arc::clone(&handle.conversation_id),
            messages: Arc::clone(&handle.messages),
            turn_count: Arc::clone(&handle.turn_count),
            total_usage: Arc::clone(&handle.total_usage),
            last_turn_usage: Arc::clone(&handle.last_turn_usage),
            last_response: Arc::clone(&handle.last_response),
            compaction_indices: Arc::clone(&handle.compaction_indices),
            last_shared_state: Arc::clone(&handle.last_shared_state),
            is_started: Arc::clone(&handle.is_started),
            is_shutdown: Arc::clone(&handle.is_shutdown),
            shutdown_notify: Arc::clone(&handle.shutdown_notify),
            is_idle_flag: Arc::clone(&handle.is_idle_flag),
            idle_notify: Arc::clone(&handle.idle_notify),
            wakeup_notify: Arc::clone(&handle.wakeup_notify),
        }
    }

    fn upgrade(&self) -> Option<AgentHandle> {
        if !self.is_started.load(Ordering::SeqCst) || self.is_shutdown.load(Ordering::SeqCst) {
            return None;
        }
        let backend = self.backend.upgrade()?;
        Some(AgentHandle {
            id: self.id,
            bridge: self.bridge.clone(),
            config: self.config.clone(),
            backend,
            compaction_backend: Arc::clone(&self.compaction_backend),
            registry: Arc::clone(&self.registry),
            custom_tool_names: Arc::clone(&self.custom_tool_names),
            available_tools: Arc::clone(&self.available_tools),
            hooks: self.hooks.clone(),
            policy_handler: self.policy_handler.clone(),
            conversation_id: Arc::clone(&self.conversation_id),
            messages: Arc::clone(&self.messages),
            turn_count: Arc::clone(&self.turn_count),
            total_usage: Arc::clone(&self.total_usage),
            last_turn_usage: Arc::clone(&self.last_turn_usage),
            last_response: Arc::clone(&self.last_response),
            compaction_indices: Arc::clone(&self.compaction_indices),
            last_shared_state: Arc::clone(&self.last_shared_state),
            is_started: Arc::clone(&self.is_started),
            is_shutdown: Arc::clone(&self.is_shutdown),
            shutdown_notify: Arc::clone(&self.shutdown_notify),
            is_idle_flag: Arc::clone(&self.is_idle_flag),
            idle_notify: Arc::clone(&self.idle_notify),
            wakeup_notify: Arc::clone(&self.wakeup_notify),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
type PathEntryStamp = (String, u64, Option<std::time::SystemTime>);

#[cfg(not(target_arch = "wasm32"))]
fn collect_dir_stamps(
    dir: &std::path::Path,
    prefix: &str,
    depth: usize,
    out: &mut Vec<PathEntryStamp>,
) {
    if out.len() >= 1024 {
        return;
    }
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(String, PathBuf)> = read_dir
        .filter_map(|res| match res {
            Ok(ent) => Some((ent.file_name().to_string_lossy().into_owned(), ent.path())),
            Err(err) => {
                tracing::trace!(error = %err, "skipping unreadable dir entry during file-change poll");
                None
            }
        })
        .collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, child_path) in entries {
        if out.len() >= 1024 {
            break;
        }
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        match std::fs::symlink_metadata(&child_path) {
            Ok(meta) => {
                let modified = match meta.modified() {
                    Ok(ts) => Some(ts),
                    Err(err) => {
                        tracing::trace!(error = %err, "watched child mtime unavailable");
                        None
                    }
                };
                out.push((rel.clone(), meta.len(), modified));
                if depth < 2 && meta.is_dir() && !meta.file_type().is_symlink() {
                    collect_dir_stamps(&child_path, &rel, depth + 1, out);
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "skipping vanished child entry during file-change poll");
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn snapshot_watched_file(path: &std::path::Path) -> Vec<PathEntryStamp> {
    let mut out = Vec::new();
    match std::fs::metadata(path) {
        Ok(meta) => {
            let modified = match meta.modified() {
                Ok(ts) => Some(ts),
                Err(err) => {
                    tracing::trace!(path = %path.display(), error = %err, "watched path mtime unavailable");
                    None
                }
            };
            out.push((String::new(), meta.len(), modified));
            if meta.is_dir() {
                collect_dir_stamps(path, "", 0, &mut out);
            }
        }
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "watched path absent during poll");
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_agent_triggers(handle: &AgentHandle) {
    use super::super::mcp_triggers::TriggerConfig;

    if handle.config.triggers.is_empty() {
        return;
    }
    let Ok(rt) = tokio::runtime::Handle::try_current() else {
        tracing::debug!("skipping background trigger spawn outside Tokio runtime");
        return;
    };

    for entry in &handle.config.triggers {
        match &entry.config {
            TriggerConfig::Timer {
                interval_secs,
                prompt,
                max_fires,
            } => {
                let weak = WeakAgentTriggerHandle::from_handle(handle);
                let period = Duration::from_secs((*interval_secs).max(1));
                let prompt_owned = prompt.clone();
                let limit = *max_fires;
                rt.spawn(async move {
                    let mut fired: u32 = 0;
                    loop {
                        let shutdown_fut = weak.shutdown_notify.notified();
                        tokio::pin!(shutdown_fut);
                        shutdown_fut.as_mut().enable();
                        if weak.is_shutdown.load(Ordering::SeqCst) {
                            break;
                        }
                        tokio::select! {
                            () = shutdown_fut => break,
                            () = tokio::time::sleep(period) => {}
                        }
                        let Some(live) = weak.upgrade() else {
                            break;
                        };
                        if let Err(err) = live.send(prompt_owned.clone()).await {
                            tracing::debug!(error = %err, "timer trigger send stopped");
                            break;
                        }
                        fired = fired.saturating_add(1);
                        if limit.is_some_and(|max_n| fired >= max_n) {
                            break;
                        }
                    }
                });
            }
            TriggerConfig::FileChange {
                paths,
                prompt,
                poll_interval_ms,
            } => {
                let weak = WeakAgentTriggerHandle::from_handle(handle);
                let watched_paths: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
                let mut baseline: Vec<Vec<PathEntryStamp>> = watched_paths
                    .iter()
                    .map(|p| snapshot_watched_file(p))
                    .collect();
                let period = Duration::from_millis((*poll_interval_ms).max(100));
                let prompt_owned = prompt.clone();
                rt.spawn(async move {
                    loop {
                        let shutdown_fut = weak.shutdown_notify.notified();
                        tokio::pin!(shutdown_fut);
                        shutdown_fut.as_mut().enable();
                        if weak.is_shutdown.load(Ordering::SeqCst) {
                            break;
                        }
                        tokio::select! {
                            () = shutdown_fut => break,
                            () = tokio::time::sleep(period) => {}
                        }
                        let Some(live) = weak.upgrade() else {
                            break;
                        };
                        let current: Vec<Vec<PathEntryStamp>> = watched_paths
                            .iter()
                            .map(|p| snapshot_watched_file(p))
                            .collect();
                        if current != baseline {
                            baseline = current;
                            if let Err(err) = live.send(prompt_owned.clone()).await {
                                tracing::debug!(error = %err, "file-change trigger send stopped");
                                break;
                            }
                        }
                    }
                });
            }
            TriggerConfig::SubagentWakeup { .. } | TriggerConfig::Cron { .. } => {}
        }
    }
}

impl IntoFuture for AgentBuilder {
    type Output = Result<AgentHandle, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.build())
    }
}
