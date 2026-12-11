//! [`FlmRuntime`] implementation of [`agy_bridge::agent::Runtime`] backed by `flm-agent`.

use std::{
    collections::HashMap,
    fmt,
    future::Future,
    pin::Pin,
    sync::{Arc, RwLock},
    task::{Context, Poll, Waker},
    time::Duration,
};

use agy_bridge::agent::AgentId;

use crate::{
    constants::{DEFAULT_STREAM_CHANNEL_BUFFER, ERR_AGENTS_LOCK_POISONED},
    convert::{
        convert_available_tools, convert_content, convert_flm_error, convert_history_message,
        convert_usage, translate_agent_config, validate_continuation_mode,
    },
    middleware::{
        BridgedMiddleware, DeferAskUserToHookHandler, DirectBridgedAskUserHandler,
        FinishControlSlot, build_bridged_hooks, build_custom_tool_registry, expand_finish_on_tools,
    },
    stream::spawn_chat_stream_forwarder,
};

/// Type alias for an [`agy_bridge::agent::AgentHandle`] backed by [`FlmRuntime`].
pub type FlmAgent = agy_bridge::agent::AgentHandle<FlmRuntime>;

/// `agy-bridge` [`Runtime`](agy_bridge::agent::Runtime) backend powered by `flm-agent`.
#[derive(Clone, Default)]
pub struct FlmRuntime {
    model_spec: Option<flm_agent::ModelSpec>,
    runtime_config: agy_bridge::RuntimeConfig,
    agents: Arc<RwLock<HashMap<AgentId, Arc<flm_agent::AgentHandle>>>>,
}

impl fmt::Debug for FlmRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let active_agents = match self.agents.read() {
            Ok(map) => map.len(),
            Err(poisoned) => poisoned.into_inner().len(),
        };
        f.debug_struct("FlmRuntime")
            .field("model_spec", &self.model_spec)
            .field("runtime_config", &self.runtime_config)
            .field("active_agents", &active_agents)
            .finish()
    }
}

impl FlmRuntime {
    /// Creates a new `FlmRuntime` resolving models per-agent from [`agy_bridge::AgentConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new `FlmRuntime` configured with a default [`flm_agent::ModelSpec`].
    #[must_use]
    pub fn with_model_spec(spec: flm_agent::ModelSpec) -> Self {
        Self {
            model_spec: Some(spec),
            runtime_config: agy_bridge::RuntimeConfig::default(),
            agents: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Creates a new `FlmRuntime` backed by a shared [`flm_agent::InferenceBackend`].
    #[must_use]
    pub fn with_backend(backend: Arc<dyn flm_agent::InferenceBackend>) -> Self {
        Self::with_model_spec(flm_agent::ModelSpec::backend(backend))
    }

    /// Replaces the [`agy_bridge::RuntimeConfig`] (such as `streaming_channel_buffer`) on this runtime.
    #[must_use]
    pub fn with_runtime_config(mut self, config: agy_bridge::RuntimeConfig) -> Self {
        self.runtime_config = config;
        self
    }

    /// Wraps this `FlmRuntime` into an [`agy_bridge::AgyBridge<FlmRuntime>`].
    #[must_use]
    pub fn into_bridge(self) -> agy_bridge::AgyBridge<Self> {
        agy_bridge::AgyBridge::new(Arc::new(self))
    }

    /// Returns the number of live agents currently registered on this runtime.
    #[must_use]
    pub fn active_agent_count(&self) -> usize {
        match self.agents.read() {
            Ok(map) => map.len(),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "{ERR_AGENTS_LOCK_POISONED}");
                poisoned.into_inner().len()
            }
        }
    }

    fn get_agent(
        &self,
        agent_id: AgentId,
    ) -> Result<Arc<flm_agent::AgentHandle>, agy_bridge::Error> {
        let guard = match self.agents.read() {
            Ok(map) => map,
            Err(poisoned) => {
                tracing::warn!(agent_id, error = %poisoned, "{ERR_AGENTS_LOCK_POISONED}");
                poisoned.into_inner()
            }
        };
        guard
            .get(&agent_id)
            .cloned()
            .ok_or(agy_bridge::Error::AgentNotStarted)
    }

    fn take_agent(&self, agent_id: AgentId) -> Option<Arc<flm_agent::AgentHandle>> {
        let mut guard = match self.agents.write() {
            Ok(map) => map,
            Err(poisoned) => {
                tracing::warn!(agent_id, error = %poisoned, "{ERR_AGENTS_LOCK_POISONED}");
                poisoned.into_inner()
            }
        };
        guard.remove(&agent_id)
    }

    #[must_use]
    const fn channel_buffer_size(&self) -> usize {
        match self.runtime_config.streaming_channel_buffer {
            Some(cap) if cap > 0 => cap,
            Some(_) | None => DEFAULT_STREAM_CHANNEL_BUFFER,
        }
    }

    fn reset_execution_control(flm_handle: &flm_agent::AgentHandle) {
        if let Some(reg) = flm_handle
            .tool_context()
            .get_ext::<Arc<flm_agent::ToolRegistry>>()
        {
            let ctrl = reg.execution_control();
            ctrl.reset_for_new_execution(ctrl.max_memory_bytes());
        }
    }

    fn prepare_agent_builder(
        &self,
        agent_id: u64,
        config: &agy_bridge::AgentConfig,
    ) -> Result<(flm_agent::sdk::AgentBuilder, FinishControlSlot), agy_bridge::Error> {
        agy_bridge::runtime::validate_create_config(config)?;
        validate_continuation_mode(config)?;

        let custom_registry = agy_bridge::runtime::agent_registry(agent_id);
        let sdk_config = translate_agent_config(config, self.model_spec.as_ref())
            .map_err(|message| agy_bridge::Error::InvalidConfig { message })?;
        validate_runtime_tool_config(
            config,
            sdk_config.capabilities.as_ref(),
            custom_registry.as_deref(),
        )?;

        let user_hooks = agy_bridge::runtime::agent_hooks(agent_id);
        let policy_set = match agy_bridge::runtime::agent_policies(agent_id) {
            Some(sidecar) => Some(sidecar),
            None if needs_fallback_policy_hook(&config.policies) => Some(
                agy_bridge::PolicySet::validated_from(config.policies.clone())?,
            ),
            None => None,
        };
        let policy_handler = agy_bridge::runtime::agent_policy_handler(agent_id);
        let tool_state = agy_bridge::runtime::agent_tool_state(agent_id);

        let bridged_tools =
            build_custom_tool_registry(custom_registry, tool_state, config.tool_output_floor)?;

        let finish_control: FinishControlSlot = Arc::new(RwLock::new(None));
        let finish_on_tools = expand_finish_on_tools(&config.finish_on_tools);
        let has_ask_user_rule = sdk_config
            .policies
            .iter()
            .any(|rule| matches!(rule, flm_agent::PolicyRule::AskUser { .. }));
        let has_policy_sidecar = policy_set.is_some();
        let direct_handler = (!has_policy_sidecar).then(|| policy_handler.clone());
        let mw = BridgedMiddleware {
            caller_agent_id: agent_id,
            user_hooks,
            policy_set,
            policy_handler,
            finish_on_tools,
            finish_control: Arc::clone(&finish_control),
        };
        let flm_hooks = build_bridged_hooks(&mw);

        let bridge_builder = flm_agent::AgyBridge::new().map_err(convert_flm_error)?;
        let mut agent_builder = bridge_builder.agent(sdk_config).hooks(flm_hooks);
        if has_policy_sidecar && has_ask_user_rule {
            agent_builder = agent_builder.policy_handler(DeferAskUserToHookHandler);
        } else if let Some(handler_opt) = direct_handler
            && (has_ask_user_rule || handler_opt.is_some())
        {
            agent_builder = agent_builder.policy_handler(DirectBridgedAskUserHandler(handler_opt));
        }
        if let Some(custom_reg) = bridged_tools {
            agent_builder = agent_builder.tools(custom_reg);
        }

        Ok((agent_builder, finish_control))
    }
}

/// Creates a new [`agy_bridge::AgyBridge`] backed by a default [`FlmRuntime`].
#[must_use]
pub fn flm_bridge() -> agy_bridge::AgyBridge<FlmRuntime> {
    FlmRuntime::new().into_bridge()
}

/// Creates a new [`agy_bridge::AgyBridge`] backed by `backend` via [`FlmRuntime`].
#[must_use]
pub fn flm_bridge_with_backend(
    backend: Arc<dyn flm_agent::InferenceBackend>,
) -> agy_bridge::AgyBridge<FlmRuntime> {
    FlmRuntime::with_backend(backend).into_bridge()
}

/// Creates a new [`agy_bridge::AgyBridge`] backed by `spec` via [`FlmRuntime`].
#[must_use]
pub fn flm_bridge_with_model_spec(spec: flm_agent::ModelSpec) -> agy_bridge::AgyBridge<FlmRuntime> {
    FlmRuntime::with_model_spec(spec).into_bridge()
}

#[must_use]
fn is_active_builtin_finish_tool(
    tool_name: &str,
    capabilities: Option<&flm_agent::CapabilitiesConfig>,
) -> bool {
    flm_agent::CapabilitiesConfig::is_active_builtin_tool_name(capabilities, tool_name)
}

fn validate_runtime_tool_config(
    config: &agy_bridge::AgentConfig,
    capabilities: Option<&flm_agent::CapabilitiesConfig>,
    custom_registry: Option<&agy_bridge::ToolRegistry>,
) -> Result<(), agy_bridge::Error> {
    if config.finish_on_tools.is_empty()
        || !config
            .finish_on_tools
            .iter()
            .any(|name| is_active_builtin_finish_tool(name, capabilities))
    {
        return agy_bridge::runtime::validate_tool_config(config, custom_registry);
    }
    let mut filtered = config.clone();
    filtered
        .finish_on_tools
        .retain(|name| !is_active_builtin_finish_tool(name, capabilities));
    agy_bridge::runtime::validate_tool_config(&filtered, custom_registry)
}

#[must_use]
fn needs_fallback_policy_hook(policies: &[agy_bridge::PolicyRule]) -> bool {
    for rule in policies {
        match rule {
            agy_bridge::PolicyRule::AllowAll => return false,
            agy_bridge::PolicyRule::DenyAll => return true,
            _ => {}
        }
    }
    true
}

impl agy_bridge::agent::Runtime for FlmRuntime {
    async fn create_agent(
        &self,
        agent_id: u64,
        config: agy_bridge::AgentConfig,
    ) -> Result<(AgentId, Vec<agy_bridge::AvailableTool>), agy_bridge::Error> {
        let has_finish_tools = !config.finish_on_tools.is_empty();
        let (agent_builder, finish_control) = self.prepare_agent_builder(agent_id, &config)?;
        drop(config);

        let flm_handle = Box::pin(agent_builder.build())
            .await
            .map_err(convert_flm_error)?;
        if has_finish_tools {
            let ctrl = flm_handle
                .tool_context()
                .get_ext::<Arc<flm_agent::ToolRegistry>>()
                .map(|reg| reg.execution_control().clone());
            *finish_control
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = ctrl;
        }

        if let Some(conv_id) = flm_handle.conversation_id() {
            agy_bridge::runtime::set_agent_conversation_id(agent_id, conv_id)?;
        }

        let available_tools = convert_available_tools(&flm_handle.available_tools());
        {
            let mut guard = match self.agents.write() {
                Ok(map) => map,
                Err(poisoned) => {
                    tracing::warn!(agent_id, error = %poisoned, "{ERR_AGENTS_LOCK_POISONED}");
                    poisoned.into_inner()
                }
            };
            guard.insert(agent_id, Arc::new(flm_handle));
        }

        Ok((agent_id, available_tools))
    }

    async fn chat(
        &self,
        agent_id: AgentId,
        content: &agy_bridge::Content,
    ) -> Result<agy_bridge::ChatResponseHandle, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        Self::reset_execution_control(&flm_handle);
        let flm_content = convert_content(content);
        let trajectory_id = flm_handle.conversation_id();
        let flm_stream = flm_handle
            .chat(flm_content)
            .await
            .map_err(convert_flm_error)?;

        let (writer, handle) =
            agy_bridge::streaming::channel_with_buffer(self.channel_buffer_size());
        spawn_chat_stream_forwarder(flm_stream, writer, trajectory_id);
        Ok(handle)
    }

    async fn shutdown_agent(&self, agent_id: AgentId) -> Result<(), agy_bridge::Error> {
        if let Some(flm_handle) = self.take_agent(agent_id) {
            flm_handle.shutdown().await.map_err(convert_flm_error)?;
        }
        agy_bridge::runtime::remove_agent_bridge_state(agent_id);
        Ok(())
    }

    async fn cancel(&self, agent_id: AgentId) -> Result<(), agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle.cancel().await.map_err(convert_flm_error)
    }

    async fn wait_for_idle(&self, agent_id: AgentId) -> Result<(), agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle.wait_for_idle().await.map_err(convert_flm_error)
    }

    async fn send(
        &self,
        agent_id: AgentId,
        content: &agy_bridge::Content,
    ) -> Result<(), agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        Self::reset_execution_control(&flm_handle);
        let flm_content = convert_content(content);
        flm_handle
            .send(flm_content)
            .await
            .map_err(convert_flm_error)
    }

    async fn signal_idle(&self, agent_id: AgentId) -> Result<(), agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle.signal_idle().await.map_err(convert_flm_error)
    }

    async fn wait_for_wakeup(
        &self,
        agent_id: AgentId,
        timeout: Duration,
    ) -> Result<bool, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle
            .wait_for_wakeup(timeout)
            .await
            .map_err(convert_flm_error)
    }

    async fn history(
        &self,
        agent_id: AgentId,
    ) -> Result<Vec<agy_bridge::ConversationMessage>, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        let messages = flm_handle.history().await.map_err(convert_flm_error)?;
        Ok(messages.iter().map(convert_history_message).collect())
    }

    async fn turn_count(&self, agent_id: AgentId) -> Result<u32, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle.turn_count().await.map_err(convert_flm_error)
    }

    async fn total_usage(
        &self,
        agent_id: AgentId,
    ) -> Result<agy_bridge::UsageMetadata, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        let usage = flm_handle.total_usage().await.map_err(convert_flm_error)?;
        Ok(convert_usage(&usage))
    }

    async fn last_turn_usage(
        &self,
        agent_id: AgentId,
    ) -> Result<agy_bridge::UsageMetadata, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        let usage = flm_handle
            .last_turn_usage()
            .await
            .map_err(convert_flm_error)?;
        Ok(convert_usage(&usage))
    }

    async fn clear_history(&self, agent_id: AgentId) -> Result<(), agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle.clear_history().await.map_err(convert_flm_error)
    }

    async fn last_response(&self, agent_id: AgentId) -> Result<Option<String>, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle.last_response().await.map_err(convert_flm_error)
    }

    async fn compaction_indices(&self, agent_id: AgentId) -> Result<Vec<u32>, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle
            .compaction_indices()
            .await
            .map_err(convert_flm_error)
    }

    async fn delete(&self, agent_id: AgentId) -> Result<(), agy_bridge::Error> {
        if let Some(flm_handle) = self.take_agent(agent_id) {
            flm_handle.delete().await.map_err(convert_flm_error)?;
        }
        agy_bridge::runtime::remove_agent_bridge_state(agent_id);
        Ok(())
    }

    async fn disconnect(&self, agent_id: AgentId) -> Result<(), agy_bridge::Error> {
        if let Some(flm_handle) = self.take_agent(agent_id) {
            flm_handle.disconnect().await.map_err(convert_flm_error)?;
        }
        agy_bridge::runtime::remove_agent_bridge_state(agent_id);
        Ok(())
    }

    async fn is_idle(&self, agent_id: AgentId) -> Result<bool, agy_bridge::Error> {
        let flm_handle = self.get_agent(agent_id)?;
        flm_handle.is_idle().await.map_err(convert_flm_error)
    }

    fn try_shutdown_agent(&self, agent_id: AgentId) {
        if let Some(flm_handle) = self.take_agent(agent_id) {
            let cancel_pending = poll_or_spawn_teardown(agent_id, flm_handle.cancel());
            let shutdown_pending = poll_or_spawn_teardown(agent_id, flm_handle.shutdown());
            if cancel_pending.is_some() || shutdown_pending.is_some() {
                match tokio::runtime::Handle::try_current() {
                    Ok(rt_handle) => {
                        rt_handle.spawn(async move {
                            if let Some(fut) = cancel_pending
                                && let Err(err) = fut.await
                            {
                                tracing::warn!(agent_id, error = %err, "cancel failed during async agent teardown");
                            }
                            if let Some(fut) = shutdown_pending
                                && let Err(err) = fut.await
                            {
                                tracing::warn!(agent_id, error = %err, "shutdown failed during async agent teardown");
                            }
                            agy_bridge::runtime::remove_agent_bridge_state(agent_id);
                        });
                        return;
                    }
                    Err(no_rt_err) => {
                        tracing::debug!(agent_id, error = %no_rt_err, "no active Tokio runtime during Pending agent teardown");
                    }
                }
            }
        }
        agy_bridge::runtime::remove_agent_bridge_state(agent_id);
    }
}

fn poll_or_spawn_teardown<F>(agent_id: AgentId, mut fut: F) -> Option<F>
where
    F: Future<Output = Result<(), flm_agent::sdk::Error>> + Send + Unpin + 'static,
{
    let mut cx = Context::from_waker(Waker::noop());
    match Pin::new(&mut fut).poll(&mut cx) {
        Poll::Ready(Ok(())) => None,
        Poll::Ready(Err(err)) => {
            tracing::warn!(agent_id, error = %err, "synchronous teardown operation reported error");
            None
        }
        Poll::Pending => Some(fut),
    }
}
