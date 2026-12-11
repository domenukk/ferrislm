//! `AgentHandle` (`Agent` / `EmbeddedAgent`) lifecycle and turn execution over [`crate::agent_loop::AgentLoop`].

use std::{
    collections::HashSet,
    fmt,
    future::{Ready, ready},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    },
    time::Duration,
};

use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc};

use super::{
    agent::{AgentBuilder, AgentId, AgyBridge},
    config::{AskUserHandler, Hooks, OnSessionEndContext, SdkAgentConfig},
    models::ModelSpec,
    remote_backend::resolve_single_model_spec,
    tools_ext::AvailableTool,
    turn_runner::{TurnTaskContext, build_effective_system_prompt, execute_agent_turn_task},
    types::{
        ChatResponseHandle, ChatResponseSharedState, Content, ConversationMessage, Error,
        UsageMetadata,
    },
};
use crate::{
    agent_loop::{ApprovalFuture, ApprovalProvider},
    backend::InferenceBackend,
    message::{Message, Role},
    parser::ParsedToolCall,
    permission::Permission,
    registry::ToolRegistry,
};

/// Default bounded channel capacity for [`AgentHandle::chat`] streaming chunks.
pub const DEFAULT_SDK_STREAM_CHANNEL_BUFFER: usize = 256;
const MIN_INSPECTOR_CONTEXT_TOKENS: u32 = 4096;
const INSPECTOR_RESERVED_OUTPUT_TOKENS: u32 = 1024;
const INSPECTOR_SAFETY_MARGIN_TOKENS: u32 = 256;

pub(crate) struct SdkApprovalAdapter {
    pub(crate) handler: Option<Arc<dyn AskUserHandler>>,
    pub(crate) rules: Vec<super::config::PolicyRule>,
    pub(crate) taint_slot: Option<crate::registry::InheritedTurnTaintSlot>,
}

impl SdkApprovalAdapter {
    fn has_active_taint(&self) -> bool {
        self.taint_slot.as_ref().is_some_and(|slot| {
            let taint = slot
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            taint.has_network_taint() || taint.has_external_mcp_taint()
        })
    }
}

impl ApprovalProvider for SdkApprovalAdapter {
    fn request_approval<'a>(
        &'a self,
        tool_call: &'a ParsedToolCall,
        permission: Permission,
    ) -> ApprovalFuture<'a> {
        Box::pin(async move {
            match super::agent::registry_init::evaluate_sdk_policy_rules(
                &self.rules,
                tool_call.name.as_str(),
            ) {
                super::config::PolicyDecision::Allow => {
                    if self.has_active_taint()
                        && !matches!(permission, Permission::Pure | Permission::ReadLocal)
                    {
                        match &self.handler {
                            Some(h) => {
                                h.confirm_tool_call(tool_call.name.as_str(), &tool_call.arguments)
                                    .await
                            }
                            None => false,
                        }
                    } else {
                        true
                    }
                }
                super::config::PolicyDecision::Deny => false,
                super::config::PolicyDecision::AskUser
                | super::config::PolicyDecision::NeedsConfirmation { .. } => match &self.handler {
                    Some(h) => {
                        h.confirm_tool_call(tool_call.name.as_str(), &tool_call.arguments)
                            .await
                    }
                    None => false,
                },
            }
        })
    }
}

#[derive(Debug, Default)]
pub(crate) struct SharedAgentState {
    pub(crate) last_response_state: Option<Arc<Mutex<ChatResponseSharedState>>>,
    pub(crate) turn_mutex: Arc<AsyncMutex<()>>,
    pub(crate) active_turns: Arc<AtomicUsize>,
}

struct ActiveTurnGuard {
    active_turns: Arc<AtomicUsize>,
    is_idle_flag: Arc<AtomicBool>,
    idle_notify: Arc<Notify>,
}

impl Drop for ActiveTurnGuard {
    fn drop(&mut self) {
        let prev = self.active_turns.fetch_sub(1, Ordering::SeqCst);
        if prev <= 1 {
            self.is_idle_flag.store(true, Ordering::SeqCst);
            self.idle_notify.notify_waiters();
        }
    }
}

/// Handle to a running embedded agent (`Agent` / `EmbeddedAgent`, `agy-bridge` `AgentHandle` drop-in compatible).
#[derive(Clone)]
pub struct AgentHandle {
    pub(crate) id: AgentId,
    pub(crate) bridge: Option<AgyBridge>,
    pub(crate) config: SdkAgentConfig,
    pub(crate) backend: Arc<RwLock<Arc<dyn InferenceBackend>>>,
    pub(crate) compaction_backend: Arc<RwLock<Option<Arc<dyn InferenceBackend>>>>,
    pub(crate) registry: Arc<RwLock<ToolRegistry>>,
    pub(crate) custom_tool_names: Arc<RwLock<HashSet<String>>>,
    pub(crate) available_tools: Arc<RwLock<Vec<AvailableTool>>>,
    pub(crate) hooks: Option<Arc<Hooks>>,
    pub(crate) policy_handler: Option<Arc<dyn AskUserHandler>>,
    pub(crate) conversation_id: Arc<Mutex<Option<String>>>,
    pub(crate) messages: Arc<Mutex<Vec<Message>>>,
    pub(crate) turn_count: Arc<AtomicU32>,
    pub(crate) total_usage: Arc<Mutex<UsageMetadata>>,
    pub(crate) last_turn_usage: Arc<Mutex<UsageMetadata>>,
    pub(crate) last_response: Arc<Mutex<Option<String>>>,
    pub(crate) compaction_indices: Arc<Mutex<Vec<u32>>>,
    pub(crate) last_shared_state: Arc<Mutex<Option<SharedAgentState>>>,
    pub(crate) is_started: Arc<AtomicBool>,
    pub(crate) is_shutdown: Arc<AtomicBool>,
    pub(crate) shutdown_notify: Arc<Notify>,
    pub(crate) is_idle_flag: Arc<AtomicBool>,
    pub(crate) idle_notify: Arc<Notify>,
    pub(crate) wakeup_notify: Arc<Notify>,
}

/// Convenience alias for [`AgentHandle`] (`agy-bridge` `Agent` compatibility).
pub type Agent = AgentHandle;

/// Convenience alias for [`AgentHandle`].
pub type EmbeddedAgent = AgentHandle;

impl fmt::Debug for AgentHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentHandle")
            .field("id", &self.id)
            .field("model", &self.active_model_id())
            .field("is_started", &self.is_started())
            .finish_non_exhaustive()
    }
}

impl AgentHandle {
    /// Starts building a standalone [`AgentHandle`] without needing to construct an [`AgyBridge`] first.
    #[must_use]
    pub fn builder() -> AgentBuilder {
        AgentBuilder::new()
    }

    /// Returns the agent's unique numeric identifier.
    #[must_use]
    pub const fn id(&self) -> AgentId {
        self.id
    }

    /// Returns a reference to the agent's initial configuration.
    #[must_use]
    pub const fn config(&self) -> &SdkAgentConfig {
        &self.config
    }

    /// Returns the currently active model identifier.
    #[must_use]
    pub fn active_model_id(&self) -> String {
        self.backend
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .model_id()
            .to_owned()
    }

    /// Dynamically switches the active model at runtime (`ModelSpec::local_path`, `ModelSpec::hub`,
    /// `ModelSpec::remote`, `ModelSpec::openai`, `ModelSpec::gemini`, `ModelSpec::anthropic`, or `ModelSpec::backend`).
    ///
    /// Retains the previous higher-context model as the compaction backend when downsizing.
    ///
    /// # Errors
    /// Returns [`Error::BackendError`] if resolving or mounting `new_spec` fails.
    pub async fn switch_model(&self, new_spec: ModelSpec) -> Result<(), Error> {
        let new_backend = resolve_single_model_spec(&new_spec)
            .await
            .map_err(|message| Error::BackendError { message })?;
        let old_backend = {
            let mut guard = self
                .backend
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::replace(&mut *guard, Arc::clone(&new_backend))
        };
        if old_backend.caps().max_context_length > new_backend.caps().max_context_length {
            let mut comp_guard = self
                .compaction_backend
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if comp_guard.is_none() {
                *comp_guard = Some(old_backend);
            }
        }
        Ok(())
    }

    /// Dynamically registers a `#[llm_tool]` / [`llm_tool::RustTool`] onto this running agent.
    ///
    /// # Errors
    /// Returns [`Error::ToolError`] if registration fails.
    pub fn register_tool<T: llm_tool::RustTool + Send + Sync + 'static>(
        &self,
        tool: T,
    ) -> Result<(), Error> {
        let name = T::NAME.to_owned();
        {
            let mut reg = self
                .registry
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            reg.register_rust_tool(tool)?;
        }
        let snapshot_names = {
            let mut names = self
                .custom_tool_names
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            names.insert(name);
            names.clone()
        };
        let updated_avail = self
            .registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .available_tools(&snapshot_names);
        *self
            .available_tools
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = updated_avail;
        Ok(())
    }

    /// Returns whether the agent has been started and not yet shut down.
    #[must_use]
    pub fn is_started(&self) -> bool {
        self.is_started.load(Ordering::SeqCst) && !self.is_shutdown.load(Ordering::SeqCst)
    }

    /// Computes a full itemized [`crate::context::budget::ContextInspectorReport`] across `Zone 0`,
    /// `Zone 1`, and `Zone 2` for this agent's current tools, skills, system prompt, and conversation history.
    #[must_use]
    pub fn inspect_context(&self) -> crate::context::budget::ContextInspectorReport {
        self.with_context_inspection_input(
            crate::context::planner::ContextPlanner::inspect_context_input,
        )
    }

    /// Builds a structured [`crate::context::visualizer::ContextVisualization`] from [`Self::inspect_context`].
    #[must_use]
    pub fn visualize_context(&self) -> crate::context::visualizer::ContextVisualization {
        self.inspect_context()
            .build_visualization(crate::context::visualizer::DEFAULT_CONTEXT_BAR_WIDTH)
    }

    /// Resolves an on-demand [`crate::context::budget::ContextDrilldownDetail`] for a specific zone
    /// (`"system"`, `"tools"`, `"skills"`, `"memory"`, `"summary"`, `"turns"`) or individual tool/skill name.
    #[must_use]
    pub fn inspect_context_drilldown(
        &self,
        target: &str,
    ) -> Option<crate::context::budget::ContextDrilldownDetail> {
        self.with_context_inspection_input(|planner, input| {
            planner.resolve_context_drilldown(input, target)
        })
    }

    fn with_context_inspection_input<R>(
        &self,
        f: impl FnOnce(
            &crate::context::planner::ContextPlanner,
            &crate::context::inspector::ContextInspectionInput<'_>,
        ) -> R,
    ) -> R {
        let backend = self
            .backend
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let backend_caps = backend.caps().clone();
        let (tool_specs, effective_sys) = {
            let reg = self
                .registry
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let specs = reg.tool_specs();
            let sys = build_effective_system_prompt(&self.config, &reg, &backend_caps);
            drop(reg);
            (specs, sys)
        };
        let mut skills: Vec<crate::skills::SkillMetadata> =
            crate::prompts::skills::SkillLoader::builtin_skills()
                .into_iter()
                .map(|e| e.metadata)
                .collect();
        for inline in &self.config.inline_skills {
            if !skills.iter().any(|s| s.name == inline.name) {
                skills.push(crate::skills::SkillMetadata {
                    name: inline.name.clone(),
                    description: inline.description.clone(),
                    allowed_tools: Vec::new(),
                });
            }
        }
        let messages = self
            .messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let default_ctx = backend_caps
            .max_context_length
            .get()
            .max(MIN_INSPECTOR_CONTEXT_TOKENS);
        let max_ctx = match self.config.compaction_config.as_ref() {
            Some(c) => match u32::try_from(c.max_context_tokens) {
                Ok(n) if n > 0 => n,
                Ok(_) => default_ctx,
                Err(err) => {
                    tracing::debug!(error = %err, "compaction_config.max_context_tokens exceeds u32");
                    default_ctx
                }
            },
            None => default_ctx,
        };
        let budget_cfg = crate::context::budget::ContextBudgetConfig::new(
            max_ctx,
            INSPECTOR_RESERVED_OUTPUT_TOKENS,
            INSPECTOR_SAFETY_MARGIN_TOKENS,
        );
        let planner = crate::context::planner::ContextPlanner::new(
            budget_cfg,
            Arc::new(crate::BackendTokenCounter::new(backend)),
        );
        let inspected_tools: &[crate::tool::ToolSpec] = if backend_caps.supports_tools {
            &tool_specs
        } else {
            &[]
        };
        let input = crate::context::inspector::ContextInspectionInput {
            system_instructions: Some(effective_sys.as_str()),
            tools: inspected_tools,
            skills: &skills,
            loaded_skill_bodies: &[],
            memories_and_workspace: None,
            bookmarks: None,
            messages: &messages,
        };
        f(&planner, &input)
    }

    /// Returns the conversation ID bound to this agent.
    #[must_use]
    pub fn conversation_id(&self) -> Option<String> {
        self.conversation_id
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns metadata for all tools available to this agent.
    #[must_use]
    pub fn available_tools(&self) -> Vec<AvailableTool> {
        self.available_tools
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns the names of all tools available to this agent.
    #[must_use]
    pub fn available_tool_names(&self) -> Vec<String> {
        self.available_tools().into_iter().map(|t| t.name).collect()
    }

    /// Returns a clone of the [`llm_tool::ToolContext`] shared by all tools on this agent.
    #[must_use]
    pub fn tool_context(&self) -> llm_tool::ToolContext {
        self.registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .tool_context()
            .clone()
    }

    /// Returns a clone of the [`llm_tool::SharedState`] shared by all tools on this agent.
    #[must_use]
    pub fn shared_state(&self) -> llm_tool::SharedState {
        self.tool_context().shared_state()
    }

    /// Sets a typed key-value entry in the agent's [`llm_tool::SharedState`].
    pub fn set_state<V: serde::Serialize>(&self, key: &str, value: V) {
        match serde_json::to_value(value) {
            Ok(json_val) => {
                if let Err(err) = self.tool_context().set_state(key, json_val) {
                    tracing::warn!(error = %err, "failed setting SharedState entry on AgentHandle");
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed serializing SharedState value on AgentHandle");
            }
        }
    }

    /// Reads a typed key-value entry from the agent's [`llm_tool::SharedState`], or `default` if absent.
    #[must_use]
    pub fn get_state<V: serde::de::DeserializeOwned + serde::Serialize>(
        &self,
        key: &str,
        default: V,
    ) -> V {
        let Ok(def_json) = serde_json::to_value(&default) else {
            return default;
        };
        let raw = self.tool_context().get_state(key, def_json);
        serde_json::from_value(raw).unwrap_or(default)
    }

    /// Inserts a typed extension `T` into the agent's [`llm_tool::ToolContext`].
    pub fn set_ext<T: Clone + Send + Sync + 'static>(&self, value: T) {
        let set_res = self
            .registry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .set_ext(value);
        if let Err(err) = set_res {
            tracing::warn!(error = %err, "failed attaching extension to ToolContext");
        }
    }

    /// Retrieves a clone of a typed extension `T` from the agent's [`llm_tool::ToolContext`].
    #[must_use]
    pub fn get_ext<T: Clone + Send + Sync + 'static>(&self) -> Option<T> {
        self.registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_ext::<T>()
    }

    /// Returns the bounded streaming channel buffer capacity configured for this agent.
    #[must_use]
    pub const fn stream_channel_buffer_size(&self) -> usize {
        match self.bridge {
            Some(ref b) => match b.config.streaming_channel_buffer {
                Some(cap) if cap > 0 => cap,
                Some(_) | None => DEFAULT_SDK_STREAM_CHANNEL_BUFFER,
            },
            None => DEFAULT_SDK_STREAM_CHANNEL_BUFFER,
        }
    }

    fn ensure_turn_coordination(
        &self,
        initial_response_state: &Arc<Mutex<ChatResponseSharedState>>,
    ) -> (Arc<AsyncMutex<()>>, Arc<AtomicUsize>) {
        let mut guard = self
            .last_shared_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = guard.get_or_insert_with(SharedAgentState::default);
        if state.last_response_state.is_none() {
            state.last_response_state = Some(Arc::clone(initial_response_state));
        }
        let pair = (
            Arc::clone(&state.turn_mutex),
            Arc::clone(&state.active_turns),
        );
        drop(guard);
        pair
    }

    /// Sends a message and returns a streaming [`ChatResponseHandle`].
    ///
    /// # Errors
    /// Returns [`Error`] if the agent has been shut down.
    pub async fn chat(&self, content: impl Into<Content>) -> Result<ChatResponseHandle, Error> {
        if !self.is_started() {
            return Err(Error::AgentNotStarted);
        }
        let content_obj = content.into();
        let prompt_text = content_obj.to_prompt_text();

        let (tx, rx) = mpsc::channel(self.stream_channel_buffer_size());
        let shared_state = Arc::new(Mutex::new(ChatResponseSharedState::default()));
        let (turn_mutex, active_turns) = self.ensure_turn_coordination(&shared_state);

        active_turns.fetch_add(1, Ordering::SeqCst);
        self.is_idle_flag.store(false, Ordering::SeqCst);
        let active_guard = ActiveTurnGuard {
            active_turns,
            is_idle_flag: Arc::clone(&self.is_idle_flag),
            idle_notify: Arc::clone(&self.idle_notify),
        };
        let state_for_task = Arc::clone(&shared_state);

        let task_ctx = TurnTaskContext {
            backend_lock: Arc::clone(&self.backend),
            compactor_lock: Arc::clone(&self.compaction_backend),
            registry_lock: Arc::clone(&self.registry),
            config: self.config.clone(),
            hooks: self.hooks.clone(),
            policy_handler: self.policy_handler.clone(),
            conv_id_opt: self.conversation_id(),
            prompt_text,
            messages_arc: Arc::clone(&self.messages),
            turn_count_arc: Arc::clone(&self.turn_count),
            total_usage_arc: Arc::clone(&self.total_usage),
            last_usage_arc: Arc::clone(&self.last_turn_usage),
            last_resp_arc: Arc::clone(&self.last_response),
            comp_indices_arc: Arc::clone(&self.compaction_indices),
            last_shared_state: Arc::clone(&self.last_shared_state),
            turn_mutex,
            tx: tx.clone(),
            shared_state: Arc::clone(&state_for_task),
        };

        tokio::spawn(async move {
            let _active_guard = active_guard;
            let outcome_res = Box::pin(execute_agent_turn_task(task_ctx)).await;
            if let Err(err) = outcome_res {
                state_for_task
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .error = Some(err.clone());
                if let Err(send_err) = tx.send(Err(err)).await {
                    tracing::trace!(error = %send_err, "stream receiver dropped before error delivery");
                }
            }
        });

        tokio::task::yield_now().await;
        Ok(ChatResponseHandle { rx, shared_state })
    }

    /// Sends a message, executes the full multi-step tool loop, and returns the final response text.
    ///
    /// # Errors
    /// Returns [`Error`] if generation or tool execution fails.
    pub async fn chat_text(&self, content: impl Into<Content>) -> Result<String, Error> {
        let handle = self.chat(content).await?;
        let text = handle.text().await?;
        Ok(text.into_string())
    }

    /// Sends a message without waiting for completion (`agy-bridge` `send` compatibility).
    ///
    /// # Errors
    /// Returns [`Error`] if the agent has been shut down.
    pub async fn send(&self, content: impl Into<Content>) -> Result<(), Error> {
        let _handle = self.chat(content).await?;
        self.wakeup_notify.notify_waiters();
        Ok(())
    }

    /// Interrupts any active turn execution on this agent.
    pub fn cancel(&self) -> Ready<Result<(), Error>> {
        self.registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .execution_control()
            .stop();
        ready(Ok(()))
    }

    /// Waits for any active turn on this agent to finish and become idle.
    ///
    /// # Errors
    /// Returns [`Error`] if waiting fails.
    pub async fn wait_for_idle(&self) -> Result<(), Error> {
        loop {
            let notified = self.idle_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_idle_flag.load(Ordering::SeqCst) {
                return Ok(());
            }
            notified.await;
        }
    }

    /// Signals that the agent is idle (`agy-bridge` compatibility).
    pub fn signal_idle(&self) -> Ready<Result<(), Error>> {
        self.is_idle_flag.store(true, Ordering::SeqCst);
        self.idle_notify.notify_waiters();
        ready(Ok(()))
    }

    /// Waits for a wakeup signal up to `timeout`.
    ///
    /// # Errors
    /// Returns [`Error`] if waiting fails.
    pub async fn wait_for_wakeup(&self, timeout: Duration) -> Result<bool, Error> {
        match tokio::time::timeout(timeout, self.wakeup_notify.notified()).await {
            Ok(()) => Ok(true),
            Err(_elapsed) => Ok(false),
        }
    }

    /// Returns whether the agent is currently idle.
    pub fn is_idle(&self) -> Ready<Result<bool, Error>> {
        ready(Ok(self.is_idle_flag.load(Ordering::SeqCst)))
    }

    /// Returns a snapshot of the full internal [`Message`] list (including `Role::System`).
    #[must_use]
    pub fn messages(&self) -> Vec<Message> {
        self.messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns the conversation message history (excluding internal system prompt messages).
    pub fn history(&self) -> Ready<Result<Vec<ConversationMessage>, Error>> {
        let hist = self
            .messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter(|m| m.role != Role::System)
            .map(ConversationMessage::from_flm_message)
            .collect();
        ready(Ok(hist))
    }

    /// Clears the conversation history and resets turn counters.
    pub fn clear_history(&self) -> Ready<Result<(), Error>> {
        self.messages
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.turn_count.store(0, Ordering::SeqCst);
        *self
            .last_response
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.compaction_indices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        ready(Ok(()))
    }

    /// Returns the number of completed turns in this conversation.
    pub fn turn_count(&self) -> Ready<Result<u32, Error>> {
        ready(Ok(self.turn_count.load(Ordering::SeqCst)))
    }

    /// Returns cumulative token usage across all turns on this agent.
    pub fn total_usage(&self) -> Ready<Result<UsageMetadata, Error>> {
        let usage = self
            .total_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        ready(Ok(usage))
    }

    /// Returns token usage from the most recent turn.
    pub fn last_turn_usage(&self) -> Ready<Result<UsageMetadata, Error>> {
        let usage = self
            .last_turn_usage
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        ready(Ok(usage))
    }

    /// Synchronous accessor for the last turn's [`UsageMetadata`].
    #[must_use]
    pub fn get_last_usage(&self) -> Option<UsageMetadata> {
        let state_arc = self
            .last_shared_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()?
            .last_response_state
            .clone()?;
        state_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .usage
            .clone()
    }

    /// Returns the text of the last assistant response, if any.
    pub fn last_response(&self) -> Ready<Result<Option<String>, Error>> {
        ready(Ok(self
            .last_response
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()))
    }

    /// Returns the step indices at which context compaction occurred.
    pub fn compaction_indices(&self) -> Ready<Result<Vec<u32>, Error>> {
        ready(Ok(self
            .compaction_indices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()))
    }

    /// Returns the structured JSON output from the last chat response, if any.
    #[must_use]
    pub fn get_last_structured_output(&self) -> Option<serde_json::Value> {
        let state_arc = self
            .last_shared_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()?
            .last_response_state
            .clone()?;
        state_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .structured_output
            .clone()
    }

    /// Deserializes the structured JSON output from the last chat response into `T`.
    #[must_use]
    pub fn get_last_structured_output_as<T: serde::de::DeserializeOwned>(
        &self,
    ) -> Option<Result<T, serde_json::Error>> {
        self.get_last_structured_output()
            .map(serde_json::from_value)
    }

    /// Spawns a subagent sharing this agent's bridge and default backend, monotonically narrowing
    /// capabilities and policy rules so a child subagent can never escalate beyond its parent (`SEC-11`).
    ///
    /// # Errors
    /// Returns [`Error`] if subagent creation fails.
    pub async fn spawn_subagent(
        &self,
        mut config: SdkAgentConfig,
        registry: Option<ToolRegistry>,
    ) -> Result<Self, Error> {
        if config.model_spec.is_none() {
            let parent_backend = self
                .backend
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            config.model_spec = Some(ModelSpec::backend(parent_backend));
        }
        if config.workspaces.is_empty() {
            config.workspaces.clone_from(&self.config.workspaces);
        }
        narrow_subagent_capabilities(self.config.capabilities.as_ref(), &mut config.capabilities);
        narrow_subagent_policies(&self.config.policies, &mut config.policies);
        let mut builder = match &self.bridge {
            Some(b) => {
                let mut child_builder = b.agent(config);
                if child_builder.policy_handler.is_none() {
                    child_builder
                        .policy_handler
                        .clone_from(&self.policy_handler);
                }
                child_builder
            }
            None => AgentBuilder {
                bridge: None,
                config,
                custom_registry: None,
                custom_tool_names: HashSet::new(),
                pending_reg_err: None,
                hooks: None,
                policy_handler: self.policy_handler.clone(),
            },
        };
        if let Some(reg) = registry {
            builder = builder.tools(reg);
        }
        Box::pin(builder.build()).await
    }

    /// Gracefully shuts down the agent.
    ///
    /// # Errors
    /// Returns `Ok(())`.
    pub fn shutdown(&self) -> Ready<Result<(), Error>> {
        if !self.is_shutdown.swap(true, Ordering::SeqCst) {
            self.shutdown_notify.notify_waiters();
            if let Some(ref b) = self.bridge {
                let prev = b.active_count.fetch_sub(1, Ordering::SeqCst);
                tracing::trace!(
                    agent_id = self.id,
                    previous_active_count = prev,
                    "decremented active_count on shutdown"
                );
            }
            if let Some(ref h) = self.hooks {
                let end_ctx = OnSessionEndContext {
                    session: super::config::SessionContext {
                        session_id: self.conversation_id().as_deref().unwrap_or("").to_owned(),
                        agent_id: self.id,
                        started_at: std::time::SystemTime::now(),
                    },
                };
                h.run_on_session_end(&end_ctx);
            }
        }
        ready(Ok(()))
    }

    /// Disconnects from the agent without deleting persisted state.
    ///
    /// # Errors
    /// Returns `Ok(())`.
    pub fn disconnect(&self) -> Ready<Result<(), Error>> {
        self.shutdown()
    }

    /// Deletes the agent's persisted conversation file (if any) and shuts down the handle.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfig`] if `conversation_id` fails path validation or [`Error::Io`] if deleting fails.
    pub async fn delete(&self) -> Result<(), Error> {
        if let Some(conv_id) = self.conversation_id() {
            let valid_cid = super::agent::validate_conversation_id_for_path(&conv_id)?;
            if let Some(ref save_dir) = self.config.save_dir {
                let path = save_dir.join(format!("{valid_cid}.json"));
                if path.is_file() {
                    std::fs::remove_file(path)?;
                }
            }
        }
        self.clear_history().await?;
        self.shutdown().await
    }
}

impl Drop for AgentHandle {
    fn drop(&mut self) {
        if !self.is_shutdown.swap(true, Ordering::SeqCst) {
            self.shutdown_notify.notify_waiters();
            if let Some(ref b) = self.bridge {
                let prev = b.active_count.fetch_sub(1, Ordering::SeqCst);
                tracing::trace!(
                    agent_id = self.id,
                    previous_active_count = prev,
                    "decremented active_count on drop"
                );
            }
        }
    }
}

fn narrow_subagent_capabilities(
    parent: Option<&super::config::CapabilitiesConfig>,
    child: &mut Option<super::config::CapabilitiesConfig>,
) {
    let Some(p_caps) = parent else {
        return;
    };
    let Some(c_caps) = child else {
        *child = Some(p_caps.clone());
        return;
    };
    if let Some(ref p_enabled) = p_caps.enabled_tools {
        match &mut c_caps.enabled_tools {
            Some(c_enabled) => c_enabled.retain(|tool| p_enabled.contains(tool)),
            None => c_caps.enabled_tools = Some(p_enabled.clone()),
        }
    }
    if let Some(ref p_disabled) = p_caps.disabled_tools {
        let disabled_vec = c_caps.disabled_tools.get_or_insert_with(Vec::new);
        for d in p_disabled {
            if !disabled_vec.contains(d) {
                disabled_vec.push(*d);
            }
        }
    }
    if p_caps
        .run_command_config
        .as_ref()
        .is_some_and(|rc| rc.enable_sandbox)
    {
        c_caps
            .run_command_config
            .get_or_insert_with(super::config::RunCommandConfig::default)
            .enable_sandbox = true;
    }
}

fn narrow_subagent_policies(
    parent: &[super::config::PolicyRule],
    child: &mut Vec<super::config::PolicyRule>,
) {
    use super::{
        agent::registry_init::evaluate_sdk_policy_rules,
        config::{PolicyDecision, PolicyRule},
    };

    let parent_catch_all_denies =
        evaluate_sdk_policy_rules(parent, "__flm_unmatched_policy_probe__") == PolicyDecision::Deny;
    let mut merged = Vec::with_capacity(parent.len() + child.len() + 2);

    for r in parent {
        if matches!(r, PolicyRule::WorkspaceOnly(_)) {
            merged.push(r.clone());
        }
    }
    for r in child.iter().chain(parent.iter()) {
        if matches!(r, PolicyRule::Deny(_) | PolicyRule::DenyTool(_)) {
            merged.push(r.clone());
        }
    }
    if parent_catch_all_denies {
        for r in child.iter() {
            match r {
                PolicyRule::Allow(t)
                | PolicyRule::AllowTool(t)
                | PolicyRule::AskUser { tool: t, .. }
                | PolicyRule::AskUserForTool(t) => {
                    if evaluate_sdk_policy_rules(parent, t) == PolicyDecision::Deny {
                        merged.push(PolicyRule::DenyTool(t.clone()));
                    }
                }
                PolicyRule::AllowAll
                | PolicyRule::DenyAll
                | PolicyRule::Deny(_)
                | PolicyRule::DenyTool(_)
                | PolicyRule::WorkspaceOnly(_) => {}
            }
        }
    }
    for r in parent.iter().chain(child.iter()) {
        if matches!(
            r,
            PolicyRule::AskUser { .. } | PolicyRule::AskUserForTool(_)
        ) {
            merged.push(r.clone());
        }
    }
    for r in child.drain(..) {
        match r {
            PolicyRule::AllowAll if parent_catch_all_denies => {
                merged.push(PolicyRule::DenyAll);
            }
            PolicyRule::Deny(_)
            | PolicyRule::DenyTool(_)
            | PolicyRule::AskUser { .. }
            | PolicyRule::AskUserForTool(_) => {}
            PolicyRule::WorkspaceOnly(_) if !merged.is_empty() => {}
            other => merged.push(other),
        }
    }
    if parent_catch_all_denies && !merged.iter().any(|r| matches!(r, PolicyRule::DenyAll)) {
        merged.push(PolicyRule::DenyAll);
    }
    *child = merged;
}
