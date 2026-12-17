#![forbid(unsafe_code)]
//! Agent loop orchestrating Render -> Generate -> Parse -> Approve -> Execute -> Observe.
//!
//! Provides explicit budget management, typed termination reasons, loop detection,
//! tool-gap yielding, taint tracking, and security policy approval integration.
pub mod approval;
pub mod budgets;
pub mod checkpoint;
pub mod events;
pub mod governor;
pub mod ids;
pub mod loop_detector;
pub mod observations;
pub mod repetition;
pub mod schema_sanitize;
mod stream;
mod tool_phase;
use std::{fmt, sync::Arc};

pub use approval::{
    ApprovalFuture, ApprovalProvider, AutoApprover, AutoDenier, DefaultHeadlessApprover,
    FnApprovalProvider,
};
pub use batch::{
    APPROVAL_TIMEOUT, APPROVAL_TIMEOUT_REASON, ApprovalOutcome, MissingWorkspaceError,
};
pub use budgets::{
    ASST_STEP_ID_PREFIX, AgentBudgets, AgentOutcome, AgentPhase, AgentStats, AgentTimeoutMode,
    BudgetKind, DEFAULT_GENERATION_TEMPERATURE, DEFAULT_GENERATION_TOP_P, DEFAULT_MAX_STEPS,
    DEFAULT_MAX_TOOL_CALLS, DEFAULT_TOKEN_BUDGET, DEFAULT_WALL_CLOCK_TIMEOUT, FinishReason,
    SYSTEM_MESSAGE_ID, StepControl, TOOL_STEP_ID_PREFIX,
};
pub use checkpoint::{CheckpointFuture, CheckpointSink, TaskStoreCheckpointSink};
pub use events::{AgentLoopEvent, FnYieldHandler, NoopYieldHandler, YieldHandler, Yielded};
use flm_common::Instant;
pub use governor::{
    CHARS_PER_RADIX_TOKEN, CrossPlatformTimeoutElapsed, DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS,
    DEFAULT_GOVERNOR_REMAINING_TOKENS, DEFAULT_STREAM_IDLE_TIMEOUT, IsGeminiNativeProtocol,
    ProviderSchemaTarget, RADIX_PAGE_BYTE_ALIGNMENT, RADIX_PAGE_TOKEN_ALIGNMENT,
    THINKING_BUDGET_TOOL_HEADROOM_TOKENS, align_system_prompt_to_radix_page,
    compute_clamped_thinking_budget, cross_platform_sleep, cross_platform_timeout,
    normalize_mcp_input_schema, sanitize_schema_for_provider,
};
pub use ids::{INJECTED_MESSAGE_ID_PREFIX, RunIdScope};
pub use loop_detector::{
    LoopDetector, LoopVerdict, MAX_IDENTICAL_TOOL_CALLS, MAX_LOOP_NUDGES, ToolCallSignature,
    WorkspaceEpoch, canonical_json, compute_tool_call_hash, compute_tool_call_hash_in_epoch,
};
pub use observations::{
    MAX_MALFORMED_TOOL_CALL_RETRIES, MalformedToolCallDialect, ObservationRenderError,
    render_malformed_tool_call_observation, repeated_tool_call_output,
};
pub use repetition::{
    MAX_REPETITION_PERIOD_BYTES, MIN_REPETITION_COPIES, MIN_REPETITION_COUNT,
    MIN_REPETITION_SPAN_BYTES, TextRepetition, TextRepetitionDetector,
};
use tool_phase::CallGate;

use crate::{
    backend::InferenceBackend,
    config::{RunPriority, SessionExecutionMode},
    context::ContextPlanner,
    inbox::AgentInbox,
    message::{ContentPart, Message, MessageMeta, Role},
    parser::{MalformedToolCall, ParsedToolCall, ToolCallParse, parse_tool_calls_outcome},
    permission::Permission,
    provenance::TurnTaint,
    registry::ToolRegistry,
    task::{TaskError, TaskRecord, TaskStore},
    types::{ConversationId, MessageId, ToolName},
};

struct StepContext<'a, F> {
    backend: &'a dyn InferenceBackend,
    messages: &'a mut Vec<Message>,
    start_time: Instant,
    last_activity: Instant,
    loop_detector: &'a mut LoopDetector,
    stats: &'a mut AgentStats,
    turn_taint: &'a mut TurnTaint,
    checkpoint_sink: Option<&'a mut dyn CheckpointSink>,
    on_event: &'a mut F,
    /// Per-run namespace for message and tool call IDs (`L164.B.4`).
    ids: &'a RunIdScope,
    /// Consecutive steps that emitted malformed tool calls (`L164.B.1`).
    malformed_streak: usize,
}
/// One generation step's parsed output.
struct GeneratedTurn {
    parse: ToolCallParse,
    reasoning: String,
}
struct ParsedTurnContent<'a> {
    clean_text: &'a str,
    reasoning_text: &'a str,
    parsed_calls: &'a [ParsedToolCall],
}
/// The Agent Loop runner orchestrating multi-step generation and tool execution.
#[derive(Clone)]
pub struct AgentLoop {
    registry: ToolRegistry,
    budgets: AgentBudgets,
    approval_provider: Arc<dyn ApprovalProvider>,
    pub(super) has_custom_approval_provider: bool,
    yield_handler: Option<Arc<dyn YieldHandler>>,
    conversation_id: Option<ConversationId>,
    system_prompt: Option<String>,
    pub(super) zone0_tool_specs: Option<Vec<crate::tool::ToolSpec>>,
    context_planner: Option<ContextPlanner>,
    /// Hook engine
    pub hook_engine: Option<Arc<crate::hooks::HookEngine>>,
    priority: RunPriority,
    mode: SessionExecutionMode,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<crate::types::TokenCount>,
    enable_thinking: Option<bool>,
    pub(super) reasoning_budget: Option<usize>,
    pub(super) timeout_mode: AgentTimeoutMode,
    stream_idle_timeout: std::time::Duration,
    approval_timeout: std::time::Duration,
    inbox: Option<(String, AgentInbox)>,
    tool_choice: Option<crate::backend::ToolChoice>,
    grammar_schema: Option<String>,
    pub(super) initial_turn_taint: Option<TurnTaint>,
}
impl fmt::Debug for AgentLoop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentLoop")
            .field("registry", &self.registry)
            .field("budgets", &self.budgets)
            .field("conversation_id", &self.conversation_id)
            .field("priority", &self.priority)
            .field("mode", &self.mode)
            .field("stream_idle_timeout", &self.stream_idle_timeout)
            .field("approval_timeout", &self.approval_timeout)
            .finish_non_exhaustive()
    }
}
impl AgentLoop {
    /// Creates a new `AgentLoop` with the provided [`ToolRegistry`] (`L83.C.1`).
    #[must_use]
    pub fn new(mut registry: ToolRegistry) -> Self {
        let default_scope = registry.observation_store().scope().clone();
        let scoped = registry
            .observation_store()
            .with_scope(default_scope.clone());
        registry.register_observation_tool_nosync(scoped);
        let default_provider: Arc<dyn ApprovalProvider> = Arc::new(DefaultHeadlessApprover);
        if registry.permission_broker().is_none() {
            registry.set_permission_broker_nosync(Arc::new(
                crate::broker::ApprovalProviderBrokerAdapter::new(Arc::clone(&default_provider)),
            ));
        }
        if registry.has_python_tool() {
            registry.sync_python_tool();
        }
        Self {
            registry,
            budgets: AgentBudgets::default(),
            approval_provider: default_provider,
            has_custom_approval_provider: false,
            yield_handler: None,
            conversation_id: Some(default_scope),
            system_prompt: None,
            zone0_tool_specs: None,
            context_planner: None,
            hook_engine: None,
            priority: RunPriority::Background,
            mode: SessionExecutionMode::Standard,
            temperature: None,
            top_p: None,
            max_tokens: None,
            enable_thinking: None,
            reasoning_budget: None,
            timeout_mode: AgentTimeoutMode::WallClock,
            stream_idle_timeout: DEFAULT_STREAM_IDLE_TIMEOUT,
            approval_timeout: APPROVAL_TIMEOUT,
            inbox: None,
            tool_choice: None,
            grammar_schema: None,
            initial_turn_taint: None,
        }
    }
    /// Configures the tool choice mode forwarded in [`crate::backend::GenerateRequest`] (`L164.F.1`).
    #[must_use]
    pub fn with_tool_choice(mut self, tool_choice: crate::backend::ToolChoice) -> Self {
        self.tool_choice = Some(tool_choice);
        self
    }
    /// Configures an explicit JSON Schema string for constrained decoding (`L164.F.1`).
    #[must_use]
    pub fn with_grammar_schema(mut self, grammar_schema: impl Into<String>) -> Self {
        self.grammar_schema = Some(grammar_schema.into());
        self
    }
    /// Configure the per-chunk stream idle watchdog timeout (default [`DEFAULT_STREAM_IDLE_TIMEOUT`], `L83.D.5`).
    #[must_use]
    pub const fn with_stream_idle_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.stream_idle_timeout = timeout;
        self
    }
    /// Return the configured per-chunk stream idle watchdog timeout (`L83.D.5`).
    #[must_use]
    pub const fn stream_idle_timeout(&self) -> std::time::Duration {
        self.stream_idle_timeout
    }
    /// Compute the governed `thinking_budget` (`min(max_context / 4, remaining_tokens - 1024)`) for this loop (`L83.D.5`).
    #[must_use]
    pub fn effective_thinking_budget(&self, backend: &dyn InferenceBackend) -> usize {
        let max_ctx = (backend.caps().max_context_length.get() as usize)
            .max(DEFAULT_GOVERNOR_MAX_CONTEXT_TOKENS);
        let remaining = self
            .max_tokens
            .map_or(DEFAULT_GOVERNOR_REMAINING_TOKENS, |t| t.get() as usize);
        compute_clamped_thinking_budget(max_ctx, remaining)
    }
    /// Associates this [`AgentLoop`] with a run identifier and reactive [`AgentInbox`] (`L72.B.1`).
    #[must_use]
    pub fn with_inbox(mut self, run_id: impl Into<String>, inbox: AgentInbox) -> Self {
        self.inbox = Some((run_id.into(), inbox));
        self
    }
    /// Injects a shared [`crate::delivery_guard::AsyncExecutionContext`] (`L72.B.3`).
    #[must_use]
    pub fn with_execution_context(
        mut self,
        ctx: crate::delivery_guard::AsyncExecutionContext,
    ) -> Self {
        self.registry.set_execution_context(ctx.clone());
        self.inbox = Some((ctx.run_id, ctx.inbox));
        self
    }
    /// Configures sampling temperature override.
    #[must_use]
    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }
    /// Configures nucleus sampling probability threshold (top-p) override.
    #[must_use]
    pub const fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }
    /// Configures maximum tokens per turn override.
    #[must_use]
    pub const fn with_max_tokens(mut self, max_tokens: crate::types::TokenCount) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
    /// Configures thinking/reasoning mode override.
    #[must_use]
    pub const fn with_thinking(mut self, enable_thinking: bool) -> Self {
        self.enable_thinking = Some(enable_thinking);
        self
    }
    /// Configures an explicit per-turn reasoning token budget forwarded to [`crate::backend::GenerateRequest`].
    #[must_use]
    pub const fn with_reasoning_budget(mut self, reasoning_budget: Option<usize>) -> Self {
        self.reasoning_budget = reasoning_budget;
        self
    }
    /// Returns the configured per-turn reasoning token budget, if any.
    #[must_use]
    pub const fn reasoning_budget(&self) -> Option<usize> {
        self.reasoning_budget
    }
    /// Configures whether [`AgentBudgets::wall_clock_timeout`] enforces total turn elapsed time
    /// or inactivity since the last streamed token / tool completion.
    #[must_use]
    pub const fn with_timeout_mode(mut self, mode: AgentTimeoutMode) -> Self {
        self.timeout_mode = mode;
        self
    }
    /// Returns the configured [`AgentTimeoutMode`].
    #[must_use]
    pub const fn timeout_mode(&self) -> AgentTimeoutMode {
        self.timeout_mode
    }
    /// Configures execution budgets.
    #[must_use]
    pub const fn with_budgets(mut self, budgets: AgentBudgets) -> Self {
        self.budgets = budgets;
        self
    }
    /// Configures the scheduling priority class.
    #[must_use]
    pub const fn with_priority(mut self, priority: RunPriority) -> Self {
        self.priority = priority;
        self
    }
    /// Configures session execution mode.
    #[must_use]
    pub const fn with_mode(mut self, mode: SessionExecutionMode) -> Self {
        self.mode = mode;
        self
    }
    /// Returns the scheduling priority class.
    #[must_use]
    pub const fn priority(&self) -> RunPriority {
        self.priority
    }
    /// Returns the session execution mode.
    #[must_use]
    pub const fn mode(&self) -> SessionExecutionMode {
        self.mode
    }
    /// Configures user approval provider.
    #[must_use]
    pub fn with_approval_provider(mut self, provider: Arc<dyn ApprovalProvider>) -> Self {
        self.registry.set_permission_broker(Arc::new(
            crate::broker::ApprovalProviderBrokerAdapter::new(Arc::clone(&provider)),
        ));
        self.registry
            .record_inherited_approval_provider(Arc::clone(&provider), true);
        self.approval_provider = provider;
        self.has_custom_approval_provider = true;
        self
    }

    /// Configures a headless/policy approval provider while preserving headless [`TurnTaint`] Biba stripping (`SEC-11`).
    #[must_use]
    pub fn with_headless_approval_provider(mut self, provider: Arc<dyn ApprovalProvider>) -> Self {
        self.registry.set_permission_broker(Arc::new(
            crate::broker::ApprovalProviderBrokerAdapter::new(Arc::clone(&provider)),
        ));
        self.registry
            .record_inherited_approval_provider(Arc::clone(&provider), false);
        self.approval_provider = provider;
        self.has_custom_approval_provider = false;
        self
    }

    /// Seeds initial [`TurnTaint`] inherited from a tainted parent agent (`SEC-10`).
    #[must_use]
    pub fn with_initial_turn_taint(mut self, taint: TurnTaint) -> Self {
        self.registry.publish_active_turn_taint(&taint);
        self.initial_turn_taint = Some(taint);
        self
    }
    /// Configures tool-gap yield handler.
    #[must_use]
    pub fn with_yield_handler(mut self, handler: Arc<dyn YieldHandler>) -> Self {
        self.yield_handler = Some(handler);
        self
    }
    /// Configures conversation ID for permission grants and observation scope.
    #[must_use]
    pub fn with_conversation_id(mut self, conversation_id: ConversationId) -> Self {
        let scoped = self
            .registry
            .observation_store()
            .with_scope(conversation_id.clone());
        self.registry.register_observation_tool(scoped);
        self.conversation_id = Some(conversation_id);
        self
    }
    /// Attaches a session-scoped [`llm_tool::SurrogateVault`] to this [`AgentLoop`] and its [`ToolRegistry`].
    #[must_use]
    pub fn with_surrogate_vault(mut self, vault: llm_tool::SurrogateVault) -> Self {
        self.registry.set_surrogate_vault(vault);
        self
    }
    /// Obtains this loop's session [`llm_tool::SurrogateVault`], lazily initializing one if absent.
    ///
    /// # Errors
    /// Returns [`llm_tool::ToolError`] if the underlying context lock is poisoned.
    pub fn surrogate_vault(&self) -> Result<llm_tool::SurrogateVault, llm_tool::ToolError> {
        self.registry.surrogate_vault()
    }
    /// Mints a `<surrogate:kind:id>` handle in this loop's session [`llm_tool::SurrogateVault`].
    ///
    /// # Errors
    /// Returns [`crate::tool::ToolError`] if `kind` or `raw_value` is invalid.
    pub fn mint_surrogate(
        &self,
        kind: &str,
        raw_value: impl Into<String>,
    ) -> Result<llm_tool::SurrogateHandle, crate::tool::ToolError> {
        self.registry.mint_surrogate(kind, raw_value)
    }
    /// Configures context planner for token budgeting and compaction.
    #[must_use]
    pub fn with_context_planner(mut self, mut planner: ContextPlanner) -> Self {
        if planner.memory_store.is_none()
            && let Some(ms) = self.registry.memory_store()
        {
            planner = planner.with_memory_store(ms);
        }
        // L165.D.7: compaction must preserve the live plan + checklist the agent is working from.
        if planner.todo_store.is_none()
            && let Some(todos) = self.registry.todo_store()
        {
            planner = planner.with_todo_store(todos);
        }
        if planner.plan_mode_state.is_none()
            && let Some(plan) = self.registry.plan_mode_state()
        {
            planner = planner.with_plan_mode_state(plan);
        }
        self.context_planner = Some(planner);
        self
    }
    /// Accesses the active context planner, if configured.
    #[must_use]
    pub const fn context_planner(&self) -> Option<&ContextPlanner> {
        self.context_planner.as_ref()
    }
    /// Sets an optional system prompt to ensure at the start of conversation history.
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }
    /// Inherits the parent conversation's exact Zone 0 system prompt and sorted tool schemas (`L83.B.5`).
    #[must_use]
    pub fn with_zone0_prefix(
        mut self,
        system_prompt: impl Into<String>,
        mut tool_specs: Vec<crate::tool::ToolSpec>,
    ) -> Self {
        tool_specs.sort_by(|a, b| a.name.cmp(&b.name));
        self.system_prompt = Some(system_prompt.into());
        self.zone0_tool_specs = Some(tool_specs);
        self
    }
    /// Returns a reference to the active tool registry.
    #[must_use]
    pub const fn registry(&self) -> &ToolRegistry {
        &self.registry
    }
    /// Returns a reference to the active budgets.
    #[must_use]
    pub const fn budgets(&self) -> &AgentBudgets {
        &self.budgets
    }
    /// Runs the agent loop until completion or budget exhaustion.
    pub async fn run(
        &self,
        backend: &dyn InferenceBackend,
        initial_messages: Vec<Message>,
    ) -> AgentOutcome {
        self.run_with_events(backend, initial_messages, |_event| {})
            .await
    }
    /// Runs the agent loop emitting diagnostic events.
    pub async fn run_with_events<F>(
        &self,
        backend: &dyn InferenceBackend,
        initial_messages: Vec<Message>,
        mut on_event: F,
    ) -> AgentOutcome
    where
        F: FnMut(AgentLoopEvent) + Send,
    {
        let mut messages = initial_messages;
        if let Some(engine) = &self.hook_engine {
            let payload_str = serde_json::to_string(&crate::hooks::SessionStartPayload::fresh())
                .unwrap_or_else(|err| {
                    tracing::debug!(error = %err, "failed to serialize SessionStartPayload::fresh");
                    String::from("{}")
                });
            if let Err(err) = engine
                .dispatch(&crate::hooks::HookEvent::SessionStart, payload_str)
                .await
            {
                tracing::warn!(error = ?err, hook_event = "SessionStart", "agent loop SessionStart hook dispatch failed");
            }
        }
        self.ensure_system_prompt(&mut messages);
        let ids = RunIdScope::generate();
        if let Some((run_id, inbox)) = &self.inbox {
            let batch = inbox.drain_messages_bounded(run_id, "turn_start", 0);
            Self::append_bounded_inbox_batch_to_history(
                &self.registry,
                &ids,
                &mut messages,
                &batch,
                None,
            );
        } else {
            let exec_ctx = self.registry.execution_context();
            if exec_ctx
                .inbox
                .slot_for_run(&exec_ctx.run_id)
                .activity_snapshot()
                .queued_messages
                > 0
            {
                let batch =
                    exec_ctx
                        .inbox
                        .drain_messages_bounded(&exec_ctx.run_id, "turn_start", 0);
                Self::append_bounded_inbox_batch_to_history(
                    &self.registry,
                    &ids,
                    &mut messages,
                    &batch,
                    None,
                );
            }
        }
        let start_time = Instant::now();
        let mut loop_detector = LoopDetector::new();
        let mut stats = AgentStats::default();
        let mut turn_taint = match &self.initial_turn_taint {
            Some(initial) => initial.clone(),
            None => TurnTaint::default(),
        };
        turn_taint.reconstruct_from_messages(&messages);
        self.registry.publish_active_turn_taint(&turn_taint);
        let mut ctx = StepContext {
            backend,
            messages: &mut messages,
            start_time,
            last_activity: start_time,
            loop_detector: &mut loop_detector,
            stats: &mut stats,
            turn_taint: &mut turn_taint,
            checkpoint_sink: None,
            on_event: &mut on_event,
            ids: &ids,
            malformed_streak: 0,
        };
        for step in 0..self.budgets.max_steps {
            if step > 0 {
                let active_inbox = self.inbox.as_ref().map_or_else(
                    || {
                        let ec = self.registry.execution_context();
                        (ec.run_id.as_str(), &ec.inbox)
                    },
                    |(rid, ib)| (rid.as_str(), ib),
                );
                if active_inbox
                    .1
                    .slot_for_run(active_inbox.0)
                    .activity_snapshot()
                    .queued_messages
                    > 0
                {
                    let batch =
                        active_inbox
                            .1
                            .drain_messages_bounded(active_inbox.0, "step_wakeup", 0);
                    Self::append_bounded_inbox_batch_to_history(
                        &self.registry,
                        ctx.ids,
                        ctx.messages,
                        &batch,
                        Some(ctx.turn_taint),
                    );
                }
            }
            ctx.stats.steps = ctx.stats.steps.saturating_add(1);
            match self.run_single_step(step, &mut ctx).await {
                StepControl::Continue => {}
                StepControl::Park(parked_turn) => {
                    stats.wall_clock_duration = start_time.elapsed();
                    return AgentOutcome {
                        messages,
                        finish_reason: FinishReason::Stop,
                        stats,
                        parked: Some(parked_turn),
                    };
                }
                StepControl::Complete(finish_reason) => {
                    stats.wall_clock_duration = start_time.elapsed();
                    return AgentOutcome {
                        messages,
                        finish_reason,
                        stats,
                        parked: None,
                    };
                }
            }
        }
        stats.wall_clock_duration = start_time.elapsed();
        AgentOutcome {
            messages,
            finish_reason: FinishReason::BudgetExceeded(BudgetKind::Steps),
            stats,
            parked: None,
        }
    }
    /// Runs the agent loop with write-ahead checkpoints persisted to `store`.
    ///
    /// # Errors
    /// Returns [`TaskError`] if checkpoint synchronization to storage fails.
    pub async fn run_durable<S, F>(
        &self,
        backend: &dyn InferenceBackend,
        task: &mut TaskRecord,
        store: &S,
        mut on_event: F,
    ) -> Result<AgentOutcome, TaskError>
    where
        S: TaskStore,
        F: FnMut(AgentLoopEvent) + Send,
    {
        let mut sink = TaskStoreCheckpointSink::new(task, store);
        let mut messages = sink.task().checkpoint.messages.clone();
        if let Some(engine) = &self.hook_engine {
            let payload_str = serde_json::to_string(&crate::hooks::SessionStartPayload::resumed(
                "durable_checkpoint",
            ))
            .unwrap_or_else(|err| {
                tracing::debug!(error = %err, "failed to serialize SessionStartPayload::resumed");
                String::from("{}")
            });
            if let Err(err) = engine
                .dispatch(&crate::hooks::HookEvent::SessionStart, payload_str)
                .await
            {
                tracing::warn!(error = ?err, hook_event = "SessionStart", "durable agent loop SessionStart hook dispatch failed");
            }
        }
        self.ensure_system_prompt(&mut messages);
        let ids = RunIdScope::generate();
        if let Some((run_id, inbox)) = &self.inbox {
            let batch = inbox.drain_messages_bounded(run_id, "turn_start", 0);
            Self::append_bounded_inbox_batch_to_history(
                &self.registry,
                &ids,
                &mut messages,
                &batch,
                None,
            );
        }
        let start_step = sink.task().checkpoint.step;
        let start_time = Instant::now();
        let mut loop_detector = LoopDetector::new();
        let mut stats = AgentStats::default();
        let mut turn_taint = sink.task().checkpoint.turn_taint.clone();
        turn_taint.reconstruct_from_messages(&messages);
        self.registry.publish_active_turn_taint(&turn_taint);
        let checkpoint_sink: Option<&mut dyn CheckpointSink> =
            if self.mode == SessionExecutionMode::Anonymous {
                None
            } else {
                Some(&mut sink)
            };
        let mut ctx = StepContext {
            backend,
            messages: &mut messages,
            start_time,
            last_activity: start_time,
            loop_detector: &mut loop_detector,
            stats: &mut stats,
            turn_taint: &mut turn_taint,
            checkpoint_sink,
            on_event: &mut on_event,
            ids: &ids,
            malformed_streak: 0,
        };
        for step in start_step..self.budgets.max_steps {
            if let Some(ref mut s) = ctx.checkpoint_sink {
                s.set_turn_taint(ctx.turn_taint);
                s.checkpoint_before_step(step, ctx.messages).await?;
            }
            ctx.stats.steps = ctx.stats.steps.saturating_add(1);
            match self.run_single_step(step, &mut ctx).await {
                StepControl::Continue => {}
                StepControl::Park(parked_turn) => {
                    ctx.stats.wall_clock_duration = start_time.elapsed();
                    let finish_reason = FinishReason::Stop;
                    if let Some(ref mut s) = ctx.checkpoint_sink {
                        s.set_turn_taint(ctx.turn_taint);
                        s.checkpoint_finalize(&finish_reason, ctx.messages).await?;
                    }
                    return Ok(AgentOutcome {
                        messages,
                        finish_reason,
                        stats,
                        parked: Some(parked_turn),
                    });
                }
                StepControl::Complete(finish_reason) => {
                    ctx.stats.wall_clock_duration = start_time.elapsed();
                    if let Some(ref mut s) = ctx.checkpoint_sink {
                        s.set_turn_taint(ctx.turn_taint);
                        s.checkpoint_finalize(&finish_reason, ctx.messages).await?;
                    }
                    return Ok(AgentOutcome {
                        messages,
                        finish_reason,
                        stats,
                        parked: None,
                    });
                }
            }
        }
        ctx.stats.wall_clock_duration = start_time.elapsed();
        let finish_reason = FinishReason::BudgetExceeded(BudgetKind::Steps);
        if let Some(ref mut s) = ctx.checkpoint_sink {
            s.set_turn_taint(ctx.turn_taint);
            s.checkpoint_finalize(&finish_reason, ctx.messages).await?;
        }

        Ok(AgentOutcome {
            messages,
            finish_reason,
            stats,
            parked: None,
        })
    }
    async fn execute_generate_and_parse_step<F>(
        &self,
        step: usize,
        ctx: &mut StepContext<'_, F>,
    ) -> Result<GeneratedTurn, FinishReason>
    where
        F: FnMut(AgentLoopEvent) + Send,
    {
        (ctx.on_event)(AgentLoopEvent::PhaseTransition {
            step,
            phase: AgentPhase::Render,
        });
        if let Some(planner) = &self.context_planner {
            let tool_specs = self
                .zone0_tool_specs
                .clone()
                .unwrap_or_else(|| self.registry.tool_specs());
            let on_ev = &mut *ctx.on_event;
            match planner
                .plan_and_compact_with_backend_and_progress(
                    ctx.messages,
                    &tool_specs,
                    self.registry.bookmark_store(),
                    Some(ctx.backend),
                    |before_tokens, available_tokens, candidate_turns, summary_token_budget| {
                        on_ev(AgentLoopEvent::ContextCompactionStarted {
                            before_tokens,
                            available_tokens,
                            candidate_turns,
                            summary_token_budget,
                        });
                    },
                )
                .await
            {
                Ok((compacted, opt_ev)) => {
                    *ctx.messages = compacted;
                    if let Some(ev) = opt_ev {
                        (ctx.on_event)(AgentLoopEvent::ContextCompacted(ev));
                    }
                }
                Err(err) => {
                    return Err(FinishReason::Error(err.to_string()));
                }
            }
        }
        if let Some(err) = self.check_wall_clock(&ctx.start_time, &ctx.last_activity) {
            return Err(err);
        }
        (ctx.on_event)(AgentLoopEvent::PhaseTransition {
            step,
            phase: AgentPhase::Generate,
        });
        let (full_text, reasoning) = match self.generate_tokens(step, ctx).await {
            Ok(pair) => pair,
            Err(FinishReason::LoopDetected { details }) => {
                if let Some(recovered) = stream::try_recover_degenerate_tool_call_turn(
                    step,
                    ctx.ids,
                    ctx.messages,
                    ctx.turn_taint,
                ) {
                    return Ok(recovered);
                }
                return Err(FinishReason::LoopDetected { details });
            }
            Err(other) => return Err(other),
        };
        (ctx.on_event)(AgentLoopEvent::PhaseTransition {
            step,
            phase: AgentPhase::Parse,
        });
        let ids = ctx.ids;
        let explicit_ids = crate::types::extract_explicit_tool_call_ids(&full_text);
        let id_allocator = |index: usize| {
            explicit_ids
                .get(index)
                .and_then(Clone::clone)
                .unwrap_or_else(|| ids.tool_call_id(step, index))
        };
        let mut parse = parse_tool_calls_outcome(&full_text, 0, &id_allocator);
        let active_specs = self
            .zone0_tool_specs
            .clone()
            .unwrap_or_else(|| self.registry.active_prompt_tool_specs());
        parse.try_recover_unmatched_tool_calls_with_registry(
            &active_specs,
            &self.registry,
            0,
            &id_allocator,
        );
        if active_specs.len() == 1
            && let Some(single_spec) = active_specs.first()
        {
            parse.try_parse_single_tool_json_fallback(single_spec, id_allocator(0));
        }
        if ctx.turn_taint.has_network_taint() && !parse.clean_text.is_empty() {
            parse.clean_text = crate::quarantine::sanitize_outbound_reply(
                &parse.clean_text,
                ctx.turn_taint.to_lattice_taint(),
                None,
            );
        }
        Ok(GeneratedTurn { parse, reasoning })
    }
    /// Tracks the malformed-call streak and renders the corrective observation, or ends the turn
    /// once [`MAX_MALFORMED_TOOL_CALL_RETRIES`] consecutive steps were malformed (`L164.B.1`).
    fn handle_malformed_tool_calls<F>(
        &self,
        step: usize,
        malformed: &[MalformedToolCall],
        ctx: &mut StepContext<'_, F>,
    ) -> Result<Option<Message>, FinishReason> {
        if malformed.is_empty() {
            ctx.malformed_streak = 0;
            return Ok(None);
        }
        ctx.malformed_streak = ctx.malformed_streak.saturating_add(1);
        for m in malformed {
            tracing::warn!(
                step,
                streak = ctx.malformed_streak,
                reason = m.reason.as_str(),
                name = ?m.name,
                excerpt = %m.raw_excerpt,
                "model emitted a malformed tool call"
            );
        }
        let Some(retries_left) = MAX_MALFORMED_TOOL_CALL_RETRIES.checked_sub(ctx.malformed_streak)
        else {
            return Err(FinishReason::MalformedToolCalls {
                attempts: ctx.malformed_streak,
            });
        };
        self.build_malformed_tool_call_observation(ctx.backend, ctx.ids, malformed, retries_left)
            .map(Some)
            .map_err(|err| {
                tracing::error!(error = %err, "malformed tool call observation failed to render");
                FinishReason::Error(err.to_string())
            })
    }
    fn evaluate_tool_calls_or_stop<F>(
        &self,
        step: usize,
        turn: &ParsedTurnContent<'_>,
        ctx: &mut StepContext<'_, F>,
    ) -> Result<Vec<CallGate>, FinishReason> {
        let verdict = if turn.parsed_calls.is_empty() {
            Err(FinishReason::Stop)
        } else {
            self.check_tool_call_limits(turn.parsed_calls, ctx.stats, ctx.loop_detector)
        };
        match &verdict {
            Ok(_) => {}
            Err(stop_reason) => {
                tracing::trace!(
                    step,
                    ?stop_reason,
                    "recording assistant message on terminal verdict"
                );
                let asst_msg = Self::build_assistant_message(
                    ctx.ids,
                    step,
                    turn.clean_text,
                    turn.reasoning_text,
                    turn.parsed_calls,
                    ctx.messages,
                );
                self.record_message_in_search_indices(&asst_msg);
                ctx.messages.push(asst_msg);
            }
        }
        verdict
    }
    async fn run_single_step<F>(&self, step: usize, ctx: &mut StepContext<'_, F>) -> StepControl
    where
        F: FnMut(AgentLoopEvent) + Send,
    {
        if !self.registry.execution_control().wait_while_paused().await {
            return StepControl::Complete(FinishReason::Cancelled);
        }
        let run_id = &self.registry.execution_context().run_id;
        if !run_id.is_empty() && run_id != crate::registry::DEFAULT_SCHEDULE_OWNER_RUN_ID {
            let steered_notes = self
                .registry
                .execution_context()
                .subagent_supervisor
                .take_pending_notes(run_id);
            for note in steered_notes {
                let envelope = crate::prompts::render_user_steer_envelope(
                    crate::prompts::SteerMode::AfterCurrentTool,
                    &note.note,
                );
                let mut steer_msg = Message::new(Role::User, envelope);
                steer_msg.id = ctx.ids.next_injected_message_id();
                self.record_message_in_search_indices(&steer_msg);
                ctx.messages.push(steer_msg);
            }
        }
        if step == 0 {
            for msg in ctx.messages.iter() {
                self.record_message_in_search_indices(msg);
            }
        }
        let generated = match self.execute_generate_and_parse_step(step, ctx).await {
            Ok(generated) => generated,
            Err(finish) => return StepControl::Complete(finish),
        };
        let turn = ParsedTurnContent {
            clean_text: &generated.parse.clean_text,
            reasoning_text: &generated.reasoning,
            parsed_calls: &generated.parse.calls,
        };
        let malformed_observation =
            match self.handle_malformed_tool_calls(step, &generated.parse.malformed, ctx) {
                Ok(observation) => observation,
                Err(reason) => {
                    self.push_assistant_turn(step, &turn, ctx);
                    return StepControl::Complete(reason);
                }
            };
        if turn.parsed_calls.is_empty()
            && let Some(observation) = malformed_observation
        {
            self.push_assistant_turn(step, &turn, ctx);
            self.record_message_in_search_indices(&observation);
            ctx.messages.push(observation);
            return StepControl::Continue;
        }
        let gates = match self.evaluate_tool_calls_or_stop(step, &turn, ctx) {
            Ok(gates) => gates,
            Err(reason) => {
                if reason == FinishReason::Stop
                    && step.saturating_add(1) < self.budgets.max_steps
                    && self
                        .try_await_reactive_inbox_wakeup(
                            &ctx.start_time,
                            &ctx.last_activity,
                            ctx.ids,
                            ctx.messages,
                            ctx.turn_taint,
                        )
                        .await
                {
                    return StepControl::Continue;
                }
                return StepControl::Complete(reason);
            }
        };
        self.registry.publish_active_turn_taint(ctx.turn_taint);
        let any_tool_cancelled = match self.process_tool_execution(step, turn, &gates, ctx).await {
            Ok(cancelled) => cancelled,
            Err(finish) => return StepControl::Complete(finish),
        };
        if let Some(observation) = malformed_observation {
            self.record_message_in_search_indices(&observation);
            ctx.messages.push(observation);
        }
        if any_tool_cancelled {
            for post_step in 0..self.budgets.max_post_cancel_steps {
                let ack_step = step.saturating_add(1).saturating_add(post_step);
                ctx.stats.steps = ctx.stats.steps.saturating_add(1);
                match self.execute_generate_and_parse_step(ack_step, ctx).await {
                    Ok(GeneratedTurn {
                        parse:
                            ToolCallParse {
                                clean_text: ack_text,
                                calls: suppressed_calls,
                                malformed: suppressed_malformed,
                            },
                        reasoning: ack_reasoning,
                    }) => {
                        if !suppressed_calls.is_empty() || !suppressed_malformed.is_empty() {
                            tracing::debug!(
                                ack_step,
                                suppressed_calls = suppressed_calls.len(),
                                suppressed_malformed = suppressed_malformed.len(),
                                "post-cancel acknowledgement tool calls are never executed"
                            );
                        }
                        let final_ack = if ack_text.trim().is_empty() {
                            crate::names::DEFAULT_POST_CANCEL_ACK_TEXT.to_owned()
                        } else {
                            ack_text
                        };
                        let asst_msg = Self::build_assistant_message(
                            ctx.ids,
                            ack_step,
                            &final_ack,
                            &ack_reasoning,
                            &[],
                            ctx.messages,
                        );
                        self.record_message_in_search_indices(&asst_msg);
                        ctx.messages.push(asst_msg);
                    }
                    Err(finish) => return StepControl::Complete(finish),
                }
            }
            return StepControl::Complete(FinishReason::Stop);
        }
        if let Some((run_id, inbox)) = &self.inbox
            && let Some(idle) = inbox.idle_state(run_id)
        {
            return StepControl::Park(idle.to_parked_turn());
        }
        let exec_ctx = self.registry.execution_context();
        if let Some(idle) = exec_ctx.inbox.idle_state(&exec_ctx.run_id) {
            return StepControl::Park(idle.to_parked_turn());
        }
        if let Some((run_id, _)) = &self.inbox
            && let Some(idle) = exec_ctx.inbox.idle_state(run_id)
        {
            return StepControl::Park(idle.to_parked_turn());
        }
        if let Some(engine) = &self.hook_engine {
            match engine
                .dispatch(&crate::hooks::HookEvent::TurnEnd, String::new())
                .await
            {
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        error = ?err,
                        hook_event = "TurnEnd",
                        "agent loop TurnEnd hook dispatch failed"
                    );
                }
            }
        }
        StepControl::Continue
    }
    fn check_tool_call_limits(
        &self,
        calls: &[ParsedToolCall],
        stats: &AgentStats,
        loop_detector: &mut LoopDetector,
    ) -> Result<Vec<CallGate>, FinishReason> {
        let new_total_calls = stats.tool_calls.saturating_add(calls.len());
        if new_total_calls > self.budgets.max_tool_calls {
            return Err(FinishReason::BudgetExceeded(BudgetKind::ToolCalls));
        }
        calls
            .iter()
            .map(
                |call| match loop_detector.check(&call.name, &call.arguments) {
                    LoopVerdict::Fresh => Ok(CallGate::Execute),
                    LoopVerdict::Nudge { details } => Ok(CallGate::Nudge { details }),
                    LoopVerdict::Abort(reason) => Err(reason),
                },
            )
            .collect()
    }
    fn push_assistant_turn<F>(
        &self,
        step: usize,
        turn: &ParsedTurnContent<'_>,
        ctx: &mut StepContext<'_, F>,
    ) {
        let asst_msg = Self::build_assistant_message(
            ctx.ids,
            step,
            turn.clean_text,
            turn.reasoning_text,
            turn.parsed_calls,
            ctx.messages,
        );
        self.record_message_in_search_indices(&asst_msg);
        ctx.messages.push(asst_msg);
    }
}

mod agent_loop_tail;
mod batch;
#[cfg(test)]
mod tests;
