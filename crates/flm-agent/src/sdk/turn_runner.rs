//! Turn execution, context compaction, step streaming, and outcome persistence for [`super::handle::AgentHandle`].

use std::{
    fmt::Write as _,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicU32, Ordering},
    },
};

use tokio::sync::{Mutex as AsyncMutex, mpsc};

use super::{
    config::{
        AskUserHandler, BudgetConfig, HookPoint, Hooks, OnCompactionContext, PostTurnContext,
        PreTurnContext, SdkAgentConfig, StopArgs, StopDecision, SystemInstructions,
    },
    handle::{SdkApprovalAdapter, SharedAgentState},
    models::ModelSpec,
    tools_ext::ToolExecutionTraceLog,
    types::{
        ChatResponseSharedState, ConversationMessage, Error, Step, StreamChunk, UsageMetadata,
    },
};
use crate::{
    agent_loop::{AgentLoop, AgentLoopEvent, AgentOutcome, AgentPhase, ApprovalProvider},
    backend::InferenceBackend,
    context::{BackendTokenCounter, ContextBudgetConfig, ContextPlanner},
    message::{ContentPart, Message, MessageMeta, Role},
    prompts::render_agent_prompt,
    registry::ToolRegistry,
    types::{ConversationId, MessageId, TokenCount},
};

const DEFAULT_FALLBACK_CONV_ID: &str = "sdk_conv";
const DEFAULT_STOP_CONTINUATION_REASON: &str = "Continue.";
const MAX_CLAMPED_CONTEXT_TOKENS: u32 = 1_000_000;
const COMPACTION_THRESHOLD_HEADROOM_TOKENS: usize = 4096;
const DEFAULT_RESERVED_COMPLETION_TOKENS: u32 = 512;

pub(crate) struct TurnTaskContext {
    pub(crate) backend_lock: Arc<RwLock<Arc<dyn InferenceBackend>>>,
    pub(crate) compactor_lock: Arc<RwLock<Option<Arc<dyn InferenceBackend>>>>,
    pub(crate) registry_lock: Arc<RwLock<ToolRegistry>>,
    pub(crate) config: SdkAgentConfig,
    pub(crate) hooks: Option<Arc<Hooks>>,
    pub(crate) policy_handler: Option<Arc<dyn AskUserHandler>>,
    pub(crate) conv_id_opt: Option<String>,
    pub(crate) prompt_text: String,
    pub(crate) messages_arc: Arc<Mutex<Vec<Message>>>,
    pub(crate) turn_count_arc: Arc<AtomicU32>,
    pub(crate) total_usage_arc: Arc<Mutex<UsageMetadata>>,
    pub(crate) last_usage_arc: Arc<Mutex<UsageMetadata>>,
    pub(crate) last_resp_arc: Arc<Mutex<Option<String>>>,
    pub(crate) comp_indices_arc: Arc<Mutex<Vec<u32>>>,
    pub(crate) last_shared_state: Arc<Mutex<Option<SharedAgentState>>>,
    pub(crate) turn_mutex: Arc<AsyncMutex<()>>,
    pub(crate) tx: mpsc::Sender<Result<StreamChunk, Error>>,
    pub(crate) shared_state: Arc<Mutex<ChatResponseSharedState>>,
}

struct ResolvedTurnInputs {
    backend: Arc<dyn InferenceBackend>,
    compactor: Option<Arc<dyn InferenceBackend>>,
    registry: ToolRegistry,
}

fn snapshot_turn_inputs(ctx: &TurnTaskContext) -> ResolvedTurnInputs {
    let backend = ctx
        .backend_lock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let compactor = ctx
        .compactor_lock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let registry = ctx
        .registry_lock
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    ResolvedTurnInputs {
        backend,
        compactor,
        registry,
    }
}

fn append_system_and_user_turn_messages(
    ctx: &TurnTaskContext,
    inputs: &ResolvedTurnInputs,
) -> Vec<Message> {
    let sys_prompt =
        build_effective_system_prompt(&ctx.config, &inputs.registry, inputs.backend.caps());
    let mut guard = ctx
        .messages_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(first_sys) = guard.first_mut().filter(|m| m.role == Role::System) {
        first_sys.content = vec![ContentPart::Text(sys_prompt)];
    } else {
        guard.insert(
            0,
            Message {
                id: MessageId::new(crate::agent_loop::SYSTEM_MESSAGE_ID),
                role: Role::System,
                content: vec![ContentPart::Text(sys_prompt)],
                meta: MessageMeta::default(),
            },
        );
    }
    let user_seq = guard.len();
    guard.push(Message {
        id: MessageId::new(format!("user_msg_{user_seq}")),
        role: Role::User,
        content: vec![ContentPart::Text(ctx.prompt_text.clone())],
        meta: MessageMeta::default(),
    });
    guard.clone()
}

fn resolve_turn_budget_config(
    ctx: &TurnTaskContext,
    backend: &dyn InferenceBackend,
) -> ContextBudgetConfig {
    let max_ctx = ctx
        .config
        .compaction_config
        .as_ref()
        .map(|c| clamp_usize_to_context_u32(c.max_context_tokens))
        .or_else(|| {
            ctx.config
                .capabilities
                .as_ref()
                .and_then(|c| c.compaction_threshold)
                .map(|t| {
                    clamp_usize_to_context_u32(
                        t.saturating_add(COMPACTION_THRESHOLD_HEADROOM_TOKENS),
                    )
                })
        })
        .unwrap_or_else(|| backend.caps().max_context_length.0);
    ContextBudgetConfig::from_backend_caps(
        &crate::backend::BackendCaps {
            max_context_length: TokenCount::new(max_ctx),
            ..*backend.caps()
        },
        None,
        DEFAULT_RESERVED_COMPLETION_TOKENS,
    )
}

fn record_compaction_occurrence(ctx: &TurnTaskContext) {
    if let Some(ref h) = ctx.hooks {
        h.run_on_compaction(&OnCompactionContext::default());
    }
    let turn_idx = ctx.turn_count_arc.load(Ordering::SeqCst);
    ctx.comp_indices_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(turn_idx);
}

async fn prepare_and_compact_turn_messages(
    ctx: &TurnTaskContext,
    inputs: &ResolvedTurnInputs,
) -> (Vec<Message>, u32) {
    let mut active_messages = append_system_and_user_turn_messages(ctx, inputs);
    let budget_cfg = resolve_turn_budget_config(ctx, inputs.backend.as_ref());
    let tool_specs = inputs.registry.tool_specs();
    let planner = ContextPlanner::new(
        budget_cfg,
        Arc::new(BackendTokenCounter::new(Arc::clone(&inputs.backend))),
    );
    let breakdown = planner.compute_breakdown(&active_messages, &tool_specs);
    let used_tokens_u32 = breakdown.total_used_tokens;
    let used_tokens = used_tokens_u32 as usize;
    let user_turn_count = active_messages
        .iter()
        .filter(|m| m.role == Role::User)
        .count();
    let custom_thresh_exceeded = user_turn_count > 1
        && (ctx
            .config
            .capabilities
            .as_ref()
            .and_then(|c| c.compaction_threshold)
            .is_some_and(|t| used_tokens >= t)
            || ctx
                .config
                .compaction_config
                .as_ref()
                .is_some_and(|c| used_tokens >= c.token_threshold));

    let comp_backend = inputs.compactor.as_ref().unwrap_or(&inputs.backend);
    if custom_thresh_exceeded {
        let custom_planner =
            planner.with_compaction_policy(crate::context::CompactionPolicyConfig {
                preserved_recent_turns: 1,
                ..crate::context::CompactionPolicyConfig::default()
            });
        let ev = custom_planner
            .compact_with_request_and_backend(
                &mut active_messages,
                &tool_specs,
                &crate::BookmarkStore::default(),
                &crate::context::CompactionRequest::default(),
                comp_backend.as_ref(),
            )
            .await;
        if ev.evicted_turns > 0 {
            record_compaction_occurrence(ctx);
        }
    } else if breakdown.exceeds_budget() {
        match planner
            .plan_and_compact_with_backend(
                &active_messages,
                &tool_specs,
                None,
                Some(comp_backend.as_ref()),
            )
            .await
        {
            Ok((compacted, Some(_ev))) => {
                record_compaction_occurrence(ctx);
                active_messages = compacted;
            }
            Ok((_, None)) => {}
            Err(err) => {
                tracing::warn!(error = %err, "context compaction warning in SDK turn");
            }
        }
    }

    (active_messages, used_tokens_u32)
}

struct LoopEventForwarder<'a> {
    step_text: &'a mut String,
    step_thought: &'a mut String,
    step_tools: &'a mut Vec<String>,
    tx_events: &'a mpsc::UnboundedSender<StreamChunk>,
    shared_state: &'a Arc<Mutex<ChatResponseSharedState>>,
    comp_indices: &'a Arc<Mutex<Vec<u32>>>,
    trace_log: &'a ToolExecutionTraceLog,
    hooks: Option<&'a Arc<Hooks>>,
    current_turn_idx: u32,
}

struct TurnRuntimeState {
    backend: Arc<dyn InferenceBackend>,
    config: SdkAgentConfig,
    hooks: Option<Arc<Hooks>>,
    policy_handler: Option<Arc<dyn AskUserHandler>>,
    conv_id_opt: Option<String>,
    messages_arc: Arc<Mutex<Vec<Message>>>,
    turn_count_arc: Arc<AtomicU32>,
    total_usage_arc: Arc<Mutex<UsageMetadata>>,
    last_usage_arc: Arc<Mutex<UsageMetadata>>,
    last_resp_arc: Arc<Mutex<Option<String>>>,
    comp_indices_arc: Arc<Mutex<Vec<u32>>>,
    last_shared_state: Arc<Mutex<Option<SharedAgentState>>>,
    tx: mpsc::Sender<Result<StreamChunk, Error>>,
    shared_state: Arc<Mutex<ChatResponseSharedState>>,
}

impl TurnTaskContext {
    fn into_runtime_state(self, backend: Arc<dyn InferenceBackend>) -> TurnRuntimeState {
        TurnRuntimeState {
            backend,
            config: self.config,
            hooks: self.hooks,
            policy_handler: self.policy_handler,
            conv_id_opt: self.conv_id_opt,
            messages_arc: self.messages_arc,
            turn_count_arc: self.turn_count_arc,
            total_usage_arc: self.total_usage_arc,
            last_usage_arc: self.last_usage_arc,
            last_resp_arc: self.last_resp_arc,
            comp_indices_arc: self.comp_indices_arc,
            last_shared_state: self.last_shared_state,
            tx: self.tx,
            shared_state: self.shared_state,
        }
    }
}

struct StepFlushBuffers<'a> {
    text: &'a mut String,
    thought: &'a mut String,
    tools: &'a mut Vec<String>,
}

impl LoopEventForwarder<'_> {
    fn handle(&mut self, event: AgentLoopEvent) {
        match event {
            AgentLoopEvent::TokenChunk(delta) => {
                self.step_text.push_str(&delta);
                if let Err(err) = self.tx_events.send(StreamChunk::Text(delta)) {
                    tracing::trace!(error = %err, "in-turn chunk receiver closed on Text");
                }
            }
            AgentLoopEvent::ReasoningChunk(thought) => {
                self.step_thought.push_str(&thought);
                if let Err(err) = self.tx_events.send(StreamChunk::Thought(thought)) {
                    tracing::trace!(error = %err, "in-turn chunk receiver closed on Thought");
                }
            }
            AgentLoopEvent::ToolExecutionStarted { name, .. } => {
                self.step_tools.push(name.as_str().to_owned());
            }
            AgentLoopEvent::ToolExecutionCompleted {
                call_id,
                name,
                is_error,
                ..
            } => {
                let recorded_args = self
                    .trace_log
                    .take_args_for_call(call_id.as_str(), name.as_str());
                let recorded_out = self
                    .trace_log
                    .take_output_for_call(call_id.as_str(), name.as_str());
                if let Err(err) = self.tx_events.send(StreamChunk::ToolCall {
                    id: call_id.as_str().to_owned(),
                    name: name.as_str().to_owned(),
                    arguments: recorded_args,
                }) {
                    tracing::trace!(error = %err, "in-turn chunk receiver closed on ToolCall");
                }
                if let Err(err) = self.tx_events.send(StreamChunk::ToolResult {
                    id: call_id.as_str().to_owned(),
                    name: name.as_str().to_owned(),
                    output: recorded_out,
                    is_error,
                }) {
                    tracing::trace!(error = %err, "in-turn chunk receiver closed on ToolResult");
                }
            }
            AgentLoopEvent::PhaseTransition {
                step,
                phase: AgentPhase::Observe | AgentPhase::Done,
            } => {
                flush_step_chunk(
                    step,
                    &mut StepFlushBuffers {
                        text: self.step_text,
                        thought: self.step_thought,
                        tools: self.step_tools,
                    },
                    self.shared_state,
                    self.tx_events,
                );
            }
            AgentLoopEvent::ContextCompacted(_) => {
                if let Some(h) = self.hooks {
                    h.run_on_compaction(&OnCompactionContext::default());
                }
                self.comp_indices
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(self.current_turn_idx);
            }
            _ => {}
        }
    }
}

fn evaluate_post_turn_and_stop_hook(
    state: &TurnRuntimeState,
    current_turn_idx: u32,
    stop_hook_active: &mut bool,
    messages: &mut Vec<Message>,
) -> bool {
    let Some(ref h) = state.hooks else {
        return false;
    };
    let assistant_text = extract_final_assistant_text(messages);
    h.run_post_turn(&PostTurnContext {
        response_text: assistant_text.clone(),
        turn_number: current_turn_idx,
    });
    if *stop_hook_active {
        return false;
    }
    let stop_res = h.run_stop(&StopArgs {
        response_text: assistant_text.clone(),
        last_assistant_message: assistant_text,
        trajectory_id: state.conv_id_opt.as_deref().unwrap_or("").to_owned(),
        conversation_id: state.conv_id_opt.clone(),
        continuation_count: u32::from(*stop_hook_active),
        stop_hook_active: *stop_hook_active,
        turn_number: current_turn_idx,
        stop_reason: super::types::StopReason::Completed,
        error_message: String::new(),
    });
    if stop_res.decision != StopDecision::Continue {
        return false;
    }
    *stop_hook_active = true;
    let cont_reason = if stop_res.reason.trim().is_empty() {
        DEFAULT_STOP_CONTINUATION_REASON.to_owned()
    } else {
        stop_res.reason
    };
    let seq = messages.len();
    messages.push(Message {
        id: MessageId::new(format!("stop_cont_{seq}")),
        role: Role::User,
        content: vec![ContentPart::Text(cont_reason)],
        meta: MessageMeta::default(),
    });
    true
}

struct LoopPassParams<'a> {
    state: &'a TurnRuntimeState,
    chunk_tx: &'a mpsc::UnboundedSender<StreamChunk>,
    budgets: crate::agent_loop::AgentBudgets,
    approval_adapter: Arc<dyn ApprovalProvider>,
    conv_id: ConversationId,
    trace_log: &'a ToolExecutionTraceLog,
    current_turn_idx: u32,
}

async fn run_single_loop_pass(
    params: &LoopPassParams<'_>,
    pass_registry: ToolRegistry,
    active_messages: Vec<Message>,
) -> AgentOutcome {
    let mut agent_loop = AgentLoop::new(pass_registry)
        .with_budgets(params.budgets.clone())
        .with_conversation_id(params.conv_id.clone());
    if params.state.policy_handler.is_some() {
        agent_loop = agent_loop.with_approval_provider(Arc::clone(&params.approval_adapter));
    } else {
        agent_loop =
            agent_loop.with_headless_approval_provider(Arc::clone(&params.approval_adapter));
    }
    if let Some((temp, top_p)) = resolve_sampling_from_config(&params.state.config) {
        agent_loop = agent_loop.with_temperature(temp).with_top_p(top_p);
    }
    if let Some(max_tok) = resolve_max_output_tokens_from_config(&params.state.config) {
        agent_loop = agent_loop.with_max_tokens(TokenCount::new(max_tok));
    }

    let mut step_text = String::new();
    let mut step_thought = String::new();
    let mut step_tools: Vec<String> = Vec::new();
    let mut forwarder = LoopEventForwarder {
        step_text: &mut step_text,
        step_thought: &mut step_thought,
        step_tools: &mut step_tools,
        tx_events: params.chunk_tx,
        shared_state: &params.state.shared_state,
        comp_indices: &params.state.comp_indices_arc,
        trace_log: params.trace_log,
        hooks: params.state.hooks.as_ref(),
        current_turn_idx: params.current_turn_idx,
    };

    let pass_outcome: AgentOutcome = Box::pin(agent_loop.run_with_events(
        params.state.backend.as_ref(),
        active_messages,
        |event| forwarder.handle(event),
    ))
    .await;

    flush_step_chunk(
        pass_outcome.stats.steps.saturating_sub(1),
        &mut StepFlushBuffers {
            text: &mut step_text,
            thought: &mut step_thought,
            tools: &mut step_tools,
        },
        &params.state.shared_state,
        params.chunk_tx,
    );
    pass_outcome
}

fn spawn_chunk_forwarder_task(
    out_tx: mpsc::Sender<Result<StreamChunk, Error>>,
) -> (
    mpsc::UnboundedSender<StreamChunk>,
    tokio::task::JoinHandle<()>,
) {
    let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel::<StreamChunk>();
    let join_handle = tokio::spawn(async move {
        while let Some(chunk) = chunk_rx.recv().await {
            if let Err(send_err) = out_tx.send(Ok(chunk)).await {
                tracing::trace!(
                    error = %send_err,
                    "stream receiver dropped before all turn chunks were consumed"
                );
                break;
            }
        }
    });
    (chunk_tx, join_handle)
}

async fn run_turn_loop_passes(
    pass_params: &LoopPassParams<'_>,
    turn_registry: ToolRegistry,
    continuation_registry: Option<ToolRegistry>,
    active_messages: Vec<Message>,
) -> AgentOutcome {
    let mut first_outcome = run_single_loop_pass(pass_params, turn_registry, active_messages).await;
    if let Some(second_registry) = continuation_registry {
        let mut stop_hook_active = false;
        if evaluate_post_turn_and_stop_hook(
            pass_params.state,
            pass_params.current_turn_idx,
            &mut stop_hook_active,
            &mut first_outcome.messages,
        ) {
            let mut second_outcome =
                run_single_loop_pass(pass_params, second_registry, first_outcome.messages).await;
            let continued_again = evaluate_post_turn_and_stop_hook(
                pass_params.state,
                pass_params.current_turn_idx,
                &mut stop_hook_active,
                &mut second_outcome.messages,
            );
            debug_assert!(!continued_again);
            second_outcome
        } else {
            first_outcome
        }
    } else {
        if let Some(ref h) = pass_params.state.hooks {
            h.run_post_turn(&PostTurnContext {
                response_text: extract_final_assistant_text(&first_outcome.messages),
                turn_number: pass_params.current_turn_idx,
            });
        }
        first_outcome
    }
}

pub(crate) async fn execute_agent_turn_task(ctx: TurnTaskContext) -> Result<(), Error> {
    let turn_guard = Arc::clone(&ctx.turn_mutex).lock_owned().await;
    let current_turn_idx = ctx.turn_count_arc.load(Ordering::SeqCst);
    if let Some(ref h) = ctx.hooks {
        let pre_res = h.run_pre_turn(&PreTurnContext::new(&ctx.prompt_text, current_turn_idx));
        if !pre_res.allow {
            return Err(Error::BackendError {
                message: pre_res.message,
            });
        }
    }

    let inputs = snapshot_turn_inputs(&ctx);
    let (active_messages, prompt_u32) = prepare_and_compact_turn_messages(&ctx, &inputs).await;
    let mut turn_registry = inputs.registry;
    let state = ctx.into_runtime_state(inputs.backend);

    let budgets = state.config.budget_config.as_ref().map_or_else(
        crate::agent_loop::AgentBudgets::default,
        BudgetConfig::to_agent_budgets,
    );
    let taint_slot = turn_registry
        .tool_context()
        .get_ext::<crate::registry::InheritedTurnTaintSlot>();
    let approval_adapter: Arc<dyn ApprovalProvider> = Arc::new(SdkApprovalAdapter {
        handler: state.policy_handler.clone(),
        rules: state.config.policies.clone(),
        taint_slot,
    });
    let conv_id = state.conv_id_opt.as_deref().map_or_else(
        || ConversationId::new(DEFAULT_FALLBACK_CONV_ID),
        ConversationId::new,
    );

    let trace_log = ToolExecutionTraceLog::default();
    turn_registry.attach_hooks_and_trace(state.hooks.as_ref(), Some(&trace_log));

    let has_stop_hook = state
        .hooks
        .as_ref()
        .is_some_and(|h| h.entries().iter().any(|e| e.point == HookPoint::Stop));
    let continuation_registry = has_stop_hook.then(|| turn_registry.clone());

    let (chunk_tx, forwarder_task) = spawn_chunk_forwarder_task(state.tx.clone());
    let pass_params = LoopPassParams {
        state: &state,
        chunk_tx: &chunk_tx,
        budgets,
        approval_adapter,
        conv_id,
        trace_log: &trace_log,
        current_turn_idx,
    };

    let outcome = run_turn_loop_passes(
        &pass_params,
        turn_registry,
        continuation_registry,
        active_messages,
    )
    .await;
    let persist_res = record_and_persist_turn_outcome(&state, outcome, prompt_u32);
    drop(turn_guard);
    drop(chunk_tx);
    if let Err(join_err) = forwarder_task.await {
        tracing::warn!(error = %join_err, "SDK stream chunk forwarder task panicked");
    }
    persist_res
}

fn record_and_persist_turn_outcome(
    state: &TurnRuntimeState,
    outcome: AgentOutcome,
    prompt_u32: u32,
) -> Result<(), Error> {
    if let crate::agent_loop::FinishReason::Error(ref err_msg) = outcome.finish_reason {
        return Err(Error::BackendError {
            message: err_msg.clone(),
        });
    }
    let final_text = extract_final_assistant_text(&outcome.messages);
    let consumed_u32 = clamp_usize_to_context_u32(outcome.stats.tokens_consumed);
    let usage = UsageMetadata {
        prompt_token_count: prompt_u32,
        candidates_token_count: consumed_u32,
        thoughts_token_count: 0,
        total_token_count: prompt_u32.saturating_add(consumed_u32),
    };
    *state
        .last_usage_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = usage.clone();
    {
        let mut tot_u = state
            .total_usage_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tot_u.prompt_token_count = tot_u
            .prompt_token_count
            .saturating_add(usage.prompt_token_count);
        tot_u.candidates_token_count = tot_u
            .candidates_token_count
            .saturating_add(usage.candidates_token_count);
        tot_u.total_token_count = tot_u
            .total_token_count
            .saturating_add(usage.total_token_count);
    }
    *state
        .last_resp_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(final_text.clone());
    state.turn_count_arc.fetch_add(1, Ordering::SeqCst);
    {
        let mut st = state
            .shared_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.final_text.clone_from(&final_text);
        st.usage = Some(usage);
        st.structured_output = parse_structured_json_from_text(&final_text);
    }
    state
        .last_shared_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get_or_insert_with(SharedAgentState::default)
        .last_response_state = Some(Arc::clone(&state.shared_state));
    let hist_to_save = (state.config.save_dir.is_some() && state.config.conversation_id.is_some())
        .then(|| {
            outcome
                .messages
                .iter()
                .filter(|m| m.role != Role::System)
                .map(ConversationMessage::from_flm_message)
                .collect::<Vec<_>>()
        });
    *state
        .messages_arc
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = outcome.messages;
    if let (Some(save_dir), Some(cid), Some(hist)) = (
        &state.config.save_dir,
        &state.config.conversation_id,
        hist_to_save,
    ) {
        let valid_cid = super::agent::validate_conversation_id_for_path(cid)?;
        match serde_json::to_vec_pretty(&hist) {
            Ok(json_bytes) => {
                let path = save_dir.join(format!("{valid_cid}.json"));
                if let Err(err) = std::fs::write(&path, json_bytes) {
                    tracing::warn!(path = %path.display(), error = %err, "failed writing conversation history");
                }
            }
            Err(err) => tracing::warn!(error = %err, "failed serializing conversation history"),
        }
    }
    Ok(())
}

fn extract_final_assistant_text(messages: &[Message]) -> String {
    for msg in messages.iter().rev() {
        if msg.role == Role::Assistant {
            let texts: Vec<&str> = msg
                .content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text(t) if !t.is_empty() => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            if !texts.is_empty() {
                return texts.join("\n");
            }
        }
    }
    String::new()
}

fn flush_step_chunk(
    step: usize,
    buffers: &mut StepFlushBuffers<'_>,
    shared_state: &Arc<Mutex<ChatResponseSharedState>>,
    tx: &mpsc::UnboundedSender<StreamChunk>,
) {
    if buffers.text.is_empty() && buffers.thought.is_empty() && buffers.tools.is_empty() {
        return;
    }
    let step_obj = Step {
        index: clamp_usize_to_context_u32(step),
        text: std::mem::take(buffers.text),
        thought: std::mem::take(buffers.thought),
        tool_calls: std::mem::take(buffers.tools),
        depth: 0,
        workflow_progress: None,
    };
    shared_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .steps
        .push(step_obj.clone());
    if let Err(err) = tx.send(StreamChunk::Step(step_obj)) {
        tracing::trace!(error = %err, "in-turn chunk receiver closed on Step");
    }
}

fn clamp_usize_to_context_u32(val: usize) -> u32 {
    u32::try_from(val).unwrap_or(MAX_CLAMPED_CONTEXT_TOKENS)
}

#[must_use]
pub(super) fn select_sdk_tool_calling_style(
    caps: &crate::BackendCaps,
    registry: &ToolRegistry,
) -> crate::capabilities::ToolCallingStyle {
    if registry.is_empty() {
        crate::capabilities::ToolCallingStyle::None
    } else if caps.supports_tools {
        crate::capabilities::ToolCallingStyle::Native
    } else {
        crate::capabilities::ToolCallingStyle::PromptedParser
    }
}

#[must_use]
pub(super) fn build_effective_system_prompt(
    config: &SdkAgentConfig,
    registry: &ToolRegistry,
    caps: &crate::BackendCaps,
) -> String {
    let mut base = config
        .system_instructions
        .as_ref()
        .map_or_else(String::new, SystemInstructions::render);
    if !config.inline_skills.is_empty() {
        if !base.is_empty() {
            base.push_str("\n\n");
        }
        base.push_str("<inline_skills>\n");
        for s in &config.inline_skills {
            if let Err(err) = writeln!(
                base,
                "<skill name=\"{}\" description=\"{}\">\n{}\n</skill>",
                s.name, s.description, s.instructions
            ) {
                tracing::trace!(error = %err, "inline skill formatting failed");
            }
        }
        base.push_str("</inline_skills>");
    }
    if let Some(ref schema) = config.response_schema {
        if !base.is_empty() {
            base.push_str("\n\n");
        }
        base.push_str("Respond with valid JSON conforming to this schema:\n");
        base.push_str(&schema.as_value().to_string());
    }
    let style = select_sdk_tool_calling_style(caps, registry);
    let rendered = render_agent_prompt(
        registry,
        (!base.trim().is_empty()).then_some(base.as_str()),
        style,
    );
    match style {
        crate::capabilities::ToolCallingStyle::Native
        | crate::capabilities::ToolCallingStyle::None => rendered.header,
        crate::capabilities::ToolCallingStyle::PromptedParser => rendered.full_rendered,
    }
}

fn active_generation_config(config: &SdkAgentConfig) -> Option<&super::models::GenerationConfig> {
    match &config.model_spec {
        Some(ModelSpec::LocalPath(l)) => Some(&l.generation),
        Some(ModelSpec::Hub(h)) => Some(&h.generation),
        Some(ModelSpec::Remote(r)) => Some(&r.generation),
        Some(ModelSpec::Backend(_)) | None => {
            config.gemini.as_ref().map(|g| &g.models.default.generation)
        }
    }
}

fn resolve_sampling_from_config(config: &SdkAgentConfig) -> Option<(f32, f32)> {
    let gen_cfg = active_generation_config(config)?;
    if gen_cfg.temperature.is_none() && gen_cfg.top_p.is_none() {
        return None;
    }
    Some((
        gen_cfg
            .temperature
            .unwrap_or(crate::agent_loop::DEFAULT_GENERATION_TEMPERATURE),
        gen_cfg
            .top_p
            .unwrap_or(crate::agent_loop::DEFAULT_GENERATION_TOP_P),
    ))
}

fn resolve_max_output_tokens_from_config(config: &SdkAgentConfig) -> Option<u32> {
    active_generation_config(config)?.max_output_tokens
}

fn parse_structured_json_from_text(text: &str) -> Option<serde_json::Value> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(val) if val.is_object() || val.is_array() => return Some(val),
        Ok(_scalar) => {}
        Err(err) => tracing::trace!(error = %err, "response text is not raw JSON"),
    }
    if let Some(start) = trimmed.find("```") {
        let after_fence = &trimmed[start + 3..];
        let body_start = after_fence.find('\n').map_or(0, |i| i + 1);
        let body = &after_fence[body_start..];
        if let Some(end) = body.find("```") {
            match serde_json::from_str::<serde_json::Value>(body[..end].trim()) {
                Ok(val) => return Some(val),
                Err(err) => tracing::trace!(error = %err, "fenced block is not valid JSON"),
            }
        }
    }
    None
}
