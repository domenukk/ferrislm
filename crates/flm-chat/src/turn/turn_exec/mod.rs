//! Turn execution, token streaming, interactive tool dispatch, and turn finalization.

use std::{sync::Arc, time::Instant};

use flm_agent::{TokenEvent, TurnTaint, durable::DurableGenerationCheckpoint};
/// Default maximum tool execution steps per conversational turn.
pub use flm_config::DEFAULT_MAX_TURN_STEPS;
/// Seconds to wait for the next token/event before aborting a hung stream; derived from the single
/// [`flm_agent::agent_loop::DEFAULT_STREAM_IDLE_TIMEOUT`] source of truth (`L164.B.4`).
const STREAM_IDLE_WATCHDOG_SECS: u64 = flm_agent::agent_loop::DEFAULT_STREAM_IDLE_TIMEOUT.as_secs();
use tokio::sync::mpsc;

#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
use crate::error::ChatError;
pub(crate) use crate::turn_finish::{
    finalize_and_save_turn, handle_backend_generation_error, record_only,
};
pub use crate::turn_finish::{finish_turn, send_and_record};
use crate::{
    app::ChatAppInner,
    durable_deltas::GroupCommitBuffer,
    events::{ChatEvent, ChatEventRecord},
    run::{RunId, RunStatus},
    tree::ConversationTree,
    turn_control::TurnControl,
    turn_prompt::prepare_turn_request,
    types::{ConversationId, MessageId, ToolName, TurnId},
};

/// Contextual references for a running generation turn.
#[derive(Debug)]
pub struct TurnContext<'a> {
    /// Shared chat application state.
    pub app: &'a Arc<ChatAppInner>,
    /// Target conversation identifier.
    pub conv_id: &'a ConversationId,
    /// Active turn identifier.
    pub turn_id: &'a TurnId,
    /// Active run identifier if associated with a multi-agent run.
    pub run_id: Option<&'a RunId>,
    /// Outgoing stream event channel.
    pub stream_tx: &'a mpsc::Sender<ChatEvent>,
}

/// Formalized turn termination points (`L90.B.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnTerminationPoint {
    /// (a) Stop token reached with no tool calls in the step.
    StopTokenNoTools,
    /// (b) Terminal tool execution (`report_to_parent`) completed.
    TerminalToolExecuted,
    /// (c) Wave completion at step boundary.
    WaveCompletion,
    /// Turn was cancelled.
    Cancelled,
}

impl TurnTerminationPoint {
    /// Classifies the turn termination point at a step/wave boundary (`L90.B.1`).
    #[must_use]
    pub fn classify(
        executed_tools: bool,
        terminal_tool_executed: bool,
        wave_completed: bool,
        cancelled: impl Into<bool>,
    ) -> Option<Self> {
        if cancelled.into() {
            Some(Self::Cancelled)
        } else if terminal_tool_executed {
            Some(Self::TerminalToolExecuted)
        } else if !executed_tools {
            Some(Self::StopTokenNoTools)
        } else if wave_completed {
            Some(Self::WaveCompletion)
        } else {
            None
        }
    }
}

/// Measured pre-agent triage latency and throughput for a `DirectReplyShortcut` turn (`L178.C.2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectReplyTimings {
    /// Time to first token in milliseconds.
    pub ttft_ms: f32,
    /// Decode throughput in tokens per second.
    pub decode_tok_s: f32,
    /// Total triage duration in milliseconds.
    pub total_duration_ms: f32,
}

/// Dynamic metrics and event accumulator for an in-flight turn.
#[derive(Debug)]
pub struct TurnGenState {
    /// Generation start timestamp.
    pub turn_start_time: Instant,
    /// Time when first token chunk was received.
    pub first_token_time: Option<Instant>,
    /// Number of prompt tokens processed during prefill.
    pub prompt_tokens: u32,
    /// Number of tokens generated during decode.
    pub generated_tokens: u32,
    /// Number of tool calls executed during this turn.
    pub tool_invocations: u32,
    /// Whether cancellation was requested.
    pub cancelled: bool,
    /// Accumulated assistant text content for the current step.
    pub accumulated_full_text: String,
    /// Cumulative raw assistant text across all steps of the turn (`F2.6`).
    pub all_steps_raw_text: String,
    /// Streamed event records persisted to storage.
    pub recorded_events: Vec<ChatEventRecord>,
    /// Whether the turn reached the maximum allowed tool execution steps.
    pub step_limit_reached: bool,
    /// Whether a terminal tool (`report_to_parent`) executed during the current step (`L90.B.1`).
    pub terminal_tool_executed: bool,
    /// Whether mid-turn user steering (`L90.B.2`) was injected during the current tool wave.
    pub steered_mid_turn: bool,
    /// Last formalized turn termination point reached during this turn (`L90.B.1`).
    pub termination_point: Option<TurnTerminationPoint>,
    /// Detailed turn introspection and TTFT breakdown telemetry (`L153.F.1`).
    pub nerd_stats: Option<crate::nerd_stats::TurnNerdStats>,
    /// Consecutive steps that emitted malformed `<tool_call>` blocks (`L164.B.1`, `L164.F.2`).
    pub malformed_streak: usize,
    /// Unclosed `<tool_call>` interrupted by degenerate content repetition (`L178.C.2`).
    pub interrupted_tool_call_repetition: Option<flm_agent::parser::MalformedToolCall>,
    /// Whether the reply text came from the pre-agent triage `direct_reply` (no decode in this turn).
    pub served_by_direct_reply: bool,
    /// Measured pre-agent triage timings when served via `DirectReplyShortcut` (`L178.C.2`).
    pub direct_reply_timings: Option<DirectReplyTimings>,
    /// Whether this turn already reported its prefix-cache restore (`RestoringPrefix`).
    pub prefix_restore_reported: bool,
}

impl TurnGenState {
    fn new() -> Self {
        Self {
            turn_start_time: Instant::now(),
            first_token_time: None,
            prompt_tokens: 0,
            generated_tokens: 0,
            tool_invocations: 0,
            cancelled: false,
            accumulated_full_text: String::new(),
            all_steps_raw_text: String::new(),
            recorded_events: Vec::new(),
            step_limit_reached: false,
            terminal_tool_executed: false,
            steered_mid_turn: false,
            termination_point: None,
            nerd_stats: None,
            malformed_streak: 0,
            interrupted_tool_call_repetition: None,
            served_by_direct_reply: false,
            direct_reply_timings: None,
            prefix_restore_reported: false,
        }
    }

    /// Attach the local backend's TTFT breakdown for this turn's session (the conversation the
    /// agent loop runs requests under) to the turn's nerd stats.
    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    fn maybe_capture_backend_ttft_breakdown(&mut self, session_id: &str, active_model_id: &str) {
        if let Some(breakdown) = flm_runtime::backend::take_ttft_breakdown_for_session(session_id) {
            let stats = self.nerd_stats.get_or_insert_with(|| {
                crate::nerd_stats::TurnNerdStats::new(active_model_id, "local", 0.0, 0.0, 0, 0, 0)
            });
            stats.record_ttft_breakdown(breakdown);
        }
    }
}

/// Runtime execution state tracking the conversation tree and generation metrics.
#[derive(Debug)]
pub struct TurnRuntimeState {
    /// Updated conversation tree.
    pub tree: ConversationTree,
    /// In-flight turn metrics.
    pub metrics: TurnGenState,
    /// Live group-commit buffer checkpointing in-flight deltas (`L75.J.1`).
    pub commit_buffer: Option<GroupCommitBuffer>,
    /// Remaining checkpointed prefix to strip if a resumed backend re-streams from token 0 (`L75.J.1`).
    pub resume_prefix_remaining: String,
    /// Tool call IDs of the step being streamed. The live `ChatEvent::ToolCall` deltas and the
    /// step's final parse (`process_tool_invocations`) draw from it, so a call keeps one ID from its
    /// first streamed delta to its `ChatEvent::ToolResult`.
    pub step_tool_ids: Option<StepToolCallIds>,
}

/// Tool call ID allocation for one generation step: a fresh run scope (so a retried step never
/// reuses an ID), the step's first tool call index, and per-call cached resolved IDs.
#[derive(Debug)]
pub struct StepToolCallIds {
    /// Random per-step namespace.
    pub scope: flm_agent::agent_loop::ids::RunIdScope,
    /// Index of the step's first tool call (`TurnGenState::tool_invocations` at step start).
    pub call_offset: usize,
    /// Cached resolved IDs keyed by relative call ordinal (`index - call_offset`) so streaming
    /// argument deltas resolve in `O(1)` without rescanning `accumulated_full_text`.
    cached_ids: std::collections::BTreeMap<usize, flm_agent::ToolCallId>,
}

impl StepToolCallIds {
    /// Starts a step whose first tool call has index `call_offset`.
    #[must_use]
    pub fn for_step(call_offset: usize) -> Self {
        Self {
            scope: flm_agent::agent_loop::ids::RunIdScope::generate(),
            call_offset,
            cached_ids: std::collections::BTreeMap::new(),
        }
    }

    /// ID of the tool call the streaming parser numbered `index` (absolute within the turn).
    #[must_use]
    pub fn id_for(&self, index: usize) -> flm_agent::ToolCallId {
        self.scope.tool_call_id(self.call_offset, index)
    }

    /// Resolves the [`flm_agent::ToolCallId`] for `index`, extracting explicit provider IDs from
    /// `accumulated_full_text` once when a new `index` first appears and serving subsequent
    /// argument deltas from cache without rescanning `accumulated_full_text`.
    pub fn resolve_streaming_id(
        &mut self,
        index: usize,
        accumulated_full_text: &str,
    ) -> flm_agent::ToolCallId {
        let rel_idx = index.saturating_sub(self.call_offset);
        if let Some(cached) = self.cached_ids.get(&rel_idx) {
            return cached.clone();
        }
        let explicit_ids = flm_agent::types::extract_explicit_tool_call_ids(accumulated_full_text);
        let resolved = explicit_ids
            .get(rel_idx)
            .and_then(Option::clone)
            .unwrap_or_else(|| self.id_for(index));
        let prev = self.cached_ids.insert(rel_idx, resolved.clone());
        tracing::trace!(
            rel_idx,
            had_prev = prev.is_some(),
            "cached streaming tool call id"
        );
        resolved
    }
}

/// Arguments for executing a turn generator loop.
pub struct RunTurnArgs {
    /// Reference to the shared application state.
    pub app: Arc<ChatAppInner>,
    /// Conversation identifier.
    pub conv_id: ConversationId,
    /// Current conversation tree.
    pub tree: ConversationTree,
    /// Active turn identifier.
    pub turn_id: TurnId,
    /// Assistant message identifier.
    pub asst_msg_id: MessageId,
    /// Hierarchical cancellation token (`L75.B.1`).
    pub cancel_token: flm_agent::CancellationToken,
    /// Incoming control messages for mid-turn steer/approval/cancel (`L75.B.4`).
    pub control_rx: Option<mpsc::Receiver<TurnControl>>,
    /// Event stream sender.
    pub stream_tx: mpsc::Sender<ChatEvent>,
    /// Optional associated run identifier.
    pub run_id: Option<RunId>,
    /// Optional pre-initialized commit buffer from `persist_before_turn_generation` (`L80.F.1`).
    pub pre_commit_buffer: Option<GroupCommitBuffer>,
    /// Optional checkpoint from mid-stream interruption to resume from.
    pub resume_checkpoint: Option<DurableGenerationCheckpoint>,
    /// Optional pre-agent triage direct reply with the triage call's token usage
    /// (`TriageDecision::DirectReply`).
    #[cfg(feature = "local-inference")]
    pub direct_reply_shortcut: Option<flm_runtime::DirectReplyShortcut>,
}

impl std::fmt::Debug for RunTurnArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunTurnArgs")
            .field("conv_id", &self.conv_id)
            .field("tree", &self.tree)
            .field("turn_id", &self.turn_id)
            .field("asst_msg_id", &self.asst_msg_id)
            .field("run_id", &self.run_id)
            .finish_non_exhaustive()
    }
}

/// Spawns and executes a turn generation loop against the inference backend.
pub async fn run_turn_generator(args: RunTurnArgs) {
    let RunTurnArgs {
        app,
        conv_id,
        tree,
        turn_id,
        asst_msg_id,
        cancel_token,
        control_rx,
        stream_tx,
        run_id,
        pre_commit_buffer,
        #[cfg(feature = "local-inference")]
        mut resume_checkpoint,
        #[cfg(not(feature = "local-inference"))]
        resume_checkpoint,
        #[cfg(feature = "local-inference")]
        direct_reply_shortcut,
    } = args;

    #[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
    if resume_checkpoint.is_none() && direct_reply_shortcut.is_none() {
        resume_checkpoint =
            maybe_recover_rolling_ring_checkpoint(&app, &conv_id, &tree, &turn_id, run_id.as_ref());
    }

    if let Some(ref r_id) = run_id {
        app.run_registry.update_turn_id(r_id, turn_id.clone()).await;
        app.run_registry
            .update_status(r_id, RunStatus::Running)
            .await;
    }

    let ctx = TurnContext {
        app: &app,
        conv_id: &conv_id,
        turn_id: &turn_id,
        run_id: run_id.as_ref(),
        stream_tx: &stream_tx,
    };

    let (commit_buffer, resume_prefix_remaining) =
        crate::crash_resume::init_turn_commit_buffer_and_prefix(
            &app,
            &conv_id,
            &tree,
            &turn_id,
            pre_commit_buffer,
            resume_checkpoint.as_ref(),
        );

    let mut state = TurnRuntimeState {
        tree,
        metrics: TurnGenState::new(),
        commit_buffer,
        resume_prefix_remaining,
        step_tool_ids: None,
    };

    ctx.app
        .terminal_hub
        .register_event_listener(ctx.stream_tx.clone());

    emit_turn_initial_events(&ctx, &mut state, &asst_msg_id, resume_checkpoint.as_ref()).await;

    let preset_max_steps = {
        let presets_guard = app.presets.read().await;
        presets_guard
            .get(&state.tree.preset)
            .and_then(|p| p.max_steps.map(|s| s as usize))
    };
    let configured_max_steps = app
        .config_service
        .snapshot()
        .map_or(app.config.agent_config.agent.max_turn_steps, |s| {
            s.config.agent.max_turn_steps
        });
    let max_steps = preset_max_steps.unwrap_or(configured_max_steps);

    let _turn_schedule_scope = app.step_scheduler.begin_turn(turn_id.clone());
    let advisor_turn_guard = app
        .execution_context
        .advisor_tracker
        .enter_chat_turn(turn_id.as_str(), resume_checkpoint.is_none());
    let advisor_scope_key = advisor_turn_guard.scope_key().to_owned();
    let session_start_outcome =
        crate::agent_subsystems::dispatch_session_start_hook(&app, resume_checkpoint.is_some())
            .await;
    tracing::trace!(?session_start_outcome, "Dispatched SessionStart hook");
    let keep_finalizing = flm_agent::with_advisor_turn_scope(advisor_scope_key, async {
        #[cfg(feature = "local-inference")]
        if let Some(shortcut) = direct_reply_shortcut {
            apply_direct_reply_shortcut(&ctx, &mut state, shortcut).await;
            return true;
        }
        run_turn_steps_loop(
            &ctx,
            &mut state,
            max_steps,
            resume_checkpoint,
            &cancel_token,
            control_rx,
        )
        .await
    })
    .await;
    drop(advisor_turn_guard);
    if !keep_finalizing {
        return;
    }

    let is_cancelled = state.metrics.cancelled;
    if is_cancelled {
        let hook_end = crate::agent_subsystems::dispatch_turn_end_and_stop_hooks(
            &app,
            &state.metrics.accumulated_full_text,
            is_cancelled,
        )
        .await;
        tracing::trace!(?hook_end, "Dispatched TurnEnd/Stop hooks after cancel");
    }
    finalize_and_save_turn(&ctx, state).await;

    if !is_cancelled {
        dispatch_next_queued_turn(&app, &conv_id).await;
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
fn maybe_recover_rolling_ring_checkpoint(
    app: &ChatAppInner,
    conv_id: &ConversationId,
    tree: &ConversationTree,
    turn_id: &TurnId,
    run_id: Option<&RunId>,
) -> Option<DurableGenerationCheckpoint> {
    let active_model = app.active_model_id();
    let compat_key = flm_runtime::prefix_cache::PrefixCompatibilityKey::new(
        active_model.as_str(),
        flm_runtime::prefix_cache::AdapterSetDigest::EMPTY,
    );
    match resume_in_flight_turn_from_rolling_ring(
        app.store_dir(),
        turn_id.as_str(),
        &compat_key,
        None,
    ) {
        Ok(Some(committed)) => {
            tracing::info!(committed, turn_id = %turn_id, "Recovered in-flight turn from rolling ring checkpoint");
            Some(DurableGenerationCheckpoint {
                run_id: run_id.map_or_else(String::new, |r| r.as_str().to_owned()),
                trajectory_id: conv_id.as_str().to_owned(),
                turn_index: tree.nodes.len(),
                model_id: active_model,
                committed_token_count: committed,
                partial_assistant_text: String::new(),
                partial_thinking_text: String::new(),
                radix_kv_snapshot_id: format!("active_turn_{turn_id}.flmprefix"),
                rng_seed_state: 0,
                partial_token_ids: Vec::new(),
                checkpointed_at_ms: 0,
            })
        }
        Ok(None) => None,
        Err(err) => {
            tracing::debug!(error = %err, "No valid rolling ring checkpoint to restore");
            None
        }
    }
}

async fn emit_turn_initial_events(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    asst_msg_id: &MessageId,
    resume_checkpoint: Option<&DurableGenerationCheckpoint>,
) {
    if let Some(ckpt) = resume_checkpoint {
        state
            .metrics
            .accumulated_full_text
            .clone_from(&ckpt.partial_assistant_text);
        if state.metrics.all_steps_raw_text.is_empty() {
            state
                .metrics
                .all_steps_raw_text
                .clone_from(&ckpt.partial_assistant_text);
        }
        let resume_event = ChatEvent::Resumed {
            turn: ctx.turn_id.clone(),
            message: asst_msg_id.clone(),
            from_token_count: ckpt.committed_token_count,
        };
        if let Err(e) = state.tree.apply_event_to_active_message(&resume_event) {
            tracing::warn!("failed to apply resumed event to active message: {e}");
        }
        send_and_record(
            &resume_event,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut state.metrics.recorded_events,
        )
        .await;
    } else {
        let start_event = ChatEvent::TurnStarted {
            turn: ctx.turn_id.clone(),
            message: asst_msg_id.clone(),
        };
        send_and_record(
            &start_event,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut state.metrics.recorded_events,
        )
        .await;
    }

    if state.tree.title != crate::tree::DEFAULT_CONVERSATION_TITLE
        && !state.tree.title.trim().is_empty()
    {
        let title_event = ChatEvent::Title {
            text: state.tree.title.clone(),
        };
        send_and_record(
            &title_event,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut state.metrics.recorded_events,
        )
        .await;
    }
}

#[cfg(feature = "local-inference")]
async fn apply_direct_reply_shortcut(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    shortcut: flm_runtime::DirectReplyShortcut,
) {
    let resolved_completion_tokens = if shortcut.completion_tokens > 0 {
        shortcut.completion_tokens
    } else {
        match u32::try_from(shortcut.text.split_whitespace().count().max(1)) {
            Ok(words) => words,
            Err(err) => {
                tracing::debug!(error = %err, "clamping fallback direct_reply word count to 1");
                1
            }
        }
    };
    let mut timed_shortcut = shortcut;
    timed_shortcut.completion_tokens = resolved_completion_tokens;
    let direct_reply_timings = if timed_shortcut.total_duration_us > 0 || timed_shortcut.ttft_us > 0
    {
        let decode_tok_s =
            if timed_shortcut.decode_duration_us == 0 && timed_shortcut.completion_tokens <= 1 {
                0.0
            } else {
                timed_shortcut.decode_tok_s()
            };
        Some(DirectReplyTimings {
            ttft_ms: timed_shortcut.ttft_ms(),
            decode_tok_s,
            total_duration_ms: timed_shortcut.total_duration_ms(),
        })
    } else {
        None
    };
    let flm_runtime::DirectReplyShortcut {
        text: shortcut_text,
        prompt_tokens,
        completion_tokens,
        ..
    } = timed_shortcut;
    state.metrics.first_token_time = Some(Instant::now());
    state.metrics.served_by_direct_reply = true;
    state.metrics.direct_reply_timings = direct_reply_timings;
    // The triage call's own usage; a backend that reports none falls back to a word count.
    state.metrics.prompt_tokens = state.metrics.prompt_tokens.max(prompt_tokens);
    state.metrics.generated_tokens = completion_tokens;
    state
        .metrics
        .accumulated_full_text
        .clone_from(&shortcut_text);
    let delta_ev = ChatEvent::Delta {
        text: shortcut_text,
    };
    if let Err(e) = state.tree.apply_event_to_active_message(&delta_ev) {
        tracing::warn!("failed to apply direct_reply_shortcut delta event: {e}");
    }
    send_and_record(
        &delta_ev,
        ctx.conv_id,
        ctx.turn_id,
        ctx.stream_tx,
        &mut state.metrics.recorded_events,
    )
    .await;
    state.metrics.termination_point = Some(TurnTerminationPoint::StopTokenNoTools);
}

async fn drain_step_start_inbox(ctx: &TurnContext<'_>, state: &mut TurnRuntimeState) -> u64 {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| {
            match u64::try_from(d.as_millis().min(u128::from(u64::MAX))) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "clamping now_ms to u64::MAX");
                    u64::MAX
                }
            }
        });
    let primary_run_id = ctx.run_id.map_or("", |r| r.as_str());
    let mut drained_inbox = ctx.app.execution_context.inbox.drain_messages_bounded(
        primary_run_id,
        ctx.turn_id.as_str(),
        now_ms,
    );
    if primary_run_id != ctx.conv_id.as_str() {
        let conv_drained = ctx.app.execution_context.inbox.drain_messages_bounded(
            ctx.conv_id.as_str(),
            ctx.turn_id.as_str(),
            now_ms,
        );
        if !conv_drained.items.is_empty() {
            drained_inbox.items.extend(conv_drained.items);
            if drained_inbox.formatted_prompt_block.is_empty() {
                drained_inbox.formatted_prompt_block = conv_drained.formatted_prompt_block;
            } else if !conv_drained.formatted_prompt_block.is_empty() {
                drained_inbox.formatted_prompt_block.push('\n');
                drained_inbox
                    .formatted_prompt_block
                    .push_str(&conv_drained.formatted_prompt_block);
            }
        }
    }
    if !drained_inbox.items.is_empty() {
        crate::turn_tool_dispatch::forward_drained_inbox_completions(
            &drained_inbox.items,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut state.metrics.recorded_events,
        )
        .await;
        if let Err(err) = state
            .tree
            .append_user_message(drained_inbox.formatted_prompt_block, Vec::new())
        {
            tracing::warn!("failed to append drained inbox messages: {err}");
        } else if let Err(err) = state.tree.append_assistant_placeholder(None) {
            tracing::warn!("failed to append assistant placeholder after inbox drain: {err}");
        }
    }
    now_ms
}

async fn evaluate_step_boundary_continuation(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    step: usize,
    max_steps: usize,
    step_wave_completed: bool,
    now_ms: u64,
) -> bool {
    let hook_end = crate::agent_subsystems::dispatch_turn_end_and_stop_hooks(
        ctx.app,
        &state.metrics.accumulated_full_text,
        state.metrics.cancelled,
    )
    .await;
    tracing::trace!(
        ?hook_end,
        termination_point = ?state.metrics.termination_point,
        "Dispatched TurnEnd/Stop hooks at turn termination boundary"
    );
    if !state.metrics.cancelled
        && !state.metrics.step_limit_reached
        && step.saturating_add(1) < max_steps
    {
        let continuation_veto = match hook_end {
            flm_agent::hooks::HookOutcome::Inject { message } => Some(message),
            flm_agent::hooks::HookOutcome::Block { reason } => Some(reason),
            flm_agent::hooks::HookOutcome::Ask { prompt } => Some(prompt),
            _ => None,
        };
        if let Some(veto_msg) = continuation_veto {
            state.metrics.terminal_tool_executed = false;
            if let Err(err) = state.tree.append_user_message(veto_msg, Vec::new()) {
                tracing::warn!("failed to append TurnEnd stop-hook continuation prompt: {err}");
            } else if let Err(err) = state.tree.append_assistant_placeholder(None) {
                tracing::warn!("failed to append assistant placeholder after TurnEnd veto: {err}");
            }
            return true;
        }
        let followup_msg = ctx
            .app
            .execution_context
            .inbox
            .drain_next_user_followup(
                ctx.run_id.map_or("", |r| r.as_str()),
                ctx.turn_id.as_str(),
                now_ms,
            )
            .or_else(|| {
                ctx.app.execution_context.inbox.drain_next_user_followup(
                    ctx.conv_id.as_str(),
                    ctx.turn_id.as_str(),
                    now_ms,
                )
            });
        if let Some(flm_agent::inbox::AgentInboxMessage::UserFollowUpMessage { content, .. }) =
            followup_msg
        {
            state.metrics.terminal_tool_executed = false;
            if let Err(err) = state.tree.append_user_message(content, Vec::new()) {
                tracing::warn!("failed to append drained UserFollowUpMessage: {err}");
            } else if let Err(err) = state.tree.append_assistant_placeholder(None) {
                tracing::warn!(
                    "failed to append assistant placeholder after follow-up drain: {err}"
                );
            }
            return true;
        }
    }
    if step_wave_completed
        && state.metrics.termination_point == Some(TurnTerminationPoint::WaveCompletion)
    {
        state.metrics.step_limit_reached = true;
    }
    false
}

fn apply_resumed_step_checkpoint(
    state: &mut TurnRuntimeState,
    step_checkpoint: Option<&DurableGenerationCheckpoint>,
) {
    let Some(ckpt) = step_checkpoint else {
        return;
    };
    state
        .metrics
        .accumulated_full_text
        .clone_from(&ckpt.partial_assistant_text);
    if state.metrics.all_steps_raw_text.is_empty() {
        state
            .metrics
            .all_steps_raw_text
            .clone_from(&ckpt.partial_assistant_text);
    }
    state.metrics.generated_tokens =
        match u32::try_from(ckpt.committed_token_count.min(u32::MAX as usize)) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "clamping generated_tokens to u32::MAX");
                u32::MAX
            }
        };
}

fn init_turn_taint_for_loop(
    tree: &ConversationTree,
    resume_checkpoint: Option<&DurableGenerationCheckpoint>,
) -> TurnTaint {
    let mut turn_taint = TurnTaint::new();
    turn_taint.reconstruct_from_messages(&tree.active_messages());
    match crate::resume::derive_resumed_turn_taint_from_tree(tree, resume_checkpoint) {
        crate::resume::ResumedTurnTaintTier::Trusted
        | crate::resume::ResumedTurnTaintTier::WorkspaceLocal => {}
        crate::resume::ResumedTurnTaintTier::ExternalMcp => {
            turn_taint.record_untrusted_mcp_output("checkpoint://resumed_mcp");
        }
        crate::resume::ResumedTurnTaintTier::UntrustedNetwork
        | crate::resume::ResumedTurnTaintTier::HostileQuarantined => {
            turn_taint.record_network_access("checkpoint://resumed_untrusted");
        }
    }
    turn_taint
}

async fn prepare_step_request_with_compaction(
    ctx: &TurnContext<'_>,
    tree: &ConversationTree,
    step_checkpoint: Option<DurableGenerationCheckpoint>,
    cancel_token: &flm_agent::CancellationToken,
) -> Option<flm_agent::GenerateRequest> {
    let prev_compaction = ctx
        .app
        .last_compaction_events
        .read()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
        .get(&tree.conversation_id)
        .cloned();
    let mut req = tokio::select! {
        () = cancel_token.cancelled() => return None,
        r = prepare_turn_request(ctx.app, &tree.preset, tree, ctx.run_id) => r,
    };
    let post_compaction = ctx
        .app
        .last_compaction_events
        .read()
        .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
        .get(&tree.conversation_id)
        .cloned();
    if let Some(comp_ev) = post_compaction
        && prev_compaction.as_ref() != Some(&comp_ev)
        && let Err(err) = ctx.stream_tx.send(comp_ev).await
    {
        tracing::trace!(error = %err, "turn stream receiver closed before compaction event");
    }
    if let Some(ckpt) = step_checkpoint {
        req.seed = Some(ckpt.rng_seed_state);
        req.partial_token_ids = Some(ckpt.partial_token_ids);
    }
    Some(req)
}

fn current_assistant_step_ordinal(tree: &ConversationTree) -> usize {
    let Some(ref cursor_id) = tree.cursor else {
        return 0;
    };
    let Some(node) = tree.nodes.get(cursor_id) else {
        return 0;
    };
    let mut ordinal = 0usize;
    let mut in_tool = false;
    for part in &node.message.content {
        if matches!(part, flm_agent::ContentPart::ToolResult { .. }) {
            if !in_tool {
                ordinal = ordinal.saturating_add(1);
                in_tool = true;
            }
        } else {
            in_tool = false;
        }
    }
    ordinal
}

async fn run_turn_steps_loop(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    max_steps: usize,
    mut resume_checkpoint: Option<DurableGenerationCheckpoint>,
    cancel_token: &flm_agent::CancellationToken,
    mut control_rx: Option<mpsc::Receiver<TurnControl>>,
) -> bool {
    let mut loop_detector = flm_agent::LoopDetector::new();
    let mut turn_taint = init_turn_taint_for_loop(&state.tree, resume_checkpoint.as_ref());
    for step in 0..max_steps {
        state.metrics.accumulated_full_text.clear();
        state.metrics.interrupted_tool_call_repetition = None;
        let now_ms = drain_step_start_inbox(ctx, state).await;
        // The checkpoint seeds only the first generation step; every later step follows a
        // tool call and must start from a fresh request rather than stale partial tokens.
        let step_checkpoint = resume_checkpoint.take();
        apply_resumed_step_checkpoint(state, step_checkpoint.as_ref());
        let Some(mut req) =
            prepare_step_request_with_compaction(ctx, &state.tree, step_checkpoint, cancel_token)
                .await
        else {
            state.metrics.cancelled = true;
            break;
        };
        let mut remote_status_rx =
            crate::remote_transport::live_stream::subscribe_remote_transport_status();
        let active_model_id = emit_step_start_live_phase(ctx, state, &req).await;
        let turn_backend = ctx.app.backend_for_model(&active_model_id);
        let effective_thinking = req
            .enable_thinking
            .unwrap_or_else(|| turn_backend.default_thinking_enabled());
        let enable_thinking = effective_thinking
            && turn_backend.caps().supports_reasoning
            && turn_backend.caps().execution_path != flm_agent::ExecutionPath::Remote;
        let parser_dialect = turn_backend.parser_dialect();
        let initial_thinking =
            enable_thinking && turn_backend.prompt_prefills_open_think(enable_thinking);

        let Some(step_permit) = ctx
            .app
            .step_scheduler
            .acquire_step(
                ctx,
                state,
                crate::step_scheduler::StepScheduleRequest {
                    step_index: step,
                    base_priority: req.priority,
                    has_callable_tools: !req.tools.is_empty(),
                    execution_path: turn_backend.caps().execution_path,
                },
                crate::step_scheduler::StepCancelHandles {
                    cancel_token,
                    control_rx: control_rx.as_mut(),
                },
            )
            .await
        else {
            state.metrics.cancelled = true;
            break;
        };
        req.priority = step_permit.effective_priority();
        let step_handoff_key = flm_agent::types::next_step_handoff_key();
        let assistant_step_ordinal = current_assistant_step_ordinal(&state.tree);

        let mut handle = match await_backend_generate_with_live_status(
            ctx,
            &active_model_id,
            &step_handoff_key,
            req,
            cancel_token,
            control_rx.as_mut(),
            &mut remote_status_rx,
        )
        .await
        {
            None => {
                drop(step_permit);
                state.metrics.cancelled = true;
                break;
            }
            Some(Ok(h)) => h,
            Some(Err(err)) => {
                drop(step_permit);
                let err_state = std::mem::replace(
                    state,
                    TurnRuntimeState {
                        tree: ConversationTree::new(
                            ctx.conv_id.clone(),
                            crate::types::PresetId::assistant(),
                        ),
                        metrics: TurnGenState::new(),
                        commit_buffer: None,
                        resume_prefix_remaining: String::new(),
                        step_tool_ids: None,
                    },
                );
                handle_backend_generation_error(ctx, err_state, err).await;
                return false;
            }
        };

        let step_cfg = StreamStepConfig {
            parser_dialect,
            initial_thinking,
            active_model_id: &active_model_id,
            step_handoff_key: &step_handoff_key,
            assistant_step_ordinal,
        };
        let success = stream_token_loop(
            ctx,
            state,
            handle.as_mut(),
            cancel_token,
            control_rx.as_mut(),
            step_cfg,
            &mut remote_status_rx,
        )
        .await;
        drop(handle);
        drop(step_permit);
        if !success {
            let tree = std::mem::replace(
                &mut state.tree,
                ConversationTree::new(ctx.conv_id.clone(), crate::types::PresetId::assistant()),
            );
            let recorded_events = std::mem::take(&mut state.metrics.recorded_events);
            finish_turn(
                ctx.app,
                ctx.conv_id.clone(),
                tree,
                recorded_events,
                ctx.turn_id.clone(),
                ctx.run_id,
                ctx.stream_tx,
            )
            .await;
            return false;
        }

        let executed_tools = process_tool_invocations(
            ctx,
            state,
            &mut loop_detector,
            &mut turn_taint,
            cancel_token,
            control_rx.as_mut(),
        )
        .await;
        if ctx
            .app
            .execution_context
            .inbox
            .idle_state(ctx.conv_id.as_str())
            .is_some()
            || ctx.run_id.is_some_and(|rid| {
                ctx.app
                    .execution_context
                    .inbox
                    .idle_state(rid.as_str())
                    .is_some()
            })
        {
            break;
        }
        let step_wave_completed = step.saturating_add(1) >= max_steps;
        state.metrics.termination_point = TurnTerminationPoint::classify(
            executed_tools,
            state.metrics.terminal_tool_executed,
            step_wave_completed,
            state.metrics.cancelled,
        );
        if state.metrics.cancelled {
            persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree).await;
            if executed_tools && !cancel_token.is_cancelled() {
                run_post_cancel_ack_step(ctx, state, ctx.run_id).await;
            }
            break;
        }
        if matches!(
            state.metrics.termination_point,
            Some(
                TurnTerminationPoint::StopTokenNoTools
                    | TurnTerminationPoint::TerminalToolExecuted
                    | TurnTerminationPoint::WaveCompletion
            )
        ) {
            if evaluate_step_boundary_continuation(
                ctx,
                state,
                step,
                max_steps,
                step_wave_completed,
                now_ms,
            )
            .await
            {
                continue;
            }
            if step_wave_completed
                && executed_tools
                && state.metrics.step_limit_reached
                && !state.metrics.cancelled
                && !cancel_token.is_cancelled()
            {
                persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree).await;
                run_step_limit_wrapup_step(ctx, state, max_steps, ctx.run_id).await;
            }
            break;
        }
    }
    true
}

async fn dispatch_next_queued_turn(app: &Arc<ChatAppInner>, conv_id: &ConversationId) {
    let has_dispatchable = {
        let queues = app.queues.lock().await;
        queues
            .get(conv_id)
            .is_some_and(|q| !q.is_empty() && q.state.is_active())
    };
    if !has_dispatchable {
        return;
    }
    let chat_app_check = crate::app::ChatApp {
        inner: Arc::clone(app),
    };
    let tree = match chat_app_check.get_conversation(conv_id).await {
        Ok(tree) => tree,
        Err(err) => {
            tracing::debug!(
                conv = %conv_id,
                error = %err,
                "skipping queued turn dispatch; conversation unavailable"
            );
            return;
        }
    };
    let target_model = chat_app_check.resolve_target_model(&tree.preset).await;
    if let Err(err) = chat_app_check.validate_model_ready(&target_model).await {
        tracing::debug!(
            conv = %conv_id,
            model = %target_model,
            error = %err,
            "skipping queued turn dispatch; target model not ready"
        );
        return;
    }
    let next_item = {
        let mut queues = app.queues.lock().await;
        queues
            .get_mut(conv_id)
            .and_then(super::queue::TurnQueueController::dequeue_next)
    };
    if let Some(item) = next_item {
        let app_clone = Arc::clone(app);
        let conv_clone = conv_id.clone();
        crate::ownership::spawn_background_owned(
            None,
            crate::ownership::AsyncTaskKind::BackgroundJob,
            async move {
                let chat_app = crate::app::ChatApp { inner: app_clone };
                let input = crate::app::app_queue::queued_item_to_user_input(
                    &item,
                    &chat_app.inner.attachments,
                );
                match chat_app.send(conv_clone.clone(), input).await {
                    Ok(mut stream) => {
                        if let Err(err) = chat_app
                            .inner
                            .runtime_persistence
                            .redb_store
                            .delete_queued_turn_by_id(&conv_clone, &item.queue_id)
                            .await
                        {
                            tracing::warn!(
                                error = %err,
                                queue_id = %item.queue_id,
                                "failed deleting queued turn from store"
                            );
                        }
                        while let Some(ev) = stream.next().await {
                            if let Err(err) = chat_app.inner.event_tx.send(ev) {
                                tracing::trace!(
                                    error = %err,
                                    "no active listeners for queued turn event"
                                );
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            conv = %conv_clone,
                            queue_id = %item.queue_id,
                            error = %err,
                            "failed dispatching next queued turn prompt; restoring item to front of queue"
                        );
                        crate::app::app_queue::restore_queued_item_front(
                            &chat_app.inner,
                            &conv_clone,
                            item,
                        )
                        .await;
                    }
                }
            },
        );
    }
}

mod token_stream;
use token_stream::{StreamStepConfig, stream_token_loop};

mod turn_exec_tail;
#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
pub use turn_exec_tail::{
    InFlightPrefillRecoveryArgs, resume_in_flight_prefill_recovery,
    resume_in_flight_turn_from_rolling_ring,
};
use turn_exec_tail::{
    await_backend_generate_with_live_status, emit_step_start_live_phase, process_tool_invocations,
    run_post_cancel_ack_step, run_step_limit_wrapup_step,
};
pub(crate) use turn_exec_tail::{
    emit_queue_position_status, handle_in_flight_control_message, persist_in_flight_tree_snapshot,
    poll_turn_control_rx, resolve_turn_model_id,
};
