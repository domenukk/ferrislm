//! Submodule `turn_tool_dispatch_tail` extracted from `turn_tool_dispatch.rs` (`L113.B`).

use super::permission_broker::{apply_auto_classifier_override, build_turn_tool_registry};
pub(super) use super::*;

const INPUT_SUBJECT_ARGUMENT_KEYS: &[&str] = &[
    flm_agent::ARG_COMMAND,
    flm_agent::ARG_CMD,
    flm_agent::ARG_PATH,
    flm_agent::ARG_FILE_PATH,
    flm_agent::ARG_TARGET_FILE,
    flm_agent::ARG_URL,
    flm_agent::ARG_KEY,
];

#[must_use]
fn extract_tool_input_subject(args: &serde_json::Value) -> Option<String> {
    if let Some(obj) = args.as_object() {
        for &key in INPUT_SUBJECT_ARGUMENT_KEYS {
            if let Some(val) = obj.get(key).and_then(serde_json::Value::as_str) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
        if !obj.is_empty() {
            return Some(args.to_string());
        }
        return None;
    }
    if let Some(s) = args.as_str() {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    None
}

/// Turn taint and headless approval escalation handles shared across a tool execution wave.
#[derive(Debug)]
pub struct WaveTaintTracker<'a> {
    /// Headless turn auto-approver receiving taint escalations.
    pub headless_approver: &'a flm_agent::inbox::taint::TaintedHeadlessAutoApprover,
    /// Mutable turn-level provenance taint state.
    pub turn_taint: &'a mut TurnTaint,
}

/// Executes a wave of approved read-only (`SideEffectClass::{Pure, ReadOnly}`) tool calls (`L83.D.1`).
///
/// Runs calls concurrently via `futures::future::join_all`, then commits their [`ChatEvent::ToolResult`]
/// frames into `state.tree` and `stream_tx` in deterministic call order.
pub async fn execute_parallel_read_only_wave(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    calls: &[(flm_agent::ParsedToolCall, ToolName)],
    cancel_token: &CancellationToken,
    taint: WaveTaintTracker<'_>,
) {
    let tools = ctx.app.tools_for_conversation(ctx.conv_id);
    let active_subagents = ctx
        .app
        .active_subagents_for_conversation(ctx.conv_id, ctx.run_id)
        .await;
    let active_tools: Vec<String> = calls
        .iter()
        .map(|(_, t_name)| t_name.as_str().to_owned())
        .collect();
    let subagent_tools_in_wave = active_tools
        .iter()
        .filter(|t| crate::overview::is_subagent_tool_name(t))
        .count();
    if let Some(updated) = ctx.app.update_and_broadcast_live_state(
        ctx.conv_id,
        crate::overview::ConversationLiveState::RunningTools {
            active_tools,
            subagents_running: active_subagents.max(subagent_tools_in_wave),
        },
        None,
    ) {
        tracing::trace!(conv = %updated.id, "broadcast parallel read-only wave live state");
    }
    let futures_vec: Vec<_> = calls
        .iter()
        .map(|(tool_call, tool_name)| {
            let tools_ref = Arc::clone(&tools);
            let call_id = tool_call.id.clone();
            let t_name = tool_name.clone();
            let args = tool_call.arguments.clone();
            let stream_tx = ctx.stream_tx.clone();
            let child_token = cancel_token.child_token();
            async move {
                let is_trusted_loopback = flm_agent::hardening::is_trusted_local_or_loopback_target(
                    t_name.as_str(),
                    &args,
                    "",
                );
                let start_t = Instant::now();
                let (tool_outcome, stream_events, was_cancelled) =
                    crate::ownership::dispatch_tool_with_token(
                        &tools_ref,
                        &t_name,
                        &args,
                        &call_id,
                        &stream_tx,
                        &child_token,
                    )
                    .await;
                let duration = start_t.elapsed();
                let (ok, preview) =
                    crate::ownership::format_tool_outcome_preview(&t_name, &tool_outcome);
                (
                    call_id,
                    t_name,
                    ok,
                    preview,
                    duration,
                    stream_events,
                    was_cancelled,
                    is_trusted_loopback,
                )
            }
        })
        .collect();

    let results = futures::future::join_all(futures_vec).await;
    let had_results = !results.is_empty();

    for (
        call_id,
        t_name,
        ok,
        mut preview,
        duration,
        stream_events,
        was_cancelled,
        is_trusted_loopback,
    ) in results
    {
        for stream_ev in &stream_events {
            record_only(
                stream_ev,
                ctx.conv_id,
                ctx.turn_id,
                &mut state.metrics.recorded_events,
            );
        }
        if ok {
            crate::agent_subsystems::dispatch_post_tool_use_hook(
                ctx.app,
                t_name.as_str(),
                &mut preview,
            )
            .await;
        } else {
            crate::agent_subsystems::dispatch_post_tool_use_failure_hook(
                ctx.app,
                t_name.as_str(),
                &mut preview,
            )
            .await;
        }
        if tool_has_external_mcp_provenance(&tools, &t_name) {
            taint
                .turn_taint
                .record_untrusted_mcp_output(format!("{MCP_TAINT_SCHEME_PREFIX}{t_name}"));
            taint
                .headless_approver
                .escalate(flm_agent::inbox::taint::TurnTaint::UntrustedNetwork);
        }
        if !is_trusted_loopback
            && (tool_has_untrusted_network_provenance(&tools, &t_name, Permission::ReadLocal)
                || preview.contains(flm_agent::hardening::UNTRUSTED_QUARANTINE_OPEN_TAG)
                || preview.contains(flm_agent::quarantine::TOOL_OUTPUT_QUARANTINE_OPEN_TAG))
        {
            taint
                .turn_taint
                .record_network_access(UNTRUSTED_OBSERVATION_TAINT_ORIGIN);
            taint
                .headless_approver
                .escalate(flm_agent::inbox::taint::TurnTaint::UntrustedNetwork);
        }
        if cancel_token.is_cancelled() || was_cancelled {
            state.metrics.cancelled = true;
        }
        let result_ev = ChatEvent::ToolResult {
            id: call_id,
            ok,
            preview,
            duration,
        };
        if let Err(e) = state.tree.apply_event_to_active_message(&result_ev) {
            tracing::warn!("failed to apply parallel wave tool result event: {e}");
        }
        send_and_record(
            &result_ev,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut state.metrics.recorded_events,
        )
        .await;
    }
    if had_results {
        crate::turn_exec::persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree).await;
    }
}

/// Drains non-blocking pre-step control messages without silently dropping `Cancel`, `Steer`, or
/// `Answer`. Returns `(is_paused, was_cancelled)`.
pub(super) async fn drain_pre_pause_control(
    ctx: &ToolExecContext<'_>,
    cancel_token: &CancellationToken,
    control_rx: &mut Option<&mut mpsc::Receiver<TurnControl>>,
) -> (bool, bool) {
    let Some(rx) = control_rx.as_deref_mut() else {
        return (false, false);
    };
    let mut is_paused = false;
    loop {
        match rx.try_recv() {
            Ok(TurnControl::Pause) => is_paused = true,
            Ok(TurnControl::Cancel { .. }) => {
                cancel_token.cancel();
                return (false, true);
            }
            Ok(TurnControl::Answer { id: _, answer }) => {
                if let Err(err) = ctx
                    .app
                    .execution_context
                    .question_broker
                    .submit_answer(answer)
                {
                    tracing::debug!(error = %err, "question broker submit answer returned error");
                }
            }
            Ok(TurnControl::Steer {
                mode: SteerMode::NextTurn | SteerMode::Note,
                text,
            }) => {
                let item = crate::queue::QueuedMessageItem::next_turn(text.to_string(), Vec::new());
                let app = crate::app::ChatApp {
                    inner: Arc::clone(ctx.app),
                };
                if let Err(err) = app.queue_message(ctx.conv_id.clone(), item).await {
                    tracing::warn!("failed to queue pre-pause next-turn steer: {err}");
                }
            }
            Ok(TurnControl::Steer { mode, text }) => {
                let inbox_mode: flm_agent::mailbox::SteerMode = mode.into();
                let _delivered = ctx.app.execution_context.inbox.deliver(
                    ctx.turn_id.as_str(),
                    flm_agent::inbox::AgentInboxMessage::PeerAgentMessage {
                        sender_id: "user".to_owned(),
                        sender_model_id: String::new(),
                        mode: inbox_mode,
                        interrupt: matches!(mode, SteerMode::Interrupt),
                        content: text.to_string(),
                    },
                    flm_common::Clock::now_epoch_ms(),
                );
            }
            Ok(
                TurnControl::Approval { .. }
                | TurnControl::Step { .. }
                | TurnControl::RejectPausedTool { .. }
                | TurnControl::SendInput { .. },
            ) => {}
            Err(mpsc::error::TryRecvError::Empty) => return (is_paused, false),
            Err(mpsc::error::TryRecvError::Disconnected) => {
                *control_rx = None;
                return (is_paused, false);
            }
        }
    }
}

struct PreparedWaveCall {
    tool_call: flm_agent::ParsedToolCall,
    tool_name: ToolName,
    perm: Permission,
    decision: flm_agent::Decision,
    headless_denied: bool,
}

#[must_use]
fn resolve_wave_call_permission(
    tools: &flm_agent::ToolRegistry,
    tool_name: &ToolName,
    conv_id: &ConversationId,
) -> (Permission, Option<flm_agent::Decision>) {
    if let Some(tool) = tools.get(tool_name) {
        return (tool.permission(), None);
    }
    let resolved_perm = tools
        .declared_permission(tool_name)
        .unwrap_or(Permission::Dangerous);
    let checked_dec = match tools.check_permission(tool_name, Some(conv_id)) {
        Ok(dec) => Some(dec),
        Err(flm_agent::ToolError::UnknownTool { .. }) => None,
        Err(err) => {
            tracing::warn!(
                tool = %tool_name,
                error = %err,
                "inner tool permission check failed; denying fail-safe"
            );
            Some(flm_agent::Decision::Deny)
        }
    };
    (resolved_perm, checked_dec)
}

pub(super) enum PreToolGateOutcome {
    Proceed { injected: Option<String> },
    Blocked(ToolDispatchOutcome),
}

pub(super) async fn run_pre_tool_gates(
    ctx: &mut ToolExecContext<'_>,
    sink: &mut ToolTranscriptSink<'_>,
    tools: &flm_agent::ToolRegistry,
    start_t: Instant,
) -> PreToolGateOutcome {
    let args_before_hook = ctx.args.clone();
    let mut pre_hook_injected: Option<String> = None;
    match crate::agent_subsystems::dispatch_pre_tool_use_hook(
        ctx.app,
        ctx.tool_name.as_str(),
        &mut ctx.args,
    )
    .await
    {
        crate::agent_subsystems::PreToolUseHookVerdict::Proceed => {}
        crate::agent_subsystems::PreToolUseHookVerdict::Inject { message } => {
            tracing::debug!(tool = %ctx.tool_name, bytes = message.len(), "PreToolUse hook injected context");
            if !message.trim().is_empty() {
                pre_hook_injected = Some(message);
            }
        }
        crate::agent_subsystems::PreToolUseHookVerdict::Ask { prompt } => {
            let outcome = record_blocked_tool_call(
                ctx,
                sink,
                format!("PreToolUse hook requires explicit approval (fail-closed): {prompt}"),
                start_t.elapsed(),
            )
            .await;
            return PreToolGateOutcome::Blocked(outcome);
        }
        crate::agent_subsystems::PreToolUseHookVerdict::Block { reason } => {
            let outcome = record_blocked_tool_call(ctx, sink, reason, start_t.elapsed()).await;
            return PreToolGateOutcome::Blocked(outcome);
        }
    }
    if ctx.args != args_before_hook {
        rewrite_active_tool_call_args_in_tree(sink.tree, &ctx.tool_call_id, &ctx.args);
    }

    let exec_mode = ctx
        .app
        .effective_execution_mode_override(ctx.conv_id)
        .unwrap_or_else(|| tools.policy().execution_mode);
    if let Err(plan_denied_err) = crate::plan_mode::enforce_plan_mode_gate_with_args(
        exec_mode,
        ctx.tool_name.as_str(),
        &ctx.args,
        Some(tools.policy()),
    ) {
        let mut blocked_preview = plan_denied_err.to_string();
        if let Some(ref injected) = pre_hook_injected {
            blocked_preview.push('\n');
            blocked_preview.push_str(injected);
        }
        let outcome = record_blocked_tool_call(ctx, sink, blocked_preview, start_t.elapsed()).await;
        return PreToolGateOutcome::Blocked(outcome);
    }

    PreToolGateOutcome::Proceed {
        injected: pre_hook_injected,
    }
}

pub(super) async fn grant_conversation_permission(
    app: &ChatAppInner,
    conv_id: &ConversationId,
    tool_name: &ToolName,
    perm: Permission,
) {
    let mut policy = app.policy.write().await;
    if perm == Permission::Dangerous {
        let inserted = policy.grant_session_explicit(conv_id.clone(), tool_name.clone(), perm);
        tracing::debug!(inserted, %tool_name, "granted session-explicit dangerous permission");
        return;
    }
    match policy.grant_for_conversation(conv_id.clone(), tool_name.clone(), perm) {
        Ok(newly_granted) => {
            tracing::debug!(newly_granted, %tool_name, "granted conversation permission");
        }
        Err(err) => {
            tracing::warn!("failed to grant conversation permission: {err}");
        }
    }
}

const LOOP_ABORT_TOOL_RESULT_PREFIX: &str = "Aborted tool execution (loop detected):";

fn format_loop_abort_preview(reason: &flm_agent::agent_loop::FinishReason) -> String {
    match reason {
        flm_agent::agent_loop::FinishReason::LoopDetected { details } => {
            format!("{LOOP_ABORT_TOOL_RESULT_PREFIX} {details}")
        }
        other => format!("{LOOP_ABORT_TOOL_RESULT_PREFIX} {other:?}"),
    }
}

async fn emit_synthetic_abort_results_for_unpaired_calls(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    abort_preview: &str,
) {
    let dangling_ids: Vec<ToolCallId> = match state
        .tree
        .cursor
        .as_ref()
        .and_then(|cursor_id| state.tree.nodes.get(cursor_id))
    {
        Some(node) => {
            let mut paired_result_ids: std::collections::HashSet<ToolCallId> = node
                .message
                .content
                .iter()
                .filter_map(|part| match part {
                    flm_agent::ContentPart::ToolResult { id, .. } => Some(id.clone()),
                    _ => None,
                })
                .collect();
            let mut unpaired = Vec::new();
            for part in &node.message.content {
                if let flm_agent::ContentPart::ToolCall { id, .. } = part
                    && paired_result_ids.insert(id.clone())
                {
                    unpaired.push(id.clone());
                }
            }
            unpaired
        }
        None => Vec::new(),
    };
    if dangling_ids.is_empty() {
        return;
    }
    for call_id in dangling_ids {
        let result_ev = ChatEvent::ToolResult {
            id: call_id,
            ok: false,
            preview: abort_preview.to_owned(),
            duration: std::time::Duration::ZERO,
        };
        if let Err(e) = state.tree.apply_event_to_active_message(&result_ev) {
            tracing::warn!("failed to apply loop-abort synthetic tool result event: {e}");
        }
        send_and_record(
            &result_ev,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut state.metrics.recorded_events,
        )
        .await;
    }
    crate::turn_exec::persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree).await;
}

struct WavePrepEnv<'a> {
    tools: &'a flm_agent::ToolRegistry,
    loop_detector: &'a mut flm_agent::agent_loop::LoopDetector,
    headless_approver: &'a flm_agent::inbox::taint::TaintedHeadlessAutoApprover,
    turn_taint: &'a TurnTaint,
}

async fn prepare_wave_calls(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    wave_calls: Vec<(
        usize,
        flm_agent::inbox::executor::SideEffectClass,
        flm_agent::ParsedToolCall,
    )>,
    env: WavePrepEnv<'_>,
) -> (Vec<PreparedWaveCall>, bool) {
    use flm_agent::ApprovalProvider as _;

    let mut valid_wave_calls = Vec::with_capacity(wave_calls.len());
    let mut nudged_any = false;
    let mut wave_tainted =
        env.turn_taint.has_network_taint() || env.turn_taint.has_external_mcp_taint();
    for (wave_idx, side_effect_class, tool_call) in wave_calls {
        tracing::trace!(
            wave_idx,
            ?side_effect_class,
            tool = %tool_call.name,
            "preparing tool wave call"
        );
        let verdict = env
            .loop_detector
            .check(&tool_call.name, &tool_call.arguments);
        if let flm_agent::agent_loop::LoopVerdict::Abort(reason) = verdict {
            tracing::warn!("stopping tool invocation loop: {reason:?}");
            state.metrics.step_limit_reached = true;
            let abort_preview = format_loop_abort_preview(&reason);
            emit_synthetic_abort_results_for_unpaired_calls(ctx, state, &abort_preview).await;
            break;
        }
        let tool_name = match ToolName::try_new(&tool_call.name) {
            Ok(name) => name,
            Err(err) => {
                tracing::warn!("invalid tool name '{}': {err}", tool_call.name);
                ToolName::new(RESERVED_UNKNOWN_TOOL_NAME)
            }
        };

        let has_recorded_call = state
            .metrics
            .recorded_events
            .iter()
            .any(|r| matches!(&r.event, ChatEvent::ToolCall { id, .. } if id == &tool_call.id));
        if !has_recorded_call {
            let args_delta = match serde_json::to_string(&tool_call.arguments) {
                Ok(s) => s,
                Err(err) => {
                    tracing::warn!("failed to serialize tool call arguments: {err}");
                    String::new()
                }
            };
            let chat_ev = ChatEvent::ToolCall {
                id: tool_call.id.clone(),
                name: tool_name.clone(),
                args_delta,
            };
            if let Err(e) = state.tree.apply_event_to_active_message(&chat_ev) {
                tracing::warn!("failed to apply synthesized tool call event: {e}");
            }
            crate::turn_exec::persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree)
                .await;
            send_and_record(
                &chat_ev,
                ctx.conv_id,
                ctx.turn_id,
                ctx.stream_tx,
                &mut state.metrics.recorded_events,
            )
            .await;
        }

        state.metrics.tool_invocations = state.metrics.tool_invocations.saturating_add(1);
        if let flm_agent::agent_loop::LoopVerdict::Nudge { details } = verdict {
            let preview =
                match flm_agent::agent_loop::repeated_tool_call_output(&tool_call, &details) {
                    Ok(out) => out.output,
                    Err(err) => {
                        tracing::warn!(
                            tool = %tool_call.name,
                            error = %err,
                            "failed to render repeated tool call observation; using raw details"
                        );
                        details
                    }
                };
            let result_ev = ChatEvent::ToolResult {
                id: tool_call.id.clone(),
                ok: false,
                preview,
                duration: std::time::Duration::ZERO,
            };
            if let Err(e) = state.tree.apply_event_to_active_message(&result_ev) {
                tracing::warn!("failed to apply loop-nudge tool result event: {e}");
            }
            crate::turn_exec::persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree)
                .await;
            send_and_record(
                &result_ev,
                ctx.conv_id,
                ctx.turn_id,
                ctx.stream_tx,
                &mut state.metrics.recorded_events,
            )
            .await;
            nudged_any = true;
            continue;
        }
        if tool_name.as_str() == RESERVED_UNKNOWN_TOOL_NAME {
            let result_ev = ChatEvent::ToolResult {
                id: tool_call.id.clone(),
                ok: false,
                preview: format!("Error: invalid tool name '{}'", tool_call.name),
                duration: std::time::Duration::ZERO,
            };
            if let Err(e) = state.tree.apply_event_to_active_message(&result_ev) {
                tracing::warn!("failed to apply unknown-tool result event: {e}");
            }
            crate::turn_exec::persist_in_flight_tree_snapshot(ctx.app, ctx.conv_id, &state.tree)
                .await;
            send_and_record(
                &result_ev,
                ctx.conv_id,
                ctx.turn_id,
                ctx.stream_tx,
                &mut state.metrics.recorded_events,
            )
            .await;
            nudged_any = true;
            continue;
        }
        let (perm, fallback_decision) =
            resolve_wave_call_permission(env.tools, &tool_name, ctx.conv_id);

        let is_headless_session =
            !ctx.app.is_interactive_session() && ctx.app.event_tx.receiver_count() == 0;
        let headless_allowed = if is_headless_session {
            if wave_tainted {
                env.headless_approver
                    .escalate(flm_agent::inbox::taint::TurnTaint::UntrustedNetwork);
            }
            env.headless_approver
                .request_approval(&tool_call, perm)
                .await
        } else {
            true
        };
        let decision = if headless_allowed {
            let input_subject = extract_tool_input_subject(&tool_call.arguments);
            let effective_policy = ctx.app.effective_policy_for_conversation(ctx.conv_id).await;
            let input_dec = effective_policy.evaluate_tool_with_input(
                &tool_name,
                perm,
                input_subject.as_deref(),
                Some(ctx.conv_id),
            );
            let taint_dec = effective_policy.decide_with_taint(
                &tool_name,
                perm,
                Some(ctx.conv_id),
                wave_tainted,
            );
            let combined_dec = if wave_tainted || taint_dec == flm_agent::Decision::Deny {
                flm_agent::policy::tighten(input_dec, taint_dec)
            } else {
                input_dec
            };
            if let Some(checked_dec) = fallback_decision {
                flm_agent::policy::tighten(combined_dec, checked_dec)
            } else {
                combined_dec
            }
        } else {
            flm_agent::Decision::Deny
        };
        if tool_has_external_mcp_provenance(env.tools, &tool_name)
            || (tool_has_untrusted_network_provenance(env.tools, &tool_name, perm)
                && !flm_agent::hardening::is_trusted_local_or_loopback_target(
                    tool_name.as_str(),
                    &tool_call.arguments,
                    "",
                ))
        {
            wave_tainted = true;
        }
        valid_wave_calls.push(PreparedWaveCall {
            tool_call,
            tool_name,
            perm,
            decision,
            headless_denied: !headless_allowed,
        });
    }
    (valid_wave_calls, nudged_any)
}

#[derive(Clone, Copy)]
struct RecordedToolOutcome<'a> {
    ok: bool,
    preview: &'a str,
}

#[must_use]
fn latest_tool_outcome_for_call<'a>(
    state: &'a TurnRuntimeState,
    tool_call_id: &ToolCallId,
) -> Option<RecordedToolOutcome<'a>> {
    for record in state.metrics.recorded_events.iter().rev() {
        if let ChatEvent::ToolResult {
            id, ok, preview, ..
        } = &record.event
            && id == tool_call_id
        {
            return Some(RecordedToolOutcome {
                ok: *ok,
                preview: preview.as_str(),
            });
        }
    }
    None
}

#[must_use]
const fn is_mutating_tool_permission(perm: Permission) -> bool {
    !matches!(perm, Permission::Pure | Permission::ReadLocal)
}

#[must_use]
fn is_mutating_tool_name(tools: &flm_agent::ToolRegistry, name: &str) -> bool {
    let tool_name = ToolName::new(name);
    if let Some(tool) = tools.get(&tool_name) {
        return is_mutating_tool_permission(tool.permission());
    }
    tools
        .declared_permission(&tool_name)
        .is_some_and(is_mutating_tool_permission)
}

#[must_use]
fn tool_outcome_mutated_workspace(
    tools: &flm_agent::ToolRegistry,
    tool_call: &flm_agent::ParsedToolCall,
    outcome: RecordedToolOutcome<'_>,
    perm: Permission,
) -> bool {
    if !outcome.ok {
        return false;
    }
    if tool_call.name != flm_agent::TOOL_NAME_BATCH {
        return is_mutating_tool_permission(perm);
    }
    match serde_json::from_str::<flm_agent::BatchResult>(outcome.preview) {
        Ok(batch_res) => batch_res
            .results
            .iter()
            .any(|item| item.ok && is_mutating_tool_name(tools, &item.name)),
        Err(parse_err) => {
            tracing::trace!(
                error = %parse_err,
                "batch preview not directly deserializable as BatchResult; inspecting BatchArgs subcalls"
            );
            match serde_json::from_value::<flm_agent::BatchArgs>(tool_call.arguments.clone()) {
                Ok(batch_args) => batch_args
                    .calls
                    .iter()
                    .any(|sub| is_mutating_tool_name(tools, &sub.name)),
                Err(args_err) => {
                    tracing::debug!(
                        error = %args_err,
                        "failed decoding BatchArgs while checking workspace mutations"
                    );
                    false
                }
            }
        }
    }
}

#[must_use]
fn tool_call_mutated_workspace(
    tools: &flm_agent::ToolRegistry,
    state: &TurnRuntimeState,
    tool_call: &flm_agent::ParsedToolCall,
    perm: Permission,
) -> bool {
    let Some(outcome) = latest_tool_outcome_for_call(state, &tool_call.id) else {
        return false;
    };
    tool_outcome_mutated_workspace(tools, tool_call, outcome, perm)
}

#[derive(Clone, Copy)]
struct ApprovedWaveCallRef<'a> {
    tools: &'a flm_agent::ToolRegistry,
    state: &'a TurnRuntimeState,
    tool_name: &'a ToolName,
    perm: Permission,
    tool_call: &'a flm_agent::ParsedToolCall,
}

fn record_approved_wave_call_taint(
    call_ref: ApprovedWaveCallRef<'_>,
    turn_taint: &mut TurnTaint,
    headless_approver: &flm_agent::inbox::taint::TaintedHeadlessAutoApprover,
) {
    if executed_call_taints_network(
        call_ref.tools,
        call_ref.state,
        call_ref.tool_name,
        call_ref.perm,
        call_ref.tool_call,
    ) {
        turn_taint.record_network_access(extract_network_url(&call_ref.tool_call.arguments));
        headless_approver.escalate(flm_agent::inbox::taint::TurnTaint::UntrustedNetwork);
    }
    if tool_has_external_mcp_provenance(call_ref.tools, call_ref.tool_name) {
        turn_taint.record_untrusted_mcp_output(format!(
            "{MCP_TAINT_SCHEME_PREFIX}{}",
            call_ref.tool_call.name
        ));
        headless_approver.escalate(flm_agent::inbox::taint::TurnTaint::UntrustedNetwork);
    }
}

struct WaveDeniedResult<'a> {
    tool_call_id: &'a ToolCallId,
    tool_name: ToolName,
    preview: String,
}

async fn emit_wave_denied_result(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    denial: WaveDeniedResult<'_>,
) {
    let result_ev = ChatEvent::ToolResult {
        id: denial.tool_call_id.clone(),
        ok: false,
        preview: denial.preview,
        duration: std::time::Duration::ZERO,
    };
    if let Err(e) = state.tree.apply_event_to_active_message(&result_ev) {
        tracing::warn!("failed to apply denied wave tool result event: {e}");
    }
    send_and_record(
        &result_ev,
        ctx.conv_id,
        ctx.turn_id,
        ctx.stream_tx,
        &mut state.metrics.recorded_events,
    )
    .await;
    dispatch_tool_denied(ctx, state, denial.tool_name).await;
}

async fn can_execute_wave_in_parallel(
    ctx: &TurnContext<'_>,
    is_parallel_read_only: bool,
    valid_wave_calls: &[PreparedWaveCall],
) -> bool {
    if !is_parallel_read_only || valid_wave_calls.len() <= 1 {
        return false;
    }
    if !valid_wave_calls
        .iter()
        .all(|prep| prep.decision == flm_agent::Decision::Approve)
    {
        return false;
    }
    let is_pre_paused = {
        let pre_paused = ctx.app.pre_paused_turns.lock().await;
        pre_paused.contains(ctx.turn_id)
    };
    !is_pre_paused && !ctx.app.subsystems.has_registered_hooks().await
}

/// Partitions `completed_tool_calls` via [`flm_agent::inbox::executor::ToolExecutor::partition_waves`]
/// (`L83.D.1`) and enforces [`flm_agent::inbox::taint::TaintedHeadlessAutoApprover`] (`L83.D.4`).
pub async fn execute_step_tool_waves(
    ctx: &TurnContext<'_>,
    state: &mut TurnRuntimeState,
    completed_tool_calls: Vec<flm_agent::ParsedToolCall>,
    loop_detector: &mut flm_agent::agent_loop::LoopDetector,
    turn_taint: &mut TurnTaint,
    cancel_token: &CancellationToken,
    mut control_rx: Option<&mut mpsc::Receiver<TurnControl>>,
) -> bool {
    let pending_call_ids: Vec<&ToolCallId> =
        completed_tool_calls.iter().map(|call| &call.id).collect();
    let tree_tier = crate::resume::derive_turn_taint_from_tree_excluding_pending(
        &state.tree,
        None,
        &pending_call_ids,
    )
    .to_agent_taint();
    let initial_taint =
        flm_agent::inbox::taint::TurnTaint::from_resumed_tier(turn_taint.has_network_taint())
            .join(tree_tier);
    let headless_approver =
        flm_agent::inbox::taint::TaintedHeadlessAutoApprover::new(initial_taint);
    let tools = build_turn_tool_registry(ctx, cancel_token).await;
    let waves =
        flm_agent::inbox::executor::ToolExecutor::partition_waves(&tools, &completed_tool_calls);
    let mut executed_any = false;

    for wave in waves {
        let (valid_wave_calls, nudged_in_wave) = prepare_wave_calls(
            ctx,
            state,
            wave.calls,
            WavePrepEnv {
                tools: &tools,
                loop_detector,
                headless_approver: &headless_approver,
                turn_taint,
            },
        )
        .await;
        if nudged_in_wave {
            executed_any = true;
        }
        if state.metrics.step_limit_reached {
            break;
        }

        if can_execute_wave_in_parallel(ctx, wave.is_parallel_read_only, &valid_wave_calls).await {
            let approved_pairs: Vec<(flm_agent::ParsedToolCall, ToolName)> = valid_wave_calls
                .into_iter()
                .map(|prep| (prep.tool_call, prep.tool_name))
                .collect();
            execute_parallel_read_only_wave(
                ctx,
                state,
                &approved_pairs,
                cancel_token,
                WaveTaintTracker {
                    headless_approver: &headless_approver,
                    turn_taint,
                },
            )
            .await;
            if approved_pairs
                .iter()
                .any(|(call, _)| tool_call_mutated_workspace(&tools, state, call, Permission::Pure))
            {
                loop_detector.note_workspace_mutation();
            }
            executed_any = true;
            if state.metrics.cancelled {
                break;
            }
            continue;
        }

        for prep in valid_wave_calls {
            let tool_call = prep.tool_call;
            let tool_name = prep.tool_name;
            let perm = prep.perm;
            let decision = prep.decision;
            let denied_now = prep.headless_denied;
            if denied_now {
                let deny_preview = format!(
                    "Tool '{}' denied by TaintedHeadlessAutoApprover (turn taint: {:?})",
                    tool_name,
                    headless_approver.current_taint()
                );
                emit_wave_denied_result(
                    ctx,
                    state,
                    WaveDeniedResult {
                        tool_call_id: &tool_call.id,
                        tool_name,
                        preview: deny_preview,
                    },
                )
                .await;
                executed_any = true;
                continue;
            }

            let effective_decision =
                apply_auto_classifier_override(ctx.app, &tool_call, &tool_name, perm, decision);

            match effective_decision {
                flm_agent::Decision::AskUser => {
                    handle_interactive_approval(
                        ctx,
                        state,
                        &tool_call,
                        perm,
                        turn_taint,
                        cancel_token,
                        control_rx.as_deref_mut(),
                    )
                    .await;
                    if tool_call_mutated_workspace(&tools, state, &tool_call, perm) {
                        loop_detector.note_workspace_mutation();
                    }
                    if turn_taint.has_network_taint() {
                        headless_approver
                            .escalate(flm_agent::inbox::taint::TurnTaint::UntrustedNetwork);
                    }
                    executed_any = true;
                }
                flm_agent::Decision::Approve => {
                    handle_approved_tool_execution(
                        ctx,
                        state,
                        ApprovedToolCall {
                            tool_call: &tool_call,
                            tool_name: &tool_name,
                        },
                        cancel_token,
                        control_rx.as_deref_mut(),
                    )
                    .await;
                    if tool_call_mutated_workspace(&tools, state, &tool_call, perm) {
                        loop_detector.note_workspace_mutation();
                    }
                    record_approved_wave_call_taint(
                        ApprovedWaveCallRef {
                            tools: &tools,
                            state,
                            tool_name: &tool_name,
                            perm,
                            tool_call: &tool_call,
                        },
                        turn_taint,
                        &headless_approver,
                    );
                    executed_any = true;
                }
                flm_agent::Decision::Deny => {
                    let deny_preview =
                        format!("Tool '{tool_name}' execution denied by security policy");
                    emit_wave_denied_result(
                        ctx,
                        state,
                        WaveDeniedResult {
                            tool_call_id: &tool_call.id,
                            tool_name,
                            preview: deny_preview,
                        },
                    )
                    .await;
                    executed_any = true;
                }
            }
            if tool_call.name == flm_agent::TOOL_NAME_REPORT_TO_PARENT {
                state.metrics.terminal_tool_executed = true;
                break;
            }
            if state.metrics.cancelled {
                break;
            }
            if state.metrics.steered_mid_turn {
                state.metrics.steered_mid_turn = false;
                return true;
            }
            if drain_and_inject_step_boundary_steering(ctx, state, control_rx.as_deref_mut()) {
                return true;
            }
        }
        if state.metrics.cancelled
            || state.metrics.terminal_tool_executed
            || state.metrics.step_limit_reached
        {
            break;
        }
        if drain_and_inject_step_boundary_steering(ctx, state, control_rx.as_deref_mut()) {
            return true;
        }
    }
    !state.metrics.step_limit_reached && executed_any
}

#[cfg(test)]
mod batch_mutation_tests {
    use super::*;

    #[test]
    fn batch_subcall_inspection_advances_epoch_only_for_mutating_subcalls() {
        let tools = flm_agent::ToolRegistry::with_builtins(flm_agent::Policy::default());
        let batch_args_mutating = flm_agent::BatchArgs {
            mode: flm_agent::BatchExecutionMode::Parallel,
            calls: vec![
                flm_agent::BatchToolCallSpec {
                    id: "sub_0".to_owned(),
                    name: flm_agent::TOOL_NAME_READ_FILE.to_owned(),
                    arguments: serde_json::json!({ "path": "a.rs" }),
                },
                flm_agent::BatchToolCallSpec {
                    id: "sub_1".to_owned(),
                    name: flm_agent::TOOL_NAME_WRITE_FILE.to_owned(),
                    arguments: serde_json::json!({ "path": "a.rs", "content": "ok" }),
                },
            ],
        };
        let mutating_args_val =
            serde_json::to_value(&batch_args_mutating).expect("serialize batch args");
        let mutating_call = flm_agent::ParsedToolCall {
            id: ToolCallId::new("call_batch_mut"),
            index: 0,
            name: flm_agent::TOOL_NAME_BATCH.to_owned(),
            arguments_raw: mutating_args_val.to_string(),
            arguments: mutating_args_val,
            was_repaired: false,
        };

        // 1. BatchResult with succeeded write_file advances mutation epoch even when batch perm is ReadLocal.
        let mutating_res = flm_agent::BatchResult::from_outcomes(
            flm_agent::BatchExecutionMode::Parallel,
            2,
            vec![
                flm_agent::BatchItemOutcome {
                    id: "sub_0".to_owned(),
                    name: flm_agent::TOOL_NAME_READ_FILE.to_owned(),
                    ok: true,
                    output: serde_json::json!({ "content": "old" }),
                    error: None,
                },
                flm_agent::BatchItemOutcome {
                    id: "sub_1".to_owned(),
                    name: flm_agent::TOOL_NAME_WRITE_FILE.to_owned(),
                    ok: true,
                    output: serde_json::json!({ "written": true }),
                    error: None,
                },
            ],
        );
        let mutating_preview =
            serde_json::to_string(&mutating_res).expect("serialize mutating BatchResult");
        assert!(tool_outcome_mutated_workspace(
            &tools,
            &mutating_call,
            RecordedToolOutcome {
                ok: true,
                preview: &mutating_preview,
            },
            Permission::ReadLocal,
        ));

        // 2. BatchResult where write_file failed does NOT advance mutation epoch.
        let failed_write_res = flm_agent::BatchResult::from_outcomes(
            flm_agent::BatchExecutionMode::Parallel,
            2,
            vec![
                flm_agent::BatchItemOutcome {
                    id: "sub_0".to_owned(),
                    name: flm_agent::TOOL_NAME_READ_FILE.to_owned(),
                    ok: true,
                    output: serde_json::json!({ "content": "old" }),
                    error: None,
                },
                flm_agent::BatchItemOutcome {
                    id: "sub_1".to_owned(),
                    name: flm_agent::TOOL_NAME_WRITE_FILE.to_owned(),
                    ok: false,
                    output: serde_json::Value::Null,
                    error: Some("denied".to_owned()),
                },
            ],
        );
        let failed_preview =
            serde_json::to_string(&failed_write_res).expect("serialize failed BatchResult");
        assert!(!tool_outcome_mutated_workspace(
            &tools,
            &mutating_call,
            RecordedToolOutcome {
                ok: true,
                preview: &failed_preview,
            },
            Permission::WriteLocal,
        ));

        // 3. Non-JSON/truncated preview falls back to inspecting BatchArgs subcalls.
        assert!(tool_outcome_mutated_workspace(
            &tools,
            &mutating_call,
            RecordedToolOutcome {
                ok: true,
                preview: "truncated batch summary",
            },
            Permission::ReadLocal,
        ));

        // 4. Read-only batch does NOT advance mutation epoch.
        let readonly_args_val = serde_json::to_value(&flm_agent::BatchArgs {
            mode: flm_agent::BatchExecutionMode::Parallel,
            calls: vec![flm_agent::BatchToolCallSpec {
                id: "sub_0".to_owned(),
                name: flm_agent::TOOL_NAME_READ_FILE.to_owned(),
                arguments: serde_json::json!({ "path": "a.rs" }),
            }],
        })
        .expect("serialize readonly batch args");
        let readonly_call = flm_agent::ParsedToolCall {
            id: ToolCallId::new("call_batch_ro"),
            index: 0,
            name: flm_agent::TOOL_NAME_BATCH.to_owned(),
            arguments_raw: readonly_args_val.to_string(),
            arguments: readonly_args_val,
            was_repaired: false,
        };
        assert!(!tool_outcome_mutated_workspace(
            &tools,
            &readonly_call,
            RecordedToolOutcome {
                ok: true,
                preview: "truncated readonly batch summary",
            },
            Permission::WriteLocal,
        ));
    }
}
