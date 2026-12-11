#![forbid(unsafe_code)]
//! Active chat turn execution, regeneration, branching, cancellation, and approval API.

use flm_chat::{
    ApprovalDecision, ApprovalId, ChatError, ChatEvent, ConversationId, MessageId,
    QueuedMessageItem, RunId, RunSpec, SwarmActivitySummary, TurnId, TurnQueueController,
    TurnStream, UserInput,
};

use crate::{
    api::mirror::models::RunSnapshot,
    coalesce::StreamCoalescer,
    frb_generated::StreamSink,
    names::{ERR_STREAM_TERMINATED_EARLY, SINK_CONGESTION_THRESHOLD, TARGET_FLM_FFI},
    state::{TurnPhaseTracker, get_app, run_boundary_async},
    wire_event::WireTurnEvent,
};

/// Delivers `ev` on `sink` as its [`WireTurnEvent`] JSON.
///
/// Every turn stream carries its own events' JSON, so concurrent conversations can never decode
/// one another's events.
///
/// # Errors
/// Returns the send error once the Dart listener has gone away.
pub(crate) fn add_wire_event(
    sink: &StreamSink<String>,
    ev: &ChatEvent,
) -> Result<(), flutter_rust_bridge::Rust2DartSendError> {
    add_wire_event_with_model(sink, ev, None)
}

fn add_wire_event_with_model(
    sink: &StreamSink<String>,
    ev: &ChatEvent,
    turn_model_id: Option<&str>,
) -> Result<(), flutter_rust_bridge::Rust2DartSendError> {
    match WireTurnEvent::json_for_with_model(ev, turn_model_id) {
        Some(json) => sink.add(json),
        None => Ok(()),
    }
}

fn emit_terminal_error(sink: &StreamSink<String>, err: ChatError) {
    if let Err(send_err) = add_wire_event(sink, &ChatEvent::Error(err)) {
        tracing::warn!(
            target: TARGET_FLM_FFI,
            "Dart stream sink closed before terminal error event could be delivered: {send_err:?}"
        );
    }
}

async fn deliver_coalesced_turn_events(
    events_to_emit: Vec<ChatEvent>,
    sink: &StreamSink<String>,
    active_pause_gate: Option<&std::sync::Arc<crate::api::chat_turn_control::TurnPauseGate>>,
    conv_id: Option<&str>,
    active_turn_id: Option<&str>,
    turn_model_id: Option<&str>,
    reached_terminal: &mut bool,
) -> bool {
    for ev in events_to_emit {
        if matches!(
            ev,
            ChatEvent::Delta { .. }
                | ChatEvent::Reasoning { .. }
                | ChatEvent::AssistantDelta { .. }
                | ChatEvent::ThinkingDelta { .. }
        ) && let Some(gate) = active_pause_gate
        {
            gate.wait_until_resumed().await;
        }
        let is_terminal = matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_));
        if let Err(err) = add_wire_event_with_model(sink, &ev, turn_model_id) {
            tracing::warn!(
                target: TARGET_FLM_FFI,
                "Dart stream sink closed by listener before event delivery: {err:?}"
            );
            crate::api::chat_turn_control::cleanup_finished_turn(conv_id, active_turn_id);
            return false;
        }
        if is_terminal {
            *reached_terminal = true;
        }
    }
    true
}

async fn flush_final_turn_delta(
    coalescer: &mut StreamCoalescer,
    sink: &StreamSink<String>,
    active_pause_gate: Option<&std::sync::Arc<crate::api::chat_turn_control::TurnPauseGate>>,
    conv_id: Option<&str>,
    active_turn_id: Option<&str>,
) -> bool {
    let Some(final_delta) = coalescer.flush_final() else {
        return true;
    };
    if let Some(gate) = active_pause_gate {
        gate.wait_until_resumed().await;
    }
    if let Err(err) = add_wire_event(sink, &final_delta) {
        tracing::warn!(
            target: TARGET_FLM_FFI,
            "Dart stream sink closed during final delta flush: {err:?}"
        );
        crate::api::chat_turn_control::cleanup_finished_turn(conv_id, active_turn_id);
        return false;
    }
    true
}

async fn pipe_stream_to_sink_with_conv(
    conv_id: Option<&str>,
    mut stream: TurnStream,
    sink: StreamSink<String>,
) -> Result<(), ChatError> {
    let mut coalescer = StreamCoalescer::default();
    let mut phase_tracker = TurnPhaseTracker::default();
    let mut reached_terminal = false;
    let mut active_turn_id: Option<String> = None;
    let mut active_turn_model_id: Option<String> = None;
    let mut active_pause_gate: Option<
        std::sync::Arc<crate::api::chat_turn_control::TurnPauseGate>,
    > = None;
    while let Some(event) = stream.next().await {
        if let ChatEvent::LivePhaseChanged(ref snap) = event
            && !snap.model_id.trim().is_empty()
        {
            active_turn_model_id = Some(snap.model_id.clone());
        }
        if let ChatEvent::TurnStarted { ref turn, .. } = event {
            let tid_str = turn.as_str().to_owned();
            let (gate, pre_cancelled) =
                crate::api::chat_turn_control::register_started_turn(conv_id, &tid_str);
            active_turn_id = Some(tid_str);
            active_pause_gate = Some(gate);
            if pre_cancelled
                && let Ok(app) = get_app()
                && let Err(err) = app.stop(turn.clone()).await
            {
                tracing::debug!(error = %err, "pre-abort stop note");
            }
        }
        let extra_phase_events = phase_tracker.observe(&event);
        let is_congested = stream.len() >= SINK_CONGESTION_THRESHOLD;
        let mut events_to_emit = Vec::new();
        for extra_ev in extra_phase_events {
            events_to_emit.extend(coalescer.handle_event(extra_ev, is_congested));
        }
        events_to_emit.extend(coalescer.handle_event(event, is_congested));
        if !deliver_coalesced_turn_events(
            events_to_emit,
            &sink,
            active_pause_gate.as_ref(),
            conv_id,
            active_turn_id.as_deref(),
            active_turn_model_id.as_deref(),
            &mut reached_terminal,
        )
        .await
        {
            return Ok(());
        }
        if reached_terminal {
            break;
        }
    }

    if !flush_final_turn_delta(
        &mut coalescer,
        &sink,
        active_pause_gate.as_ref(),
        conv_id,
        active_turn_id.as_deref(),
    )
    .await
    {
        return Ok(());
    }

    crate::api::chat_turn_control::cleanup_finished_turn(conv_id, active_turn_id.as_deref());

    if !reached_terminal {
        tracing::warn!(
            target: TARGET_FLM_FFI,
            "Turn stream ended without emitting Done or Error; synthesizing terminal Error event so UI surfaces Resend/Edit"
        );
        emit_terminal_error(
            &sink,
            ChatError::Internal {
                details: ERR_STREAM_TERMINATED_EARLY.to_owned(),
            },
        );
    }

    let m = coalescer.metrics();
    tracing::debug!(
        target: TARGET_FLM_FFI,
        flushes = m.total_flushes,
        dropped_stats = m.dropped_stats,
        dropped_reasoning = m.dropped_reasoning,
        "Turn streaming completed"
    );

    Ok(())
}

/// Submits a user prompt into a conversation and collects all coalesced [`ChatEvent`]s (`L153.E.1`).
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid or turn initialization fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn send_and_collect_events(
    conv: String,
    input: UserInput,
) -> Result<Vec<ChatEvent>, ChatError> {
    Box::pin(run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        Box::pin(crate::mount::ensure_target_model_mounted(
            &app,
            Some(&conv_id),
            Some(&input),
        ))
        .await;
        let mut stream = Box::pin(app.send(conv_id, input)).await?;
        let mut coalescer = StreamCoalescer::default();
        let mut phase_tracker = TurnPhaseTracker::default();
        let mut collected = Vec::new();
        while let Some(event) = stream.next().await {
            let extra_phase_events = phase_tracker.observe(&event);
            let is_congested = stream.len() >= SINK_CONGESTION_THRESHOLD;
            let mut events_to_emit = Vec::new();
            for extra_ev in extra_phase_events {
                events_to_emit.extend(coalescer.handle_event(extra_ev, is_congested));
            }
            events_to_emit.extend(coalescer.handle_event(event, is_congested));
            let mut reached_terminal = false;
            for ev in events_to_emit {
                if matches!(ev, ChatEvent::Done { .. } | ChatEvent::Error(_)) {
                    reached_terminal = true;
                }
                collected.push(ev);
            }
            if reached_terminal {
                break;
            }
        }
        if let Some(final_delta) = coalescer.flush_final() {
            collected.push(final_delta);
        }
        Ok(collected)
    }))
    .await
}

/// Submits a user prompt into a conversation and streams coalesced [`ChatEvent`]s.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid or turn initialization fails.
pub async fn send(
    conv: String,
    input: UserInput,
    sink: StreamSink<String>,
) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        crate::api::chat_turn_control::begin_pending_conversation_turn(&conv);
        crate::mount::ensure_target_model_mounted(&app, Some(&conv_id), Some(&input)).await;
        if crate::api::chat_turn_control::take_pre_cancelled(&conv) {
            crate::api::chat_turn_control::cleanup_finished_turn(Some(&conv), None);
            return Ok(());
        }
        let stream = match Box::pin(app.send(conv_id, input)).await {
            Ok(s) => s,
            Err(err) => {
                crate::api::chat_turn_control::cleanup_finished_turn(Some(&conv), None);
                emit_terminal_error(&sink, err);
                return Ok(());
            }
        };
        pipe_stream_to_sink_with_conv(Some(&conv), stream, sink).await
    })
    .await
}

/// Regenerates a new assistant response variant along a sibling branch.
///
/// # Errors
/// Returns [`ChatError`] if IDs are invalid or regeneration fails.
pub async fn regenerate(
    conv: String,
    msg: String,
    sink: StreamSink<String>,
) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let msg_id = MessageId::try_from(msg.as_str())?;
        crate::api::chat_turn_control::begin_pending_conversation_turn(&conv);
        crate::mount::ensure_target_model_mounted(&app, Some(&conv_id), None).await;
        if crate::api::chat_turn_control::take_pre_cancelled(&conv) {
            crate::api::chat_turn_control::cleanup_finished_turn(Some(&conv), None);
            return Ok(());
        }
        let stream = match Box::pin(app.regenerate(conv_id, msg_id)).await {
            Ok(s) => s,
            Err(err) => {
                crate::api::chat_turn_control::cleanup_finished_turn(Some(&conv), None);
                emit_terminal_error(&sink, err);
                return Ok(());
            }
        };
        pipe_stream_to_sink_with_conv(Some(&conv), stream, sink).await
    })
    .await
}

/// Edits a previous message and forks a new branch, streaming generation for the new turn.
///
/// # Errors
/// Returns [`ChatError`] if IDs are invalid or branch initialization fails.
pub async fn edit_and_branch(
    conv: String,
    msg: String,
    text: String,
    sink: StreamSink<String>,
) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let msg_id = MessageId::try_from(msg.as_str())?;
        crate::api::chat_turn_control::begin_pending_conversation_turn(&conv);
        crate::mount::ensure_target_model_mounted(&app, Some(&conv_id), None).await;
        if crate::api::chat_turn_control::take_pre_cancelled(&conv) {
            crate::api::chat_turn_control::cleanup_finished_turn(Some(&conv), None);
            return Ok(());
        }
        let stream = match Box::pin(app.edit_and_branch(conv_id, msg_id, text)).await {
            Ok(s) => s,
            Err(err) => {
                crate::api::chat_turn_control::cleanup_finished_turn(Some(&conv), None);
                emit_terminal_error(&sink, err);
                return Ok(());
            }
        };
        pipe_stream_to_sink_with_conv(Some(&conv), stream, sink).await
    })
    .await
}

/// Cancels an in-progress generation turn immediately.
///
/// # Errors
/// Returns [`ChatError`] if turn ID is malformed or turn is not active.
pub async fn stop(turn: String) -> Result<(), ChatError> {
    let resolved = crate::api::chat_turn_control::record_turn_or_conv_stop(&turn);
    run_boundary_async(|| async move {
        let app = get_app()?;
        let target = resolved.as_deref().unwrap_or(turn.as_str());
        let turn_id = TurnId::try_from(target)?;
        app.stop(turn_id).await
    })
    .await
}

/// Cancels the active generation turn scoped to `conv` when provided, or the foreground/any
/// active turn when `conv` is `None` (`L171.D.1`).
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is malformed or stopping fails.
pub async fn stop_active_turn_for_conversation(conv: Option<String>) -> Result<(), ChatError> {
    if let Some(ref c) = conv {
        let resolved_stop_target = crate::api::chat_turn_control::record_turn_or_conv_stop(c);
        tracing::trace!(target: TARGET_FLM_FFI, ?resolved_stop_target, "recorded turn or conversation stop gate");
    }
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = match conv {
            Some(ref c) if !c.trim().is_empty() => Some(ConversationId::try_from(c.as_str())?),
            _ => None,
        };
        app.stop_active_turn_for_conversation(conv_id.as_ref())
            .await
    })
    .await
}

/// Freezes an active generation turn at the boundary between tool call emission and execution (`L81.L`).
///
/// # Errors
/// Returns [`ChatError`] if turn ID is malformed or delivery fails.
pub async fn pause_turn(turn: String) -> Result<(), ChatError> {
    let resolved = crate::api::chat_turn_control::record_turn_or_conv_pause(&turn);
    run_boundary_async(|| async move {
        let app = get_app()?;
        let target = resolved.as_deref().unwrap_or(turn.as_str());
        let turn_id = TurnId::try_from(target)?;
        app.pause_turn(turn_id).await
    })
    .await
}

/// Returns a JSON-serialized [`flm_chat::PausedToolCallSnapshot`] if `turn` is currently frozen
/// at a tool call boundary (`L81.L`).
///
/// # Errors
/// Returns [`ChatError`] if turn ID is malformed or JSON serialization fails.
pub async fn inspect_paused_tool(turn: String) -> Result<Option<String>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let turn_id = TurnId::try_from(turn.as_str())?;
        let Some(snap) = app.inspect_paused_tool(&turn_id).await else {
            return Ok(None);
        };
        serde_json::to_string(&snap)
            .map(Some)
            .map_err(|err| ChatError::Serialization {
                details: format!("failed serializing PausedToolCallSnapshot: {err}"),
            })
    })
    .await
}

/// Resumes a paused turn for one tool step, optionally mutating the pending JSON arguments (`L81.L`).
///
/// # Errors
/// Returns [`ChatError`] if turn ID or `mutated_args_json` is malformed or turn is not active.
pub async fn step_turn(turn: String, mutated_args_json: Option<String>) -> Result<(), ChatError> {
    let resolved = crate::api::chat_turn_control::record_turn_or_conv_resume(&turn);
    run_boundary_async(|| async move {
        let app = get_app()?;
        let turn_id = TurnId::try_from(resolved.as_str())?;
        let mutated_args = match mutated_args_json {
            Some(ref raw) if !raw.trim().is_empty() => Some(
                serde_json::from_str::<serde_json::Value>(raw).map_err(|err| {
                    ChatError::Serialization {
                        details: format!("invalid mutated_args_json: {err}"),
                    }
                })?,
            ),
            _ => None,
        };
        app.step_turn(turn_id, mutated_args).await
    })
    .await
}

/// Rejects the pending tool call on a paused turn without executing it and resumes the turn (`L81.L`).
///
/// # Errors
/// Returns [`ChatError`] if turn ID is malformed or turn is not active.
pub async fn reject_paused_tool(turn: String, reason: Option<String>) -> Result<(), ChatError> {
    let resolved = crate::api::chat_turn_control::record_turn_or_conv_resume(&turn);
    run_boundary_async(|| async move {
        let app = get_app()?;
        let turn_id = TurnId::try_from(resolved.as_str())?;
        app.reject_paused_tool(turn_id, reason).await
    })
    .await
}

/// Injects real-time user steering guidance into an active generation turn (`L80.B.4`).
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid or steer message delivery fails.
pub async fn steer(conv: String, text: String, mode: flm_chat::SteerMode) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        app.steer(conv_id, text, mode).await
    })
    .await
}

/// Injects real-time user steering guidance into an active generation turn (`L80.H.2`).
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid or steer message delivery fails.
pub async fn steer_turn(
    conv: String,
    text: String,
    mode: flm_chat::SteerMode,
) -> Result<(), ChatError> {
    steer(conv, text, mode).await
}

/// Cancels a specific in-flight tool call within an active generation turn (`L80.B.1`, `L80.H.2`).
///
/// # Errors
/// Returns [`ChatError`] if conversation ID or tool call ID is malformed or delivery fails.
pub async fn cancel_tool_call(conv: String, call_id: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        let tool_call_id = flm_chat::ToolCallId::try_from(call_id.as_str())?;
        app.cancel_tool_call(conv_id, tool_call_id).await
    })
    .await
}

/// Responds to an interactive tool approval authorization request.
///
/// # Errors
/// Returns [`ChatError`] if approval ID is malformed or no pending request exists.
pub async fn respond_to_approval(id: String, decision: ApprovalDecision) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let req_id = ApprovalId::try_from(id.as_str())?;
        app.respond_to_approval(req_id, decision).await
    })
    .await
}

/// Appends a message to the conversation queue.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid.
pub async fn queue_message(conv: String, item: QueuedMessageItem) -> Result<usize, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        app.queue_message(conv_id, item).await
    })
    .await
}

/// Retrieves the current turn queue for a conversation.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid.
pub async fn get_queue(conv: String) -> Result<TurnQueueController, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        Ok(app.get_queue(&conv_id).await)
    })
    .await
}

/// Removes a queued message from a conversation's queue.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid.
pub async fn remove_queued_message(
    conv: String,
    queue_id: String,
) -> Result<Option<QueuedMessageItem>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        Ok(app.remove_queued_message(&conv_id, &queue_id).await)
    })
    .await
}

/// Reorders a message within the queue.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid.
pub async fn reorder_queue(
    conv: String,
    from_index: usize,
    to_index: usize,
) -> Result<bool, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        Ok(app.reorder_queue(&conv_id, from_index, to_index).await)
    })
    .await
}

/// Edits a queued message in place.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid.
pub async fn edit_queued_message(
    conv: String,
    queue_id: String,
    new_text: String,
    new_attachments: Vec<String>,
) -> Result<bool, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        Ok(app
            .edit_queued_message(&conv_id, &queue_id, new_text, new_attachments)
            .await)
    })
    .await
}

/// Pauses the conversation queue.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid.
pub async fn pause_queue(conv: String, on_error: bool) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        app.pause_queue(&conv_id, on_error).await;
        Ok(())
    })
    .await
}

/// Resumes the conversation queue.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid.
pub async fn resume_queue(conv: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        app.resume_queue(&conv_id).await;
        Ok(())
    })
    .await
}

/// Clears all queued items for a conversation.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is invalid.
pub async fn clear_queue(conv: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = ConversationId::try_from(conv.as_str())?;
        app.clear_queue(&conv_id).await;
        Ok(())
    })
    .await
}

/// Immediately dequeues and streams a queued message, interrupting any active turn.
///
/// # Errors
/// Returns [`ChatError`] if IDs are invalid or dispatch fails.
pub async fn interrupt_and_send_now(
    conv: String,
    queue_id: String,
    current_turn: Option<String>,
    sink: StreamSink<String>,
) -> Result<(), ChatError> {
    run_boundary_async(|| {
        Box::pin(async move {
            let app = get_app()?;
            crate::mount::ensure_ready_model_mounted(&app).await;
            let conv_id = ConversationId::try_from(conv.as_str())?;
            let current_turn_id = match current_turn {
                Some(t) => Some(TurnId::try_from(t.as_str())?),
                None => None,
            };
            let stream = app
                .interrupt_and_send_now(conv_id, &queue_id, current_turn_id)
                .await?;
            pipe_stream_to_sink_with_conv(Some(&conv), stream, sink).await
        })
    })
    .await
}

/// Submits and starts an agent run for a conversation branch, streaming generation events.
///
/// # Errors
/// Returns [`ChatError`] if model is not ready, IDs are invalid, or turn initialization fails.
pub async fn start_run(
    spec: RunSpec,
    input: UserInput,
    sink: StreamSink<String>,
) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        crate::mount::ensure_ready_model_mounted(&app).await;
        let conv = spec.conversation.as_str().to_owned();
        let (run_id, stream) = app.start_run(spec, input).await?;
        tracing::debug!(
            target: TARGET_FLM_FFI,
            run_id = %run_id.as_str(),
            conv = %conv,
            "started agent run"
        );
        pipe_stream_to_sink_with_conv(Some(&conv), stream, sink).await
    })
    .await
}

/// Cancels an in-progress agent run cleanly with preserved partial transcript.
///
/// # Errors
/// Returns [`ChatError`] if run ID is malformed or run is not found.
pub async fn stop_run(run: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let run_id = RunId::try_from(run.as_str())?;
        app.stop_run(&run_id).await
    })
    .await
}

/// Steers an in-progress agent run with a user guidance note (`L76.D.4`).
///
/// # Errors
/// Returns [`ChatError`] if run ID is malformed or steering note fails to record.
pub async fn steer_run(run: String, note: String) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let run_id = RunId::try_from(run.as_str())?;
        app.steer_run(&run_id, &note).await
    })
    .await
}

/// Grants additional token budget to an agent run (`L76.D.4`).
///
/// # Errors
/// Returns [`ChatError`] if run ID is malformed or run is not found.
pub async fn grant_run_budget(run: String, additional_tokens: usize) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let run_id = RunId::try_from(run.as_str())?;
        app.grant_run_budget(&run_id, additional_tokens).await
    })
    .await
}

/// Retrieves point-in-time snapshots for all managed runs.
///
/// # Errors
/// Returns [`ChatError`] if app state is uninitialized.
pub async fn get_runs() -> Result<Vec<RunSnapshot>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        Ok(app.runs().await)
    })
    .await
}

/// Retrieves the aggregated swarm activity summary across all managed runs.
///
/// # Errors
/// Returns [`ChatError`] if app state is uninitialized.
pub async fn get_swarm_activity_summary() -> Result<SwarmActivitySummary, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        Ok(app.activity_summary().await)
    })
    .await
}

/// Retrieves the snapshot for a specific run ID if known.
///
/// # Errors
/// Returns [`ChatError`] if run ID is malformed or app state is uninitialized.
pub async fn get_run(run: String) -> Result<Option<RunSnapshot>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let run_id = RunId::try_from(run.as_str())?;
        Ok(app.get_run(&run_id).await)
    })
    .await
}

/// Lists child run snapshots for a given parent run ID.
///
/// # Errors
/// Returns [`ChatError`] if run ID is malformed or app state is uninitialized.
pub async fn get_child_runs(parent: String) -> Result<Vec<RunSnapshot>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let parent_id = RunId::try_from(parent.as_str())?;
        Ok(app.children_of(&parent_id).await)
    })
    .await
}

/// Sets the focused foreground conversation identifier, elevating its runs to Interactive priority.
///
/// # Errors
/// Returns [`ChatError`] if conversation ID is malformed or app state is uninitialized.
pub async fn set_foreground(conv: Option<String>) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = match conv {
            Some(c) => Some(ConversationId::try_from(c.as_str())?),
            None => None,
        };
        app.set_foreground(conv_id).await;
        Ok(())
    })
    .await
}

/// Drains a crash-resumed [`flm_chat::ResumedTurn`]'s [`TurnStream`] through [`StreamCoalescer`]
/// while recording all coalesced events in the resumed-turn registry (`L80.H.3`, `L85.D.1`, `Bug 4A`).
pub(crate) async fn forward_resumed_turn_stream(resumed_turn: flm_chat::ResumedTurn) {
    crate::api::chat_turn_control::record_and_forward_resumed_turn_stream(resumed_turn).await;
}

/// Updates the composer draft text (debounced by `[session].session_state_debounce_ms`) and persists [`flm_chat::AppStateSnapshot`] (`L80.F.3`).
///
/// # Errors
/// Returns [`ChatError`] if `conversation_id` is malformed or persisting the snapshot fails.
pub async fn composer_set_draft(
    conversation_id: Option<String>,
    draft_text: String,
) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let conv_id = match conversation_id {
            Some(ref raw) if !raw.trim().is_empty() => {
                Some(ConversationId::try_from(raw.as_str())?)
            }
            _ => None,
        };
        app.composer_set_draft_debounced(conv_id.as_ref(), draft_text)
            .await
    })
    .await
}

/// Retrieves the persisted composer draft text (optionally scoped to `conversation_id`) (`L80.F.3`).
///
/// # Errors
/// Returns [`ChatError`] if `conversation_id` is malformed or the app is uninitialized.
pub async fn composer_get_draft(conversation_id: Option<String>) -> Result<String, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        if let Some(ref raw) = conversation_id
            && !raw.trim().is_empty()
        {
            let conv_id = ConversationId::try_from(raw.as_str())?;
            return Ok(app.conversation_composer_draft(&conv_id));
        }
        Ok(app.composer_draft())
    })
    .await
}

/// Executes a slash command directly on `conv_id` and projects the result into a structured
/// [`crate::api::dto::SlashCommandOutcome`] tagged union DTO (`L83.H.2`).
///
/// # Errors
/// Returns [`flm_chat::ChatError`] if `conv_id` is malformed, the slash command fails validation,
/// or execution returns an error.
pub async fn execute_slash_command(
    conv_id: String,
    cmd: String,
) -> Result<crate::api::dto::SlashCommandOutcome, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let cid = ConversationId::try_from(conv_id.as_str())?;
        let outcome = app.execute_slash_command(&cid, &cmd).await?;
        Ok(crate::api::dto::SlashCommandOutcome::from(outcome))
    })
    .await
}

/// Executes a slash command and serializes [`crate::api::dto::SlashCommandOutcome`] as JSON (`L83.H.2`).
///
/// # Errors
/// Returns [`ChatError`] if execution or JSON serialization fails.
pub async fn execute_slash_command_json(conv_id: String, cmd: String) -> Result<String, ChatError> {
    let dto = execute_slash_command(conv_id, cmd).await?;
    serde_json::to_string(&dto).map_err(|err| ChatError::Serialization {
        details: format!("failed serializing SlashCommandOutcome: {err}"),
    })
}

/// Modality category of a multimodal attachment in the Flutter Composer (`L93.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WireAttachmentKind {
    /// Image attachment (`PNG`, `JPEG`, `WebP`).
    Image,
    /// Audio or voice recording attachment (`WAV`, `PCM`).
    Audio,
    /// Video clip attachment (`MP4`, `WebM`).
    Video,
    /// Workspace or PDF/text document attachment.
    Document,
}

/// Wire DTO for multimodal composer attachments (`L93.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WireAttachment {
    /// Content-addressed SHA-256 hex digest.
    pub hash: String,
    /// Display file name (`diagram.png`, `voice_note.wav`, `spec.pdf`).
    pub name: String,
    /// MIME type (`image/png`, `audio/wav`, `video/mp4`, `application/pdf`).
    pub mime_type: String,
    /// Raw payload size in bytes.
    pub size_bytes: u64,
    /// Modality category.
    pub kind: WireAttachmentKind,
    /// Estimated token cost for the context budget badge (`~256 tok`).
    pub estimated_tokens: u32,
}

impl WireAttachment {
    /// Converts this [`WireAttachment`] into a core [`flm_chat::AttachmentRef`].
    #[must_use]
    pub fn to_attachment_ref(&self) -> flm_chat::AttachmentRef {
        flm_chat::AttachmentRef {
            hash: self.hash.clone(),
            name: self.name.clone(),
            mime_type: self.mime_type.clone(),
            size_bytes: self.size_bytes,
        }
    }

    /// Formats the token cost badge string (`~256 tok`).
    #[must_use]
    pub fn token_cost_badge(&self) -> String {
        format!("~{} tok", self.estimated_tokens)
    }
}

#[cfg(test)]
mod wire_attachment_tests {
    use super::*;

    #[test]
    fn wire_attachment_projects_attachment_ref_and_badge() {
        let img = WireAttachment {
            hash: "00".repeat(32),
            name: "diagram.png".to_owned(),
            mime_type: "image/png".to_owned(),
            size_bytes: 42_000,
            kind: WireAttachmentKind::Image,
            estimated_tokens: 256,
        };
        let att_ref = img.to_attachment_ref();
        assert_eq!(att_ref.name, "diagram.png");
        assert_eq!(att_ref.mime_type, "image/png");
        assert_eq!(att_ref.size_bytes, 42_000);
        assert_eq!(img.token_cost_badge(), "~256 tok");
    }
}
