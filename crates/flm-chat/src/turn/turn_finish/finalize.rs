#![forbid(unsafe_code)]
//! Turn save, error recovery, steering injection, and inbox completion forwarding.

use tokio::sync::mpsc;

use super::{
    ERR_EMPTY_MODEL_RESPONSE, compute_turn_results, evaluate_and_enqueue_session_goal,
    extract_and_emit_instant_title, finish_turn,
};
use crate::{
    app::ChatAppInner,
    events::{ChatEvent, ChatEventRecord},
    types::{ConversationId, TurnId},
};

pub(crate) async fn finalize_and_save_turn(
    ctx: &crate::turn_exec::TurnContext<'_>,
    mut runtime: crate::turn_exec::TurnRuntimeState,
) {
    use std::sync::Arc;

    use crate::run::RunStatus;
    let elapsed = runtime.metrics.turn_start_time.elapsed();
    let (finish_reason, usage, turn_stats) = compute_turn_results(&runtime.metrics, elapsed);

    let is_empty_uncancelled = !runtime.metrics.cancelled
        && runtime.metrics.generated_tokens == 0
        && runtime.metrics.accumulated_full_text.trim().is_empty()
        && runtime.metrics.tool_invocations == 0
        && !runtime.tree.active_leaf_has_visible_content();

    if let Some(r_id) = ctx.run_id {
        let final_status = if runtime.metrics.cancelled {
            RunStatus::Stopped
        } else if is_empty_uncancelled {
            RunStatus::Failed {
                reason: ERR_EMPTY_MODEL_RESPONSE.to_owned(),
            }
        } else {
            RunStatus::Completed
        };
        ctx.app.run_registry.update_status(r_id, final_status).await;
        ctx.app
            .run_registry
            .update_metrics(
                r_id,
                Some(usage.prompt_tokens),
                Some(usage.completion_tokens),
                Some(turn_stats.ttft_ms),
                Some(turn_stats.decode_tok_s),
            )
            .await;
    }

    let title_to_generate =
        extract_and_emit_instant_title(ctx, &mut runtime, is_empty_uncancelled).await;

    let done_ev = ChatEvent::Done {
        reason: finish_reason,
        usage,
        stats: turn_stats,
    };
    if let Err(e) = runtime.tree.apply_event_to_active_message(&done_ev) {
        tracing::warn!("failed to apply done event: {e}");
    }
    if is_empty_uncancelled {
        let empty_err_ev = ChatEvent::Error(crate::error::ChatError::BackendError {
            details: ERR_EMPTY_MODEL_RESPONSE.to_owned(),
        });
        if let Err(e) = runtime.tree.apply_event_to_active_message(&empty_err_ev) {
            tracing::warn!("failed to apply empty response error event: {e}");
        }
    }
    let raw_text = if runtime.metrics.all_steps_raw_text.is_empty() {
        runtime.metrics.accumulated_full_text.clone()
    } else {
        runtime.metrics.all_steps_raw_text.clone()
    };
    let raw_tokens = match usize::try_from(runtime.metrics.generated_tokens) {
        Ok(t) => t,
        Err(err) => {
            tracing::warn!("generated tokens overflowed usize: {err}");
            0
        }
    };
    if !raw_text.is_empty() {
        runtime.tree.capture_assistant_raw(raw_text, raw_tokens);
    }
    let asst_preview = runtime.metrics.accumulated_full_text.clone();
    let envelopes = crate::artifact::parse_artifact_envelopes(&asst_preview);
    if !envelopes.is_empty() {
        let now_ms = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(dur) => match i64::try_from(dur.as_millis()) {
                Ok(ms) => ms,
                Err(err) => {
                    tracing::warn!("system millis exceeded i64::MAX: {err}");
                    i64::MAX
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "system time before UNIX_EPOCH");
                0
            }
        };
        for env in envelopes {
            runtime.tree.artifacts.upsert_version(
                &env.id,
                env.kind,
                &env.title,
                &env.content,
                now_ms,
            );
        }
    }
    let duration_secs_u64 = std::time::Duration::from_secs_f32(
        (turn_stats.total_duration_ms / 1000.0).clamp(0.0, 86_400.0 * 365.0),
    )
    .as_secs();

    record_only(
        &done_ev,
        ctx.conv_id,
        ctx.turn_id,
        &mut runtime.metrics.recorded_events,
    );

    let active_count = ctx.app.active_turns.lock().await.len();
    let frame = ctx
        .app
        .stats_tracker
        .record_turn(&turn_stats, &usage, active_count, 0)
        .await;
    ctx.app.stats.emit(frame);

    evaluate_and_enqueue_session_goal(ctx, &runtime, u64::from(usage.total_tokens)).await;

    let app_for_watcher = Arc::clone(ctx.app);
    let conv_for_watcher = ctx.conv_id.clone();

    let title_model_id = if title_to_generate.is_some() {
        Some(crate::turn_exec::resolve_turn_model_id(ctx, &runtime).await)
    } else {
        None
    };

    let tree_summary = runtime.tree.summary();
    ctx.app.sync_tree_to_mailbox_hub(&runtime.tree);

    finish_turn(
        ctx.app,
        ctx.conv_id.clone(),
        runtime.tree,
        runtime.metrics.recorded_events,
        ctx.turn_id.clone(),
        ctx.run_id,
        ctx.stream_tx,
    )
    .await;

    let final_preview = if asst_preview.trim().is_empty() {
        tree_summary.last_message_preview.clone()
    } else {
        Some(asst_preview.clone())
    };
    let merged_entry = ctx.app.overview_index.upsert_from_store(tree_summary);
    tracing::trace!(conv = %merged_entry.id, "upserted summary on turn finish");

    let final_summary = if is_empty_uncancelled {
        ctx.app.update_and_broadcast_live_state(
            ctx.conv_id,
            crate::overview::ConversationLiveState::Failed {
                error_preview: ERR_EMPTY_MODEL_RESPONSE.to_owned(),
            },
            final_preview,
        )
    } else if runtime.metrics.cancelled {
        ctx.app.update_and_broadcast_live_state(
            ctx.conv_id,
            crate::overview::ConversationLiveState::Idle,
            final_preview,
        )
    } else {
        let app_handle = crate::app::ChatApp {
            inner: Arc::clone(ctx.app),
        };
        match app_handle
            .record_background_turn_completed(
                ctx.conv_id,
                final_preview.as_deref(),
                duration_secs_u64,
            )
            .await
        {
            Ok(summary) => Some(summary),
            Err(err) => {
                tracing::warn!("failed recording background turn completion in overview: {err}");
                None
            }
        }
    };
    if let Some(summary) = final_summary
        && let Err(e) = ctx
            .stream_tx
            .send(ChatEvent::ConversationSummaryUpdated {
                summary: Box::new(summary),
            })
            .await
    {
        tracing::trace!("turn subscriber dropped receiver on summary update: {e}");
    }

    if let Err(e) = ctx.stream_tx.send(done_ev).await {
        tracing::trace!("turn subscriber dropped receiver: {e}");
    }

    crate::app_queue::spawn_reactive_inbox_wakeup_watcher(app_for_watcher, conv_for_watcher);

    if let Some(user_text) = title_to_generate {
        spawn_background_title_refinement(
            ctx,
            title_model_id.as_deref(),
            user_text,
            runtime.metrics.accumulated_full_text,
        );
    }
}

/// Refine the instant title with a background LLM call on the turn's backend, when the
/// backend's context allows it (see [`crate::title_gen::background_title_gen_allowed`]).
fn spawn_background_title_refinement(
    ctx: &crate::turn_exec::TurnContext<'_>,
    title_model_id: Option<&str>,
    user_text: String,
    asst_text: String,
) {
    use std::sync::Arc;

    let backend = title_model_id.map_or_else(
        || Arc::clone(&ctx.app.backend),
        |id| ctx.app.backend_for_model(id),
    );
    if crate::title_gen::background_title_gen_allowed(
        cfg!(any(target_os = "ios", target_os = "android")),
        backend.streams_weights_from_storage(),
    ) {
        crate::title_gen::spawn_title_gen_task(
            Arc::clone(ctx.app),
            backend,
            ctx.conv_id.clone(),
            user_text,
            asst_text,
        );
    }
}

pub(crate) async fn handle_backend_generation_error(
    ctx: &crate::turn_exec::TurnContext<'_>,
    mut state: crate::turn_exec::TurnRuntimeState,
    err: String,
) {
    use crate::{error::ChatError, run::RunStatus};
    if let Some(r_id) = ctx.run_id {
        ctx.app
            .run_registry
            .update_status(
                r_id,
                RunStatus::Failed {
                    reason: err.clone(),
                },
            )
            .await;
    }
    let updated_ok = ctx.app.update_and_broadcast_live_state(
        ctx.conv_id,
        crate::overview::ConversationLiveState::Failed {
            error_preview: err.clone(),
        },
        None,
    );
    tracing::trace!(?updated_ok, "broadcast failed live state on turn finish");
    let err_ev = ChatEvent::Error(ChatError::BackendError { details: err });
    if let Err(e) = state.tree.apply_event_to_active_message(&err_ev) {
        tracing::warn!("failed to apply backend error event to active message: {e}");
    }
    send_and_record(
        &err_ev,
        ctx.conv_id,
        ctx.turn_id,
        ctx.stream_tx,
        &mut state.metrics.recorded_events,
    )
    .await;
    finish_turn(
        ctx.app,
        ctx.conv_id.clone(),
        state.tree,
        state.metrics.recorded_events,
        ctx.turn_id.clone(),
        ctx.run_id,
        ctx.stream_tx,
    )
    .await;
}

/// Sends an event across the turn stream channel and appends it to recorded events.
pub async fn send_and_record(
    event: &ChatEvent,
    conv_id: &ConversationId,
    turn_id: &TurnId,
    tx: &mpsc::Sender<ChatEvent>,
    recorded: &mut Vec<ChatEventRecord>,
) {
    recorded.push(ChatEventRecord::new(
        conv_id.clone(),
        Some(turn_id.clone()),
        event.clone(),
    ));
    if let Err(e) = tx.send(event.clone()).await {
        tracing::trace!("turn subscriber dropped receiver: {e}");
    }
}

pub(crate) fn record_only(
    event: &ChatEvent,
    conv_id: &ConversationId,
    turn_id: &TurnId,
    recorded: &mut Vec<ChatEventRecord>,
) {
    recorded.push(ChatEventRecord::new(
        conv_id.clone(),
        Some(turn_id.clone()),
        event.clone(),
    ));
}

pub(crate) fn poll_p0_inbox_steer(
    app: &ChatAppInner,
    conv_id: &ConversationId,
    turn_id: &TurnId,
) -> Option<(crate::turn_control::SteerMode, String)> {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| match u64::try_from(d.as_millis()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });
    let drained = app.execution_context.inbox.drain_p0_steering_messages(
        conv_id.as_str(),
        turn_id.as_str(),
        now_ms,
    );
    let first = drained.into_iter().next()?;
    if let flm_agent::inbox::AgentInboxMessage::PeerAgentMessage { mode, content, .. } = first {
        Some((mode.into(), content))
    } else {
        None
    }
}

pub(crate) fn drain_and_inject_step_boundary_steering(
    ctx: &crate::turn_exec::TurnContext<'_>,
    state: &mut crate::turn_exec::TurnRuntimeState,
    control_rx: Option<&mut mpsc::Receiver<crate::turn_control::TurnControl>>,
) -> bool {
    use crate::turn_control::{SteerMode, TurnControl};
    let mut steered_prompts: Vec<String> = Vec::new();
    let mut steer_mode = flm_agent::prompts::SteerMode::AfterCurrentTool;
    if let Some(rx) = control_rx {
        while let Ok(ctrl) = rx.try_recv() {
            if let TurnControl::Steer { mode, text } = ctrl
                && matches!(mode, SteerMode::AfterCurrentTool | SteerMode::Interrupt)
            {
                if mode == SteerMode::Interrupt {
                    steer_mode = flm_agent::prompts::SteerMode::Interrupt;
                }
                steered_prompts.push(text.to_string());
            }
        }
    }
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| match u64::try_from(d.as_millis()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });
    if let Some(r_id) = ctx.run_id {
        for msg in ctx.app.execution_context.inbox.drain_p0_steering_messages(
            r_id.as_str(),
            ctx.turn_id.as_str(),
            now_ms,
        ) {
            if let flm_agent::inbox::AgentInboxMessage::PeerAgentMessage { mode, content, .. } = msg
            {
                steer_mode = mode.into();
                steered_prompts.push(content);
            }
        }
    }
    for msg in ctx.app.execution_context.inbox.drain_p0_steering_messages(
        ctx.conv_id.as_str(),
        ctx.turn_id.as_str(),
        now_ms,
    ) {
        if let flm_agent::inbox::AgentInboxMessage::PeerAgentMessage { mode, content, .. } = msg {
            steer_mode = mode.into();
            steered_prompts.push(content);
        }
    }
    if steered_prompts.is_empty() {
        return false;
    }
    let combined = steered_prompts.join("\n");
    let envelope = flm_agent::prompts::render_user_steer_envelope(steer_mode, &combined);
    if let Err(err) = state
        .tree
        .append_user_message(envelope.trim().to_owned(), Vec::new())
    {
        tracing::warn!("failed to append <user_steer> envelope at step boundary: {err}");
    } else if let Err(err) = state.tree.append_assistant_placeholder(None) {
        tracing::warn!(
            "failed to append assistant placeholder after step boundary <user_steer>: {err}"
        );
    }
    true
}

/// Emits an error event recording tool denial in the conversation events.
pub async fn dispatch_tool_denied(
    ctx: &crate::turn_exec::TurnContext<'_>,
    state: &mut crate::turn_exec::TurnRuntimeState,
    tool_name: crate::types::ToolName,
) {
    let err_ev = ChatEvent::Error(crate::error::ChatError::ToolDenied { tool: tool_name });
    send_and_record(
        &err_ev,
        ctx.conv_id,
        ctx.turn_id,
        ctx.stream_tx,
        &mut state.metrics.recorded_events,
    )
    .await;
}

/// Forwards `AgentInboxMessage::AsyncToolCompleted` entries from a drained inbox batch onto
/// `stream_tx` as [`ChatEvent::ToolResult`] frames without failing the turn (`L81.G`).
pub(crate) async fn forward_drained_inbox_completions(
    items: &[flm_agent::CompactedInboxItem],
    conv_id: &ConversationId,
    turn_id: &TurnId,
    stream_tx: &mpsc::Sender<ChatEvent>,
    recorded_events: &mut Vec<ChatEventRecord>,
) {
    for item in items {
        if let flm_agent::inbox::AgentInboxMessage::AsyncToolCompleted {
            task_id,
            tool_name,
            is_error,
            output_text,
            ..
        } = &item.message
        {
            let is_untrusted = crate::names::is_untrusted_async_tool_name(tool_name)
                || flm_agent::hardening::has_injection_delimiters(output_text);
            let preview = if is_untrusted {
                flm_agent::hardening::quarantine_untrusted_tool_output(output_text)
            } else {
                flm_agent::hardening::neutralize_chatml_delimiters(output_text)
            };
            let async_res_ev = ChatEvent::ToolResult {
                id: crate::types::ToolCallId::new(task_id.as_str()),
                ok: !is_error,
                preview,
                duration: std::time::Duration::ZERO,
            };
            send_and_record(&async_res_ev, conv_id, turn_id, stream_tx, recorded_events).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio::sync::mpsc;

    use crate::{
        ConversationTree,
        error::ChatError,
        events::ChatEvent,
        turn_finish::{ActorCommand, persist_and_close_turn},
        types::{ConversationId, PresetId, TurnId},
    };

    const CONV_ID: &str = "conv_persist_fail_01";
    const TURN_ID: &str = "turn_persist_fail_01";
    const SAVE_FAILURE_DETAILS: &str = "simulated redb commit failure";
    const CHANNEL_CAPACITY: usize = 8;

    /// Fake store actor: fails every `SaveConversation`, acknowledges everything else.
    fn spawn_failing_store_actor(
        mut rx: mpsc::Receiver<ActorCommand>,
    ) -> tokio::task::JoinHandle<()> {
        crate::ownership::spawn_managed(crate::ownership::AsyncTaskKind::Daemon, async move {
            while let Some(cmd) = rx.recv().await {
                match cmd {
                    ActorCommand::SaveConversation { reply, .. } => reply
                        .send(Err(ChatError::Store {
                            details: SAVE_FAILURE_DETAILS.to_owned(),
                        }))
                        .expect("save reply receiver alive"),
                    ActorCommand::DeleteCheckpoint { reply, .. } => {
                        reply.send(Ok(())).expect("delete reply receiver alive");
                    }
                    ActorCommand::GetSessionState { reply } => {
                        reply.send(Ok(None)).expect("session reply receiver alive");
                    }
                    _ => panic!("unexpected actor command during turn finalisation"),
                }
            }
        })
    }

    #[tokio::test]
    async fn failed_save_commit_emits_error_event_on_turn_stream() {
        let (actor_tx, actor_rx) = mpsc::channel(CHANNEL_CAPACITY);
        let actor = spawn_failing_store_actor(actor_rx);
        let (stream_tx, mut stream_rx) = mpsc::channel(CHANNEL_CAPACITY);

        let conv_id = ConversationId::new(CONV_ID);
        let tree = ConversationTree::new(conv_id.clone(), PresetId::assistant());
        persist_and_close_turn(
            &actor_tx,
            &stream_tx,
            conv_id,
            tree,
            Vec::new(),
            TurnId::new(TURN_ID),
        )
        .await;
        drop(stream_tx);
        drop(actor_tx);

        let event = stream_rx.recv().await;
        match event {
            Some(ChatEvent::Error(ChatError::Store { details })) => {
                assert_eq!(details, SAVE_FAILURE_DETAILS);
            }
            other => panic!("expected ChatEvent::Error(Store) after failed save, got {other:?}"),
        }
        assert!(
            stream_rx.recv().await.is_none(),
            "exactly one error event expected"
        );
        actor.await.expect("fake store actor exits cleanly");
    }
}
