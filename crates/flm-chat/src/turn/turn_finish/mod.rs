//! Turn finalisation: releases turn bookkeeping and persists the conversation through the
//! store actor, surfacing a failed commit to the turn stream instead of dropping it.

use tokio::sync::{mpsc, oneshot};

use crate::{
    app::ChatAppInner,
    events::{ChatEvent, ChatEventRecord},
    run::RunId,
    store_actor::ActorCommand,
    tree::ConversationTree,
    types::{ConversationId, TurnId},
};

const ERR_EMPTY_MODEL_RESPONSE: &str = "Model returned an empty response (0 tokens generated).";

/// Commits partial assistant text and reasoning from a [`flm_agent::DurableGenerationCheckpoint`]
/// into `tree`'s assistant node and updates its [`crate::types::TurnExecutionStatus`] (`L171.D.1`).
pub(crate) fn apply_checkpoint_to_tree(
    tree: &mut ConversationTree,
    checkpoint: &flm_agent::DurableGenerationCheckpoint,
    status: crate::types::TurnExecutionStatus,
) -> bool {
    let Some(msg_id) = tree.cursor.clone() else {
        return false;
    };
    let Some(node) = tree.nodes.get_mut(&msg_id) else {
        return false;
    };
    if node.message.role != flm_agent::Role::Assistant {
        return false;
    }
    let mut changed = false;
    if !checkpoint.partial_thinking_text.is_empty() {
        let existing_reasoning_len: usize = node
            .message
            .content
            .iter()
            .filter_map(|p| match p {
                flm_agent::ContentPart::Reasoning(r) => Some(r.len()),
                _ => None,
            })
            .sum();
        if existing_reasoning_len < checkpoint.partial_thinking_text.len() {
            node.message
                .content
                .retain(|p| !matches!(p, flm_agent::ContentPart::Reasoning(_)));
            node.message.content.insert(
                0,
                flm_agent::ContentPart::Reasoning(checkpoint.partial_thinking_text.clone()),
            );
            changed = true;
        }
    }
    if !checkpoint.partial_assistant_text.is_empty()
        && node.content_text().len() < checkpoint.partial_assistant_text.len()
    {
        node.message
            .content
            .retain(|p| !matches!(p, flm_agent::ContentPart::Text(_)));
        node.message.content.push(flm_agent::ContentPart::Text(
            checkpoint.partial_assistant_text.clone(),
        ));
        let tok_count = checkpoint.committed_token_count;
        node.message.meta.assistant_raw = Some(flm_agent::AssistantRaw::new(
            checkpoint.partial_assistant_text.clone(),
            tok_count,
        ));
        changed = true;
    }
    if (node.execution_status.is_none()
        || node.execution_status == Some(crate::types::TurnExecutionStatus::Streaming)
        || status == crate::types::TurnExecutionStatus::StoppedByUser)
        && node.execution_status != Some(status)
    {
        node.execution_status = Some(status);
        changed = true;
    }
    changed
}

/// Salvages any remaining [`flm_agent::DurableGenerationCheckpoint`] for `turn_id`
/// into its [`ConversationTree`] as [`crate::types::TurnExecutionStatus::StoppedByUser`] (`L171.D.1`).
pub(crate) async fn salvage_checkpoint_if_remaining(app: &ChatAppInner, turn_id: &TurnId) {
    let (cp_tx, cp_rx) = oneshot::channel();
    if let Err(err) = app
        .actor_tx
        .send(ActorCommand::GetCheckpoint {
            turn_id: turn_id.as_str().to_owned(),
            reply: cp_tx,
        })
        .await
    {
        tracing::trace!(turn = %turn_id, error = %err, "actor_tx closed on GetCheckpoint");
        return;
    }
    let Ok(Ok(Some(checkpoint))) = cp_rx.await else {
        return;
    };
    let conv_id = ConversationId::new(checkpoint.trajectory_id.clone());
    let (get_tx, get_rx) = oneshot::channel();
    if let Err(err) = app
        .actor_tx
        .send(ActorCommand::GetConversation {
            id: conv_id.clone(),
            reply: get_tx,
        })
        .await
    {
        tracing::trace!(conv = %conv_id, error = %err, "actor_tx closed on GetConversation");
        return;
    }
    let Ok(Ok(mut tree)) = get_rx.await else {
        return;
    };
    let updated = apply_checkpoint_to_tree(
        &mut tree,
        &checkpoint,
        crate::types::TurnExecutionStatus::StoppedByUser,
    );
    if updated {
        let (save_tx, save_rx) = oneshot::channel();
        if let Err(err) = app
            .actor_tx
            .send(ActorCommand::SaveConversation {
                id: conv_id,
                tree: Box::new(tree),
                events: Vec::new(),
                reply: save_tx,
            })
            .await
        {
            tracing::trace!(turn = %turn_id, error = %err, "actor_tx closed on SaveConversation");
        } else {
            match save_rx.await {
                Ok(Ok(())) => {
                    delete_checkpoint(&app.actor_tx, turn_id).await;
                    clear_in_flight_marker(&app.actor_tx, turn_id).await;
                }
                Ok(Err(err)) => {
                    tracing::debug!(turn = %turn_id, error = %err, "failed saving salvaged checkpoint");
                }
                Err(err) => {
                    tracing::trace!(turn = %turn_id, error = %err, "save_rx dropped on salvage");
                }
            }
        }
    }
}

/// Finalizes the turn by releasing its bookkeeping, persisting the tree and event log, deleting
/// the durable checkpoint, and clearing the in-flight session marker.
pub async fn finish_turn(
    app: &ChatAppInner,
    conv_id: ConversationId,
    mut tree: ConversationTree,
    events: Vec<ChatEventRecord>,
    turn_id: TurnId,
    run_id: Option<&RunId>,
    stream_tx: &mpsc::Sender<ChatEvent>,
) {
    if let Some(last_rec) = events.last() {
        tree.last_applied_event_id = Some(last_rec.id.clone());
    }

    if let Some(guard) = app.workspace_vcs.read().await.as_ref() {
        let lineage = guard.current_lineage();
        if let Some(cursor_id) = &tree.cursor
            && let Some(node) = tree.nodes.get_mut(cursor_id)
        {
            node.message.meta.jj_change_id = Some(lineage.jj_change_id.0);
            node.message.meta.jj_commit_id = Some(lineage.jj_commit_id.0);
            node.message.meta.jj_op_id = Some(lineage.jj_op_id.0);
        }
    }

    let was_cancelled = events.iter().any(|rec| {
        matches!(
            rec.event,
            ChatEvent::Done {
                reason: crate::types::FinishReason::Cancelled,
                ..
            }
        )
    });

    let run_mode = if let Some(r_id) = run_id
        && let Some(snap) = app.run_registry.get_snapshot(r_id).await
    {
        snap.spec.mode
    } else {
        app.effective_session_mode(&conv_id)
    };
    let is_ephemeral = app.is_session_ephemeral(&conv_id, run_mode);

    if !is_ephemeral {
        let (cp_tx, cp_rx) = oneshot::channel();
        if let Err(err) = app
            .actor_tx
            .send(ActorCommand::GetCheckpoint {
                turn_id: turn_id.as_str().to_owned(),
                reply: cp_tx,
            })
            .await
        {
            tracing::trace!(turn = %turn_id, error = %err, "actor_tx closed on finish_turn GetCheckpoint");
        } else {
            match cp_rx.await {
                Ok(Ok(Some(checkpoint))) => {
                    let status = if was_cancelled {
                        crate::types::TurnExecutionStatus::StoppedByUser
                    } else {
                        crate::types::TurnExecutionStatus::Completed
                    };
                    let applied = apply_checkpoint_to_tree(&mut tree, &checkpoint, status);
                    tracing::trace!(?applied, "applied durable checkpoint to tree");
                }
                Ok(Ok(None)) => {}
                Ok(Err(err)) => {
                    tracing::debug!(turn = %turn_id, error = %err, "failed reading checkpoint on finish_turn");
                }
                Err(err) => {
                    tracing::trace!(turn = %turn_id, error = %err, "cp_rx dropped on finish_turn");
                }
            }
        }
    }

    if let Some(cursor_id) = &tree.cursor
        && let Some(node) = tree.nodes.get_mut(cursor_id)
        && node.message.role == flm_agent::Role::Assistant
    {
        let mut reconstructed = String::new();
        for rec in &events {
            if let ChatEvent::Delta { text } = &rec.event {
                reconstructed.push_str(text);
            }
        }
        if !reconstructed.is_empty() {
            if node.content_text().len() < reconstructed.len() {
                node.message
                    .content
                    .retain(|p| !matches!(p, flm_agent::ContentPart::Text(_)));
                node.message
                    .content
                    .push(flm_agent::ContentPart::Text(reconstructed.clone()));
            }
            if node.message.meta.assistant_raw.is_none() {
                let tok_count = node
                    .message
                    .meta
                    .token_count
                    .map_or(0, |c| c.get() as usize);
                node.message.meta.assistant_raw =
                    Some(flm_agent::AssistantRaw::new(reconstructed, tok_count));
            }
        }
        if was_cancelled {
            node.execution_status = Some(crate::types::TurnExecutionStatus::StoppedByUser);
        }
    }

    if is_ephemeral {
        if let Some(latest_ram) = app.load_ephemeral_tree(&conv_id) {
            let mut merged = crate::db_recovery::merge_conversation_trees(&tree, &latest_ram);
            if tree.cursor.is_some() {
                merged.cursor.clone_from(&tree.cursor);
            }
            merged
                .active_branch_override
                .clone_from(&tree.active_branch_override);
            if let Some(ref cid) = tree.cursor
                && let Some(cursor_node) = tree.nodes.get(cid)
                && let Some(merged_node) = merged.nodes.get_mut(cid)
            {
                merged_node.execution_status = cursor_node.execution_status;
                if !cursor_node.message.content.is_empty() {
                    merged_node.message.clone_from(&cursor_node.message);
                }
            }
            tree = merged;
        }
        app.runtime_persistence
            .sync_tree_metadata_on_save(&mut tree);
        app.save_ephemeral_tree(&conv_id, tree);
    } else {
        let (get_tx, get_rx) = oneshot::channel();
        if let Err(err) = app
            .actor_tx
            .send(ActorCommand::GetConversation {
                id: conv_id.clone(),
                reply: get_tx,
            })
            .await
        {
            tracing::trace!(conv = %conv_id, error = %err, "actor_tx closed on finish_turn GetConversation");
        } else {
            match get_rx.await {
                Ok(Ok(latest_stored)) => {
                    let mut merged =
                        crate::db_recovery::merge_conversation_trees(&tree, &latest_stored);
                    if tree.cursor.is_some() {
                        merged.cursor.clone_from(&tree.cursor);
                    }
                    merged
                        .active_branch_override
                        .clone_from(&tree.active_branch_override);
                    if tree.last_applied_event_id.is_some() {
                        merged
                            .last_applied_event_id
                            .clone_from(&tree.last_applied_event_id);
                    }
                    if let Some(ref cid) = tree.cursor
                        && let Some(cursor_node) = tree.nodes.get(cid)
                        && let Some(merged_node) = merged.nodes.get_mut(cid)
                    {
                        merged_node.execution_status = cursor_node.execution_status;
                        if !cursor_node.message.content.is_empty() {
                            merged_node.message.clone_from(&cursor_node.message);
                        }
                    }
                    tree = merged;
                }
                Ok(Err(err)) => {
                    tracing::debug!(conv = %conv_id, error = %err, "failed loading latest conversation on finish_turn");
                }
                Err(err) => {
                    tracing::trace!(conv = %conv_id, error = %err, "get_rx dropped on finish_turn");
                }
            }
        }

        persist_and_close_turn(
            &app.actor_tx,
            stream_tx,
            conv_id,
            tree,
            events,
            turn_id.clone(),
        )
        .await;
    }

    let removed_turn = app.active_turns.lock().await.remove(&turn_id);
    if let Some(task_handle) = removed_turn {
        task_handle.detach();
    } else {
        tracing::trace!("active turn had already been removed");
    }
    let was_pre_paused = app.pre_paused_turns.lock().await.remove(&turn_id);
    let was_paused = app.paused_turns.lock().await.remove(&turn_id).is_some();
    tracing::trace!(
        was_pre_paused,
        was_paused,
        "cleaned up turn pause state on finish"
    );

    if let Some(r_id) = run_id {
        app.active_runs.lock().await.remove(r_id);
        if let Some(snap) = app.run_registry.get_snapshot(r_id).await
            && snap.status.is_in_flight()
        {
            app.run_registry
                .update_status(r_id, crate::run::RunStatus::Stopped)
                .await;
        }
    }
    app.terminal_hub.unregister_event_listener(stream_tx);
}

/// Persists the finished turn and clears its durable markers via the store actor.
///
/// A failed `SaveConversation` commit is logged at error level and emitted on `stream_tx`
/// as [`ChatEvent::Error`] so the client learns the turn was not persisted.
pub(crate) async fn persist_and_close_turn(
    actor_tx: &mpsc::Sender<ActorCommand>,
    stream_tx: &mpsc::Sender<ChatEvent>,
    conv_id: ConversationId,
    tree: ConversationTree,
    events: Vec<ChatEventRecord>,
    turn_id: TurnId,
) {
    let saved = save_conversation(actor_tx, stream_tx, conv_id, tree, events).await;
    if saved {
        delete_checkpoint(actor_tx, &turn_id).await;
        clear_in_flight_marker(actor_tx, &turn_id).await;
    } else {
        tracing::error!(
            turn_id = %turn_id,
            "retaining recovery checkpoint and in-flight marker due to persistence failure"
        );
    }
}

async fn save_conversation(
    actor_tx: &mpsc::Sender<ActorCommand>,
    stream_tx: &mpsc::Sender<ChatEvent>,
    conv_id: ConversationId,
    tree: ConversationTree,
    events: Vec<ChatEventRecord>,
) -> bool {
    let conv_for_log = conv_id.clone();
    let (reply, rx) = oneshot::channel();
    let send_res = actor_tx
        .send(ActorCommand::SaveConversation {
            id: conv_id,
            tree: Box::new(tree),
            events,
            reply,
        })
        .await;

    match send_res {
        Ok(()) => match rx.await {
            Ok(Ok(())) => true,
            Ok(Err(err)) => {
                tracing::error!(
                    conversation = %conv_for_log,
                    "failed to persist conversation at turn end: {err}"
                );
                if let Err(send_err) = stream_tx.send(ChatEvent::Error(err)).await {
                    tracing::trace!("turn subscriber dropped receiver: {send_err}");
                }
                false
            }
            Err(recv_err) => {
                tracing::warn!("save conversation acknowledgement dropped: {recv_err}");
                false
            }
        },
        Err(e) => {
            tracing::warn!("failed sending SaveConversation command to store actor: {e}");
            false
        }
    }
}

async fn delete_checkpoint(actor_tx: &mpsc::Sender<ActorCommand>, turn_id: &TurnId) {
    let (del_tx, del_rx) = oneshot::channel();
    match actor_tx
        .send(ActorCommand::DeleteCheckpoint {
            turn_id: turn_id.as_str().to_owned(),
            reply: del_tx,
        })
        .await
    {
        Ok(()) => match del_rx.await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                tracing::warn!("failed to delete checkpoint for turn '{turn_id}': {err}");
            }
            Err(e) => {
                tracing::trace!("delete checkpoint acknowledgement dropped: {e}");
            }
        },
        Err(err) => {
            tracing::warn!("failed to send DeleteCheckpoint command: {err}");
        }
    }
}

async fn clear_in_flight_marker(actor_tx: &mpsc::Sender<ActorCommand>, turn_id: &TurnId) {
    let (state_tx, state_rx) = oneshot::channel();
    match actor_tx
        .send(ActorCommand::GetSessionState { reply: state_tx })
        .await
    {
        Ok(()) => match state_rx.await {
            Ok(Ok(Some(mut session))) => {
                if session.remove_in_flight(turn_id) {
                    let (put_tx, put_rx) = oneshot::channel();
                    match actor_tx
                        .send(ActorCommand::PutSessionState {
                            state: Box::new(session),
                            reply: put_tx,
                        })
                        .await
                    {
                        Ok(()) => match put_rx.await {
                            Ok(Ok(())) => {}
                            Ok(Err(err)) => {
                                tracing::warn!("failed to update session state: {err}");
                            }
                            Err(e) => {
                                tracing::trace!("put session state acknowledgement dropped: {e}");
                            }
                        },
                        Err(err) => {
                            tracing::warn!("failed to send PutSessionState command: {err}");
                        }
                    }
                }
            }
            Ok(Ok(None)) => {}
            Ok(Err(err)) => {
                tracing::warn!("failed to retrieve session state: {err}");
            }
            Err(e) => {
                tracing::trace!("get session state acknowledgement dropped: {e}");
            }
        },
        Err(err) => {
            tracing::warn!("failed to send GetSessionState command: {err}");
        }
    }
}

pub(crate) fn compute_turn_results(
    metrics: &crate::turn_exec::TurnGenState,
    elapsed: std::time::Duration,
) -> (
    crate::types::FinishReason,
    crate::types::Usage,
    crate::types::TurnStats,
) {
    use crate::types::{FinishReason, TurnStats, Usage};
    let (ttft_ms, decode_tok_s, total_duration_ms) = if let Some(t) = metrics.direct_reply_timings {
        (
            t.ttft_ms.max(0.001),
            t.decode_tok_s,
            t.total_duration_ms.max(elapsed.as_secs_f32() * 1000.0),
        )
    } else {
        let ttft_duration = metrics
            .first_token_time
            .map_or(elapsed, |t| t.duration_since(metrics.turn_start_time));
        let raw_ttft_ms = ttft_duration.as_secs_f32() * 1000.0;
        let computed_ttft_ms = if metrics.generated_tokens > 0 {
            raw_ttft_ms.max(0.001)
        } else {
            raw_ttft_ms
        };
        let post_first_token_s = elapsed.saturating_sub(ttft_duration).as_secs_f32();
        let decode_duration_s = if post_first_token_s > 0.0 {
            post_first_token_s
        } else {
            elapsed.as_secs_f32()
        };
        let gen_f32 = match u16::try_from(metrics.generated_tokens) {
            Ok(toks) => f32::from(toks),
            Err(err) => {
                tracing::warn!("generated tokens exceeded u16::MAX: {err}");
                f32::from(u16::MAX)
            }
        };
        // Untimed `direct_reply` shortcuts were emitted whole with no measured decode phase.
        let computed_tok_s = if metrics.served_by_direct_reply {
            0.0
        } else if decode_duration_s > 0.0 {
            gen_f32 / decode_duration_s
        } else if gen_f32 > 0.0 {
            gen_f32 * 1000.0
        } else {
            0.0
        };
        (
            computed_ttft_ms,
            computed_tok_s,
            elapsed.as_secs_f32() * 1000.0,
        )
    };

    let finish_reason = if metrics.cancelled {
        FinishReason::Cancelled
    } else if metrics.step_limit_reached {
        FinishReason::Length
    } else {
        FinishReason::Stop
    };

    let usage = Usage {
        prompt_tokens: metrics.prompt_tokens,
        completion_tokens: metrics.generated_tokens,
        total_tokens: metrics
            .prompt_tokens
            .saturating_add(metrics.generated_tokens),
    };

    let turn_stats = TurnStats {
        ttft_ms,
        decode_tok_s,
        total_duration_ms,
        tool_call_count: metrics.tool_invocations,
        tokens_generated: metrics.generated_tokens,
        prompt_tokens: metrics.prompt_tokens,
    };

    (finish_reason, usage, turn_stats)
}

pub(super) async fn extract_and_emit_instant_title(
    ctx: &crate::turn_exec::TurnContext<'_>,
    runtime: &mut crate::turn_exec::TurnRuntimeState,
    is_empty_uncancelled: bool,
) -> Option<String> {
    use flm_agent::Role;

    use crate::title_gen::should_generate_title;

    if runtime.metrics.cancelled || is_empty_uncancelled || !should_generate_title(&runtime.tree) {
        return None;
    }
    let messages = runtime.tree.active_messages();
    let user_text = messages
        .iter()
        .find(|m| m.role == Role::User)
        .map_or_else(String::new, |m| {
            m.content
                .iter()
                .filter_map(|p| match p {
                    flm_agent::ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(" ")
        });
    if let Some(instant_title) = crate::title_gen::sanitize_title(&user_text) {
        runtime.tree.title.clone_from(&instant_title);
        let title_ev = ChatEvent::Title {
            text: instant_title,
        };
        send_and_record(
            &title_ev,
            ctx.conv_id,
            ctx.turn_id,
            ctx.stream_tx,
            &mut runtime.metrics.recorded_events,
        )
        .await;
    }
    if ctx.app.config.auto_title && !user_text.trim().is_empty() {
        Some(user_text)
    } else {
        None
    }
}

pub(super) async fn evaluate_and_enqueue_session_goal(
    ctx: &crate::turn_exec::TurnContext<'_>,
    runtime: &crate::turn_exec::TurnRuntimeState,
    total_tokens: u64,
) {
    use std::sync::Arc;

    if let Some(goal_action) = crate::goal_loop::evaluate_session_goal_for_app_turn(
        ctx.app,
        ctx.conv_id,
        &runtime.tree,
        runtime.metrics.cancelled,
        total_tokens,
    )
    .await
    {
        tracing::debug!(
            ?goal_action,
            "evaluated session /goal stop-hook at turn end"
        );
        if let crate::goal_loop::GoalTurnEndAction::ContinueNextTurn {
            feedback_prompt, ..
        } = goal_action
        {
            let item = crate::queue::QueuedMessageItem::next_turn(feedback_prompt, Vec::new());
            let app_handle = crate::app::ChatApp {
                inner: Arc::clone(ctx.app),
            };
            if let Err(err) = app_handle.queue_message(ctx.conv_id.clone(), item).await {
                tracing::warn!("failed to enqueue /goal continuation prompt: {err}");
            }
        }
    }
}

mod finalize;
pub use finalize::*;
