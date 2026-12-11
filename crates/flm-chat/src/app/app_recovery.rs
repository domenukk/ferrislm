//! Cold-start recovery of durable controls, pending approvals, timers, and graceful shutdown (`Track L75.B.3`, `L80.B.3`, `L80.I.3`).

use std::sync::Arc;

use crate::{
    error::ChatError,
    events::ChatEvent,
    types::{FinishReason, TurnStats, Usage},
};

/// Recovers pending approvals (re-emitting valid ones or expiring stale ones) and restores
/// queued turns into in-memory queue controllers on mount (`L75.B.3`).
///
/// # Errors
/// Returns [`ChatError`] if loading pending approvals or queued turns from the redb ledger fails.
pub async fn recover_durable_controls_on_mount(app: &crate::app::ChatApp) -> Result<(), ChatError> {
    let redb_store = &app.inner.runtime_persistence.redb_store;
    let pending = redb_store.load_pending_approvals().await?;
    let now_ms = crate::types::current_timestamp_secs().saturating_mul(1000);
    for record in pending {
        if record.is_expired(now_ms) {
            expire_restored_approval_on_mount(app, &record).await;
        } else {
            restore_live_approval_on_mount(app, record).await;
        }
    }

    let queued_records = redb_store.load_all_queued_turns().await?;
    if !queued_records.is_empty() {
        let mut queues = app.inner.queues.lock().await;
        for rec in queued_records {
            let item = crate::queue::QueuedMessageItem {
                queue_id: rec.queue_id,
                kind: crate::queue::QueueItemKind::NextTurn,
                prompt_text: rec.prompt_text,
                attachment_ids: rec.attachment_ids,
                created_at_ms: match i64::try_from(rec.enqueued_at_ms).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            };
            queues
                .entry(rec.conversation_id.clone())
                .or_insert_with(|| crate::queue::TurnQueueController::new(rec.conversation_id))
                .enqueue(item);
        }
    }

    match app.get_session_state().await {
        Ok(Some(session)) => {
            for turn_ref in session.all_in_flight_turns() {
                match app.get_checkpoint(turn_ref.turn_id.as_str()).await {
                    Ok(Some(cp))
                        if !cp.partial_assistant_text.is_empty()
                            || !cp.partial_thinking_text.is_empty() =>
                    {
                        match app.get_conversation(&turn_ref.conv_id).await {
                            Ok(mut tree) => {
                                if crate::turn_finish::apply_checkpoint_to_tree(
                                    &mut tree,
                                    &cp,
                                    crate::types::TurnExecutionStatus::Streaming,
                                ) && let Err(err) =
                                    app.save_conversation(&turn_ref.conv_id, tree).await
                                {
                                    tracing::debug!(
                                        conv = %turn_ref.conv_id,
                                        error = %err,
                                        "failed saving checkpoint partial text on mount"
                                    );
                                }
                            }
                            Err(err) => {
                                tracing::debug!(
                                    conv = %turn_ref.conv_id,
                                    error = %err,
                                    "failed loading conversation for checkpoint on mount"
                                );
                            }
                        }
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::debug!(
                            turn = %turn_ref.turn_id,
                            error = %err,
                            "failed loading checkpoint on mount"
                        );
                    }
                }
            }
        }
        Ok(None) => {}
        Err(err) => {
            tracing::debug!(error = %err, "failed reading session state on mount");
        }
    }
    Ok(())
}

async fn expire_restored_approval_on_mount(
    app: &crate::app::ChatApp,
    record: &crate::durable_control::PendingApprovalRecord,
) {
    let redb_store = &app.inner.runtime_persistence.redb_store;
    if let Err(err) = redb_store
        .delete_pending_approval(&record.approval_id)
        .await
    {
        tracing::warn!(error = %err, approval_id = %record.approval_id, "failed deleting expired pending approval");
    }
    let approval_id = crate::types::ApprovalId::new(record.approval_id.clone());
    let result_ev = ChatEvent::ToolResult {
        id: record.tool_call_id.clone(),
        ok: false,
        preview: crate::durable_control::OBSERVATION_DENIED_EXPIRED.to_owned(),
        duration: std::time::Duration::ZERO,
    };
    match app.get_conversation(&record.conversation_id).await {
        Ok(mut tree) => {
            if let Err(e) = tree.apply_event_to_active_message(&result_ev) {
                tracing::warn!("failed applying expired tool result event to tree: {e}");
            }
            if let Err(e) = app.save_conversation(&record.conversation_id, tree).await {
                tracing::warn!("failed saving conversation after expired tool result: {e}");
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, conv = %record.conversation_id, "conversation not found when applying expired approval result");
        }
    }
    if let Err(err) = app.inner.event_tx.send(result_ev) {
        tracing::debug!(error = %err, "no active listeners for expired approval tool result");
    }
    if let Err(err) = app
        .inner
        .event_tx
        .send(ChatEvent::ApprovalWithdrawn { id: approval_id })
    {
        tracing::debug!(error = %err, "no active listeners for expired approval withdrawal");
    }
}

async fn restore_live_approval_on_mount(
    app: &crate::app::ChatApp,
    record: crate::durable_control::PendingApprovalRecord,
) {
    let approval_id = crate::types::ApprovalId::new(record.approval_id.clone());
    let (tx, rx) = tokio::sync::oneshot::channel();
    app.inner.pending_approvals.lock().await.insert(
        approval_id.clone(),
        crate::turn_control::PendingApproval {
            turn_id: record.turn_id.clone(),
            tx,
        },
    );
    let appr_ev = ChatEvent::ApprovalRequest {
        id: approval_id,
        tool: record.tool_name.clone(),
        args: record.arguments.clone(),
        permission: record.permission,
        config_preview: record.config_preview.clone(),
    };
    if let Err(err) = app.inner.event_tx.send(appr_ev) {
        tracing::debug!(error = %err, "no active listeners for restored approval request");
    }

    let app_clone = app.clone();
    crate::ownership::spawn_background_owned(
        None,
        crate::ownership::AsyncTaskKind::Turn,
        handle_restored_approval_decision(app_clone, record, rx),
    );
}

async fn handle_restored_approval_decision(
    app_clone: crate::app::ChatApp,
    rec: crate::durable_control::PendingApprovalRecord,
    rx: tokio::sync::oneshot::Receiver<crate::types::ApprovalDecision>,
) {
    let decision: crate::types::ApprovalDecision = match rx.await {
        Ok(d) => d,
        Err(err) => {
            tracing::debug!(error = %err, "restored approval channel closed without decision");
            return;
        }
    };
    if decision.is_allowed() {
        execute_restored_allowed_approval(&app_clone, &rec, decision).await;
    } else {
        record_restored_denied_approval(&app_clone, rec).await;
    }
}

async fn execute_restored_allowed_approval(
    app_clone: &crate::app::ChatApp,
    rec: &crate::durable_control::PendingApprovalRecord,
    decision: crate::types::ApprovalDecision,
) {
    if decision == crate::types::ApprovalDecision::AllowConversation {
        let mut policy = app_clone.inner.policy.write().await;
        if rec.permission == flm_agent::Permission::Dangerous {
            let inserted = policy.grant_session_explicit(
                rec.conversation_id.clone(),
                rec.tool_name.clone(),
                rec.permission,
            );
            tracing::debug!(
                inserted,
                "granted session-explicit dangerous permission on restored approval"
            );
        } else if let Err(err) = policy.grant_for_conversation(
            rec.conversation_id.clone(),
            rec.tool_name.clone(),
            rec.permission,
        ) {
            tracing::warn!("failed granting conversation permission on restored approval: {err}");
        }
    }
    let start_t = std::time::Instant::now();
    let tools = app_clone.inner.tools_for_conversation(&rec.conversation_id);
    let (ok, preview) = if let Some(tool) = tools.get(&rec.tool_name) {
        let workspace = tools.workspace_context().map_or_else(
            || Arc::new(flm_agent::WorkspaceContext::default()),
            |shared| Arc::new(shared.snapshot()),
        );
        let (tool_ctx, _stream_rx) =
            flm_agent::ToolCtx::with_channel(flm_agent::CancellationToken::new(), workspace);
        let tool_ctx = tool_ctx
            .with_run_id(rec.conversation_id.as_str().to_owned())
            .with_tool_call_id(rec.tool_call_id.as_str().to_owned());
        let raw_res = flm_agent::with_tool_ctx(tool_ctx, tool.execute(&rec.arguments)).await;
        let outcome = flm_agent::ToolOutcome::from_tool_result(raw_res);
        crate::ownership::format_tool_outcome_preview(&rec.tool_name, &outcome)
    } else {
        (
            false,
            format!("tool '{}' not found in registry", rec.tool_name),
        )
    };
    let result_ev = ChatEvent::ToolResult {
        id: rec.tool_call_id.clone(),
        ok,
        preview,
        duration: start_t.elapsed(),
    };
    let mut tree = match app_clone.get_conversation(&rec.conversation_id).await {
        Ok(t) => t,
        Err(err) => {
            tracing::warn!("failed loading conversation for restored approval execution: {err}");
            return;
        }
    };
    if let Err(e) = tree.apply_event_to_active_message(&result_ev) {
        tracing::warn!("failed applying tool result to active message: {e}");
    }
    if let Err(e) = app_clone
        .save_conversation(&rec.conversation_id, tree.clone())
        .await
    {
        tracing::warn!("failed saving conversation after tool result: {e}");
    }
    if let Err(err) = app_clone.inner.event_tx.send(result_ev) {
        tracing::debug!(error = %err, "no active listeners for tool result event");
    }

    stream_restored_approval_continuation(app_clone, rec, tree).await;
}

async fn stream_restored_approval_continuation(
    app_clone: &crate::app::ChatApp,
    rec: &crate::durable_control::PendingApprovalRecord,
    mut tree: crate::tree::ConversationTree,
) {
    tracing::trace!("Resuming turn continuation after approval");
    let req = crate::turn_prompt::prepare_turn_request(
        &app_clone.inner,
        &tree.preset,
        &tree,
        rec.run_id.as_ref(),
    )
    .await;
    match app_clone.backend().generate(req).await {
        Ok(mut handle) => {
            while let Some(tok_ev) = handle.next_event().await {
                match tok_ev {
                    flm_agent::TokenEvent::Content(text) => {
                        let delta = ChatEvent::Delta { text };
                        if let Err(e) = tree.apply_event_to_active_message(&delta) {
                            tracing::warn!("failed applying delta: {e}");
                        }
                        if let Err(err) = app_clone.inner.event_tx.send(delta) {
                            tracing::debug!(error = %err, "no listeners for delta");
                        }
                    }
                    flm_agent::TokenEvent::Reasoning(text) => {
                        let r = ChatEvent::Reasoning { text };
                        if let Err(e) = tree.apply_event_to_active_message(&r) {
                            tracing::warn!("failed applying reasoning: {e}");
                        }
                        if let Err(err) = app_clone.inner.event_tx.send(r) {
                            tracing::debug!(error = %err, "no listeners for reasoning");
                        }
                    }
                    flm_agent::TokenEvent::Finish => {
                        break;
                    }
                    _ => {}
                }
            }
            let done_ev = ChatEvent::Done {
                reason: FinishReason::Stop,
                usage: Usage::default(),
                stats: TurnStats::default(),
            };
            if let Err(e) = tree.apply_event_to_active_message(&done_ev) {
                tracing::warn!("failed applying done event: {e}");
            }
            if let Err(e) = app_clone
                .save_conversation(&rec.conversation_id, tree)
                .await
            {
                tracing::warn!("failed saving conversation after done event: {e}");
            }
            if let Err(err) = app_clone.inner.event_tx.send(done_ev) {
                tracing::debug!(error = %err, "no listeners for done event");
            }
        }
        Err(err) => {
            let err_ev = ChatEvent::Error(ChatError::BackendError { details: err });
            if let Err(e) = app_clone.inner.event_tx.send(err_ev) {
                tracing::debug!(error = %e, "no listeners for error event");
            }
        }
    }
}

async fn record_restored_denied_approval(
    app_clone: &crate::app::ChatApp,
    rec: crate::durable_control::PendingApprovalRecord,
) {
    let result_ev = ChatEvent::ToolResult {
        id: rec.tool_call_id.clone(),
        ok: false,
        preview: crate::durable_control::OBSERVATION_DENIED_BY_USER.to_owned(),
        duration: std::time::Duration::ZERO,
    };
    match app_clone.get_conversation(&rec.conversation_id).await {
        Ok(mut tree) => {
            if let Err(e) = tree.apply_event_to_active_message(&result_ev) {
                tracing::warn!("failed applying denied tool result: {e}");
            }
            if let Err(e) = app_clone
                .save_conversation(&rec.conversation_id, tree)
                .await
            {
                tracing::warn!("failed saving conversation after denied tool result: {e}");
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, conv = %rec.conversation_id, "conversation not found when applying denied approval result");
        }
    }
    if let Err(err) = app_clone.inner.event_tx.send(result_ev) {
        tracing::debug!(error = %err, "no listeners for denied tool result");
    }
    let err_ev = ChatEvent::Error(ChatError::ToolDenied {
        tool: rec.tool_name,
    });
    if let Err(err) = app_clone.inner.event_tx.send(err_ev) {
        tracing::debug!(error = %err, "no listeners for tool denied error");
    }
}

/// Gracefully shuts down `app` (`L80.I.3`).
///
/// Stops [`flm_agent::tools::schedule::TimerWheelDriver`], cancels
/// [`flm_agent::ownership::TaskOwnershipTree`], cancels active turns/runs, flushes any
/// [`crate::durable_deltas::GroupCommitBuffer`] state, and persists parked handles and app state.
///
/// # Errors
/// Returns [`ChatError`] if durable ledger or app state snapshot persistence fails.
pub async fn shutdown_chat_app(app: &crate::app::ChatApp) -> Result<(), ChatError> {
    app.inner.timer_driver.stop();
    app.inner.runtime_persistence.ownership_tree.cancel_all();

    {
        let mut runs = app.inner.active_runs.lock().await;
        for (_, mut handle) in runs.drain() {
            handle.cancel();
        }
    }
    {
        let drained_turns: Vec<_> = {
            let mut turns = app.inner.active_turns.lock().await;
            turns.drain().collect()
        };
        for (turn_id, mut handle) in drained_turns {
            handle.token.cancel();
            if let Some(mut task) = handle.take_task()
                && tokio::time::timeout(std::time::Duration::from_millis(500), &mut task)
                    .await
                    .is_err()
            {
                task.abort();
            }
            crate::turn_finish::salvage_checkpoint_if_remaining(&app.inner, &turn_id).await;
        }
    }
    match app.get_session_state().await {
        Ok(Some(mut session)) => {
            let in_flight_refs = session.all_in_flight_turns();
            if !in_flight_refs.is_empty() {
                for turn_ref in in_flight_refs {
                    let was_removed = session.remove_in_flight(&turn_ref.turn_id);
                    tracing::trace!(
                        was_removed,
                        turn = %turn_ref.turn_id,
                        "removed in-flight turn on shutdown"
                    );
                    let checkpoint = match app.get_checkpoint(turn_ref.turn_id.as_str()).await {
                        Ok(cp) => cp,
                        Err(err) => {
                            tracing::debug!(turn = %turn_ref.turn_id, error = %err, "get_checkpoint failed on shutdown");
                            None
                        }
                    };
                    match app.get_conversation(&turn_ref.conv_id).await {
                        Ok(mut tree) => {
                            let mut updated = checkpoint.as_ref().is_some_and(|cp| {
                                crate::turn_finish::apply_checkpoint_to_tree(
                                    &mut tree,
                                    cp,
                                    crate::types::TurnExecutionStatus::StoppedByUser,
                                )
                            });
                            for node in tree.nodes.values_mut() {
                                if node.execution_status
                                    == Some(crate::types::TurnExecutionStatus::Streaming)
                                {
                                    node.execution_status =
                                        Some(crate::types::TurnExecutionStatus::StoppedByUser);
                                    updated = true;
                                }
                            }
                            if updated {
                                match app.save_conversation(&turn_ref.conv_id, tree).await {
                                    Ok(()) => {
                                        if checkpoint.is_some()
                                            && let Err(del_err) = app
                                                .delete_checkpoint(turn_ref.turn_id.as_str())
                                                .await
                                        {
                                            tracing::debug!(turn = %turn_ref.turn_id, error = %del_err, "failed deleting salvaged checkpoint on shutdown");
                                        }
                                    }
                                    Err(err) => {
                                        tracing::warn!(conv = %turn_ref.conv_id, error = %err, "failed saving stopped snapshot on shutdown");
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(conv = %turn_ref.conv_id, error = %err, "failed getting conversation on shutdown");
                        }
                    }
                }
                if let Err(err) = app.put_session_state(&session).await {
                    tracing::warn!(error = %err, "failed persisting cleared in_flight_turns on shutdown");
                }
            }
        }
        Ok(None) => {}
        Err(err) => {
            tracing::warn!(error = %err, "failed getting session state on shutdown");
        }
    }

    let now_ms = crate::scripts::now_unix_ms();
    let snap = app
        .inner
        .execution_context
        .refresh_activity_snapshot(now_ms);
    tracing::trace!(
        tasks = snap.tasks.len(),
        "refreshed activity snapshot during recovery"
    );
    app.commit_durable_ledger()?;
    let saved_app = app.save_app_state_snapshot().await?;
    tracing::trace!(
        saved_at = saved_app.updated_at_ms,
        "saved recovered app state snapshot"
    );
    Ok(())
}

/// Spawns a background task to re-emit durable pending approvals across active sessions (`L80.B.3`).
pub fn reemit_pending_approvals_background(app_inner: &Arc<crate::app::ChatAppInner>) {
    let inner = Arc::clone(app_inner);
    crate::ownership::spawn_background_owned(
        None,
        crate::ownership::AsyncTaskKind::Turn,
        async move {
            let pending_guard = inner.pending_approvals.lock().await;
            if !pending_guard.is_empty() {
                let redb_store = &inner.runtime_persistence.redb_store;
                match redb_store.load_pending_approvals().await {
                    Ok(records) => {
                        let now_ms = crate::types::current_timestamp_secs().saturating_mul(1000);
                        for record in records {
                            let app_id = crate::types::ApprovalId::new(record.approval_id.clone());
                            if !record.is_expired(now_ms) && pending_guard.contains_key(&app_id) {
                                let appr_ev = ChatEvent::ApprovalRequest {
                                    id: app_id,
                                    tool: record.tool_name,
                                    args: record.arguments,
                                    permission: record.permission,
                                    config_preview: record.config_preview,
                                };
                                if let Err(err) = inner.event_tx.send(appr_ev) {
                                    tracing::debug!(error = %err, "no active listeners for re-emitted approval request");
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "failed loading pending approvals during background re-emission");
                    }
                }
            }
        },
    );
}
