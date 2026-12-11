//! Turn queue management operations for `ChatApp`.

use crate::{
    app::ChatApp,
    app_mount::TurnStream,
    attachments::AttachmentStore,
    error::ChatError,
    queue::{QueuedMessageItem, TurnQueueController},
    types::{AttachmentRef, ConversationId, TurnId, UserInput},
};

const INITIAL_POST_TURN_POLL_WINDOW: usize = 5;
const INITIAL_POLL_INTERVAL_MS: u64 = 20;
const DEFERRED_WAKEUP_BACKOFF_MS: u64 = 200;

static ACTIVE_WATCHERS: std::sync::OnceLock<
    std::sync::Mutex<
        std::collections::HashMap<(u64, ConversationId), flm_agent::CancellationToken>,
    >,
> = std::sync::OnceLock::new();

fn replace_active_watcher_token(
    app_id: u64,
    conv_id: &ConversationId,
) -> flm_agent::CancellationToken {
    let map_mutex =
        ACTIVE_WATCHERS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let new_token = flm_agent::CancellationToken::new();
    let mut guard = match map_mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(prev) = guard.insert((app_id, conv_id.clone()), new_token.clone()) {
        prev.cancel();
    }
    drop(guard);
    new_token
}

pub(crate) fn cancel_all_active_watchers_for_app(app_id: u64) {
    let map_mutex =
        ACTIVE_WATCHERS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut guard = match map_mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.retain(|(id, _), token| {
        if *id == app_id {
            token.cancel();
            false
        } else {
            true
        }
    });
}

pub(crate) fn cancel_active_watcher(app_id: u64, conv_id: &ConversationId) {
    let map_mutex =
        ACTIVE_WATCHERS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut guard = match map_mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(token) = guard.remove(&(app_id, conv_id.clone())) {
        token.cancel();
    }
}

fn drain_idle_wakeup_payload(
    inbox: &flm_agent::inbox::AgentInbox,
    mailbox_hub: &flm_agent::mailbox::AgentMailboxHub,
    candidate_keys: &[String],
    allow_user_followup_only: bool,
) -> Option<String> {
    use std::fmt::Write as _;

    let mut combined_summary = String::new();
    for key in candidate_keys {
        if inbox.slot_for_run(key).activity_snapshot().queued_messages > 0 {
            let batch = inbox.drain_messages_bounded(key, "post_turn_wakeup", 0);
            if !batch.items.is_empty() {
                let has_autonomous_trigger = batch
                    .items
                    .iter()
                    .any(|item| item.message.triggers_idle_conversation_wakeup());
                if !allow_user_followup_only && !has_autonomous_trigger {
                    let slot = inbox.slot_for_run(key);
                    for item in batch.items {
                        slot.enqueue_without_waking(item.message);
                    }
                    continue;
                }
                if !combined_summary.is_empty() && !batch.formatted_prompt_block.is_empty() {
                    combined_summary.push('\n');
                }
                combined_summary.push_str(&batch.formatted_prompt_block);
                for item in &batch.items {
                    if let flm_agent::inbox::AgentInboxMessage::AsyncToolCompleted {
                        task_id,
                        tool_name,
                        output_text,
                        ..
                    } = &item.message
                        && let Err(err) = write!(
                            combined_summary,
                            "\n<async_tool_completed task_id=\"{task_id}\" tool=\"{tool_name}\">{output_text}</async_tool_completed>"
                        )
                    {
                        tracing::debug!(error = %err, "failed formatting async_tool_completed wakeup tag");
                    }
                }
            }
        }
        let parent_msgs = mailbox_hub.drain_parent_queue(key);
        let trajectory_msgs = mailbox_hub.drain_trajectory_queue(key);
        for queued in parent_msgs.into_iter().chain(trajectory_msgs) {
            if !combined_summary.contains(&queued.content) {
                if !combined_summary.is_empty() {
                    combined_summary.push('\n');
                }
                if let Err(err) = write!(
                    combined_summary,
                    "<peer_agent_message id=\"{}\" sender_model=\"{}\">{}</peer_agent_message>",
                    queued.id, queued.sender_model_id, queued.content
                ) {
                    tracing::debug!(error = %err, "failed formatting peer_agent_message wakeup tag");
                }
            }
        }
    }

    if combined_summary.trim().is_empty() {
        None
    } else {
        Some(combined_summary)
    }
}

async fn dispatch_idle_wakeup_continuation(
    app: &ChatApp,
    conv_id: &ConversationId,
    payload_summary: String,
) -> bool {
    if app.is_turn_active(conv_id).await {
        let q_item = QueuedMessageItem::next_turn(payload_summary, Vec::new());
        if let Err(err) = app.queue_message(conv_id.clone(), q_item).await {
            tracing::warn!(error = %err, "failed to enqueue reactive inbox wakeup item");
        }
        return true;
    }
    match app
        .send(
            conv_id.clone(),
            UserInput {
                text: payload_summary.clone(),
                attachments: Vec::new(),
                enable_thinking: Some(false),
                model_override: None,
                line_comments: Vec::new(),
                input_provenance: crate::types::InputProvenance::Typed,
            },
        )
        .await
    {
        Ok(mut stream) => {
            while stream.next().await.is_some() {}
            true
        }
        Err(ChatError::ModelNotReady { .. }) => {
            let q_item = QueuedMessageItem::next_turn(payload_summary, Vec::new());
            if let Err(q_err) = app.queue_message(conv_id.clone(), q_item).await {
                tracing::warn!(
                    error = %q_err,
                    "failed queuing wakeup continuation while model is not ready"
                );
            }
            false
        }
        Err(err) => {
            tracing::debug!(error = %err, "reactive wakeup turn send returned error");
            false
        }
    }
}

fn build_wakeup_candidate_keys(conv_key: &str, run_id: &str, multi_conv: bool) -> Vec<String> {
    if multi_conv {
        if run_id != "app_root" && run_id != conv_key {
            vec![conv_key.to_owned(), run_id.to_owned()]
        } else {
            vec![conv_key.to_owned()]
        }
    } else if run_id == "app_root" {
        vec![conv_key.to_owned(), run_id.to_owned()]
    } else {
        vec![
            conv_key.to_owned(),
            run_id.to_owned(),
            "app_root".to_owned(),
        ]
    }
}

async fn try_drain_and_dispatch_wakeup(
    weak_inner: &std::sync::Weak<crate::app::ChatAppInner>,
    inbox: &flm_agent::inbox::AgentInbox,
    mailbox_hub: &flm_agent::mailbox::AgentMailboxHub,
    conv_id: &ConversationId,
    run_id: &str,
) -> bool {
    let Some(strong_inner) = weak_inner.upgrade() else {
        return true;
    };
    let multi_conv = strong_inner.overview_index.list_sorted().len() > 1;
    let candidate_keys = build_wakeup_candidate_keys(conv_id.as_str(), run_id, multi_conv);
    let app = ChatApp {
        inner: strong_inner,
    };
    if app.is_turn_active(conv_id).await {
        return true;
    }
    let has_prior_messages = app
        .get_conversation(conv_id)
        .await
        .is_ok_and(|tree| !tree.nodes.is_empty());
    if let Some(payload_summary) =
        drain_idle_wakeup_payload(inbox, mailbox_hub, &candidate_keys, has_prior_messages)
    {
        return dispatch_idle_wakeup_continuation(&app, conv_id, payload_summary).await;
    }
    false
}

/// Spawns a reactive background inbox watcher after a turn finishes or when a conversation is created (`L83.D.3`, `L158.A.3`).
///
/// Awaits [`flm_agent::inbox::AgentInbox::await_next_wakeup`] beyond the initial post-turn poll window so that
/// whenever `TimerFired`, `SubagentReported`, `PeerAgentMessage`, `IntentResultReceived`, or `AsyncToolCompleted`
/// arrives while `conv_id` is idle, `ChatApp` automatically drains the inbox (`drain_messages_bounded` /
/// `drain_parent_queue` / `drain_trajectory_queue`) and executes and persists an autonomous continuation turn.
pub fn spawn_reactive_inbox_wakeup_watcher(
    app_inner: std::sync::Arc<crate::app::ChatAppInner>,
    conv_id: ConversationId,
) {
    spawn_inbox_wakeup_watcher_inner(app_inner, conv_id, INITIAL_POST_TURN_POLL_WINDOW);
}

/// Spawns a zero-poll idle inbox watcher for persisted conversations restored during [`ChatApp::open`].
pub(crate) fn spawn_idle_inbox_wakeup_watcher(
    app_inner: std::sync::Arc<crate::app::ChatAppInner>,
    conv_id: ConversationId,
) {
    spawn_inbox_wakeup_watcher_inner(app_inner, conv_id, 0);
}

fn spawn_inbox_wakeup_watcher_inner(
    app_inner: std::sync::Arc<crate::app::ChatAppInner>,
    conv_id: ConversationId,
    initial_poll_iterations: usize,
) {
    let cancel_token = replace_active_watcher_token(app_inner.app_id, &conv_id);
    let weak_inner = std::sync::Arc::downgrade(&app_inner);
    let inbox = app_inner.execution_context.inbox.clone();
    let mailbox_hub = app_inner.execution_context.mailbox_hub.clone();
    let run_id = app_inner.execution_context.run_id.clone();
    drop(app_inner);

    crate::ownership::spawn_background_owned(
        None,
        crate::ownership::AsyncTaskKind::Turn,
        async move {
            let conv_key = conv_id.as_str().to_owned();
            if initial_poll_iterations == 0
                && try_drain_and_dispatch_wakeup(
                    &weak_inner,
                    &inbox,
                    &mailbox_hub,
                    &conv_id,
                    &run_id,
                )
                .await
            {
                return;
            }
            for _ in 0..initial_poll_iterations {
                tokio::select! {
                    () = cancel_token.cancelled() => return,
                    () = tokio::time::sleep(std::time::Duration::from_millis(INITIAL_POLL_INTERVAL_MS)) => {}
                }
                if try_drain_and_dispatch_wakeup(
                    &weak_inner,
                    &inbox,
                    &mailbox_hub,
                    &conv_id,
                    &run_id,
                )
                .await
                {
                    return;
                }
            }

            loop {
                let multi_conv = weak_inner
                    .upgrade()
                    .is_some_and(|inner| inner.overview_index.list_sorted().len() > 1);
                let (woken_key, woken_msgs) = tokio::select! {
                    () = cancel_token.cancelled() => return,
                    msgs = inbox.await_next_wakeup(&conv_key, "post_turn_wakeup", 0) => {
                        (conv_key.clone(), msgs)
                    }
                    msgs = inbox.await_next_wakeup(&run_id, "post_turn_wakeup", 0), if !multi_conv || run_id != "app_root" => {
                        (run_id.clone(), msgs)
                    }
                };
                let slot = inbox.slot_for_run(&woken_key);
                for msg in woken_msgs {
                    slot.enqueue_without_waking(msg);
                }
                if try_drain_and_dispatch_wakeup(
                    &weak_inner,
                    &inbox,
                    &mailbox_hub,
                    &conv_id,
                    &run_id,
                )
                .await
                {
                    return;
                }
                tokio::select! {
                    () = cancel_token.cancelled() => return,
                    () = tokio::time::sleep(std::time::Duration::from_millis(DEFERRED_WAKEUP_BACKOFF_MS)) => {}
                }
            }
        },
    );
}

/// Converts a queued turn item into a [`UserInput`] while preserving all queued `attachment_ids`
/// (hydrating MIME type and byte size from `attachments` when the blob is locally present).
#[must_use]
pub(crate) fn queued_item_to_user_input(
    item: &QueuedMessageItem,
    attachments: &AttachmentStore,
) -> UserInput {
    let mut resolved_attachments = Vec::with_capacity(item.attachment_ids.len());
    for raw_id in &item.attachment_ids {
        let hash = raw_id.trim();
        if hash.is_empty() {
            continue;
        }
        let att_ref = match attachments.read_sync(hash) {
            Ok(bytes) => {
                let mime_type = crate::attachments::detect_mime(&bytes, hash).to_owned();
                let size_bytes = match u64::try_from(bytes.len()) {
                    Ok(sz) => sz,
                    Err(err) => {
                        tracing::warn!(
                            attachment_id = %hash,
                            error = %err,
                            "queued attachment byte length exceeded u64::MAX; clamping"
                        );
                        u64::MAX
                    }
                };
                AttachmentRef {
                    hash: hash.to_owned(),
                    name: hash.to_owned(),
                    mime_type,
                    size_bytes,
                }
            }
            Err(err) => {
                tracing::debug!(
                    attachment_id = %hash,
                    error = %err,
                    "queued attachment blob absent from local store; preserving reference by id"
                );
                AttachmentRef {
                    hash: hash.to_owned(),
                    name: hash.to_owned(),
                    mime_type: crate::attachments::MIME_OCTET_STREAM.to_owned(),
                    size_bytes: 0,
                }
            }
        };
        resolved_attachments.push(att_ref);
    }
    UserInput::with_attachments(item.prompt_text.clone(), resolved_attachments)
}

/// Restores a dequeued item back to the front of `conv_id`'s in-memory queue when dispatch fails.
pub(crate) async fn restore_queued_item_front(
    app: &crate::app::ChatAppInner,
    conv_id: &ConversationId,
    item: QueuedMessageItem,
) {
    let mut queues = app.queues.lock().await;
    queues
        .entry(conv_id.clone())
        .or_insert_with(|| TurnQueueController::new(conv_id.clone()))
        .items
        .insert(0, item);
    drop(queues);
}

impl ChatApp {
    /// Returns `true` if `conv` currently has an in-flight turn executing.
    pub async fn is_turn_active(&self, conv: &ConversationId) -> bool {
        self.find_active_turn_for_conversation(conv).await.is_some()
    }

    /// Returns `true` if `conv` (or the shared runtime) currently has running background tasks,
    /// active subagents, armed timers, or an `IdleAwaitingInbox` registration.
    #[must_use]
    pub fn has_active_background_tasks(&self, conv: &ConversationId) -> bool {
        let ctx = &self.inner.execution_context;
        if ctx.inbox.is_run_idle_awaiting(conv.as_str())
            || ctx.inbox.is_run_idle_awaiting(&ctx.run_id)
        {
            return true;
        }
        let has_running_task = ctx.runtime.list_tasks().iter().any(|t| {
            matches!(t.state, flm_agent::durable::DurableAsyncTaskState::Running)
                && (t.owner_run_id == conv.as_str()
                    || t.owner_run_id == ctx.run_id
                    || t.owner_run_id == "app_root")
        });
        if has_running_task {
            return true;
        }
        ctx.timer_wheel
            .list_timers()
            .iter()
            .any(|t| matches!(t.state, flm_agent::durable::DurableTimerState::Armed))
    }
    /// Enqueues a message into the conversation's turn queue.
    ///
    /// # Errors
    /// Returns [`ChatError`] if enqueuing fails.
    pub async fn queue_message(
        &self,
        conv: ConversationId,
        item: QueuedMessageItem,
    ) -> Result<usize, ChatError> {
        let max_persisted_seq = match self
            .inner
            .runtime_persistence
            .redb_store
            .load_queued_turns_for_conv(&conv)
            .await
        {
            Ok(records) => records.iter().map(|i| i.seq).max(),
            Err(err) => {
                tracing::debug!(error = %err, "failed loading queued turns for seq computation");
                None
            }
        };
        let in_mem_max_seq = {
            let queues = self.inner.queues.lock().await;
            queues
                .get(&conv)
                .and_then(|q| q.items.len().checked_sub(1))
                .map(|m| m as u64)
        };
        let seq = match (max_persisted_seq, in_mem_max_seq) {
            (Some(a), Some(b)) => a.max(b).saturating_add(1),
            (Some(a), None) => a.saturating_add(1),
            (None, Some(b)) => b.saturating_add(1),
            (None, None) => 0,
        };
        let record = crate::durable_control::QueuedTurnRecord {
            conversation_id: conv.clone(),
            seq,
            queue_id: item.queue_id.clone(),
            prompt_text: item.prompt_text.clone(),
            attachment_ids: item.attachment_ids.clone(),
            mode: match item.kind {
                crate::queue::QueueItemKind::NextTurn => "next_turn".to_owned(),
                crate::queue::QueueItemKind::TaskStep { .. } => "task_step".to_owned(),
            },
            enqueued_at_ms: match u64::try_from(item.created_at_ms).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
        };
        self.inner
            .runtime_persistence
            .redb_store
            .save_queued_turn(&record)
            .await?;

        let mut queues = self.inner.queues.lock().await;
        let depth = queues
            .entry(conv.clone())
            .or_insert_with(|| TurnQueueController::new(conv))
            .enqueue(item);
        drop(queues);
        Ok(depth)
    }

    /// Injects mid-flight steering or queues next-turn prompt (`L75.B.4`).
    ///
    /// - `Interrupt`: interrupts current active tool only, delivering `CancelledByUser` + `<user_steer>`.
    /// - `AfterCurrentTool`: allows current tool to finish, queues steering observation for next step.
    /// - `NextTurn`: writes `TABLE_TURN_QUEUE` to execute after current turn completes.
    ///
    /// # Errors
    /// Returns [`ChatError`] if persistence or message enqueuing fails.
    pub async fn steer(
        &self,
        conv: ConversationId,
        text: String,
        mode: crate::turn_control::SteerMode,
    ) -> Result<(), ChatError> {
        match mode {
            crate::turn_control::SteerMode::NextTurn | crate::turn_control::SteerMode::Note => {
                let item = QueuedMessageItem::next_turn(text, Vec::new());
                self.queue_message(conv, item).await?;
                Ok(())
            }
            crate::turn_control::SteerMode::Interrupt
            | crate::turn_control::SteerMode::AfterCurrentTool => {
                if let Some(turn_id) = self.find_active_turn_for_conversation(&conv).await {
                    let tx = self
                        .inner
                        .active_turns
                        .lock()
                        .await
                        .get(&turn_id)
                        .map(|h| h.control_tx.clone());
                    if let Some(control_tx) = tx {
                        let ctrl = crate::turn_control::TurnControl::Steer {
                            mode,
                            text: std::sync::Arc::from(text.as_str()),
                        };
                        control_tx
                            .send(ctrl)
                            .await
                            .map_err(|e| ChatError::Internal {
                                details: format!(
                                    "failed to send steer control to active turn '{turn_id}': {e}"
                                ),
                            })?;
                        return Ok(());
                    }
                }

                let item = QueuedMessageItem::next_turn(text, Vec::new());
                self.queue_message(conv, item).await?;
                Ok(())
            }
        }
    }

    pub(crate) async fn find_active_turn_for_conversation(
        &self,
        conv: &ConversationId,
    ) -> Option<TurnId> {
        let runs = self.inner.active_runs.lock().await;
        let mut found = None;
        for h in runs.values() {
            if h.snapshot.read().await.spec.conversation == *conv {
                found = Some(h.turn_id.clone());
                break;
            }
        }
        drop(runs);
        if found.is_some() {
            return found;
        }
        let turns = self.inner.active_turns.lock().await;
        turns
            .iter()
            .find_map(|(tid, h)| (h.conversation_id == *conv).then(|| tid.clone()))
    }

    /// Cancels a specific in-flight tool call within an active turn (`L80.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the control message could not be delivered.
    pub async fn cancel_tool_call(
        &self,
        conv: ConversationId,
        call_id: crate::types::ToolCallId,
    ) -> Result<(), ChatError> {
        if let Some(turn_id) = self.find_active_turn_for_conversation(&conv).await {
            let tx = self
                .inner
                .active_turns
                .lock()
                .await
                .get(&turn_id)
                .map(|h| h.control_tx.clone());
            if let Some(control_tx) = tx {
                let ctrl = crate::turn_control::TurnControl::cancel_tool_call(
                    call_id,
                    crate::turn_control::CancelInitiator::User,
                );
                control_tx
                    .send(ctrl)
                    .await
                    .map_err(|e| ChatError::Internal {
                        details: format!(
                            "failed to send cancel tool call to active turn '{turn_id}': {e}"
                        ),
                    })?;
            }
        }
        Ok(())
    }

    /// Delivers stdin bytes to an active tool subprocess (`L80.B.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the input could not be delivered.
    pub async fn send_input(
        &self,
        conv: ConversationId,
        target: String,
        bytes: Vec<u8>,
    ) -> Result<(), ChatError> {
        if let Some(turn_id) = self.find_active_turn_for_conversation(&conv).await {
            let tx = self
                .inner
                .active_turns
                .lock()
                .await
                .get(&turn_id)
                .map(|h| h.control_tx.clone());
            if let Some(control_tx) = tx {
                let ctrl = crate::turn_control::TurnControl::send_input(
                    target,
                    std::sync::Arc::<[u8]>::from(bytes),
                );
                control_tx
                    .send(ctrl)
                    .await
                    .map_err(|e| ChatError::Internal {
                        details: format!(
                            "failed to send stdin input to active turn '{turn_id}': {e}"
                        ),
                    })?;
            }
        }
        Ok(())
    }

    /// Answers a pending `ask_question` handle (`qst_*`) via `TurnControl::Answer` and the question broker (`L75.B.3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if question delivery fails.
    pub async fn answer_question(
        &self,
        conv: ConversationId,
        answer: flm_agent::UserQuestionAnswer,
    ) -> Result<(), ChatError> {
        if let Some(turn_id) = self.find_active_turn_for_conversation(&conv).await {
            let tx = self
                .inner
                .active_turns
                .lock()
                .await
                .get(&turn_id)
                .map(|h| h.control_tx.clone());
            if let Some(control_tx) = tx {
                let ctrl = crate::turn_control::TurnControl::Answer {
                    id: answer.question_id.clone(),
                    answer: answer.clone(),
                };
                if let Err(e) = control_tx.send(ctrl).await {
                    tracing::debug!(error = %e, "turn closed control channel before receiving question answer");
                }
            }
        }
        if let Err(err) = self
            .inner
            .execution_context
            .question_broker
            .submit_answer(answer)
        {
            tracing::debug!(error = %err, "question answer submit returned error");
        }
        Ok(())
    }

    /// Retrieves a snapshot of the turn queue for a conversation.
    pub async fn get_queue(&self, conv: &ConversationId) -> TurnQueueController {
        let mut queues = self.inner.queues.lock().await;
        queues
            .entry(conv.clone())
            .or_insert_with(|| TurnQueueController::new(conv.clone()))
            .clone()
    }

    /// Removes a queued message by ID.
    pub async fn remove_queued_message(
        &self,
        conv: &ConversationId,
        queue_id: &str,
    ) -> Option<QueuedMessageItem> {
        if let Err(err) = self
            .inner
            .runtime_persistence
            .redb_store
            .delete_queued_turn_by_id(conv, queue_id)
            .await
        {
            tracing::warn!(error = %err, %queue_id, "failed deleting queued turn from store");
        }
        let mut queues = self.inner.queues.lock().await;
        queues.get_mut(conv).and_then(|q| q.remove(queue_id))
    }

    /// Reorders a queued message within a conversation's queue.
    pub async fn reorder_queue(
        &self,
        conv: &ConversationId,
        from_idx: usize,
        to_idx: usize,
    ) -> bool {
        let mut queues = self.inner.queues.lock().await;
        queues
            .get_mut(conv)
            .is_some_and(|q| q.reorder(from_idx, to_idx))
    }

    /// Edits a queued message's prompt text and attachments.
    pub async fn edit_queued_message(
        &self,
        conv: &ConversationId,
        queue_id: &str,
        new_text: String,
        new_attachments: Vec<String>,
    ) -> bool {
        let mut queues = self.inner.queues.lock().await;
        queues
            .get_mut(conv)
            .is_some_and(|q| q.edit_item(queue_id, new_text, new_attachments))
    }

    /// Pauses the conversation's queue.
    pub async fn pause_queue(&self, conv: &ConversationId, on_error: bool) {
        let mut queues = self.inner.queues.lock().await;
        let controller = queues
            .entry(conv.clone())
            .or_insert_with(|| TurnQueueController::new(conv.clone()));
        if on_error {
            controller.pause_on_error();
        } else {
            controller.pause_for_approval();
        }
        drop(queues);
    }

    /// Resumes the conversation's queue.
    pub async fn resume_queue(&self, conv: &ConversationId) {
        let mut queues = self.inner.queues.lock().await;
        if let Some(q) = queues.get_mut(conv) {
            q.resume();
        }
    }

    /// Clears all queued items for a conversation.
    pub async fn clear_queue(&self, conv: &ConversationId) {
        if let Err(err) = self
            .inner
            .runtime_persistence
            .redb_store
            .clear_queued_turns_for_conv(conv)
            .await
        {
            tracing::warn!(error = %err, "failed clearing queued turns for conv");
        }
        let mut queues = self.inner.queues.lock().await;
        if let Some(q) = queues.get_mut(conv) {
            q.clear();
        }
    }

    /// Dequeues and immediately sends a specific queued item, optionally stopping the active turn first.
    ///
    /// # Errors
    /// Returns [`ChatError`] if target model is not ready or send fails.
    pub fn interrupt_and_send_now(
        &self,
        conv: ConversationId,
        queue_id: &str,
        current_turn_id: Option<TurnId>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<TurnStream, ChatError>> + Send + '_>> {
        let q_id = queue_id.to_owned();
        Box::pin(async move {
            let tree = self.get_conversation(&conv).await?;
            let target_model = self.resolve_target_model(&tree.preset).await;
            self.validate_model_ready(&target_model).await?;
            let item = {
                let mut queues = self.inner.queues.lock().await;
                queues.get_mut(&conv).and_then(|q| q.remove(&q_id))
            }
            .ok_or_else(|| ChatError::Store {
                details: format!("queue item '{q_id}' not found in conversation {conv}"),
            })?;
            if let Some(turn_id) = current_turn_id {
                if let Err(e) = self.stop(turn_id).await {
                    tracing::debug!("stopping explicit turn during interrupt failed: {e}");
                }
            } else if let Some(conv_turn_id) = self.find_active_turn_for_conversation(&conv).await
                && let Err(e) = self.stop(conv_turn_id).await
            {
                tracing::debug!("stopping conversation active turn during interrupt: {e}");
            }
            let input = queued_item_to_user_input(&item, &self.inner.attachments);
            match Box::pin(self.send(conv.clone(), input)).await {
                Ok(stream) => {
                    if let Err(err) = self
                        .inner
                        .runtime_persistence
                        .redb_store
                        .delete_queued_turn_by_id(&conv, &item.queue_id)
                        .await
                    {
                        tracing::warn!(
                            error = %err,
                            queue_id = %item.queue_id,
                            "failed deleting interrupted queued turn from store"
                        );
                    }
                    Ok(stream)
                }
                Err(err) => {
                    restore_queued_item_front(&self.inner, &conv, item).await;
                    Err(err)
                }
            }
        })
    }

    /// Submits a user message turn if the target model is ready and no turn is active on `conv`,
    /// or enqueues the prompt into `conv`'s [`TurnQueueController`] if a turn is already active
    /// or the target model is not ready yet (`ModelStatus::Downloading`, `ModelStatus::Repacking`,
    /// or `ModelStatus::NotInstalled`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if conversation lookup or queue persistence fails.
    pub async fn submit_or_queue_when_unavailable(
        &self,
        conv: ConversationId,
        input: UserInput,
    ) -> Result<SubmitOrQueueOutcome, ChatError> {
        if input.attachments.is_empty() && input.text.trim().starts_with('/') {
            let stream = Box::pin(self.send(conv, input)).await?;
            return Ok(SubmitOrQueueOutcome::Started(stream));
        }
        if self.is_turn_active(&conv).await {
            let attachment_ids = input.attachments.iter().map(|a| a.hash.clone()).collect();
            let item = QueuedMessageItem::next_turn(input.effective_prompt_text(), attachment_ids);
            let queue_id = item.queue_id.clone();
            let depth = self.queue_message(conv, item).await?;
            return Ok(SubmitOrQueueOutcome::Queued {
                queue_id,
                depth,
                pending_model_status: None,
            });
        }
        match Box::pin(self.send(conv.clone(), input.clone())).await {
            Ok(stream) => Ok(SubmitOrQueueOutcome::Started(stream)),
            Err(ChatError::ModelNotReady { model, status }) => {
                let attachment_ids = input.attachments.iter().map(|a| a.hash.clone()).collect();
                let item =
                    QueuedMessageItem::next_turn(input.effective_prompt_text(), attachment_ids);
                let queue_id = item.queue_id.clone();
                let depth = self.queue_message(conv, item).await?;
                Ok(SubmitOrQueueOutcome::Queued {
                    queue_id,
                    depth,
                    pending_model_status: Some((model, status)),
                })
            }
            Err(err) => Err(err),
        }
    }

    /// Drains the next queued turn for each idle conversation whose target model is now ready.
    ///
    /// Invoked automatically when a model transitions to [`crate::catalogue::ModelStatus::Ready`]
    /// so prompts queued while a model was downloading or provisioning execute without manual intervention.
    pub fn drain_queued_turns_if_ready(
        &self,
    ) -> std::pin::Pin<Box<dyn Future<Output = usize> + Send + '_>> {
        Box::pin(async move {
            let candidate_convs: Vec<ConversationId> = {
                let queues = self.inner.queues.lock().await;
                queues
                    .iter()
                    .filter(|(_, q)| !q.is_empty() && !q.state.is_paused())
                    .map(|(cid, _)| cid.clone())
                    .collect()
            };
            let mut drained = 0usize;
            for conv_id in candidate_convs {
                if self.is_turn_active(&conv_id).await {
                    continue;
                }
                let tree = match self.get_conversation(&conv_id).await {
                    Ok(tree) => tree,
                    Err(err) => {
                        tracing::debug!(
                            conv = %conv_id,
                            error = %err,
                            "skipping queued turn drain; conversation unavailable"
                        );
                        continue;
                    }
                };
                let target_model = self.resolve_target_model(&tree.preset).await;
                if let Err(err) = self.validate_model_ready(&target_model).await {
                    tracing::debug!(
                        conv = %conv_id,
                        model = %target_model,
                        error = %err,
                        "skipping queued turn drain; target model not ready"
                    );
                    continue;
                }
                let next_item = {
                    let mut queues = self.inner.queues.lock().await;
                    queues
                        .get_mut(&conv_id)
                        .and_then(TurnQueueController::dequeue_next)
                };
                let Some(item) = next_item else {
                    continue;
                };
                let input = queued_item_to_user_input(&item, &self.inner.attachments);
                match Box::pin(self.send(conv_id.clone(), input)).await {
                    Ok(mut stream) => {
                        if let Err(err) = self
                            .inner
                            .runtime_persistence
                            .redb_store
                            .delete_queued_turn_by_id(&conv_id, &item.queue_id)
                            .await
                        {
                            tracing::warn!(
                                error = %err,
                                queue_id = %item.queue_id,
                                "failed deleting queued turn from store"
                            );
                        }
                        let app_clone = std::sync::Arc::clone(&self.inner);
                        crate::ownership::spawn_background_owned(
                            None,
                            crate::ownership::AsyncTaskKind::BackgroundJob,
                            async move {
                                while let Some(ev) = stream.next().await {
                                    if let Err(err) = app_clone.event_tx.send(ev) {
                                        tracing::trace!(
                                            error = %err,
                                            "no active listeners for queued turn event"
                                        );
                                    }
                                }
                            },
                        );
                        drained = drained.saturating_add(1);
                    }
                    Err(err) => {
                        tracing::warn!(
                            conv = %conv_id,
                            queue_id = %item.queue_id,
                            error = %err,
                            "failed dispatching queued turn prompt; restoring item to front of queue"
                        );
                        restore_queued_item_front(&self.inner, &conv_id, item).await;
                    }
                }
            }
            drained
        })
    }

    /// Dynamically registers or replaces a [`flm_agent::Tool`] in the application's tool registry.
    ///
    /// # Errors
    /// Returns [`ChatError`] if registration fails.
    pub fn register_tool(
        &self,
        tool: std::sync::Arc<dyn flm_agent::Tool>,
    ) -> Result<(), ChatError> {
        let mut guard = match self.inner.tools.write() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let mut cloned = (**guard).clone();
        cloned
            .register_or_replace(tool)
            .map_err(|e| ChatError::Internal {
                details: format!("failed registering tool: {e}"),
            })?;
        *guard = std::sync::Arc::new(cloned);
        drop(guard);
        Ok(())
    }
}

/// Outcome of submitting a user prompt via [`ChatApp::submit_or_queue_when_unavailable`].
pub enum SubmitOrQueueOutcome {
    /// Target model was ready and no turn was active; the turn started streaming immediately.
    Started(TurnStream),
    /// Turn was not dispatched immediately because a turn is already active or the target model
    /// is not ready yet; the prompt was enqueued into the conversation's [`TurnQueueController`].
    Queued {
        /// Identifier of the newly enqueued item.
        queue_id: String,
        /// Updated queue depth for the conversation.
        depth: usize,
        /// Model ID and status if queued because the model was not ready yet (`None` if queued behind an active turn).
        pending_model_status: Option<(String, crate::catalogue::ModelStatus)>,
    },
}

impl std::fmt::Debug for SubmitOrQueueOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Started(_) => f.debug_tuple("Started").field(&"<TurnStream>").finish(),
            Self::Queued {
                queue_id,
                depth,
                pending_model_status,
            } => f
                .debug_struct("Queued")
                .field("queue_id", queue_id)
                .field("depth", depth)
                .field("pending_model_status", pending_model_status)
                .finish(),
        }
    }
}
