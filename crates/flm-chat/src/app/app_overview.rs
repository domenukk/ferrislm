#![forbid(unsafe_code)]
//! `ChatApp` orchestration methods for the Conversation Overview Index (`L95.A`).
//!
//! Covers Unified `ask_question` Broker & Continuation (`L95.B`), Unread Tracking (`L95.C`),
//! Decision & Attention Hub (`L95.D`), Durable Decision Recovery (`L95.F.1`),
//! and Cross-Surface Handoff Capsules (`L95.F.2`).

use std::sync::Arc;

use tokio::sync::{mpsc, oneshot};

use crate::{
    app::{ChatApp, ChatAppInner, StartedTurn, TurnStream},
    attention::DecisionAndAttentionHub,
    error::ChatError,
    events::ChatEvent,
    handoff_capsule::{
        ConversationHandoffCapsule, HANDOFF_CAPSULE_VERSION, merge_handoff_capsules,
    },
    overview::{
        ConversationLiveState, ConversationOverviewIndex, PendingDecisionKind, UnreadBadgeKind,
        current_timestamp_millis,
    },
    redb_decisions::{PendingDecisionRecord, overlay_pending_decisions_on_summaries},
    run::{RunHandle, RunId, RunSpec},
    storage::store_actor::ActorCommand,
    store::ConversationStore as _,
    tree::ConversationTree,
    types::{ConversationId, ConversationSummary, DEFAULT_CHANNEL_CAPACITY, MessageId, TurnId},
};

impl ChatApp {
    /// Returns the shared [`ConversationOverviewIndex`] (`L95.A.1`).
    #[must_use]
    pub fn overview_index(&self) -> &Arc<ConversationOverviewIndex> {
        &self.inner.overview_index
    }

    /// Returns the shared [`DecisionAndAttentionHub`] (`L95.D.1`).
    #[must_use]
    pub fn attention_hub(&self) -> &Arc<DecisionAndAttentionHub> {
        &self.inner.attention_hub
    }

    /// Synchronizes the in-memory [`ConversationOverviewIndex`] with `RedbTrajectoryStore`
    /// (`TABLE_META["index"]` + `TABLE_PENDING_DECISIONS`) and returns the canonically sorted
    /// overview list (`L95.A.1`, `L95.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if loading from the underlying store fails.
    pub async fn sync_overview_from_store(&self) -> Result<Vec<ConversationSummary>, ChatError> {
        let redb = &self.inner.runtime_persistence.redb_store;
        let current_gen = redb.store_generation().await?;
        let mut summaries = redb.load_index().await?;
        let pending = redb.list_pending_decisions().await?;
        overlay_pending_decisions_on_summaries(&mut summaries, &pending);

        for s in &mut summaries {
            let has_unresolved_decision = pending.iter().any(|d| d.conversation_id == s.id);
            if (!has_unresolved_decision || !s.live_state.is_awaiting_decision())
                && let Some(existing) = self.inner.overview_index.get(&s.id)
                && existing.live_state.is_awaiting_decision()
            {
                let next_state = if has_unresolved_decision {
                    s.live_state.clone()
                } else {
                    ConversationLiveState::Idle
                };
                if self
                    .inner
                    .overview_index
                    .set_live_state(&s.id, next_state, s.last_message_preview.clone())
                    .is_none()
                {
                    tracing::debug!(conversation_id = %s.id, "conversation missing during decision state sync");
                }
            }
            let merged = self.inner.overview_index.upsert_from_store(s.clone());
            *s = merged;
        }
        let sorted = self.inner.overview_index.list_sorted();
        self.inner
            .last_seen_store_generation
            .store(current_gen, std::sync::atomic::Ordering::Release);
        Ok(sorted)
    }

    /// Checks whether `RedbTrajectoryStore::store_generation` has changed since the last sync
    /// (e.g. due to a concurrent `CLI` or `Flutter` write on the shared `trajectories.redb`)
    /// and automatically synchronizes `overview_index` if needed (`L95.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if querying or syncing the store fails.
    pub async fn sync_if_store_generation_changed(&self) -> Result<bool, ChatError> {
        let redb = &self.inner.runtime_persistence.redb_store;
        let current_gen = redb.store_generation().await?;
        let last_seen = self
            .inner
            .last_seen_store_generation
            .load(std::sync::atomic::Ordering::Acquire);
        if current_gen != last_seen || self.inner.overview_index.list_sorted().is_empty() {
            let synced = self.sync_overview_from_store().await?;
            for summary in synced {
                if let Err(send_err) =
                    self.inner
                        .event_tx
                        .send(ChatEvent::ConversationSummaryUpdated {
                            summary: Box::new(summary),
                        })
                {
                    tracing::trace!(error = %send_err, "no active ConversationSummaryUpdated subscribers");
                }
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Spawns a lightweight background watcher that polls `RedbTrajectoryStore::store_generation`
    /// so cross-process `CLI <-> Flutter` mutations are broadcast immediately via
    /// [`ChatEvent::ConversationSummaryUpdated`] without manual polling (`L95.F.1`).
    pub fn spawn_store_generation_watcher(&self) {
        let weak_inner = Arc::downgrade(&self.inner);
        drop(tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_millis(250));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let Some(inner) = weak_inner.upgrade() else {
                    break;
                };
                let app = Self { inner };
                if let Err(err) = app.sync_if_store_generation_changed().await {
                    tracing::trace!("store_generation watcher tick skipped: {err}");
                }
            }
        }));
    }

    /// Persists an updated [`ConversationSummary`] to `overview_index`, `RedbTrajectoryStore`,
    /// and broadcasts [`ChatEvent::ConversationSummaryUpdated`].
    pub(crate) async fn persist_and_broadcast_summary(
        &self,
        summary: ConversationSummary,
    ) -> Result<ConversationSummary, ChatError> {
        if self.is_conversation_ephemeral(&summary.id) {
            return Ok(self.inner.replace_and_broadcast_ephemeral_summary(summary));
        }
        let replaced = self.inner.overview_index.replace_summary(summary);
        let sorted: Vec<ConversationSummary> = self
            .inner
            .overview_index
            .list_sorted()
            .into_iter()
            .filter(|s| !self.inner.is_pinned_ephemeral_id(&s.id))
            .collect();
        let redb = &self.inner.runtime_persistence.redb_store;
        redb.save_index(&sorted).await?;
        match redb.store_generation().await {
            Ok(store_gen) => {
                self.inner
                    .last_seen_store_generation
                    .store(store_gen, std::sync::atomic::Ordering::Release);
            }
            Err(err) => {
                tracing::debug!(error = %err, "read_store_generation failed during overview sync");
            }
        }
        if let Err(_send_err) = self
            .inner
            .event_tx
            .send(ChatEvent::ConversationSummaryUpdated {
                summary: Box::new(replaced.clone()),
            })
        {
            // Broadcast channel may have 0 active subscribers in headless mode.
        }
        Ok(replaced)
    }

    /// Sets the currently focused conversation (`Some(id)` or `None`) and automatically clears
    /// unread completion badges on the newly focused conversation (`L95.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting the updated read state fails.
    pub async fn set_conversation_focus(
        &self,
        focused: Option<ConversationId>,
    ) -> Result<Option<ConversationSummary>, ChatError> {
        *self.inner.foreground_conversation.write().await = focused.clone();
        if let Some(ref cid) = focused {
            self.inner.attention_hub.dismiss_for_conversation(cid);
            let mut st = self
                .get_session_state()
                .await?
                .unwrap_or_else(crate::SessionState::default);
            if st.active_conversation_id.as_ref() != Some(cid) {
                st.active_conversation_id = Some(cid.clone());
                if self.is_conversation_ephemeral(cid) {
                    self.inner.sync_runtime_session_mode(&st);
                } else {
                    self.put_session_state(&st).await?;
                }
            }
        }
        if let Some(updated) = self.inner.overview_index.set_focus(focused.clone()) {
            let saved = self.persist_and_broadcast_summary(updated).await?;
            return Ok(Some(saved));
        }
        if let Some(cid) = focused {
            self.sync_overview_from_store().await?;
            if let Some(updated) = self.inner.overview_index.set_focus(Some(cid)) {
                let saved = self.persist_and_broadcast_summary(updated).await?;
                return Ok(Some(saved));
            }
        }
        Ok(None)
    }

    /// Explicitly marks `conv_id` as read (`unread_turn_count = 0`, `last_read_at_ms = now_ms`, `L95.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or store persistence fails.
    pub async fn mark_conversation_read(
        &self,
        conv_id: &ConversationId,
    ) -> Result<ConversationSummary, ChatError> {
        self.mark_conversation_read_at(conv_id, None).await
    }

    /// Explicitly marks `conv_id` as read at an optional `message_id` (`unread_turn_count = 0`, `last_read_at_ms = now_ms`, `L95.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or store persistence fails.
    pub async fn mark_conversation_read_at(
        &self,
        conv_id: &ConversationId,
        message_id: Option<MessageId>,
    ) -> Result<ConversationSummary, ChatError> {
        self.inner.attention_hub.dismiss_for_conversation(conv_id);
        if self.inner.overview_index.get(conv_id).is_none() {
            self.sync_overview_from_store().await?;
        }
        let updated = self
            .inner
            .overview_index
            .mark_read_at(conv_id, message_id)
            .ok_or_else(|| ChatError::ConversationNotFound {
                id: conv_id.clone(),
            })?;
        self.persist_and_broadcast_summary(updated).await
    }

    /// Explicitly marks `conv_id` as unread (`unread_turn_count >= 1`, `CompletedUnread`),
    /// persists to storage, and broadcasts [`ChatEvent::ConversationSummaryUpdated`] (`L95.C.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or persistence fails.
    pub async fn mark_conversation_unread(
        &self,
        conv_id: &ConversationId,
    ) -> Result<ConversationSummary, ChatError> {
        if self.inner.overview_index.get(conv_id).is_none() {
            self.sync_overview_from_store().await?;
        }
        let updated = self
            .inner
            .overview_index
            .mark_unread(conv_id)
            .ok_or_else(|| ChatError::ConversationNotFound {
                id: conv_id.clone(),
            })?;
        self.persist_and_broadcast_summary(updated).await
    }

    /// Pins or unpins `conv_id` in the conversation overview (`L95.A.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or store persistence fails.
    pub async fn set_conversation_pinned(
        &self,
        conv_id: &ConversationId,
        pinned: bool,
    ) -> Result<ConversationSummary, ChatError> {
        if self.inner.overview_index.get(conv_id).is_none() {
            self.sync_overview_from_store().await?;
        }
        let updated = self
            .inner
            .overview_index
            .set_pinned(conv_id, pinned)
            .ok_or_else(|| ChatError::ConversationNotFound {
                id: conv_id.clone(),
            })?;
        self.persist_and_broadcast_summary(updated).await
    }

    /// Archives or unarchives `conv_id` in the conversation overview (`L95.A.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or store persistence fails.
    pub async fn set_conversation_archived(
        &self,
        conv_id: &ConversationId,
        archived: bool,
    ) -> Result<ConversationSummary, ChatError> {
        if self.inner.overview_index.get(conv_id).is_none() {
            self.sync_overview_from_store().await?;
        }
        let updated = self
            .inner
            .overview_index
            .set_archived(conv_id, archived)
            .ok_or_else(|| ChatError::ConversationNotFound {
                id: conv_id.clone(),
            })?;
        self.persist_and_broadcast_summary(updated).await
    }

    /// Updates the title of `conv_id`, persists the update to storage, and broadcasts
    /// [`ChatEvent::ConversationSummaryUpdated`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or store persistence fails.
    pub async fn update_conversation_title(
        &self,
        conv_id: &ConversationId,
        title: &str,
    ) -> Result<ConversationSummary, ChatError> {
        if self.is_conversation_ephemeral(conv_id) {
            if self.inner.update_ephemeral_tree_title(conv_id, title)
                && let Some(ref tree) = self.inner.load_ephemeral_tree(conv_id)
            {
                self.inner.sync_tree_to_mailbox_hub(tree);
            }
            if let Some(updated) = self.inner.overview_index.update_title(conv_id, title) {
                return Ok(self.inner.replace_and_broadcast_ephemeral_summary(updated));
            }
            if let Some(tree) = self.inner.load_ephemeral_tree(conv_id) {
                return Ok(self
                    .inner
                    .replace_and_broadcast_ephemeral_summary(tree.summary()));
            }
            return Err(ChatError::ConversationNotFound {
                id: conv_id.clone(),
            });
        }
        let (reply, rx) = oneshot::channel();
        self.inner
            .actor_tx
            .send(ActorCommand::UpdateConversationTitle {
                id: conv_id.clone(),
                title: title.to_owned(),
                reply: Some(reply),
            })
            .await
            .map_err(|e| ChatError::Store {
                details: format!("failed sending UpdateConversationTitle to actor: {e}"),
            })?;
        rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })??;
        match self.get_conversation(conv_id).await {
            Ok(tree) => self.inner.sync_tree_to_mailbox_hub(&tree),
            Err(err) => tracing::debug!(
                conversation_id = %conv_id,
                error = %err,
                "sync_tree_to_mailbox_hub skipped after title update"
            ),
        }

        if let Some(updated) = self.inner.overview_index.update_title(conv_id, title) {
            self.persist_and_broadcast_summary(updated).await
        } else {
            self.sync_overview_from_store().await?;
            if let Some(updated) = self.inner.overview_index.update_title(conv_id, title) {
                self.persist_and_broadcast_summary(updated).await
            } else {
                Err(ChatError::ConversationNotFound {
                    id: conv_id.clone(),
                })
            }
        }
    }

    /// Updates the live execution state of `conv_id`, bumps `last_activity_at_ms`, and broadcasts
    /// [`ChatEvent::ConversationSummaryUpdated`] (`L95.A.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or persistence fails.
    pub async fn update_conversation_live_state(
        &self,
        conv_id: &ConversationId,
        live_state: ConversationLiveState,
        preview: Option<String>,
    ) -> Result<ConversationSummary, ChatError> {
        if self.inner.overview_index.get(conv_id).is_none() {
            self.sync_overview_from_store().await?;
        }
        let updated = self
            .inner
            .overview_index
            .set_live_state(conv_id, live_state, preview)
            .ok_or_else(|| ChatError::ConversationNotFound {
                id: conv_id.clone(),
            })?;
        self.persist_and_broadcast_summary(updated).await
    }

    /// Records a blocking human decision on `conv_id`:
    /// 1. Persists a [`PendingDecisionRecord`] in `TABLE_PENDING_DECISIONS` (`L95.F.1`).
    /// 2. Sets `live_state = AwaitingDecision` and `unread_badge = DecisionRequired` (`L95.A.1`).
    /// 3. Evaluates [`DecisionAndAttentionHub::on_decision_required`] and broadcasts
    ///    [`ChatEvent::AttentionAlert`] + OS notifications when unfocused (`L95.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or store persistence fails.
    pub async fn record_pending_decision(
        &self,
        conv_id: &ConversationId,
        decision: PendingDecisionKind,
        suspended_turn_context: Option<String>,
    ) -> Result<ConversationSummary, ChatError> {
        if self.inner.overview_index.get(conv_id).is_none() {
            self.sync_overview_from_store().await?;
        }
        let now_ms = current_timestamp_millis();
        let record = PendingDecisionRecord::new(
            conv_id.clone(),
            decision.clone(),
            now_ms,
            suspended_turn_context,
        );
        self.inner
            .runtime_persistence
            .redb_store
            .save_pending_decision(&record)
            .await?;
        let preview = decision.summary_text();
        let updated = self
            .inner
            .overview_index
            .set_live_state(
                conv_id,
                ConversationLiveState::AwaitingDecision {
                    decision: decision.clone(),
                    since_ms: now_ms,
                },
                Some(preview),
            )
            .ok_or_else(|| ChatError::ConversationNotFound {
                id: conv_id.clone(),
            })?;
        let saved = self.persist_and_broadcast_summary(updated).await?;
        let is_focused = self.inner.overview_index.is_focused(conv_id);
        if let Some(alert) = self
            .inner
            .attention_hub
            .on_decision_required(&saved, &decision, is_focused)
            && let Err(send_err) = self.inner.event_tx.send(ChatEvent::AttentionAlert {
                alert: Box::new(alert),
            })
        {
            tracing::trace!(error = %send_err, "no active AttentionAlert subscribers");
        }
        Ok(saved)
    }

    /// Records completion of an assistant turn on `conv_id`, updating `unread_turn_count` and
    /// `UnreadBadgeKind::CompletedUnread` when unfocused (`L95.C.1`) and firing
    /// [`DecisionAndAttentionHub::on_turn_completed`] (`L95.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or persistence fails.
    pub async fn record_background_turn_completed(
        &self,
        conv_id: &ConversationId,
        assistant_preview: Option<&str>,
        duration_secs: u64,
    ) -> Result<ConversationSummary, ChatError> {
        if self.inner.overview_index.get(conv_id).is_none() {
            match self.get_conversation(conv_id).await {
                Ok(tree) => {
                    let merged = self.inner.overview_index.upsert_from_store(tree.summary());
                    tracing::trace!(conv = %merged.id, "refreshed overview entry");
                }
                Err(_err) => {
                    self.sync_overview_from_store().await?;
                }
            }
        }
        let is_focused = self.inner.overview_index.is_focused(conv_id);
        let updated = self
            .inner
            .overview_index
            .record_turn_completed(conv_id, assistant_preview)
            .ok_or_else(|| ChatError::ConversationNotFound {
                id: conv_id.clone(),
            })?;
        let saved = self.persist_and_broadcast_summary(updated).await?;
        if let Some(alert) =
            self.inner
                .attention_hub
                .on_turn_completed(&saved, duration_secs, is_focused)
            && let Err(send_err) = self.inner.event_tx.send(ChatEvent::AttentionAlert {
                alert: Box::new(alert),
            })
        {
            tracing::trace!(error = %send_err, "no active AttentionAlert subscribers");
        }
        Ok(saved)
    }

    /// Responds to a pending `ask_question` or decision gate on `conv_id` (`L95.B.1`):
    /// 1. Delivers the answer to `execution_context.question_broker` if an in-process turn is waiting.
    /// 2. Removes the [`PendingDecisionRecord`] from `TABLE_PENDING_DECISIONS` in `RedbTrajectoryStore`.
    /// 3. Appends the user's answer (and any cold-resumed assistant continuation) to the conversation
    ///    tree so cross-process (`CLI <-> Flutter`) and post-restart continuations complete seamlessly.
    /// 4. Transitions `live_state` out of `AwaitingDecision` and clears active attention alerts.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or no matching pending question exists.
    pub async fn respond_to_question(
        &self,
        conv_id: &ConversationId,
        question_id: Option<&str>,
        answer_text: &str,
    ) -> Result<ConversationSummary, ChatError> {
        let trimmed = answer_text.trim();
        if trimmed.starts_with('{') {
            match serde_json::from_str::<flm_agent::UserQuestionAnswer>(trimmed) {
                Ok(mut parsed) => {
                    if parsed.question_id.trim().is_empty()
                        && let Some(qid) = question_id
                    {
                        parsed.question_id = qid.to_owned();
                    }
                    return self.respond_to_question_structured(conv_id, parsed).await;
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "answer_text started with '{{' but is not a JSON UserQuestionAnswer; treating as plain text"
                    );
                }
            }
        }
        let skipped = trimmed.eq_ignore_ascii_case("skip");
        self.respond_to_question_structured(
            conv_id,
            flm_agent::UserQuestionAnswer {
                question_id: question_id.map_or_else(String::new, str::to_owned),
                selected_options: if skipped {
                    Vec::new()
                } else {
                    vec![trimmed.to_owned()]
                },
                write_in_text: if skipped {
                    None
                } else {
                    Some(trimmed.to_owned())
                },
                skipped,
                per_question_answers: Vec::new(),
            },
        )
        .await
    }

    /// Responds to a pending `ask_question` or decision gate on `conv_id` with a structured
    /// [`flm_agent::UserQuestionAnswer`] (`L95.B.1`):
    /// 1. Delivers the structured answer to `execution_context.question_broker` if an in-process turn is waiting,
    ///    transitioning `live_state` to `ConversationLiveState::Inferring` while the turn resumes.
    /// 2. Removes the [`PendingDecisionRecord`] from `TABLE_PENDING_DECISIONS` in `RedbTrajectoryStore`.
    /// 3. For cold-restarted or cross-surface (`Flutter <-> CLI`) handoff turns (`!answered_in_memory`),
    ///    drives a real LLM continuation turn via `self.send(...)` (or applies `suspended_turn_context`
    ///    when deterministic continuation context is attached) and persists to `RedbTrajectoryStore`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` is not found or no matching pending question exists.
    pub async fn respond_to_question_structured(
        &self,
        conv_id: &ConversationId,
        mut answer: flm_agent::UserQuestionAnswer,
    ) -> Result<ConversationSummary, ChatError> {
        let changed = self.sync_if_store_generation_changed().await?;
        tracing::trace!(
            changed,
            "checked store generation before resolving question"
        );
        let (target_qid, mut suspended_context) = self
            .resolve_pending_question_target(conv_id, &answer.question_id)
            .await?;
        answer.question_id.clone_from(&target_qid);

        let answer_summary = summarize_question_answer(&answer);

        // 1. Deliver to the unified in-process UserQuestionBroker if an active turn is parked on it.
        let answered_in_memory = matches!(
            self.inner
                .execution_context
                .question_broker
                .submit_answer(answer),
            Ok(())
        );

        // 2. Remove from TABLE_PENDING_DECISIONS in RedbTrajectoryStore.
        let redb = &self.inner.runtime_persistence.redb_store;
        if let Some(removed) = redb.remove_pending_decision(&target_qid).await?
            && suspended_context.is_none()
        {
            suspended_context = removed.suspended_turn_context;
        }

        self.inner.attention_hub.dismiss_for_conversation(conv_id);

        if answered_in_memory {
            let updated = self
                .inner
                .overview_index
                .set_live_state(
                    conv_id,
                    ConversationLiveState::Inferring {
                        phase: "Resuming turn".to_owned(),
                        tokens_generated: 0,
                    },
                    Some(format!("Answered: {answer_summary}")),
                )
                .ok_or_else(|| ChatError::ConversationNotFound {
                    id: conv_id.clone(),
                })?;
            return self.persist_and_broadcast_summary(updated).await;
        }

        // 3. Post-restart or cross-surface (`Flutter <-> CLI`) continuation:
        if let Some(cleared) = self.inner.overview_index.set_live_state(
            conv_id,
            ConversationLiveState::Idle,
            Some(format!("Answered: {answer_summary}")),
        ) {
            let persisted = self.persist_and_broadcast_summary(cleared).await?;
            tracing::trace!(conv = %persisted.id, "persisted cleared pending question summary");
        }
        self.execute_cold_question_continuation(
            conv_id,
            &target_qid,
            &answer_summary,
            suspended_context,
        )
        .await?;

        let updated = self
            .inner
            .overview_index
            .set_live_state(
                conv_id,
                ConversationLiveState::Idle,
                Some(format!("Answered: {answer_summary}")),
            )
            .ok_or_else(|| ChatError::ConversationNotFound {
                id: conv_id.clone(),
            })?;
        self.persist_and_broadcast_summary(updated).await
    }

    async fn resolve_pending_question_target(
        &self,
        conv_id: &ConversationId,
        raw_question_id: &str,
    ) -> Result<(String, Option<String>), ChatError> {
        let redb = &self.inner.runtime_persistence.redb_store;
        let requested_qid = if raw_question_id.trim().is_empty() {
            None
        } else {
            Some(raw_question_id.to_owned())
        };
        let mut resolved_id: Option<String> = requested_qid;
        let mut suspended_context: Option<String> = None;

        let pending = redb
            .list_pending_decisions_for_conversation(conv_id)
            .await?;
        if let Some(rec) = pending.iter().find(|r| {
            resolved_id
                .as_deref()
                .is_none_or(|qid| r.decision_id == qid)
        }) {
            resolved_id = Some(rec.decision_id.clone());
            suspended_context.clone_from(&rec.suspended_turn_context);
        }

        if resolved_id.is_none()
            && let Some(summary) = self.inner.overview_index.get(conv_id)
            && let ConversationLiveState::AwaitingDecision { ref decision, .. } = summary.live_state
        {
            resolved_id = Some(decision.decision_id().to_owned());
        }

        let target_qid = resolved_id.ok_or_else(|| ChatError::InvalidArgument {
            reason: format!(
                "no pending question or decision found for conversation `{}`",
                conv_id.as_str()
            ),
        })?;
        Ok((target_qid, suspended_context))
    }

    async fn execute_cold_question_continuation(
        &self,
        conv_id: &ConversationId,
        target_qid: &str,
        answer_summary: &str,
        suspended_context: Option<String>,
    ) -> Result<(), ChatError> {
        let pre_tree = self.get_conversation(conv_id).await?;
        let formatted_prompt = format!("[Answer to {target_qid}]: {answer_summary}");

        if let Some(cont) = suspended_context {
            let mut tree = pre_tree;
            let user_msg_id = tree.append_user_message(formatted_prompt, Vec::new())?;
            let asst_msg_id =
                tree.append_assistant_message(format!("{cont} (Selected: {answer_summary})"))?;
            tracing::debug!(
                ?user_msg_id,
                ?asst_msg_id,
                "Appended suspended answer to conversation tree"
            );
            self.save_conversation(conv_id, tree).await?;
            return Ok(());
        }

        let mut produced_llm_output = false;
        match Box::pin(self.send(
            conv_id.clone(),
            crate::types::UserInput::text(&formatted_prompt),
        ))
        .await
        {
            Ok(mut turn_stream) => {
                while let Some(ev) = turn_stream.next().await {
                    match ev {
                        ChatEvent::Delta { ref text }
                        | ChatEvent::AssistantDelta { ref text, .. }
                            if !text.trim().is_empty() =>
                        {
                            produced_llm_output = true;
                        }
                        ChatEvent::Done { .. } | ChatEvent::Error { .. } => break,
                        _ => {}
                    }
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to send continuation turn on answer");
            }
        }
        if !produced_llm_output {
            let mut tree = match self.get_conversation(conv_id).await {
                Ok(latest) => latest,
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        "Failed reloading latest conversation after empty continuation; using pre_tree"
                    );
                    pre_tree
                }
            };
            if !leaf_or_parent_contains_prompt(&tree, &formatted_prompt) {
                let user_msg_id = tree.append_user_message(formatted_prompt, Vec::new())?;
                tracing::debug!(
                    ?user_msg_id,
                    "Appended fallback user message after empty LLM continuation"
                );
                self.save_conversation(conv_id, tree).await?;
            }
        }
        Ok(())
    }

    /// Exports a self-contained `flm-handoff://v1/<base64url>` capsule for `conv_id` (`L95.F.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `conv_id` cannot be loaded or serialized.
    pub async fn export_conversation_handoff(
        &self,
        conv_id: &ConversationId,
    ) -> Result<String, ChatError> {
        self.sync_overview_from_store().await?;
        let tree = self.get_conversation(conv_id).await?;
        let mut summary = self
            .inner
            .overview_index
            .get(conv_id)
            .unwrap_or_else(|| tree.summary());
        let pending_decisions = self
            .inner
            .runtime_persistence
            .redb_store
            .list_pending_decisions_for_conversation(conv_id)
            .await?;
        if let Some(last_dec) = pending_decisions.last() {
            summary.live_state = ConversationLiveState::AwaitingDecision {
                decision: last_dec.decision.clone(),
                since_ms: last_dec.created_at_ms,
            };
            summary.unread_badge = UnreadBadgeKind::DecisionRequired;
        }
        let now_ms = current_timestamp_millis();
        let capsule = ConversationHandoffCapsule {
            version: HANDOFF_CAPSULE_VERSION,
            exported_at_ms: now_ms,
            summary,
            tree,
            pending_decisions,
            subagent_snapshots: Vec::new(),
            bookmarks: Vec::new(),
        };
        capsule.to_handoff_uri()
    }

    /// Imports (or merges via CRDT `MergeKeepNewer` if `conv_id` already exists locally) a
    /// `flm-handoff://v1/<base64url>` capsule into the local `RedbTrajectoryStore` and
    /// [`ConversationOverviewIndex`] (`L95.F.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the handoff URI is malformed, fails SHA-256 verification, or
    /// cannot be persisted.
    pub async fn import_conversation_handoff(
        &self,
        handoff_uri: &str,
    ) -> Result<ConversationHandoffCapsule, ChatError> {
        let incoming = ConversationHandoffCapsule::salvage_from_handoff_uri(handoff_uri)?;
        let conv_id = incoming.summary.id.clone();
        self.sync_overview_from_store().await?;

        let redb = &self.inner.runtime_persistence.redb_store;
        let merged = match self.get_conversation(&conv_id).await {
            Ok(local_tree) => {
                let local_summary = self
                    .inner
                    .overview_index
                    .get(&conv_id)
                    .unwrap_or_else(|| local_tree.summary());
                let local_decisions = redb
                    .list_pending_decisions_for_conversation(&conv_id)
                    .await?;
                let local_capsule = ConversationHandoffCapsule {
                    version: HANDOFF_CAPSULE_VERSION,
                    exported_at_ms: local_summary.effective_activity_ms(),
                    summary: local_summary,
                    tree: local_tree,
                    pending_decisions: local_decisions.clone(),
                    subagent_snapshots: Vec::new(),
                    bookmarks: Vec::new(),
                };
                let m = merge_handoff_capsules(&local_capsule, &incoming)?;
                for old_dec in &local_decisions {
                    if !m
                        .pending_decisions
                        .iter()
                        .any(|d| d.decision_id == old_dec.decision_id)
                    {
                        let removed_opt =
                            redb.remove_pending_decision(&old_dec.decision_id).await?;
                        tracing::trace!(was_removed = removed_opt.is_some(), decision = %old_dec.decision_id, "removed stale pending decision");
                    }
                }
                m
            }
            Err(err) => {
                tracing::debug!(error = %err, "no existing conversation found during merge; using incoming tree");
                incoming
            }
        };

        self.save_conversation(&conv_id, merged.tree.clone())
            .await?;
        for dec in &merged.pending_decisions {
            redb.save_pending_decision(dec).await?;
        }
        let saved_summary = self
            .persist_and_broadcast_summary(merged.summary.clone())
            .await?;
        tracing::trace!(conv = %saved_summary.id, "persisted merged overview summary");
        Ok(merged)
    }

    /// Handles `/answer <text>`, `/copy`, and `/paste <flm-handoff://v1/...>` slash commands across
    /// both CLI and Flutter surfaces (`L95.B.1`, `L95.F.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if executing `/answer`, `/copy`, or `/paste` fails.
    pub async fn try_execute_handoff_or_answer_slash_command(
        &self,
        conv_id: &ConversationId,
        cmd_str: &str,
    ) -> Result<Option<crate::slash_outcome::SlashCommandOutcome>, ChatError> {
        let trimmed = cmd_str.trim();
        if let Some(rest) = trimmed.strip_prefix("/answer") {
            let answer_text = rest.trim();
            if answer_text.is_empty() {
                return Err(ChatError::InvalidArgument {
                    reason: "usage: /answer <response text>".to_owned(),
                });
            }
            let summary = self.respond_to_question(conv_id, None, answer_text).await?;
            return Ok(Some(crate::slash_outcome::SlashCommandOutcome::Message(
                format!(
                    "Answered decision on `{}` ({}): {answer_text}",
                    summary.id.as_str(),
                    summary.title
                ),
            )));
        }
        if trimmed.eq_ignore_ascii_case("/handoff") {
            let uri = self.export_conversation_handoff(conv_id).await?;
            return Ok(Some(crate::slash_outcome::SlashCommandOutcome::Message(
                uri,
            )));
        }
        if let Some(rest) = trimmed.strip_prefix("/paste") {
            let uri = rest.trim();
            if uri.is_empty() {
                return Err(ChatError::InvalidArgument {
                    reason: "usage: /paste flm-handoff://v1/<base64url>".to_owned(),
                });
            }
            let capsule = self.import_conversation_handoff(uri).await?;
            return Ok(Some(crate::slash_outcome::SlashCommandOutcome::Message(
                format!(
                    "Imported handoff capsule for `{}` ({} messages, state: {:?})",
                    capsule.summary.id.as_str(),
                    capsule.summary.message_count,
                    capsule.summary.live_state
                ),
            )));
        }
        if trimmed.starts_with(crate::handoff_capsule::HANDOFF_URI_PREFIX) {
            let capsule = self.import_conversation_handoff(trimmed).await?;
            return Ok(Some(crate::slash_outcome::SlashCommandOutcome::Message(
                format!(
                    "Imported handoff capsule for `{}` ({} messages, state: {:?})",
                    capsule.summary.id.as_str(),
                    capsule.summary.message_count,
                    capsule.summary.live_state
                ),
            )));
        }
        Ok(None)
    }

    pub(crate) async fn start_turn_for_run(
        &self,
        spec: RunSpec,
        tree: ConversationTree,
        asst_msg_id: MessageId,
    ) -> Result<StartedTurn, ChatError> {
        #[cfg(feature = "local-inference")]
        {
            self.start_turn_for_run_with_shortcut(spec, tree, asst_msg_id, None)
                .await
        }
        #[cfg(not(feature = "local-inference"))]
        {
            self.start_turn_for_run_inner(spec, tree, asst_msg_id).await
        }
    }

    #[cfg(feature = "local-inference")]
    pub(crate) async fn start_turn_for_run_with_shortcut(
        &self,
        spec: RunSpec,
        tree: ConversationTree,
        asst_msg_id: MessageId,
        direct_reply_shortcut: Option<flm_runtime::DirectReplyShortcut>,
    ) -> Result<StartedTurn, ChatError> {
        self.start_turn_for_run_impl(spec, tree, asst_msg_id, direct_reply_shortcut)
            .await
    }

    #[cfg(not(feature = "local-inference"))]
    pub(crate) async fn start_turn_for_run_inner(
        &self,
        spec: RunSpec,
        tree: ConversationTree,
        asst_msg_id: MessageId,
    ) -> Result<StartedTurn, ChatError> {
        self.start_turn_for_run_impl(spec, tree, asst_msg_id).await
    }

    async fn start_turn_for_run_impl(
        &self,
        spec: RunSpec,
        tree: ConversationTree,
        asst_msg_id: MessageId,
        #[cfg(feature = "local-inference")] direct_reply_shortcut: Option<
            flm_runtime::DirectReplyShortcut,
        >,
    ) -> Result<StartedTurn, ChatError> {
        let _scoped_loop = self.bind_conversation_observation_scope(&spec.conversation);
        let run_id = RunId::generate();
        let turn_id = TurnId::new(uuid::Uuid::new_v4().to_string());
        let cancel_token = flm_agent::CancellationToken::new();
        let (control_tx, control_rx) = mpsc::channel(crate::turn_control::TURN_CONTROL_CAPACITY);

        let handle = RunHandle::with_token(
            run_id.clone(),
            turn_id.clone(),
            cancel_token.clone(),
            spec.clone(),
        );
        self.inner
            .run_registry
            .register(Arc::clone(&handle.snapshot))
            .await;
        self.inner
            .active_runs
            .lock()
            .await
            .insert(run_id.clone(), handle);

        let (stream_tx, stream_rx) = mpsc::channel(DEFAULT_CHANNEL_CAPACITY);
        let app_inner = Arc::clone(&self.inner);
        let conv_id = spec.conversation.clone();
        let run_id_clone = run_id.clone();
        let turn_id_clone = turn_id.clone();

        let pre_commit_buffer = if self.is_session_ephemeral(&conv_id, spec.mode) {
            self.inner.save_ephemeral_tree(&conv_id, tree.clone());
            None
        } else {
            Some(
                crate::crash_resume::persist_before_turn_generation(
                    &self.inner,
                    &conv_id,
                    &tree,
                    &turn_id,
                    spec.model.model.as_str(),
                )
                .await?,
            )
        };

        let initial_summary = tree.summary();
        let initial_preview = initial_summary.last_message_preview.clone();
        let merged_initial = self.inner.overview_index.upsert_from_store(initial_summary);
        tracing::trace!(conv = %merged_initial.id, "seeded initial overview summary");
        self.inner.update_and_broadcast_live_state(
            &conv_id,
            ConversationLiveState::Inferring {
                phase: crate::overview::STATUS_LABEL_RUNNING.to_owned(),
                tokens_generated: 0,
            },
            initial_preview,
        );

        crate::turn_control::spawn_turn_task(
            &self.inner,
            turn_id.clone(),
            crate::turn_exec::RunTurnArgs {
                app: app_inner,
                conv_id,
                tree,
                turn_id: turn_id_clone,
                asst_msg_id,
                cancel_token: cancel_token.clone(),
                control_rx: Some(control_rx),
                stream_tx,
                run_id: Some(run_id_clone),
                pre_commit_buffer,
                resume_checkpoint: None,
                #[cfg(feature = "local-inference")]
                direct_reply_shortcut,
            },
            cancel_token,
            control_tx,
        )
        .await;

        Ok(StartedTurn {
            turn_id,
            run_id,
            stream: TurnStream::new(stream_rx),
        })
    }

    /// Return the `Zone 0c` metadata-only skill catalog discovered at `t = 0` (`L79.A.2`).
    #[must_use]
    pub fn zone_0c_skill_catalog(&self) -> String {
        self.inner.zone_0c_skill_catalog()
    }

    /// Returns the progressive [`flm_agent::skills::SkillLoader`] attached to this `ChatApp` (`L79.A.2`).
    #[must_use]
    pub fn skill_loader(&self) -> &std::sync::RwLock<flm_agent::skills::SkillLoader> {
        &self.inner.subsystems.skill_loader
    }

    /// Returns the content-addressed [`crate::checkpoint::WorkspaceCheckpointManager`] (`L27.11`).
    #[must_use]
    pub fn checkpoint_manager(&self) -> &Arc<crate::checkpoint::WorkspaceCheckpointManager> {
        &self.inner.checkpoint_manager
    }

    /// Returns the shared [`crate::terminal::TerminalSessionHub`] (`L92.B.1`).
    #[must_use]
    pub fn terminal_hub(&self) -> &Arc<crate::terminal::TerminalSessionHub> {
        &self.inner.terminal_hub
    }
}

impl ChatAppInner {
    /// Updates the live execution state of `conv_id` in `overview_index` and broadcasts
    /// [`ChatEvent::ConversationSummaryUpdated`] on `self.event_tx` (`L95.A.1`).
    pub(crate) fn update_and_broadcast_live_state(
        &self,
        conv_id: &ConversationId,
        live_state: ConversationLiveState,
        preview: Option<String>,
    ) -> Option<ConversationSummary> {
        let updated = self
            .overview_index
            .set_live_state(conv_id, live_state, preview)?;
        if let Err(send_err) = self.event_tx.send(ChatEvent::ConversationSummaryUpdated {
            summary: Box::new(updated.clone()),
        }) {
            tracing::trace!(error = %send_err, "no active ConversationSummaryUpdated subscribers");
        }
        Some(updated)
    }

    /// Counts currently active background child/subagent runs associated with `conv_id` or `parent_run_id`.
    pub(crate) async fn active_subagents_for_conversation(
        &self,
        conv_id: &ConversationId,
        parent_run_id: Option<&RunId>,
    ) -> usize {
        let snapshots = self.run_registry.list_snapshots().await;
        snapshots
            .into_iter()
            .filter(|s| {
                s.status.is_in_flight()
                    && ((s.spec.conversation == *conv_id && s.spec.parent.is_some())
                        || (parent_run_id.is_some() && s.spec.parent.as_ref() == parent_run_id))
            })
            .count()
    }

    /// Return the `Zone 0c` metadata-only skill catalog discovered at `t = 0` (`L79.A.2`).
    #[must_use]
    pub(crate) fn zone_0c_skill_catalog(&self) -> String {
        match self.subsystems.skill_loader.read() {
            Ok(loader) => {
                loader.render_zone_0c_catalog(&self.subsystems.zone_0c_skills.injected_skills)
            }
            Err(poisoned) => poisoned
                .into_inner()
                .render_zone_0c_catalog(&self.subsystems.zone_0c_skills.injected_skills),
        }
    }
}

fn summarize_question_answer(answer: &flm_agent::UserQuestionAnswer) -> String {
    if answer.skipped {
        "Skipped".to_owned()
    } else if let Some(ref text) = answer.write_in_text
        && !text.trim().is_empty()
    {
        text.trim().to_owned()
    } else if !answer.selected_options.is_empty() {
        answer.selected_options.join(", ")
    } else {
        String::new()
    }
}

fn leaf_or_parent_contains_prompt(tree: &ConversationTree, formatted_prompt: &str) -> bool {
    if let Some(ref cursor_id) = tree.cursor
        && let Some(leaf) = tree.nodes.get(cursor_id)
    {
        if leaf.content_text().contains(formatted_prompt) {
            return true;
        }
        if let Some(ref parent_id) = leaf.parent
            && let Some(parent_node) = tree.nodes.get(parent_id)
            && parent_node.content_text().contains(formatted_prompt)
        {
            return true;
        }
    }
    false
}
