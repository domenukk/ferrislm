#![forbid(unsafe_code)]
//! Orthogonal ephemeral session privacy (`[ext]."session.ephemeral"` + [`SessionExecutionMode::Anonymous`]).
//!
//! Decouples tool permission posture (`PlanReadOnly`, `Standard`, `Yolo`, `Anonymous`) from
//! non-persistence so any execution mode can run strictly in RAM without writing conversation
//! snapshots, event logs, overview index entries, recovery checkpoints, or vault memories to disk.

use flm_config::{SessionExecutionMode, ext_registry::is_session_ephemeral_enabled};

use super::{ChatApp, ChatAppInner};
use crate::{
    events::ChatEvent,
    names::INCOGNITO_CONVERSATION_ID_PREFIX,
    tree::ConversationTree,
    types::{ConversationId, ConversationSummary, PresetId},
};

impl ChatAppInner {
    /// Returns `true` when `[ext]."session.ephemeral"` is `"true"` (or boolean `true`) in live
    /// config (falling back to cold-start config if the snapshot lock is unavailable).
    #[must_use]
    pub fn is_live_session_ephemeral(&self) -> bool {
        match self.config_service.snapshot() {
            Ok(snap) => is_session_ephemeral_enabled(&snap.config.ext),
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "config_service snapshot unavailable when reading session.ephemeral; using cold-start ext"
                );
                is_session_ephemeral_enabled(&self.config.agent_config.ext)
            }
        }
    }

    /// Resolves the effective [`SessionExecutionMode`] for `conv_id` from incognito naming,
    /// per-conversation overrides, and live `[execution].default_mode`.
    #[must_use]
    pub fn effective_session_mode(&self, conv_id: &ConversationId) -> SessionExecutionMode {
        if conv_id
            .as_str()
            .starts_with(INCOGNITO_CONVERSATION_ID_PREFIX)
        {
            return SessionExecutionMode::Anonymous;
        }
        if let Some(override_mode) = self.effective_execution_mode_override(conv_id) {
            return override_mode;
        }
        match self.config_service.snapshot() {
            Ok(snap) => snap.config.execution.default_mode,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "config_service snapshot unavailable when reading execution.default_mode"
                );
                self.config.agent_config.execution.default_mode
            }
        }
    }

    /// Returns `true` when `conv_id` running under `mode` must skip all disk persistence.
    ///
    /// Evaluates to `true` when:
    /// - `mode == SessionExecutionMode::Anonymous`,
    /// - `conv_id` is an `incognito*` conversation or has an explicit `Anonymous` mode override,
    /// - `conv_id` was explicitly created or marked as ephemeral, OR
    /// - live `[ext]."session.ephemeral"` is `"true"`.
    #[must_use]
    pub fn is_session_ephemeral(
        &self,
        conv_id: &ConversationId,
        mode: SessionExecutionMode,
    ) -> bool {
        if mode == SessionExecutionMode::Anonymous
            || conv_id
                .as_str()
                .starts_with(INCOGNITO_CONVERSATION_ID_PREFIX)
            || self.effective_execution_mode_override(conv_id)
                == Some(SessionExecutionMode::Anonymous)
            || self.is_live_session_ephemeral()
        {
            return true;
        }
        self.runtime_persistence
            .ephemeral_conversations
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .contains_key(conv_id)
            || self
                .runtime_persistence
                .ephemeral_conversation_ids
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .contains(conv_id)
    }

    /// Returns `true` when `conv_id` is ephemeral under its currently resolved execution mode.
    #[must_use]
    pub fn is_conversation_ephemeral(&self, conv_id: &ConversationId) -> bool {
        let mode = self.effective_session_mode(conv_id);
        self.is_session_ephemeral(conv_id, mode)
    }

    /// Returns `true` when `conv_id` was created in or pinned to the RAM-only ephemeral table.
    #[must_use]
    pub fn is_pinned_ephemeral_id(&self, conv_id: &ConversationId) -> bool {
        conv_id
            .as_str()
            .starts_with(INCOGNITO_CONVERSATION_ID_PREFIX)
            || self.effective_execution_mode_override(conv_id)
                == Some(SessionExecutionMode::Anonymous)
            || self
                .runtime_persistence
                .ephemeral_conversations
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .contains_key(conv_id)
            || self
                .runtime_persistence
                .ephemeral_conversation_ids
                .read()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
                .contains(conv_id)
    }

    /// Explicitly toggles per-conversation ephemeral privacy on `conv_id`.
    pub fn set_conversation_ephemeral(&self, conv_id: &ConversationId, ephemeral: bool) {
        let mut ids = self
            .runtime_persistence
            .ephemeral_conversation_ids
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        if ephemeral {
            ids.insert(conv_id.clone());
        } else {
            ids.remove(conv_id);
        }
    }

    /// Creates a new conversation strictly in RAM without touching the store actor or `redb`.
    #[must_use]
    pub(crate) fn create_ephemeral_tree(
        &self,
        preset: PresetId,
    ) -> (ConversationId, ConversationTree) {
        let id = ConversationId::new(uuid::Uuid::new_v4().to_string());
        let tree = ConversationTree::new(id.clone(), preset);
        self.runtime_persistence
            .ephemeral_conversation_ids
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .insert(id.clone());
        self.runtime_persistence
            .ephemeral_conversations
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .insert(id.clone(), tree.clone());
        (id, tree)
    }

    /// Loads an ephemeral conversation tree from RAM if present.
    #[must_use]
    pub(crate) fn load_ephemeral_tree(&self, id: &ConversationId) -> Option<ConversationTree> {
        self.runtime_persistence
            .ephemeral_conversations
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .get(id)
            .cloned()
    }

    /// Stores an updated conversation tree strictly in RAM (zero disk writes).
    pub(crate) fn save_ephemeral_tree(&self, id: &ConversationId, tree: ConversationTree) {
        self.runtime_persistence
            .ephemeral_conversations
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .insert(id.clone(), tree);
    }

    /// Updates an ephemeral conversation's title strictly in RAM, returning `true` if found.
    pub(crate) fn update_ephemeral_tree_title(&self, id: &ConversationId, title: &str) -> bool {
        let mut guard = self
            .runtime_persistence
            .ephemeral_conversations
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        if let Some(tree) = guard.get_mut(id) {
            title.clone_into(&mut tree.title);
            true
        } else {
            false
        }
    }

    /// Removes any in-memory state held for an ephemeral conversation, returning `true` if present.
    pub(crate) fn remove_ephemeral_tree(&self, id: &ConversationId) -> bool {
        let removed_flag = self
            .runtime_persistence
            .ephemeral_conversation_ids
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .remove(id);
        let removed_tree = self
            .runtime_persistence
            .ephemeral_conversations
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .remove(id)
            .is_some();
        removed_flag || removed_tree
    }

    /// Broadcasts an updated overview summary in memory without touching `redb`.
    pub(crate) fn replace_and_broadcast_ephemeral_summary(
        &self,
        summary: ConversationSummary,
    ) -> ConversationSummary {
        let replaced = self.overview_index.replace_summary(summary);
        if let Err(err) = self.event_tx.send(ChatEvent::ConversationSummaryUpdated {
            summary: Box::new(replaced.clone()),
        }) {
            tracing::trace!(error = %err, "no listeners for ephemeral ConversationSummaryUpdated");
        }
        replaced
    }
}

impl ChatApp {
    /// Returns `true` when `conv_id` running under `mode` is ephemeral (saves nothing to disk).
    ///
    /// Evaluates to `true` when `mode == SessionExecutionMode::Anonymous`, when `conv_id` is
    /// marked ephemeral, or when `[ext]."session.ephemeral"` is `"true"` in live config.
    #[must_use]
    pub fn is_session_ephemeral(
        &self,
        conv_id: &ConversationId,
        mode: SessionExecutionMode,
    ) -> bool {
        self.inner.is_session_ephemeral(conv_id, mode)
    }

    /// Returns `true` when `conv_id` is ephemeral under its currently resolved execution mode.
    #[must_use]
    pub fn is_conversation_ephemeral(&self, conv_id: &ConversationId) -> bool {
        self.inner.is_conversation_ephemeral(conv_id)
    }

    /// Explicitly sets or clears the per-conversation ephemeral privacy flag on `conv_id`.
    pub fn set_conversation_ephemeral(&self, conv_id: &ConversationId, ephemeral: bool) {
        self.inner.set_conversation_ephemeral(conv_id, ephemeral);
    }

    pub(crate) async fn save_conversation_impl(
        &self,
        id: &ConversationId,
        mut tree: ConversationTree,
    ) -> Result<(), crate::error::ChatError> {
        use tokio::sync::oneshot;

        use crate::{error::ChatError, store_actor::ActorCommand};

        if self.cancel_speculative_prefill(id) {
            tracing::trace!(%id, "cancelled speculative prefill before saving conversation");
        }
        self.inner
            .runtime_persistence
            .sync_tree_metadata_on_save(&mut tree);
        self.inner.sync_tree_to_mailbox_hub(&tree);
        let summary = tree.summary();
        if self.is_conversation_ephemeral(id) {
            self.inner.save_ephemeral_tree(id, tree);
            let _sum = self.inner.replace_and_broadcast_ephemeral_summary(summary);
            return Ok(());
        }
        let (reply, rx) = oneshot::channel();
        self.inner
            .actor_tx
            .send(ActorCommand::SaveConversation {
                id: id.clone(),
                tree: Box::new(tree),
                events: Vec::new(),
                reply,
            })
            .await
            .map_err(|e| ChatError::Store {
                details: format!("store actor channel closed: {e}"),
            })?;
        rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })??;
        let merged = self.inner.overview_index.upsert_from_store(summary);
        tracing::trace!(id = %merged.id, "updated overview index after saving conversation");
        Ok(())
    }

    pub(crate) async fn delete_conversation_impl(
        &self,
        id: &ConversationId,
    ) -> Result<(), crate::error::ChatError> {
        use tokio::sync::oneshot;

        use crate::{app_queue, error::ChatError, store_actor::ActorCommand};

        if self.cancel_speculative_prefill(id) {
            tracing::trace!(%id, "cancelled speculative prefill before deleting conversation");
        }
        if self.inner.remove_ephemeral_tree(id) {
            app_queue::cancel_active_watcher(self.inner.app_id, id);
            let _removed = self
                .inner
                .execution_context
                .mailbox_hub
                .remove_trajectory(id.as_str());
            self.inner.overview_index.remove(id);
            return Ok(());
        }
        let (reply, rx) = oneshot::channel();
        self.inner
            .actor_tx
            .send(ActorCommand::DeleteConversation {
                id: id.clone(),
                reply,
            })
            .await
            .map_err(|e| ChatError::Store {
                details: format!("store actor channel closed: {e}"),
            })?;
        rx.await.map_err(|e| ChatError::Internal {
            details: format!("oneshot response dropped: {e}"),
        })??;
        app_queue::cancel_active_watcher(self.inner.app_id, id);
        let _removed = self
            .inner
            .execution_context
            .mailbox_hub
            .remove_trajectory(id.as_str());
        self.inner.overview_index.remove(id);
        Ok(())
    }
}
