//! Sharded mutation, single-conversation write-isolation, turn-queue, recovery, and reset
//! operations for [`super::OpfsChatStore`].

use std::collections::BTreeSet;

use super::{
    MSG_CHAT_STORE_LOCK_POISONED, OpfsChatStore, io,
    layout::{self, ChatStorePaths},
    types::{
        ValidatedConversationId, WebChatStoreIndex, WebChatStoreSnapshot, WebPersistedConversation,
        WebPersistedNodeStatus, WebPersistedQueuedTurn, WebPersistedSessionState,
    },
};
use crate::error::{Result, WebError};

struct SnapshotSyncDiff {
    removed_ids: Vec<String>,
    changed_ids: BTreeSet<String>,
}

struct DeleteConversationPlan {
    next_index: Option<WebChatStoreIndex>,
    was_active: bool,
}

struct DequeuedTurnUpdate {
    updated_conversation: WebPersistedConversation,
    popped_turn: WebPersistedQueuedTurn,
}

impl OpfsChatStore {
    /// Transitions any `InProgress` or `Paused` trajectory nodes to `Interrupted` on boot/reload
    /// recovery while preserving accumulated partial assistant content, reasoning traces, and tool
    /// calls, rewriting ONLY the modified conversation shards (and `chat/index.json` when
    /// `session.in_flight` changed).
    ///
    /// # Errors
    /// Returns [`WebError`] if reading or persisting the recovered state fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn recover_interrupted_in_flight_turns(&self) -> Result<WebChatStoreSnapshot> {
        let mut snap = self.reload_from_disk_async().await?;
        let session_dirty = snap.session.in_flight.take().is_some();
        let mut dirty_conv_ids = Vec::new();
        for (conv_id, conv) in &mut snap.conversations {
            let had_active_turn = conv.active_turn_id.take().is_some();
            let was_paused = core::mem::replace(&mut conv.is_turn_paused, false);
            let mut conv_dirty = had_active_turn || was_paused;
            for node in &mut conv.nodes {
                if node.status == WebPersistedNodeStatus::InProgress
                    || node.status == WebPersistedNodeStatus::Paused
                {
                    node.status = WebPersistedNodeStatus::Interrupted;
                    conv_dirty = true;
                }
            }
            if conv_dirty {
                dirty_conv_ids.push(ValidatedConversationId::parse(conv_id)?);
            }
        }
        for shard_id in &dirty_conv_ids {
            let conv = snap.conversations.get(shard_id.as_str()).ok_or_else(|| {
                WebError::Opfs(format!(
                    "Dirty conversation '{shard_id}' missing during recovery"
                ))
            })?;
            self.write_shard_atomic_async(shard_id, conv).await?;
        }
        if session_dirty {
            let next_index = WebChatStoreIndex::from_snapshot(&snap)?;
            self.write_index_atomic_async(&next_index).await?;
        }
        if session_dirty || !dirty_conv_ids.is_empty() {
            let mut cache_guard = self
                .cache
                .write()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            cache_guard.clone_from(&snap);
            drop(cache_guard);
        }
        Ok(snap)
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn persist_snapshot_to_disk(&self, snapshot: &WebChatStoreSnapshot) -> Result<()> {
        layout::validate_snapshot_conversations(&self.paths.index_path, snapshot)?;
        let next_index = WebChatStoreIndex::from_snapshot(snapshot)?;

        let sync_diff = {
            let guard = self
                .cache
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            let removed_ids: Vec<String> = guard
                .conversations
                .keys()
                .filter(|id| !snapshot.conversations.contains_key(*id))
                .cloned()
                .collect();
            let changed_ids: BTreeSet<String> = snapshot
                .conversations
                .iter()
                .filter(|(id, conv)| guard.conversations.get(*id) != Some(*conv))
                .map(|(id, _conv)| id.clone())
                .collect();
            drop(guard);
            SnapshotSyncDiff {
                removed_ids,
                changed_ids,
            }
        };

        let mut retained_shard_paths = BTreeSet::new();
        for (conv_id, conv) in &snapshot.conversations {
            let shard_id = ValidatedConversationId::parse(conv_id)?;
            let shard_path = self.paths.shard_path(&shard_id);
            let needs_write = sync_diff.changed_ids.contains(conv_id)
                || !crate::opfs_handle::exists_opfs_file(&shard_path).await?;
            if needs_write {
                self.write_shard_atomic_async(&shard_id, conv).await?;
            }
            retained_shard_paths.insert(shard_path);
        }

        self.write_index_atomic_async(&next_index).await?;

        for old_id in &sync_diff.removed_ids {
            match ValidatedConversationId::parse(old_id) {
                Ok(shard_id) => self.remove_shard_and_tmp_async(&shard_id).await?,
                Err(err) => tracing::warn!(
                    conversation_id = %old_id,
                    error = %err,
                    "Skipping shard cleanup for invalid cached conversation ID"
                ),
            }
        }

        let write_mux = self.write_mux();
        let disk_shards =
            crate::opfs_handle::list_opfs_files_with_prefix(&self.paths.convs_prefix).await?;
        for (entry_path, _size) in disk_shards {
            if !retained_shard_paths.contains(&entry_path) {
                io::remove_file_if_present(&write_mux, &entry_path).await?;
            }
        }
        if let Some(ref legacy_path) = self.paths.legacy_path {
            io::remove_file_if_present(&write_mux, legacy_path).await?;
        }
        Ok(())
    }

    /// Atomically persists `snapshot` across per-conversation shards (`chat/convs/<id>.json`) and
    /// `chat/index.json`, deleting removed conversation shards.
    ///
    /// # Errors
    /// Returns [`WebError`] if validation, serialization, or OPFS I/O fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn save_snapshot(&self, snapshot: &WebChatStoreSnapshot) -> Result<()> {
        self.persist_snapshot_to_disk(snapshot).await?;
        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard.clone_from(snapshot);
        drop(cache_guard);
        Ok(())
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn save_snapshot_owned(&self, snapshot: WebChatStoreSnapshot) -> Result<()> {
        self.persist_snapshot_to_disk(&snapshot).await?;
        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        *cache_guard = snapshot;
        drop(cache_guard);
        Ok(())
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn upsert_conversation_internal(
        &self,
        mut conversation: WebPersistedConversation,
        session: Option<WebPersistedSessionState>,
    ) -> Result<()> {
        let shard_id = ValidatedConversationId::parse(&conversation.id)?;
        let handle_open = self.has_open_index_handle()?;

        let next_index = {
            let guard = self
                .cache
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            if conversation.queued_turns.is_empty()
                && let Some(existing) = guard.conversations.get(shard_id.as_str())
                && !existing.queued_turns.is_empty()
            {
                conversation.queued_turns.clone_from(&existing.queued_turns);
            }
            let new_summary = conversation.to_summary();
            let prev_summary = guard
                .conversations
                .get(shard_id.as_str())
                .map(WebPersistedConversation::to_summary);
            let summary_changed = prev_summary.as_ref() != Some(&new_summary);
            let session_changed = session
                .as_ref()
                .is_some_and(|next_sess| *next_sess != guard.session);
            let index_opt = if summary_changed || session_changed || !handle_open {
                let mut index = WebChatStoreIndex::from_snapshot(&guard)?;
                index
                    .entries
                    .insert(shard_id.as_str().to_owned(), new_summary);
                if let Some(ref next_sess) = session {
                    index.session.clone_from(next_sess);
                }
                Some(index)
            } else {
                None
            };
            drop(guard);
            index_opt
        };

        // Write the conversation shard before updating the index so a mid-write crash never leaves
        // a dangling index entry pointing to a missing shard.
        self.write_shard_atomic_async(&shard_id, &conversation)
            .await?;
        if let Some(ref index) = next_index {
            self.write_index_atomic_async(index).await?;
        }

        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard
            .conversations
            .insert(conversation.id.clone(), conversation);
        if let Some(sess) = session {
            cache_guard.session = sess;
        }
        drop(cache_guard);
        Ok(())
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn delete_conversation_internal(&self, conversation_id: &str) -> Result<()> {
        let shard_id = ValidatedConversationId::parse(conversation_id)?;
        let delete_plan = {
            let guard = self
                .cache
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            let had_conv = guard.conversations.contains_key(shard_id.as_str());
            let was_active =
                guard.session.active_conversation_id.as_deref() == Some(shard_id.as_str());
            let next_index = if had_conv || was_active {
                let mut index = WebChatStoreIndex::from_snapshot(&guard)?;
                index.entries.remove(shard_id.as_str());
                if was_active {
                    index.session.active_conversation_id = index.entries.keys().next().cloned();
                }
                Some(index)
            } else {
                None
            };
            drop(guard);
            DeleteConversationPlan {
                next_index,
                was_active,
            }
        };

        // Update the index before unlinking the shard so a crash never leaves a dangling entry.
        if let Some(ref index) = delete_plan.next_index {
            self.write_index_atomic_async(index).await?;
        }
        self.remove_shard_and_tmp_async(&shard_id).await?;

        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard.conversations.remove(shard_id.as_str());
        if delete_plan.was_active {
            cache_guard.session.active_conversation_id =
                cache_guard.conversations.keys().next().cloned();
        }
        drop(cache_guard);
        Ok(())
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn put_session_state_internal(
        &self,
        session: WebPersistedSessionState,
    ) -> Result<()> {
        let next_index = {
            let guard = self
                .cache
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            let mut index = WebChatStoreIndex::from_snapshot(&guard)?;
            index.session.clone_from(&session);
            drop(guard);
            index
        };
        self.write_index_atomic_async(&next_index).await?;
        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard.session = session;
        drop(cache_guard);
        Ok(())
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub(super) async fn enqueue_turn_internal(&self, item: WebPersistedQueuedTurn) -> Result<()> {
        let shard_id = ValidatedConversationId::parse(&item.conversation_id)?;
        let updated_conv = {
            let guard = self
                .cache
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            let Some(existing) = guard.conversations.get(shard_id.as_str()) else {
                drop(guard);
                return Err(WebError::Opfs(format!(
                    "Cannot enqueue turn for unknown conversation '{}'",
                    item.conversation_id
                )));
            };
            let mut conv = existing.clone();
            conv.queued_turns.push(item);
            drop(guard);
            conv
        };

        self.write_shard_atomic_async(&shard_id, &updated_conv)
            .await?;

        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard
            .conversations
            .insert(updated_conv.id.clone(), updated_conv);
        drop(cache_guard);
        Ok(())
    }

    /// Upserts a single conversation and optional session state, writing ONLY that conversation's
    /// shard (`chat/convs/<id>.json`) and updating `chat/index.json` only when index metadata or
    /// session state changed.
    ///
    /// # Errors
    /// Returns [`WebError`] if `conversation.id` fails validation or OPFS persistence fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn upsert_conversation(
        &self,
        conversation: WebPersistedConversation,
        session: Option<WebPersistedSessionState>,
    ) -> Result<WebChatStoreSnapshot> {
        self.upsert_conversation_internal(conversation, session)
            .await?;
        self.snapshot()
    }

    /// Deletes a single conversation's shard (`chat/convs/<id>.json`) and updates `chat/index.json`.
    ///
    /// # Errors
    /// Returns [`WebError`] if `conversation_id` fails validation or OPFS persistence fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn delete_conversation(&self, conversation_id: &str) -> Result<WebChatStoreSnapshot> {
        self.delete_conversation_internal(conversation_id).await?;
        self.snapshot()
    }

    /// Updates only the persisted [`WebPersistedSessionState`] inside `chat/index.json` without
    /// rewriting any conversation shard (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError`] if OPFS persistence fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn put_session_state(
        &self,
        session: WebPersistedSessionState,
    ) -> Result<WebChatStoreSnapshot> {
        self.put_session_state_internal(session).await?;
        self.snapshot()
    }

    /// Removes all conversation shards, `chat/index.json`, any staged `.tmp` files, and the
    /// legacy `chat/conversations_state.json` file (if present), resetting the in-memory cache.
    ///
    /// # Errors
    /// Returns [`WebError`] if closing handles or removing OPFS entries fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn clear(&self) -> Result<()> {
        let mut known_ids: BTreeSet<String> = {
            let guard = self
                .cache
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            let ids = guard.conversations.keys().cloned().collect();
            drop(guard);
            ids
        };
        match self.read_index_async().await {
            Ok(disk_index) => {
                for id in disk_index.entries.keys() {
                    known_ids.insert(id.clone());
                }
            }
            Err(err) => {
                tracing::warn!(
                    path = %self.paths.index_path,
                    error = %err,
                    "Proceeding with OpfsChatStore::clear despite unreadable index"
                );
            }
        }

        self.close_index_handle_for_mutation()?;

        for id in &known_ids {
            match ValidatedConversationId::parse(id) {
                Ok(shard_id) => self.remove_shard_and_tmp_async(&shard_id).await?,
                Err(err) => tracing::warn!(
                    conversation_id = %id,
                    error = %err,
                    "Skipping invalid conversation ID during OpfsChatStore::clear"
                ),
            }
        }

        let write_mux = self.write_mux();
        let remaining_shards =
            crate::opfs_handle::list_opfs_files_with_prefix(&self.paths.convs_prefix).await?;
        for (entry_path, _size) in remaining_shards {
            io::remove_file_if_present(&write_mux, &entry_path).await?;
        }

        let index_tmp = ChatStorePaths::temp_path(&self.paths.index_path);
        io::remove_file_if_present(&write_mux, &self.paths.index_path).await?;
        io::remove_file_if_present(&write_mux, &index_tmp).await?;

        if let Some(ref legacy_path) = self.paths.legacy_path {
            let legacy_tmp = ChatStorePaths::temp_path(legacy_path);
            io::remove_file_if_present(&write_mux, legacy_path).await?;
            io::remove_file_if_present(&write_mux, &legacy_tmp).await?;
        }

        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        *cache_guard = WebChatStoreSnapshot::default();
        drop(cache_guard);
        Ok(())
    }

    /// Enqueues a follow-up turn strictly scoped to `item.conversation_id`, persisting ONLY that
    /// conversation's shard (`chat/convs/<id>.json`).
    ///
    /// # Errors
    /// Returns [`WebError`] if the conversation ID is invalid, unknown, or OPFS persistence fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn enqueue_turn(&self, item: WebPersistedQueuedTurn) -> Result<WebChatStoreSnapshot> {
        self.enqueue_turn_internal(item).await?;
        self.snapshot()
    }

    /// Pops and returns the next non-steering queued turn for `conversation_id` if the conversation
    /// is not paused, persisting ONLY that conversation's shard (`chat/convs/<id>.json`).
    ///
    /// # Errors
    /// Returns [`WebError`] if `conversation_id` fails validation or OPFS persistence fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn dequeue_next_turn(
        &self,
        conversation_id: &str,
    ) -> Result<Option<WebPersistedQueuedTurn>> {
        let shard_id = ValidatedConversationId::parse(conversation_id)?;
        let dequeued = {
            let guard = self
                .cache
                .read()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            let Some(conv) = guard.conversations.get(shard_id.as_str()) else {
                drop(guard);
                return Ok(None);
            };
            if conv.is_turn_paused {
                drop(guard);
                return Ok(None);
            }
            let Some(idx) = conv.queued_turns.iter().position(|q| !q.is_steering) else {
                drop(guard);
                return Ok(None);
            };
            let mut updated_conversation = conv.clone();
            let popped_turn = updated_conversation.queued_turns.remove(idx);
            drop(guard);
            DequeuedTurnUpdate {
                updated_conversation,
                popped_turn,
            }
        };
        self.write_shard_atomic_async(&shard_id, &dequeued.updated_conversation)
            .await?;
        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard.conversations.insert(
            dequeued.updated_conversation.id.clone(),
            dequeued.updated_conversation,
        );
        drop(cache_guard);
        Ok(Some(dequeued.popped_turn))
    }
}
