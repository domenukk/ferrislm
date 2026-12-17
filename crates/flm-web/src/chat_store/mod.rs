//! [`OpfsChatStore`]: Sharded Origin Private File System conversation, trajectory DAG, turn
//! queue, and session state persistence for `flm-web`.
//!
//! Persists multi-conversation state inside OPFS using a compact index at `chat/index.json`
//! paired with per-conversation shard files at `chat/convs/<id>.json`, each updated via atomic
//! `.tmp` write-and-rename so single-conversation streaming checkpoints never rewrite unrelated
//! conversations. Legacy monolithic `chat/conversations_state.json` stores are migrated
//! transparently on first open and removed only after all shards and `chat/index.json` commit.

use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock, RwLock},
};

use crate::{
    error::{Result, WebError},
    opfs_handle::OpfsSyncHandle,
    storage::OpfsHandleMultiplexer,
};

mod io;
mod layout;
mod mutations;
mod types;
pub use types::*;

#[cfg(test)]
mod tests;

use layout::{ChatStorePaths, ParsedIndexDocument};

const MSG_CHAT_STORE_LOCK_POISONED: &str = "OPFS chat store lock poisoned";
const DEFAULT_WEB_TRAJECTORY_MODEL_ID: &str = "web-local";
const WAKEUP_QUEUE_ID_PREFIX: &str = "wakeup_";

fn sync_conversation_to_shared_web_terminal(conv: &WebPersistedConversation) {
    let mut models_used = Vec::new();
    let mut active_model_id = DEFAULT_WEB_TRAJECTORY_MODEL_ID.to_owned();
    let mut turns = Vec::with_capacity(conv.nodes.len());
    for (idx, node) in conv.nodes.iter().enumerate() {
        let model_id = node
            .model_id
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map_or_else(|| active_model_id.clone(), str::to_owned);
        active_model_id.clone_from(&model_id);
        if !models_used.contains(&model_id) {
            models_used.push(model_id.clone());
        }
        turns.push(flm_agent::mailbox::IntrospectedTurnSlice {
            turn_index: idx,
            role: node.role.clone(),
            model_id,
            content: node.content.clone(),
            timestamp_ms: if node.created_at_ms > 0 {
                node.created_at_ms
            } else {
                conv.updated_at_ms
            },
        });
    }
    if models_used.is_empty() {
        models_used.push(active_model_id.clone());
    }
    flm_agent::terminal::sandboxed_session::sync_shared_web_terminal_trajectory(
        flm_agent::mailbox::IntrospectedTrajectoryRecord {
            trajectory_id: conv.id.clone(),
            parent_trajectory_id: None,
            title: conv.title.clone(),
            active_model_id,
            models_used,
            turns,
        },
    );
}

/// Durable sharded OPFS-backed conversation and trajectory store for `flm-web`.
#[derive(Debug, Clone)]
pub struct OpfsChatStore {
    paths: ChatStorePaths,
    pub(super) handle: Arc<RwLock<Option<OpfsSyncHandle>>>,
    pub(super) multiplexer: Option<Arc<OpfsHandleMultiplexer>>,
    pub(super) cache: Arc<RwLock<WebChatStoreSnapshot>>,
}

impl OpfsChatStore {
    fn from_parts(
        paths: ChatStorePaths,
        handle: OpfsSyncHandle,
        multiplexer: Option<Arc<OpfsHandleMultiplexer>>,
        snapshot: WebChatStoreSnapshot,
    ) -> Self {
        if let Some(ref mux) = multiplexer {
            mux.register_sync_handle(&paths.index_path, handle.clone());
        }
        Self {
            paths,
            handle: Arc::new(RwLock::new(Some(handle))),
            multiplexer,
            cache: Arc::new(RwLock::new(snapshot)),
        }
    }

    /// Opens the default sharded OPFS chat store at [`DEFAULT_WEB_CHAT_STORE_PATH`]
    /// (`chat/index.json` + `chat/convs/<id>.json`), transparently migrating legacy
    /// [`LEGACY_WEB_CHAT_STORE_PATH`] (`chat/conversations_state.json`) if present.
    ///
    /// # Errors
    /// Returns [`WebError`] if an OPFS handle cannot be opened, existing JSON is corrupt, or
    /// any conversation identifier fails path-traversal validation.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn open() -> Result<Self> {
        Self::open_at_path_internal(
            DEFAULT_WEB_CHAT_STORE_PATH,
            Some(crate::storage::shared_worker_opfs_multiplexer()),
        )
        .await
    }

    /// Opens the default OPFS chat store multiplexed through the worker's [`OpfsHandleMultiplexer`].
    ///
    /// # Errors
    /// Returns [`WebError`] if an OPFS handle cannot be opened or existing JSON is corrupt.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn open_with_multiplexer(multiplexer: Arc<OpfsHandleMultiplexer>) -> Result<Self> {
        Self::open_at_path_internal(DEFAULT_WEB_CHAT_STORE_PATH, Some(multiplexer)).await
    }

    /// Opens the OPFS chat store rooted at a custom index `path`.
    ///
    /// # Errors
    /// Returns [`WebError`] if an OPFS handle cannot be opened or existing JSON is corrupt.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn open_at_path(path: &str) -> Result<Self> {
        Self::open_at_path_internal(path, None).await
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn load_sharded_snapshot_from_index(
        paths: &ChatStorePaths,
        write_mux: &OpfsHandleMultiplexer,
        index: WebChatStoreIndex,
    ) -> Result<WebChatStoreSnapshot> {
        let mut conversations = BTreeMap::new();
        for conv_id in index.entries.keys() {
            let shard_id = ValidatedConversationId::parse(conv_id)?;
            let shard_path = paths.shard_path(&shard_id);
            let raw_bytes = io::read_file_ephemeral(write_mux, &shard_path).await?;
            let conv = layout::parse_shard_bytes(&shard_path, &shard_id, &raw_bytes)?;
            conversations.insert(conv.id.clone(), conv);
        }
        Ok(WebChatStoreSnapshot {
            schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
            session: index.session,
            conversations,
        })
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn open_via_legacy_migration(
        paths: ChatStorePaths,
        legacy_path: &str,
        multiplexer: Option<Arc<OpfsHandleMultiplexer>>,
        write_mux: &OpfsHandleMultiplexer,
    ) -> Result<Self> {
        let legacy_bytes = io::read_file_ephemeral(write_mux, legacy_path).await?;
        let legacy_snap = layout::parse_legacy_snapshot_bytes(legacy_path, &legacy_bytes)?;
        io::write_sharded_migration(&paths, write_mux, &legacy_snap, Some(legacy_path)).await?;
        let handle = io::open_opfs_chat_handle(&paths.index_path, false).await?;
        Ok(Self::from_parts(paths, handle, multiplexer, legacy_snap))
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn open_existing_index(
        paths: ChatStorePaths,
        multiplexer: Option<Arc<OpfsHandleMultiplexer>>,
        write_mux: &OpfsHandleMultiplexer,
    ) -> Result<Self> {
        let handle = io::open_opfs_chat_handle(&paths.index_path, false).await?;
        let raw_bytes = match io::read_bytes_from_handle(&handle) {
            Ok(bytes) => bytes,
            Err(err) => {
                handle.close();
                return Err(err);
            }
        };
        let parsed = match layout::parse_index_document(&paths.index_path, &raw_bytes) {
            Ok(doc) => doc,
            Err(err) => {
                handle.close();
                return Err(err);
            }
        };
        match parsed {
            ParsedIndexDocument::Empty => {
                if let Some(ref legacy_path) = paths.legacy_path {
                    let legacy_exists =
                        match crate::opfs_handle::exists_opfs_file(legacy_path).await {
                            Ok(exists) => exists,
                            Err(err) => {
                                handle.close();
                                return Err(err);
                            }
                        };
                    if legacy_exists {
                        handle.close();
                        let legacy_owned = legacy_path.clone();
                        return Self::open_via_legacy_migration(
                            paths,
                            &legacy_owned,
                            multiplexer,
                            write_mux,
                        )
                        .await;
                    }
                }
                Ok(Self::from_parts(
                    paths,
                    handle,
                    multiplexer,
                    WebChatStoreSnapshot::default(),
                ))
            }
            ParsedIndexDocument::LegacySnapshot(legacy_snap) => {
                handle.close();
                io::write_sharded_migration(&paths, write_mux, &legacy_snap, None).await?;
                let new_handle = io::open_opfs_chat_handle(&paths.index_path, false).await?;
                Ok(Self::from_parts(
                    paths,
                    new_handle,
                    multiplexer,
                    legacy_snap,
                ))
            }
            ParsedIndexDocument::Sharded(index) => {
                let snapshot =
                    match Self::load_sharded_snapshot_from_index(&paths, write_mux, index).await {
                        Ok(snap) => snap,
                        Err(err) => {
                            handle.close();
                            return Err(err);
                        }
                    };
                if let Some(ref legacy_path) = paths.legacy_path
                    && let Err(err) = io::remove_file_if_present(write_mux, legacy_path).await
                {
                    handle.close();
                    return Err(err);
                }
                Ok(Self::from_parts(paths, handle, multiplexer, snapshot))
            }
        }
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    async fn open_at_path_internal(
        path: &str,
        multiplexer: Option<Arc<OpfsHandleMultiplexer>>,
    ) -> Result<Self> {
        let paths = ChatStorePaths::for_index_path(path);
        let write_mux = multiplexer
            .clone()
            .unwrap_or_else(crate::storage::shared_worker_opfs_multiplexer);
        let index_size = crate::opfs_handle::query_opfs_file_size(&paths.index_path).await?;
        if index_size.is_some_and(|size| size > 0) {
            return Self::open_existing_index(paths, multiplexer, &write_mux).await;
        }
        if let Some(ref legacy_path) = paths.legacy_path
            && crate::opfs_handle::exists_opfs_file(legacy_path).await?
        {
            let legacy_owned = legacy_path.clone();
            return Self::open_via_legacy_migration(paths, &legacy_owned, multiplexer, &write_mux)
                .await;
        }
        let handle = io::open_opfs_chat_handle(&paths.index_path, true).await?;
        Ok(Self::from_parts(
            paths,
            handle,
            multiplexer,
            WebChatStoreSnapshot::default(),
        ))
    }

    /// Returns the OPFS URI location (`opfs://...`) of this store's index document.
    #[must_use]
    pub fn location(&self) -> &str {
        &self.paths.location
    }

    /// Returns the OPFS path of this store's index document (`chat/index.json`).
    #[must_use]
    pub fn index_path(&self) -> &str {
        &self.paths.index_path
    }

    /// Returns the OPFS directory path storing per-conversation shards (`chat/convs`).
    #[must_use]
    pub fn convs_dir(&self) -> &str {
        &self.paths.convs_dir
    }

    /// Returns the OPFS shard path (`chat/convs/<id>.json`) for a validated conversation ID.
    #[must_use]
    pub fn shard_path_for_id(&self, id: &ValidatedConversationId) -> String {
        self.paths.shard_path(id)
    }

    /// Returns a cloned snapshot of the current in-memory state backed by OPFS.
    ///
    /// # Errors
    /// Returns [`WebError::Opfs`] if the internal lock is poisoned.
    pub fn snapshot(&self) -> Result<WebChatStoreSnapshot> {
        let guard = self
            .cache
            .read()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        let cloned = guard.clone();
        drop(guard);
        Ok(cloned)
    }

    /// Reloads the sharded index and all referenced conversation shards asynchronously from OPFS.
    ///
    /// # Errors
    /// Returns [`WebError`] if reading or parsing the index or any referenced shard fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn reload_from_disk_async(&self) -> Result<WebChatStoreSnapshot> {
        let index = self.read_index_async().await?;
        let mut conversations = BTreeMap::new();
        for conv_id in index.entries.keys() {
            let shard_id = ValidatedConversationId::parse(conv_id)?;
            let conv = self.read_shard_async(&shard_id).await?;
            conversations.insert(conv.id.clone(), conv);
        }
        let snapshot = WebChatStoreSnapshot {
            schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
            session: index.session,
            conversations,
        };
        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard.clone_from(&snapshot);
        drop(cache_guard);
        Ok(snapshot)
    }

    /// Reloads the snapshot from the underlying OPFS index and conversation shards synchronously.
    ///
    /// On native targets every shard is read directly from OPFS. On `wasm32`, where opening new
    /// OPFS shard handles is strictly asynchronous, the index is refreshed synchronously and
    /// reconciled with the in-memory shard cache (use [`Self::reload_from_disk_async`] to re-read
    /// shards directly on `wasm32`).
    ///
    /// # Errors
    /// Returns [`WebError`] if reading or parsing the OPFS index/shards fails.
    pub fn reload_from_disk(&self) -> Result<WebChatStoreSnapshot> {
        let index = self.read_index_sync()?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut conversations = BTreeMap::new();
            for conv_id in index.entries.keys() {
                let shard_id = ValidatedConversationId::parse(conv_id)?;
                let conv = self.read_shard_sync(&shard_id)?;
                conversations.insert(conv.id.clone(), conv);
            }
            let snapshot = WebChatStoreSnapshot {
                schema_version: WEB_CHAT_STORE_SCHEMA_VERSION,
                session: index.session,
                conversations,
            };
            let mut cache_guard = self
                .cache
                .write()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            cache_guard.clone_from(&snapshot);
            drop(cache_guard);
            Ok(snapshot)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut cache_guard = self
                .cache
                .write()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            cache_guard.session = index.session;
            cache_guard
                .conversations
                .retain(|id, _conv| index.entries.contains_key(id));
            for conv_id in index.entries.keys() {
                if !cache_guard.conversations.contains_key(conv_id) {
                    drop(cache_guard);
                    return Err(WebError::Opfs(format!(
                        "Conversation shard '{conv_id}' is not cached; call reload_from_disk_async on wasm32"
                    )));
                }
            }
            let snapshot = cache_guard.clone();
            drop(cache_guard);
            Ok(snapshot)
        }
    }

    /// Lists persisted conversation summaries sorted by descending `updated_at_ms` directly from
    /// `chat/index.json` without reading individual conversation shards (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError`] if reading or parsing `chat/index.json` fails.
    pub fn list_conversations(
        &self,
    ) -> Result<(
        Vec<WebPersistedConversationSummary>,
        WebPersistedSessionState,
    )> {
        let index = self.read_index_sync()?;
        let summaries = index.ordered_summaries();
        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard.session.clone_from(&index.session);
        drop(cache_guard);
        Ok((summaries, index.session))
    }

    /// Lists persisted conversation summaries asynchronously from `chat/index.json` without
    /// reading individual conversation shards, reopening the index handle if previously evicted.
    ///
    /// # Errors
    /// Returns [`WebError`] if reading or parsing `chat/index.json` fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn list_conversations_async(
        &self,
    ) -> Result<(
        Vec<WebPersistedConversationSummary>,
        WebPersistedSessionState,
    )> {
        let index = self.read_index_async().await?;
        let summaries = index.ordered_summaries();
        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard.session.clone_from(&index.session);
        drop(cache_guard);
        Ok((summaries, index.session))
    }

    /// Loads a single persisted conversation and its trajectory nodes by `conversation_id`,
    /// reading ONLY `chat/convs/<id>.json` (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError`] if `conversation_id` fails path-traversal validation or OPFS I/O fails.
    pub fn get_conversation(
        &self,
        conversation_id: &str,
    ) -> Result<Option<WebPersistedConversation>> {
        let shard_id = ValidatedConversationId::parse(conversation_id)?;
        let index = self.read_index_sync()?;
        if !index.entries.contains_key(shard_id.as_str()) {
            let mut cache_guard = self
                .cache
                .write()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            cache_guard.session = index.session;
            cache_guard.conversations.remove(shard_id.as_str());
            drop(cache_guard);
            return Ok(None);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let conv = self.read_shard_sync(&shard_id)?;
            let mut cache_guard = self
                .cache
                .write()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            cache_guard.session = index.session;
            cache_guard
                .conversations
                .insert(conv.id.clone(), conv.clone());
            drop(cache_guard);
            Ok(Some(conv))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut cache_guard = self
                .cache
                .write()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            cache_guard.session = index.session;
            let cached = cache_guard.conversations.get(shard_id.as_str()).cloned();
            drop(cache_guard);
            match cached {
                Some(conv) => Ok(Some(conv)),
                None => Err(WebError::Opfs(format!(
                    "Conversation shard '{shard_id}' is not cached; call get_conversation_async on wasm32"
                ))),
            }
        }
    }

    /// Loads a single persisted conversation asynchronously from `chat/convs/<id>.json` without
    /// reading unrelated shards.
    ///
    /// # Errors
    /// Returns [`WebError`] if `conversation_id` fails path-traversal validation or OPFS I/O fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn get_conversation_async(
        &self,
        conversation_id: &str,
    ) -> Result<Option<WebPersistedConversation>> {
        let shard_id = ValidatedConversationId::parse(conversation_id)?;
        let index = self.read_index_async().await?;
        if !index.entries.contains_key(shard_id.as_str()) {
            let mut cache_guard = self
                .cache
                .write()
                .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
            cache_guard.session = index.session;
            cache_guard.conversations.remove(shard_id.as_str());
            drop(cache_guard);
            return Ok(None);
        }
        let conv = self.read_shard_async(&shard_id).await?;
        let mut cache_guard = self
            .cache
            .write()
            .map_err(|err| WebError::Opfs(format!("{MSG_CHAT_STORE_LOCK_POISONED}: {err}")))?;
        cache_guard.session = index.session;
        cache_guard
            .conversations
            .insert(conv.id.clone(), conv.clone());
        drop(cache_guard);
        Ok(Some(conv))
    }

    /// Executes a `chat_store_*` [`WebControlRequest`] against this [`OpfsChatStore`] (`L181.C`).
    ///
    /// # Errors
    /// Returns [`WebError`] on OPFS failure, invalid conversation ID, or if `request` is not a
    /// chat-store control operation.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "JsFuture is not Send on wasm32 single-threaded runtime"
        )
    )]
    pub async fn execute_control_request(
        &self,
        request: WebControlRequest,
    ) -> Result<WebControlResponse> {
        match request {
            WebControlRequest::LoadChatStoreSnapshot {
                request_id,
                recover_in_flight,
            } => {
                let snapshot = if recover_in_flight {
                    self.recover_interrupted_in_flight_turns().await?
                } else {
                    self.reload_from_disk_async().await?
                };
                for conv in snapshot.conversations.values() {
                    sync_conversation_to_shared_web_terminal(conv);
                }
                Ok(WebControlResponse::ChatStoreSnapshotReady {
                    request_id,
                    snapshot,
                })
            }
            WebControlRequest::SaveChatStoreSnapshot {
                request_id,
                snapshot,
            } => {
                let removed_ids: Vec<String> = match self.cache.read() {
                    Ok(guard) => guard
                        .conversations
                        .keys()
                        .filter(|id| !snapshot.conversations.contains_key(*id))
                        .cloned()
                        .collect(),
                    Err(err) => {
                        tracing::warn!(%err, "{MSG_CHAT_STORE_LOCK_POISONED}; recovering cache for trajectory cleanup");
                        err.into_inner()
                            .conversations
                            .keys()
                            .filter(|id| !snapshot.conversations.contains_key(*id))
                            .cloned()
                            .collect()
                    }
                };
                let to_sync: Vec<WebPersistedConversation> =
                    snapshot.conversations.values().cloned().collect();
                self.save_snapshot_owned(snapshot).await?;
                for id in removed_ids {
                    flm_agent::terminal::sandboxed_session::remove_shared_web_terminal_trajectory(
                        &id,
                    );
                }
                for conv in &to_sync {
                    sync_conversation_to_shared_web_terminal(conv);
                }
                Ok(WebControlResponse::ChatStoreAck { request_id })
            }
            WebControlRequest::UpsertConversation {
                request_id,
                conversation,
                session,
            } => {
                let synced = conversation.clone();
                self.upsert_conversation_internal(conversation, session)
                    .await?;
                sync_conversation_to_shared_web_terminal(&synced);
                Ok(WebControlResponse::ChatStoreAck { request_id })
            }
            WebControlRequest::DeleteConversation {
                request_id,
                conversation_id,
            } => {
                self.delete_conversation_internal(&conversation_id).await?;
                flm_agent::terminal::sandboxed_session::remove_shared_web_terminal_trajectory(
                    &conversation_id,
                );
                Ok(WebControlResponse::ChatStoreAck { request_id })
            }
            WebControlRequest::ChatStoreList { request_id } => {
                let (conversations, session) = self.list_conversations_async().await?;
                Ok(WebControlResponse::ChatStoreConversationsList {
                    request_id,
                    conversations,
                    session,
                })
            }
            WebControlRequest::ChatStoreGet {
                request_id,
                conversation_id,
            } => {
                let conversation = self.get_conversation_async(&conversation_id).await?;
                if let Some(ref conv) = conversation {
                    sync_conversation_to_shared_web_terminal(conv);
                }
                Ok(WebControlResponse::ChatStoreConversationReady {
                    request_id,
                    conversation,
                })
            }
            WebControlRequest::ChatStorePutSession {
                request_id,
                session,
            } => {
                self.put_session_state_internal(session).await?;
                Ok(WebControlResponse::ChatStoreAck { request_id })
            }
            WebControlRequest::ChatStoreEnqueueTurn { request_id, item } => {
                self.enqueue_turn_internal(item).await?;
                Ok(WebControlResponse::ChatStoreAck { request_id })
            }
            WebControlRequest::ChatStoreDequeueTurn {
                request_id,
                conversation_id,
            } => {
                let queued_turn = self.dequeue_next_turn(&conversation_id).await?;
                Ok(WebControlResponse::ChatStoreQueuedTurnReady {
                    request_id,
                    conversation_id,
                    queued_turn,
                })
            }
            other => Err(WebError::Worker(format!(
                "Unsupported non-chat-store control request in OpfsChatStore: {other:?}"
            ))),
        }
    }
}

static SHARED_CHAT_STORE: OnceLock<tokio::sync::Mutex<Option<Arc<OpfsChatStore>>>> =
    OnceLock::new();

fn shared_chat_store_slot() -> &'static tokio::sync::Mutex<Option<Arc<OpfsChatStore>>> {
    SHARED_CHAT_STORE.get_or_init(|| tokio::sync::Mutex::new(None))
}

#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn get_or_open_shared_chat_store(
    slot: &mut Option<Arc<OpfsChatStore>>,
) -> Result<Arc<OpfsChatStore>> {
    if let Some(existing) = slot.as_ref() {
        #[cfg(not(target_arch = "wasm32"))]
        if crate::opfs_handle::query_opfs_file_size(&existing.paths.index_path)
            .await?
            .is_none()
        {
            existing.close_index_handle_for_mutation()?;
            let reopened = Arc::new(OpfsChatStore::open().await?);
            *slot = Some(Arc::clone(&reopened));
            return Ok(reopened);
        }
        return Ok(Arc::clone(existing));
    }
    let opened = Arc::new(OpfsChatStore::open().await?);
    *slot = Some(Arc::clone(&opened));
    Ok(opened)
}

/// Dispatch a `chat_store_*` [`WebControlRequest`] against the Dedicated Worker's shared,
/// mutex-serialized [`OpfsChatStore`] without mutably borrowing `BrowserWorkerRuntime` (`L181.C`).
///
/// # Errors
/// Returns [`WebError`] if opening or updating [`OpfsChatStore`] fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn dispatch_shared_chat_store_request(
    request: WebControlRequest,
) -> Result<WebControlResponse> {
    let mut slot = shared_chat_store_slot().lock().await;
    let store = get_or_open_shared_chat_store(&mut slot).await?;
    let res = store.execute_control_request(request).await;
    drop(slot);
    res
}

/// Advances the shared browser terminal timer wheel and durably enqueues any pending
/// cross-trajectory peer messages into [`OpfsChatStore`].
///
/// Fast-paths with zero OPFS I/O when no cross-trajectory messages are pending.
///
/// # Errors
/// Returns [`WebError`] if opening [`OpfsChatStore`] or persisting a queued turn fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn pump_shared_web_terminal_wakeups(
    override_now_ms: Option<u64>,
) -> Result<WebTrajectoryWakeupPumpResponse> {
    let has_session_wakeups =
        flm_agent::terminal::sandboxed_session::advance_shared_web_terminal_timers(override_now_ms);
    let pending =
        flm_agent::terminal::sandboxed_session::drain_shared_web_terminal_trajectory_messages();
    if pending.is_empty() {
        return Ok(WebTrajectoryWakeupPumpResponse {
            msg_type: WORKER_EVENT_TRAJECTORY_WAKEUP_ENQUEUED.to_owned(),
            has_session_wakeups,
            enqueued_turns: Vec::new(),
        });
    }

    let mut slot = shared_chat_store_slot().lock().await;
    let store = get_or_open_shared_chat_store(&mut slot).await?;
    let mut enqueued_turns = Vec::with_capacity(pending.len());
    for msg in pending {
        if store
            .get_conversation_async(&msg.trajectory_id)
            .await?
            .is_none()
        {
            tracing::warn!(
                trajectory_id = %msg.trajectory_id,
                message_id = %msg.message_id,
                "skipping browser trajectory wakeup for unknown/deleted OPFS conversation"
            );
            continue;
        }
        let item = WebPersistedQueuedTurn {
            id: format!("{WAKEUP_QUEUE_ID_PREFIX}{}", msg.message_id),
            conversation_id: msg.trajectory_id.clone(),
            text: msg.format_peer_agent_prompt(),
            image_paths: Vec::new(),
            queued_at_ms: msg.timestamp_ms,
            is_steering: false,
        };
        store.enqueue_turn_internal(item.clone()).await?;
        enqueued_turns.push(item);
    }
    drop(slot);
    Ok(WebTrajectoryWakeupPumpResponse {
        msg_type: WORKER_EVENT_TRAJECTORY_WAKEUP_ENQUEUED.to_owned(),
        has_session_wakeups,
        enqueued_turns,
    })
}
