//! Append-only event persistence, periodic snapshots, and crash recovery.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::{collections::HashMap, future::Future, pin::Pin, sync::Arc};

#[cfg(not(target_arch = "wasm32"))]
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

#[cfg(not(target_arch = "wasm32"))]
use crate::encryption::{ENCRYPTED_LINE_PREFIX, EncryptionCipher, KeyProvider, StorageKey};
#[cfg(not(target_arch = "wasm32"))]
use crate::types::{DIR_CONVERSATIONS, FILE_EVENTS, FILE_INDEX, FILE_SNAPSHOT};
use crate::{
    error::ChatError,
    events::ChatEventRecord,
    session_state::SessionState,
    tree::ConversationTree,
    types::{ConversationId, ConversationSummary, PresetId},
};

/// Boxed pinned future for asynchronous store operations.
pub type StoreFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, ChatError>> + Send + 'a>>;

/// Default page size for reverse-chronological trajectory pagination.
pub const DEFAULT_TRAJECTORY_PAGE_SIZE: usize = 50;

pub use crate::trajectory_view::{
    MAX_INLINE_UI_PAYLOAD_BYTES, MessagePage, UI_PAYLOAD_TRUNCATED_MARKER, build_message_page,
};

/// Trait defining the persistence layer for conversations, event sourcing, and snapshots.
pub trait ConversationStore: Send + Sync {
    /// Loads the global conversation summary index.
    fn load_index(&self) -> StoreFuture<'_, Vec<ConversationSummary>>;

    /// Saves the global conversation summary index.
    fn save_index<'a>(&'a self, summaries: &'a [ConversationSummary]) -> StoreFuture<'a, ()>;

    /// Loads a conversation by ID, replaying events over the latest snapshot with crash recovery.
    fn load_conversation<'a>(&'a self, id: &'a ConversationId)
    -> StoreFuture<'a, ConversationTree>;

    /// Loads a paginated slice of the active branch trajectory (`[start_index..end_index)`).
    ///
    /// Allows the UI to render quasi-infinitely long trajectories on demand without loading
    /// all messages or multi-megabyte tool payloads into memory at once.
    fn load_messages_page<'a>(
        &'a self,
        id: &'a ConversationId,
        before_index: Option<usize>,
        limit: usize,
    ) -> StoreFuture<'a, MessagePage> {
        Box::pin(async move {
            let tree = self.load_conversation(id).await?;
            let all_messages = tree.active_messages();
            Ok(build_message_page(&all_messages, before_index, limit))
        })
    }

    /// Loads the full un-truncated [`flm_agent::Message`] payload for a single message ID on demand.
    fn load_message_full_payload<'a>(
        &'a self,
        id: &'a ConversationId,
        message_id: &'a str,
    ) -> StoreFuture<'a, Option<flm_agent::Message>> {
        Box::pin(async move {
            let tree = self.load_conversation(id).await?;
            let found = tree
                .active_messages()
                .into_iter()
                .find(|m| m.id.as_str() == message_id);
            Ok(found)
        })
    }

    /// Saves a full conversation tree snapshot.
    fn save_snapshot<'a>(
        &'a self,
        id: &'a ConversationId,
        tree: &'a ConversationTree,
    ) -> StoreFuture<'a, ()>;

    /// Appends events to the conversation's append-only log, fsyncing on turn boundaries.
    fn append_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()>;

    /// Loads the raw event records log for a conversation.
    fn load_events<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, Vec<ChatEventRecord>>;

    /// Replaces the conversation event log with a compacted or edited sequence of events.
    fn replace_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()>;

    /// Materialises the conversation tree by loading snapshot and replaying uncompacted events.
    fn materialize_conversation<'a>(
        &'a self,
        id: &'a ConversationId,
    ) -> StoreFuture<'a, ConversationTree> {
        Box::pin(async move {
            let mut tree = self.load_conversation(id).await?;
            let events = self.load_events(id).await?;
            crate::durable_deltas::materialize_tree_from_events(&mut tree, &events)?;
            Ok(tree)
        })
    }

    /// Deletes all on-disk artifacts for a conversation.
    fn delete_conversation<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, ()>;

    /// Gets the current persisted UI/session state, if any has been saved.
    fn get_session_state(&self) -> StoreFuture<'_, Option<SessionState>> {
        Box::pin(async move { Ok(None) })
    }

    /// Persists the current UI/session state.
    fn put_session_state<'a>(&'a self, _state: &'a SessionState) -> StoreFuture<'a, ()> {
        Box::pin(async move { Ok(()) })
    }

    /// Gets a generation checkpoint by turn ID.
    fn get_checkpoint(
        &self,
        _turn_id: &str,
    ) -> StoreFuture<'_, Option<flm_agent::DurableGenerationCheckpoint>> {
        Box::pin(async move { Ok(None) })
    }

    /// Persists a generation checkpoint for a turn.
    fn put_checkpoint<'a>(
        &'a self,
        _turn_id: &'a str,
        _cp: &'a flm_agent::DurableGenerationCheckpoint,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move { Ok(()) })
    }

    /// Atomically appends events and persists an optional generation checkpoint in one transaction.
    fn append_events_and_checkpoint<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
        checkpoint: Option<(&'a str, &'a flm_agent::DurableGenerationCheckpoint)>,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            if !events.is_empty() {
                self.append_events(id, events).await?;
            }
            if let Some((turn_id, cp)) = checkpoint {
                self.put_checkpoint(turn_id, cp).await?;
            }
            Ok(())
        })
    }

    /// Deletes a generation checkpoint by turn ID.
    fn delete_checkpoint<'a>(&'a self, _turn_id: &'a str) -> StoreFuture<'a, ()> {
        Box::pin(async move { Ok(()) })
    }

    /// Runs scalable trajectory compression, artifact cleanup, and retention pruning according to `config`.
    fn run_maintenance<'a>(
        &'a self,
        config: &'a flm_config::SessionConfig,
        now_secs: u64,
    ) -> StoreFuture<'a, crate::maintenance::MaintenanceReport> {
        Box::pin(async move {
            crate::maintenance::run_generic_store_maintenance(self, config, now_secs).await
        })
    }

    /// Enforces retention pruning on conversations older than `retention_days` relative to `now_secs`.
    ///
    /// Returns the number of pruned conversations. Default implementation is a no-op returning 0.
    fn enforce_retention(&self, _retention_days: u32, _now_secs: u64) -> StoreFuture<'_, usize> {
        Box::pin(async move { Ok(0) })
    }
}

pub use crate::{
    attachments::{
        AttachmentId, AttachmentStoreBackend, DEFAULT_MAX_ATTACHMENT_BYTES,
        HostAttachmentCallbacks, HostCallbackAttachmentStore, MediaMimeKind,
        SharedMemoryAttachmentBackend, compute_sha256, detect_mime,
    },
    host_callback_store::{
        HostCallbackConversationStore, HostConversationCallbacks, SQLITE_WAL_PRAGMA_HEADER,
        SharedHostDatabase, TrajectoryDbState,
    },
    studio_features::{BookmarkEntry, RunLifecycleState, SubagentStateSnapshot},
};

/// Cross-platform trajectory repository trait (`docs/design/application_surface.md` §21.1).
///
/// Extends [`ConversationStore`] with subagent state snapshots, run lifecycle tracking,
/// bookmarks, and content-addressed audio/vision media attachment blobs.
pub trait TrajectoryRepository: ConversationStore + Send + Sync {
    /// Updates or inserts a persistent [`SubagentStateSnapshot`] for `subagent_id`.
    fn update_subagent_state<'a>(
        &'a self,
        subagent_id: crate::run::RunId,
        state: &'a SubagentStateSnapshot,
    ) -> StoreFuture<'a, ()>;

    /// Loads the latest [`SubagentStateSnapshot`] for `subagent_id`, if present.
    fn load_subagent_state<'a>(
        &'a self,
        subagent_id: &'a crate::run::RunId,
    ) -> StoreFuture<'a, Option<SubagentStateSnapshot>>;

    /// Lists all persisted [`SubagentStateSnapshot`] records belonging to `conv_id`.
    fn list_subagent_states<'a>(
        &'a self,
        conv_id: &'a ConversationId,
    ) -> StoreFuture<'a, Vec<SubagentStateSnapshot>>;

    /// Updates the [`RunLifecycleState`] for `run_id`.
    fn update_run_lifecycle_state<'a>(
        &'a self,
        run_id: crate::run::RunId,
        state: &'a RunLifecycleState,
    ) -> StoreFuture<'a, ()>;

    /// Loads the current [`RunLifecycleState`] for `run_id`, if recorded.
    fn load_run_lifecycle_state<'a>(
        &'a self,
        run_id: &'a crate::run::RunId,
    ) -> StoreFuture<'a, Option<RunLifecycleState>>;

    /// Lists all recorded `(RunId, RunLifecycleState)` entries across the repository (`L53.4`).
    fn list_all_run_lifecycle_states(
        &self,
    ) -> StoreFuture<'_, Vec<(crate::run::RunId, RunLifecycleState)>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    /// Saves or updates a [`BookmarkEntry`] on `conv_id`.
    fn save_bookmark<'a>(
        &'a self,
        conv_id: &'a ConversationId,
        bookmark: &'a BookmarkEntry,
    ) -> StoreFuture<'a, ()>;

    /// Lists all [`BookmarkEntry`] records saved on `conv_id`.
    fn list_bookmarks<'a>(
        &'a self,
        conv_id: &'a ConversationId,
    ) -> StoreFuture<'a, Vec<BookmarkEntry>>;

    /// Deletes a bookmark by `bookmark_id` on `conv_id`, returning `true` if removed.
    fn delete_bookmark<'a>(
        &'a self,
        conv_id: &'a ConversationId,
        bookmark_id: &'a str,
    ) -> StoreFuture<'a, bool>;

    /// Stores a content-addressed audio/vision/document attachment blob (`audio/wav`, `image/png`, etc.).
    fn store_attachment_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, crate::types::AttachmentRef>;

    /// Loads the raw bytes of a content-addressed attachment blob by its [`AttachmentId`].
    fn load_attachment_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>>;
}

/// In-memory implementation of `ConversationStore` and `TrajectoryRepository` for WASM, ephemeral tests, and Anonymous Mode.
#[derive(Debug, Default, Clone)]
pub struct InMemoryConversationStore {
    index: Arc<tokio::sync::RwLock<Vec<ConversationSummary>>>,
    trees: Arc<tokio::sync::RwLock<HashMap<ConversationId, ConversationTree>>>,
    events: Arc<tokio::sync::RwLock<HashMap<ConversationId, Vec<ChatEventRecord>>>>,
    subagent_states: Arc<tokio::sync::RwLock<HashMap<crate::run::RunId, SubagentStateSnapshot>>>,
    lifecycle_states: Arc<tokio::sync::RwLock<HashMap<crate::run::RunId, RunLifecycleState>>>,
    bookmarks: Arc<tokio::sync::RwLock<HashMap<ConversationId, Vec<BookmarkEntry>>>>,
    session_state: Arc<tokio::sync::RwLock<Option<SessionState>>>,
    attachments: SharedMemoryAttachmentBackend,
}

/// Volatile in-memory session store for Anonymous Mode.
pub type InMemorySessionStore = InMemoryConversationStore;

impl InMemoryConversationStore {
    /// Creates a new empty `InMemoryConversationStore`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            index: Arc::new(tokio::sync::RwLock::new(Vec::new())),
            trees: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
            events: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
            subagent_states: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
            lifecycle_states: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
            bookmarks: Arc::new(tokio::sync::RwLock::new(HashMap::new())),
            session_state: Arc::new(tokio::sync::RwLock::new(None)),
            attachments: SharedMemoryAttachmentBackend::new(),
        }
    }

    /// Retrieves the current persisted session state.
    ///
    /// # Errors
    /// Returns [`ChatError`] if retrieval fails.
    pub async fn get_session_state(&self) -> Result<Option<SessionState>, ChatError> {
        let guard = self.session_state.read().await;
        Ok(guard.clone())
    }

    /// Persists the UI session state.
    ///
    /// # Errors
    /// Returns [`ChatError`] if storage fails.
    pub async fn put_session_state(&self, state: &SessionState) -> Result<(), ChatError> {
        let mut guard = self.session_state.write().await;
        *guard = Some(state.clone());
        drop(guard);
        Ok(())
    }
}

impl ConversationStore for InMemoryConversationStore {
    fn load_index(&self) -> StoreFuture<'_, Vec<ConversationSummary>> {
        Box::pin(async move {
            let index = self.index.read().await;
            let res = index.clone();
            drop(index);
            Ok(res)
        })
    }

    fn save_index<'a>(&'a self, summaries: &'a [ConversationSummary]) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            let mut index = self.index.write().await;
            *index = summaries.to_vec();
            drop(index);
            Ok(())
        })
    }

    fn load_conversation<'a>(
        &'a self,
        id: &'a ConversationId,
    ) -> StoreFuture<'a, ConversationTree> {
        Box::pin(async move {
            let trees = self.trees.read().await;
            let res = trees
                .get(id)
                .cloned()
                .ok_or_else(|| ChatError::ConversationNotFound { id: id.clone() });
            drop(trees);
            res
        })
    }

    fn save_snapshot<'a>(
        &'a self,
        id: &'a ConversationId,
        tree: &'a ConversationTree,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            let mut trees = self.trees.write().await;
            trees.insert(id.clone(), tree.clone());
            drop(trees);
            Ok(())
        })
    }

    fn append_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            if events.is_empty() {
                return Ok(());
            }

            {
                let mut ev_map = self.events.write().await;
                ev_map
                    .entry(id.clone())
                    .or_default()
                    .extend_from_slice(events);
                drop(ev_map);
            }

            {
                let mut trees = self.trees.write().await;
                let tree = trees
                    .entry(id.clone())
                    .or_insert_with(|| ConversationTree::new(id.clone(), PresetId::default()));
                for record in events {
                    if let Err(err) = tree.apply_event_to_active_message(&record.event) {
                        tracing::warn!("failed applying event in InMemoryConversationStore: {err}");
                    }
                    tree.last_applied_event_id = Some(record.id.clone());
                }
                drop(trees);
            }

            Ok(())
        })
    }

    fn load_events<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, Vec<ChatEventRecord>> {
        Box::pin(async move {
            let ev_map = self.events.read().await;
            let res = match ev_map.get(id) {
                Some(events) => events.clone(),
                None => Vec::new(),
            };
            drop(ev_map);
            Ok(res)
        })
    }

    fn replace_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()> {
        let (id, events) = (id.clone(), events.to_vec());
        Box::pin(async move {
            self.events.write().await.insert(id, events);
            Ok(())
        })
    }

    fn delete_conversation<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.trees.write().await.remove(id);
            self.events.write().await.remove(id);
            self.bookmarks.write().await.remove(id);
            self.subagent_states
                .write()
                .await
                .retain(|_, v| v.conversation_id != *id);
            let mut index = self.index.write().await;
            index.retain(|s| s.id != *id);
            drop(index);
            Ok(())
        })
    }

    fn get_session_state(&self) -> StoreFuture<'_, Option<SessionState>> {
        Box::pin(async move {
            let guard = self.session_state.read().await;
            Ok(guard.clone())
        })
    }

    fn put_session_state<'a>(&'a self, state: &'a SessionState) -> StoreFuture<'a, ()> {
        let state = state.clone();
        Box::pin(async move {
            let mut guard = self.session_state.write().await;
            *guard = Some(state);
            drop(guard);
            Ok(())
        })
    }
}

impl AttachmentStoreBackend for InMemoryConversationStore {
    fn store_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, crate::types::AttachmentRef> {
        let store = HostCallbackAttachmentStore::with_shared_backend(
            self.attachments.clone(),
            DEFAULT_MAX_ATTACHMENT_BYTES,
        );
        Box::pin(async move { store.store_blob(name, data, explicit_mime).await })
    }

    fn load_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>> {
        let store = HostCallbackAttachmentStore::with_shared_backend(
            self.attachments.clone(),
            DEFAULT_MAX_ATTACHMENT_BYTES,
        );
        Box::pin(async move { store.load_blob(id).await })
    }

    fn blob_exists<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        let store = HostCallbackAttachmentStore::with_shared_backend(
            self.attachments.clone(),
            DEFAULT_MAX_ATTACHMENT_BYTES,
        );
        Box::pin(async move { store.blob_exists(id).await })
    }

    fn delete_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        let store = HostCallbackAttachmentStore::with_shared_backend(
            self.attachments.clone(),
            DEFAULT_MAX_ATTACHMENT_BYTES,
        );
        Box::pin(async move { store.delete_blob(id).await })
    }
}

impl TrajectoryRepository for InMemoryConversationStore {
    fn update_subagent_state<'a>(
        &'a self,
        subagent_id: crate::run::RunId,
        state: &'a SubagentStateSnapshot,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.subagent_states
                .write()
                .await
                .insert(subagent_id.clone(), state.clone());
            self.lifecycle_states
                .write()
                .await
                .insert(subagent_id, state.lifecycle_state.clone());
            Ok(())
        })
    }

    fn load_subagent_state<'a>(
        &'a self,
        subagent_id: &'a crate::run::RunId,
    ) -> StoreFuture<'a, Option<SubagentStateSnapshot>> {
        Box::pin(async move {
            let guard = self.subagent_states.read().await;
            Ok(guard.get(subagent_id).cloned())
        })
    }

    fn list_subagent_states<'a>(
        &'a self,
        conv_id: &'a ConversationId,
    ) -> StoreFuture<'a, Vec<SubagentStateSnapshot>> {
        Box::pin(async move {
            let mut list: Vec<SubagentStateSnapshot> = self
                .subagent_states
                .read()
                .await
                .values()
                .filter(|s| s.conversation_id == *conv_id)
                .cloned()
                .collect();
            list.sort_by(|a, b| a.subagent_id.cmp(&b.subagent_id));
            Ok(list)
        })
    }

    fn update_run_lifecycle_state<'a>(
        &'a self,
        run_id: crate::run::RunId,
        state: &'a RunLifecycleState,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            if let Some(sub) = self.subagent_states.write().await.get_mut(&run_id) {
                sub.lifecycle_state = state.clone();
            }
            self.lifecycle_states
                .write()
                .await
                .insert(run_id, state.clone());
            Ok(())
        })
    }

    fn load_run_lifecycle_state<'a>(
        &'a self,
        run_id: &'a crate::run::RunId,
    ) -> StoreFuture<'a, Option<RunLifecycleState>> {
        Box::pin(async move {
            let guard = self.lifecycle_states.read().await;
            Ok(guard.get(run_id).cloned())
        })
    }

    fn list_all_run_lifecycle_states(
        &self,
    ) -> StoreFuture<'_, Vec<(crate::run::RunId, RunLifecycleState)>> {
        Box::pin(async move {
            let mut entries: Vec<(crate::run::RunId, RunLifecycleState)> = self
                .lifecycle_states
                .read()
                .await
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(entries)
        })
    }

    fn save_bookmark<'a>(
        &'a self,
        conv_id: &'a ConversationId,
        bookmark: &'a BookmarkEntry,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            {
                let mut guard = self.bookmarks.write().await;
                let list = guard.entry(conv_id.clone()).or_default();
                if let Some(existing) = list.iter_mut().find(|b| b.id == bookmark.id) {
                    *existing = bookmark.clone();
                } else {
                    list.push(bookmark.clone());
                }
                drop(guard);
            }
            Ok(())
        })
    }

    fn list_bookmarks<'a>(
        &'a self,
        conv_id: &'a ConversationId,
    ) -> StoreFuture<'a, Vec<BookmarkEntry>> {
        Box::pin(async move {
            let guard = self.bookmarks.read().await;
            Ok(match guard.get(conv_id) {
                Some(bookmarks) => bookmarks.clone(),
                None => Vec::new(),
            })
        })
    }

    fn delete_bookmark<'a>(
        &'a self,
        conv_id: &'a ConversationId,
        bookmark_id: &'a str,
    ) -> StoreFuture<'a, bool> {
        Box::pin(async move {
            let mut guard = self.bookmarks.write().await;
            if let Some(list) = guard.get_mut(conv_id) {
                let before = list.len();
                list.retain(|b| b.id != bookmark_id);
                Ok(list.len() < before)
            } else {
                Ok(false)
            }
        })
    }

    fn store_attachment_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, crate::types::AttachmentRef> {
        let store = HostCallbackAttachmentStore::with_shared_backend(
            self.attachments.clone(),
            DEFAULT_MAX_ATTACHMENT_BYTES,
        );
        Box::pin(async move { store.store(name, data, explicit_mime).await })
    }

    fn load_attachment_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>> {
        let store = HostCallbackAttachmentStore::with_shared_backend(
            self.attachments.clone(),
            DEFAULT_MAX_ATTACHMENT_BYTES,
        );
        Box::pin(async move { store.read(id.as_str()).await })
    }
}

/// Filesystem-backed conversation store implementing atomic writes, optional encryption, and event log fsyncs.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct FileConversationStore {
    base_dir: PathBuf,
    cipher: Option<Arc<EncryptionCipher>>,
}

#[cfg(not(target_arch = "wasm32"))]
mod store_tail;

/// Atomically writes `content` to `target` via a temporary file, `fsync` (`sync_all`), and atomic `rename` (`L80.F.6`).
#[cfg(not(target_arch = "wasm32"))]
pub use crate::maintenance::atomic_write_file;
