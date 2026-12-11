//! Host callback trajectory storage engine for Browser and Flutter targets.
//!
//! Implements [`HostCallbackConversationStore`] bridging [`ConversationStore`],
//! [`AttachmentStoreBackend`], and [`TrajectoryRepository`] to Flutter `DartFnFuture`
//! callbacks (`IndexedDB` + `opfs://ferrislm_media_db/<sha256>`).
//! Design: `docs/design/application_surface.md` §21.1 and `docs/design/persistence_and_resume.md` §3.1.

use std::{collections::HashMap, fmt, sync::Arc};

use flm_agent::DurableGenerationCheckpoint;

pub use crate::studio_features::{BookmarkEntry, RunLifecycleState, SubagentStateSnapshot};
use crate::{
    attachments::{
        AttachmentId, AttachmentStoreBackend, DEFAULT_MAX_ATTACHMENT_BYTES,
        HostAttachmentCallbacks, HostCallbackAttachmentStore, SharedMemoryAttachmentBackend,
    },
    error::ChatError,
    events::ChatEventRecord,
    run::RunId,
    session_state::SessionState,
    store::{ConversationStore, StoreFuture, TrajectoryRepository},
    tree::ConversationTree,
    types::{AttachmentRef, ConversationId, ConversationSummary},
};

/// Canonical SQLite-compatible pragma header retained for `IndexedDB` state compatibility.
pub const SQLITE_WAL_PRAGMA_HEADER: &str =
    "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;";

/// Serializable database state persisted inside `HostCallbackConversationStore` / `IndexedDB`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrajectoryDbState {
    /// Active journal pragma header (`PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;`).
    pub pragma_header: String,
    /// Monotonically increasing WAL sequence counter.
    pub wal_sequence: u64,
    /// Global conversation summary index.
    pub index: Vec<ConversationSummary>,
    /// Full conversation tree snapshots keyed by conversation ID.
    pub trees: HashMap<ConversationId, ConversationTree>,
    /// Append-only event logs keyed by conversation ID.
    pub events: HashMap<ConversationId, Vec<ChatEventRecord>>,
    /// Subagent run state snapshots keyed by subagent `RunId`.
    pub subagent_states: HashMap<RunId, SubagentStateSnapshot>,
    /// Run lifecycle states keyed by `RunId`.
    pub lifecycle_states: HashMap<RunId, RunLifecycleState>,
    /// Active bookmarks keyed by conversation ID.
    pub bookmarks: HashMap<ConversationId, Vec<BookmarkEntry>>,
    /// Active session state, if any.
    #[serde(default)]
    pub session_state: Option<SessionState>,
    /// Fine-grained generation checkpoints keyed by turn ID.
    #[serde(default)]
    pub checkpoints: HashMap<String, DurableGenerationCheckpoint>,
}

impl Default for TrajectoryDbState {
    fn default() -> Self {
        Self {
            pragma_header: SQLITE_WAL_PRAGMA_HEADER.to_owned(),
            wal_sequence: 0,
            index: Vec::new(),
            trees: HashMap::new(),
            events: HashMap::new(),
            subagent_states: HashMap::new(),
            lifecycle_states: HashMap::new(),
            bookmarks: HashMap::new(),
            session_state: None,
            checkpoints: HashMap::new(),
        }
    }
}

/// Atomic mutation recorded in host database state.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "op", content = "payload", rename_all = "snake_case")]
enum WalMutation {
    SaveIndex(Vec<ConversationSummary>),
    SaveSnapshot {
        id: ConversationId,
        tree: Box<ConversationTree>,
    },
    AppendEvents {
        id: ConversationId,
        events: Vec<ChatEventRecord>,
    },
    ReplaceEvents {
        id: ConversationId,
        events: Vec<ChatEventRecord>,
    },
    DeleteConversation {
        id: ConversationId,
    },
    UpdateSubagentState {
        subagent_id: RunId,
        state: Box<SubagentStateSnapshot>,
    },
    UpdateRunLifecycleState {
        run_id: RunId,
        state: RunLifecycleState,
    },
    SaveBookmark {
        conv_id: ConversationId,
        bookmark: BookmarkEntry,
    },
    DeleteBookmark {
        conv_id: ConversationId,
        bookmark_id: String,
    },
    #[serde(rename = "save_session_state", alias = "put_session_state")]
    PutSessionState(Box<SessionState>),
    PutCheckpoint {
        turn_id: String,
        checkpoint: Box<DurableGenerationCheckpoint>,
    },
    DeleteCheckpoint {
        turn_id: String,
    },
}

impl TrajectoryDbState {
    fn apply_mutation(&mut self, sequence: u64, mutation: WalMutation) {
        self.wal_sequence = sequence;
        match mutation {
            WalMutation::SaveIndex(summaries) => {
                self.index = summaries;
            }
            WalMutation::SaveSnapshot { id, tree } => {
                self.trees.insert(id, *tree);
            }
            WalMutation::AppendEvents { id, events } => {
                let log = self.events.entry(id.clone()).or_default();
                for record in &events {
                    if let Some(tree) = self.trees.get_mut(&id) {
                        if let Err(err) = tree.apply_event_to_active_message(&record.event) {
                            tracing::warn!("failed applying event to tree '{id}': {err}");
                        }
                        tree.last_applied_event_id = Some(record.id.clone());
                    }
                }
                log.extend(events);
            }
            WalMutation::ReplaceEvents { id, events } => {
                self.events.insert(id, events);
            }
            WalMutation::DeleteConversation { id } => {
                self.trees.remove(&id);
                self.events.remove(&id);
                self.bookmarks.remove(&id);
                self.index.retain(|s| s.id != id);
            }
            WalMutation::UpdateSubagentState { subagent_id, state } => {
                self.lifecycle_states
                    .insert(subagent_id.clone(), state.lifecycle_state.clone());
                self.subagent_states.insert(subagent_id, *state);
            }
            WalMutation::UpdateRunLifecycleState { run_id, state } => {
                if let Some(sub) = self.subagent_states.get_mut(&run_id) {
                    sub.lifecycle_state = state.clone();
                }
                self.lifecycle_states.insert(run_id, state);
            }
            WalMutation::SaveBookmark { conv_id, bookmark } => {
                let list = self.bookmarks.entry(conv_id).or_default();
                if let Some(existing) = list.iter_mut().find(|b| b.id == bookmark.id) {
                    *existing = bookmark;
                } else {
                    list.push(bookmark);
                }
            }
            WalMutation::DeleteBookmark {
                conv_id,
                bookmark_id,
            } => {
                if let Some(list) = self.bookmarks.get_mut(&conv_id) {
                    list.retain(|b| b.id != bookmark_id);
                }
            }
            WalMutation::PutSessionState(state) => {
                self.session_state = Some(*state);
            }
            WalMutation::PutCheckpoint {
                turn_id,
                checkpoint,
            } => {
                self.checkpoints.insert(turn_id, *checkpoint);
            }
            WalMutation::DeleteCheckpoint { turn_id } => {
                self.checkpoints.remove(&turn_id);
            }
        }
    }
}

/// Callback contract for host-managed trajectory storage.
///
/// Persists trajectory records into `IndexedDB` / `wa-sqlite` over OPFS via Flutter `DartFnFuture` callbacks.
pub trait HostConversationCallbacks: Send + Sync + fmt::Debug {
    /// Loads the serialized [`TrajectoryDbState`] JSON payload from the host `IndexedDB` store.
    fn load_db_state(&self) -> StoreFuture<'_, Option<Vec<u8>>>;

    /// Transactionally commits the serialized [`TrajectoryDbState`] JSON payload to the host `IndexedDB` store.
    fn commit_db_state<'a>(&'a self, payload: &'a [u8]) -> StoreFuture<'a, ()>;
}

/// Thread-safe simulated host database for browser reload tests.
///
/// Combines `IndexedDB` trajectory state and `opfs://ferrislm_media_db/<sha256>` attachment storage.
#[derive(Debug, Default, Clone)]
pub struct SharedHostDatabase {
    db_bytes: Arc<tokio::sync::RwLock<Option<Vec<u8>>>>,
    attachments: SharedMemoryAttachmentBackend,
}

impl SharedHostDatabase {
    /// Creates a new empty `SharedHostDatabase`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            db_bytes: Arc::new(tokio::sync::RwLock::new(None)),
            attachments: SharedMemoryAttachmentBackend::new(),
        }
    }

    /// Accesses the shared OPFS attachment backend (`opfs://ferrislm_media_db/<sha256>`).
    #[must_use]
    pub const fn attachment_backend(&self) -> &SharedMemoryAttachmentBackend {
        &self.attachments
    }
}

impl HostConversationCallbacks for SharedHostDatabase {
    fn load_db_state(&self) -> StoreFuture<'_, Option<Vec<u8>>> {
        Box::pin(async move {
            let guard = self.db_bytes.read().await;
            Ok(guard.clone())
        })
    }

    fn commit_db_state<'a>(&'a self, payload: &'a [u8]) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            *self.db_bytes.write().await = Some(payload.to_vec());
            Ok(())
        })
    }
}

/// Browser & Flutter `DartFnFuture` callback trajectory store.
///
/// Bridges [`ConversationStore`], [`AttachmentStoreBackend`], and [`TrajectoryRepository`]
/// to Flutter's `IndexedDB` and `opfs://ferrislm_media_db/<sha256>` (`docs/design/application_surface.md` §21.1).
#[derive(Debug, Clone)]
pub struct HostCallbackConversationStore {
    callbacks: Arc<dyn HostConversationCallbacks>,
    attachment_store: HostCallbackAttachmentStore,
}

impl HostCallbackConversationStore {
    /// Creates a new `HostCallbackConversationStore` from explicit conversation and attachment callbacks.
    #[must_use]
    pub fn new(
        callbacks: Arc<dyn HostConversationCallbacks>,
        attachment_store: HostCallbackAttachmentStore,
    ) -> Self {
        Self {
            callbacks,
            attachment_store,
        }
    }

    /// Creates a `HostCallbackConversationStore` connected to a [`SharedHostDatabase`].
    ///
    /// Allows full tab/process reload simulation against the same `IndexedDB` + OPFS state.
    #[must_use]
    pub fn from_shared_host_db(host_db: &SharedHostDatabase) -> Self {
        let conv_cb: Arc<dyn HostConversationCallbacks> = Arc::new(host_db.clone());
        let att_cb: Arc<dyn HostAttachmentCallbacks> =
            Arc::new(host_db.attachment_backend().clone());
        Self::new(
            conv_cb,
            HostCallbackAttachmentStore::new(att_cb, DEFAULT_MAX_ATTACHMENT_BYTES),
        )
    }

    /// Accesses the paired [`HostCallbackAttachmentStore`].
    #[must_use]
    pub const fn attachment_store(&self) -> &HostCallbackAttachmentStore {
        &self.attachment_store
    }

    async fn read_state(&self) -> Result<TrajectoryDbState, ChatError> {
        match self.callbacks.load_db_state().await? {
            Some(bytes) if !bytes.is_empty() => {
                serde_json::from_slice::<TrajectoryDbState>(&bytes).map_err(ChatError::from)
            }
            _ => Ok(TrajectoryDbState::default()),
        }
    }

    async fn mutate_state(&self, mutation: WalMutation) -> Result<(), ChatError> {
        let mut state = self.read_state().await?;
        let next_seq = state.wal_sequence.saturating_add(1);
        state.apply_mutation(next_seq, mutation);
        let payload = serde_json::to_vec(&state)?;
        self.callbacks.commit_db_state(&payload).await
    }

    /// Retrieves the current persisted session state, if any.
    pub fn get_session_state(&self) -> StoreFuture<'_, Option<SessionState>> {
        Box::pin(async move {
            let state = self.read_state().await?;
            Ok(state.session_state)
        })
    }

    /// Persists the UI session state.
    pub fn put_session_state<'a>(&'a self, state: &'a SessionState) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.mutate_state(WalMutation::PutSessionState(Box::new(state.clone())))
                .await
        })
    }

    /// Retrieves a persisted generation checkpoint for a turn, if present.
    pub fn get_checkpoint(
        &self,
        turn_id: &str,
    ) -> StoreFuture<'_, Option<DurableGenerationCheckpoint>> {
        let turn_id = turn_id.to_owned();
        Box::pin(async move {
            let state = self.read_state().await?;
            Ok(state.checkpoints.get(&turn_id).cloned())
        })
    }

    /// Persists a generation checkpoint for a turn.
    pub fn put_checkpoint<'a>(
        &'a self,
        turn_id: &'a str,
        cp: &'a DurableGenerationCheckpoint,
    ) -> StoreFuture<'a, ()> {
        let turn_id = turn_id.to_owned();
        let checkpoint = Box::new(cp.clone());
        Box::pin(async move {
            self.mutate_state(WalMutation::PutCheckpoint {
                turn_id,
                checkpoint,
            })
            .await
        })
    }

    /// Deletes a persisted generation checkpoint for a turn.
    pub fn delete_checkpoint<'a>(&'a self, turn_id: &'a str) -> StoreFuture<'a, ()> {
        let turn_id = turn_id.to_owned();
        Box::pin(async move {
            self.mutate_state(WalMutation::DeleteCheckpoint { turn_id })
                .await
        })
    }
}

impl ConversationStore for HostCallbackConversationStore {
    fn load_index(&self) -> StoreFuture<'_, Vec<ConversationSummary>> {
        Box::pin(async move {
            let state = self.read_state().await?;
            Ok(state.index)
        })
    }

    fn save_index<'a>(&'a self, summaries: &'a [ConversationSummary]) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.mutate_state(WalMutation::SaveIndex(summaries.to_vec()))
                .await
        })
    }

    fn load_conversation<'a>(
        &'a self,
        id: &'a ConversationId,
    ) -> StoreFuture<'a, ConversationTree> {
        Box::pin(async move {
            let state = self.read_state().await?;
            state
                .trees
                .get(id)
                .cloned()
                .ok_or_else(|| ChatError::ConversationNotFound { id: id.clone() })
        })
    }

    fn save_snapshot<'a>(
        &'a self,
        id: &'a ConversationId,
        tree: &'a ConversationTree,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.mutate_state(WalMutation::SaveSnapshot {
                id: id.clone(),
                tree: Box::new(tree.clone()),
            })
            .await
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
            self.mutate_state(WalMutation::AppendEvents {
                id: id.clone(),
                events: events.to_vec(),
            })
            .await
        })
    }

    fn load_events<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, Vec<ChatEventRecord>> {
        Box::pin(async move {
            let state = self.read_state().await?;
            Ok(match state.events.get(id) {
                Some(events) => events.clone(),
                None => Vec::new(),
            })
        })
    }

    fn replace_events<'a>(
        &'a self,
        id: &'a ConversationId,
        events: &'a [ChatEventRecord],
    ) -> StoreFuture<'a, ()> {
        let (id, events) = (id.clone(), events.to_vec());
        Box::pin(async move {
            self.mutate_state(WalMutation::ReplaceEvents { id, events })
                .await
        })
    }

    fn delete_conversation<'a>(&'a self, id: &'a ConversationId) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.mutate_state(WalMutation::DeleteConversation { id: id.clone() })
                .await
        })
    }

    fn get_session_state(&self) -> StoreFuture<'_, Option<SessionState>> {
        self.get_session_state()
    }

    fn put_session_state<'a>(&'a self, state: &'a SessionState) -> StoreFuture<'a, ()> {
        self.put_session_state(state)
    }

    fn get_checkpoint(
        &self,
        turn_id: &str,
    ) -> StoreFuture<'_, Option<DurableGenerationCheckpoint>> {
        self.get_checkpoint(turn_id)
    }

    fn put_checkpoint<'a>(
        &'a self,
        turn_id: &'a str,
        cp: &'a DurableGenerationCheckpoint,
    ) -> StoreFuture<'a, ()> {
        self.put_checkpoint(turn_id, cp)
    }

    fn delete_checkpoint<'a>(&'a self, turn_id: &'a str) -> StoreFuture<'a, ()> {
        self.delete_checkpoint(turn_id)
    }
}

impl AttachmentStoreBackend for HostCallbackConversationStore {
    fn store_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, AttachmentRef> {
        self.attachment_store.store_blob(name, data, explicit_mime)
    }

    fn load_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>> {
        self.attachment_store.load_blob(id)
    }

    fn blob_exists<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        self.attachment_store.blob_exists(id)
    }

    fn delete_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, bool> {
        self.attachment_store.delete_blob(id)
    }
}

impl TrajectoryRepository for HostCallbackConversationStore {
    fn update_subagent_state<'a>(
        &'a self,
        subagent_id: RunId,
        state: &'a SubagentStateSnapshot,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.mutate_state(WalMutation::UpdateSubagentState {
                subagent_id,
                state: Box::new(state.clone()),
            })
            .await
        })
    }

    fn load_subagent_state<'a>(
        &'a self,
        subagent_id: &'a RunId,
    ) -> StoreFuture<'a, Option<SubagentStateSnapshot>> {
        Box::pin(async move {
            let state = self.read_state().await?;
            Ok(state.subagent_states.get(subagent_id).cloned())
        })
    }

    fn list_subagent_states<'a>(
        &'a self,
        conv_id: &'a ConversationId,
    ) -> StoreFuture<'a, Vec<SubagentStateSnapshot>> {
        Box::pin(async move {
            let state = self.read_state().await?;
            let mut list: Vec<SubagentStateSnapshot> = state
                .subagent_states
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
        run_id: RunId,
        state: &'a RunLifecycleState,
    ) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            self.mutate_state(WalMutation::UpdateRunLifecycleState {
                run_id,
                state: state.clone(),
            })
            .await
        })
    }

    fn load_run_lifecycle_state<'a>(
        &'a self,
        run_id: &'a RunId,
    ) -> StoreFuture<'a, Option<RunLifecycleState>> {
        Box::pin(async move {
            let state = self.read_state().await?;
            Ok(state.lifecycle_states.get(run_id).cloned())
        })
    }

    fn list_all_run_lifecycle_states(&self) -> StoreFuture<'_, Vec<(RunId, RunLifecycleState)>> {
        Box::pin(async move {
            let state = self.read_state().await?;
            let mut entries: Vec<(RunId, RunLifecycleState)> =
                state.lifecycle_states.into_iter().collect();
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
            self.mutate_state(WalMutation::SaveBookmark {
                conv_id: conv_id.clone(),
                bookmark: bookmark.clone(),
            })
            .await
        })
    }

    fn list_bookmarks<'a>(
        &'a self,
        conv_id: &'a ConversationId,
    ) -> StoreFuture<'a, Vec<BookmarkEntry>> {
        Box::pin(async move {
            let state = self.read_state().await?;
            Ok(match state.bookmarks.get(conv_id) {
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
            let state = self.read_state().await?;
            let existed = state
                .bookmarks
                .get(conv_id)
                .is_some_and(|list| list.iter().any(|b| b.id == bookmark_id));
            if existed {
                self.mutate_state(WalMutation::DeleteBookmark {
                    conv_id: conv_id.clone(),
                    bookmark_id: bookmark_id.to_owned(),
                })
                .await?;
            }
            Ok(existed)
        })
    }

    fn store_attachment_blob<'a>(
        &'a self,
        name: &'a str,
        data: &'a [u8],
        explicit_mime: Option<&'a str>,
    ) -> StoreFuture<'a, AttachmentRef> {
        self.attachment_store.store_blob(name, data, explicit_mime)
    }

    fn load_attachment_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>> {
        self.attachment_store.load_blob(id)
    }
}
