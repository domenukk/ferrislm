//! [`RedbTrajectoryStore`] — native `redb` (`trajectories.redb`) store for conversations,
//! snapshots, events, lifecycle state, and bookmarks (`docs/design/persistence_and_resume.md` §3.1).

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::DurableGenerationCheckpoint;
use redb::{Database, Durability, ReadableDatabase as _, ReadableTable, TableDefinition};
use serde::{Serialize, de::DeserializeOwned};

use crate::{
    attachments::{
        AttachmentId, AttachmentStore, AttachmentStoreBackend, DEFAULT_MAX_ATTACHMENT_BYTES,
    },
    encryption::EncryptionCipher,
    error::ChatError,
    events::ChatEventRecord,
    run::RunId,
    session_state::{
        CURRENT_STORE_SCHEMA_VERSION as SESSION_CURRENT_STORE_SCHEMA_VERSION,
        META_SCHEMA_VERSION_KEY as SESSION_META_SCHEMA_VERSION_KEY, SessionState,
    },
    store::{ConversationStore, StoreFuture, TrajectoryRepository},
    studio_features::{BookmarkEntry, RunLifecycleState, SubagentStateSnapshot},
    tree::ConversationTree,
    types::{AttachmentRef, ConversationId, ConversationSummary},
};

/// File name of the `redb` database inside the store directory.
pub const FILE_TRAJECTORIES_REDB: &str = "trajectories.redb";
/// Seconds in a single 24-hour day.
pub const SECS_PER_DAY: u64 = 86_400;
/// Key under which the store schema version (`u32`) lives in [`TABLE_META`] (`L75.J.2`).
pub const META_SCHEMA_VERSION_KEY: &str = SESSION_META_SCHEMA_VERSION_KEY;
/// Current schema version written to [`TABLE_META`] under [`META_SCHEMA_VERSION_KEY`] (`L75.J.2`).
pub const CURRENT_STORE_SCHEMA_VERSION: u32 = SESSION_CURRENT_STORE_SCHEMA_VERSION;
/// Key under which the conversation summary index lives in [`TABLE_META`].
pub const META_INDEX_KEY: &str = "index";
/// Key under which the active session state lives in [`TABLE_SESSION_STATE`].
pub const KEY_SESSION_STATE_CURRENT: &str = "current";
/// Sequence number of the first event of every conversation.
const FIRST_EVENT_SEQ: u64 = 0;

/// Small singleton documents (`index`, `schema_version`).
pub const TABLE_META: TableDefinition<'_, &str, &[u8]> = TableDefinition::new("meta");
/// Singleton session state document (`current`).
pub const TABLE_SESSION_STATE: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("session_state");
/// `conversation_id → ConversationTree`.
pub const TABLE_SNAPSHOTS: TableDefinition<'_, &str, &[u8]> = TableDefinition::new("snapshots");
/// `(conversation_id, seq) → ChatEventRecord`, append-only per conversation.
pub const TABLE_EVENTS: TableDefinition<'_, (&str, u64), &[u8]> = TableDefinition::new("events");
/// `subagent_run_id → SubagentStateSnapshot`.
pub const TABLE_SUBAGENT_STATES: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("subagent_states");
/// `run_id → RunLifecycleState`.
pub const TABLE_RUN_LIFECYCLE: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("run_lifecycle");
/// `(conversation_id, bookmark_id) → BookmarkEntry`.
pub const TABLE_BOOKMARKS: TableDefinition<'_, (&str, &str), &[u8]> =
    TableDefinition::new("bookmarks");
/// `(conversation_id, checkpoint_id) → DurableGenerationCheckpoint`.
pub const TABLE_CHECKPOINTS: TableDefinition<'_, (&str, &str), &[u8]> =
    TableDefinition::new("checkpoints");

/// Serialises values to JSON and, when a cipher is configured, seals them in an AES-GCM envelope.
///
/// Keys stay plaintext (conversation and run ids); values never do in encrypted mode.
#[derive(Clone, Default)]
pub(crate) struct ValueCodec {
    cipher: Option<Arc<EncryptionCipher>>,
}

impl fmt::Debug for ValueCodec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValueCodec")
            .field("encrypted", &self.cipher.is_some())
            .finish()
    }
}

impl ValueCodec {
    pub(crate) fn encode<T: Serialize>(&self, value: &T) -> Result<Vec<u8>, ChatError> {
        let json = serde_json::to_vec(value)?;
        match &self.cipher {
            Some(cipher) => cipher.encrypt(&json),
            None => Ok(json),
        }
    }

    pub(crate) fn encode_compressed<T: Serialize>(&self, value: &T) -> Result<Vec<u8>, ChatError> {
        let json = serde_json::to_vec(value)?;
        let compressed = crate::maintenance::compress_flmz(&json);
        match &self.cipher {
            Some(cipher) => cipher.encrypt(&compressed),
            None => Ok(compressed),
        }
    }

    pub(crate) fn is_raw_flmz_compressed(&self, bytes: &[u8]) -> bool {
        let is_envelope = EncryptionCipher::is_encrypted_envelope(bytes);
        match (&self.cipher, is_envelope) {
            (Some(cipher), true) => cipher
                .decrypt(bytes)
                .is_ok_and(|plain| crate::maintenance::is_flmz_compressed(&plain)),
            (None, false) => crate::maintenance::is_flmz_compressed(bytes),
            _ => false,
        }
    }

    pub(crate) fn decode_raw_json(&self, table: &str, bytes: &[u8]) -> Result<Vec<u8>, ChatError> {
        let is_envelope = EncryptionCipher::is_encrypted_envelope(bytes);
        let raw = match (&self.cipher, is_envelope) {
            (Some(cipher), true) => cipher.decrypt(bytes)?,
            (Some(_), false) => {
                return Err(ChatError::Store {
                    details: format!("unencrypted record in encrypted `{table}` table"),
                });
            }
            (None, true) => {
                return Err(ChatError::Store {
                    details: format!(
                        "encrypted record in `{table}` table but no storage key is configured"
                    ),
                });
            }
            (None, false) => bytes.to_vec(),
        };
        crate::maintenance::decompress_flmz_if_present(&raw)
    }

    pub(crate) fn cipher_ref(&self) -> Option<&EncryptionCipher> {
        self.cipher.as_deref()
    }

    pub(crate) fn is_encryption_mismatch(&self, err: &ChatError) -> bool {
        matches!(err, ChatError::DecryptionFailed { .. })
            || matches!(
                err,
                ChatError::Store { details }
                    if (self.cipher.is_none() && details.contains("encrypted record in"))
                        || (self.cipher.is_some()
                            && details.contains("unencrypted record in encrypted"))
            )
    }

    pub(crate) fn decode<T: DeserializeOwned>(
        &self,
        table: &str,
        bytes: &[u8],
    ) -> Result<T, ChatError> {
        let json = self.decode_raw_json(table, bytes)?;
        serde_json::from_slice(&json).map_err(Into::into)
    }
}

pub(crate) fn store_error(context: &'static str, err: impl fmt::Display) -> ChatError {
    ChatError::Store {
        details: format!("{context}: {err}"),
    }
}

/// `redb`-backed [`TrajectoryRepository`] for desktop and mobile hosts.
#[derive(Debug, Clone)]
pub struct RedbTrajectoryStore {
    pub(crate) base_dir: PathBuf,
    pub(crate) db: Arc<Database>,
    pub(crate) codec: ValueCodec,
    attachment_store: AttachmentStore,
}

impl RedbTrajectoryStore {
    /// Opens (or creates) `<base_dir>/trajectories.redb` without encryption.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the directory or database cannot be created or opened.
    pub async fn open(base_dir: impl Into<PathBuf>) -> Result<Self, ChatError> {
        Self::open_with(base_dir, None, DEFAULT_MAX_ATTACHMENT_BYTES).await
    }

    /// Opens (or creates) an encrypted store; every value is an AES-GCM envelope under `cipher`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the directory or database cannot be created or opened.
    pub async fn open_encrypted(
        base_dir: impl Into<PathBuf>,
        cipher: Arc<EncryptionCipher>,
    ) -> Result<Self, ChatError> {
        Self::open_with(base_dir, Some(cipher), DEFAULT_MAX_ATTACHMENT_BYTES).await
    }

    /// Opens (or creates) a store with explicit encryption and attachment-size settings.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the directory or database cannot be created or opened.
    pub async fn open_with(
        base_dir: impl Into<PathBuf>,
        cipher: Option<Arc<EncryptionCipher>>,
        max_attachment_bytes: usize,
    ) -> Result<Self, ChatError> {
        let base_dir = base_dir.into();
        tokio::fs::create_dir_all(&base_dir).await?;
        let db_path = base_dir.join(FILE_TRAJECTORIES_REDB);
        let codec = ValueCodec { cipher };
        let codec_for_open = codec.clone();
        let db = tokio::task::spawn_blocking(move || {
            crate::ledger_store::open_or_reuse_redb_database(&db_path, &codec_for_open)
        })
        .await
        .map_err(|err| store_error("open task", err))??;
        Ok(Self {
            attachment_store: AttachmentStore::new(base_dir.clone(), max_attachment_bytes),
            base_dir,
            db,
            codec,
        })
    }

    /// Reads the active store schema version persisted under [`META_SCHEMA_VERSION_KEY`].
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decoding [`META_SCHEMA_VERSION_KEY`] fails.
    pub async fn schema_version(&self) -> Result<u32, ChatError> {
        self.read("read schema version", |txn, codec| {
            let table = txn
                .open_table(TABLE_META)
                .map_err(|err| store_error("open meta", err))?;
            match table
                .get(META_SCHEMA_VERSION_KEY)
                .map_err(|err| store_error("get schema_version", err))?
            {
                Some(bytes) => codec.decode("meta", bytes.value()),
                None => Err(ChatError::Store {
                    details: "missing schema_version key in meta table".to_owned(),
                }),
            }
        })
        .await
    }

    /// Directory holding the database file and attachment blobs.
    #[must_use]
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// Path of the database file.
    #[must_use]
    pub fn db_path(&self) -> PathBuf {
        self.base_dir.join(FILE_TRAJECTORIES_REDB)
    }

    /// Whether values are sealed with AES-GCM.
    #[must_use]
    pub const fn is_encrypted(&self) -> bool {
        self.codec.cipher.is_some()
    }

    /// Content-addressed attachment blobs (`<base_dir>/attachments/<sha256>.blob`).
    #[must_use]
    pub const fn attachment_store(&self) -> &AttachmentStore {
        &self.attachment_store
    }

    /// Copies every conversation (index, snapshot, events) from `source` into this store.
    ///
    /// Used once to migrate the legacy JSON-per-conversation layout; returns the number of
    /// conversations imported.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading from `source` or writing here fails; a partial import
    /// is safe to repeat because every write is idempotent.
    pub async fn import_from(&self, source: &dyn ConversationStore) -> Result<usize, ChatError> {
        let index = source.load_index().await?;
        let mut imported_summaries = Vec::with_capacity(index.len());
        for summary in &index {
            match source.load_conversation(&summary.id).await {
                Ok(tree) => {
                    self.save_snapshot(&summary.id, &tree).await?;
                    match source.load_events(&summary.id).await {
                        Ok(events) => {
                            if let Err(err) = self.replace_events(&summary.id, &events).await {
                                tracing::debug!(id = %summary.id, error = %err, "replace_events skipped during import_from");
                            }
                        }
                        Err(err) => {
                            tracing::warn!(id = %summary.id, error = %err, "failed loading legacy events during import_from; keeping snapshot");
                        }
                    }
                    imported_summaries.push(summary.clone());
                }
                Err(err) if self.codec.is_encryption_mismatch(&err) => return Err(err),
                Err(err) => {
                    tracing::warn!(id = %summary.id, error = %err, "skipping unrecoverable legacy conversation during import_from");
                }
            }
        }
        if !imported_summaries.is_empty() {
            self.save_index(&imported_summaries).await?;
        }
        match source.get_session_state().await {
            Ok(Some(state)) => {
                self.put_session_state(&state).await?;
            }
            Ok(None) => {}
            Err(err) => {
                tracing::warn!(error = %err, "failed loading legacy session state during import_from");
            }
        }
        Ok(imported_summaries.len())
    }

    /// Retrieves the persisted session state if present.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decoding session state fails.
    pub async fn get_session_state(&self) -> Result<Option<SessionState>, ChatError> {
        self.read("get session state", |txn, codec| {
            let table = txn
                .open_table(TABLE_SESSION_STATE)
                .map_err(|err| store_error("open session_state", err))?;
            match table
                .get(KEY_SESSION_STATE_CURRENT)
                .map_err(|err| store_error("get session_state", err))?
            {
                Some(bytes) => match codec.decode::<SessionState>("session_state", bytes.value()) {
                    Ok(decoded) => Ok(Some(decoded)),
                    Err(err) if codec.is_encryption_mismatch(&err) => Err(err),
                    Err(err) => {
                        tracing::warn!(error = %err, "corrupted session_state record; returning None");
                        Ok(None)
                    }
                },
                None => Ok(None),
            }
        })
        .await
    }

    /// Persists the current session state.
    ///
    /// # Errors
    /// Returns [`ChatError`] if encoding or writing session state fails.
    pub async fn put_session_state(&self, state: &SessionState) -> Result<(), ChatError> {
        let base_dir = self.base_dir.clone();
        let state = state.clone();
        self.write("put session state", move |txn, codec| {
            crate::db_recovery::append_recovery_journal_entry(&base_dir, codec, &state);
            let bytes = codec.encode(&state)?;
            let mut table = txn
                .open_table(TABLE_SESSION_STATE)
                .map_err(|err| store_error("open session_state", err))?;
            let prev = table
                .insert(KEY_SESSION_STATE_CURRENT, bytes.as_slice())
                .map_err(|err| store_error("put session_state", err))?;
            drop(prev);
            Ok(())
        })
        .await
    }

    /// Saves a fine-grained generation checkpoint for an active turn.
    ///
    /// # Errors
    /// Returns [`ChatError`] if encoding or writing fails.
    pub async fn save_generation_checkpoint(
        &self,
        checkpoint: &DurableGenerationCheckpoint,
    ) -> Result<(), ChatError> {
        let base_dir = self.base_dir.clone();
        let conv_id = checkpoint.trajectory_id.clone();
        let checkpoint_id = checkpoint.run_id.clone();
        let ckpt = checkpoint.clone();
        self.write("save generation checkpoint", move |txn, codec| {
            crate::db_recovery::append_recovery_journal_entry(&base_dir, codec, &ckpt);
            let bytes = codec.encode(&ckpt)?;
            txn.open_table(TABLE_CHECKPOINTS)
                .map_err(|err| store_error("open checkpoints", err))?
                .insert((conv_id.as_str(), checkpoint_id.as_str()), bytes.as_slice())
                .map_err(|err| store_error("put checkpoint", err))?;
            Ok(())
        })
        .await
    }

    /// Loads a generation checkpoint by conversation and run identifier.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decoding fails.
    pub async fn load_generation_checkpoint(
        &self,
        conv_id: &ConversationId,
        checkpoint_id: &str,
    ) -> Result<Option<DurableGenerationCheckpoint>, ChatError> {
        let conv = conv_id.as_str().to_owned();
        let id = checkpoint_id.to_owned();
        self.read("load generation checkpoint", move |txn, codec| {
            let table = txn
                .open_table(TABLE_CHECKPOINTS)
                .map_err(|err| store_error("open checkpoints", err))?;
            match table
                .get((conv.as_str(), id.as_str()))
                .map_err(|err| store_error("get checkpoint", err))?
            {
                Some(bytes) => match codec.decode("checkpoints", bytes.value()) {
                    Ok(ckpt) => Ok(Some(ckpt)),
                    Err(err) if codec.is_encryption_mismatch(&err) => Err(err),
                    Err(err) => {
                        tracing::warn!(error = %err, "skipping corrupted generation checkpoint");
                        Ok(None)
                    }
                },
                None => Ok(None),
            }
        })
        .await
    }

    /// Deletes a generation checkpoint by conversation and run identifier.
    ///
    /// # Errors
    /// Returns [`ChatError`] if table access fails.
    pub async fn delete_generation_checkpoint(
        &self,
        conv_id: &ConversationId,
        checkpoint_id: &str,
    ) -> Result<bool, ChatError> {
        let conv = conv_id.as_str().to_owned();
        let id = checkpoint_id.to_owned();
        self.write("delete generation checkpoint", move |txn, _codec| {
            let mut table = txn
                .open_table(TABLE_CHECKPOINTS)
                .map_err(|err| store_error("open checkpoints", err))?;
            let removed = table
                .remove((conv.as_str(), id.as_str()))
                .map_err(|err| store_error("remove checkpoint", err))?;
            Ok(removed.is_some())
        })
        .await
    }

    /// Lists all generation checkpoints belonging to `conv_id`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decoding fails.
    pub async fn list_generation_checkpoints(
        &self,
        conv_id: &ConversationId,
    ) -> Result<Vec<DurableGenerationCheckpoint>, ChatError> {
        let conv = conv_id.as_str().to_owned();
        self.read("list generation checkpoints", move |txn, codec| {
            let table = txn
                .open_table(TABLE_CHECKPOINTS)
                .map_err(|err| store_error("open checkpoints", err))?;
            let mut checkpoints = Vec::new();
            for entry in table
                .range((conv.as_str(), "")..)
                .map_err(|err| store_error("scan checkpoints", err))?
            {
                let (key, value) = entry.map_err(|err| store_error("scan checkpoints", err))?;
                if key.value().0 != conv.as_str() {
                    break;
                }
                match codec.decode("checkpoints", value.value()) {
                    Ok(ckpt) => checkpoints.push(ckpt),
                    Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
                    Err(err) => {
                        tracing::warn!(error = %err, "skipping corrupted checkpoint in list_generation_checkpoints");
                    }
                }
            }
            Ok(checkpoints)
        })
        .await
    }

    /// Prunes conversations and their related artifacts older than `retention_days`.
    ///
    /// Atomically removes summaries, snapshots, events, bookmarks, and checkpoints
    /// for conversations where `updated_at < now_secs - retention_days * 86_400` in bounded batches.
    /// If `retention_days == 0`, retention is considered disabled and returns `Ok(0)`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or writing fails.
    pub async fn enforce_retention(
        &self,
        retention_days: u32,
        now_secs: u64,
    ) -> Result<usize, ChatError> {
        if retention_days == 0 {
            return Ok(0);
        }
        let cfg = flm_config::SessionConfig {
            retention_days,
            compress_after_days: 0,
            compression_mode: flm_config::TrajectoryCompressionMode::Off,
            artifact_cleanup_policy: flm_config::ArtifactCleanupPolicy::KeepAll,
            preserve_bookmarked_conversations: false,
            prune_unreferenced_attachments: false,
            ..flm_config::SessionConfig::default()
        };
        let report = self.run_maintenance(&cfg, now_secs).await?;
        Ok(report.removed_conversations)
    }

    /// Prunes conversations older than `retention_days` relative to current system time.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or writing fails.
    pub async fn enforce_retention_now(&self, retention_days: u32) -> Result<usize, ChatError> {
        self.enforce_retention(retention_days, crate::types::current_timestamp_secs())
            .await
    }

    /// Runs `op` inside a durable write transaction on the blocking pool.
    pub(crate) async fn write<T, F>(&self, context: &'static str, op: F) -> Result<T, ChatError>
    where
        T: Send + 'static,
        F: FnOnce(&redb::WriteTransaction, &ValueCodec) -> Result<T, ChatError> + Send + 'static,
    {
        let db = Arc::clone(&self.db);
        let codec = self.codec.clone();
        tokio::task::spawn_blocking(move || {
            let mut txn = db.begin_write().map_err(|err| store_error(context, err))?;
            txn.set_durability(Durability::Immediate)
                .map_err(|err| store_error(context, err))?;
            let out = op(&txn, &codec)?;
            txn.commit().map_err(|err| store_error(context, err))?;
            Ok(out)
        })
        .await
        .map_err(|err| store_error(context, err))?
    }

    /// Runs `op` inside a read transaction on the blocking pool.
    pub(crate) async fn read<T, F>(&self, context: &'static str, op: F) -> Result<T, ChatError>
    where
        T: Send + 'static,
        F: FnOnce(&redb::ReadTransaction, &ValueCodec) -> Result<T, ChatError> + Send + 'static,
    {
        let db = Arc::clone(&self.db);
        let codec = self.codec.clone();
        tokio::task::spawn_blocking(move || {
            let txn = db.begin_read().map_err(|err| store_error(context, err))?;
            op(&txn, &codec)
        })
        .await
        .map_err(|err| store_error(context, err))?
    }
}

pub(crate) type EventsTable<'txn> = redb::Table<'txn, (&'static str, u64), &'static [u8]>;
pub(crate) type BookmarksTable<'txn> =
    redb::Table<'txn, (&'static str, &'static str), &'static [u8]>;
pub(crate) type CheckpointsTable<'txn> =
    redb::Table<'txn, (&'static str, &'static str), &'static [u8]>;

pub(crate) fn remove_events_of(table: &mut EventsTable<'_>, id: &str) -> Result<(), ChatError> {
    table
        .retain_in((id, FIRST_EVENT_SEQ)..=(id, u64::MAX), |_, _| false)
        .map_err(|err| store_error("remove events", err))
}

pub(crate) fn remove_bookmarks_of(
    table: &mut BookmarksTable<'_>,
    id: &str,
) -> Result<(), ChatError> {
    table
        .retain_in(
            (id, "")..=(id, crate::maintenance::MAX_STR_KEY_SUFFIX),
            |key, _| key.0 != id,
        )
        .map_err(|err| store_error("remove bookmarks", err))
}

pub(crate) fn remove_checkpoints_of(
    table: &mut CheckpointsTable<'_>,
    id: &str,
) -> Result<(), ChatError> {
    table
        .retain_in(
            (id, "")..=(id, crate::maintenance::MAX_STR_KEY_SUFFIX),
            |key, _| key.0 != id,
        )
        .map_err(|err| store_error("remove checkpoints", err))
}

mod tables;
use tables::read_all;
mod repository;
