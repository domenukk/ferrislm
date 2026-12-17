#![forbid(unsafe_code)]
//! Durable ledger persistence (`L72.D.1`) in `RedbTrajectoryStore` (`TABLE_ASYNC_TASKS`,
//! `TABLE_SCHEDULED_TIMERS`, `TABLE_DURABLE_LEDGER`) and Web OPFS/IndexedDB
//! (`OpfsIndexedDbLedgerStore`).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, Weak},
};

use flm_agent::{
    DurableAsyncTaskRecord, DurableLedgerSnapshot, DurableLedgerStore, DurableTimerRecord,
};
use redb::{Database, Durability, ReadableDatabase as _, ReadableTable, TableDefinition};

use crate::{
    error::ChatError,
    redb_store::{
        CURRENT_STORE_SCHEMA_VERSION, FILE_TRAJECTORIES_REDB, META_SCHEMA_VERSION_KEY,
        RedbTrajectoryStore, TABLE_BOOKMARKS, TABLE_CHECKPOINTS, TABLE_EVENTS, TABLE_META,
        TABLE_RUN_LIFECYCLE, TABLE_SESSION_STATE, TABLE_SNAPSHOTS, TABLE_SUBAGENT_STATES,
        ValueCodec, store_error,
    },
    scripts::ScheduledScriptRecord,
    session_state::migrate_store_schema_in_txn,
};

/// `task_id -> DurableAsyncTaskRecord` (`L72.D.1`).
pub const TABLE_ASYNC_TASKS: TableDefinition<'_, &str, &[u8]> = TableDefinition::new("async_tasks");

/// `timer_id -> DurableTimerRecord` (`L72.D.1`).
pub const TABLE_SCHEDULED_TIMERS: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("scheduled_timers");

/// `task_id -> ScheduledScriptRecord` absorbed into `trajectories.redb` (`L72.D.1`).
pub const TABLE_SCHEDULED_SCRIPTS: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("scheduled_scripts");

/// Singleton durable ledger snapshot (`current -> DurableLedgerSnapshot`) (`L72.D.1`).
pub const TABLE_DURABLE_LEDGER: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("durable_ledger");

/// Singleton app state snapshot (`current -> AppStateSnapshot`) (`L75.J.3`).
pub const TABLE_APP_STATE_SNAPSHOT: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("app_state_snapshot");

/// `grant_id -> PermissionGrantRecord` (`L73.E.1`).
pub const TABLE_PERMISSION_GRANTS: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("permission_grants");

/// `approval_id -> PendingApprovalRecord` (`L75.B.3`).
pub const TABLE_PENDING_APPROVALS: TableDefinition<'_, &str, &[u8]> =
    TableDefinition::new("pending_approvals");

/// `(conversation_id, seq) -> QueuedTurnRecord` (`L75.B.3`).
pub const TABLE_TURN_QUEUE: TableDefinition<'_, (&str, u64), &[u8]> =
    TableDefinition::new("turn_queue");

/// Key under which the active [`DurableLedgerSnapshot`] is stored in [`TABLE_DURABLE_LEDGER`].
pub const KEY_DURABLE_LEDGER_CURRENT: &str = "current";

/// Key under which the active `AppStateSnapshot` is stored in [`TABLE_APP_STATE_SNAPSHOT`].
pub const KEY_APP_STATE_SNAPSHOT_CURRENT: &str = "current";

/// File name for Web OPFS/IndexedDB ledger persistence (`L72.D.1`).
pub const FILE_OPFS_LEDGER_JSON: &str = "durable_ledger_opfs.json";

static OPEN_REDB_DATABASES: LazyLock<Mutex<BTreeMap<PathBuf, Weak<Database>>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

fn canonical_or_normalized(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|err| {
        tracing::trace!(path = %path.display(), error = %err, "canonicalize fallback to raw path");
        path.to_path_buf()
    })
}

/// Diagnostic table tag for [`TABLE_META`] schema inspection.
const META_TABLE_TAG: &str = "meta";
/// Error context when `trajectories.redb` is locked by another handle (`redb 5.0`).
const ERR_CTX_DB_ALREADY_OPEN: &str = "open database (already open)";
/// Error context when `trajectories.redb` is locked by another `redb` protocol generation.
const ERR_CTX_LOCK_PROTOCOL_MISMATCH: &str = "open database (lock protocol mismatch)";
/// Error context when `trajectories.redb` has an active unclosed write transaction.
const ERR_CTX_TXN_IN_PROGRESS: &str = "open database (transaction in progress)";
/// Error context when `trajectories.redb` uses an incompatible on-disk format version.
const ERR_CTX_FORMAT_UPGRADE_REQUIRED: &str = "open database (format upgrade required)";
/// Error context when filesystem permissions reject opening `trajectories.redb`.
const ERR_CTX_IO_PERMISSION_DENIED: &str = "open database (permission denied)";

/// Typed failure classification for [`ensure_ledger_tables_classified`] so non-corruption errors
/// fail loud without quarantining or overwriting a valid database file.
enum LedgerInitFailure {
    /// Storage cipher mismatch (wrong key, missing key, or unencrypted record in encrypted store).
    EncryptionMismatch(ChatError),
    /// Database was written by a newer schema version than [`CURRENT_STORE_SCHEMA_VERSION`].
    UnsupportedForwardSchema(ChatError),
    /// Table initialization, transaction commit, or schema migration failed due to corruption/I/O.
    RecoverableCorruption(ChatError),
}

impl LedgerInitFailure {
    fn into_chat_error(self) -> ChatError {
        match self {
            Self::EncryptionMismatch(err)
            | Self::UnsupportedForwardSchema(err)
            | Self::RecoverableCorruption(err) => err,
        }
    }
}

/// Returns `Some(context)` when `open_err` indicates a live lock conflict, incompatible file
/// format version, or OS permission denial that must fail loud without quarantining the file.
fn non_corruption_open_error_context(err: &redb::DatabaseError) -> Option<&'static str> {
    match err {
        redb::DatabaseError::DatabaseAlreadyOpen => Some(ERR_CTX_DB_ALREADY_OPEN),
        redb::DatabaseError::LockProtocolMismatch => Some(ERR_CTX_LOCK_PROTOCOL_MISMATCH),
        redb::DatabaseError::TransactionInProgress => Some(ERR_CTX_TXN_IN_PROGRESS),
        redb::DatabaseError::UpgradeRequired(_) => Some(ERR_CTX_FORMAT_UPGRADE_REQUIRED),
        redb::DatabaseError::Storage(redb::StorageError::Io(io_err)) => match io_err.kind() {
            std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem => {
                Some(ERR_CTX_IO_PERMISSION_DENIED)
            }
            _ => None,
        },
        _ => None,
    }
}

/// Rejects forward `schema_version > CURRENT_STORE_SCHEMA_VERSION` inside a read transaction so
/// a newer database is never downgraded, quarantined, or mutated on disk.
fn reject_forward_schema_in_read_txn(
    rtxn: &redb::ReadTransaction,
    codec: &ValueCodec,
) -> Result<(), LedgerInitFailure> {
    let meta = match rtxn.open_table(TABLE_META) {
        Ok(tbl) => tbl,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(()),
        Err(err) => {
            return Err(LedgerInitFailure::RecoverableCorruption(store_error(
                "open meta",
                err,
            )));
        }
    };
    let maybe_bytes = meta.get(META_SCHEMA_VERSION_KEY).map_err(|err| {
        LedgerInitFailure::RecoverableCorruption(store_error("get schema_version", err))
    })?;
    let Some(bytes) = maybe_bytes else {
        return Ok(());
    };
    let stored_version = match codec.decode::<u32>(META_TABLE_TAG, bytes.value()) {
        Ok(version) => version,
        Err(ChatError::DecryptionFailed { .. } | ChatError::Store { .. }) => {
            // Match `migrate_store_schema_in_txn`: defer cipher mismatch to query time.
            return Ok(());
        }
        Err(err) => return Err(LedgerInitFailure::RecoverableCorruption(err)),
    };
    if stored_version > CURRENT_STORE_SCHEMA_VERSION {
        return Err(LedgerInitFailure::UnsupportedForwardSchema(
            ChatError::Store {
                details: format!(
                    "unsupported store schema_version {stored_version} (max supported is {CURRENT_STORE_SCHEMA_VERSION})"
                ),
            },
        ));
    }
    Ok(())
}

fn reject_forward_schema_version_readonly(
    db: &Database,
    codec: &ValueCodec,
) -> Result<(), LedgerInitFailure> {
    let rtxn = db
        .begin_read()
        .map_err(|err| LedgerInitFailure::RecoverableCorruption(store_error("begin read", err)))?;
    reject_forward_schema_in_read_txn(&rtxn, codec)
}

const IN_PROCESS_DROP_LOCK_RETRIES: usize = 50;
const IN_PROCESS_DROP_LOCK_POLL: std::time::Duration = std::time::Duration::from_millis(4);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InProcessWeakState {
    Expired,
    Absent,
}

impl InProcessWeakState {
    const fn max_open_attempts(self) -> usize {
        match self {
            Self::Expired => IN_PROCESS_DROP_LOCK_RETRIES,
            Self::Absent => 1,
        }
    }
}

fn open_readonly_with_drop_settle(
    path: &Path,
    weak_state: InProcessWeakState,
) -> Result<redb::ReadOnlyDatabase, redb::DatabaseError> {
    let max_attempts = weak_state.max_open_attempts();
    let mut attempt = 0_usize;
    loop {
        attempt = attempt.saturating_add(1);
        match redb::ReadOnlyDatabase::open(path) {
            Ok(db) => return Ok(db),
            Err(redb::DatabaseError::DatabaseAlreadyOpen) if attempt < max_attempts => {
                std::thread::sleep(IN_PROCESS_DROP_LOCK_POLL);
            }
            Err(err) => return Err(err),
        }
    }
}

fn create_database_with_drop_settle(
    path: &Path,
    weak_state: InProcessWeakState,
) -> Result<Database, redb::DatabaseError> {
    let max_attempts = weak_state.max_open_attempts();
    let mut attempt = 0_usize;
    loop {
        attempt = attempt.saturating_add(1);
        match Database::create(path) {
            Ok(db) => return Ok(db),
            Err(redb::DatabaseError::DatabaseAlreadyOpen) if attempt < max_attempts => {
                std::thread::sleep(IN_PROCESS_DROP_LOCK_POLL);
            }
            Err(err) => return Err(err),
        }
    }
}

/// Read-only preflight before [`Database::create`] so a clean forward-schema file stays
/// SHA-256 bit-for-bit untouched on disk and cross-generation lock conflicts fail loud.
fn preflight_reject_forward_schema_file(
    path: &Path,
    codec: &ValueCodec,
    weak_state: InProcessWeakState,
) -> Result<(), ChatError> {
    if !path.is_file() {
        return Ok(());
    }
    let ro_db = match open_readonly_with_drop_settle(path, weak_state) {
        Ok(opened) => opened,
        Err(open_err) => {
            if let Some(err_ctx) = non_corruption_open_error_context(&open_err) {
                return Err(store_error(err_ctx, open_err));
            }
            tracing::debug!(
                path = %path.display(),
                error = %open_err,
                "read-only schema preflight deferred to writer open"
            );
            return Ok(());
        }
    };
    let rtxn = match ro_db.begin_read() {
        Ok(txn) => txn,
        Err(err) => {
            tracing::debug!(
                path = %path.display(),
                error = %err,
                "read-only begin_read deferred to writer open"
            );
            return Ok(());
        }
    };
    match reject_forward_schema_in_read_txn(&rtxn, codec) {
        Ok(()) => Ok(()),
        Err(LedgerInitFailure::UnsupportedForwardSchema(fwd_err)) => Err(fwd_err),
        Err(
            LedgerInitFailure::EncryptionMismatch(err)
            | LedgerInitFailure::RecoverableCorruption(err),
        ) => {
            tracing::debug!(
                path = %path.display(),
                error = %err,
                "read-only schema decode deferred to writer open"
            );
            Ok(())
        }
    }
}

/// Opens or reuses an already-open `redb::Database` in the current process for `path`, ensuring all
/// core and durable ledger tables exist (`L72.D.1`, `L75.J.2`, `L75.J.3`, `L73.E.1`).
///
/// # Errors
/// Returns [`ChatError`] if the database cannot be opened or initialized.
pub(crate) fn open_or_reuse_redb_database(
    path: &Path,
    codec: &ValueCodec,
) -> Result<Arc<Database>, ChatError> {
    let key = canonical_or_normalized(path);
    let mut guard = match OPEN_REDB_DATABASES.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
        ensure_ledger_tables(&existing, codec)?;
        return Ok(existing);
    }
    let weak_state = if guard.remove(&key).is_some() {
        InProcessWeakState::Expired
    } else {
        InProcessWeakState::Absent
    };
    preflight_reject_forward_schema_file(path, codec, weak_state)?;
    let preopen_snapshot = crate::db_recovery::PreOpenShadowSnapshot::capture(path);

    let db = match create_database_with_drop_settle(path, weak_state) {
        Ok(opened) => match ensure_ledger_tables_classified(&opened, codec) {
            Ok(()) => {
                preopen_snapshot.commit_after_healthy_open(path);
                opened
            }
            Err(
                LedgerInitFailure::EncryptionMismatch(fatal_err)
                | LedgerInitFailure::UnsupportedForwardSchema(fatal_err),
            ) => {
                return Err(fatal_err);
            }
            Err(LedgerInitFailure::RecoverableCorruption(init_err)) => {
                drop(opened);
                crate::db_recovery::recover_corrupted_redb_database(
                    path,
                    codec,
                    &init_err.to_string(),
                )?
            }
        },
        Err(open_err) => {
            if let Some(err_ctx) = non_corruption_open_error_context(&open_err) {
                return Err(store_error(err_ctx, open_err));
            }
            crate::db_recovery::recover_corrupted_redb_database(path, codec, &open_err.to_string())?
        }
    };
    let arc_db = Arc::new(db);
    let final_key = canonical_or_normalized(path);
    guard.insert(key, Arc::downgrade(&arc_db));
    guard.insert(final_key, Arc::downgrade(&arc_db));
    drop(guard);
    Ok(arc_db)
}

pub(crate) fn ensure_ledger_tables(db: &Database, codec: &ValueCodec) -> Result<(), ChatError> {
    ensure_ledger_tables_classified(db, codec).map_err(LedgerInitFailure::into_chat_error)
}

fn ensure_ledger_tables_classified(
    db: &Database,
    codec: &ValueCodec,
) -> Result<(), LedgerInitFailure> {
    reject_forward_schema_version_readonly(db, codec)?;
    let mut txn = db
        .begin_write()
        .map_err(|err| LedgerInitFailure::RecoverableCorruption(store_error("begin write", err)))?;
    txn.set_durability(Durability::Immediate).map_err(|err| {
        LedgerInitFailure::RecoverableCorruption(store_error("set durability", err))
    })?;
    {
        open_all_ledger_table_defs(&txn).map_err(LedgerInitFailure::RecoverableCorruption)?;
        migrate_store_schema_in_txn(&txn, codec).map_err(|err| {
            if codec.is_encryption_mismatch(&err) {
                LedgerInitFailure::EncryptionMismatch(err)
            } else {
                LedgerInitFailure::RecoverableCorruption(err)
            }
        })?;
    }
    txn.commit()
        .map_err(|err| LedgerInitFailure::RecoverableCorruption(store_error("commit init", err)))
}

fn open_all_ledger_table_defs(txn: &redb::WriteTransaction) -> Result<(), ChatError> {
    txn.open_table(TABLE_META)
        .map_err(|err| store_error("open meta", err))?;
    txn.open_table(TABLE_SNAPSHOTS)
        .map_err(|err| store_error("open snapshots", err))?;
    txn.open_table(TABLE_EVENTS)
        .map_err(|err| store_error("open events", err))?;
    txn.open_table(TABLE_SUBAGENT_STATES)
        .map_err(|err| store_error("open subagent_states", err))?;
    txn.open_table(TABLE_RUN_LIFECYCLE)
        .map_err(|err| store_error("open run_lifecycle", err))?;
    txn.open_table(TABLE_BOOKMARKS)
        .map_err(|err| store_error("open bookmarks", err))?;
    txn.open_table(TABLE_SESSION_STATE)
        .map_err(|err| store_error("open session_state", err))?;
    txn.open_table(TABLE_CHECKPOINTS)
        .map_err(|err| store_error("open checkpoints", err))?;
    txn.open_table(TABLE_ASYNC_TASKS)
        .map_err(|err| store_error("open async_tasks", err))?;
    txn.open_table(TABLE_SCHEDULED_TIMERS)
        .map_err(|err| store_error("open scheduled_timers", err))?;
    txn.open_table(TABLE_SCHEDULED_SCRIPTS)
        .map_err(|err| store_error("open scheduled_scripts", err))?;
    txn.open_table(TABLE_DURABLE_LEDGER)
        .map_err(|err| store_error("open durable_ledger", err))?;
    txn.open_table(TABLE_APP_STATE_SNAPSHOT)
        .map_err(|err| store_error("open app_state_snapshot", err))?;
    txn.open_table(TABLE_PERMISSION_GRANTS)
        .map_err(|err| store_error("open permission_grants", err))?;
    txn.open_table(TABLE_PENDING_APPROVALS)
        .map_err(|err| store_error("open pending_approvals", err))?;
    txn.open_table(crate::redb_decisions::TABLE_PENDING_DECISIONS)
        .map_err(|err| store_error("open pending_decisions", err))?;
    txn.open_table(TABLE_TURN_QUEUE)
        .map_err(|err| store_error("open turn_queue", err))?;
    Ok(())
}

/// `redb`-backed implementation of [`DurableLedgerStore`] sharing `trajectories.redb` (`L72.D.1`).
#[derive(Debug, Clone)]
pub struct RedbDurableLedgerStore {
    db: Arc<Database>,
    codec: ValueCodec,
}

impl RedbDurableLedgerStore {
    /// Creates a [`RedbDurableLedgerStore`] from an existing `Arc<Database>` and `ValueCodec`.
    #[must_use]
    pub(crate) const fn new(db: Arc<Database>, codec: ValueCodec) -> Self {
        Self { db, codec }
    }

    /// Opens (or reuses) `<store_dir>/trajectories.redb` synchronously.
    ///
    /// # Errors
    /// Returns [`ChatError`] if the directory or database cannot be opened.
    pub fn open_in_dir(store_dir: &Path) -> Result<Self, ChatError> {
        std::fs::create_dir_all(store_dir)?;
        let db_path = store_dir.join(FILE_TRAJECTORIES_REDB);
        let codec = ValueCodec::default();
        let db = open_or_reuse_redb_database(&db_path, &codec)?;
        Ok(Self { db, codec })
    }

    /// Persists the `ScriptScheduler` records into `TABLE_SCHEDULED_SCRIPTS` and `TABLE_SCHEDULED_TIMERS`
    /// in a single ACID transaction (`L72.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the transaction fails.
    pub fn save_scheduled_scripts(
        &self,
        records: &BTreeMap<String, ScheduledScriptRecord>,
    ) -> Result<(), ChatError> {
        let mut txn = self
            .db
            .begin_write()
            .map_err(|err| store_error("begin write scheduled_scripts", err))?;
        txn.set_durability(Durability::Immediate)
            .map_err(|err| store_error("set durability", err))?;
        {
            let mut scripts_tbl = txn
                .open_table(TABLE_SCHEDULED_SCRIPTS)
                .map_err(|err| store_error("open scheduled_scripts", err))?;
            let mut timers_tbl = txn
                .open_table(TABLE_SCHEDULED_TIMERS)
                .map_err(|err| store_error("open scheduled_timers", err))?;

            let existing_script_keys: Vec<String> = scripts_tbl
                .iter()
                .map_err(|err| store_error("iter scheduled_scripts", err))?
                .filter_map(Result::ok)
                .map(|(k, _)| k.value().to_owned())
                .collect();
            for old_key in existing_script_keys {
                if !records.contains_key(&old_key) {
                    scripts_tbl
                        .remove(old_key.as_str())
                        .map_err(|err| store_error("remove old scheduled_script", err))?;
                    timers_tbl
                        .remove(old_key.as_str())
                        .map_err(|err| store_error("remove old scheduled_timer", err))?;
                }
            }

            for (task_id, record) in records {
                let script_bytes = self.codec.encode(record)?;
                let timer_bytes = self.codec.encode(&record.timer)?;
                scripts_tbl
                    .insert(task_id.as_str(), script_bytes.as_slice())
                    .map_err(|err| store_error("insert scheduled_script", err))?;
                timers_tbl
                    .insert(task_id.as_str(), timer_bytes.as_slice())
                    .map_err(|err| store_error("insert scheduled_timer", err))?;
            }
        }
        txn.commit()
            .map_err(|err| store_error("commit scheduled_scripts", err))
    }

    /// Loads all [`ScheduledScriptRecord`]s from `TABLE_SCHEDULED_SCRIPTS`, reconciling their
    /// timer states with `TABLE_SCHEDULED_TIMERS` (`L72.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decoding fails.
    pub fn load_scheduled_scripts(
        &self,
    ) -> Result<BTreeMap<String, ScheduledScriptRecord>, ChatError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|err| store_error("begin read scheduled_scripts", err))?;
        let scripts_tbl = txn
            .open_table(TABLE_SCHEDULED_SCRIPTS)
            .map_err(|err| store_error("open scheduled_scripts", err))?;
        let timers_tbl = txn
            .open_table(TABLE_SCHEDULED_TIMERS)
            .map_err(|err| store_error("open scheduled_timers", err))?;

        let mut out = BTreeMap::new();
        for entry in scripts_tbl
            .iter()
            .map_err(|err| store_error("iter scheduled_scripts", err))?
        {
            let (k, v) = entry.map_err(|err| store_error("read scheduled_script", err))?;
            let task_id = k.value().to_owned();
            let Ok(mut record) = self
                .codec
                .decode::<ScheduledScriptRecord>("scheduled_scripts", v.value())
            else {
                tracing::warn!(task_id = %task_id, "skipping corrupted scheduled_scripts entry");
                continue;
            };
            if let Some(timer_guard) = timers_tbl
                .get(task_id.as_str())
                .map_err(|err| store_error("get scheduled_timer", err))?
                && let Ok(timer) = self
                    .codec
                    .decode::<DurableTimerRecord>("scheduled_timers", timer_guard.value())
            {
                record.timer = timer;
            }
            out.insert(task_id, record);
        }
        Ok(out)
    }
}

impl DurableLedgerStore for RedbDurableLedgerStore {
    fn save_ledger_snapshot(&self, snapshot: &DurableLedgerSnapshot) -> Result<(), String> {
        let mut txn = self
            .db
            .begin_write()
            .map_err(|e| format!("begin_write durable_ledger: {e}"))?;
        txn.set_durability(Durability::Immediate)
            .map_err(|e| format!("set_durability durable_ledger: {e}"))?;
        {
            let mut ledger_tbl = txn
                .open_table(TABLE_DURABLE_LEDGER)
                .map_err(|e| format!("open durable_ledger: {e}"))?;
            let encoded_snapshot = self
                .codec
                .encode(snapshot)
                .map_err(|e| format!("encode durable_ledger: {e}"))?;
            ledger_tbl
                .insert(KEY_DURABLE_LEDGER_CURRENT, encoded_snapshot.as_slice())
                .map_err(|e| format!("insert durable_ledger: {e}"))?;

            let mut tasks_tbl = txn
                .open_table(TABLE_ASYNC_TASKS)
                .map_err(|e| format!("open async_tasks: {e}"))?;
            let mut existing_task_keys = Vec::new();
            for entry in tasks_tbl
                .iter()
                .map_err(|e| format!("iter async_tasks: {e}"))?
            {
                let (k, _) = entry.map_err(|e| format!("read async_task key: {e}"))?;
                existing_task_keys.push(k.value().to_owned());
            }
            for old_key in existing_task_keys {
                if !snapshot
                    .async_tasks
                    .keys()
                    .any(|id| id.as_str() == old_key.as_str())
                {
                    tasks_tbl
                        .remove(old_key.as_str())
                        .map_err(|e| format!("remove stale async_task: {e}"))?;
                }
            }
            for (task_id, record) in &snapshot.async_tasks {
                let encoded = self
                    .codec
                    .encode(record)
                    .map_err(|e| format!("encode async_task: {e}"))?;
                tasks_tbl
                    .insert(task_id.as_str(), encoded.as_slice())
                    .map_err(|e| format!("insert async_task: {e}"))?;
            }

            let scripts_tbl = txn
                .open_table(TABLE_SCHEDULED_SCRIPTS)
                .map_err(|e| format!("open scheduled_scripts: {e}"))?;
            let mut timers_tbl = txn
                .open_table(TABLE_SCHEDULED_TIMERS)
                .map_err(|e| format!("open scheduled_timers: {e}"))?;
            let mut stale_timer_keys = Vec::new();
            for entry in timers_tbl
                .iter()
                .map_err(|e| format!("iter scheduled_timers: {e}"))?
            {
                let (k, _) = entry.map_err(|e| format!("read scheduled_timer key: {e}"))?;
                let key = k.value();
                let owned_by_script_scheduler = scripts_tbl
                    .get(key)
                    .map_err(|e| format!("lookup scheduled_script key: {e}"))?
                    .is_some();
                if !owned_by_script_scheduler && !snapshot.scheduled_timers.contains_key(key) {
                    stale_timer_keys.push(key.to_owned());
                }
            }
            for old_key in stale_timer_keys {
                timers_tbl
                    .remove(old_key.as_str())
                    .map_err(|e| format!("remove stale scheduled_timer: {e}"))?;
            }
            for (timer_id, timer) in &snapshot.scheduled_timers {
                let encoded = self
                    .codec
                    .encode(timer)
                    .map_err(|e| format!("encode scheduled_timer: {e}"))?;
                timers_tbl
                    .insert(timer_id.as_str(), encoded.as_slice())
                    .map_err(|e| format!("insert scheduled_timer: {e}"))?;
            }
        }
        txn.commit()
            .map_err(|e| format!("commit durable_ledger: {e}"))
    }

    fn load_ledger_snapshot(&self) -> Result<Option<DurableLedgerSnapshot>, String> {
        let txn = self
            .db
            .begin_read()
            .map_err(|e| format!("begin_read durable_ledger: {e}"))?;
        let ledger_tbl = txn
            .open_table(TABLE_DURABLE_LEDGER)
            .map_err(|e| format!("open durable_ledger: {e}"))?;
        let snapshot = match ledger_tbl
            .get(KEY_DURABLE_LEDGER_CURRENT)
            .map_err(|e| format!("get durable_ledger: {e}"))?
        {
            Some(guard) => match self
                .codec
                .decode::<DurableLedgerSnapshot>("durable_ledger", guard.value())
            {
                Ok(decoded) => Some(decoded),
                Err(err) => {
                    tracing::warn!(error = %err, "corrupted durable_ledger singleton; falling back to per-item tables");
                    None
                }
            },
            None => None,
        };

        let tasks_tbl = txn
            .open_table(TABLE_ASYNC_TASKS)
            .map_err(|e| format!("open async_tasks: {e}"))?;
        let mut table_tasks = BTreeMap::new();
        for entry in tasks_tbl
            .iter()
            .map_err(|e| format!("iter async_tasks: {e}"))?
        {
            let (_, v) = entry.map_err(|e| format!("read async_task: {e}"))?;
            match self
                .codec
                .decode::<DurableAsyncTaskRecord>("async_tasks", v.value())
            {
                Ok(record) => {
                    table_tasks.insert(record.task_id, record);
                }
                Err(err) => {
                    tracing::warn!(error = %err, "skipping corrupted async_tasks entry");
                }
            }
        }

        let timers_tbl = txn
            .open_table(TABLE_SCHEDULED_TIMERS)
            .map_err(|e| format!("open scheduled_timers: {e}"))?;
        let mut table_timers = BTreeMap::new();
        for entry in timers_tbl
            .iter()
            .map_err(|e| format!("iter scheduled_timers: {e}"))?
        {
            let (k, v) = entry.map_err(|e| format!("read scheduled_timer: {e}"))?;
            match self
                .codec
                .decode::<DurableTimerRecord>("scheduled_timers", v.value())
            {
                Ok(timer) => {
                    table_timers.insert(k.value().to_owned(), timer);
                }
                Err(err) => {
                    tracing::warn!(key = %k.value(), error = %err, "skipping corrupted scheduled_timers entry");
                }
            }
        }

        if snapshot.is_none() && (table_tasks.is_empty() && table_timers.is_empty()) {
            return Ok(None);
        }
        let mut snap: DurableLedgerSnapshot =
            snapshot.unwrap_or_else(DurableLedgerSnapshot::default);
        for (id, task) in table_tasks {
            snap.async_tasks.insert(id, task);
        }
        for (id, timer) in table_timers {
            snap.scheduled_timers.insert(id, timer);
        }
        Ok(Some(snap))
    }

    fn upsert_async_task(&self, task: &DurableAsyncTaskRecord) -> Result<(), String> {
        let mut txn = self
            .db
            .begin_write()
            .map_err(|e| format!("begin_write async_tasks: {e}"))?;
        txn.set_durability(Durability::Immediate)
            .map_err(|e| format!("set_durability async_tasks: {e}"))?;
        {
            let mut tbl = txn
                .open_table(TABLE_ASYNC_TASKS)
                .map_err(|e| format!("open async_tasks: {e}"))?;
            let bytes = self
                .codec
                .encode(task)
                .map_err(|e| format!("encode async_task: {e}"))?;
            tbl.insert(task.task_id.as_str(), bytes.as_slice())
                .map_err(|e| format!("insert async_task: {e}"))?;
        }
        txn.commit().map_err(|e| format!("commit async_tasks: {e}"))
    }

    fn upsert_scheduled_timer(&self, timer: &DurableTimerRecord) -> Result<(), String> {
        let mut txn = self
            .db
            .begin_write()
            .map_err(|e| format!("begin_write scheduled_timers: {e}"))?;
        txn.set_durability(Durability::Immediate)
            .map_err(|e| format!("set_durability scheduled_timers: {e}"))?;
        {
            let mut tbl = txn
                .open_table(TABLE_SCHEDULED_TIMERS)
                .map_err(|e| format!("open scheduled_timers: {e}"))?;
            let bytes = self
                .codec
                .encode(timer)
                .map_err(|e| format!("encode scheduled_timer: {e}"))?;
            tbl.insert(timer.timer_id.as_str(), bytes.as_slice())
                .map_err(|e| format!("insert scheduled_timer: {e}"))?;
        }
        txn.commit()
            .map_err(|e| format!("commit scheduled_timers: {e}"))
    }

    fn remove_scheduled_timer(&self, timer_id: &str) -> Result<(), String> {
        let mut txn = self
            .db
            .begin_write()
            .map_err(|e| format!("begin_write scheduled_timers: {e}"))?;
        txn.set_durability(Durability::Immediate)
            .map_err(|e| format!("set_durability scheduled_timers: {e}"))?;
        {
            let mut tbl = txn
                .open_table(TABLE_SCHEDULED_TIMERS)
                .map_err(|e| format!("open scheduled_timers: {e}"))?;
            tbl.remove(timer_id)
                .map_err(|e| format!("remove scheduled_timer: {e}"))?;
        }
        txn.commit()
            .map_err(|e| format!("commit scheduled_timers: {e}"))
    }

    fn load_scheduled_timers(&self) -> Result<BTreeMap<String, DurableTimerRecord>, String> {
        let txn = self
            .db
            .begin_read()
            .map_err(|e| format!("begin_read scheduled_timers: {e}"))?;
        let tbl = txn
            .open_table(TABLE_SCHEDULED_TIMERS)
            .map_err(|e| format!("open scheduled_timers: {e}"))?;
        let mut out = BTreeMap::new();
        for entry in tbl
            .iter()
            .map_err(|e| format!("iter scheduled_timers: {e}"))?
        {
            let (k, v) = entry.map_err(|e| format!("read scheduled_timer: {e}"))?;
            match self
                .codec
                .decode::<DurableTimerRecord>("scheduled_timers", v.value())
            {
                Ok(timer) => {
                    out.insert(k.value().to_owned(), timer);
                }
                Err(err) => {
                    tracing::warn!(key = %k.value(), error = %err, "skipping corrupted scheduled_timers entry");
                }
            }
        }
        Ok(out)
    }
}

impl RedbTrajectoryStore {
    /// Returns a [`RedbDurableLedgerStore`] backed by this trajectory store (`L72.D.1`).
    #[must_use]
    pub fn ledger_store(&self) -> RedbDurableLedgerStore {
        RedbDurableLedgerStore::new(Arc::clone(&self.db), self.codec.clone())
    }
}

impl DurableLedgerStore for RedbTrajectoryStore {
    fn save_ledger_snapshot(&self, snapshot: &DurableLedgerSnapshot) -> Result<(), String> {
        self.ledger_store().save_ledger_snapshot(snapshot)
    }

    fn load_ledger_snapshot(&self) -> Result<Option<DurableLedgerSnapshot>, String> {
        self.ledger_store().load_ledger_snapshot()
    }

    fn upsert_async_task(&self, task: &DurableAsyncTaskRecord) -> Result<(), String> {
        self.ledger_store().upsert_async_task(task)
    }

    fn upsert_scheduled_timer(&self, timer: &DurableTimerRecord) -> Result<(), String> {
        self.ledger_store().upsert_scheduled_timer(timer)
    }

    fn remove_scheduled_timer(&self, timer_id: &str) -> Result<(), String> {
        self.ledger_store().remove_scheduled_timer(timer_id)
    }

    fn load_scheduled_timers(&self) -> Result<BTreeMap<String, DurableTimerRecord>, String> {
        self.ledger_store().load_scheduled_timers()
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
struct OpfsPersistedDocument {
    #[serde(flatten)]
    ledger: DurableLedgerSnapshot,
    #[serde(default)]
    permission_grants: BTreeMap<String, flm_agent::PermissionGrantRecord>,
}

/// Web OPFS / IndexedDB-compatible [`DurableLedgerStore`] implementation (`L72.D.1`, `L73.E.1`).
///
/// Persists [`DurableLedgerSnapshot`] and [`flm_agent::PermissionGrantRecord`] entries atomically
/// into an in-memory + optional file/OPFS backing buffer so browser sessions (`flm-web`) and
/// cross-platform tests round-trip `async_tasks`, `scheduled_timers`, `open_questions`,
/// `pending_intents`, `active_subscriptions`, and `permission_grants`.
#[derive(Debug, Clone, Default)]
pub struct OpfsIndexedDbLedgerStore {
    backing_path: Option<PathBuf>,
    state: Arc<Mutex<Option<DurableLedgerSnapshot>>>,
    permission_grants: Arc<Mutex<BTreeMap<String, flm_agent::PermissionGrantRecord>>>,
}

impl OpfsIndexedDbLedgerStore {
    /// Creates a new in-memory Web OPFS/IndexedDB ledger store (`L72.D.1`).
    #[must_use]
    pub fn new_in_memory() -> Self {
        Self::default()
    }

    fn salvage_opfs_document_from_bytes(
        bytes: &[u8],
    ) -> (
        DurableLedgerSnapshot,
        BTreeMap<String, flm_agent::PermissionGrantRecord>,
        bool,
    ) {
        match serde_json::from_slice::<OpfsPersistedDocument>(bytes) {
            Ok(doc) => (doc.ledger, doc.permission_grants, false),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "corrupted OpfsPersistedDocument JSON; carving records"
                );
                let carved = crate::db_recovery::carve_records_from_corrupt_bytes(bytes, None);
                let mut snap = if let Some(ledger) = carved.durable_ledger {
                    ledger
                } else {
                    tracing::warn!("carved durable_ledger is missing, using default snapshot");
                    DurableLedgerSnapshot::default()
                };
                for (k, v) in carved.async_tasks {
                    snap.async_tasks.insert(k, v);
                }
                for (k, v) in carved.scheduled_timers {
                    snap.scheduled_timers.insert(k, v);
                }
                let grants: BTreeMap<String, flm_agent::PermissionGrantRecord> = carved
                    .permission_grants
                    .into_iter()
                    .map(|g| (g.grant_id.clone(), g))
                    .collect();
                (snap, grants, true)
            }
        }
    }

    /// Opens a Web OPFS/IndexedDB ledger store backed by `dir/durable_ledger_opfs.json`.
    ///
    /// # Errors
    /// Returns an error string if the directory cannot be created.
    pub fn open_in_dir(dir: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create_dir_all OPFS dir: {e}"))?;
        let path = dir.join(FILE_OPFS_LEDGER_JSON);
        let mut needs_flush = false;
        let (initial_ledger, initial_grants) = if path.is_file() {
            let bytes = std::fs::read(&path).map_err(|e| format!("read OPFS ledger: {e}"))?;
            let (snap, grants, was_corrupted) = Self::salvage_opfs_document_from_bytes(&bytes);
            if was_corrupted {
                let corrupt_backup = dir.join(format!("{FILE_OPFS_LEDGER_JSON}.corrupt"));
                if let Err(rename_err) = std::fs::rename(&path, &corrupt_backup) {
                    tracing::warn!(
                        error = %rename_err,
                        path = %path.display(),
                        "failed to quarantine corrupted OPFS ledger JSON"
                    );
                }
                needs_flush = true;
            }
            (Some(snap), grants)
        } else {
            (None, BTreeMap::new())
        };
        let store = Self {
            backing_path: Some(path),
            state: Arc::new(Mutex::new(initial_ledger)),
            permission_grants: Arc::new(Mutex::new(initial_grants)),
        };
        if needs_flush && let Err(flush_err) = store.flush_current_to_backing() {
            tracing::warn!(
                error = %flush_err,
                "failed to flush salvaged OPFS ledger JSON after corruption recovery"
            );
        }
        Ok(store)
    }

    /// Exports the raw JSON payload written to OPFS/IndexedDB storage (`L72.D.1`, `L73.E.1`).
    ///
    /// # Errors
    /// Returns an error string if serialization fails.
    pub fn export_opfs_bytes(&self) -> Result<Vec<u8>, String> {
        let doc = self.current_document();
        serde_json::to_vec(&doc).map_err(|e| format!("serialize OPFS ledger: {e}"))
    }

    /// Restores a [`OpfsIndexedDbLedgerStore`] from raw OPFS/IndexedDB bytes (`L72.D.1`, `L73.E.1`),
    /// automatically carving valid records if `bytes` were corrupted on copy.
    ///
    /// # Errors
    /// Returns an error string if `bytes` are empty.
    pub fn from_opfs_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.trim_ascii().is_empty() {
            return Err("deserialize OPFS ledger: empty input bytes".to_owned());
        }
        let (snap, grants, _was_corrupted) = Self::salvage_opfs_document_from_bytes(bytes);
        Ok(Self {
            backing_path: None,
            state: Arc::new(Mutex::new(Some(snap))),
            permission_grants: Arc::new(Mutex::new(grants)),
        })
    }

    fn current_document(&self) -> OpfsPersistedDocument {
        let ledger = {
            let guard = match self.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone().unwrap_or_else(DurableLedgerSnapshot::default)
        };
        let permission_grants = {
            let guard = match self.permission_grants.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()
        };
        OpfsPersistedDocument {
            ledger,
            permission_grants,
        }
    }

    pub(crate) fn flush_current_to_backing(&self) -> Result<(), String> {
        if let Some(path) = &self.backing_path {
            let doc = self.current_document();
            let bytes = serde_json::to_vec_pretty(&doc).map_err(|e| format!("encode OPFS: {e}"))?;
            let tmp = path.with_extension("json.tmp");
            std::fs::write(&tmp, bytes).map_err(|e| format!("write OPFS tmp: {e}"))?;
            std::fs::rename(&tmp, path).map_err(|e| format!("rename OPFS: {e}"))?;
        }
        Ok(())
    }

    fn flush_to_backing(&self, _snapshot: &DurableLedgerSnapshot) -> Result<(), String> {
        self.flush_current_to_backing()
    }

    /// Persists or updates a permission grant in memory and flushes to backing storage (`L73.E.1`).
    ///
    /// # Errors
    /// Returns an error string if flushing fails.
    pub fn upsert_grant(&self, record: &flm_agent::PermissionGrantRecord) -> Result<(), String> {
        {
            let mut guard = match self.permission_grants.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert(record.grant_id.clone(), record.clone());
        }
        self.flush_current_to_backing()
    }

    /// Removes a permission grant by `grant_id` and flushes to backing storage (`L73.E.1`).
    ///
    /// # Errors
    /// Returns an error string if flushing fails.
    pub fn remove_grant(&self, grant_id: &str) -> Result<bool, String> {
        let removed = {
            let mut guard = match self.permission_grants.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.remove(grant_id).is_some()
        };
        self.flush_current_to_backing()?;
        Ok(removed)
    }

    /// Returns a list of all currently held permission grant records (`L73.E.1`).
    ///
    /// # Errors
    /// Returns an error string if locking fails.
    pub fn list_grants(&self) -> Result<Vec<flm_agent::PermissionGrantRecord>, String> {
        let guard = match self.permission_grants.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        Ok(guard.values().cloned().collect())
    }
}

impl DurableLedgerStore for OpfsIndexedDbLedgerStore {
    fn save_ledger_snapshot(&self, snapshot: &DurableLedgerSnapshot) -> Result<(), String> {
        {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = Some(snapshot.clone());
        }
        self.flush_to_backing(snapshot)
    }

    fn load_ledger_snapshot(&self) -> Result<Option<DurableLedgerSnapshot>, String> {
        let guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        Ok(guard.clone())
    }

    fn upsert_async_task(&self, task: &DurableAsyncTaskRecord) -> Result<(), String> {
        let snap_clone = {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let snap = guard.get_or_insert_with(DurableLedgerSnapshot::default);
            snap.async_tasks.insert(task.task_id, task.clone());
            let cloned = snap.clone();
            drop(guard);
            cloned
        };
        self.flush_to_backing(&snap_clone)
    }

    fn upsert_scheduled_timer(&self, timer: &DurableTimerRecord) -> Result<(), String> {
        let snap_clone = {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let snap = guard.get_or_insert_with(DurableLedgerSnapshot::default);
            snap.scheduled_timers
                .insert(timer.timer_id.clone(), timer.clone());
            let cloned = snap.clone();
            drop(guard);
            cloned
        };
        self.flush_to_backing(&snap_clone)
    }

    fn remove_scheduled_timer(&self, timer_id: &str) -> Result<(), String> {
        let maybe_snap = {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(snap) = guard.as_mut() {
                snap.scheduled_timers.remove(timer_id);
                Some(snap.clone())
            } else {
                None
            }
        };
        if let Some(snap) = maybe_snap {
            self.flush_to_backing(&snap)?;
        }
        Ok(())
    }

    fn load_scheduled_timers(&self) -> Result<BTreeMap<String, DurableTimerRecord>, String> {
        let guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        Ok(guard
            .as_ref()
            .map_or_else(BTreeMap::new, |s| s.scheduled_timers.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_database_already_open_does_not_quarantine_live_redb() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let db_path = temp_dir.path().join("trajectories.redb");
        let codec = ValueCodec::default();

        let external_db = Database::create(&db_path).expect("create external redb lock");
        ensure_ledger_tables(&external_db, &codec).expect("seed ledger tables");

        let conflict_res = open_or_reuse_redb_database(&db_path, &codec);
        assert!(
            conflict_res.is_err(),
            "opening a locked redb from outside the process cache must return Err"
        );
        let err_msg = conflict_res
            .err()
            .map_or_else(String::new, |e| e.to_string());
        assert!(
            err_msg.contains("already open"),
            "expected 'already open' error diagnostic, got: {err_msg}"
        );

        assert!(
            db_path.is_file(),
            "live trajectories.redb must remain in place and never be deleted on DatabaseAlreadyOpen"
        );
        let entries: Vec<String> = std::fs::read_dir(temp_dir.path())
            .expect("read_dir")
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            !entries.iter().any(|name| name.contains(".corrupt")),
            "DatabaseAlreadyOpen must never quarantine live .redb to .corrupt, found: {entries:?}"
        );

        drop(external_db);

        let reopened = open_or_reuse_redb_database(&db_path, &codec)
            .expect("reopen database after lock release");
        let reused = open_or_reuse_redb_database(&db_path, &codec)
            .expect("reuse open database from process cache");
        assert!(Arc::ptr_eq(&reopened, &reused));
    }
}
