#![forbid(unsafe_code)]
//! Durable OS-agnostic `PermissionGrantStore` (`L73.E.1`) backed by `TABLE_PERMISSION_GRANTS` in
//! [`RedbTrajectoryStore`] (desktop/mobile) and [`OpfsIndexedDbLedgerStore`] (Web OPFS/IndexedDB).

use std::{path::Path, sync::Arc};

use flm_agent::{PermissionGrantRecord, Policy};
use redb::{Database, Durability, ReadableDatabase as _, ReadableTable as _};

use crate::{
    app::ChatApp,
    error::ChatError,
    ledger_store::{
        OpfsIndexedDbLedgerStore, TABLE_PERMISSION_GRANTS, open_or_reuse_redb_database,
    },
    redb_store::{FILE_TRAJECTORIES_REDB, RedbTrajectoryStore, ValueCodec, store_error},
};

/// OS-agnostic persistence contract for [`PermissionGrantRecord`] entries (`L73.E.1`).
pub trait PermissionGrantStore: Send + Sync {
    /// Atomically upserts a [`PermissionGrantRecord`] into durable storage.
    ///
    /// # Errors
    /// Returns a diagnostic error string if serialization or the storage write fails.
    fn save_permission_grant(&self, record: &PermissionGrantRecord) -> Result<(), String>;

    /// Removes a [`PermissionGrantRecord`] by `grant_id`.
    ///
    /// # Errors
    /// Returns a diagnostic error string if the storage delete fails.
    fn remove_permission_grant(&self, grant_id: &str) -> Result<bool, String>;

    /// Lists all persisted [`PermissionGrantRecord`] entries sorted by `grant_id`.
    ///
    /// # Errors
    /// Returns a diagnostic error string if reading or decoding fails.
    fn list_permission_grants(&self) -> Result<Vec<PermissionGrantRecord>, String>;

    /// Loads all persisted [`PermissionGrantRecord`] entries into `policy` (`L73.E.1`).
    ///
    /// # Errors
    /// Returns a diagnostic error string if [`Self::list_permission_grants`] fails.
    fn load_into_policy(&self, policy: &mut Policy) -> Result<usize, String> {
        let grants = self.list_permission_grants()?;
        let count = grants.len();
        policy.load_permission_grants(grants);
        Ok(count)
    }
}

/// `redb`-backed [`PermissionGrantStore`] sharing `trajectories.redb` (`TABLE_PERMISSION_GRANTS`, `L73.E.1`).
#[derive(Debug, Clone)]
pub struct RedbPermissionGrantStore {
    db: Arc<Database>,
    codec: ValueCodec,
}

impl RedbPermissionGrantStore {
    /// Creates a [`RedbPermissionGrantStore`] from an open `Arc<Database>` and `ValueCodec`.
    #[must_use]
    pub(crate) const fn new(db: Arc<Database>, codec: ValueCodec) -> Self {
        Self { db, codec }
    }

    /// Opens (or reuses) `<store_dir>/trajectories.redb` synchronously (`L73.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the database cannot be opened.
    pub fn open_in_dir(store_dir: &Path) -> Result<Self, ChatError> {
        std::fs::create_dir_all(store_dir)?;
        let db_path = store_dir.join(FILE_TRAJECTORIES_REDB);
        let codec = ValueCodec::default();
        let db = open_or_reuse_redb_database(&db_path, &codec)?;
        Ok(Self { db, codec })
    }

    /// Saves a [`PermissionGrantRecord`] to `TABLE_PERMISSION_GRANTS` in an immediate ACID transaction.
    ///
    /// # Errors
    /// Returns [`ChatError`] if encoding or committing fails.
    pub fn save_grant(&self, record: &PermissionGrantRecord) -> Result<(), ChatError> {
        let encoded = self.codec.encode(record)?;
        let mut txn = self
            .db
            .begin_write()
            .map_err(|err| store_error("begin write permission_grants", err))?;
        txn.set_durability(Durability::Immediate)
            .map_err(|err| store_error("set durability permission_grants", err))?;
        {
            let mut table = txn
                .open_table(TABLE_PERMISSION_GRANTS)
                .map_err(|err| store_error("open permission_grants", err))?;
            table
                .insert(record.grant_id.as_str(), encoded.as_slice())
                .map_err(|err| store_error("insert permission_grant", err))?;
        }
        txn.commit()
            .map_err(|err| store_error("commit permission_grant", err))
    }

    /// Removes a [`PermissionGrantRecord`] by `grant_id` from `TABLE_PERMISSION_GRANTS`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if committing fails.
    pub fn remove_grant(&self, grant_id: &str) -> Result<bool, ChatError> {
        let mut txn = self
            .db
            .begin_write()
            .map_err(|err| store_error("begin write remove permission_grant", err))?;
        txn.set_durability(Durability::Immediate)
            .map_err(|err| store_error("set durability remove permission_grant", err))?;
        let existed = {
            let mut table = txn
                .open_table(TABLE_PERMISSION_GRANTS)
                .map_err(|err| store_error("open permission_grants", err))?;
            let removed = table
                .remove(grant_id)
                .map_err(|err| store_error("remove permission_grant", err))?;
            removed.is_some()
        };
        txn.commit()
            .map_err(|err| store_error("commit remove permission_grant", err))?;
        Ok(existed)
    }

    /// Lists all [`PermissionGrantRecord`] entries from `TABLE_PERMISSION_GRANTS`.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decoding fails.
    pub fn list_grants(&self) -> Result<Vec<PermissionGrantRecord>, ChatError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|err| store_error("begin read permission_grants", err))?;
        let table = txn
            .open_table(TABLE_PERMISSION_GRANTS)
            .map_err(|err| store_error("open permission_grants", err))?;
        let mut grants = Vec::new();
        for entry in table
            .iter()
            .map_err(|err| store_error("iter permission_grants", err))?
        {
            let (_k, val) = entry.map_err(|err| store_error("read permission_grant entry", err))?;
            match self
                .codec
                .decode::<PermissionGrantRecord>("permission_grants", val.value())
            {
                Ok(decoded) => grants.push(decoded),
                Err(err) if self.codec.is_encryption_mismatch(&err) => return Err(err),
                Err(err) => {
                    tracing::warn!(error = %err, "skipping corrupted permission_grants entry");
                }
            }
        }
        Ok(grants)
    }
}

impl PermissionGrantStore for RedbPermissionGrantStore {
    fn save_permission_grant(&self, record: &PermissionGrantRecord) -> Result<(), String> {
        self.save_grant(record).map_err(|err| err.to_string())
    }

    fn remove_permission_grant(&self, grant_id: &str) -> Result<bool, String> {
        self.remove_grant(grant_id).map_err(|err| err.to_string())
    }

    fn list_permission_grants(&self) -> Result<Vec<PermissionGrantRecord>, String> {
        self.list_grants().map_err(|err| err.to_string())
    }
}

impl RedbTrajectoryStore {
    /// Returns a [`RedbPermissionGrantStore`] sharing this store's `redb::Database` and cipher (`L73.E.1`).
    #[must_use]
    pub fn permission_grant_store(&self) -> RedbPermissionGrantStore {
        RedbPermissionGrantStore::new(Arc::clone(&self.db), self.codec.clone())
    }

    /// Saves a [`PermissionGrantRecord`] into `TABLE_PERMISSION_GRANTS` (`L73.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if writing fails.
    pub fn save_permission_grant(&self, record: &PermissionGrantRecord) -> Result<(), ChatError> {
        self.permission_grant_store().save_grant(record)
    }

    /// Removes a [`PermissionGrantRecord`] by `grant_id` from `TABLE_PERMISSION_GRANTS` (`L73.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if deleting fails.
    pub fn remove_permission_grant(&self, grant_id: &str) -> Result<bool, ChatError> {
        self.permission_grant_store().remove_grant(grant_id)
    }

    /// Lists all [`PermissionGrantRecord`] entries stored in `TABLE_PERMISSION_GRANTS` (`L73.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading or decoding fails.
    pub fn list_permission_grants(&self) -> Result<Vec<PermissionGrantRecord>, ChatError> {
        self.permission_grant_store().list_grants()
    }
}

impl OpfsIndexedDbLedgerStore {
    /// Saves a [`PermissionGrantRecord`] into the Web OPFS/IndexedDB store (`L73.E.1`).
    ///
    /// # Errors
    /// Returns an error string if serialization or flushing fails.
    pub fn save_permission_grant(&self, record: &PermissionGrantRecord) -> Result<(), String> {
        self.upsert_grant(record)
    }

    /// Removes a [`PermissionGrantRecord`] by `grant_id` from the Web OPFS/IndexedDB store (`L73.E.1`).
    ///
    /// # Errors
    /// Returns an error string if flushing fails.
    pub fn remove_permission_grant(&self, grant_id: &str) -> Result<bool, String> {
        self.remove_grant(grant_id)
    }

    /// Lists all [`PermissionGrantRecord`] entries stored in the Web OPFS/IndexedDB store (`L73.E.1`).
    ///
    /// # Errors
    /// Returns an error string if reading fails.
    pub fn list_permission_grants(&self) -> Result<Vec<PermissionGrantRecord>, String> {
        self.list_grants()
    }
}

impl PermissionGrantStore for OpfsIndexedDbLedgerStore {
    fn save_permission_grant(&self, record: &PermissionGrantRecord) -> Result<(), String> {
        self.upsert_grant(record)
    }

    fn remove_permission_grant(&self, grant_id: &str) -> Result<bool, String> {
        self.remove_grant(grant_id)
    }

    fn list_permission_grants(&self) -> Result<Vec<PermissionGrantRecord>, String> {
        self.list_grants()
    }
}

impl ChatApp {
    /// Persists a [`PermissionGrantRecord`] into `TABLE_PERMISSION_GRANTS` and immediately activates
    /// it in the running [`Policy`] (`L73.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if durable persistence fails.
    pub async fn grant_permission_durable(
        &self,
        record: PermissionGrantRecord,
    ) -> Result<(), ChatError> {
        let store = RedbPermissionGrantStore::open_in_dir(self.store_dir())?;
        store.save_grant(&record)?;
        let mut policy_guard = self.policy().write().await;
        policy_guard.set_active_workspace(Some(self.store_dir().to_path_buf()));
        policy_guard.upsert_permission_grant(record.clone());
        drop(policy_guard);
        self.sync_grant_into_tools(Some(record), None);
        Ok(())
    }

    /// Revokes a durable [`PermissionGrantRecord`] from `TABLE_PERMISSION_GRANTS` and removes it from
    /// the running [`Policy`] (`L73.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if durable removal fails.
    pub async fn revoke_permission_durable(&self, grant_id: &str) -> Result<bool, ChatError> {
        let store = RedbPermissionGrantStore::open_in_dir(self.store_dir())?;
        let existed_in_store = store.remove_grant(grant_id)?;
        let mut policy_guard = self.policy().write().await;
        let existed_in_policy = policy_guard.remove_permission_grant(grant_id);
        drop(policy_guard);
        self.sync_grant_into_tools(None, Some(grant_id));
        Ok(existed_in_store || existed_in_policy)
    }

    /// Lists all durable [`PermissionGrantRecord`] entries stored in `TABLE_PERMISSION_GRANTS` (`L73.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading the store fails.
    pub fn list_permission_grants(&self) -> Result<Vec<PermissionGrantRecord>, ChatError> {
        let store = RedbPermissionGrantStore::open_in_dir(self.store_dir())?;
        store.list_grants()
    }

    /// Reloads all persisted [`PermissionGrantRecord`] entries from `TABLE_PERMISSION_GRANTS` into
    /// `self.policy` and synchronizes the active workspace root (`L73.E.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading the store fails.
    pub async fn reload_persisted_permission_grants(&self) -> Result<usize, ChatError> {
        let store = RedbPermissionGrantStore::open_in_dir(self.store_dir())?;
        let grants = store.list_grants()?;
        let count = grants.len();
        let mut policy_guard = self.policy().write().await;
        policy_guard.set_active_workspace(Some(self.store_dir().to_path_buf()));
        policy_guard.load_permission_grants(grants.clone());
        drop(policy_guard);
        for grant in grants {
            self.sync_grant_into_tools(Some(grant), None);
        }
        Ok(count)
    }

    fn sync_grant_into_tools(
        &self,
        upsert: Option<PermissionGrantRecord>,
        remove_id: Option<&str>,
    ) {
        let mut tools_guard = self
            .inner
            .tools
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut reg = (**tools_guard).clone();
        reg.policy_mut()
            .set_active_workspace(Some(self.store_dir().to_path_buf()));
        if let Some(record) = upsert {
            reg.policy_mut().upsert_permission_grant(record);
        }
        if let Some(grant_id) = remove_id {
            let was_removed = reg.policy_mut().remove_permission_grant(grant_id);
            tracing::trace!(
                grant_id,
                was_removed,
                "removed permission grant from in-memory policy"
            );
        }
        let synced_policy = reg.policy_mut().clone();
        reg.update_live_policy(synced_policy);
        *tools_guard = Arc::new(reg);
    }
}
