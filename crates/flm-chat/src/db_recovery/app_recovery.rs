#![forbid(unsafe_code)]
//! Deep storage & configuration recovery methods on [`crate::app::ChatApp`].

use std::{
    fs,
    path::{Path, PathBuf},
};

use redb::ReadableTable as _;
use serde::{Deserialize, Serialize};

use super::{
    ChatError, DatabaseRecoveryReport, FILE_TRAJECTORIES_RECOVERY_JOURNAL,
    carve_records_from_corrupt_bytes, ingest_carved_payload_into_redb, recent_db_recovery_reports,
};
use crate::store::ConversationStore;

/// Summary of a deep agent-assisted or user-triggered storage & config recovery sweep.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepStorageRecoverySummary {
    /// Quarantined `.corrupt` or `.bak` files inspected during the sweep.
    pub inspected_files: Vec<String>,
    /// Number of conversations salvaged or enriched via DAG union.
    pub conversations_recovered: usize,
    /// Total messages present across recovered conversations.
    pub messages_recovered: usize,
    /// Number of delta event records salvaged.
    pub events_recovered: usize,
    /// Number of mid-stream generation checkpoints salvaged.
    pub checkpoints_recovered: usize,
    /// Number of configuration keys salvaged from `.corrupt` or `.bak` config files.
    pub config_keys_salvaged: Vec<String>,
    /// Whether `SessionState` or `AppStateSnapshot` (composer draft, prompt history, memory) was recovered.
    pub state_snapshot_recovered: bool,
    /// Automatic boot-time database recovery reports recorded earlier in this session.
    pub boot_db_reports: Vec<DatabaseRecoveryReport>,
    /// Automatic boot-time config recovery reports recorded earlier in this session.
    pub boot_config_reports: Vec<flm_config::ConfigRecoveryReport>,
}

impl crate::app::ChatApp {
    /// Returns all [`DatabaseRecoveryReport`]s and [`flm_config::ConfigRecoveryReport`]s captured
    /// on startup or during runtime recovery.
    #[must_use]
    pub fn storage_recovery_reports(
        &self,
    ) -> (
        Vec<DatabaseRecoveryReport>,
        Vec<flm_config::ConfigRecoveryReport>,
    ) {
        let db_reports = recent_db_recovery_reports();
        let cfg_reports = self.config_service().hot_reload().recovery_reports();
        (db_reports, cfg_reports)
    }

    /// Scans `store_dir` (and optional `extra_file`) for any quarantined `.corrupt*` files,
    /// `.bak*` backups, `trajectories_journal.jsonl`, `conversations.migrated`, or broken `.flmstate` /
    /// `agent.toml` files, carving and merging all recoverable trajectories, events, checkpoints,
    /// drafts, memory entries, and configuration settings into the live `ChatApp`.
    ///
    /// # Errors
    /// Returns [`ChatError`] only if committing recovered records to the active store fails.
    pub async fn recover_all_storage_and_configs(
        &self,
        extra_file: Option<&Path>,
    ) -> Result<DeepStorageRecoverySummary, ChatError> {
        let store_dir = self.store_dir().to_path_buf();
        let mut inspected_files = Vec::new();
        let mut combined_bytes = Vec::new();
        let mut config_keys_salvaged = Vec::new();

        for path in collect_recovery_candidate_paths(&store_dir, extra_file) {
            if !path.is_file() {
                continue;
            }
            let path_str = path.to_string_lossy().into_owned();
            inspected_files.push(path_str.clone());
            let fname = path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());

            if fname.starts_with("agent.toml")
                || Path::new(&fname)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
            {
                self.salvage_toml_recovery_file(&path, &path_str, &mut config_keys_salvaged);
                continue;
            }

            append_recovery_artifact_bytes(&path, &mut combined_bytes);
        }

        let redb_store = self.redb_store();
        let carved =
            carve_records_from_corrupt_bytes(&combined_bytes, redb_store.codec.cipher_ref());
        if carved.total_salvaged_items() > 0 {
            ingest_carved_payload_into_redb(&redb_store.db, &redb_store.codec, &carved)?;
        }

        if let Some(app_snap) = &carved.app_state_snapshot {
            self.restore_app_state_snapshot(app_snap.clone()).await;
            if let Err(err) = self.save_app_state_snapshot().await {
                tracing::debug!(?err, "save_app_state_snapshot skipped during recovery");
            }
        }

        // Rebuild index over all snapshots + events to ensure 100% visibility.
        let summaries = redb_store.load_index().await?;
        if !summaries.is_empty() {
            redb_store.save_index(&summaries).await?;
        }
        if let Err(err) = self.sync_overview_from_store().await {
            tracing::debug!(?err, "sync_overview_from_store skipped during recovery");
        }

        let mut messages_recovered = 0usize;
        for s in &summaries {
            match redb_store.load_conversation(&s.id).await {
                Ok(t) => {
                    messages_recovered += t.nodes.len();
                }
                Err(err) => {
                    tracing::warn!(conversation_id = %s.id, error = %err, "failed loading recovered conversation during summary count");
                }
            }
        }

        let (boot_db_reports, boot_config_reports) = self.storage_recovery_reports();
        Ok(DeepStorageRecoverySummary {
            inspected_files,
            conversations_recovered: summaries.len(),
            messages_recovered,
            events_recovered: carved.events.values().map(Vec::len).sum(),
            checkpoints_recovered: carved.checkpoints.len(),
            config_keys_salvaged,
            state_snapshot_recovered: carved.session_state.is_some()
                || carved.app_state_snapshot.is_some(),
            boot_db_reports,
            boot_config_reports,
        })
    }

    fn salvage_toml_recovery_file(
        &self,
        path: &Path,
        path_str: &str,
        config_keys_salvaged: &mut Vec<String>,
    ) {
        let raw_toml = match fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(err) => {
                tracing::debug!(?err, "read_to_string skipped during recovery");
                return;
            }
        };
        let mut cfg = self
            .config_service()
            .loader()
            .salvage_user_layer_only_for_patch();
        let mut prov = flm_config::ProvenanceTracker::new();
        let mut salvaged = Vec::new();
        let mut dropped = Vec::new();
        flm_config::salvage_toml_into_config(
            &raw_toml,
            path_str,
            flm_config::ConfigLayer::User,
            &mut cfg,
            &mut prov,
            &mut salvaged,
            &mut dropped,
        );
        if salvaged.is_empty() {
            return;
        }
        match cfg.to_toml() {
            Ok(toml_out) => {
                match self
                    .config_service()
                    .hot_reload()
                    .apply_agent_toml_edit(&toml_out)
                {
                    flm_config::HotReloadOutcome::Applied { .. } => {
                        config_keys_salvaged.extend(salvaged);
                    }
                    flm_config::HotReloadOutcome::ValidationFailed {
                        agent_diagnostic, ..
                    } => {
                        tracing::warn!(
                            diagnostic = %agent_diagnostic,
                            "apply_agent_toml_edit validation failed during config recovery"
                        );
                    }
                    flm_config::HotReloadOutcome::PermissionDenied { reason } => {
                        tracing::warn!(
                            reason = %reason,
                            "apply_agent_toml_edit permission denied during config recovery"
                        );
                    }
                }
            }
            Err(err) => {
                tracing::debug!(?err, "cfg.to_toml failed during recovery");
            }
        }
    }

    /// Binds the live [`crate::ChatApp`] `recover_all_storage_and_configs` engine into the registered
    /// [`flm_agent::StorageRecoveryTool`] so that when the user asks the agent to diagnose or
    /// recover broken DBs, configs, or trajectories, the tool operates directly on this `ChatApp`.
    pub fn bind_storage_recovery_tool(&self) {
        let weak_inner = std::sync::Arc::downgrade(&self.inner);
        let store_dir = self.store_dir().to_path_buf();
        let config_handle = flm_agent::ConfigHandle::from_engine(std::sync::Arc::new(
            self.config_service().hot_reload().clone(),
        ));
        let callback: flm_agent::StorageRecoveryCallback =
            std::sync::Arc::new(move |action, target_path| {
                let weak = weak_inner.clone();
                Box::pin(async move {
                    let Some(inner) = weak.upgrade() else {
                        return Err("ChatApp instance has been dropped".to_owned());
                    };
                    let app = Self { inner };
                    execute_storage_recovery_action(app, action, target_path).await
                })
            });
        let tool = flm_agent::StorageRecoveryTool::new(store_dir)
            .with_config_handle(config_handle)
            .with_callback(callback);
        match self.inner.tools.write() {
            Ok(mut guard) => {
                let mut reg = (**guard).clone();
                if let Err(err) = reg.register_or_replace_llm_tool(tool) {
                    tracing::warn!("failed binding storage_recovery tool on ChatApp: {err}");
                }
                *guard = std::sync::Arc::new(reg);
            }
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "tools RwLock poisoned while binding storage_recovery tool");
            }
        }
    }
}

fn collect_recovery_candidate_paths(store_dir: &Path, extra_file: Option<&Path>) -> Vec<PathBuf> {
    let mut candidate_paths = Vec::new();
    if let Some(extra) = extra_file {
        candidate_paths.push(extra.to_path_buf());
    }
    match fs::read_dir(store_dir) {
        Ok(entries) => {
            for entry_res in entries {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        tracing::warn!(error = %err, "skipping unreadable directory entry in store_dir during recovery");
                        continue;
                    }
                };
                let p = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.contains(".corrupt")
                    || Path::new(&name)
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("bak"))
                    || name.contains(".bak.")
                    || name == FILE_TRAJECTORIES_RECOVERY_JOURNAL
                    || name.ends_with(".flmstate")
                {
                    candidate_paths.push(p);
                }
            }
        }
        Err(err) => {
            tracing::warn!(path = %store_dir.display(), error = %err, "failed reading store_dir during recover_all_storage_and_configs");
        }
    }
    candidate_paths
}

fn append_recovery_artifact_bytes(path: &Path, combined_bytes: &mut Vec<u8>) {
    let is_journal = path
        .file_name()
        .is_some_and(|name| name == FILE_TRAJECTORIES_RECOVERY_JOURNAL);
    let read_res = if is_journal {
        super::read_recovery_journal_tail_bounded(path)
    } else {
        fs::read(path)
    };
    match read_res {
        Ok(bytes) => {
            if bytes.starts_with(crate::state_bundle::FLMSTATE_MAGIC)
                && let Ok(bundle) =
                    crate::state_bundle::FlmStateExportBundle::salvage_from_flmstate_bytes(&bytes)
                && let Ok(json) = serde_json::to_vec(&bundle)
            {
                combined_bytes.push(b'\n');
                combined_bytes.extend_from_slice(&json);
                return;
            }
            combined_bytes.push(b'\n');
            combined_bytes.extend_from_slice(&bytes);
        }
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed reading recovery artifact file");
        }
    }
}

async fn execute_storage_recovery_action(
    app: crate::app::ChatApp,
    action: flm_agent::StorageRecoveryAction,
    target_path: Option<PathBuf>,
) -> Result<flm_agent::StorageRecoveryOutput, String> {
    let dir = app.store_dir().to_path_buf();
    let artifacts = flm_agent::StorageRecoveryTool::scan_recovery_artifacts(&dir);
    match action {
        flm_agent::StorageRecoveryAction::Status => {
            let summaries = match app.redb_store().load_index().await {
                Ok(list) => list,
                Err(err) => {
                    tracing::warn!(error = %err, "failed loading index in StorageRecoveryAction::Status");
                    Vec::new()
                }
            };
            let (db_rep, cfg_rep) = app.storage_recovery_reports();
            Ok(flm_agent::StorageRecoveryOutput {
                action,
                store_dir: dir.to_string_lossy().into_owned(),
                discovered_artifacts: artifacts.clone(),
                conversations_recovered: summaries.len(),
                messages_recovered: summaries.iter().map(|s| s.message_count).sum(),
                events_recovered: db_rep.iter().map(|r| r.events_salvaged).sum(),
                checkpoints_recovered: db_rep.iter().map(|r| r.checkpoints_salvaged).sum(),
                config_keys_salvaged: cfg_rep.into_iter().flat_map(|r| r.salvaged_keys).collect(),
                state_snapshot_recovered: db_rep
                    .iter()
                    .any(|r| r.session_state_salvaged || r.app_state_salvaged),
                summary: format!(
                    "Store healthy with {} conversations ({} recovery artifacts on disk, {} boot DB recoveries).",
                    summaries.len(),
                    artifacts.len(),
                    db_rep.len()
                ),
            })
        }
        flm_agent::StorageRecoveryAction::RepairAll
        | flm_agent::StorageRecoveryAction::SalvageFile => {
            let rep = app
                .recover_all_storage_and_configs(target_path.as_deref())
                .await
                .map_err(|e| e.to_string())?;
            Ok(flm_agent::StorageRecoveryOutput {
                action,
                store_dir: dir.to_string_lossy().into_owned(),
                discovered_artifacts: artifacts,
                conversations_recovered: rep.conversations_recovered,
                messages_recovered: rep.messages_recovered,
                events_recovered: rep.events_recovered,
                checkpoints_recovered: rep.checkpoints_recovered,
                config_keys_salvaged: rep.config_keys_salvaged.clone(),
                state_snapshot_recovered: rep.state_snapshot_recovered,
                summary: format!(
                    "Recovered {} conversations ({} messages, {} events, {} checkpoints, {} config keys) across {} inspected files.",
                    rep.conversations_recovered,
                    rep.messages_recovered,
                    rep.events_recovered,
                    rep.checkpoints_recovered,
                    rep.config_keys_salvaged.len(),
                    rep.inspected_files.len()
                ),
            })
        }
    }
}

/// Reconstructs the `Vec<ConversationSummary>` index directly from `TABLE_SNAPSHOTS` and
/// `TABLE_EVENTS` inside a `redb::ReadTransaction`, supplementing or replacing a missing or
/// corrupted `META_INDEX_KEY`.
pub(crate) fn rebuild_index_from_tables(
    txn: &redb::ReadTransaction,
    codec: &crate::redb_store::ValueCodec,
    existing_summaries: Vec<crate::ConversationSummary>,
) -> Vec<crate::ConversationSummary> {
    use std::collections::BTreeMap;

    use redb::ReadableTable;

    use crate::{
        ConversationId, ConversationSummary, ConversationTree, redb_store::TABLE_SNAPSHOTS,
    };

    let mut map: BTreeMap<ConversationId, ConversationSummary> = existing_summaries
        .into_iter()
        .map(|s| (s.id.clone(), s))
        .collect();

    match txn.open_table(TABLE_SNAPSHOTS) {
        Ok(snap_tbl) => match snap_tbl.iter() {
            Ok(iter) => {
                for entry_res in iter {
                    match entry_res {
                        Ok((k, v)) => {
                            let cid = ConversationId::new(k.value());
                            if let std::collections::btree_map::Entry::Vacant(e) = map.entry(cid) {
                                match codec.decode::<ConversationTree>("snapshots", v.value()) {
                                    Ok(tree) => {
                                        e.insert(tree.summary());
                                    }
                                    Err(err) => {
                                        tracing::warn!(conversation_id = %e.key(), error = %err, "skipping corrupted snapshot row while rebuilding index");
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "skipping unreadable TABLE_SNAPSHOTS entry");
                        }
                    }
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed iterating TABLE_SNAPSHOTS while rebuilding index");
            }
        },
        Err(err) => {
            tracing::warn!(error = %err, "failed opening TABLE_SNAPSHOTS while rebuilding index");
        }
    }

    rebuild_index_from_events_table(txn, codec, &mut map);
    map.into_values().collect()
}

fn rebuild_index_from_events_table(
    txn: &redb::ReadTransaction,
    codec: &crate::redb_store::ValueCodec,
    map: &mut std::collections::BTreeMap<crate::ConversationId, crate::ConversationSummary>,
) {
    use crate::{
        ChatEventRecord, ConversationId, ConversationTree, PresetId, redb_store::TABLE_EVENTS,
    };

    let events_tbl = match txn.open_table(TABLE_EVENTS) {
        Ok(tbl) => tbl,
        Err(err) => {
            tracing::warn!(error = %err, "failed opening TABLE_EVENTS while rebuilding index");
            return;
        }
    };

    let mut lower_bound = String::new();
    loop {
        let first_entry_opt = match events_tbl.range((lower_bound.as_str(), 0)..) {
            Ok(mut iter) => iter.next(),
            Err(err) => {
                tracing::warn!(error = %err, "failed seeking TABLE_EVENTS while rebuilding index");
                break;
            }
        };
        let Some(first_res) = first_entry_opt else {
            break;
        };
        let cid_str = match first_res {
            Ok((k, _)) => k.value().0.to_owned(),
            Err(err) => {
                tracing::warn!(error = %err, "skipping unreadable TABLE_EVENTS entry while seeking");
                break;
            }
        };
        let next_bound = format!("{cid_str}\0");
        let cid = ConversationId::new(&cid_str);
        if map.contains_key(&cid) {
            lower_bound = next_bound;
            continue;
        }
        match events_tbl.range((cid_str.as_str(), 0)..=(cid_str.as_str(), u64::MAX)) {
            Ok(conv_iter) => {
                let mut evs = Vec::new();
                for entry_res in conv_iter {
                    match entry_res {
                        Ok((_, v)) => match codec.decode::<ChatEventRecord>("events", v.value()) {
                            Ok(ev) => evs.push(ev),
                            Err(err) => {
                                tracing::warn!(conversation_id = %cid, error = %err, "skipping corrupted event row while rebuilding index");
                            }
                        },
                        Err(err) => {
                            tracing::warn!(conversation_id = %cid, error = %err, "skipping unreadable TABLE_EVENTS entry");
                        }
                    }
                }
                if !evs.is_empty() {
                    let mut tree = ConversationTree::new(cid.clone(), PresetId::default());
                    if let Err(err) =
                        crate::durable_deltas::materialize_tree_from_events(&mut tree, &evs)
                    {
                        tracing::debug!(?err, "partial event replay in rebuild_index_from_tables");
                    }
                    map.insert(cid, tree.summary());
                }
            }
            Err(err) => {
                tracing::warn!(conversation_id = %cid, error = %err, "failed scanning conversation events while rebuilding index");
            }
        }
        lower_bound = next_bound;
    }
}

/// Loads a `ConversationTree` from `TABLE_SNAPSHOTS`, falling back to `TABLE_EVENTS` if and only
/// if the snapshot is missing or corrupted.
pub(crate) fn load_conversation_from_txn(
    txn: &redb::ReadTransaction,
    codec: &crate::redb_store::ValueCodec,
    owned_id: &crate::ConversationId,
) -> Result<crate::ConversationTree, ChatError> {
    use crate::redb_store::{TABLE_SNAPSHOTS, store_error};

    let snap_table = txn
        .open_table(TABLE_SNAPSHOTS)
        .map_err(|err| store_error("open snapshots", err))?;
    let found = snap_table
        .get(owned_id.as_str())
        .map_err(|err| store_error("get snapshot", err))?;
    if let Some(bytes) = found {
        match codec.decode("snapshots", bytes.value()) {
            Ok(tree) => return Ok(tree),
            Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
            Err(err) => {
                tracing::warn!(id = %owned_id, error = %err, "corrupted snapshot in TABLE_SNAPSHOTS; falling back to TABLE_EVENTS");
            }
        }
    }
    materialize_conversation_from_txn(txn, codec, owned_id)
}

/// Materializes a `ConversationTree` by loading `TABLE_SNAPSHOTS` (or an empty tree if absent/corrupted)
/// and replaying all valid `TABLE_EVENTS` records for `owned_id`.
pub(crate) fn materialize_conversation_from_txn(
    txn: &redb::ReadTransaction,
    codec: &crate::redb_store::ValueCodec,
    owned_id: &crate::ConversationId,
) -> Result<crate::ConversationTree, ChatError> {
    use crate::{
        ChatEventRecord, ConversationTree, PresetId,
        redb_store::{TABLE_EVENTS, TABLE_SNAPSHOTS, store_error},
    };

    let snap_table = txn
        .open_table(TABLE_SNAPSHOTS)
        .map_err(|err| store_error("open snapshots", err))?;
    let found = snap_table
        .get(owned_id.as_str())
        .map_err(|err| store_error("get snapshot", err))?;
    let maybe_snap_tree: Option<ConversationTree> = match found {
        Some(bytes) => match codec.decode("snapshots", bytes.value()) {
            Ok(t) => Some(t),
            Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
            Err(err) => {
                tracing::warn!(id = %owned_id, error = %err, "corrupted snapshot in materialize_conversation; falling back to events");
                None
            }
        },
        None => None,
    };

    let events_table = txn
        .open_table(TABLE_EVENTS)
        .map_err(|err| store_error("open events", err))?;

    if let Some(ref tree) = maybe_snap_tree {
        let last_entry = events_table
            .range((owned_id.as_str(), 0)..=(owned_id.as_str(), u64::MAX))
            .map_err(|err| store_error("scan events", err))?
            .next_back()
            .transpose()
            .map_err(|err| store_error("scan events", err))?;
        match last_entry {
            None => {
                if let Some(tree) = maybe_snap_tree {
                    return Ok(tree);
                }
            }
            Some((_, last_val)) => {
                if let Some(ref applied_id) = tree.last_applied_event_id {
                    match codec.decode::<ChatEventRecord>("events", last_val.value()) {
                        Ok(last_ev) if &last_ev.id == applied_id => {
                            if let Some(tree) = maybe_snap_tree {
                                return Ok(tree);
                            }
                        }
                        Ok(_) => {}
                        Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
                        Err(err) => {
                            tracing::warn!(id = %owned_id, error = %err, "corrupted tail event in materialize_conversation; scanning full event range");
                        }
                    }
                }
            }
        }
    }

    let mut events = Vec::new();
    for entry in events_table
        .range((owned_id.as_str(), 0)..=(owned_id.as_str(), u64::MAX))
        .map_err(|err| store_error("scan events", err))?
    {
        let (_, value) = entry.map_err(|err| store_error("scan events", err))?;
        match codec.decode::<ChatEventRecord>("events", value.value()) {
            Ok(ev) => events.push(ev),
            Err(err) if codec.is_encryption_mismatch(&err) => return Err(err),
            Err(err) => {
                tracing::warn!(id = %owned_id, error = %err, "skipping corrupted event record in materialize_conversation");
            }
        }
    }

    match (maybe_snap_tree, events.is_empty()) {
        (Some(tree), true) => Ok(tree),
        (Some(mut tree), false) => {
            if let Err(err) =
                crate::durable_deltas::materialize_tree_from_events(&mut tree, &events)
            {
                tracing::warn!(id = %owned_id, error = %err, "partial event replay over snapshot");
            }
            Ok(tree)
        }
        (None, false) => {
            let mut tree = ConversationTree::new(owned_id.clone(), PresetId::default());
            if let Err(err) =
                crate::durable_deltas::materialize_tree_from_events(&mut tree, &events)
            {
                tracing::warn!(id = %owned_id, error = %err, "partial event replay without snapshot");
            }
            Ok(tree)
        }
        (None, true) => Err(ChatError::ConversationNotFound {
            id: owned_id.clone(),
        }),
    }
}
