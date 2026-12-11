//! Submodule `storage_analyzer_tail` extracted from `storage_analyzer.rs` (`L113.B`).

use flm_agent::InferenceBackend as _;
use redb::ReadableTable as _;

pub(super) use super::*;

/// Per-conversation tuple of `(snapshot_bytes, events_bytes, has_checkpoint, bookmark_ids)`.
type RedbPerConvStatsEntry = (u64, u64, bool, Vec<String>);
type RedbPerConvStatsMap = HashMap<String, RedbPerConvStatsEntry>;

/// Threshold below which a Unix timestamp is treated as seconds rather than milliseconds (`100_000_000_000`).
const TIMESTAMP_SECONDS_UPPER_BOUND: u64 = 100_000_000_000;

/// Milliseconds per second (`1,000`).
const MS_PER_SEC: u64 = 1_000;

/// Default estimated byte size for a trajectory without a persisted redb snapshot.
const DEFAULT_TRAJECTORY_FALLBACK_BYTES: u64 = 1024;

/// Converts a timestamp in UTC seconds (or already in milliseconds) to milliseconds.
#[must_use]
pub(crate) const fn normalize_timestamp_to_ms(ts: u64) -> u64 {
    if ts < TIMESTAMP_SECONDS_UPPER_BOUND {
        ts.saturating_mul(MS_PER_SEC)
    } else {
        ts
    }
}

/// Validates that `conv_id_str` is a single safe path segment without traversal or separators.
#[must_use]
pub(crate) fn is_safe_cleanup_conv_id(conv_id_str: &str) -> bool {
    if conv_id_str.is_empty()
        || conv_id_str.starts_with('/')
        || conv_id_str.contains("..")
        || conv_id_str.contains('/')
        || conv_id_str.contains('\\')
    {
        return false;
    }
    let mut comps = Path::new(conv_id_str).components();
    matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none()
}

/// Validates that `model_rel` is a safe relative path inside `models_dir` with only `Component::Normal` segments.
#[must_use]
pub(crate) fn is_safe_cleanup_model_rel(model_rel: &str) -> bool {
    if model_rel.is_empty()
        || model_rel.starts_with('/')
        || model_rel.ends_with('/')
        || model_rel.contains("//")
        || model_rel.contains("..")
        || model_rel.contains('\\')
    {
        return false;
    }
    let mut has_any = false;
    for comp in Path::new(model_rel).components() {
        if !matches!(comp, std::path::Component::Normal(_)) {
            return false;
        }
        has_any = true;
    }
    has_any
}

fn has_ascii_extension(name: &str, expected: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(expected))
}

fn is_partial_or_orphan_model_file(name: &str) -> bool {
    has_ascii_extension(name, "part")
        || name.ends_with(".part.meta")
        || has_ascii_extension(name, "pad")
        || has_ascii_extension(name, "tmp")
        || name == ".failed"
        || name == ".downloading"
}

fn format_model_item_subtitle(name: &str, rel_path: &str) -> String {
    if has_ascii_extension(name, "part") {
        format!("models/{rel_path} • partial download (.part) • orphaned")
    } else if name.ends_with(".part.meta") || has_ascii_extension(name, "pad") {
        format!("models/{rel_path} • partial download sidecar • orphaned")
    } else if is_partial_or_orphan_model_file(name) {
        format!("models/{rel_path} • incomplete download marker • orphaned")
    } else {
        format!("models/{rel_path}")
    }
}

fn extract_metadata_mtime_ms(meta: &std::fs::Metadata, now_ms: u64) -> u64 {
    match meta.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => match u64::try_from(d.as_millis()) {
                Ok(ms) => ms,
                Err(err) => {
                    tracing::debug!(error = %err, "DB mtime overflowed u64");
                    now_ms
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "DB mtime before UNIX_EPOCH");
                now_ms
            }
        },
        Err(err) => {
            tracing::debug!(error = %err, "DB mtime unavailable");
            now_ms
        }
    }
}

const PART_COMPANION_SUFFIXES: [&str; 2] = [".meta", ".pad"];
const PART_FILE_SUFFIX: &str = ".part";
const EXT_GGUF_CLEANUP: &str = "gguf";

fn model_rel_matches_active_id(model_rel: &str, active_id: &str) -> bool {
    let clean_active = active_id.trim();
    if clean_active.is_empty() || clean_active == crate::names::MODEL_ID_UNCONFIGURED {
        return false;
    }
    let top_segment = model_rel.split('/').next().unwrap_or(model_rel);
    let top_stem = Path::new(top_segment)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(top_segment);
    if model_rel.eq_ignore_ascii_case(clean_active)
        || top_segment.eq_ignore_ascii_case(clean_active)
        || top_stem.eq_ignore_ascii_case(clean_active)
    {
        return true;
    }
    match flm_get::HubSource::parse(clean_active) {
        Ok(source) => {
            let owner = source.repo_id.owner();
            let name = source.repo_id.name();
            let dunder = format!("{owner}__{name}");
            let ddash = format!("{owner}--{name}");
            top_segment.eq_ignore_ascii_case(source.repo_id.folder_name())
                || top_segment.eq_ignore_ascii_case(&dunder)
                || top_segment.eq_ignore_ascii_case(&ddash)
        }
        Err(err) => {
            tracing::trace!(active_id = clean_active, error = %err, "Active model ID is not a Hub slug");
            false
        }
    }
}

fn remove_model_item_safely_in_root(models_dir: &Path, target_path: &Path) -> std::io::Result<()> {
    let canon_root = std::fs::canonicalize(models_dir)?;
    let meta = std::fs::symlink_metadata(target_path)?;
    if meta.file_type().is_symlink() {
        let valid_leaf = matches!(
            target_path.components().next_back(),
            Some(std::path::Component::Normal(_))
        );
        let Some(parent) = target_path.parent() else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "symlink cleanup target has no parent directory",
            ));
        };
        if !valid_leaf {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "symlink cleanup target has unsafe leaf component",
            ));
        }
        let canon_parent = std::fs::canonicalize(parent)?;
        if !canon_parent.starts_with(&canon_root) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "symlink cleanup target escapes models_dir",
            ));
        }
        return std::fs::remove_file(target_path);
    }

    let canon_target = std::fs::canonicalize(target_path)?;
    if !canon_target.starts_with(&canon_root) || canon_target == canon_root {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "cleanup target escapes or equals models_dir",
        ));
    }
    if meta.is_dir() {
        return std::fs::remove_dir_all(&canon_target);
    }
    std::fs::remove_file(&canon_target)?;
    let path_str = canon_target.to_string_lossy();
    if path_str.ends_with(PART_FILE_SUFFIX) {
        for suffix in PART_COMPANION_SUFFIXES {
            let sidecar = std::path::PathBuf::from(format!("{path_str}{suffix}"));
            match std::fs::symlink_metadata(&sidecar) {
                Ok(sm) if sm.is_file() || sm.file_type().is_symlink() => {
                    if let Err(err) = std::fs::remove_file(&sidecar)
                        && err.kind() != std::io::ErrorKind::NotFound
                    {
                        tracing::debug!(
                            path = %sidecar.display(),
                            error = %err,
                            "Failed removing companion .part sidecar"
                        );
                    }
                }
                Ok(_dir_meta) => {
                    tracing::trace!(
                        path = %sidecar.display(),
                        "Skipping non-file companion .part sidecar directory"
                    );
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    tracing::debug!(
                        path = %sidecar.display(),
                        error = %err,
                        "Failed inspecting companion .part sidecar"
                    );
                }
            }
        }
    }
    Ok(())
}

fn sum_str_range_table_bytes(
    table: &redb::ReadOnlyTable<(&str, &str), &[u8]>,
    id_str: &str,
    label: &'static str,
) -> Result<u64, ChatError> {
    let mut total = 0u64;
    for entry in table
        .range((id_str, "")..=(id_str, MAX_STR_KEY_SUFFIX))
        .map_err(|err| store_error(label, err))?
    {
        match entry {
            Ok((_, val)) => {
                let len = match u64::try_from(val.value().len()) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::warn!(label, error = %err, "Table entry byte length overflowed u64");
                        u64::MAX
                    }
                };
                total = total.saturating_add(len);
            }
            Err(err) => {
                tracing::warn!(label, error = %err, "Error reading table entry in storage scan");
            }
        }
    }
    Ok(total)
}

fn read_single_conv_redb_stats(
    id_str: &str,
    codec: &crate::redb_store::ValueCodec,
    snap_tbl: &redb::ReadOnlyTable<&str, &[u8]>,
    ev_tbl: &redb::ReadOnlyTable<(&str, u64), &[u8]>,
    ckpt_tbl: &redb::ReadOnlyTable<(&str, &str), &[u8]>,
    bm_tbl: &redb::ReadOnlyTable<(&str, &str), &[u8]>,
) -> Result<RedbPerConvStatsEntry, ChatError> {
    let mut snap_bytes = 0u64;
    let mut is_compressed = false;
    let mut ref_hashes = Vec::new();

    if let Some(val) = snap_tbl
        .get(id_str)
        .map_err(|err| store_error("get snapshot", err))?
    {
        let raw = val.value();
        snap_bytes = match u64::try_from(raw.len()) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "Snapshot byte length overflowed u64");
                u64::MAX
            }
        };
        is_compressed = is_flmz_compressed(raw);
        match codec.decode::<ConversationTree>("snapshots", raw) {
            Ok(tree) => {
                for node in tree.nodes.values() {
                    for att in &node.attachments {
                        ref_hashes.push(att.hash.clone());
                    }
                }
            }
            Err(err) => {
                tracing::warn!(id = id_str, error = %err, "Failed to decode ConversationTree during storage scan");
            }
        }
    }

    let mut event_bytes = 0u64;
    for entry in ev_tbl
        .range((id_str, 0u64)..=(id_str, u64::MAX))
        .map_err(|err| store_error("range events", err))?
    {
        match entry {
            Ok((_, val)) => {
                let len = match u64::try_from(val.value().len()) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::warn!(error = %err, "Event byte length overflowed u64");
                        u64::MAX
                    }
                };
                event_bytes = event_bytes.saturating_add(len);
            }
            Err(err) => {
                tracing::warn!(error = %err, "Error reading event entry in storage scan");
            }
        }
    }

    let ckpt_bytes = sum_str_range_table_bytes(ckpt_tbl, id_str, "range checkpoints")?;
    let bm_bytes = sum_str_range_table_bytes(bm_tbl, id_str, "range bookmarks")?;
    event_bytes = event_bytes
        .saturating_add(ckpt_bytes)
        .saturating_add(bm_bytes);

    Ok((snap_bytes, event_bytes, is_compressed, ref_hashes))
}

fn read_redb_per_conv_stats(
    txn: &redb::ReadTransaction,
    codec: &crate::redb_store::ValueCodec,
    conv_ids: &[ConversationId],
) -> Result<RedbPerConvStatsMap, ChatError> {
    let mut map: RedbPerConvStatsMap = HashMap::new();
    let snap_tbl = txn
        .open_table(TABLE_SNAPSHOTS)
        .map_err(|err| store_error("open snapshots", err))?;
    let ev_tbl = txn
        .open_table(TABLE_EVENTS)
        .map_err(|err| store_error("open events", err))?;
    let ckpt_tbl = txn
        .open_table(TABLE_CHECKPOINTS)
        .map_err(|err| store_error("open checkpoints", err))?;
    let bm_tbl = txn
        .open_table(TABLE_BOOKMARKS)
        .map_err(|err| store_error("open bookmarks", err))?;

    for cid in conv_ids {
        let id_str = cid.as_str();
        let entry =
            read_single_conv_redb_stats(id_str, codec, &snap_tbl, &ev_tbl, &ckpt_tbl, &bm_tbl)?;
        map.insert(id_str.to_owned(), entry);
    }
    Ok(map)
}

fn filter_and_sort_storage_items(
    all_items: Vec<StorageItemEntry>,
    filter: &StorageQueryFilter,
) -> Vec<StorageItemEntry> {
    let q = filter.search_query.trim().to_lowercase();
    let mut filtered: Vec<StorageItemEntry> = all_items
        .into_iter()
        .filter(|item| {
            if let Some(cat) = filter.category
                && item.category != cat
            {
                return false;
            }
            if item.size_bytes < filter.min_size_bytes {
                return false;
            }
            if let Some(min_days) = filter.older_than_days
                && item.age_days < min_days
            {
                return false;
            }
            if filter.only_reclaimable_or_orphaned
                && !item.is_orphaned
                && item.reclaimable_bytes == 0
            {
                return false;
            }
            if !q.is_empty()
                && !item.title.to_lowercase().contains(&q)
                && !item.subtitle_or_path.to_lowercase().contains(&q)
            {
                return false;
            }
            true
        })
        .collect();

    filtered.sort_by(|a, b| match filter.sort_by {
        StorageSortField::SizeDesc => b
            .size_bytes
            .cmp(&a.size_bytes)
            .then_with(|| a.title.cmp(&b.title)),
        StorageSortField::ReclaimableDesc => b
            .reclaimable_bytes
            .cmp(&a.reclaimable_bytes)
            .then_with(|| b.size_bytes.cmp(&a.size_bytes)),
        StorageSortField::AgeOldestFirst => a
            .modified_at_ms
            .cmp(&b.modified_at_ms)
            .then_with(|| b.size_bytes.cmp(&a.size_bytes)),
        StorageSortField::AgeNewestFirst => b
            .modified_at_ms
            .cmp(&a.modified_at_ms)
            .then_with(|| b.size_bytes.cmp(&a.size_bytes)),
        StorageSortField::NameAsc => a.title.to_lowercase().cmp(&b.title.to_lowercase()),
    });
    filtered
}

fn collect_cleanup_target_ids(
    request: &StorageCleanupRequest,
    initial_report: &StorageBreakdownReport,
) -> HashSet<String> {
    let mut target_ids: HashSet<String> = request.item_ids.iter().cloned().collect();
    if let Some(min_days) = request.bulk_older_than_days {
        for item in &initial_report.items {
            if item.age_days >= min_days
                && item.size_bytes >= request.bulk_min_size_bytes
                && (request.bulk_categories.is_empty()
                    || request.bulk_categories.contains(&item.category))
                && !item.is_pinned_or_protected
            {
                target_ids.insert(item.id.clone());
            }
        }
    }
    if request.prune_orphaned_blobs {
        for item in &initial_report.items {
            if item.is_orphaned
                && (item.category == StorageResourceCategory::MediaAttachment
                    || item.category == StorageResourceCategory::ModelCache)
            {
                target_ids.insert(item.id.clone());
            }
        }
    }
    target_ids
}

impl ChatApp {
    fn scan_workspace_file_items(&self, now_ms: u64, all_items: &mut Vec<StorageItemEntry>) -> u64 {
        let mut workspace_files_bytes = 0u64;
        let ws_cfg_path = flm_config::workspace::WorkspaceRootsConfig::path_in(self.store_dir());
        match WorkspaceService::new(self.workdir(), ws_cfg_path).and_then(|ws| ws.roots()) {
            Ok(roots) => {
                for root in roots {
                    if root.access != WorkspaceRootAccess::NativeFs {
                        continue;
                    }
                    let root_path = Path::new(&root.path_or_uri);
                    let mut walked = Vec::new();
                    walk_native_dir_files(root_path, "", &mut walked);
                    for (name, rel_path, size_bytes, modified_ms) in walked {
                        workspace_files_bytes = workspace_files_bytes.saturating_add(size_bytes);
                        let eff_mod = if modified_ms > 0 { modified_ms } else { now_ms };
                        all_items.push(StorageItemEntry {
                            id: format!("{ITEM_PREFIX_FILE}{}:{rel_path}", root.id),
                            category: StorageResourceCategory::WorkspaceFile,
                            title: name,
                            subtitle_or_path: format!("{}/{}", root.display_name, rel_path),
                            size_bytes,
                            reclaimable_bytes: if root.writable { size_bytes } else { 0 },
                            created_at_ms: eff_mod,
                            modified_at_ms: eff_mod,
                            age_days: compute_age_days(now_ms, eff_mod),
                            is_pinned_or_protected: !root.writable,
                            is_orphaned: false,
                            can_compress: false,
                            can_delete: root.writable,
                        });
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Workspace roots unavailable during storage scan");
            }
        }
        workspace_files_bytes
    }

    async fn scan_trajectory_items(
        &self,
        now_ms: u64,
        all_items: &mut Vec<StorageItemEntry>,
    ) -> Result<(u64, u64, HashMap<String, u32>), ChatError> {
        let summaries = self.sync_overview_from_store().await?;
        let mut trajectories_bytes = 0u64;
        let mut attachment_ref_counts: HashMap<String, u32> = HashMap::new();
        let mut logical_redb_bytes = 0u64;

        let redb_store = &self.inner.runtime_persistence.redb_store;
        let redb_per_conv: RedbPerConvStatsMap = if redb_store.db_path().exists() {
            let conv_ids: Vec<ConversationId> = summaries.iter().map(|s| s.id.clone()).collect();
            redb_store
                .read(
                    "inspect per-conversation trajectory sizes",
                    move |txn, codec| read_redb_per_conv_stats(txn, codec, &conv_ids),
                )
                .await?
        } else {
            HashMap::new()
        };

        for summary in &summaries {
            let (snap_bytes, event_bytes, is_compressed, hashes): RedbPerConvStatsEntry =
                redb_per_conv.get(summary.id.as_str()).cloned().unwrap_or((
                    DEFAULT_TRAJECTORY_FALLBACK_BYTES,
                    0u64,
                    false,
                    Vec::new(),
                ));
            for h in hashes {
                let count = attachment_ref_counts.entry(h).or_insert(0);
                *count = count.saturating_add(1);
            }
            let total_conv_bytes = snap_bytes.saturating_add(event_bytes);
            trajectories_bytes = trajectories_bytes.saturating_add(total_conv_bytes);
            logical_redb_bytes = logical_redb_bytes.saturating_add(total_conv_bytes);

            let est_compressed_savings = if is_compressed && event_bytes == 0 {
                0
            } else {
                event_bytes.saturating_add(snap_bytes.div_euclid(2))
            };
            let created_ms = normalize_timestamp_to_ms(summary.created_at);
            let updated_ms = normalize_timestamp_to_ms(summary.updated_at).max(created_ms);
            let status_tag = if is_compressed && event_bytes == 0 {
                "FLMZ compressed"
            } else if event_bytes > 0 {
                "uncompacted event log"
            } else {
                "uncompressed JSON"
            };
            all_items.push(StorageItemEntry {
                id: format!("{ITEM_PREFIX_TRAJECTORY}{}", summary.id.as_str()),
                category: StorageResourceCategory::Trajectory,
                title: if summary.title.trim().is_empty() {
                    format!("Conversation {}", summary.id.as_str())
                } else {
                    summary.title.clone()
                },
                subtitle_or_path: format!(
                    "{} msgs • {} ({})",
                    summary.message_count,
                    status_tag,
                    summary.id.as_str()
                ),
                size_bytes: total_conv_bytes,
                reclaimable_bytes: total_conv_bytes.max(est_compressed_savings),
                created_at_ms: created_ms,
                modified_at_ms: updated_ms,
                age_days: compute_age_days(now_ms, updated_ms),
                is_pinned_or_protected: summary.is_pinned,
                is_orphaned: false,
                can_compress: !is_compressed || event_bytes > 0,
                can_delete: true,
            });
        }
        Ok((
            trajectories_bytes,
            logical_redb_bytes,
            attachment_ref_counts,
        ))
    }

    fn scan_database_items(
        &self,
        now_ms: u64,
        logical_redb_bytes: u64,
        all_items: &mut Vec<StorageItemEntry>,
    ) -> u64 {
        let mut databases_bytes = 0u64;
        let rd = match std::fs::read_dir(self.store_dir()) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read store_dir for databases scan");
                return 0;
            }
        };
        for entry_res in rd {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed to read store_dir entry");
                    continue;
                }
            };
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !(has_ascii_extension(name, "redb")
                || name.ends_with(".redb.backup")
                || name.ends_with(".journal"))
            {
                continue;
            }
            let meta = match entry.metadata() {
                Ok(m) if m.is_file() => m,
                Ok(_) => continue,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed to stat database file");
                    continue;
                }
            };
            let file_bytes = meta.len();
            databases_bytes = databases_bytes.saturating_add(file_bytes);
            let mod_ms = extract_metadata_mtime_ms(&meta, now_ms);
            let is_trajectories_db = name == "trajectories.redb";
            let slack_bytes = if is_trajectories_db {
                file_bytes.saturating_sub(logical_redb_bytes)
            } else {
                file_bytes.div_euclid(5)
            };
            all_items.push(StorageItemEntry {
                id: format!("{ITEM_PREFIX_DATABASE}{name}"),
                category: StorageResourceCategory::Database,
                title: name.to_owned(),
                subtitle_or_path: if is_trajectories_db {
                    format!(
                        "Embedded B-Tree DB • {logical_redb_bytes} logical payload, {slack_bytes} page slack"
                    )
                } else {
                    "Embedded state / ledger database (compactable)".to_owned()
                },
                size_bytes: file_bytes,
                reclaimable_bytes: slack_bytes,
                created_at_ms: mod_ms,
                modified_at_ms: mod_ms,
                age_days: compute_age_days(now_ms, mod_ms),
                is_pinned_or_protected: true,
                is_orphaned: false,
                can_compress: true,
                can_delete: name.ends_with(".backup") || name.ends_with(".journal"),
            });
        }
        databases_bytes
    }

    fn scan_model_cache_items(&self, now_ms: u64, all_items: &mut Vec<StorageItemEntry>) -> u64 {
        let mut models_bytes = 0u64;
        if let Some(ref models_dir) = self.inner.config.models_dir {
            let mut model_files = Vec::new();
            walk_native_dir_files(models_dir, "", &mut model_files);
            for (name, rel_path, size_bytes, modified_ms) in model_files {
                models_bytes = models_bytes.saturating_add(size_bytes);
                let eff_mod = if modified_ms > 0 { modified_ms } else { now_ms };
                let is_orphaned = is_partial_or_orphan_model_file(&name);
                let subtitle_or_path = format_model_item_subtitle(&name, &rel_path);
                all_items.push(StorageItemEntry {
                    id: format!("{ITEM_PREFIX_MODEL}{rel_path}"),
                    category: StorageResourceCategory::ModelCache,
                    title: name,
                    subtitle_or_path,
                    size_bytes,
                    reclaimable_bytes: size_bytes,
                    created_at_ms: eff_mod,
                    modified_at_ms: eff_mod,
                    age_days: compute_age_days(now_ms, eff_mod),
                    is_pinned_or_protected: false,
                    is_orphaned,
                    can_compress: false,
                    can_delete: true,
                });
            }
        }
        models_bytes
    }

    fn scan_database_and_model_items(
        &self,
        now_ms: u64,
        logical_redb_bytes: u64,
        all_items: &mut Vec<StorageItemEntry>,
    ) -> (u64, u64) {
        let databases_bytes = self.scan_database_items(now_ms, logical_redb_bytes, all_items);
        let models_bytes = self.scan_model_cache_items(now_ms, all_items);
        (databases_bytes, models_bytes)
    }

    async fn scan_media_attachment_items(
        &self,
        now_ms: u64,
        attachment_ref_counts: &HashMap<String, u32>,
        all_items: &mut Vec<StorageItemEntry>,
    ) -> (u64, u64) {
        let mut media_attachments_bytes = 0u64;
        let mut orphaned_attachments_bytes = 0u64;
        match self.inner.attachments.list_blobs().await {
            Ok(blobs) => {
                for (blob_hash, blob_size) in blobs {
                    media_attachments_bytes = media_attachments_bytes.saturating_add(blob_size);
                    let refs = match attachment_ref_counts.get(&blob_hash) {
                        Some(&count) => count,
                        None => 0,
                    };
                    let is_orphaned = refs == 0;
                    if is_orphaned {
                        orphaned_attachments_bytes =
                            orphaned_attachments_bytes.saturating_add(blob_size);
                    }
                    let short_hash = blob_hash.get(..12).unwrap_or(&blob_hash);
                    all_items.push(StorageItemEntry {
                        id: format!("{ITEM_PREFIX_MEDIA_BLOB}{blob_hash}"),
                        category: StorageResourceCategory::MediaAttachment,
                        title: format!("Media Blob {short_hash}"),
                        subtitle_or_path: if is_orphaned {
                            format!("sha256:{short_hash} • 0 refs (orphaned)")
                        } else {
                            format!("sha256:{short_hash} • referenced by {refs} conversation(s)")
                        },
                        size_bytes: blob_size,
                        reclaimable_bytes: blob_size,
                        created_at_ms: now_ms,
                        modified_at_ms: now_ms,
                        age_days: compute_age_days(now_ms, now_ms),
                        is_pinned_or_protected: false,
                        is_orphaned,
                        can_compress: false,
                        can_delete: true,
                    });
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to list attachment blobs during storage scan");
            }
        }
        (media_attachments_bytes, orphaned_attachments_bytes)
    }

    /// Computes a full [`StorageBreakdownReport`] attributing disk space across workspace files,
    /// trajectories, media attachments, databases, and cached models.
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading the trajectory store or attachment store fails.
    pub async fn inspect_storage_breakdown(
        &self,
        filter: &StorageQueryFilter,
    ) -> Result<StorageBreakdownReport, ChatError> {
        let now_ms = now_unix_ms();
        let mut all_items: Vec<StorageItemEntry> = Vec::new();

        let workspace_files_bytes = self.scan_workspace_file_items(now_ms, &mut all_items);
        let (trajectories_bytes, logical_redb_bytes, attachment_ref_counts) =
            self.scan_trajectory_items(now_ms, &mut all_items).await?;
        let (media_attachments_bytes, orphaned_attachments_bytes) = self
            .scan_media_attachment_items(now_ms, &attachment_ref_counts, &mut all_items)
            .await;
        let (databases_bytes, models_bytes) =
            self.scan_database_and_model_items(now_ms, logical_redb_bytes, &mut all_items);

        let total_bytes = workspace_files_bytes
            .saturating_add(trajectories_bytes)
            .saturating_add(media_attachments_bytes)
            .saturating_add(databases_bytes.saturating_sub(logical_redb_bytes))
            .saturating_add(models_bytes);

        let total_reclaimable_bytes = all_items
            .iter()
            .fold(0u64, |acc, item| acc.saturating_add(item.reclaimable_bytes));

        let older_than_30d_bytes = all_items
            .iter()
            .filter(|item| item.age_days >= 30)
            .fold(0u64, |acc, item| acc.saturating_add(item.size_bytes));

        let items = filter_and_sort_storage_items(all_items, filter);

        Ok(StorageBreakdownReport {
            scanned_at_ms: now_ms,
            total_bytes,
            total_reclaimable_bytes,
            workspace_files_bytes,
            trajectories_bytes,
            media_attachments_bytes,
            databases_bytes,
            models_bytes,
            orphaned_attachments_bytes,
            older_than_30d_bytes,
            items,
        })
    }

    async fn execute_single_cleanup_target(
        &self,
        item_id: &str,
        item_bytes: u64,
        compress_trajectories: bool,
        ws_service_opt: Option<&WorkspaceService>,
        receipt: &mut StorageCleanupReceipt,
        needs_trajectory_compression: &mut bool,
    ) {
        if let Some(rest) = item_id.strip_prefix(ITEM_PREFIX_FILE) {
            if let Some((root_id, rel_path)) = rest.split_once(':')
                && let Some(ws) = ws_service_opt
            {
                match ws.delete(root_id, rel_path) {
                    Ok(()) => {
                        receipt.deleted_files = receipt.deleted_files.saturating_add(1);
                        receipt.reclaimed_bytes =
                            receipt.reclaimed_bytes.saturating_add(item_bytes);
                    }
                    Err(err) => {
                        tracing::warn!(root_id, rel_path, error = %err, "Failed to delete workspace file during storage cleanup");
                    }
                }
            }
        } else if let Some(conv_id_str) = item_id.strip_prefix(ITEM_PREFIX_TRAJECTORY) {
            if !is_safe_cleanup_conv_id(conv_id_str) {
                tracing::warn!(conv_id = %conv_id_str, "Rejected unsafe conversation ID during storage cleanup");
                return;
            }
            let conv_id = ConversationId(conv_id_str.to_owned());
            if compress_trajectories {
                *needs_trajectory_compression = true;
            } else {
                match self.delete_conversation(&conv_id).await {
                    Ok(()) => {
                        receipt.deleted_trajectories =
                            receipt.deleted_trajectories.saturating_add(1);
                        receipt.reclaimed_bytes =
                            receipt.reclaimed_bytes.saturating_add(item_bytes);
                    }
                    Err(err) => {
                        tracing::warn!(conv_id = %conv_id_str, error = %err, "Failed to delete conversation during storage cleanup");
                    }
                }
            }
        } else if let Some(blob_hash) = item_id.strip_prefix(ITEM_PREFIX_MEDIA_BLOB) {
            let att_id = match AttachmentId::new(blob_hash) {
                Ok(id) => id,
                Err(err) => {
                    tracing::debug!(blob_hash, error = %err, "Invalid attachment blob hash during cleanup");
                    return;
                }
            };
            match self.inner.attachments.delete_blob(&att_id).await {
                Ok(true) => {
                    receipt.deleted_blobs = receipt.deleted_blobs.saturating_add(1);
                    receipt.reclaimed_bytes = receipt.reclaimed_bytes.saturating_add(item_bytes);
                }
                Ok(false) => {}
                Err(err) => {
                    tracing::warn!(blob_hash, error = %err, "Failed to delete attachment blob during storage cleanup");
                }
            }
        } else if let Some(model_rel) = item_id.strip_prefix(ITEM_PREFIX_MODEL) {
            if !is_safe_cleanup_model_rel(model_rel) {
                tracing::warn!(model_rel = %model_rel, "Rejected unsafe model relative path during storage cleanup");
                return;
            }
            let leaf_name = Path::new(model_rel)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(model_rel);
            let is_orphan_part = is_partial_or_orphan_model_file(leaf_name);
            let active_id = self.inner.backend_router.model_id().trim();
            let mounted_local_id = self.inner.backend_router.mounted_local_model_id();
            if !is_orphan_part
                && (model_rel_matches_active_id(model_rel, active_id)
                    || mounted_local_id
                        .as_deref()
                        .is_some_and(|mounted| model_rel_matches_active_id(model_rel, mounted)))
            {
                tracing::warn!(
                    model_rel = %model_rel,
                    active_model = %active_id,
                    "Refusing to delete active or mounted model archive during storage cleanup"
                );
                return;
            }
            if !model_rel.contains('/') && !is_orphan_part {
                let catalogued_id = {
                    let cat = self.inner.catalogue.read().await;
                    cat.get_model(model_rel).map(|e| e.id.clone()).or_else(|| {
                        if Path::new(model_rel)
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_GGUF_CLEANUP))
                        {
                            Path::new(model_rel)
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .and_then(|stem| cat.get_model(stem))
                                .map(|e| e.id.clone())
                        } else {
                            None
                        }
                    })
                };
                if let Some(matched_id) = catalogued_id {
                    match self.delete_model(&matched_id).await {
                        Ok(()) => {
                            receipt.deleted_models = receipt.deleted_models.saturating_add(1);
                            receipt.reclaimed_bytes =
                                receipt.reclaimed_bytes.saturating_add(item_bytes);
                        }
                        Err(err) => {
                            tracing::warn!(
                                model_id = %matched_id,
                                error = %err,
                                "Failed deleting catalogued model during storage cleanup"
                            );
                        }
                    }
                    return;
                }
            }
            if let Some(ref models_dir) = self.inner.config.models_dir {
                let target_path = models_dir.join(model_rel);
                match remove_model_item_safely_in_root(models_dir, &target_path) {
                    Ok(()) => {
                        receipt.deleted_models = receipt.deleted_models.saturating_add(1);
                        receipt.reclaimed_bytes =
                            receipt.reclaimed_bytes.saturating_add(item_bytes);
                        self.inner.catalogue.write().await.invalidate_scan_cache();
                    }
                    Err(err) => {
                        tracing::warn!(path = %target_path.display(), error = %err, "Failed to delete cached model file");
                    }
                }
            }
        } else if item_id.starts_with(ITEM_PREFIX_DATABASE) {
            receipt.compacted_databases = receipt.compacted_databases.saturating_add(1);
        }
    }

    /// Executes targeted and/or bulk age/size-filtered storage cleanup, trajectory `FLMZ` compression,
    /// orphaned attachment garbage collection, and `redb` database compaction.
    ///
    /// # Errors
    /// Returns [`ChatError`] if store mutations fail.
    pub async fn clean_storage_items(
        &self,
        request: StorageCleanupRequest,
    ) -> Result<StorageCleanupReceipt, ChatError> {
        let initial_report = self
            .inspect_storage_breakdown(&StorageQueryFilter::default())
            .await?;

        let target_ids = collect_cleanup_target_ids(&request, &initial_report);
        let item_size_lookup: HashMap<String, u64> = initial_report
            .items
            .iter()
            .map(|i| (i.id.clone(), i.size_bytes))
            .collect();

        let ws_cfg_path = flm_config::workspace::WorkspaceRootsConfig::path_in(self.store_dir());
        let ws_service_opt = match WorkspaceService::new(self.workdir(), ws_cfg_path) {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "WorkspaceService unavailable during cleanup");
                None
            }
        };

        let mut receipt = StorageCleanupReceipt::default();
        let mut needs_trajectory_compression = false;

        for item_id in &target_ids {
            let item_bytes = match item_size_lookup.get(item_id) {
                Some(&sz) => sz,
                None => 0,
            };
            self.execute_single_cleanup_target(
                item_id,
                item_bytes,
                request.compress_trajectories_instead_of_delete,
                ws_service_opt.as_ref(),
                &mut receipt,
                &mut needs_trajectory_compression,
            )
            .await;
        }

        if request.compact_databases
            || receipt.compacted_databases > 0
            || needs_trajectory_compression
        {
            let redb_store = &self.inner.runtime_persistence.redb_store;
            if redb_store.db_path().exists() {
                let cfg = SessionConfig {
                    compression_mode: TrajectoryCompressionMode::Aggressive,
                    compress_after_days: 0,
                    prune_unreferenced_attachments: request.prune_orphaned_blobs,
                    ..SessionConfig::default()
                };
                match redb_store.run_maintenance_now(&cfg).await {
                    Ok(rep) => {
                        receipt.compressed_trajectories = receipt
                            .compressed_trajectories
                            .saturating_add(rep.compressed_conversations);
                        receipt.deleted_blobs = receipt
                            .deleted_blobs
                            .saturating_add(rep.deleted_attachment_blobs);
                        receipt.reclaimed_bytes =
                            receipt.reclaimed_bytes.saturating_add(rep.reclaimed_bytes);
                        receipt.compacted_databases = receipt.compacted_databases.max(1);
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "Database maintenance sweep returned error");
                    }
                }
            }
        }

        receipt.updated_report = self
            .inspect_storage_breakdown(&StorageQueryFilter::default())
            .await?;

        Ok(receipt)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{ChatConfig, MockBackend, types::PresetId};

    #[test]
    fn test_normalize_timestamp_to_ms_and_age_conversion() {
        let now_ms = 1_700_000_000_000u64;
        let ten_days_ago_secs = 1_700_000_000u64 - (10 * SECS_PER_DAY);
        let converted_ms = normalize_timestamp_to_ms(ten_days_ago_secs);
        assert_eq!(converted_ms, ten_days_ago_secs * 1_000);
        assert_eq!(compute_age_days(now_ms, converted_ms), 10);

        let already_ms = ten_days_ago_secs * 1_000;
        assert_eq!(normalize_timestamp_to_ms(already_ms), already_ms);
        assert_eq!(
            compute_age_days(now_ms, normalize_timestamp_to_ms(already_ms)),
            10
        );
    }

    #[test]
    fn test_path_traversal_validators_reject_unsafe_inputs() {
        assert!(!is_safe_cleanup_conv_id(""));
        assert!(!is_safe_cleanup_conv_id("/etc/passwd"));
        assert!(!is_safe_cleanup_conv_id("../secret"));
        assert!(!is_safe_cleanup_conv_id("a/b"));
        assert!(!is_safe_cleanup_conv_id("a\\b"));
        assert!(!is_safe_cleanup_conv_id("."));
        assert!(is_safe_cleanup_conv_id("conv_valid_123"));

        assert!(!is_safe_cleanup_model_rel(""));
        assert!(!is_safe_cleanup_model_rel("/etc/passwd"));
        assert!(!is_safe_cleanup_model_rel("../secret.gguf"));
        assert!(!is_safe_cleanup_model_rel("sub/../../secret.gguf"));
        assert!(!is_safe_cleanup_model_rel("sub\\secret.gguf"));
        assert!(!is_safe_cleanup_model_rel("./model.gguf"));
        assert!(is_safe_cleanup_model_rel("qwen2.5-0.5b.gguf"));
        assert!(is_safe_cleanup_model_rel("qwen3-4b/model.safetensors.part"));
    }

    #[tokio::test]
    async fn test_trajectory_pin_protection_and_cleanup_traversal_rejection() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store_dir = temp.path().join("store");
        let workspace_dir = temp.path().join("workspace");
        let models_dir = temp.path().join("models");
        std::fs::create_dir_all(&store_dir).expect("store_dir");
        std::fs::create_dir_all(&workspace_dir).expect("workspace_dir");
        std::fs::create_dir_all(&models_dir).expect("models_dir");

        let outside_victim = temp.path().join("victim.txt");
        std::fs::write(&outside_victim, b"do not delete").expect("write victim");

        let cfg = ChatConfig::new(&store_dir)
            .with_workdir(&workspace_dir)
            .with_models_dir(&models_dir);
        let app = ChatApp::open(cfg, Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096)))
            .await
            .expect("open app");

        let pinned_id = app
            .create(PresetId::assistant())
            .await
            .expect("create pinned");
        let unpinned_id = app
            .create(PresetId::assistant())
            .await
            .expect("create unpinned");
        app.set_conversation_pinned(&pinned_id, true)
            .await
            .expect("pin conversation");

        let report = app
            .inspect_storage_breakdown(&StorageQueryFilter::default())
            .await
            .expect("inspect");

        let pinned_item = report
            .items
            .iter()
            .find(|i| i.id == format!("{ITEM_PREFIX_TRAJECTORY}{pinned_id}"))
            .expect("pinned trajectory item");
        assert!(pinned_item.is_pinned_or_protected);
        assert!(pinned_item.created_at_ms >= TIMESTAMP_SECONDS_UPPER_BOUND);
        assert_eq!(pinned_item.age_days, 0);

        let unpinned_item = report
            .items
            .iter()
            .find(|i| i.id == format!("{ITEM_PREFIX_TRAJECTORY}{unpinned_id}"))
            .expect("unpinned trajectory item");
        assert!(!unpinned_item.is_pinned_or_protected);

        let receipt = app
            .clean_storage_items(StorageCleanupRequest {
                item_ids: vec![
                    "model:../victim.txt".to_owned(),
                    "model:/victim.txt".to_owned(),
                    "model:..\\victim.txt".to_owned(),
                    "traj:../victim.txt".to_owned(),
                    "traj:a/b".to_owned(),
                    "traj:a\\b".to_owned(),
                ],
                compress_trajectories_instead_of_delete: false,
                bulk_older_than_days: Some(0),
                bulk_min_size_bytes: 0,
                bulk_categories: vec![StorageResourceCategory::Trajectory],
                prune_orphaned_blobs: false,
                compact_databases: false,
            })
            .await
            .expect("clean storage");

        assert!(
            outside_victim.exists(),
            "traversal target outside models_dir must not be deleted"
        );
        assert_eq!(receipt.deleted_models, 0);
        assert_eq!(receipt.deleted_trajectories, 1);
        assert!(
            app.get_conversation(&pinned_id).await.is_ok(),
            "pinned trajectory must be protected from bulk cleanup"
        );
        assert!(
            app.get_conversation(&unpinned_id).await.is_err(),
            "unpinned trajectory should be deleted by bulk cleanup"
        );
    }
}
