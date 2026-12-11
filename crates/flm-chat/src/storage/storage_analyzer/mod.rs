#![forbid(unsafe_code)]
//! Rust-powered Application Storage & Space Analyzer and Selective Cleaner.
//!
//! Computes exact byte attribution across:
//! - Workspace files (`WorkspaceFile`) across all walkable roots via [`crate::workspace::WorkspaceService`]
//! - Persisted conversation trajectories (`Trajectory`), attributing `TABLE_SNAPSHOTS` (`FLMZ` vs raw),
//!   `TABLE_EVENTS` delta logs, `TABLE_CHECKPOINTS`, and `TABLE_BOOKMARKS` per [`ConversationId`]
//! - Content-addressed multimodal attachments (`MediaAttachment` — images, audio, documents in `AttachmentStore`),
//!   with exact active-conversation reference counting (`ref_count`, `is_orphaned`)
//! - Embedded `redb` databases (`Database` — `trajectories.redb`, `durable_ledger.redb`, `permissions.redb`, etc.)
//!   comparing physical file size on disk against logical table payload bytes to surface compaction slack
//! - Local model weights and `LoRA` adapters (`ModelCache` in `models_dir`)
//!
//! Also provides [`ChatApp::clean_storage_items`] for one-shot or bulk age/size-filtered cleanup,
//! trajectory `FLMZ` compression, orphaned media garbage collection, and `redb` compaction.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use flm_config::{SessionConfig, TrajectoryCompressionMode, workspace::WorkspaceRootAccess};
use serde::{Deserialize, Serialize};

use crate::{
    app::ChatApp,
    attachments::{AttachmentId, AttachmentStoreBackend},
    error::ChatError,
    maintenance::{MAX_STR_KEY_SUFFIX, SECS_PER_DAY, is_flmz_compressed},
    redb_store::{TABLE_BOOKMARKS, TABLE_CHECKPOINTS, TABLE_EVENTS, TABLE_SNAPSHOTS, store_error},
    tree::ConversationTree,
    types::ConversationId,
    workspace::WorkspaceService,
};

/// Milliseconds per 24-hour day (`86,400,000`).
pub const MS_PER_DAY: u64 = SECS_PER_DAY * 1_000;

/// Prefix for workspace file item identifiers (`"file:<root_id>:<rel_path>"`).
pub const ITEM_PREFIX_FILE: &str = "file:";
/// Prefix for conversation trajectory item identifiers (`"traj:<conversation_id>"`).
pub const ITEM_PREFIX_TRAJECTORY: &str = "traj:";
/// Prefix for content-addressed media attachment blob identifiers (`"blob:<sha256>"`).
pub const ITEM_PREFIX_MEDIA_BLOB: &str = "blob:";
/// Prefix for embedded database file identifiers (`"db:<filename>"`).
pub const ITEM_PREFIX_DATABASE: &str = "db:";
/// Prefix for cached model weight / adapter files (`"model:<rel_path>"`).
pub const ITEM_PREFIX_MODEL: &str = "model:";

/// Storage domain category for attributing and filtering disk usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageResourceCategory {
    /// User and agent workspace files inside sandbox/granted roots.
    WorkspaceFile,
    /// Conversation trajectories (`ConversationTree` snapshots + delta event logs).
    Trajectory,
    /// Multimodal attachment blobs (images, audio, PDFs) in `AttachmentStore`.
    MediaAttachment,
    /// Embedded `redb` database files (`trajectories.redb`, `durable_ledger.redb`, etc.).
    Database,
    /// Downloaded model weights, `SafeTensors` shards, and `LoRA` adapters.
    ModelCache,
}

/// Sort order for storage items in [`StorageBreakdownReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageSortField {
    /// Largest byte footprint first (default).
    #[default]
    SizeDesc,
    /// Most reclaimable bytes first.
    ReclaimableDesc,
    /// Oldest modified timestamp first (easiest to spot stale heavy items).
    AgeOldestFirst,
    /// Most recently modified timestamp first.
    AgeNewestFirst,
    /// Alphabetical by title.
    NameAsc,
}

/// Filter and sort parameters evaluated in Rust when building a [`StorageBreakdownReport`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageQueryFilter {
    /// Optional category filter (`None` returns all categories).
    #[serde(default)]
    pub category: Option<StorageResourceCategory>,
    /// Minimum item size in bytes (`0` returns all sizes).
    #[serde(default)]
    pub min_size_bytes: u64,
    /// Minimum age in days since last modification (`None` returns all ages).
    #[serde(default)]
    pub older_than_days: Option<u32>,
    /// When `true`, only returns orphaned items or items with positive reclaimable bytes.
    #[serde(default)]
    pub only_reclaimable_or_orphaned: bool,
    /// Optional case-insensitive substring filter over title and path/subtitle.
    #[serde(default)]
    pub search_query: String,
    /// Sort order (`SizeDesc` by default).
    #[serde(default)]
    pub sort_by: StorageSortField,
}

/// Single attributed storage item compatible with the File Manager item model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageItemEntry {
    /// Canonical prefixed ID (`file:...`, `traj:...`, `blob:...`, `db:...`, `model:...`).
    pub id: String,
    /// Storage category.
    pub category: StorageResourceCategory,
    /// Display title (filename, conversation title, attachment name, DB name, or model name).
    pub title: String,
    /// Path, conversation breakdown (`"38 msgs • uncompressed"`), or MIME/reference count.
    pub subtitle_or_path: String,
    /// Total disk or database byte footprint.
    pub size_bytes: u64,
    /// Estimated bytes reclaimed if deleted or compacted/compressed.
    pub reclaimable_bytes: u64,
    /// Creation timestamp in Unix milliseconds.
    pub created_at_ms: u64,
    /// Last modification timestamp in Unix milliseconds.
    pub modified_at_ms: u64,
    /// Age in whole days relative to the scan timestamp.
    pub age_days: u32,
    /// Whether this item is pinned (`ConversationSummary::pinned`) or a system database.
    pub is_pinned_or_protected: bool,
    /// Whether this item is an unreferenced attachment blob (`ref_count == 0`).
    pub is_orphaned: bool,
    /// Whether this item supports non-destructive in-place compression/compaction (`FLMZ` or `redb` compact).
    pub can_compress: bool,
    /// Whether this item can be deleted outright.
    pub can_delete: bool,
}

/// Complete Rust-computed storage breakdown across all app subsystems.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageBreakdownReport {
    /// Wall-clock timestamp (Unix ms) when this breakdown was computed.
    pub scanned_at_ms: u64,
    /// Total bytes across all categories (before filtering).
    pub total_bytes: u64,
    /// Total reclaimable bytes across all categories (orphans + compression savings + DB slack).
    pub total_reclaimable_bytes: u64,
    /// Total bytes in workspace files.
    pub workspace_files_bytes: u64,
    /// Total bytes in conversation trajectories (`TABLE_SNAPSHOTS` + `TABLE_EVENTS` + `TABLE_CHECKPOINTS`).
    pub trajectories_bytes: u64,
    /// Total bytes in content-addressed media attachments (`AttachmentStore`).
    pub media_attachments_bytes: u64,
    /// Total physical bytes of embedded `.redb` databases (excluding already-attributed trajectory payload bytes to avoid double counting in totals, while reported in `databases_bytes`).
    pub databases_bytes: u64,
    /// Total bytes in local model cache (`models_dir`).
    pub models_bytes: u64,
    /// Total bytes occupied by orphaned (`0`-reference) media attachment blobs.
    pub orphaned_attachments_bytes: u64,
    /// Total bytes occupied by items modified more than 30 days ago.
    pub older_than_30d_bytes: u64,
    /// Filtered and sorted list of individual storage items.
    pub items: Vec<StorageItemEntry>,
}

/// Request payload for [`ChatApp::clean_storage_items`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageCleanupRequest {
    /// Specific item IDs (`file:...`, `traj:...`, `blob:...`, `db:...`, `model:...`) selected by the user.
    #[serde(default)]
    pub item_ids: Vec<String>,
    /// When `true`, selected trajectories are compressed (`FLMZ` + payload truncation) instead of deleted.
    #[serde(default)]
    pub compress_trajectories_instead_of_delete: bool,
    /// Optional bulk rule: clear/compress items older than `N` days matching `bulk_categories` and `bulk_min_size_bytes`.
    #[serde(default)]
    pub bulk_older_than_days: Option<u32>,
    /// Minimum byte size for the bulk age cleanup rule (`0` matches all sizes).
    #[serde(default)]
    pub bulk_min_size_bytes: u64,
    /// Categories targeted by the bulk cleanup rule.
    #[serde(default)]
    pub bulk_categories: Vec<StorageResourceCategory>,
    /// When `true`, garbage-collects all unreferenced media blobs (`ref_count == 0`).
    #[serde(default)]
    pub prune_orphaned_blobs: bool,
    /// When `true`, compresses all uncompressed trajectories (`FLMZ`) and compacts `trajectories.redb`.
    #[serde(default)]
    pub compact_databases: bool,
}

/// Structured receipt returned after executing [`ChatApp::clean_storage_items`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageCleanupReceipt {
    /// Total bytes reclaimed across files, trajectories, attachment blobs, and database compaction.
    pub reclaimed_bytes: u64,
    /// Number of workspace files deleted.
    pub deleted_files: usize,
    /// Number of conversations permanently deleted.
    pub deleted_trajectories: usize,
    /// Number of conversations compressed in-place (`FLMZ`).
    pub compressed_trajectories: usize,
    /// Number of media attachment blobs deleted.
    pub deleted_blobs: usize,
    /// Number of cached model files deleted.
    pub deleted_models: usize,
    /// Number of databases compacted.
    pub compacted_databases: usize,
    /// Updated storage breakdown immediately following cleanup.
    pub updated_report: StorageBreakdownReport,
}

fn now_unix_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(dur) => match u64::try_from(dur.as_millis()) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::warn!(error = %err, "SystemTime milliseconds overflowed u64");
                u64::MAX
            }
        },
        Err(err) => {
            tracing::warn!(error = %err, "SystemTime is before UNIX_EPOCH");
            0
        }
    }
}

fn compute_age_days(now_ms: u64, modified_ms: u64) -> u32 {
    if modified_ms == 0 || now_ms <= modified_ms {
        return 0;
    }
    let delta_days = (now_ms - modified_ms).div_euclid(MS_PER_DAY);
    match u32::try_from(delta_days) {
        Ok(d) => d,
        Err(err) => {
            tracing::debug!(error = %err, delta_days, "Age in days exceeded u32::MAX");
            u32::MAX
        }
    }
}

fn walk_native_dir_files(
    base_dir: &Path,
    rel_prefix: &str,
    out: &mut Vec<(String, String, u64, u64)>,
) {
    let entries = match std::fs::read_dir(base_dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(path = %base_dir.display(), error = %err, "Skipping unreadable directory during storage scan");
            return;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read directory entry during storage scan");
                continue;
            }
        };
        let file_type = match entry.file_type() {
            Ok(ft) => ft,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to inspect file_type during storage scan");
                continue;
            }
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let rel_path = if rel_prefix.is_empty() {
            name.clone()
        } else {
            format!("{rel_prefix}/{name}")
        };
        if file_type.is_dir() {
            walk_native_dir_files(&entry.path(), &rel_path, out);
        } else if file_type.is_file() {
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(err) => {
                    let entry_path = entry.path();
                    tracing::debug!(path = %entry_path.display(), error = %err, "Failed to stat file during storage scan");
                    continue;
                }
            };
            let modified_ms = match meta.modified() {
                Ok(t) => match t.duration_since(UNIX_EPOCH) {
                    Ok(d) => match u64::try_from(d.as_millis()) {
                        Ok(ms) => ms,
                        Err(err) => {
                            tracing::debug!(error = %err, "File mtime overflowed u64");
                            u64::MAX
                        }
                    },
                    Err(err) => {
                        tracing::debug!(error = %err, "File mtime before UNIX_EPOCH");
                        1
                    }
                },
                Err(err) => {
                    tracing::debug!(error = %err, "Filesystem does not support mtime");
                    1
                }
            };
            out.push((name, rel_path, meta.len(), modified_ms));
        }
    }
}

mod storage_analyzer_tail;
