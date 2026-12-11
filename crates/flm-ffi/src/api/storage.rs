#![forbid(unsafe_code)]
//! FFI boundary for the Storage & Space Analyzer Workbench (`L113.A.1`, `L139.A.4`).
//!
//! Exposes [`scan_storage`], [`clean_storage_items`], [`prune_orphaned_storage`],
//! [`prune_cold_prefix_caches`], and [`compact_jujutsu_stores`] backed by
//! [`flm_chat::ChatApp::inspect_storage_breakdown`] and [`flm_chat::ChatApp::clean_storage_items`].

pub use flm_chat::{
    StorageBreakdownReport, StorageCleanupReceipt, StorageCleanupRequest, StorageItemEntry,
    StorageQueryFilter, StorageResourceCategory, StorageSortField,
};
use serde::{Deserialize, Serialize};

use crate::state::{get_app, run_boundary_async};

/// Alias for [`StorageResourceCategory`] exposed across the FFI boundary (`L139.A.4`).
pub type StorageCategory = StorageResourceCategory;

/// Per-category byte and item count summary (`L139.A.4`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageCategoryBreakdown {
    /// Storage category.
    pub category: StorageResourceCategory,
    /// Total attributed bytes in this category.
    pub total_bytes: u64,
    /// Estimated reclaimable bytes in this category.
    pub reclaimable_bytes: u64,
    /// Number of items in this category.
    pub item_count: usize,
}

/// Explicit storage cleanup action dispatched across the FFI boundary (`L139.A.4`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StorageCleanupAction {
    /// Delete a specific storage item by its canonical prefixed ID.
    DeleteItem {
        /// Canonical item ID (`file:...`, `traj:...`, `blob:...`, `model:...`).
        item_id: String,
    },
    /// Delete an orphaned CAS blob or `.part`/`.tmp` artifact.
    DeleteOrphanedBlob {
        /// Item ID or filesystem path.
        path: String,
    },
    /// Delete a cold `.flmprefix` prefix cache snapshot.
    DeletePrefixCache {
        /// Item ID or filesystem path.
        path: String,
    },
    /// Compact a Jujutsu `.jj/repo/op_store` & `store` repository.
    CompactJujutsuOpLog {
        /// Workspace root directory path.
        workspace_root: String,
    },
    /// Compress a conversation trajectory (`FLMZ`) and compact embedded `redb` tables.
    CompressTrajectory {
        /// Conversation or trajectory item identifier.
        #[serde(default)]
        conversation_id: String,
    },
    /// Delete a cached model checkpoint archive.
    DeleteModelArchive {
        /// Model item ID or filesystem path.
        path: String,
    },
    /// Compact embedded `redb` databases and compress eligible trajectories.
    CompactDatabases,
}

/// Scans itemized disk storage across all [`StorageResourceCategory`] buckets (`L139.A.4`).
///
/// # Errors
/// Returns an error string if the application is uninitialized or storage scanning fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn scan_storage(
    _workspace_roots: Vec<String>,
    _free_disk_bytes: Option<u64>,
) -> Result<StorageBreakdownReport, String> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let filter = StorageQueryFilter::default();
        let res = app.inspect_storage_breakdown(&filter).await;
        drop(app);
        res
    })
    .await
    .map_err(|err| err.to_string())
}

/// Executes explicit [`StorageCleanupAction`] operations (`L139.A.4`).
///
/// # Errors
/// Returns an error string if the application is uninitialized or any cleanup operation fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn clean_storage_items(
    actions: Vec<StorageCleanupAction>,
) -> Result<StorageCleanupReceipt, String> {
    let mut request = StorageCleanupRequest::default();
    for action in actions {
        match action {
            StorageCleanupAction::DeleteItem { item_id } => {
                request.item_ids.push(item_id);
            }
            StorageCleanupAction::DeleteOrphanedBlob { path }
            | StorageCleanupAction::DeletePrefixCache { path }
            | StorageCleanupAction::DeleteModelArchive { path } => {
                if !path.is_empty() {
                    let canonical_path = if !path.starts_with("model:")
                        && !path.starts_with("file:")
                        && !path.starts_with("blob:")
                        && !path.starts_with("traj:")
                        && !path.starts_with("prefix:")
                    {
                        format!("model:{path}")
                    } else {
                        path
                    };
                    request.item_ids.push(canonical_path);
                } else {
                    request.prune_orphaned_blobs = true;
                }
            }
            StorageCleanupAction::CompactJujutsuOpLog { workspace_root } => {
                if !workspace_root.is_empty() {
                    request.compact_databases = true;
                }
            }
            StorageCleanupAction::CompressTrajectory { conversation_id } => {
                request.compress_trajectories_instead_of_delete = true;
                if !conversation_id.is_empty() {
                    request.item_ids.push(conversation_id);
                } else {
                    request.compact_databases = true;
                }
            }
            StorageCleanupAction::CompactDatabases => {
                request.compact_databases = true;
            }
        }
    }
    run_boundary_async(|| async move {
        let app = get_app()?;
        let res = app.clean_storage_items(request).await;
        drop(app);
        res
    })
    .await
    .map_err(|err| err.to_string())
}

/// Prunes all orphaned `.part`/`.tmp` downloads and unreferenced CAS blobs (`L139.A.4`).
///
/// # Errors
/// Returns an error string if the application is uninitialized or orphan pruning fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn prune_orphaned_storage(
    workspace_roots: Vec<String>,
) -> Result<StorageCleanupReceipt, String> {
    let report = scan_storage(workspace_roots, None).await?;
    let mut actions: Vec<StorageCleanupAction> = report
        .items
        .into_iter()
        .filter(|item| item.is_orphaned)
        .map(|item| StorageCleanupAction::DeleteOrphanedBlob { path: item.id })
        .collect();
    if actions.is_empty() {
        actions.push(StorageCleanupAction::DeleteOrphanedBlob {
            path: String::new(),
        });
    }
    clean_storage_items(actions).await
}

/// Prunes cold `.flmprefix` prefix cache snapshots (`L139.A.4`).
///
/// # Errors
/// Returns an error string if the application is uninitialized or prefix cache pruning fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn prune_cold_prefix_caches(
    workspace_roots: Vec<String>,
) -> Result<StorageCleanupReceipt, String> {
    let report = scan_storage(workspace_roots, None).await?;
    let actions: Vec<StorageCleanupAction> = report
        .items
        .into_iter()
        .filter(|item| {
            item.category == StorageResourceCategory::ModelCache
                && item.subtitle_or_path.ends_with(".flmprefix")
        })
        .map(|item| StorageCleanupAction::DeletePrefixCache { path: item.id })
        .collect();
    clean_storage_items(actions).await
}

/// Compacts all discovered Jujutsu `.jj/repo/op_store` & `store` repositories (`L139.A.4`).
///
/// # Errors
/// Returns an error string if the application is uninitialized or Jujutsu compaction fails.
#[flutter_rust_bridge::frb(ignore)]
pub async fn compact_jujutsu_stores(
    workspace_roots: Vec<String>,
) -> Result<StorageCleanupReceipt, String> {
    let mut actions: Vec<StorageCleanupAction> = workspace_roots
        .into_iter()
        .filter(|root| !root.trim().is_empty())
        .map(|workspace_root| StorageCleanupAction::CompactJujutsuOpLog { workspace_root })
        .collect();
    if actions.is_empty() {
        actions.push(StorageCleanupAction::CompactDatabases);
    }
    clean_storage_items(actions).await
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum StorageRpcRequest {
    ScanStorage {
        #[serde(default)]
        workspace_roots: Vec<String>,
        free_disk_bytes: Option<u64>,
    },
    CleanStorageItems {
        #[serde(default)]
        actions: Vec<StorageCleanupAction>,
    },
    PruneOrphanedStorage {
        #[serde(default)]
        workspace_roots: Vec<String>,
    },
    PruneColdPrefixCaches {
        #[serde(default)]
        workspace_roots: Vec<String>,
    },
    CompactJujutsuStores {
        #[serde(default)]
        workspace_roots: Vec<String>,
    },
}

/// Dispatches a JSON-encoded storage analyzer request and returns the serialized JSON response (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the JSON payload is invalid or the storage operation fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn handle_storage_rpc_json(payload: &str) -> Result<String, String> {
    let req: StorageRpcRequest =
        serde_json::from_str(payload).map_err(|e| format!("Invalid storage JSON payload: {e}"))?;
    match req {
        StorageRpcRequest::ScanStorage {
            workspace_roots,
            free_disk_bytes,
        } => crate::domain_ffi::run_domain_rpc_async(async move {
            let breakdown = scan_storage(workspace_roots, free_disk_bytes).await?;
            serde_json::to_string(&breakdown).map_err(|e| e.to_string())
        }),
        StorageRpcRequest::CleanStorageItems { actions } => {
            crate::domain_ffi::run_domain_rpc_async(async move {
                let res = clean_storage_items(actions).await?;
                serde_json::to_string(&res).map_err(|e| e.to_string())
            })
        }
        StorageRpcRequest::PruneOrphanedStorage { workspace_roots } => {
            crate::domain_ffi::run_domain_rpc_async(async move {
                let res = prune_orphaned_storage(workspace_roots).await?;
                serde_json::to_string(&res).map_err(|e| e.to_string())
            })
        }
        StorageRpcRequest::PruneColdPrefixCaches { workspace_roots } => {
            crate::domain_ffi::run_domain_rpc_async(async move {
                let res = prune_cold_prefix_caches(workspace_roots).await?;
                serde_json::to_string(&res).map_err(|e| e.to_string())
            })
        }
        StorageRpcRequest::CompactJujutsuStores { workspace_roots } => {
            crate::domain_ffi::run_domain_rpc_async(async move {
                let res = compact_jujutsu_stores(workspace_roots).await?;
                serde_json::to_string(&res).map_err(|e| e.to_string())
            })
        }
    }
}
