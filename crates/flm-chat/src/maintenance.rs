//! Scalable trajectory compression, artifact version/payload cleanup, and batched retention pruning.
//!
//! Designed to scale to 100,000+ conversations and multi-megabyte trajectories with $O(1)$
//! active [`ConversationTree`] memory residency, bounded B-tree range deletions, and transparent
//! `FLMZ` (`miniz_oxide` zlib) binary snapshot envelopes.

use std::collections::HashSet;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use flm_agent::ContentPart;
use flm_config::{ArtifactCleanupPolicy, SessionConfig, TrajectoryCompressionMode};
use miniz_oxide::{deflate::compress_to_vec_zlib, inflate::decompress_to_vec_zlib_with_limit};
#[cfg(not(target_arch = "wasm32"))]
use redb::ReadableTable as _;
use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
use tokio::io::AsyncWriteExt;

#[cfg(not(target_arch = "wasm32"))]
use crate::redb_store::{
    KEY_SESSION_STATE_CURRENT, META_INDEX_KEY, RedbTrajectoryStore, TABLE_BOOKMARKS,
    TABLE_CHECKPOINTS, TABLE_EVENTS, TABLE_META, TABLE_SESSION_STATE, TABLE_SNAPSHOTS,
    remove_bookmarks_of, remove_checkpoints_of, remove_events_of, store_error,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::session_state::SessionState;
#[cfg(not(target_arch = "wasm32"))]
use crate::studio_features::BookmarkEntry;
use crate::{
    error::ChatError,
    store::ConversationStore,
    tree::ConversationTree,
    types::{ConversationId, ConversationSummary, MessageId},
};

/// 4-byte magic prefix identifying a zlib-compressed snapshot envelope (`"FLMZ"`).
pub const FLMZ_MAGIC_HEADER: &[u8; 4] = b"FLMZ";

/// Total byte length of the `FLMZ` envelope header (`4` magic bytes + `4` LE `u32` uncompressed length bytes).
pub const FLMZ_HEADER_LEN: usize = 8;

/// Default zlib compression level (`6` — balanced high compression ratio and fast encode speed).
pub const DEFAULT_ZLIB_COMPRESSION_LEVEL: u8 = 6;

/// Minimum serialized JSON byte size before `FLMZ` compression is applied.
pub const MIN_SNAPSHOT_COMPRESSION_BYTES: usize = 256;

/// Maximum allowed decompressed snapshot byte size (`256 MiB`) to guard against corrupted length headers.
pub const MAX_DECOMPRESSED_SNAPSHOT_BYTES: usize = 256 * 1024 * 1024;

/// Number of most recent messages on the active cursor lineage preserved untouched during `Aggressive` compression.
pub const PRESERVED_RECENT_MESSAGES_ON_COMPRESS: usize = 6;

/// Maximum byte length for historical tool outputs and reasoning traces under `Aggressive` compression (`4 KiB`).
pub const MAX_COMPRESSED_TOOL_PAYLOAD_BYTES: usize = 4_096;

/// Seconds in a 24-hour day.
pub const SECS_PER_DAY: u64 = 86_400;

/// Upper bound suffix for string-keyed tuple ranges `(conv_id, sub_key)` in `redb`.
pub const MAX_STR_KEY_SUFFIX: &str = "\u{10ffff}\u{10ffff}\u{10ffff}\u{10ffff}";

/// Atomically writes `content` to `target` via a temporary file, `fsync` (`sync_all`), and atomic `rename` (`L80.F.6`).
///
/// # Errors
/// Returns [`ChatError`] if creating the parent directory, writing/syncing the temp file, or renaming fails.
#[cfg(not(target_arch = "wasm32"))]
pub async fn atomic_write_file(target: &Path, content: &[u8]) -> Result<(), ChatError> {
    if let Some(parent) = target.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    let target_name = if let Some(name) = target.file_name().and_then(|s| s.to_str()) {
        name
    } else {
        tracing::warn!(
            target = %target.display(),
            "target path has no valid unicode filename; using 'file'"
        );
        "file"
    };
    let temp_filename = format!("{target_name}.tmp.{}", uuid::Uuid::new_v4());
    let temp_path = if let Some(parent) = target.parent() {
        parent.join(temp_filename)
    } else {
        PathBuf::from(temp_filename)
    };

    {
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .await?;
        file.write_all(content).await?;
        file.sync_all().await?;
    }

    tokio::fs::rename(&temp_path, target).await?;
    Ok(())
}

/// Returns `true` if `bytes` begins with the [`FLMZ_MAGIC_HEADER`] compressed envelope prefix.
#[must_use]
pub fn is_flmz_compressed(bytes: &[u8]) -> bool {
    bytes.len() >= FLMZ_HEADER_LEN && bytes.starts_with(FLMZ_MAGIC_HEADER)
}

/// Compresses `raw_json` into an `FLMZ` binary envelope (`[b"FLMZ", u32_le_uncompressed_len, zlib_stream...]`).
///
/// If `raw_json` is smaller than [`MIN_SNAPSHOT_COMPRESSION_BYTES`] or if compression does not
/// reduce the payload size, returns `raw_json.to_vec` unchanged so tiny records pay zero overhead.
#[must_use]
pub fn compress_flmz(raw_json: &[u8]) -> Vec<u8> {
    if is_flmz_compressed(raw_json) || raw_json.len() < MIN_SNAPSHOT_COMPRESSION_BYTES {
        return raw_json.to_vec();
    }
    let Ok(uncompressed_len_u32) = u32::try_from(raw_json.len()) else {
        return raw_json.to_vec();
    };
    let compressed = compress_to_vec_zlib(raw_json, DEFAULT_ZLIB_COMPRESSION_LEVEL);
    let envelope_len = FLMZ_HEADER_LEN.saturating_add(compressed.len());
    if envelope_len >= raw_json.len() {
        return raw_json.to_vec();
    }
    let mut out = Vec::with_capacity(envelope_len);
    out.extend_from_slice(FLMZ_MAGIC_HEADER);
    out.extend_from_slice(&uncompressed_len_u32.to_le_bytes());
    out.extend_from_slice(&compressed);
    out
}

/// Transparently decompresses an `FLMZ` envelope if `bytes` starts with [`FLMZ_MAGIC_HEADER`],
/// or returns `bytes.to_vec` unchanged if `bytes` is raw uncompressed JSON.
///
/// # Errors
/// Returns [`ChatError::Store`] if the `FLMZ` header or zlib stream is truncated or corrupt.
pub fn decompress_flmz_if_present(bytes: &[u8]) -> Result<Vec<u8>, ChatError> {
    if !bytes.starts_with(FLMZ_MAGIC_HEADER) {
        return Ok(bytes.to_vec());
    }
    let (Some(header_len_slice), Some(payload_bytes)) =
        (bytes.get(4..FLMZ_HEADER_LEN), bytes.get(FLMZ_HEADER_LEN..))
    else {
        return Err(ChatError::Store {
            details: "truncated FLMZ compressed snapshot header".to_owned(),
        });
    };
    let mut len_bytes = [0u8; 4];
    len_bytes.copy_from_slice(header_len_slice);
    let expected_len =
        usize::try_from(u32::from_le_bytes(len_bytes)).map_err(|err| ChatError::Store {
            details: format!("FLMZ uncompressed length overflows usize: {err}"),
        })?;
    if expected_len > MAX_DECOMPRESSED_SNAPSHOT_BYTES {
        return Err(ChatError::Store {
            details: format!(
                "FLMZ uncompressed length {expected_len} exceeds safety limit {MAX_DECOMPRESSED_SNAPSHOT_BYTES}"
            ),
        });
    }
    let max_limit = expected_len.max(1);
    let decompressed =
        decompress_to_vec_zlib_with_limit(payload_bytes, max_limit).map_err(|err| {
            ChatError::Store {
                details: format!("FLMZ zlib decompression failed: {err}"),
            }
        })?;
    if decompressed.len() != expected_len {
        return Err(ChatError::Store {
            details: format!(
                "FLMZ decompressed byte length mismatch: expected {expected_len}, got {}",
                decompressed.len()
            ),
        });
    }
    Ok(decompressed)
}

/// Statistics returned from structurally compacting a single [`ConversationTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TreeCompactionStats {
    /// Inactive dead-end branch nodes removed during `Aggressive` compression.
    pub pruned_branch_nodes: usize,
    /// Bulky historical tool output or reasoning payloads truncated during `Aggressive` compression.
    pub truncated_payloads: usize,
    /// Rich artifacts completely removed via `ArtifactCleanupPolicy::RemoveOldArtifacts`.
    pub removed_artifacts: usize,
    /// Intermediate artifact versions removed via `ArtifactCleanupPolicy::PruneOldVersions`.
    pub pruned_artifact_versions: usize,
    /// Total in-memory UTF-8 content bytes reclaimed from artifacts, branches, and payloads.
    pub reclaimed_bytes: u64,
}

/// Summary report of a trajectory store maintenance run (`compress`, `retention`, `artifact cleanup`, `attachment GC`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MaintenanceReport {
    /// Total conversations inspected in the store index.
    pub scanned_conversations: usize,
    /// Conversations completely removed due to `retention_days` or `max_retained_conversations`.
    pub removed_conversations: usize,
    /// Conversations exempted from complete removal because they hold active bookmarks.
    pub preserved_bookmarked_conversations: usize,
    /// Older conversations compressed (`CompactDeltasAndZlib` or `Aggressive`).
    pub compressed_conversations: usize,
    /// Conversations skipped in $O(1)$ because their snapshot is already compressed with 0 pending events.
    pub already_compressed_conversations: usize,
    /// Append-only event records collapsed and deleted during compression or retention.
    pub pruned_event_records: usize,
    /// Inactive branch nodes removed during `Aggressive` compression.
    pub pruned_branch_nodes: usize,
    /// Bulky tool/reasoning payloads truncated during `Aggressive` compression.
    pub truncated_payloads: usize,
    /// Rich artifacts completely removed from older conversations.
    pub removed_artifacts: usize,
    /// Intermediate artifact versions pruned from older conversations.
    pub pruned_artifact_versions: usize,
    /// Orphaned content-addressed attachment blobs deleted by streaming GC.
    pub deleted_attachment_blobs: usize,
    /// Total bytes reclaimed across compressed snapshots, collapsed event logs, artifacts, and attachment blobs.
    pub reclaimed_bytes: u64,
    /// Number of bounded batch transactions committed.
    pub batch_commits: usize,
}

/// Truncates a UTF-8 string cleanly around the middle if its byte length exceeds `max_bytes`.
#[must_use]
pub fn truncate_historical_payload(text: &str, max_bytes: usize) -> (String, u64) {
    if text.len() <= max_bytes {
        return (text.to_owned(), 0);
    }
    let half = max_bytes >> 2;
    let mut head_end = half.min(text.len());
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(half);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if head_end >= tail_start {
        return (text.to_owned(), 0);
    }
    let elided = tail_start.saturating_sub(head_end);
    let compacted = format!(
        "{}\n...[compressed older trajectory payload: {elided} bytes elided]...\n{}",
        &text[..head_end],
        &text[tail_start..]
    );
    if compacted.len() >= text.len() {
        return (text.to_owned(), 0);
    }
    let saved = match u64::try_from(text.len().saturating_sub(compacted.len())).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    (compacted, saved)
}

/// Structurally compacts a [`ConversationTree`] according to `compression_mode`, `artifact_cleanup_policy`,
/// and `max_artifact_versions`.
///
/// Preserves 100% of active cursor lineage messages, named branches, and bookmarked message nodes.
pub fn compact_conversation_tree<S: ::std::hash::BuildHasher>(
    tree: &mut ConversationTree,
    compression_mode: TrajectoryCompressionMode,
    artifact_cleanup_policy: ArtifactCleanupPolicy,
    remove_all_artifacts_now: bool,
    max_artifact_versions: usize,
    bookmarked_message_ids: &HashSet<String, S>,
) -> TreeCompactionStats {
    let mut stats = TreeCompactionStats::default();
    compact_tree_artifacts(
        tree,
        compression_mode,
        artifact_cleanup_policy,
        remove_all_artifacts_now,
        max_artifact_versions,
        &mut stats,
    );

    if !compression_mode.is_aggressive() {
        return stats;
    }

    let active_lineage: Vec<MessageId> = tree
        .active_messages()
        .iter()
        .map(|n| n.id.clone())
        .collect();
    prune_inactive_tree_branches(tree, &active_lineage, bookmarked_message_ids, &mut stats);
    truncate_older_turn_payloads(tree, &active_lineage, bookmarked_message_ids, &mut stats);
    stats
}

fn compact_tree_artifacts(
    tree: &mut ConversationTree,
    compression_mode: TrajectoryCompressionMode,
    artifact_cleanup_policy: ArtifactCleanupPolicy,
    remove_all_artifacts_now: bool,
    max_artifact_versions: usize,
    stats: &mut TreeCompactionStats,
) {
    if (remove_all_artifacts_now
        && !matches!(artifact_cleanup_policy, ArtifactCleanupPolicy::KeepAll))
        || artifact_cleanup_policy.removes_all_artifacts()
    {
        let count = tree.artifacts.len();
        if count > 0 {
            let freed = tree.artifacts.total_content_bytes();
            tree.artifacts.clear();
            stats.removed_artifacts = count;
            stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(freed);
        }
    } else if artifact_cleanup_policy.prunes_versions()
        || (compression_mode.is_enabled()
            && !matches!(artifact_cleanup_policy, ArtifactCleanupPolicy::KeepAll))
    {
        let (pruned_vers, freed) = tree
            .artifacts
            .prune_old_versions(max_artifact_versions.max(1));
        stats.pruned_artifact_versions = pruned_vers;
        stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(freed);
    }
}

fn prune_inactive_tree_branches<S: ::std::hash::BuildHasher>(
    tree: &mut ConversationTree,
    active_lineage: &[MessageId],
    bookmarked_message_ids: &HashSet<String, S>,
    stats: &mut TreeCompactionStats,
) {
    let mut keep_ids: HashSet<MessageId> = active_lineage.iter().cloned().collect();
    let mut seed_ids: Vec<MessageId> = tree
        .named_branches
        .values()
        .filter_map(|(_, maybe_cursor)| maybe_cursor.clone())
        .collect();
    for bm_id in bookmarked_message_ids {
        seed_ids.push(MessageId::new(bm_id.clone()));
    }
    for seed in seed_ids {
        let mut curr = Some(seed);
        let mut visited = 0usize;
        while let Some(id) = curr {
            if !keep_ids.insert(id.clone()) || visited > tree.nodes.len() {
                break;
            }
            visited = visited.saturating_add(1);
            curr = tree.nodes.get(&id).and_then(|n| n.parent.clone());
        }
    }

    if keep_ids.is_empty() || keep_ids.len() >= tree.nodes.len() {
        return;
    }
    let mut removed_nodes = 0usize;
    let mut freed_node_bytes = 0u64;
    tree.nodes.retain(|id, node| {
        if keep_ids.contains(id) {
            true
        } else {
            removed_nodes = removed_nodes.saturating_add(1);
            let approx_bytes = node
                .message
                .content
                .iter()
                .map(|part| match part {
                    ContentPart::Text(s) | ContentPart::Reasoning(s) => s.len(),
                    ContentPart::ToolResult { output, .. } => output.len(),
                    ContentPart::ToolCall { arguments, .. } => arguments.len(),
                })
                .sum::<usize>();
            freed_node_bytes =
                freed_node_bytes.saturating_add(match u64::try_from(approx_bytes).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
            false
        }
    });
    for node in tree.nodes.values_mut() {
        node.children.retain(|child_id| keep_ids.contains(child_id));
    }
    stats.pruned_branch_nodes = removed_nodes;
    stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(freed_node_bytes);
}

fn truncate_older_turn_payloads<S: ::std::hash::BuildHasher>(
    tree: &mut ConversationTree,
    active_lineage: &[MessageId],
    bookmarked_message_ids: &HashSet<String, S>,
    stats: &mut TreeCompactionStats,
) {
    let preserve_tail_start = active_lineage
        .len()
        .saturating_sub(PRESERVED_RECENT_MESSAGES_ON_COMPRESS);
    let recent_ids: HashSet<MessageId> = active_lineage
        .get(preserve_tail_start..)
        .into_iter()
        .flatten()
        .cloned()
        .collect();

    for (id, node) in &mut tree.nodes {
        if recent_ids.contains(id) || bookmarked_message_ids.contains(id.as_str()) {
            continue;
        }
        for part in &mut node.message.content {
            match part {
                ContentPart::ToolResult { output, .. }
                    if output.len() > MAX_COMPRESSED_TOOL_PAYLOAD_BYTES =>
                {
                    let (compacted, saved) =
                        truncate_historical_payload(output, MAX_COMPRESSED_TOOL_PAYLOAD_BYTES);
                    if saved > 0 {
                        *output = compacted;
                        stats.truncated_payloads = stats.truncated_payloads.saturating_add(1);
                        stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(saved);
                    }
                }
                ContentPart::Reasoning(reasoning)
                    if reasoning.len() > MAX_COMPRESSED_TOOL_PAYLOAD_BYTES =>
                {
                    let (compacted, saved) =
                        truncate_historical_payload(reasoning, MAX_COMPRESSED_TOOL_PAYLOAD_BYTES);
                    if saved > 0 {
                        *reasoning = compacted;
                        stats.truncated_payloads = stats.truncated_payloads.saturating_add(1);
                        stats.reclaimed_bytes = stats.reclaimed_bytes.saturating_add(saved);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Partition plan produced from scanning only the lightweight [`ConversationSummary`] index.
#[derive(Debug, Clone, Default)]
pub struct MaintenancePlan {
    /// Conversations to delete completely (`retention_days` or `max_retained_conversations`).
    pub to_remove: Vec<ConversationId>,
    /// Conversations exempted from deletion due to active bookmarks.
    pub preserved_bookmarked: usize,
    /// Surviving summary list after removals.
    pub surviving_summaries: Vec<ConversationSummary>,
    /// Conversations eligible for compression or artifact cleanup (`(id, should_compress, should_remove_artifacts)`).
    pub to_compact: Vec<(ConversationId, bool, bool)>,
}

/// Builds a [`MaintenancePlan`] in $O(N \log N)$ over lightweight [`ConversationSummary`] records
/// without loading any [`ConversationTree`] into memory.
#[must_use]
pub fn build_maintenance_plan<S1: ::std::hash::BuildHasher, S2: ::std::hash::BuildHasher>(
    summaries: Vec<ConversationSummary>,
    config: &SessionConfig,
    now_secs: u64,
    protected_active_ids: &HashSet<ConversationId, S1>,
    bookmarked_conv_ids: &HashSet<ConversationId, S2>,
) -> MaintenancePlan {
    let retention_cutoff = (config.retention_days > 0).then(|| {
        now_secs.saturating_sub(u64::from(config.retention_days).saturating_mul(SECS_PER_DAY))
    });
    let compress_cutoff = (config.compress_after_days > 0 && config.compression_mode.is_enabled())
        .then(|| {
            now_secs
                .saturating_sub(u64::from(config.compress_after_days).saturating_mul(SECS_PER_DAY))
        });

    let effective_artifact_days = if config.artifact_cleanup_policy.removes_all_artifacts() {
        if config.artifact_retention_days > 0 {
            config.artifact_retention_days
        } else {
            config.compress_after_days
        }
    } else {
        0
    };
    let artifact_remove_cutoff = (effective_artifact_days > 0).then(|| {
        now_secs.saturating_sub(u64::from(effective_artifact_days).saturating_mul(SECS_PER_DAY))
    });

    let version_prune_days = if config.artifact_cleanup_policy.prunes_versions() {
        if config.artifact_retention_days > 0 {
            config.artifact_retention_days
        } else {
            config.compress_after_days
        }
    } else {
        0
    };
    let version_prune_cutoff = (version_prune_days > 0).then(|| {
        now_secs.saturating_sub(u64::from(version_prune_days).saturating_mul(SECS_PER_DAY))
    });

    let (candidates, to_remove, preserved_bookmarked) = filter_retained_candidates(
        summaries,
        config,
        retention_cutoff,
        protected_active_ids,
        bookmarked_conv_ids,
    );

    let mut to_compact = Vec::new();
    for summary in &candidates {
        if protected_active_ids.contains(&summary.id) {
            continue;
        }
        let should_compress = compress_cutoff.is_some_and(|cutoff| summary.updated_at < cutoff);
        let should_remove_artifacts =
            artifact_remove_cutoff.is_some_and(|cutoff| summary.updated_at < cutoff);
        let should_prune_artifact_versions = config.artifact_cleanup_policy.prunes_versions()
            && version_prune_cutoff.is_some_and(|cutoff| summary.updated_at < cutoff);
        if should_compress || should_remove_artifacts || should_prune_artifact_versions {
            to_compact.push((summary.id.clone(), should_compress, should_remove_artifacts));
        }
    }

    MaintenancePlan {
        to_remove,
        preserved_bookmarked,
        surviving_summaries: candidates,
        to_compact,
    }
}

fn filter_retained_candidates<S1: ::std::hash::BuildHasher, S2: ::std::hash::BuildHasher>(
    summaries: Vec<ConversationSummary>,
    config: &SessionConfig,
    retention_cutoff: Option<u64>,
    protected_active_ids: &HashSet<ConversationId, S1>,
    bookmarked_conv_ids: &HashSet<ConversationId, S2>,
) -> (Vec<ConversationSummary>, Vec<ConversationId>, usize) {
    let mut to_remove = Vec::new();
    let mut preserved_bookmarked = 0usize;
    let mut candidates = Vec::with_capacity(summaries.len());

    for summary in summaries {
        let is_protected = protected_active_ids.contains(&summary.id);
        let is_expired = retention_cutoff.is_some_and(|cutoff| summary.updated_at < cutoff);
        if is_expired && !is_protected {
            if config.preserve_bookmarked_conversations && bookmarked_conv_ids.contains(&summary.id)
            {
                preserved_bookmarked = preserved_bookmarked.saturating_add(1);
                candidates.push(summary);
            } else {
                to_remove.push(summary.id);
            }
        } else {
            candidates.push(summary);
        }
    }

    if config.max_retained_conversations > 0 {
        let max_cap = config.max_retained_conversations as usize;
        if candidates.len() > max_cap {
            candidates.sort_by_key(|b| std::cmp::Reverse(b.updated_at));
            let mut kept = Vec::with_capacity(max_cap);
            for summary in candidates {
                if kept.len() < max_cap || protected_active_ids.contains(&summary.id) {
                    kept.push(summary);
                } else if config.preserve_bookmarked_conversations
                    && bookmarked_conv_ids.contains(&summary.id)
                {
                    preserved_bookmarked = preserved_bookmarked.saturating_add(1);
                    kept.push(summary);
                } else {
                    to_remove.push(summary.id);
                }
            }
            candidates = kept;
        }
    }

    (candidates, to_remove, preserved_bookmarked)
}

/// Generic maintenance runner over any [`ConversationStore`], processing deletions and
/// compressions in bounded batches with $O(1)$ [`ConversationTree`] memory usage.
///
/// # Errors
/// Returns [`ChatError`] if store reads or writes fail.
pub async fn run_generic_store_maintenance<S: ConversationStore + ?Sized>(
    store: &S,
    config: &SessionConfig,
    now_secs: u64,
) -> Result<MaintenanceReport, ChatError> {
    let summaries = store.load_index().await?;
    let mut report = MaintenanceReport {
        scanned_conversations: summaries.len(),
        ..MaintenanceReport::default()
    };
    if summaries.is_empty() {
        return Ok(report);
    }

    let mut protected_ids = HashSet::new();
    match store.get_session_state().await {
        Ok(Some(session)) => {
            if let Some(in_flight) = &session.in_flight {
                protected_ids.insert(in_flight.conv_id.clone());
            }
        }
        Ok(None) => {}
        Err(err) => {
            tracing::debug!(error = %err, "failed reading session state during generic store maintenance");
        }
    }

    let plan = build_maintenance_plan(summaries, config, now_secs, &protected_ids, &HashSet::new());
    report.preserved_bookmarked_conversations = plan.preserved_bookmarked;

    let batch_size = config.maintenance_batch_size.max(1);
    for chunk in plan.to_remove.chunks(batch_size) {
        for conv_id in chunk {
            store.delete_conversation(conv_id).await?;
            report.removed_conversations = report.removed_conversations.saturating_add(1);
        }
        report.batch_commits = report.batch_commits.saturating_add(1);
    }

    for chunk in plan.to_compact.chunks(batch_size) {
        for (conv_id, should_compress, should_remove_artifacts) in chunk {
            compact_single_generic_conversation(
                store,
                config,
                conv_id,
                *should_compress,
                *should_remove_artifacts,
                &mut report,
            )
            .await?;
        }
        report.batch_commits = report.batch_commits.saturating_add(1);
    }

    Ok(report)
}

async fn compact_single_generic_conversation<S: ConversationStore + ?Sized>(
    store: &S,
    config: &SessionConfig,
    conv_id: &ConversationId,
    should_compress: bool,
    should_remove_artifacts: bool,
    report: &mut MaintenanceReport,
) -> Result<(), ChatError> {
    let Ok(mut tree) = store.materialize_conversation(conv_id).await else {
        return Ok(());
    };
    let events = match store.load_events(conv_id).await {
        Ok(evs) => evs,
        Err(err) => {
            tracing::debug!(conv = %conv_id, error = %err, "failed loading events during generic store maintenance");
            Vec::new()
        }
    };
    let before_json_len = serde_json::to_vec(&tree).map_or(0, |b| b.len());
    let mode = if should_compress {
        config.compression_mode
    } else {
        TrajectoryCompressionMode::Off
    };
    let stats = compact_conversation_tree(
        &mut tree,
        mode,
        config.artifact_cleanup_policy,
        should_remove_artifacts,
        usize::try_from(config.max_artifact_versions).unwrap_or(3),
        &HashSet::new(),
    );
    store.save_snapshot(conv_id, &tree).await?;
    if should_compress && !events.is_empty() {
        store.replace_events(conv_id, &[]).await?;
        report.pruned_event_records = report.pruned_event_records.saturating_add(events.len());
    }
    let after_compressed_len = serde_json::to_vec(&tree).map_or(0, |b| compress_flmz(&b).len());
    let saved_snapshot_bytes =
        match u64::try_from(before_json_len.saturating_sub(after_compressed_len)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };

    if should_compress {
        report.compressed_conversations = report.compressed_conversations.saturating_add(1);
    }
    report.pruned_branch_nodes = report
        .pruned_branch_nodes
        .saturating_add(stats.pruned_branch_nodes);
    report.truncated_payloads = report
        .truncated_payloads
        .saturating_add(stats.truncated_payloads);
    report.removed_artifacts = report
        .removed_artifacts
        .saturating_add(stats.removed_artifacts);
    report.pruned_artifact_versions = report
        .pruned_artifact_versions
        .saturating_add(stats.pruned_artifact_versions);
    report.reclaimed_bytes = report
        .reclaimed_bytes
        .saturating_add(stats.reclaimed_bytes.max(saved_snapshot_bytes));
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
mod maintenance_file;
#[cfg(not(target_arch = "wasm32"))]
mod maintenance_tail;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use maintenance_file::run_startup_maintenance;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{artifact::ArtifactKind, types::PresetId};

    #[test]
    fn keep_all_preserves_artifacts_when_artifact_retention_days_is_positive() {
        let now_secs = 1_800_000_000u64;
        let old_ts = now_secs - 30 * SECS_PER_DAY;
        let cid = ConversationId::new("conv_keep_all");
        let mut tree = ConversationTree::new(cid, PresetId::default());
        tree.updated_at = old_ts;
        for ver in 1..=5 {
            tree.artifacts.upsert_version(
                "doc_1",
                ArtifactKind::Document,
                "Design Spec",
                &format!("Version {ver} content"),
                ver,
            );
        }
        let mut summary = tree.summary();
        summary.updated_at = old_ts;

        let cfg = SessionConfig {
            compress_after_days: 7,
            compression_mode: TrajectoryCompressionMode::CompactDeltasAndZlib,
            artifact_cleanup_policy: ArtifactCleanupPolicy::KeepAll,
            artifact_retention_days: 7,
            max_artifact_versions: 2,
            ..SessionConfig::default()
        };

        let plan = build_maintenance_plan(
            vec![summary.clone()],
            &cfg,
            now_secs,
            &HashSet::new(),
            &HashSet::new(),
        );
        assert_eq!(plan.to_compact.len(), 1);
        let (_, should_compress, should_remove_artifacts) = &plan.to_compact[0];
        assert!(*should_compress);
        assert!(
            !*should_remove_artifacts,
            "KeepAll must never set should_remove_artifacts even when artifact_retention_days > 0"
        );

        let stats = compact_conversation_tree(
            &mut tree,
            cfg.compression_mode,
            cfg.artifact_cleanup_policy,
            *should_remove_artifacts,
            cfg.max_artifact_versions as usize,
            &HashSet::new(),
        );
        assert_eq!(stats.removed_artifacts, 0);
        assert_eq!(stats.pruned_artifact_versions, 0);
        assert_eq!(
            tree.artifacts
                .get("doc_1")
                .map(crate::artifact::ArtifactRecord::version_count),
            Some(5)
        );

        // Also verify PruneOldVersions works even when compression_mode == Off and artifact_retention_days > 0
        let cfg_prune_only = SessionConfig {
            compress_after_days: 7,
            compression_mode: TrajectoryCompressionMode::Off,
            artifact_cleanup_policy: ArtifactCleanupPolicy::PruneOldVersions,
            artifact_retention_days: 7,
            max_artifact_versions: 2,
            ..SessionConfig::default()
        };
        let plan_prune = build_maintenance_plan(
            vec![summary],
            &cfg_prune_only,
            now_secs,
            &HashSet::new(),
            &HashSet::new(),
        );
        assert_eq!(plan_prune.to_compact.len(), 1);
        let (_, compress_flag, remove_all_flag) = &plan_prune.to_compact[0];
        assert!(!*compress_flag);
        assert!(!*remove_all_flag);

        let stats_prune = compact_conversation_tree(
            &mut tree,
            TrajectoryCompressionMode::Off,
            cfg_prune_only.artifact_cleanup_policy,
            *remove_all_flag,
            cfg_prune_only.max_artifact_versions as usize,
            &HashSet::new(),
        );
        assert_eq!(stats_prune.removed_artifacts, 0);
        assert_eq!(stats_prune.pruned_artifact_versions, 3);
        assert_eq!(
            tree.artifacts
                .get("doc_1")
                .map(crate::artifact::ArtifactRecord::version_count),
            Some(2)
        );
    }
}
