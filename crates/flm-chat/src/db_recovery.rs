#![forbid(unsafe_code)]
//! Database, trajectory, and state corruption recovery & raw binary carving (`db_recovery.rs`).
//!
//! Ensures that `ferrisLM` (`flm-chat`) can cope with broken `trajectories.redb` files,
//! truncated or bit-flipped copies, corrupted `TABLE_META` / `TABLE_SNAPSHOTS` / `TABLE_EVENTS`
//! records, broken `vfs_snapshots/*.json`, and partially corrupted `.flmstate` / `flm-handoff://`
//! transfers while losing as little progress, configuration, state, or trajectory history as possible.

use std::{
    collections::BTreeMap,
    fs,
    io::Read as _,
    path::{Path, PathBuf},
    sync::{
        LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_agent::{
    AsyncTaskId, ContentPart, DurableAsyncTaskRecord, DurableGenerationCheckpoint,
    DurableLedgerSnapshot, DurableTimerRecord, PermissionGrantRecord,
};
use redb::{Database, Durability, ReadableTable as _};
use serde::{Deserialize, Serialize};

use crate::{
    app_snapshot::AppStateSnapshot,
    durable_control::{PendingApprovalRecord, QueuedTurnRecord},
    encryption::EncryptionCipher,
    error::ChatError,
    events::ChatEventRecord,
    ledger_store::{
        KEY_APP_STATE_SNAPSHOT_CURRENT, KEY_DURABLE_LEDGER_CURRENT, TABLE_APP_STATE_SNAPSHOT,
        TABLE_ASYNC_TASKS, TABLE_DURABLE_LEDGER, TABLE_PENDING_APPROVALS, TABLE_PERMISSION_GRANTS,
        TABLE_SCHEDULED_SCRIPTS, TABLE_SCHEDULED_TIMERS, TABLE_TURN_QUEUE,
    },
    maintenance::FLMZ_MAGIC_HEADER,
    redb_store::{
        KEY_SESSION_STATE_CURRENT, META_INDEX_KEY, TABLE_BOOKMARKS, TABLE_CHECKPOINTS,
        TABLE_EVENTS, TABLE_META, TABLE_SESSION_STATE, TABLE_SNAPSHOTS, TABLE_SUBAGENT_STATES,
        ValueCodec, store_error,
    },
    scripts::ScheduledScriptRecord,
    session_state::SessionState,
    studio_features::{BookmarkEntry, SubagentStateSnapshot},
    tree::ConversationTree,
    types::{ConversationId, ConversationSummary, PresetId},
};

/// File name of the rolling shadow backup of `trajectories.redb`.
pub const FILE_TRAJECTORIES_REDB_BACKUP: &str = "trajectories.redb.bak";
const FILE_TRAJECTORIES_REDB_BACKUP_TMP: &str = "trajectories.redb.bak.tmp";
const FILE_TRAJECTORIES_REDB_PREOPEN_TMP: &str = "trajectories.redb.preopen.tmp";
/// File name of the append-only JSONL sidecar recovery journal in `store_dir`.
pub const FILE_TRAJECTORIES_RECOVERY_JOURNAL: &str = "trajectories_journal.jsonl";
/// Suffix appended when quarantining a corrupted `trajectories.redb` file.
pub const REDB_CORRUPT_QUARANTINE_SUFFIX: &str = ".corrupt";

static DB_QUARANTINE_SEQ: AtomicU64 = AtomicU64::new(1);
static LAST_DB_RECOVERY_REPORTS: LazyLock<Mutex<Vec<DatabaseRecoveryReport>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

/// Logs a warning when a `Mutex` or `RwLock` is poisoned and recovers its inner guard.
pub(crate) fn recover_poisoned_lock<G>(err: std::sync::PoisonError<G>) -> G {
    tracing::warn!(error = %err, "recovered poisoned Mutex/RwLock guard");
    err.into_inner()
}

/// Records a [`DatabaseRecoveryReport`] in the process-wide diagnostic log.
pub fn record_db_recovery_report(report: DatabaseRecoveryReport) {
    let mut guard = LAST_DB_RECOVERY_REPORTS
        .lock()
        .unwrap_or_else(recover_poisoned_lock);
    guard.push(report);
}

/// Returns all [`DatabaseRecoveryReport`]s recorded during the current process lifetime.
#[must_use]
pub fn recent_db_recovery_reports() -> Vec<DatabaseRecoveryReport> {
    LAST_DB_RECOVERY_REPORTS
        .lock()
        .unwrap_or_else(recover_poisoned_lock)
        .clone()
}

/// Structured report describing an automatic or agent-triggered database/state recovery operation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatabaseRecoveryReport {
    /// Path to the original corrupted database file.
    pub corrupted_path: String,
    /// Path where the raw corrupted database file was quarantined (`trajectories.redb.corrupt.*`).
    pub quarantined_path: Option<String>,
    /// Whether `trajectories.redb.bak` was intact and used as the baseline before overlaying carved records.
    pub restored_from_shadow_backup: bool,
    /// Number of conversation trees salvaged from raw binary carving + recovery journal.
    pub conversations_salvaged: usize,
    /// Number of delta event records salvaged from raw binary carving + recovery journal.
    pub events_salvaged: usize,
    /// Number of mid-stream generation checkpoints salvaged.
    pub checkpoints_salvaged: usize,
    /// Whether `SessionState` was recovered.
    pub session_state_salvaged: bool,
    /// Whether `AppStateSnapshot` (UI drafts, memories, settings) was recovered.
    pub app_state_salvaged: bool,
    /// Number of durable async tasks, timers, and permission grants recovered.
    pub ledger_records_salvaged: usize,
    /// Human-readable summary of the original error and recovery outcome.
    pub diagnostic: String,
}

/// All structured records carved out of a corrupted `trajectories.redb`, `.flmstate`, or journal byte stream.
#[derive(Debug, Clone, Default)]
pub struct CarvedDatabasePayload {
    /// Carved and DAG-merged conversation trees keyed by `ConversationId`.
    pub trees: BTreeMap<ConversationId, ConversationTree>,
    /// Carved conversation summaries keyed by `ConversationId`.
    pub summaries: BTreeMap<ConversationId, ConversationSummary>,
    /// Carved event records per conversation.
    pub events: BTreeMap<ConversationId, Vec<ChatEventRecord>>,
    /// Carved generation checkpoints.
    pub checkpoints: Vec<DurableGenerationCheckpoint>,
    /// Carved session state.
    pub session_state: Option<SessionState>,
    /// Carved application state snapshot.
    pub app_state_snapshot: Option<AppStateSnapshot>,
    /// Carved durable ledger snapshot.
    pub durable_ledger: Option<DurableLedgerSnapshot>,
    /// Carved async task records.
    pub async_tasks: BTreeMap<AsyncTaskId, DurableAsyncTaskRecord>,
    /// Carved scheduled timer records.
    pub scheduled_timers: BTreeMap<String, DurableTimerRecord>,
    /// Carved scheduled script records.
    pub scheduled_scripts: BTreeMap<String, ScheduledScriptRecord>,
    /// Carved permission grants.
    pub permission_grants: Vec<PermissionGrantRecord>,
    /// Carved pending approvals.
    pub pending_approvals: Vec<PendingApprovalRecord>,
    /// Carved queued turns.
    pub queued_turns: Vec<QueuedTurnRecord>,
    /// Carved bookmarks.
    pub bookmarks: Vec<BookmarkEntry>,
    /// Carved subagent state snapshots.
    pub subagent_states: Vec<SubagentStateSnapshot>,
    /// Carved `FlmConfig` if present (e.g. inside a `.flmstate` archive).
    pub config: Option<flm_config::FlmConfig>,
}

impl CarvedDatabasePayload {
    /// Total number of domain records salvaged into this payload.
    #[must_use]
    pub fn total_salvaged_items(&self) -> usize {
        self.trees.len()
            + self.summaries.len()
            + self.events.values().map(Vec::len).sum::<usize>()
            + self.checkpoints.len()
            + usize::from(self.session_state.is_some())
            + usize::from(self.app_state_snapshot.is_some())
            + usize::from(self.durable_ledger.is_some())
            + self.async_tasks.len()
            + self.scheduled_timers.len()
            + self.scheduled_scripts.len()
            + self.permission_grants.len()
            + self.pending_approvals.len()
            + self.queued_turns.len()
            + self.bookmarks.len()
            + self.subagent_states.len()
            + usize::from(self.config.is_some())
    }
}

/// Merges two [`ConversationTree`] instances using a deterministic CRDT DAG union.
///
/// Ensures zero messages or branches are lost when reconciling a partial snapshot
/// with a backup or carved page.
#[must_use]
pub fn merge_conversation_trees(a: &ConversationTree, b: &ConversationTree) -> ConversationTree {
    let (newer, older) = if (a.updated_at, a.nodes.len()) >= (b.updated_at, b.nodes.len()) {
        (a, b)
    } else {
        (b, a)
    };
    let mut merged = newer.clone();
    let mut nodes = older.nodes.clone();
    for (id, node_new) in &newer.nodes {
        if let Some(node_old) = nodes.get(id) {
            let mut winner = if (node_new.content_text().len(), node_new.created_at)
                >= (node_old.content_text().len(), node_old.created_at)
            {
                node_new.clone()
            } else {
                node_old.clone()
            };
            let mut children = node_old.children.clone();
            for c in &node_new.children {
                if !children.contains(c) {
                    children.push(c.clone());
                }
            }
            winner.children = children;
            nodes.insert(id.clone(), winner);
        } else {
            nodes.insert(id.clone(), node_new.clone());
        }
    }
    merged.nodes = nodes;
    if merged.root.is_none() {
        merged.root.clone_from(&older.root);
    }
    if merged.cursor.is_none() {
        merged.cursor.clone_from(&older.cursor);
    }
    merged.updated_at = a.updated_at.max(b.updated_at);
    merged
}

/// Scans an arbitrary byte buffer and carves out all intact JSON documents and `FLMZ` blocks.
///
/// Supports corrupted `trajectories.redb` files, truncated `.flmstate` payloads, or damaged JSONL files.
#[must_use]
pub fn extract_candidate_json_blobs(raw: &[u8], cipher: Option<&EncryptionCipher>) -> Vec<Vec<u8>> {
    let mut candidates = Vec::new();

    // 1. Scan for FLMZ compressed envelopes (`b"FLMZ"` + u32_le uncompressed length + zlib stream).
    let mut idx = 0usize;
    while idx + 8 < raw.len() {
        if raw.get(idx..idx + 4) == Some(FLMZ_MAGIC_HEADER.as_slice())
            && let Some(len_bytes) = raw.get(idx + 4..idx + 8)
        {
            let mut arr = [0u8; 4];
            arr.copy_from_slice(len_bytes);
            let expected_len = u32::from_le_bytes(arr) as usize;
            if (2..=64 * 1024 * 1024).contains(&expected_len)
                && let Some(stream_slice) = raw.get(idx + 8..)
            {
                let mut decoder = flate2::read::ZlibDecoder::new(stream_slice);
                let mut decompressed = Vec::new();
                // Even if the stream is truncated at EOF, read as many valid decompressed bytes as possible.
                if let Err(err) = decoder
                    .by_ref()
                    .take((expected_len as u64).saturating_add(4096))
                    .read_to_end(&mut decompressed)
                {
                    tracing::trace!(error = %err, "partial FLMZ decompression during binary carving");
                }
                if !decompressed.is_empty() {
                    candidates.push(decompressed);
                }
            }
        }
        idx += 1;
    }

    // 2. If `cipher` is provided and the whole buffer or lines are encrypted envelopes, decrypt them.
    if let Some(c) = cipher
        && EncryptionCipher::is_encrypted_envelope(raw)
        && let Ok(dec) = c.decrypt(raw)
    {
        match crate::maintenance::decompress_flmz_if_present(&dec) {
            Ok(uncomp) => candidates.push(uncomp),
            Err(err) => {
                tracing::trace!(error = %err, "decompressed FLMZ block was not a top-level JSON Value; scanning inner slices");
                candidates.push(dec);
            }
        }
    }

    // 3. Single-pass balanced JSON object (`{...}`) and array (`[...]`) scanner over `raw`.
    extract_balanced_json_slices(raw, &mut candidates);

    // Also scan inside any FLMZ-decompressed buffers that may contain nested records.
    let decompressed_buffers = candidates.clone();
    for buf in &decompressed_buffers {
        if buf.len() > 2 && buf.first() != Some(&b'{') {
            extract_balanced_json_slices(buf, &mut candidates);
        }
    }

    candidates
}

fn extract_balanced_json_slices(bytes: &[u8], out: &mut Vec<Vec<u8>>) {
    let mut i = 0usize;
    while i < bytes.len() {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if b == b'{' || b == b'[' {
            let open = b;
            let close = if open == b'{' { b'}' } else { b']' };
            if let Some(end_inclusive) = find_balanced_json_end(bytes, i, open, close) {
                if let Some(slice) = bytes.get(i..=end_inclusive)
                    && slice.len() >= 2
                {
                    out.push(slice.to_vec());
                }
                // Advance past the opening byte so we also discover inner JSON objects if an outer
                // object was corrupted mid-way by a page boundary in redb!
                if let Some(slice) = bytes.get(i..=end_inclusive)
                    && serde_json::from_slice::<serde_json::Value>(slice).is_ok()
                {
                    i = end_inclusive + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn find_balanced_json_end(bytes: &[u8], start: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let max_scan = (start + 16 * 1024 * 1024).min(bytes.len());

    for (idx, &ch) in bytes.iter().enumerate().take(max_scan).skip(start) {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == b'\\' {
                escaped = true;
            } else if ch == b'"' {
                in_str = false;
            }
            continue;
        }
        if ch == b'"' {
            in_str = true;
        } else if ch == open {
            depth += 1;
        } else if ch == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(idx);
            }
        } else if ch < 0x09 || (ch > 0x0D && ch < 0x20) {
            // Raw binary control byte outside string means this `{` crossed a binary B-tree page boundary.
            return None;
        }
    }
    None
}

/// Carves all recoverable typed records from an arbitrary byte slice.
///
/// Recovers `ConversationTree`, `ChatEventRecord`, `ConversationSummary`,
/// `SessionState`, `AppStateSnapshot`, `DurableGenerationCheckpoint`, `DurableLedgerSnapshot`,
/// `PermissionGrantRecord`, `PendingApprovalRecord`, `QueuedTurnRecord`, `BookmarkEntry`,
/// `SubagentStateSnapshot`, and `FlmConfig`.
#[must_use]
pub fn carve_records_from_corrupt_bytes(
    raw: &[u8],
    cipher: Option<&EncryptionCipher>,
) -> CarvedDatabasePayload {
    let mut out = CarvedDatabasePayload::default();
    let blobs = extract_candidate_json_blobs(raw, cipher);

    for blob in blobs {
        let Ok(val) = serde_json::from_slice::<serde_json::Value>(&blob) else {
            continue;
        };
        classify_and_ingest_json_value(&val, &blob, &mut out);
    }

    // Reconcile any events into their corresponding trees (or create trees for event-only conversations!).
    for (conv_id, ev_list) in &mut out.events {
        ev_list.sort_by(|a, b| a.timestamp.cmp(&b.timestamp).then_with(|| a.id.cmp(&b.id)));
        ev_list.dedup_by(|a, b| a.id == b.id && !a.id.as_str().is_empty());
        let tree = out
            .trees
            .entry(conv_id.clone())
            .or_insert_with(|| ConversationTree::new(conv_id.clone(), PresetId::default()));
        if let Err(err) = crate::durable_deltas::materialize_tree_from_events(tree, ev_list) {
            tracing::debug!(error = %err, "partial event materialization in carve_records_from_corrupt_bytes");
        }
    }

    // Reconcile any checkpoints (`partial_assistant_text`) into their conversation trees!
    for ckpt in &out.checkpoints {
        let conv_id = ConversationId::new(ckpt.trajectory_id.clone());
        let tree = out
            .trees
            .entry(conv_id.clone())
            .or_insert_with(|| ConversationTree::new(conv_id, PresetId::default()));
        if !ckpt.partial_assistant_text.is_empty()
            && let Some(cursor_id) = tree.cursor.clone()
            && let Some(cursor_node) = tree.nodes.get_mut(&cursor_id)
            && cursor_node.message.role == flm_agent::Role::Assistant
            && cursor_node.content_text().len() < ckpt.partial_assistant_text.len()
        {
            cursor_node.message.content =
                vec![ContentPart::Text(ckpt.partial_assistant_text.clone())];
        }
    }

    // Ensure every recovered tree has a corresponding `ConversationSummary`.
    for (conv_id, tree) in &out.trees {
        let computed = tree.summary();
        out.summaries
            .entry(conv_id.clone())
            .and_modify(|existing| {
                if computed.updated_at >= existing.updated_at
                    || computed.message_count > existing.message_count
                {
                    *existing = computed.clone();
                }
            })
            .or_insert(computed);
    }

    out
}

fn ingest_bundle_or_ledger_wrapper(
    obj: &serde_json::Map<String, serde_json::Value>,
    out: &mut CarvedDatabasePayload,
) -> bool {
    if obj.contains_key("manifest") && obj.contains_key("conversations") {
        if let Some(cfg_val) = obj.get("config")
            && let Ok(cfg) = serde_json::from_value::<flm_config::FlmConfig>(cfg_val.clone())
        {
            out.config = Some(cfg);
        }
        if let Some(convs) = obj.get("conversations")
            && let Ok(bytes) = serde_json::to_vec(convs)
        {
            classify_and_ingest_json_value(convs, &bytes, out);
        }
        if let Some(ev_map) = obj.get("events").and_then(serde_json::Value::as_object) {
            for (cid, evs) in ev_map {
                match serde_json::from_value::<Vec<ChatEventRecord>>(evs.clone()) {
                    Ok(parsed_evs) => {
                        out.events
                            .entry(ConversationId::new(cid.clone()))
                            .or_default()
                            .extend(parsed_evs);
                    }
                    Err(err) => {
                        tracing::debug!(conversation_id = %cid, error = %err, "skipping malformed event array in bundle salvage");
                    }
                }
            }
        }
        if let Some(ss) = obj.get("session_state")
            && let Ok(parsed_ss) = serde_json::from_value::<SessionState>(ss.clone())
        {
            out.session_state = Some(parsed_ss);
        }
        if let Some(as_snap) = obj.get("app_state_snapshot")
            && let Ok(Some(parsed_as)) =
                serde_json::from_value::<Option<AppStateSnapshot>>(as_snap.clone())
        {
            out.app_state_snapshot = Some(parsed_as);
        }
        if let Some(ckpts) = obj.get("generation_checkpoints")
            && let Ok(parsed_ckpts) =
                serde_json::from_value::<Vec<DurableGenerationCheckpoint>>(ckpts.clone())
        {
            out.checkpoints.extend(parsed_ckpts);
        }
        return true;
    }

    if obj.contains_key("ledger") {
        if let Some(ledger_val) = obj.get("ledger")
            && let Ok(bytes) = serde_json::to_vec(ledger_val)
        {
            classify_and_ingest_json_value(ledger_val, &bytes, out);
        }
        if let Some(grants_val) = obj.get("permission_grants")
            && let Some(grants_map) = grants_val.as_object()
        {
            for (grant_key, g_val) in grants_map {
                match serde_json::to_vec(g_val) {
                    Ok(bytes) => classify_and_ingest_json_value(g_val, &bytes, out),
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            grant_key = %grant_key,
                            "failed to serialize permission grant value during db recovery"
                        );
                    }
                }
            }
        }
        return true;
    }

    false
}

fn classify_and_ingest_json_value(
    val: &serde_json::Value,
    raw_blob: &[u8],
    out: &mut CarvedDatabasePayload,
) {
    if let Some(arr) = val.as_array() {
        for item in arr {
            match serde_json::to_vec(item) {
                Ok(item_bytes) => classify_and_ingest_json_value(item, &item_bytes, out),
                Err(err) => {
                    tracing::debug!(error = %err, "failed serializing JSON array item during binary carving");
                }
            }
        }
        return;
    }

    let Some(obj) = val.as_object() else {
        return;
    };

    if ingest_bundle_or_ledger_wrapper(obj, out) {
        return;
    }

    if ingest_trajectory_or_session_json_object(obj, raw_blob, out) {
        return;
    }

    ingest_ledger_or_control_json_object(obj, raw_blob, out);
}

fn ingest_trajectory_or_session_json_object(
    obj: &serde_json::Map<String, serde_json::Value>,
    raw_blob: &[u8],
    out: &mut CarvedDatabasePayload,
) -> bool {
    // 1. `ConversationTree`: has `conversation_id` and `nodes`
    if obj.contains_key("conversation_id")
        && obj.contains_key("nodes")
        && let Ok(tree) = serde_json::from_slice::<ConversationTree>(raw_blob)
        && !tree.conversation_id.as_str().is_empty()
    {
        out.trees
            .entry(tree.conversation_id.clone())
            .and_modify(|existing| *existing = merge_conversation_trees(existing, &tree))
            .or_insert(tree);
        return true;
    }

    // 2. `DurableGenerationCheckpoint`: has `trajectory_id`, `committed_token_count`, `partial_assistant_text`
    if obj.contains_key("trajectory_id")
        && obj.contains_key("committed_token_count")
        && obj.contains_key("partial_assistant_text")
        && let Ok(ckpt) = serde_json::from_slice::<DurableGenerationCheckpoint>(raw_blob)
    {
        if let Some(existing) = out
            .checkpoints
            .iter_mut()
            .find(|c| c.trajectory_id == ckpt.trajectory_id && c.run_id == ckpt.run_id)
        {
            if ckpt.committed_token_count >= existing.committed_token_count
                || ckpt.partial_assistant_text.len() > existing.partial_assistant_text.len()
            {
                *existing = ckpt;
            }
        } else {
            out.checkpoints.push(ckpt);
        }
        return true;
    }

    // 3. `ChatEventRecord`: has `id`, `timestamp`, `event`, and optional `conversation_id`
    if obj.contains_key("timestamp")
        && obj.contains_key("event")
        && let Ok(ev) = serde_json::from_slice::<ChatEventRecord>(raw_blob)
    {
        let cid = obj
            .get("conversation_id")
            .and_then(serde_json::Value::as_str)
            .map_or_else(
                || ConversationId::new("recovered_conv"),
                ConversationId::new,
            );
        out.events.entry(cid).or_default().push(ev);
        return true;
    }

    ingest_app_state_or_summary_json_object(obj, raw_blob, out)
}

fn ingest_app_state_or_summary_json_object(
    obj: &serde_json::Map<String, serde_json::Value>,
    raw_blob: &[u8],
    out: &mut CarvedDatabasePayload,
) -> bool {
    // 4. `AppStateSnapshot`: has `prompt_history` and `memory_store` and `conversation_drafts`
    if obj.contains_key("prompt_history")
        && obj.contains_key("memory_store")
        && let Ok(snap) = serde_json::from_slice::<AppStateSnapshot>(raw_blob)
    {
        match &mut out.app_state_snapshot {
            Some(existing) => {
                if snap.updated_at_ms >= existing.updated_at_ms && !snap.composer_draft.is_empty() {
                    existing.composer_draft.clone_from(&snap.composer_draft);
                }
                for (k, v) in snap.conversation_drafts {
                    existing.conversation_drafts.insert(k, v);
                }
                for (k, v) in snap.memory_store {
                    existing.memory_store.insert(k, v);
                }
                if snap.prompt_history.entries().len() > existing.prompt_history.entries().len() {
                    existing.prompt_history = snap.prompt_history;
                }
            }
            None => out.app_state_snapshot = Some(snap),
        }
        return true;
    }

    // 5. `SessionState`: has `active_conversation_id` or `composer_draft` + `backlog`
    if (obj.contains_key("active_conversation_id") || obj.contains_key("backlog"))
        && !obj.contains_key("prompt_history")
        && let Ok(ss) = serde_json::from_slice::<SessionState>(raw_blob)
    {
        if out.session_state.as_ref().is_none_or(|prev| {
            ss.in_flight.is_some()
                || !ss.composer_draft.is_empty()
                || prev.active_conversation_id.is_none()
        }) {
            out.session_state = Some(ss);
        }
        return true;
    }

    // 6. `ConversationSummary`: has `id`, `title`, `created_at`, `updated_at`, `message_count`
    if obj.contains_key("id")
        && obj.contains_key("title")
        && obj.contains_key("message_count")
        && let Ok(sum) = serde_json::from_slice::<ConversationSummary>(raw_blob)
    {
        out.summaries.insert(sum.id.clone(), sum);
        return true;
    }

    false
}

fn ingest_ledger_or_control_json_object(
    obj: &serde_json::Map<String, serde_json::Value>,
    raw_blob: &[u8],
    out: &mut CarvedDatabasePayload,
) {
    // 7. `PermissionGrantRecord`: has `grant_id`, `tool_name`, `scope`
    if obj.contains_key("grant_id")
        && obj.contains_key("scope")
        && let Ok(grant) = serde_json::from_slice::<PermissionGrantRecord>(raw_blob)
    {
        if !out
            .permission_grants
            .iter()
            .any(|g| g.grant_id == grant.grant_id)
        {
            out.permission_grants.push(grant);
        }
        return;
    }

    // 8. `DurableAsyncTaskRecord`: has `task_id`, `owner_run_id`, `idempotency` / `recovery_policy`
    if obj.contains_key("task_id")
        && (obj.contains_key("idempotency") || obj.contains_key("recovery_policy"))
        && let Ok(task) = serde_json::from_slice::<DurableAsyncTaskRecord>(raw_blob)
    {
        out.async_tasks.insert(task.task_id, task);
        return;
    }

    // 9. `DurableTimerRecord`: has `timer_id`, `target_run_id`, `fire_at_unix_ms`
    if obj.contains_key("timer_id")
        && obj.contains_key("fire_at_unix_ms")
        && let Ok(timer) = serde_json::from_slice::<DurableTimerRecord>(raw_blob)
    {
        out.scheduled_timers.insert(timer.timer_id.clone(), timer);
        return;
    }

    // 10. `DurableLedgerSnapshot`: has `async_tasks` and `scheduled_timers`
    if obj.contains_key("async_tasks")
        && obj.contains_key("scheduled_timers")
        && let Ok(ledger) = serde_json::from_slice::<DurableLedgerSnapshot>(raw_blob)
    {
        for (k, v) in &ledger.async_tasks {
            out.async_tasks.insert(*k, v.clone());
        }
        for (k, v) in &ledger.scheduled_timers {
            out.scheduled_timers.insert(k.clone(), v.clone());
        }
        out.durable_ledger = Some(ledger);
        return;
    }

    // 11. `PendingApprovalRecord`: has `approval_id`, `tool_call_id`, `permission`
    if obj.contains_key("approval_id")
        && obj.contains_key("tool_call_id")
        && let Ok(appr) = serde_json::from_slice::<PendingApprovalRecord>(raw_blob)
    {
        if !out
            .pending_approvals
            .iter()
            .any(|a| a.approval_id == appr.approval_id)
        {
            out.pending_approvals.push(appr);
        }
        return;
    }

    // 12. `QueuedTurnRecord`: has `queue_id`, `prompt_text`, `enqueued_at_ms`
    if obj.contains_key("queue_id")
        && obj.contains_key("prompt_text")
        && let Ok(q) = serde_json::from_slice::<QueuedTurnRecord>(raw_blob)
    {
        if !out.queued_turns.iter().any(|x| x.queue_id == q.queue_id) {
            out.queued_turns.push(q);
        }
        return;
    }

    // 13. `SubagentStateSnapshot`: has `subagent_id`, `lifecycle_state`
    if obj.contains_key("subagent_id")
        && obj.contains_key("lifecycle_state")
        && let Ok(sub) = serde_json::from_slice::<SubagentStateSnapshot>(raw_blob)
        && !out
            .subagent_states
            .iter()
            .any(|s| s.subagent_id == sub.subagent_id)
    {
        out.subagent_states.push(sub);
    }
}

/// Maximum size of `<base_dir>/trajectories_journal.jsonl` before tail compaction (`16 MiB`).
pub const MAX_RECOVERY_JOURNAL_BYTES: u64 = 16 * 1024 * 1024;
/// Retained newline-aligned suffix when compacting `<base_dir>/trajectories_journal.jsonl` (`8 MiB`).
const RETAINED_RECOVERY_JOURNAL_BYTES: u64 = 8 * 1024 * 1024;

fn write_recovery_journal_bytes(base_dir: &Path, payload: &[u8]) {
    if payload.is_empty() {
        return;
    }
    let journal_path = base_dir.join(FILE_TRAJECTORIES_RECOVERY_JOURNAL);
    match fs::metadata(&journal_path) {
        Ok(meta) if meta.len() >= MAX_RECOVERY_JOURNAL_BYTES => {
            compact_recovery_journal_tail(base_dir, &journal_path);
        }
        Ok(_) => {}
        Err(err) => {
            tracing::trace!(error = %err, "trajectories_journal.jsonl metadata not yet present");
        }
    }
    match fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&journal_path)
    {
        Ok(mut file) => {
            use std::io::Write as _;
            if let Err(err) = file.write_all(payload) {
                tracing::debug!(error = %err, "append_recovery_journal_entry write skipped");
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed opening trajectories_journal.jsonl");
        }
    }
}

fn compact_recovery_journal_tail(base_dir: &Path, journal_path: &Path) {
    use std::io::{Read as _, Seek as _, SeekFrom, Write as _};

    let Ok(mut src) = fs::File::open(journal_path) else {
        return;
    };
    let Ok(len) = src.metadata().map(|m| m.len()) else {
        return;
    };
    let seek_offset = len.saturating_sub(RETAINED_RECOVERY_JOURNAL_BYTES);
    let Ok(tail_len) = usize::try_from(len.saturating_sub(seek_offset)) else {
        return;
    };
    if src.seek(SeekFrom::Start(seek_offset)).is_err() {
        return;
    }
    let mut tail = vec![0_u8; tail_len];
    if src.read_exact(&mut tail).is_err() {
        return;
    }
    drop(src);

    let aligned = if seek_offset > 0 {
        match tail
            .iter()
            .position(|&b| b == b'\n')
            .and_then(|nl| tail.get(nl.saturating_add(1)..))
        {
            Some(slice) => slice,
            None => tail.as_slice(),
        }
    } else {
        tail.as_slice()
    };

    let tmp_path = base_dir.join("trajectories_journal.jsonl.compact.tmp");
    match fs::File::create(&tmp_path) {
        Ok(mut dst) => match dst.write_all(aligned) {
            Ok(()) => {
                drop(dst);
                if let Err(err) = fs::rename(&tmp_path, journal_path) {
                    tracing::debug!(error = %err, "rename compacted trajectories_journal.jsonl skipped");
                    if let Err(rm_err) = fs::remove_file(&tmp_path) {
                        tracing::trace!(error = %rm_err, "cleanup compacted temp file skipped");
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "failed writing compacted trajectories_journal.jsonl temp file");
                drop(dst);
                if let Err(rm_err) = fs::remove_file(&tmp_path) {
                    tracing::trace!(error = %rm_err, "cleanup compacted temp file skipped");
                }
            }
        },
        Err(err) => {
            tracing::debug!(error = %err, "failed creating compacted trajectories_journal.jsonl temp file");
        }
    }
}

pub(crate) fn read_recovery_journal_tail_bounded(path: &Path) -> std::io::Result<Vec<u8>> {
    use std::io::{Read as _, Seek as _, SeekFrom};

    let len = fs::metadata(path)?.len();
    if len <= MAX_RECOVERY_JOURNAL_BYTES {
        return fs::read(path);
    }
    let mut src = fs::File::open(path)?;
    let seek_offset = len.saturating_sub(MAX_RECOVERY_JOURNAL_BYTES);
    let tail_len = usize::try_from(len.saturating_sub(seek_offset))
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidInput, err))?;
    src.seek(SeekFrom::Start(seek_offset))?;
    let mut tail = vec![0_u8; tail_len];
    src.read_exact(&mut tail)?;
    if let Some(nl) = tail.iter().position(|&b| b == b'\n')
        && let Some(aligned) = tail.get(nl.saturating_add(1)..)
    {
        return Ok(aligned.to_vec());
    }
    Ok(tail)
}

/// Appends a snapshot or event record to `<base_dir>/trajectories_journal.jsonl` when unencrypted
/// so that even if `trajectories.redb` is truncated to 0 bytes on copy, the sidecar journal
/// preserves all recent trajectories and session state without leaking plaintext in encrypted stores.
pub(crate) fn append_recovery_journal_entry<T: Serialize>(
    base_dir: &Path,
    codec: &ValueCodec,
    entry: &T,
) {
    if codec.cipher_ref().is_some() {
        return;
    }
    match serde_json::to_vec(entry) {
        Ok(mut line) => {
            line.push(b'\n');
            write_recovery_journal_bytes(base_dir, &line);
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed serializing entry for trajectories_journal.jsonl");
        }
    }
}

/// Appends multiple records in a single file write to `<base_dir>/trajectories_journal.jsonl`
/// when unencrypted, avoiding per-event `open`/`close` syscalls during token streaming.
pub(crate) fn append_recovery_journal_entries<T: Serialize>(
    base_dir: &Path,
    codec: &ValueCodec,
    entries: &[T],
) {
    if codec.cipher_ref().is_some() || entries.is_empty() {
        return;
    }
    let mut batch = Vec::with_capacity(entries.len().saturating_mul(256));
    for entry in entries {
        match serde_json::to_vec(entry) {
            Ok(line) => {
                batch.extend_from_slice(&line);
                batch.push(b'\n');
            }
            Err(err) => {
                tracing::debug!(error = %err, "failed serializing batch entry for trajectories_journal.jsonl");
            }
        }
    }
    write_recovery_journal_bytes(base_dir, &batch);
}

fn atomic_replace_shadow_backup(tmp_path: &Path, bak_path: &Path) -> bool {
    match fs::rename(tmp_path, bak_path) {
        Ok(()) => true,
        Err(first_err) => {
            if bak_path.exists()
                && let Err(rm_err) = fs::remove_file(bak_path)
            {
                tracing::debug!(
                    error = %rm_err,
                    path = %bak_path.display(),
                    "failed removing existing shadow backup before replace"
                );
            }
            match fs::rename(tmp_path, bak_path) {
                Ok(()) => true,
                Err(second_err) => {
                    tracing::debug!(
                        first_error = %first_err,
                        second_error = %second_err,
                        "rename shadow backup skipped"
                    );
                    false
                }
            }
        }
    }
}

fn try_copy_live_shadow_backup(db_path: &Path) -> bool {
    if !db_path.is_file() {
        return false;
    }
    let Some(parent) = db_path.parent() else {
        return false;
    };
    let bak_path = parent.join(FILE_TRAJECTORIES_REDB_BACKUP);
    let tmp_bak = parent.join(FILE_TRAJECTORIES_REDB_BACKUP_TMP);
    match fs::copy(db_path, &tmp_bak) {
        Ok(_) => {
            if atomic_replace_shadow_backup(&tmp_bak, &bak_path) {
                return true;
            }
            if tmp_bak.exists()
                && let Err(rm_err) = fs::remove_file(&tmp_bak)
            {
                tracing::debug!(error = %rm_err, "failed cleaning up temporary shadow backup");
            }
            false
        }
        Err(err) => {
            tracing::debug!(
                error = %err,
                path = %db_path.display(),
                "live shadow backup copy skipped (database file may hold exclusive OS lock)"
            );
            false
        }
    }
}

/// Pre-open snapshot of an existing `trajectories.redb` file taken before `redb` acquires an
/// exclusive OS file lock (e.g., `LockFileEx` on Windows).
///
/// Automatically cleans up its temporary file on drop if not promoted to `trajectories.redb.bak`.
pub(crate) struct PreOpenShadowSnapshot {
    snapshot_path: Option<PathBuf>,
}

impl PreOpenShadowSnapshot {
    /// Captures a temporary pre-open copy of `db_path` if it already exists on disk.
    pub(crate) fn capture(db_path: &Path) -> Self {
        if !db_path.is_file() {
            return Self {
                snapshot_path: None,
            };
        }
        let Some(parent) = db_path.parent() else {
            return Self {
                snapshot_path: None,
            };
        };
        let preopen_path = parent.join(FILE_TRAJECTORIES_REDB_PREOPEN_TMP);
        match fs::copy(db_path, &preopen_path) {
            Ok(_) => Self {
                snapshot_path: Some(preopen_path),
            },
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    path = %db_path.display(),
                    "pre-open shadow snapshot copy skipped"
                );
                Self {
                    snapshot_path: None,
                }
            }
        }
    }

    /// Updates `trajectories.redb.bak` after the opened database passes health validation.
    ///
    /// Prefers copying the live post-open file; if the OS enforces an exclusive read lock on the
    /// open `redb` handle (Windows), atomically promotes the verified pre-open snapshot instead.
    pub(crate) fn commit_after_healthy_open(mut self, db_path: &Path) {
        if try_copy_live_shadow_backup(db_path) {
            return;
        }
        if let Some(snap_path) = self.snapshot_path.take()
            && let Some(parent) = db_path.parent()
        {
            let bak_path = parent.join(FILE_TRAJECTORIES_REDB_BACKUP);
            if !atomic_replace_shadow_backup(&snap_path, &bak_path)
                && snap_path.exists()
                && let Err(rm_err) = fs::remove_file(&snap_path)
            {
                tracing::debug!(error = %rm_err, "failed removing unpromoted pre-open snapshot");
            }
        }
    }
}

impl Drop for PreOpenShadowSnapshot {
    fn drop(&mut self) {
        if let Some(path) = self.snapshot_path.take()
            && path.exists()
            && let Err(err) = fs::remove_file(&path)
        {
            tracing::debug!(
                error = %err,
                path = %path.display(),
                "failed cleaning up unused pre-open shadow snapshot"
            );
        }
    }
}

/// Writes an atomic shadow copy of `trajectories.redb` to `trajectories.redb.bak` when the primary
/// database is known to be healthy.
pub fn update_redb_shadow_backup(db_path: &Path) {
    let updated = try_copy_live_shadow_backup(db_path);
    tracing::trace!(path = %db_path.display(), updated, "update_redb_shadow_backup completed");
}

/// Quarantines a corrupted `trajectories.redb` file to `trajectories.redb.corrupt.<seq>`,
/// recovers from `trajectories.redb.bak` if available, carves all surviving JSON/FLMZ records
/// out of both the corrupted file and `trajectories_journal.jsonl`, and commits them into a
/// freshly initialized `redb::Database`.
pub(crate) fn recover_corrupted_redb_database(
    db_path: &Path,
    codec: &ValueCodec,
    open_err_msg: &str,
) -> Result<Database, ChatError> {
    let parent = db_path.parent().unwrap_or_else(|| Path::new("."));
    let raw_corrupt_bytes = match fs::read(db_path) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(path = %db_path.display(), error = %err, "failed reading raw bytes from corrupted trajectories.redb");
            Vec::new()
        }
    };

    let (quarantined_str, restored_from_shadow_backup) =
        quarantine_and_try_restore_backup(db_path, parent, codec);

    let db = Database::create(db_path).map_err(|err| store_error("recreate database", err))?;
    crate::ledger_store::ensure_ledger_tables(&db, codec)?;

    let mut combined_bytes = raw_corrupt_bytes;
    let journal_path = parent.join(FILE_TRAJECTORIES_RECOVERY_JOURNAL);
    match read_recovery_journal_tail_bounded(&journal_path) {
        Ok(journal_bytes) => {
            combined_bytes.push(b'\n');
            combined_bytes.extend_from_slice(&journal_bytes);
        }
        Err(err) => {
            tracing::debug!(path = %journal_path.display(), error = %err, "sidecar trajectories_journal.jsonl absent during recovery");
        }
    }

    let carved = carve_records_from_corrupt_bytes(&combined_bytes, codec.cipher_ref());
    ingest_carved_payload_into_redb(&db, codec, &carved)?;

    let report = DatabaseRecoveryReport {
        corrupted_path: db_path.to_string_lossy().into_owned(),
        quarantined_path: quarantined_str,
        restored_from_shadow_backup,
        conversations_salvaged: carved.trees.len(),
        events_salvaged: carved.events.values().map(Vec::len).sum(),
        checkpoints_salvaged: carved.checkpoints.len(),
        session_state_salvaged: carved.session_state.is_some(),
        app_state_salvaged: carved.app_state_snapshot.is_some(),
        ledger_records_salvaged: carved.async_tasks.len()
            + carved.scheduled_timers.len()
            + carved.permission_grants.len()
            + carved.pending_approvals.len()
            + carved.queued_turns.len(),
        diagnostic: open_err_msg.to_owned(),
    };
    tracing::warn!(
        corrupted_path = %report.corrupted_path,
        quarantined_path = ?report.quarantined_path,
        restored_from_shadow_backup = report.restored_from_shadow_backup,
        conversations_salvaged = report.conversations_salvaged,
        events_salvaged = report.events_salvaged,
        checkpoints_salvaged = report.checkpoints_salvaged,
        "Recovered trajectories.redb from corruption via shadow backup + binary carving"
    );
    record_db_recovery_report(report);

    Ok(db)
}

fn quarantine_and_try_restore_backup(
    db_path: &Path,
    parent: &Path,
    codec: &ValueCodec,
) -> (Option<String>, bool) {
    let seq = DB_QUARANTINE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut q_name = db_path.as_os_str().to_owned();
    q_name.push(format!("{REDB_CORRUPT_QUARANTINE_SUFFIX}.{seq}"));
    let quarantine_path = PathBuf::from(q_name);
    let quarantined_str = if db_path.exists() {
        if fs::rename(db_path, &quarantine_path).is_ok() {
            Some(quarantine_path.to_string_lossy().into_owned())
        } else {
            if let Err(err) = fs::remove_file(db_path) {
                tracing::debug!(error = %err, "remove_file corrupted redb skipped");
            }
            None
        }
    } else {
        None
    };

    let bak_path = parent.join(FILE_TRAJECTORIES_REDB_BACKUP);
    let mut restored_from_shadow_backup = false;
    if bak_path.is_file() && fs::copy(&bak_path, db_path).is_ok() {
        let bak_valid = match Database::create(db_path) {
            Ok(bak_db) => crate::ledger_store::ensure_ledger_tables(&bak_db, codec).is_ok(),
            Err(err) => {
                tracing::warn!(backup = %bak_path.display(), error = %err, "shadow backup trajectories.redb.bak is also corrupted");
                false
            }
        };
        if bak_valid {
            restored_from_shadow_backup = true;
        } else if let Err(err) = fs::remove_file(db_path) {
            tracing::debug!(error = %err, "remove_file invalid bak copy skipped");
        }
    }

    (quarantined_str, restored_from_shadow_backup)
}

mod db_recovery_tail;
pub(crate) use db_recovery_tail::ingest_carved_payload_into_redb;
mod app_recovery;

pub use app_recovery::DeepStorageRecoverySummary;
pub(crate) use app_recovery::{
    load_conversation_from_txn, materialize_conversation_from_txn, rebuild_index_from_tables,
};
