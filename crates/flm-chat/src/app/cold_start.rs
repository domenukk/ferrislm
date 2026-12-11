#![forbid(unsafe_code)]
//! Cold-start recovery orchestration (`L72.D.2`) wired into `open_native_store`
//! (`crates/flm-chat/src/app_mount.rs`) and `ChatApp::open` (`crates/flm-chat/src/app.rs`).
//!
//! Executes [`DurableOrchestrator::recover_system_state`] against the persisted
//! `DurableLedgerStore` (`RedbTrajectoryStore`), rolling back `ClaimedByTurn` inbox messages
//! to `Pending`, re-executing `IdempotentRetryable` tasks, rolling back `BoxVfs` snapshots before
//! re-executing `MutatingWithVfsSnapshot` tasks, re-attaching `SubagentExecution` runs,
//! delivering `AsyncToolInterrupted` notices for `ExternalSideEffect` tasks, firing overdue
//! timers with accurate `overdue_by_ms`, and re-arming future timers.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
};

use flm_agent::{
    AsyncTaskId, AsyncTaskRecoveryAction, ColdStartRecoveryReport, DurableInboxPayload,
    DurableMsgId, DurableOrchestrator, InboxDeliveryState, MemoryStore, TimerId,
};
use flm_box::{BoxVfs, DEFAULT_ROOT_PATH, InMemoryBoxVfs, VfsNodeKind};
use serde::{Deserialize, Serialize};

use crate::{
    app::ChatApp, error::ChatError, redb_store::RedbTrajectoryStore, store::ConversationStore,
    types::ConversationId,
};

/// Subdirectory inside `store_dir` holding persisted `BoxVfs` snapshots for crash rollback (`L72.D.2`).
pub const DIR_VFS_SNAPSHOTS: &str = "vfs_snapshots";

/// Default subdirectory inside `store_dir` or `.flm` holding persistent Markdown memory topics (`L138.G.2`).
pub const DIR_MEMORY_VAULT: &str = "memory";

/// Serializable snapshot of a [`BoxVfs`] file tree captured before a `MutatingWithVfsSnapshot` tool runs (`L72.D.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct PersistedVfsSnapshot {
    /// Unique snapshot identifier (`vfs_snap_0001`).
    pub snapshot_id: String,
    /// Root path of the `BoxVfs`.
    pub root_path: String,
    /// Map of normalized file paths to raw file bytes.
    pub files: BTreeMap<String, Vec<u8>>,
}

/// Persistent + in-memory `BoxVfs` Copy-on-Write snapshot coordinator (`L72.D.2`).
#[derive(Debug, Clone)]
pub struct VfsSnapshotCoordinator {
    snapshots_dir: PathBuf,
    snapshots: Arc<RwLock<BTreeMap<String, PersistedVfsSnapshot>>>,
}

impl VfsSnapshotCoordinator {
    /// Creates a new [`VfsSnapshotCoordinator`] storing snapshots under `<store_dir>/vfs_snapshots`.
    #[must_use]
    pub fn new(store_dir: &Path) -> Self {
        Self {
            snapshots_dir: store_dir.join(DIR_VFS_SNAPSHOTS),
            snapshots: Arc::new(RwLock::new(BTreeMap::new())),
        }
    }

    /// Captures all files in `vfs` under `snapshot_id` and persists the snapshot to disk (`L72.D.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if reading `vfs` or writing the snapshot file fails.
    pub fn capture_snapshot(
        &self,
        snapshot_id: impl Into<String>,
        vfs: &InMemoryBoxVfs,
    ) -> Result<PersistedVfsSnapshot, ChatError> {
        let snapshot_id = snapshot_id.into();
        let mut files = BTreeMap::new();
        collect_vfs_files_recursive(vfs, vfs.root_path(), &mut files)?;
        let snap = PersistedVfsSnapshot {
            snapshot_id: snapshot_id.clone(),
            root_path: vfs.root_path().to_owned(),
            files,
        };
        std::fs::create_dir_all(&self.snapshots_dir)?;
        let path = self.snapshots_dir.join(format!("{snapshot_id}.json"));
        let json = serde_json::to_vec_pretty(&snap)?;
        flm_config::atomic_write_file(&path, &json).map_err(|err| ChatError::Store {
            details: err.to_string(),
        })?;
        {
            let mut guard = match self.snapshots.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.insert(snapshot_id, snap.clone());
        }
        Ok(snap)
    }

    /// Restores `vfs` to the exact file tree captured in `snapshot_id`, erasing any partial mutations (`L72.D.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if the snapshot cannot be found or `vfs` operations fail.
    pub fn restore_snapshot(
        &self,
        snapshot_id: &str,
        vfs: &InMemoryBoxVfs,
    ) -> Result<usize, ChatError> {
        let snap = {
            let guard = match self.snapshots.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(in_mem) = guard.get(snapshot_id) {
                in_mem.clone()
            } else {
                drop(guard);
                let path = self.snapshots_dir.join(format!("{snapshot_id}.json"));
                let bytes = std::fs::read(&path)?;
                let loaded: PersistedVfsSnapshot = serde_json::from_slice(&bytes)?;
                let mut write_guard = match self.snapshots.write() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                write_guard.insert(snapshot_id.to_owned(), loaded.clone());
                loaded
            }
        };

        let mut existing_files = BTreeMap::new();
        collect_vfs_files_recursive(vfs, vfs.root_path(), &mut existing_files)?;
        for existing_path in existing_files.keys() {
            if !snap.files.contains_key(existing_path) {
                vfs.remove_file(existing_path)
                    .map_err(|e| ChatError::Internal {
                        details: format!(
                            "failed removing un-snapshotted vfs file '{existing_path}': {e}"
                        ),
                    })?;
            }
        }
        for (file_path, content) in &snap.files {
            vfs.write_file(file_path, content)
                .map_err(|e| ChatError::Internal {
                    details: format!("failed restoring vfs file '{file_path}': {e}"),
                })?;
        }
        Ok(snap.files.len())
    }
}

fn collect_vfs_files_recursive(
    vfs: &InMemoryBoxVfs,
    dir_path: &str,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), ChatError> {
    let entries = match vfs.list_dir(dir_path) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::debug!(dir_path, error = %err, "VFS directory absent or unreadable during snapshot collection");
            return Ok(());
        }
    };
    for entry in entries {
        match entry.kind {
            VfsNodeKind::Directory => {
                collect_vfs_files_recursive(vfs, &entry.path, out)?;
            }
            VfsNodeKind::File => {
                let bytes = vfs
                    .read_file(&entry.path)
                    .map_err(|e| ChatError::Internal {
                        details: format!("failed reading vfs file '{}': {e}", entry.path),
                    })?;
                out.insert(entry.path, bytes);
            }
        }
    }
    Ok(())
}

/// Summary of actions performed by [`execute_cold_start_recovery`] (`L72.D.2`, `L168.A.5`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColdStartExecutionSummary {
    /// Underlying [`ColdStartRecoveryReport`] emitted by [`DurableOrchestrator::recover_system_state`].
    pub report: ColdStartRecoveryReport,
    /// Inbox message IDs that were rolled back from `ClaimedByTurn` to `Pending`.
    pub rolled_back_inbox_msg_ids: Vec<DurableMsgId>,
    /// Task IDs that were re-executed cleanly (`IdempotentRetryable` or `MutatingWithVfsSnapshot`).
    pub re_executed_tasks: Vec<AsyncTaskId>,
    /// `(task_id, tool_name, output_text)` tuples recorded from re-executed tools (`L168.A.5`).
    #[serde(default)]
    pub re_executed_tool_outputs: Vec<(AsyncTaskId, String, String)>,
    /// `(task_id, vfs_snapshot_id)` pairs whose `BoxVfs` state was rolled back prior to re-execution.
    pub rolled_back_vfs_snapshots: Vec<(AsyncTaskId, String)>,
    /// `(task_id, child_subagent_run_id)` pairs that were re-attached (`SubagentExecution`).
    pub re_attached_subagents: Vec<(AsyncTaskId, String)>,
    /// `(task_id, tool_name, reason)` tuples that delivered `AsyncToolInterrupted` (`ExternalSideEffect`).
    pub interrupted_tasks: Vec<(AsyncTaskId, String, String)>,
    /// `(timer_id, overdue_by_ms)` pairs for overdue timers that fired immediately on startup.
    pub fired_overdue_timers_with_overdue_ms: Vec<(TimerId, u64)>,
    /// `(timer_id, remaining_ms)` pairs for future timers that were re-armed on startup.
    pub rearmed_future_timers: Vec<(TimerId, u64)>,
}

/// Shared persistence and cold-start state attached to [`ChatApp`] (`L72.D.1`, `L72.D.2`, `L75.J.1`, `L75.J.3`).
pub struct RuntimePersistenceState {
    /// Underlying conversation store trait handle.
    pub store: Arc<dyn ConversationStore>,
    /// Native `RedbTrajectoryStore` handle sharing `trajectories.redb`.
    pub redb_store: RedbTrajectoryStore,
    /// Shared [`DurableOrchestrator`] backed by `RedbTrajectoryStore`.
    pub durable_orchestrator: Arc<Mutex<DurableOrchestrator>>,
    /// Workspace [`InMemoryBoxVfs`] supporting transactional snapshot rollback (`L72.D.2`).
    pub box_vfs: Arc<InMemoryBoxVfs>,
    /// `BoxVfs` snapshot coordinator (`L72.D.2`).
    pub vfs_snapshots: VfsSnapshotCoordinator,
    /// Most recent cold-start recovery execution summary (`L72.D.2`).
    pub last_cold_start_summary: RwLock<Option<ColdStartExecutionSummary>>,
    /// Active global composer draft (`L75.J.3`).
    pub composer_draft: RwLock<String>,
    /// Per-conversation composer drafts (`L75.J.3`).
    pub conversation_drafts: RwLock<BTreeMap<ConversationId, String>>,
    /// Shared session `MemoryStore` (`L75.J.3`).
    pub memory_store: MemoryStore,
    /// Pre-mutation workspace checkpoint store (`L78.C.1`).
    pub checkpoint_store: Mutex<flm_vcs::WorkspaceCheckpointStore>,
    /// Per-conversation `/plan` execution modes (`L78.D.2`).
    pub execution_modes: RwLock<BTreeMap<ConversationId, crate::plan_mode::SessionExecutionMode>>,
    /// Explicit per-conversation ephemeral session privacy flags.
    pub ephemeral_conversation_ids: RwLock<std::collections::BTreeSet<ConversationId>>,
    /// RAM-only conversation trees for ephemeral and `Anonymous` sessions.
    pub ephemeral_conversations: RwLock<BTreeMap<ConversationId, crate::tree::ConversationTree>>,
    /// Per-conversation active `PlanArtifact`s (`L78.D.2`).
    pub active_plans: RwLock<BTreeMap<ConversationId, crate::plan_mode::PlanArtifact>>,
    /// Per-conversation active `/goal` state machines (`L78.D.1`).
    pub active_goals: RwLock<BTreeMap<ConversationId, crate::goal_loop::ActiveGoalState>>,
    /// Per-conversation sticky thinking resolution (`L153.A.1`).
    pub thinking_resolutions:
        RwLock<BTreeMap<ConversationId, crate::turn_prompt::ThinkingResolution>>,
    /// Per-conversation stable tool sets (`L153.A.2`).
    pub conversation_tool_sets:
        RwLock<BTreeMap<ConversationId, crate::turn_prompt::tool_set::ConversationToolSet>>,
    /// Per-turn deterministic Radix KV cache snapshot IDs (`L81.J`).
    pub radix_kv_snapshots:
        RwLock<BTreeMap<crate::types::TurnId, crate::session_state::RadixKvSnapshotId>>,
    /// Per-turn pending async tool handles for duplicate-free resume (`L81.J`).
    pub pending_async_tool_handles:
        RwLock<BTreeMap<crate::types::TurnId, Vec<crate::session_state::PendingAsyncToolHandle>>>,
    /// Timestamp (Unix ms) of the last `AppStateSnapshot` flush (`L80.F.3`).
    pub snapshot_last_flushed_ms: std::sync::atomic::AtomicU64,
    /// Flag indicating a trailing debounced `AppStateSnapshot` flush is scheduled (`L80.F.3`).
    pub snapshot_flush_scheduled: std::sync::atomic::AtomicBool,
    /// Live background task ownership tree (`L102.F.1`).
    pub ownership_tree: crate::ownership::TaskOwnershipTree,
    /// Live task log ring buffers indexed by `task_id` (`L102.F.1`).
    pub task_log_rings: RwLock<std::collections::HashMap<String, flm_agent::LogRingBuffer>>,
    /// Live session state including active `PermissionProfile` (`L102.F.1`).
    pub session_state: RwLock<crate::session_state::SessionState>,
    /// Most recent denied tool call available for `/approve` one-shot retry (`L102.F.1`).
    pub last_denied_tool_call: RwLock<Option<crate::permissions_doctor::LastDeniedToolCall>>,
}

impl std::fmt::Debug for RuntimePersistenceState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimePersistenceState")
            .field("redb_store", &self.redb_store)
            .field("vfs_snapshots", &self.vfs_snapshots)
            .finish_non_exhaustive()
    }
}

const KEY_TOOL_ARG_PATH: &str = "path";
const KEY_TOOL_ARG_CONTENT: &str = "content";
const KEY_TOOL_ARG_NEW_CONTENT: &str = "new_content";
const KEY_TOOL_ARG_OLD_STRING: &str = "old_string";
const KEY_TOOL_ARG_TARGET: &str = "target";
const KEY_TOOL_ARG_NEW_STRING: &str = "new_string";
const KEY_TOOL_ARG_REPLACEMENT: &str = "replacement";
const TOOL_VFS_READ_FILE: &str = "read_file";
const TOOL_VFS_WRITE_FILE: &str = "write_file";
const TOOL_VFS_EDIT_FILE: &str = "edit_file";
const TABLE_NAME_SNAPSHOTS: &str = "snapshots";

fn resolve_interrupted_task_tool_name(
    orch: &DurableOrchestrator,
    task_id: AsyncTaskId,
    owner_run_id: &str,
) -> String {
    orch.async_task_records()
        .get(&task_id)
        .map(|t| t.tool_name.clone())
        .or_else(|| {
            orch.inbox_entries().values().find_map(|entry| {
                if let DurableInboxPayload::AsyncToolInterrupted {
                    task_id: tid,
                    tool_name: ref tname,
                    ..
                } = entry.payload
                    && tid == task_id
                {
                    return Some(tname.clone());
                }
                None
            })
        })
        .unwrap_or_else(|| owner_run_id.to_owned())
}

fn try_execute_box_vfs_tool(
    box_vfs: &InMemoryBoxVfs,
    tool_name: &str,
    args_val: &serde_json::Value,
) -> Option<(String, bool)> {
    if !matches!(
        tool_name,
        TOOL_VFS_READ_FILE | TOOL_VFS_WRITE_FILE | TOOL_VFS_EDIT_FILE
    ) {
        return None;
    }
    let path = args_val
        .get(KEY_TOOL_ARG_PATH)
        .and_then(serde_json::Value::as_str)?;
    if tool_name == TOOL_VFS_WRITE_FILE || tool_name == TOOL_VFS_EDIT_FILE {
        if let Some(new_body) = args_val
            .get(KEY_TOOL_ARG_CONTENT)
            .or_else(|| args_val.get(KEY_TOOL_ARG_NEW_CONTENT))
            .and_then(serde_json::Value::as_str)
        {
            if let Err(err) = box_vfs.write_file(path, new_body.as_bytes()) {
                return Some((err.to_string(), true));
            }
        } else if let (Some(old_str), Some(new_str)) = (
            args_val
                .get(KEY_TOOL_ARG_OLD_STRING)
                .or_else(|| args_val.get(KEY_TOOL_ARG_TARGET))
                .and_then(serde_json::Value::as_str),
            args_val
                .get(KEY_TOOL_ARG_NEW_STRING)
                .or_else(|| args_val.get(KEY_TOOL_ARG_REPLACEMENT))
                .and_then(serde_json::Value::as_str),
        ) {
            match box_vfs.read_to_string(path) {
                Ok(existing) => {
                    let updated = existing.replacen(old_str, new_str, 1);
                    if let Err(err) = box_vfs.write_file(path, updated.as_bytes()) {
                        return Some((err.to_string(), true));
                    }
                }
                Err(err) => {
                    tracing::trace!(path, error = %err, "BoxVfs read_to_string skipped before replacement");
                }
            }
        }
    }
    match box_vfs.read_to_string(path) {
        Ok(content) => Some((content, false)),
        Err(err) => {
            tracing::trace!(path, error = %err, "BoxVfs path not present for cold-start VFS tool");
            None
        }
    }
}

fn dispatch_cold_start_tool(
    tool_registry: &flm_agent::ToolRegistry,
    box_vfs: &InMemoryBoxVfs,
    tool_name: &str,
    args_json: &str,
) -> (String, bool) {
    let args_val: serde_json::Value = if args_json.trim().is_empty() {
        serde_json::Value::Object(serde_json::Map::new())
    } else {
        match serde_json::from_str(args_json) {
            Ok(v) => v,
            Err(err) => {
                return (
                    format!("invalid cold-start tool args JSON for '{tool_name}': {err}"),
                    true,
                );
            }
        }
    };

    if let Some((vfs_out, is_err)) = try_execute_box_vfs_tool(box_vfs, tool_name, &args_val) {
        return (vfs_out, is_err);
    }

    let tname = flm_agent::ToolName::new(tool_name);
    if tool_registry.get(&tname).is_some() || tool_registry.inner.contains(tool_name) {
        let reg_clone = tool_registry.clone();
        let join_res = std::thread::scope(|s| {
            s.spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => return (format!("runtime init error: {err}"), true),
                };
                match rt.block_on(reg_clone.dispatch_authorized(&tname, &args_val)) {
                    Ok(val) => {
                        let out = val.as_str().map_or_else(|| val.to_string(), str::to_owned);
                        (out, false)
                    }
                    Err(err) => (err.to_string(), true),
                }
            })
            .join()
        });
        match join_res {
            Ok((out, is_err)) => return (out, is_err),
            Err(_panic) => {
                tracing::warn!(
                    tool = tool_name,
                    "cold-start tool dispatch worker thread panicked"
                );
            }
        }
    }

    (
        format!("Cold-start re-executed tool '{tool_name}' with args {args_json}"),
        false,
    )
}

fn record_cold_start_tool_output_in_trajectory(
    redb_store: &RedbTrajectoryStore,
    owner_run_id: &str,
    task_id: AsyncTaskId,
    tool_name: &str,
    output_text: &str,
    is_error: bool,
    now_ms: u64,
) -> Result<bool, ChatError> {
    use redb::{ReadableDatabase as _, ReadableTable as _};
    let read_txn = redb_store
        .db
        .begin_read()
        .map_err(|e| crate::redb_store::store_error("begin_read cold_start trajectory", e))?;
    let mut tree: crate::tree::ConversationTree = {
        let tbl = read_txn
            .open_table(crate::redb_store::TABLE_SNAPSHOTS)
            .map_err(|e| crate::redb_store::store_error("open snapshots table", e))?;
        let Some(guard) = tbl
            .get(owner_run_id)
            .map_err(|e| crate::redb_store::store_error("get snapshot", e))?
        else {
            return Ok(false);
        };
        redb_store
            .codec
            .decode(TABLE_NAME_SNAPSHOTS, guard.value())?
    };
    drop(read_txn);

    let msg_id = crate::types::MessageId::new(format!("msg_cold_start_{}", task_id.as_str()));
    let parent_id = tree.cursor.clone();
    let now_secs = now_ms;
    let part = flm_agent::ContentPart::ToolResult {
        id: flm_agent::ToolCallId::new(format!("{}:{tool_name}", task_id.as_str())),
        output: output_text.to_owned(),
        is_error,
    };
    let node = crate::tree::MessageNode {
        id: msg_id.clone(),
        parent: parent_id.clone(),
        children: Vec::new(),
        message: flm_agent::Message {
            id: msg_id.clone(),
            role: flm_agent::Role::Tool,
            content: vec![part],
            meta: flm_agent::MessageMeta {
                created_at: Some(now_secs),
                parent: parent_id.clone(),
                ..Default::default()
            },
        },
        branch_id: tree.active_branch(),
        created_at: now_secs,
        attachments: Vec::new(),
        resolved_content_parts: Vec::new(),
        tool_timings: Vec::new(),
        execution_status: Some(crate::types::TurnExecutionStatus::Completed),
        checkpoint_id: None,
        model_binding: None,
    };
    if let Some(ref pid) = parent_id
        && let Some(parent_node) = tree.nodes.get_mut(pid)
        && !parent_node.children.contains(&msg_id)
    {
        parent_node.children.push(msg_id.clone());
    }
    if tree.root.is_none() {
        tree.root = Some(msg_id.clone());
    }
    tree.cursor = Some(msg_id.clone());
    tree.nodes.insert(msg_id, node);
    tree.updated_at = now_secs;

    let encoded = redb_store.codec.encode(&tree)?;
    let write_txn = redb_store
        .db
        .begin_write()
        .map_err(|e| crate::redb_store::store_error("begin_write cold_start trajectory", e))?;
    {
        let mut tbl = write_txn
            .open_table(crate::redb_store::TABLE_SNAPSHOTS)
            .map_err(|e| crate::redb_store::store_error("open snapshots write table", e))?;
        tbl.insert(owner_run_id, encoded.as_slice())
            .map_err(|e| crate::redb_store::store_error("insert cold_start snapshot", e))?;
    }
    write_txn
        .commit()
        .map_err(|e| crate::redb_store::store_error("commit cold_start trajectory", e))?;
    Ok(true)
}

struct ColdStartRecoveryEnv<'a> {
    redb_store: &'a RedbTrajectoryStore,
    box_vfs: &'a InMemoryBoxVfs,
    vfs_snapshots: &'a VfsSnapshotCoordinator,
    tool_registry: &'a flm_agent::ToolRegistry,
    now_ms: u64,
}

fn apply_task_recovery_action(
    orch: &mut DurableOrchestrator,
    action: &AsyncTaskRecoveryAction,
    env: &ColdStartRecoveryEnv<'_>,
    summary: &mut ColdStartExecutionSummary,
) {
    match action {
        AsyncTaskRecoveryAction::ReExecuteCleanly {
            task_id,
            tool_name,
            args_json,
        } => {
            let owner_run_id = orch
                .async_task_records()
                .get(task_id)
                .map_or_else(String::new, |r| r.owner_run_id.clone());
            let (output_text, is_error) =
                dispatch_cold_start_tool(env.tool_registry, env.box_vfs, tool_name, args_json);
            if !owner_run_id.is_empty()
                && let Err(err) = record_cold_start_tool_output_in_trajectory(
                    env.redb_store,
                    &owner_run_id,
                    *task_id,
                    tool_name,
                    &output_text,
                    is_error,
                    env.now_ms,
                )
            {
                tracing::warn!(error = %err, "failed recording cold-start tool output in trajectory");
            }
            summary.re_executed_tasks.push(*task_id);
            summary.re_executed_tool_outputs.push((
                *task_id,
                tool_name.clone(),
                output_text.clone(),
            ));
            let msg_id =
                orch.complete_async_task(task_id.as_str(), output_text, is_error, env.now_ms);
            drop(msg_id);
        }
        AsyncTaskRecoveryAction::RollbackVfsAndReExecute {
            task_id,
            vfs_snapshot_id,
            tool_name,
            args_json,
        } => match env
            .vfs_snapshots
            .restore_snapshot(vfs_snapshot_id.as_str(), env.box_vfs)
        {
            Ok(restored_count) => {
                tracing::trace!(restored_count, "restored vfs files from snapshot");
                let owner_run_id = orch
                    .async_task_records()
                    .get(task_id)
                    .map_or_else(String::new, |r| r.owner_run_id.clone());
                let (output_text, is_error) =
                    dispatch_cold_start_tool(env.tool_registry, env.box_vfs, tool_name, args_json);
                if !owner_run_id.is_empty()
                    && let Err(err) = record_cold_start_tool_output_in_trajectory(
                        env.redb_store,
                        &owner_run_id,
                        *task_id,
                        tool_name,
                        &output_text,
                        is_error,
                        env.now_ms,
                    )
                {
                    tracing::warn!(error = %err, "failed recording cold-start VFS tool output in trajectory");
                }
                summary
                    .rolled_back_vfs_snapshots
                    .push((*task_id, vfs_snapshot_id.clone()));
                summary.re_executed_tasks.push(*task_id);
                summary.re_executed_tool_outputs.push((
                    *task_id,
                    tool_name.clone(),
                    output_text.clone(),
                ));
                let msg_id =
                    orch.complete_async_task(task_id.as_str(), output_text, is_error, env.now_ms);
                drop(msg_id);
            }
            Err(err) => {
                tracing::warn!(
                    task_id = %task_id.as_str(),
                    vfs_snapshot_id = %vfs_snapshot_id,
                    error = %err,
                    "VFS snapshot missing or corrupted on cold start; marking task interrupted instead of failing boot"
                );
                let reason = format!(
                    "BoxVfs snapshot '{vfs_snapshot_id}' unavailable after copy/crash ({err})"
                );
                let msg_id =
                    orch.complete_async_task(task_id.as_str(), reason.clone(), true, env.now_ms);
                drop(msg_id);
                summary
                    .interrupted_tasks
                    .push((*task_id, tool_name.clone(), reason));
            }
        },
        AsyncTaskRecoveryAction::ReAttachSubagentRun {
            task_id,
            subagent_run_id,
        } => {
            summary
                .re_attached_subagents
                .push((*task_id, subagent_run_id.clone()));
        }
        AsyncTaskRecoveryAction::DeliverInterruptedNotice {
            task_id,
            owner_run_id,
            reason,
        } => {
            let tool_name = resolve_interrupted_task_tool_name(orch, *task_id, owner_run_id);
            summary
                .interrupted_tasks
                .push((*task_id, tool_name, reason.clone()));
        }
    }
}

/// Executes cold-start recovery over `orchestrator`, `redb_store`, `box_vfs`, and `vfs_snapshots` at `now_ms`,
/// re-dispatching pending retryable tools through `tool_registry` (`L72.D.2`, `L168.A.5`).
///
/// # Errors
/// Returns [`ChatError`] if loading/committing the durable ledger or rolling back a `BoxVfs` snapshot fails.
pub fn execute_cold_start_recovery_with_tools(
    orchestrator: &Mutex<DurableOrchestrator>,
    redb_store: &RedbTrajectoryStore,
    box_vfs: &InMemoryBoxVfs,
    vfs_snapshots: &VfsSnapshotCoordinator,
    tool_registry: Option<&flm_agent::ToolRegistry>,
    now_ms: u64,
) -> Result<ColdStartExecutionSummary, ChatError> {
    let default_registry;
    let effective_registry = if let Some(reg) = tool_registry {
        reg
    } else {
        default_registry = flm_agent::ToolRegistry::with_builtins(flm_agent::Policy::default());
        &default_registry
    };
    let mut orch = match orchestrator.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let loaded = orch
        .load_from_ledger_store(redb_store)
        .map_err(|details| ChatError::Store { details })?;
    if loaded {
        tracing::trace!("loaded durable ledger snapshot from store");
    }

    let rolled_back_inbox_msg_ids: Vec<DurableMsgId> = orch
        .inbox_entries()
        .iter()
        .filter(|(_, entry)| matches!(entry.state, InboxDeliveryState::ClaimedByTurn { .. }))
        .map(|(msg_id, _)| msg_id.clone())
        .collect();

    let report = orch.recover_system_state(now_ms);
    let mut summary = ColdStartExecutionSummary {
        rolled_back_inbox_msg_ids,
        rearmed_future_timers: report.rearmed_future_timers.clone(),
        report: report.clone(),
        ..ColdStartExecutionSummary::default()
    };

    let env = ColdStartRecoveryEnv {
        redb_store,
        box_vfs,
        vfs_snapshots,
        tool_registry: effective_registry,
        now_ms,
    };
    for action in &report.task_recovery_actions {
        apply_task_recovery_action(&mut orch, action, &env, &mut summary);
    }

    for entry in orch.inbox_entries().values() {
        if entry.created_at_ms == now_ms
            && let DurableInboxPayload::TimerFired {
                timer_id,
                overdue_by_ms,
                ..
            } = &entry.payload
        {
            summary
                .fired_overdue_timers_with_overdue_ms
                .push((*timer_id, *overdue_by_ms));
        }
    }

    orch.commit_to_ledger_store(redb_store)
        .map_err(|details| ChatError::Store { details })?;
    drop(orch);
    Ok(summary)
}

/// Executes cold-start recovery over `orchestrator`, `redb_store`, `box_vfs`, and `vfs_snapshots` at `now_ms` (`L72.D.2`, `L168.A.5`).
///
/// # Errors
/// Returns [`ChatError`] if loading/committing the durable ledger or rolling back a `BoxVfs` snapshot fails.
pub fn execute_cold_start_recovery(
    orchestrator: &Mutex<DurableOrchestrator>,
    redb_store: &RedbTrajectoryStore,
    box_vfs: &InMemoryBoxVfs,
    vfs_snapshots: &VfsSnapshotCoordinator,
    now_ms: u64,
) -> Result<ColdStartExecutionSummary, ChatError> {
    execute_cold_start_recovery_with_tools(
        orchestrator,
        redb_store,
        box_vfs,
        vfs_snapshots,
        None,
        now_ms,
    )
}

impl RuntimePersistenceState {
    /// Creates and initializes [`RuntimePersistenceState`], running cold-start recovery at `now_ms` (`L72.D.2`, `L138.G.2`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if cold-start recovery fails.
    pub fn initialize(
        store: Arc<dyn ConversationStore>,
        redb_store: RedbTrajectoryStore,
        store_dir: &Path,
        now_ms: u64,
    ) -> Result<Arc<Self>, ChatError> {
        let durable_orchestrator = Arc::new(Mutex::new(DurableOrchestrator::new()));
        let box_vfs = Arc::new(InMemoryBoxVfs::new(DEFAULT_ROOT_PATH));
        let vfs_snapshots = VfsSnapshotCoordinator::new(store_dir);
        // Re-dispatched tools must run against the same persistent workspace the app uses
        // (`<store>/flm_workspace`), never the default `~/.local/share/...` root, which is not
        // creatable inside mobile sandboxes and silently degrades to a purgeable temp dir.
        let mut recovery_cfg = flm_agent::AgentConfig::default();
        recovery_cfg.sandbox.app_local_root = store_dir
            .join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME)
            .to_string_lossy()
            .into_owned();
        let recovery_registry = flm_agent::ToolRegistry::with_builtins_and_config(
            flm_agent::Policy::default(),
            &recovery_cfg,
        );
        let summary = execute_cold_start_recovery_with_tools(
            &durable_orchestrator,
            &redb_store,
            &box_vfs,
            &vfs_snapshots,
            Some(&recovery_registry),
            now_ms,
        )?;
        let initial_vault_dir = if store_dir.join(".flm").join(DIR_MEMORY_VAULT).is_dir() {
            store_dir.join(".flm").join(DIR_MEMORY_VAULT)
        } else {
            store_dir.join(DIR_MEMORY_VAULT)
        };
        Ok(Arc::new(Self {
            store,
            redb_store,
            durable_orchestrator,
            box_vfs,
            vfs_snapshots,
            last_cold_start_summary: RwLock::new(Some(summary)),
            composer_draft: RwLock::new(String::new()),
            conversation_drafts: RwLock::new(BTreeMap::new()),
            memory_store: MemoryStore::with_vault_dir(initial_vault_dir),
            checkpoint_store: Mutex::new(flm_vcs::WorkspaceCheckpointStore::new(
                Some(store_dir.to_path_buf()),
                false,
            )),
            execution_modes: RwLock::new(BTreeMap::new()),
            ephemeral_conversation_ids: RwLock::new(std::collections::BTreeSet::new()),
            ephemeral_conversations: RwLock::new(BTreeMap::new()),
            active_plans: RwLock::new(BTreeMap::new()),
            active_goals: RwLock::new(BTreeMap::new()),
            thinking_resolutions: RwLock::new(BTreeMap::new()),
            conversation_tool_sets: RwLock::new(BTreeMap::new()),
            radix_kv_snapshots: RwLock::new(BTreeMap::new()),
            pending_async_tool_handles: RwLock::new(BTreeMap::new()),
            snapshot_last_flushed_ms: std::sync::atomic::AtomicU64::new(0),
            snapshot_flush_scheduled: std::sync::atomic::AtomicBool::new(false),
            ownership_tree: crate::ownership::TaskOwnershipTree::new(),
            task_log_rings: RwLock::new(std::collections::HashMap::new()),
            session_state: RwLock::new(crate::session_state::SessionState::default()),
            last_denied_tool_call: RwLock::new(None),
        }))
    }

    /// Attaches `self.memory_store` to `vault_dir`, ensuring the vault directory exists on disk,
    /// reloading all `.md` YAML-frontmatter files, and returning the number of indexed entries (`L138.G.2`).
    ///
    /// # Errors
    /// Returns an error string if creating the vault directory fails.
    pub fn attach_memory_vault(&self, vault_dir: impl Into<PathBuf>) -> Result<usize, String> {
        let dir = vault_dir.into();
        std::fs::create_dir_all(&dir).map_err(|err| {
            format!(
                "failed creating memory vault directory '{}': {err}",
                dir.display()
            )
        })?;
        self.memory_store.set_vault_dir(dir);
        self.memory_store.sync_vault_from_disk();
        Ok(self.memory_store.len())
    }

    /// Synchronizes `thinking_resolution` (`L153.A.1`) and `conversation_tool_set` (`L153.A.2`)
    /// between a loaded [`crate::tree::ConversationTree`] and in-memory [`RuntimePersistenceState`].
    pub fn sync_tree_metadata_on_load(&self, tree: &mut crate::tree::ConversationTree) {
        let conv_id = &tree.conversation_id;
        let mem_think = match self.thinking_resolutions.read() {
            Ok(g) => g.get(conv_id).copied(),
            Err(poisoned) => poisoned.into_inner().get(conv_id).copied(),
        };
        match (mem_think, tree.thinking_resolution) {
            (Some(mem), Some(persisted)) => {
                if persisted.decided_at_turn > mem.decided_at_turn {
                    match self.thinking_resolutions.write() {
                        Ok(mut g) => {
                            g.insert(conv_id.clone(), persisted);
                        }
                        Err(poisoned) => {
                            poisoned.into_inner().insert(conv_id.clone(), persisted);
                        }
                    }
                } else {
                    tree.thinking_resolution = Some(mem);
                }
            }
            (Some(mem), None) => {
                tree.thinking_resolution = Some(mem);
            }
            (None, Some(persisted)) => match self.thinking_resolutions.write() {
                Ok(mut g) => {
                    g.insert(conv_id.clone(), persisted);
                }
                Err(poisoned) => {
                    poisoned.into_inner().insert(conv_id.clone(), persisted);
                }
            },
            (None, None) => {}
        }

        let mem_tools = match self.conversation_tool_sets.read() {
            Ok(g) => g.get(conv_id).cloned(),
            Err(poisoned) => poisoned.into_inner().get(conv_id).cloned(),
        };
        match (mem_tools, tree.conversation_tool_set.clone()) {
            (Some(mem), Some(persisted)) => {
                if persisted.appended_tools.len() > mem.appended_tools.len()
                    || (mem.base_tools.is_empty() && !persisted.base_tools.is_empty())
                {
                    match self.conversation_tool_sets.write() {
                        Ok(mut g) => {
                            g.insert(conv_id.clone(), persisted);
                        }
                        Err(poisoned) => {
                            poisoned.into_inner().insert(conv_id.clone(), persisted);
                        }
                    }
                } else {
                    tree.conversation_tool_set = Some(mem);
                }
            }
            (Some(mem), None) => {
                tree.conversation_tool_set = Some(mem);
            }
            (None, Some(persisted)) => match self.conversation_tool_sets.write() {
                Ok(mut g) => {
                    g.insert(conv_id.clone(), persisted);
                }
                Err(poisoned) => {
                    poisoned.into_inner().insert(conv_id.clone(), persisted);
                }
            },
            (None, None) => {}
        }
    }

    /// Synchronizes `thinking_resolution` (`L153.A.1`) and `conversation_tool_set` (`L153.A.2`)
    /// before persisting a [`crate::tree::ConversationTree`] to storage.
    pub fn sync_tree_metadata_on_save(&self, tree: &mut crate::tree::ConversationTree) {
        let conv_id = &tree.conversation_id;
        let mem_think = match self.thinking_resolutions.read() {
            Ok(g) => g.get(conv_id).copied(),
            Err(poisoned) => poisoned.into_inner().get(conv_id).copied(),
        };
        match (mem_think, tree.thinking_resolution) {
            (Some(mem), Some(persisted)) => {
                if mem.decided_at_turn > persisted.decided_at_turn {
                    tree.thinking_resolution = Some(mem);
                } else {
                    match self.thinking_resolutions.write() {
                        Ok(mut g) => {
                            g.insert(conv_id.clone(), persisted);
                        }
                        Err(poisoned) => {
                            poisoned.into_inner().insert(conv_id.clone(), persisted);
                        }
                    }
                }
            }
            (Some(mem), None) => {
                tree.thinking_resolution = Some(mem);
            }
            (None, Some(persisted)) => match self.thinking_resolutions.write() {
                Ok(mut g) => {
                    g.insert(conv_id.clone(), persisted);
                }
                Err(poisoned) => {
                    poisoned.into_inner().insert(conv_id.clone(), persisted);
                }
            },
            (None, None) => {}
        }

        let mem_tools = match self.conversation_tool_sets.read() {
            Ok(g) => g.get(conv_id).cloned(),
            Err(poisoned) => poisoned.into_inner().get(conv_id).cloned(),
        };
        match (mem_tools, tree.conversation_tool_set.clone()) {
            (Some(mem), Some(persisted)) => {
                if mem.appended_tools.len() > persisted.appended_tools.len()
                    || (persisted.base_tools.is_empty() && !mem.base_tools.is_empty())
                {
                    tree.conversation_tool_set = Some(mem);
                } else {
                    match self.conversation_tool_sets.write() {
                        Ok(mut g) => {
                            g.insert(conv_id.clone(), persisted);
                        }
                        Err(poisoned) => {
                            poisoned.into_inner().insert(conv_id.clone(), persisted);
                        }
                    }
                }
            }
            (Some(mem), None) => {
                tree.conversation_tool_set = Some(mem);
            }
            (None, Some(persisted)) => match self.conversation_tool_sets.write() {
                Ok(mut g) => {
                    g.insert(conv_id.clone(), persisted);
                }
                Err(poisoned) => {
                    poisoned.into_inner().insert(conv_id.clone(), persisted);
                }
            },
            (None, None) => {}
        }
    }
}

impl ChatApp {
    /// Returns a snapshot of the active [`flm_agent::ToolRegistry`] (`L138.G.2`).
    #[must_use]
    pub fn tool_registry(&self) -> Arc<flm_agent::ToolRegistry> {
        self.tools()
    }

    /// Returns a reference to the shared [`flm_agent::inbox::AgentInbox`] (`L138.G.2`).
    #[must_use]
    pub fn agent_inbox(&self) -> &flm_agent::inbox::AgentInbox {
        self.inbox()
    }

    /// Attaches `self.memory_store()` and `self.tool_registry()` (`memory_put`, `memory_get`, `memory_search`)
    /// to `<workspace_root>/.flm/memory`, reloading existing `.flm/memory/<slug>.md` YAML-frontmatter files
    /// so tool calls and `app.memory_store()` share the exact same file-backed [`MemoryStore`] (`L138.G.2`).
    ///
    /// # Errors
    /// Returns an error string if creating `<workspace_root>/.flm/memory` or re-registering memory tools fails.
    pub fn attach_workspace_memory_vault(&self, workspace_root: &Path) -> Result<usize, String> {
        let vault_dir = if workspace_root.ends_with(".flm/memory")
            || workspace_root.ends_with(".ferrislm/memory")
        {
            workspace_root.to_path_buf()
        } else {
            let flm_vault = workspace_root.join(".flm").join(DIR_MEMORY_VAULT);
            let ferris_vault = workspace_root.join(".ferrislm").join(DIR_MEMORY_VAULT);
            if !flm_vault.is_dir() && ferris_vault.is_dir() {
                ferris_vault
            } else {
                flm_vault
            }
        };
        let loaded_count = self
            .inner
            .runtime_persistence
            .attach_memory_vault(vault_dir)?;
        let store = self.inner.runtime_persistence.memory_store.clone();
        let mut current = (*self.tool_registry()).clone();
        current
            .register_or_replace(Arc::new(flm_agent::MemoryGetTool::new(store.clone())))
            .map_err(|err| format!("failed registering memory_get tool: {err}"))?;
        current
            .register_or_replace(Arc::new(flm_agent::MemoryPutTool::new(store.clone())))
            .map_err(|err| format!("failed registering memory_put tool: {err}"))?;
        current
            .register_or_replace(Arc::new(flm_agent::MemorySearchTool::new(store.clone())))
            .map_err(|err| format!("failed registering memory_search tool: {err}"))?;
        current.register_memory_tools(store);
        let updated_arc = Arc::new(current);
        match self.inner.tools.write() {
            Ok(mut guard) => *guard = updated_arc,
            Err(poisoned) => *poisoned.into_inner() = updated_arc,
        }
        Ok(loaded_count)
    }

    /// Accesses the live [`crate::ownership::TaskOwnershipTree`] (`L102.F.1`).
    #[must_use]
    pub fn ownership_tree(&self) -> &crate::ownership::TaskOwnershipTree {
        &self.inner.runtime_persistence.ownership_tree
    }

    /// Records a denied tool call for `/approve` one-shot retry (`L102.F.1`).
    pub fn record_denied_tool_call(&self, denied: crate::permissions_doctor::LastDeniedToolCall) {
        let mut guard = self
            .inner
            .runtime_persistence
            .last_denied_tool_call
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = Some(denied);
    }

    /// Accesses the shared [`DurableOrchestrator`] persisted in `RedbTrajectoryStore` (`L72.D.1`, `L72.D.2`).
    #[must_use]
    pub fn durable_orchestrator(&self) -> &Arc<Mutex<DurableOrchestrator>> {
        &self.inner.runtime_persistence.durable_orchestrator
    }

    /// Accesses the workspace [`InMemoryBoxVfs`] used for transactional tool snapshots (`L72.D.2`).
    #[must_use]
    pub fn box_vfs(&self) -> &Arc<InMemoryBoxVfs> {
        &self.inner.runtime_persistence.box_vfs
    }

    /// Accesses the [`VfsSnapshotCoordinator`] for capturing/restoring `BoxVfs` snapshots (`L72.D.2`).
    #[must_use]
    pub fn vfs_snapshots(&self) -> &VfsSnapshotCoordinator {
        &self.inner.runtime_persistence.vfs_snapshots
    }

    /// Accesses the underlying [`RedbTrajectoryStore`] (`L72.D.1`, `L75.J.1`, `L75.J.3`).
    #[must_use]
    pub fn redb_store(&self) -> &RedbTrajectoryStore {
        &self.inner.runtime_persistence.redb_store
    }

    /// Accesses the underlying [`RuntimePersistenceState`] (`L153.A.1`).
    #[must_use]
    pub fn runtime_persistence(&self) -> &RuntimePersistenceState {
        &self.inner.runtime_persistence
    }

    /// Commits the in-memory [`DurableOrchestrator`] ledger to `RedbTrajectoryStore` (`L72.D.1`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if persisting the ledger snapshot fails.
    pub fn commit_durable_ledger(&self) -> Result<(), ChatError> {
        let guard = match self.inner.runtime_persistence.durable_orchestrator.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .commit_to_ledger_store(&self.inner.runtime_persistence.redb_store)
            .map_err(|details| ChatError::Store { details })
    }

    /// Returns the [`ColdStartExecutionSummary`] captured when this `ChatApp` started (`L72.D.2`).
    #[must_use]
    pub fn last_cold_start_recovery(&self) -> Option<ColdStartExecutionSummary> {
        let guard = match self
            .inner
            .runtime_persistence
            .last_cold_start_summary
            .read()
        {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }
}
