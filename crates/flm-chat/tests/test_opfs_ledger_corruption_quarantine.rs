// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for OPFS JSON durable ledger corruption quarantine and salvage (`L72.D.1`, `L73.E.1`).
#![cfg(test)]

use flm_agent::{
    AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState, DurableLedgerStore,
    SubagentRunId, ToolIdempotencyClass,
};
use flm_chat::OpfsIndexedDbLedgerStore;

const CORRUPTED_OPFS_DATA: &str = r#"{
    "permission_grants": {},
    "ledger": {
        "scheduled_timers": {},
        "async_tasks": {
            "task_0001": {
                "task_id": "task_0001",
                "owner_run_id": "run_01",
                "tool_name": "list_dir",
                "kind": { "kind": "tool_call", "tool_name": "list_dir" },
                "args_json": "{}",
                "idempotency": "IdempotentRetryable",
                "live_output_tail": "ok",
                "state": "Running",
                "started_at_ms": 1000
            }
        }
    }
}
[GARBAGE BYTES TRUNCATED AT EOF"#;

#[test]
fn test_opfs_ledger_quarantines_corrupted_file_and_salvages_records() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let ledger_path = temp_dir.path().join("durable_ledger_opfs.json");
    let corrupt_quarantine_path = temp_dir.path().join("durable_ledger_opfs.json.corrupt");

    // Write a partially corrupted JSON file simulating an aborted write / power cut / partial copy.
    std::fs::write(&ledger_path, CORRUPTED_OPFS_DATA.as_bytes())
        .expect("write corrupted ledger file");

    assert!(ledger_path.is_file(), "Original ledger file must exist");
    assert!(
        !corrupt_quarantine_path.exists(),
        "Quarantine backup must not exist initially"
    );

    // Open store in directory: should detect corruption, quarantine to .corrupt, and salvage valid records.
    let store = OpfsIndexedDbLedgerStore::open_in_dir(temp_dir.path())
        .expect("open_in_dir must succeed via salvage");

    // Verify quarantine backup was created.
    assert!(
        corrupt_quarantine_path.is_file(),
        "Corrupted ledger must be quarantined to .corrupt"
    );

    // Verify original file was replaced with clean flushed JSON.
    assert!(
        ledger_path.is_file(),
        "New salvaged ledger must be flushed to original path"
    );

    // Verify valid salvaged record is accessible.
    let task_valid_01 = AsyncTaskId::parse("task_0001").expect("valid salvaged task id");
    let snap = store
        .load_ledger_snapshot()
        .expect("load ledger snapshot")
        .expect("salvaged snapshot present");
    assert!(
        snap.async_tasks.contains_key(&task_valid_01),
        "Valid task_0001 must be salvaged from corrupt file"
    );

    // Verify we can continue to write to the salvaged store.
    let task_id = AsyncTaskId::parse("task_0002").expect("valid task id");
    let sub_id = SubagentRunId::parse("sub_0002").expect("valid sub id");
    store
        .upsert_async_task(&DurableAsyncTaskRecord {
            task_id,
            owner_run_id: "run_fresh".to_owned(),
            tool_name: "spawn_subagent".to_owned(),
            kind: AsyncTaskKind::Subagent {
                subagent_run_id: sub_id,
                trajectory_id: "traj_fresh".to_owned(),
                role: "Fresh Worker".to_owned(),
                model_id: "edge0-8b".to_owned(),
                steps_completed: 1,
                max_steps: 5,
                last_tool_called: None,
            },
            args_json: "{}".to_owned(),
            idempotency: ToolIdempotencyClass::SubagentExecution,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            workspace_context: None,
            live_output_tail: "running\n".to_owned(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_000,
        })
        .expect("upsert fresh async task to salvaged store");

    // Reopen store from disk and assert both salvaged and fresh records persist.
    let reopened = OpfsIndexedDbLedgerStore::open_in_dir(temp_dir.path())
        .expect("reopen store from clean flushed file");
    let reopened_snap = reopened
        .load_ledger_snapshot()
        .expect("load reopened snapshot")
        .expect("reopened snapshot present");
    assert!(reopened_snap.async_tasks.contains_key(&task_valid_01));
    assert!(reopened_snap.async_tasks.contains_key(&task_id));
}
