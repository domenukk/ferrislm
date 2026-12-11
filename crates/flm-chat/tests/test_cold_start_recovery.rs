// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L72.D.2`: Wire `ColdStartRecoveryReport` into real application startup
//! (`crates/flm-chat/src/app_mount.rs`, `crates/flm-chat/src/cold_start.rs`).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    AsyncTaskId, AsyncTaskKind, BackendCaps, DurableAsyncTaskRecord, DurableAsyncTaskState,
    DurableInboxPayload, DurableOrchestrator, DurableTimerRecord, DurableTimerState, ExecutionPath,
    GenerateFuture, GenerateRequest, InboxDeliveryState, InferenceBackend, SubagentRunId,
    TimerCancelCondition, TimerId, TokenCount, ToolIdempotencyClass,
};
use flm_box::{BoxVfs, DEFAULT_ROOT_PATH, InMemoryBoxVfs};
use flm_chat::{
    ChatApp, ChatConfig, RedbTrajectoryStore, VfsSnapshotCoordinator, execute_cold_start_recovery,
};

#[derive(Debug)]
struct NoopBackend {
    caps: BackendCaps,
}

impl NoopBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(8_192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for NoopBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("unused in cold start test".to_owned()) })
    }
}

#[tokio::test]
async fn test_cold_start_recovery_all_idempotency_classes_inbox_vfs_and_timers() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp_dir.path();

    let task_idempotent = AsyncTaskId::parse("task_1001").expect("task_1001");
    let task_vfs_mut = AsyncTaskId::parse("task_1002").expect("task_1002");
    let task_subagent = AsyncTaskId::parse("task_1003").expect("task_1003");
    let task_external = AsyncTaskId::parse("task_1004").expect("task_1004");
    let overdue_timer = TimerId::parse("tmr_2001").expect("tmr_2001");
    let future_timer = TimerId::parse("tmr_2002").expect("tmr_2002");

    // 1. Simulate pre-crash session with:
    //    - BoxVfs clean file snapshot ("vfs_snap_clean") followed by a partial dirty write before crash
    //    - ClaimedByTurn inbox message
    //    - All 4 ToolIdempotencyClass tasks in Running state
    //    - 1 overdue timer and 1 future timer
    {
        let redb_store = RedbTrajectoryStore::open(store_dir)
            .await
            .expect("open redb store");
        let vfs = InMemoryBoxVfs::new(DEFAULT_ROOT_PATH);
        vfs.write_file("/workspace/src/lib.rs", b"pub fn clean() -> u32 { 42 }\n")
            .expect("write clean file");
        let vfs_snapshots = VfsSnapshotCoordinator::new(store_dir);
        vfs_snapshots
            .capture_snapshot("vfs_snap_clean", &vfs)
            .expect("capture pre-edit VFS snapshot");

        // Simulate partial/corrupted mid-tool write before crash
        vfs.write_file("/workspace/src/lib.rs", b"pub fn CORRUPTED_PARTIAL_WRITE")
            .expect("write dirty file");

        let mut orch = DurableOrchestrator::new();
        let msg_id = orch.enqueue_inbox_message(
            "run_main",
            DurableInboxPayload::PeerAgentMessage {
                sender_id: "user".to_owned(),
                sender_model_id: "user".to_owned(),
                interrupt: false,
                content: "Ensure clean rollback".to_owned(),
            },
            1_000,
        );
        let claimed = orch.claim_pending_inbox_messages("run_main", "turn_crashed_99", 1_050);
        assert_eq!(claimed.len(), 1);
        assert_eq!(claimed[0].msg_id, msg_id);

        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_idempotent,
            owner_run_id: "run_main".to_owned(),
            tool_name: "wikipedia".to_owned(),
            kind: AsyncTaskKind::ToolCall {
                tool_name: "wikipedia".to_owned(),
            },
            args_json: r#"{"query":"Rust language"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::IdempotentRetryable,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_100,
            workspace_context: None,
        });

        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_vfs_mut,
            owner_run_id: "run_main".to_owned(),
            tool_name: "edit_file".to_owned(),
            kind: AsyncTaskKind::ToolCall {
                tool_name: "edit_file".to_owned(),
            },
            args_json: r#"{"path":"/workspace/src/lib.rs"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::MutatingWithVfsSnapshot,
            pre_edit_vfs_snapshot_id: Some("vfs_snap_clean".to_owned()),
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_110,
            workspace_context: None,
        });

        let sub_child_id = SubagentRunId::parse("sub_0077c0ffee").expect("valid sub id");
        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_subagent,
            owner_run_id: "run_main".to_owned(),
            tool_name: "spawn_subagent".to_owned(),
            kind: AsyncTaskKind::Subagent {
                subagent_run_id: sub_child_id,
                trajectory_id: "traj_child_77".to_owned(),
                role: "Auditor".to_owned(),
                model_id: "edge0-8b".to_owned(),
                steps_completed: 0,
                max_steps: 10,
                last_tool_called: None,
            },
            args_json: r#"{"role":"Auditor"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::SubagentExecution,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: Some(sub_child_id.as_str().to_owned()),
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_120,
            workspace_context: None,
        });

        orch.register_async_task(DurableAsyncTaskRecord {
            task_id: task_external,
            owner_run_id: "run_main".to_owned(),
            tool_name: "http_post_webhook".to_owned(),
            kind: AsyncTaskKind::ToolCall {
                tool_name: "http_post_webhook".to_owned(),
            },
            args_json: r#"{"url":"https://api.example.com/charge"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::ExternalSideEffect,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_130,
            workspace_context: None,
        });

        orch.schedule_timer(DurableTimerRecord {
            timer_id: overdue_timer.as_str().to_owned(),
            owner_run_id: "run_main".to_owned(),
            fire_at_unix_ms: 6_000,
            repeat_interval_ms: None,
            prompt: "Overdue check-in".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });

        orch.schedule_timer(DurableTimerRecord {
            timer_id: future_timer.as_str().to_owned(),
            owner_run_id: "run_main".to_owned(),
            fire_at_unix_ms: 4_000_000_000_000,
            repeat_interval_ms: None,
            prompt: "Future reminder".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });

        orch.commit_to_ledger_store(&redb_store)
            .expect("commit pre-crash state to redb");
    }

    // 2. Cold-start recovery at deterministic timestamp `now_ms = 10_000` (and verify ChatApp::open wiring).
    let redb_store = RedbTrajectoryStore::open(store_dir)
        .await
        .expect("reopen redb_store");
    let box_vfs = InMemoryBoxVfs::new(DEFAULT_ROOT_PATH);
    box_vfs
        .write_file("/workspace/src/lib.rs", b"pub fn CORRUPTED_PARTIAL_WRITE")
        .expect("seed dirty file before recovery");
    let vfs_snapshots = VfsSnapshotCoordinator::new(store_dir);
    let orch_mutex = std::sync::Mutex::new(DurableOrchestrator::new());

    let summary =
        execute_cold_start_recovery(&orch_mutex, &redb_store, &box_vfs, &vfs_snapshots, 10_000)
            .expect("execute_cold_start_recovery at t=10_000");

    // Verify 1: ClaimedByTurn inbox message rolled back to Pending
    assert_eq!(summary.report.rolled_back_inbox_messages, 1);
    assert_eq!(summary.rolled_back_inbox_msg_ids.len(), 1);

    // Verify 2: IdempotentRetryable & MutatingWithVfsSnapshot re-executed
    assert!(summary.re_executed_tasks.contains(&task_idempotent));
    assert!(summary.re_executed_tasks.contains(&task_vfs_mut));

    // Verify 3: BoxVfs snapshot rolled back before re-executing MutatingWithVfsSnapshot
    assert_eq!(
        summary.rolled_back_vfs_snapshots,
        vec![(task_vfs_mut, "vfs_snap_clean".to_owned())]
    );
    let restored_file = box_vfs
        .read_to_string("/workspace/src/lib.rs")
        .expect("read restored VFS file");
    assert_eq!(restored_file, "pub fn clean() -> u32 { 42 }\n");

    // Verify 4: SubagentExecution re-attached
    assert_eq!(
        summary.re_attached_subagents,
        vec![(task_subagent, "sub_0077c0ffee".to_owned())]
    );

    // Verify 5: ExternalSideEffect delivered AsyncToolInterrupted without re-executing
    assert!(!summary.re_executed_tasks.contains(&task_external));
    assert_eq!(summary.interrupted_tasks.len(), 1);
    assert_eq!(summary.interrupted_tasks[0].0, task_external);
    assert_eq!(summary.interrupted_tasks[0].1, "http_post_webhook");

    // Verify 6: Overdue timer fired with accurate overdue_by_ms (10_000 - 6_000 = 4_000 ms)
    assert_eq!(
        summary.fired_overdue_timers_with_overdue_ms,
        vec![(overdue_timer, 4_000)]
    );

    // Verify 7: Future timer re-armed with remaining_ms = 3_999_999_990_000 ms (4_000_000_000_000 - 10_000)
    assert_eq!(
        summary.rearmed_future_timers,
        vec![(future_timer, 3_999_999_990_000)]
    );

    // Verify 8: ChatApp::open automatically populates last_cold_start_recovery on startup
    let app = Box::pin(ChatApp::open(
        ChatConfig::new(store_dir),
        Arc::new(NoopBackend::new()),
    ))
    .await
    .expect("open ChatApp");
    let app_recovery = app
        .last_cold_start_recovery()
        .expect("ChatApp startup must populate ColdStartExecutionSummary");
    assert_eq!(app_recovery.rearmed_future_timers.len(), 1);
    let pending_for_main_count = {
        let orch_guard = app.durable_orchestrator().lock().expect("lock orch");
        orch_guard
            .inbox_entries()
            .values()
            .filter(|e| e.recipient_run_id == "run_main" && e.state == InboxDeliveryState::Pending)
            .count()
    };
    // Original steering msg + 2 re-executed tool completions + 1 AsyncToolInterrupted + 1 TimerFired = 5 Pending messages
    assert_eq!(pending_for_main_count, 5);
}
