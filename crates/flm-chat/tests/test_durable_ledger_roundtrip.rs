// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L72.D.1`: `DurableLedgerStore` in `RedbTrajectoryStore` &
//! `OpfsIndexedDbLedgerStore` + absorbing `ScriptScheduler` JSON ledger into `TABLE_SCHEDULED_TIMERS`.
#![cfg(test)]

use std::collections::BTreeMap;

use flm_agent::{
    AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState, DurableInboxPayload,
    DurableLedgerStore, DurableOpenQuestionRecord, DurableOrchestrator, DurablePendingIntentRecord,
    DurableSubscriptionRecord, DurableTimerRecord, DurableTimerState, SubagentRunId,
    TimerCancelCondition, ToolIdempotencyClass,
};
use flm_chat::{
    OpfsIndexedDbLedgerStore, RedbTrajectoryStore,
    scripts::{
        RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScheduledScriptRecord,
        ScheduledScriptTask, ScheduledTaskState, ScriptRunner, ScriptScheduler,
    },
};

#[tokio::test]
async fn test_redb_and_opfs_durable_ledger_roundtrip_all_five_ledgers() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let store = RedbTrajectoryStore::open(temp_dir.path())
        .await
        .expect("open RedbTrajectoryStore");

    let mut orch = DurableOrchestrator::new();
    let msg_id = orch.enqueue_inbox_message(
        "run_parent_01",
        DurableInboxPayload::PeerAgentMessage {
            sender_id: "agent_steering".to_owned(),
            sender_model_id: "edge0-8b".to_owned(),
            interrupt: false,
            content: "Focus on zero-copy KV pages".to_owned(),
        },
        1_000,
    );

    let task_sub_id = AsyncTaskId::parse("task_0101").expect("valid task_id");
    let sub_run_id = SubagentRunId::parse("sub_018f4b22").expect("valid subagent_run_id");
    orch.register_async_task(DurableAsyncTaskRecord {
        task_id: task_sub_id,
        owner_run_id: "run_parent_01".to_owned(),
        tool_name: "spawn_subagent".to_owned(),
        kind: AsyncTaskKind::Subagent {
            subagent_run_id: sub_run_id,
            trajectory_id: "traj_018f4b22".to_owned(),
            role: "Persistence Verifier".to_owned(),
            model_id: "edge0-8b".to_owned(),
            steps_completed: 0,
            max_steps: 10,
            last_tool_called: None,
        },
        args_json: r#"{"role":"Persistence Verifier"}"#.to_owned(),
        idempotency: ToolIdempotencyClass::SubagentExecution,
        pre_edit_vfs_snapshot_id: None,
        child_subagent_run_id: Some(sub_run_id.as_str().to_owned()),
        live_output_tail: "subagent initialized\n".to_owned(),
        state: DurableAsyncTaskState::Running,
        workspace_context: None,
        started_at_ms: 1_100,
    });

    orch.schedule_timer(DurableTimerRecord {
        timer_id: "tmr_0202".to_owned(),
        owner_run_id: "run_parent_01".to_owned(),
        fire_at_unix_ms: 60_000,
        repeat_interval_ms: Some(15_000),
        prompt: "Heartbeat check".to_owned(),
        cancel_condition: TimerCancelCondition::Never,
        notify_user_os: true,
        state: DurableTimerState::Armed,
    });

    orch.record_open_question(DurableOpenQuestionRecord {
        question_id: "qst_0303".to_owned(),
        owner_run_id: "run_parent_01".to_owned(),
        prompt: "Select quantization format".to_owned(),
        options: vec!["Q4_K_M".to_owned(), "Q8_0".to_owned()],
        created_at_ms: 1_200,
    });

    orch.record_pending_intent(DurablePendingIntentRecord {
        intent_id: "int_0404".to_owned(),
        owner_run_id: "run_parent_01".to_owned(),
        tool_name: "shell".to_owned(),
        args_json: r#"{"cmd":"cargo check"}"#.to_owned(),
        created_at_ms: 1_300,
    });

    orch.record_subscription(DurableSubscriptionRecord {
        subscription_id: "evt_0505".to_owned(),
        subscriber_run_id: "run_parent_01".to_owned(),
        topic: "vfs.file.modified".to_owned(),
        created_at_ms: 1_400,
    });

    orch.commit_to_ledger_store(&store)
        .expect("commit DurableOrchestrator to RedbTrajectoryStore");
    drop(store);

    // Reopen RedbTrajectoryStore from disk and verify all 5 ledgers + inbox log round-trip.
    let reopened_store = RedbTrajectoryStore::open(temp_dir.path())
        .await
        .expect("reopen RedbTrajectoryStore");
    let mut restored_orch = DurableOrchestrator::new();
    let loaded = restored_orch
        .load_from_ledger_store(&reopened_store)
        .expect("load ledger snapshot from reopened RedbTrajectoryStore");
    assert!(loaded);
    assert!(restored_orch.inbox_entries().contains_key(&msg_id));
    assert_eq!(
        restored_orch.async_task_records().get(&task_sub_id),
        orch.async_task_records().get(&task_sub_id)
    );
    assert_eq!(
        restored_orch.timer_records().get("tmr_0202"),
        orch.timer_records().get("tmr_0202")
    );
    assert_eq!(
        restored_orch.open_question_records().get("qst_0303"),
        orch.open_question_records().get("qst_0303")
    );
    assert_eq!(
        restored_orch.pending_intent_records().get("int_0404"),
        orch.pending_intent_records().get("int_0404")
    );
    assert_eq!(
        restored_orch.active_subscription_records().get("evt_0505"),
        orch.active_subscription_records().get("evt_0505")
    );

    // Also verify Web OPFS/IndexedDB store round-trip from exported snapshot bytes.
    let opfs_dir = temp_dir.path().join("opfs_backing");
    let opfs_store = OpfsIndexedDbLedgerStore::open_in_dir(&opfs_dir).expect("open OPFS store");
    restored_orch
        .commit_to_ledger_store(&opfs_store)
        .expect("commit to OPFS ledger store");
    let opfs_bytes = opfs_store.export_opfs_bytes().expect("export OPFS bytes");
    let reloaded_opfs =
        OpfsIndexedDbLedgerStore::from_opfs_bytes(&opfs_bytes).expect("reload OPFS bytes");
    let snap = reloaded_opfs
        .load_ledger_snapshot()
        .expect("load OPFS snapshot")
        .expect("OPFS snapshot present");
    assert_eq!(snap.async_tasks.len(), 1);
    assert_eq!(snap.scheduled_timers.len(), 1);
    assert_eq!(snap.open_questions.len(), 1);
    assert_eq!(snap.pending_intents.len(), 1);
    assert_eq!(snap.active_subscriptions.len(), 1);
}

#[test]
fn test_script_scheduler_absorbs_legacy_json_into_table_scheduled_timers() {
    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let legacy_json_path = temp_dir
        .path()
        .join(flm_chat::scripts::LEGACY_SCHEDULED_SCRIPTS_FILENAME);

    let legacy_task_id = "tmr_9988776655443322".to_owned();
    let legacy_record = ScheduledScriptRecord {
        task: ScheduledScriptTask {
            task_id: legacy_task_id.clone(),
            label: "legacy_migrated_job".to_owned(),
            script: RunScriptRequest {
                root_id: "default".to_owned(),
                rel_path: "scripts/migrate.py".to_owned(),
                runner: ScriptRunner::EmbeddedPython,
                args: Vec::new(),
            },
            spec: ScheduleSpec::DelaySeconds { seconds: 120 },
            fire_at_unix_ms: 200_000,
            state: ScheduledTaskState::Armed,
            created_at_ms: 80_000,
            fired_count: 0,
            last_run: None,
        },
        timer: DurableTimerRecord {
            timer_id: legacy_task_id.clone(),
            owner_run_id: "script_scheduler".to_owned(),
            fire_at_unix_ms: 200_000,
            repeat_interval_ms: None,
            prompt: "legacy_migrated_job".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        },
    };
    let mut legacy_map = BTreeMap::new();
    legacy_map.insert(legacy_task_id.clone(), legacy_record);
    std::fs::write(
        &legacy_json_path,
        serde_json::to_vec_pretty(&legacy_map).expect("serialize legacy map"),
    )
    .expect("write legacy SCHEDULED_SCRIPTS_LEDGER_FILE");

    // Opening ScriptScheduler absorbs legacy JSON into TABLE_SCHEDULED_TIMERS and deletes the JSON file.
    let scheduler = ScriptScheduler::open(temp_dir.path()).expect("open ScriptScheduler");
    assert!(
        !legacy_json_path.exists(),
        "legacy JSON ledger should be deleted after one-shot absorption"
    );
    let new_task = scheduler
        .schedule(
            ScheduleScriptRequest {
                script: RunScriptRequest {
                    root_id: "default".to_owned(),
                    rel_path: "scripts/check.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec: ScheduleSpec::DelaySeconds { seconds: 60 },
                label: "redb_native_job".to_owned(),
            },
            100_000,
        )
        .expect("schedule new task");

    let redb_timers = scheduler
        .ledger_store()
        .load_scheduled_timers()
        .expect("load TABLE_SCHEDULED_TIMERS from redb");
    assert!(redb_timers.contains_key(&legacy_task_id));
    assert!(redb_timers.contains_key(&new_task.task_id));
    drop(scheduler);

    let reopened = ScriptScheduler::open(temp_dir.path()).expect("reopen from redb only");
    let tasks = reopened.list();
    assert_eq!(tasks.len(), 2);
    assert!(tasks.iter().any(|t| t.task_id == legacy_task_id));
    assert!(tasks.iter().any(|t| t.task_id == new_task.task_id));
}
