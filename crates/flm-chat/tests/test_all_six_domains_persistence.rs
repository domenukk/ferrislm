// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L73.E.2`: Complete 6-Domain OS-Agnostic Persistence Parity Audit
//! across `RedbTrajectoryStore` (Linux/macOS/Windows/Android/iOS) and
//! `HostCallbackConversationStore` + `OpfsIndexedDbLedgerStore` (Web/Wasm).
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_agent::{
    AsyncTaskId, DurableAsyncTaskRecord, DurableAsyncTaskState, DurableGenerationCheckpoint,
    DurableLedgerStore, DurableTimerRecord, DurableTimerState, PermissionGrantDecision,
    PermissionGrantRecord, PermissionGrantScope, TimerCancelCondition, ToolIdempotencyClass,
};
use flm_chat::{
    ChatApp, ConversationStore, HeadlessNoopBackend, HostCallbackConversationStore,
    RedbTrajectoryStore, SessionState, SharedHostDatabase, StateExportOptions, StateImportPolicy,
    app_mount::ChatConfig,
    import_state_bundle_to_web_or_mobile_target,
    ledger_store::{OpfsIndexedDbLedgerStore, RedbDurableLedgerStore},
    scripts::{
        RunScriptRequest, ScheduleSpec, ScheduledScriptRecord, ScheduledScriptTask,
        ScheduledTaskState, ScriptRunner,
    },
    types::{ConversationId, PresetId},
};
use flm_config::{ConfigPatch, ExtKeyName};

#[tokio::test]
async fn all_six_domains_persist_and_restore_across_redb_and_web_stores() {
    let desktop_dir = tempfile::tempdir().expect("desktop tempdir");
    let web_dir = tempfile::tempdir().expect("web tempdir");

    // 1. Mutate all 6 persistence domains on a native RedbTrajectoryStore / ChatApp instance:
    //    Domain 1: FlmConfig (agent.toml + [ext] + mcp.json)
    //    Domain 2: ConversationTree trajectories + media attachments
    //    Domain 3: ScheduledTimers + scheduled scripts in TABLE_SCHEDULED_TIMERS
    //    Domain 4: AsyncTasks + GoalSummaries
    //    Domain 5: PermissionGrants in TABLE_PERMISSION_GRANTS
    //    Domain 6: SessionState + WorkspaceContext (cwd + BoxVfs workspace files + DurableGenerationCheckpoint)
    let conv_id: ConversationId;
    let exported_bundle_bytes: Vec<u8>;

    {
        let mut chat_cfg = ChatConfig::new(desktop_dir.path());
        let ext_key = ExtKeyName::parse("ui.theme_mode").expect("valid ext key");
        chat_cfg
            .agent_config
            .ext
            .insert(ext_key, "solarized_dark".into())
            .expect("insert ext key");
        ConfigPatch::BackgroundServiceRamLimitMb(384)
            .apply_to(&mut chat_cfg.agent_config)
            .expect("apply background RAM patch");

        let app = ChatApp::open(chat_cfg, Arc::new(HeadlessNoopBackend::new()))
            .await
            .expect("open desktop ChatApp");

        // Domain 2: ConversationTree + Attachment
        let att_ref = app
            .attachments()
            .store("diagram.svg", b"<svg>ferris</svg>", Some("image/svg+xml"))
            .await
            .expect("save attachment");

        conv_id = app
            .create(PresetId::assistant())
            .await
            .expect("create conversation");

        let redb = RedbTrajectoryStore::open(desktop_dir.path())
            .await
            .expect("open RedbTrajectoryStore");
        let mut tree = redb.load_conversation(&conv_id).await.expect("load tree");
        tree.title = "Six-Domain Audit".to_owned();
        let msg_id = tree
            .append_user_message("Inspect diagram".to_owned(), vec![att_ref.clone()])
            .expect("append user message");
        assert!(tree.nodes.contains_key(&msg_id));
        redb.save_snapshot(&conv_id, &tree)
            .await
            .expect("save tree with attachment");

        // Domain 3: ScheduledTimers + ScheduledScripts
        let ledger = RedbDurableLedgerStore::open_in_dir(desktop_dir.path())
            .expect("open RedbDurableLedgerStore");
        let timer = DurableTimerRecord {
            timer_id: "tmr_six_domain_01".to_owned(),
            owner_run_id: "run_six_domain".to_owned(),
            fire_at_unix_ms: 1_800_000_000_000,
            repeat_interval_ms: Some(3_600_000),
            prompt: "Run nightly workspace audit".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        };
        ledger
            .upsert_scheduled_timer(&timer)
            .expect("persist scheduled timer");

        let script = ScheduledScriptRecord {
            task: ScheduledScriptTask {
                task_id: "sst_six_domain_01".to_owned(),
                label: "Audit Script".to_owned(),
                script: RunScriptRequest {
                    root_id: "default".to_owned(),
                    rel_path: "audit.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: vec!["--strict".to_owned()],
                },
                spec: ScheduleSpec::Cron {
                    expr: "0 * * * *".to_owned(),
                },
                fire_at_unix_ms: 1_800_000_000_000,
                state: ScheduledTaskState::Armed,
                created_at_ms: 1_799_999_000_000,
                fired_count: 0,
                last_run: None,
            },
            timer: timer.clone(),
        };
        let mut script_map = BTreeMap::new();
        script_map.insert("sst_six_domain_01".to_owned(), script);
        ledger
            .save_scheduled_scripts(&script_map)
            .expect("persist scheduled script");

        // Domain 4: AsyncTasks
        let task_id = AsyncTaskId::from_seq(1);
        let async_task = DurableAsyncTaskRecord {
            task_id,
            owner_run_id: "run_six_domain".to_owned(),
            tool_name: "python".to_owned(),
            kind: flm_agent::AsyncTaskKind::default(),
            args_json: r#"{"code":"print('ok')"}"#.to_owned(),
            idempotency: ToolIdempotencyClass::IdempotentRetryable,
            pre_edit_vfs_snapshot_id: None,
            child_subagent_run_id: None,
            live_output_tail: String::new(),
            state: DurableAsyncTaskState::Running,
            started_at_ms: 1_799_999_500_000,
            workspace_context: None,
        };
        ledger
            .upsert_async_task(&async_task)
            .expect("persist async task");
        {
            let mut orch = app
                .durable_orchestrator()
                .lock()
                .expect("lock orchestrator");
            orch.schedule_timer(timer.clone());
            orch.register_async_task(async_task.clone());
        }

        // Domain 5: PermissionGrants
        let grant = PermissionGrantRecord {
            grant_id: "grant_six_domain_01".to_owned(),
            scope: PermissionGrantScope::Workspace(desktop_dir.path().to_path_buf()),
            tool_name: "write_file".to_owned(),
            resource_pattern: format!("{}/**", desktop_dir.path().display()),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1_799_999_600_000,
        };
        app.grant_permission_durable(grant)
            .await
            .expect("persist permission grant");

        // Domain 6: SessionState + BoxVfs workspace files + DurableGenerationCheckpoint
        let ws_files_dir = desktop_dir.path().join("workspace_files");
        std::fs::create_dir_all(&ws_files_dir).expect("create workspace_files");
        std::fs::write(ws_files_dir.join("notes.md"), b"# Workspace Note\n")
            .expect("write notes.md");

        let sess = SessionState {
            active_conversation_id: Some(conv_id.clone()),
            ..SessionState::default()
        };
        redb.put_session_state(&sess)
            .await
            .expect("save session state");

        let ckpt = DurableGenerationCheckpoint {
            run_id: "run_six_domain_01".to_owned(),
            trajectory_id: conv_id.to_string(),
            turn_index: 0,
            model_id: "flm-4b".to_owned(),
            committed_token_count: 3,
            partial_assistant_text: "Hello world".to_owned(),
            partial_thinking_text: String::new(),
            radix_kv_snapshot_id: String::new(),
            partial_token_ids: vec![101, 202, 303],
            rng_seed_state: 42,
            checkpointed_at_ms: 1_799_999_900_000,
        };
        redb.save_generation_checkpoint(&ckpt)
            .await
            .expect("save checkpoint");

        exported_bundle_bytes = app
            .export_state_bundle(StateExportOptions::default())
            .await
            .expect("export 6-domain state bundle");
    }

    // 2. Cold-restart native RedbTrajectoryStore / ChatApp and verify all 6 domains survived.
    {
        let reopened_redb = RedbTrajectoryStore::open(desktop_dir.path())
            .await
            .expect("reopen RedbTrajectoryStore");
        let reopened_ledger = RedbDurableLedgerStore::open_in_dir(desktop_dir.path())
            .expect("reopen RedbDurableLedgerStore");
        let reopened_app = ChatApp::open(
            ChatConfig::new(desktop_dir.path()),
            Arc::new(HeadlessNoopBackend::new()),
        )
        .await
        .expect("reopen ChatApp");

        let tree = reopened_redb
            .load_conversation(&conv_id)
            .await
            .expect("load conversation");
        assert_eq!(tree.title, "Six-Domain Audit");
        let root_id = tree.root.as_ref().expect("root message");
        assert_eq!(tree.nodes[root_id].attachments.len(), 1);

        let snap = reopened_ledger
            .load_ledger_snapshot()
            .expect("load ledger")
            .expect("ledger present");
        assert!(snap.scheduled_timers.contains_key("tmr_six_domain_01"));
        assert_eq!(snap.async_tasks.len(), 1);
        assert_eq!(
            reopened_ledger
                .load_scheduled_scripts()
                .expect("scripts")
                .len(),
            1
        );
        assert_eq!(
            reopened_app.list_permission_grants().expect("grants").len(),
            1
        );
        assert_eq!(
            reopened_redb
                .get_session_state()
                .await
                .expect("session")
                .expect("some")
                .active_conversation_id,
            Some(conv_id.clone())
        );
        assert_eq!(
            reopened_redb
                .list_generation_checkpoints(&conv_id)
                .await
                .expect("checkpoints")
                .len(),
            1
        );
    }

    // 3. Import into Web/Mobile HostCallbackConversationStore + OpfsIndexedDbLedgerStore and verify parity.
    let shared_host_db = SharedHostDatabase::new();
    let web_conv_store = HostCallbackConversationStore::from_shared_host_db(&shared_host_db);
    let web_opfs_ledger = OpfsIndexedDbLedgerStore::open_in_dir(web_dir.path())
        .expect("open OpfsIndexedDbLedgerStore");

    let (summary, bundle) = import_state_bundle_to_web_or_mobile_target(
        &exported_bundle_bytes,
        StateImportPolicy::ReplaceAll,
        &web_conv_store,
        &web_opfs_ledger,
        web_dir.path(),
    )
    .await
    .expect("import 6-domain bundle into Web/Mobile store");

    assert_eq!(summary.conversations_imported, 1);
    assert_eq!(summary.timers_rearmed, 2);
    assert_eq!(summary.scripts_restored, 1);
    assert_eq!(summary.async_tasks_restored, 1);
    assert_eq!(summary.permission_grants_loaded, 1);
    assert_eq!(summary.checkpoints_resumed, 1);
    assert_eq!(bundle.config.execution.background_service_ram_limit_mb, 384);
    assert_eq!(
        bundle.box_vfs_files.get("notes.md").map(Vec::as_slice),
        Some(b"# Workspace Note\n".as_slice())
    );

    // Verify Web OPFS ledger and permission grants survive reload from disk/OPFS bytes.
    let opfs_bytes = web_opfs_ledger
        .export_opfs_bytes()
        .expect("export OPFS bytes");
    let reloaded_opfs =
        OpfsIndexedDbLedgerStore::from_opfs_bytes(&opfs_bytes).expect("reload OPFS bytes");
    assert_eq!(reloaded_opfs.list_grants().expect("list grants").len(), 1);
}
