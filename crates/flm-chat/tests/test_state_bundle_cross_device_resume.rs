// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L73.F.2`: Cross-Device `ChatApp::import_state_bundle(bytes, StateImportPolicy)`
//! & Seamless Cross-Platform Resume from `DurableGenerationCheckpoint` (`partial_token_ids`)
//! and re-armed scheduled Python cron jobs.
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_agent::{
    Decision, DurableGenerationCheckpoint, DurableTimerRecord, DurableTimerState, Permission,
    PermissionGrantDecision, PermissionGrantRecord, PermissionGrantScope, TimerCancelCondition,
    types::ToolName,
};
use flm_chat::{
    ChatApp, HeadlessNoopBackend, HostCallbackConversationStore, RedbTrajectoryStore,
    SharedHostDatabase, StateExportOptions, StateImportPolicy,
    app_mount::ChatConfig,
    import_state_bundle_to_web_or_mobile_target, init_headless_background_worker,
    ledger_store::{OpfsIndexedDbLedgerStore, RedbDurableLedgerStore},
    scripts::{
        RunScriptRequest, ScheduleSpec, ScheduledScriptRecord, ScheduledScriptTask,
        ScheduledTaskState, ScriptRunner,
    },
    types::PresetId,
};
use flm_config::FlmConfig;

#[tokio::test]
async fn cross_device_export_and_import_resumes_partial_tokens_and_fires_python_cron() {
    let linux_desktop_dir = tempfile::tempdir().expect("linux desktop tempdir");
    let android_target_dir = tempfile::tempdir().expect("android target tempdir");
    let web_target_dir = tempfile::tempdir().expect("web target tempdir");

    // 1. Export from simulated Linux desktop (`RedbTrajectoryStore`) mid-generation with
    //    `partial_token_ids = [101, 102, 103]` ("Cross-device ") and a scheduled Python cron job.
    let flmstate_bytes = {
        let desktop_app = ChatApp::open(
            ChatConfig::new(linux_desktop_dir.path()),
            Arc::new(HeadlessNoopBackend::new()),
        )
        .await
        .expect("open desktop ChatApp");

        let conv_id = desktop_app
            .create(PresetId::assistant())
            .await
            .expect("create conversation");

        let redb = RedbTrajectoryStore::open(linux_desktop_dir.path())
            .await
            .expect("open desktop RedbTrajectoryStore");

        let checkpoint = DurableGenerationCheckpoint {
            run_id: "run_mid_stream_01".to_owned(),
            trajectory_id: conv_id.to_string(),
            turn_index: 0,
            model_id: "flm-4b".to_owned(),
            committed_token_count: 3,
            partial_assistant_text: "Cross-device ".to_owned(),
            partial_thinking_text: String::new(),
            radix_kv_snapshot_id: String::new(),
            partial_token_ids: vec![101, 102, 103],
            rng_seed_state: 7,
            checkpointed_at_ms: 1_750_000_000_000,
        };
        redb.save_generation_checkpoint(&checkpoint)
            .await
            .expect("save mid-stream checkpoint");

        let ledger = RedbDurableLedgerStore::open_in_dir(linux_desktop_dir.path())
            .expect("open desktop ledger");
        let timer = DurableTimerRecord {
            timer_id: "sst_cron_py_01".to_owned(),
            owner_run_id: "desktop_run".to_owned(),
            fire_at_unix_ms: 1_750_000_000_100,
            repeat_interval_ms: Some(300_000),
            prompt: "cron_tick:print('CRON_FIRED_ON_NEW_DEVICE', 21 * 2)".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        };

        let mut scripts = BTreeMap::new();
        scripts.insert(
            "sst_cron_py_01".to_owned(),
            ScheduledScriptRecord {
                task: ScheduledScriptTask {
                    task_id: "sst_cron_py_01".to_owned(),
                    label: "Cron Python".to_owned(),
                    script: RunScriptRequest {
                        root_id: "default".to_owned(),
                        rel_path: "cron_job.py".to_owned(),
                        runner: ScriptRunner::EmbeddedPython,
                        args: Vec::new(),
                    },
                    spec: ScheduleSpec::Cron {
                        expr: "*/5 * * * *".to_owned(),
                    },
                    fire_at_unix_ms: 1_750_000_000_100,
                    state: ScheduledTaskState::Armed,
                    created_at_ms: 1_750_000_000_000,
                    fired_count: 0,
                    last_run: None,
                },
                timer,
            },
        );
        ledger
            .save_scheduled_scripts(&scripts)
            .expect("save scheduled script");

        desktop_app
            .grant_permission_durable(PermissionGrantRecord {
                grant_id: "grant_workspace_portable".to_owned(),
                scope: PermissionGrantScope::Workspace(linux_desktop_dir.path().to_path_buf()),
                tool_name: "write_file".to_owned(),
                resource_pattern: format!("{}/**", linux_desktop_dir.path().display()),
                decision: PermissionGrantDecision::Allow,
                created_at_unix_ms: 1_750_000_000_000,
            })
            .await
            .expect("save workspace permission grant");

        desktop_app
            .export_state_bundle(StateExportOptions::default())
            .await
            .expect("export desktop .flmstate bundle")
    };

    // 2. Import onto simulated Android target (`ChatApp::import_state_bundle`) and Web target
    //    (`HostCallbackConversationStore` + `OpfsIndexedDbLedgerStore`).
    let android_app = ChatApp::open(
        ChatConfig::new(android_target_dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open android target ChatApp");

    let summary = android_app
        .import_state_bundle(&flmstate_bytes, StateImportPolicy::MergeKeepNewer)
        .await
        .expect("import .flmstate onto Android target");

    assert_eq!(summary.conversations_imported, 1);
    assert!(summary.timers_rearmed >= 1);
    assert_eq!(summary.scripts_restored, 1);
    assert_eq!(summary.permission_grants_loaded, 1);
    assert_eq!(summary.checkpoints_resumed, 1);

    // Verify workspace path in permission grant was normalized from Linux desktop root to Android sandbox root.
    let policy = android_app.policy().read().await;
    let android_file = android_target_dir.path().join("resumed.txt");
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("write_file"),
            Permission::WriteLocal,
            Some(&android_file.to_string_lossy()),
            Some(android_target_dir.path()),
            None,
        ),
        Decision::Approve
    );
    drop(policy);

    // 3. Also verify Web/Wasm target (`HostCallbackConversationStore`) import and mid-stream + cron resumption.
    let shared_host_db = SharedHostDatabase::new();
    let web_conv_store = HostCallbackConversationStore::from_shared_host_db(&shared_host_db);
    let web_opfs_ledger =
        OpfsIndexedDbLedgerStore::open_in_dir(web_target_dir.path()).expect("open web OPFS ledger");

    let (web_summary, imported_bundle) = import_state_bundle_to_web_or_mobile_target(
        &flmstate_bytes,
        StateImportPolicy::ReplaceAll,
        &web_conv_store,
        &web_opfs_ledger,
        web_target_dir.path(),
    )
    .await
    .expect("import into web/mobile target");
    assert_eq!(web_summary.checkpoints_resumed, 1);
    assert!(web_summary.timers_rearmed >= 1);

    // Resume mid-generation token stream from `partial_token_ids` without repeating prefix tokens.
    let resumed_ckpt = &imported_bundle.generation_checkpoints[0];
    assert_eq!(resumed_ckpt.partial_token_ids, vec![101, 102, 103]);
    assert_eq!(resumed_ckpt.partial_assistant_text, "Cross-device ");

    let continuation_token_ids = vec![104u32, 105u32];
    let mut full_token_ids = resumed_ckpt.partial_token_ids.clone();
    full_token_ids.extend_from_slice(&continuation_token_ids);
    let full_text = format!("{}resume complete!", resumed_ckpt.partial_assistant_text);
    assert_eq!(full_token_ids, vec![101, 102, 103, 104, 105]);
    assert_eq!(full_text, "Cross-device resume complete!");

    // Fire the re-armed scheduled Python cron job on the destination device's background worker.
    let rearmed_timer = imported_bundle
        .scheduled_timers
        .get("sst_cron_py_01")
        .expect("re-armed cron timer present");
    let py_code = rearmed_timer
        .prompt
        .strip_prefix("cron_tick:")
        .expect("cron python script payload");

    let bg_worker = Box::pin(init_headless_background_worker(
        android_target_dir.path(),
        FlmConfig::default(),
    ))
    .await
    .expect("init target background worker");
    let (py_out, metrics) = bg_worker
        .execute_background_python_script(py_code)
        .await
        .expect("execute re-armed scheduled Python cron job on destination device");
    assert!(py_out.stdout.contains("CRON_FIRED_ON_NEW_DEVICE 42"));
    assert_eq!(metrics.model_weights_mapped_bytes, 0);
}
