// verification-level: V5
#![forbid(unsafe_code)]
//! Conformance matrix tests for `L73.H.3`: Cross-Platform `FlmStateExportBundle` (`--days <N>`)
//! & Resume Conformance Suite across export windows (`n = 0`, `1`, `7`, `30`, `None`),
//! corrupted-archive SHA-256 rejection, `ReplaceAll` vs `MergeKeepNewer` policies,
//! cross-OS path normalization, and re-arming of scheduled Python tasks and generation checkpoints.
#![cfg(test)]

use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

use flm_agent::{
    DurableGenerationCheckpoint, DurableTimerRecord, DurableTimerState, PermissionGrantDecision,
    PermissionGrantRecord, PermissionGrantScope, TimerCancelCondition,
};
use flm_chat::{
    ChatApp, ConversationStore, FLMSTATE_FORMAT_VERSION, FlmStateExportBundle, HeadlessNoopBackend,
    RedbTrajectoryStore, StateExportOptions, StateImportPolicy,
    app_mount::ChatConfig,
    init_headless_background_worker,
    ledger_store::RedbDurableLedgerStore,
    redb_store::SECS_PER_DAY,
    scripts::{
        RunScriptRequest, ScheduleSpec, ScheduledScriptRecord, ScheduledScriptTask,
        ScheduledTaskState, ScriptRunner,
    },
    types::{PresetId, current_timestamp_secs},
};
use flm_config::FlmConfig;

const SECS_PER_HALF_DAY: u64 = 43_200;

#[tokio::test]
async fn test_trajectory_days_filtering_matrix() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp");

    let conv_now = app
        .create(PresetId::assistant())
        .await
        .expect("create conv_now");
    let conv_recent_half_day = app
        .create(PresetId::assistant())
        .await
        .expect("create conv_recent_half_day");
    let conv_three_days = app
        .create(PresetId::assistant())
        .await
        .expect("create conv_three_days");
    let conv_two_weeks = app
        .create(PresetId::assistant())
        .await
        .expect("create conv_two_weeks");
    let conv_forty_five_days = app
        .create(PresetId::assistant())
        .await
        .expect("create conv_forty_five_days");

    let now = current_timestamp_secs();
    let redb = RedbTrajectoryStore::open(dir.path())
        .await
        .expect("open redb");

    let cases = [
        (&conv_now, "Now Chat", now),
        (
            &conv_recent_half_day,
            "12-Hours-Old Chat",
            now.saturating_sub(SECS_PER_HALF_DAY),
        ),
        (
            &conv_three_days,
            "3-Days-Old Chat",
            now.saturating_sub(3 * SECS_PER_DAY),
        ),
        (
            &conv_two_weeks,
            "14-Days-Old Chat",
            now.saturating_sub(14 * SECS_PER_DAY),
        ),
        (
            &conv_forty_five_days,
            "45-Days-Old Chat",
            now.saturating_sub(45 * SECS_PER_DAY),
        ),
    ];

    for (cid, title, updated_at) in cases {
        let mut tree = redb.load_conversation(cid).await.expect("load tree");
        tree.title = (*title).to_owned();
        tree.updated_at = updated_at;
        for node in tree.nodes.values_mut() {
            node.created_at = updated_at;
        }
        redb.save_snapshot(cid, &tree).await.expect("save tree");
    }

    // Matrix step 1: n = Some(0) -> only conversations from today/now (at updated_at >= now)
    let bundle_bytes_zero = app
        .export_state_bundle(StateExportOptions {
            trajectory_days: Some(0),
            ..Default::default()
        })
        .await
        .expect("export n=0");
    let decoded_zero =
        FlmStateExportBundle::from_flmstate_bytes(&bundle_bytes_zero).expect("decode n=0");
    assert_eq!(
        decoded_zero.manifest.format_version,
        FLMSTATE_FORMAT_VERSION
    );
    assert_eq!(decoded_zero.conversations.len(), 0);

    // Matrix step 2: n = Some(1) -> now + 12h ago
    let bundle_bytes_one = app
        .export_state_bundle(StateExportOptions {
            trajectory_days: Some(1),
            ..Default::default()
        })
        .await
        .expect("export n=1");
    let decoded_one =
        FlmStateExportBundle::from_flmstate_bytes(&bundle_bytes_one).expect("decode n=1");
    assert_eq!(decoded_one.conversations.len(), 2);
    let ids_1: Vec<_> = decoded_one
        .conversations
        .iter()
        .map(|c| c.conversation_id.clone())
        .collect();
    assert!(ids_1.contains(&conv_now));
    assert!(ids_1.contains(&conv_recent_half_day));

    // Matrix step 3: n = Some(7) -> now + 12h + 3d
    let bundle_bytes_seven = app
        .export_state_bundle(StateExportOptions {
            trajectory_days: Some(7),
            ..Default::default()
        })
        .await
        .expect("export n=7");
    let decoded_seven =
        FlmStateExportBundle::from_flmstate_bytes(&bundle_bytes_seven).expect("decode n=7");
    assert_eq!(decoded_seven.conversations.len(), 3);
    let ids_7: Vec<_> = decoded_seven
        .conversations
        .iter()
        .map(|c| c.conversation_id.clone())
        .collect();
    assert!(ids_7.contains(&conv_now));
    assert!(ids_7.contains(&conv_recent_half_day));
    assert!(ids_7.contains(&conv_three_days));

    // Matrix step 4: n = Some(30) -> now + 12h + 3d + 14d
    let bundle_bytes_thirty = app
        .export_state_bundle(StateExportOptions {
            trajectory_days: Some(30),
            ..Default::default()
        })
        .await
        .expect("export n=30");
    let decoded_thirty =
        FlmStateExportBundle::from_flmstate_bytes(&bundle_bytes_thirty).expect("decode n=30");
    assert_eq!(decoded_thirty.conversations.len(), 4);
    assert!(
        !decoded_thirty
            .conversations
            .iter()
            .any(|c| c.conversation_id == conv_forty_five_days)
    );

    // Matrix step 5: n = None -> all 5 conversations
    let bundle_bytes_all = app
        .export_state_bundle(StateExportOptions {
            trajectory_days: None,
            ..Default::default()
        })
        .await
        .expect("export n=None");
    let decoded_all =
        FlmStateExportBundle::from_flmstate_bytes(&bundle_bytes_all).expect("decode n=None");
    assert_eq!(decoded_all.conversations.len(), 5);
}

#[tokio::test]
async fn test_corrupted_archive_sha256_rejection() {
    let dir = tempfile::tempdir().expect("tempdir");
    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp");

    let _cid = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");
    let export_bytes = app
        .export_state_bundle(StateExportOptions::default())
        .await
        .expect("export bundle");

    // Corrupt payload byte
    let mut corrupt_payload = export_bytes.clone();
    let mid = corrupt_payload.len().div_euclid(2);
    corrupt_payload[mid] ^= 0xAA;
    let err = FlmStateExportBundle::from_flmstate_bytes(&corrupt_payload)
        .expect_err("corrupted payload must fail");
    assert!(err.to_string().contains("SHA-256"));

    // Corrupt header/manifest magic
    let mut corrupt_header = export_bytes;
    corrupt_header[0] = b'X';
    let err_header = FlmStateExportBundle::from_flmstate_bytes(&corrupt_header)
        .expect_err("corrupted magic must fail");
    assert!(err_header.to_string().contains("magic"));
}

#[tokio::test]
async fn test_import_policy_replace_all_vs_merge_keep_newer() {
    let source_host_dir = tempfile::tempdir().expect("host A tempdir");
    let merging_host_dir = tempfile::tempdir().expect("host B tempdir");

    let app_a = ChatApp::open(
        ChatConfig::new(source_host_dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp A");

    let shared_conv_id = app_a
        .create(PresetId::assistant())
        .await
        .expect("create shared");
    let a_only_conv_id = app_a
        .create(PresetId::assistant())
        .await
        .expect("create a_only");

    let redb_a = RedbTrajectoryStore::open(source_host_dir.path())
        .await
        .expect("open redb A");
    let mut shared_tree_a = redb_a
        .load_conversation(&shared_conv_id)
        .await
        .expect("load");
    shared_tree_a.title = "Shared Conv Newer (from A)".to_owned();
    shared_tree_a.updated_at = 2_000_000_000;
    redb_a
        .save_snapshot(&shared_conv_id, &shared_tree_a)
        .await
        .expect("save");

    let bundle_bytes_a = app_a
        .export_state_bundle(StateExportOptions::default())
        .await
        .expect("export A");

    // Host B starts with shared_conv (older: t=1_000_000_000) and b_only_conv
    let app_b = ChatApp::open(
        ChatConfig::new(merging_host_dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp B");

    let b_only_conv_id = app_b
        .create(PresetId::assistant())
        .await
        .expect("create b_only");
    let redb_b = RedbTrajectoryStore::open(merging_host_dir.path())
        .await
        .expect("open redb B");
    let mut shared_tree_b = shared_tree_a.clone();
    shared_tree_b.title = "Shared Conv Older (from B)".to_owned();
    shared_tree_b.updated_at = 1_000_000_000;
    redb_b
        .save_snapshot(&shared_conv_id, &shared_tree_b)
        .await
        .expect("save shared on B");
    let mut b_idx = redb_b.load_index().await.expect("load index B");
    b_idx.push(shared_tree_b.summary());
    redb_b.save_index(&b_idx).await.expect("save index B");

    // 1. MergeKeepNewer into B: keeps b_only_conv_id, updates shared_conv_id to newer A version, adds a_only_conv_id
    let summary_merge = app_b
        .import_state_bundle(&bundle_bytes_a, StateImportPolicy::MergeKeepNewer)
        .await
        .expect("import merge");
    assert_eq!(summary_merge.conversations_imported, 2);

    let b_convs = redb_b.load_index().await.expect("load index B");
    assert_eq!(b_convs.len(), 3);
    let reloaded_shared = redb_b
        .load_conversation(&shared_conv_id)
        .await
        .expect("load shared");
    assert_eq!(reloaded_shared.title, "Shared Conv Newer (from A)");
    assert_eq!(reloaded_shared.updated_at, 2_000_000_000);
    assert!(b_convs.iter().any(|c| c.id == b_only_conv_id));
    assert!(b_convs.iter().any(|c| c.id == a_only_conv_id));

    // 2. ReplaceAll into a clean Host C: wipes everything and installs exactly A's conversations
    let isolated_host_dir = tempfile::tempdir().expect("host C tempdir");
    let app_c = ChatApp::open(
        ChatConfig::new(isolated_host_dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp C");
    let _c_temp = app_c
        .create(PresetId::assistant())
        .await
        .expect("create c_temp");

    let summary_replace = app_c
        .import_state_bundle(&bundle_bytes_a, StateImportPolicy::ReplaceAll)
        .await
        .expect("import replace");
    assert_eq!(summary_replace.conversations_imported, 2);

    let redb_c = RedbTrajectoryStore::open(isolated_host_dir.path())
        .await
        .expect("open redb C");
    let c_convs = redb_c.load_index().await.expect("load index C");
    assert_eq!(c_convs.len(), 2);
    let c_ids: Vec<_> = c_convs.iter().map(|c| c.id.clone()).collect();
    assert!(c_ids.contains(&shared_conv_id));
    assert!(c_ids.contains(&a_only_conv_id));
}

#[tokio::test]
async fn test_cross_os_path_normalization_and_resume_matrix() {
    let source_dir = tempfile::tempdir().expect("source tempdir");
    let target_dir = tempfile::tempdir().expect("target tempdir");

    let app_src = ChatApp::open(
        ChatConfig::new(source_dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open source ChatApp");

    let conv_id = app_src
        .create(PresetId::assistant())
        .await
        .expect("create conv");

    // Add Windows-style backslash permission grant
    app_src
        .grant_permission_durable(PermissionGrantRecord {
            grant_id: "grant_win_path".to_owned(),
            scope: PermissionGrantScope::Workspace(PathBuf::from(
                r"C:\Users\test\workspace\project",
            )),
            tool_name: "write_file".to_owned(),
            resource_pattern: r"C:\Users\test\workspace\project\**".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1_750_000_000_000,
        })
        .await
        .expect("save win grant");

    // Add generation checkpoint with partial tokens
    let redb_src = RedbTrajectoryStore::open(source_dir.path())
        .await
        .expect("open redb src");
    let ckpt = DurableGenerationCheckpoint {
        run_id: "run_matrix_turn_01".to_owned(),
        trajectory_id: conv_id.to_string(),
        turn_index: 0,
        model_id: "flm-model".to_owned(),
        committed_token_count: 2,
        partial_assistant_text: "Hello ".to_owned(),
        partial_thinking_text: String::new(),
        radix_kv_snapshot_id: String::new(),
        partial_token_ids: vec![201, 202],
        rng_seed_state: 42,
        checkpointed_at_ms: 1_750_000_000_000,
    };
    redb_src
        .save_generation_checkpoint(&ckpt)
        .await
        .expect("save ckpt");

    // Add scheduled Python task
    let ledger_src = RedbDurableLedgerStore::open_in_dir(source_dir.path()).expect("open ledger");
    let timer = DurableTimerRecord {
        timer_id: "sst_matrix_py".to_owned(),
        owner_run_id: "matrix_run".to_owned(),
        fire_at_unix_ms: 1_750_000_000_500,
        repeat_interval_ms: Some(60_000),
        prompt: "cron_tick:print('MATRIX_CRON_RESUMED', 100 + 23)".to_owned(),
        cancel_condition: TimerCancelCondition::Never,
        notify_user_os: false,
        state: DurableTimerState::Armed,
    };
    let mut scripts = BTreeMap::new();
    scripts.insert(
        "sst_matrix_py".to_owned(),
        ScheduledScriptRecord {
            task: ScheduledScriptTask {
                task_id: "sst_matrix_py".to_owned(),
                label: "Matrix Cron".to_owned(),
                script: RunScriptRequest {
                    root_id: "default".to_owned(),
                    rel_path: "matrix.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec: ScheduleSpec::Cron {
                    expr: "*/1 * * * *".to_owned(),
                },
                fire_at_unix_ms: 1_750_000_000_500,
                state: ScheduledTaskState::Armed,
                created_at_ms: 1_750_000_000_000,
                fired_count: 0,
                last_run: None,
            },
            timer,
        },
    );
    ledger_src
        .save_scheduled_scripts(&scripts)
        .expect("save scripts");

    let export_bytes = app_src
        .export_state_bundle(StateExportOptions::default())
        .await
        .expect("export bundle");

    // Import into target app
    let app_target = ChatApp::open(
        ChatConfig::new(target_dir.path()),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open target app");

    let summary = app_target
        .import_state_bundle(&export_bytes, StateImportPolicy::ReplaceAll)
        .await
        .expect("import into target");

    assert_eq!(summary.conversations_imported, 1);
    assert_eq!(summary.timers_rearmed, 1);
    assert_eq!(summary.scripts_restored, 1);
    assert_eq!(summary.permission_grants_loaded, 1);
    assert_eq!(summary.checkpoints_resumed, 1);

    // Verify checkpoint resumed and partial token stream can continue
    let redb_target = RedbTrajectoryStore::open(target_dir.path())
        .await
        .expect("open redb target");
    let loaded_ckpts = redb_target
        .list_generation_checkpoints(&conv_id)
        .await
        .expect("list ckpts");
    assert_eq!(loaded_ckpts.len(), 1);
    assert_eq!(loaded_ckpts[0].partial_token_ids, vec![201, 202]);
    assert_eq!(loaded_ckpts[0].partial_assistant_text, "Hello ");

    // Verify scheduled Python task can be executed by target background worker
    let bg_worker = Box::pin(init_headless_background_worker(
        target_dir.path(),
        FlmConfig::default(),
    ))
    .await
    .expect("init bg worker");
    let (out, _) = bg_worker
        .execute_background_python_script("print('MATRIX_CRON_RESUMED', 100 + 23)")
        .await
        .expect("run script");
    assert!(out.stdout.contains("MATRIX_CRON_RESUMED 123"));
}
