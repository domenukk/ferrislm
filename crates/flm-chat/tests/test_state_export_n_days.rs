// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L73.F.1`: Portable `FlmStateExportBundle` (`.flmstate`) &
//! `ChatApp::export_state_bundle(StateExportOptions)` with `n`-Day Trajectory Windowing
//! and SHA-256 manifest tamper detection.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    DurableLedgerStore, DurableTimerRecord, DurableTimerState, PermissionGrantDecision,
    PermissionGrantRecord, PermissionGrantScope, TimerCancelCondition,
};
use flm_chat::{
    ChatApp, ConversationStore, FLMSTATE_FORMAT_VERSION, FlmStateExportBundle, HeadlessNoopBackend,
    RedbTrajectoryStore, StateExportOptions,
    app_mount::ChatConfig,
    ledger_store::RedbDurableLedgerStore,
    redb_store::SECS_PER_DAY,
    types::{PresetId, current_timestamp_secs},
};
use flm_config::{RemoteBackendConfig, SecretRef};

#[tokio::test]
async fn export_state_bundle_7_days_excludes_30_day_conversations_and_detects_tampering() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut cfg = ChatConfig::new(dir.path());
    cfg.agent_config.backends.remote.push(RemoteBackendConfig {
        id: "cloud".to_owned(),
        endpoint: "https://api.example.com/v1".to_owned(),
        api_key_ref: Some(SecretRef::Env("OPENAI_API_KEY".to_owned())),
        models: vec!["gpt-test".to_owned()],
        max_concurrent_runs: None,
        ..Default::default()
    });

    let app = ChatApp::open(cfg, Arc::new(HeadlessNoopBackend::new()))
        .await
        .expect("open ChatApp");

    let recent_conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create recent conversation");

    let old_conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create old conversation");

    let now = current_timestamp_secs();
    let redb = RedbTrajectoryStore::open(dir.path())
        .await
        .expect("open RedbTrajectoryStore");

    let mut recent_tree = redb
        .load_conversation(&recent_conv_id)
        .await
        .expect("load recent tree");
    recent_tree.title = "3-Day-Old Recent Chat".to_owned();
    recent_tree.updated_at = now.saturating_sub(3 * SECS_PER_DAY);
    for node in recent_tree.nodes.values_mut() {
        node.created_at = recent_tree.updated_at;
    }
    redb.save_snapshot(&recent_conv_id, &recent_tree)
        .await
        .expect("save 3-day-old tree");

    let mut old_tree = redb
        .load_conversation(&old_conv_id)
        .await
        .expect("load old tree");
    old_tree.title = "30-Day-Old Stale Chat".to_owned();
    old_tree.updated_at = now.saturating_sub(30 * SECS_PER_DAY);
    for node in old_tree.nodes.values_mut() {
        node.created_at = old_tree.updated_at;
    }
    redb.save_snapshot(&old_conv_id, &old_tree)
        .await
        .expect("save 30-day-old tree");

    // Persist an active scheduled timer and a permission grant (must ALWAYS be retained).
    let ledger = RedbDurableLedgerStore::open_in_dir(dir.path()).expect("open ledger");
    ledger
        .upsert_scheduled_timer(&DurableTimerRecord {
            timer_id: "tmr_keep_active".to_owned(),
            owner_run_id: "run_1".to_owned(),
            fire_at_unix_ms: 1_800_000_000_000,
            repeat_interval_ms: Some(86_400_000),
            prompt: "Daily digest".to_owned(),
            cancel_condition: TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        })
        .expect("save timer");

    app.grant_permission_durable(PermissionGrantRecord {
        grant_id: "grant_keep_active".to_owned(),
        scope: PermissionGrantScope::Global,
        tool_name: "read_file".to_owned(),
        resource_pattern: "/workspace/**".to_owned(),
        decision: PermissionGrantDecision::Allow,
        created_at_unix_ms: 1_710_000_000_000,
    })
    .await
    .expect("save permission grant");

    // Export with trajectory_days = Some(7) and include_secrets = false (default).
    let export_bytes = app
        .export_state_bundle(StateExportOptions {
            trajectory_days: Some(7),
            include_attachments: true,
            include_box_vfs_workspace: true,
            include_secrets: false,
        })
        .await
        .expect("export 7-day state bundle");

    let decoded = FlmStateExportBundle::from_flmstate_bytes(&export_bytes)
        .expect("decode valid .flmstate archive");
    assert_eq!(decoded.manifest.format_version, FLMSTATE_FORMAT_VERSION);

    // 1. Only the 3-day-old conversation is included; the 30-day-old conversation is excluded.
    assert_eq!(decoded.conversations.len(), 1);
    assert_eq!(decoded.conversations[0].conversation_id, recent_conv_id);
    assert_eq!(decoded.conversations[0].title, "3-Day-Old Recent Chat");

    // 2. Active scheduled timers and permission grants are 100% preserved.
    assert!(decoded.scheduled_timers.contains_key("tmr_keep_active"));
    assert_eq!(decoded.permission_grants.len(), 1);
    assert_eq!(decoded.permission_grants[0].grant_id, "grant_keep_active");

    // 3. Secret reference was scrubbed because include_secrets == false.
    assert!(decoded.config.backends.remote[0].api_key_ref.is_none());

    // 4. Tampering with a single byte in the .flmstate payload must fail SHA-256 verification.
    let mut tampered = export_bytes;
    let last_idx = tampered.len() - 1;
    tampered[last_idx] ^= 0x5A;
    let tamper_err = FlmStateExportBundle::from_flmstate_bytes(&tampered)
        .expect_err("tampered .flmstate archive must fail SHA-256 verification");
    assert!(
        tamper_err.to_string().contains("SHA-256"),
        "expected SHA-256 error, got {tamper_err}"
    );
}
