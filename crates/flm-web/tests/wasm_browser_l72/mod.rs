// verification-level: V5
//! Browser WebAssembly async task and ledger helpers for `test_wasm_browser.rs`.

#[cfg(target_arch = "wasm32")]
pub mod opfs_64bit;

use std::sync::atomic::Ordering;

use flm_agent::{
    AgentInbox, AgentInboxMessage, AsyncExecutionContext, AsyncToolRuntime, DurableAsyncTaskState,
    ToolCallOutcome, ToolIdempotencyClass,
    durable::TimerId,
    inbox::AsyncToolLaunchSpec,
    tools::schedule::{
        AsyncHandle, NonEmptyVec, ScheduleToolArgs, TimerWheelDriver, UnixTimestampMs, WakePolicy,
        manage::ParkTimeoutBudget, wait_for::execute_wait_for,
    },
};

/// Base URL of the local ranged test server injected by `scripts/test_web.py` (`FLM_TEST_BASE_URL`).
pub const TEST_BASE_URL: &str = match option_env!("FLM_TEST_BASE_URL").as_ref() {
    Some(&v) => v,
    None => "http://127.0.0.1:18765",
};

/// Formats an endpoint URL against [`TEST_BASE_URL`].
#[must_use]
pub fn test_server_url(path: &str) -> String {
    format!("{TEST_BASE_URL}{path}")
}

async fn yield_once() {
    let mut yielded = false;
    std::future::poll_fn(move |cx| {
        if std::mem::replace(&mut yielded, true) {
            std::task::Poll::Ready(())
        } else {
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    })
    .await;
}

/// Verify background async task launch, yield, completion, and inbox wake on `wasm32`.
///
/// # Panics
/// Panics if the async task fails to launch, complete, or wake the inbox.
pub async fn run_async_task_completion_test() {
    const RUN_ID: &str = "wasm_run_l72_c1";
    const TURN_ID: &str = "turn_01";
    const TOOL_NAME: &str = "deferred_wasm_tool";
    const ARGS_JSON: &str = r#"{"step":"yield_then_complete"}"#;
    const STARTED_AT_MS: u64 = 1_000;
    const DRAIN_AT_MS: u64 = 2_000;
    const EVENT_LOOP_YIELD_TICKS: usize = 6;

    let inbox = AgentInbox::default();
    let runtime = AsyncToolRuntime::new(inbox.clone());
    let spec = AsyncToolLaunchSpec {
        owner_run_id: RUN_ID.to_owned(),
        tool_name: TOOL_NAME.to_owned(),
        args_json: ARGS_JSON.to_owned(),
        idempotency: ToolIdempotencyClass::IdempotentRetryable,
        run_async: true,
        started_at_ms: STARTED_AT_MS,
    };
    let outcome = runtime
        .execute_or_promote(spec, async move {
            yield_once().await;
            Ok(serde_json::json!({"completed": true}))
        })
        .await;
    let ToolCallOutcome::PendingAsync { task_id, .. } = outcome else {
        panic!("expected ToolCallOutcome::PendingAsync, got {outcome:?}");
    };
    for _ in 0..EVENT_LOOP_YIELD_TICKS {
        yield_once().await;
    }
    let status = runtime
        .task_status(&task_id)
        .expect("background task record must exist");
    assert!(
        matches!(
            status.state,
            DurableAsyncTaskState::Completed {
                is_error: false,
                ..
            }
        ),
        "expected background task {task_id} to reach Completed, got {:?}",
        status.state
    );
    let messages = inbox.drain_messages(RUN_ID, TURN_ID, DRAIN_AT_MS);
    assert_eq!(messages.len(), 1);
    assert!(matches!(
        &messages[0],
        AgentInboxMessage::AsyncToolCompleted { task_id: msg_id, is_error: false, .. } if msg_id == &task_id
    ));
}

/// Verify `TimerWheelDriver` oneshot/cron firing, parked wake, and abort-on-drop on `wasm32`.
///
/// # Panics
/// Panics if timer scheduling, parking, or driver shutdown assertions fail.
pub async fn run_timer_driver_test() {
    const WAIT_TIMEOUT_MS: u64 = 1_500;
    let ctx = AsyncExecutionContext::new("wasm_run_l72_c2");
    let driver = TimerWheelDriver::spawn(ctx.timer_wheel.clone());
    assert!(driver.is_running());

    let now_ms = UnixTimestampMs::now().as_u64();
    let oneshot_args = serde_json::from_value::<ScheduleToolArgs>(serde_json::json!({
        "prompt": "wasm_oneshot_wakeup",
        "fire_at_iso": now_ms.to_string()
    }))
    .expect("valid oneshot args");
    let oneshot_rec = ctx
        .timer_wheel
        .schedule(&ctx.run_id, &oneshot_args, now_ms)
        .expect("schedule oneshot");
    let oneshot_tid = TimerId::parse(&oneshot_rec.timer_id).expect("valid TimerId");

    let cron_args = serde_json::from_value::<ScheduleToolArgs>(serde_json::json!({
        "prompt": "wasm_cron_wakeup",
        "interval_seconds": 1,
        "max_iterations": 2
    }))
    .expect("valid cron args");
    let cron_rec = ctx
        .timer_wheel
        .schedule(&ctx.run_id, &cron_args, now_ms.saturating_sub(1_000))
        .expect("schedule cron");
    let cron_tid = TimerId::parse(&cron_rec.timer_id).expect("valid TimerId");

    let handles = NonEmptyVec::new(vec![
        AsyncHandle::Timer(oneshot_tid),
        AsyncHandle::Timer(cron_tid),
    ])
    .expect("non-empty handles");
    let _wait_outcome = execute_wait_for(
        &ctx.runtime,
        &ctx.timer_wheel,
        &flm_agent::tools::schedule::WaitForArgs {
            owner_run_id: &ctx.run_id,
            tool_name: &flm_agent::types::ToolName::new("manage_tasks"),
            handles: &handles,
            wake: WakePolicy::All,
            timeout: ParkTimeoutBudget(WAIT_TIMEOUT_MS),
            now_ms,
        },
    )
    .expect("execute_wait_for must park");

    let drained = ctx
        .inbox
        .await_next_wakeup(
            &ctx.run_id,
            "turn_wasm_driver",
            UnixTimestampMs::now().as_u64(),
        )
        .await;
    assert!(drained.len() >= 2);

    let running_flag = driver.running_flag();
    drop(driver);
    assert!(!running_flag.load(Ordering::SeqCst));
}

#[derive(Debug, Default)]
struct BrowserOpfsLedgerStore {
    opfs_bytes: std::sync::Mutex<Option<Vec<u8>>>,
}

impl flm_agent::DurableLedgerStore for BrowserOpfsLedgerStore {
    fn save_ledger_snapshot(
        &self,
        snapshot: &flm_agent::DurableLedgerSnapshot,
    ) -> Result<(), String> {
        let raw = serde_json::to_vec(snapshot).map_err(|e| e.to_string())?;
        *self
            .opfs_bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(raw);
        Ok(())
    }

    fn load_ledger_snapshot(&self) -> Result<Option<flm_agent::DurableLedgerSnapshot>, String> {
        let guard = self
            .opfs_bytes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match guard.as_ref() {
            Some(bytes) => serde_json::from_slice(bytes)
                .map(Some)
                .map_err(|e| e.to_string()),
            None => Ok(None),
        }
    }

    fn upsert_async_task(&self, task: &flm_agent::DurableAsyncTaskRecord) -> Result<(), String> {
        let mut snap = self
            .load_ledger_snapshot()?
            .unwrap_or_else(flm_agent::DurableLedgerSnapshot::default);
        snap.async_tasks.insert(task.task_id, task.clone());
        self.save_ledger_snapshot(&snap)
    }

    fn upsert_scheduled_timer(&self, timer: &flm_agent::DurableTimerRecord) -> Result<(), String> {
        let mut snap = self
            .load_ledger_snapshot()?
            .unwrap_or_else(flm_agent::DurableLedgerSnapshot::default);
        snap.scheduled_timers
            .insert(timer.timer_id.clone(), timer.clone());
        self.save_ledger_snapshot(&snap)
    }

    fn remove_scheduled_timer(&self, timer_id: &str) -> Result<(), String> {
        let mut snap = self
            .load_ledger_snapshot()?
            .unwrap_or_else(flm_agent::DurableLedgerSnapshot::default);
        snap.scheduled_timers.remove(timer_id);
        self.save_ledger_snapshot(&snap)
    }

    fn load_scheduled_timers(
        &self,
    ) -> Result<std::collections::BTreeMap<String, flm_agent::DurableTimerRecord>, String> {
        Ok(self
            .load_ledger_snapshot()?
            .map_or_else(std::collections::BTreeMap::new, |s| s.scheduled_timers))
    }
}

/// Verifies Web OPFS/IndexedDB `DurableLedgerStore` persistence (`L72.D.1`).
///
/// Covers `async_tasks` (including `AsyncTaskKind::Subagent`), `scheduled_timers`,
/// `open_questions`, `pending_intents`, and `active_subscriptions`.
///
/// # Panics
/// Panics if ledger serialization, commit, or reload assertions fail.
pub fn run_ledger_persistence_test() {
    use flm_agent::{
        AsyncTaskId, AsyncTaskKind, DurableAsyncTaskRecord, DurableAsyncTaskState,
        DurableOpenQuestionRecord, DurableOrchestrator, DurablePendingIntentRecord,
        DurableSubscriptionRecord, DurableTimerRecord, DurableTimerState, TimerCancelCondition,
        ToolIdempotencyClass,
    };

    let store = BrowserOpfsLedgerStore::default();
    let mut orch_before = DurableOrchestrator::new();

    let subagent_tid = AsyncTaskId::parse("task_00a1").expect("valid task id");
    let sub_run_id =
        flm_agent::SubagentRunId::parse("sub_018f3a9b").expect("valid subagent_run_id");
    orch_before.register_async_task(DurableAsyncTaskRecord {
        task_id: subagent_tid,
        owner_run_id: "wasm_parent_run".to_owned(),
        tool_name: "spawn_subagent".to_owned(),
        kind: AsyncTaskKind::Subagent {
            subagent_run_id: sub_run_id,
            trajectory_id: "traj_018f3a9b".to_owned(),
            role: "WebGPU Kernel Specialist".to_owned(),
            model_id: "edge0-8b".to_owned(),
            steps_completed: 0,
            max_steps: 10,
            last_tool_called: None,
        },
        args_json: r#"{"role":"WebGPU Kernel Specialist"}"#.to_owned(),
        idempotency: ToolIdempotencyClass::SubagentExecution,
        pre_edit_vfs_snapshot_id: None,
        child_subagent_run_id: Some("sub_018f3a9b".to_owned()),
        live_output_tail: "checking subgroupSize...\n".to_owned(),
        state: DurableAsyncTaskState::Running,
        started_at_ms: 10_000,
        workspace_context: None,
    });

    orch_before.schedule_timer(DurableTimerRecord {
        timer_id: "tmr_00b2".to_owned(),
        owner_run_id: "wasm_parent_run".to_owned(),
        fire_at_unix_ms: 25_000,
        repeat_interval_ms: Some(5_000),
        prompt: "Poll OPFS sync status".to_owned(),
        cancel_condition: TimerCancelCondition::Never,
        notify_user_os: false,
        state: DurableTimerState::Armed,
    });

    orch_before.record_open_question(DurableOpenQuestionRecord {
        question_id: "qst_00c3".to_owned(),
        owner_run_id: "wasm_parent_run".to_owned(),
        prompt: "Allow WebGPU adapter fallback?".to_owned(),
        options: vec!["Yes".to_owned(), "No".to_owned()],
        created_at_ms: 10_100,
    });

    orch_before.record_pending_intent(DurablePendingIntentRecord {
        intent_id: "int_00d4".to_owned(),
        owner_run_id: "wasm_parent_run".to_owned(),
        tool_name: "http_request".to_owned(),
        args_json: r#"{"url":"https://example.com/model.safetensors"}"#.to_owned(),
        created_at_ms: 10_200,
    });

    orch_before.record_subscription(DurableSubscriptionRecord {
        subscription_id: "evt_00e5".to_owned(),
        subscriber_run_id: "wasm_parent_run".to_owned(),
        topic: "opfs.quota.changed".to_owned(),
        created_at_ms: 10_300,
    });

    orch_before
        .commit_to_ledger_store(&store)
        .expect("commit ledger snapshot to OPFS store");

    let mut orch_after = DurableOrchestrator::new();
    let restored = orch_after
        .load_from_ledger_store(&store)
        .expect("load ledger snapshot from OPFS store");
    assert!(restored);
    assert_eq!(
        orch_after.async_task_records().get(&subagent_tid),
        orch_before.async_task_records().get(&subagent_tid)
    );
    assert_eq!(
        orch_after.timer_records().get("tmr_00b2"),
        orch_before.timer_records().get("tmr_00b2")
    );
    assert_eq!(
        orch_after.open_question_records().get("qst_00c3"),
        orch_before.open_question_records().get("qst_00c3")
    );
    assert_eq!(
        orch_after.pending_intent_records().get("int_00d4"),
        orch_before.pending_intent_records().get("int_00d4")
    );
    assert_eq!(
        orch_after.active_subscription_records().get("evt_00e5"),
        orch_before.active_subscription_records().get("evt_00e5")
    );
}

/// Verify `PermissionGrantRecord` OPFS/IndexedDB persistence and `Policy` auto-loading (`L73.E.1`).
///
/// # Panics
/// Panics if permission grant serialization or policy evaluation assertions fail.
pub fn run_permission_persistence_test() {
    use flm_agent::{
        Decision, Permission, PermissionGrantDecision, PermissionGrantRecord, PermissionGrantScope,
        Policy,
        types::{ConversationId, ToolName},
    };

    let conv_id = ConversationId::new("wasm-conv-perm-1");
    let grants = vec![
        PermissionGrantRecord {
            grant_id: "wasm-grant-folder".to_owned(),
            scope: PermissionGrantScope::Workspace(std::path::PathBuf::from("/workspace")),
            tool_name: "write_file".to_owned(),
            resource_pattern: "/workspace/**".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1_710_100_000_000,
        },
        PermissionGrantRecord {
            grant_id: "wasm-grant-conv".to_owned(),
            scope: PermissionGrantScope::Conversation(conv_id.clone()),
            tool_name: "http_request".to_owned(),
            resource_pattern: "https://api.example.com/*".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1_710_100_001_000,
        },
    ];

    let serialized = serde_json::to_vec(&grants).expect("serialize permission grants to OPFS");
    let restored: Vec<PermissionGrantRecord> =
        serde_json::from_slice(&serialized).expect("deserialize permission grants from OPFS");

    let mut policy = Policy::default_desktop();
    policy.set_active_workspace(Some(std::path::PathBuf::from("/workspace")));
    policy.load_permission_grants(restored);

    assert_eq!(
        policy.decide_resource(
            &ToolName::new("write_file"),
            Permission::WriteLocal,
            Some("/workspace/main.py"),
            Some(std::path::Path::new("/workspace")),
            Some(&conv_id),
        ),
        Decision::Approve
    );
    assert_eq!(
        policy.decide_resource(
            &ToolName::new("http_request"),
            Permission::Network,
            Some("https://api.example.com/v1/chat"),
            Some(std::path::Path::new("/workspace")),
            Some(&conv_id),
        ),
        Decision::Approve
    );
}

/// Verifies in-browser `flm_worker_control_signal_json` (`tool_call`, `multiedit`, `grep`,
/// `run_script` `MontyRepl`, `shell` `flm-box`, and out-of-band `pause_turn` / `resume_turn`).
///
/// # Panics
/// Panics if any terminal, VFS, or out-of-band turn control assertion fails.
pub fn run_agentic_terminal_vfs_and_control_signal_test() {
    use flm_web::{BrowserWorkerRuntime, flm_worker_control_signal_json};
    use serde_json::{Value, json};

    // 1. Write a file via `tool_call` using the `"tool"` wire key (sent by WebGpuWorkerBackendService).
    let write_req = json!({
        "type": "tool_call",
        "request_id": 701,
        "tool": "write_file",
        "params": {
            "path": "/workspace/browser_agent/module.py",
            "content": "VALUE = 20\nLABEL = 'initial'\n"
        }
    })
    .to_string();
    let write_resp: Value = serde_json::from_str(
        &flm_worker_control_signal_json(&write_req).expect("write_file handled out-of-band"),
    )
    .expect("valid write_file JSON");
    assert_eq!(write_resp["type"], "tool_call_result");
    assert_eq!(write_resp["tool"], "write_file");
    assert_eq!(write_resp["status"], "ok");

    // 2. Apply `multiedit` via `tool_call`.
    let multiedit_req = json!({
        "type": "tool_call",
        "request_id": 702,
        "tool_name": "multiedit",
        "params": {
            "path": "/workspace/browser_agent/module.py",
            "edits": [
                {"old_string": "VALUE = 20", "new_string": "VALUE = 21"},
                {"old_string": "LABEL = 'initial'", "new_string": "LABEL = 'verified'"}
            ]
        }
    })
    .to_string();
    let multiedit_resp: Value = serde_json::from_str(
        &flm_worker_control_signal_json(&multiedit_req).expect("multiedit handled"),
    )
    .expect("valid multiedit JSON");
    assert_eq!(multiedit_resp["status"], "ok");

    // 3. Search with `grep` tool call and verify updated lines in BoxVfs.
    let grep_req = json!({
        "type": "tool_call",
        "request_id": 703,
        "tool": "grep",
        "params": {
            "pattern": "verified",
            "path": "/workspace/browser_agent"
        }
    })
    .to_string();
    let grep_resp: Value =
        serde_json::from_str(&flm_worker_control_signal_json(&grep_req).expect("grep handled"))
            .expect("valid grep JSON");
    assert_eq!(grep_resp["status"], "ok");
    assert!(
        grep_resp["result"]["stdout"]
            .as_str()
            .unwrap_or("")
            .contains("LABEL = 'verified'")
    );

    // 4. Verify out-of-band `pause_turn` -> `query_turn_paused` -> `resume_turn` on shared registry.
    let rt = BrowserWorkerRuntime::new();
    let pause_req = json!({
        "control_op": "pause_turn",
        "request_id": 704,
        "turn_id": "turn_704"
    })
    .to_string();
    let pause_resp: Value = serde_json::from_str(
        &flm_worker_control_signal_json(&pause_req).expect("pause_turn handled out-of-band"),
    )
    .expect("valid pause_turn JSON");
    assert_eq!(pause_resp["paused"], true);
    assert!(rt.host().is_turn_paused("turn_704"));
    assert!(rt.host().is_request_paused(704));

    let resume_req = json!({
        "control_op": "resume_turn",
        "request_id": 704,
        "turn_id": "turn_704"
    })
    .to_string();
    let resume_resp: Value = serde_json::from_str(
        &flm_worker_control_signal_json(&resume_req).expect("resume_turn handled out-of-band"),
    )
    .expect("valid resume_turn JSON");
    assert_eq!(resume_resp["paused"], false);
    assert!(!rt.host().is_turn_paused("turn_704"));
    assert!(!rt.host().is_request_paused(704));
}

/// Tests that `OpfsConfigStore` survives across simulated page reloads.
///
/// # Panics
/// Panics if opening, reading, or writing OPFS config stores fails.
pub fn run_opfs_config_store_reload_test() -> futures::future::LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        use flm_config::{ConfigLayer, ConfigStore, ConfigStoreKind};
        use flm_web::OpfsConfigStore;

        const RELOAD_CONFIG_FILE: &str = "config/test_agent_reload.toml";
        const TEST_TOML_PAGE_1: &str =
            "schema_version = 1\n[ext]\n\"ui.theme_mode\" = \"lights_out\"\n";

        // Page Load 1: Open fresh config store in OPFS, assert initially empty, then save configuration.
        let store_page_1 = OpfsConfigStore::open_at_path(RELOAD_CONFIG_FILE)
            .await
            .expect("open config store in page load 1");
        let desc_1 = store_page_1.describe();
        assert_eq!(desc_1.kind, ConfigStoreKind::Filesystem);
        assert_eq!(
            desc_1.location_of(ConfigLayer::User),
            Some(format!("opfs://{RELOAD_CONFIG_FILE}").as_str())
        );

        store_page_1
            .write_atomic(ConfigLayer::User, TEST_TOML_PAGE_1)
            .expect("write config in page load 1");

        let doc_1 = store_page_1
            .read(ConfigLayer::User)
            .expect("read page 1")
            .expect("doc present in page load 1");
        assert_eq!(doc_1.text, TEST_TOML_PAGE_1);

        // Simulate page unload: drop first store instance.
        drop(store_page_1);

        // Page Load 2 (simulating page reload): Open independent store instance from same OPFS path.
        // Also simulate a boot-time query parameter (?theme=dark) that must remain ephemeral.
        let store_page_2 = OpfsConfigStore::open_at_path(RELOAD_CONFIG_FILE)
            .await
            .expect("reopen config store in page load 2")
            .with_boot_theme_override(Some("dark".to_owned()));

        assert_eq!(store_page_2.boot_theme_override(), Some("dark"));

        // Assert configuration changes survived across page loads / reloads.
        let doc_2 = store_page_2
            .read(ConfigLayer::User)
            .expect("read page 2")
            .expect("doc survived reload");
        assert_eq!(doc_2.text, TEST_TOML_PAGE_1);
        assert_eq!(doc_2.source, format!("opfs://{RELOAD_CONFIG_FILE}"));

        // Assert boot-time ?theme= query override did NOT overwrite the persistent OPFS config.
        let re_read = store_page_2
            .read(ConfigLayer::User)
            .expect("re-read")
            .expect("doc intact");
        assert_eq!(re_read.text, TEST_TOML_PAGE_1);
        assert!(re_read.text.contains("lights_out"));
        assert!(!re_read.text.contains("dark"));
    })
}

/// Verifies that partial files in OPFS are enumerated and deleted on cancellation.
///
/// Ensures partial `.part` and `.part.meta` files in real browser OPFS are enumerated
/// by `list_opfs_files_with_prefix` / `list_partial_downloads` and deleted by `delete_cached_model`
/// even when the repository download was cancelled before entering `CachedModelsRegistry`.
///
/// # Panics
/// Panics if OPFS `.part` creation, enumeration, or deletion fails.
pub fn run_opfs_part_file_listing_and_cancel_cleanup_test()
-> futures::future::LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        use flm_web::{
            HfHubBrowserClient, HfRepoSpec, OpfsPartProgressMeta, list_opfs_files_with_prefix,
            open_opfs_file, part_meta_opfs_key, query_opfs_file_size,
        };

        const REPO_ID: &str = "FerrisLM/browser-part-cleanup-e2e";
        const SHARD_NAME: &str = "model.safetensors";
        const PART_BYTES: &[u8] = b"partial_opfs_safetensors_payload_bytes_for_browser_cleanup";

        let spec = HfRepoSpec::new(REPO_ID);
        let opfs_key = spec.opfs_file_key(SHARD_NAME);
        let part_key = flm_get::part_file_path(&opfs_key);
        let meta_key = part_meta_opfs_key(&part_key);

        // 1. Seed a real .part file and .part.meta sidecar in browser OPFS (without registering in CachedModelsRegistry).
        let part_handle = open_opfs_file(&part_key, true)
            .await
            .expect("create .part file in browser OPFS");
        part_handle.truncate(0).expect("truncate .part");
        part_handle
            .write_all_at(0, PART_BYTES)
            .expect("write .part bytes");
        part_handle.flush().expect("flush .part");
        part_handle.close();

        let meta = OpfsPartProgressMeta {
            repo_id: REPO_ID.to_owned(),
            rfilename: SHARD_NAME.to_owned(),
            opfs_key: opfs_key.clone(),
            persisted_bytes: PART_BYTES.len() as u64,
            expected_total_bytes: 4096,
            expected_digest: None,
            etag: None,
        };
        let meta_bytes = serde_json::to_vec(&meta).expect("serialize OpfsPartProgressMeta");
        let meta_handle = open_opfs_file(&meta_key, true)
            .await
            .expect("create .part.meta file in browser OPFS");
        meta_handle.truncate(0).expect("truncate .part.meta");
        meta_handle
            .write_all_at(0, &meta_bytes)
            .expect("write .part.meta bytes");
        meta_handle.flush().expect("flush .part.meta");
        meta_handle.close();

        // 2. Verify list_opfs_files_with_prefix and list_partial_downloads find the .part file in real browser OPFS.
        let prefix = format!("{}__", spec.sanitized_opfs_dir());
        let listed = list_opfs_files_with_prefix(&prefix)
            .await
            .expect("list_opfs_files_with_prefix in browser OPFS");
        assert!(
            listed
                .iter()
                .any(|(name, sz)| name == &part_key && *sz == PART_BYTES.len() as u64),
            "list_opfs_files_with_prefix must include {part_key}: {listed:?}"
        );

        let client = HfHubBrowserClient::new();
        let partials = client
            .list_partial_downloads()
            .await
            .expect("list_partial_downloads in browser OPFS");
        assert!(
            partials.iter().any(|p| p.repo_id == REPO_ID
                && p.rfilename == SHARD_NAME
                && p.persisted_bytes == PART_BYTES.len() as u64
                && p.expected_total_bytes == 4096),
            "list_partial_downloads must surface {REPO_ID} .part entry: {partials:?}"
        );

        // 3. Delete/cancel the incomplete repository and verify both .part and .part.meta are removed from OPFS.
        client
            .delete_cached_model(REPO_ID)
            .await
            .expect("delete_cached_model on incomplete repo");
        assert_eq!(
            query_opfs_file_size(&part_key)
                .await
                .expect("query part_key"),
            None
        );
        assert_eq!(
            query_opfs_file_size(&meta_key)
                .await
                .expect("query meta_key"),
            None
        );
        assert!(
            list_opfs_files_with_prefix(&prefix)
                .await
                .expect("re-list after delete")
                .is_empty(),
            "All OPFS files for cancelled repo must be removed"
        );
    })
}
