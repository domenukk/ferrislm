// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end `flm-chat` + `flm-ffi` Gate R verification for:
//! 1. Two-stage recurring Python gatekeepers (`DurableOrchestrator` & `ScriptScheduler`):
//!    Stage 0 (`0` LLM calls when `{"action": "ok"}`) -> Stage 1 full LLM wakeup escalation
//!    when live phone battery drops on `HostDeviceBridge`, plus durable `PermissionGrantRecord`
//!    activation/revocation across `PythonTool` and `TimerWheelService`.
//! 2. Cold headless OS wake-up (`reset_app` -> `fire_due_scheduled_tasks_headless_sync`) executing
//!    phone tools via `SystemHostDeviceBridge::shared()` and flagging pending side effects through
//!    `has_pending_host_device_side_effects()` and JNI `nativeHasPendingDeviceSideEffects`.
//! 3. `ChatAppMontyHostBridge` (`ConcurrentTerminalSession` `MontyRepl`) live `llm.query`,
//!    `llm.chat`, `llm.batch`, `agent.status`, and `mobile.*` phone dispatch.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    DurableTimerRecord, DurableTimerState, PermissionGrantDecision, PermissionGrantRecord,
    PermissionGrantScope, ScheduledPayload,
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    message::ContentPart,
    terminal::MontyHostBridgeProvider,
    tools::device::{
        BatteryChargingStatus, CalendarEventDto, DevicePowerSource, DeviceStatusDto,
        HostDeviceBridge, ThermalState,
    },
    types::TokenCount,
};
use flm_chat::{
    ChatApp, ConversationId, ModelEntry, ModelStatus, PresetId,
    app::terminal::ChatAppMontyHostBridge,
    app_mount::ChatConfig,
    scripts::{RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunner},
    workspace::WorkspaceService,
};
use flm_ffi::{
    api::{
        device_bridge::{
            drain_created_calendar_events, drain_launched_external_intents,
            has_pending_host_device_side_effects, sync_host_calendar_events,
            sync_host_device_status,
        },
        scripts::scheduler_for,
        scripts_wakeups::{
            Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeHasPendingDeviceSideEffects,
            fire_due_scheduled_tasks_headless_sync,
        },
    },
    get_or_init_headless_app, reset_app,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Debug)]
struct StaticHandle {
    events: Vec<TokenEvent>,
    idx: usize,
}

impl GenerationHandle for StaticHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        if self.idx >= self.events.len() {
            return Box::pin(std::future::ready(None));
        }
        let ev = self.events[self.idx].clone();
        self.idx += 1;
        Box::pin(std::future::ready(Some(ev)))
    }

    fn abort(&mut self) {
        self.idx = self.events.len();
    }
}

#[derive(Debug)]
struct CountingWakeupBackend {
    caps: BackendCaps,
    calls: AtomicUsize,
}

impl CountingWakeupBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(16_384),
                execution_path: ExecutionPath::Mock,
            },
            calls: AtomicUsize::new(0),
        }
    }
}

impl InferenceBackend for CountingWakeupBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let prompt = match req.messages.last().and_then(|m| m.content.first()) {
            Some(ContentPart::Text(s)) => s.as_str(),
            _ => "",
        };
        let handle: Box<dyn GenerationHandle> = Box::new(StaticHandle {
            events: vec![
                TokenEvent::Content(format!("PROACTIVE_AGENT_ALERT_#{n}: {prompt}")),
                TokenEvent::Finish,
            ],
            idx: 0,
        });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

fn phone_status(battery: u8) -> DeviceStatusDto {
    let mut status = DeviceStatusDto::default_nominal();
    status.battery_percent = Some(battery);
    status.battery_level_percent = Some(battery);
    status.is_charging = false;
    status.power_source = DevicePowerSource::Battery;
    status.charging_status = BatteryChargingStatus::Discharging;
    status.thermal_state = ThermalState::Nominal;
    status.is_low_power_mode = battery <= 15;
    status
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_two_stage_recurring_python_phone_gatekeeper_durable_grants_and_monty_repl_bridge()
-> TestResult {
    let store_dir = tempfile::tempdir()?;
    let backend_concrete = Arc::new(CountingWakeupBackend::new());
    let backend: Arc<dyn InferenceBackend> = backend_concrete.clone();
    let app = ChatApp::open(ChatConfig::new(store_dir.path()), backend).await?;
    app.catalogue()
        .write()
        .await
        .register_model(ModelEntry::new(
            "gemma-4-e4b",
            store_dir.path().join("gemma-4-e4b"),
            ModelStatus::Ready,
            1024,
            None,
        ));

    let phone_bridge = flm_agent::SystemHostDeviceBridge::new_isolated();
    phone_bridge.set_device_status(phone_status(85));
    phone_bridge.set_calendar_events(vec![CalendarEventDto {
        event_id: "evt_lx16".to_owned(),
        title: "Flight LX16".to_owned(),
        start_time_iso: "2026-12-06T19:30:00Z".to_owned(),
        end_time_iso: "2026-12-06T23:00:00Z".to_owned(),
        location: Some("ZRH".to_owned()),
        attendees: Vec::new(),
        notes: None,
    }]);
    let bridge_arc: Arc<dyn HostDeviceBridge> = Arc::new(phone_bridge.clone());
    app.register_host_device_bridge(bridge_arc)?;

    let conv_id = app.create_conversation(PresetId::assistant()).await?;
    let scheduler = flm_chat::scripts::ScriptScheduler::open(store_dir.path())?;

    let gatekeeper_code = r#"import json
st = device_status()
cal = calendar_query(start_time_iso="2026-12-06T00:00:00Z", end_time_iso="2026-12-07T00:00:00Z")
if st["battery_percent"] <= 15 and len(cal) > 0:
    print(json.dumps({"action": "wake", "reason": f"Battery critical ({st['battery_percent']}%) before {cal[0]['title']}"}))
else:
    print(json.dumps({"action": "ok"}))
"#;

    let now_ms: u64 = 1_765_000_000_000;
    app.durable_orchestrator()
        .lock()
        .map_err(|e| e.to_string())?
        .schedule_timer(DurableTimerRecord {
            timer_id: "tmr_phone_gatekeeper".to_owned(),
            owner_run_id: conv_id.as_str().to_owned(),
            fire_at_unix_ms: now_ms,
            repeat_interval_ms: Some(60_000),
            prompt: (ScheduledPayload::PythonScript {
                code: gatekeeper_code.to_owned(),
                description: Some("Recurring Stage-0 phone battery gatekeeper".to_owned()),
            })
            .to_wire_prompt(),
            cancel_condition: flm_agent::TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });

    // Tick 1 (battery = 85%): Stage-0 Python runs phone tools and emits `{"action": "ok"}` with ZERO LLM calls!
    let fired_tick1 = app.tick_unified_scheduled_tasks(&scheduler, now_ms).await?;
    assert!(fired_tick1.contains(&"tmr_phone_gatekeeper".to_owned()));
    assert_eq!(
        backend_concrete.calls.load(Ordering::SeqCst),
        0,
        "Nominal Stage-0 recurring Python tick MUST consume zero LLM calls"
    );
    assert_eq!(app.get_queue(&conv_id).await.items.len(), 0);

    // Tick 2 (battery drops to 11% at +60s): Stage-0 Python escalates `{"action": "wake", ...}` -> Stage-1 LLM runs!
    phone_bridge.set_device_status(phone_status(11));
    let fired_tick2 = app
        .tick_unified_scheduled_tasks(&scheduler, now_ms + 60_000)
        .await?;
    assert!(fired_tick2.contains(&"tmr_phone_gatekeeper".to_owned()));
    assert_eq!(
        backend_concrete.calls.load(Ordering::SeqCst),
        1,
        "Critical phone battery in Stage-0 Python MUST escalate to exactly 1 Stage-1 LLM wakeup"
    );
    let queued = app.get_queue(&conv_id).await.items;
    assert_eq!(queued.len(), 1);
    assert!(
        queued[0]
            .prompt_text
            .contains("Battery critical (11%) before Flight LX16")
    );
    assert!(queued[0].prompt_text.contains("PROACTIVE_AGENT_ALERT_#1"));

    // Verify ScriptScheduler (`flm_workspace` workspace script via `"default"` alias) also escalates Stage-0 wakeups!
    let ws = WorkspaceService::for_store_dir(store_dir.path())?;
    ws.write_file(
        "sandbox",
        "scripts/sched_wake.py",
        "import json\nst = device_status()\nans = llm.query('Check charger')\nprint(json.dumps({'action': 'wake', 'reason': f'Scheduled script alert {st[\"battery_percent\"]}% ({ans})'}))\n",
    )?;
    let sched_task = scheduler.schedule(
        ScheduleScriptRequest {
            script: RunScriptRequest {
                root_id: "default".to_owned(),
                rel_path: "scripts/sched_wake.py".to_owned(),
                runner: ScriptRunner::EmbeddedPython,
                args: Vec::new(),
            },
            spec: ScheduleSpec::Cron {
                expr: "*/5 * * * *".to_owned(),
            },
            label: "Recurring workspace cron alert".to_owned(),
        },
        now_ms + 60_000,
    )?;
    let fired_sched = scheduler.tick(&app, now_ms + 360_000).await?;
    assert_eq!(fired_sched, vec![sched_task.task_id]);
    assert_eq!(
        backend_concrete.calls.load(Ordering::SeqCst),
        3,
        "Script ran in-script llm.query() (+1) AND escalated Stage-1 wakeup (+1)"
    );
    let hb_queued = app
        .get_queue(&ConversationId::new(
            flm_config::DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID,
        ))
        .await
        .items;
    assert_eq!(hb_queued.len(), 1);
    assert!(
        hb_queued[0]
            .prompt_text
            .contains("Scheduled script alert 11%")
    );

    assert_monty_repl_bridge_and_durable_grants(&app, store_dir.path(), &phone_bridge, now_ms).await
}

async fn assert_monty_repl_bridge_and_durable_grants(
    app: &ChatApp,
    store_path: &std::path::Path,
    phone_bridge: &flm_agent::SystemHostDeviceBridge,
    now_ms: u64,
) -> TestResult {
    // Verify ChatAppMontyHostBridge (`MontyRepl` backing bridge) for `llm.*`, `agent.*`, and `mobile.*`,
    // plus live `grant_permission_durable` and `revoke_permission_durable` enforcement!
    let repl_bridge = ChatAppMontyHostBridge::new(app.clone());
    assert_eq!(repl_bridge.list_models()?.len(), 1);
    let repl_query = repl_bridge.call_llm(
        flm_agent::terminal::MontyLlmBridgeMethod::Query,
        &serde_json::json!({ "prompt": "Hello from REPL" }),
    )?;
    assert!(
        repl_query
            .as_str()
            .is_some_and(|text| text.contains("Hello from REPL"))
    );
    let repl_batch = repl_bridge.call_llm(
        flm_agent::terminal::MontyLlmBridgeMethod::Batch,
        &serde_json::json!({ "inputs": ["A", "B"] }),
    )?;
    assert_eq!(repl_batch.as_array().map(Vec::len), Some(2));
    let repl_agent_status = repl_bridge.call_agent(
        flm_agent::terminal::MontyAgentBridgeMethod::Status,
        &serde_json::json!({}),
    )?;
    assert!(repl_agent_status.is_object());
    let repl_dev = repl_bridge.call_mobile(
        flm_agent::terminal::MontyMobileBridgeMethod::DeviceStatus,
        &serde_json::json!({}),
    )?;
    assert_eq!(
        repl_dev
            .get("battery_percent")
            .and_then(serde_json::Value::as_u64),
        Some(11)
    );

    // Durable Deny -> Allow -> Deny propagation on `mobile.external_intent`!
    app.grant_permission_durable(PermissionGrantRecord {
        grant_id: "deny_dial_initially".to_owned(),
        scope: PermissionGrantScope::Workspace(store_path.to_path_buf()),
        tool_name: "external_intent".to_owned(),
        resource_pattern: "*".to_owned(),
        decision: PermissionGrantDecision::Deny,
        created_at_unix_ms: now_ms,
    })
    .await?;
    match repl_bridge.call_mobile(
        flm_agent::terminal::MontyMobileBridgeMethod::ExternalIntent,
        &serde_json::json!({ "kind": "dial_phone", "target_uri": "tel:+41791234567" }),
    ) {
        Err(err) => assert_ne!(err.to_string(), ""),
        Ok(_) => return Err("explicit Deny grant must block mobile.external_intent".into()),
    }

    assert!(app.revoke_permission_durable("deny_dial_initially").await?);
    app.grant_permission_durable(PermissionGrantRecord {
        grant_id: "durable_dial_grant".to_owned(),
        scope: PermissionGrantScope::Workspace(store_path.to_path_buf()),
        tool_name: "external_intent".to_owned(),
        resource_pattern: "*".to_owned(),
        decision: PermissionGrantDecision::Allow,
        created_at_unix_ms: now_ms,
    })
    .await?;
    let dial_ok = repl_bridge.call_mobile(
        flm_agent::terminal::MontyMobileBridgeMethod::ExternalIntent,
        &serde_json::json!({ "kind": "dial_phone", "target_uri": "tel:+41791234567" }),
    )?;
    assert_eq!(
        dial_ok.get("launched").and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(phone_bridge.drain_launched_intents().len(), 1);

    assert!(app.revoke_permission_durable("durable_dial_grant").await?);
    app.grant_permission_durable(PermissionGrantRecord {
        grant_id: "deny_dial_after_revoke".to_owned(),
        scope: PermissionGrantScope::Workspace(store_path.to_path_buf()),
        tool_name: "external_intent".to_owned(),
        resource_pattern: "*".to_owned(),
        decision: PermissionGrantDecision::Deny,
        created_at_unix_ms: now_ms + 1,
    })
    .await?;
    match repl_bridge.call_mobile(
        flm_agent::terminal::MontyMobileBridgeMethod::ExternalIntent,
        &serde_json::json!({ "kind": "dial_phone", "target_uri": "tel:+41791234567" }),
    ) {
        Err(err) => assert_ne!(err.to_string(), ""),
        Ok(_) => return Err("post-revoke Deny grant must block mobile.external_intent".into()),
    }
    assert!(
        app.revoke_permission_durable("deny_dial_after_revoke")
            .await?
    );

    Ok(())
}

#[test]
fn test_cold_headless_wakeup_executes_recurring_phone_script_and_flags_jni_side_effects()
-> TestResult {
    reset_app();
    let cleared_cal = drain_created_calendar_events();
    let cleared_intents = drain_launched_external_intents();
    assert!(cleared_cal.len() + cleared_intents.len() < usize::MAX);
    assert!(!has_pending_host_device_side_effects());
    assert!(
        !Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeHasPendingDeviceSideEffects(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    );

    let dir = tempfile::tempdir()?;
    let store_str = dir.path().to_string_lossy().into_owned();

    // Push phone telemetry into `SystemHostDeviceBridge::shared()` and schedule a recurring phone Python script,
    // then call `reset_app()` to simulate a cold Android background WorkManager wake-up!
    sync_host_device_status(phone_status(22));
    sync_host_calendar_events(vec![CalendarEventDto {
        event_id: "evt_standup".to_owned(),
        title: "Morning Standup".to_owned(),
        start_time_iso: "2026-12-06T09:00:00Z".to_owned(),
        end_time_iso: "2026-12-06T09:30:00Z".to_owned(),
        location: None,
        attendees: Vec::new(),
        notes: None,
    }]);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let task_id = rt.block_on(async {
        let app = get_or_init_headless_app(&store_str).await?;
        let ws = WorkspaceService::for_store_dir(dir.path())?;
        ws.write_file(
            "sandbox",
            "headless_phone_cron.py",
            r#"import json
st = device_status()
created = calendar_create(
    title=f"Charge Phone ({st['battery_percent']}%) before Morning Standup",
    start_time_iso="2026-12-06T08:30:00Z",
    end_time_iso="2026-12-06T08:45:00Z"
)
payload = json.dumps({"battery": st["battery_percent"], "created": created["title"]})
events = calendar_query(start_time_iso="2026-12-06T00:00:00Z", end_time_iso="2026-12-07T00:00:00Z")
assert len(events) >= 1 and events[0]["title"] == "Morning Standup"
print(payload)
"#,
        )?;
        let scheduler = scheduler_for(&app)?;
        let now_ms = flm_chat::scripts::now_unix_ms();
        let task_record = scheduler.schedule(
            ScheduleScriptRequest {
                script: RunScriptRequest {
                    root_id: "sandbox".to_owned(),
                    rel_path: "headless_phone_cron.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec: ScheduleSpec::DelaySeconds { seconds: 0 },
                label: "Cold headless phone reminder".to_owned(),
            },
            now_ms.saturating_sub(1_000),
        )?;
        Ok::<String, Box<dyn std::error::Error>>(task_record.task_id)
    })?;

    // 1. First cold headless wake-up WITHOUT durable grants MUST fail closed (`ScriptRunOutcome::Denied`)!
    reset_app();
    let (denied_fired_ids, _plan1) = fire_due_scheduled_tasks_headless_sync(&store_str)?;
    assert_eq!(denied_fired_ids, vec![task_id]);
    let after_ungranted = flm_chat::scripts::ScriptScheduler::open(dir.path())?.list();
    assert!(matches!(
        after_ungranted[0].last_run.as_ref().map(|r| &r.outcome),
        Some(flm_chat::scripts::ScriptRunOutcome::Denied { .. })
    ));
    assert!(!has_pending_host_device_side_effects());

    // 2. Persist durable PermissionGrantRecords into `trajectories.redb`, drop `GLOBAL_APP` (`reset_app()`),
    //    and verify cold headless wake-up reloads persisted grants, runs the phone script, and flags JNI side effects!
    let granted_task_id = rt.block_on(async {
        let app = get_or_init_headless_app(&store_str).await?;
        for tool in ["calendar_create", "file_write", "calendar_query"] {
            app.grant_permission_durable(PermissionGrantRecord {
                grant_id: format!("headless_grant_{tool}"),
                scope: PermissionGrantScope::Workspace(dir.path().to_path_buf()),
                tool_name: tool.to_owned(),
                resource_pattern: "*".to_owned(),
                decision: PermissionGrantDecision::Allow,
                created_at_unix_ms: 1,
            })
            .await?;
        }
        let scheduler = scheduler_for(&app)?;
        let now_ms = flm_chat::scripts::now_unix_ms();
        let task_record = scheduler.schedule(
            ScheduleScriptRequest {
                script: RunScriptRequest {
                    root_id: "sandbox".to_owned(),
                    rel_path: "headless_phone_cron.py".to_owned(),
                    runner: ScriptRunner::EmbeddedPython,
                    args: Vec::new(),
                },
                spec: ScheduleSpec::DelaySeconds { seconds: 0 },
                label: "Authorized cold headless phone reminder".to_owned(),
            },
            now_ms.saturating_sub(1_000),
        )?;
        Ok::<String, Box<dyn std::error::Error>>(task_record.task_id)
    })?;

    reset_app();
    let (fired_ids, _plan2) = fire_due_scheduled_tasks_headless_sync(&store_str)?;
    assert_eq!(fired_ids, vec![granted_task_id.clone()]);

    let tasks_after = flm_chat::scripts::ScriptScheduler::open(dir.path())?.list();
    let granted_task = tasks_after
        .iter()
        .find(|t| t.task_id == granted_task_id)
        .ok_or("missing granted task")?;
    let last_run = granted_task
        .last_run
        .as_ref()
        .ok_or("missing granted last_run")?;
    assert_eq!(
        last_run.outcome,
        flm_chat::scripts::ScriptRunOutcome::Exited { code: 0 }
    );
    let report: serde_json::Value = serde_json::from_str(last_run.stdout_tail.trim())?;
    assert_eq!(report["battery"], 22);
    assert_eq!(
        report["created"],
        "Charge Phone (22%) before Morning Standup"
    );

    // JNI side-effect probe MUST return `true` (`JNI_TRUE`) until the host bridge drains `created_calendar_events`!
    assert!(has_pending_host_device_side_effects());
    assert!(
        Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeHasPendingDeviceSideEffects(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    );
    let drained = drain_created_calendar_events();
    assert_eq!(drained.len(), 1);
    assert_eq!(
        drained[0].title,
        "Charge Phone (22%) before Morning Standup"
    );
    assert!(!has_pending_host_device_side_effects());
    assert!(
        !Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeHasPendingDeviceSideEffects(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    );

    reset_app();
    Ok(())
}
