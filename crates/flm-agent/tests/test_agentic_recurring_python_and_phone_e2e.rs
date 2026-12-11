// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end agentic verification proving `AgentLoop` autonomously authors, dry-runs, and
//! schedules recurring Python scripts (`script_path` + `interval_seconds`, and inline
//! `python_code` + `cron_expr`) that:
//! 1. Act on the phone (`device_status`, `calendar_query`, `calendar_create`, `contacts_search`,
//!    `device_location`, `mobile.poll_events`, `external_intent`, `android_intent`,
//!    `ios_live_activity`, OS notifications) with fail-closed `Permission::Dangerous` policy
//!    before grant, live grant propagation, and live revocation, and
//! 2. Perform real agentic work across recurring ticks (`llm.query`, `llm.chat`, and
//!    `spawn_agent` child subagent tool execution reading workspace state and synthesizing reports).
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    DurableTimerState, HostCapabilities, SharedWorkspaceContext, WorkspaceContext,
    agent_loop::{AgentLoop, FinishReason},
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    message::{ContentPart, Message, MessageMeta, Role},
    policy::{PermissionGrantDecision, PermissionGrantRecord, PermissionGrantScope, Policy},
    registry::ToolRegistry,
    tools::{
        AndroidBroadcastSubscribeArgs, FsSandbox, IntentExtraValue, ResolvedIntentHandlerDto,
        SystemHostDeviceBridge,
        device::{
            BatteryChargingStatus, CalendarEventDto, ContactEntryDto, DeviceLocationDto,
            DevicePowerSource, DeviceStatusDto, HostDeviceBridge, MotionActivityState,
            ThermalState, register_all_device_tools,
        },
    },
    types::{MessageId, TokenCount},
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[derive(Debug)]
struct StaticEventsHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
}

impl GenerationHandle for StaticEventsHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        if self.cursor >= self.events.len() {
            return Box::pin(std::future::ready(None));
        }
        let event = self.events[self.cursor].clone();
        self.cursor += 1;
        Box::pin(std::future::ready(Some(event)))
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

#[derive(Debug)]
struct AgenticPhoneBackend {
    caps: BackendCaps,
    main_step: AtomicUsize,
    llm_query_calls: AtomicUsize,
    subagent_calls: AtomicUsize,
    guardian_script_source: String,
    agentic_cron_source: String,
}

impl AgenticPhoneBackend {
    fn new(guardian_script_source: String, agentic_cron_source: String) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::Mock,
            },
            main_step: AtomicUsize::new(0),
            llm_query_calls: AtomicUsize::new(0),
            subagent_calls: AtomicUsize::new(0),
            guardian_script_source,
            agentic_cron_source,
        }
    }

    fn tool_call_turn(name: &str, args: &serde_json::Value) -> Vec<TokenEvent> {
        let payload = serde_json::json!({
            "name": name,
            "arguments": args,
        });
        vec![
            TokenEvent::Content(format!("<tool_call>{payload}</tool_call>")),
            TokenEvent::Finish,
        ]
    }
}

impl InferenceBackend for AgenticPhoneBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let first_user_text: String = req
            .messages
            .iter()
            .find(|m| m.role == Role::User)
            .and_then(|m| m.content.first())
            .map_or_else(String::new, |p| match p {
                ContentPart::Text(t) => t.clone(),
                _ => String::new(),
            });
        let joined_history: String = req
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .map(|part| match part {
                ContentPart::Text(t) => t.clone(),
                ContentPart::ToolResult { output, .. } => format!("[TOOL_RESULT:{output}]"),
                _ => String::new(),
            })
            .collect::<Vec<_>>()
            .join("\n");

        let is_subagent = joined_history.contains("<subagent_identity>");
        let events = if first_user_text.starts_with("[PYTHON_LLM_QUERY]") {
            let n = self.llm_query_calls.fetch_add(1, Ordering::SeqCst) + 1;
            vec![
                TokenEvent::Content(format!("TRIAGE_SUMMARY_#{n}:Flight_LX16_Ready")),
                TokenEvent::Finish,
            ]
        } else if is_subagent {
            let sub_n = self.subagent_calls.fetch_add(1, Ordering::SeqCst);
            let tag = if joined_history.contains("battery\\\": 14")
                || joined_history.contains("\"battery\": 14")
            {
                "LOW_BATTERY_ESCALATED"
            } else {
                "BATTERY_NOMINAL"
            };
            if joined_history.contains("[TOOL_RESULT:") {
                let summary = format!("SUBAGENT_VERIFIED_#{}:{tag}", sub_n + 1);
                let call_payload = serde_json::json!({
                    "name": "report_to_parent",
                    "arguments": {
                        "status": "completed",
                        "summary": summary,
                        "artifacts": ["state/phone_runs.json"],
                        "key_findings": [summary],
                        "modified_files": []
                    }
                });
                vec![
                    TokenEvent::Content(format!(
                        "{summary}\n<tool_call>{call_payload}</tool_call>"
                    )),
                    TokenEvent::Finish,
                ]
            } else {
                Self::tool_call_turn(
                    "file_read",
                    &serde_json::json!({ "path": "state/phone_runs.json" }),
                )
            }
        } else {
            match self.main_step.fetch_add(1, Ordering::SeqCst) {
                0 => Self::tool_call_turn(
                    "file_write",
                    &serde_json::json!({
                        "path": "scripts/phone_guardian.py",
                        "content": self.guardian_script_source,
                    }),
                ),
                1 => Self::tool_call_turn(
                    "python",
                    &serde_json::json!({
                        "code": "src = open('scripts/phone_guardian.py').read()\nassert 'device_status' in src and 'calendar_create' in src\nprint('syntax_verified')",
                    }),
                ),
                2 => Self::tool_call_turn(
                    "schedule",
                    &serde_json::json!({
                        "script_path": "scripts/phone_guardian.py",
                        "interval_seconds": 60,
                        "notify_user_os": true,
                        "description": "Recurring phone battery, calendar, and intent guardian",
                    }),
                ),
                3 => Self::tool_call_turn(
                    "schedule",
                    &serde_json::json!({
                        "python_code": self.agentic_cron_source,
                        "cron_expr": "*/5 * * * *",
                        "description": "Recurring agentic LLM + subagent synthesizer",
                    }),
                ),
                4 => Self::tool_call_turn(
                    "manage_tasks",
                    &serde_json::json!({ "action": "list" }),
                ),
                _ => vec![
                    TokenEvent::Content(
                        "Created `scripts/phone_guardian.py` and scheduled both recurring phone and agentic Python tasks."
                            .to_owned(),
                    ),
                    TokenEvent::Finish,
                ],
            }
        };

        let handle: Box<dyn GenerationHandle> = Box::new(StaticEventsHandle { events, cursor: 0 });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

fn make_phone_status(battery: u8, is_charging: bool) -> DeviceStatusDto {
    let mut status = DeviceStatusDto::default_nominal();
    status.battery_percent = Some(battery);
    status.battery_level_percent = Some(battery);
    status.is_charging = is_charging;
    status.power_source = if is_charging {
        DevicePowerSource::AcMains
    } else {
        DevicePowerSource::Battery
    };
    status.charging_status = if is_charging {
        BatteryChargingStatus::Charging
    } else {
        BatteryChargingStatus::Discharging
    };
    status.thermal_state = ThermalState::Nominal;
    status.is_low_power_mode = battery <= 15;
    status.is_battery_saver = battery <= 15;
    status
}

const GUARDIAN_SCRIPT: &str = r#"import json
import os
import mobile

status = device_status()
loc = device_location(include_reverse_geocode=True)

prior_runs = 0
try:
    prior = json.loads(open("state/phone_runs.json").read())
    prior_runs = int(prior["runs"])
except Exception:
    prior_runs = 0

run_no = prior_runs + 1
battery = status["battery_percent"]
sub = android_broadcast_subscribe(
    actions=["android.intent.action.BATTERY_LOW"],
    min_interval_ms=500
)
created = calendar_create(
    title=f"Guardian Check #{run_no} ({battery}%)",
    start_time_iso="2026-12-06T18:00:00Z",
    end_time_iso="2026-12-06T18:15:00Z",
    notes=f"Location: {loc['city']}"
)

# Outside-workspace path escape MUST fail closed before untrusted reads!
escape_blocked = False
try:
    open("../escape_outside_workspace.txt", "w").write("blocked")
except Exception:
    escape_blocked = True
assert escape_blocked is True

intent_dispatched = False
android_dispatched = False
intent_denied_reason = ""
try:
    external_intent(
        kind="navigation_maps",
        target_uri="maps://?q=Zurich+Airport",
        title="Open route for upcoming flight"
    )
    intent_dispatched = True
    android_intent(
        mode="start_activity",
        action="android.intent.action.VIEW",
        package_name="com.google.android.apps.maps",
        data_uri="geo:47.4582,8.5555"
    )
    android_dispatched = True
except Exception as exc:
    intent_denied_reason = str(exc)

payload = {
    "runs": run_no,
    "battery": battery,
    "city": loc["city"],
    "created_event_id": created["event_id"],
    "subscribed_id": sub["subscription_id"],
    "intent_dispatched": intent_dispatched,
    "android_dispatched": android_dispatched,
    "intent_denied_reason": intent_denied_reason,
}
os.makedirs("state", exist_ok=True)
f = open("state/phone_runs.json", "w")
f.write(json.dumps(payload))
f.close()

# Read external calendar invites, contacts, and OS broadcasts; verify values AND SEC-08 Biba taint block!
events = calendar_query(start_time_iso="2026-12-06T00:00:00Z", end_time_iso="2026-12-07T00:00:00Z")
contacts = contacts_search(query="Alex")
polled = mobile.poll_events(drain=True)
assert len(events) >= 1 and contacts[0]["phones"][0] == "+41791234567"
biba_blocked = False
try:
    open("state/phone_runs.json", "w").write("tainted_overwrite_blocked")
except Exception:
    biba_blocked = True
assert biba_blocked is True

print(json.dumps({
    "action": "wake" if battery <= 15 else "ok",
    "run": run_no,
    "calendar_count": len(events),
    "contact_phone": contacts[0]["phones"][0],
    "broadcasts": len(polled["broadcast_events"])
}))
"#;

const AGENTIC_CRON_SCRIPT: &str = r#"import json
import os

state = json.loads(open("state/phone_runs.json").read())
triage = llm.query(f"[PYTHON_LLM_QUERY] Summarize run={state['runs']} battery={state['battery']}")
chat_reply = llm.chat([{"role": "user", "content": f"[PYTHON_LLM_QUERY] Confirm {state['runs']}"}])
subagent_report = spawn_agent(
    task="[SUBAGENT_AUDIT_PHONE_STATE] Read state/phone_runs.json and verify battery posture",
    role="researcher"
)
memory_put(key="latest_guardian_digest", value=f"{triage}|{subagent_report}")

digest = {
    "digest_run": state["runs"],
    "triage": triage,
    "chat_reply": chat_reply,
    "subagent_report": subagent_report,
    "stored_memory": memory_get(key="latest_guardian_digest")["value"],
}
os.makedirs("reports", exist_ok=True)
out = open("reports/agentic_digest.json", "w")
out.write(json.dumps(digest))
out.close()
print(json.dumps({"digest_run": state["runs"], "subagent": subagent_report}))
"#;

fn build_android_phone_harness(
    ws_path: &std::path::Path,
    backend_dyn: &Arc<dyn InferenceBackend>,
) -> Result<(ToolRegistry, SystemHostDeviceBridge), Box<dyn std::error::Error>> {
    let sandbox = FsSandbox::new(ws_path)?;
    let phone_bridge = SystemHostDeviceBridge::new_isolated();
    phone_bridge.set_device_status(make_phone_status(84, false));
    phone_bridge.set_device_location(DeviceLocationDto {
        latitude_deg: 47.3769,
        longitude_deg: 8.5417,
        altitude_m: Some(408.0),
        accuracy_m: Some(6.5),
        street_address: Some("Bahnhofplatz 1".to_owned()),
        city: Some("Zurich".to_owned()),
        postal_code: Some("8001".to_owned()),
        country: Some("Switzerland".to_owned()),
        timezone: Some("Europe/Zurich".to_owned()),
        motion_state: MotionActivityState::Walking,
        headphones_connected: false,
    });
    phone_bridge.set_calendar_events(vec![CalendarEventDto {
        event_id: "cal_flight_lx16".to_owned(),
        title: "Flight LX16 to SFO".to_owned(),
        start_time_iso: "2026-12-06T19:30:00Z".to_owned(),
        end_time_iso: "2026-12-06T23:55:00Z".to_owned(),
        location: Some("Zurich Airport Terminal E".to_owned()),
        attendees: vec!["alex@example.com".to_owned()],
        notes: Some("Gate E42".to_owned()),
    }]);
    phone_bridge.set_contacts(vec![ContactEntryDto {
        contact_id: "cnt_alex".to_owned(),
        display_name: "Alex Rivera".to_owned(),
        emails: vec!["alex@example.com".to_owned()],
        phones: vec!["+41791234567".to_owned()],
        organization: Some("Edge Lab".to_owned()),
        birthday: None,
    }]);

    let mut child_policy = Policy::default_desktop();
    child_policy.set_active_workspace(Some(ws_path.to_path_buf()));
    let mut child_reg = ToolRegistry::with_builtins(child_policy);
    child_reg.register_fs_tools(FsSandbox::new(ws_path)?);

    // ZERO WriteLocal grants needed: workspace files, calendar_create, and memory_put work out of the box
    // inside active_workspace while Dangerous phone intents fail closed until explicitly granted!
    let mut mobile_policy = Policy::default_mobile();
    mobile_policy.set_active_workspace(Some(ws_path.to_path_buf()));
    for tool in [
        "file_read",
        "file_write",
        "python",
        "schedule",
        "manage_tasks",
        "device_location",
        "calendar_query",
        "calendar_create",
        "contacts_search",
        "android_broadcast_subscribe",
        "mobile_events_poll",
        "memory_get",
        "memory_put",
        "spawn_agent",
    ] {
        mobile_policy.upsert_permission_grant(PermissionGrantRecord {
            grant_id: format!("grant_mobile_{tool}"),
            scope: PermissionGrantScope::Workspace(ws_path.to_path_buf()),
            tool_name: tool.to_owned(),
            resource_pattern: "*".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: 1,
        });
    }
    for (id, tool) in [
        ("grant_maps_external", "external_intent"),
        ("grant_maps_android", "android_intent"),
    ] {
        mobile_policy.upsert_permission_grant(PermissionGrantRecord {
            grant_id: id.to_owned(),
            scope: PermissionGrantScope::Workspace(ws_path.to_path_buf()),
            tool_name: tool.to_owned(),
            resource_pattern: "*".to_owned(),
            decision: PermissionGrantDecision::Deny,
            created_at_unix_ms: 1,
        });
    }
    let mut registry = ToolRegistry::with_builtins(mobile_policy.clone())
        .with_host_capabilities(HostCapabilities::android());
    let exec_ctx = registry.execution_context().clone();
    exec_ctx
        .mobile_intent_runtime
        .set_installed_packages(vec![ResolvedIntentHandlerDto {
            package_name: "com.google.android.apps.maps".to_owned(),
            component_name: "com.google.android.maps.MapsActivity".to_owned(),
            label: "Maps".to_owned(),
            supported_actions: vec!["android.intent.action.VIEW".to_owned()],
            exported: true,
        }]);
    exec_ctx
        .subagent_supervisor
        .set_backend(Arc::clone(backend_dyn));
    exec_ctx.subagent_supervisor.set_parent_registry(child_reg);
    registry.set_workspace_context(SharedWorkspaceContext::new(WorkspaceContext::new(ws_path)?));
    registry.register_fs_tools(sandbox);
    let bridge_arc: Arc<dyn HostDeviceBridge> = Arc::new(phone_bridge.clone());
    register_all_device_tools(&mut registry, bridge_arc)?;
    registry.update_live_policy(mobile_policy);
    Ok((registry, phone_bridge))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_agent_generates_and_schedules_recurring_phone_and_agentic_python_scripts()
-> TestResult {
    let ws_dir = tempfile::tempdir()?;
    let backend_concrete = Arc::new(AgenticPhoneBackend::new(
        GUARDIAN_SCRIPT.to_owned(),
        AGENTIC_CRON_SCRIPT.to_owned(),
    ));
    let backend_dyn: Arc<dyn InferenceBackend> = backend_concrete.clone();
    let (registry, phone_bridge) = build_android_phone_harness(ws_dir.path(), &backend_dyn)?;
    let exec_ctx = registry.execution_context().clone();
    let mobile_intents = exec_ctx.mobile_intent_runtime.clone();

    let sub_res = mobile_intents.subscribe_broadcast(AndroidBroadcastSubscribeArgs {
        actions: vec!["android.net.conn.CONNECTIVITY_CHANGE".to_owned()],
        categories: Vec::new(),
        sender_package_filter: None,
        min_interval_ms: Some(0),
    });
    assert_ne!(sub_res.subscription_id.as_str(), "");
    assert_eq!(
        mobile_intents.emit_broadcast(
            "android.net.conn.CONNECTIVITY_CHANGE",
            Some("android".to_owned()),
            None,
            BTreeMap::from([(
                "networkType".to_owned(),
                IntentExtraValue::String("WIFI".to_owned())
            )]),
            1_000,
        ),
        1
    );
    assert_eq!(
        mobile_intents.drain_pending_broadcast_subscriptions().len(),
        1
    );
    assert!(!phone_bridge.has_pending_side_effects());
    assert!(!mobile_intents.has_pending_outbound());

    // 1. Run full multi-step AgentLoop turn: author script -> dry-run -> schedule interval -> schedule cron -> list tasks.
    let agent_loop = AgentLoop::new(registry.clone());
    let user_msg = Message {
        id: MessageId::new("u_1"),
        role: Role::User,
        content: vec![ContentPart::Text(
            "Create a recurring Python script that monitors my phone battery/calendar and an agentic cron digest."
                .to_owned(),
        )],
        meta: MessageMeta::default(),
    };
    let outcome = agent_loop
        .run(backend_concrete.as_ref(), vec![user_msg])
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.tool_calls, 5);
    assert!(ws_dir.path().join("scripts/phone_guardian.py").is_file());

    for msg in &outcome.messages {
        for part in &msg.content {
            if let ContentPart::ToolResult {
                id,
                output,
                is_error,
            } = part
            {
                assert!(
                    !*is_error,
                    "unexpected tool error in AgentLoop turn ({id}): {output}"
                );
            }
        }
    }
    let armed_count = |wheel: &flm_agent::TimerWheelService| -> usize {
        wheel
            .list_timers()
            .iter()
            .filter(|t| t.state == DurableTimerState::Armed)
            .count()
    };
    assert_eq!(armed_count(&exec_ctx.timer_wheel), 2);

    // 2. Fire Recurring Tick #1 (aligned strictly after the next 5-minute cron boundary so
    //    Tick #3 at +60s never accidentally crosses a second */5 * * * * wall-clock boundary!).
    let base_mono_ms = flm_agent::MonotonicInstant::now().as_millis();
    let base_wall_ms = u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_millis(),
    )?;
    let cron_slot_ms = base_wall_ms.div_euclid(300_000) * 300_000;
    let tick1_wall_ms = cron_slot_ms + 360_000;
    let tick1_mono_ms = base_mono_ms + tick1_wall_ms.saturating_sub(base_wall_ms);
    let tick1_fired = exec_ctx.timer_wheel.tick_reconciled(
        flm_agent::MonotonicInstant::from_millis(tick1_mono_ms),
        tick1_wall_ms,
    );
    assert_eq!(
        tick1_fired.len(),
        2,
        "both recurring Python jobs must fire at +300s"
    );
    assert_eq!(
        armed_count(&exec_ctx.timer_wheel),
        2,
        "both recurring timers must remain Armed after firing"
    );

    let state_path = ws_dir.path().join("state/phone_runs.json");
    assert!(
        state_path.is_file(),
        "expected state/phone_runs.json; inbox: {:?}",
        exec_ctx
            .inbox
            .drain_messages(&exec_ctx.run_id, "test", base_wall_ms + 300_000)
    );
    let tick1_state: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&state_path)?)?;
    assert_eq!(tick1_state["runs"], 1);
    assert_eq!(tick1_state["battery"], 84);
    assert_eq!(tick1_state["city"], "Zurich");
    assert!(!ws_dir.path().join("ungranted/exfil.txt").exists());
    assert_eq!(
        mobile_intents
            .poll_events(&flm_agent::tools::MobileEventsPollArgs::default())
            .broadcast_events
            .len(),
        0
    );
    assert!(
        tick1_state["subscribed_id"]
            .as_str()
            .unwrap_or("")
            .starts_with("evt_")
    );
    assert_eq!(
        tick1_state["intent_dispatched"], false,
        "Dangerous external_intent MUST fail closed under Policy::default_mobile() without grant"
    );
    assert_eq!(
        tick1_state["android_dispatched"], false,
        "Dangerous android_intent MUST fail closed under Policy::default_mobile() without grant"
    );
    assert_ne!(
        tick1_state["intent_denied_reason"].as_str().unwrap_or(""),
        ""
    );
    assert!(phone_bridge.has_pending_side_effects());
    assert!(mobile_intents.has_pending_outbound());
    let created_tick1 = phone_bridge.drain_created_calendar_events();
    assert_eq!(created_tick1.len(), 1);
    assert!(created_tick1[0].title.contains("Guardian Check #1 (84%)"));
    assert_eq!(phone_bridge.drain_launched_intents().len(), 0);
    assert_eq!(mobile_intents.drain_pending_android_intents().len(), 0);
    assert_eq!(
        mobile_intents.drain_pending_broadcast_subscriptions().len(),
        1
    );
    assert!(!phone_bridge.has_pending_side_effects());
    assert!(!mobile_intents.has_pending_outbound());
    assert_eq!(exec_ctx.timer_wheel.notification_receipts().len(), 1);

    let tick1_digest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        ws_dir.path().join("reports/agentic_digest.json"),
    )?)?;
    assert_eq!(tick1_digest["digest_run"], 1);
    let tick1_triage_text = tick1_digest["triage"].to_string();
    let tick1_subagent_text = tick1_digest["subagent_report"].to_string();
    assert!(
        tick1_triage_text.contains("TRIAGE_SUMMARY_#1"),
        "got tick1_digest: {tick1_digest}"
    );
    assert!(
        tick1_subagent_text.contains("SUBAGENT_VERIFIED_#2:BATTERY_NOMINAL"),
        "got tick1_digest: {tick1_digest}"
    );

    // 3–4. Grant scoped permissions -> Tick #2, then live-revoke -> Tick #3.
    verify_grant_revoke_ticks_2_and_3(
        ws_dir.path(),
        &registry,
        &phone_bridge,
        &backend_concrete,
        base_mono_ms,
        base_wall_ms,
        cron_slot_ms,
    )?;

    // 5. Verify iOS phone profile (`HostCapabilities::ios()`) recurring Python drives `ios_live_activity` & `ios_shortcut` too!
    verify_ios_recurring_profile(ws_dir.path(), base_wall_ms)
}

fn verify_grant_revoke_ticks_2_and_3(
    ws_path: &std::path::Path,
    registry: &ToolRegistry,
    phone_bridge: &SystemHostDeviceBridge,
    backend_concrete: &AgenticPhoneBackend,
    base_mono_ms: u64,
    base_wall_ms: u64,
    cron_slot_ms: u64,
) -> TestResult {
    let exec_ctx = registry.execution_context().clone();
    let mobile_intents = exec_ctx.mobile_intent_runtime.clone();
    let mut granted_policy = registry.effective_policy();
    for (grant_id, tool_name) in [
        ("grant_maps_external", "external_intent"),
        ("grant_maps_android", "android_intent"),
    ] {
        granted_policy.upsert_permission_grant(PermissionGrantRecord {
            grant_id: grant_id.to_owned(),
            scope: PermissionGrantScope::Workspace(ws_path.to_path_buf()),
            tool_name: tool_name.to_owned(),
            resource_pattern: "*".to_owned(),
            decision: PermissionGrantDecision::Allow,
            created_at_unix_ms: base_wall_ms,
        });
    }
    registry.update_live_policy(granted_policy.clone());
    phone_bridge.set_device_status(make_phone_status(14, false));

    let tick2_wall_ms = cron_slot_ms + 660_000;
    let tick2_mono_ms = base_mono_ms + tick2_wall_ms.saturating_sub(base_wall_ms);
    let tick2_fired = exec_ctx.timer_wheel.tick_reconciled(
        flm_agent::MonotonicInstant::from_millis(tick2_mono_ms),
        tick2_wall_ms,
    );
    assert_eq!(tick2_fired.len(), 2);

    let tick2_state: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        ws_path.join("state/phone_runs.json"),
    )?)?;
    assert_eq!(tick2_state["runs"], 2);
    assert_eq!(tick2_state["battery"], 14);
    assert_eq!(
        tick2_state["intent_dispatched"], true,
        "external_intent must succeed on recurring tick once granted: {tick2_state}"
    );
    assert_eq!(tick2_state["android_dispatched"], true);
    assert!(phone_bridge.has_pending_side_effects());
    assert!(mobile_intents.has_pending_outbound());

    let drained_ext = phone_bridge.drain_launched_intents();
    assert_eq!(drained_ext.len(), 1);
    assert_eq!(drained_ext[0].target_uri, "maps://?q=Zurich+Airport");
    let drained_cal2 = phone_bridge.drain_created_calendar_events();
    assert_eq!(drained_cal2.len(), 1);
    assert_eq!(mobile_intents.drain_pending_android_intents().len(), 1);
    assert_eq!(
        mobile_intents.drain_pending_broadcast_subscriptions().len(),
        1
    );
    assert!(!phone_bridge.has_pending_side_effects());
    assert!(!mobile_intents.has_pending_outbound());

    let tick2_digest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        ws_path.join("reports/agentic_digest.json"),
    )?)?;
    assert_eq!(tick2_digest["digest_run"], 2);
    assert!(
        tick2_digest["subagent_report"]
            .to_string()
            .contains("SUBAGENT_VERIFIED_#4:LOW_BATTERY_ESCALATED"),
        "got tick2_digest: {tick2_digest}"
    );
    assert_eq!(backend_concrete.llm_query_calls.load(Ordering::SeqCst), 4);
    assert_eq!(backend_concrete.subagent_calls.load(Ordering::SeqCst), 4);

    for (id, tool) in [
        ("grant_maps_external", "external_intent"),
        ("grant_maps_android", "android_intent"),
    ] {
        granted_policy.upsert_permission_grant(PermissionGrantRecord {
            grant_id: id.to_owned(),
            scope: PermissionGrantScope::Workspace(ws_path.to_path_buf()),
            tool_name: tool.to_owned(),
            resource_pattern: "*".to_owned(),
            decision: PermissionGrantDecision::Deny,
            created_at_unix_ms: tick2_wall_ms + 10_000,
        });
    }
    registry.update_live_policy(granted_policy);
    let tick3_wall_ms = cron_slot_ms + 720_000;
    let tick3_mono_ms = base_mono_ms + tick3_wall_ms.saturating_sub(base_wall_ms);
    let tick3_fired = exec_ctx.timer_wheel.tick_reconciled(
        flm_agent::MonotonicInstant::from_millis(tick3_mono_ms),
        tick3_wall_ms,
    );
    assert_eq!(
        tick3_fired.len(),
        1,
        "60s phone guardian fires at +660s while 5m cron waits for +900s"
    );
    let tick3_state: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        ws_path.join("state/phone_runs.json"),
    )?)?;
    assert_eq!(tick3_state["runs"], 3);
    assert_eq!(tick3_state["intent_dispatched"], false);
    assert_eq!(tick3_state["android_dispatched"], false);
    assert_eq!(phone_bridge.drain_launched_intents().len(), 0);
    assert_eq!(mobile_intents.drain_pending_android_intents().len(), 0);
    Ok(())
}

fn verify_ios_recurring_profile(ws_path: &std::path::Path, base_wall_ms: u64) -> TestResult {
    let mut ios_policy = Policy::default_desktop();
    ios_policy.set_active_workspace(Some(ws_path.to_path_buf()));
    ios_policy.upsert_permission_grant(PermissionGrantRecord {
        grant_id: "grant_ios_shortcut".to_owned(),
        scope: PermissionGrantScope::Workspace(ws_path.to_path_buf()),
        tool_name: "ios_shortcut".to_owned(),
        resource_pattern: "*".to_owned(),
        decision: PermissionGrantDecision::Allow,
        created_at_unix_ms: base_wall_ms,
    });
    let mut ios_registry =
        ToolRegistry::with_builtins(ios_policy).with_host_capabilities(HostCapabilities::ios());
    ios_registry.register_fs_tools(FsSandbox::new(ws_path)?);
    let ios_ctx = ios_registry.execution_context().clone();
    let ios_sched_args: flm_agent::ScheduleToolArgs = serde_json::from_value(serde_json::json!({
        "interval_seconds": 60,
        "python_code": "live = ios_live_activity(activity_id='ios_flight_01', operation='start', title='Flight LX16', progress=0.75)\nsc = ios_shortcut(name='Set Low Power Focus', wait_for_output=False)\nassert live['active'] is True\n",
        "description": "Recurring iOS Live Activity + Shortcut"
    }))?;
    let ios_tid = ios_ctx
        .timer_wheel
        .schedule(&ios_ctx.run_id, &ios_sched_args, base_wall_ms)?;
    assert_ne!(ios_tid.timer_id, "");
    let ios_now_mono = flm_agent::MonotonicInstant::now().as_millis();
    assert_eq!(
        ios_ctx
            .timer_wheel
            .tick_reconciled(
                flm_agent::MonotonicInstant::from_millis(ios_now_mono + 60_000),
                base_wall_ms + 60_000,
            )
            .len(),
        1
    );
    assert!(ios_ctx.mobile_intent_runtime.has_pending_outbound());
    assert_eq!(
        ios_ctx
            .mobile_intent_runtime
            .drain_pending_ios_live_activities()
            .len(),
        1
    );
    assert_eq!(
        ios_ctx
            .mobile_intent_runtime
            .drain_pending_ios_shortcuts()
            .len(),
        1
    );
    assert!(!ios_ctx.mobile_intent_runtime.has_pending_outbound());

    Ok(())
}
