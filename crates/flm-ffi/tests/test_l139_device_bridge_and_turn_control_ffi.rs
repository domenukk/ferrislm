// verification-level: V5
#![forbid(unsafe_code)]
//! `L139.A.5` — Integration tests for `HostDeviceBridge` telemetry synchronization,
//! interactive turn-stepping (`pause_turn`, `inspect_paused_tool`, `step_turn`,
//! `reject_paused_tool`, `steer_turn`), conversation pinning & CRDT handoff
//! (`set_conversation_pinned`, `export_conversation_handoff`, `import_conversation_handoff`),
//! and keybinding / RPC dispatch (`handle_composer_key_event`, `dispatch_key_action`).
#![cfg(test)]

use std::{
    error::Error,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    AsyncFunctionTool, BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, Permission, Role, TokenCount, TokenEvent,
    ToolName, ToolSpec,
    tools::device::{
        BatteryChargingStatus, CalendarEventDto, CalendarQueryRequest, ContactEntryDto,
        ContactsSearchRequest, CreateCalendarEventRequest, DeviceLocationDto, DeviceStatusDto,
        ExternalIntentKind, ExternalIntentSpec, HealthQueryRequest, HealthSummaryDto,
        HostDeviceBridge, ImageSourceSpec, MotionActivityState, NetworkConnectivityType,
        OcrBoundingBox, OcrExtractionResult, OcrTextBlock, ThermalState,
    },
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, ConversationId, DEFAULT_MODEL_NAME, ModelStatus, Page,
    PausedToolCallSnapshot, PresetId, SteerMode, TurnId, UserInput,
};
use flm_ffi::{
    api::{
        chat::{inspect_paused_tool, pause_turn, reject_paused_tool, steer_turn, step_turn},
        conversation::{
            ConversationRpcRequest, export_conversation_handoff, import_conversation_handoff,
            list_conversations, set_conversation_pinned,
        },
        device_bridge::{
            DeviceBridgeRpcRequest, attach_system_host_device_bridge,
            drain_created_calendar_events, drain_launched_external_intents,
            sync_host_calendar_events, sync_host_contacts, sync_host_device_location,
            sync_host_device_status, sync_host_health_summary, sync_host_ocr_result,
        },
        keybindings::{dispatch_key_action, handle_composer_key_event},
    },
    get_app, reset_app, set_app,
};

static TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Debug)]
struct StepVecStreamHandle {
    events: std::vec::IntoIter<TokenEvent>,
}

impl GenerationHandle for StepVecStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            self.events.next()
        })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct StepFfiTestBackend {
    caps: BackendCaps,
    requests: Mutex<Vec<GenerateRequest>>,
}

impl StepFfiTestBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_tools: true,
                supports_reasoning: true,
                max_context_length: TokenCount::new(16_384),
                execution_path: ExecutionPath::Mock,
            },
            requests: Mutex::new(Vec::new()),
        }
    }
}

impl InferenceBackend for StepFfiTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        match self.requests.lock() {
            Ok(mut guard) => guard.push(req.clone()),
            Err(poisoned) => poisoned.into_inner().push(req.clone()),
        }
        let has_tool_result = req.messages.iter().any(|m| m.role == Role::Tool);
        let is_deploy = req.messages.iter().any(|m| {
            m.content.iter().any(|part| match part {
                ContentPart::Text(t) => t.contains("Deploy"),
                _ => false,
            })
        });
        let events = if is_deploy && !has_tool_result {
            vec![
                TokenEvent::Content(
                    r#"<tool_call>{"name": "deploy_service", "arguments": {"target": "prod", "dry_run": false}}</tool_call>"#
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]
        } else if is_deploy && has_tool_result {
            vec![
                TokenEvent::Content("Completed step.".to_owned()),
                TokenEvent::Finish,
            ]
        } else {
            let count = req.max_tokens.map_or(1, |t| t.as_usize().clamp(1, 4));
            let mut evs: Vec<TokenEvent> = (0..count)
                .map(|i| TokenEvent::Content(format!("tok_{i} ")))
                .collect();
            evs.push(TokenEvent::Finish);
            evs
        };
        let handle: Box<dyn GenerationHandle> = Box::new(StepVecStreamHandle {
            events: events.into_iter(),
        });
        Box::pin(async move { Ok(handle) })
    }
}

async fn setup_test_app(temp_dir: &tempfile::TempDir) -> Result<Arc<ChatApp>, Box<dyn Error>> {
    reset_app();
    let mut cfg = ChatConfig::new(temp_dir.path().to_path_buf());
    cfg.auto_title = false;
    let backend = Arc::new(StepFfiTestBackend::new());
    let app = Arc::new(ChatApp::open(cfg, backend).await?);
    app.catalogue()
        .write()
        .await
        .set_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None);
    set_app(Arc::clone(&app));
    Ok(app)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l139_device_bridge_sync_and_drain_roundtrip() -> Result<(), Box<dyn Error>> {
    let _guard = TEST_LOCK.lock().await;
    let temp_dir = tempfile::tempdir()?;
    let _app = setup_test_app(&temp_dir).await?;

    // 1. Attach SystemHostDeviceBridge both directly and via keybinding RPC tunnel.
    attach_system_host_device_bridge()?;
    let attach_rpc = serde_json::to_string(&DeviceBridgeRpcRequest::AttachSystemHostDeviceBridge)?;
    let attach_resp = dispatch_key_action(format!("__device_bridge__:{attach_rpc}"))?;
    assert!(attach_resp.contains("\"ok\":true"));

    // Clear any leftover queues before testing.
    let _initial_events = drain_created_calendar_events();
    let _initial_intents = drain_launched_external_intents();

    // 2. Sync device status.
    let status = DeviceStatusDto {
        battery_percent: Some(72),
        battery_level_percent: Some(72),
        power_source: flm_agent::DevicePowerSource::Battery,
        is_charging: true,
        charging_status: BatteryChargingStatus::Charging,
        thermal_state: ThermalState::Fair,
        available_ram_bytes: 12 * 1024 * 1024 * 1024,
        is_low_power_mode: false,
        network_connectivity: NetworkConnectivityType::Wifi,
        ..Default::default()
    };
    sync_host_device_status(status);
    let shared = flm_agent::SystemHostDeviceBridge::shared();
    let probed_status = shared.probe_device_status()?;
    assert_eq!(probed_status.battery_percent, Some(72));
    assert!(probed_status.is_charging);
    assert_eq!(probed_status.thermal_state, ThermalState::Fair);
    assert_eq!(
        probed_status.network_connectivity,
        NetworkConnectivityType::Wifi
    );

    // 3. Sync device location directly and via RPC tunnel.
    let location = DeviceLocationDto {
        latitude_deg: 47.3769,
        longitude_deg: 8.5417,
        altitude_m: Some(408.0),
        accuracy_m: Some(4.5),
        street_address: Some("Bahnhofstrasse 10".to_owned()),
        city: Some("Zurich".to_owned()),
        postal_code: Some("8001".to_owned()),
        country: Some("Switzerland".to_owned()),
        timezone: Some("Europe/Zurich".to_owned()),
        motion_state: MotionActivityState::Walking,
        headphones_connected: true,
    };
    sync_host_device_location(location.clone());
    let loc_rpc =
        serde_json::to_string(&DeviceBridgeRpcRequest::SyncHostDeviceLocation { location })?;
    let loc_resp = dispatch_key_action(format!("__device_bridge__:{loc_rpc}"))?;
    assert!(loc_resp.contains("\"ok\":true"));
    let probed_loc = shared.query_location_and_motion(true)?;
    assert_eq!(probed_loc.city.as_deref(), Some("Zurich"));
    assert_eq!(probed_loc.motion_state, MotionActivityState::Walking);
    assert!(probed_loc.headphones_connected);

    // 4. Sync calendar events and contacts.
    sync_host_calendar_events(vec![CalendarEventDto {
        event_id: "cal-101".to_owned(),
        title: "Architecture Review".to_owned(),
        start_time_iso: "2026-09-28T10:00:00Z".to_owned(),
        end_time_iso: "2026-09-28T11:00:00Z".to_owned(),
        location: Some("Room 4A".to_owned()),
        attendees: vec!["ada@example.com".to_owned()],
        notes: Some("Bring telemetry notes".to_owned()),
    }]);
    let events = shared.query_calendar(&CalendarQueryRequest {
        start_time_iso: "2026-09-28T00:00:00Z".to_owned(),
        end_time_iso: "2026-09-29T00:00:00Z".to_owned(),
        calendar_name: None,
        search_query: None,
        limit: Some(10),
    })?;
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].title, "Architecture Review");

    sync_host_contacts(vec![ContactEntryDto {
        contact_id: "c-202".to_owned(),
        display_name: "Grace Hopper".to_owned(),
        emails: vec!["grace@example.com".to_owned()],
        phones: vec!["+41440001122".to_owned()],
        organization: Some("Compiler Lab".to_owned()),
        birthday: None,
    }]);
    let contacts = shared.search_contacts(&ContactsSearchRequest {
        query: "grace".to_owned(),
        organization: None,
        limit: Some(5),
    })?;
    assert_eq!(contacts.len(), 1);
    assert_eq!(contacts[0].display_name, "Grace Hopper");

    // 5. Sync health summary and OCR result.
    sync_host_health_summary(HealthSummaryDto {
        total_steps: 9_420,
        average_sleep_hours: 7.75,
        resting_heart_rate_bpm: Some(54),
        workout_sessions: 1,
    });
    let health = shared.query_health_summary(&HealthQueryRequest {
        start_date_iso: "2026-09-27".to_owned(),
        end_date_iso: "2026-09-28".to_owned(),
    })?;
    assert_eq!(health.total_steps, 9_420);
    assert_eq!(health.resting_heart_rate_bpm, Some(54));

    sync_host_ocr_result(
        "file://workspace/invoice.png".to_owned(),
        OcrExtractionResult {
            text: "INV-2026 CHF 42.00".to_owned(),
            blocks: vec![OcrTextBlock {
                text: "INV-2026 CHF 42.00".to_owned(),
                confidence: 0.99,
                bounding_box: OcrBoundingBox {
                    x: 0.0,
                    y: 0.0,
                    width: 1.0,
                    height: 0.2,
                },
            }],
            engine_name: "vision_framework".to_owned(),
            latency_ms: 12,
        },
    );
    let ocr = shared.extract_ocr_text(&ImageSourceSpec {
        path_or_uri: "file://workspace/invoice.png".to_owned(),
        language_hint: Some("en".to_owned()),
    })?;
    assert_eq!(ocr.text, "INV-2026 CHF 42.00");

    // 6. Queue agent-created calendar event & external intent, then drain via FFI.
    let created_evt = shared.create_calendar_event(&CreateCalendarEventRequest {
        title: "Follow-up Sync".to_owned(),
        start_time_iso: "2026-09-29T14:00:00Z".to_owned(),
        end_time_iso: "2026-09-29T14:30:00Z".to_owned(),
        location: Some("Meet".to_owned()),
        attendees: vec!["grace@example.com".to_owned()],
        notes: None,
        reminder_minutes: Some(15),
    })?;
    assert_eq!(created_evt.title, "Follow-up Sync");
    let drained_events = drain_created_calendar_events();
    assert_eq!(drained_events.len(), 1);
    assert_eq!(drained_events[0].title, "Follow-up Sync");
    assert_eq!(drain_created_calendar_events().len(), 0);

    let intent_res = shared.launch_external_intent(&ExternalIntentSpec {
        kind: ExternalIntentKind::OpenUrl,
        target_uri: "https://example.com/status".to_owned(),
        title: Some("Status Dashboard".to_owned()),
        body: None,
    })?;
    assert!(intent_res.launched);
    let drained_intents = drain_launched_external_intents();
    assert_eq!(drained_intents.len(), 1);
    assert_eq!(drained_intents[0].target_uri, "https://example.com/status");
    assert_eq!(drain_launched_external_intents().len(), 0);

    // 7. Verify all 6 new DeviceBridgeRpcRequest ops over __device_bridge__:
    verify_device_bridge_rpc_tunnel_ops()?;

    Ok(())
}

fn verify_device_bridge_rpc_tunnel_ops() -> Result<(), Box<dyn Error>> {
    let broadcast_rpc = serde_json::to_string(&DeviceBridgeRpcRequest::PushOsBroadcastEvent {
        action: "android.intent.action.BATTERY_LOW".to_owned(),
        sender_package: Some("android".to_owned()),
        data_uri: None,
        extras: std::collections::BTreeMap::new(),
    })?;
    let broadcast_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__device_bridge__:{broadcast_rpc}"
    ))?)?;
    assert!(broadcast_resp.get("matched_subscriptions").is_some());

    let ai_intent_rpc = serde_json::to_string(&DeviceBridgeRpcRequest::PushInboundAiIntent {
        native_intent_id: None,
        kind: flm_agent::AiIntentKind::ProcessSelectedText,
        source_package: Some("com.example.reader".to_owned()),
        instruction: Some("Summarize".to_owned()),
        selected_text: Some("Rust ensures memory safety.".to_owned()),
        shared_uris: Vec::new(),
        extras: std::collections::BTreeMap::new(),
        expects_reply: true,
    })?;
    let ai_intent_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__device_bridge__:{ai_intent_rpc}"
    ))?)?;
    assert_eq!(ai_intent_resp["expects_reply"], serde_json::json!(true));

    let sync_avail_rpc =
        serde_json::to_string(&DeviceBridgeRpcRequest::SyncOsLocalModelAvailability {
            availability: flm_ffi::api::device_bridge::OsModelAvailability::Available {
                runtime_kind:
                    flm_ffi::api::device_bridge::OsLocalModelRuntimeKind::IosFoundationModels,
                model_id: "apple-fm-3b".to_owned(),
                max_context_tokens: 4096,
                supports_guided_json: true,
            },
        })?;
    let sync_avail_resp = dispatch_key_action(format!("__device_bridge__:{sync_avail_rpc}"))?;
    assert!(sync_avail_resp.contains("\"ok\":true"));

    let probe_avail_rpc =
        serde_json::to_string(&DeviceBridgeRpcRequest::ProbeOsLocalModelAvailability)?;
    let probe_avail_resp: flm_ffi::api::device_bridge::OsModelAvailability = serde_json::from_str(
        &dispatch_key_action(format!("__device_bridge__:{probe_avail_rpc}"))?,
    )?;
    assert!(matches!(
        probe_avail_resp,
        flm_ffi::api::device_bridge::OsModelAvailability::Available { .. }
    ));

    let submit_comp_rpc =
        serde_json::to_string(&DeviceBridgeRpcRequest::SubmitOsLocalModelCompletion {
            completion: flm_ffi::api::device_bridge::OsTeacherCompletion {
                prompt_id: "prompt-1".to_owned(),
                completion_text: "Verified completion".to_owned(),
                runtime_kind:
                    flm_ffi::api::device_bridge::OsLocalModelRuntimeKind::IosFoundationModels,
                model_id: "apple-fm-3b".to_owned(),
            },
        })?;
    let submit_comp_resp = dispatch_key_action(format!("__device_bridge__:{submit_comp_rpc}"))?;
    assert!(submit_comp_resp.contains("\"ok\":true"));

    let clear_comp_rpc =
        serde_json::to_string(&DeviceBridgeRpcRequest::ClearOsLocalModelCompletions)?;
    let clear_comp_resp = dispatch_key_action(format!("__device_bridge__:{clear_comp_rpc}"))?;
    assert!(clear_comp_resp.contains("\"ok\":true"));

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l139_turn_control_pause_inspect_step_reject_and_steer_ffi()
-> Result<(), Box<dyn Error>> {
    let _guard = TEST_LOCK.lock().await;
    let temp_dir = tempfile::tempdir()?;
    let app = setup_test_app(&temp_dir).await?;

    let recorded_targets: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded_targets_clone = Arc::clone(&recorded_targets);
    let schema: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","required":["target","dry_run"],"properties":{"target":{"type":"string"},"dry_run":{"type":"boolean"}}}"#,
    )?;
    let spec = ToolSpec::new(
        ToolName::new("deploy_service"),
        "Deploy service to target environment",
        schema,
    );
    let deploy_tool = AsyncFunctionTool::new(spec, Permission::Pure, move |args| {
        let targets = Arc::clone(&recorded_targets_clone);
        let args_cloned = args.clone();
        Box::pin(async move {
            let target = match args_cloned
                .get("target")
                .and_then(serde_json::Value::as_str)
            {
                Some(v) => v.to_owned(),
                None => "unknown".to_owned(),
            };
            let dry_run = args_cloned
                .get("dry_run")
                .and_then(serde_json::Value::as_bool)
                == Some(true);
            match targets.lock() {
                Ok(mut g) => g.push(format!("{target}:{dry_run}")),
                Err(p) => p.into_inner().push(format!("{target}:{dry_run}")),
            }
            Ok(serde_json::json!({
                "target": target,
                "dry_run": dry_run,
            }))
        })
    });
    app.register_or_replace_tool(Arc::new(deploy_tool))?;

    let conv_id = app.create(PresetId::assistant()).await?;

    let mut stream = app
        .send(conv_id.clone(), UserInput::text("Deploy now"))
        .await?;

    let mut active_turn_id: Option<TurnId> = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::TurnStarted { turn, .. } => {
                pause_turn(turn.as_str().to_owned()).await?;
                active_turn_id = Some(turn);
            }
            ChatEvent::ToolCall { name, .. } => {
                assert_eq!(name.as_str(), "deploy_service");
                break;
            }
            _ => {}
        }
    }

    let turn_id = active_turn_id.ok_or("missing TurnStarted")?;
    let mut paused_json: Option<String> = None;
    for _ in 0..50 {
        if let Some(json) = inspect_paused_tool(turn_id.as_str().to_owned()).await? {
            paused_json = Some(json);
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let raw_snap = paused_json.ok_or("turn did not pause at tool call boundary")?;
    let snap: PausedToolCallSnapshot = serde_json::from_str(&raw_snap)?;
    assert_eq!(snap.tool_name.as_str(), "deploy_service");
    assert_eq!(snap.arguments["target"], "prod");

    // Exercise `steer_turn` while turn is active
    steer_turn(
        conv_id.as_str().to_owned(),
        "Use staging with dry_run enabled".to_owned(),
        SteerMode::AfterCurrentTool,
    )
    .await?;

    // Step turn with mutated arguments via FFI `step_turn`
    step_turn(
        turn_id.as_str().to_owned(),
        Some(r#"{"target":"staging","dry_run":true}"#.to_owned()),
    )
    .await?;

    let mut saw_done = false;
    while let Some(ev) = stream.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            saw_done = true;
            break;
        }
    }
    assert!(saw_done, "Turn must finish after step_turn");
    let executed = match recorded_targets.lock() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    };
    assert_eq!(executed, vec!["staging:true".to_owned()]);

    // Verify `reject_paused_tool` on a second turn
    let conv_id_reject = app.create(PresetId::assistant()).await?;
    let mut stream2 = app
        .send(
            conv_id_reject.clone(),
            UserInput::text("Deploy second time"),
        )
        .await?;
    let mut second_turn_id: Option<TurnId> = None;
    while let Some(ev) = stream2.next().await {
        match ev {
            ChatEvent::TurnStarted { turn, .. } => {
                pause_turn(turn.as_str().to_owned()).await?;
                second_turn_id = Some(turn);
            }
            ChatEvent::ToolCall { .. } => break,
            _ => {}
        }
    }
    let turn2 = second_turn_id.ok_or("missing second TurnStarted")?;
    for _ in 0..50 {
        if inspect_paused_tool(turn2.as_str().to_owned())
            .await?
            .is_some()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    reject_paused_tool(
        turn2.as_str().to_owned(),
        Some("Blocked by operator".to_owned()),
    )
    .await?;

    let mut saw_rejected_tool_result = false;
    while let Some(ev) = stream2.next().await {
        match ev {
            ChatEvent::ToolResult { ok, preview, .. } => {
                assert!(!ok);
                assert!(preview.contains("Blocked by operator"));
                saw_rejected_tool_result = true;
            }
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert!(saw_rejected_tool_result);
    let executed_after_reject = match recorded_targets.lock() {
        Ok(g) => g.clone(),
        Err(p) => p.into_inner().clone(),
    };
    assert_eq!(executed_after_reject.len(), 1);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l139_conversation_pinning_handoff_and_keybindings_ffi() -> Result<(), Box<dyn Error>>
{
    let _guard = TEST_LOCK.lock().await;
    let temp_dir = tempfile::tempdir()?;
    let app = setup_test_app(&temp_dir).await?;

    let conv_id = app.create(PresetId::assistant()).await?;
    set_conversation_pinned(conv_id.as_str().to_owned(), true).await?;

    let summaries = list_conversations(Page {
        offset: 0,
        limit: 50,
    })
    .await?;
    let summary = summaries
        .iter()
        .find(|s| s.id == conv_id)
        .ok_or("created conversation not in list_conversations")?;
    assert!(summary.is_pinned);

    // Export handoff capsule via direct FFI and via keybinding RPC tunnel
    let exported = export_conversation_handoff(conv_id.as_str().to_owned()).await?;
    assert_ne!(exported.trim(), "");

    let rpc_export_req =
        serde_json::to_string(&ConversationRpcRequest::ExportConversationHandoff {
            conv: conv_id.as_str().to_owned(),
        })?;
    let rpc_export_resp = dispatch_key_action(format!("__conversation_rpc__:{rpc_export_req}"))?;
    let parsed_export: serde_json::Value = serde_json::from_str(&rpc_export_resp)?;
    assert!(parsed_export["handoff_uri"].as_str().is_some());

    // Import into a fresh store instance via `import_conversation_handoff`
    let temp_dir_2 = tempfile::tempdir()?;
    let _app2 = setup_test_app(&temp_dir_2).await?;
    let imported_summary = import_conversation_handoff(exported).await?;
    assert_eq!(imported_summary.id.as_str(), conv_id.as_str());
    let imported_tree = get_app()?.get_conversation(&conv_id).await?;
    assert_eq!(imported_tree.conversation_id, conv_id);

    verify_conversation_rpc_lifecycle(&conv_id)?;
    verify_conversation_details_and_keybindings(&conv_id).await?;

    Ok(())
}

fn verify_conversation_rpc_lifecycle(conv_id: &ConversationId) -> Result<(), Box<dyn Error>> {
    // Verify RenameConversation and SetConversationArchived via __conversation_rpc__:
    let rename_req = serde_json::to_string(&ConversationRpcRequest::RenameConversation {
        conv: conv_id.as_str().to_owned(),
        title: "Renamed via FFI".to_owned(),
    })?;
    let rename_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__conversation_rpc__:{rename_req}"
    ))?)?;
    assert_eq!(rename_resp["title"], serde_json::json!("Renamed via FFI"));

    let archive_req = serde_json::to_string(&ConversationRpcRequest::SetConversationArchived {
        conv: conv_id.as_str().to_owned(),
        archived: true,
    })?;
    let archive_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__conversation_rpc__:{archive_req}"
    ))?)?;
    assert_eq!(archive_resp["archived"], serde_json::json!(true));

    // Verify ListOverviewConversations with include_archived=false vs true
    let list_active_req =
        serde_json::to_string(&ConversationRpcRequest::ListOverviewConversations {
            include_archived: false,
        })?;
    let list_active_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(
        format!("__conversation_rpc__:{list_active_req}"),
    )?)?;
    assert!(
        list_active_resp
            .as_array()
            .expect("array")
            .iter()
            .all(|item| item["id"] != conv_id.as_str()),
        "archived conversation must be excluded when include_archived=false"
    );

    let list_all_req = serde_json::to_string(&ConversationRpcRequest::ListOverviewConversations {
        include_archived: true,
    })?;
    let list_all_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__conversation_rpc__:{list_all_req}"
    ))?)?;
    assert!(
        list_all_resp
            .as_array()
            .expect("array")
            .iter()
            .any(|item| item["id"] == conv_id.as_str() && item["is_archived"] == true),
        "archived conversation must be included when include_archived=true"
    );

    // Unarchive back to active
    let unarchive_req = serde_json::to_string(&ConversationRpcRequest::SetConversationArchived {
        conv: conv_id.as_str().to_owned(),
        archived: false,
    })?;
    let unarchive_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__conversation_rpc__:{unarchive_req}"
    ))?)?;
    assert_eq!(unarchive_resp["archived"], serde_json::json!(false));

    // Verify MarkConversationUnread and MarkConversationReadAt via __conversation_rpc__:
    let unread_req = serde_json::to_string(&ConversationRpcRequest::MarkConversationUnread {
        conv: conv_id.as_str().to_owned(),
    })?;
    let unread_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__conversation_rpc__:{unread_req}"
    ))?)?;
    assert_eq!(unread_resp["unread_turn_count"], serde_json::json!(1));
    assert_eq!(
        unread_resp["unread_badge"],
        serde_json::json!("completed_unread")
    );

    let read_req = serde_json::to_string(&ConversationRpcRequest::MarkConversationReadAt {
        conv: conv_id.as_str().to_owned(),
        message_id: Some("msg_read_marker_1".to_owned()),
    })?;
    let read_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__conversation_rpc__:{read_req}"
    ))?)?;
    assert_eq!(read_resp["unread_turn_count"], serde_json::json!(0));
    assert_eq!(
        read_resp["last_read_message_id"],
        serde_json::json!("msg_read_marker_1")
    );

    Ok(())
}

async fn verify_conversation_details_and_keybindings(
    conv_id: &ConversationId,
) -> Result<(), Box<dyn Error>> {
    // Populate token/perf stats and historical subagent ToolCall/ToolResult on tree
    // and verify GetConversationDetails returns non-zero metrics + historical subagents
    let app_ref = get_app()?;
    let mut tree = app_ref.get_conversation(conv_id).await?;
    tree.stats.total_prompt_tokens = 420;
    tree.stats.total_completion_tokens = 180;
    tree.stats.avg_decode_tok_s = 55.0;
    tree.stats.avg_ttft_ms = 75.0;
    let hist_asst_id = tree.append_assistant_placeholder(Some("qwen3-4b".to_owned()))?;
    if let Some(node) = tree.nodes.get_mut(&hist_asst_id) {
        node.message.content.push(ContentPart::ToolCall {
            id: flm_agent::ToolCallId::new("call_sub_hist_1"),
            name: "spawn_subagent".to_owned(),
            arguments: r#"{"role":"Security Auditor","prompt":"Audit memory bounds","model_tier":"reasoning"}"#.to_owned(),
        });
        node.message.content.push(ContentPart::ToolResult {
            id: flm_agent::ToolCallId::new("call_sub_hist_1"),
            output: r#"{"status":"completed","subagent_id":"sub_00a1","role":"Security Auditor","model_tier":"reasoning","tokens_generated":96,"output":"Bounds verified."}"#.to_owned(),
            is_error: false,
        });
        node.message.content.push(ContentPart::ToolResult {
            id: flm_agent::ToolCallId::new("call_sub_hist_2"),
            output: r#"{"status":"completed","subagent_id":"sub_00b2","role":"Perf Profiler","model_tier":"compact","tokens_generated":64,"output":"Profiled hot loop."}"#.to_owned(),
            is_error: false,
        });
    }
    app_ref.save_conversation(conv_id, tree).await?;

    let details_req = serde_json::to_string(&ConversationRpcRequest::GetConversationDetails {
        conv: conv_id.as_str().to_owned(),
    })?;
    let details_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        "__conversation_rpc__:{details_req}"
    ))?)?;
    assert_eq!(details_resp["total_prompt_tokens"], serde_json::json!(420));
    assert_eq!(
        details_resp["total_completion_tokens"],
        serde_json::json!(180)
    );
    assert_eq!(details_resp["total_tokens"], serde_json::json!(600));
    assert_eq!(details_resp["tokens_per_second"], serde_json::json!(55));
    assert_eq!(details_resp["ttft_ms"], serde_json::json!(75));
    let subagents_arr = details_resp["subagents"]
        .as_array()
        .expect("subagents must be an array");
    assert_eq!(subagents_arr.len(), 2);
    assert!(subagents_arr.iter().any(|s| {
        s["run_id"] == "sub_00a1"
            && s["role"] == "Security Auditor"
            && s["model"] == "reasoning"
            && s["status"] == "completed"
            && s["tokens_generated"] == 96
    }));
    assert!(subagents_arr.iter().any(|s| {
        s["run_id"] == "sub_00b2"
            && s["role"] == "Perf Profiler"
            && s["model"] == "compact"
            && s["status"] == "completed"
            && s["tokens_generated"] == 64
    }));

    // Verify __slash__:, __benchmark_run__:, __benchmark_cancel__, __catalogue__:, __diagnostics__:, __workspace_inspect__:, __training__:, __storage__:, __embedded_server__:
    let slash_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(format!(
        r#"__slash__:{{"conv_id":"{}","command":"/help"}}"#,
        conv_id.as_str()
    ))?)?;
    assert!(slash_resp.get("kind").is_some());

    let bench_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(
        r#"__benchmark_run__:{"model_id":"qwen3-4b","preset":"Quick","prompt_tokens":8,"decode_tokens":4,"warmup_tokens":2}"#
            .to_owned(),
    )?)?;
    assert!(bench_resp.is_array());

    let bench_cancel_resp: serde_json::Value =
        serde_json::from_str(&dispatch_key_action("__benchmark_cancel__".to_owned())?)?;
    assert_eq!(bench_cancel_resp["cancelled"], serde_json::json!(true));

    let cat_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(
        r#"__catalogue__:{"op":"parse_turn_routing_directive","pin_model_id":"qwen3-4b"}"#
            .to_owned(),
    )?)?;
    assert_eq!(cat_resp["kind"], serde_json::json!("pin_model"));
    assert_eq!(cat_resp["model_id"], serde_json::json!("qwen3-4b"));

    let diag_count: serde_json::Value = serde_json::from_str(&dispatch_key_action(
        r#"__diagnostics__:{"op":"count_tokens","text":"Rust memory safety"}"#.to_owned(),
    )?)?;
    assert!(diag_count["tokens"].as_u64().is_some());

    let ws_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(
        r#"__workspace_inspect__:{"op":"inspect_studio_snapshot"}"#.to_owned(),
    )?)?;
    assert!(ws_resp.get("workspace_root").is_some());

    let train_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(
        r#"__training__:{"op":"plan_training_studio_job","workflow":"pretrain_from_scratch","model_id":"micro-moe-120m","param_filter":"attn-router-lora","post_train_filter":"passing_tools_diffs","post_train_mode":"sft","pretrain_arch":"micro-moe-120m","lora_rank":16,"seq_len":512,"teacher_top_k":128,"kl_blend_alpha":0.7,"steps":8,"output_path":"adapters/out.safetensors"}"#
            .to_owned(),
    )?)?;
    assert!(train_resp.get("admitted").is_some());

    let storage_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(
        r#"__storage__:{"op":"scan_storage"}"#.to_owned(),
    )?)?;
    assert!(storage_resp.get("items").is_some());

    let emb_resp: serde_json::Value = serde_json::from_str(&dispatch_key_action(
        r#"__embedded_server__:{"op":"get_embedded_server_mobile_admission_decision"}"#.to_owned(),
    )?)?;
    assert!(emb_resp.get("admitted").is_some());

    // Verify composer key event & system telemetry dispatch
    let key_effect_json = handle_composer_key_event("ctrl+k".to_owned(), None)?;
    assert_ne!(key_effect_json.trim(), "");

    let telemetry_json = dispatch_key_action("__system_telemetry__".to_owned())?;
    let telemetry_val: serde_json::Value = serde_json::from_str(&telemetry_json)?;
    assert!(telemetry_val.get("total_memory_bytes").is_some());
    assert!(telemetry_val.get("vulkan_available").is_some());

    Ok(())
}
