// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive integration tests for Mobile/OS Intent Dispatch (`android_intent`, `ios_shortcut`),
//! Dynamic `BroadcastReceiver` Subscriptions (`android_broadcast_subscribe`, `evt_*`),
//! iOS `ActivityKit` Live Activities (`ios_live_activity`),
//! Bidirectional AI Intents (`AiIntentEnvelope`, `ai_intent_reply`, `mobile_events_poll`),
//! Platform Capability Mask Gating (`TargetPlatformMask`), and Monty Python `mobile.*` standard library.
#![cfg(test)]

use std::collections::BTreeMap;

use flm_agent::{
    ANDROID_RESULT_OK, AiIntentEnvelope, AiIntentKind, AiIntentReplyArgs, AiIntentReplyResult,
    AndroidBroadcastSubscribeResult, AndroidIntentArgs, HostCapabilities, IntentCompletionPayload,
    IntentDispatchOutcome, IntentExtraValue, IosLiveActivityArgs, IosLiveActivityOperation,
    IosLiveActivityStateDto, MobileEventsPollResult, Policy, Provenance, ResolvedIntentHandlerDto,
    TOOL_NAME_AI_INTENT_REPLY, TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE, TOOL_NAME_ANDROID_INTENT,
    TOOL_NAME_IOS_LIVE_ACTIVITY, TOOL_NAME_IOS_SHORTCUT, TOOL_NAME_MOBILE_EVENTS_POLL,
    TOOL_NAME_PYTHON, TargetFamily, TargetPlatformMask, ToolName, ToolRegistry,
};

#[test]
fn test_platform_capability_gating_android_ios_desktop() {
    let mut registry = ToolRegistry::with_builtins(Policy::permissive());

    // 1. Default Desktop (`has_host_device_bridge == false`): Android-only, iOS-only, and bridge tools are hidden
    let mut desktop_caps = HostCapabilities::desktop();
    desktop_caps.target_family = TargetFamily::NativeDesktop;
    desktop_caps.has_host_device_bridge = false;
    registry.set_host_capabilities(desktop_caps);

    let desktop_spec_names: Vec<String> = registry
        .specs()
        .into_iter()
        .map(|s| s.name.as_str().to_owned())
        .collect();
    assert!(!desktop_spec_names.contains(&TOOL_NAME_ANDROID_INTENT.to_owned()));
    assert!(!desktop_spec_names.contains(&TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE.to_owned()));
    assert!(!desktop_spec_names.contains(&TOOL_NAME_IOS_SHORTCUT.to_owned()));
    assert!(!desktop_spec_names.contains(&TOOL_NAME_IOS_LIVE_ACTIVITY.to_owned()));

    // 2. Desktop with `has_host_device_bridge = true` (e.g. macOS): supports `ios_shortcut` (via `CapabilitySet::ios_or_macos`),
    //    hides Android-only tools and iOS-only Live Activity
    let mut macos_caps = HostCapabilities::desktop();
    macos_caps.target_family = TargetFamily::NativeDesktop;
    macos_caps.has_host_device_bridge = true;
    registry.set_host_capabilities(macos_caps);

    let macos_spec_names: Vec<String> = registry
        .specs()
        .into_iter()
        .map(|s| s.name.as_str().to_owned())
        .collect();
    assert!(macos_spec_names.contains(&TOOL_NAME_IOS_SHORTCUT.to_owned()));
    assert!(!macos_spec_names.contains(&TOOL_NAME_IOS_LIVE_ACTIVITY.to_owned()));
    assert!(!macos_spec_names.contains(&TOOL_NAME_ANDROID_INTENT.to_owned()));

    // 3. Android Profile: exposes `android_intent`, `android_broadcast_subscribe`, `ai_intent_reply`, `mobile_events_poll`;
    //    hides `ios_shortcut` and `ios_live_activity`.
    registry.set_host_capabilities(HostCapabilities::android());
    let android_spec_names: Vec<String> = registry
        .specs()
        .into_iter()
        .map(|s| s.name.as_str().to_owned())
        .collect();
    assert!(android_spec_names.contains(&TOOL_NAME_ANDROID_INTENT.to_owned()));
    assert!(android_spec_names.contains(&TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE.to_owned()));
    assert!(android_spec_names.contains(&TOOL_NAME_AI_INTENT_REPLY.to_owned()));
    assert!(android_spec_names.contains(&TOOL_NAME_MOBILE_EVENTS_POLL.to_owned()));
    assert!(!android_spec_names.contains(&TOOL_NAME_IOS_SHORTCUT.to_owned()));
    assert!(!android_spec_names.contains(&TOOL_NAME_IOS_LIVE_ACTIVITY.to_owned()));

    // Verify TargetPlatformMask bit operations
    assert!(TargetPlatformMask::ANDROID.intersects(TargetPlatformMask::ANDROID));
    assert!(!TargetPlatformMask::ANDROID.intersects(TargetPlatformMask::IOS));
    assert!(TargetPlatformMask::IOS.is_subset_of(TargetPlatformMask::APPLE));
    assert!(TargetPlatformMask::MACOS.is_subset_of(TargetPlatformMask::APPLE));

    // 4. iOS Profile: exposes `ios_shortcut`, `ios_live_activity`, `ai_intent_reply`, `mobile_events_poll`;
    //    hides `android_intent` and `android_broadcast_subscribe`.
    registry.set_host_capabilities(HostCapabilities::ios());
    let ios_spec_names: Vec<String> = registry
        .specs()
        .into_iter()
        .map(|s| s.name.as_str().to_owned())
        .collect();
    assert!(ios_spec_names.contains(&TOOL_NAME_IOS_SHORTCUT.to_owned()));
    assert!(ios_spec_names.contains(&TOOL_NAME_IOS_LIVE_ACTIVITY.to_owned()));
    assert!(ios_spec_names.contains(&TOOL_NAME_AI_INTENT_REPLY.to_owned()));
    assert!(ios_spec_names.contains(&TOOL_NAME_MOBILE_EVENTS_POLL.to_owned()));
    assert!(!ios_spec_names.contains(&TOOL_NAME_ANDROID_INTENT.to_owned()));
    assert!(!ios_spec_names.contains(&TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE.to_owned()));
}

#[tokio::test]
async fn test_android_intent_sync_and_async_inbox_promotion() {
    let mut registry = ToolRegistry::with_builtins(Policy::permissive());
    registry.set_host_capabilities(HostCapabilities::android());

    let mobile_handle = registry.execution_context().mobile_intent_runtime.clone();
    mobile_handle.register_installed_handler(ResolvedIntentHandlerDto {
        package_name: "com.termux".to_owned(),
        component_name: "com.termux.app.RunCommandService".to_owned(),
        label: "Termux RunCommand".to_owned(),
        supported_actions: vec!["com.termux.RUN_COMMAND".to_owned()],
        exported: true,
    });

    let intent_tool = registry
        .get(&ToolName::new(TOOL_NAME_ANDROID_INTENT))
        .expect("android_intent registered");

    // 1. QueryHandlers mode discovers installed system handlers (e.g. Termux, Google Maps)
    let query_out = intent_tool
        .execute(&serde_json::json!({
            "mode": "query_handlers",
            "action": "com.termux.RUN_COMMAND"
        }))
        .await
        .expect("query_handlers succeeded");
    let parsed_query: IntentDispatchOutcome =
        serde_json::from_value(query_out).expect("deserialize IntentDispatchOutcome");
    match parsed_query {
        IntentDispatchOutcome::HandlersDiscovered { handlers } => {
            assert_eq!(handlers.len(), 1);
            assert_eq!(handlers[0].package_name, "com.termux");
        }
        other => panic!("expected HandlersDiscovered, got {other:?}"),
    }

    // 2. StartActivityForResult with fast responder completes inline and marks external data as tainted
    let mobile_handle = registry.execution_context().mobile_intent_runtime.clone();
    mobile_handle.set_activity_responder(|args: &AndroidIntentArgs| {
        if args.action == "android.intent.action.VIEW" {
            let mut extras = BTreeMap::new();
            extras.insert(
                "SCAN_RESULT".to_owned(),
                IntentExtraValue::String("https://example.com/qr-payload".to_owned()),
            );
            Some(IntentCompletionPayload {
                resolved_handler: "com.scanner/.QrActivity".to_owned(),
                result_code: ANDROID_RESULT_OK,
                data_uri: Some("https://example.com/qr-payload".to_owned()),
                extras,
                tainted: true,
            })
        } else {
            None
        }
    });

    // Gate R (P0-5): un-allowlisted arbitrary custom actions must be rejected.
    let denied_err = intent_tool
        .execute(&serde_json::json!({
            "mode": "start_activity_for_result",
            "action": "com.scanner.SCAN_QR",
            "await_timeout_ms": 500
        }))
        .await
        .expect_err("un-allowlisted custom action must be rejected");
    assert!(
        denied_err.to_string().contains("SCAN_QR"),
        "expected SCAN_QR rejection detail, got: {denied_err}"
    );

    let fast_out = intent_tool
        .execute(&serde_json::json!({
            "mode": "start_activity_for_result",
            "action": "android.intent.action.VIEW",
            "await_timeout_ms": 500
        }))
        .await
        .expect("fast StartActivityForResult succeeded");
    assert!(
        intent_tool
            .replayed_provenance(&fast_out)
            .as_ref()
            .is_some_and(Provenance::is_untrusted_network),
        "external Activity result must replay untrusted network provenance"
    );
    let parsed_fast: IntentDispatchOutcome =
        serde_json::from_value(fast_out).expect("deserialize fast outcome");
    match parsed_fast {
        IntentDispatchOutcome::Completed {
            result_code,
            data_uri,
            tainted,
            ..
        } => {
            assert_eq!(result_code, ANDROID_RESULT_OK);
            assert_eq!(data_uri.as_deref(), Some("https://example.com/qr-payload"));
            assert!(tainted);
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    // 3. Slow/UI StartActivityForResult promotes to PendingAsync (`int_*`) and wakes AgentInbox when completed
    let slow_out = intent_tool
        .execute(&serde_json::json!({
            "mode": "start_activity_for_result",
            "action": "android.intent.action.PICK",
            "package_name": "com.android.documentsui",
            "await_timeout_ms": 20
        }))
        .await
        .expect("slow StartActivityForResult promoted to PendingAsync");
    let parsed_slow: IntentDispatchOutcome =
        serde_json::from_value(slow_out).expect("deserialize slow outcome");
    let pending_intent_id = match parsed_slow {
        IntentDispatchOutcome::PendingAsync {
            intent_id,
            resolved_handler,
        } => {
            assert_eq!(resolved_handler, "com.android.documentsui");
            intent_id
        }
        other => panic!("expected PendingAsync, got {other:?}"),
    };

    // Complete the pending intent from the host OS bridge (`onActivityResult`)
    let mut picked_extras = BTreeMap::new();
    picked_extras.insert(
        "picked_filename".to_owned(),
        IntentExtraValue::String("invoice_2026.pdf".to_owned()),
    );
    mobile_handle.complete_intent_result(
        pending_intent_id,
        IntentCompletionPayload {
            resolved_handler: "com.android.documentsui".to_owned(),
            result_code: ANDROID_RESULT_OK,
            data_uri: Some("content://com.android.providers.downloads/document/42".to_owned()),
            extras: picked_extras,
            tainted: true,
        },
    );

    // Verify AgentInbox received the reactive `IntentResultReceived` message
    let run_id = &registry.execution_context().run_id;
    let drained =
        registry
            .execution_context()
            .inbox
            .drain_messages(run_id, "turn_1", 1_700_000_000_000);
    assert!(
        drained.iter().any(|msg| matches!(
            msg,
            flm_agent::AgentInboxMessage::IntentResultReceived { intent_id, .. }
                if *intent_id == pending_intent_id
        )),
        "AgentInbox must receive IntentResultReceived for {pending_intent_id}"
    );
}

#[tokio::test]
async fn test_android_broadcast_subscription_debounce_taint_and_inbox() {
    let mut registry = ToolRegistry::with_builtins(Policy::permissive());
    registry.set_host_capabilities(HostCapabilities::android());

    let sub_tool = registry
        .get(&ToolName::new(TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE))
        .expect("android_broadcast_subscribe registered");
    let poll_tool = registry
        .get(&ToolName::new(TOOL_NAME_MOBILE_EVENTS_POLL))
        .expect("mobile_events_poll registered");

    let sub_val = sub_tool
        .execute(&serde_json::json!({
            "actions": ["android.intent.action.BATTERY_LOW", "com.ferrislm.action.CUSTOM_EVENT"],
            "min_interval_ms": 300
        }))
        .await
        .expect("subscribe_broadcast succeeded");
    let sub_res: AndroidBroadcastSubscribeResult =
        serde_json::from_value(sub_val).expect("deserialize AndroidBroadcastSubscribeResult");

    let mobile_handle = registry.execution_context().mobile_intent_runtime.clone();

    // First broadcast at t = 1000ms -> delivered (1 subscriber notified)
    let mut extras1 = BTreeMap::new();
    extras1.insert("level".to_owned(), IntentExtraValue::Int64(14));
    let count1 = mobile_handle.emit_broadcast(
        "android.intent.action.BATTERY_LOW",
        Some("com.android.systemui".to_owned()),
        None,
        extras1,
        1_000,
    );
    assert_eq!(count1, 1);

    // Second broadcast of the same action at t = 1150ms (within 300ms debounce window) -> suppressed
    let mut extras2 = BTreeMap::new();
    extras2.insert("level".to_owned(), IntentExtraValue::Int64(13));
    let count2 = mobile_handle.emit_broadcast(
        "android.intent.action.BATTERY_LOW",
        Some("com.android.systemui".to_owned()),
        None,
        extras2,
        1_150,
    );
    assert_eq!(
        count2, 0,
        "duplicate broadcast within 300ms debounce window must be suppressed"
    );

    // Third broadcast at t = 1400ms (after 300ms debounce window) -> delivered
    let mut extras3 = BTreeMap::new();
    extras3.insert("level".to_owned(), IntentExtraValue::Int64(10));
    let count3 = mobile_handle.emit_broadcast(
        "android.intent.action.BATTERY_LOW",
        Some("com.android.systemui".to_owned()),
        None,
        extras3,
        1_400,
    );
    assert_eq!(count3, 1);

    // Poll buffered events via `mobile_events_poll`
    let poll_val = poll_tool
        .execute(&serde_json::json!({
            "subscription_id": sub_res.subscription_id,
            "drain": true
        }))
        .await
        .expect("mobile_events_poll succeeded");
    assert!(
        poll_tool
            .replayed_provenance(&poll_val)
            .as_ref()
            .is_some_and(Provenance::is_untrusted_network),
        "external broadcast must replay untrusted network taint"
    );
    let poll_res: MobileEventsPollResult =
        serde_json::from_value(poll_val).expect("deserialize MobileEventsPollResult");
    assert_eq!(poll_res.broadcast_events.len(), 2);
    assert_eq!(
        poll_res.broadcast_events[0].extras.get("level"),
        Some(&IntentExtraValue::Int64(14))
    );
    assert_eq!(
        poll_res.broadcast_events[1].extras.get("level"),
        Some(&IntentExtraValue::Int64(10))
    );
    assert!(poll_res.tainted);

    // Verify AgentInbox received EventSubscriptionTriggered
    let run_id = &registry.execution_context().run_id;
    let drained =
        registry
            .execution_context()
            .inbox
            .drain_messages(run_id, "turn_2", 1_700_000_000_000);
    assert!(
        drained.iter().any(|msg| matches!(
            msg,
            flm_agent::AgentInboxMessage::EventSubscriptionTriggered { subscription_id, .. }
                if *subscription_id == sub_res.subscription_id
        )),
        "AgentInbox must receive EventSubscriptionTriggered for {}",
        sub_res.subscription_id
    );
}

#[tokio::test]
async fn test_bidirectional_ai_intent_envelope_and_reply() {
    let mut registry = ToolRegistry::with_builtins(Policy::permissive());
    registry.set_host_capabilities(HostCapabilities::android());

    let mobile_handle = registry.execution_context().mobile_intent_runtime.clone();
    let ai_intent_id = flm_agent::IntentId::from_seq(77);

    // Submit an inbound OS AI Intent (`ACTION_PROCESS_TEXT` from Gmail)
    let submitted_id = mobile_handle.submit_ai_intent(AiIntentEnvelope {
        intent_id: ai_intent_id,
        native_intent_id: None,
        kind: AiIntentKind::ProcessSelectedText,
        source_package: Some("com.google.android.gm".to_owned()),
        instruction: Some("Translate selection to German and keep concise".to_owned()),
        selected_text: Some("We will ship the release tomorrow morning.".to_owned()),
        shared_uris: Vec::new(),
        extras: BTreeMap::new(),
        expects_reply: true,
        tainted: false, // submit_ai_intent must force tainted = true for external source_package
    });
    assert_eq!(submitted_id, ai_intent_id);

    let poll_tool = registry
        .get(&ToolName::new(TOOL_NAME_MOBILE_EVENTS_POLL))
        .expect("mobile_events_poll registered");
    let poll_val = poll_tool
        .execute(&serde_json::json!({}))
        .await
        .expect("poll succeeded");
    let poll_res: MobileEventsPollResult =
        serde_json::from_value(poll_val).expect("deserialize poll result");
    assert_eq!(poll_res.pending_ai_intents.len(), 1);
    assert!(
        poll_res.pending_ai_intents[0].tainted,
        "external source_package must automatically enforce tainted = true"
    );

    // Reply via `ai_intent_reply`
    let reply_tool = registry
        .get(&ToolName::new(TOOL_NAME_AI_INTENT_REPLY))
        .expect("ai_intent_reply registered");
    let mut result_extras = BTreeMap::new();
    result_extras.insert(
        "detected_source_lang".to_owned(),
        IntentExtraValue::String("en".to_owned()),
    );
    let reply_val = reply_tool
        .execute(
            &serde_json::to_value(AiIntentReplyArgs {
                intent_id: ai_intent_id,
                replacement_text: Some("Wir liefern das Release morgen früh aus.".to_owned()),
                result_extras,
            })
            .expect("serialize AiIntentReplyArgs"),
        )
        .await
        .expect("ai_intent_reply succeeded");
    let reply_res: AiIntentReplyResult =
        serde_json::from_value(reply_val).expect("deserialize AiIntentReplyResult");
    assert_eq!(reply_res.delivered_to, "com.google.android.gm");
    assert_eq!(
        reply_res.replacement_text.as_deref(),
        Some("Wir liefern das Release morgen früh aus.")
    );

    // Verify completed reply is recorded on the runtime handle
    let stored_reply = mobile_handle
        .completed_ai_reply(ai_intent_id)
        .expect("completed AI reply recorded");
    assert_eq!(stored_reply, reply_res);
}

#[tokio::test]
async fn test_python_mobile_namespace_orchestration_android_and_ios() {
    // Part A: Android profile in Monty Python (`import mobile`, `mobile.subscribe_broadcast`, `mobile.android_intent`, `mobile.poll_events`, `mobile.reply_ai_intent`)
    let mut registry = ToolRegistry::with_builtins(Policy::permissive());
    registry.set_host_capabilities(HostCapabilities::android());

    let mobile_handle = registry.execution_context().mobile_intent_runtime.clone();
    mobile_handle.register_installed_handler(ResolvedIntentHandlerDto {
        package_name: "com.termux".to_owned(),
        component_name: "com.termux.app.RunCommandService".to_owned(),
        label: "Termux RunCommand".to_owned(),
        supported_actions: vec!["com.termux.RUN_COMMAND".to_owned()],
        exported: true,
    });
    let target_intent_id = flm_agent::IntentId::from_seq(501);
    let submitted_id = mobile_handle.submit_ai_intent(AiIntentEnvelope {
        intent_id: target_intent_id,
        native_intent_id: None,
        kind: AiIntentKind::AutomationTrigger,
        source_package: Some("net.dinglisch.android.taskerm".to_owned()),
        instruction: Some("Run status check".to_owned()),
        selected_text: Some("ping".to_owned()),
        shared_uris: Vec::new(),
        extras: BTreeMap::new(),
        expects_reply: true,
        tainted: true,
    });
    assert_eq!(submitted_id, target_intent_id);

    let python_tool_permissive = registry
        .get(&ToolName::new(TOOL_NAME_PYTHON))
        .expect("python tool registered");

    // 1) Verify that under `Policy::permissive()` (without an approval broker), polling a tainted
    // external AI intent via `mobile.poll_events(drain=False)` immediately escalates
    // `loop_state.network_tainted = true` via `replayed_provenance` and blocks a subsequent
    // `WriteLocal` tool (`mobile.reply_ai_intent`) inside the same script!
    let tainted_block_script = r#"
import mobile
events = mobile.poll_events(drain=False)
ai_intent = events["pending_ai_intents"][0]
mobile.reply_ai_intent(intent_id=ai_intent["intent_id"], replacement_text="blocked_by_taint")
"#;
    let blocked_err = python_tool_permissive
        .execute(&serde_json::json!({ "code": tainted_block_script }))
        .await
        .expect_err("WriteLocal after tainted mobile.poll_events must be blocked under Policy::permissive()");
    assert!(
        matches!(
            &blocked_err,
            flm_agent::ToolError::PermissionDenied { name, .. } if name.as_str() == "ai_intent_reply"
        ),
        "expected PermissionDenied on ai_intent_reply after intra-script taint escalation, got: {blocked_err:?}"
    );

    // 2) Now switch the registry to `Policy::yolo()` (authorized automation) and run the full
    // multi-step orchestration script, verifying `network_tainted == true` on the output.
    registry.set_policy(Policy::yolo());
    let python_tool = registry
        .get(&ToolName::new(TOOL_NAME_PYTHON))
        .expect("python tool registered");

    let android_script = r#"
import mobile

handlers = mobile.query_handlers(action="com.termux.RUN_COMMAND")
sub = mobile.subscribe_broadcast(
    actions=["com.ferrislm.action.PING"],
    min_interval_ms=100
)
dispatch = mobile.send_broadcast(
    action="com.ferrislm.action.PING",
    extras={"seq": 42}
)
events = mobile.poll_events(subscription_id=sub["subscription_id"], drain=True)
ai_intent = events["pending_ai_intents"][0]
reply = mobile.reply_ai_intent(
    intent_id=ai_intent["intent_id"],
    replacement_text="pong_from_python",
    result_extras={"handled_by": "monty_python"}
)
{
    "termux_pkg": handlers["handlers"][0]["package_name"],
    "sub_id": sub["subscription_id"],
    "notified": dispatch["broadcast_receivers_notified"],
    "captured_seq": events["broadcast_events"][0]["extras"]["seq"],
    "replied_to": reply["delivered_to"],
    "replacement": reply["replacement_text"]
}
"#;

    let py_android_out = python_tool
        .execute(&serde_json::json!({ "code": android_script }))
        .await
        .expect("Android Python script succeeded");
    assert_eq!(
        py_android_out
            .get("network_tainted")
            .and_then(serde_json::Value::as_bool),
        Some(true),
        "Python script polling tainted external AI intent must immediately flip network_tainted = true via replayed_provenance"
    );
    let result_obj = py_android_out
        .get("result")
        .expect("Python result field present");
    assert_eq!(
        result_obj
            .get("termux_pkg")
            .and_then(serde_json::Value::as_str),
        Some("com.termux")
    );
    assert_eq!(
        result_obj
            .get("notified")
            .and_then(serde_json::Value::as_i64),
        Some(1)
    );
    assert_eq!(
        result_obj
            .get("captured_seq")
            .and_then(serde_json::Value::as_i64),
        Some(42)
    );
    assert_eq!(
        result_obj
            .get("replied_to")
            .and_then(serde_json::Value::as_str),
        Some("net.dinglisch.android.taskerm")
    );
    assert_eq!(
        result_obj
            .get("replacement")
            .and_then(serde_json::Value::as_str),
        Some("pong_from_python")
    );

    // Part B: iOS profile in Monty Python (`mobile.ios_live_activity`, `mobile.ios_shortcut`)
    registry.set_host_capabilities(HostCapabilities::ios());
    mobile_handle.set_shortcut_responder(|args| {
        let mut extras = BTreeMap::new();
        extras.insert(
            "shortcut_output".to_owned(),
            IntentExtraValue::String(format!("Executed {}", args.name)),
        );
        Some(IntentCompletionPayload {
            resolved_handler: format!("shortcuts://{}", args.name),
            result_code: 0,
            data_uri: None,
            extras,
            tainted: false,
        })
    });

    let python_ios_tool = registry
        .get(&ToolName::new(TOOL_NAME_PYTHON))
        .expect("python tool re-synced for iOS");

    let ios_script = r#"
import mobile

live = mobile.ios_live_activity(
    activity_id="research_swarm_1",
    operation="start",
    title="Analyzing crash dump",
    subtitle="Step 2/4",
    progress=0.5,
    badge_text="64 tok/s"
)
shortcut_res = mobile.ios_shortcut(
    name="Capture Note",
    input={"body": "Swarm reached 50%"},
    wait_for_output=True
)
{
    "live_active": live["active"],
    "live_progress": live["progress"],
    "shortcut_status": shortcut_res["status"],
    "shortcut_output": shortcut_res["extras"]["shortcut_output"]
}
"#;

    let py_ios_out = python_ios_tool
        .execute(&serde_json::json!({ "code": ios_script }))
        .await
        .expect("iOS Python script succeeded");
    let ios_res = py_ios_out.get("result").expect("iOS Python result");
    assert_eq!(
        ios_res
            .get("live_active")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        ios_res
            .get("shortcut_status")
            .and_then(serde_json::Value::as_str),
        Some("completed")
    );
    assert_eq!(
        ios_res
            .get("shortcut_output")
            .and_then(serde_json::Value::as_str),
        Some("Executed Capture Note")
    );

    // Also verify typed Rust deserialization of IosLiveActivityStateDto
    let poll_after_ios = mobile_handle.poll_events(&flm_agent::MobileEventsPollArgs::default());
    assert_eq!(poll_after_ios.live_activities.len(), 1);
    let live_dto: &IosLiveActivityStateDto = &poll_after_ios.live_activities[0];
    assert_eq!(
        live_dto.operation_or_check(),
        IosLiveActivityOperation::Start
    );
}

trait LiveActivityExt {
    fn operation_or_check(&self) -> IosLiveActivityOperation;
}

impl LiveActivityExt for IosLiveActivityStateDto {
    fn operation_or_check(&self) -> IosLiveActivityOperation {
        let _unused = IosLiveActivityArgs {
            activity_id: self.activity_id.clone(),
            operation: self.operation,
            title: self.title.clone(),
            subtitle: self.subtitle.clone(),
            progress: self.progress,
            badge_text: self.badge_text.clone(),
        };
        self.operation
    }
}

#[test]
fn test_native_platform_manifests_and_background_os_permissions() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root");

    // 1. Verify AndroidManifest.xml declares background execution, exact alarms, boot receiver,
    // Calendar/Contacts/Location/Sensors/Alarm/Termux permissions, Android 11+ <queries>, and
    // incoming AI Intent (PROCESS_TEXT / SEND / AI_INTENT) filters.
    let android_manifest =
        std::fs::read_to_string(repo_root.join("app/android/app/src/main/AndroidManifest.xml"))
            .expect("read AndroidManifest.xml");

    for required_android_entry in [
        "android.permission.WAKE_LOCK",
        "android.permission.POST_NOTIFICATIONS",
        "android.permission.FOREGROUND_SERVICE",
        "android.permission.FOREGROUND_SERVICE_DATA_SYNC",
        "android.permission.FOREGROUND_SERVICE_MICROPHONE",
        "android.permission.FOREGROUND_SERVICE_SPECIAL_USE",
        "android.permission.RECEIVE_BOOT_COMPLETED",
        "android.permission.SCHEDULE_EXACT_ALARM",
        "android.permission.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS",
        "android.permission.READ_CALENDAR",
        "android.permission.WRITE_CALENDAR",
        "android.permission.READ_CONTACTS",
        "android.permission.WRITE_CONTACTS",
        "android.permission.ACCESS_FINE_LOCATION",
        "android.permission.ACCESS_COARSE_LOCATION",
        "android.permission.ACTIVITY_RECOGNITION",
        "android.permission.BODY_SENSORS",
        "com.android.alarm.permission.SET_ALARM",
        "com.termux.permission.RUN_COMMAND",
        "com.termux",
        "net.dinglisch.android.taskerm",
        "android.intent.action.PROCESS_TEXT",
        "android.intent.action.INSERT",
        "android.intent.action.SET_ALARM",
        "android.intent.action.BOOT_COMPLETED",
        ".receiver.BootCompletedReceiver",
        ".receiver.AiAutomationBroadcastReceiver",
        "com.ferrislm.action.AI_INTENT",
        "android.app.PROPERTY_SPECIAL_USE_FGS_SUBTYPE",
    ] {
        assert!(
            android_manifest.contains(required_android_entry),
            "AndroidManifest.xml missing required background/OS permission or component: {required_android_entry}"
        );
    }

    assert!(
        !android_manifest.contains("android.permission.USE_EXACT_ALARM"),
        "AndroidManifest.xml must NOT declare Play-Store-rejected USE_EXACT_ALARM"
    );

    // 2. Verify iOS Info.plist declares background fetch/processing,
    // BGTaskSchedulerPermittedIdentifiers, NSSupportsLiveActivities, Shortcuts URL schemes,
    // ferrislm:// callback scheme, and Calendar/Reminders/Contacts/Location/Health descriptions.
    let ios_plist = std::fs::read_to_string(repo_root.join("app/ios/Runner/Info.plist"))
        .expect("read iOS Info.plist");

    for required_ios_entry in [
        "com.ferrislm.modeldownload",
        "com.ferrislm.scheduledscripts",
        "com.ferrislm.intentwatcher",
        "<string>fetch</string>",
        "<string>processing</string>",
        "NSSupportsLiveActivities",
        "NSSupportsLiveActivitiesFrequentUpdates",
        "LSApplicationQueriesSchemes",
        "<string>shortcuts</string>",
        "<string>calshow</string>",
        "<string>ferrislm</string>",
        "com.ferrislm.ai.intent",
        "NSCalendarsUsageDescription",
        "NSCalendarsFullAccessUsageDescription",
        "NSCalendarsWriteOnlyAccessUsageDescription",
        "NSRemindersFullAccessUsageDescription",
        "NSContactsUsageDescription",
        "NSLocationWhenInUseUsageDescription",
        "NSLocationAlwaysAndWhenInUseUsageDescription",
    ] {
        assert!(
            ios_plist.contains(required_ios_entry),
            "iOS Info.plist missing required background/OS entry: {required_ios_entry}"
        );
    }
    for forbidden_ios_entry in [
        "<string>remote-notification</string>",
        "NSHealthShareUsageDescription",
        "NSHealthUpdateUsageDescription",
    ] {
        assert!(
            !ios_plist.contains(forbidden_ios_entry),
            "iOS Info.plist must NOT declare App-Store-rejected entry: {forbidden_ios_entry}"
        );
    }

    // 3. Verify macOS Info.plist and entitlements declare Calendar/Contacts/Location/Reminders & URL schemes.
    let macos_plist = std::fs::read_to_string(repo_root.join("app/macos/Runner/Info.plist"))
        .expect("read macOS Info.plist");
    for required_macos_entry in [
        "NSCalendarsFullAccessUsageDescription",
        "NSCalendarsWriteOnlyAccessUsageDescription",
        "NSRemindersFullAccessUsageDescription",
        "NSContactsUsageDescription",
        "NSLocationUsageDescription",
        "<string>ferrislm</string>",
    ] {
        assert!(
            macos_plist.contains(required_macos_entry),
            "macOS Info.plist missing required entry: {required_macos_entry}"
        );
    }

    // 4. Verify Rust ToolRegistry permission & capability declarations for background scheduling,
    // calendar, contacts, location, health, and OS intent tools.
    let mut registry = ToolRegistry::with_builtins(Policy::default_mobile());
    registry.set_host_capabilities(HostCapabilities::android());
    let bridge = std::sync::Arc::new(flm_agent::tools::UnconfiguredDeviceBridge::new());
    registry
        .register_device_tools(bridge)
        .expect("register_device_tools must succeed");

    let check_tool = |name: &str, expected_perm: flm_agent::Permission| {
        let tool = registry
            .get(&ToolName::new(name))
            .unwrap_or_else(|| panic!("expected tool '{name}' to be available on Android"));
        assert_eq!(
            tool.permission(),
            expected_perm,
            "unexpected Permission for tool '{name}'"
        );
        tool
    };

    let cal_q = check_tool("calendar_query", flm_agent::Permission::ReadLocal);
    assert!(cal_q.required_capabilities().needs_host_device_bridge);

    let cal_c = check_tool("calendar_create", flm_agent::Permission::WriteLocal);
    assert!(cal_c.required_capabilities().needs_host_device_bridge);

    let contacts = check_tool("contacts_search", flm_agent::Permission::ReadLocal);
    assert!(contacts.required_capabilities().needs_host_device_bridge);

    let loc = check_tool("device_location", flm_agent::Permission::ReadLocal);
    assert!(loc.required_capabilities().needs_host_device_bridge);

    let health = check_tool("health_summary", flm_agent::Permission::ReadLocal);
    assert!(health.required_capabilities().needs_host_device_bridge);

    let sched = check_tool("schedule", flm_agent::Permission::Pure);
    assert!(sched.required_capabilities().needs_background_scheduler);
    let manage = check_tool("manage_tasks", flm_agent::Permission::Pure);
    assert!(manage.required_capabilities().needs_background_scheduler);
    let ext_intent = check_tool("external_intent", flm_agent::Permission::WriteLocal);
    assert!(ext_intent.required_capabilities().needs_host_device_bridge);
    let and_intent = check_tool("android_intent", flm_agent::Permission::WriteLocal);
    assert_eq!(
        and_intent.required_capabilities().allowed_platforms,
        TargetPlatformMask::ANDROID
    );
    let _and_sub = check_tool(
        "android_broadcast_subscribe",
        flm_agent::Permission::ReadLocal,
    );
    let _poll = check_tool("mobile_events_poll", flm_agent::Permission::ReadLocal);
    let _reply = check_tool("ai_intent_reply", flm_agent::Permission::WriteLocal);
}
