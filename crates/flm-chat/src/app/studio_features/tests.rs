use std::collections::HashMap;

use crate::{
    ChatEvent, ConversationId, ConversationTree, InMemoryConversationStore,
    InferenceTelemetryEvent, PresetId, RunId, RunLifecycleState, TrajectoryRepository,
    studio_features::{
        BATTERY_SAVER_STATUS_BADGE, DeviceStatusPolicy, DeviceStatusSnapshot, FLM_SANDBOX_SCHEME,
        InspectedDomElement, MODEL_ID_EDGE0_8B, MODEL_ID_EDGE0_35B, MobileDeviceBridge,
        StalledRunRecoveryCoordinator, SubagentModelTier, ThermalStateLevel, ThermalThrottlePolicy,
        WebviewAction, WebviewAutomationBridge, export_single_file_html, resume_all_stalled,
        switch_conversation_model,
    },
};

#[test]
fn test_inference_telemetry_event_from_measured_timestamps() {
    let timestamps_ns = [
        1_000_000_000_u64,
        1_180_000_000_u64,
        1_205_000_000_u64,
        1_230_000_000_u64,
    ];
    let event = InferenceTelemetryEvent::from_measured_timestamps(
        360,
        &timestamps_ns,
        2_147_483_648,
        4_294_967_296,
        964,
        1000,
        "WebGPU",
    );
    assert!((event.time_to_first_token_ms - 180.0).abs() < 1e-6);
    assert!((event.prefill_tokens_per_sec - 2000.0).abs() < 1e-6);
    assert!((event.decode_tokens_per_sec - 40.0).abs() < 1e-6);
    assert!((event.ms_per_token - 25.0).abs() < 1e-6);
    assert_eq!(event.expert_cache_hit_rate, Some(0.964));
    let pill = event.format_header_pill();
    assert!(pill.contains("40.0 tok/s"));
    assert!(pill.contains("TTFT 180ms"));
    assert!(pill.contains("Cache 96.4%"));

    let chat_ev = ChatEvent::InferenceTelemetry(event);
    assert_eq!(chat_ev.event_type(), "inference_telemetry");
}

#[test]
fn test_switch_conversation_model_and_subagent_tier() {
    let conv_id = ConversationId::new("conv_l52_switch");
    let mut tree = ConversationTree::new(conv_id, PresetId::default());
    assert!(
        tree.append_user_message("Hello".to_owned(), Vec::new())
            .is_ok()
    );

    let switch1 = switch_conversation_model(&mut tree, MODEL_ID_EDGE0_8B, None)
        .unwrap_or_else(|e| panic!("switch1 failed: {e}"));
    assert_eq!(switch1.preserved_message_count, 1);
    assert_eq!(switch1.target_model_id, MODEL_ID_EDGE0_8B);

    let switch2 = switch_conversation_model(
        &mut tree,
        MODEL_ID_EDGE0_35B,
        Some(&switch1.new_fingerprint),
    )
    .unwrap_or_else(|e| panic!("switch2 failed: {e}"));
    assert_ne!(switch1.new_fingerprint, switch2.new_fingerprint);
    assert_ne!(switch1.allocated_session_id, switch2.allocated_session_id);

    assert_eq!(
        SubagentModelTier::Fast.resolve_model_id(MODEL_ID_EDGE0_35B),
        MODEL_ID_EDGE0_8B
    );
    assert_eq!(
        SubagentModelTier::Reasoning.resolve_model_id(MODEL_ID_EDGE0_8B),
        MODEL_ID_EDGE0_35B
    );
    assert_eq!(
        SubagentModelTier::Custom("ferrislm-custom".to_owned()).resolve_model_id(MODEL_ID_EDGE0_8B),
        "ferrislm-custom"
    );
}

#[test]
fn test_thermal_and_battery_adaptive_routing() {
    let policy = DeviceStatusPolicy {
        throttle_policy: ThermalThrottlePolicy::AutoDownshift8B,
    };
    let serious_status = DeviceStatusSnapshot {
        battery_percent: 75,
        is_plugged_in: true,
        thermal_state: ThermalStateLevel::Serious,
    };
    let decision = policy.evaluate(MODEL_ID_EDGE0_35B, &serious_status);
    assert_eq!(decision.target_model_id, MODEL_ID_EDGE0_8B);
    assert_eq!(decision.subagent_tier, SubagentModelTier::Fast);
    assert!(decision.pause_speculative_prefetch);
    assert_eq!(
        decision.status_badge.as_deref(),
        Some(BATTERY_SAVER_STATUS_BADGE)
    );

    let off_policy = DeviceStatusPolicy {
        throttle_policy: ThermalThrottlePolicy::Off,
    };
    let off_decision = off_policy.evaluate(MODEL_ID_EDGE0_35B, &serious_status);
    assert_eq!(off_decision.target_model_id, MODEL_ID_EDGE0_35B);
    assert_eq!(off_decision.subagent_tier, SubagentModelTier::Inherit);
    assert!(!off_decision.pause_speculative_prefetch);
    assert!(off_decision.status_badge.is_none());
}

#[test]
fn test_export_single_file_html_inlines_assets() {
    let html = format!(
        "<html><head><link rel=\"stylesheet\" href=\"{FLM_SANDBOX_SCHEME}style.css\"></head><body><script src=\"app.js\"></script></body></html>"
    );
    let mut assets = HashMap::new();
    assets.insert(
        "style.css".to_owned(),
        b"body { color: #111; } /* </style><script>alert(1)</script> */".to_vec(),
    );
    assets.insert(
        "app.js".to_owned(),
        b"console.log('ready </script></STYLE>');".to_vec(),
    );

    let exported = export_single_file_html(&html, &assets)
        .unwrap_or_else(|e| panic!("export_single_file_html failed: {e}"));
    assert!(exported.contains("<style data-inlined-href=\"style.css\">"));
    assert!(exported.contains("body { color: #111; }"));
    assert!(exported.contains("<\\/style>"));
    assert!(exported.contains("<script data-inlined-src=\"app.js\">"));
    assert!(exported.contains("console.log('ready <\\/script><\\/STYLE>');"));
}

#[test]
fn test_webview_automation_bridge_dom_logs_act_screenshot() {
    let mut bridge = WebviewAutomationBridge::new(375, 812);
    bridge.set_dom_elements(vec![InspectedDomElement {
        ref_id: 1,
        tag: "button".to_owned(),
        element_id: Some("submit-btn".to_owned()),
        text: "Submit".to_owned(),
        x: 20.0,
        y: 40.0,
        width: 400.0,
        height: 48.0,
        overflows_viewport: false,
    }]);
    bridge.record_log("type_error", "Uncaught TypeError: x is undefined", 14);

    let dom = bridge
        .webview_inspect_dom()
        .unwrap_or_else(|e| panic!("inspect_dom failed: {e}"));
    assert!(dom.has_viewport_overflow);
    assert_eq!(dom.layout_warnings.len(), 1);

    let logs = bridge
        .webview_get_logs()
        .unwrap_or_else(|e| panic!("get_logs failed: {e}"));
    assert_eq!(logs.len(), 1);

    let click_res = bridge
        .webview_act(WebviewAction::Click { target_ref: 1 })
        .unwrap_or_else(|e| panic!("webview_act click failed: {e}"));
    assert!(click_res.ok);

    let png = bridge
        .webview_screenshot()
        .unwrap_or_else(|e| panic!("webview_screenshot failed: {e}"));
    assert_eq!(&png[..4], b"\x89PNG");
}

#[test]
fn test_mobile_device_bridge_background_gates_and_polyfills() {
    let mut mobile = MobileDeviceBridge::new(ThermalThrottlePolicy::AutoDownshift8B);
    assert!(
        mobile
            .w3c_polyfill_script()
            .contains("DeviceOrientationEvent")
    );

    let android_state = mobile.on_trim_memory_ui_hidden("kv_snap_android_1", 536_870_912);
    assert!(mobile.was_madv_dontneed_issued());
    assert_eq!(android_state.as_str(), "paused_background_low_ram");

    let ios_state = mobile.on_did_enter_background("kv_snap_ios_1", 42);
    assert!(mobile.are_gpu_submissions_blocked());
    assert_eq!(ios_state.as_str(), "suspended_by_os_background");

    mobile.on_will_enter_foreground();
    assert!(!mobile.are_gpu_submissions_blocked());
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn test_stalled_run_recovery_coordinator_resume_all_stalled() {
    let store = InMemoryConversationStore::new();
    let run1 = RunId::new("run_stalled_gen");
    let run2 = RunId::new("run_stalled_tool");
    store
        .update_run_lifecycle_state(
            run1.clone(),
            &RunLifecycleState::ActiveGenerating {
                step_index: 2,
                partial_tokens: "partial output".to_owned(),
                prng_state_seed: 99,
                kv_snapshot_id: "kv_snap_99".to_owned(),
            },
        )
        .await
        .unwrap_or_else(|e| panic!("update run1 failed: {e}"));
    store
        .update_run_lifecycle_state(
            run2.clone(),
            &RunLifecycleState::ActiveExecutingTool {
                step_index: 3,
                tool_name: "file_write".to_owned(),
                is_idempotent: false,
                pre_edit_snapshot_id: Some("vcs_snap_12".to_owned()),
            },
        )
        .await
        .unwrap_or_else(|e| panic!("update run2 failed: {e}"));

    let coordinator = StalledRunRecoveryCoordinator::new();
    let stalled = coordinator
        .scan_stalled_runs(&store)
        .await
        .unwrap_or_else(|e| panic!("scan failed: {e}"));
    assert_eq!(stalled.len(), 2);

    let report = resume_all_stalled(&store)
        .await
        .unwrap_or_else(|e| panic!("resume_all_stalled failed: {e}"));
    assert_eq!(report.recovered_count, 2);

    let after1 = store
        .load_run_lifecycle_state(&run1)
        .await
        .unwrap_or_else(|e| panic!("load run1 failed: {e}"));
    assert!(matches!(after1, Some(RunLifecycleState::Completed { .. })));
}
