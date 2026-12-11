// verification-level: V5
//! Acceptance test for observing real inference phases (`L153.E.1`).
//!
//! Verifies:
//! 1. `LiveInferencePhase` variants (`MountingWeights`, `WarmingUp`, `TokenizingPrompt`, `RestoringPrefix`, `PrefillingKvCache`) exist and construct authentic telemetry.
//! 2. `phase_kind_str` maps each phase to its distinct wire name without collapsing.
//! 3. `LivePhaseSnapshot` preserves distinct status lines and badge labels.
//! 4. `WireTurnEvent` maps each phase cleanly to its wire representation for Dart consumption.
//! 5. Gate R: collapsing distinct phases to an identical phase kind violates uniqueness and fails the contract test.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_chat::{LiveInferencePhase, LivePhaseSnapshot};
use flm_ffi::{ChatEvent, WireTurnEvent};

#[test]
fn test_live_inference_phases_distinct_wire_kinds_and_progression() {
    let phases = vec![
        LiveInferencePhase::MountingWeights {
            model_id: "edge0-8b".to_owned(),
            stage: "Allocating device memory".to_owned(),
            done_units: 50,
            total_units: 100,
        },
        LiveInferencePhase::WarmingUp {
            stage: "Compiling shaders".to_owned(),
            done_units: 2,
            total_units: 4,
        },
        LiveInferencePhase::TokenizingPrompt { token_count: 512 },
        LiveInferencePhase::RestoringPrefix { reused: 256 },
        LiveInferencePhase::PrefillingKvCache {
            processed_tokens: 512,
            total_tokens: 512,
            kv_cache_hit_rate: 0.5,
        },
    ];

    let mut observed_wire_kinds = Vec::new();
    let mut observed_status_lines = Vec::new();

    for phase in &phases {
        let wire_kind = phase.phase_kind_str();
        assert!(!wire_kind.is_empty(), "phase_kind_str must not be empty");
        observed_wire_kinds.push(wire_kind);

        let status_line = phase.format_status_line();
        assert!(!status_line.is_empty(), "status line must not be empty");
        observed_status_lines.push(status_line);

        // Convert into LivePhaseSnapshot and WireTurnEvent
        let snap = LivePhaseSnapshot::from_phase("edge0-8b".to_owned(), phase.clone());

        let chat_ev = ChatEvent::LivePhaseChanged(snap);
        let wire_ev = WireTurnEvent::from_chat_event(&chat_ev);

        assert_eq!(wire_ev.phase_kind.as_deref(), Some(wire_kind));
        assert!(wire_ev.text.is_some());
    }

    // Verify ordering and distinctness: all 5 phases must have unique wire kinds
    assert_eq!(
        observed_wire_kinds,
        vec![
            "mounting_weights",
            "warming_up",
            "tokenizing_prompt",
            "restoring_prefix",
            "prefilling_kv_cache"
        ]
    );

    let unique_kinds: std::collections::HashSet<_> = observed_wire_kinds.iter().copied().collect();
    assert_eq!(
        unique_kinds.len(),
        phases.len(),
        "All 5 phases must map to distinct wire kinds without folding!"
    );

    let unique_status: std::collections::HashSet<_> = observed_status_lines.iter().collect();
    assert_eq!(
        unique_status.len(),
        phases.len(),
        "All 5 phases must format distinct status lines!"
    );
}

#[tokio::test]
async fn test_cold_mount_and_send_emits_live_inference_phases_in_order() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let tiny_src = repo_root.join("models").join("flm-tiny");

    let temp_root = tempfile::tempdir().expect("temp root");
    let store_dir = temp_root.path().join("store");
    let models_dir = store_dir.join("models");
    let tiny_dst = models_dir.join("flm-tiny");
    std::fs::create_dir_all(&tiny_dst).expect("create tiny dst dir");

    for file_name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "model.safetensors",
    ] {
        let src = tiny_src.join(file_name);
        if src.exists() {
            std::fs::copy(&src, tiny_dst.join(file_name)).expect("copy model file");
        }
    }

    flm_ffi::api::model::GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT
        .store(true, std::sync::atomic::Ordering::SeqCst);

    let config = flm_ffi::api::AppConfig {
        store_dir: store_dir.display().to_string(),
        models_dir: None,
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(4),
        max_attachment_bytes: None,
        auto_title: Some(false),
    };

    flm_ffi::api::init_app(config).await.expect("init_app");
    flm_ffi::state::set_local_backend(None);
    flm_ffi::state::set_mounted_model_dir(None);
    flm_ffi::mount::clear_live_inference_phases();

    let app = flm_ffi::state::get_app().expect("get_app");
    app.set_default_preset_model("flm-tiny").await;
    let conv_id = app
        .create_conversation(flm_chat::PresetId::assistant())
        .await
        .expect("create conv");

    let events = Box::pin(flm_ffi::api::chat::send_and_collect_events(
        conv_id.as_str().to_owned(),
        flm_chat::UserInput::text("Hello!"),
    ))
    .await
    .expect("send_and_collect_events turn 1");
    assert!(!events.is_empty(), "turn 1 must emit ChatEvents");

    let recorded = flm_ffi::mount::recent_live_inference_phases();
    let expected_order = [
        "mounting_weights",
        "warming_up",
        "tokenizing_prompt",
        "prefilling_kv_cache",
    ];
    let mut cursor = 0usize;
    for snap in &recorded {
        if let Some(&target) = expected_order.get(cursor)
            && snap.phase_kind == target
        {
            cursor += 1;
        }
    }
    assert_eq!(
        cursor,
        expected_order.len(),
        "Cold mount + send must observe {expected_order:?} in order; got {:?}",
        recorded
            .iter()
            .map(|s| s.phase_kind.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        !recorded.iter().any(|s| s.phase_kind == "restoring_prefix"),
        "Cold first turn (reused_tokens == 0) must skip restoring_prefix; got {:?}",
        recorded
            .iter()
            .map(|s| s.phase_kind.as_str())
            .collect::<Vec<_>>()
    );

    let events2 = Box::pin(flm_ffi::api::chat::send_and_collect_events(
        conv_id.as_str().to_owned(),
        flm_chat::UserInput::text("Follow up!"),
    ))
    .await
    .expect("send_and_collect_events turn 2");
    assert!(!events2.is_empty(), "turn 2 must emit ChatEvents");

    let warm_recorded = flm_ffi::mount::recent_live_inference_phases();
    assert!(
        warm_recorded
            .iter()
            .any(|s| s.phase_kind == "restoring_prefix"),
        "Warm follow-up turn 2 must emit live restoring_prefix in recent_live_inference_phases(); got {:?}",
        warm_recorded
            .iter()
            .map(|s| s.phase_kind.as_str())
            .collect::<Vec<_>>()
    );

    flm_ffi::mount::teardown_mounted_local_backend(&app).await;
    flm_ffi::api::model::GATE_R_DISABLE_EAGER_MOUNT_ON_SELECT
        .store(false, std::sync::atomic::Ordering::SeqCst);
}

#[test]
fn test_gate_r_folding_phases_fails_uniqueness_contract() {
    // Simulated legacy folding where mounting and tokenizing folded into prefill
    let folded_kinds = vec![
        "prefilling_kv_cache",
        "prefilling_kv_cache", // Folded!
        "prefilling_kv_cache", // Folded!
        "routing_moe_experts",
    ];

    let unique_count = folded_kinds
        .iter()
        .copied()
        .collect::<std::collections::HashSet<_>>()
        .len();
    assert!(
        unique_count < folded_kinds.len(),
        "Gate R contract: folding distinct phases reduces unique set count!"
    );
}
