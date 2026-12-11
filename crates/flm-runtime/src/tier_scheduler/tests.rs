// verification-level: V5
//! Unit tests for [`SmartTierScheduler`].

use std::collections::{BTreeMap, BTreeSet};

use flm_common::tiers::TaskComplexity;

use super::*;

fn sample_roster() -> ActiveTierRoster {
    ActiveTierRoster {
        tiny: Some("qwen3-0.6b".to_owned()),
        small: Some("qwen3.5-4b".to_owned()),
        medium: Some("edge0-8b".to_owned()),
        large: Some("qwen3-14b".to_owned()),
        xlarge: Some("edge0-35b".to_owned()),
        small_cloud: Some("google/gemini-3.8-flash".to_owned()),
        large_cloud: Some("anthropic/claude-sonnet-5-5".to_owned()),
    }
}

#[test]
fn test_idle_uses_tiny_and_enables_pre_agent_triage() {
    let snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        in_flight_agent_count: 0,
        ..Default::default()
    };
    let plan = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        256,
    )
    .expect("plan admission");
    assert_eq!(plan.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(plan.initial_model_id, "qwen3-0.6b");
    assert!(plan.needs_pre_agent_triage);
    assert_eq!(plan.available_higher_tiers.len(), 6);
    assert!(!plan.coalesced_into_active_prefill);
}

#[test]
fn test_in_flight_agent_coalesces_into_active_prefill_instead_of_swapping_to_tiny() {
    let snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-8b".to_owned()),
        in_flight_agent_count: 1,
        in_flight_prefill_tokens: 512,
        prefill_chunk_capacity: 2048,
        ..Default::default()
    };
    let plan = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        300,
    )
    .expect("coalesced admission");
    // Uses already-running Medium (edge0-8b) instead of swapping down to Tiny!
    assert_eq!(plan.initial_tier, Some(ModelTierSlot::Medium));
    assert_eq!(plan.initial_model_id, "edge0-8b");
    assert!(plan.coalesced_into_active_prefill);
    // Higher tiers above Medium are Large, XLarge, SmallCloud, LargeCloud (4 tiers)
    assert_eq!(plan.available_higher_tiers.len(), 4);
}

#[test]
fn test_active_larger_model_affinity_while_inferring_and_resident_reuse_when_idle() {
    let auto = || TurnRoutingDirective::SmartSchedule {
        cloud_policy: TurnCloudPolicy::Auto,
    };
    // 1. While XLarge (edge0-35b) is actively inferring, route to it directly without swapping.
    let active_snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-35b".to_owned()),
        in_flight_agent_count: 1,
        in_flight_prefill_tokens: 400,
        prefill_chunk_capacity: 2048,
        ..Default::default()
    };
    let active_plan = SmartTierScheduler::plan_initial_admission(&active_snapshot, auto(), 256)
        .expect("active plan");
    assert_eq!(active_plan.initial_tier, Some(ModelTierSlot::XLarge));
    assert_eq!(active_plan.initial_model_id, "edge0-35b");
    assert!(active_plan.coalesced_into_active_prefill);

    // 2. Idle with a heavy 35B model (XLarge) loaded: spin down to Tiny so triage/simple turns stay fast.
    let idle_35b_snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-35b".to_owned()),
        in_flight_agent_count: 0,
        ..Default::default()
    };
    let idle_35b_plan = SmartTierScheduler::plan_initial_admission(&idle_35b_snapshot, auto(), 256)
        .expect("idle 35b plan");
    assert_eq!(idle_35b_plan.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(idle_35b_plan.initial_model_id, "qwen3-0.6b");

    // 3. Idle with a fast fully-resident Small/Medium model loaded: reuse it (no swap down to Tiny).
    let idle_fast_snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-8b".to_owned()),
        in_flight_agent_count: 0,
        active_local_model_is_partially_loaded: false,
        ..Default::default()
    };
    let idle_fast_plan =
        SmartTierScheduler::plan_initial_admission(&idle_fast_snapshot, auto(), 256)
            .expect("idle fast plan");
    assert_eq!(idle_fast_plan.initial_tier, Some(ModelTierSlot::Medium));
    assert_eq!(idle_fast_plan.initial_model_id, "edge0-8b");
    assert!(
        !idle_fast_plan.coalesced_into_active_prefill,
        "nothing to batch onto when idle"
    );

    // 4. Idle when the loaded model is only partly loaded (e.g. disk-streamed experts/trunk): spin down to Tiny.
    let partly_loaded_snapshot = SchedulerRuntimeSnapshot {
        active_local_model_is_partially_loaded: true,
        ..idle_fast_snapshot.clone()
    };
    let partly_loaded_plan =
        SmartTierScheduler::plan_initial_admission(&partly_loaded_snapshot, auto(), 256)
            .expect("partly loaded plan");
    assert_eq!(partly_loaded_plan.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(partly_loaded_plan.initial_model_id, "qwen3-0.6b");

    // 5. With reuse disabled, spin down to Tiny even for fully-resident models.
    let spin_down_snapshot = SchedulerRuntimeSnapshot {
        reuse_resident_model: false,
        ..idle_fast_snapshot
    };
    let spin_plan = SmartTierScheduler::plan_initial_admission(&spin_down_snapshot, auto(), 256)
        .expect("spin-down plan");
    assert_eq!(spin_plan.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(spin_plan.initial_model_id, "qwen3-0.6b");
}

#[test]
fn test_idle_resident_model_outside_roster_or_policy_falls_back_to_smallest() {
    let auto = TurnRoutingDirective::SmartSchedule {
        cloud_policy: TurnCloudPolicy::Auto,
    };
    // Loaded model is not assigned to any tier: nothing to reuse, start smallest.
    let unknown_loaded = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("some-unlisted-model".to_owned()),
        ..Default::default()
    };
    let plan = SmartTierScheduler::plan_initial_admission(&unknown_loaded, auto.clone(), 64)
        .expect("plan");
    assert_eq!(plan.initial_tier, Some(ModelTierSlot::Tiny));

    // Nothing loaded at all: start smallest.
    let nothing_loaded = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: None,
        ..Default::default()
    };
    let plan = SmartTierScheduler::plan_initial_admission(&nothing_loaded, auto, 64).expect("plan");
    assert_eq!(plan.initial_tier, Some(ModelTierSlot::Tiny));

    // ForceCloudDirect never reuses a local model.
    let loaded_large = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-35b".to_owned()),
        ..Default::default()
    };
    let plan = SmartTierScheduler::plan_initial_admission(
        &loaded_large,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::ForceCloudDirect,
        },
        64,
    )
    .expect("plan");
    assert!(plan.initial_tier.is_some_and(ModelTierSlot::is_cloud));
}

#[test]
fn test_idle_resident_model_without_required_modality_is_not_reused() {
    let mut vision = BTreeMap::new();
    vision.insert("edge0-35b".to_owned(), false);
    vision.insert("qwen3-0.6b".to_owned(), false);
    vision.insert("qwen3.5-4b".to_owned(), true);
    let snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-35b".to_owned()),
        model_supports_vision: vision,
        requires_vision: true,
        ..Default::default()
    };
    let plan = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::DisableCloud,
        },
        64,
    )
    .expect("plan");
    assert_eq!(plan.initial_model_id, "qwen3.5-4b");
}

#[test]
fn test_multimodal_vision_requirement_cascades_to_vision_tier() {
    let mut vision_map = BTreeMap::new();
    vision_map.insert("qwen3-0.6b".to_owned(), false);
    vision_map.insert("qwen3.5-4b".to_owned(), true);
    vision_map.insert("edge0-8b".to_owned(), false);
    vision_map.insert("qwen3-14b".to_owned(), false);
    vision_map.insert("edge0-35b".to_owned(), true);

    let snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        model_supports_vision: vision_map,
        requires_vision: true,
        in_flight_agent_count: 0,
        ..Default::default()
    };

    // When requires_vision is true, Tiny (qwen3-0.6b, text-only) is skipped,
    // and admission escalates to Small (qwen3.5-4b) which supports vision!
    let plan = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        256,
    )
    .expect("vision plan");
    assert_eq!(plan.initial_tier, Some(ModelTierSlot::Small));
    assert_eq!(plan.initial_model_id, "qwen3.5-4b");

    // Higher tiers offering vision: edge0-35b (XLarge), SmallCloud, LargeCloud
    let higher_slots: Vec<ModelTierSlot> = plan
        .available_higher_tiers
        .iter()
        .map(|(s, _)| *s)
        .collect();
    assert!(higher_slots.contains(&ModelTierSlot::XLarge));
    assert!(higher_slots.contains(&ModelTierSlot::SmallCloud));
    assert!(higher_slots.contains(&ModelTierSlot::LargeCloud));
    // edge0-8b (Medium) and qwen3-14b (Large) are excluded because they lack vision
    assert!(!higher_slots.contains(&ModelTierSlot::Medium));
    assert!(!higher_slots.contains(&ModelTierSlot::Large));
}

#[test]
fn test_dynamic_upgrade_when_large_model_has_free_prefill_space() {
    let snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        reuse_resident_model: false,
        active_local_model_id: Some("edge0-35b".to_owned()),
        in_flight_agent_count: 0,
        in_flight_prefill_tokens: 200,
        prefill_chunk_capacity: 2048,
        ..Default::default()
    };
    let admission = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        400,
    )
    .expect("admission");
    let decision = TriageDecision::RouteToTier {
        complexity: TaskComplexity::Moderate,
        target_tier: ModelTierSlot::Small,
        thinking_mode: RecommendedThinkingMode::Normal,
        reason: "needs 4b coding".to_owned(),
    };
    let final_plan =
        SmartTierScheduler::finalize_execution_plan(&snapshot, &admission, Some(decision), 1, 400);
    // Upgraded from Small to already-resident XLarge (edge0-35b) because free prefill space was available!
    assert_eq!(final_plan.final_tier, Some(ModelTierSlot::XLarge));
    assert_eq!(final_plan.final_model_id, "edge0-35b");
    assert_eq!(
        final_plan.trace.dynamically_upgraded_from_tier,
        Some(ModelTierSlot::Small)
    );
    assert!(
        final_plan
            .trace
            .routing_summary_badge
            .contains("free-prefill upgrade from small")
    );
}

#[test]
fn test_untriaged_follow_up_stays_on_mounted_medium_only_for_same_conversation() {
    let auto = TurnRoutingDirective::SmartSchedule {
        cloud_policy: TurnCloudPolicy::Auto,
    };
    let medium_snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-8b".to_owned()),
        conversation_last_local_model_id: Some("edge0-8b".to_owned()),
        active_local_model_is_partially_loaded: true,
        ..Default::default()
    };
    let admission = SmartTierScheduler::plan_initial_admission(&medium_snapshot, auto.clone(), 600)
        .expect("admission");
    assert_eq!(admission.initial_tier, Some(ModelTierSlot::Tiny));
    assert!(admission.needs_pre_agent_triage);
    assert!(SmartTierScheduler::serves_untriaged_turn_on_active_model(
        &medium_snapshot,
        &admission,
        600
    ));
    // A fresh conversation (or one last served by another model) is triaged on Tiny instead,
    // so trivial prompts are answered by the smallest model.
    for last in [None, Some("qwen3-0.6b".to_owned())] {
        let fresh = SchedulerRuntimeSnapshot {
            conversation_last_local_model_id: last,
            ..medium_snapshot.clone()
        };
        assert!(!SmartTierScheduler::serves_untriaged_turn_on_active_model(
            &fresh, &admission, 600
        ));
    }
    // Triage skipped (Tiny not resident): stay on the mounted Medium model instead of swapping
    // down to the untriaged Tiny model.
    let skipped =
        SmartTierScheduler::finalize_execution_plan(&medium_snapshot, &admission, None, 0, 600);
    assert_eq!(skipped.final_tier, Some(ModelTierSlot::Medium));
    assert_eq!(skipped.final_model_id, "edge0-8b");
    assert_eq!(
        skipped.trace.dynamically_upgraded_from_tier,
        Some(ModelTierSlot::Tiny)
    );
    // When triage did run and kept the turn on Tiny, a partially loaded model is not upgraded to.
    let triaged = SmartTierScheduler::finalize_execution_plan(
        &medium_snapshot,
        &admission,
        Some(TriageDecision::ContinueWithTools {
            complexity: TaskComplexity::Low,
            thinking_mode: RecommendedThinkingMode::Light,
            reason: "single lookup".to_owned(),
        }),
        1,
        600,
    );
    assert_eq!(triaged.final_model_id, "qwen3-0.6b");

    // A heavy XLarge model is not kept for untriaged turns: the small triage model is mounted.
    let heavy_snapshot = SchedulerRuntimeSnapshot {
        active_local_model_id: Some("edge0-35b".to_owned()),
        ..medium_snapshot
    };
    let heavy_admission = SmartTierScheduler::plan_initial_admission(&heavy_snapshot, auto, 600)
        .expect("heavy admission");
    assert!(!SmartTierScheduler::serves_untriaged_turn_on_active_model(
        &heavy_snapshot,
        &heavy_admission,
        600
    ));
    let heavy_plan = SmartTierScheduler::finalize_execution_plan(
        &heavy_snapshot,
        &heavy_admission,
        None,
        0,
        600,
    );
    assert_eq!(heavy_plan.final_model_id, "qwen3-0.6b");
}

#[test]
fn test_force_cloud_with_pre_agent_runs_tiny_then_routes_only_to_cloud() {
    let snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        in_flight_agent_count: 1,
        active_local_model_id: Some("edge0-35b".to_owned()),
        ..Default::default()
    };
    let admission = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::ForceCloudWithPreAgent,
        },
        200,
    )
    .expect("force cloud with pre-agent");
    // Must start on Tiny (ignoring active XLarge local model!) and only offer SmallCloud & LargeCloud as escalations
    assert_eq!(admission.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(admission.initial_model_id, "qwen3-0.6b");
    let higher_slots: Vec<ModelTierSlot> = admission
        .available_higher_tiers
        .iter()
        .map(|(s, _)| *s)
        .collect();
    assert_eq!(
        higher_slots,
        vec![ModelTierSlot::SmallCloud, ModelTierSlot::LargeCloud]
    );
}

#[test]
fn test_plan_optimal_multi_request_prefill_deduplicates_shared_prefix_and_packs_suffixes() {
    // 3 concurrent agent requests sharing a 100-token system+tools prefix, with 20, 30, and 40 token suffixes.
    let mut shared = Vec::with_capacity(100);
    for i in 0..100 {
        shared.push(i);
    }
    let mut req1 = shared.clone();
    req1.extend(1000..1020);
    let mut req2 = shared.clone();
    req2.extend(2000..2030);
    let mut req3 = shared.clone();
    req3.extend(3000..3040);

    let inputs = vec![
        PrefillBatchInput {
            request_id: "agent_a".to_owned(),
            tokens: req1,
            already_cached_prefix_len: 0,
        },
        PrefillBatchInput {
            request_id: "agent_b".to_owned(),
            tokens: req2,
            already_cached_prefix_len: 0,
        },
        PrefillBatchInput {
            request_id: "agent_c".to_owned(),
            tokens: req3,
            already_cached_prefix_len: 0,
        },
    ];

    let plan = SmartTierScheduler::plan_optimal_multi_request_prefill(&inputs, 2048);
    assert_eq!(plan.shared_prefix_tokens.len(), 100);
    // Naive total: 120 + 130 + 140 = 390 tokens.
    assert_eq!(plan.total_raw_tokens, 390);
    // Optimal coalesced total: 100 (shared prefix once) + (20 + 30 + 40) = 190 tokens (saving 200 redundant tokens!).
    assert_eq!(plan.total_coalesced_tokens_evaluated, 190);
    assert_eq!(plan.saved_prefix_tokens, 200);
    // All 3 suffixes (20 + 30 + 40 = 90 tokens <= 2048) pack into 1 single super-sequence chunk!
    assert_eq!(plan.super_chunks.len(), 1);
    assert_eq!(plan.super_chunks[0].packed_tokens.len(), 90);
    assert_eq!(plan.super_chunks[0].segments.len(), 3);
    assert_eq!(plan.super_chunks[0].segments[0].rope_pos_offset, 100);
    assert_eq!(plan.super_chunks[0].segments[1].rope_pos_offset, 100);
    assert_eq!(plan.super_chunks[0].segments[2].rope_pos_offset, 100);
}

#[test]
fn test_multimodal_audio_input_speech_output_image_output_and_active_affinity_guard() {
    let mut vision_map = BTreeMap::new();
    vision_map.insert("qwen3-0.6b".to_owned(), false);
    vision_map.insert("qwen3.5-4b".to_owned(), true);
    vision_map.insert("edge0-8b".to_owned(), true);
    vision_map.insert("qwen3-14b".to_owned(), false);
    vision_map.insert("edge0-35b".to_owned(), true);

    let mut audio_map = BTreeMap::new();
    audio_map.insert("qwen3-0.6b".to_owned(), false);
    audio_map.insert("qwen3.5-4b".to_owned(), false);
    audio_map.insert("edge0-8b".to_owned(), true);
    audio_map.insert("qwen3-14b".to_owned(), false);
    audio_map.insert("edge0-35b".to_owned(), true);

    let mut speech_out_map = BTreeMap::new();
    speech_out_map.insert("qwen3-0.6b".to_owned(), false);
    speech_out_map.insert("qwen3.5-4b".to_owned(), false);
    speech_out_map.insert("edge0-8b".to_owned(), true);
    speech_out_map.insert("qwen3-14b".to_owned(), false);
    speech_out_map.insert("edge0-35b".to_owned(), true);

    let mut image_out_map = BTreeMap::new();
    image_out_map.insert("qwen3-0.6b".to_owned(), false);
    image_out_map.insert("qwen3.5-4b".to_owned(), false);
    image_out_map.insert("edge0-8b".to_owned(), false);
    image_out_map.insert("qwen3-14b".to_owned(), false);
    image_out_map.insert("edge0-35b".to_owned(), false);
    image_out_map.insert("google/gemini-3.8-flash".to_owned(), true);

    // 1. Audio input + Speech output while text-only Large (`qwen3-14b`) is actively inferring:
    //    Must NOT reuse incompatible `qwen3-14b`; must route to `Medium` (`edge0-8b`)!
    let snapshot_in_flight_text_only = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("qwen3-14b".to_owned()),
        in_flight_agent_count: 1,
        in_flight_prefill_tokens: 256,
        prefill_chunk_capacity: 2048,
        model_supports_vision: vision_map.clone(),
        model_supports_audio: audio_map.clone(),
        model_supports_speech_output: speech_out_map.clone(),
        requires_audio: true,
        requires_speech_output: true,
        ..Default::default()
    };
    let audio_plan = SmartTierScheduler::plan_initial_admission(
        &snapshot_in_flight_text_only,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        128,
    )
    .expect("audio + speech output admission");
    assert_eq!(audio_plan.initial_tier, Some(ModelTierSlot::Medium));
    assert_eq!(audio_plan.initial_model_id, "edge0-8b");
    assert!(!audio_plan.coalesced_into_active_prefill);

    // 2. Audio input + Vision input + Speech output while multimodal XLarge (`edge0-35b`) IS actively inferring:
    //    Reuses warm `edge0-35b` on GPU (`coalesced_into_active_prefill == true`)!
    let snapshot_in_flight_omni = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-35b".to_owned()),
        in_flight_agent_count: 1,
        in_flight_prefill_tokens: 256,
        prefill_chunk_capacity: 2048,
        model_supports_vision: vision_map,
        model_supports_audio: audio_map,
        model_supports_speech_output: speech_out_map,
        requires_vision: true,
        requires_audio: true,
        requires_speech_output: true,
        ..Default::default()
    };
    let omni_plan = SmartTierScheduler::plan_initial_admission(
        &snapshot_in_flight_omni,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        128,
    )
    .expect("omni active reuse admission");
    assert_eq!(omni_plan.initial_tier, Some(ModelTierSlot::XLarge));
    assert_eq!(omni_plan.initial_model_id, "edge0-35b");
    assert!(omni_plan.coalesced_into_active_prefill);

    // 3. Image generation output (`requires_image_output == true`):
    //    Skips local text/vision-input models and cascades to `SmallCloud` (`google/gemini-3.8-flash`)!
    let snapshot_image_out = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        model_supports_image_output: image_out_map,
        requires_image_output: true,
        ..Default::default()
    };
    let img_out_plan = SmartTierScheduler::plan_initial_admission(
        &snapshot_image_out,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        128,
    )
    .expect("image output admission");
    assert_eq!(img_out_plan.initial_tier, Some(ModelTierSlot::SmallCloud));
    assert_eq!(img_out_plan.initial_model_id, "google/gemini-3.8-flash");
}

#[test]
fn test_quota_exhausted_cloud_models_are_skipped_by_scheduler() {
    let mut exhausted = BTreeSet::new();
    // Mark `gemini-3.8-flash` (bare provider ID for `google/gemini-3.8-flash` in `SmallCloud`) as quota-exhausted.
    exhausted.insert("gemini-3.8-flash".to_owned());

    let snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        quota_exhausted_models: exhausted,
        ..Default::default()
    };

    // 1. Under `Auto`, `available_higher_tiers` excludes `SmallCloud` (`google/gemini-3.8-flash`)
    //    while keeping `LargeCloud` (`anthropic/claude-sonnet-5-5`) and local higher tiers.
    let admission = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        128,
    )
    .expect("admission");
    assert_eq!(admission.initial_tier, Some(ModelTierSlot::Tiny));
    assert!(
        !admission
            .available_higher_tiers
            .iter()
            .any(|(slot, _)| *slot == ModelTierSlot::SmallCloud),
        "SmallCloud must be excluded when its model is quota-exhausted"
    );
    assert!(
        admission
            .available_higher_tiers
            .iter()
            .any(|(slot, _)| *slot == ModelTierSlot::LargeCloud),
        "Healthy LargeCloud must remain available"
    );

    // 2. If triage requests `SmallCloud` anyway, `finalize_execution_plan` automatically
    //    reroutes to the healthy `LargeCloud` tier (`anthropic/claude-sonnet-5-5`).
    let final_plan = SmartTierScheduler::finalize_execution_plan(
        &snapshot,
        &admission,
        Some(TriageDecision::RouteToTier {
            complexity: TaskComplexity::Moderate,
            target_tier: ModelTierSlot::SmallCloud,
            thinking_mode: RecommendedThinkingMode::Deep,
            reason: "needs cloud reasoning".to_owned(),
        }),
        1,
        128,
    );
    assert_eq!(final_plan.final_tier, Some(ModelTierSlot::LargeCloud));
    assert_eq!(final_plan.final_model_id, "anthropic/claude-sonnet-5-5");

    // 3. Under `ForceCloudDirect`, `plan_initial_admission` skips quota-exhausted `SmallCloud`
    //    and starts directly on `LargeCloud`.
    let direct_cloud = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::ForceCloudDirect,
        },
        128,
    )
    .expect("force cloud direct admission");
    assert_eq!(direct_cloud.initial_tier, Some(ModelTierSlot::LargeCloud));
    assert_eq!(direct_cloud.initial_model_id, "anthropic/claude-sonnet-5-5");
}

#[test]
fn test_orchestrator_subagent_planner_cost_residency_coalescing_and_warm_prefix_matrix() {
    use flm_agent::{RoutingReason, SubagentModelTier};

    // 1. Co-resident Small (149 tg tok/s) vs slow XLarge (9 tg tok/s) on 3 explore subagents:
    //    T_small_wave(3) << T_parent_reuse(3) -> chooses CoResidentSmall + elect_wave_prefix_leader!
    let fast_small_vs_slow_xlarge = OrchestratorSubagentWaveInput {
        mode: OrchestratorSubagentMode::Auto,
        requested_tier: SubagentModelTier::Compact,
        wave_size: 3,
        wave_appears_lightweight: true,
        parent_cached_prefix_tokens: 512,
        suffix_tokens_per_child: 96,
        expected_decode_tokens_per_child: 192,
        parent_throughput: SubagentThroughputEstimate::new(30.0, 9.0),
        small_model_id: Some("compact-fast-0.8b".to_owned()),
        small_tier: Some(ModelTierSlot::Tiny),
        small_throughput: Some(SubagentThroughputEstimate::new(500.0, 149.0)),
        small_can_co_reside_without_eviction: true,
        in_flight_agent_count: 0,
        remaining_prefill_tokens: 2048,
        coalesce_in_flight_prefill: true,
        ..OrchestratorSubagentWaveInput::default()
    };
    let dec_1 = OrchestratorSubagentPlanner::plan_wave(&fast_small_vs_slow_xlarge);
    assert_eq!(
        dec_1.chosen_target,
        OrchestratorTargetChoice::CoResidentSmall {
            model_id: "compact-fast-0.8b".to_owned(),
            tier: Some(ModelTierSlot::Tiny),
        }
    );
    assert_eq!(dec_1.reason, RoutingReason::CostModelFavourable);
    assert!(!dec_1.reuse_parent_prefill);
    assert!(dec_1.elect_wave_prefix_leader);
    assert!(
        dec_1.estimated_small_ms < dec_1.estimated_parent_ms,
        "expected T_small_wave ({}) < T_parent_reuse ({})",
        dec_1.estimated_small_ms,
        dec_1.estimated_parent_ms
    );

    // 2. Single-GPU !small_can_co_reside_without_eviction -> keeps active parent without evicting weights!
    let single_gpu_no_co_reside = OrchestratorSubagentWaveInput {
        small_can_co_reside_without_eviction: false,
        ..fast_small_vs_slow_xlarge.clone()
    };
    let dec_2 = OrchestratorSubagentPlanner::plan_wave(&single_gpu_no_co_reside);
    assert_eq!(
        dec_2.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert_eq!(dec_2.reason, RoutingReason::SwapNotWorthIt);
    assert!(dec_2.reuse_parent_prefill);
    assert!(!dec_2.elect_wave_prefix_leader);

    // 3. Concurrent in_flight_agent_count = 2 with coalesce_in_flight_prefill = true -> coalesces onto active model!
    let concurrent_in_flight = OrchestratorSubagentWaveInput {
        in_flight_agent_count: 2,
        coalesce_in_flight_prefill: true,
        remaining_prefill_tokens: 1536,
        ..fast_small_vs_slow_xlarge.clone()
    };
    let dec_3 = OrchestratorSubagentPlanner::plan_wave(&concurrent_in_flight);
    assert_eq!(
        dec_3.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert_eq!(dec_3.reason, RoutingReason::SwapNotWorthIt);
    assert!(dec_3.reuse_parent_prefill);
    assert!(!dec_3.elect_wave_prefix_leader);

    // 4. Large warm parent prefix (parent_cached_prefix_tokens = 3,000, short 24-token generation):
    //    Reusing parent's warm prefix beats cold-prefilling 3,000 tokens on Small!
    let warm_parent_prefix = OrchestratorSubagentWaveInput {
        mode: OrchestratorSubagentMode::Auto,
        requested_tier: SubagentModelTier::Compact,
        wave_size: 1,
        wave_appears_lightweight: true,
        parent_cached_prefix_tokens: 3_000,
        suffix_tokens_per_child: 48,
        expected_decode_tokens_per_child: 24,
        parent_throughput: SubagentThroughputEstimate::for_tier_slot(ModelTierSlot::Large),
        small_model_id: Some("compact-small-4b".to_owned()),
        small_tier: Some(ModelTierSlot::Small),
        small_throughput: Some(SubagentThroughputEstimate::for_tier_slot(
            ModelTierSlot::Small,
        )),
        small_can_co_reside_without_eviction: true,
        in_flight_agent_count: 0,
        remaining_prefill_tokens: 2048,
        coalesce_in_flight_prefill: true,
        ..OrchestratorSubagentWaveInput::default()
    };
    let dec_4 = OrchestratorSubagentPlanner::plan_wave(&warm_parent_prefix);
    assert_eq!(
        dec_4.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert_eq!(dec_4.reason, RoutingReason::SwapNotWorthIt);
    assert!(dec_4.reuse_parent_prefill);
    assert!(
        dec_4.estimated_parent_ms <= dec_4.estimated_small_ms,
        "warm parent ({}) must beat cold small ({})",
        dec_4.estimated_parent_ms,
        dec_4.estimated_small_ms
    );

    // 5. PreferSmallSubagents overrides warm-prefix hesitation when co-resident & idle,
    //    while ForceSharedPrefill always pins onto active parent!
    let prefer_small = OrchestratorSubagentPlanner::plan_wave(&OrchestratorSubagentWaveInput {
        mode: OrchestratorSubagentMode::PreferSmallSubagents,
        wave_size: 2,
        ..warm_parent_prefix
    });
    assert!(prefer_small.chosen_target.is_co_resident_small());
    assert!(prefer_small.elect_wave_prefix_leader);

    let force_shared = OrchestratorSubagentPlanner::plan_wave(&OrchestratorSubagentWaveInput {
        mode: OrchestratorSubagentMode::ForceSharedPrefill,
        ..fast_small_vs_slow_xlarge
    });
    assert_eq!(
        force_shared.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert!(force_shared.reuse_parent_prefill);
}

#[test]
fn test_snapshot_subagent_wave_and_registry_cached_prefix_inspection() {
    use flm_agent::SubagentModelTier;

    let mut reg = crate::session::SessionRegistry::default();
    assert_eq!(max_cached_prefix_tokens_in_registry(&mut reg), 0);

    let spec = flm_testkit::TinyModelSpec::default();
    let model_cfg = crate::ModelConfig::from_json_str(&spec.config_json_string())
        .expect("parse tiny model config");
    let mut sess_state = flm_engine::SessionState::from_config(&model_cfg);
    sess_state.token_history = (0..1_280_u32).collect();
    reg.insert_or_update(
        &crate::types::SessionId::new("conv_parent_warm"),
        sess_state,
        vec![0.0_f32; 16],
    );
    assert_eq!(max_cached_prefix_tokens_in_registry(&mut reg), 1_280);

    // Offline single-GPU snapshot (SmallCloud disabled by is_offline, Tiny not in co_resident_local_ids) -> keeps XLarge!
    let offline_single_gpu = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        active_local_model_id: Some("edge0-35b".to_owned()),
        is_offline: true,
        in_flight_agent_count: 0,
        ..SchedulerRuntimeSnapshot::default()
    };
    let empty_co_resident = BTreeSet::new();
    let offline_dec = SmartTierScheduler::plan_subagent_wave_for_snapshot(
        &offline_single_gpu,
        &empty_co_resident,
        SnapshotSubagentWaveParams {
            requested_tier: SubagentModelTier::Compact,
            wave_size: 3,
            ..SnapshotSubagentWaveParams::default()
        },
    );
    assert_eq!(
        offline_dec.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert!(offline_dec.reuse_parent_prefill);

    // Co-mounted Tiny in co_resident_local_ids -> selects Tiny with elect_wave_prefix_leader!
    let mut co_resident = BTreeSet::new();
    co_resident.insert("qwen3-0.6b".to_owned());
    let co_mounted_dec = SmartTierScheduler::plan_subagent_wave_for_snapshot(
        &offline_single_gpu,
        &co_resident,
        SnapshotSubagentWaveParams {
            requested_tier: SubagentModelTier::Default,
            wave_size: 3,
            wave_appears_lightweight: true,
            ..SnapshotSubagentWaveParams::default()
        },
    );
    assert_eq!(
        co_mounted_dec.chosen_target,
        OrchestratorTargetChoice::CoResidentSmall {
            model_id: "qwen3-0.6b".to_owned(),
            tier: Some(ModelTierSlot::Tiny),
        }
    );
    assert!(co_mounted_dec.elect_wave_prefix_leader);
}

#[test]
fn test_l194a_complexity_tier_calibration_matrix_and_cloud_boundary() {
    // 1. Full 5-tier local + cloud roster (idle, no active GPU free-prefill override)
    let full_snapshot = SchedulerRuntimeSnapshot {
        roster: sample_roster(),
        ..Default::default()
    };
    let full_admission = SmartTierScheduler::plan_initial_admission(
        &full_snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        128,
    )
    .expect("full admission");

    let run_route = |snap: &SchedulerRuntimeSnapshot,
                     adm: &InitialAdmissionPlan,
                     complexity: TaskComplexity,
                     target_tier: ModelTierSlot,
                     thinking_mode: RecommendedThinkingMode| {
        SmartTierScheduler::finalize_execution_plan(
            snap,
            adm,
            Some(TriageDecision::RouteToTier {
                complexity,
                target_tier,
                thinking_mode,
                reason: "calibration test".to_owned(),
            }),
            1,
            128,
        )
    };

    // Low / Light stays on Small
    let low_light = run_route(
        &full_snapshot,
        &full_admission,
        TaskComplexity::Low,
        ModelTierSlot::Small,
        RecommendedThinkingMode::Light,
    );
    assert_eq!(low_light.final_tier, Some(ModelTierSlot::Small));
    assert_eq!(low_light.final_model_id, "qwen3.5-4b");

    // Moderate + Light stays on Small; Moderate + Normal/Deep promotes to Medium
    let mod_light = run_route(
        &full_snapshot,
        &full_admission,
        TaskComplexity::Moderate,
        ModelTierSlot::Small,
        RecommendedThinkingMode::Light,
    );
    assert_eq!(mod_light.final_tier, Some(ModelTierSlot::Small));

    let mod_normal = run_route(
        &full_snapshot,
        &full_admission,
        TaskComplexity::Moderate,
        ModelTierSlot::Small,
        RecommendedThinkingMode::Normal,
    );
    assert_eq!(mod_normal.final_tier, Some(ModelTierSlot::Medium));
    assert_eq!(mod_normal.final_model_id, "edge0-8b");

    // High (non-deep) promotes Small -> Medium; High + Deep promotes Small -> Large
    let high_normal = run_route(
        &full_snapshot,
        &full_admission,
        TaskComplexity::High,
        ModelTierSlot::Small,
        RecommendedThinkingMode::Normal,
    );
    assert_eq!(high_normal.final_tier, Some(ModelTierSlot::Medium));

    let high_deep = run_route(
        &full_snapshot,
        &full_admission,
        TaskComplexity::High,
        ModelTierSlot::Small,
        RecommendedThinkingMode::Deep,
    );
    assert_eq!(high_deep.final_tier, Some(ModelTierSlot::Large));
    assert_eq!(high_deep.final_model_id, "qwen3-14b");

    // Frontier + Deep/Max promotes Small -> XLarge
    let frontier_deep = run_route(
        &full_snapshot,
        &full_admission,
        TaskComplexity::Frontier,
        ModelTierSlot::Small,
        RecommendedThinkingMode::Deep,
    );
    assert_eq!(frontier_deep.final_tier, Some(ModelTierSlot::XLarge));
    assert_eq!(frontier_deep.final_model_id, "edge0-35b");

    // 2. Constrained 2-tier mobile roster (Tiny + Small local, plus Cloud configured):
    //    NEVER promotes a local Small request to SmallCloud or LargeCloud!
    let constrained_snapshot = SchedulerRuntimeSnapshot {
        roster: ActiveTierRoster {
            tiny: Some("compact-router-0.8b".to_owned()),
            small: Some("compact-helper-2b".to_owned()),
            medium: None,
            large: None,
            xlarge: None,
            small_cloud: Some("cloud/fast".to_owned()),
            large_cloud: Some("cloud/frontier".to_owned()),
        },
        ..Default::default()
    };
    let constrained_admission = SmartTierScheduler::plan_initial_admission(
        &constrained_snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        64,
    )
    .expect("constrained admission");

    for (complexity, thinking) in [
        (TaskComplexity::Moderate, RecommendedThinkingMode::Normal),
        (TaskComplexity::High, RecommendedThinkingMode::Deep),
        (TaskComplexity::Frontier, RecommendedThinkingMode::Max),
    ] {
        let plan = run_route(
            &constrained_snapshot,
            &constrained_admission,
            complexity,
            ModelTierSlot::Small,
            thinking,
        );
        assert_eq!(
            plan.final_tier,
            Some(ModelTierSlot::Small),
            "constrained device must stay local on Small (never promote to cloud) for ({complexity:?}, {thinking:?})"
        );
        assert_eq!(plan.final_model_id, "compact-helper-2b");
    }

    // 3. Explicit cloud target stays cloud; explicit PinTier override is preserved untouched!
    let cloud_req = run_route(
        &constrained_snapshot,
        &constrained_admission,
        TaskComplexity::Frontier,
        ModelTierSlot::LargeCloud,
        RecommendedThinkingMode::Deep,
    );
    assert_eq!(cloud_req.final_tier, Some(ModelTierSlot::LargeCloud));
    assert_eq!(cloud_req.final_model_id, "cloud/frontier");

    let pinned_admission = SmartTierScheduler::plan_initial_admission(
        &full_snapshot,
        TurnRoutingDirective::PinTier {
            tier: ModelTierSlot::Small,
            thinking_override: Some(RecommendedThinkingMode::Deep),
        },
        64,
    )
    .expect("pinned admission");
    let pinned_plan =
        SmartTierScheduler::finalize_execution_plan(&full_snapshot, &pinned_admission, None, 0, 64);
    assert_eq!(pinned_plan.final_tier, Some(ModelTierSlot::Small));
    assert_eq!(pinned_plan.final_model_id, "qwen3.5-4b");
}
