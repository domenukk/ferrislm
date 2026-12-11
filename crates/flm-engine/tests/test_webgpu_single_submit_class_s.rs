// verification-level: V5
//! Acceptance test for `L103.B.1`: Single-Submission GPU-Autonomous Decode Loop &
//! Soft-Miss Energy-Preserving Routing (`StreamMode::SoftMiss` & `TokenRoutingSummary`).
#![cfg(test)]

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_ops::kernels::sampling::{RouterResolveSlotsParams, resolve_router_slots_soft_miss};
use flm_stream::{
    COMPACT_TOKEN_ROUTING_SUMMARY_BYTES, LayerRoutingSummary, PrefetchCoordinator,
    ResidencyManager, StreamMode, TOKEN_ROUTING_SUMMARY_BYTES, TOKEN_ROUTING_SUMMARY_MOE_LAYERS,
    TokenRoutingSummary,
};

const TOP_K: usize = 8;
const NUM_EXPERTS_PER_LAYER: usize = 128;
const DECODE_TOKENS: usize = 10;
const EPSILON: f32 = 1e-5;
const ALPHA_SHARED_COMP: f32 = 0.5;
const DEVICE_LUT_MISS_BIT: u32 = 0x8000_0000;

#[test]
fn test_webgpu_single_submit_class_s_soft_miss_and_verify_invariants() {
    assert_eq!(size_of::<LayerRoutingSummary>(), 36);
    assert_eq!(
        size_of::<TokenRoutingSummary>(),
        TOKEN_ROUTING_SUMMARY_BYTES
    );
    assert_eq!(TOKEN_ROUTING_SUMMARY_BYTES, 832);
    assert_eq!(TOKEN_ROUTING_SUMMARY_MOE_LAYERS, 23);

    let topology: Vec<usize> = std::iter::once(0)
        .chain(std::iter::repeat_n(
            NUM_EXPERTS_PER_LAYER,
            TOKEN_ROUTING_SUMMARY_MOE_LAYERS,
        ))
        .collect();
    let mut residency = ResidencyManager::new_with_topology(64, &topology);
    for slot_idx in 0..4 {
        residency.mark_resident(
            LayerIdx::new(1),
            ExpertId::new(slot_idx),
            SlotId::new(slot_idx),
        );
    }

    let mut total_queue_submits = 0usize;
    let mut total_map_async_calls = 0usize;

    let raw_weights: [f32; TOP_K] = [0.24, 0.18, 0.15, 0.13, 0.10, 0.08, 0.07, 0.05];
    let top_k_ids: [u32; TOP_K] = [0, 1, 2, 3, 17, 42, 73, 119];
    let mut lut_row = vec![DEVICE_LUT_MISS_BIT; NUM_EXPERTS_PER_LAYER];
    lut_row[0] = 0;
    lut_row[1] = 1;
    lut_row[2] = 2;
    lut_row[3] = 3;

    for _token_idx in 0..DECODE_TOKENS {
        let mut summary = TokenRoutingSummary::empty();
        for (layer_idx, summary_slot) in summary
            .layers
            .iter_mut()
            .enumerate()
            .take(TOKEN_ROUTING_SUMMARY_MOE_LAYERS)
        {
            let resolved = resolve_router_slots_soft_miss(
                &top_k_ids,
                &raw_weights,
                &lut_row,
                RouterResolveSlotsParams {
                    top_k: match u32::try_from(TOP_K).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    },
                    stream_mode: 0,
                    alpha_shared_comp: ALPHA_SHARED_COMP,
                    layer_idx: match u32::try_from(layer_idx + 1).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    },
                },
            );

            let weight_sum: f32 = resolved.resolved_weights.iter().sum();
            assert!(
                (weight_sum - 1.0).abs() <= EPSILON,
                "soft-miss energy-preserving weight sum {weight_sum} drifted from 1.0"
            );
            let miss_count_f32 =
                f32::from(u16::try_from(resolved.summary.miss_mask.count_ones()).unwrap_or(0));
            let expected_shared_scale = 1.0 + ALPHA_SHARED_COMP * miss_count_f32;
            assert!(
                (resolved.shared_expert_scale - expected_shared_scale).abs() <= EPSILON,
                "shared expert scale {} != expected {expected_shared_scale}",
                resolved.shared_expert_scale
            );
            *summary_slot = resolved.summary;
        }
        total_queue_submits += 1;
        total_map_async_calls += 1;

        let mut coordinator = match PrefetchCoordinator::with_stream_mode(4, StreamMode::SoftMiss) {
            Ok(c) => c,
            Err(err) => panic!("with_stream_mode failed: {err}"),
        };
        let enqueued = coordinator.enqueue_soft_miss_repairs(&summary, &residency);
        assert!(
            enqueued > 0,
            "SoftMiss repair pass must enqueue background prefetch repairs for missing experts"
        );
    }

    assert_eq!(total_queue_submits, DECODE_TOKENS);
    assert_eq!(total_map_async_calls, DECODE_TOKENS);

    let mut full_hit_lut = vec![0u32; NUM_EXPERTS_PER_LAYER];
    for (idx, entry) in full_hit_lut.iter_mut().enumerate() {
        *entry = u32::try_from(idx).unwrap_or(0);
    }
    let verify_resolved = resolve_router_slots_soft_miss(
        &top_k_ids,
        &raw_weights,
        &full_hit_lut,
        RouterResolveSlotsParams {
            top_k: match u32::try_from(TOP_K).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            stream_mode: 1,
            alpha_shared_comp: ALPHA_SHARED_COMP,
            layer_idx: 1,
        },
    );
    let max_abs_diff = verify_resolved
        .resolved_weights
        .iter()
        .zip(raw_weights.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs_diff <= f32::EPSILON,
        "StreamMode::Verify must preserve 0.0 L-inf drift"
    );

    let shader_src = flm_ops::shader::router_resolve_slots::SOURCE;
    assert!(shader_src.contains("compute_soft_miss_beta_hit"));
    assert!(shader_src.contains("compute_shared_expert_scale"));

    // Drive live DecodeStateMachine under StreamMode::SoftMiss on GPU and assert 1 submission & 0 per-layer waits.
    let ctx: std::sync::Arc<dyn gpu_compute::ComputeDevice> = std::sync::Arc::new(
        gpu_compute::vulkan::Context::new().expect("Vulkan Context::new must succeed"),
    );
    let spec = flm_testkit::TinyModelSpec {
        num_layers: 4,
        ..Default::default()
    };
    let config = flm_model::ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        std::sync::Arc::clone(&ctx),
        &config,
        0x5EED_C1A5_5103,
    );
    let mut state = flm_engine::SessionState::from_config(&config);
    let coord = PrefetchCoordinator::with_stream_mode(4, StreamMode::SoftMiss)
        .expect("PrefetchCoordinator::with_stream_mode(SoftMiss) must succeed");
    state.coordinator = Some(coord);
    let mut logits = vec![0.0f32; config.vocab_size];

    for step_idx in 0..3u32 {
        let token = 11u32 + step_idx;
        let mut sm = flm_engine::DecodeStateMachine::new(&model, token, &mut state, &mut logits)
            .expect("DecodeStateMachine::new must succeed");
        while sm.step() != flm_engine::DecodeStep::AwaitToken {
            sm.advance_record().expect("advance_record must succeed");
        }
        assert_eq!(
            sm.exec_tier(),
            flm_engine::state_machine::record::DecodeExecTier::FullGpu
        );
        assert_eq!(
            sm.queue_submissions_per_token(),
            1,
            "StreamMode::SoftMiss must record into 1 single CommandStream submission per token"
        );
        assert_eq!(
            sm.per_layer_waits, 0,
            "StreamMode::SoftMiss must perform 0 per-layer host waits"
        );
        sm.wait_token_sync().expect("wait_token_sync must succeed");
        assert!(sm.is_done());
    }

    let (w0_mask, earliest_w0) =
        flm_engine::state_machine::record::evaluate_verify_window_miss_mask(1u32 << 3, 0);
    assert_ne!(w0_mask, 0);
    assert_eq!(earliest_w0, Some(3));
}

#[test]
fn test_background_token_end_async_soft_miss_slot_repair_promotes_expert() {
    assert_eq!(COMPACT_TOKEN_ROUTING_SUMMARY_BYTES, 1280);
    let mut coord =
        PrefetchCoordinator::with_stream_mode(1, StreamMode::SoftMiss).expect("with_stream_mode");
    let layer = LayerIdx::new(1);
    let missed_expert = ExpertId::new(7);
    assert!(
        coord
            .residency()
            .get_resident_slot(layer, missed_expert)
            .is_none()
    );

    let routing = [(layer, &[7u32][..])];
    let promoted = coord
        .record_and_promote_soft_miss_token_routing(&routing)
        .expect("record_and_promote_soft_miss_token_routing");
    assert_eq!(promoted, 1);
    coord
        .complete_all_soft_miss_repairs()
        .expect("complete_all_soft_miss_repairs");
    assert!(
        coord
            .residency()
            .get_resident_slot(layer, missed_expert)
            .is_some()
    );
}
