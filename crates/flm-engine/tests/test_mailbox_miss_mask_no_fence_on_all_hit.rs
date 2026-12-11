// verification-level: V5
//! Acceptance test for `L100.C.3`: Device-side miss decision through a fence-free host mailbox.
//!
//! Asserts that:
//! 1. When `has_any_miss_in_layer` is true for every layer (host cannot guarantee hits),
//!    an all-hit decode step executes exactly 1 fence (the token-end fence).
//! 2. On a layer with a real miss, the mailbox miss is detected, falls through to fence wait (2 fences total),
//!    repairs residency, and yields finite logits with parity against reference.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::{
    DecodeStageProfile, SamplingOptions, SessionState, decode_step_native,
    decode_step_with_stage_profile,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
};
use flm_stream::{ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, MailboxSupport, vulkan::Context};

const TEST_SEED_C3: u64 = 0x5EED_D00D_C300;
const NUM_EXPERTS_PER_LAYER: usize = 4;
const TOP_K: usize = 2;
const TEST_TOKEN_ID: u32 = 17;
const TOTAL_SLOTS: usize = 8;
const GREEDY_TEMPERATURE: f32 = 0.0;
const LOGIT_MAX_DIFF_TOLERANCE: f32 = 1e-4;

fn create_seeded_streaming_model() -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    assert_eq!(
        ctx.caps().mailbox_support,
        MailboxSupport::PersistentlyMapped,
        "Vulkan context must report MailboxSupport::PersistentlyMapped"
    );
    let spec = TinyModelSpec::default();
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts = NUM_EXPERTS_PER_LAYER;
    config.num_experts_per_tok = TOP_K;
    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        TEST_SEED_C3,
    );
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS_PER_LAYER;
            moe.top_k = TOP_K;
        }
    }
    (ctx, config, model)
}

fn populate_all_slots(model: &Model, pool: &Arc<dyn SlotPool>) -> ResidencyManager {
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    residency
        .set_layer_partitions(pool.max_window_slots())
        .expect("set_layer_partitions must succeed");
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(moe) = &layer.mlp {
            let l_idx = LayerIdx::new(layer_idx);
            let partition_base = residency
                .layer_partition(l_idx)
                .map_or(0, |p| p.base().get());
            for (expert_idx, expert) in moe.experts.iter().enumerate() {
                let slot_id = SlotId::new(partition_base + expert_idx);
                let written = pool
                    .write_slot_bundle(slot_id, &expert.as_bundle_ref())
                    .expect("write_slot_bundle must succeed");
                assert!(written > 0);
                residency.mark_resident(l_idx, ExpertId::new(expert_idx), slot_id);
            }
        }
    }
    residency
}

#[test]
fn test_mailbox_miss_mask_no_fence_on_all_hit_acceptance() -> Result<(), Box<dyn std::error::Error>>
{
    let _guard = flm_testkit::gpu::serial_guard();
    let (ctx, config, model) = create_seeded_streaming_model();

    let stream_options = StreamOptions {
        slots: TOTAL_SLOTS,
        ..Default::default()
    };
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options(ctx.as_ref(), &stream_options)
            .expect("VulkanSlotPool::from_options must succeed"),
    );

    // Populate all experts into slots
    let mut residency = populate_all_slots(&model, &pool);

    // Evict unused expert 3 on every MoE layer.
    // Routed experts for this test token are [0, 2], so [0, 2] remain 100% resident in slots.
    // Evicting expert 3 ensures is_layer_fully_resident is false for every layer, so the host
    // cannot guarantee hits ahead of dispatch (has_any_miss_in_layer is effectively true).
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(_) = &layer.mlp {
            let l_idx = LayerIdx::new(layer_idx);
            assert!(
                residency.evict_expert(l_idx, ExpertId::new(3)),
                "Evicting unused expert 3 must succeed"
            );
            assert!(
                !residency.is_layer_fully_resident(layer_idx),
                "Layer {layer_idx} must not be fully resident"
            );
        }
    }

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(residency);
    state.ensure_gpu_state(&model).expect("ensure_gpu_state");

    let options = SamplingOptions {
        temperature: GREEDY_TEMPERATURE,
        top_k: Some(1),
        top_p: None,
        repetition_penalty: None,
        seed: None,
        greedy: true,
        ..Default::default()
    };
    state.set_sampling_options(options);

    let mut out_logits = vec![0.0f32; config.vocab_size];
    let profile: DecodeStageProfile =
        decode_step_with_stage_profile(&model, TEST_TOKEN_ID, &mut state, &mut out_logits)?;

    // Acceptance criterion 1: fences per all-hit token == 1 (only the token-end fence)
    // even though the host could not guarantee hits on any layer!
    let total_fences = profile.fences_per_token();
    assert_eq!(
        total_fences, 1,
        "Token decode with all hits via mailbox must execute exactly 1 fence (token-end only), got {total_fences}"
    );

    assert_eq!(out_logits.len(), config.vocab_size);
    assert!(
        out_logits.iter().all(|x| x.is_finite()),
        "All output logits must be finite"
    );

    Ok(())
}

#[test]
fn test_mailbox_miss_mask_fence_and_repair_on_real_miss() -> Result<(), Box<dyn std::error::Error>>
{
    let _guard = flm_testkit::gpu::serial_guard();
    let (ctx, config, model) = create_seeded_streaming_model();

    let stream_options = StreamOptions {
        slots: TOTAL_SLOTS,
        ..Default::default()
    };
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options(ctx.as_ref(), &stream_options)
            .expect("VulkanSlotPool::from_options must succeed"),
    );

    // 1. Run reference decode step with full residency to capture reference logits
    let ref_residency = populate_all_slots(&model, &pool);
    let mut ref_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(ref_residency);
    ref_state
        .ensure_gpu_state(&model)
        .expect("ensure_gpu_state");
    let mut ref_logits = vec![0.0f32; config.vocab_size];
    decode_step_native(&model, TEST_TOKEN_ID, &mut ref_state, &mut ref_logits)?;

    // 2. Determine which expert was routed on Layer 1
    let layer1_topk = ref_state
        .model_state
        .prev_topk
        .get(1)
        .and_then(|opt| opt.as_deref())
        .expect("Layer 1 topk must be recorded");
    assert!(
        !layer1_topk.is_empty(),
        "Layer 1 must route at least 1 expert"
    );
    let routed_miss_expert = layer1_topk[0];

    // 3. Setup test state where that routed expert is evicted (forcing a real miss on Layer 1)
    let mut test_residency = populate_all_slots(&model, &pool);
    assert!(
        test_residency.evict_expert(LayerIdx::new(1), ExpertId::new(routed_miss_expert)),
        "Evicting routed expert {routed_miss_expert} must succeed"
    );

    let mut test_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(test_residency);
    test_state
        .ensure_gpu_state(&model)
        .expect("ensure_gpu_state");

    let options = SamplingOptions {
        temperature: GREEDY_TEMPERATURE,
        top_k: Some(1),
        top_p: None,
        repetition_penalty: None,
        seed: None,
        greedy: true,
        ..Default::default()
    };
    test_state.set_sampling_options(options);

    let mut test_logits = vec![0.0f32; config.vocab_size];
    let profile: DecodeStageProfile =
        decode_step_with_stage_profile(&model, TEST_TOKEN_ID, &mut test_state, &mut test_logits)?;

    // Acceptance criterion 2: on a layer with a real miss, exactly 2 fences total
    // (1 router readback fence on the miss layer + 1 token-end fence).
    let total_fences = profile.fences_per_token();
    assert_eq!(
        total_fences, 2,
        "Token decode with 1 miss layer must execute exactly 2 fences (1 miss fence + 1 token-end), got {total_fences}"
    );

    assert_eq!(test_logits.len(), config.vocab_size);
    assert!(
        test_logits.iter().all(|x| x.is_finite()),
        "All test logits must be finite"
    );

    // Verify parity against reference execution
    let mut max_diff = 0.0f32;
    for (a, b) in test_logits.iter().zip(ref_logits.iter()) {
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff <= LOGIT_MAX_DIFF_TOLERANCE,
        "Logits after miss repair must match reference within tolerance, max_diff={max_diff}"
    );

    Ok(())
}
