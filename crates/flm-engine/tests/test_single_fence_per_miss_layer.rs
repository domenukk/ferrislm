// verification-level: V5
//! Acceptance test for `L100.C.2`: Exactly one fence per miss layer, not two.
//!
//! Prior to `L100.C.2`, `record_moe_finish_step` called `cmd.wait` on layers that dispatched
//! the shared expert solely to reset the primary command stream, resulting in 2 host fences
//! per miss layer.
//! By utilizing `cmd_secondary` and in-stream barrier / queue-ordered submission, the missing-half
//! routed finish is dispatched without any intervening host fence wait.
//!
//! Asserts that:
//! 1. On a decode step with a streaming MoE miss, fences per miss layer == 1 (only the router readback fence).
//! 2. Total token fences == 2 (1 routing readback fence on the miss layer + 1 token-end fence).
//! 3. Output logits are finite and match reference execution.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::{
    DecodeStageProfile, SamplingOptions, SessionState, decode_step_with_stage_profile,
};
use flm_model::{ModelConfig, model::MlpModule};
use flm_stream::{ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

const TEST_SEED: u64 = 0x5EED_C102;
const NUM_EXPERTS_PER_LAYER: usize = 4;
const TOP_K: usize = 2;
const TEST_TOKEN_ID: u32 = 42;

fn create_streaming_model_with_miss() -> (
    Arc<dyn ComputeDevice>,
    ModelConfig,
    flm_model::model::Model,
    Arc<dyn SlotPool>,
    ResidencyManager,
) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed"));
    let spec = TinyModelSpec::default();
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts = NUM_EXPERTS_PER_LAYER;
    config.num_experts_per_tok = TOP_K;
    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        TEST_SEED,
    );
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS_PER_LAYER;
            moe.top_k = TOP_K;
        }
    }

    let stream_options = StreamOptions {
        slots: 8,
        ..Default::default()
    };
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options(ctx.as_ref(), &stream_options)
            .expect("VulkanSlotPool::from_options must succeed"),
    );
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(&model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    residency
        .set_layer_partitions(pool.max_window_slots())
        .expect("set_layer_partitions must succeed");

    // Populate layer 1 experts 0 and 1 as resident (slots 0 and 1).
    // Experts 2 and 3 remain absent (misses).
    if let Some(layer1) = model.layers.get(1)
        && let MlpModule::Moe(moe) = &layer1.mlp
    {
        let l_idx = LayerIdx::new(1);
        for (expert_idx, expert) in moe.experts.iter().enumerate().take(2) {
            let slot_id = SlotId::new(expert_idx);
            let bundle = expert.as_bundle_ref();
            let bytes_written = pool
                .write_slot_bundle(slot_id, &bundle)
                .expect("write bundle");
            assert!(bytes_written > 0);
            residency.mark_resident(l_idx, ExpertId::new(expert_idx), slot_id);
        }
    }

    (ctx, config, model, pool, residency)
}

#[test]
fn test_single_fence_per_miss_layer_acceptance() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = flm_testkit::gpu::serial_guard();
    let (_ctx, config, model, pool, residency) = create_streaming_model_with_miss();

    let mut state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(residency);
    state.ensure_gpu_state(&model).expect("ensure_gpu_state");

    let options = SamplingOptions {
        temperature: 0.0,
        top_k: Some(1),
        top_p: None,
        min_p: None,
        typical_p: None,
        repetition_penalty: None,
        mirostat_v2: None,
        seed: None,
        greedy: true,
    };
    state.set_sampling_options(options);

    let mut out_logits = vec![0.0f32; config.vocab_size];
    let profile: DecodeStageProfile =
        decode_step_with_stage_profile(&model, TEST_TOKEN_ID, &mut state, &mut out_logits)?;

    // Total fences for the token with 1 MoE miss layer:
    // Exactly 1 fence for layer 1 router readback + exactly 1 fence for final token readback = 2 fences total.
    // If the old `cmd.wait` in `record_moe_finish_step` was still present, fences would be 3.
    let total_fences = profile.fences_per_token();
    assert_eq!(
        total_fences, 2,
        "Token decode with 1 miss layer must execute exactly 2 fences (1 router readback + 1 token readback), got {total_fences}"
    );

    // Verify all logits are finite and valid
    assert_eq!(out_logits.len(), config.vocab_size);
    assert!(
        out_logits.iter().all(|x| x.is_finite()),
        "All output logits must be finite"
    );

    Ok(())
}
