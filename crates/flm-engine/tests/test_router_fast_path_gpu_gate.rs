// verification-level: V5
//! Integration test for `L97.B.1`: Drive `record_moe_router` fast path from the GPU `miss_mask`
//! (`router_masks_buf`) instead of CPU-side `has_any_miss_in_layer` / `is_layer_fully_resident` queries.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::{SessionState, decode_step_native};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
};
use flm_stream::{ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

const SEED_L97_B1: u64 = 0x5EED_D00D_97B1;
const TEST_TOKEN_ID: u32 = 17;

fn create_seeded_moe_model() -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    let spec = TinyModelSpec::default();
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts = 4;
    config.num_experts_per_tok = 2;
    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        SEED_L97_B1,
    );
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = 4;
            moe.top_k = 2;
        }
    }
    (ctx, config, model)
}

fn populate_all_slots(
    model: &Model,
    config: &ModelConfig,
    pool: &Arc<dyn SlotPool>,
) -> ResidencyManager {
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(model);
    let total_experts: usize = layer_counts.iter().sum();
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    residency
        .set_layer_partitions(pool.max_window_slots())
        .expect("set_layer_partitions must succeed");
    let mut populated_count = 0usize;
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
                populated_count += 1;
            }
        }
    }
    assert_eq!(populated_count, total_experts);
    assert_eq!(config.num_experts, 4);
    assert!(
        residency.is_fully_resident(),
        "Class R setup must start 100% resident across all layers"
    );
    residency
}

#[test]
fn test_router_fast_path_gpu_gate_zero_cpu_queries_and_repair_on_injected_miss()
-> flm_common::Result<()> {
    let (ctx, config, model) = create_seeded_moe_model();
    let stream_options = StreamOptions {
        slots: 8,
        ..Default::default()
    };
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options(ctx.as_ref(), &stream_options)
            .expect("VulkanSlotPool::from_options must succeed"),
    );

    // 1. Class R: 100% resident across all MoE layers.
    let residency_class_r = populate_all_slots(&model, &config, &pool);
    residency_class_r
        .device_lut()
        .reset_cpu_layer_residency_queries();

    let mut state_class_r = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(residency_class_r);
    flm_engine::decode::helpers::ensure_streaming_resources(&model, &mut state_class_r);
    if let Some(coord) = state_class_r.coordinator_mut() {
        coord.set_strategy(flm_stream::MoePrefetchStrategy::Disabled);
    }
    let mut logits_class_r = vec![0.0f32; config.vocab_size];

    decode_step_native(
        &model,
        TEST_TOKEN_ID,
        &mut state_class_r,
        &mut logits_class_r,
    )?;

    let class_r_lut = state_class_r
        .residency()
        .expect("Class R residency must remain attached")
        .device_lut();
    assert_eq!(
        class_r_lut.cpu_layer_residency_queries(),
        0,
        "Class R decode must issue 0 per-layer CPU residency queries"
    );
    let class_r_telemetry = state_class_r.decode_telemetry();
    assert_eq!(
        class_r_telemetry.per_layer_waits, 0,
        "Class R decode must have 0 per_layer_waits"
    );
    assert_eq!(
        class_r_telemetry.layer_miss_mask, 0,
        "Class R decode must have layer_miss_mask == 0"
    );
    assert!(
        logits_class_r.iter().all(|v| v.is_finite()),
        "Class R logits must all be finite"
    );

    // 2. Determine which top-k experts on Layer 1 were selected by the router vs unrouted.
    let mut probe_residency = populate_all_slots(&model, &config, &pool);
    assert!(probe_residency.evict_expert(LayerIdx::new(1), ExpertId::new(0)));
    let mut probe_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(probe_residency);
    flm_engine::decode::helpers::ensure_streaming_resources(&model, &mut probe_state);
    if let Some(coord) = probe_state.coordinator_mut() {
        coord.set_strategy(flm_stream::MoePrefetchStrategy::Disabled);
    }
    let mut probe_logits = vec![0.0f32; config.vocab_size];
    decode_step_native(&model, TEST_TOKEN_ID, &mut probe_state, &mut probe_logits)?;
    let routed_layer1 = probe_state
        .model_state
        .prev_topk
        .get(1)
        .and_then(Clone::clone)
        .expect("Layer 1 routed top-k must be recorded on streaming probe");
    assert!(
        !routed_layer1.is_empty(),
        "Layer 1 routed top-k slice must be non-empty"
    );
    let routed_expert = routed_layer1[0];
    let unrouted_expert = (0..config.num_experts)
        .find(|e| !routed_layer1.contains(e))
        .expect("Must have at least one unrouted expert when top_k < num_experts");

    // 3. Partially resident layer where routed top-k experts hit in GPU DeviceResidencyLut (`miss_mask == 0`):
    //    evict only the unrouted expert so `!is_fully_resident` while GPU `router_masks_buf` reports `miss_mask == 0`.
    let mut residency_partial_hit = populate_all_slots(&model, &config, &pool);
    assert!(
        residency_partial_hit.evict_expert(LayerIdx::new(1), ExpertId::new(unrouted_expert)),
        "Evicting unrouted expert must succeed"
    );
    assert!(
        !residency_partial_hit.is_fully_resident(),
        "Residency must no longer be globally 100% resident after eviction"
    );
    residency_partial_hit
        .device_lut()
        .reset_cpu_layer_residency_queries();

    let mut state_partial_hit = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(residency_partial_hit);
    flm_engine::decode::helpers::ensure_streaming_resources(&model, &mut state_partial_hit);
    if let Some(coord) = state_partial_hit.coordinator_mut() {
        coord.set_strategy(flm_stream::MoePrefetchStrategy::Disabled);
    }
    let mut logits_partial_hit = vec![0.0f32; config.vocab_size];

    decode_step_native(
        &model,
        TEST_TOKEN_ID,
        &mut state_partial_hit,
        &mut logits_partial_hit,
    )?;

    let partial_hit_lut = state_partial_hit
        .residency()
        .expect("partial-hit residency must remain attached")
        .device_lut();
    assert_eq!(
        partial_hit_lut.cpu_layer_residency_queries(),
        0,
        "GPU miss_mask == 0 fast path must issue 0 per-layer CPU residency queries"
    );
    let partial_hit_telemetry = state_partial_hit.decode_telemetry();
    assert_eq!(
        partial_hit_telemetry.per_layer_waits, 0,
        "GPU miss_mask == 0 fast path must complete with 0 repair waits"
    );
    assert_eq!(
        partial_hit_telemetry.layer_miss_mask, 0,
        "GPU miss_mask == 0 fast path must leave layer_miss_mask == 0"
    );
    assert_eq!(
        logits_partial_hit, logits_class_r,
        "GPU miss_mask == 0 fast path logits must match Class R bit-for-bit"
    );

    // 4. Injected miss on routed expert (`miss_mask != 0` in GPU `router_masks_buf`):
    //    must take the ReadbackRing / host repair path and restore exact parity.
    let mut residency_injected_miss = populate_all_slots(&model, &config, &pool);
    assert!(
        residency_injected_miss.evict_expert(LayerIdx::new(1), ExpertId::new(routed_expert)),
        "Evicting routed expert to inject miss must succeed"
    );
    residency_injected_miss
        .device_lut()
        .reset_cpu_layer_residency_queries();

    let mut state_injected_miss = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(residency_injected_miss);
    flm_engine::decode::helpers::ensure_streaming_resources(&model, &mut state_injected_miss);
    if let Some(coord) = state_injected_miss.coordinator_mut() {
        coord.set_strategy(flm_stream::MoePrefetchStrategy::Disabled);
    }
    let mut logits_injected_miss = vec![0.0f32; config.vocab_size];

    decode_step_native(
        &model,
        TEST_TOKEN_ID,
        &mut state_injected_miss,
        &mut logits_injected_miss,
    )?;

    let injected_miss_telemetry = state_injected_miss.decode_telemetry();
    assert!(
        injected_miss_telemetry.per_layer_waits > 0
            && (injected_miss_telemetry.layer_miss_mask & (1 << 1)) != 0,
        "Injected miss on Layer 1 must trigger the repair path via GPU miss_mask != 0 (waits={}, mask={:#b})",
        injected_miss_telemetry.per_layer_waits,
        injected_miss_telemetry.layer_miss_mask
    );
    for (i, (&inj, &class_r)) in logits_injected_miss
        .iter()
        .zip(logits_class_r.iter())
        .enumerate()
    {
        assert!(
            (inj - class_r).abs() <= 1e-6,
            "Repaired decode step after injected miss mismatch at index {i}: inj={inj}, class_r={class_r}, diff={}",
            (inj - class_r).abs()
        );
    }

    Ok(())
}
