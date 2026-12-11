// verification-level: V5
//! Acceptance tests for `L100.A.5`: predictions and boundary prefetch for headless layers 1..=7.
//!
//! Asserts that:
//! 1. Previous token's routed sets (`prev_topk`) for headless layers 1..=7 are staged as
//!    predictions at the token boundary.
//! 2. `trigger_prerouter_prefetch_all` issues lookahead tickets for layers 1..=7 that equal
//!    the experts routed at token `t` that are not yet resident.
//! 3. Experts from token `t` that are already resident are not double-ticketed.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::{SessionState, state_machine::drivers::build_seeded_random_model};
use flm_model::{ModelConfig, PREROUTER_START_LAYER};
use flm_safetensors::SafeTensors;
use flm_stream::{
    ExpertStore, IoPool, PrefetchCoordinator, Residency, ResidencyManager, SlotPool, StreamOptions,
    VulkanSlotPool,
};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

const TEST_NUM_LAYERS: usize = 24;
const TEST_EXPERTS_PER_LAYER: usize = 32;
const TEST_TOP_K: usize = 4;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_AMPLE_SLOTS: usize = 128;
const TEST_IO_THREADS: usize = 1;
const TEST_SEED: u64 = 0x5EED_A005;
const TEST_STEP: usize = 1;
const TEST_TOKEN_ID: u32 = 42;

fn synthetic_config() -> ModelConfig {
    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: TEST_EXPERTS_PER_LAYER,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny model config parses")
}

fn empty_expert_store() -> Arc<ExpertStore> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&2u64.to_le_bytes());
    raw.extend_from_slice(b"{}");
    let safetensors = SafeTensors::from_bytes(raw).expect("empty safetensors header parses");
    Arc::new(ExpertStore::new(Arc::new(safetensors)))
}

fn residency_with_topology(num_slots: usize) -> ResidencyManager {
    let mut counts = [TEST_EXPERTS_PER_LAYER; TEST_NUM_LAYERS];
    counts[0] = 0;
    ResidencyManager::new_with_topology(num_slots, &counts)
}

fn setup_session(ctx: &Arc<dyn ComputeDevice>, residency: ResidencyManager) -> SessionState {
    let options = StreamOptions {
        slots: TEST_AMPLE_SLOTS,
        ..StreamOptions::default()
    };
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::from_options(ctx.as_ref(), &options).expect("slot pool"));
    let io_pool = Arc::new(IoPool::new(
        empty_expert_store(),
        Arc::clone(&slot_pool),
        TEST_IO_THREADS,
    ));
    let mut coordinator = PrefetchCoordinator::new(residency, io_pool, slot_pool, &options);
    coordinator
        .set_routing_top_k(TEST_TOP_K)
        .expect("routing top_k within stack bound");

    SessionState::from_config(&synthetic_config()).with_coordinator(coordinator)
}

fn routed_indices_for_layer(layer: usize) -> Vec<u32> {
    (0..TEST_TOP_K)
        .map(|k| {
            u32::try_from((layer * TEST_TOP_K + k) % TEST_EXPERTS_PER_LAYER)
                .expect("expert index fits u32")
        })
        .collect()
}

fn routed_experts_for_layer(layer: usize) -> Vec<usize> {
    (0..TEST_TOP_K)
        .map(|k| (layer * TEST_TOP_K + k) % TEST_EXPERTS_PER_LAYER)
        .collect()
}

#[test]
fn test_headless_layers_stage_previous_routing_predictions() {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan context must succeed in test"));
    let config = synthetic_config();
    let model = build_seeded_random_model(Arc::clone(&ctx), &config, TEST_SEED);
    let residency = residency_with_topology(TEST_AMPLE_SLOTS);
    let mut state = setup_session(&ctx, residency);

    // Populate token t routing for headless layers 1..=PREROUTER_START_LAYER.
    for layer in 1..=PREROUTER_START_LAYER {
        state
            .model_state
            .record_layer_topk(layer, &routed_indices_for_layer(layer));
    }

    state.step = TEST_STEP;
    state.token_history.push(TEST_TOKEN_ID);

    state.stage_prerouter_at_token_boundary(&model);

    // Verify predictions were staged for each headless layer 1..=7.
    for layer in 1..=PREROUTER_START_LAYER {
        let expected = routed_experts_for_layer(layer);
        let predicted = state
            .predicted_experts_for_layer(layer)
            .expect("headless layer must have staged prediction from previous token");
        assert_eq!(
            predicted,
            expected.as_slice(),
            "predicted experts for layer {layer} must match previous token routing"
        );
    }
}

#[test]
fn test_headless_layers_prefetch_previous_routing_tickets() {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan context must succeed in test"));
    let config = synthetic_config();
    let model = build_seeded_random_model(Arc::clone(&ctx), &config, TEST_SEED);
    let mut residency = residency_with_topology(TEST_AMPLE_SLOTS);

    // Setup initial residency:
    // Layer 1: expert 0 is already resident in slot 0.
    let l1_experts = routed_experts_for_layer(1);
    let l1_resident_expert = l1_experts[0];
    residency.mark_resident(
        LayerIdx::new(1),
        ExpertId::new(l1_resident_expert),
        SlotId::new(0),
    );

    // Layer 2: experts 4 and 5 are already resident in slots 1 and 2.
    let l2_experts = routed_experts_for_layer(2);
    let l2_resident_0 = l2_experts[0];
    let l2_resident_1 = l2_experts[1];
    residency.mark_resident(
        LayerIdx::new(2),
        ExpertId::new(l2_resident_0),
        SlotId::new(1),
    );
    residency.mark_resident(
        LayerIdx::new(2),
        ExpertId::new(l2_resident_1),
        SlotId::new(2),
    );

    let mut state = setup_session(&ctx, residency);

    // Populate token t routing for headless layers 1..=PREROUTER_START_LAYER.
    for layer in 1..=PREROUTER_START_LAYER {
        state
            .model_state
            .record_layer_topk(layer, &routed_indices_for_layer(layer));
    }

    state.step = TEST_STEP;
    state.token_history.push(TEST_TOKEN_ID);

    // Token boundary: stage predictions and trigger boundary prefetch.
    state.stage_prerouter_at_token_boundary(&model);
    let tickets_issued = state
        .trigger_prerouter_prefetch_all()
        .expect("boundary prefetch must succeed");

    // Total expected absent experts:
    // Layer 1: TOP_K - 1 = 3 absent
    // Layer 2: TOP_K - 2 = 2 absent
    // Layers 3..=7 (5 layers): 5 * TOP_K = 20 absent
    // Total = 3 + 2 + 20 = 25 absent experts.
    let expected_tickets = (TEST_TOP_K - 1) + (TEST_TOP_K - 2) + 5 * TEST_TOP_K;
    assert_eq!(
        tickets_issued, expected_tickets,
        "tickets issued must equal total absent experts across headless layers"
    );

    let coord = state.coordinator.as_ref().expect("coordinator exists");
    let current_residency = coord.residency();

    // Layer 1 checks:
    assert!(
        matches!(
            current_residency.peek(LayerIdx::new(1), ExpertId::new(l1_resident_expert)),
            Residency::Resident(_)
        ),
        "pre-existing resident expert in layer 1 must remain resident"
    );
    for &absent_exp in &l1_experts[1..] {
        assert!(
            matches!(
                current_residency.peek(LayerIdx::new(1), ExpertId::new(absent_exp)),
                Residency::Loading(_)
            ),
            "absent expert {absent_exp} in layer 1 must receive lookahead ticket (Loading)"
        );
    }

    // Layer 2 checks:
    assert!(
        matches!(
            current_residency.peek(LayerIdx::new(2), ExpertId::new(l2_resident_0)),
            Residency::Resident(_)
        ),
        "pre-existing resident expert {l2_resident_0} in layer 2 must remain resident"
    );
    assert!(
        matches!(
            current_residency.peek(LayerIdx::new(2), ExpertId::new(l2_resident_1)),
            Residency::Resident(_)
        ),
        "pre-existing resident expert {l2_resident_1} in layer 2 must remain resident"
    );
    for &absent_exp in &l2_experts[2..] {
        assert!(
            matches!(
                current_residency.peek(LayerIdx::new(2), ExpertId::new(absent_exp)),
                Residency::Loading(_)
            ),
            "absent expert {absent_exp} in layer 2 must receive lookahead ticket (Loading)"
        );
    }

    // Layers 3..=PREROUTER_START_LAYER checks:
    for layer in 3..=PREROUTER_START_LAYER {
        for &exp in &routed_experts_for_layer(layer) {
            assert!(
                matches!(
                    current_residency.peek(LayerIdx::new(layer), ExpertId::new(exp)),
                    Residency::Loading(_)
                ),
                "absent expert {exp} in layer {layer} must receive lookahead ticket (Loading)"
            );
        }
    }
}
