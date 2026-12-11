// verification-level: V5
//! Acceptance tests for cross-token grace pin (`L100.A.4`).
//!
//! Asserts that:
//! 1. Under slot pressure, lookahead prefetch never evicts previous-token routed experts
//!    held under grace pin.
//! 2. The grace pin is released exactly when that layer's routing for the next token is consumed.
//! 3. `clear_pins` does not appear inside `end_token` in `crates/flm-stream/src/prefetch.rs`.
//! 4. Predicted expert sets form the deduplicated union of the previous-token routed set
//!    and the prerouter head prediction.
#![cfg(test)]

use std::{fs, sync::Arc};

use flm_common::{ExpertId, LayerIdx};
use flm_stream::{
    PrefetchCoordinator, Residency, ResidencyManager, SlotPool, StreamMode, StreamOptions,
    VulkanSlotPool,
};

const TEST_SLOT_CAPACITY: usize = 4;
const TEST_SLOT_BYTES: usize = 1024;
const NUM_TEST_LAYERS: usize = 4;
const EXPERTS_PER_LAYER: usize = 8;
const TEST_TOP_K: usize = 2;

fn create_test_coordinator(num_slots: usize) -> (PrefetchCoordinator, Arc<dyn SlotPool>) {
    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(num_slots, TEST_SLOT_BYTES)
            .expect("Host slot pool creation must succeed"),
    );
    let topology = [EXPERTS_PER_LAYER; NUM_TEST_LAYERS];
    let residency = ResidencyManager::new_with_topology(num_slots, &topology);
    let options = StreamOptions {
        slots: num_slots,
        prefetch_depth: 2,
        pin_predicted: true,
        ..Default::default()
    };
    let mut coord =
        PrefetchCoordinator::with_optional_io(residency, None, Arc::clone(&slot_pool), &options);
    coord.set_mode(StreamMode::Verify);
    coord
        .set_routing_top_k(TEST_TOP_K)
        .expect("Setting routing top_k must succeed");
    (coord, slot_pool)
}

#[test]
fn test_end_token_does_not_call_clear_pins() {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let prefetch_path = format!("{manifest_dir}/src/prefetch.rs");
    let content = fs::read_to_string(&prefetch_path)
        .unwrap_or_else(|err| panic!("Failed to read {prefetch_path}: {err}"));

    let end_token_start = content
        .find("pub fn end_token(")
        .expect("end_token method must exist in prefetch.rs");
    let remaining = &content[end_token_start..];
    let end_token_end = remaining
        .find("\n    }\n")
        .expect("Closing brace for end_token must exist");
    let end_token_body = &remaining[..end_token_end];

    assert!(
        !end_token_body.contains("clear_pins()"),
        "end_token must not call clear_pins() under L100.A.4 cross-token grace pin"
    );
}

#[test]
fn test_lookahead_under_slot_pressure_never_evicts_grace_pinned_previous_experts() {
    let (mut coord, _slot_pool) = create_test_coordinator(TEST_SLOT_CAPACITY);

    let layer0 = LayerIdx::new(0);
    let layer1 = LayerIdx::new(1);
    let layer2 = LayerIdx::new(2);

    let l0_routed = [ExpertId::new(0), ExpertId::new(1)];
    let l1_routed = [ExpertId::new(2), ExpertId::new(3)];

    // Token 1: Layer 0 and Layer 1 route experts, consuming all 4 slots.
    let slots_l0 = coord
        .resolve_layer_experts(layer0, &l0_routed)
        .expect("Layer 0 resolution must succeed");
    assert_eq!(slots_l0.len(), TEST_TOP_K);

    let slots_l1 = coord
        .resolve_layer_experts(layer1, &l1_routed)
        .expect("Layer 1 resolution must succeed");
    assert_eq!(slots_l1.len(), TEST_TOP_K);

    // Layer forward pass completion calls unpin_layer.
    coord.unpin_layer(layer0, &l0_routed);
    coord.unpin_layer(layer1, &l1_routed);

    // Assert: Grace pin preserves active routing pins in ResidencyManager.
    assert!(
        coord.residency().is_pinned(layer1, ExpertId::new(2)),
        "Layer 1 Expert 2 must remain grace-pinned after unpin_layer"
    );
    assert!(
        coord.residency().is_pinned(layer1, ExpertId::new(3)),
        "Layer 1 Expert 3 must remain grace-pinned after unpin_layer"
    );

    // Token 1 finishes.
    coord.end_token();

    // Assert: Across the token boundary, Layer 1 experts remain pinned!
    assert!(
        coord.residency().is_pinned(layer1, ExpertId::new(2)),
        "Layer 1 Expert 2 must remain pinned across token boundary"
    );
    assert!(
        coord.residency().is_pinned(layer1, ExpertId::new(3)),
        "Layer 1 Expert 3 must remain pinned across token boundary"
    );

    // Token 2 begins: lookahead for Layer 2 is issued under slot pressure.
    // All 4 slots are occupied by L0 (slots 0, 1) and L1 (slots 2, 3).
    let scheduled = coord
        .issue_layer_prefetch(layer2, &[ExpertId::new(4)])
        .expect("Lookahead issue must succeed or report slot bounds");

    // Whether scheduled or stopped by AllSlotsPinned, Layer 1's experts must NEVER be evicted!
    assert!(
        matches!(
            coord.residency().peek(layer1, ExpertId::new(2)),
            Residency::Resident(_)
        ),
        "Layer 1 Expert 2 must remain resident and never evicted by Layer 2 lookahead"
    );
    assert!(
        matches!(
            coord.residency().peek(layer1, ExpertId::new(3)),
            Residency::Resident(_)
        ),
        "Layer 1 Expert 3 must remain resident and never evicted by Layer 2 lookahead"
    );
    assert!(
        scheduled <= 1,
        "Scheduled lookahead cannot exceed slot limit"
    );
}

#[test]
fn test_grace_pin_released_when_layer_next_token_routing_consumed() {
    let (mut coord, _slot_pool) = create_test_coordinator(TEST_SLOT_CAPACITY);

    let layer1 = LayerIdx::new(1);
    let l1_token1 = [ExpertId::new(2), ExpertId::new(3)];

    // Token 1: Layer 1 routes [2, 3]
    coord
        .resolve_layer_experts(layer1, &l1_token1)
        .expect("Token 1 Layer 1 resolution must succeed");
    coord.unpin_layer(layer1, &l1_token1);
    coord.end_token();

    assert!(coord.residency().is_pinned(layer1, ExpertId::new(2)));
    assert!(coord.residency().is_pinned(layer1, ExpertId::new(3)));

    // Token 2: Layer 1 routes [2, 7] — Expert 3 is dropped, Expert 7 is newly routed.
    let l1_token2 = [ExpertId::new(2), ExpertId::new(7)];
    coord
        .resolve_layer_experts(layer1, &l1_token2)
        .expect("Token 2 Layer 1 resolution must succeed");

    // Assert: The grace pin on Expert 3 is RELEASED!
    assert!(
        !coord.residency().is_pinned(layer1, ExpertId::new(3)),
        "Grace pin on unrouted Expert 3 must be released when next-token routing is consumed"
    );
    // Expert 2 remains pinned (routed again).
    assert!(
        coord.residency().is_pinned(layer1, ExpertId::new(2)),
        "Retained Expert 2 must remain pinned"
    );
    // Expert 7 is now pinned.
    assert!(
        coord.residency().is_pinned(layer1, ExpertId::new(7)),
        "Newly routed Expert 7 must be pinned"
    );

    // Check recorded previous routed experts
    let recorded = coord.previous_routed_experts(layer1);
    assert_eq!(recorded, &[ExpertId::new(2), ExpertId::new(7)]);
}

#[test]
fn test_predicted_experts_union_with_previous_routing() {
    let (mut coord, _slot_pool) = create_test_coordinator(TEST_SLOT_CAPACITY);

    let layer1 = LayerIdx::new(1);
    let l1_routed = [ExpertId::new(2), ExpertId::new(4)];

    coord
        .resolve_layer_experts(layer1, &l1_routed)
        .expect("Layer 1 routing resolution must succeed");

    // Head predicts [4, 6] (overlap on 4, new 6).
    let head_predictions = [ExpertId::new(4), ExpertId::new(6)];
    let union_preds = coord.predicted_experts_with_grace_pin(layer1, &head_predictions);

    // Expected deduplicated union: previous [2, 4] ∪ head [4, 6] = [2, 4, 6]
    assert_eq!(
        union_preds,
        vec![ExpertId::new(2), ExpertId::new(4), ExpertId::new(6)],
        "Predicted experts must be the deduplicated union of previous routing and head prediction"
    );
}
