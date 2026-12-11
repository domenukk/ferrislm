// verification-level: V5
//! Tests for prefetch coordinator and residency invariants.
#![cfg(test)]

use flm_stream::{
    ExpertId, LayerIdx, MoePrefetchStrategy, ResidencyManager, SlotId, predict_lookahead_gate_top_k,
};

#[test]
fn test_prefetch_strategy_roundtrip() {
    for strategy in [
        MoePrefetchStrategy::Disabled,
        MoePrefetchStrategy::LookaheadGate,
        MoePrefetchStrategy::AsyncEarlyGate,
    ] {
        let wire = strategy.as_str();
        let parsed: MoePrefetchStrategy = wire.parse().expect("canonical wire name must parse");
        assert_eq!(parsed, strategy);
        assert_eq!(strategy.to_string(), wire);
    }
}

#[test]
fn test_residency_o1_free_slot_index_invariants() {
    let mut mgr = ResidencyManager::new_with_topology(8, &[4, 4]);
    assert_eq!(mgr.free_slots().len(), 8);
    assert!(!mgr.is_fully_resident());
    for layer in 0..2 {
        for exp in 0..4 {
            mgr.mark_resident(
                LayerIdx::new(layer),
                ExpertId::new(exp),
                SlotId::new(layer * 4 + exp),
            );
        }
    }
    assert_eq!(mgr.free_slots().len(), 0);
    assert!(mgr.is_fully_resident());
    assert!(mgr.is_layer_fully_resident(0));
    assert!(mgr.is_layer_fully_resident(1));
    assert_eq!(mgr.evict_cold_experts(2, u32::MAX), 2);
    assert_eq!(mgr.free_slots().len(), 2);
    assert_eq!(mgr.free_count(), 2);
    assert!(!mgr.is_fully_resident());
}

#[test]
fn test_predict_lookahead_gate_top_k_stack_matches_heap() {
    let hidden = [1.0_f32, -2.0, 0.5, 3.0];
    let gate_weights = [
        0.1_f32, 0.2, 0.3, 0.4, 2.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, 0.0, 0.5, -0.5, 2.0, 1.0,
    ];
    let heap_top2 = predict_lookahead_gate_top_k(&hidden, &gate_weights, 4, 2)
        .expect("heap lookahead top-k prediction must succeed");
    assert_eq!(heap_top2, vec![ExpertId::new(3), ExpertId::new(1)]);
}
