// verification-level: V5
//! Integration tests for Windowed LBA-Ordered CSR Expert Streaming (§3.8 item 1)
//! and Segmented-LRU (`2Q`) Pareto Super-Expert Shield (§3.7 item 3).
#![cfg(test)]

use std::sync::Arc;

use flm_stream::{
    ExpertId, LayerIdx, PrefetchCoordinator, Priority, Residency, ResidencyManager, StreamOptions,
    VulkanSlotPool,
};

const PREFILL_TOKENS_M: usize = 128;
const SLOT_POOL_CAPACITY_S: usize = 32;
const NUM_EXPERTS_E: usize = 128;
const ROUTING_TOP_K: usize = 8;
const SLOT_BYTES: usize = 4096;
const SUPER_EXPERT_HITS: usize = 10;

#[test]
fn test_windowed_csr_prefill_zero_rereads_and_2q_super_expert_shield() {
    let layer = LayerIdx::new(0);
    let mut residency = ResidencyManager::new_with_topology(SLOT_POOL_CAPACITY_S, &[NUM_EXPERTS_E]);

    let super_experts: [usize; 8] = [0, 7, 19, 31, 47, 63, 95, 111];
    for &exp_idx in &super_experts {
        let expert = ExpertId::new(exp_idx);
        let ticket = residency
            .request_single(layer, expert, Priority::Normal)
            .expect("super-expert initial slot allocation must succeed")
            .expect("absent super-expert must issue ticket");
        residency.complete_ticket(ticket);
        for _ in 0..SUPER_EXPERT_HITS {
            let res = residency.lookup(layer, expert);
            assert!(matches!(res, Residency::Resident(_)));
        }
    }

    let probationary_initial: [usize; 4] = [2, 3, 4, 5];
    for &exp_idx in &probationary_initial {
        let expert = ExpertId::new(exp_idx);
        let ticket = residency
            .request_single(layer, expert, Priority::Normal)
            .expect("probationary initial slot allocation must succeed")
            .expect("absent probationary expert must issue ticket");
        residency.complete_ticket(ticket);
    }

    for &exp_idx in &super_experts {
        let slot = residency
            .get_resident_slot(layer, ExpertId::new(exp_idx))
            .expect("super-expert must be resident before prefill");
        assert!(
            residency.is_slot_protected_2q(slot.get(), 0, SLOT_POOL_CAPACITY_S),
            "super-expert {exp_idx} must belong to 2Q Protected Segment"
        );
    }

    let slot_pool = Arc::new(
        VulkanSlotPool::new_host(SLOT_POOL_CAPACITY_S, SLOT_BYTES)
            .expect("host slot pool allocation must succeed"),
    );
    let options = StreamOptions {
        slots: SLOT_POOL_CAPACITY_S,
        ..Default::default()
    };
    let mut coordinator =
        PrefetchCoordinator::with_optional_io(residency, None, slot_pool, &options);

    // Build an M = 128 token prefill chunk with top_k = 8 selections in scrambled order.
    let mut token_routed_experts = Vec::with_capacity(PREFILL_TOKENS_M * ROUTING_TOP_K);
    for t in 0..PREFILL_TOKENS_M {
        for r in 0..ROUTING_TOP_K {
            let scrambled = (t.wrapping_mul(37).wrapping_add(r.wrapping_mul(53))) % NUM_EXPERTS_E;
            token_routed_experts.push(ExpertId::new(scrambled));
        }
    }

    let plan = coordinator.plan_windowed_csr_expert_loads(layer, &token_routed_experts);

    // Window 0 must contain all active experts already resident at start of layer MoE pass.
    assert!(
        plan.resident_hits.len() >= super_experts.len(),
        "Window 0 resident_hits must include all resident super-experts"
    );
    for &exp_idx in &super_experts {
        assert!(
            plan.resident_hits.contains(&ExpertId::new(exp_idx)),
            "resident super-expert {exp_idx} must be dispatched in Window 0"
        );
    }

    let expected_window_cap = SLOT_POOL_CAPACITY_S.div_euclid(2);
    let mut prev_lba = None;
    for window in &plan.miss_windows {
        assert!(
            !window.is_empty() && window.len() <= expected_window_cap,
            "miss window size {} must be in 1..={expected_window_cap}",
            window.len()
        );
        for &expert in window {
            let lba = (layer.get(), expert.get());
            if let Some(prev) = prev_lba {
                assert!(
                    lba > prev,
                    "miss windows must be strictly monotonically LBA-ordered: {prev:?} -> {lba:?}"
                );
            }
            prev_lba = Some(lba);
        }
    }

    // Track per-expert loads across all miss windows to verify <= 1 load per active expert.
    let mut load_counts = vec![0usize; NUM_EXPERTS_E];
    for window in &plan.miss_windows {
        for &expert in window {
            assert!(
                matches!(
                    coordinator.residency().peek(layer, expert),
                    Residency::Absent
                ),
                "expert {} in miss window must not be resident prior to its window",
                expert.get()
            );
            load_counts[expert.get()] += 1;
        }
        let resolved = coordinator
            .resolve_layer_experts(layer, window)
            .expect("resolving miss window must succeed");
        assert_eq!(resolved.len(), window.len());
        coordinator.unpin_layer(layer, window);
    }

    // 1. Verify zero re-reads: every expert in the layer was loaded at most once.
    for (exp_id, &count) in load_counts.iter().enumerate() {
        assert!(
            count <= 1,
            "expert {exp_id} was loaded {count} times during prefill layer (expected <= 1)"
        );
    }

    // 2. Verify all 8 Pareto super-experts survived the entire 128-token prefill sweep.
    for &exp_idx in &super_experts {
        assert!(
            matches!(
                coordinator.residency().peek(layer, ExpertId::new(exp_idx)),
                Residency::Resident(_)
            ),
            "protected super-expert {exp_idx} was evicted during one-off prefill sweep"
        );
    }
}

#[test]
fn test_2q_protected_segment_50_percent_quota_cap() {
    let layer = LayerIdx::new(0);
    let mut residency = ResidencyManager::new_with_topology(SLOT_POOL_CAPACITY_S, &[NUM_EXPERTS_E]);

    // Populate all 32 slots with multi-hit experts so > 50% exceed the layer p80 threshold.
    for exp_idx in 0..SLOT_POOL_CAPACITY_S {
        let expert = ExpertId::new(exp_idx);
        let ticket = residency
            .request_single(layer, expert, Priority::Normal)
            .expect("slot allocation must succeed")
            .expect("ticket must be issued");
        residency.complete_ticket(ticket);
        for _ in 0..(exp_idx + 5) {
            let res = residency.lookup(layer, expert);
            assert!(matches!(res, Residency::Resident(_)));
        }
    }

    let protected_count = (0..SLOT_POOL_CAPACITY_S)
        .filter(|&slot_idx| residency.is_slot_protected_2q(slot_idx, 0, SLOT_POOL_CAPACITY_S))
        .count();
    let half_quota = SLOT_POOL_CAPACITY_S.div_euclid(2);
    assert_eq!(
        protected_count, half_quota,
        "Protected Segment must be capped at 50% of slot quota ({half_quota})",
    );
}
