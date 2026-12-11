// verification-level: V5
//! Integration tests for Online Expected-Value (`EV(N)`) `SpeculativeDepthController` (`Track L106.E.1`).
//!
//! Verifies all 4 criteria from `TODO.md` line 459:
//! 1. Injecting a `10x` stall spike (`500 ms` on a `50 ms` baseline) shifts `cost_ms` by `<= 7.5%` and does not flip `selected_depth()`.
//! 2. Batch-shape transition rounds (`round_drafts != prev_drafts`) do not mutate `CostModel`.
//! 3. High-entropy / high-MoE-fanout rounds (`p_1 = 0.15`, `cost(1) = 2.5 * cost(0)`) park speculation at `N = 0` within `<= 10` steps, and rejected draft positions `j > a` (`SlotPinClass::SpeculativeTransient`) do not evict or pollute Hot-expert LRU entries.
//! 4. Exponential backoff probing (`4 -> 8 -> ... -> 512`) automatically re-engages `N = 3..4` when `p_i` recovers to `0.90`.
#![cfg(test)]

use flm_engine::{SlotPinClass, SpeculativeDepthController, compute_class_s_max_depth};

#[test]
fn test_outlier_stall_spike_clamped_within_7_5_percent_and_preserves_selection() {
    let mut ctrl = SpeculativeDepthController::new(4);

    // Seed baseline costs for depths 0..=4 where N=4 is optimal:
    // cost(0) = 38.0 ms, cost(1) = 41.0 ms, cost(2) = 44.0 ms, cost(3) = 47.0 ms, cost(4) = 50.0 ms
    ctrl.cost_model_mut().seed_depth_cost(0, 38.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(1, 41.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(2, 44.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(3, 47.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(4, 50.0, 0.0);
    ctrl.cost_model_mut().set_prev_drafts(Some(4));

    // Seed high acceptance rate (p_i = 0.90) across positions 0..4 with >= 10 samples
    ctrl.acceptance_model_mut().seed_all(0.90, 12);
    let initial_selected = ctrl.refresh_selection();
    assert_eq!(
        initial_selected, 4,
        "Baseline high-acceptance curve must select depth N = 4"
    );

    let baseline_cost_4 = ctrl
        .cost_model()
        .cost_ms(4)
        .expect("depth 4 cost must be seeded");
    assert!((baseline_cost_4 - 50.0).abs() < 1e-9);

    // Inject a 10x stall spike (500.0 ms on a 50.0 ms baseline) at same depth N = 4
    let updated = ctrl.record_round(4, 4, 500.0, 0.0);
    assert!(updated, "Same-depth round (4 == 4) must update CostModel");

    let spiked_cost_4 = ctrl
        .cost_model()
        .cost_ms(4)
        .expect("depth 4 cost after spike");
    let relative_shift = (spiked_cost_4 - baseline_cost_4) / baseline_cost_4;

    // alpha = 0.30, cost_clamp_fraction = 0.25 => max shift is 0.30 * 0.25 = 0.075 (7.5%, i.e. 53.75 ms)
    assert!(
        relative_shift <= 0.075 + 1e-9,
        "10x stall spike (500 ms on 50 ms) shifted cost_ms by {:.4}%, exceeding 7.5%",
        relative_shift * 100.0
    );
    assert!(
        (spiked_cost_4 - 53.75).abs() < 1e-6,
        "Expected clamped cost 53.75 ms, got {spiked_cost_4}"
    );
    assert_eq!(
        ctrl.selected_depth(),
        initial_selected,
        "10x single-round stall spike must NOT flip selected_depth()"
    );
}

#[test]
fn test_batch_shape_transition_rounds_do_not_mutate_cost_model() {
    let mut ctrl = SpeculativeDepthController::new(4);
    ctrl.cost_model_mut().seed_depth_cost(0, 20.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(1, 24.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(2, 28.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(3, 32.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(4, 36.0, 0.0);
    ctrl.cost_model_mut().set_prev_drafts(Some(2));

    let before_costs: Vec<f64> = (0..=4)
        .map(|n| ctrl.cost_model().cost_ms(n).expect("seeded cost"))
        .collect();
    let before_samples: Vec<u64> = (0..=4).map(|n| ctrl.cost_model().sample_count(n)).collect();

    // Feed alternating batch-shape transition rounds where round_drafts != prev_drafts:
    // prev=2 -> 4 -> 1 -> 3 -> 0 -> 4
    for &transition_depth in &[4usize, 1, 3, 0, 4] {
        let mutated = ctrl
            .cost_model_mut()
            .record_round(transition_depth, 999.0, 444.0);
        assert!(
            !mutated,
            "Transition round to depth {transition_depth} must be gated by round_drafts == prev_drafts"
        );
    }

    let after_costs: Vec<f64> = (0..=4)
        .map(|n| ctrl.cost_model().cost_ms(n).expect("seeded cost"))
        .collect();
    let after_samples: Vec<u64> = (0..=4).map(|n| ctrl.cost_model().sample_count(n)).collect();

    assert_eq!(
        before_costs, after_costs,
        "Batch-shape transition rounds (round_drafts != prev_drafts) must not mutate CostModel costs"
    );
    assert_eq!(
        before_samples, after_samples,
        "Batch-shape transition rounds must not increment CostModel sample counts"
    );
}

#[test]
fn test_high_entropy_and_class_s_moe_fanout_parks_at_zero_and_quarantines_rejected_slots() {
    // Bound Class S transient slots: 32 free slots / 8 top_k_per_token - 1 = 3 max depth
    assert_eq!(compute_class_s_max_depth(4, 32, 8), 3);

    let mut ctrl = SpeculativeDepthController::new(4).with_class_s_quarantine(32, 8, 4);
    assert_eq!(ctrl.class_s_max_depth(), 3);

    // Seed Hot-expert LRU with 4 warm experts (capacity = 4)
    for expert_id in 0..4u16 {
        ctrl.quarantine_mut().promote_to_hot_lru(0, expert_id);
    }
    let initial_hot_lru: Vec<(u16, u16)> = ctrl
        .quarantine()
        .hot_lru_entries()
        .iter()
        .map(|&(l, e, _)| (l, e))
        .collect();
    assert_eq!(initial_hot_lru.len(), 4);

    // Initially start in a profitable speculative state at depth 3:
    // cost(0) = 20.0 ms, cost(1) = 23.0 ms, cost(2) = 26.0 ms, cost(3) = 29.0 ms, p_i = 0.85
    ctrl.cost_model_mut().seed_depth_cost(0, 20.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(1, 23.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(2, 26.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(3, 29.0, 0.0);
    ctrl.acceptance_model_mut().seed_all(0.85, 12);
    assert_eq!(ctrl.refresh_selection(), 3);

    // Now transition to high-entropy / high-MoE-fanout Class S regime:
    // p_1 = 0.15, cost(1) = 2.5 * cost(0) = 50.0 ms (20.0 ms compute + 30.0 ms unclamped Class S cold SSD DMA)
    ctrl.cost_model_mut().set_prev_drafts(Some(1));
    let mut parked_step: Option<usize> = None;

    for step in 1..=10 {
        // Stage cold experts for draft positions j = 1, 2, 3
        let pin_1 = ctrl.quarantine_mut().stage_cold_expert(1, 0, 101);
        let pin_2 = ctrl.quarantine_mut().stage_cold_expert(2, 0, 102);
        let pin_3 = ctrl.quarantine_mut().stage_cold_expert(3, 0, 103);
        assert_eq!(pin_1, SlotPinClass::SpeculativeTransient);
        assert_eq!(pin_2, SlotPinClass::SpeculativeTransient);
        assert_eq!(pin_3, SlotPinClass::SpeculativeTransient);

        // Record round with p_1 = 0.15 (0 accepted drafts) and cost(1) = 2.5 * cost(0) = 50.0 ms (20.0 + 30.0 cold SSD DMA)
        ctrl.cost_model_mut().set_prev_drafts(Some(1));
        ctrl.acceptance_model_mut()
            .record_conditional_probabilities(&[0.15, 0.15, 0.15]);
        let _updated = ctrl.record_round(1, 0, 20.0, 30.0);

        if ctrl.selected_depth() == 0 && parked_step.is_none() {
            parked_step = Some(step);
        }
    }

    let steps_to_park = parked_step.expect("Controller must park at N = 0 within <= 10 steps");
    assert!(
        steps_to_park <= 10,
        "Expected auto-park at N = 0 within <= 10 steps, parked at step {steps_to_park}"
    );
    assert_eq!(ctrl.selected_depth(), 0);
    assert_eq!(
        ctrl.next_depth(),
        0,
        "Parked controller must select N = 0 (plain 1-token decode)"
    );

    // Verify rejected draft positions j > a (101, 102, 103) were quarantined and reclaimed with lru_generation == 0
    // and did NOT evict or pollute any of the 4 Hot-expert LRU entries (0..4)
    let after_hot_lru: Vec<(u16, u16)> = ctrl
        .quarantine()
        .hot_lru_entries()
        .iter()
        .map(|&(l, e, _)| (l, e))
        .collect();
    assert_eq!(
        initial_hot_lru, after_hot_lru,
        "Rejected draft positions j > a must never evict or pollute Hot-expert LRU entries"
    );
    assert!(!ctrl.quarantine().is_in_hot_lru(0, 101));
    assert!(!ctrl.quarantine().is_in_hot_lru(0, 102));
    assert!(!ctrl.quarantine().is_in_hot_lru(0, 103));
    assert!(
        ctrl.quarantine()
            .reclaimed_rejected_entries()
            .iter()
            .all(|entry| entry.lru_generation == 0
                && entry.pin_class == SlotPinClass::SpeculativeTransient),
        "All reclaimed rejected entries must stay at lru_generation == 0"
    );
}

#[test]
fn test_exponential_backoff_probing_and_automatic_reengagement_to_depth_3_4() {
    let mut ctrl = SpeculativeDepthController::new(4);

    // Seed baseline where N = 0 is currently optimal (p_i = 0.15, cost(0) = 20 ms, cost(1..=4) = 50 ms)
    ctrl.cost_model_mut().seed_depth_cost(0, 20.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(1, 20.0, 30.0);
    ctrl.cost_model_mut().seed_depth_cost(2, 24.0, 35.0);
    ctrl.cost_model_mut().seed_depth_cost(3, 28.0, 40.0);
    ctrl.cost_model_mut().seed_depth_cost(4, 32.0, 45.0);
    ctrl.acceptance_model_mut().seed_all(0.15, 15);
    assert_eq!(ctrl.refresh_selection(), 0);

    // Run while p_i remains low (0.15): verify probe_interval doubles 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256 -> 512
    let expected_backoff = [4u64, 8, 16, 32, 64, 128, 256, 512];
    for &expected_interval in &expected_backoff {
        assert_eq!(ctrl.probe_interval(), expected_interval);
        let mut probed = false;
        for _ in 0..expected_interval {
            let d = ctrl.next_depth();
            if d == 1 {
                probed = true;
                // Probe at N = 1 fails while acceptance is still low
                ctrl.cost_model_mut().set_prev_drafts(Some(1));
                ctrl.record_round(1, 0, 20.0, 30.0);
            }
        }
        assert!(
            probed,
            "Controller must fire a probe at N = 1 after {expected_interval} rounds"
        );
    }
    assert_eq!(ctrl.probe_interval(), 512, "Probe interval must cap at 512");
    assert_eq!(ctrl.probe_intervals_observed(), &expected_backoff);

    // Now acceptance recovers to p_i = 0.90 and Class S MoE expert cache is warm (cold_ssd_dma_ms = 0.0):
    // cost(0) = 20 ms, cost(1) = 22 ms, cost(2) = 24 ms, cost(3) = 26 ms, cost(4) = 28 ms
    ctrl.cost_model_mut().seed_depth_cost(0, 20.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(1, 22.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(2, 24.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(3, 26.0, 0.0);
    ctrl.cost_model_mut().seed_depth_cost(4, 28.0, 0.0);

    // Advance until the 512-step probe fires, then simulate recovered p_i = 0.90 rounds
    let mut reengaged_depth = 0usize;
    for _ in 0..560 {
        let d = ctrl.next_depth();
        if d > 0 {
            ctrl.cost_model_mut().set_prev_drafts(Some(d));
            ctrl.acceptance_model_mut()
                .record_conditional_probabilities(&[0.90, 0.90, 0.90, 0.90]);
            let d_u32 = u32::try_from(d).unwrap_or(0);
            let cost_d = 20.0 + 2.0 * f64::from(d_u32);
            ctrl.record_round(d, d, cost_d, 0.0);
        }
        if ctrl.selected_depth() >= 3 {
            reengaged_depth = ctrl.selected_depth();
            break;
        }
    }

    assert!(
        (3..=4).contains(&reengaged_depth),
        "Controller must automatically re-engage N = 3..4 when p_i recovers to 0.90 (got N = {reengaged_depth})"
    );
    assert_eq!(
        ctrl.probe_interval(),
        4,
        "Selection change must reset probe_interval back to base = 4"
    );
}
