// verification-level: V5
//! Acceptance test for `L100.E.2`: Adaptive `prefetch_depth` from observed misses and free slots.
//!
//! Asserts both directions (raising on demand misses with free slots > reserve, lowering on unused evictions),
//! bounds `[MIN_PREFETCH_DEPTH, MAX_PREFETCH_DEPTH] = [1, 4]`, reserve `PREFETCH_SLOT_RESERVE = 8`,
//! and production wiring into `PrefetchCoordinator`.
#![cfg(test)]

use flm_stream::{
    PrefetchCoordinator, PrefetchDepthController, ResidencyManager, StreamOptions,
    prefetch_depth::{MAX_PREFETCH_DEPTH, MIN_PREFETCH_DEPTH, PREFETCH_SLOT_RESERVE},
};

#[test]
fn test_controller_initial_and_bounds() {
    let default_ctrl = PrefetchDepthController::new();
    assert_eq!(default_ctrl.current_depth(), MIN_PREFETCH_DEPTH);
    assert_eq!(default_ctrl.min_depth(), 1);
    assert_eq!(default_ctrl.max_depth(), 4);
    assert_eq!(default_ctrl.slot_reserve(), PREFETCH_SLOT_RESERVE);

    let underflow_ctrl = PrefetchDepthController::with_initial_depth(0);
    assert_eq!(underflow_ctrl.current_depth(), MIN_PREFETCH_DEPTH);

    let overflow_ctrl = PrefetchDepthController::with_initial_depth(999);
    assert_eq!(overflow_ctrl.current_depth(), MAX_PREFETCH_DEPTH);

    let mut custom = PrefetchDepthController::with_initial_depth(2);
    assert_eq!(custom.current_depth(), 2);
    custom.set_depth(10);
    assert_eq!(custom.current_depth(), MAX_PREFETCH_DEPTH);
    custom.set_depth(0);
    assert_eq!(custom.current_depth(), MIN_PREFETCH_DEPTH);
}

#[test]
fn test_controller_raises_depth_on_demand_miss_with_free_slots() {
    let mut ctrl = PrefetchDepthController::new();
    assert_eq!(ctrl.current_depth(), 1);

    // No misses -> depth unchanged
    let changed = ctrl.record_demand_misses(0, PREFETCH_SLOT_RESERVE + 10);
    assert!(!changed);
    assert_eq!(ctrl.current_depth(), 1);

    // Misses observed, but free slots <= reserve -> depth unchanged
    let changed = ctrl.record_demand_misses(2, PREFETCH_SLOT_RESERVE);
    assert!(!changed);
    assert_eq!(ctrl.current_depth(), 1);

    let changed = ctrl.record_demand_misses(2, PREFETCH_SLOT_RESERVE.saturating_sub(1));
    assert!(!changed);
    assert_eq!(ctrl.current_depth(), 1);

    // Misses observed and free slots > reserve -> raises depth to 2
    let changed = ctrl.record_demand_misses(1, PREFETCH_SLOT_RESERVE + 1);
    assert!(changed);
    assert_eq!(ctrl.current_depth(), 2);

    // Raises depth to 3
    let changed = ctrl.record_demand_misses(4, PREFETCH_SLOT_RESERVE + 5);
    assert!(changed);
    assert_eq!(ctrl.current_depth(), 3);

    // Raises depth to 4 (MAX_PREFETCH_DEPTH)
    let changed = ctrl.record_demand_misses(1, PREFETCH_SLOT_RESERVE + 2);
    assert!(changed);
    assert_eq!(ctrl.current_depth(), MAX_PREFETCH_DEPTH);

    // Beyond MAX_PREFETCH_DEPTH -> clamped, returns false
    let changed = ctrl.record_demand_misses(10, PREFETCH_SLOT_RESERVE + 20);
    assert!(!changed);
    assert_eq!(ctrl.current_depth(), MAX_PREFETCH_DEPTH);
}

#[test]
fn test_controller_lowers_depth_on_unused_evictions() {
    let mut ctrl = PrefetchDepthController::with_initial_depth(MAX_PREFETCH_DEPTH);
    assert_eq!(ctrl.current_depth(), 4);

    // Zero unused evictions -> depth unchanged
    let changed = ctrl.record_unused_evictions(0);
    assert!(!changed);
    assert_eq!(ctrl.current_depth(), 4);

    // Unused eviction observed -> lowers depth to 3
    let changed = ctrl.record_unused_evictions(1);
    assert!(changed);
    assert_eq!(ctrl.current_depth(), 3);

    // Lowers depth to 2
    let changed = ctrl.record_unused_evictions(3);
    assert!(changed);
    assert_eq!(ctrl.current_depth(), 2);

    // Lowers depth to 1 (MIN_PREFETCH_DEPTH)
    let changed = ctrl.record_unused_evictions(1);
    assert!(changed);
    assert_eq!(ctrl.current_depth(), MIN_PREFETCH_DEPTH);

    // Below MIN_PREFETCH_DEPTH -> clamped, returns false
    let changed = ctrl.record_unused_evictions(5);
    assert!(!changed);
    assert_eq!(ctrl.current_depth(), MIN_PREFETCH_DEPTH);
}

#[test]
fn test_controller_update_feedback_loop() {
    let mut ctrl = PrefetchDepthController::with_initial_depth(2);

    // Unused eviction takes precedence and reduces depth
    let depth = ctrl.update(2, 1, PREFETCH_SLOT_RESERVE + 10);
    assert_eq!(depth, 1);

    // Demand miss with plenty of free slots raises depth
    let depth = ctrl.update(1, 0, PREFETCH_SLOT_RESERVE + 10);
    assert_eq!(depth, 2);

    // Multiple demand misses raise depth to max
    ctrl.update(1, 0, PREFETCH_SLOT_RESERVE + 10);
    let depth = ctrl.update(1, 0, PREFETCH_SLOT_RESERVE + 10);
    assert_eq!(depth, MAX_PREFETCH_DEPTH);

    // Clamped at max
    let depth = ctrl.update(1, 0, PREFETCH_SLOT_RESERVE + 10);
    assert_eq!(depth, MAX_PREFETCH_DEPTH);
}

#[test]
fn test_prefetch_coordinator_wiring_and_production_matches() {
    // Verify production matches in prefetch.rs
    let prefetch_rs = include_str!("../src/prefetch.rs");
    let match_count = prefetch_rs
        .lines()
        .filter(|line| line.contains("PrefetchDepthController"))
        .count();
    assert!(
        match_count >= 1,
        "Expected >= 1 production matches for PrefetchDepthController in prefetch.rs, found {match_count}"
    );

    // Verify coordinator wiring
    let num_slots = 64;
    let residency = ResidencyManager::new(num_slots);
    let slot_pool: std::sync::Arc<dyn flm_stream::SlotPool> = std::sync::Arc::new(
        flm_stream::slots::VulkanSlotPool::new_host(num_slots, 1024)
            .expect("Host slot pool creation must succeed"),
    );
    let options = StreamOptions {
        prefetch_depth: 2,
        ..StreamOptions::default()
    };
    let mut coordinator =
        PrefetchCoordinator::with_optional_io(residency, None, slot_pool, &options);

    assert_eq!(coordinator.prefetch_depth(), 2);
    assert_eq!(coordinator.depth_controller().current_depth(), 2);

    coordinator.set_prefetch_depth(3);
    assert_eq!(coordinator.prefetch_depth(), 3);
    assert_eq!(coordinator.depth_controller().current_depth(), 3);

    // Test controller direct feedback mutation via mutable accessor
    let raised = coordinator
        .depth_controller_mut()
        .record_demand_misses(1, PREFETCH_SLOT_RESERVE + 5);
    assert!(raised);
    assert_eq!(coordinator.depth_controller().current_depth(), 4);
}
