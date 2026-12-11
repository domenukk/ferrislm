// verification-level: V5
//! Tests for `ResidencyManager` LRU caching, pinning, and metrics.
#![cfg(test)]

use flm_common::{ExpertId, LayerIdx};
use flm_stream::residency::{Priority, Residency, ResidencyManager};

#[test]
fn test_residency_lru_and_pinning() {
    let mut manager = ResidencyManager::new(3);
    assert_eq!(manager.num_slots(), 3);

    // Initially all 3 slots are empty
    let e0 = (LayerIdx::new(0), ExpertId::new(0));
    let e1 = (LayerIdx::new(0), ExpertId::new(1));
    let e2 = (LayerIdx::new(0), ExpertId::new(2));
    let e3 = (LayerIdx::new(0), ExpertId::new(3));

    assert_eq!(manager.lookup(e0.0, e0.1), Residency::Absent);

    // Request e0, e1, e2 -> fills all 3 slots
    let tickets = manager
        .request(&[e0, e1, e2], Priority::Normal)
        .expect("Failed to request slots");
    assert_eq!(tickets.len(), 3);

    // Complete tickets
    for t in tickets {
        manager.complete_ticket(t);
    }

    // Check all are resident
    assert!(matches!(manager.lookup(e0.0, e0.1), Residency::Resident(_)));
    assert!(matches!(manager.lookup(e1.0, e1.1), Residency::Resident(_)));
    assert!(matches!(manager.lookup(e2.0, e2.1), Residency::Resident(_)));

    // Access e0 and e1 -> e2 is least recently used
    assert!(matches!(manager.lookup(e0.0, e0.1), Residency::Resident(_)));
    assert!(matches!(manager.lookup(e1.0, e1.1), Residency::Resident(_)));

    // Pin e2 so it cannot be evicted despite being LRU
    manager.pin(&[e2]);
    assert!(manager.is_pinned(e2.0, e2.1));

    // Request e3 -> should evict e0 (since e2 is pinned, and e0 was accessed before e1)
    let tickets_e3 = manager
        .request(&[e3], Priority::High)
        .expect("Failed to request e3");
    assert_eq!(tickets_e3.len(), 1);
    let first_ticket = tickets_e3[0];
    manager.complete_ticket(first_ticket);

    // e0 was evicted
    assert_eq!(manager.lookup(e0.0, e0.1), Residency::Absent);
    // e2 remained resident due to pin
    assert!(matches!(manager.lookup(e2.0, e2.1), Residency::Resident(_)));
    // e1 remained resident
    assert!(matches!(manager.lookup(e1.0, e1.1), Residency::Resident(_)));
    // e3 is resident
    assert!(matches!(manager.lookup(e3.0, e3.1), Residency::Resident(_)));

    // Metrics check
    assert_eq!(manager.metrics().evictions, 1);
}

#[test]
fn test_residency_thrashing_pin_override() {
    // Under extreme thrashing: 2 slots, all 2 are pinned, and a 3rd expert is requested
    let mut manager = ResidencyManager::new(2);

    let e0 = (LayerIdx::new(0), ExpertId::new(0));
    let e1 = (LayerIdx::new(0), ExpertId::new(1));
    let e2 = (LayerIdx::new(0), ExpertId::new(2));

    let tickets = manager.request(&[e0, e1], Priority::Normal).unwrap();
    for t in tickets {
        manager.complete_ticket(t);
    }

    // Pin BOTH slots
    manager.pin(&[e0, e1]);

    // Access e1 -> e0 is LRU
    assert!(matches!(manager.lookup(e1.0, e1.1), Residency::Resident(_)));

    // Request e2 -> even though both are pinned, system must not deadlock; it evicts LRU e0
    let tickets_e2 = manager.request(&[e2], Priority::High).unwrap();
    assert_eq!(tickets_e2.len(), 1);
    manager.complete_ticket(tickets_e2[0]);

    // Eviction and pin_override must be recorded
    assert_eq!(manager.metrics().evictions, 1);
    assert_eq!(manager.metrics().pin_overrides, 1);

    // e0 was evicted, e1 and e2 are resident
    assert_eq!(manager.lookup(e0.0, e0.1), Residency::Absent);
    assert!(matches!(manager.lookup(e1.0, e1.1), Residency::Resident(_)));
    assert!(matches!(manager.lookup(e2.0, e2.1), Residency::Resident(_)));
}

#[test]
fn test_residency_request_eviction_failure_rollback() {
    let mut manager = ResidencyManager::new(2);

    let e0 = (LayerIdx::new(0), ExpertId::new(0));
    let e1 = (LayerIdx::new(0), ExpertId::new(1));
    let e2 = (LayerIdx::new(0), ExpertId::new(2));

    // Allocate slot 0 for e0 and keep it in loading state
    let tickets_e0 = manager.request(&[e0], Priority::Normal).unwrap();
    assert_eq!(tickets_e0.len(), 1);

    // Now slot 1 is free, but slot 0 is loading.
    // Requesting [e1, e2] in one batch will allocate slot 1 to e1, then fail eviction on e2.
    let res = manager.request(&[e1, e2], Priority::Normal);
    assert!(
        res.is_err(),
        "Batch request must fail when slots are exhausted and cannot be evicted"
    );

    // Rollback check: e1 ticket must have been cancelled and slot 1 returned to free_slots
    assert_eq!(manager.lookup(e1.0, e1.1), Residency::Absent);

    // We should still be able to allocate slot 1 to another key since it wasn't leaked
    let tickets_e1_retry = manager.request(&[e1], Priority::Normal).unwrap();
    assert_eq!(tickets_e1_retry.len(), 1);

    // Complete tickets
    manager.complete_ticket(tickets_e0[0]);
    manager.complete_ticket(tickets_e1_retry[0]);
    assert!(matches!(manager.lookup(e0.0, e0.1), Residency::Resident(_)));
    assert!(matches!(manager.lookup(e1.0, e1.1), Residency::Resident(_)));
}

/// A partitioned pool must never hand a layer a slot outside its own window.
///
/// This is the invariant the windowed arena depends on: the kernel binds only the layer's
/// partition, so an expert placed outside it would be unaddressable and silently contribute
/// zeros. Without `set_layer_partitions`, allocation comes off the global free list and starts
/// at slot 0, which is outside every partition except the first layer's.
#[test]
fn test_requests_stay_inside_the_layer_partition() {
    let moe_layers = 23usize;
    let experts_per_layer = 128usize;
    let num_slots = 230usize;
    let window_slots = 100usize;

    let counts = vec![experts_per_layer; moe_layers];
    let mut manager = ResidencyManager::new_with_topology(num_slots, &counts);
    manager
        .set_layer_partitions(window_slots)
        .expect("230 slots is enough for 23 layers");

    for layer_idx in 0..moe_layers {
        let layer = LayerIdx::new(layer_idx);
        let partition = manager
            .layer_partition(layer)
            .unwrap_or_else(|| panic!("layer {layer_idx} must own a partition"));

        // Ask for more experts than the partition holds so eviction is exercised too.
        let requests = partition.len() * 3;
        for expert_idx in 0..requests {
            let expert = ExpertId::new(expert_idx % experts_per_layer);
            let Some(ticket) = manager
                .request_single(layer, expert, Priority::High)
                .expect("request must not fail while slots are evictable")
            else {
                continue;
            };
            assert!(
                partition.contains(ticket.slot),
                "layer {layer_idx} got slot {} outside its partition [{}, {})",
                ticket.slot.get(),
                partition.base().get(),
                partition.end()
            );
            manager.complete_ticket(ticket);
        }
    }
}

/// Churn in one layer must not evict another layer's residents.
///
/// Cross-layer isolation is the second reason partitions exist: with a single global LFU-LRU
/// arena, a layer cycling through many experts evicts every other layer's residents and the whole
/// model thrashes. Each layer owning a private range makes that impossible by construction.
#[test]
fn test_one_layer_churn_does_not_evict_another_layers_residents() {
    let experts_per_layer = 64usize;
    let counts = vec![experts_per_layer; 2];
    let mut manager = ResidencyManager::new_with_topology(8, &counts);
    manager
        .set_layer_partitions(8)
        .expect("8 slots is enough for 2 layers");

    let quiet_layer = LayerIdx::new(1);
    let quiet_experts = 0..4u32;
    for expert_idx in quiet_experts.clone() {
        let Some(ticket) = manager
            .request_single(
                quiet_layer,
                ExpertId::new(expert_idx as usize),
                Priority::Normal,
            )
            .expect("request must succeed")
        else {
            continue;
        };
        manager.complete_ticket(ticket);
    }

    // Cycle the other layer through far more experts than the whole pool can hold.
    let busy_layer = LayerIdx::new(0);
    for expert_idx in 0..experts_per_layer {
        let Some(ticket) = manager
            .request_single(busy_layer, ExpertId::new(expert_idx), Priority::High)
            .expect("request must succeed")
        else {
            continue;
        };
        manager.complete_ticket(ticket);
    }

    for expert_idx in quiet_experts {
        let expert = ExpertId::new(expert_idx as usize);
        assert!(
            matches!(manager.lookup(quiet_layer, expert), Residency::Resident(_)),
            "expert {expert_idx} of the quiet layer was evicted by another layer's churn"
        );
    }
}
