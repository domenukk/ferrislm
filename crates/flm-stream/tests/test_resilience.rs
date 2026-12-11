// verification-level: V5
//! Live memory pressure, thermal and fault injection response tests (`docs/design/gpu_and_streaming.md` §7.8, L24.11, L24.12).
#![cfg(test)]

use flm_common::{ExpertId, LayerIdx};
use flm_stream::{
    MIN_SLOTS, compute_bundle_integrity_hash,
    error::StreamError,
    residency::{Priority, Residency, ResidencyManager},
    store::BUNDLE_BYTES,
};

#[test]
fn test_residency_shrink_to_memory_pressure() {
    let initial_slots = 32;
    let mut manager = ResidencyManager::new(initial_slots);

    // Populate all 32 slots with experts
    let keys: Vec<(LayerIdx, ExpertId)> = (0..32)
        .map(|i| (LayerIdx::new(0), ExpertId::new(i)))
        .collect();

    let tickets = manager
        .request(&keys, Priority::Normal)
        .expect("Initial slot allocation should succeed");
    assert_eq!(tickets.len(), 32);

    for t in tickets {
        manager.complete_ticket(t);
    }

    // Pin experts 0, 1, 30, 31 (note: 30 and 31 are at the high end of slots)
    let pinned_keys = vec![
        (LayerIdx::new(0), ExpertId::new(0)),
        (LayerIdx::new(0), ExpertId::new(1)),
        (LayerIdx::new(0), ExpertId::new(30)),
        (LayerIdx::new(0), ExpertId::new(31)),
    ];
    manager.pin(&pinned_keys);

    // Simulate onTrimMemory / didReceiveMemoryWarning: shrink admitted capacity from 32 to 20
    let new_capacity = manager
        .shrink_to(20)
        .expect("Shrinking capacity to 20 should succeed");
    assert_eq!(new_capacity, 20);
    assert_eq!(manager.num_slots(), 20);

    // Verify pinned experts (including 30 and 31 that were in slots >= 20) are STILL resident
    for &pk in &pinned_keys {
        let residency = manager.lookup(pk.0, pk.1);
        match residency {
            Residency::Resident(slot) => {
                assert!(
                    slot.get() < 20,
                    "Pinned expert must have been migrated to a valid slot < 20, got {slot}"
                );
            }
            other => panic!("Pinned expert was unexpectedly evicted or lost: {other:?}"),
        }
    }

    // Verify unpinned experts that were evicted
    assert!(manager.metrics().evictions > 0);

    // Attempt to shrink below MIN_SLOTS (16): must clamp to MIN_SLOTS
    let clamped_capacity = manager
        .shrink_to(8)
        .expect("Shrink below MIN_SLOTS must clamp without error");
    assert_eq!(clamped_capacity, MIN_SLOTS);
    assert_eq!(manager.num_slots(), MIN_SLOTS);
}

#[test]
fn test_residency_shrink_preserves_in_flight_loading() {
    let mut manager = ResidencyManager::new(32);

    // Request expert 31 (assigned to high slot 31) and keep in Loading state
    let high_expert = (LayerIdx::new(0), ExpertId::new(31));
    let tickets = manager
        .request(&[high_expert], Priority::Normal)
        .expect("Request should succeed");
    assert_eq!(tickets.len(), 1);
    assert!(matches!(
        manager.peek(high_expert.0, high_expert.1),
        Residency::Loading(_)
    ));

    // Shrink capacity down to 16 while ticket is in-flight
    let new_cap = manager.shrink_to(16).unwrap();
    assert_eq!(new_cap, 16);

    // In-flight expert should still be Loading, and its assigned slot migrated < 16
    match manager.peek(high_expert.0, high_expert.1) {
        Residency::Loading(tid) => {
            assert_eq!(tid, tickets[0].id);
        }
        other => panic!("Loading expert state lost during shrink: {other:?}"),
    }

    // Completing ticket should successfully register in the new slot
    manager.complete_ticket(tickets[0]);
    match manager.lookup(high_expert.0, high_expert.1) {
        Residency::Resident(slot) => {
            assert!(
                slot.get() < 16,
                "Completed slot {slot} must be within new capacity 16"
            );
        }
        other => panic!("Expert failed to become resident: {other:?}"),
    }
}

#[test]
fn test_expert_bundle_integrity_hashing_and_fault_injection() {
    // 1. Valid bundle hashing
    let mut valid_payload = vec![0x42u8; BUNDLE_BYTES];
    let hash_original = compute_bundle_integrity_hash(&valid_payload);
    assert_ne!(hash_original, 0);

    // 2. Corrupt one byte -> hash must differ
    valid_payload[100] ^= 0xFF;
    let hash_corrupted = compute_bundle_integrity_hash(&valid_payload);
    assert_ne!(hash_original, hash_corrupted);

    // 3. Short read error check: destination smaller than BUNDLE_BYTES
    let short_buffer = vec![0u8; BUNDLE_BYTES - 100];
    let short_err = StreamError::SlotTooSmall {
        slot_bytes: short_buffer.len(),
        bundle_bytes: BUNDLE_BYTES,
    };
    assert!(short_err.to_string().contains("Slot capacity"));

    // 4. Truncated read error check
    let corrupt_bundle_err = StreamError::CorruptExpertBundle {
        layer: LayerIdx::new(2),
        expert: ExpertId::new(5),
        expected_bytes: BUNDLE_BYTES,
        actual_bytes: BUNDLE_BYTES - 1024,
    };
    let err_str = corrupt_bundle_err.to_string();
    assert!(err_str.contains("Corrupt expert bundle for layer 2 expert 5"));
    assert!(err_str.contains("expected 1327104 bytes, got 1326080 bytes"));

    // 5. Integrity hash mismatch error check
    let mismatch_err = StreamError::IntegrityHashMismatch {
        layer: LayerIdx::new(1),
        expert: ExpertId::new(3),
        expected_hash: 0x1234_5678_9ABC_DEF0,
        actual_hash: 0xDEAD_BEEF_CAFE_BABE,
    };
    let mismatch_str = mismatch_err.to_string();
    assert!(mismatch_str.contains("Integrity hash mismatch for layer 1 expert 3"));
    assert!(mismatch_str.contains("expected 0x123456789abcdef0"));
    assert!(mismatch_str.contains("got 0xdeadbeefcafebabe"));
}

#[test]
fn test_o1_layer_residency_and_lut() {
    use flm_common::SlotId;
    let mut mgr = ResidencyManager::new_with_topology(4, &[2, 2]);
    assert!(!mgr.is_fully_resident());
    assert!(!mgr.is_layer_fully_resident(0));
    assert!(mgr.layer_slot_lut(0).is_none());

    mgr.mark_resident(LayerIdx::new(0), ExpertId::new(0), SlotId::new(0));
    assert!(!mgr.is_layer_fully_resident(0));
    mgr.mark_resident(LayerIdx::new(0), ExpertId::new(1), SlotId::new(1));
    assert!(mgr.is_layer_fully_resident(0));
    assert!(!mgr.is_fully_resident());

    let lut0 = mgr.layer_slot_lut(0).expect("layer 0 should have LUT");
    assert_eq!(lut0, &[SlotId::new(0), SlotId::new(1)]);

    mgr.mark_resident(LayerIdx::new(1), ExpertId::new(0), SlotId::new(2));
    mgr.mark_resident(LayerIdx::new(1), ExpertId::new(1), SlotId::new(3));
    assert!(mgr.is_layer_fully_resident(1));
    assert!(mgr.is_fully_resident());
}

#[test]
fn test_lfu_lru_protects_hot_experts_from_transient_eviction() {
    use flm_common::SlotId;
    let mut mgr = ResidencyManager::new(2);
    let hot_key = (LayerIdx::new(0), ExpertId::new(0));
    let transient_key = (LayerIdx::new(0), ExpertId::new(1));

    mgr.mark_resident(hot_key.0, hot_key.1, SlotId::new(0));
    for _ in 0..4 {
        assert_eq!(
            mgr.lookup(hot_key.0, hot_key.1),
            Residency::Resident(SlotId::new(0))
        );
    }

    mgr.mark_resident(transient_key.0, transient_key.1, SlotId::new(1));

    let evicted = mgr.evict().expect("eviction should succeed");
    assert_eq!(evicted, SlotId::new(1));
    assert_eq!(
        mgr.peek(hot_key.0, hot_key.1),
        Residency::Resident(SlotId::new(0))
    );
}

#[test]
fn test_evict_cold_experts_demotes_cold_only() {
    use flm_common::SlotId;
    let mut mgr = ResidencyManager::new(3);
    mgr.mark_resident(LayerIdx::new(0), ExpertId::new(0), SlotId::new(0));
    for _ in 0..5 {
        mgr.touch_slot_public(SlotId::new(0));
    }
    mgr.mark_resident(LayerIdx::new(0), ExpertId::new(1), SlotId::new(1));
    mgr.mark_resident(LayerIdx::new(0), ExpertId::new(2), SlotId::new(2));

    let evicted = mgr.evict_cold_experts(2, 1);
    assert_eq!(evicted, 2);
    assert_eq!(mgr.num_resident(), 1);
    assert_eq!(
        mgr.peek(LayerIdx::new(0), ExpertId::new(0)),
        Residency::Resident(SlotId::new(0))
    );
}
