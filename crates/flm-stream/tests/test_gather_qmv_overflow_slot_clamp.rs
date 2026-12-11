// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L83.F.4` in `flm-stream`: verifies `VulkanSlotPool` Trap T8 overflow
//! slot allocation (`num_slots + 1` where `slot_idx == num_slots` is write-protected zeroed memory)
//! and safe clamping of out-of-range slot indices to `overflow_slot_idx = num_slots`.
#![cfg(test)]

use flm_stream::{SlotId, VulkanSlotPool};

const NUM_SLOTS: usize = 4;
const SLOT_BYTES: usize = 256;

#[test]
fn test_slot_pool_trap_t8_overflow_slot_is_zeroed_and_clamped() {
    let pool = VulkanSlotPool::new_host(NUM_SLOTS, SLOT_BYTES)
        .expect("allocate VulkanSlotPool with Trap T8 overflow slot");

    assert_eq!(pool.num_slots(), NUM_SLOTS);
    assert_eq!(
        pool.total_slots(),
        NUM_SLOTS + 1,
        "SlotPool must allocate num_slots + 1 slots including Trap T8 overflow slot"
    );

    let overflow_slot_idx = u32::try_from(pool.num_slots()).expect("overflow_slot_idx");
    assert_eq!(
        overflow_slot_idx,
        u32::try_from(pool.total_slots() - 1).expect("total_slots - 1"),
        "overflow_slot_idx must equal num_slots (total_slots - 1)"
    );
    assert_eq!(pool.overflow_slot(), SlotId(NUM_SLOTS));
    assert!(pool.is_overflow(SlotId(NUM_SLOTS)));
    assert!(
        pool.is_overflow_zeroed().expect("is_overflow_zeroed"),
        "Trap T8 overflow slot must be initialized to genuine zeros"
    );

    // Populate all regular slots (0..NUM_SLOTS) with non-zero weight bytes (0xAA).
    for slot in 0..NUM_SLOTS {
        pool.write_slot(SlotId(slot), &vec![0xAAu8; SLOT_BYTES])
            .expect("write regular slot");
    }
    // Writing to the Trap T8 overflow slot directly must be rejected (`StreamError::OverflowSlotWrite`).
    assert!(
        pool.write_slot(pool.overflow_slot(), &vec![0xFFu8; SLOT_BYTES])
            .is_err(),
        "writing to Trap T8 overflow slot must be rejected"
    );

    // Clamp any out-of-range slot index (`99`, `u32::MAX`) via `min(slot_idx, overflow_slot_idx)`
    // and verify the clamped slot reads back as genuine Trap T8 zeros from the pool.
    for out_of_range_slot in [4u32, 99u32, u32::MAX] {
        let safe_slot = out_of_range_slot.min(overflow_slot_idx) as usize;
        assert_eq!(safe_slot, NUM_SLOTS);
        let mut readback = vec![0xFFu8; SLOT_BYTES];
        pool.read_slot(SlotId(safe_slot), &mut readback)
            .expect("read back clamped Trap T8 overflow slot");
        assert!(
            readback.iter().all(|&b| b == 0),
            "Trap T8 overflow slot at safe_slot={safe_slot} must contain all zeros"
        );
    }
}
