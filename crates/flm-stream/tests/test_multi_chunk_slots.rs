// verification-level: V5
//! Tests for `MultiChunkSlotPool` spanning multiple chunks and Trap T8 overflow handling.
#![cfg(not(target_arch = "wasm32"))]
#![cfg(test)]

use flm_common::SlotId;
use flm_stream::{MultiChunkSlotPool, SlotPool, VulkanSlotPool};
use gpu_compute::{ComputeDevice, vulkan::Context};

const NUM_SLOTS: usize = 6;
const SLOTS_PER_CHUNK: usize = 2;
const EXPECTED_CHUNKS: usize = 3;
const TEST_SLOT_BYTES: usize = 1024;

const FIRST_CHUNK_SLOT: SlotId = SlotId::new(0);
const SECOND_CHUNK_SLOT: SlotId = SlotId::new(2);
const THIRD_CHUNK_SLOT: SlotId = SlotId::new(5);

const PATTERN_CHUNK_0: u8 = 0x11;
const PATTERN_CHUNK_1: u8 = 0x22;
const PATTERN_CHUNK_2: u8 = 0x33;

fn create_device_pool(device: &dyn ComputeDevice) -> MultiChunkSlotPool {
    let req_align = usize::try_from(device.caps().min_storage_buffer_offset_alignment)
        .unwrap_or(VulkanSlotPool::DEFAULT_ALIGNMENT)
        .max(VulkanSlotPool::DEFAULT_ALIGNMENT);
    let stride = TEST_SLOT_BYTES.next_multiple_of(req_align);
    let chunk_limit = stride.saturating_mul(SLOTS_PER_CHUNK);
    MultiChunkSlotPool::new_device(device, NUM_SLOTS, TEST_SLOT_BYTES, chunk_limit)
        .expect("Failed to create multi-chunk device slot pool")
}

#[test]
fn test_multi_chunk_slot_pool_geometry_and_trait_methods() {
    let Ok(ctx) = Context::new() else {
        eprintln!("Skipping: no Vulkan compute device available");
        return;
    };

    let pool = create_device_pool(&ctx);
    let trait_pool: &dyn SlotPool = &pool;

    assert_eq!(trait_pool.num_slots(), NUM_SLOTS);
    assert_eq!(trait_pool.total_slots(), NUM_SLOTS + 1);
    assert_eq!(trait_pool.num_chunks(), EXPECTED_CHUNKS);
    assert_eq!(trait_pool.slots_per_chunk(), SLOTS_PER_CHUNK);

    let overflow = trait_pool.overflow_slot();
    assert_eq!(overflow, SlotId::new(NUM_SLOTS));
    assert!(trait_pool.is_overflow(overflow));
    assert!(!trait_pool.is_overflow(FIRST_CHUNK_SLOT));
}

#[test]
fn test_multi_chunk_locate_slot_and_slices() {
    let Ok(ctx) = Context::new() else {
        eprintln!("Skipping: no Vulkan compute device available");
        return;
    };

    let pool = create_device_pool(&ctx);
    let trait_pool: &dyn SlotPool = &pool;

    // Verify chunk_slice for each chunk and overflow pool
    for c in 0..EXPECTED_CHUNKS {
        let slice = trait_pool
            .chunk_slice(c)
            .unwrap_or_else(|e| panic!("Failed to get chunk_slice for chunk {c}: {e}"));
        assert!(!slice.is_empty());
    }
    // Overflow chunk is accessible at index EXPECTED_CHUNKS
    let overflow_slice = trait_pool
        .chunk_slice(EXPECTED_CHUNKS)
        .expect("Failed to slice overflow chunk");
    assert!(!overflow_slice.is_empty());

    // Out of bounds chunk index must fail
    assert!(trait_pool.chunk_slice(EXPECTED_CHUNKS + 1).is_err());

    // Slot in chunk 0
    let loc0 = trait_pool
        .locate_slot(FIRST_CHUNK_SLOT)
        .expect("Failed to locate slot 0");
    assert_eq!(loc0.chunk_idx, 0);
    assert_eq!(loc0.local_slot, SlotId::new(0));

    // Slot in chunk 1 (global slot 2 -> chunk 1, local slot 0)
    let loc1 = trait_pool
        .locate_slot(SECOND_CHUNK_SLOT)
        .expect("Failed to locate slot 2");
    assert_eq!(loc1.chunk_idx, 1);
    assert_eq!(loc1.local_slot, SlotId::new(0));

    // Slot in chunk 2 (global slot 5 -> chunk 2, local slot 1)
    let loc2 = trait_pool
        .locate_slot(THIRD_CHUNK_SLOT)
        .expect("Failed to locate slot 5");
    assert_eq!(loc2.chunk_idx, 2);
    assert_eq!(loc2.local_slot, SlotId::new(1));

    // Overflow slot (global slot NUM_SLOTS -> chunk EXPECTED_CHUNKS, local slot 0)
    let loc_overflow = trait_pool
        .locate_slot(trait_pool.overflow_slot())
        .expect("Failed to locate overflow slot");
    assert_eq!(loc_overflow.chunk_idx, EXPECTED_CHUNKS);
    assert_eq!(loc_overflow.local_slot, SlotId::new(0));

    // Out of bounds slot must fail
    let invalid_slot = SlotId::new(NUM_SLOTS + 1);
    assert!(trait_pool.locate_slot(invalid_slot).is_err());
}

#[test]
fn test_multi_chunk_slot_write_and_readback_across_chunks() {
    let Ok(ctx) = Context::new() else {
        eprintln!("Skipping: no Vulkan compute device available");
        return;
    };

    let pool = create_device_pool(&ctx);
    let trait_pool: &dyn SlotPool = &pool;

    let buf0 = vec![PATTERN_CHUNK_0; TEST_SLOT_BYTES];
    let buf1 = vec![PATTERN_CHUNK_1; TEST_SLOT_BYTES];
    let buf2 = vec![PATTERN_CHUNK_2; TEST_SLOT_BYTES];

    trait_pool
        .write_slot(FIRST_CHUNK_SLOT, &buf0)
        .expect("Failed to write chunk 0 slot");
    trait_pool
        .write_slot(SECOND_CHUNK_SLOT, &buf1)
        .expect("Failed to write chunk 1 slot");
    trait_pool
        .write_slot(THIRD_CHUNK_SLOT, &buf2)
        .expect("Failed to write chunk 2 slot");

    let mut read_buf = vec![0u8; TEST_SLOT_BYTES];

    trait_pool
        .read_slot(FIRST_CHUNK_SLOT, &mut read_buf)
        .expect("Failed to read chunk 0 slot");
    assert_eq!(read_buf, buf0);

    trait_pool
        .read_slot(SECOND_CHUNK_SLOT, &mut read_buf)
        .expect("Failed to read chunk 1 slot");
    assert_eq!(read_buf, buf1);

    trait_pool
        .read_slot(THIRD_CHUNK_SLOT, &mut read_buf)
        .expect("Failed to read chunk 2 slot");
    assert_eq!(read_buf, buf2);

    // Trap T8: Verify overflow slot is zeroed and cannot be written to
    assert!(
        trait_pool
            .is_overflow_zeroed()
            .expect("Failed to verify overflow zeroed")
    );
    assert!(
        trait_pool
            .write_slot(trait_pool.overflow_slot(), &buf0)
            .is_err()
    );
}

#[test]
fn test_multi_chunk_slot_pool_is_mapped() {
    let host_pool = MultiChunkSlotPool::new_host(NUM_SLOTS, TEST_SLOT_BYTES, 2048)
        .expect("Failed to create host pool");
    assert!(host_pool.is_mapped());
    let trait_host: &dyn SlotPool = &host_pool;
    assert!(trait_host.is_mapped());

    let Ok(ctx) = Context::new() else {
        return;
    };
    let unmapped_device = create_device_pool(&ctx);
    assert!(!unmapped_device.is_mapped());
    let trait_unmapped: &dyn SlotPool = &unmapped_device;
    assert!(!trait_unmapped.is_mapped());

    let mapped_device = MultiChunkSlotPool::new_device_with_mapping(
        &ctx,
        NUM_SLOTS,
        TEST_SLOT_BYTES,
        2048,
        true,
        1,
    )
    .expect("Failed to create mapped device pool");
    assert!(mapped_device.is_mapped());
    let trait_mapped: &dyn SlotPool = &mapped_device;
    assert!(trait_mapped.is_mapped());
}
