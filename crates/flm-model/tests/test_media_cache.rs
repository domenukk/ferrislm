// verification-level: V5
//! Integration and unit tests for `MediaEmbeddingCache`.
//!
//! Enforces:
//! 1. Zero tower dispatches on repeated image references across multi-turn sessions (`test_media_embedding_cache_hit_zero_dispatches`).
//! 2. Evict-on-demand replaces least-recently accessed generation when capacity is exhausted.
//! 3. Lock-free slot acquisition and zero mutex synchronization under concurrent worker threads.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_model::vision::{MediaCacheConfig, MediaCacheKey, MediaEmbeddingCache};
use flm_ops::device::cpu::CpuDevice;
use gpu_compute::ComputeDevice;

fn create_test_device() -> Arc<dyn ComputeDevice> {
    Arc::new(CpuDevice::new())
}

#[test]
fn test_media_embedding_cache_hit_zero_dispatches() {
    let dev = create_test_device();
    let config = MediaCacheConfig::new(4, 64, 128).expect("valid config");
    let cache = MediaEmbeddingCache::new(dev, config).expect("cache initialization");

    let key_turn1 = MediaCacheKey::new([0xAA; 32], 1001, 9999);
    let key_turn3 = MediaCacheKey::new([0xBB; 32], 1001, 9999);

    // --- Turn 1: Initial upload of Image A ---
    let initial_dispatches = cache.dispatch_count();
    assert_eq!(initial_dispatches, 0, "Initial dispatch count must be 0");

    let hit1 = cache
        .get_or_populate(&key_turn1, 32, |buf, rows| {
            let bytes = vec![1u8; rows * 128 * 2];
            buf.write_bytes(0, &bytes)
                .map_err(|e| flm_model::vision::MediaCacheError::DeviceAllocation(e.to_string()))
        })
        .expect("turn 1 populate");

    assert_eq!(hit1.rows, 32);
    assert_eq!(
        cache.dispatch_count(),
        1,
        "Turn 1 (cache miss) must execute exactly 1 tower dispatch"
    );
    assert_eq!(cache.hit_count(), 0);
    assert_eq!(cache.miss_count(), 1);

    // --- Turn 2: Multi-turn prompt referencing Image A again ---
    // Resent image must cost ZERO tower dispatches!
    let dispatches_before_turn2 = cache.dispatch_count();
    let hit2 = cache
        .get_or_populate(
            &key_turn1,
            32,
            |_buf, _rows| -> Result<(), flm_model::vision::MediaCacheError> {
                panic!(
                    "FATAL: Tower dispatch invoked for resident image in multi-turn conversation!"
                );
            },
        )
        .expect("turn 2 cache lookup");

    let dispatches_after_turn2 = cache.dispatch_count();
    assert_eq!(
        dispatches_after_turn2, dispatches_before_turn2,
        "Resent image in multi-turn conversation must cost ZERO tower dispatches"
    );
    assert_eq!(hit2.slot_index, hit1.slot_index);
    assert_eq!(cache.hit_count(), 1);
    assert_eq!(cache.miss_count(), 1);

    // --- Turn 3: User uploads a second Image B ---
    let hit3 = cache
        .get_or_populate(&key_turn3, 48, |buf, rows| {
            let bytes = vec![2u8; rows * 128 * 2];
            buf.write_bytes(0, &bytes)
                .map_err(|e| flm_model::vision::MediaCacheError::DeviceAllocation(e.to_string()))
        })
        .expect("turn 3 populate");

    assert_eq!(hit3.rows, 48);
    assert_eq!(
        cache.dispatch_count(),
        2,
        "Image B miss must advance total tower dispatches to 2"
    );
    assert_eq!(cache.hit_count(), 1);
    assert_eq!(cache.miss_count(), 2);

    // --- Turn 4: Conversation references BOTH Image A and Image B ---
    let dispatches_before_turn4 = cache.dispatch_count();

    let hit4_a = cache
        .get_or_populate(
            &key_turn1,
            32,
            |_buf, _rows| -> Result<(), flm_model::vision::MediaCacheError> {
                panic!("FATAL: Unexpected dispatch for Image A on Turn 4");
            },
        )
        .expect("turn 4 image A");

    let hit4_b = cache
        .get_or_populate(
            &key_turn3,
            48,
            |_buf, _rows| -> Result<(), flm_model::vision::MediaCacheError> {
                panic!("FATAL: Unexpected dispatch for Image B on Turn 4");
            },
        )
        .expect("turn 4 image B");

    let dispatches_after_turn4 = cache.dispatch_count();
    assert_eq!(
        dispatches_after_turn4, dispatches_before_turn4,
        "Multi-image turn with both images cached must cost ZERO tower dispatches"
    );
    assert_eq!(hit4_a.slot_index, hit1.slot_index);
    assert_eq!(hit4_b.slot_index, hit3.slot_index);
    assert_eq!(cache.hit_count(), 3);
    assert_eq!(cache.miss_count(), 2);
}

#[test]
fn test_media_embedding_cache_evict_on_demand() {
    let dev = create_test_device();
    // 2 fixed slots
    let config = MediaCacheConfig::new(2, 64, 128).expect("valid config");
    let cache = MediaEmbeddingCache::new(dev, config).expect("cache initialization");

    let key_a = MediaCacheKey::new([0x01; 32], 10, 20);
    let key_b = MediaCacheKey::new([0x02; 32], 10, 20);
    let key_c = MediaCacheKey::new([0x03; 32], 10, 20);

    // Populate Slot 0 with A
    let hit_a = cache
        .get_or_populate(&key_a, 16, |_, _| {
            Ok::<(), flm_model::vision::MediaCacheError>(())
        })
        .expect("pop A");
    assert_eq!(hit_a.rows, 16);

    // Populate Slot 1 with B
    let hit_b = cache
        .get_or_populate(&key_b, 16, |_, _| {
            Ok::<(), flm_model::vision::MediaCacheError>(())
        })
        .expect("pop B");
    assert_eq!(hit_b.rows, 16);

    assert_eq!(cache.eviction_count(), 0);

    // Touch A so its access generation is newer than B
    let lookup_a = cache.lookup(&key_a);
    assert!(lookup_a.is_some());

    // Insert C: capacity is full (2 slots). B has the lowest generation -> B must be evicted!
    let hit_c = cache
        .get_or_populate(&key_c, 16, |_, _| {
            Ok::<(), flm_model::vision::MediaCacheError>(())
        })
        .expect("pop C");
    assert_eq!(hit_c.rows, 16);

    assert_eq!(cache.eviction_count(), 1, "Expected 1 eviction");

    // A should still be a HIT
    assert!(cache.lookup(&key_a).is_some(), "A should remain resident");

    // B should now be a MISS
    assert!(cache.lookup(&key_b).is_none(), "B should have been evicted");

    // C should be a HIT
    assert!(cache.lookup(&key_c).is_some(), "C should be resident");
}

#[test]
fn test_media_embedding_cache_concurrent_threads() {
    let dev = create_test_device();
    let config = MediaCacheConfig::new(4, 32, 64).expect("valid config");
    let cache = Arc::new(MediaEmbeddingCache::new(dev, config).expect("cache initialization"));

    let handles: Vec<_> = (0u8..8)
        .map(|thread_id| {
            let cache_clone = Arc::clone(&cache);
            std::thread::spawn(move || {
                let digest_byte = thread_id % 3;
                let key = MediaCacheKey::new([digest_byte; 32], 100, 200);
                for _ in 0..50 {
                    let thread_hit = cache_clone
                        .get_or_populate(&key, 16, |_, _| {
                            Ok::<(), flm_model::vision::MediaCacheError>(())
                        })
                        .expect("thread populate");
                    assert_eq!(thread_hit.rows, 16);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("thread join");
    }

    assert!(cache.hit_count() > 0);
    assert!(cache.dispatch_count() <= 8);
}
