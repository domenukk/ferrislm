// verification-level: V5
//! Integration tests for lock-free read-sharded radix prefix cache (`Track L152.D.1`).
#![cfg(test)]

use std::{sync::Arc, time::Instant};

use flm_runtime::prefix_cache::{
    PrefixMatchDecision,
    radix::RADIX_BLOCK_TOKENS,
    sharded::{AtomicKvPageDescriptor, ShardedRadixConfig, ShardedRadixKvCache},
};

#[test]
fn test_atomic_kv_page_descriptor_refcounting() {
    let tokens = [1u32; RADIX_BLOCK_TOKENS];
    let desc = AtomicKvPageDescriptor::new(0, tokens);

    assert_eq!(desc.ref_count(), 1);
    assert_eq!(desc.retain(), 2);
    assert_eq!(desc.retain(), 3);
    assert_eq!(desc.ref_count(), 3);

    assert_eq!(desc.release(), 2);
    assert_eq!(desc.release(), 1);
    assert_eq!(desc.release(), 0);
    assert_eq!(desc.ref_count(), 0);
}

#[test]
fn test_sharded_radix_insert_and_lookup() {
    let config = ShardedRadixConfig {
        num_shards: 16,
        max_blocks_per_shard: 1024,
    };
    let cache = ShardedRadixKvCache::new(config);
    assert_eq!(cache.num_shards(), 16);

    let tokens = [42u32; RADIX_BLOCK_TOKENS];
    let digest = cache
        .insert_block("test_session_1", 0, tokens)
        .expect("insert failed");
    assert_ne!(digest.0, 0);
    assert_eq!(cache.total_blocks(), 1);

    let match_decision = cache
        .lookup_match("test_session_1", &[42u32; 16])
        .expect("lookup failed");
    assert!(match_decision.is_extension());

    let miss_decision = cache
        .lookup_match("unknown_session", &[42u32; 16])
        .expect("lookup failed");
    assert_eq!(miss_decision, PrefixMatchDecision::Miss);
}

#[test]
fn test_sharded_radix_16_thread_concurrent_lookups() {
    let config = ShardedRadixConfig {
        num_shards: 16,
        max_blocks_per_shard: 1024,
    };
    let cache = Arc::new(ShardedRadixKvCache::new(config));

    // Seed 16 sessions across shards
    for i in 0..16 {
        let session_id = format!("concurrent_session_{i}");
        let tokens = [(match u32::try_from(i).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) + 1; RADIX_BLOCK_TOKENS];
        let digest = cache
            .insert_block(&session_id, 0, tokens)
            .expect("insert failed");
        assert_ne!(digest.0, 0);
    }
    assert_eq!(cache.total_blocks(), 16);

    let num_threads = 16;
    let lookups_per_thread = 500;
    let mut handles = Vec::with_capacity(num_threads);

    let start = Instant::now();

    for thread_id in 0..num_threads {
        let cache_clone = Arc::clone(&cache);
        let handle = std::thread::spawn(move || {
            let session_id = format!("concurrent_session_{thread_id}");
            let prompt_tokens = [u32::try_from(thread_id).expect("thread_id fits in u32") + 1; 16];
            for _ in 0..lookups_per_thread {
                let decision = cache_clone
                    .lookup_match(&session_id, &prompt_tokens)
                    .expect("concurrent lookup failed");
                assert!(decision.is_extension());
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().expect("thread panicked");
    }

    let elapsed = start.elapsed();
    let metrics = cache.metrics();
    let total_lookups = metrics
        .read_lookups_total
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(total_lookups, (num_threads * lookups_per_thread) as u64);

    // 16 concurrent threads doing 8,000 total lookups without lock contention complete in < 500ms
    assert!(
        elapsed.as_millis() < 500,
        "Concurrent lookups took too long: {elapsed:?}"
    );
}

#[test]
fn test_session_registry_sharded_radix_wiring() {
    const REGISTRY_TEST_SESS_ID: &str = "registry_sharded_sess";
    const TEST_TOKEN_ID: u32 = 7;
    const EXPECTED_SHARD_BLOCKS: usize = 2;
    const DUMMY_VOCAB_SIZE: usize = 16;

    let raw_cfg = flm_testkit::TinyModelSpec::default().config_json_string();
    let cfg = flm_model::ModelConfig::from_json_str(&raw_cfg).expect("parse tiny model config");
    let mut registry = flm_runtime::SessionRegistry::default();
    let sid = flm_runtime::SessionId::new(REGISTRY_TEST_SESS_ID);
    let mut state = flm_engine::SessionState::from_config(&cfg);
    state.token_history = vec![TEST_TOKEN_ID; RADIX_BLOCK_TOKENS * EXPECTED_SHARD_BLOCKS];
    state.step = state.token_history.len();
    registry.insert_or_update(&sid, state, vec![0.0; DUMMY_VOCAB_SIZE]);

    assert_eq!(
        registry.sharded_radix_cache().total_blocks(),
        EXPECTED_SHARD_BLOCKS
    );
    let decision = registry
        .lookup_sharded_prefix_match(&sid, &[TEST_TOKEN_ID; RADIX_BLOCK_TOKENS])
        .expect("registry sharded lookup failed");
    assert!(decision.is_extension());
}
