// verification-level: V5
//! Integration tests for `L74.I.1`: The Active Adapter Digest Must Enter the `RadixKvCache` / Durable Storage.
#![cfg(test)]

use flm_common::cache::{PrefixCompatibilityKey, PrefixKeyError};
use flm_runtime::{
    RuntimeError,
    prefix_cache::{
        ACTIVE_ADAPTER_DIGEST_KEY, ACTIVE_ADAPTER_NONE_VALUE, AdapterIdentity, AdapterSetDigest,
        BoundPrefixCompatibilityKey, KvSnapshotStore, PrefixCache, RADIX_BLOCK_TOKENS,
        RadixKvCache,
        io::{MmapPrefixEntry, load_prefix_std, save_prefix_safetensors},
    },
};

/// Checkpoint identifier bound into the durable `.flmprefix` compatibility key under test.
const TEST_CHECKPOINT_ID: &str = "edge0-8b-adapter-key-test";

fn sample_prompt_tokens(num_blocks: usize) -> Vec<u32> {
    let count = num_blocks * RADIX_BLOCK_TOKENS;
    (0..count)
        .map(|i| u32::try_from(i + 1000).expect("token index fits u32"))
        .collect()
}

#[test]
fn test_radix_kv_cache_isolates_and_invalidates_across_adapter_transitions() {
    const NUM_BLOCKS: usize = 4; // 64 tokens
    let prompt = sample_prompt_tokens(NUM_BLOCKS);
    let conv_state = vec![0.125_f32; 32];
    let s_state = vec![0.375_f32; 64];

    let adapter_a = AdapterIdentity::from_adapter_bytes(b"lora-adapter-A-rank16-alpha32");
    let adapter_b = AdapterIdentity::from_adapter_bytes(b"lora-adapter-B-rank16-alpha32");
    assert_ne!(adapter_a, adapter_b);
    assert_ne!(adapter_a, AdapterIdentity::None);
    assert_ne!(adapter_b, AdapterIdentity::None);

    let mut radix = RadixKvCache::new();
    assert_eq!(radix.active_adapter(), AdapterIdentity::None);

    // 1. None -> None across two sessions MUST reuse 100% of KV blocks.
    let lease_none_1 = radix.insert_or_reuse_prefix(&prompt, &conv_state, &s_state);
    assert_eq!(lease_none_1.total_blocks, NUM_BLOCKS);
    assert_eq!(lease_none_1.reused_blocks, 0);
    assert_eq!(lease_none_1.newly_allocated_blocks, NUM_BLOCKS);

    let lease_none_2 = radix.insert_or_reuse_prefix(&prompt, &conv_state, &s_state);
    assert_eq!(lease_none_2.total_blocks, NUM_BLOCKS);
    assert_eq!(lease_none_2.reused_blocks, NUM_BLOCKS);
    assert_eq!(lease_none_2.newly_allocated_blocks, 0);
    for (p1, p2) in lease_none_1
        .gqa_pages
        .iter()
        .zip(lease_none_2.gqa_pages.iter())
    {
        assert_eq!(p1.page_id, p2.page_id);
    }

    // 2. Activating Adapter A must invalidate the None prefix and allocate fresh blocks for the identical prompt.
    let invalidated_none = radix.set_active_adapter(adapter_a);
    assert_eq!(invalidated_none, NUM_BLOCKS);
    assert_eq!(radix.num_resident_nodes(), 0);

    let lease_a_1 = radix.insert_or_reuse_prefix(&prompt, &conv_state, &s_state);
    assert_eq!(lease_a_1.total_blocks, NUM_BLOCKS);
    assert_eq!(
        lease_a_1.reused_blocks, 0,
        "Prompt cached under None must NOT be reused under Adapter A"
    );
    assert_eq!(lease_a_1.newly_allocated_blocks, NUM_BLOCKS);
    for (p_none, p_a) in lease_none_1
        .gqa_pages
        .iter()
        .zip(lease_a_1.gqa_pages.iter())
    {
        assert_ne!(p_none.page_id, p_a.page_id);
    }

    // Same Adapter A across a second turn/session reuses Adapter A's blocks.
    let lease_a_2 = radix.insert_or_reuse_prefix(&prompt, &conv_state, &s_state);
    assert_eq!(lease_a_2.reused_blocks, NUM_BLOCKS);
    assert_eq!(lease_a_2.newly_allocated_blocks, 0);

    // 3. Switching Adapter A -> Adapter B must NOT reuse Adapter A's KV blocks for the identical prompt.
    let invalidated_a = radix.set_active_adapter(adapter_b);
    assert_eq!(invalidated_a, NUM_BLOCKS);
    assert_eq!(radix.num_resident_nodes(), 0);

    let lease_b = radix.insert_or_reuse_prefix(&prompt, &conv_state, &s_state);
    assert_eq!(
        lease_b.reused_blocks, 0,
        "Prompt cached under Adapter A must NOT be reused under Adapter B"
    );
    assert_eq!(lease_b.newly_allocated_blocks, NUM_BLOCKS);
    for (p_a, p_b) in lease_a_1.gqa_pages.iter().zip(lease_b.gqa_pages.iter()) {
        assert_ne!(p_a.page_id, p_b.page_id);
    }

    // 4. Deactivating Adapter B -> None must NOT reuse Adapter B's KV blocks.
    let invalidated_b = radix.set_active_adapter(AdapterIdentity::None);
    assert_eq!(invalidated_b, NUM_BLOCKS);
    assert_eq!(radix.num_resident_nodes(), 0);

    let lease_none_after = radix.insert_or_reuse_prefix(&prompt, &conv_state, &s_state);
    assert_eq!(
        lease_none_after.reused_blocks, 0,
        "Prompt cached under Adapter B must NOT be reused after deactivating to None"
    );
    assert_eq!(lease_none_after.newly_allocated_blocks, NUM_BLOCKS);
}

#[test]
fn test_durable_kv_snapshot_store_and_prefix_safetensors_enforce_adapter_key() {
    const NUM_BLOCKS: usize = 2; // 32 tokens
    let prompt = sample_prompt_tokens(NUM_BLOCKS);
    let conv_state = vec![0.5_f32; 16];
    let s_state = vec![0.25_f32; 32];

    let adapter_a = AdapterIdentity::from_adapter_bytes(b"adapter-A-sha256-source");
    let adapter_b = AdapterIdentity::from_adapter_bytes(b"adapter-B-sha256-source");

    // Verify KvSnapshotStore keys are pairwise distinct across Adapter A, Adapter B, and None
    let key_a = KvSnapshotStore::snapshot_key_with_adapter("edge0-8b", adapter_a, &prompt);
    let key_b = KvSnapshotStore::snapshot_key_with_adapter("edge0-8b", adapter_b, &prompt);
    let key_none =
        KvSnapshotStore::snapshot_key_with_adapter("edge0-8b", AdapterIdentity::None, &prompt);
    assert_ne!(key_a, key_b);
    assert_ne!(key_a, key_none);
    assert_ne!(key_b, key_none);

    // Evict under Adapter A into KvSnapshotStore; attempting restore under Adapter B or None must fail
    let mut store = KvSnapshotStore::new(None);
    let mut radix = RadixKvCache::with_active_adapter(adapter_a);
    let _lease = radix.insert_or_reuse_prefix(&prompt, &conv_state, &s_state);
    let persisted_key = radix
        .evict_prefix_to_store("edge0-8b", &prompt, &mut store)
        .expect("evict under Adapter A must succeed");
    assert_eq!(persisted_key, key_a);

    let _inv = radix.set_active_adapter(adapter_b);
    let err_b = radix.restore_prefix_from_store("edge0-8b", &prompt, &mut store);
    assert!(
        err_b.is_err(),
        "Restoring Adapter A snapshot while Adapter B is active must fail"
    );

    let _inv = radix.set_active_adapter(AdapterIdentity::None);
    let err_none = radix.restore_prefix_from_store("edge0-8b", &prompt, &mut store);
    assert!(
        err_none.is_err(),
        "Restoring Adapter A snapshot while None is active must fail"
    );

    // Restoring when Adapter A is active succeeds
    let _inv = radix.set_active_adapter(adapter_a);
    let restored_a = radix
        .restore_prefix_from_store("edge0-8b", &prompt, &mut store)
        .expect("Restoring Adapter A snapshot under Adapter A must succeed");
    assert_eq!(restored_a.reused_blocks, NUM_BLOCKS);

    // Durable .flmprefix safetensors compatibility key check
    let temp_dir =
        std::env::temp_dir().join(format!("test_prefix_adapter_key_{}", std::process::id()));
    std::fs::create_dir_all(&temp_dir).expect("create temp dir");

    let base_compat = PrefixCompatibilityKey::new(TEST_CHECKPOINT_ID, AdapterSetDigest::EMPTY);
    assert_eq!(
        base_compat
            .active_lora_map
            .get(ACTIVE_ADAPTER_DIGEST_KEY)
            .map(String::as_str),
        Some(ACTIVE_ADAPTER_NONE_VALUE)
    );

    let compat_a = adapter_a.with_compatibility_key(&base_compat);
    let compat_b = adapter_b.with_compatibility_key(&base_compat);
    assert_ne!(compat_a, compat_b);
    assert_ne!(compat_a, base_compat);

    let mut cache = PrefixCache::new(
        temp_dir.clone(),
        BoundPrefixCompatibilityKey::new(compat_a.clone()).expect("checkpoint-bound key"),
    );
    assert_eq!(cache.active_adapter(), adapter_a);
    let payload = vec![1.0_f32, 2.0, 3.0, 4.0];
    let hash_a = cache
        .insert_for_tokens(prompt.clone(), vec![4], payload.clone())
        .expect("insert_for_tokens under Adapter A");
    assert!(cache.get_for_tokens(&prompt).is_some());

    // Write durable .flmprefix under Adapter A and verify Adapter B & None are rejected with PrefixKeyError::Mismatch
    let prefix_file = temp_dir.join("adapter_a_entry.flmprefix");
    let _written = save_prefix_safetensors(&prefix_file, &compat_a, &[4], &payload)
        .expect("save_prefix_safetensors under Adapter A");

    let mismatch_b = load_prefix_std(&prefix_file, &compat_b);
    assert!(matches!(
        mismatch_b,
        Err(RuntimeError::PrefixKey(PrefixKeyError::Mismatch { .. }))
    ));

    let mismatch_none = MmapPrefixEntry::open(&prefix_file, &base_compat);
    assert!(matches!(
        mismatch_none,
        Err(RuntimeError::PrefixKey(PrefixKeyError::Mismatch { .. }))
    ));

    // Switching PrefixCache from Adapter A -> Adapter B invalidates the cached entry
    let evicted_entries = cache.set_active_adapter(adapter_b);
    assert_eq!(evicted_entries, 1);
    assert!(cache.get_for_tokens(&prompt).is_none());
    assert!(cache.get(hash_a, &prompt).is_none());

    std::fs::remove_dir_all(&temp_dir).expect("remove temp_dir");
}
