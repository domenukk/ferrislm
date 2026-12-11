use std::time::Duration;

use super::*;

#[test]
fn test_radix_kv_cache_subagent_zero_duplicate_pages_and_snapshot_restore() {
    const PREFIX_BLOCKS: usize = 8; // 128 shared prefix tokens
    const SUFFIX_BLOCKS: usize = 2; // 32 subagent-specific tokens
    const SUBAGENT_COUNT: usize = 3;

    let mut cache = RadixKvCache::new();
    let shared_prefix: Vec<u32> = (0..u32::try_from(PREFIX_BLOCKS * RADIX_BLOCK_TOKENS)
        .expect("fits u32"))
        .map(|i| i + 100)
        .collect();
    let conv_state = vec![0.25_f32; 64];
    let s_state = vec![0.75_f32; 128];

    // 3 parallel subagents sharing the 128-token prefix, first with empty suffixes (pure prefix fork)
    let pure_fork_suffixes = vec![Vec::new(); SUBAGENT_COUNT];
    let leases =
        cache.fork_subagent_sessions(&shared_prefix, &pure_fork_suffixes, &conv_state, &s_state);
    let [l0, l1, l2] = leases.as_slice() else {
        panic!("expected 3 subagent leases");
    };

    // Only PREFIX_BLOCKS physical pages were ever allocated!
    assert_eq!(
        cache.total_page_allocations(),
        u64::try_from(PREFIX_BLOCKS).expect("fits u64")
    );
    assert_eq!(cache.duplicate_page_allocations(), 0);

    for lease in &leases {
        assert_eq!(lease.total_blocks, PREFIX_BLOCKS);
        assert_eq!(lease.reused_blocks, PREFIX_BLOCKS);
        assert_eq!(lease.newly_allocated_blocks, 0);
        assert!((lease.prefix_reuse_ratio() - 1.0).abs() < f64::EPSILON);
        assert!(lease.kda_checkpoint.is_some());
    }

    // Verify Arc pointer equality across all 3 parallel subagents
    for ((p0, p1), p2) in l0
        .gqa_pages
        .iter()
        .zip(l1.gqa_pages.iter())
        .zip(l2.gqa_pages.iter())
    {
        assert!(Arc::ptr_eq(p0, p1));
        assert!(Arc::ptr_eq(p1, p2));
    }

    // Now append divergent suffixes per subagent and verify prefix pages are still 100% shared
    let divergent_suffixes: Vec<Vec<u32>> = (0..SUBAGENT_COUNT)
        .map(|agent_idx| {
            (0..u32::try_from(SUFFIX_BLOCKS * RADIX_BLOCK_TOKENS).expect("fits u32"))
                .map(|tok| 10_000 + u32::try_from(agent_idx).expect("fits u32") * 1000 + tok)
                .collect()
        })
        .collect();
    let branch_leases =
        cache.fork_subagent_sessions(&shared_prefix, &divergent_suffixes, &conv_state, &s_state);
    let [b0, b1, _b2] = branch_leases.as_slice() else {
        panic!("expected 3 branch leases");
    };
    for lease in &branch_leases {
        assert_eq!(lease.reused_blocks, PREFIX_BLOCKS);
        assert_eq!(lease.newly_allocated_blocks, SUFFIX_BLOCKS);
    }

    // Test Copy-on-Write mutation on subagent 0's first page without affecting subagent 1
    let mut cow_page = Arc::clone(b0.gqa_pages.first().expect("first page exists"));
    let allocated_new = KvPageBlock::mutate_cow(&mut cow_page, 9999, 1.0);
    assert!(allocated_new);
    assert_eq!(cow_page.page_id, 9999);
    assert_ne!(
        cow_page.page_id,
        b1.gqa_pages.first().expect("first page exists").page_id
    );

    // Test KvSnapshotStore eviction and < 15ms restoration with 0 new allocations
    let mut store = KvSnapshotStore::new(None);
    let allocations_before_evict = cache.total_page_allocations();
    let key = cache
        .evict_prefix_to_store("edge0-35b", &shared_prefix, &mut store)
        .expect("evict_prefix_to_store should succeed");
    assert_ne!(key, "");

    let restored = cache
        .restore_prefix_from_store("edge0-35b", &shared_prefix, &mut store)
        .expect("restore_prefix_from_store should succeed");
    assert_eq!(restored.total_blocks, PREFIX_BLOCKS);
    assert_eq!(restored.reused_blocks, PREFIX_BLOCKS);
    assert_eq!(restored.newly_allocated_blocks, 0);
    assert_eq!(cache.total_page_allocations(), allocations_before_evict);
    assert_eq!(cache.duplicate_page_allocations(), 0);
    assert!(
        store.last_restore_duration().as_millis() < MAX_TARGET_RESTORE_MS,
        "KvSnapshotStore restore took {} ms (>= {} ms)",
        store.last_restore_duration().as_millis(),
        MAX_TARGET_RESTORE_MS
    );
}

#[test]
fn test_radix_kv_cache_and_session_registry_tenant_scope_isolation() {
    use crate::{
        prefix_cache::{AdapterSetDigest, ConfigFingerprint},
        session::SessionRegistry,
        tiered_state::WarmStatePayload,
        types::{PrincipalScope, SessionId},
    };

    let tenant_a = PrincipalScope::Tenant("tenant-a".to_owned());
    let tenant_b = PrincipalScope::Tenant("tenant-b".to_owned());
    let shared_tokens: Vec<u32> = (1..=32).collect();
    let (sample_state, sample_logits) = WarmStatePayload {
        step: 32,
        token_history: shared_tokens.clone(),
        total_layers: 0,
        kda_layers: Vec::new(),
        mla_layers: Vec::new(),
        gqa_layers: Vec::new(),
        prev_topk: Vec::new(),
        last_logits_bf16: vec![half::bf16::from_f32(1.0); 8],
        predicted_experts: HashMap::new(),
        predicted_logits: HashMap::new(),
        last_hidden: Vec::new(),
        force_cpu: false,
    }
    .into_session_state();

    // 1. Direct RadixKvCache tenant isolation across snapshots and radix tree nodes.
    let mut cache = RadixKvCache::new();
    let sess_a_id = SessionId::new("sess_a");

    cache.insert_snapshot_for_session_scoped(
        sess_a_id.clone(),
        &tenant_a,
        &shared_tokens,
        AdapterSetDigest::EMPTY,
        sample_state.clone(),
        sample_logits.clone(),
    );

    assert!(
        cache
            .lookup_longest_prefix_linear_scoped(
                &tenant_a,
                &shared_tokens,
                AdapterSetDigest::EMPTY,
                1,
            )
            .forked
            .is_some(),
        "Tenant A must match its own cached prefix"
    );
    assert!(
        cache
            .lookup_longest_prefix_linear_scoped(
                &tenant_b,
                &shared_tokens,
                AdapterSetDigest::EMPTY,
                1,
            )
            .forked
            .is_none(),
        "Tenant B must NOT match Tenant A's cached prefix"
    );
    assert!(
        cache
            .fork_snapshot_scoped(&tenant_b, &shared_tokens, AdapterSetDigest::EMPTY)
            .is_none(),
        "Tenant B must NOT fork Tenant A's snapshot"
    );
    assert!(
        cache
            .fork_snapshot_scoped(&tenant_a, &shared_tokens, AdapterSetDigest::EMPTY)
            .is_some(),
        "Tenant A must fork its own snapshot"
    );

    // 2. SessionRegistry end-to-end tenant isolation (including RadixKvCache fallback path).
    let mut registry = SessionRegistry::new(16, Duration::from_mins(1));
    registry.insert_or_update_scoped(
        &sess_a_id,
        tenant_a.clone(),
        ConfigFingerprint::empty(),
        sample_state,
        sample_logits,
        Vec::new(),
    );

    let match_a = registry.find_best_prefix_match_scoped(
        &tenant_a,
        ConfigFingerprint::empty(),
        &shared_tokens,
    );
    assert!(
        match_a.is_some(),
        "Tenant A must find prefix match in SessionRegistry"
    );

    let match_b = registry.find_best_prefix_match_scoped(
        &tenant_b,
        ConfigFingerprint::empty(),
        &shared_tokens,
    );
    assert!(
        match_b.is_none(),
        "Tenant B must NOT match Tenant A's prefix via SessionRegistry or RadixKvCache"
    );
}
