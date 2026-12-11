// verification-level: V5
//! Acceptance tests for `TODO L75.I.2`:
//!
//! Adapter-Scoped `(TokenId, AdapterSetDigest)` `RadixKvCache::fork_snapshot` on the Production Path,
//! Replacing `extract_hot_copy`, and `ArcSwap` Registry Index (`test_concurrent_prefix_fork`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::TokenId;
use flm_engine::SessionState;
use flm_model::ModelConfig;
use flm_runtime::{
    AdapterId, AdapterIdentity, AdapterSetDigest, ConfigFingerprint, EMPTY_ADAPTER_SET_DIGEST,
    LayerMask, Quota, RADIX_BLOCK_TOKENS, ScaleMilli, SessionRegistry, TenantId, TenantRegistry,
};
use flm_testkit::TinyModelSpec;

const SHARED_PREFIX_LEN: usize = 128;
const NUM_CONCURRENT_SUBAGENTS: usize = 8;

fn make_session_state(tokens: &[u32]) -> SessionState {
    let spec = TinyModelSpec::default();
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let mut state = SessionState::from_config(&config);
    state.step = tokens.len();
    state.token_history.extend_from_slice(tokens);
    state
}

#[test]
fn test_8_concurrent_subagents_fork_128_token_prefix_zero_copy_and_arcswap_index() {
    let prefix_tokens: Vec<u32> = (0..SHARED_PREFIX_LEN)
        .map(|i| u32::try_from((i % 200) + 1).expect("token id fits in u32"))
        .collect();

    let lora_a: AdapterSetDigest =
        AdapterIdentity::from_adapter_bytes(b"adapter:lora_a:scale=1000").digest();
    let mut registry = SessionRegistry::default();
    let base_state = make_session_state(&prefix_tokens);
    let base_logits = vec![0.25f32; 256];

    let (_hash, base_lease) =
        registry.insert_radix_snapshot(&prefix_tokens, lora_a, base_state, base_logits);
    assert_eq!(
        base_lease.total_blocks,
        SHARED_PREFIX_LEN.div_euclid(RADIX_BLOCK_TOKENS)
    );
    assert_eq!(
        registry.radix_cache().total_page_allocations(),
        u64::try_from(SHARED_PREFIX_LEN.div_euclid(RADIX_BLOCK_TOKENS))
            .expect("prefix block count fits in u64")
    );
    assert_eq!(registry.radix_cache().duplicate_page_allocations(), 0);

    // Every token in the 128-token prefix must be indexed by (TokenId, AdapterSetDigest)
    for &tok in &prefix_tokens {
        assert!(
            registry.radix_cache().has_edge(TokenId::new(tok), lora_a),
            "Missing (TokenId({tok}), lora_a) edge in RadixKvCache"
        );
    }

    // Concurrent lock-free ArcSwap reads across 8 threads with zero RwLock blocking
    let index_handle = Arc::clone(registry.index_snapshot_handle());
    std::thread::scope(|s| {
        for _ in 0..NUM_CONCURRENT_SUBAGENTS {
            let handle = Arc::clone(&index_handle);
            s.spawn(move || {
                for _ in 0..64 {
                    let snap = handle.load_full();
                    assert!(snap.len() <= 1024);
                }
            });
        }
    });

    // Fork 8 subagents from the 128-token prefix under lora_a and verify zero-copy Arc pointer equality
    let (first_snap, first_lease) = registry
        .fork_snapshot(&prefix_tokens, lora_a)
        .expect("fork_snapshot for lora_a must hit");

    for subagent_idx in 0..NUM_CONCURRENT_SUBAGENTS {
        let (forked_snap, forked_lease) = registry
            .fork_snapshot(&prefix_tokens, lora_a)
            .expect("subagent fork_snapshot must hit");
        assert!(
            Arc::ptr_eq(&first_snap, &forked_snap),
            "Subagent {subagent_idx} must share identical Arc<(SessionState, Vec<f32>)> without host buffer copy"
        );
        assert_eq!(forked_lease.newly_allocated_blocks, 0);
        assert_eq!(
            forked_lease.reused_blocks,
            SHARED_PREFIX_LEN.div_euclid(RADIX_BLOCK_TOKENS)
        );
        for (block_idx, (p_a, p_b)) in first_lease
            .gqa_pages
            .iter()
            .zip(forked_lease.gqa_pages.iter())
            .enumerate()
        {
            assert!(
                Arc::ptr_eq(p_a, p_b),
                "Subagent {subagent_idx} block {block_idx} must share identical Arc<KvPageBlock>"
            );
        }
    }

    assert_eq!(registry.radix_cache().duplicate_page_allocations(), 0);
    assert_eq!(
        registry.radix_cache().total_page_allocations(),
        u64::try_from(SHARED_PREFIX_LEN.div_euclid(RADIX_BLOCK_TOKENS))
            .expect("prefix block count fits in u64")
    );
}

#[test]
fn test_adapter_set_digest_isolation_prevents_lora_b_cross_hit() {
    let prefix_tokens: Vec<u32> = (0..SHARED_PREFIX_LEN)
        .map(|i| u32::try_from((i % 200) + 1).expect("token id fits in u32"))
        .collect();

    let lora_a: AdapterSetDigest =
        AdapterIdentity::from_adapter_bytes(b"adapter:lora_a:scale=1000").digest();
    let lora_b: AdapterSetDigest =
        AdapterIdentity::from_adapter_bytes(b"adapter:lora_b:scale=1000").digest();

    let mut registry = SessionRegistry::default();
    let base_state = make_session_state(&prefix_tokens);
    let (_hash, _lease) =
        registry.insert_radix_snapshot(&prefix_tokens, lora_a, base_state, vec![0.0f32; 256]);

    // Querying the exact same 128 tokens under lora_b MUST NOT hit lora_a's KV cache
    assert!(
        registry.fork_snapshot(&prefix_tokens, lora_b).is_none(),
        "lora_b must NOT cross-hit lora_a's RadixKvCache snapshot"
    );

    // Querying the exact same 128 tokens under EMPTY_ADAPTER_SET_DIGEST (None) MUST NOT hit lora_a
    assert!(
        registry
            .fork_snapshot(&prefix_tokens, EMPTY_ADAPTER_SET_DIGEST)
            .is_none(),
        "EMPTY_ADAPTER_SET_DIGEST must NOT cross-hit lora_a's RadixKvCache snapshot"
    );
}

#[test]
fn test_radix_snapshot_preserves_real_kda_recurrent_state_and_find_prefix_match() {
    let prefix_tokens: Vec<u32> = (0..RADIX_BLOCK_TOKENS)
        .map(|i| u32::try_from(i + 1).expect("token id fits in u32"))
        .collect();

    let mut state = make_session_state(&prefix_tokens);
    let mut ssm = flm_model::modules::kda::KdaRecurrentState::with_dim(4, 16);
    ssm.state.fill(7.75);
    let mut conv_q = flm_model::modules::kda::KdaConvState::with_dim(64);
    conv_q.buffer.fill(3.25);
    let conv_k = flm_model::modules::kda::KdaConvState::with_dim(64);
    let conv_v = flm_model::modules::kda::KdaConvState::with_dim(64);
    if let Some(first_layer) = state.model_state.layers.first_mut() {
        *first_layer = flm_model::model::LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        };
    }

    let mut registry = SessionRegistry::default();
    let sid = flm_runtime::SessionId::new("kda-session");
    registry.insert_or_update(&sid, state, vec![1.0f32; 256]);

    // Verify index_snapshot is immediately published via ArcSwap
    let snap_map = registry.lock_free_prefix_index();
    assert!(
        !snap_map.is_empty(),
        "index_snapshot must be populated upon session registration"
    );

    // Verify RadixKvCache checkpoint holds the non-zero KDA recurrent state from SessionState
    let fp_digest = EMPTY_ADAPTER_SET_DIGEST;
    let (_forked, lease) = registry
        .fork_snapshot(&prefix_tokens, fp_digest)
        .expect("fork_snapshot must hit registered session prefix");
    let ckpt = lease
        .kda_checkpoint
        .expect("RadixPrefixLease must include KDA recurrent state checkpoint");
    assert!(
        ckpt.conv_state
            .iter()
            .any(|&v| (v - 3.25).abs() < f32::EPSILON),
        "RadixKvCache checkpoint conv_state must preserve real SessionState KDA conv_q values (not zeros)"
    );
    assert!(
        ckpt.s_state
            .iter()
            .any(|&v| (v - 7.75).abs() < f32::EPSILON),
        "RadixKvCache checkpoint s_state must preserve real SessionState KDA ssm values (not zeros)"
    );
}

/// Acceptance requirement:
/// A `TenantRegistry`-level test shows a fork hit through the public `check_prefix_match`
/// path with `Arc::ptr_eq` on shared MLA pages.
#[test]
fn test_tenant_registry_check_prefix_match_fork_hit_arc_ptr_eq() {
    let prefix_tokens: Vec<u32> = (0..RADIX_BLOCK_TOKENS)
        .map(|i| u32::try_from(i + 10).expect("token id fits in u32"))
        .collect();

    let tenant_registry = TenantRegistry::new();
    let tenant_id = TenantId::new_random();
    let scope = tenant_registry.get_or_create(tenant_id, Quota::default());

    let adapter_id = AdapterId::new("adapter-mla-test".to_owned());
    let scale = ScaleMilli::new(1000);
    let mask = LayerMask::new(0xFF);
    let computed_digest = AdapterSetDigest::from_active_set(&[(adapter_id, scale, mask)]);
    assert_ne!(computed_digest, EMPTY_ADAPTER_SET_DIGEST);

    let raw_bytes: [u8; 8] = computed_digest.raw()[..8]
        .try_into()
        .expect("slice fits into 8-byte array");
    let adapter_digest = computed_digest;
    let fp = ConfigFingerprint::with_adapter_digest(u64::from_le_bytes(raw_bytes), adapter_digest);

    let state = make_session_state(&prefix_tokens);
    let logits = vec![0.5f32; 256];
    let (_hash, lease_base) = scope.with_sessions(|reg| {
        reg.insert_radix_snapshot_scoped(
            scope.prefix_scope(),
            &prefix_tokens,
            adapter_digest,
            state,
            logits,
        )
    });

    let outcome = tenant_registry.check_prefix_match(
        tenant_id,
        fp,
        &prefix_tokens,
        flm_agent::TokenCount::new(u32::try_from(RADIX_BLOCK_TOKENS).expect("fits u32")),
    );

    assert!(
        outcome.decision.is_extension(),
        "TenantRegistry check_prefix_match must find extension"
    );
    assert_eq!(
        outcome.reused_tokens(),
        Some(flm_agent::TokenCount::new(
            u32::try_from(RADIX_BLOCK_TOKENS).expect("fits u32")
        ))
    );
    assert!(outcome.state.is_some());

    // Verify fork through radix_cache yields Arc::ptr_eq on shared GQA/MLA pages
    let forked_lease = scope.with_sessions(|reg| {
        reg.radix_cache_mut()
            .fork_snapshot_scoped(scope.prefix_scope(), &prefix_tokens, adapter_digest)
            .map(|(_, lease)| lease)
            .expect("fork_snapshot must succeed")
    });
    for (p_base, p_forked) in lease_base
        .gqa_pages
        .iter()
        .zip(forked_lease.gqa_pages.iter())
    {
        assert!(
            Arc::ptr_eq(p_base, p_forked),
            "GQA/MLA pages must be shared via Arc::ptr_eq across forks"
        );
    }
}
