// verification-level: V5
//! Prefix cache and session registry invariant tests (`docs/design/serve.md` §16.4.7, `L49.1`).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use flm_agent::TokenCount;
use flm_engine::SessionState;
use flm_model::{
    ModelConfig,
    model::LayerState,
    modules::kda::{KdaConvState, KdaRecurrentState},
};
use flm_runtime::{
    AnchorSnapshot, ConfigFingerprint, KvPageBlock, KvSnapshotStore, MemoryTrimLevel, PrefixCache,
    PrefixHash, PrefixMatchDecision, PrincipalScope, RADIX_BLOCK_TOKENS, RadixKvCache, SessionId,
    SessionRegistry, SessionTier, classify_prefix_match, common_prefix_length,
    compute_rolling_prefix_hashes, default_prefix_compatibility_key,
};

const TEST_VOCAB_SIZE: usize = 64;
const TEST_KDA_HEADS: usize = 4;
const TEST_KDA_HEAD_DIM: usize = 16;
const TEST_KDA_PROJ_DIM: usize = 64;
const INITIAL_SSM_VAL: f32 = 1.5;
const MUTATED_SSM_VAL: f32 = 99.0;
const COW_MUTATION_DELTA: f32 = 4.25;
const COW_NEW_PAGE_ID: u64 = 7777;

fn make_test_session_state(
    history: &[u32],
    ssm_fill: f32,
) -> Result<(SessionState, Vec<f32>), Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let mut state = SessionState::from_config(&config);
    state.step = history.len();
    state.token_history = history.to_vec();

    let mut ssm = KdaRecurrentState::with_dim(TEST_KDA_HEADS, TEST_KDA_HEAD_DIM);
    ssm.state.fill(ssm_fill);
    let mut conv_q = KdaConvState::with_dim(TEST_KDA_PROJ_DIM);
    conv_q.buffer.fill(ssm_fill);
    let conv_k = KdaConvState::with_dim(TEST_KDA_PROJ_DIM);
    let conv_v = KdaConvState::with_dim(TEST_KDA_PROJ_DIM);

    if let Some(first_layer) = state.model_state.layers.first_mut() {
        *first_layer = LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        };
    }

    let logits = vec![ssm_fill; TEST_VOCAB_SIZE];
    Ok((state, logits))
}

#[test]
fn test_prefix_hash_calculation_and_rolling() -> Result<(), Box<dyn std::error::Error>> {
    let tokens = [101_u32, 202, 303, 404];
    let rolling = compute_rolling_prefix_hashes(&tokens);
    assert_eq!(rolling.len(), tokens.len());

    for (idx, &hash) in rolling.iter().enumerate() {
        let slice = tokens.get(..=idx).ok_or("slice within bounds")?;
        let direct = PrefixHash::from_tokens(slice);
        assert_eq!(
            hash, direct,
            "rolling hash at index {idx} must match direct hash"
        );
    }

    let extended = rolling.get(2).ok_or("index 2 exists")?.extend(404);
    assert_eq!(extended, *rolling.get(3).ok_or("index 3 exists")?);
    Ok(())
}

#[test]
fn test_prefix_hash_equality_on_collision_avoidance() {
    let seq_a = [1_u32, 2, 3, 4];
    let seq_b = [1_u32, 2, 4, 3];
    let seq_c = [1_u32, 2, 3, 4, 5];

    let hash_a = PrefixHash::from_tokens(&seq_a);
    let hash_b = PrefixHash::from_tokens(&seq_b);
    let hash_c = PrefixHash::from_tokens(&seq_c);

    assert_ne!(
        hash_a, hash_b,
        "transposed tokens must produce distinct hashes"
    );
    assert_ne!(
        hash_a, hash_c,
        "extended sequence must produce distinct hash"
    );
    assert_eq!(common_prefix_length(&seq_a, &seq_b), 2);
}

#[test]
fn test_classify_prefix_match_decision() {
    let history = [10_u32, 20, 30];
    let exact_ext = [10_u32, 20, 30, 40, 50];
    let divergent = [10_u32, 20, 99, 40];
    let shorter = [10_u32, 20];
    let disjoint = [99_u32, 88, 77];

    let dec_ext = classify_prefix_match(&history, &exact_ext);
    assert!(dec_ext.is_extension());
    assert_eq!(
        dec_ext,
        PrefixMatchDecision::Extension {
            reused: TokenCount::new(3)
        }
    );

    let dec_div = classify_prefix_match(&history, &divergent);
    assert!(!dec_div.is_extension());
    assert_eq!(
        dec_div,
        PrefixMatchDecision::Divergent {
            matched: TokenCount::new(2),
            total: TokenCount::new(3),
        }
    );

    let dec_short = classify_prefix_match(&history, &shorter);
    assert!(!dec_short.is_extension());
    assert_eq!(
        dec_short,
        PrefixMatchDecision::Divergent {
            matched: TokenCount::new(2),
            total: TokenCount::new(3),
        }
    );

    let dec_miss = classify_prefix_match(&history, &disjoint);
    assert_eq!(dec_miss, PrefixMatchDecision::Miss);
}

#[test]
fn test_exact_prefix_extension_caching() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(8, Duration::from_mins(1));
    let sid = SessionId::new("sess-ext-1");
    let history = [11_u32, 22, 33, 44];
    let (state, logits) = make_test_session_state(&history, INITIAL_SSM_VAL)?;
    registry.insert_or_update(&sid, state, logits);

    let prompt = [11_u32, 22, 33, 44, 55, 66];
    let matched = registry
        .find_longest_prefix_match(&prompt)
        .ok_or("exact prefix extension must hit cache")?;
    assert_eq!(matched.0, sid);
    assert_eq!(matched.1, 4);
    assert_eq!(matched.2.token_history, history);
    Ok(())
}

#[test]
fn test_negative_caching_and_repeated_miss() {
    let temp_dir = std::env::temp_dir().join(format!("flm_test_neg_cache_{}", std::process::id()));
    let cache = PrefixCache::host_only();
    let missing_tokens = [7_u32, 8, 9];
    let missing_hash = PrefixHash::from_tokens(&missing_tokens);

    assert!(cache.get(missing_hash, &missing_tokens).is_none());
    assert!(cache.get(missing_hash, &missing_tokens).is_none());

    let decision = PrefixMatchDecision::NegativeCache;
    assert!(!decision.is_extension());
    assert!(decision.reused_tokens().is_none());

    let _cleanup = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn test_lru_eviction_strategy() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(2, Duration::from_mins(1));
    let s1 = SessionId::new("lru-1");
    let s2 = SessionId::new("lru-2");
    let s3 = SessionId::new("lru-3");

    let (st1, lg1) = make_test_session_state(&[1, 2], 1.0)?;
    let (st2, lg2) = make_test_session_state(&[3, 4], 2.0)?;
    let (st3, lg3) = make_test_session_state(&[5, 6], 3.0)?;

    registry.insert_or_update(&s1, st1, lg1);
    registry.insert_or_update(&s2, st2, lg2);
    // Touch s1 so s2 becomes the least-recently-used entry
    assert!(registry.get_mut(&s1).is_some());

    registry.insert_or_update(&s3, st3, lg3);
    assert_eq!(registry.active_count(), 2);
    assert!(
        registry.get(&s1).is_some(),
        "recently touched s1 must survive"
    );
    assert!(
        registry.get(&s3).is_some(),
        "newly inserted s3 must be resident"
    );
    assert!(
        registry.get(&s2).is_none(),
        "LRU session s2 must be evicted"
    );
    Ok(())
}

#[test]
fn test_find_prefix_match_exact_and_partial() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(8, Duration::from_mins(1));
    let sid = SessionId::new("sess-anchor-branch");

    let anchor_tokens = vec![10_u32, 20, 30];
    let (anchor_state, anchor_logits) = make_test_session_state(&anchor_tokens, INITIAL_SSM_VAL)?;
    let anchor = AnchorSnapshot::new_hot(anchor_state, anchor_logits);

    let head_tokens = vec![10_u32, 20, 30, 40, 50];
    let (head_state, head_logits) = make_test_session_state(&head_tokens, MUTATED_SSM_VAL)?;

    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::Loopback,
        ConfigFingerprint::empty(),
        head_state,
        head_logits,
        vec![anchor],
    );

    // Full extension matches session head (5 tokens)
    let outcome_head = registry.find_prefix_match(
        &PrincipalScope::Loopback,
        ConfigFingerprint::empty(),
        &[10, 20, 30, 40, 50, 60],
        TokenCount::new(1),
    );
    assert!(outcome_head.decision.is_extension());
    assert!(!outcome_head.is_anchor);
    assert_eq!(outcome_head.reused_tokens(), Some(TokenCount::new(5)));

    // Partial branch [10, 20, 30, 99] diverges from head but is an exact extension of the 3-token anchor
    let outcome_anchor = registry.find_prefix_match(
        &PrincipalScope::Loopback,
        ConfigFingerprint::empty(),
        &[10, 20, 30, 99],
        TokenCount::new(1),
    );
    assert!(outcome_anchor.decision.is_extension());
    assert!(outcome_anchor.is_anchor);
    assert_eq!(outcome_anchor.reused_tokens(), Some(TokenCount::new(3)));
    Ok(())
}

#[test]
fn test_divergent_prefix_discarded() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(4, Duration::from_mins(1));
    let sid = SessionId::new("sess-divergent");
    let (state, logits) = make_test_session_state(&[100_u32, 200, 300, 400], INITIAL_SSM_VAL)?;
    registry.insert_or_update(&sid, state, logits);

    // Divergent prompt [100, 200, 999, 400] cannot roll back KDA recurrent state without an anchor
    let outcome = registry.check_pinned_session_match(
        &sid,
        &PrincipalScope::Loopback,
        ConfigFingerprint::empty(),
        &[100, 200, 999, 400],
        TokenCount::new(1),
    );
    assert!(matches!(
        outcome.decision,
        PrefixMatchDecision::Divergent { .. }
    ));
    assert!(
        outcome.state.is_none(),
        "divergent KDA session state must never be returned for reuse"
    );
    Ok(())
}

#[test]
fn test_prefix_cache_cow_isolation() -> Result<(), Box<dyn std::error::Error>> {
    const SHARED_BLOCKS: usize = 4;
    let shared_tokens: Vec<u32> = (0..u32::try_from(SHARED_BLOCKS * RADIX_BLOCK_TOKENS)?)
        .map(|i| i + 1000)
        .collect();
    let conv_state = vec![0.5_f32; 32];
    let s_state = vec![1.25_f32; 64];

    let mut radix_cache = RadixKvCache::new();
    let suffixes = vec![
        vec![5001_u32; RADIX_BLOCK_TOKENS],
        vec![6001_u32; RADIX_BLOCK_TOKENS],
    ];
    let leases =
        radix_cache.fork_subagent_sessions(&shared_tokens, &suffixes, &conv_state, &s_state);
    let [lease_a, lease_b] = leases.as_slice() else {
        return Err("expected exactly 2 subagent leases".into());
    };

    assert_eq!(radix_cache.duplicate_page_allocations(), 0);
    assert_eq!(lease_a.reused_blocks, SHARED_BLOCKS);
    assert_eq!(lease_b.reused_blocks, SHARED_BLOCKS);

    // Both branches share identical Arc<KvPageBlock> pointers for all shared prefix blocks
    for idx in 0..SHARED_BLOCKS {
        let page_a = lease_a.gqa_pages.get(idx).ok_or("shared block A exists")?;
        let page_b = lease_b.gqa_pages.get(idx).ok_or("shared block B exists")?;
        assert!(
            Arc::ptr_eq(page_a, page_b),
            "shared prefix block {idx} must be zero-copy Arc-aliased before mutation"
        );
    }

    // Mutate branch A's first shared page via Copy-on-Write and verify branch B is completely isolated
    let mut branch_a_page0 = Arc::clone(lease_a.gqa_pages.first().ok_or("block 0 exists")?);
    let peer_branch_page0 = lease_b.gqa_pages.first().ok_or("block 0 exists")?;
    let original_b_digest = peer_branch_page0.page_digest;
    let original_b_page_id = peer_branch_page0.page_id;

    let did_allocate =
        KvPageBlock::mutate_cow(&mut branch_a_page0, COW_NEW_PAGE_ID, COW_MUTATION_DELTA);
    assert!(
        did_allocate,
        "mutating a shared KvPageBlock must trigger a CoW allocation"
    );
    assert_eq!(branch_a_page0.page_id, COW_NEW_PAGE_ID);
    assert_eq!(peer_branch_page0.page_id, original_b_page_id);
    assert!(!Arc::ptr_eq(&branch_a_page0, peer_branch_page0));

    let mutated_a_digest = branch_a_page0.page_digest;
    let current_b_digest = peer_branch_page0.page_digest;
    assert_eq!(
        mutated_a_digest,
        original_b_digest.mix_f32(COW_MUTATION_DELTA)
    );
    assert_eq!(
        current_b_digest, original_b_digest,
        "CoW mutation on branch A must not alter branch B's KV cache digest"
    );
    Ok(())
}

#[test]
fn test_prefix_cache_ssm_independence() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(8, Duration::from_mins(1));
    let parent_id = SessionId::new("parent-ssm-session");
    let prefix_tokens = [10_u32, 20, 30, 40];
    let (parent_state, parent_logits) = make_test_session_state(&prefix_tokens, INITIAL_SSM_VAL)?;
    registry.insert_or_update(&parent_id, parent_state, parent_logits);

    // Child 1 extends the prefix and mutates its cloned KDA recurrent SSM state
    let child1_prompt = [10_u32, 20, 30, 40, 50, 60];
    let (_, reused_len, mut child1_state, _) = registry
        .find_longest_prefix_match(&child1_prompt)
        .ok_or("child 1 must match parent prefix")?;
    assert_eq!(reused_len, prefix_tokens.len());

    if let Some(LayerState::Kda { conv_q, ssm, .. }) = child1_state.model_state.layers.first_mut() {
        ssm.state.fill(MUTATED_SSM_VAL);
        conv_q.buffer.fill(MUTATED_SSM_VAL);
    } else {
        return Err("expected LayerState::Kda in layer 0".into());
    }

    // Verify parent session in registry and a second child branching from the same prefix retain INITIAL_SSM_VAL
    let child2_prompt = [10_u32, 20, 30, 40, 70, 80];
    let (_, reused_len_2, child2_state, _) = registry
        .find_longest_prefix_match(&child2_prompt)
        .ok_or("child 2 must also match parent prefix")?;
    assert_eq!(reused_len_2, prefix_tokens.len());

    if let Some(LayerState::Kda { conv_q, ssm, .. }) = child2_state.model_state.layers.first() {
        assert!(
            ssm.state
                .iter()
                .all(|&v| (v - INITIAL_SSM_VAL).abs() < f32::EPSILON),
            "child 2 KDA recurrent ssm state must be independent of child 1 mutations"
        );
        assert!(
            conv_q
                .buffer
                .iter()
                .all(|&v| (v - INITIAL_SSM_VAL).abs() < f32::EPSILON),
            "child 2 KDA conv_q state must be independent of child 1 mutations"
        );
    } else {
        return Err("expected LayerState::Kda in child 2 layer 0".into());
    }
    Ok(())
}

#[test]
fn test_prefix_cache_eviction_safety() -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::new(3, Duration::from_millis(20));
    let leased_id = SessionId::new("leased-active-session");
    let idle_id_1 = SessionId::new("idle-session-1");
    let idle_id_2 = SessionId::new("idle-session-2");

    let (st_leased, lg_leased) = make_test_session_state(&[1_u32, 2, 3], INITIAL_SSM_VAL)?;
    let (st_idle1, lg_idle1) = make_test_session_state(&[4_u32, 5, 6], INITIAL_SSM_VAL)?;
    let (st_idle2, lg_idle2) = make_test_session_state(&[7_u32, 8, 9], INITIAL_SSM_VAL)?;

    registry.insert_or_update(&leased_id, st_leased, lg_leased);
    assert!(registry.acquire_lease(&leased_id));
    assert!(registry.is_leased(&leased_id));

    registry.insert_or_update(&idle_id_1, st_idle1, lg_idle1);
    registry.insert_or_update(&idle_id_2, st_idle2, lg_idle2);

    // 1. LRU eviction must skip the leased session even though it was inserted first
    let evicted = registry
        .evict_lru()
        .ok_or("an unleased session should be evicted")?;
    assert_eq!(
        evicted, idle_id_1,
        "evict_lru must skip leased_id and evict idle_id_1"
    );
    assert!(registry.get(&leased_id).is_some());

    // 2. Memory trim must demote unleased sessions to Cold while keeping leased session Hot
    let _report = registry.on_trim_memory(MemoryTrimLevel::RunningCritical);
    let leased_entry = registry
        .get(&leased_id)
        .ok_or("leased session must remain present")?;
    assert_eq!(
        leased_entry.tier(),
        SessionTier::Hot,
        "leased session must remain in Hot tier during aggressive memory trim"
    );
    let idle2_entry = registry
        .get(&idle_id_2)
        .ok_or("idle_id_2 still registered in Cold tier")?;
    assert_eq!(idle2_entry.tier(), SessionTier::Cold);

    // 3. TTL expiry sweep must also preserve the leased session while removing expired unleased sessions
    let future_instant = Instant::now() + Duration::from_secs(10);
    let expired_count = registry.evict_expired(future_instant);
    assert_eq!(expired_count, 1);
    assert!(registry.get(&idle_id_2).is_none());
    assert!(registry.get(&leased_id).is_some());

    // Once the lease is released, TTL expiry can reclaim the session cleanly
    registry.release_lease(&leased_id);
    assert!(!registry.is_leased(&leased_id));
    assert_eq!(registry.evict_expired(future_instant), 1);
    assert_eq!(registry.active_count(), 0);

    // Also verify RadixKvCache eviction and restoration safety via KvSnapshotStore
    let mut radix = RadixKvCache::new();
    let mut store = KvSnapshotStore::new(None);
    let block_tokens: Vec<u32> = (0..u32::try_from(RADIX_BLOCK_TOKENS)?).collect();
    let _lease = radix.insert_or_reuse_prefix(&block_tokens, &[1.0_f32; 8], &[2.0_f32; 8]);
    assert_eq!(radix.num_resident_nodes(), 1);

    let key = radix.evict_prefix_to_store("test-model", &block_tokens, &mut store)?;
    assert_ne!(key, "");
    assert_eq!(radix.num_resident_nodes(), 0);

    let restored = radix.restore_prefix_from_store("test-model", &block_tokens, &mut store)?;
    assert_eq!(restored.reused_blocks, 1);
    assert_eq!(radix.num_resident_nodes(), 1);
    Ok(())
}

#[test]
fn test_direct_to_device_and_opfs_16kib_aligned_4k_prefix_reload_under_2mib_heap_delta()
-> Result<(), Box<dyn std::error::Error>> {
    use flm_runtime::{
        MAX_PREFIX_RELOAD_HEAP_DELTA_BYTES, OPFS_REUSABLE_CHUNK_BYTES,
        PREFIX_RELOAD_ALIGNMENT_BYTES, PrefixIoBackend, reload_prefix_into_device_slice,
        save_prefix_safetensors,
    };

    let tmp_dir = tempfile::tempdir()?;
    let prefix_path = tmp_dir.path().join("prefix_4k.flmprefix");
    let compat_key = default_prefix_compatibility_key();

    // 4k-token prefix cache slice (1 MiB f32 = 262_144 floats, testing multiple 16 KiB chunks)
    let num_floats = 262_144usize;
    let payload: Vec<f32> = (0..num_floats)
        .map(|i| {
            f32::from(match u16::try_from(i % 1000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.00125
        })
        .collect();
    let written_bytes = save_prefix_safetensors(&prefix_path, &compat_key, &[4096, 64], &payload)?;
    assert!(written_bytes > num_floats * size_of::<f32>());

    // Reusable staging chunk (< 2 MiB) + pre-mapped device destination buffer
    let mut staging_buf = vec![0u8; OPFS_REUSABLE_CHUNK_BYTES];
    let mut device_mapped_out = vec![0.0f32; num_floats];

    let stats_direct = reload_prefix_into_device_slice(
        &prefix_path,
        &compat_key,
        PrefixIoBackend::DirectToDevice,
        &mut staging_buf,
        &mut device_mapped_out,
    )?;
    assert_eq!(stats_direct.backend, PrefixIoBackend::DirectToDevice);
    assert_eq!(
        stats_direct.payload_base_offset % PREFIX_RELOAD_ALIGNMENT_BYTES,
        0,
        "payload_base_offset must be 16 KiB-aligned"
    );
    assert!(
        stats_direct.peak_staging_bytes < MAX_PREFIX_RELOAD_HEAP_DELTA_BYTES,
        "peak staging heap delta {} B must stay strictly below 2 MiB ({} B)",
        stats_direct.peak_staging_bytes,
        MAX_PREFIX_RELOAD_HEAP_DELTA_BYTES
    );
    assert_eq!(device_mapped_out, payload);

    // Also verify PrefixIoBackend::Opfs chunked reload
    device_mapped_out.fill(0.0);
    let stats_opfs = reload_prefix_into_device_slice(
        &prefix_path,
        &compat_key,
        PrefixIoBackend::Opfs,
        &mut staging_buf,
        &mut device_mapped_out,
    )?;
    assert_eq!(stats_opfs.backend, PrefixIoBackend::Opfs);
    assert!(stats_opfs.peak_staging_bytes < MAX_PREFIX_RELOAD_HEAP_DELTA_BYTES);
    assert_eq!(device_mapped_out, payload);
    Ok(())
}

/// Peak RSS budget: < 5 MiB (single 4-token test session state in host memory).
#[test]
fn test_config_fingerprint_preserves_full_32_byte_adapter_digest_in_session_registry()
-> Result<(), Box<dyn std::error::Error>> {
    let adapter = flm_runtime::AdapterIdentity::from_adapter_bytes(b"lora-rank16-finance-v2");
    let true_digest = adapter.digest();
    assert_ne!(
        &true_digest.raw()[8..32],
        &[0_u8; 24],
        "SHA-256 AdapterSetDigest upper 24 bytes must be populated"
    );

    let fp = ConfigFingerprint::with_adapter_digest(0xCAFE_BABE_1234_5678, true_digest);
    assert_eq!(
        fp.adapter_digest(),
        true_digest,
        "ConfigFingerprint::adapter_digest() must return the full 32-byte SHA-256 AdapterSetDigest"
    );

    let mut registry = SessionRegistry::new(4, Duration::from_mins(1));
    let sid = SessionId::scoped("conv-ac-pc-12", "main", &fp);
    let prompt_tokens = [11_u32, 22, 33, 44];
    let (state, logits) = make_test_session_state(&prompt_tokens, INITIAL_SSM_VAL)?;
    registry.insert_or_update_scoped(
        &sid,
        PrincipalScope::Loopback,
        fp,
        state,
        logits,
        Vec::new(),
    );

    // Verify RadixKvCache indexed the entry under the true 32-byte SHA-256 AdapterSetDigest
    let forked_true = registry
        .radix_cache_mut()
        .fork_snapshot(&prompt_tokens, true_digest);
    assert!(
        forked_true.is_some(),
        "SessionRegistry must register radix entries under the true 32-byte SHA-256 AdapterSetDigest"
    );

    // Verify a legacy 8-byte truncated digest does NOT match
    let mut truncated = [0_u8; 32];
    truncated[..8].copy_from_slice(&fp.get().to_le_bytes());
    let forked_truncated = registry
        .radix_cache_mut()
        .fork_snapshot(&prompt_tokens, flm_runtime::AdapterSetDigest(truncated));
    assert!(
        forked_truncated.is_none(),
        "Legacy 8-byte truncated fingerprint digest must not match 32-byte SHA-256 radix entry"
    );
    Ok(())
}
