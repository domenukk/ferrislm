// verification-level: V5
//! Acceptance tests for `L180.F` Group 1:
//!
//! 1. `RadixKvCache` + `ShardedRadixKvCache` `(PrefixHash, TokenId, AdapterSetDigest)` edge & node
//!    scoping: KV blocks inserted under `LoRA` set A NEVER match or fork under `LoRA` set B or empty `[]`;
//!    distinct parent prefixes sharing trailing token IDs never collide; Hot->Warm demotion and
//!    eviction release pinned `Arc<SessionState>` snapshots in `RadixKvCache::snapshots`.
//! 2. `SessionRegistry` strict `max_hot_sessions` enforcement across ALL Warm/Cold -> Hot transitions
//!    (`promote_session_to_hot`, `insert_or_update_scoped`, `fork_session_prefix`, `resume_parent`).
//! 3. `GqaKvCache::fork_cow` `Arc`-backed fixed-size (`GQA_PAGE_TOKENS = 16`) page sharing (`0` flat-`Vec`
//!    deep copies, `CoW` tail detach on write), `1x` KDA recurrent/conv clone per fork, and real measured
//!    `ForkCowMetrics` (`mla_page_deep_copies`, `gqa_page_deep_copies`, `kda_state_clones`).
//! 4. Zero-copy 64-byte aligned binary `ColdSpillStore` (`COLD_SPILL_BINARY_MAGIC`, `MmapColdSpillView`,
//!    in-place `mmap` slice pointer residency, and fail-loud `CorruptedPrefix` on bit-flip corruption).
#![cfg(test)]

use std::{collections::HashMap, fs, path::Path, sync::Arc, time::Duration};

use flm_common::{KvPrecision, TokenId};
use flm_engine::{
    Engine, SessionState,
    device::{DevicePreference, select_compute_device},
};
use flm_model::{
    model::LayerState,
    modules::{
        gqa::{GqaKvCache, cache::GQA_PAGE_TOKENS},
        kda::Fp8E4m3Anchor,
        mla::MlaTokenDims,
    },
};
use flm_runtime::{
    PrincipalScope, RuntimeError, SessionId, SessionRegistry, SessionTier, StateTieringConfig,
    prefix_cache::{
        AdapterIdentity, ConfigFingerprint, PrefixHash, PrefixMatchDecision, RADIX_BLOCK_TOKENS,
        RadixEdgeKey, RadixKvCache, ShardedRadixConfig, ShardedRadixKvCache,
    },
    tiered_state::{
        COLD_SPILL_ALIGNMENT_BYTES, COLD_SPILL_BINARY_MAGIC, ColdSpillStore, ForkCowMetrics,
        TieredSessionState, WarmGqaLayer, WarmKdaLayer, WarmMlaLayer, WarmStatePayload,
    },
};
use tempfile::tempdir;

const KV_HEADS: usize = 4;
const HEAD_DIM: usize = 8;
const GQA_STRIDE: usize = KV_HEADS * HEAD_DIM;
const GQA_INITIAL_TOKENS: usize = GQA_PAGE_TOKENS * 2 + 5;
const PROMPT_LEN_48: usize = RADIX_BLOCK_TOKENS * 3;
const LOGIT_VOCAB: usize = 64;
const HIDDEN_DIM: usize = 32;
const KDA_CONV_LEN: usize = 48;
const KDA_SSM_LEN: usize = 256;
const MLA_PAGE_LEN: usize = 256 * 576;
const FLM_TINY_REL_DIR: &str = "../../models/flm-tiny";

type TestResult = Result<(), Box<dyn std::error::Error>>;
type TestResultWithVal<T> = Result<T, Box<dyn std::error::Error>>;

fn make_cpu_engine() -> TestResultWithVal<Engine> {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(FLM_TINY_REL_DIR);
    let dev = select_compute_device(DevicePreference::Cpu)?;
    Ok(Engine::load(dev, &model_dir)?)
}

fn low_u8(val: usize) -> u8 {
    u8::try_from(val & 0xFF).unwrap_or_else(|err| {
        tracing::error!("{err}");
        0
    })
}

fn make_adapter_digest(seed_byte: u8) -> [u8; 32] {
    let mut digest = [0_u8; 32];
    for (idx, slot) in digest.iter_mut().enumerate() {
        let offset = low_u8(idx);
        *slot = seed_byte.wrapping_mul(31).wrapping_add(offset);
    }
    digest
}

fn build_populated_gqa_cache(num_tokens: usize, tag_bias: f32) -> GqaKvCache {
    let mut gqa = GqaKvCache::new(KV_HEADS, HEAD_DIM);
    for tok_idx in 0..num_tokens {
        let tok_f = f32::from(low_u8(tok_idx));
        let k_tok: Vec<f32> = (0..GQA_STRIDE)
            .map(|lane| tag_bias + tok_f * 0.25 + f32::from(low_u8(lane)) * 0.01)
            .collect();
        let v_tok: Vec<f32> = (0..GQA_STRIDE)
            .map(|lane| -tag_bias - tok_f * 0.5 - f32::from(low_u8(lane)) * 0.02)
            .collect();
        gqa.append_token_f32(&k_tok, &v_tok);
    }
    gqa
}

fn build_hybrid_session_state(
    tokens: &[u32],
    num_kda_layers: usize,
    tag_bias: f32,
) -> (SessionState, Vec<f32>) {
    let mla_page: Arc<[f32]> = Arc::from(vec![0.5_f32 + tag_bias; MLA_PAGE_LEN].into_boxed_slice());
    let gqa_live = build_populated_gqa_cache(GQA_INITIAL_TOKENS, tag_bias);
    let k_flat = gqa_live.unpack_k_f32();
    let v_flat = gqa_live.unpack_v_f32();

    let mut kda_layers = Vec::with_capacity(num_kda_layers);
    for kda_idx in 0..num_kda_layers {
        let layer_idx = 2 + kda_idx;
        let scale = f32::from(u8::try_from(kda_idx + 1).unwrap_or(1));
        kda_layers.push(WarmKdaLayer {
            layer_idx,
            conv_q: vec![0.125_f32 * scale + tag_bias; KDA_CONV_LEN],
            conv_k: vec![0.25_f32 * scale + tag_bias; KDA_CONV_LEN],
            conv_v: vec![0.375_f32 * scale + tag_bias; KDA_CONV_LEN],
            ssm: vec![half::bf16::from_f32(0.5_f32 * scale + tag_bias); KDA_SSM_LEN],
            fp8_anchor: None,
        });
    }

    let total_layers = 2 + num_kda_layers;
    let payload = WarmStatePayload {
        step: tokens.len(),
        token_history: tokens.to_vec(),
        total_layers,
        kda_layers,
        mla_layers: vec![WarmMlaLayer {
            layer_idx: 0,
            pages: vec![mla_page],
            remainder: vec![0.75_f32; 576],
            dims: MlaTokenDims::EDGE0_8B,
            precision: KvPrecision::F32,
        }],
        gqa_layers: vec![WarmGqaLayer {
            layer_idx: 1,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            len: GQA_INITIAL_TOKENS,
            k: k_flat,
            v: v_flat,
            max_seq_len: 128,
            precision: KvPrecision::F32,
        }],
        prev_topk: vec![Some(vec![1, 3]), None],
        last_logits_bf16: (0..LOGIT_VOCAB)
            .map(|i| half::bf16::from_f32(f32::from(low_u8(i)) * 0.1 + tag_bias))
            .collect(),
        predicted_experts: HashMap::from([(0_usize, vec![2_usize, 5_usize])]),
        predicted_logits: HashMap::from([(0_usize, vec![0.2_f32, 0.8_f32])]),
        last_hidden: vec![0.33_f32 + tag_bias; HIDDEN_DIM],
        force_cpu: true,
    };
    payload.into_session_state()
}

fn tier_of(registry: &SessionRegistry, id: &SessionId) -> Option<SessionTier> {
    registry.get(id).map(flm_runtime::SessionEntry::tier)
}

#[test]
fn test_radix_and_sharded_adapter_edge_scoping_and_hot_demotion_releases_snapshots() -> TestResult {
    let adapter_a = AdapterIdentity::from_sha256(make_adapter_digest(0xA1));
    let adapter_b = AdapterIdentity::from_sha256(make_adapter_digest(0xB2));
    let adapter_none = AdapterIdentity::None;

    let tokens: Vec<u32> = (1..=u32::try_from(PROMPT_LEN_48)?).collect();
    let (state_a, logits_a) = build_hybrid_session_state(&tokens, 1, 1.0);

    // 1. Direct RadixKvCache `(PrefixHash, TokenId, AdapterSetDigest)` edge & snapshot isolation.
    let mut radix = RadixKvCache::new();
    let (hash_a, lease_a) = radix.insert_snapshot(&tokens, adapter_a.digest(), state_a, logits_a);
    assert_eq!(lease_a.total_blocks, 3);
    assert_ne!(hash_a, PrefixHash::from_adapter(adapter_a));

    let root_a = PrefixHash::from_adapter(adapter_a);
    let first_tok = TokenId::new(tokens[0]);
    assert!(
        radix
            .edge_target(root_a, first_tok, adapter_a.digest())
            .is_some(),
        "Adapter A root edge must resolve"
    );
    assert!(
        radix
            .fork_snapshot_cow(&tokens, adapter_a.digest())
            .is_some(),
        "Adapter A fork_snapshot_cow must hit"
    );

    // Adapter B and empty `[]` (AdapterIdentity::None) MUST NEVER match edges or fork snapshots from Adapter A!
    assert!(
        radix
            .edge_target(root_a, first_tok, adapter_b.digest())
            .is_none(),
        "Adapter B must never traverse edges computed under Adapter A"
    );
    assert!(
        !radix.has_edge(first_tok, adapter_b.digest()),
        "Adapter B must observe 0 edges when only Adapter A was inserted"
    );
    assert!(
        radix
            .fork_snapshot_cow(&tokens, adapter_b.digest())
            .is_none(),
        "Adapter B must never fork snapshots computed under Adapter A"
    );
    assert!(
        !radix.has_edge(first_tok, adapter_none.digest()),
        "Empty adapter set [] must observe 0 edges when only Adapter A was inserted"
    );
    assert!(
        radix
            .fork_snapshot_cow(&tokens, adapter_none.digest())
            .is_none(),
        "Empty adapter set [] must never fork snapshots computed under Adapter A"
    );

    // Verify RadixEdgeKey parent-prefix separation on shared trailing token IDs:
    // inserting `[10, 999]` and `[20, 999]` under Adapter A keeps distinct parent edges.
    let (s_branch1, l_branch1) = build_hybrid_session_state(&[10, 999], 1, 1.5);
    let (s_branch2, l_branch2) = build_hybrid_session_state(&[20, 999], 1, 2.5);
    let (h1, _) = radix.insert_snapshot(&[10, 999], adapter_a.digest(), s_branch1, l_branch1);
    let (h2, _) = radix.insert_snapshot(&[20, 999], adapter_a.digest(), s_branch2, l_branch2);
    assert_ne!(h1, h2);
    let p1 = root_a.extend(10);
    let p2 = root_a.extend(20);
    let shared_tok = TokenId::new(999);
    assert_ne!(
        RadixEdgeKey::new(p1, shared_tok, adapter_a.digest()),
        RadixEdgeKey::new(p2, shared_tok, adapter_a.digest())
    );
    assert_eq!(
        radix.edge_target(p1, shared_tok, adapter_a.digest()),
        Some(h1)
    );
    assert_eq!(
        radix.edge_target(p2, shared_tok, adapter_a.digest()),
        Some(h2)
    );

    // 2. ShardedRadixKvCache `(PageDigest, AdapterSetDigest)` isolation.
    let sharded = ShardedRadixKvCache::new(ShardedRadixConfig::default());
    let scope = PrincipalScope::Tenant("tenant-alpha".to_owned());
    let mut first_block = [0_u32; RADIX_BLOCK_TOKENS];
    first_block.copy_from_slice(&tokens[..RADIX_BLOCK_TOKENS]);
    let mut parent_digest = 0_u64;
    for (blk_idx, chunk) in tokens
        .as_chunks::<RADIX_BLOCK_TOKENS>()
        .0
        .iter()
        .enumerate()
    {
        let mut arr = [0_u32; RADIX_BLOCK_TOKENS];
        arr.copy_from_slice(chunk);
        let pd = sharded.insert_block_scoped(
            &scope,
            adapter_a.digest(),
            &first_block,
            parent_digest,
            blk_idx * RADIX_BLOCK_TOKENS,
            arr,
        )?;
        parent_digest = pd.0;
    }
    let sharded_hit_a = sharded.lookup_match_scoped(&scope, adapter_a.digest(), &tokens)?;
    assert!(
        matches!(sharded_hit_a, PrefixMatchDecision::Extension { reused } if reused.get() as usize == PROMPT_LEN_48),
        "ShardedRadixKvCache must hit under Adapter A, got: {sharded_hit_a:?}"
    );
    assert_eq!(
        sharded.lookup_match_scoped(&scope, adapter_b.digest(), &tokens)?,
        PrefixMatchDecision::Miss,
        "ShardedRadixKvCache must miss under Adapter B"
    );
    assert_eq!(
        sharded.lookup_match_scoped(&scope, adapter_none.digest(), &tokens)?,
        PrefixMatchDecision::Miss,
        "ShardedRadixKvCache must miss under empty adapter []"
    );

    // 3. SessionRegistry Hot->Warm demotion releases pinned Hot `Arc<SessionState>` in `RadixKvCache::snapshots`.
    let spill_dir = tempdir()?;
    let tiering = StateTieringConfig {
        max_hot_sessions: 1,
        max_warm_sessions: 4,
        spill_dir: Some(spill_dir.path().to_path_buf()),
        ..StateTieringConfig::default()
    };
    let mut registry = SessionRegistry::new(8, Duration::from_mins(10)).with_tiering(tiering);
    let engine = make_cpu_engine()?;
    let sid_1 = SessionId::new("hot_owner_1");
    let fp_a = ConfigFingerprint::default().with_mixed_adapter(adapter_a);
    let (s1_state, s1_logits) = build_hybrid_session_state(&tokens, 1, 2.0);
    registry.insert_or_update_scoped(&sid_1, scope, fp_a, s1_state, s1_logits, Vec::new());
    assert_eq!(registry.radix_cache().snapshots_len(), 1);
    assert!(registry.radix_cache().retained_hot_snapshot_bytes() > 0);

    // Demote sid_1 from Hot to Warm via `park_model_sessions` and verify `RadixKvCache::snapshots` is freed!
    let (parked, _op) = registry.park_model_sessions(&engine, "flm-tiny", fp_a, None)?;
    assert_eq!(parked.session_ids.len(), 1);
    assert_eq!(tier_of(&registry, &sid_1), Some(SessionTier::Warm));
    assert_eq!(
        registry.radix_cache().snapshots_len(),
        0,
        "Demoting the sole Hot owner to Warm MUST release pinned Arc<SessionState> in RadixKvCache::snapshots"
    );
    assert_eq!(
        registry.radix_cache().retained_hot_snapshot_bytes(),
        0,
        "Retained Hot snapshot bytes in RadixKvCache must drop to 0 on Hot->Warm demotion"
    );

    Ok(())
}

#[test]
fn test_max_hot_sessions_strictly_enforced_across_all_warm_and_cold_promotions() -> TestResult {
    let spill_dir = tempdir()?;
    let max_hot = 2_usize;
    let tiering = StateTieringConfig {
        max_hot_sessions: max_hot,
        max_warm_sessions: 2,
        spill_dir: Some(spill_dir.path().to_path_buf()),
        ..StateTieringConfig::default()
    };
    let mut registry = SessionRegistry::new(16, Duration::from_mins(10)).with_tiering(tiering);
    let engine = make_cpu_engine()?;

    let ids: Vec<SessionId> = (0..5)
        .map(|idx| SessionId::new(format!("sess_{idx}")))
        .collect();
    for (idx, sid) in ids.iter().enumerate() {
        let base_u32 = u32::try_from((idx + 1) * 100)?;
        let toks: Vec<u32> = (base_u32..base_u32 + 32).collect();
        let bias = f32::from(u8::try_from(idx + 1)?);
        let (st, lg) = build_hybrid_session_state(&toks, 1, bias);
        registry.insert_or_update(sid, st, lg);
        assert!(
            registry.tier_counts().hot <= max_hot,
            "insert_or_update({sid}) violated max_hot_sessions={max_hot}: {:?}",
            registry.tier_counts()
        );
    }

    // At this point: 2 Hot (sess_3, sess_4), 2 Warm (sess_1, sess_2), 1 Cold (sess_0).
    let initial_counts = registry.tier_counts();
    assert_eq!(initial_counts.hot, max_hot);
    assert_eq!(initial_counts.warm, 2);
    assert_eq!(initial_counts.cold, 1);

    // Path A: `promote_session_to_hot` on Warm session `sess_1`.
    {
        let (_st, _lg) = registry.promote_session_to_hot(&ids[1], &engine)?;
    }
    assert_eq!(
        registry.tier_counts().hot,
        max_hot,
        "promote_session_to_hot(Warm) must demote oldest unpinned Hot session first"
    );
    assert_eq!(tier_of(&registry, &ids[1]), Some(SessionTier::Hot));

    // Path B: `promote_session_to_hot` on Cold session `sess_0`.
    {
        let (_st, _lg) = registry.promote_session_to_hot(&ids[0], &engine)?;
    }
    assert_eq!(
        registry.tier_counts().hot,
        max_hot,
        "promote_session_to_hot(Cold) must enforce max_hot_sessions"
    );
    assert_eq!(tier_of(&registry, &ids[0]), Some(SessionTier::Hot));

    // Lease-pin `ids[0]` (`acquire_lease`) and verify promotion of Warm `ids[2]` evicts the unpinned Hot session (`ids[1]`), keeping `ids[0]` Hot!
    assert!(registry.acquire_lease(&ids[0]));
    {
        let (_st, _lg) = registry.promote_session_to_hot(&ids[2], &engine)?;
    }
    assert_eq!(registry.tier_counts().hot, max_hot);
    assert_eq!(
        tier_of(&registry, &ids[0]),
        Some(SessionTier::Hot),
        "Lease-pinned Hot session must not be demoted when an unpinned Hot victim exists"
    );
    assert_eq!(tier_of(&registry, &ids[2]), Some(SessionTier::Hot));
    registry.release_lease(&ids[0]);

    // Path C: `insert_or_update_scoped` updating a currently-Warm session (`ids[3]`) back to Hot.
    assert_ne!(tier_of(&registry, &ids[3]), Some(SessionTier::Hot));
    let updated_toks: Vec<u32> = (400..440).collect();
    let (st3, lg3) = build_hybrid_session_state(&updated_toks, 1, 9.0);
    registry.insert_or_update_scoped(
        &ids[3],
        PrincipalScope::default(),
        ConfigFingerprint::empty(),
        st3,
        lg3,
        Vec::new(),
    );
    assert_eq!(
        registry.tier_counts().hot,
        max_hot,
        "insert_or_update_scoped on Warm session must enforce max_hot_sessions"
    );
    assert_eq!(tier_of(&registry, &ids[3]), Some(SessionTier::Hot));

    // Path D: `fork_session_prefix` from a Warm parent (`ids[1]`) into a new child session.
    assert_eq!(tier_of(&registry, &ids[1]), Some(SessionTier::Warm));
    let child_sid = SessionId::new("forked_child_from_warm");
    assert!(registry.fork_session_prefix(&ids[1], &child_sid));
    assert_eq!(
        registry.tier_counts().hot,
        max_hot,
        "fork_session_prefix must enforce max_hot_sessions"
    );
    assert_eq!(tier_of(&registry, &child_sid), Some(SessionTier::Hot));

    // Path E: `yield_parent` + `resume_parent` when other Hot sessions filled capacity in the meantime.
    let parent_sid = child_sid;
    registry.yield_parent(&parent_sid);
    assert_eq!(
        tier_of(&registry, &parent_sid),
        Some(SessionTier::YieldedToChildren)
    );
    // Fill both Hot slots while parent is yielded:
    {
        let (_s1, _l1) = registry.promote_session_to_hot(&ids[1], &engine)?;
    }
    {
        let (_s2, _l2) = registry.promote_session_to_hot(&ids[2], &engine)?;
    }
    assert_eq!(registry.tier_counts().hot, max_hot);
    registry.resume_parent(&parent_sid);
    assert_eq!(
        registry.tier_counts().hot,
        max_hot,
        "resume_parent must enforce max_hot_sessions before promoting Warm parent back to Hot"
    );
    assert_eq!(tier_of(&registry, &parent_sid), Some(SessionTier::Hot));

    Ok(())
}

#[test]
fn test_gqa_paged_cow_tail_detach_and_single_kda_clone_metrics() -> TestResult {
    // 1. Direct GqaKvCache::fork_cow test: 2 sealed 16-token pages + 5-token partial tail.
    let parent_gqa = build_populated_gqa_cache(GQA_INITIAL_TOKENS, 3.0);
    let expected_parent_k = parent_gqa.unpack_k_f32();
    let expected_parent_v = parent_gqa.unpack_v_f32();

    let mut child_gqa = parent_gqa.fork_cow();
    assert!(
        child_gqa.is_paged_only(),
        "fork_cow child must use paged-only representation with 0 flat Vec<f32> deep copies"
    );
    assert_eq!(child_gqa.host_sealed_flat_page_copies(), 0);
    assert_eq!(child_gqa.prefix_k_pages().len(), 2);
    assert_eq!(child_gqa.prefix_v_pages().len(), 2);
    assert_eq!(child_gqa.len(), GQA_INITIAL_TOKENS);
    assert_eq!(child_gqa.unpack_k_f32(), expected_parent_k);
    assert_eq!(child_gqa.unpack_v_f32(), expected_parent_v);

    // Forking child_gqa again shares identical Arc<GqaKvPage> pointers AND identical tail Arc pointers!
    let grandchild_gqa = child_gqa.fork_cow();
    for page_idx in 0..2 {
        assert!(Arc::ptr_eq(
            &child_gqa.prefix_k_pages()[page_idx],
            &grandchild_gqa.prefix_k_pages()[page_idx]
        ));
        assert!(Arc::ptr_eq(
            &child_gqa.prefix_v_pages()[page_idx],
            &grandchild_gqa.prefix_v_pages()[page_idx]
        ));
    }
    assert!(Arc::ptr_eq(
        child_gqa.tail_k_arc(),
        grandchild_gqa.tail_k_arc()
    ));
    assert!(Arc::ptr_eq(
        child_gqa.tail_v_arc(),
        grandchild_gqa.tail_v_arc()
    ));

    // Mutate `child_gqa` by appending 12 new tokens (crossing the next 16-token seal boundary: 37 + 12 = 49 = 3*16 + 1).
    let mut expected_child_k = expected_parent_k.clone();
    let mut expected_child_v = expected_parent_v.clone();
    for extra in 0..12_u8 {
        let k_new = vec![10.0_f32 + f32::from(extra); GQA_STRIDE];
        let v_new = vec![-20.0_f32 - f32::from(extra); GQA_STRIDE];
        expected_child_k.extend_from_slice(&k_new);
        expected_child_v.extend_from_slice(&v_new);
        child_gqa.append_token_f32(&k_new, &v_new);
    }

    // Sealed pages 0 and 1 MUST still share `Arc::ptr_eq` with `grandchild_gqa`, while tail detached cleanly!
    for page_idx in 0..2 {
        assert!(
            Arc::ptr_eq(
                &child_gqa.prefix_k_pages()[page_idx],
                &grandchild_gqa.prefix_k_pages()[page_idx]
            ),
            "Sealed GQA page {page_idx} must remain Arc::ptr_eq shared after appending to child"
        );
        assert!(
            Arc::ptr_eq(
                &child_gqa.prefix_v_pages()[page_idx],
                &grandchild_gqa.prefix_v_pages()[page_idx]
            ),
            "Sealed GQA V page {page_idx} must remain Arc::ptr_eq shared after appending to child"
        );
    }
    assert_eq!(child_gqa.prefix_k_pages().len(), 3);
    assert!(!Arc::ptr_eq(
        child_gqa.tail_k_arc(),
        grandchild_gqa.tail_k_arc()
    ));
    assert_eq!(grandchild_gqa.unpack_k_f32(), expected_parent_k);
    assert_eq!(grandchild_gqa.unpack_v_f32(), expected_parent_v);
    assert_eq!(child_gqa.unpack_k_f32(), expected_child_k);
    assert_eq!(child_gqa.unpack_v_f32(), expected_child_v);

    // 2. Verify authentic ForkCowMetrics across 2 KDA layers + 1 MLA + 1 GQA layer (never hardcoded `kda_state_clones: 1`!).
    let tokens: Vec<u32> = (1..=48).collect();
    let (hybrid_2kda, logits_2kda) = build_hybrid_session_state(&tokens, 2, 4.0);
    let mut registry = SessionRegistry::new(8, Duration::from_mins(10));
    let sid = SessionId::new("hybrid_2kda_parent");
    registry.insert_or_update(&sid, hybrid_2kda, logits_2kda);

    let forked = registry
        .radix_cache_mut()
        .fork_snapshot_cow(&tokens, AdapterIdentity::None.digest())
        .ok_or("Expected fork_snapshot_cow hit")?;
    let (forked_state, _forked_logits, _lease, metrics) = forked;
    assert_eq!(
        metrics,
        ForkCowMetrics {
            mla_page_deep_copies: 0,
            gqa_page_deep_copies: 0,
            kda_state_clones: 2,
        },
        "ForkCowMetrics must measure 0 MLA deep copies, 0 GQA deep copies, and 2 KDA clones for a 2-KDA-layer model"
    );

    // Verify forked GQA layer inside SessionState shares `Arc::ptr_eq` with a second fork!
    let forked_2 = registry
        .radix_cache_mut()
        .fork_snapshot_cow(&tokens, AdapterIdentity::None.digest())
        .ok_or("Expected second fork_snapshot_cow hit")?;
    let (LayerState::Gqa(g1), LayerState::Gqa(g2)) = (
        &forked_state.model_state.layers[1],
        &forked_2.0.model_state.layers[1],
    ) else {
        return Err("Expected LayerState::Gqa at layer 1".into());
    };
    assert_eq!(g1.prefix_k_pages().len(), 2);
    for page_idx in 0..2 {
        assert!(Arc::ptr_eq(
            &g1.prefix_k_pages()[page_idx],
            &g2.prefix_k_pages()[page_idx]
        ));
        assert!(Arc::ptr_eq(
            &g1.prefix_v_pages()[page_idx],
            &g2.prefix_v_pages()[page_idx]
        ));
    }

    // Verify KDA layer states are isolated (mutating fork 1's KDA S matrix does not mutate fork 2).
    let mut forked_state_mut = forked_state;
    if let LayerState::Kda { ssm: ssm_1, .. } = &mut forked_state_mut.model_state.layers[2] {
        ssm_1.state[0] += 99.0;
    }
    if let (LayerState::Kda { ssm: ssm_1, .. }, LayerState::Kda { ssm: ssm_2, .. }) = (
        &forked_state_mut.model_state.layers[2],
        &forked_2.0.model_state.layers[2],
    ) {
        assert!(
            (ssm_1.state[0] - ssm_2.state[0]).abs() > 50.0,
            "Forked KDA recurrent S state must be isolated across branches"
        );
    } else {
        return Err("Expected LayerState::Kda at layer 2".into());
    }

    // Verify single-owner `take_hot_state_with_metrics` reports 0 copies across all 3 layer families!
    let spill_dir = tempdir()?;
    let spill_store = ColdSpillStore::new(Some(spill_dir.path().to_path_buf()));
    let mut single_owner = TieredSessionState::new_hot(forked_state_mut, vec![0.1; LOGIT_VOCAB]);
    let taken = single_owner
        .take_hot_state_with_metrics(&spill_store)?
        .ok_or("Expected take_hot_state_with_metrics Some")?;
    assert_eq!(
        taken.2,
        ForkCowMetrics {
            mla_page_deep_copies: 0,
            gqa_page_deep_copies: 0,
            kda_state_clones: 0,
        }
    );

    Ok(())
}

#[test]
fn test_cold_spill_store_zero_copy_aligned_binary_and_corruption_fail_loud() -> TestResult {
    let dir = tempdir()?;
    let store = ColdSpillStore::new(Some(dir.path().to_path_buf()));
    let sid = SessionId::new("cold_spill_zero_copy_session");

    let tokens: Vec<u32> = (10..58).collect();
    let (hot_state, logits) = build_hybrid_session_state(&tokens, 1, 2.5);
    let mut warm_payload = WarmStatePayload::from_hot(&hot_state, &logits);
    warm_payload.kda_layers[0].fp8_anchor = Some(Fp8E4m3Anchor {
        num_layers: 1,
        num_heads: 4,
        head_dim: 8,
        fp8_data: vec![0x3C_u8; 256],
        head_scales: vec![0.25_f32; 4],
    });

    let (spill_path, bytes_written) = store.spill(&sid, 0xCAFE_BABE_1234_5678, &warm_payload)?;
    assert!(bytes_written > COLD_SPILL_ALIGNMENT_BYTES);

    // 1. Verify raw file contains `COLD_SPILL_BINARY_MAGIC` (`FLMB\x02`) and ZERO JSON warm-payload keys!
    let raw_file_bytes = fs::read(&spill_path)?;
    assert!(
        raw_file_bytes
            .windows(COLD_SPILL_BINARY_MAGIC.len())
            .any(|w| w == COLD_SPILL_BINARY_MAGIC),
        "Spilled .flmprefix must contain binary COLD_SPILL_BINARY_MAGIC header"
    );
    for forbidden_json_marker in [
        b"\"token_history\"".as_slice(),
        b"\"kda_layers\"".as_slice(),
        b"\"mla_layers\"".as_slice(),
        b"\"gqa_layers\"".as_slice(),
    ] {
        assert!(
            !raw_file_bytes
                .windows(forbidden_json_marker.len())
                .any(|w| w == forbidden_json_marker),
            "ColdSpillStore must NOT serialize WarmStatePayload via serde_json!"
        );
    }

    // 2. Open via `open_zero_copy` and verify every borrowed slice points directly inside the mmap range
    //    at a 64-byte aligned address (`0` heap copies on view open).
    let view = store.open_zero_copy(&spill_path)?;
    assert_eq!(view.header().magic, COLD_SPILL_BINARY_MAGIC);
    assert_eq!(
        usize::try_from(view.header().directory_offset)? % COLD_SPILL_ALIGNMENT_BYTES,
        0
    );

    let mmap_range = view.payload_addr_range()?;
    let assert_in_mmap_aligned = |ptr_addr: usize, label: &str| {
        assert!(
            mmap_range.contains(&ptr_addr),
            "{label} slice pointer {ptr_addr:#x} must reside directly inside mmap range {mmap_range:#x?}"
        );
        assert_eq!(
            ptr_addr % COLD_SPILL_ALIGNMENT_BYTES,
            0,
            "{label} slice pointer {ptr_addr:#x} must be 64-byte aligned"
        );
    };

    let tok_slice = view.token_history()?;
    assert_eq!(tok_slice, tokens.as_slice());
    assert_in_mmap_aligned(tok_slice.as_ptr().addr(), "token_history");

    let logits_slice = view.last_logits_bf16()?;
    assert_eq!(logits_slice, warm_payload.last_logits_bf16.as_slice());
    assert_in_mmap_aligned(logits_slice.as_ptr().addr(), "last_logits_bf16");

    let hidden_slice = view.last_hidden()?;
    assert_eq!(hidden_slice, warm_payload.last_hidden.as_slice());
    assert_in_mmap_aligned(hidden_slice.as_ptr().addr(), "last_hidden");

    let mla_page_0 = view.mla_page_slice(0, 0)?;
    assert_eq!(mla_page_0, warm_payload.mla_layers[0].pages[0].as_ref());
    assert_in_mmap_aligned(mla_page_0.as_ptr().addr(), "mla_page_0");

    let kda_view = view.kda_layer_view(0)?;
    assert_eq!(kda_view.ssm, warm_payload.kda_layers[0].ssm.as_slice());
    assert_in_mmap_aligned(kda_view.ssm.as_ptr().addr(), "kda_ssm");
    assert_in_mmap_aligned(kda_view.conv_q.as_ptr().addr(), "kda_conv_q");

    let (gqa_keys_slice, gqa_vals_slice) = view.gqa_kv_slices(0)?;
    assert_eq!(gqa_keys_slice, warm_payload.gqa_layers[0].k.as_slice());
    assert_eq!(gqa_vals_slice, warm_payload.gqa_layers[0].v.as_slice());
    assert_in_mmap_aligned(gqa_keys_slice.as_ptr().addr(), "gqa_k");
    assert_in_mmap_aligned(gqa_vals_slice.as_ptr().addr(), "gqa_v");
    drop(view);

    // 3. Full round-trip equality via `store.load`.
    let reloaded = store.load(&spill_path)?;
    assert_eq!(reloaded.step, warm_payload.step);
    assert_eq!(reloaded.token_history, warm_payload.token_history);
    assert_eq!(reloaded.last_logits_bf16, warm_payload.last_logits_bf16);
    assert_eq!(reloaded.last_hidden, warm_payload.last_hidden);
    assert_eq!(reloaded.prev_topk, warm_payload.prev_topk);
    assert_eq!(reloaded.predicted_experts, warm_payload.predicted_experts);
    assert_eq!(reloaded.predicted_logits, warm_payload.predicted_logits);
    assert_eq!(
        reloaded.mla_layers[0].pages[0].as_ref(),
        warm_payload.mla_layers[0].pages[0].as_ref()
    );
    assert_eq!(reloaded.gqa_layers[0].k, warm_payload.gqa_layers[0].k);
    assert_eq!(reloaded.gqa_layers[0].v, warm_payload.gqa_layers[0].v);
    assert_eq!(reloaded.kda_layers[0].ssm, warm_payload.kda_layers[0].ssm);
    let reloaded_fp8 = reloaded.kda_layers[0]
        .fp8_anchor
        .as_ref()
        .ok_or("Expected reloaded fp8_anchor")?;
    assert_eq!(reloaded_fp8.fp8_data.len(), 256);

    // 4. Bit-flip corruption inside binary tensor body MUST fail loud with `RuntimeError::CorruptedPrefix`.
    let corrupt_path = dir.path().join("corrupted_spill.flmprefix");
    let mut corrupted_bytes = raw_file_bytes;
    let flip_idx = corrupted_bytes.len().saturating_sub(128);
    corrupted_bytes[flip_idx] ^= 0x5A;
    fs::write(&corrupt_path, &corrupted_bytes)?;

    let Err(err) = store.open_zero_copy(&corrupt_path) else {
        return Err("Corrupted .flmprefix must fail open_zero_copy".into());
    };
    assert!(
        matches!(err, RuntimeError::CorruptedPrefix(_)),
        "Expected RuntimeError::CorruptedPrefix on payload bit-flip, got: {err:?}"
    );

    Ok(())
}
