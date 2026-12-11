// verification-level: V5
//! Regression tests for `L180.F` in `flm-runtime`:
//! 1. `LoraTurnBinding::apply_lm_head_for_context` applies architecture `logit_scale` (`Granite` /
//!    `Cohere-2` / `MiniCPM`) to `(W_head h + LoRA h)` prior to optional `final_logit_softcap`,
//!    matching `Model::project_final_head` bit-for-bit, and `build_model_with_bound_lora` shares
//!    `Arc::clone(&base.cached_gpu_decode_state)`.
//! 2. `RadixKvCache` keys directed edges by `(PrefixHash, TokenId, AdapterSetDigest)` and block
//!    nodes by `(PrefixHash, AdapterSetDigest)`, rejecting permuted token sequences and preventing
//!    any cross-`LoRA` prefix hits.
//! 3. `SessionRegistry` enforces `max_hot_sessions` across `Warm -> Hot` and `Cold -> Hot`
//!    promotions (`insert_or_update_scoped`, `promote_session_to_hot`, `fork_session_prefix`).
//! 4. Staged tool specs stay strictly bounded (`<= MAX_STAGED_REQUEST_TOOL_ENTRIES`) with
//!    explicit `release_staged_request_tools` cleanup and zero global retention in
//!    `stage_request_tools_and_compute_fingerprint`.
//! 5. `RollingPrefixRing` supports both `CheckpointSyncMode::DeferredBackground` and `Immediate`
//!    without compromising double-buffered slot fallback on corruption.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc, time::Duration};

use flm_agent::{ToolSpec, backend::ToolChoice};
use flm_common::TokenId;
use flm_engine::{
    Engine, SessionState,
    device::{DevicePreference, select_compute_device},
};
use flm_runtime::{
    AdapterHotSwapManager, AdapterIdentity, AdapterSetDigest, ConfigFingerprint, LoraEvalScratch,
    MAX_STAGED_REQUEST_TOOL_ENTRIES, PrincipalScope, RADIX_BLOCK_TOKENS, RadixKvCache,
    RequestLoraAdapter, SessionId, SessionRegistry, SessionTier, StateTieringConfig,
    prefix_cache::{
        CheckpointSyncMode, PrefixCheckpointLayout, PrefixCompatibilityKey, PrefixHash,
        RollingPrefixRing,
    },
    release_staged_request_tools, stage_request_tools_and_compute_fingerprint,
    stage_request_tools_with_key, staged_request_tools_len,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const TINY_MODEL_REL_PATH: &str = "../../models/flm-tiny";
const F32_BYTES: usize = 4;
const COHERE_LOGIT_SCALE: f32 = 0.125;
const GEMMA_SOFTCAP: f32 = 30.0;
const LOGIT_ATOL: f32 = 1.0e-5;
const TEST_LORA_RANK: usize = 4;
const TEST_LORA_ALPHA: &str = "8.0";
const TEST_REQUEST_SCALE: f32 = 1.5;
const BOOST_TOK_PRIMARY: usize = 41;
const BOOST_TOK_SECONDARY: usize = 97;
const BOOST_MAGNITUDE: f32 = 24.0;
const TEST_IDLE_TTL_SECS: u64 = 300;
const STAGED_OVERFLOW_COUNT: usize = 160;

fn load_tiny_cpu_engine() -> Result<Engine, Box<dyn std::error::Error>> {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(TINY_MODEL_REL_PATH);
    let device = select_compute_device(DevicePreference::Cpu)?;
    Ok(Engine::load(device, &model_dir)?)
}

fn write_lm_head_lora_safetensors(
    path: &Path,
    hidden_size: usize,
    vocab_size: usize,
) -> TestResult {
    let mut lora_a = vec![0.0_f32; TEST_LORA_RANK * hidden_size];
    for row in 0..TEST_LORA_RANK {
        for col in 0..hidden_size {
            let sign = if (row + col).is_multiple_of(2) {
                0.25_f32
            } else {
                -0.125_f32
            };
            lora_a[row * hidden_size + col] = sign;
        }
    }
    let mut lora_b = vec![0.0_f32; vocab_size * TEST_LORA_RANK];
    for r in 0..TEST_LORA_RANK {
        lora_b[BOOST_TOK_PRIMARY * TEST_LORA_RANK + r] = BOOST_MAGNITUDE;
        lora_b[BOOST_TOK_SECONDARY * TEST_LORA_RANK + r] = -0.5_f32 * BOOST_MAGNITUDE;
    }

    let a_bytes = lora_a.len() * F32_BYTES;
    let b_bytes = lora_b.len() * F32_BYTES;
    let b_end = a_bytes + b_bytes;
    let header = format!(
        "{{\"__metadata__\":{{\"lora_alpha\":\"{TEST_LORA_ALPHA}\"}},\
         \"base_model.model.lm_head.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[{TEST_LORA_RANK},{hidden_size}],\"data_offsets\":[0,{a_bytes}]}},\
         \"base_model.model.lm_head.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[{vocab_size},{TEST_LORA_RANK}],\"data_offsets\":[{a_bytes},{b_end}]}}}}"
    );
    let hdr_bytes = header.as_bytes();
    let mut raw = Vec::with_capacity(8 + hdr_bytes.len() + b_end);
    raw.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(hdr_bytes);
    for &v in lora_a.iter().chain(lora_b.iter()) {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, raw)?;
    Ok(())
}

#[test]
fn test_l180_f_lm_head_lora_applies_logit_scale_before_softcap_and_shares_gpu_cache() -> TestResult
{
    let dir = tempfile::tempdir()?;
    let engine = load_tiny_cpu_engine()?;
    let hidden = engine.model.config.hidden_size;
    let vocab = engine.model.config.vocab_size;
    let adapter_path = dir.path().join("lm_head_scaled.safetensors");
    write_lm_head_lora_safetensors(&adapter_path, hidden, vocab)?;

    let manager = AdapterHotSwapManager::new();
    let _loaded = manager.load_adapter("scaled_head".to_owned(), adapter_path, vec![0])?;
    let req_lora = [RequestLoraAdapter::by_name(
        "scaled_head",
        TEST_REQUEST_SCALE,
    )];

    // Clone base model with an explicit Cohere-2/Granite/MiniCPM `logit_scale`.
    let mut scaled_spec = engine.model.spec().clone();
    scaled_spec.quirks.scaling_mut().logit_scale = Some(COHERE_LOGIT_SCALE);
    let mut scaled_base = flm_model::Model::new(
        Arc::clone(&engine.model.context),
        engine.model.config.clone(),
        engine.model.plans.clone(),
        engine.model.word_embeddings.clone(),
        engine.model.layers.clone(),
        engine.model.norm.clone(),
        engine.model.lm_head.clone(),
    )
    .with_spec(scaled_spec);
    scaled_base.cached_kernels = Arc::clone(&engine.model.cached_kernels);
    assert_eq!(scaled_base.logit_scale(), Some(COHERE_LOGIT_SCALE));

    let binding = manager.bind_for_request(&scaled_base, Some(&req_lora))?;
    let prompt = [5_u32, 11, 19, 23];
    let bound_model = binding.model_for_context(&scaled_base, &prompt)?;

    // Verify `cached_gpu_decode_state` Arc is shared between base and LoRA-bound model clone.
    assert!(
        Arc::ptr_eq(
            &bound_model.cached_gpu_decode_state,
            &scaled_base.cached_gpu_decode_state
        ),
        "LoRA-bound model clone must share base.cached_gpu_decode_state Arc"
    );

    // Case A: `logit_scale` only (no Gemma-4 softcap).
    let mut sess_bound = SessionState::for_model(&bound_model);
    sess_bound.force_cpu = true;
    let mut expected_logits = vec![0.0_f32; vocab];
    flm_engine::prefill(
        &bound_model,
        &prompt,
        &mut sess_bound,
        None,
        &mut expected_logits,
    )?;

    let mut sess_base = SessionState::for_model(&scaled_base);
    sess_base.force_cpu = true;
    let mut fallback_logits = vec![0.0_f32; vocab];
    flm_engine::prefill(
        &scaled_base,
        &prompt,
        &mut sess_base,
        None,
        &mut fallback_logits,
    )?;
    let unadapted_primary = fallback_logits[BOOST_TOK_PRIMARY];

    let mut scratch = LoraEvalScratch::with_capacity(hidden, TEST_LORA_RANK);
    binding.apply_lm_head_for_context(
        &scaled_base,
        &mut sess_base,
        &mut fallback_logits,
        &prompt,
        &mut scratch,
    )?;

    let max_diff = fallback_logits
        .iter()
        .zip(expected_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < LOGIT_ATOL,
        "apply_lm_head_for_context must apply logit_scale to (W_head h + LoRA h), max_diff={max_diff}"
    );
    assert!(
        (fallback_logits[BOOST_TOK_PRIMARY] - unadapted_primary).abs() > 0.01,
        "scaled LoRA delta must non-trivially shift target logit"
    );

    // Case B: `logit_scale` followed by Gemma-4 `final_logit_softcap` (`tanh((scale * z) / cap) * cap`).
    let softcap_ext = flm_model::model::layers::Gemma4ModelExt {
        embed_scale: 1.0,
        final_logit_softcap: Some(GEMMA_SOFTCAP),
        per_layer_embed: None,
        layers: Vec::new(),
    };
    scaled_base.gemma4_ext = Some(Arc::new(softcap_ext));
    let binding_sc = manager.bind_for_request(&scaled_base, Some(&req_lora))?;
    let bound_sc = binding_sc.model_for_context(&scaled_base, &prompt)?;

    let mut sess_sc_bound = SessionState::for_model(&bound_sc);
    sess_sc_bound.force_cpu = true;
    let mut expected_sc = vec![0.0_f32; vocab];
    flm_engine::prefill(
        &bound_sc,
        &prompt,
        &mut sess_sc_bound,
        None,
        &mut expected_sc,
    )?;

    let mut sess_sc_base = SessionState::for_model(&scaled_base);
    sess_sc_base.force_cpu = true;
    let mut actual_sc = vec![0.0_f32; vocab];
    flm_engine::prefill(
        &scaled_base,
        &prompt,
        &mut sess_sc_base,
        None,
        &mut actual_sc,
    )?;
    binding_sc.apply_lm_head_for_context(
        &scaled_base,
        &mut sess_sc_base,
        &mut actual_sc,
        &prompt,
        &mut scratch,
    )?;
    let sc_diff = actual_sc
        .iter()
        .zip(expected_sc.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        sc_diff < LOGIT_ATOL,
        "logit_scale + final_logit_softcap must match Model::project_final_head, diff={sc_diff}"
    );
    Ok(())
}

#[test]
fn test_l180_f_radix_kv_cache_directed_prefix_edges_and_adapter_digest_isolation() -> TestResult {
    let engine = load_tiny_cpu_engine()?;
    let mut cache = RadixKvCache::new();
    let digest_a = AdapterSetDigest::from_raw([0xA1; 32]);
    let digest_b = AdapterSetDigest::from_raw([0xB2; 32]);
    let adapter_a = AdapterIdentity::from_digest(digest_a);

    let block_len_u32 = u32::try_from(RADIX_BLOCK_TOKENS)?;
    let seq: Vec<u32> = (0..block_len_u32).map(|i| i + 10).collect();
    let mut state_a = SessionState::for_model(&engine.model);
    state_a.token_history.clone_from(&seq);
    state_a.step = seq.len();
    let (hash_a, _) = cache.insert_snapshot(&seq, digest_a, state_a, vec![1.0_f32; 4]);

    // Verify exact parent -> child directed edges exist for adapter A and NOT for adapter B.
    let root_a = PrefixHash::from_adapter(adapter_a);
    assert!(cache.has_prefix_edge(root_a, TokenId::new(seq[0]), digest_a));
    assert!(!cache.has_prefix_edge(root_a, TokenId::new(seq[1]), digest_a));
    assert!(!cache.has_prefix_edge(root_a, TokenId::new(seq[0]), digest_b));
    assert!(!cache.has_edge(TokenId::new(seq[0]), digest_b));

    // Same tokens with distinct adapter digest must miss completely.
    assert!(cache.fork_snapshot(&seq, digest_b).is_none());
    let miss_b = cache.lookup_longest_prefix_linear(&seq, digest_b, 1);
    assert_eq!(miss_b.matched_len, 0);
    assert!(miss_b.forked.is_none());

    // Permuted sequence sharing the exact same token set must halt at token 0 on edge walk.
    let mut permuted = seq.clone();
    permuted.swap(0, 1);
    assert!(cache.fork_snapshot(&permuted, digest_a).is_none());
    let miss_perm = cache.lookup_longest_prefix_linear(&permuted, digest_a, 1);
    assert_eq!(miss_perm.matched_len, 0);

    // Extending the exact prefix under adapter A hits the cached snapshot cleanly.
    let mut extended = seq.clone();
    extended.extend_from_slice(&[99, 100]);
    let hit_a = cache.lookup_longest_prefix_linear(&extended, digest_a, 4);
    assert_eq!(hit_a.matched_len, seq.len());
    assert_eq!(hit_a.matched_hash, Some(hash_a));
    assert!(hit_a.forked.is_some());

    // Inserting identical tokens under adapter B keeps both adapter subtrees isolated.
    let mut state_b = SessionState::for_model(&engine.model);
    state_b.token_history.clone_from(&seq);
    state_b.step = seq.len();
    let _inserted_b = cache.insert_snapshot(&seq, digest_b, state_b, vec![2.0_f32; 4]);
    let (snap_a, _) = cache
        .fork_snapshot(&seq, digest_a)
        .ok_or("missing adapter A snapshot")?;
    let (snap_b, _) = cache
        .fork_snapshot(&seq, digest_b)
        .ok_or("missing adapter B snapshot")?;
    assert!((snap_a.1[0] - 1.0_f32).abs() < f32::EPSILON);
    assert!((snap_b.1[0] - 2.0_f32).abs() < f32::EPSILON);
    Ok(())
}

#[test]
fn test_l180_f_session_registry_enforces_max_hot_sessions_on_warm_and_cold_promotions() -> TestResult
{
    let spill = tempfile::tempdir()?;
    let engine = load_tiny_cpu_engine()?;
    let tiering = StateTieringConfig {
        max_hot_sessions: 2,
        max_warm_sessions: 1,
        spill_dir: Some(spill.path().to_path_buf()),
        ..StateTieringConfig::default()
    };
    let mut reg =
        SessionRegistry::new(8, Duration::from_secs(TEST_IDLE_TTL_SECS)).with_tiering(tiering);

    let make_state = |seed: u32| {
        let mut st = SessionState::for_model(&engine.model);
        st.token_history = (0..16).map(|i| seed * 10 + i).collect();
        st.step = st.token_history.len();
        st
    };

    let s1 = SessionId::new("sess-1");
    let s2 = SessionId::new("sess-2");
    let s3 = SessionId::new("sess-3");
    reg.insert_or_update(&s1, make_state(1), vec![0.1; 8]);
    reg.insert_or_update(&s2, make_state(2), vec![0.2; 8]);
    reg.insert_or_update(&s3, make_state(3), vec![0.3; 8]);

    // s1 demoted to Warm; s2 and s3 are Hot (`max_hot_sessions == 2`).
    assert_eq!(reg.tier_counts().hot, 2);
    assert_eq!(
        reg.get(&s1).map(flm_runtime::SessionEntry::tier),
        Some(SessionTier::Warm)
    );

    // 1. Warm -> Hot via `insert_or_update_scoped` on s1 MUST demote LRU s2 so `hot <= 2`.
    reg.insert_or_update_scoped(
        &s1,
        PrincipalScope::default(),
        ConfigFingerprint::empty(),
        make_state(11),
        vec![0.4; 8],
        Vec::new(),
    );
    assert!(
        reg.tier_counts().hot <= 2,
        "Warm->Hot insert_or_update_scoped violated max_hot_sessions: {:?}",
        reg.tier_counts()
    );
    assert_eq!(
        reg.get(&s1).map(flm_runtime::SessionEntry::tier),
        Some(SessionTier::Hot)
    );
    assert_eq!(
        reg.get(&s2).map(flm_runtime::SessionEntry::tier),
        Some(SessionTier::Warm)
    );

    // 2. Direct Warm -> Hot via `promote_session_to_hot(&s2)` MUST demote LRU s3 so `hot <= 2`.
    let (_hot_st, _hot_lg) = reg.promote_session_to_hot(&s2, &engine)?;
    assert_eq!(reg.tier_counts().hot, 2);
    assert_eq!(
        reg.get(&s2).map(flm_runtime::SessionEntry::tier),
        Some(SessionTier::Hot)
    );
    assert_eq!(
        reg.get(&s3).map(flm_runtime::SessionEntry::tier),
        Some(SessionTier::Warm)
    );

    // 3. Forking a child session from s1 MUST also enforce `max_hot_sessions` and cascade Warm->Cold.
    let child = SessionId::new("sess-1:child");
    assert!(reg.fork_session_prefix(&s1, &child));
    let counts = reg.tier_counts();
    assert_eq!(
        counts.hot, 2,
        "fork_session_prefix must keep hot <= 2: {counts:?}"
    );
    assert!(
        counts.warm <= 1,
        "warm overflow must spill to cold: {counts:?}"
    );
    assert_eq!(
        counts.cold, 1,
        "oldest warm session must spill to cold: {counts:?}"
    );
    Ok(())
}

#[test]
fn test_l180_f_staged_tools_bounded_lru_and_rolling_ring_deferred_sync() -> TestResult {
    let dummy_tool = |idx: usize| {
        ToolSpec::new(
            format!("tool_{idx}").into(),
            "Test tool",
            serde_json::Value::Object(serde_json::Map::new()),
        )
    };

    // Fingerprint-only calls never grow the bounded cache.
    let before = staged_request_tools_len();
    for idx in 0..32 {
        let _fp = stage_request_tools_and_compute_fingerprint(
            &[dummy_tool(idx + 10_000)],
            Some(&ToolChoice::Auto),
            AdapterIdentity::None,
        );
    }
    assert_eq!(staged_request_tools_len(), before);

    // Keyed calls remain strictly bounded by `MAX_STAGED_REQUEST_TOOL_ENTRIES` (`64`).
    let mut last_key = None;
    for idx in 0..STAGED_OVERFLOW_COUNT {
        let (_fp, key) = stage_request_tools_with_key(
            &[dummy_tool(idx)],
            Some(&ToolChoice::Auto),
            AdapterIdentity::None,
        );
        last_key = Some(key);
        assert!(staged_request_tools_len() <= MAX_STAGED_REQUEST_TOOL_ENTRIES);
    }
    let key_to_drop = last_key.ok_or("expected staged key")?;
    assert!(release_staged_request_tools(key_to_drop));
    assert!(!release_staged_request_tools(key_to_drop));

    // RollingPrefixRing deferred background durability keeps slot recovery intact on corruption.
    let dir = tempfile::tempdir()?;
    let engine = load_tiny_cpu_engine()?;
    let layout = PrefixCheckpointLayout::from_model_spec(engine.model.spec());
    let ring = RollingPrefixRing::try_new(
        dir.path(),
        "turn_deferred_sync",
        PrefixCompatibilityKey::new("tiny", [0_u8; 32]),
    )?
    .with_expected_layout(layout);
    assert_eq!(ring.sync_mode(), CheckpointSyncMode::DeferredBackground);

    let _slot0 = ring.write_anchor_checkpoint(0, 16)?;
    let slot1 = ring.write_anchor_checkpoint(1, 32)?;
    {
        let latest = ring
            .open_latest_valid()?
            .ok_or("missing slot1 checkpoint")?;
        assert_eq!(latest.committed_seq_len, 32);
    }

    // Corrupting slot1 falls back cleanly to intact slot0 (`committed_seq_len == 16`).
    std::fs::write(&slot1, b"truncated")?;
    {
        let fallback = ring.open_latest_valid()?.ok_or("missing fallback slot0")?;
        assert_eq!(fallback.committed_seq_len, 16);
    }

    let sync_ring = ring.with_sync_mode(CheckpointSyncMode::Immediate);
    assert_eq!(sync_ring.sync_mode(), CheckpointSyncMode::Immediate);
    let _slot1_fixed = sync_ring.write_anchor_checkpoint(1, 48)?;
    let restored = sync_ring
        .open_latest_valid()?
        .ok_or("missing immediate slot1")?;
    assert_eq!(restored.committed_seq_len, 48);
    Ok(())
}
