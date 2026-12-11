use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use super::*;
use crate::prefix_cache::{AdapterSetDigest, RadixKvCache};

#[test]
fn test_tiered_session_demotion_evicts_radix_hot_snapshot() {
    let session_id = SessionId::new("sess-l113-c1");
    let tokens: Vec<u32> = (1..=32).collect();
    let radix = Arc::new(Mutex::new(RadixKvCache::new()));
    let (empty_state, _) = WarmStatePayload {
        step: 32,
        token_history: tokens.clone(),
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
    let (hash, lease) = radix.lock().expect("lock").insert_snapshot_for_session(
        session_id.clone(),
        &tokens,
        AdapterSetDigest::EMPTY,
        empty_state.clone(),
        vec![1.0; 8],
    );
    assert_ne!(hash.get(), 0);
    drop(lease);
    assert!(radix.lock().expect("lock").retained_hot_snapshot_bytes() > 0);
    let mut tiered = TieredSessionState::new_hot(empty_state, vec![1.0; 8])
        .with_radix_cache(session_id, Arc::clone(&radix));
    tiered.demote_to_warm();
    assert_eq!(tiered.tier(), SessionTier::Warm);
    assert_eq!(radix.lock().expect("lock").retained_hot_snapshot_bytes(), 0);
}

const TEST_BF16_SESSION_ID: &str = "sess-l165-e6-bf16";
const TEST_SPILL_FAILED_MSG: &str = "spill failed";
const TEST_LOAD_FAILED_MSG: &str = "load failed";
const TEST_FORK_FAILED_MSG: &str = "fork failed";
const TEST_FORK_SOME_MSG: &str = "expected Some forked state";
const TEST_RESTORE_FAILED_MSG: &str = "checkpoint restore failed";
const TEST_GQA_VARIANT_MSG: &str = "expected LayerState::Gqa";

#[test]
fn test_warm_and_cold_gqa_bf16_precision_preserved() {
    let tokens: Vec<u32> = (1..=16).collect();
    let kv_heads = 3usize;
    let head_dim = 64usize;
    let seq_len = tokens.len();
    let max_seq_len = 2048usize;
    let bf16_words = (seq_len * kv_heads * head_dim).div_euclid(2);

    let (mut base_state, logits) = WarmStatePayload {
        step: seq_len,
        token_history: tokens.clone(),
        total_layers: 1,
        kda_layers: Vec::new(),
        mla_layers: Vec::new(),
        gqa_layers: vec![WarmGqaLayer {
            layer_idx: 0,
            kv_heads,
            head_dim,
            len: seq_len,
            k: vec![0.25; bf16_words],
            v: vec![0.5; bf16_words],
            max_seq_len,
            precision: flm_common::KvPrecision::Bf16,
        }],
        prev_topk: vec![None],
        last_logits_bf16: vec![half::bf16::from_f32(1.0); 8],
        predicted_experts: HashMap::new(),
        predicted_logits: HashMap::new(),
        last_hidden: vec![0.1; 16],
        force_cpu: true,
    }
    .into_session_state();

    assert_eq!(
        base_state.model_state.kv_precision,
        flm_common::KvPrecision::Bf16
    );
    match base_state.model_state.layers.first() {
        Some(LayerState::Gqa(cache)) => {
            assert_eq!(cache.precision, flm_common::KvPrecision::Bf16);
            assert_eq!(cache.max_seq_len, max_seq_len);
            assert_eq!(cache.k.len(), bf16_words);
        }
        _ => panic!("{TEST_GQA_VARIANT_MSG}"),
    }

    // Round-trip Hot -> Warm -> SessionState
    let warm = WarmStatePayload::from_hot(&base_state, &logits);
    let (from_warm, _) = warm.clone().into_session_state();
    assert_eq!(
        from_warm.model_state.kv_precision,
        flm_common::KvPrecision::Bf16
    );
    match from_warm.model_state.layers.first() {
        Some(LayerState::Gqa(cache)) => {
            assert_eq!(cache.precision, flm_common::KvPrecision::Bf16);
            assert_eq!(cache.max_seq_len, max_seq_len);
            assert_eq!(cache.k.len(), bf16_words);
        }
        _ => panic!("{TEST_GQA_VARIANT_MSG}"),
    }

    // Round-trip Warm -> Cold (.flmprefix) -> fork_snapshot -> SessionState
    let temp_dir = tempfile::tempdir().expect(TEST_SPILL_FAILED_MSG);
    let spill_store = ColdSpillStore::new(Some(temp_dir.path().to_path_buf()));
    let session_id = SessionId::new(TEST_BF16_SESSION_ID);
    let prefix_hash = PrefixHash::from_tokens(&tokens);
    let mut tiered = TieredSessionState::new_hot(base_state.clone(), logits.clone());
    tiered
        .demote_to_cold(&spill_store, &session_id, prefix_hash)
        .expect(TEST_SPILL_FAILED_MSG);
    let (forked_cold, _) = tiered
        .fork_snapshot(&spill_store)
        .expect(TEST_FORK_FAILED_MSG)
        .expect(TEST_FORK_SOME_MSG);
    assert_eq!(
        forked_cold.model_state.kv_precision,
        flm_common::KvPrecision::Bf16
    );
    match forked_cold.model_state.layers.first() {
        Some(LayerState::Gqa(cache)) => {
            assert_eq!(cache.precision, flm_common::KvPrecision::Bf16);
            assert_eq!(cache.max_seq_len, max_seq_len);
            assert_eq!(cache.k.len(), bf16_words);
        }
        _ => panic!("{TEST_GQA_VARIANT_MSG}"),
    }

    // ContextCheckpoint capture -> restore_restarted_session
    let ckpt = crate::checkpoint::ContextCheckpoint::capture(&base_state, &logits);
    if let Some(LayerState::Gqa(cache)) = base_state.model_state.layers.first_mut() {
        cache.truncate_tokens(0);
    }
    ckpt.restore_restarted_session(&mut base_state)
        .expect(TEST_RESTORE_FAILED_MSG);
    match base_state.model_state.layers.first() {
        Some(LayerState::Gqa(cache)) => {
            assert_eq!(cache.precision, flm_common::KvPrecision::Bf16);
            assert_eq!(cache.max_seq_len, max_seq_len);
            assert_eq!(cache.k.len(), bf16_words);
        }
        _ => panic!("{TEST_GQA_VARIANT_MSG}"),
    }

    // Legacy fallback: if precision defaulted to F32 on a half-sized Bf16 buffer, into_session_state upgrades it to Bf16.
    let mut legacy_warm = warm;
    if let Some(layer) = legacy_warm.gqa_layers.first_mut() {
        layer.precision = flm_common::KvPrecision::F32;
    }
    let (upgraded, _) = legacy_warm.into_session_state();
    assert_eq!(
        upgraded.model_state.kv_precision,
        flm_common::KvPrecision::Bf16
    );
    assert_ne!(TEST_LOAD_FAILED_MSG, "");
}

#[test]
fn test_warm_kda_fp8_anchor_releases_bf16_ssm_and_preserves_fork_metrics() {
    let num_heads = 16usize;
    let head_dim = 128usize;
    let proj_dim = num_heads * head_dim;
    let conv_len = flm_model::constants::KDA_CONV_STATE_FRAMES * proj_dim;
    let ssm_len = num_heads * head_dim * head_dim;

    let mut kda_layers = Vec::with_capacity(18);
    for layer_idx in 0..18 {
        let ssm: Vec<half::bf16> = (0..ssm_len)
            .map(|i| {
                let raw = u16::try_from((i + layer_idx * 7) % 512).map_or(0.0, f32::from);
                half::bf16::from_f32((raw - 256.0) * 0.005)
            })
            .collect();
        let mut layer = WarmKdaLayer {
            layer_idx,
            conv_q: vec![0.125; conv_len],
            conv_k: vec![-0.25; conv_len],
            conv_v: vec![0.5; conv_len],
            ssm,
            fp8_anchor: None,
        };
        layer.compress_to_fp8_anchor();
        assert!(
            layer.ssm.is_empty() && layer.ssm.capacity() == 0,
            "compress_to_fp8_anchor must clear and shrink_to_fit the bf16 ssm Vec"
        );
        assert_eq!(layer.ssm_byte_len(), 0);
        assert!(layer.fp8_anchor.is_some());
        kda_layers.push(layer);
    }

    let total_retained: usize = kda_layers
        .iter()
        .map(|l| l.ssm_byte_len() + l.warm_anchor_byte_len())
        .sum();
    assert_eq!(
        total_retained,
        flm_model::modules::kda::KDA_STATE_FP8_ANCHOR_WARM_BYTES,
        "18-layer Warm+FP8 KDA state must hold 4.50 MiB (4,719,744 B), not 13.50 MiB"
    );

    let payload = WarmStatePayload {
        step: 8,
        token_history: vec![1, 2, 3, 4, 5, 6, 7, 8],
        total_layers: 18,
        kda_layers,
        mla_layers: Vec::new(),
        gqa_layers: Vec::new(),
        prev_topk: vec![None; 18],
        last_logits_bf16: vec![half::bf16::from_f32(1.0); 16],
        predicted_experts: HashMap::new(),
        predicted_logits: HashMap::new(),
        last_hidden: vec![0.25; 64],
        force_cpu: true,
    };

    let (forked, metrics) = payload.fork_branch_cow();
    assert_eq!(
        metrics.kda_state_clones, 18,
        "ForkCowMetrics::from_warm_fork must detect 18 KDA clones via fp8_anchor when ssm is empty"
    );

    let (reconstructed, _) = forked.into_session_state();
    for layer in &reconstructed.model_state.layers {
        match layer {
            LayerState::Kda { ssm, .. } => {
                assert_eq!(ssm.state.len(), ssm_len);
                assert!(ssm.state.iter().any(|&v| v != 0.0));
            }
            _ => panic!("expected reconstructed LayerState::Kda"),
        }
    }
}

#[test]
fn test_cold_spill_binary_u8_container_zero_copy_and_fail_loud_validation() {
    let temp_dir = tempfile::tempdir().expect(TEST_SPILL_FAILED_MSG);
    let spill_store = ColdSpillStore::new(Some(temp_dir.path().to_path_buf()));
    let tokens = vec![11_u32, 22, 33, 44];
    let mut predicted_logits = HashMap::new();
    predicted_logits.insert(2_usize, vec![0.25_f32, -0.75, 1.5]);

    let mut kda = WarmKdaLayer {
        layer_idx: 0,
        conv_q: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        conv_k: vec![-0.1, -0.2, -0.3, -0.4, -0.5, -0.6],
        conv_v: vec![0.5; 6],
        ssm: vec![half::bf16::from_f32(0.75); 4],
        fp8_anchor: None,
    };
    kda.compress_to_fp8_anchor();

    let payload = WarmStatePayload {
        step: 4,
        token_history: tokens.clone(),
        total_layers: 2,
        kda_layers: vec![kda],
        mla_layers: vec![WarmMlaLayer {
            layer_idx: 1,
            pages: vec![Arc::from([0.5_f32, -0.5, 1.25, -1.25].as_slice())],
            remainder: vec![0.125_f32, -0.125],
            dims: MlaKvLayout::EDGE0_8B,
            precision: flm_common::KvPrecision::F32,
        }],
        gqa_layers: Vec::new(),
        prev_topk: vec![None, Some(vec![1, 3])],
        last_logits_bf16: vec![half::bf16::from_f32(2.0); 8],
        predicted_experts: HashMap::new(),
        predicted_logits,
        last_hidden: vec![0.375; 8],
        force_cpu: true,
    };

    let session_id = SessionId::new("binary-u8-spill");
    let (spill_path, _) = spill_store
        .spill(&session_id, 0xCAFE_BABE, &payload)
        .expect(TEST_SPILL_FAILED_MSG);

    let st = flm_safetensors::SafeTensors::open(&spill_path).expect("open .flmprefix safetensors");
    let info = st
        .tensor_info(crate::prefix_cache::io::DEFAULT_PREFIX_TENSOR_NAME)
        .expect("prefix_state tensor info");
    assert_eq!(
        info.dtype,
        flm_common::DType::U8,
        "ColdSpillStore spills must write U8 binary tensor rather than bit-casting ASCII into F32 NaNs"
    );
    let raw_bytes = st
        .bytes(crate::prefix_cache::io::DEFAULT_PREFIX_TENSOR_NAME)
        .expect("raw U8 bytes");
    assert!(raw_bytes.starts_with(&COLD_SPILL_BINARY_MAGIC));
    assert_eq!(raw_bytes.len() % COLD_SPILL_ALIGNMENT_BYTES, 0);

    let view = spill_store
        .open_zero_copy(&spill_path)
        .expect("open zero-copy cold spill view");
    let addr_range = view.payload_addr_range().expect("mmap payload addr range");
    let zc_tokens = view.token_history().expect("zero-copy token_history");
    assert_eq!(zc_tokens, tokens.as_slice());
    assert!(addr_range.contains(&zc_tokens.as_ptr().addr()));
    assert_eq!(zc_tokens.as_ptr().addr() % COLD_SPILL_ALIGNMENT_BYTES, 0);
    let zc_mla_page = view.mla_page_slice(0, 0).expect("zero-copy mla page");
    assert_eq!(zc_mla_page, &[0.5_f32, -0.5, 1.25, -1.25]);
    assert!(addr_range.contains(&zc_mla_page.as_ptr().addr()));
    assert_eq!(zc_mla_page.as_ptr().addr() % COLD_SPILL_ALIGNMENT_BYTES, 0);

    let loaded = spill_store.load(&spill_path).expect(TEST_LOAD_FAILED_MSG);
    assert_eq!(loaded.step, payload.step);
    assert_eq!(loaded.token_history, tokens);
    let loaded_kda = loaded.kda_layers.first().expect("loaded kda layer 0");
    assert!(loaded_kda.fp8_anchor.is_some());
    let loaded_mla = loaded.mla_layers.first().expect("loaded mla layer 0");
    assert_eq!(loaded_mla.pages.len(), 1);
    assert_eq!(loaded_mla.remainder, vec![0.125_f32, -0.125]);
    assert_eq!(loaded.prev_topk, payload.prev_topk);
    assert_eq!(loaded.predicted_logits, payload.predicted_logits);

    // Fail-loud check: legacy ASCII-JSON-bitcast-as-F32 container must be rejected with CorruptedPrefix.
    let legacy_path = temp_dir.path().join("legacy_f32_json.flmprefix");
    let json_bytes = serde_json::to_vec(&payload).expect("serialize legacy json");
    let mut legacy_f32 = Vec::with_capacity(2 + json_bytes.len().div_ceil(4));
    for chunk in json_bytes.chunks(4) {
        let mut word = [0_u8; 4];
        if let Some(dst) = word.get_mut(..chunk.len()) {
            dst.copy_from_slice(chunk);
        }
        legacy_f32.push(f32::from_bits(u32::from_le_bytes(word)));
    }
    crate::prefix_cache::io::save_prefix_safetensors(
        &legacy_path,
        spill_store.compat_key(),
        &[legacy_f32.len()],
        &legacy_f32,
    )
    .expect("write legacy .flmprefix");
    assert!(
        matches!(
            spill_store.load(&legacy_path),
            Err(RuntimeError::CorruptedPrefix(_))
        ),
        "ASCII-JSON bitcast as F32 must fail loudly with CorruptedPrefix"
    );
}

#[test]
fn test_truncate_pure_attention_session_forks_before_truncating_shared_tail() {
    use flm_common::{AttentionKind, AttentionSpec, CfgIdx, HeadCount, MlaSpec};

    let tiny = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let mut spec = flm_model::ModelConfig::from_json_str(&tiny.config_json_string())
        .expect("tiny model config")
        .to_spec();
    spec.attn_cfgs = vec![AttentionSpec::Mla(MlaSpec {
        num_heads: HeadCount::new(2),
        q_lora_rank: 16,
        kv_lora_rank: 8,
        qk_nope_head_dim: 8,
        qk_rope_head_dim: 8,
        v_head_dim: 8,
    })];
    spec.layers.truncate(1);
    if let Some(layer) = spec.layers.first_mut() {
        layer.attention = AttentionKind::Mla;
        layer.attn_cfg = CfgIdx::new(0);
    }

    let mut mla_cache = MlaKvCache::new();
    for t in 0..8_u8 {
        let v = f32::from(t) + 1.0;
        mla_cache.push(&[v; 512], &[v * 0.5; 64]);
    }
    let tokens: Vec<u32> = (1..=8).collect();
    let (mut base_state, logits) = WarmStatePayload {
        step: 8,
        token_history: tokens,
        total_layers: 1,
        kda_layers: Vec::new(),
        mla_layers: Vec::new(),
        gqa_layers: Vec::new(),
        prev_topk: vec![None],
        last_logits_bf16: vec![half::bf16::from_f32(1.0); 16],
        predicted_experts: HashMap::new(),
        predicted_logits: HashMap::new(),
        last_hidden: Vec::new(),
        force_cpu: true,
    }
    .into_session_state();
    base_state.model_state.layers = vec![LayerState::Mla(mla_cache)];

    // Create a sibling CoW clone sharing `Arc<Vec<MlaKvEntry>>` (`tail_entries`) with `base_state`.
    let sibling_state = base_state.fork_cow();

    let mut registry = crate::SessionRegistry::new(4, std::time::Duration::from_mins(1));
    let sid = SessionId::new("pure-mla-sess");
    registry.insert_or_update(&sid, base_state, logits);

    let (truncated, _) = registry
        .truncate_pure_attention_session_to_prefix(&spec, &sid, 3)
        .expect("pure-attention prefix truncation must succeed");
    assert_eq!(truncated.step, 3);
    assert_eq!(truncated.token_history, vec![1, 2, 3]);

    // Sibling holding CoW Arc handles from before truncation must remain intact at 8 tokens.
    assert_eq!(sibling_state.step, 8);
    match sibling_state.model_state.layers.first() {
        Some(LayerState::Mla(cache)) => assert_eq!(cache.len(), 8),
        _ => panic!("expected sibling LayerState::Mla"),
    }
}
