// verification-level: V5
//! Integration tests for cross-restart prefix cache reuse, `ColdSpillStore` lazy directory creation,
//! `SessionRegistry::clear_in_memory` vs `purge_all_including_disk`, model-bound compatibility keys,
//! and `<think>...</think>`-stripped multi-turn prefix truncation (`L171.C.1`).
#![cfg(test)]

use flm_agent::Role;
use flm_engine::SessionState;
use flm_model::{ModelConfig, model::LayerState};
use flm_runtime::{
    SessionId, SessionRegistry, StateTieringConfig,
    checkpoint::ContextCheckpoint,
    prefix_cache::{
        BoundPrefixCompatibilityKey, PersistentPregenAnchorStore, compute_model_compat_key,
        resume_session_from_persisted_pregen_anchor,
    },
    tiered_state::{ColdSpillStore, WarmStatePayload},
    types::ReuseOutcome,
};

const TEST_VOCAB_SIZE: usize = 32;
const TEST_HIDDEN_DIM: usize = 8;
const TEST_KV_HEADS: usize = 2;
const TEST_HEAD_DIM: usize = 4;
const TEST_MAX_SEQ_LEN: usize = 128;
const TEST_PREFIX_LEN: usize = 24;
const TEST_THINK_SPAN_LEN: usize = 8;
const TEST_TURN2_SUFFIX_LEN: usize = 6;

fn sample_model_config(arch: &str, layers: usize, vocab_size: usize) -> ModelConfig {
    let json = format!(
        r#"{{
            "architectures": ["{arch}"],
            "model_type": "{}",
            "hidden_size": {TEST_HIDDEN_DIM},
            "intermediate_size": {},
            "num_hidden_layers": {layers},
            "num_attention_heads": 4,
            "num_key_value_heads": {TEST_KV_HEADS},
            "vocab_size": {vocab_size},
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": {TEST_MAX_SEQ_LEN},
            "head_dim": {TEST_HEAD_DIM},
            "torch_dtype": "bfloat16"
        }}"#,
        arch.to_ascii_lowercase(),
        TEST_HIDDEN_DIM * 2,
    );
    ModelConfig::from_json_str(&json).expect("valid ModelConfig JSON")
}

fn build_populated_pure_attention_session(
    cfg: &ModelConfig,
    tokens: &[u32],
) -> (SessionState, Vec<f32>) {
    let mut session = SessionState::from_config(cfg);
    let kv_dim = TEST_KV_HEADS * TEST_HEAD_DIM;
    for layer in &mut session.model_state.layers {
        if let LayerState::Gqa(cache) = layer {
            for (step_idx, &tok) in tokens.iter().enumerate() {
                let tok_u16 = u16::try_from(tok).expect("test token id fits in u16");
                let idx_u16 = u16::try_from(step_idx).expect("test step_idx fits in u16");
                let base = f32::from(tok_u16) + f32::from(idx_u16) * 0.1;
                let k_row = vec![base; kv_dim];
                let v_row = vec![base + 0.5; kv_dim];
                cache.k.extend_from_slice(&k_row);
                cache.v.extend_from_slice(&v_row);
                cache.len += 1;
            }
        }
    }
    session.step = tokens.len();
    session.token_history = tokens.to_vec();
    let logits: Vec<f32> = (0..cfg.vocab_size)
        .map(|i| f32::from(u8::try_from(i % 250).expect("modulo 250 fits in u8")) * 0.125 - 1.0)
        .collect();
    (session, logits)
}

#[test]
fn cold_spill_store_defers_directory_creation_until_first_spill()
-> Result<(), Box<dyn std::error::Error>> {
    let base_dir = tempfile::tempdir()?;
    let deferred_path = base_dir.path().join("lazy_spill_subdir");
    assert!(!deferred_path.exists());

    let store = ColdSpillStore::new(Some(deferred_path.clone()));
    assert!(
        !deferred_path.exists(),
        "ColdSpillStore::new must not eagerly create spill_dir before any spill write"
    );

    let cfg = sample_model_config("Qwen2ForCausalLM", 1, TEST_VOCAB_SIZE);
    let tokens: Vec<u32> = (10..30).collect();
    let (session, logits) = build_populated_pure_attention_session(&cfg, &tokens);
    let payload = WarmStatePayload::from_hot(&session, &logits);
    let sid = SessionId::new("sess-lazy-spill");
    let anchor_path = store.spill_anchor(&sid, tokens.len() as u64, &payload)?;
    assert!(deferred_path.is_dir());
    assert!(anchor_path.is_file());
    Ok(())
}

#[test]
fn session_registry_clear_in_memory_preserves_disk_anchors_while_purge_deletes_them()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let tiering = StateTieringConfig {
        spill_dir: Some(temp.path().to_path_buf()),
        ..StateTieringConfig::default()
    };
    let mut registry = SessionRegistry::default().with_tiering(tiering);
    let sid = SessionId::new("sess-recovery-preserve");
    let cfg = sample_model_config("Qwen2ForCausalLM", 1, TEST_VOCAB_SIZE);
    let tokens: Vec<u32> = (1..25).collect();
    let (session, logits) = build_populated_pure_attention_session(&cfg, &tokens);
    let payload = WarmStatePayload::from_hot(&session, &logits);
    let anchor_path = registry
        .spill_store()
        .spill_anchor(&sid, tokens.len() as u64, &payload)?;
    registry.admit(&sid)?;
    assert_eq!(registry.active_count(), 1);
    assert!(anchor_path.is_file());

    registry.clear_in_memory();
    assert_eq!(registry.active_count(), 0);
    assert!(
        anchor_path.is_file(),
        "clear_in_memory must preserve spilled .flmprefix anchor files on disk across recovery"
    );

    registry.purge_all_including_disk();
    assert!(
        !anchor_path.exists(),
        "purge_all_including_disk must delete spilled .flmprefix anchor files from disk"
    );
    Ok(())
}

#[test]
fn compute_model_compat_key_is_deterministic_and_distinguishes_models()
-> Result<(), Box<dyn std::error::Error>> {
    let qwen_cfg = sample_model_config("Qwen2ForCausalLM", 24, 151_936);
    let smollm_cfg = sample_model_config("LlamaForCausalLM", 30, 49_152);
    let key_qwen_a = compute_model_compat_key(&qwen_cfg, 4096);
    let key_qwen_b = compute_model_compat_key(&qwen_cfg, 4096);
    let key_smollm = compute_model_compat_key(&smollm_cfg, 4096);

    assert_eq!(key_qwen_a, key_qwen_b);
    assert_ne!(key_qwen_a, key_smollm);
    let _bound_qwen = BoundPrefixCompatibilityKey::new(key_qwen_a)?;
    let _bound_smollm = BoundPrefixCompatibilityKey::new(key_smollm)?;
    Ok(())
}

#[test]
fn persisted_pregen_anchor_truncates_on_thinking_stripped_multi_turn_resume()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let cfg = sample_model_config("Qwen2ForCausalLM", 1, TEST_VOCAB_SIZE);
    let compat_key = compute_model_compat_key(&cfg, TEST_MAX_SEQ_LEN);
    let store = PersistentPregenAnchorStore::new(temp.path().to_path_buf(), compat_key);

    // Turn 1 persisted anchor has 24 shared prefix tokens + 8 thinking/reply tokens = 32 tokens total.
    let shared_prefix: Vec<u32> = (100..100 + u32::try_from(TEST_PREFIX_LEN)?).collect();
    let mut turn1_persisted_tokens = shared_prefix.clone();
    for i in 0..TEST_THINK_SPAN_LEN {
        turn1_persisted_tokens.push(500 + u32::try_from(i)?);
    }
    let (turn1_session, turn1_logits) =
        build_populated_pure_attention_session(&cfg, &turn1_persisted_tokens);
    let ckpt = ContextCheckpoint::capture(&turn1_session, &turn1_logits);
    let sid = SessionId::new("sess-think-strip-restart");
    let path = store.persist_anchor(&sid, &ckpt)?;
    assert!(path.is_file());

    // After restart, Turn 2 strips `<think>...</think>` from Turn 1's assistant message, so
    // Turn 2's prompt shares the first 24 tokens (`lcp = 24 >= 16`) and then diverges with 6 new tokens.
    let mut turn2_prompt_tokens = shared_prefix.clone();
    for i in 0..TEST_TURN2_SUFFIX_LEN {
        turn2_prompt_tokens.push(900 + u32::try_from(i)?);
    }
    let (mut fresh_session, _) = build_populated_pure_attention_session(&cfg, &[]);
    let outcome = resume_session_from_persisted_pregen_anchor(
        &store,
        &sid,
        &mut fresh_session,
        &turn2_prompt_tokens,
        Role::Assistant,
    )?;

    let expected_reused = u32::try_from(TEST_PREFIX_LEN)?;
    assert_eq!(
        outcome.reuse_outcome,
        ReuseOutcome::AnchorRestore {
            anchor_position: expected_reused,
        }
    );
    assert_eq!(outcome.reused_tokens, expected_reused);
    assert_eq!(outcome.remaining_tokens.len(), TEST_TURN2_SUFFIX_LEN);
    assert_eq!(fresh_session.step, TEST_PREFIX_LEN);
    assert_eq!(fresh_session.token_history, shared_prefix);
    match &fresh_session.model_state.layers[0] {
        LayerState::Gqa(cache) => assert_eq!(cache.len, TEST_PREFIX_LEN),
        other => panic!("expected Gqa layer state, got {other:?}"),
    }
    Ok(())
}
