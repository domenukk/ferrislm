// verification-level: V5
//! Integration tests for chunk-level in-place RoPE shifting cache compaction (`Track L152.D.2`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{AttentionKind, AttentionSpec, CfgIdx, GqaSpec, HeadCount};
use flm_engine::{SessionState, state_machine::drivers::build_seeded_random_model};
use flm_model::ModelConfig;
use flm_runtime::{
    DEFAULT_COMPACTION_CHUNK_TOKENS, SessionCompactionPlan, compact_session_by_chunks,
};

const TEST_LAYERS: usize = 1;
const TEST_GQA_HEADS: usize = 2;
const TEST_GQA_HEAD_DIM: usize = 32;
const TEST_SEED: u64 = 0x5348_4946_5421;
const F32_TOLERANCE: f32 = 1e-4;

fn gqa_only_config() -> ModelConfig {
    let raw = flm_testkit::TinyModelSpec::default().config_json_string();
    let mut val: serde_json::Value = serde_json::from_str(&raw).expect("tiny config json");
    val["num_hidden_layers"] = serde_json::json!(TEST_LAYERS);
    val["num_experts"] = serde_json::json!(0);
    val["num_experts_per_tok"] = serde_json::json!(0);
    val["first_k_dense_replace"] = serde_json::json!(TEST_LAYERS);
    val["layer_group_size"] = serde_json::json!(1);
    let base = ModelConfig::from_json_str(&serde_json::to_string(&val).expect("serialize config"))
        .expect("parse tiny config");
    let mut spec = base.to_spec();
    spec.attn_cfgs = vec![AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(TEST_GQA_HEADS),
        kv_heads: HeadCount::new(TEST_GQA_HEADS),
        head_dim: TEST_GQA_HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    })];
    for layer in &mut spec.layers {
        layer.attention = AttentionKind::Gqa;
        layer.attn_cfg = CfgIdx::new(0);
    }
    ModelConfig::from_spec(&spec)
}

fn create_test_model() -> Option<(Arc<flm_model::Model>, Arc<dyn gpu_compute::ComputeDevice>)> {
    let context: Arc<dyn gpu_compute::ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
    let config = gqa_only_config();
    let model = build_seeded_random_model(Arc::clone(&context), &config, TEST_SEED);
    Some((Arc::new(model), context))
}

fn populate_session(model: &flm_model::Model, tokens: &[u32]) -> SessionState {
    let mut session = SessionState::for_model(model);
    session.force_cpu = true;
    let mut logits = vec![0.0f32; model.config.vocab_size];
    let prefill_res = flm_engine::prefill(model, tokens, &mut session, None, &mut logits);
    assert!(prefill_res.is_ok());
    session
}

#[test]
fn test_session_compaction_plan_properties() {
    let plan = SessionCompactionPlan::new(8, 3, 16);
    assert_eq!(plan.n_keep, 8);
    assert_eq!(plan.discard_chunks, 3);
    assert_eq!(plan.chunk_tokens, 16);
    assert_eq!(plan.target_discard_tokens(), 48);

    let default_plan = SessionCompactionPlan::default();
    assert_eq!(default_plan.chunk_tokens, DEFAULT_COMPACTION_CHUNK_TOKENS);
    assert_eq!(default_plan.target_discard_tokens(), 32);
}

#[test]
fn test_rope_shift_cache_compaction_parity() {
    let Some((model, _dev)) = create_test_model() else {
        return;
    };
    let vocab_size = model.config.vocab_size;

    // 48 prompt tokens
    let initial_tokens: Vec<u32> = (1..=48).collect();
    let mut session = populate_session(&model, &initial_tokens);
    assert_eq!(session.step, 48);
    assert_eq!(session.token_history.len(), 48);

    // Compact session: keep 8 initial tokens, discard 2 chunks of 16 tokens (32 tokens), retaining 16 tokens
    let plan = SessionCompactionPlan::new(8, 2, 16);
    assert_eq!(plan.target_discard_tokens(), 32);

    let report = compact_session_by_chunks(&mut session, &model, None, &plan)
        .expect("compaction should succeed");

    assert_eq!(report.n_keep, 8);
    assert_eq!(report.actual_discard, 32);
    assert_eq!(report.new_seq_len, 16);
    assert_eq!(session.step, 16);
    assert_eq!(session.token_history.len(), 16);

    // Verify retained token history matches preserved prefix and suffix
    let mut expected_retained = Vec::new();
    expected_retained.extend_from_slice(&initial_tokens[0..8]);
    expected_retained.extend_from_slice(&initial_tokens[40..48]);
    assert_eq!(session.token_history, expected_retained);

    // Reference session prefilled with only the retained tokens
    let mut ref_session = populate_session(&model, &expected_retained);
    assert_eq!(ref_session.step, 16);

    // Decode next token on both sessions and compare output logits
    let next_token = 12u32;
    let mut compacted_logits = vec![0.0f32; vocab_size];
    let mut ref_logits = vec![0.0f32; vocab_size];

    let d1 = flm_engine::decode_step(&model, next_token, &mut session, &mut compacted_logits);
    assert!(d1.is_ok());
    let d2 = flm_engine::decode_step(&model, next_token, &mut ref_session, &mut ref_logits);
    assert!(d2.is_ok());

    // Assert that compacted session produces logits matching reference within tolerance
    let mut max_diff = 0.0f32;
    for (&c, &r) in compacted_logits.iter().zip(&ref_logits) {
        let diff = (c - r).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff < F32_TOLERANCE,
        "Max diff {max_diff} exceeds tolerance {F32_TOLERANCE}"
    );
}

#[test]
fn test_session_registry_compact_overflowing_session_by_chunks() {
    const COMPACTION_SESS_ID: &str = "compaction_registry_sess";
    const INITIAL_TOKEN_COUNT: u32 = 48;
    const KEEP_TOKENS: usize = 8;
    const DISCARD_CHUNKS: usize = 2;
    const EXPECTED_DISCARD_TOKENS: usize = 32;
    const EXPECTED_RETAINED_LEN: usize = 16;

    let Some((model, _dev)) = create_test_model() else {
        return;
    };
    let initial_tokens: Vec<u32> = (1..=INITIAL_TOKEN_COUNT).collect();
    let session = populate_session(&model, &initial_tokens);
    let mut registry = flm_runtime::SessionRegistry::default();
    let sid = flm_runtime::SessionId::new(COMPACTION_SESS_ID);
    registry.insert_or_update(&sid, session, vec![0.0; model.config.vocab_size]);

    let plan =
        SessionCompactionPlan::new(KEEP_TOKENS, DISCARD_CHUNKS, DEFAULT_COMPACTION_CHUNK_TOKENS);
    let report = registry
        .compact_overflowing_session_by_chunks(&sid, &model, None, &plan)
        .expect("registry chunk compaction should succeed");
    assert_eq!(report.n_keep, KEEP_TOKENS);
    assert_eq!(report.actual_discard, EXPECTED_DISCARD_TOKENS);
    assert_eq!(report.new_seq_len, EXPECTED_RETAINED_LEN);
    let entry = registry.get(&sid).expect("session entry exists");
    assert_eq!(entry.token_history().len(), EXPECTED_RETAINED_LEN);
}
