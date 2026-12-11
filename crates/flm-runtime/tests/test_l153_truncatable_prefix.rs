// verification-level: V5
//! `L153.B.3`: Truncatable prefix recovery for pure-attention models (`GQA` / `MLA`).
//!
//! Verifies that:
//! 1. A GQA-only tiny model reuses the common prefix after an edited last message via
//!    [`PrefixMatchDecision::Truncatable`], truncating its append-only KV cache to `common` tokens
//!    without evicting the session.
//! 2. A hybrid KDA model (`recurrent_state_bytes > 0` / `AttentionKind::Kda`) never returns
//!    [`PrefixMatchDecision::Truncatable`].
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{sync::Mutex, time::Duration};

use flm_agent::TokenCount;
use flm_common::{
    ActKind, ArchId, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, GqaSpec, HeadCount,
    LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, ResidencyPolicy, spec::KdaSpec,
};
use flm_engine::SessionState;
use flm_model::{
    model::{LayerState, ModelState},
    modules::gqa::GqaKvCache,
};
use flm_runtime::{
    ConfigFingerprint, PrefixMatchDecision, PrincipalScope, SessionId, SessionRegistry,
    prefix_cache::{
        classify_prefix_match_for_spec, supports_truncatable_prefix_recovery,
        truncate_pure_attention_session_to_prefix,
    },
};

static TEST_LOCK: Mutex<()> = Mutex::new(());

const TEST_VOCAB_SIZE: usize = 64;
const TEST_HIDDEN_SIZE: usize = 32;
const TEST_INTERMEDIATE_SIZE: usize = 64;
const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_HEADS: usize = 4;
const TEST_HEAD_DIM: usize = 8;
const TEST_MAX_POS: usize = 512;
const TEST_KDA_KERNEL: usize = 4;
const TEST_REGISTRY_CAP: usize = 4;
const TEST_IDLE_DURATION: Duration = Duration::from_mins(1);
const SESSION_ID_GQA: &str = "sess-pure-gqa";
const SESSION_ID_HYBRID: &str = "sess-hybrid-kda";

fn build_model_spec(include_kda_layer: bool) -> Result<ModelSpec, Box<dyn std::error::Error>> {
    let gqa = GqaSpec {
        q_heads: HeadCount::new(TEST_NUM_HEADS),
        kv_heads: HeadCount::new(TEST_NUM_HEADS),
        head_dim: TEST_HEAD_DIM,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    };
    let mut attn_cfgs = vec![AttentionSpec::Gqa(gqa)];
    let mut layers = Vec::with_capacity(TEST_NUM_LAYERS);
    if include_kda_layer {
        attn_cfgs.push(AttentionSpec::Kda(KdaSpec {
            num_heads: HeadCount::new(TEST_NUM_HEADS),
            head_dim: TEST_HEAD_DIM,
            conv_kernel_size: TEST_KDA_KERNEL,
            conv_dim: TEST_HIDDEN_SIZE,
        }));
        layers.push(LayerPlan::new(
            LayerIdx::new(0),
            AttentionKind::Kda,
            CfgIdx::new(1),
            MlpKind::Dense,
            CfgIdx::new(0),
        ));
    } else {
        layers.push(LayerPlan::new(
            LayerIdx::new(0),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Dense,
            CfgIdx::new(0),
        ));
    }
    layers.push(LayerPlan::new(
        LayerIdx::new(1),
        AttentionKind::Gqa,
        CfgIdx::new(0),
        MlpKind::Dense,
        CfgIdx::new(0),
    ));

    let tiny_json = flm_testkit::tiny_model::TinyModelSpec::default().config_json_string();
    let base_cfg = flm_model::ModelConfig::from_json_str(&tiny_json)?;
    let mut spec = base_cfg.to_spec();
    spec.arch = ArchId::QWEN2;
    spec.dims = Dims {
        vocab_size: TEST_VOCAB_SIZE,
        hidden_size: TEST_HIDDEN_SIZE,
        num_hidden_layers: TEST_NUM_LAYERS,
        max_position_embeddings: TEST_MAX_POS,
        tie_word_embeddings: true,
    };
    spec.layers = layers;
    spec.attn_cfgs = attn_cfgs;
    spec.mlp_cfgs = vec![MlpSpec::Dense(DenseMlpSpec {
        intermediate: TEST_INTERMEDIATE_SIZE,
        act: ActKind::Silu,
    })];
    spec.residency = ResidencyPolicy::Resident;
    Ok(spec)
}

fn build_populated_session_state(spec: &ModelSpec, tokens: &[u32]) -> SessionState {
    let model_state = ModelState::from_spec(spec);
    let mut cfg = flm_model::ModelConfig::from_spec(spec);
    cfg.vocab_size = TEST_VOCAB_SIZE;
    let mut state = SessionState::from_config(&cfg);
    state.model_state = model_state;
    state.step = tokens.len();
    state.token_history = tokens.to_vec();
    let kv_stride = TEST_NUM_HEADS * TEST_HEAD_DIM;
    for layer in &mut state.model_state.layers {
        if let LayerState::Gqa(GqaKvCache { k, v, len, .. }) = layer {
            *len = tokens.len();
            *k = vec![1.0_f32; tokens.len() * kv_stride];
            *v = vec![2.0_f32; tokens.len() * kv_stride];
        }
    }
    state
}

#[test]
fn test_gqa_only_model_truncates_and_reuses_common_prefix_after_edited_message()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = TEST_LOCK
        .lock()
        .map_err(|e| format!("mutex poisoned: {e}"))?;
    let gqa_spec = build_model_spec(false)?;
    assert!(supports_truncatable_prefix_recovery(&gqa_spec));

    let initial_history = [10_u32, 20, 30, 40, 50, 60];
    let edited_prompt = [10_u32, 20, 30, 40, 99, 100, 101];

    let decision = classify_prefix_match_for_spec(&gqa_spec, &initial_history, &edited_prompt);
    assert_eq!(decision, PrefixMatchDecision::Truncatable { common: 4 });
    assert!(decision.is_truncatable());
    assert_eq!(decision.common_prefix_length(), Some(4));

    let mut registry = SessionRegistry::new(TEST_REGISTRY_CAP, TEST_IDLE_DURATION);
    let sid = SessionId::new(SESSION_ID_GQA);
    let state = build_populated_session_state(&gqa_spec, &initial_history);
    registry.insert_or_update(&sid, state, vec![0.5_f32; TEST_VOCAB_SIZE]);

    let outcome = registry.check_pinned_session_match_for_spec(
        &gqa_spec,
        &sid,
        &PrincipalScope::default(),
        ConfigFingerprint::empty(),
        &edited_prompt,
        TokenCount::new(1),
    );
    assert_eq!(
        outcome.decision,
        PrefixMatchDecision::Truncatable { common: 4 }
    );
    let (restored_state, _logits) = outcome.state.ok_or("truncated session state must exist")?;
    assert_eq!(restored_state.step, 4);
    assert_eq!(restored_state.token_history, vec![10_u32, 20, 30, 40]);
    for layer in &restored_state.model_state.layers {
        if let LayerState::Gqa(cache) = layer {
            assert_eq!(cache.len(), 4);
        }
    }

    // Re-insert full 6-token session as a foreign donor and verify find_prefix_match_for_spec
    // forks a truncated copy without mutating the donor session in-place.
    let donor_state = build_populated_session_state(&gqa_spec, &initial_history);
    registry.insert_or_update(&sid, donor_state, vec![0.5_f32; TEST_VOCAB_SIZE]);
    let unpinned_outcome = registry.find_prefix_match_for_spec(
        &gqa_spec,
        &PrincipalScope::default(),
        ConfigFingerprint::empty(),
        &edited_prompt,
        TokenCount::new(1),
    );
    assert_eq!(
        unpinned_outcome.decision,
        PrefixMatchDecision::Truncatable { common: 4 }
    );
    let (forked_state, _) = unpinned_outcome
        .state
        .ok_or("forked truncated session state must exist")?;
    assert_eq!(forked_state.step, 4);
    assert_eq!(forked_state.token_history, vec![10_u32, 20, 30, 40]);
    let donor_after = registry
        .get_mut(&sid)
        .ok_or("donor session must remain in registry")?;
    assert_eq!(
        donor_after.tiered_state.token_history(),
        initial_history.as_slice(),
        "donor session must not have its token_ids truncated in-place by an unpinned lookup"
    );
    Ok(())
}

#[test]
fn test_hybrid_kda_model_never_returns_truncatable() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = TEST_LOCK
        .lock()
        .map_err(|e| format!("mutex poisoned: {e}"))?;
    let hybrid_spec = build_model_spec(true)?;
    assert!(!supports_truncatable_prefix_recovery(&hybrid_spec));

    let initial_history = [10_u32, 20, 30, 40, 50, 60];
    let edited_prompt = [10_u32, 20, 30, 40, 99, 100, 101];

    let decision = classify_prefix_match_for_spec(&hybrid_spec, &initial_history, &edited_prompt);
    assert_eq!(
        decision,
        PrefixMatchDecision::Divergent {
            matched: TokenCount::new(4),
            total: TokenCount::new(6),
        }
    );
    assert!(!decision.is_truncatable());

    let mut state = build_populated_session_state(&hybrid_spec, &initial_history);
    assert!(!truncate_pure_attention_session_to_prefix(
        &hybrid_spec,
        &mut state,
        4
    ));
    assert_eq!(state.token_history.len(), initial_history.len());

    let mut registry = SessionRegistry::new(TEST_REGISTRY_CAP, TEST_IDLE_DURATION);
    let sid = SessionId::new(SESSION_ID_HYBRID);
    registry.insert_or_update(&sid, state, vec![0.5_f32; TEST_VOCAB_SIZE]);

    let outcome = registry.find_prefix_match_for_spec(
        &hybrid_spec,
        &PrincipalScope::default(),
        ConfigFingerprint::empty(),
        &edited_prompt,
        TokenCount::new(1),
    );
    assert!(!outcome.decision.is_truncatable());
    Ok(())
}
