// verification-level: V5
//! Acceptance test for `L145.A.2`: Context checkpoints for SWA and recurrent state
//! (`docs/design/llama_cpp_parity.md` §4.2).
//!
//! Verifies:
//! 1. Periodic [`ContextCheckpoint`] snapshots of recurrent (`LayerState::Kda`) and sliding-window
//!    ring (`LayerState::Gqa` with `KvLayout::Ring`) state are captured every `interval_tokens`
//!    during prefill.
//! 2. When prompt B shares a prefix of `p` tokens with prompt A and diverges at index `p`,
//!    restoring the newest checkpoint at position `c <= p` (truncating full-attention KV caches
//!    to `c` and restoring recurrent + SWA ring state to `c`) and prefilling only `prompt_b[c..]`
//!    produces bit-identical (`0 ULP`) `SessionState` and `logits` to a fresh full prefill of `prompt_b`.
//! 3. `ServerConfig::ctx_checkpoints`, `PrefixCacheOptions::ctx_checkpoints`, and `FitPlan::solve`
//!    (`FitTarget::ctx_checkpoints` / `compute_ctx_checkpoint_bytes`) account for checkpoint bytes.
//! 4. Gate R (`test_gate_r_checkpoint_after_divergence_corrupts_state`): restoring a checkpoint captured
//!    after the divergence point (`c > p`) corrupts recurrent/SWA state and produces mismatched logits.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{
    AttentionKind, AttentionSpec, CfgIdx, GenerationConfig, GqaSpec, HeadCount, KdaSpec, LayerIdx,
    LayerPlan, MlpKind, WindowSize,
    memory_budget::{FitPlan, FitTarget, compute_ctx_checkpoint_bytes},
};
use flm_config::ServerConfig;
use flm_engine::{
    Engine, PrefillChunkSize, SessionState, decode_step,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, LayerState},
    modules::gqa::KvLayout,
};
use flm_runtime::{
    ContextCheckpoint, ContextCheckpointConfig, LayerCheckpointState, PrefixCacheOptions,
    get_session_ctx_checkpoints, prefill_with_ctx_checkpoints, restore_and_prefill_from_divergence,
    select_checkpoint_at_or_before, store_session_ctx_checkpoints, take_session_ctx_checkpoints,
    types::SessionId,
};
use flm_testkit::tiny_model::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{ComputeDevice, vulkan::Context};

const HYBRID_MODEL_SEED: u64 = 0x145A_2001_5EED_CAFE;
const SWA_WINDOW_TOKENS: usize = 6;
const PROMPT_LEN: usize = 24;
const CHECKPOINT_INTERVAL: usize = 8;
const MAX_CHECKPOINTS: usize = 4;
const DIVERGENCE_POS: usize = 19;

fn build_hybrid_test_engine() -> Engine {
    let device: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("initialize Vulkan/Lavapipe compute context"));
    let tiny = TinyModelSpec {
        num_layers: 3,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let base_cfg =
        ModelConfig::from_json_str(&tiny.config_json_string()).expect("parse tiny model config");
    let mut spec = base_cfg.to_spec();

    let kda_cfg = AttentionSpec::Kda(KdaSpec {
        num_heads: HeadCount(4),
        head_dim: 16,
        conv_dim: 64,
        conv_kernel_size: 4,
    });
    let swa_gqa_cfg = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount(1),
        kv_heads: HeadCount(1),
        head_dim: 64,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: Some(WindowSize(SWA_WINDOW_TOKENS)),
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    });
    let full_gqa_cfg = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount(1),
        kv_heads: HeadCount(1),
        head_dim: 64,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    });

    spec.attn_cfgs = vec![kda_cfg, swa_gqa_cfg, full_gqa_cfg];
    spec.layers = vec![
        LayerPlan {
            layer_idx: LayerIdx(0),
            attention: AttentionKind::Kda,
            attn_cfg: CfgIdx(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx(0),
        },
        LayerPlan {
            layer_idx: LayerIdx(1),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx(1),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx(0),
        },
        LayerPlan {
            layer_idx: LayerIdx(2),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx(2),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx(0),
        },
    ];
    spec.dims.num_hidden_layers = 3;

    let config = ModelConfig::from_spec(&spec);
    let mut model = build_seeded_random_model(device, &config, HYBRID_MODEL_SEED);
    if let Some(layer_1) = model.layers.get_mut(1)
        && let AttentionModule::Gqa(ref mut gqa) = layer_1.attention
    {
        gqa.sliding_window = SWA_WINDOW_TOKENS;
    }

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let mut engine = Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed");
    engine.force_cpu = true;
    engine
}

fn build_divergent_prompts() -> (Vec<u32>, Vec<u32>) {
    let prompt_a: Vec<u32> = (0..PROMPT_LEN)
        .map(|i| u32::try_from((i * 7 + 11) % 240 + 5).expect("token fits in u32"))
        .collect();
    let mut prompt_b = prompt_a.clone();
    for (idx, tok) in prompt_b.iter_mut().enumerate().skip(DIVERGENCE_POS) {
        *tok = u32::try_from((idx * 13 + 97) % 240 + 5).expect("token fits in u32");
    }
    assert_eq!(prompt_a[..DIVERGENCE_POS], prompt_b[..DIVERGENCE_POS]);
    assert_ne!(prompt_a[DIVERGENCE_POS], prompt_b[DIVERGENCE_POS]);
    (prompt_a, prompt_b)
}

fn assert_sessions_bit_identical(lhs: &SessionState, rhs: &SessionState) {
    assert_eq!(lhs.step, rhs.step, "session step mismatch");
    assert_eq!(
        lhs.token_history, rhs.token_history,
        "session token_history mismatch"
    );
    assert_eq!(
        lhs.model_state.last_hidden, rhs.model_state.last_hidden,
        "session last_hidden mismatch"
    );
    assert_eq!(
        lhs.model_state.layers.len(),
        rhs.model_state.layers.len(),
        "session layer count mismatch"
    );
    for (idx, (l_layer, r_layer)) in lhs
        .model_state
        .layers
        .iter()
        .zip(&rhs.model_state.layers)
        .enumerate()
    {
        match (l_layer, r_layer) {
            (
                LayerState::Kda {
                    conv_q: left_conv_query,
                    conv_k: left_conv_key,
                    conv_v: left_conv_value,
                    ssm: left_ssm,
                },
                LayerState::Kda {
                    conv_q: right_conv_query,
                    conv_k: right_conv_key,
                    conv_v: right_conv_value,
                    ssm: right_ssm,
                },
            ) => {
                assert_eq!(
                    left_conv_query.buffer, right_conv_query.buffer,
                    "layer {idx} KDA conv_q mismatch"
                );
                assert_eq!(
                    left_conv_key.buffer, right_conv_key.buffer,
                    "layer {idx} KDA conv_k mismatch"
                );
                assert_eq!(
                    left_conv_value.buffer, right_conv_value.buffer,
                    "layer {idx} KDA conv_v mismatch"
                );
                assert_eq!(
                    left_ssm.state, right_ssm.state,
                    "layer {idx} KDA ssm mismatch"
                );
            }
            (LayerState::Gqa(l_cache), LayerState::Gqa(r_cache)) => {
                assert_eq!(
                    l_cache.len(),
                    r_cache.len(),
                    "layer {idx} GQA cache len mismatch"
                );
                assert_eq!(
                    l_cache.capture_prefix_window_meta(),
                    r_cache.capture_prefix_window_meta(),
                    "layer {idx} GQA PrefixWindowMeta mismatch"
                );
                assert_eq!(
                    l_cache.active_window_kv_f32(),
                    r_cache.active_window_kv_f32(),
                    "layer {idx} GQA active window KV mismatch"
                );
                assert_eq!(l_cache.k, r_cache.k, "layer {idx} GQA raw k mismatch");
                assert_eq!(l_cache.v, r_cache.v, "layer {idx} GQA raw v mismatch");
            }
            (LayerState::Mla(l_mla), LayerState::Mla(r_mla)) => {
                assert_eq!(
                    l_mla.len(),
                    r_mla.len(),
                    "layer {idx} MLA cache len mismatch"
                );
            }
            _ => panic!("layer {idx} LayerState variant mismatch"),
        }
    }
}

#[test]
fn test_l145_ctx_checkpoint_restore_equivalence() -> Result<(), Box<dyn std::error::Error>> {
    let engine = build_hybrid_test_engine();
    let (prompt_a, prompt_b) = build_divergent_prompts();
    let vocab_size = engine.model.config.vocab_size;

    let mut session_a = engine.create_session()?;
    assert!(matches!(
        session_a.model_state.layers.get(1),
        Some(LayerState::Gqa(c)) if matches!(c.effective_layout(c.max_seq_len), KvLayout::Ring { window: SWA_WINDOW_TOKENS, .. })
    ));
    assert!(matches!(
        session_a.model_state.layers.get(2),
        Some(LayerState::Gqa(c)) if matches!(c.effective_layout(c.max_seq_len), KvLayout::Linear { .. })
    ));

    let ckpt_cfg = ContextCheckpointConfig::new(CHECKPOINT_INTERVAL, MAX_CHECKPOINTS);
    assert!(ckpt_cfg.is_enabled());

    let mut logits_a = vec![0.0_f32; vocab_size];
    let mut checkpoints: Vec<ContextCheckpoint> = Vec::new();

    // 1. Prefill prompt A (24 tokens) with checkpoint interval 8 -> captures checkpoints at 8, 16, 24.
    let prefilled_a = prefill_with_ctx_checkpoints(
        &engine,
        &prompt_a,
        ckpt_cfg,
        &mut session_a,
        &mut logits_a,
        &mut checkpoints,
    )?;
    assert_eq!(prefilled_a, PROMPT_LEN);
    assert_eq!(session_a.step, PROMPT_LEN);

    let positions: Vec<usize> = checkpoints.iter().map(|c| c.position).collect();
    assert_eq!(positions, vec![8, 16, 24]);

    let ckpt_16 = select_checkpoint_at_or_before(&checkpoints, DIVERGENCE_POS)
        .ok_or("expected checkpoint at or before divergence position 19")?;
    assert_eq!(ckpt_16.position, 16);
    assert!(ckpt_16.state_bytes() > 0);
    assert!(matches!(
        ckpt_16.layers.first(),
        Some(LayerCheckpointState::Kda { .. })
    ));
    assert!(matches!(
        ckpt_16.layers.get(1),
        Some(LayerCheckpointState::SwaRing { .. })
    ));
    assert!(matches!(
        ckpt_16.layers.get(2),
        Some(LayerCheckpointState::FullAttention)
    ));

    // 2. Restore checkpoint at position 16 (<= p = 19) and prefill only prompt_b[16..24].
    let (restored_pos, suffix_prefilled) = restore_and_prefill_from_divergence(
        &engine,
        &prompt_b,
        ckpt_cfg,
        &mut session_a,
        &mut logits_a,
        &mut checkpoints,
    )?;
    assert_eq!(restored_pos, 16);
    assert_eq!(suffix_prefilled, PROMPT_LEN - 16);
    assert_eq!(session_a.step, PROMPT_LEN);

    // 3. Fresh full prefill of prompt B from scratch.
    let mut session_b = engine.create_session()?;
    let mut logits_b = vec![0.0_f32; vocab_size];
    let chunk_size = PrefillChunkSize::new(1)?;
    flm_engine::prefill(
        &engine.model,
        &prompt_b,
        &mut session_b,
        Some(chunk_size),
        &mut logits_b,
    )?;

    // 4. Assert bit-identical SessionState and logits after checkpoint restore + suffix prefill.
    assert_sessions_bit_identical(&session_a, &session_b);
    assert_eq!(
        logits_a, logits_b,
        "logits after checkpoint restore + suffix prefill must match fresh prefill bit-for-bit"
    );

    // 5. Run 4 decode continuation steps on both sessions and assert bit-identical trajectory.
    let follow_tokens = [17_u32, 42_u32, 89_u32, 131_u32];
    for &tok in &follow_tokens {
        decode_step(&engine.model, tok, &mut session_a, &mut logits_a)?;
        decode_step(&engine.model, tok, &mut session_b, &mut logits_b)?;
        assert_sessions_bit_identical(&session_a, &session_b);
        assert_eq!(logits_a, logits_b);
    }

    Ok(())
}

#[test]
fn test_l145_config_and_fit_plan_ctx_checkpoint_accounting()
-> Result<(), Box<dyn std::error::Error>> {
    let srv_cfg: ServerConfig = serde_json::from_str(r#"{"ctx_checkpoints": 6}"#)?;
    assert_eq!(srv_cfg.ctx_checkpoints, Some(6));

    let alias_cfg: ServerConfig = serde_json::from_str(r#"{"swa_checkpoints": 5}"#)?;
    assert_eq!(alias_cfg.ctx_checkpoints, Some(5));

    let prefix_opts = PrefixCacheOptions {
        ctx_checkpoints: 4,
        ctx_checkpoint_interval_tokens: 16,
        ..PrefixCacheOptions::default()
    };
    assert_eq!(prefix_opts.ctx_checkpoints, 4);
    assert_eq!(prefix_opts.ctx_checkpoint_interval_tokens, 16);

    let engine = build_hybrid_test_engine();
    let spec = engine.model.spec();
    let profile = flm_common::policy::DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes: 8 * flm_common::policy::GIB_BYTES,
            available_budget_bytes: 6 * flm_common::policy::GIB_BYTES,
            device_local_budget_bytes: 6 * flm_common::policy::GIB_BYTES,
            pressure: flm_common::policy::MemoryPressure::Normal,
            architecture: flm_common::policy::MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: flm_common::policy::StorageProfile::default(),
        compute: flm_common::policy::ComputeProfile::default(),
        limits: flm_common::policy::DeviceLimits::default(),
        thermal: flm_common::policy::ThermalProfile::default(),
    };

    let mut target_no_ckpt = FitTarget::for_model(spec);
    target_no_ckpt.ctx_checkpoints = 0;
    let plan_no_ckpt = FitPlan::solve(&profile, spec, &target_no_ckpt);

    let mut target_with_ckpt = target_no_ckpt;
    target_with_ckpt.ctx_checkpoints = 4;
    let plan_with_ckpt = FitPlan::solve(&profile, spec, &target_with_ckpt);

    let expected_ckpt_bytes = compute_ctx_checkpoint_bytes(spec, 4, plan_with_ckpt.kv_precision, 1);
    assert!(
        expected_ckpt_bytes > 0,
        "hybrid model with KDA + SWA ring must have non-zero ctx_checkpoint_bytes"
    );
    assert_eq!(
        plan_with_ckpt.kv_cache_bytes,
        plan_no_ckpt
            .kv_cache_bytes
            .saturating_add(expected_ckpt_bytes)
    );
    assert_eq!(
        plan_with_ckpt.total_planned_bytes,
        plan_no_ckpt
            .total_planned_bytes
            .saturating_add(expected_ckpt_bytes)
    );

    // Verify per-session checkpoint store roundtrip.
    let sid = SessionId::new("l145-ckpt-store-test");
    let session = engine.create_session()?;
    let logits = vec![0.25_f32; engine.model.config.vocab_size];
    let ckpt = ContextCheckpoint::capture(&session, &logits);
    store_session_ctx_checkpoints(&sid, vec![ckpt.clone()]);
    assert_eq!(get_session_ctx_checkpoints(&sid), vec![ckpt.clone()]);
    assert_eq!(take_session_ctx_checkpoints(&sid), vec![ckpt]);
    assert_eq!(get_session_ctx_checkpoints(&sid).len(), 0);

    Ok(())
}

#[test]
fn test_gate_r_checkpoint_after_divergence_corrupts_state() -> Result<(), Box<dyn std::error::Error>>
{
    let engine = build_hybrid_test_engine();
    let (prompt_a, prompt_b) = build_divergent_prompts();
    let vocab_size = engine.model.config.vocab_size;
    let ckpt_cfg = ContextCheckpointConfig::new(CHECKPOINT_INTERVAL, MAX_CHECKPOINTS);

    let mut session_a = engine.create_session()?;
    let mut logits_a = vec![0.0_f32; vocab_size];
    let mut checkpoints: Vec<ContextCheckpoint> = Vec::new();
    let _prefilled = prefill_with_ctx_checkpoints(
        &engine,
        &prompt_a,
        ckpt_cfg,
        &mut session_a,
        &mut logits_a,
        &mut checkpoints,
    )?;

    // Fresh reference prefill of prompt B.
    let mut session_ref = engine.create_session()?;
    let mut logits_ref = vec![0.0_f32; vocab_size];
    let chunk_size = PrefillChunkSize::new(1)?;
    flm_engine::prefill(
        &engine.model,
        &prompt_b,
        &mut session_ref,
        Some(chunk_size),
        &mut logits_ref,
    )?;

    // Gate R sabotage: take the checkpoint captured at position 24 (> divergence position 19),
    // which contains KDA recurrent and SWA ring state polluted by prompt_a[19..24], and restore
    // its recurrent/SWA state at position 16 before prefilling prompt_b[16..24].
    let mut polluted_ckpt = checkpoints
        .iter()
        .find(|c| c.position == 24)
        .cloned()
        .ok_or("missing checkpoint at position 24")?;
    polluted_ckpt.position = 16;
    polluted_ckpt.token_prefix = prompt_b[..16].to_vec();
    for layer in &mut polluted_ckpt.layers {
        if let LayerCheckpointState::SwaRing {
            meta,
            k,
            k_v_len,
            v,
        } = layer
        {
            meta.logical_len = 16;
            meta.window_start = 16usize.saturating_sub(meta.window);
            *k_v_len = 16;
            k.truncate(16 * 64);
            v.truncate(16 * 64);
        }
    }

    let _restored_logits = polluted_ckpt.restore_into(&mut session_a)?;
    flm_engine::prefill(
        &engine.model,
        &prompt_b[16..],
        &mut session_a,
        Some(chunk_size),
        &mut logits_a,
    )?;

    // Polluted recurrent/SWA state from after the divergence point MUST NOT match fresh prefill of prompt B.
    assert_ne!(
        logits_a, logits_ref,
        "Gate R: restoring checkpoint state from after divergence point (24 > 19) must not match fresh prefill logits"
    );

    Ok(())
}
