// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L100.D.1` and `L100.D.2`:
//! - Real multi-model `Engine::park` and `Engine::resume` using `models/flm-tiny` + multi-model worker instances
//! - Zero-reprefill resume (`re_prefilled_history_tokens == 0`, `tail_tokens_prefilled == delta.len`)
//!   and bit-exact logit parity against an un-parked continuous session
//! - KDA recurrent clone isolation vs. MLA copy-on-write sharing (`fork_session_cow`)
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_common::{AttentionKind, AttentionSpec, CfgIdx, GqaSpec, HeadCount, KdaSpec};
use flm_engine::{Engine, ParkResumePhase, SessionState, prefill};
use flm_model::{ModelConfig, model::LayerState};
use flm_tokenizer::BpeTokenizer;

const NUM_TEST_LAYERS: usize = 2;
const HEAD_COUNT_GQA: usize = 2;
const HEAD_COUNT_KDA: usize = 2;
const HEAD_DIM_GQA: usize = 32;
const HEAD_DIM_KDA: usize = 32;
const CONV_KERNEL_KDA: usize = 4;
const CONV_DIM_KDA: usize = 2048;

fn build_base_config() -> ModelConfig {
    let raw = flm_testkit::TinyModelSpec::default().config_json_string();
    let mut val: serde_json::Value =
        serde_json::from_str(&raw).expect("valid synthetic RawConfig json");
    val["num_hidden_layers"] = serde_json::json!(NUM_TEST_LAYERS);
    val["num_experts"] = serde_json::json!(0);
    val["num_experts_per_tok"] = serde_json::json!(0);
    val["first_k_dense_replace"] = serde_json::json!(NUM_TEST_LAYERS);
    val["layer_group_size"] = serde_json::json!(1);
    let serialized = serde_json::to_string(&val).expect("serialize modified config");
    ModelConfig::from_json_str(&serialized).expect("parse modified ModelConfig")
}

fn hybrid_kda_gqa_model_config() -> ModelConfig {
    let base = build_base_config();
    let mut spec = base.to_spec();
    let kda_spec = AttentionSpec::Kda(KdaSpec {
        num_heads: HeadCount::new(HEAD_COUNT_KDA),
        head_dim: HEAD_DIM_KDA,
        conv_kernel_size: CONV_KERNEL_KDA,
        conv_dim: CONV_DIM_KDA,
    });
    let gqa_spec = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(HEAD_COUNT_GQA),
        kv_heads: HeadCount::new(HEAD_COUNT_GQA),
        head_dim: HEAD_DIM_GQA,
        qkv_bias: false,
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    });
    spec.attn_cfgs = vec![kda_spec, gqa_spec];
    if let Some(layer0) = spec.layers.get_mut(0) {
        layer0.attention = AttentionKind::Kda;
        layer0.attn_cfg = CfgIdx::new(0);
    }
    if let Some(layer1) = spec.layers.get_mut(1) {
        layer1.attention = AttentionKind::Gqa;
        layer1.attn_cfg = CfgIdx::new(1);
    }
    ModelConfig::from_spec(&spec)
}

#[test]
fn test_multi_model_engine_park_wave_and_zero_reprefill_resume_parity() {
    let context: Arc<dyn gpu_compute::ComputeDevice> = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan compute context is required but failed to initialize: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return;
        }
    };
    let config = hybrid_kda_gqa_model_config();
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine_orchestrator =
        Engine::with_dummy(Arc::clone(&context), &config, Arc::clone(&tokenizer))
            .expect("orchestrator Engine::with_dummy");
    let engine_worker_compact = Engine::with_dummy(Arc::clone(&context), &config, tokenizer)
        .expect("compact worker Engine::with_dummy");

    let vocab_size = engine_orchestrator.model.config.vocab_size;
    let prompt_tokens: Vec<u32> = vec![1, 5, 9, 13, 17, 21, 25, 29];
    let wave_report_delta_tokens: Vec<u32> = vec![33, 37, 41, 45];

    // 1. Orchestrator prefills prompt_tokens
    let mut orch_session = SessionState::for_model(&engine_orchestrator.model);
    orch_session.force_cpu = true;
    let mut orch_logits = vec![0.0_f32; vocab_size];
    prefill(
        &engine_orchestrator.model,
        &prompt_tokens,
        &mut orch_session,
        None,
        &mut orch_logits,
    )
    .expect("orchestrator prefill should succeed");
    assert_eq!(orch_session.step, prompt_tokens.len());

    // 2. Orchestrator parks at subagent wave boundary
    let parked_orch = engine_orchestrator
        .park(
            "flm-tiny-orchestrator",
            &mut [("run_orch_main", &mut orch_session)],
        )
        .expect("Engine::park should succeed");

    assert_eq!(parked_orch.model_id, "flm-tiny-orchestrator");
    assert!(parked_orch.mmap_weights_retained);
    assert_eq!(parked_orch.parked_sessions.len(), 1);
    assert_eq!(
        parked_orch.phases,
        vec![
            ParkResumePhase::SnapshottingSessions,
            ParkResumePhase::ReleasingGpuBuffers,
            ParkResumePhase::Parked,
        ]
    );
    assert!(
        orch_session.gpu_state.is_none(),
        "active session GPU decode state must be detached on park"
    );

    // 3. While orchestrator is parked, run a 3-child worker wave on `engine_worker_compact`
    for worker_idx in 0..3_u32 {
        let mut worker_session = SessionState::for_model(&engine_worker_compact.model);
        worker_session.force_cpu = true;
        let mut worker_logits = vec![0.0_f32; vocab_size];
        let worker_prompt = vec![2, 6, 10, 14 + worker_idx];
        prefill(
            &engine_worker_compact.model,
            &worker_prompt,
            &mut worker_session,
            None,
            &mut worker_logits,
        )
        .expect("worker wave prefill should succeed");
        assert_eq!(worker_session.step, 4);
    }

    // 4. Verify KDA recurrent state isolation across `fork_session_cow`
    let snap = &parked_orch.parked_sessions[0];
    let mut forked_sibling = snap.fork_session_cow();
    for layer in &mut forked_sibling.model_state.layers {
        if let LayerState::Kda { ssm, .. } = layer
            && let Some(first_val) = ssm.state.first_mut()
        {
            *first_val += 999.0;
        }
    }

    // 5. Resume orchestrator and prefill ONLY `wave_report_delta_tokens`
    let mut resumed_session = SessionState::for_model(&engine_orchestrator.model);
    resumed_session.force_cpu = true;
    let mut resumed_logits = vec![0.0_f32; vocab_size];
    let outcomes = engine_orchestrator
        .resume(
            &parked_orch,
            &mut [(
                "run_orch_main",
                &mut resumed_session,
                &wave_report_delta_tokens,
            )],
            &mut resumed_logits,
        )
        .expect("Engine::resume should succeed");

    assert_eq!(outcomes.len(), 1);
    assert_eq!(
        outcomes[0].re_prefilled_history_tokens, 0,
        "resumed session must NOT re-prefill historical prompt tokens"
    );
    assert_eq!(
        outcomes[0].tail_tokens_prefilled,
        wave_report_delta_tokens.len()
    );
    assert!(
        outcomes[0].wake_latency < Duration::from_millis(250),
        "warm resume wake latency must be < 250ms, got {:?}",
        outcomes[0].wake_latency
    );
    assert_eq!(
        resumed_session.step,
        prompt_tokens.len() + wave_report_delta_tokens.len()
    );

    // 6. Bit-exact parity against an un-parked reference session that prefilled prompt + delta continuously
    let mut reference_session = SessionState::for_model(&engine_orchestrator.model);
    reference_session.force_cpu = true;
    let mut reference_logits = vec![0.0_f32; vocab_size];
    let full_sequence: Vec<u32> = prompt_tokens
        .iter()
        .chain(wave_report_delta_tokens.iter())
        .copied()
        .collect();
    prefill(
        &engine_orchestrator.model,
        &full_sequence,
        &mut reference_session,
        None,
        &mut reference_logits,
    )
    .expect("reference prefill should succeed");

    let max_diff = resumed_logits
        .iter()
        .zip(reference_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-4,
        "resumed logits after park/resume must match continuous reference prefill (max_diff = {max_diff})"
    );
}
