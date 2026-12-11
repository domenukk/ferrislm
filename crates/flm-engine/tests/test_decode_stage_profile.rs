// verification-level: V8
//! Acceptance test for L80.D.10: `DecodeStageProfile` in Resident mode at temperature 0.7.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{
    DecodeStageProfile, SamplingOptions, SessionState, decode_step_with_stage_profile,
};
use flm_model::ModelConfig;
use gpu_compute::{ComputeDevice, vulkan::Context};

#[test]
fn test_decode_stage_profile_resident_mode_fences_and_readbacks() {
    let _guard = flm_testkit::gpu::serial_guard();
    let ctx =
        Context::new().expect("Vulkan/Lavapipe context required for test_decode_stage_profile");
    let ctx: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let config =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");

    // In Resident mode, expert_store is None (all experts resident in GPU memory).
    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0003,
    );
    assert!(
        model.expert_store.is_none(),
        "Resident mode model has no expert_store"
    );

    // Attach active rank-16 LoRA adapters onto layer 0 attention/dense projections (`L83.A.3`).
    let rank = flm_ops::kernels::gemv_lora::DEFAULT_FUSED_LORA_RANK;
    if let Some(layer0) = model.layers.first_mut() {
        match &mut layer0.attention {
            flm_model::model::AttentionModule::Mla(mla) => {
                let in_f = mla.q_b_proj.in_features;
                let out_f = mla.q_b_proj.out_features;
                mla.q_b_lora = Some(
                    flm_model::LoraDelta::new(
                        "model.layers.0.attention.q_b_proj",
                        in_f,
                        out_f,
                        vec![0.01f32; rank * in_f],
                        vec![0.01f32; out_f * rank],
                    )
                    .expect("valid q_b_lora"),
                );
            }
            flm_model::model::AttentionModule::Kda(kda) => {
                let in_f = kda.q_proj.in_features;
                let out_f = kda.q_proj.out_features;
                kda.q_lora = Some(
                    flm_model::LoraDelta::new(
                        "model.layers.0.attention.q_proj",
                        in_f,
                        out_f,
                        vec![0.01f32; rank * in_f],
                        vec![0.01f32; out_f * rank],
                    )
                    .expect("valid q_lora"),
                );
            }
            flm_model::model::AttentionModule::Gqa(gqa) => {
                let in_f = gqa.q_proj.in_features;
                let out_f = gqa.q_proj.out_features;
                gqa.q_lora = Some(
                    flm_model::LoraDelta::new(
                        "model.layers.0.attention.q_proj",
                        in_f,
                        out_f,
                        vec![0.01f32; rank * in_f],
                        vec![0.01f32; out_f * rank],
                    )
                    .expect("valid q_lora"),
                );
            }
            flm_model::model::AttentionModule::Mamba2(_)
            | flm_model::model::AttentionModule::Rwkv7(_) => {}
        }
        if let flm_model::model::MlpModule::Dense(dense) = &mut layer0.mlp {
            let in_f = dense.gate_proj.in_features;
            let out_f = dense.gate_proj.out_features;
            dense.gate_lora = Some(
                flm_model::LoraDelta::new(
                    "model.layers.0.mlp.gate_proj",
                    in_f,
                    out_f,
                    vec![0.01f32; rank * in_f],
                    vec![0.01f32; out_f * rank],
                )
                .expect("valid gate_lora"),
            );
            dense.up_lora = Some(
                flm_model::LoraDelta::new(
                    "model.layers.0.mlp.up_proj",
                    in_f,
                    out_f,
                    vec![0.01f32; rank * in_f],
                    vec![0.01f32; out_f * rank],
                )
                .expect("valid up_lora"),
            );
        }
    }

    let mut state = SessionState::from_config(&config);
    state
        .ensure_gpu_state(&model)
        .expect("GPU decode state must initialize");

    let options = SamplingOptions {
        temperature: 0.8,
        top_k: Some(40),
        top_p: Some(0.9),
        repetition_penalty: Some(1.1),
        seed: Some(42),
        greedy: false,
        ..Default::default()
    };
    state.set_sampling_options(options);

    let mut out_logits = vec![0.0f32; config.vocab_size];
    let profile: DecodeStageProfile =
        decode_step_with_stage_profile(&model, 10, &mut state, &mut out_logits)
            .expect("GPU decode_step_with_stage_profile should succeed");

    let submissions_per_token = state.decode_telemetry().submissions;
    let fences_per_token = profile.fences_per_token();
    let readbacks_per_token = profile.readbacks_per_token();
    assert!(
        submissions_per_token == 1 && fences_per_token == 1 && readbacks_per_token == 1,
        "Stochastic sampling decode with active LoRA must have submissions_per_token == 1 && fences_per_token == 1 && readbacks_per_token == 1, got submissions={submissions_per_token}, fences={fences_per_token}, readbacks={readbacks_per_token}"
    );
    assert_eq!(profile.fences, 1);
    assert_eq!(profile.readbacks, 1);
    assert_eq!(profile.device_allocs, 0);
    assert_eq!(profile.host_allocs, 0);

    // Verify session state retains last_stage_profile
    let cached = state
        .last_stage_profile()
        .expect("session state must cache last_stage_profile");
    assert_eq!(cached, profile);

    // Run a subsequent step and assert the invariant holds across tokens
    let profile2 = decode_step_with_stage_profile(&model, 11, &mut state, &mut out_logits)
        .expect("second decode step should succeed");
    let submissions_per_token = state.decode_telemetry().submissions;
    let fences_per_token = profile2.fences_per_token();
    let readbacks_per_token = profile2.readbacks_per_token();
    assert!(
        submissions_per_token == 1 && fences_per_token == 1 && readbacks_per_token == 1,
        "Subsequent token decode must preserve submissions_per_token == 1 && fences_per_token == 1 && readbacks_per_token == 1"
    );
}
