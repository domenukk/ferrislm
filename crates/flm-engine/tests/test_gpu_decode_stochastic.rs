// verification-level: V5
//! Integration test for GPU decode stochastic sampling and fast readback.
#![cfg(test)]

use std::sync::Arc;

use flm_engine::{
    SamplingOptions, SessionState, decode_step, state_machine::drivers::build_seeded_random_model,
};
use flm_model::ModelConfig;
use gpu_compute::{ComputeDevice, vulkan::Context};

const STOCHASTIC_DECODE_TEST_SEED: u64 = 0xCA11_AB1E_5EED_0042;

#[test]
fn test_gpu_decode_stochastic_and_repetition_penalty_fast_readback() {
    let Ok(ctx) = Context::new() else {
        tracing::warn!("Vulkan compute device unavailable; skipping GPU sampling test");
        return;
    };
    let ctx: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let config =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");

    let model = build_seeded_random_model(Arc::clone(&ctx), &config, STOCHASTIC_DECODE_TEST_SEED);
    let model_repeat =
        build_seeded_random_model(Arc::clone(&ctx), &config, STOCHASTIC_DECODE_TEST_SEED);
    assert_eq!(
        model.word_embeddings.w_q.as_slice(),
        model_repeat.word_embeddings.w_q.as_slice(),
        "Same seed must produce byte-identical model weights"
    );
    assert!(
        model.word_embeddings.w_q.as_slice().iter().any(|&w| w != 0),
        "Seeded model weights must be non-zero"
    );
    let mut state = SessionState::from_config(&config);
    state
        .ensure_gpu_state(&model)
        .expect("GPU decode state must initialize");
    state.step = 1;
    state.set_cpu_logits_required(false);
    let options = SamplingOptions {
        temperature: 0.8,
        top_k: Some(16),
        top_p: Some(0.9),
        repetition_penalty: Some(1.2),
        seed: Some(42),
        greedy: false,
        ..Default::default()
    };
    state.set_sampling_options(options);
    assert!(!state.debug_introspect_logits());

    let mut out_logits = vec![0.0f32; config.vocab_size];
    decode_step(&model, 10, &mut state, &mut out_logits)
        .expect("GPU decode_step with stochastic sampling should succeed");

    let gpu_tok = state
        .last_sampled_token
        .expect("GPU decode step should populate last_sampled_token");
    assert!((gpu_tok as usize) < config.vocab_size);

    // Verify 4-byte fast readback: only the 1-hot marker at gpu_tok is finite; every
    // unselected logit carries the NEG_INFINITY sentinel so a stochastic sampler can never
    // pick it.
    let finite_count = out_logits.iter().filter(|v| v.is_finite()).count();
    assert_eq!(
        finite_count, 1,
        "Standard GPU decode should use 4-byte out_token_id_buf readback (1-hot marker)"
    );
    assert!(
        out_logits
            .iter()
            .enumerate()
            .all(|(idx, v)| idx == gpu_tok as usize || v.to_bits() == f32::NEG_INFINITY.to_bits()),
        "Unselected fast-argmax logits must be NEG_INFINITY"
    );
    assert_eq!(out_logits[gpu_tok as usize].to_bits(), 1.0f32.to_bits());

    let sampled = state
        .sample_token_step_with_workspace(
            &mut out_logits,
            &state.token_history,
            &options,
            None,
            None,
        )
        .expect("sample_token_step_with_workspace should succeed");
    assert_eq!(sampled, gpu_tok);

    // Enable debug_introspect_logits and verify full readback resets fast pointer
    state.set_debug_introspect_logits(true);
    decode_step(&model, sampled, &mut state, &mut out_logits)
        .expect("GPU decode_step with debug_introspect_logits should succeed");
    if let Some(gpu) = &state.gpu_state {
        assert_eq!(
            gpu.last_fast_logits_ptr
                .load(std::sync::atomic::Ordering::Relaxed),
            0,
            "Full logits readback should reset last_fast_logits_ptr"
        );
    }
}
