// verification-level: V5
//! `L89.B.2`: Acceptance test for single-command-buffer full-GPU decode graph recording.
//!
//! Asserts that recording the decode graph into a single `CommandStream` results in
//! `queue_submissions_per_token == 1` and `per_layer_waits == 0` in `DecodeExecTier::FullGpu`.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{LayerIdx, TokenId};
use flm_engine::{
    DecodeStateMachine, DecodeStep, SessionState, state_machine::record::DecodeExecTier,
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn create_full_gpu_model(num_layers: usize) -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    let spec = TinyModelSpec {
        num_layers,
        ..Default::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_D00D_0089,
    );
    (ctx, config, model)
}

#[test]
fn test_single_submit_full_gpu_decode() -> flm_common::Result<()> {
    const TEST_LAYERS: usize = 32;
    let (_ctx, config, model) = create_full_gpu_model(TEST_LAYERS);
    assert_eq!(model.layers.len(), TEST_LAYERS);

    let mut state = SessionState::from_config(&config);
    state.is_fully_resident = true;
    assert!(!state.is_streaming_active());

    let mut logits = vec![0.0f32; config.vocab_size];

    for step_idx in 0..4 {
        let token = 42u32 + step_idx;
        let mut sm = DecodeStateMachine::new(&model, token, &mut state, &mut logits)?;

        assert_eq!(sm.exec_tier(), DecodeExecTier::FullGpu);
        assert_eq!(sm.step(), DecodeStep::Record(LayerIdx::new(0)));
        assert_eq!(sm.per_layer_waits, 0);

        // Record the entire 32-layer graph + RMSNorm + LM head + greedy argmax into single CommandStream.
        sm.advance_record()?;

        // Assert single submission per token and zero per-layer host waits.
        assert_eq!(
            sm.exec_tier(),
            DecodeExecTier::FullGpu,
            "Execution tier must be FullGpu"
        );
        assert_eq!(
            sm.queue_submissions_per_token(),
            1,
            "Must perform exactly 1 queue submission per token in FullGpu tier, found {}",
            sm.queue_submissions_per_token()
        );
        assert_eq!(
            sm.per_layer_waits, 0,
            "Must perform 0 per-layer host waits in FullGpu tier, found {}",
            sm.per_layer_waits
        );
        assert_eq!(sm.step(), DecodeStep::AwaitToken);

        // Synchronously wait for token completion.
        sm.wait_token_sync()?;
        assert!(sm.is_done());
        assert_eq!(sm.step(), DecodeStep::Done(TokenId::new(token)));
    }

    Ok(())
}
