// verification-level: V5
//! Integration test for Track `L103.H.2`: Lock-Free Per-Session `CommandStream` Ownership
//! & Fused Device Sampling (`0` Mutex Locks on Hot Decode).
//!
//! Peak RSS memory footprint: < 128 MiB (uses a compact 27-layer `TinyModelSpec`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{LayerIdx, TokenId};
use flm_engine::{
    DecodeStateMachine, DecodeStep, SessionState, state_machine::record::DecodeExecTier,
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

const NUM_DECODE_LAYERS: usize = 27;
const MODEL_RNG_SEED: u64 = 0x5EED_D00D_0103;
const FIRST_TEST_TOKEN: u32 = 19;
const DECODE_STEPS: u32 = 4;

fn create_27_layer_gpu_model() -> flm_common::Result<(Arc<dyn ComputeDevice>, ModelConfig, Model)> {
    let ctx_raw = Context::new()
        .map_err(|err| flm_common::Error::Compute(format!("Vulkan Context::new failed: {err}")))?;
    let ctx: Arc<dyn ComputeDevice> = Arc::new(ctx_raw);
    let spec = TinyModelSpec {
        num_layers: NUM_DECODE_LAYERS,
        ..Default::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())?;
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        MODEL_RNG_SEED,
    );
    Ok((ctx, config, model))
}

#[test]
fn test_27_layer_gpu_decode_acquires_zero_command_stream_mutex_locks() -> flm_common::Result<()> {
    let (_ctx, config, model) = create_27_layer_gpu_model()?;
    assert_eq!(model.layers.len(), NUM_DECODE_LAYERS);

    let mut state = SessionState::from_config(&config);
    state.is_fully_resident = true;
    state.set_greedy_decode(true);
    state.set_cpu_logits_required(false);

    // Warm up GPU state allocation once and reset any initialization lock counters.
    let gpu = Arc::clone(state.ensure_gpu_state(&model)?);
    gpu.cmd_primary.reset_lock_acquisitions();
    gpu.cmd_secondary.reset_lock_acquisitions();
    assert_eq!(state.command_stream_mutex_lock_acquisitions(), 0);
    assert!(state.cmd_primary_owned.is_some());
    assert!(state.cmd_secondary_owned.is_some());

    let mut logits = vec![0.0f32; config.vocab_size];

    for step_offset in 0..DECODE_STEPS {
        let token = FIRST_TEST_TOKEN + step_offset;
        {
            let mut sm = DecodeStateMachine::new(&model, token, &mut state, &mut logits)?;
            assert_eq!(sm.exec_tier(), DecodeExecTier::FullGpu);
            assert_eq!(sm.step(), DecodeStep::Record(LayerIdx::new(0)));
            assert_eq!(sm.per_layer_waits, 0);

            // Checkout must have taken per-session owned CommandStreams without acquiring any Mutex.
            assert_eq!(
                gpu.cmd_primary.lock_acquisitions(),
                0,
                "cmd_primary slot mutex must have 0 acquisitions during decode step {step_offset}"
            );
            assert_eq!(
                gpu.cmd_secondary.lock_acquisitions(),
                0,
                "cmd_secondary slot mutex must have 0 acquisitions during decode step {step_offset}"
            );

            // Record all 27 layers + RMSNorm + lm_head + penalties + sample_reduce/DeviceGreedyArgmax
            // directly into cmd_primary before the single end-of-token submit().
            sm.advance_record()?;

            assert_eq!(
                sm.queue_submissions_per_token(),
                1,
                "Expected exactly 1 queue submission per token across 27 layers"
            );
            assert_eq!(
                sm.per_layer_waits, 0,
                "Expected 0 per-layer host waits across 27 layers"
            );
            assert_eq!(sm.step(), DecodeStep::AwaitToken);

            sm.wait_token_sync()?;
            assert!(sm.is_done());
            assert_eq!(sm.step(), DecodeStep::Done(TokenId::new(token)));
        }

        // After DecodeStateMachine drop, owned CommandStreams are returned to SessionState with 0 Mutex locks.
        assert!(state.cmd_primary_owned.is_some());
        assert!(state.cmd_secondary_owned.is_some());
        assert_eq!(
            state.command_stream_mutex_lock_acquisitions(),
            0,
            "Total CommandStreamSlot mutex lock acquisitions must remain 0 after decode step {step_offset}"
        );
    }

    // Also verify flm_engine::decode_step end-to-end acquires 0 CommandStreamSlot mutex locks.
    flm_engine::decode_step(
        &model,
        FIRST_TEST_TOKEN + DECODE_STEPS,
        &mut state,
        &mut logits,
    )?;
    assert_eq!(
        state.command_stream_mutex_lock_acquisitions(),
        0,
        "flm_engine::decode_step must acquire 0 CommandStreamSlot mutex locks"
    );

    Ok(())
}
