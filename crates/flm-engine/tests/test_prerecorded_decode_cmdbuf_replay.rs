// verification-level: V5
//! `L89.D.1`: Acceptance test for pre-recorded static command buffer replay with parameter decoupling.
//!
//! Asserts bit-identical logits across 16 decode steps between native execution
//! and pre-recorded replay, verifying that `host_cmdbuf_recordings == 1`.
#![cfg(test)]

use std::sync::{Arc, Mutex};

static TEST_SERIAL_MUTEX: Mutex<()> = Mutex::new(());

use flm_common::Result;
use flm_engine::{
    SessionState,
    decode::{
        decode_step,
        replay::{
            dispatches_recorded_last_step, reset_decode_replay_cache,
            reset_decode_replay_invalidations_total, set_decode_replay_enabled,
            set_session_active_adapter,
        },
    },
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, vulkan::Context};

fn setup_test_model(num_layers: usize) -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed on Lavapipe"));
    let spec = TinyModelSpec {
        num_layers,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.eos_token_id = flm_common::types::TokenId::new(999_999);
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        0x5EED_0089_D00D,
    );
    (ctx, config, model)
}

#[test]
fn test_prerecorded_decode_cmdbuf_replay() -> Result<()> {
    const NUM_STEPS: usize = 16;
    let _lock_guard = TEST_SERIAL_MUTEX.lock().expect("test serial mutex");

    // Sequence of 16 token inputs
    let tokens = [
        10u32, 25, 42, 7, 88, 123, 4, 19, 67, 92, 111, 33, 44, 55, 66, 77,
    ];

    // 1. Run 16 decode steps with replay OFF (native execution baseline)
    let (_ctx_off, _config_off, model_off) = setup_test_model(2);
    set_decode_replay_enabled(false);
    set_session_active_adapter(None);

    let mut state_off = SessionState::for_model(&model_off);
    let mut recorded_logits_off = Vec::with_capacity(NUM_STEPS);

    for &tok in &tokens {
        let mut logits = vec![0.0f32; model_off.config.vocab_size];
        decode_step(&model_off, tok, &mut state_off, &mut logits)?;
        recorded_logits_off.push(logits);
    }
    assert_eq!(recorded_logits_off.len(), NUM_STEPS);

    // 2. Run 16 decode steps with replay ON
    let (_ctx_on, _config_on, model_on) = setup_test_model(2);
    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    reset_decode_replay_invalidations_total();

    let mut state_on = SessionState::for_model(&model_on);
    let mut recorded_logits_on = Vec::with_capacity(NUM_STEPS);
    let mut host_cmdbuf_recordings = 0usize;

    for (step_idx, &tok) in tokens.iter().enumerate() {
        let mut logits = vec![0.0f32; model_on.config.vocab_size];
        decode_step(&model_on, tok, &mut state_on, &mut logits)?;

        let recorded_dispatches = dispatches_recorded_last_step();
        if recorded_dispatches > 0 {
            host_cmdbuf_recordings += 1;
        }

        if step_idx > 0 {
            assert_eq!(
                recorded_dispatches, 0,
                "Step {step_idx}: Replay must record 0 new dispatches (replaying static command buffer)"
            );
        } else {
            assert!(
                recorded_dispatches > 0,
                "Step 0: Initial recording must record dispatches for static command buffer"
            );
        }

        recorded_logits_on.push(logits);
    }

    // Acceptance condition: host_cmdbuf_recordings == 1
    assert_eq!(
        host_cmdbuf_recordings, 1,
        "Acceptance condition failed: host_cmdbuf_recordings must be exactly 1 across {NUM_STEPS} steps, got {host_cmdbuf_recordings}"
    );

    // Acceptance condition: bit-identical logits across 16 steps
    for step_idx in 0..NUM_STEPS {
        let off_slice = &recorded_logits_off[step_idx];
        let on_slice = &recorded_logits_on[step_idx];
        assert_eq!(
            off_slice, on_slice,
            "Step {step_idx}: Logits differ between replay OFF and replay ON"
        );
    }

    set_decode_replay_enabled(true);
    Ok(())
}
