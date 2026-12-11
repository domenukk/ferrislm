// verification-level: V5
//! Acceptance test for `L142.A.2`: Zero pipeline compiles after warm-up.
//!
//! Asserts that:
//! 1. Loading a model and executing `warmup_engine` eager warmup pre-compiles every pipeline
//!    needed for decode and prefill.
//! 2. `pipeline_compiles_total()` is strictly UNCHANGED (0 new compiles) across 32 decoded tokens
//!    and a 128-token prefill.
//! 3. Skipping warmup for a kernel family causes `pipeline_compiles_total()` to advance when that
//!    family is accessed post-warmup (Gate R proof).
#![cfg(test)]

use std::sync::{Arc, Mutex};

pub use flm_engine::warmup;

static TEST_SERIAL_MUTEX: Mutex<()> = Mutex::new(());

use flm_common::Result;
use flm_engine::{Engine, SessionState, decode::decode_step, prefill::prefill};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    ComputeDevice,
    device::{
        PipelineTrackingDevice, is_warmup_complete, pipeline_compiles_total,
        reset_pipeline_compiles_total, reset_warmup_complete,
    },
    vulkan::Context,
};
use warmup::{warmup_engine, warmup_model_skipping};

fn setup_model(num_layers: usize) -> (Arc<dyn ComputeDevice>, ModelConfig, Model) {
    let raw_ctx: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Vulkan Context::new must succeed in test environment"));
    let tracking_ctx: Arc<dyn ComputeDevice> = Arc::new(PipelineTrackingDevice::new(raw_ctx));
    let spec = TinyModelSpec {
        num_layers,
        ..TinyModelSpec::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&tracking_ctx),
        &config,
        0x5EED_D00D_0142,
    );
    (tracking_ctx, config, model)
}

#[test]
fn test_zero_pipeline_compiles_after_warmup() -> Result<()> {
    let lock_guard = TEST_SERIAL_MUTEX.lock().expect("test serial mutex");
    reset_warmup_complete();
    reset_pipeline_compiles_total();

    let (_ctx, config, model) = setup_model(4);
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(
        Arc::new(model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )?;
    assert!(
        engine.is_fully_resident(),
        "dense GPU Engine must report is_fully_resident == true"
    );
    assert!(
        engine.create_session()?.is_fully_resident,
        "dense GPU Engine session must inherit is_fully_resident == true"
    );

    // 1. Eager warmup of all model pipelines and runtime caches
    warmup_engine(&engine)?;

    assert!(
        is_warmup_complete(),
        "Warmup must be marked complete after warmup_engine"
    );

    // 2. Record compilation count baseline immediately after warmup
    let compiles_after_warmup = pipeline_compiles_total();
    assert!(
        compiles_after_warmup > 0,
        "Warmup must compile initial pipelines (found {compiles_after_warmup})"
    );

    // 3. Run 32 decoded tokens
    let mut state = SessionState::for_model(&engine.model);
    state.is_fully_resident = true;
    let mut logits = vec![0.0f32; config.vocab_size];

    for step_idx in 0..32 {
        let token = 100u32 + step_idx;
        decode_step(&engine.model, token, &mut state, &mut logits)?;
    }

    let compiles_after_decode = pipeline_compiles_total();
    assert_eq!(
        compiles_after_decode, compiles_after_warmup,
        "pipeline_compiles_total must remain strictly UNCHANGED across all 32 decoded tokens (before: {compiles_after_warmup}, after: {compiles_after_decode})"
    );

    // 4. Run one 512-token prefill (L153.D.3)
    let prompt_512: Vec<u32> = (1..=512)
        .map(|i| u32::try_from(i % 200 + 1).unwrap_or(1))
        .collect();
    let mut prefill_state = SessionState::for_model(&engine.model);
    prefill_state.is_fully_resident = true;
    let mut prefill_logits = vec![0.0f32; config.vocab_size];

    prefill(
        &engine.model,
        &prompt_512,
        &mut prefill_state,
        None,
        &mut prefill_logits,
    )
    .expect("512-token prefill must succeed");

    let compiles_after_prefill = pipeline_compiles_total();
    assert_eq!(
        compiles_after_prefill,
        compiles_after_warmup,
        "pipeline_compiles_total must remain strictly UNCHANGED across the 512-token prefill (before: {compiles_after_warmup}, after: {compiles_after_prefill}, last_kernel: {:?})",
        gpu_compute::device::last_compiled_kernel_id(),
    );

    drop(lock_guard);
    Ok(())
}

#[test]
fn test_gate_r_skipped_warmup_causes_counter_to_move() -> Result<()> {
    let lock_guard = TEST_SERIAL_MUTEX.lock().expect("test serial mutex");
    reset_warmup_complete();
    reset_pipeline_compiles_total();

    let (_ctx, _config, model) = setup_model(4);

    // Warm up model while skipping kda kernel family
    warmup_model_skipping(&model, Some("kda"))?;
    assert!(is_warmup_complete());

    let compiles_baseline = pipeline_compiles_total();

    // Access the skipped KDA kernel family post-warmup
    let kernels = model.ensure_kernels()?;
    let _wy = kernels.kda_chunkwise_wy_kernel()?;

    let compiles_post_access = pipeline_compiles_total();
    assert!(
        compiles_post_access > compiles_baseline,
        "Skipping warmup for kda must cause counter to advance when kda is accessed (before: {compiles_baseline}, after: {compiles_post_access})"
    );

    drop(lock_guard);
    Ok(())
}

#[test]
fn test_gate_r_excluding_prefill_from_warmup_advances_compiles() -> Result<()> {
    let lock_guard = TEST_SERIAL_MUTEX.lock().expect("test serial mutex");
    reset_warmup_complete();
    reset_pipeline_compiles_total();

    let (_ctx, config, model) = setup_model(4);

    // Warm up model while excluding prefill kernels from warm-up
    warmup_model_skipping(&model, Some("prefill"))?;
    assert!(is_warmup_complete());

    let compiles_baseline = pipeline_compiles_total();

    // Run a 512-token prefill post-warmup
    let prompt_512: Vec<u32> = (1..=512u32).map(|i| i % 200 + 1).collect();
    let mut prefill_state = SessionState::for_model(&model);
    prefill_state.is_fully_resident = true;
    let mut prefill_logits = vec![0.0f32; config.vocab_size];

    prefill(
        &model,
        &prompt_512,
        &mut prefill_state,
        None,
        &mut prefill_logits,
    )
    .expect("512-token prefill must succeed");

    let compiles_post_prefill = pipeline_compiles_total();
    assert!(
        compiles_post_prefill > compiles_baseline,
        "Gate R requirement: excluding prefill kernels from warm-up must cause compile delta > 0 (before: {compiles_baseline}, after: {compiles_post_prefill})"
    );

    drop(lock_guard);
    Ok(())
}
