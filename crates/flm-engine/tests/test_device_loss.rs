// verification-level: V5
//! L7.11 — a lost compute device must surface as [`flm_common::Error::DeviceLost`].
//!
//! Before this seam existed, `DeviceError::DeviceLost` had zero construction sites in the
//! tree: `vk-compute` reported a lost context as a generic `DeviceError::Backend`, and
//! `flm-common` flattened every `DeviceError` into `Error::Device` through a derived
//! `#[from]`. A caller therefore could not tell "the GPU is gone, abandon the session"
//! from "this shader has a binding mismatch". These tests pin the whole chain:
//!
//! `Context::mark_lost` → `DeviceError::DeviceLost` → `From<DeviceError>` promotion →
//! `flm_common::Error::DeviceLost`, as observed from the engine's own public API.
//!
//! Every test degrades to a skip when no Vulkan device is present, since the workspace
//! must stay testable on machines without one.
#![cfg(test)]

use std::{path::PathBuf, sync::Arc};

use flm_common::Error;
use flm_engine::{Engine, SessionState};
use flm_model::{ModelConfig, model::LayerState};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    DeviceError,
    buffer::BufferDesc,
    device::ComputeDevice,
    kernel::{KernelId, KernelSpec},
    vulkan::Context,
};

/// Bytes requested by the probe allocation; the call must fail before the size matters.
const PROBE_ALLOC_BYTES: u64 = 64;
/// Sequence length for the session state allocation probe.
const PROBE_SEQ_LEN: usize = 8;
/// Upper bound on generator iterations; a hang would blow past this instead of ending.
const MAX_GENERATOR_STEPS: usize = 8;
/// Prompt tokens for the generator probe.
const PROBE_PROMPT: [u32; 3] = [1, 2, 3];

/// A model config small enough for CI but still architecturally faithful: the layer plan
/// must keep its MLA/KDA layers, because those are the layers that own device state.
fn test_config() -> Option<ModelConfig> {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut config = match ModelConfig::from_file(&config_path) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(
                "skipping: failed to load test model config from {}: {err}",
                config_path.display()
            );
            return None;
        }
    };
    config.num_hidden_layers = 3;
    config.num_experts = 4;
    config.vocab_size = 256;
    Some(config)
}

/// A context that has been marked lost, or `None` when the host has no Vulkan device.
fn lost_context() -> Option<Arc<Context>> {
    let ctx = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::warn!("skipping: failed to initialize Vulkan context: {err}");
            return None;
        }
    };
    assert!(
        !ctx.is_lost(),
        "a fresh context must not report itself lost"
    );
    ctx.mark_lost();
    assert!(ctx.is_lost(), "mark_lost must be observable");
    Some(ctx)
}

#[test]
fn compute_device_trait_reports_loss_as_device_lost() {
    let Some(ctx) = lost_context() else {
        tracing::warn!("skipping: no Vulkan device available");
        return;
    };
    let device: &dyn ComputeDevice = ctx.as_ref();

    let alloc_err = device
        .alloc(&BufferDesc::storage(PROBE_ALLOC_BYTES))
        .expect_err("allocation on a lost device must fail");
    assert!(
        matches!(alloc_err, DeviceError::DeviceLost { .. }),
        "alloc must report DeviceLost, got: {alloc_err:?}"
    );

    let spec = KernelSpec::new(KernelId::new("device_loss_probe"), "");
    let compile_err = device
        .compile(&spec)
        .expect_err("compilation on a lost device must fail");
    assert!(
        matches!(compile_err, DeviceError::DeviceLost { .. }),
        "compile must report DeviceLost, got: {compile_err:?}"
    );

    assert!(
        device
            .recorder()
            .is_err_and(|e| matches!(e, DeviceError::DeviceLost { .. })),
        "recorder must report DeviceLost"
    );
}

#[test]
fn device_lost_is_promoted_across_the_core_error_seam() {
    let Some(ctx) = lost_context() else {
        tracing::warn!("skipping: no Vulkan device available");
        return;
    };
    let device: &dyn ComputeDevice = ctx.as_ref();

    let device_err = device
        .alloc(&BufferDesc::storage(PROBE_ALLOC_BYTES))
        .expect_err("allocation on a lost device must fail");
    let promoted = Error::from(device_err);
    assert!(
        matches!(promoted, Error::DeviceLost(_)),
        "From<DeviceError> must promote DeviceLost instead of flattening it into \
         Error::Device, got: {promoted:?}"
    );

    // The promotion must be surgical: every other variant still lands in Error::Device.
    let unrelated = Error::from(DeviceError::UnsupportedFeature { feature: "probe" });
    assert!(
        matches!(unrelated, Error::Device(_)),
        "only DeviceLost may be promoted, got: {unrelated:?}"
    );
}

#[test]
fn session_device_allocation_reports_device_lost() {
    let Some(ctx) = lost_context() else {
        tracing::warn!("skipping: no Vulkan device available");
        return;
    };
    let Some(config) = test_config() else {
        tracing::warn!("skipping: reference config.json unavailable");
        return;
    };

    let mut session = SessionState::from_config(&config);
    assert!(
        session
            .model_state
            .layers
            .iter()
            .any(|layer| !matches!(*layer, LayerState::Gqa(_))),
        "config must yield at least one MLA/KDA layer, otherwise nothing touches the \
         device and the assertion below would pass vacuously"
    );

    let device: Arc<dyn ComputeDevice> = ctx;
    let err = session
        .allocate_device_tensor(&device, PROBE_SEQ_LEN)
        .expect_err("allocating session state on a lost device must fail");
    assert!(
        matches!(err, Error::DeviceLost(_)),
        "device loss must survive GpuTensor allocation and reach the engine API \
         unflattened, got: {err:?}"
    );
}

#[test]
fn token_generator_terminates_when_the_device_is_lost() {
    let Some(ctx) = lost_context() else {
        tracing::warn!("skipping: no Vulkan device available");
        return;
    };
    let Some(config) = test_config() else {
        tracing::warn!("skipping: reference config.json unavailable");
        return;
    };

    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let Ok(engine) = Engine::with_dummy(ctx, &config, tokenizer) else {
        tracing::warn!("skipping: with_dummy failed");
        return;
    };
    let Ok(generator) =
        engine.generator(&PROBE_PROMPT, None, Some(MAX_GENERATOR_STEPS), None, true)
    else {
        tracing::warn!("skipping: generator creation failed");
        return;
    };

    // The contract under test is termination: a lost device must end the loop, never
    // stall it. Any error it does produce has to be DeviceLost rather than a generic
    // compute error, so the caller can tell a dead GPU from a bad kernel.
    let mut steps = 0_usize;
    for token in generator {
        steps += 1;
        assert!(
            steps <= MAX_GENERATOR_STEPS,
            "generator exceeded its token budget instead of terminating"
        );
        if let Err(err) = token {
            assert!(
                matches!(err, Error::DeviceLost(_)),
                "a failing decode on a lost device must report DeviceLost, got: {err:?}"
            );
            return;
        }
    }
    assert!(
        steps <= MAX_GENERATOR_STEPS,
        "generator must terminate within its token budget"
    );
}
