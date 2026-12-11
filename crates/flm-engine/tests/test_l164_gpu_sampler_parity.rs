// verification-level: V5
#![forbid(unsafe_code)]
//! `L164.C.1` / `L164.C.2` Gate R tests for the inline GPU sampler.
//!
//! * The device `stochastic_sample` kernel keeps exactly the host chain's survivors (top-k, then
//!   top-p at temperature 1 over the top-k survivors, crossing token included) and its Gumbel-max
//!   draw follows `softmax(survivors / temperature)`.
//! * A decode step whose options are not device-expressible (`min_p`) reads the raw logits back and
//!   lets the host chain sample, instead of adopting a device draw that ignored `min_p`.
//! * Host-side sampling of a GPU session with `logit_bias` / DRY / `top_n_sigma` allocates no
//!   device memory (the removed epilogue uploaded two vocabulary-sized buffers per token).
//!
//! Requires a Vulkan device; Mesa Lavapipe suffices.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Shape, TokenId};
use flm_engine::{
    SessionState, decode_step,
    sampling::{LogitSamplerPipeline, SamplingOptions, SamplingParams, derive_step_seed},
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::ModelConfig;
use flm_ops::{
    GpuTensor,
    kernels::{
        dispatch_kernel_sync,
        sampling::{StochasticSampleParams, compile_stochastic_sample_kernel},
    },
};
use gpu_compute::{ComputeDevice, dispatch::Dispatch, vulkan::Context};

/// Vocabulary of the direct kernel fixtures.
const KERNEL_VOCAB: usize = 64;
/// Seed of the kernel logit fixture.
const KERNEL_LOGIT_SEED: u64 = 0x5EED_C164_00C1;
/// Half-width of the uniform logit fixture range.
const LOGIT_HALF_RANGE: f32 = 4.0;
/// Bits dropped from a 64-bit draw to keep 24 mantissa-exact bits.
const UNIT_DISCARD_BITS: u32 = 40;
/// `2^24`.
const UNIT_GRID: f32 = 16_777_216.0;
/// Top-k of the kernel fixture.
const KERNEL_TOP_K: u32 = 12;
/// Top-p of the kernel fixture.
const KERNEL_TOP_P: f32 = 0.8;
/// Temperature of the kernel fixture.
const KERNEL_TEMPERATURE: f32 = 0.7;
/// Gumbel draws in the distribution check.
const KERNEL_DRAWS: u32 = 1_500;
/// Base seed of the Gumbel draws.
const KERNEL_DRAW_SEED: u64 = 0xC164_0C1D;
/// Allowed deviation of an empirical frequency, in binomial standard deviations.
const FREQUENCY_SIGMAS: f64 = 4.5;
/// The kernel's masked-logit sentinel (`-FLT_MAX`); every survivor is far above half of it.
const MASKED_LOGIT_CUTOFF: f32 = f32::MIN / 2.0;

/// Seed of the decode-path model fixture.
const MODEL_SEED: u64 = 0xCA11_AB1E_5EED_0164;
/// Token fed to the decode step.
const DECODE_INPUT_TOKEN: u32 = 10;
/// `min_p` of the decode-path fixture (not device-expressible).
const DECODE_MIN_P: f32 = 0.2;
/// Request seed of the decode-path fixture.
const DECODE_SEED: u64 = 42;

/// Logit bias of the allocation test.
const LOGIT_BIAS: f32 = 2.5;
/// Biased token of the allocation test.
const BIASED_TOKEN: u32 = 3;
/// Extra logits beyond the measured headroom, guaranteeing the removed epilogue raised the peak.
const PEAK_MARGIN_LOGITS: usize = 1 << 16;
/// Largest headroom (bytes) for which the removed epilogue's buffers stay below Lavapipe limits.
const MAX_MEASURABLE_HEADROOM_BYTES: u64 = 96 << 20;
/// `f32` / `u32` element size.
const ELEMENT_BYTES: u64 = 4;
/// The removed epilogue uploaded logits and a same-sized scratch buffer.
const EPILOGUE_BUFFERS: u64 = 2;

fn vulkan_device() -> Arc<dyn ComputeDevice> {
    Arc::new(
        Context::new().expect("L164 GPU sampler tests require a Vulkan device (Lavapipe suffices)"),
    )
}

fn seeded_logits(seed: u64, vocab: usize) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    std::iter::repeat_with(|| {
        let bits = rng.next() >> UNIT_DISCARD_BITS;
        let unit = f32::from(u16::try_from(bits >> 8).expect("16-bit high part")).mul_add(
            256.0,
            f32::from(u8::try_from(bits & 0xFF).expect("low byte")),
        ) / UNIT_GRID;
        (2.0 * unit - 1.0) * LOGIT_HALF_RANGE
    })
    .take(vocab)
    .collect()
}

fn kernel_options() -> SamplingOptions {
    SamplingOptions {
        temperature: KERNEL_TEMPERATURE,
        top_k: Some(usize::try_from(KERNEL_TOP_K).expect("top_k fits usize")),
        top_p: Some(KERNEL_TOP_P),
        greedy: false,
        ..SamplingOptions::greedy()
    }
}

/// Host chain output for the kernel options: survivors keep finite, temperature-scaled logits.
fn host_chain_logits(base: &[f32]) -> Vec<f32> {
    let mut logits = base.to_vec();
    let mut pipeline = LogitSamplerPipeline::new(logits.len());
    let executed = pipeline.apply_chain(
        &mut logits,
        &[],
        None,
        &kernel_options().to_sampling_params(),
    );
    assert!(executed > 0, "host chain must run stages");
    logits
}

fn run_kernel(device: &Arc<dyn ComputeDevice>, base: &[f32], seed: u64) -> Vec<f32> {
    let kernel =
        compile_stochastic_sample_kernel(device.as_ref()).expect("compile stochastic_sample");
    run_compiled(device, kernel.as_ref(), base, seed)
}

fn run_compiled(
    device: &Arc<dyn ComputeDevice>,
    kernel: &dyn gpu_compute::kernel::ComputeKernel,
    base: &[f32],
    seed: u64,
) -> Vec<f32> {
    let logits = GpuTensor::from_f32(Arc::clone(device), Shape::from([base.len()]), base)
        .expect("upload logits");
    let [seed_lo, seed_hi]: [u32; 2] = bytemuck::cast(seed.to_le_bytes());
    let params = StochasticSampleParams {
        size: u32::try_from(base.len()).expect("vocab fits u32"),
        temperature: KERNEL_TEMPERATURE,
        top_k: KERNEL_TOP_K,
        top_p: KERNEL_TOP_P,
        seed_lo: u32::from_le(seed_lo),
        seed_hi: u32::from_le(seed_hi),
    };
    dispatch_kernel_sync(
        device.as_ref(),
        kernel,
        Dispatch::linear(1),
        &[&logits],
        &params,
    )
    .expect("dispatch stochastic_sample");
    logits.read_f32().expect("read back logits")
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .expect("non-empty")
}

#[test]
fn device_stochastic_kernel_keeps_exactly_the_host_chain_survivors() {
    let _guard = flm_testkit::gpu::serial_guard();
    let device = vulkan_device();
    let base = seeded_logits(KERNEL_LOGIT_SEED, KERNEL_VOCAB);
    let host = host_chain_logits(&base);
    let host_survivors: Vec<bool> = host.iter().map(|v| v.is_finite()).collect();
    let survivor_count = host_survivors.iter().filter(|&&s| s).count();
    assert!(
        survivor_count > 1 && survivor_count < usize::try_from(KERNEL_TOP_K).expect("fits"),
        "fixture must make top-p cut inside the top-k set, got {survivor_count} survivors"
    );

    let device_out = run_kernel(&device, &base, derive_step_seed(KERNEL_DRAW_SEED, 0));
    let device_survivors: Vec<bool> = device_out
        .iter()
        .map(|&v| v > MASKED_LOGIT_CUTOFF)
        .collect();
    assert_eq!(
        device_survivors, host_survivors,
        "device and host survivor sets differ"
    );
}

#[test]
fn device_stochastic_draws_follow_the_host_chain_distribution() {
    let _guard = flm_testkit::gpu::serial_guard();
    let device = vulkan_device();
    let kernel =
        compile_stochastic_sample_kernel(device.as_ref()).expect("compile stochastic_sample");
    let base = seeded_logits(KERNEL_LOGIT_SEED, KERNEL_VOCAB);
    let host = host_chain_logits(&base);
    let max = host
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = host
        .iter()
        .map(|&v| {
            if v.is_finite() {
                f64::from(v - max).exp()
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();

    let mut counts = vec![0u32; base.len()];
    for draw in 0..KERNEL_DRAWS {
        let out = run_compiled(
            &device,
            kernel.as_ref(),
            &base,
            derive_step_seed(KERNEL_DRAW_SEED, u64::from(draw)),
        );
        counts[argmax(&out)] += 1;
    }
    for (token, (&count, &weight)) in counts.iter().zip(&weights).enumerate() {
        let expected = weight / total;
        let observed = f64::from(count) / f64::from(KERNEL_DRAWS);
        let sigma = (expected * (1.0 - expected) / f64::from(KERNEL_DRAWS)).sqrt();
        assert!(
            (observed - expected).abs() <= FREQUENCY_SIGMAS * sigma,
            "token {token}: observed {observed}, expected {expected} ± {}",
            FREQUENCY_SIGMAS * sigma
        );
    }
}

fn seeded_session(
    device: &Arc<dyn ComputeDevice>,
) -> (flm_model::Model, SessionState, ModelConfig) {
    let config =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");
    let model = build_seeded_random_model(Arc::clone(device), &config, MODEL_SEED);
    assert!(
        model.word_embeddings.w_q.as_slice().iter().any(|&w| w != 0),
        "seeded model weights must be non-zero"
    );
    let mut state = SessionState::from_config(&config);
    state
        .ensure_gpu_state(&model)
        .expect("GPU decode state must initialize");
    (model, state, config)
}

#[test]
fn min_p_decode_step_reads_raw_logits_and_samples_on_host() {
    let _guard = flm_testkit::gpu::serial_guard();
    let device = vulkan_device();
    let (model, mut state, config) = seeded_session(&device);
    state.step = 1;
    state.set_cpu_logits_required(false);
    let options = SamplingOptions {
        temperature: KERNEL_TEMPERATURE,
        min_p: Some(DECODE_MIN_P),
        seed: Some(DECODE_SEED),
        greedy: false,
        ..SamplingOptions::greedy()
    };
    state.set_sampling_options(options);

    let mut out_logits = vec![0.0f32; config.vocab_size];
    decode_step(&model, DECODE_INPUT_TOKEN, &mut state, &mut out_logits).expect("decode_step");
    let finite = out_logits.iter().filter(|v| v.is_finite()).count();
    assert_eq!(
        finite, config.vocab_size,
        "a min_p step must read back raw logits, not the one-hot device draw"
    );

    let raw = out_logits.clone();
    let token = state
        .sample_token_step_with_workspace(
            &mut out_logits,
            &state.token_history,
            &options,
            None,
            None,
        )
        .expect("host chain samples");
    let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = max + DECODE_MIN_P.ln();
    let picked = raw[usize::try_from(token).expect("token fits usize")];
    assert!(
        picked >= floor,
        "token {token} logit {picked} below min_p floor {floor}"
    );
}

#[test]
fn host_sampling_of_gpu_session_allocates_no_device_memory() {
    let _guard = flm_testkit::gpu::serial_guard();
    let device = vulkan_device();
    let (_model, state, _config) = seeded_session(&device);
    let before = device.memory_usage().expect("Vulkan reports memory usage");
    let headroom = before.peak_allocated_bytes - before.allocated_bytes;
    assert!(
        headroom < MAX_MEASURABLE_HEADROOM_BYTES,
        "peak headroom {headroom} B too large to detect a per-token epilogue upload"
    );
    let logit_count = usize::try_from(headroom.div_ceil(EPILOGUE_BUFFERS * ELEMENT_BYTES))
        .expect("headroom fits usize")
        + PEAK_MARGIN_LOGITS;
    let base = seeded_logits(KERNEL_LOGIT_SEED ^ 0xC2, logit_count);
    let params = SamplingParams {
        temperature: KERNEL_TEMPERATURE,
        seed: Some(DECODE_SEED),
        top_n_sigma: Some(1.0),
        logit_bias: vec![(TokenId::new(BIASED_TOKEN), LOGIT_BIAS)],
        ..SamplingParams::default()
    };

    let mut gpu_logits = base.clone();
    let gpu_token = state
        .sample_token_with_workspace(&mut gpu_logits, &[], &params)
        .expect("GPU-session host sampling succeeds");
    let after = device.memory_usage().expect("Vulkan reports memory usage");
    assert_eq!(
        (after.allocated_bytes, after.peak_allocated_bytes),
        (before.allocated_bytes, before.peak_allocated_bytes),
        "host sampling must not allocate device buffers"
    );

    let mut host_logits = base;
    let host_token = flm_engine::sampling::sample_token_with_output(&mut host_logits, &[], &params)
        .expect("host chain samples")
        .token_id
        .get();
    assert_eq!(
        gpu_token, host_token,
        "GPU session must match the host chain"
    );
}
