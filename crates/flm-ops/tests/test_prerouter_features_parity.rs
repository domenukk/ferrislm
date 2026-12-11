// verification-level: V5
//! GPU vs CPU parity of `prerouter_features_kernel` on a software Vulkan device (`L100.B.1`):
//! the device-assembled `[h ‖ one-hot(current) ‖ one-hot(previous)]` feature block must be
//! bit-identical to [`prerouter_features_cpu`], both through the synchronous helper and through
//! the [`record_prerouter_features`] entry point the engine records into a token's own stream.
#![cfg(test)]

use std::{error::Error, sync::Arc};

use flm_common::{DType, Shape};
use flm_ops::{
    GpuTensor,
    kernels::{
        EXPERT_HISTORY_EMPTY, ExpertHistorySlot, PrerouterFeaturesBindings,
        PrerouterFeaturesGeometry, PrerouterFeaturesTensors, compile_prerouter_features_kernel,
        prerouter_features_cpu, prerouter_features_gpu, record_prerouter_features,
    },
};
use gpu_compute::{ComputeDevice, stream::CommandStream, vulkan::Context};

type TestResult = Result<(), Box<dyn Error>>;

/// Target-model shaped geometry: 23 layers, 16 heads, `feat_dim = 1536 + 2 × 128`.
const GEOMETRY: PrerouterFeaturesGeometry = PrerouterFeaturesGeometry {
    hidden_dim: 1536,
    num_experts: 128,
    top_k: 8,
    num_layers: 23,
    num_heads: 16,
};
/// First owner layer of the fixture heads (consumer = owner + 1).
const FIRST_OWNER_LAYER: u32 = 7;
/// Layers whose routed sets stay [`EXPERT_HISTORY_EMPTY`] (dense layers of the target model).
const DENSE_LAYERS: usize = 1;
/// Sentinel the output buffer starts with, so untouched elements are detected.
const OUTPUT_SENTINEL: f32 = -999.0;
/// Amplitude of the synthetic hidden state.
const HIDDEN_SCALE: f32 = 0.01;
/// Offset centring the synthetic hidden state on zero.
const HIDDEN_CENTER: i16 = 768;
/// Stride that spreads the synthetic routed sets over all experts.
const EXPERT_STRIDE: usize = 13;

fn synthetic_hidden() -> Result<Vec<f32>, Box<dyn Error>> {
    (0..GEOMETRY.hidden_dim)
        .map(|idx| {
            let centred = i16::try_from(idx)? - HIDDEN_CENTER;
            Ok(HIDDEN_SCALE * f32::from(centred))
        })
        .collect()
}

/// Deterministic routed sets: layer `l`, slot `s`, rank `k` → `((l·top_k + k)·STRIDE + s) mod E`.
fn synthetic_history() -> Result<Vec<u32>, Box<dyn Error>> {
    let mut history = vec![EXPERT_HISTORY_EMPTY; GEOMETRY.history_len()];
    for slot in [ExpertHistorySlot::Current, ExpertHistorySlot::Previous] {
        for layer in DENSE_LAYERS..GEOMETRY.num_layers {
            let offset = GEOMETRY.history_offset(slot, layer);
            for rank in 0..GEOMETRY.top_k {
                let expert = ((layer * GEOMETRY.top_k + rank) * EXPERT_STRIDE + slot.index())
                    % GEOMETRY.num_experts;
                let entry = history
                    .get_mut(offset + rank)
                    .ok_or("history offset out of range")?;
                *entry = u32::try_from(expert)?;
            }
        }
    }
    Ok(history)
}

fn owner_layers() -> Result<Vec<u32>, Box<dyn Error>> {
    let num_heads = u32::try_from(GEOMETRY.num_heads)?;
    Ok((0..num_heads)
        .map(|head| FIRST_OWNER_LAYER + head)
        .collect())
}

struct Fixture {
    device: Arc<dyn ComputeDevice>,
    hidden: GpuTensor,
    history: GpuTensor,
    owners: GpuTensor,
    feats: GpuTensor,
    expected: Vec<f32>,
}

fn fixture() -> Result<Fixture, Box<dyn Error>> {
    let device: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let hidden = synthetic_hidden()?;
    let history = synthetic_history()?;
    let owners = owner_layers()?;
    let mut expected = vec![OUTPUT_SENTINEL; GEOMETRY.feats_len()];
    prerouter_features_cpu(&GEOMETRY, &hidden, &history, &owners, &mut expected)?;
    if expected
        .iter()
        .any(|&v| v.to_bits() == OUTPUT_SENTINEL.to_bits())
    {
        return Err("CPU reference must write every output element".into());
    }
    let gpu_hidden = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([GEOMETRY.hidden_dim]),
        &hidden,
    )?;
    let gpu_history = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([GEOMETRY.history_len()]),
        &history,
    )?;
    let gpu_owners = GpuTensor::from_u32(
        Arc::clone(&device),
        Shape::from([GEOMETRY.num_heads]),
        &owners,
    )?;
    let gpu_feats = GpuTensor::from_f32(
        Arc::clone(&device),
        Shape::from([GEOMETRY.num_heads, GEOMETRY.feat_dim()]),
        &vec![OUTPUT_SENTINEL; GEOMETRY.feats_len()],
    )?;
    Ok(Fixture {
        device,
        hidden: gpu_hidden,
        history: gpu_history,
        owners: gpu_owners,
        feats: gpu_feats,
        expected,
    })
}

fn first_mismatch(actual: &[f32], expected: &[f32]) -> Option<(usize, f32, f32)> {
    if actual.len() != expected.len() {
        return Some((usize::MAX, f32::NAN, f32::NAN));
    }
    actual
        .iter()
        .zip(expected)
        .enumerate()
        .find(|(_, (a, e))| a.to_bits() != e.to_bits())
        .map(|(idx, (&a, &e))| (idx, a, e))
}

#[test]
fn test_prerouter_features_gpu_matches_cpu_reference() -> TestResult {
    let fx = fixture()?;
    let kernel = compile_prerouter_features_kernel(fx.device.as_ref(), DType::F32)?;
    let tensors = PrerouterFeaturesTensors {
        hidden: &fx.hidden,
        expert_history: &fx.history,
        owner_layers: &fx.owners,
        out_feats: &fx.feats,
    };
    prerouter_features_gpu(kernel.as_ref(), &tensors, &GEOMETRY)?;
    let actual = fx.feats.read_f32()?;
    assert_eq!(
        first_mismatch(&actual, &fx.expected),
        None,
        "device features must be bit-identical to the CPU reference"
    );
    Ok(())
}

#[test]
fn test_prerouter_features_recorded_into_command_stream() -> TestResult {
    let fx = fixture()?;
    let kernel = compile_prerouter_features_kernel(fx.device.as_ref(), DType::F32)?;
    let mut cmd = CommandStream::recording(Arc::clone(&fx.device))?;
    let bindings = PrerouterFeaturesBindings {
        hidden: &fx.hidden,
        expert_history: &fx.history,
        owner_layers: &fx.owners,
        out_feats: &fx.feats,
    };
    record_prerouter_features(&mut cmd, kernel.as_ref(), &bindings, &GEOMETRY)?;
    cmd.submit_and_wait()?;
    let actual = fx.feats.read_f32()?;
    assert_eq!(
        first_mismatch(&actual, &fx.expected),
        None,
        "recorded features must be bit-identical to the CPU reference"
    );
    Ok(())
}

#[test]
fn test_prerouter_features_rejects_unsupported_dtype() -> TestResult {
    let fx = fixture()?;
    let outcome = compile_prerouter_features_kernel(fx.device.as_ref(), DType::U32);
    assert!(
        matches!(outcome, Err(flm_common::Error::InvalidDType(_))),
        "U32 activations must be rejected with InvalidDType"
    );
    Ok(())
}
