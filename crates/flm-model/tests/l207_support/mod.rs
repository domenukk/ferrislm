//! Shared synthetic `SafeTensors`, GGUF, and numerical helpers for `Track L207.B` tests.

pub(crate) mod builders;
pub(crate) mod builders_runtime;

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{DType, Shape};
use flm_model::{LoadOptions, Model, load_model_from_sources_with_arch};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};
use gpu_compute::ComputeDevice;
use serde_json::Value;

/// Shared boxed error alias for integration test functions.
pub(crate) type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Single synthetic tensor entry `(name, dtype, shape, raw_bytes)`.
pub(crate) type TensorEntry = (String, DType, Vec<usize>, Vec<u8>);

/// Maximum Sinkhorn Birkhoff row/column deviation tolerance.
pub(crate) const MAX_ABS_DIFF_TOL: f32 = 1e-4;
/// Minimum Gate R output delta required to prove mutated weights are live.
pub(crate) const MUTATION_DIFF_MIN: f32 = 1e-4;

/// Construct a fresh CPU compute device handle.
#[must_use]
pub(crate) fn cpu_device() -> Arc<dyn ComputeDevice> {
    Arc::new(flm_ops::CpuDevice::new())
}

/// Generate a deterministic non-trivial `f32` vector from `(len, seed, scale)`.
#[must_use]
pub(crate) fn deterministic_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let phase = u32::try_from((i.wrapping_mul(17).wrapping_add(seed.wrapping_mul(31))) % 97)
            .expect("phase fits in u32");
        let angle = f32::from(u16::try_from(phase).expect("fits")) * 0.13_f32;
        out.push(angle.sin() * scale);
    }
    out
}

/// Encode `f32` slice as little-endian `BF16` bytes.
#[must_use]
pub(crate) fn bf16_bytes_from_f32(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
    }
    out
}

/// Encode `f32` slice as little-endian `F32` bytes.
#[must_use]
pub(crate) fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Serialize synthetic tensor entries into an in-memory `SafeTensors` archive.
pub(crate) fn build_safetensors(
    entries: &[TensorEntry],
) -> Result<Arc<SafeTensors>, Box<dyn std::error::Error>> {
    let mut decls = Vec::with_capacity(entries.len());
    for (name, dtype, shape, _) in entries {
        decls.push(DeclaredTensor::new(
            name.as_str(),
            *dtype,
            Shape::new(shape)?,
        )?);
    }
    let mut buf = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new())?;
    for (name, _, _, bytes) in entries {
        writer.write_tensor(name.as_str(), bytes)?;
    }
    let receipt = writer.finish()?;
    assert!(receipt.total_bytes > 0);
    Ok(Arc::new(SafeTensors::from_bytes(&buf)?))
}

/// Append a deterministic `BF16` tensor entry.
pub(crate) fn push_bf16(
    entries: &mut Vec<TensorEntry>,
    name: impl Into<String>,
    shape: Vec<usize>,
    seed: usize,
    scale: f32,
) {
    let numel: usize = shape.iter().product();
    let vals = deterministic_f32(numel, seed, scale);
    entries.push((name.into(), DType::BF16, shape, bf16_bytes_from_f32(&vals)));
}

/// Append a constant-valued `BF16` tensor entry.
pub(crate) fn push_bf16_const(
    entries: &mut Vec<TensorEntry>,
    name: impl Into<String>,
    shape: Vec<usize>,
    val: f32,
) {
    let numel: usize = shape.iter().product();
    let vals = vec![val; numel];
    entries.push((name.into(), DType::BF16, shape, bf16_bytes_from_f32(&vals)));
}

/// Append an explicit `F32` tensor entry.
pub(crate) fn push_f32_vals(
    entries: &mut Vec<TensorEntry>,
    name: impl Into<String>,
    shape: Vec<usize>,
    vals: &[f32],
) {
    entries.push((name.into(), DType::F32, shape, f32_bytes(vals)));
}

/// Quantize a dense `f32` matrix into raw `MXFP4` `(packed_bytes, e8m0_scales)`.
#[must_use]
pub(crate) fn quantize_mxfp4_raw(weights: &[f32], out_f: usize, in_f: usize) -> (Vec<u8>, Vec<u8>) {
    let mat = flm_quant::quantize_mxfp4(weights, out_f, in_f).expect("quantize_mxfp4");
    let w_bytes: Vec<u8> = mat.w_q.iter().flat_map(|w| w.to_le_bytes()).collect();
    (w_bytes, mat.scales_e8m0)
}

/// Run a forward pass over `tokens` on CPU and verify all output logits are finite.
pub(crate) fn run_forward_tokens(
    model: &Model,
    tokens: &[u32],
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut state = model.create_state();
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    model.forward(tokens, &mut state, &mut logits)?;
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "all logits must be finite"
    );
    Ok(logits)
}

/// Compute `max_i |a[i] - b[i]|`.
#[must_use]
pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// Load a [`Model`] directly from JSON config + synthetic `SafeTensors` entries.
pub(crate) fn load_model_from_entries(
    cfg: &Value,
    entries: &[TensorEntry],
) -> Result<Model, Box<dyn std::error::Error>> {
    let st = build_safetensors(entries)?;
    let cfg_bytes = serde_json::to_vec(cfg)?;
    let model = load_model_from_sources_with_arch(
        &cfg_bytes,
        &st,
        cpu_device(),
        None,
        &LoadOptions::default(),
    )?;
    Ok(model)
}
