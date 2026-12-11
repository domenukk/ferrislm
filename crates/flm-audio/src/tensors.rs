//! Minimal `f32` tensor decoding, hardware-dispatched CPU dot products, and neural audio codec
//! primitives shared across `flm-audio` modules without depending on GPU compute crates.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs::File,
    io::BufWriter,
    path::{Path, PathBuf},
};

use flm_common::{DType, Error, Result, Shape, sampling::f64_to_f32_lossy};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};

const U16_MAX_F32: f32 = 65_535.0;
const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_CUBIC_COEFF: f32 = 0.044_715;
const SNAKE_BETA_EPS: f32 = 1e-9;
const LOG_EXP_CLAMP_MIN: f32 = -20.0;
const LOG_EXP_CLAMP_MAX: f32 = 20.0;
const EXP_ACT_CLAMP_BOUND: f32 = 40.0;
const MODEL_SAFETENSORS_FILENAME: &str = "model.safetensors";
#[cfg(not(target_arch = "wasm32"))]
const MAX_AUDIO_CPU_THREADS: usize = 4;

#[inline]
pub(crate) fn usize_to_f32_clamped(val: usize) -> f32 {
    u16::try_from(val).map_or(U16_MAX_F32, f32::from)
}

/// Computes the dot product of two `f32` slices via the active `flm-cpu-kernels` SIMD dispatch
/// table (AVX-512, AVX2, NEON, WASM SIMD128, or scalar fallback).
#[inline]
#[must_use]
pub fn vec_dot_f32_cpu(a: &[f32], b: &[f32]) -> f32 {
    (flm_cpu_kernels::active_table().vec_dot_f32)(a, b)
}

/// Decodes an `F32`, `F16`, or `BF16` tensor from `st` into a contiguous `Vec<f32>`.
///
/// # Errors
/// Returns [`Error::Tensor`] if `name` is absent or stored in an unsupported dtype.
pub fn load_tensor_as_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let desc = st
        .desc(name)
        .ok_or_else(|| Error::Tensor(format!("Tensor '{name}' not found in safetensors")))?;
    let bytes = st.tensor_bytes(name)?;
    match desc.dtype {
        DType::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| half::f16::from_le_bytes(chunk).to_f32())
            .collect()),
        DType::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| half::bf16::from_le_bytes(chunk).to_f32())
            .collect()),
        DType::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect()),
        other => Err(Error::Tensor(format!(
            "Unsupported dtype {other:?} for float tensor '{name}'"
        ))),
    }
}

/// Decodes a required float tensor from `st` and returns `(dims, values)`.
///
/// # Errors
/// Returns [`Error::Tensor`] if absent or unsupported dtype, or [`Error::InvalidShape`] on length mismatch.
pub(crate) fn load_tensor_f32_with_shape(
    st: &SafeTensors,
    name: &str,
) -> Result<(Vec<usize>, Vec<f32>)> {
    let desc = st.desc(name).ok_or_else(|| {
        Error::Tensor(format!("Required tensor '{name}' missing from safetensors"))
    })?;
    let dims = desc.shape.as_slice().to_vec();
    let expected_numel: usize = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape(format!("Shape overflow for '{name}'")))?;
    let values = load_tensor_as_f32(st, name)?;
    if values.len() != expected_numel {
        return Err(Error::InvalidShape(format!(
            "Decoded element count {} != expected {expected_numel} for tensor '{name}'",
            values.len()
        )));
    }
    Ok((dims, values))
}

/// Decodes a required float tensor from `st` and enforces exact shape `expected_dims`.
///
/// # Errors
/// Returns [`Error::Tensor`] if absent or unsupported dtype, or [`Error::InvalidShape`] on shape mismatch.
pub(crate) fn load_tensor_f32_exact(
    st: &SafeTensors,
    name: &str,
    expected_dims: &[usize],
) -> Result<Vec<f32>> {
    let (actual_dims, values) = load_tensor_f32_with_shape(st, name)?;
    if actual_dims.as_slice() != expected_dims {
        return Err(Error::InvalidShape(format!(
            "Tensor '{name}' shape {actual_dims:?} != expected {expected_dims:?}"
        )));
    }
    Ok(values)
}

/// Resolves a codec checkpoint file or directory, probing direct `model.safetensors` and
/// optional nested subdirectories such as `audio_tokenizer` or `speech_tokenizer`.
#[must_use]
pub(crate) fn resolve_safetensors_path(dir_or_file: &Path, nested_subdirs: &[&str]) -> PathBuf {
    if dir_or_file.is_file() {
        return dir_or_file.to_path_buf();
    }
    let direct = dir_or_file.join(MODEL_SAFETENSORS_FILENAME);
    if direct.is_file() {
        return direct;
    }
    for subdir in nested_subdirs {
        let nested = dir_or_file.join(subdir).join(MODEL_SAFETENSORS_FILENAME);
        if nested.is_file() {
            return nested;
        }
    }
    dir_or_file.to_path_buf()
}

/// Serializes named `F32` tensors to a single `.safetensors` file on disk using [`SafeTensorsWriter`].
///
/// # Errors
/// Returns [`Error`] on shape mismatch, header serialization error, or filesystem failure.
pub(crate) fn write_f32_tensors_to_file(
    path: &Path,
    tensors: &[(String, Vec<usize>, &[f32])],
) -> Result<()> {
    let mut decls = Vec::with_capacity(tensors.len());
    for (name, dims, data) in tensors {
        let shape = Shape::new(dims)
            .map_err(|err| Error::InvalidShape(format!("Invalid shape for '{name}': {err}")))?;
        let expected = shape
            .numel()
            .map_err(|err| Error::InvalidShape(format!("Numel overflow for '{name}': {err}")))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "Cannot write tensor '{name}': data len {} != shape {dims:?} numel {expected}",
                data.len()
            )));
        }
        decls.push(DeclaredTensor::new(name.clone(), DType::F32, shape)?);
    }
    let file = File::create(path)?;
    let mut writer = SafeTensorsWriter::new(BufWriter::new(file), decls, BTreeMap::new())?;
    for (name, _dims, data) in tensors {
        let mut raw = Vec::with_capacity(data.len().saturating_mul(4));
        for &val in *data {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        writer.write_tensor(name, &raw)?;
    }
    let (_inner, _receipt) = writer.finish_into_inner()?;
    Ok(())
}

/// `SiLU` activation (`x / (1 + exp(-x))`).
#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x / (1.0_f32 + (-x.clamp(-EXP_ACT_CLAMP_BOUND, EXP_ACT_CLAMP_BOUND)).exp())
}

/// Logistic sigmoid activation (`1 / (1 + exp(-x))`).
#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x.clamp(-EXP_ACT_CLAMP_BOUND, EXP_ACT_CLAMP_BOUND)).exp())
}

/// Tanh-approximate GELU activation matching `PyTorch` `ConvNeXt` / `gelu_tanh`.
#[inline]
pub(crate) fn gelu_f32(x: f32) -> f32 {
    let inner = SQRT_2_OVER_PI * (x + GELU_CUBIC_COEFF * x * x * x);
    0.5_f32 * x * (1.0_f32 + inner.tanh())
}

/// `BigVGAN` `SnakeBeta` activation with log-scale `alpha` and `beta`:
/// `x + (1 / (exp(beta) + eps)) * sin^2(exp(alpha) * x)`.
#[inline]
pub(crate) fn snake_beta_f32(x: f32, log_alpha: f32, log_beta: f32) -> f32 {
    let alpha = log_alpha.clamp(LOG_EXP_CLAMP_MIN, LOG_EXP_CLAMP_MAX).exp();
    let beta = log_beta.clamp(LOG_EXP_CLAMP_MIN, LOG_EXP_CLAMP_MAX).exp();
    let sin_val = (alpha * x).sin();
    let sin_sq = sin_val * sin_val;
    x + sin_sq / (beta + SNAKE_BETA_EPS)
}

/// Row-wise `RMSNorm` over `[num_rows, dim]` stored contiguously.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension mismatch.
pub(crate) fn rmsnorm_rows(
    input: &[f32],
    weight: &[f32],
    dim: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    if dim == 0 || weight.len() != dim || !input.len().is_multiple_of(dim) {
        return Err(Error::InvalidShape(format!(
            "rmsnorm_rows mismatch: input={}, weight={}, dim={dim}",
            input.len(),
            weight.len()
        )));
    }
    let inv_dim = 1.0_f32 / usize_to_f32_clamped(dim);
    let mut out = vec![0.0_f32; input.len()];
    for (src_row, dst_row) in input.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean_sq = vec_dot_f32_cpu(src_row, src_row) * inv_dim;
        let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
        for ((dst, &x), &w) in dst_row.iter_mut().zip(src_row.iter()).zip(weight.iter()) {
            *dst = x * inv_rms * w;
        }
    }
    Ok(out)
}

/// Row-wise affine `LayerNorm` over `[num_rows, dim]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension mismatch.
pub(crate) fn layernorm_rows(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    dim: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    if dim == 0 || weight.len() != dim || bias.len() != dim || !input.len().is_multiple_of(dim) {
        return Err(Error::InvalidShape(format!(
            "layernorm_rows mismatch: input={}, weight={}, bias={}, dim={dim}",
            input.len(),
            weight.len(),
            bias.len()
        )));
    }
    let inv_dim = 1.0_f32 / usize_to_f32_clamped(dim);
    let mut out = vec![0.0_f32; input.len()];
    for (src_row, dst_row) in input.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean = src_row.iter().copied().sum::<f32>() * inv_dim;
        let var = src_row
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            * inv_dim;
        let inv_std = 1.0_f32 / (var + eps).sqrt();
        for (((dst, &x), &w), &b) in dst_row
            .iter_mut()
            .zip(src_row.iter())
            .zip(weight.iter())
            .zip(bias.iter())
        {
            *dst = ((x - mean) * inv_std) * w + b;
        }
    }
    Ok(out)
}

/// Executes a closure across contiguous chunk slices using up to `MAX_AUDIO_CPU_THREADS` scoped threads.
pub(crate) fn for_each_chunk_bounded<F>(out: &mut [f32], row_width: usize, min_work: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if row_width == 0 || out.is_empty() {
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let num_rows = out.len().div_euclid(row_width);
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(MAX_AUDIO_CPU_THREADS);
        if threads > 1 && num_rows >= 2 && out.len() >= min_work {
            let rows_per_chunk = num_rows.div_ceil(threads).max(1);
            let elem_per_chunk = rows_per_chunk.saturating_mul(row_width);
            let f_ref = &f;
            std::thread::scope(|scope| {
                for (chunk_idx, slice) in out.chunks_mut(elem_per_chunk).enumerate() {
                    let start_row = chunk_idx.saturating_mul(rows_per_chunk);
                    scope.spawn(move || f_ref(start_row, slice));
                }
            });
            return;
        }
    }
    #[cfg(target_arch = "wasm32")]
    if min_work == usize::MAX {
        return;
    }
    f(0, out);
}

/// Batched linear projection `[num_rows, in_dim] x [out_dim, in_dim]^T + bias` using SIMD dot products.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension mismatch.
pub(crate) fn linear_forward_rows(
    input: &[f32],
    num_rows: usize,
    in_dim: usize,
    out_dim: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let expected_in = num_rows.saturating_mul(in_dim);
    let expected_w = out_dim.saturating_mul(in_dim);
    if in_dim == 0
        || out_dim == 0
        || input.len() != expected_in
        || weight.len() != expected_w
        || bias.is_some_and(|b| b.len() != out_dim)
    {
        return Err(Error::InvalidShape(format!(
            "linear_forward_rows mismatch: in={} (exp {expected_in}), w={} (exp {expected_w})",
            input.len(),
            weight.len()
        )));
    }
    let mut out = vec![0.0_f32; num_rows.saturating_mul(out_dim)];
    for_each_chunk_bounded(&mut out, out_dim, 16_384, |start_row, chunk| {
        for (local_r, dst_row) in chunk.chunks_exact_mut(out_dim).enumerate() {
            let row_idx = start_row.saturating_add(local_r);
            let in_off = row_idx.saturating_mul(in_dim);
            let Some(x_row) = input.get(in_off..in_off.saturating_add(in_dim)) else {
                continue;
            };
            for (oc, (dst, w_row)) in dst_row
                .iter_mut()
                .zip(weight.chunks_exact(in_dim))
                .enumerate()
            {
                let b_val = bias.and_then(|b| b.get(oc).copied()).unwrap_or(0.0_f32);
                *dst = vec_dot_f32_cpu(w_row, x_row) + b_val;
            }
        }
    });
    Ok(out)
}

/// Transpose a `PyTorch` `Conv1d` weight tensor `[out_ch, in_ch, kernel]` to `[out_ch, kernel, in_ch]`
/// so each kernel tap is contiguous across `in_ch` for SIMD `vec_dot_f32_cpu`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `src.len() != out_ch * in_ch * kernel`.
pub(crate) fn transpose_conv1d_oik_to_oki(
    src: &[f32],
    out_ch: usize,
    in_ch: usize,
    kernel: usize,
) -> Result<Vec<f32>> {
    let expected = out_ch.saturating_mul(in_ch).saturating_mul(kernel);
    if src.len() != expected {
        return Err(Error::InvalidShape(format!(
            "Conv1d OIK transpose len {} != expected {expected}",
            src.len()
        )));
    }
    let mut dst = vec![0.0_f32; expected];
    for oc in 0..out_ch {
        for ic in 0..in_ch {
            let src_base = (oc.saturating_mul(in_ch).saturating_add(ic)).saturating_mul(kernel);
            for k in 0..kernel {
                let dst_idx = (oc.saturating_mul(kernel).saturating_add(k))
                    .saturating_mul(in_ch)
                    .saturating_add(ic);
                if let (Some(&val), Some(slot)) =
                    (src.get(src_base.saturating_add(k)), dst.get_mut(dst_idx))
                {
                    *slot = val;
                }
            }
        }
    }
    Ok(dst)
}

/// Geometry descriptor for [`causal_conv1d_oki_forward`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct CausalConv1dDims {
    pub(crate) num_steps: usize,
    pub(crate) in_ch: usize,
    pub(crate) out_ch: usize,
    pub(crate) kernel: usize,
    pub(crate) dilation: usize,
}

/// Execute causal dilated 1D convolution on `[num_steps, in_ch]` with `[out_ch, kernel, in_ch]` weights.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on buffer dimension mismatches.
pub(crate) fn causal_conv1d_oki_forward(
    input: &[f32],
    dims: CausalConv1dDims,
    weight_oki: &[f32],
    bias: &[f32],
) -> Result<Vec<f32>> {
    let CausalConv1dDims {
        num_steps,
        in_ch,
        out_ch,
        kernel,
        dilation,
    } = dims;
    let expected_in = num_steps.saturating_mul(in_ch);
    let expected_w = out_ch.saturating_mul(kernel).saturating_mul(in_ch);
    if in_ch == 0
        || out_ch == 0
        || kernel == 0
        || input.len() != expected_in
        || weight_oki.len() != expected_w
        || bias.len() != out_ch
    {
        return Err(Error::InvalidShape(format!(
            "causal_conv1d_oki_forward mismatch: in={} (exp {expected_in}), w={} (exp {expected_w}), b={} (exp {out_ch})",
            input.len(),
            weight_oki.len(),
            bias.len()
        )));
    }
    let dil = dilation.max(1);
    let k_stride = kernel.saturating_mul(in_ch);
    let mut out = vec![0.0_f32; num_steps.saturating_mul(out_ch)];
    let full_lag = kernel.saturating_sub(1).saturating_mul(dil);

    for_each_chunk_bounded(&mut out, out_ch, 4_096, |start_t, chunk| {
        for (local_t, dst_row) in chunk.chunks_exact_mut(out_ch).enumerate() {
            let t = start_t.saturating_add(local_t);
            let fast_contiguous = dil == 1 && t >= full_lag;
            if fast_contiguous {
                let src_start = t.saturating_sub(full_lag).saturating_mul(in_ch);
                let Some(src_win) = input.get(src_start..src_start.saturating_add(k_stride)) else {
                    continue;
                };
                for (oc, (dst, w_row)) in dst_row
                    .iter_mut()
                    .zip(weight_oki.chunks_exact(k_stride))
                    .enumerate()
                {
                    let b_val = bias.get(oc).copied().unwrap_or(0.0_f32);
                    *dst = vec_dot_f32_cpu(w_row, src_win) + b_val;
                }
            } else {
                for (oc, (dst, w_oc)) in dst_row
                    .iter_mut()
                    .zip(weight_oki.chunks_exact(k_stride))
                    .enumerate()
                {
                    let mut acc = bias.get(oc).copied().unwrap_or(0.0_f32);
                    for k in 0..kernel {
                        let lag = kernel
                            .saturating_sub(1)
                            .saturating_sub(k)
                            .saturating_mul(dil);
                        if let Some(src_t) = t.checked_sub(lag) {
                            let src_off = src_t.saturating_mul(in_ch);
                            let w_off = k.saturating_mul(in_ch);
                            if let (Some(src_vec), Some(w_vec)) = (
                                input.get(src_off..src_off.saturating_add(in_ch)),
                                w_oc.get(w_off..w_off.saturating_add(in_ch)),
                            ) {
                                acc += vec_dot_f32_cpu(w_vec, src_vec);
                            }
                        }
                    }
                    *dst = acc;
                }
            }
        }
    });
    Ok(out)
}

/// Phase-packed causal `ConvTranspose1d` weights (`[stride, out_ch, taps_per_phase, in_ch]`) enabling
/// gather-based SIMD `vec_dot_f32_cpu` execution matching `PyTorch` `ConvTranspose1d` with
/// `trim_right_ratio = 1.0` (`out_steps = in_steps * stride`).
#[derive(Debug, Clone)]
pub(crate) struct PhasePackedConvTranspose1d {
    in_ch: usize,
    out_ch: usize,
    stride: usize,
    taps_per_phase: usize,
    /// Layout `[stride, out_ch, taps_per_phase, in_ch]`, where tap `m` corresponds to
    /// kernel offset `k = phase + m * stride` reading input frame `src_t = (out_t - k) / stride`.
    weight_phase: Vec<f32>,
    bias: Vec<f32>,
}

impl PhasePackedConvTranspose1d {
    /// Pack a `PyTorch` `[in_ch, out_ch, kernel]` transposed convolution weight tensor.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if shapes are invalid.
    pub(crate) fn from_pytorch_iok(
        in_ch: usize,
        out_ch: usize,
        stride: usize,
        kernel: usize,
        weight_iok: &[f32],
        bias: Vec<f32>,
    ) -> Result<Self> {
        let expected_w = in_ch.saturating_mul(out_ch).saturating_mul(kernel);
        if in_ch == 0
            || out_ch == 0
            || stride == 0
            || kernel == 0
            || weight_iok.len() != expected_w
            || bias.len() != out_ch
        {
            return Err(Error::InvalidShape(format!(
                "PhasePackedConvTranspose1d mismatch: w={} (exp {expected_w}), b={} (exp {out_ch})",
                weight_iok.len(),
                bias.len()
            )));
        }
        let taps_per_phase = kernel.div_ceil(stride);
        let total = stride
            .saturating_mul(out_ch)
            .saturating_mul(taps_per_phase)
            .saturating_mul(in_ch);
        let mut weight_phase = vec![0.0_f32; total];
        for phase in 0..stride {
            for m in 0..taps_per_phase {
                let k = phase.saturating_add(m.saturating_mul(stride));
                if k >= kernel {
                    continue;
                }
                for oc in 0..out_ch {
                    let dst_base = ((phase.saturating_mul(out_ch).saturating_add(oc))
                        .saturating_mul(taps_per_phase)
                        .saturating_add(m))
                    .saturating_mul(in_ch);
                    for ic in 0..in_ch {
                        let src_idx = (ic.saturating_mul(out_ch).saturating_add(oc))
                            .saturating_mul(kernel)
                            .saturating_add(k);
                        if let (Some(&val), Some(slot)) = (
                            weight_iok.get(src_idx),
                            weight_phase.get_mut(dst_base.saturating_add(ic)),
                        ) {
                            *slot = val;
                        }
                    }
                }
            }
        }
        Ok(Self {
            in_ch,
            out_ch,
            stride,
            taps_per_phase,
            weight_phase,
            bias,
        })
    }

    pub(crate) const fn out_channels(&self) -> usize {
        self.out_ch
    }

    pub(crate) const fn stride(&self) -> usize {
        self.stride
    }

    /// Forward pass producing `[in_steps * stride, out_ch]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `input.len() != in_steps * in_ch`.
    pub(crate) fn forward(&self, input: &[f32], in_steps: usize) -> Result<Vec<f32>> {
        let expected_in = in_steps.saturating_mul(self.in_ch);
        if input.len() != expected_in {
            return Err(Error::InvalidShape(format!(
                "PhasePackedConvTranspose1d input len {} != expected {expected_in}",
                input.len()
            )));
        }
        let out_steps = in_steps.saturating_mul(self.stride);
        let mut out = vec![0.0_f32; out_steps.saturating_mul(self.out_ch)];
        let phase_stride = self
            .out_ch
            .saturating_mul(self.taps_per_phase)
            .saturating_mul(self.in_ch);
        let oc_stride = self.taps_per_phase.saturating_mul(self.in_ch);

        for_each_chunk_bounded(&mut out, self.out_ch, 4_096, |start_t, chunk| {
            for (local_t, dst_row) in chunk.chunks_exact_mut(self.out_ch).enumerate() {
                let out_t = start_t.saturating_add(local_t);
                let phase = out_t.rem_euclid(self.stride);
                let base_in_t = out_t.div_euclid(self.stride);
                let phase_base = phase.saturating_mul(phase_stride);
                for (oc, dst) in dst_row.iter_mut().enumerate() {
                    let mut acc = self.bias.get(oc).copied().unwrap_or(0.0_f32);
                    let w_oc_base = phase_base.saturating_add(oc.saturating_mul(oc_stride));
                    for m in 0..self.taps_per_phase {
                        if let Some(src_t) = base_in_t.checked_sub(m)
                            && src_t < in_steps
                        {
                            let src_off = src_t.saturating_mul(self.in_ch);
                            let w_off = w_oc_base.saturating_add(m.saturating_mul(self.in_ch));
                            if let (Some(src_vec), Some(w_vec)) = (
                                input.get(src_off..src_off.saturating_add(self.in_ch)),
                                self.weight_phase
                                    .get(w_off..w_off.saturating_add(self.in_ch)),
                            ) {
                                acc += vec_dot_f32_cpu(w_vec, src_vec);
                            }
                        }
                    }
                    *dst = acc;
                }
            }
        });
        Ok(out)
    }
}

/// Apply `NeoX` half-split `RoPE` in-place to `[num_steps, num_heads, head_dim]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `head_dim` is odd or buffer length mismatches.
pub(crate) fn apply_rope_neox_rows(
    buf: &mut [f32],
    num_steps: usize,
    num_heads: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<()> {
    let expected = num_steps.saturating_mul(num_heads).saturating_mul(head_dim);
    if head_dim == 0 || !head_dim.is_multiple_of(2) || buf.len() != expected {
        return Err(Error::InvalidShape(format!(
            "apply_rope_neox_rows mismatch: len={}, expected={expected}, head_dim={head_dim}",
            buf.len()
        )));
    }
    let half = head_dim.div_euclid(2);
    let head_dim_f64 =
        f64::from(u32::try_from(head_dim).map_err(|err| {
            Error::InvalidShape(format!("RoPE head_dim {head_dim} overflow: {err}"))
        })?);
    let mut inv_freqs = Vec::with_capacity(half);
    for pair in 0..half {
        let exp = f64::from(
            u32::try_from(pair.saturating_mul(2))
                .map_err(|err| Error::InvalidShape(format!("RoPE pair overflow: {err}")))?,
        ) / head_dim_f64;
        inv_freqs.push(1.0_f64 / rope_theta.powf(exp));
    }
    let step_stride = num_heads.saturating_mul(head_dim);
    for t in 0..num_steps {
        let pos_f64 = f64::from(
            u32::try_from(t)
                .map_err(|err| Error::InvalidShape(format!("RoPE step {t} overflow: {err}")))?,
        );
        let step_off = t.saturating_mul(step_stride);
        let Some(step_slice) = buf.get_mut(step_off..step_off.saturating_add(step_stride)) else {
            continue;
        };
        for head_slice in step_slice.chunks_exact_mut(head_dim) {
            let Some((first, second)) = head_slice.split_at_mut_checked(half) else {
                continue;
            };
            for ((a, b), &inv_f) in first
                .iter_mut()
                .zip(second.iter_mut())
                .zip(inv_freqs.iter())
            {
                let (sin_v, cos_v) = (pos_f64 * inv_f).sin_cos();
                let cos = f64_to_f32_lossy(cos_v, 1.0_f32);
                let sin = f64_to_f32_lossy(sin_v, 0.0_f32);
                let old_a = *a;
                let old_b = *b;
                *a = old_a * cos - old_b * sin;
                *b = old_a * sin + old_b * cos;
            }
        }
    }
    Ok(())
}

/// Geometry descriptor for [`causal_sliding_gqa_forward`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct CausalGqaDims {
    pub(crate) num_steps: usize,
    pub(crate) num_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) sliding_window: usize,
}

/// Causal sliding-window Grouped Query Attention on `[num_steps, num_heads, head_dim]` queries and
/// `[num_steps, num_kv_heads, head_dim]` keys/values.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if head geometry or buffer lengths disagree.
pub(crate) fn causal_sliding_gqa_forward(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    dims: CausalGqaDims,
) -> Result<Vec<f32>> {
    let CausalGqaDims {
        num_steps,
        num_heads,
        num_kv_heads,
        head_dim,
        sliding_window,
    } = dims;
    if num_heads == 0
        || num_kv_heads == 0
        || head_dim == 0
        || !num_heads.is_multiple_of(num_kv_heads)
    {
        return Err(Error::InvalidShape(format!(
            "Invalid GQA geometry: heads={num_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}"
        )));
    }
    let q_stride = num_heads.saturating_mul(head_dim);
    let kv_stride = num_kv_heads.saturating_mul(head_dim);
    let scale = 1.0_f32 / usize_to_f32_clamped(head_dim).sqrt();
    let group_size = num_heads.div_euclid(num_kv_heads);
    let mut out = vec![0.0_f32; num_steps.saturating_mul(q_stride)];
    let mut scores = Vec::with_capacity(num_steps);

    for step in 0..num_steps {
        let win_start = if sliding_window > 0 {
            step.saturating_add(1).saturating_sub(sliding_window)
        } else {
            0
        };
        let span = step.saturating_add(1).saturating_sub(win_start);
        for head in 0..num_heads {
            let kv_head = head.div_euclid(group_size);
            let q_off = step
                .saturating_mul(q_stride)
                .saturating_add(head.saturating_mul(head_dim));
            let Some(q_vec) = queries.get(q_off..q_off.saturating_add(head_dim)) else {
                continue;
            };
            scores.clear();
            let mut max_s = f32::NEG_INFINITY;
            for src_step in win_start..=step {
                let k_off = src_step
                    .saturating_mul(kv_stride)
                    .saturating_add(kv_head.saturating_mul(head_dim));
                let Some(k_vec) = keys.get(k_off..k_off.saturating_add(head_dim)) else {
                    continue;
                };
                let score = vec_dot_f32_cpu(q_vec, k_vec) * scale;
                if score > max_s {
                    max_s = score;
                }
                scores.push(score);
            }
            let mut sum_e = 0.0_f32;
            for score in &mut scores {
                *score = (*score - max_s).exp();
                sum_e += *score;
            }
            let inv_sum = if sum_e > 0.0_f32 {
                1.0_f32 / sum_e
            } else {
                0.0_f32
            };
            let Some(dst_head) = out.get_mut(q_off..q_off.saturating_add(head_dim)) else {
                continue;
            };
            for idx in 0..span {
                let weight = scores.get(idx).copied().unwrap_or(0.0_f32) * inv_sum;
                let src_step = win_start.saturating_add(idx);
                let v_off = src_step
                    .saturating_mul(kv_stride)
                    .saturating_add(kv_head.saturating_mul(head_dim));
                if let Some(v_vec) = values.get(v_off..v_off.saturating_add(head_dim)) {
                    for (dst, &val) in dst_head.iter_mut().zip(v_vec.iter()) {
                        *dst = weight.mul_add(val, *dst);
                    }
                }
            }
        }
    }
    Ok(out)
}
