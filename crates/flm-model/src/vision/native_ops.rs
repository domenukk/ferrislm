//! Shared pure-Rust math and weight-loading primitives for native multimodal encoders.
//!
//! Provides SIMD linear algebra, normalization, activations, audio spectral transforms,
//! and GGUF/`SafeTensors` weight loaders for `Qwen3.5-VL`, `Gemma-4 Vision`, `Gemma-4 Audio`,
//! `LFM3-VL`, and `LFM3-Audio`.

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::{gelu_erf_cpu, gelu_tanh_cpu, silu_cpu, vec_dot_f32_cpu};
use flm_safetensors::{GgufMappedStore, GgufTensorType, SafeTensors};

use crate::{
    loader::{
        multimodal_loader::load_or_dequantize_2d_matrix,
        tensors::{bytes_to_bf16_vec, load_tensor_as_f32},
    },
    modules::Linear,
};

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_MATMUL_WORK_THRESHOLD: usize = 32_768;
#[cfg(not(target_arch = "wasm32"))]
const MAX_VISION_CPU_THREADS: usize = 4;
const U16_MAX_F32: f32 = 65_535.0;
const SOFTPLUS_EXP_THRESHOLD: f32 = 20.0;
const HTK_MEL_SCALE_FACTOR: f64 = 2595.0;
const HTK_MEL_CORNER_HZ: f64 = 700.0;
const SLANEY_MIN_LOG_HZ: f64 = 1000.0;
const SLANEY_LIN_SLOPE: f64 = 3.0 / 200.0;
const SLANEY_LOG_BASE: f64 = 6.4;
const SLANEY_LOG_DIVISOR: f64 = 27.0;
const MIN_FILTER_DENOM: f64 = 1e-30;
const HALF_F32: f32 = 0.5;
const ONE_F32: f32 = 1.0;

/// Optional input/output activation clipping bounds used by `Gemma4ClippableLinear`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipBounds {
    /// Minimum input value before linear matmul.
    pub input_min: f32,
    /// Maximum input value before linear matmul.
    pub input_max: f32,
    /// Minimum output value after linear matmul.
    pub output_min: f32,
    /// Maximum output value after linear matmul.
    pub output_max: f32,
}

/// Dense linear layer with optional `Gemma4ClippableLinear` input/output activation clamping.
#[derive(Debug, Clone)]
pub struct ClippedLinear {
    /// Underlying dense linear transformation (`y = x @ W^T + b`).
    pub linear: Linear,
    /// Optional pre-matmul input and post-matmul output clamp bounds.
    pub clip: Option<ClipBounds>,
}

impl ClippedLinear {
    /// Construct a plain unclipped [`ClippedLinear`].
    #[must_use]
    pub const fn unclipped(linear: Linear) -> Self {
        Self { linear, clip: None }
    }

    /// Construct a [`ClippedLinear`] with explicit optional activation clipping bounds.
    #[must_use]
    pub const fn new(linear: Linear, clip: Option<ClipBounds>) -> Self {
        Self { linear, clip }
    }

    /// Execute batched matrix multiplication over `rows` rows of `in_features` into `output`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if input or output buffer lengths mismatch.
    pub fn forward_rows(&self, input: &[f32], rows: usize, output: &mut [f32]) -> Result<()> {
        if let Some(bounds) = self.clip {
            let clamped: Vec<f32> = input
                .iter()
                .map(|&v| v.clamp(bounds.input_min, bounds.input_max))
                .collect();
            linear_rows_simd(&self.linear, &clamped, rows, output)?;
            for v in output.iter_mut() {
                *v = v.clamp(bounds.output_min, bounds.output_max);
            }
            Ok(())
        } else {
            linear_rows_simd(&self.linear, input, rows, output)
        }
    }
}

/// Convert `usize` to `f32` losslessly for values up to `u16::MAX` (clamping above `u16::MAX`).
#[inline]
#[must_use]
pub fn usize_to_f32_clamped(val: usize) -> f32 {
    match u16::try_from(val) {
        Ok(v) => f32::from(v),
        Err(err) => {
            tracing::trace!(value = val, error = %err, "clamping usize to u16::MAX for f32");
            U16_MAX_F32
        }
    }
}

/// Convert `usize` to `f64` losslessly via `u32` (clamping above `u32::MAX`).
#[inline]
#[must_use]
pub fn usize_to_f64_clamped(val: usize) -> f64 {
    match u32::try_from(val) {
        Ok(v) => f64::from(v),
        Err(err) => {
            tracing::trace!(value = val, error = %err, "clamping usize to u32::MAX for f64");
            f64::from(u32::MAX)
        }
    }
}

/// Numerically stable `softplus(x) = ln(1 + exp(x))`.
#[inline]
#[must_use]
pub fn softplus_f32(x: f32) -> f32 {
    if x > SOFTPLUS_EXP_THRESHOLD {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
#[must_use]
pub fn sigmoid_f32(x: f32) -> f32 {
    ONE_F32 / (ONE_F32 + (-x).exp())
}

/// Exact `gelu_pytorch_tanh` elementwise activation.
#[inline]
#[must_use]
pub fn gelu_pytorch_tanh_f32(x: f32) -> f32 {
    gelu_tanh_cpu(x)
}

/// Exact `gelu` (erf) elementwise activation.
#[inline]
#[must_use]
pub fn gelu_erf_f32(x: f32) -> f32 {
    gelu_erf_cpu(x)
}

/// Exact `silu` elementwise activation.
#[inline]
#[must_use]
pub fn silu_f32(x: f32) -> f32 {
    silu_cpu(x)
}

/// Fast SIMD batched linear forward (`output[r, o] = dot(input[r], weight[o]) + bias[o]`).
///
/// Uses `flm_ops::kernels::elementwise::vec_dot_f32_cpu` and bounded multi-threading on native
/// targets when workload size warrants parallelization.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `input` or `output` buffer sizes mismatch `rows`.
pub fn linear_rows_simd(
    linear: &Linear,
    input: &[f32],
    rows: usize,
    output: &mut [f32],
) -> Result<()> {
    let in_f = linear.in_features;
    let out_f = linear.out_features;
    let expected_in = rows.saturating_mul(in_f);
    let expected_out = rows.saturating_mul(out_f);
    if input.len() != expected_in || output.len() != expected_out {
        return Err(Error::InvalidShape(format!(
            "linear_rows_simd shape mismatch: rows={rows}, in={} (expected {expected_in}), out={} (expected {expected_out})",
            input.len(),
            output.len()
        )));
    }
    if rows == 0 || out_f == 0 {
        return Ok(());
    }
    let weight = linear.weight.as_slice();
    let bias = linear.bias.as_deref();
    #[cfg(not(target_arch = "wasm32"))]
    let work = rows.saturating_mul(out_f).saturating_mul(in_f.max(1));

    #[cfg(not(target_arch = "wasm32"))]
    if rows >= 4 && work >= PARALLEL_MATMUL_WORK_THRESHOLD.saturating_mul(32) {
        let threads = MAX_VISION_CPU_THREADS.min(rows);
        let rows_per_chunk = rows.div_ceil(threads);
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in output
                .chunks_mut(rows_per_chunk.saturating_mul(out_f))
                .enumerate()
            {
                let start_row = chunk_idx.saturating_mul(rows_per_chunk);
                let chunk_rows = out_chunk.len().div_euclid(out_f);
                let in_start = start_row.saturating_mul(in_f);
                let in_end = start_row.saturating_add(chunk_rows).saturating_mul(in_f);
                let in_chunk = input.get(in_start..in_end).unwrap_or(&[]);
                let _handle = scope.spawn(move || {
                    compute_linear_chunk(weight, bias, in_f, out_f, in_chunk, out_chunk);
                });
            }
        });
        return Ok(());
    }

    compute_linear_chunk(weight, bias, in_f, out_f, input, output);
    Ok(())
}

fn compute_linear_chunk(
    weight: &[f32],
    bias: Option<&[f32]>,
    in_f: usize,
    out_f: usize,
    in_chunk: &[f32],
    out_chunk: &mut [f32],
) {
    for (x_row, y_row) in in_chunk
        .chunks_exact(in_f)
        .zip(out_chunk.chunks_exact_mut(out_f))
    {
        if let Some(b_slice) = bias {
            for ((dst, w_row), &b_val) in y_row
                .iter_mut()
                .zip(weight.chunks_exact(in_f))
                .zip(b_slice.iter())
            {
                *dst = vec_dot_f32_cpu(x_row, w_row) + b_val;
            }
        } else {
            for (dst, w_row) in y_row.iter_mut().zip(weight.chunks_exact(in_f)) {
                *dst = vec_dot_f32_cpu(x_row, w_row);
            }
        }
    }
}

/// Apply `LayerNorm` with scale `weight` and optional `bias` over `[rows, dim]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if buffer dimensions mismatch.
pub fn layernorm_rows_f32(
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    rows: usize,
    output: &mut [f32],
) -> Result<()> {
    let dim = weight.len();
    if dim == 0 {
        return Err(Error::InvalidShape(
            "layernorm_rows_f32 weight cannot be empty".to_owned(),
        ));
    }
    if let Some(b) = bias
        && b.len() != dim
    {
        return Err(Error::InvalidShape(format!(
            "layernorm_rows_f32 bias len {} != weight len {dim}",
            b.len()
        )));
    }
    let expected = rows.saturating_mul(dim);
    if input.len() != expected || output.len() != expected {
        return Err(Error::InvalidShape(format!(
            "layernorm_rows_f32 buffer mismatch: in={}, out={}, expected={expected}",
            input.len(),
            output.len()
        )));
    }
    let inv_dim = ONE_F32 / usize_to_f32_clamped(dim);
    for (src, dst) in input.chunks_exact(dim).zip(output.chunks_exact_mut(dim)) {
        let mean = src.iter().copied().sum::<f32>() * inv_dim;
        let var = src
            .iter()
            .map(|&x| {
                let d = x - mean;
                d * d
            })
            .sum::<f32>()
            * inv_dim;
        let inv_std = ONE_F32 / (var + eps).sqrt();
        if let Some(b) = bias {
            for ((out_val, &x), (&w, &bv)) in dst
                .iter_mut()
                .zip(src.iter())
                .zip(weight.iter().zip(b.iter()))
            {
                *out_val = (x - mean) * inv_std * w + bv;
            }
        } else {
            for ((out_val, &x), &w) in dst.iter_mut().zip(src.iter()).zip(weight.iter()) {
                *out_val = (x - mean) * inv_std * w;
            }
        }
    }
    Ok(())
}

/// Apply direct `RMSNorm` (`x * rsqrt(mean(x^2) + eps) * weight`, or scale-free when `weight` is
/// `None`) over `[rows, dim]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if buffer dimensions mismatch.
pub fn rmsnorm_rows_f32(
    input: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    rows: usize,
    dim: usize,
    output: &mut [f32],
) -> Result<()> {
    if dim == 0 {
        return Err(Error::InvalidShape(
            "rmsnorm_rows_f32 dim must be non-zero".to_owned(),
        ));
    }
    if let Some(w) = weight
        && w.len() != dim
    {
        return Err(Error::InvalidShape(format!(
            "rmsnorm_rows_f32 weight len {} != dim {dim}",
            w.len()
        )));
    }
    let expected = rows.saturating_mul(dim);
    if input.len() != expected || output.len() != expected {
        return Err(Error::InvalidShape(format!(
            "rmsnorm_rows_f32 buffer mismatch: in={}, out={}, expected={expected}",
            input.len(),
            output.len()
        )));
    }
    let inv_dim = ONE_F32 / usize_to_f32_clamped(dim);
    for (src, dst) in input.chunks_exact(dim).zip(output.chunks_exact_mut(dim)) {
        let mean_sq = vec_dot_f32_cpu(src, src) * inv_dim;
        let inv_rms = ONE_F32 / (mean_sq + eps).sqrt();
        if let Some(w) = weight {
            for ((out_val, &x), &wv) in dst.iter_mut().zip(src.iter()).zip(w.iter()) {
                *out_val = x * inv_rms * wv;
            }
        } else {
            for (out_val, &x) in dst.iter_mut().zip(src.iter()) {
                *out_val = x * inv_rms;
            }
        }
    }
    Ok(())
}

/// Apply `RMSNorm` in-place on a single slice `row`.
#[inline]
pub fn rmsnorm_slice_inplace(row: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    if row.is_empty() {
        return;
    }
    let inv_dim = ONE_F32 / usize_to_f32_clamped(row.len());
    let mean_sq = vec_dot_f32_cpu(row, row) * inv_dim;
    let inv_rms = ONE_F32 / (mean_sq + eps).sqrt();
    if let Some(w) = weight {
        for (val, &wv) in row.iter_mut().zip(w.iter()) {
            *val = *val * inv_rms * wv;
        }
    } else {
        for val in row.iter_mut() {
            *val *= inv_rms;
        }
    }
}

/// Apply numerically stable softmax in-place over `scores`.
#[inline]
pub fn softmax_inplace_f32(scores: &mut [f32]) {
    let max_val = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        scores.fill(0.0_f32);
        return;
    }
    let mut sum = 0.0_f32;
    for s in scores.iter_mut() {
        let e = (*s - max_val).exp();
        *s = e;
        sum += e;
    }
    if sum > 0.0_f32 {
        let inv = ONE_F32 / sum;
        for s in scores.iter_mut() {
            *s *= inv;
        }
    }
}

/// Load a `SafeTensors` tensor as `Vec<f32>` validating exact element count.
///
/// # Errors
/// Returns [`Error::Tensor`] or [`Error::InvalidShape`] if missing or mismatched.
pub fn load_st_f32_exact(st: &SafeTensors, name: &str, expected_elems: usize) -> Result<Vec<f32>> {
    let vals = load_tensor_as_f32(st, name)?;
    if vals.len() != expected_elems {
        return Err(Error::InvalidShape(format!(
            "SafeTensors tensor '{name}' has {} elements, expected {expected_elems}",
            vals.len()
        )));
    }
    Ok(vals)
}

/// Load a `SafeTensors` 1-element scalar (`[]` or `[1]`) as `f32`.
///
/// # Errors
/// Returns [`Error::Tensor`] or [`Error::InvalidShape`] if missing or not scalar.
pub fn load_st_scalar_f32(st: &SafeTensors, name: &str) -> Result<f32> {
    let vals = load_tensor_as_f32(st, name)?;
    match vals.as_slice() {
        [v] => Ok(*v),
        other => Err(Error::InvalidShape(format!(
            "SafeTensors scalar '{name}' has {} elements, expected 1",
            other.len()
        ))),
    }
}

/// Load a `SafeTensors` dense or MLX-affine quantized 2D linear matrix (`[out_features, in_features]`)
/// with optional bias.
///
/// # Errors
/// Returns [`Error`] if weight or bias tensors are missing or shapes mismatch.
pub fn load_st_linear(
    st: &SafeTensors,
    prefix: &str,
    in_features: usize,
    out_features: usize,
    require_bias: bool,
    quant_gs: usize,
) -> Result<Linear> {
    let weight = load_or_dequantize_2d_matrix(st, prefix, out_features, in_features, quant_gs)?;
    let expected = out_features.saturating_mul(in_features);
    if weight.len() != expected {
        return Err(Error::InvalidShape(format!(
            "Linear '{prefix}.weight' has {} elements, expected {expected} ({out_features}x{in_features})",
            weight.len()
        )));
    }
    let bias_name = format!("{prefix}.bias");
    let bias = if st.desc(&bias_name).is_some() {
        Some(load_st_f32_exact(st, &bias_name, out_features)?)
    } else if require_bias {
        return Err(Error::MissingTensor(bias_name));
    } else {
        None
    };
    Ok(Linear::new(in_features, out_features, weight, bias))
}

/// Load a `Gemma4ClippableLinear` (`{prefix}.linear.weight` + optional `{input,output}_{min,max}`,
/// falling back cleanly to `{prefix}.weight` when `use_clipped_linears` is `false`).
///
/// # Errors
/// Returns [`Error`] if required tensors are missing or shapes mismatch.
pub fn load_st_clipped_linear(
    st: &SafeTensors,
    prefix: &str,
    in_features: usize,
    out_features: usize,
    use_clipped_linears: bool,
    quant_gs: usize,
) -> Result<ClippedLinear> {
    let nested_weight = format!("{prefix}.linear.weight");
    let lin_prefix = if st.desc(&nested_weight).is_some() {
        format!("{prefix}.linear")
    } else {
        prefix.to_owned()
    };
    let linear = load_st_linear(st, &lin_prefix, in_features, out_features, false, quant_gs)?;
    let clip = if use_clipped_linears && st.desc(&format!("{prefix}.input_min")).is_some() {
        Some(ClipBounds {
            input_min: load_st_scalar_f32(st, &format!("{prefix}.input_min"))?,
            input_max: load_st_scalar_f32(st, &format!("{prefix}.input_max"))?,
            output_min: load_st_scalar_f32(st, &format!("{prefix}.output_min"))?,
            output_max: load_st_scalar_f32(st, &format!("{prefix}.output_max"))?,
        })
    } else {
        None
    };
    Ok(ClippedLinear::new(linear, clip))
}

/// Decode a GGUF tensor of any supported float or quantized block type into `Vec<f32>`,
/// verifying exact element count.
///
/// # Errors
/// Returns [`Error::Tensor`] or [`Error::InvalidShape`] on missing tensor, shape mismatch, or
/// dequantization failure.
pub fn load_gguf_tensor_f32_exact(
    store: &GgufMappedStore,
    name: &str,
    expected_elems: usize,
) -> Result<Vec<f32>> {
    let desc = store
        .tensors()
        .get(name)
        .ok_or_else(|| Error::Tensor(format!("Missing GGUF tensor: '{name}'")))?;
    let elem_count: usize = desc.dimensions.iter().try_fold(1_usize, |acc, &d| {
        let du = usize::try_from(d).map_err(|err| Error::InvalidShape(err.to_string()))?;
        acc.checked_mul(du)
            .ok_or_else(|| Error::InvalidShape(format!("Dimension overflow in GGUF '{name}'")))
    })?;
    if elem_count != expected_elems {
        return Err(Error::InvalidShape(format!(
            "GGUF tensor '{name}' element count {elem_count} (dims {:?}) != expected {expected_elems}",
            desc.dimensions
        )));
    }
    let raw = store.tensor_bytes(name)?;
    match desc.ggml_type {
        GgufTensorType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect()),
        GgufTensorType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| half::f16::from_le_bytes(chunk).to_f32())
            .collect()),
        GgufTensorType::BF16 => Ok(bytes_to_bf16_vec(raw)
            .into_iter()
            .map(half::bf16::to_f32)
            .collect()),
        other => {
            let mut out = vec![0.0_f32; expected_elems];
            flm_quant::dequant_gguf_tensor(other, raw, &mut out)?;
            Ok(out)
        }
    }
}

/// Decode an optional GGUF tensor into `Option<Vec<f32>>` when present.
///
/// # Errors
/// Returns [`Error`] if the tensor exists but has mismatched shape or corrupt payload.
pub fn load_gguf_optional_f32(
    store: &GgufMappedStore,
    name: &str,
    expected_elems: usize,
) -> Result<Option<Vec<f32>>> {
    if !store.tensors().contains_key(name) {
        return Ok(None);
    }
    load_gguf_tensor_f32_exact(store, name, expected_elems).map(Some)
}

/// Load a GGUF 2D linear layer (`{prefix}.weight` + optional `{prefix}.bias`) into [`Linear`].
///
/// GGUF stores matrix dimensions as `[in_features, out_features]` (`ne0 = in_features`,
/// `ne1 = out_features`), which is already row-major `[out_features, in_features]` in memory.
///
/// # Errors
/// Returns [`Error`] if the weight tensor is missing or dimensions mismatch.
pub fn load_gguf_linear(
    store: &GgufMappedStore,
    prefix: &str,
    in_features: usize,
    out_features: usize,
) -> Result<Linear> {
    let w_name = format!("{prefix}.weight");
    let weight =
        load_gguf_tensor_f32_exact(store, &w_name, out_features.saturating_mul(in_features))?;
    let b_name = format!("{prefix}.bias");
    let bias = load_gguf_optional_f32(store, &b_name, out_features)?;
    Ok(Linear::new(in_features, out_features, weight, bias))
}

/// Decode raw audio container bytes into `16,000 Hz` mono normalized `f32` PCM samples.
///
/// Supports `WAV`, `FLAC`, `MP3`, `OGG`, `M4A`, and raw `PCM16` via `hound`/`symphonia` and
/// polyphase sinc resampling (`flm-tokenizer` + `flm-audio`).
///
/// # Errors
/// Returns [`Error::Config`] if the audio container is empty, truncated, or unsupported.
pub fn decode_audio_to_16khz_mono_checked(raw_bytes: &[u8]) -> Result<Vec<f32>> {
    let decoded = flm_tokenizer::audio::decode_wav_or_pcm(raw_bytes)?;
    if decoded.samples.is_empty() {
        return Err(Error::Config(
            "Decoded audio container produced zero PCM samples".to_owned(),
        ));
    }
    if decoded.sample_rate == flm_audio::TARGET_AUDIO_SAMPLE_RATE_HZ {
        Ok(decoded.samples)
    } else {
        Ok(flm_audio::resample_sinc_to_16khz(
            &decoded.samples,
            decoded.sample_rate,
        ))
    }
}

/// Mel frequency scale mode for triangular Mel filterbanks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeMelScale {
    /// HTK Mel scale without Slaney area normalization (`Gemma4AudioFeatureExtractor`).
    HtkUnnormalized,
    /// Slaney Mel scale with `2 / (f_right - f_left)` area normalization (`LFM3-Audio` / Whisper).
    SlaneyAreaNormalized,
}

fn hz_to_mel_f64(hz: f64, scale: NativeMelScale) -> f64 {
    match scale {
        NativeMelScale::HtkUnnormalized => {
            HTK_MEL_SCALE_FACTOR * (1.0 + hz / HTK_MEL_CORNER_HZ).log10()
        }
        NativeMelScale::SlaneyAreaNormalized => {
            let min_log_mel = SLANEY_MIN_LOG_HZ * SLANEY_LIN_SLOPE;
            let log_step = SLANEY_LOG_BASE.ln() / SLANEY_LOG_DIVISOR;
            if hz < SLANEY_MIN_LOG_HZ {
                hz * SLANEY_LIN_SLOPE
            } else {
                min_log_mel + (hz / SLANEY_MIN_LOG_HZ).ln() / log_step
            }
        }
    }
}

fn mel_to_hz_f64(mel: f64, scale: NativeMelScale) -> f64 {
    match scale {
        NativeMelScale::HtkUnnormalized => {
            HTK_MEL_CORNER_HZ * (10.0_f64.powf(mel / HTK_MEL_SCALE_FACTOR) - 1.0)
        }
        NativeMelScale::SlaneyAreaNormalized => {
            let min_log_mel = SLANEY_MIN_LOG_HZ * SLANEY_LIN_SLOPE;
            let log_step = SLANEY_LOG_BASE.ln() / SLANEY_LOG_DIVISOR;
            if mel < min_log_mel {
                mel / SLANEY_LIN_SLOPE
            } else {
                SLANEY_MIN_LOG_HZ * ((mel - min_log_mel) * log_step).exp()
            }
        }
    }
}

/// Build an exact triangular Mel filterbank matrix of shape `[n_mels, n_fft / 2 + 1]` in `f64`
/// precision (matching Hugging Face `audio_utils.mel_filter_bank` and `llama.cpp` `mtmd-audio`).
#[must_use]
pub fn build_native_mel_filterbank(
    n_mels: usize,
    n_fft: usize,
    sample_rate: u32,
    f_min: f64,
    f_max: f64,
    scale: NativeMelScale,
) -> Vec<f32> {
    let n_bins = n_fft.div_euclid(2).saturating_add(1);
    let mut filters = vec![0.0_f32; n_mels.saturating_mul(n_bins)];
    if n_mels == 0 || n_bins < 2 || n_fft == 0 {
        return filters;
    }
    let mel_min = hz_to_mel_f64(f_min, scale);
    let mel_max = hz_to_mel_f64(f_max, scale);
    let total_pts = n_mels.saturating_add(2);
    let denom = usize_to_f64_clamped(total_pts.saturating_sub(1)).max(1.0);
    let mut hz_pts = Vec::with_capacity(total_pts);
    for idx in 0..total_pts {
        let mel = mel_min + (mel_max - mel_min) * (usize_to_f64_clamped(idx) / denom);
        hz_pts.push(mel_to_hz_f64(mel, scale));
    }

    let bin_step_hz = f64::from(sample_rate) / usize_to_f64_clamped(n_fft);
    for m in 0..n_mels {
        let f_left = hz_pts.get(m).copied().unwrap_or(0.0);
        let f_center = hz_pts.get(m.saturating_add(1)).copied().unwrap_or(0.0);
        let f_right = hz_pts.get(m.saturating_add(2)).copied().unwrap_or(0.0);
        let denom_l = (f_center - f_left).max(MIN_FILTER_DENOM);
        let denom_r = (f_right - f_center).max(MIN_FILTER_DENOM);
        let area_norm = match scale {
            NativeMelScale::HtkUnnormalized => 1.0,
            NativeMelScale::SlaneyAreaNormalized => 2.0 / (f_right - f_left).max(MIN_FILTER_DENOM),
        };
        let row_off = m.saturating_mul(n_bins);
        for k in 0..n_bins {
            let freq = usize_to_f64_clamped(k) * bin_step_hz;
            let raw_w = if freq >= f_left && freq <= f_center {
                (freq - f_left) / denom_l
            } else if freq > f_center && freq <= f_right {
                (f_right - freq) / denom_r
            } else {
                0.0
            };
            let w_f32 = flm_common::sampling::f64_to_f32_lossy(raw_w * area_norm, 0.0_f32);
            if let Some(slot) = filters.get_mut(row_off.saturating_add(k)) {
                *slot = w_f32;
            }
        }
    }
    filters
}

/// Extract positive-frequency STFT magnitudes `[num_frames, n_fft / 2 + 1]` using the workspace
/// `rustfft`-powered STFT implementation in [`flm_audio::liquid_codec::istft::stft_to_log_mag_unit_phase`].
///
/// The underlying `stft_to_log_mag_unit_phase` centers a periodic Hann window of length `win_length`
/// inside `n_fft` and pads `n_fft / 2` zeros on each side, so frame `f` spans
/// `[f * hop - win_length / 2 .. f * hop + win_length / 2]`. Passing `prepend_zeros` and
/// `skip_leading_frames` aligns any semicausal or unpadded window convention without hand-rolling FFT.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if STFT parameters are invalid or `num_frames` exceeds computed frames.
pub fn compute_stft_magnitudes_rustfft(
    pcm: &[f32],
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    prepend_zeros: usize,
    skip_leading_frames: usize,
    target_frames: usize,
) -> Result<Vec<f32>> {
    if target_frames == 0 {
        return Ok(Vec::new());
    }
    let mut shifted = Vec::with_capacity(prepend_zeros.saturating_add(pcm.len()));
    shifted.resize(prepend_zeros, 0.0_f32);
    shifted.extend_from_slice(pcm);
    let (triples, total_frames) = flm_audio::liquid_codec::istft::stft_to_log_mag_unit_phase(
        &shifted, n_fft, hop_length, win_length,
    )?;
    let n_bins = n_fft.div_euclid(2).saturating_add(1);
    let end_frame = skip_leading_frames.saturating_add(target_frames);
    if end_frame > total_frames {
        return Err(Error::InvalidShape(format!(
            "STFT produced {total_frames} frames, fewer than required {end_frame}"
        )));
    }
    let mut mags = Vec::with_capacity(target_frames.saturating_mul(n_bins));
    for f in skip_leading_frames..end_frame {
        let base = f.saturating_mul(n_bins).saturating_mul(3);
        for bin in 0..n_bins {
            let log_mag = triples
                .get(base.saturating_add(bin.saturating_mul(3)))
                .copied()
                .ok_or_else(|| Error::InvalidShape("STFT triple index out of bounds".to_owned()))?;
            // `stft_to_log_mag_unit_phase` clamps near-zero bins to -12.0 (~6.14e-6); map floor
            // back to 0.0 so silent frames match exact unfloored magnitude before `mel_floor`.
            let mag = if log_mag <= -11.999_9_f32 {
                0.0_f32
            } else {
                log_mag.exp()
            };
            mags.push(mag);
        }
    }
    Ok(mags)
}

/// Apply standard `rotate_half` `RoPE` in place to a single head slice.
///
/// Computes `q_embed = q * cos + rotate_half(q) * sin` over a slice of even length `rot_dim`,
/// where `cos_half` and `sin_half` each have length `rot_dim / 2`.
#[inline]
pub fn apply_rope_neox_slice(head: &mut [f32], cos_half: &[f32], sin_half: &[f32]) {
    let half = cos_half.len().min(sin_half.len());
    if head.len() < half.saturating_mul(2) {
        return;
    }
    let (first, second) = head.split_at_mut(half);
    for (((x0, x1), &c), &s) in first
        .iter_mut()
        .zip(second.iter_mut())
        .zip(cos_half.iter())
        .zip(sin_half.iter())
    {
        let a = *x0;
        let b = *x1;
        *x0 = a * c - b * s;
        *x1 = b * c + a * s;
    }
}

/// Bilinear 1D tap indices and linear weights matching `PyTorch` `F.interpolate(..., mode="bilinear", align_corners=True)`.
#[inline]
#[must_use]
pub fn bilinear_align_corners_taps(
    dst_idx: usize,
    dst_len: usize,
    src_len: usize,
) -> (usize, usize, f32) {
    if src_len <= 1 || dst_len <= 1 {
        return (0, 0, 0.0_f32);
    }
    let scale = usize_to_f32_clamped(src_len.saturating_sub(1))
        / usize_to_f32_clamped(dst_len.saturating_sub(1));
    let pos = usize_to_f32_clamped(dst_idx) * scale;
    let lo_f = pos.floor().max(0.0_f32);
    let max_idx = src_len.saturating_sub(1);
    let mut lo = 0_usize;
    while lo < max_idx && usize_to_f32_clamped(lo.saturating_add(1)) <= lo_f {
        lo = lo.saturating_add(1);
    }
    let hi = lo.saturating_add(1).min(max_idx);
    let frac = (pos - usize_to_f32_clamped(lo)).clamp(0.0_f32, ONE_F32);
    (lo, hi, frac)
}

/// Normalize an 8-bit pixel channel `u8` with `(u8 / 255.0 - mean) / std`.
#[inline]
#[must_use]
pub fn normalize_u8_channel(byte: u8, mean: f32, inv_std: f32) -> f32 {
    const INV_255: f32 = ONE_F32 / 255.0_f32;
    (f32::from(byte) * INV_255 - mean) * inv_std
}

/// Rescale an 8-bit pixel channel `u8` to `[-1.0, 1.0]` (`2.0 * (u8 / 255.0 - 0.5)`).
#[inline]
#[must_use]
pub fn rescale_u8_neg1_pos1(byte: u8) -> f32 {
    const INV_255: f32 = ONE_F32 / 255.0_f32;
    2.0_f32 * (f32::from(byte) * INV_255 - HALF_F32)
}
