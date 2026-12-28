//! Helper functions for decoding raw tensor byte streams and quantized linear weights.

use std::sync::Arc;

use flm_common::{DType, Result};
use flm_safetensors::SafeTensors;
use gpu_compute::{ComputeDevice, TypedBuffer};

use super::constants::{
    DEFAULT_FP8_BLOCK_SIZE_2D, SUFFIX_BIASES, SUFFIX_SCALES, SUFFIX_WEIGHT, SUFFIX_WEIGHT_SCALE,
    SUFFIX_WEIGHT_SCALE_INV,
};
pub use super::layers::load_gated_rmsnorm;
use crate::{
    constants::NIBBLES_PER_U32,
    modules::{
        linear::{QuantBuffer, QuantLinear},
        norm::RmsNorm,
    },
};

const FP8_SIGN_SHIFT: u32 = 7;
const FP8_E4M3_EXP_SHIFT: u32 = 3;
const FP8_E4M3_EXP_MASK: u32 = 0x0F;
const FP8_E4M3_MANT_MASK: u32 = 0x07;
const FP8_E4M3_EXP_MAX: u32 = 0x0F;
const FP8_E4M3_MANT_NAN: u32 = 0x07;
const FP8_E4M3_EXP_BIAS_DELTA: u32 = 120;
const FP8_E4M3_MANT_SHIFT: u32 = 20;
const FP8_E4M3_SUBNORMAL_STEP: f32 = 1.0_f32 / 512.0_f32;

const FP8_E5M2_EXP_SHIFT: u32 = 2;
const FP8_E5M2_EXP_MASK: u32 = 0x1F;
const FP8_E5M2_MANT_MASK: u32 = 0x03;
const FP8_E5M2_EXP_INF_NAN: u32 = 0x1F;
const FP8_E5M2_EXP_BIAS_DELTA: u32 = 112;
const FP8_E5M2_MANT_SHIFT: u32 = 21;
const FP8_E5M2_SUBNORMAL_STEP: f32 = 1.0_f32 / 65_536.0_f32;

const F32_SIGN_SHIFT: u32 = 31;
const F32_EXP_SHIFT: u32 = 23;
const F32_INF_BITS: u32 = 0x7F80_0000;
const F32_QNAN_BITS: u32 = 0x7FC0_0000;

const CANONICAL_FP8_BLOCK_CANDIDATES: &[usize] = &[DEFAULT_FP8_BLOCK_SIZE_2D, 64, 32, 256, 16];

/// Scale tensor layout for FP8 quantized weight matrices `[out_features, in_features]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8ScaleLayout {
    /// Single scalar / per-tensor scale (`[]`, `[1]`, or `[1, 1]`).
    PerTensor,
    /// Per-output-channel scale (`[out_features]` or `[out_features, 1]`).
    PerRow,
    /// Per-input-channel scale (`[1, in_features]`).
    PerCol,
    /// 2D block-wise scale (`[ceil(out_features / block_rows), ceil(in_features / block_cols)]`).
    Block2D {
        /// Number of output rows sharing one block scale (e.g. `128`).
        block_rows: usize,
        /// Number of input columns sharing one block scale (e.g. `128`).
        block_cols: usize,
    },
}

/// Decode an OCP FP8 E4M3FN byte (`1` sign, `4` exp bias `7`, `3` mantissa, `0x7F`/`0xFF` NaN) to `f32`.
#[inline]
#[must_use]
pub fn decode_fp8_e4m3fn(byte: u8) -> f32 {
    let raw = u32::from(byte);
    let sign = (raw >> FP8_SIGN_SHIFT) & 1;
    let exp = (raw >> FP8_E4M3_EXP_SHIFT) & FP8_E4M3_EXP_MASK;
    let mant = raw & FP8_E4M3_MANT_MASK;

    if exp == FP8_E4M3_EXP_MAX && mant == FP8_E4M3_MANT_NAN {
        return f32::from_bits((sign << F32_SIGN_SHIFT) | F32_QNAN_BITS);
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << F32_SIGN_SHIFT);
        }
        let mant_u8 = byte & 0x07;
        let mag = f32::from(mant_u8) * FP8_E4M3_SUBNORMAL_STEP;
        return if sign != 0 { -mag } else { mag };
    }
    let f32_bits = (sign << F32_SIGN_SHIFT)
        | ((exp + FP8_E4M3_EXP_BIAS_DELTA) << F32_EXP_SHIFT)
        | (mant << FP8_E4M3_MANT_SHIFT);
    f32::from_bits(f32_bits)
}

/// Decode an OCP FP8 E5M2 byte (`1` sign, `5` exp bias `15`, `2` mantissa, `±Inf` & `NaN`) to `f32`.
#[inline]
#[must_use]
pub fn decode_fp8_e5m2(byte: u8) -> f32 {
    let raw = u32::from(byte);
    let sign = (raw >> FP8_SIGN_SHIFT) & 1;
    let exp = (raw >> FP8_E5M2_EXP_SHIFT) & FP8_E5M2_EXP_MASK;
    let mant = raw & FP8_E5M2_MANT_MASK;

    if exp == FP8_E5M2_EXP_INF_NAN {
        if mant == 0 {
            return f32::from_bits((sign << F32_SIGN_SHIFT) | F32_INF_BITS);
        }
        return f32::from_bits(
            (sign << F32_SIGN_SHIFT) | F32_QNAN_BITS | (mant << FP8_E5M2_MANT_SHIFT),
        );
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << F32_SIGN_SHIFT);
        }
        let mant_u8 = byte & 0x03;
        let mag = f32::from(mant_u8) * FP8_E5M2_SUBNORMAL_STEP;
        return if sign != 0 { -mag } else { mag };
    }
    let f32_bits = (sign << F32_SIGN_SHIFT)
        | ((exp + FP8_E5M2_EXP_BIAS_DELTA) << F32_EXP_SHIFT)
        | (mant << FP8_E5M2_MANT_SHIFT);
    f32::from_bits(f32_bits)
}

fn decode_fp8_byte(dtype: DType, byte: u8) -> Result<f32> {
    match dtype {
        DType::F8E4M3 => Ok(decode_fp8_e4m3fn(byte)),
        DType::F8E5M2 => Ok(decode_fp8_e5m2(byte)),
        other => Err(flm_common::Error::Tensor(format!(
            "Expected FP8 dtype (F8E4M3/F8E5M2), got {other:?}"
        ))),
    }
}

fn infer_fp8_axis_block(dim: usize, scale_dim: usize, preferred: Option<usize>) -> Result<usize> {
    if scale_dim == 0 {
        return Err(flm_common::Error::Tensor(
            "FP8 scale dimension cannot be zero".to_owned(),
        ));
    }
    if scale_dim == 1 {
        return Ok(dim.max(1));
    }
    if scale_dim == dim {
        return Ok(1);
    }
    if let Some(pref) = preferred
        && pref > 0
        && dim.div_ceil(pref) == scale_dim
    {
        return Ok(pref);
    }
    if dim.div_ceil(DEFAULT_FP8_BLOCK_SIZE_2D) == scale_dim {
        return Ok(DEFAULT_FP8_BLOCK_SIZE_2D);
    }
    if dim.is_multiple_of(scale_dim) {
        return Ok(dim.div_euclid(scale_dim));
    }
    for &cand in CANONICAL_FP8_BLOCK_CANDIDATES {
        if dim.div_ceil(cand) == scale_dim {
            return Ok(cand);
        }
    }
    let approx = dim.div_ceil(scale_dim);
    if approx > 0 && dim.div_ceil(approx) == scale_dim {
        return Ok(approx);
    }
    Err(flm_common::Error::Tensor(format!(
        "Cannot infer FP8 block size for weight axis {dim} with scale axis {scale_dim}"
    )))
}

/// Resolve the [`Fp8ScaleLayout`] for an FP8 weight matrix `[out_features, in_features]`
/// given its companion scale tensor shape.
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if `scale_shape` is incompatible with `[out_features, in_features]`.
pub fn resolve_fp8_scale_layout(
    out_features: usize,
    in_features: usize,
    scale_shape: &[usize],
    preferred_block: Option<(usize, usize)>,
) -> Result<Fp8ScaleLayout> {
    let numel = scale_shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| flm_common::Error::Tensor("FP8 scale shape product overflow".to_owned()))
    })?;
    if numel == 1 {
        return Ok(Fp8ScaleLayout::PerTensor);
    }
    match scale_shape {
        [rows] if *rows == out_features => Ok(Fp8ScaleLayout::PerRow),
        [rows, 1] if *rows == out_features => Ok(Fp8ScaleLayout::PerRow),
        [1, cols] if *cols == in_features => Ok(Fp8ScaleLayout::PerCol),
        [scale_rows, scale_cols] => {
            let block_rows =
                infer_fp8_axis_block(out_features, *scale_rows, preferred_block.map(|(bm, _)| bm))?;
            let block_cols =
                infer_fp8_axis_block(in_features, *scale_cols, preferred_block.map(|(_, bn)| bn))?;
            Ok(Fp8ScaleLayout::Block2D {
                block_rows,
                block_cols,
            })
        }
        other => Err(flm_common::Error::Tensor(format!(
            "Unsupported FP8 scale shape {other:?} for weight shape [{out_features}, {in_features}]"
        ))),
    }
}

/// Dequantize a 2D FP8 (`F8E4M3` or `F8E5M2`) weight buffer `[out_features, in_features]`
/// applying optional `scales` (`weight_scale_inv` or `weight_scale`, i.e. `fp8_val * scale`).
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if `dtype` is not FP8 or buffer/scale shapes mismatch.
pub fn dequant_fp8_tensor(
    dtype: DType,
    raw_bytes: &[u8],
    out_features: usize,
    in_features: usize,
    scales: Option<(&[f32], &[usize])>,
    preferred_block: Option<(usize, usize)>,
) -> Result<Vec<f32>> {
    if !dtype.is_fp8() {
        return Err(flm_common::Error::Tensor(format!(
            "dequant_fp8_tensor requires F8E4M3 or F8E5M2, got {dtype:?}"
        )));
    }
    let expected_elems = out_features.checked_mul(in_features).ok_or_else(|| {
        flm_common::Error::Tensor("FP8 weight dimensions overflow usize".to_owned())
    })?;
    if raw_bytes.len() != expected_elems {
        return Err(flm_common::Error::Tensor(format!(
            "FP8 weight byte length {} does not match [{out_features}, {in_features}] ({expected_elems})",
            raw_bytes.len()
        )));
    }

    let Some((scale_vals, scale_shape)) = scales else {
        let mut out = Vec::with_capacity(expected_elems);
        for &b in raw_bytes {
            out.push(decode_fp8_byte(dtype, b)?);
        }
        return Ok(out);
    };

    let expected_scales = scale_shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| flm_common::Error::Tensor("FP8 scale shape product overflow".to_owned()))
    })?;
    if scale_vals.len() != expected_scales {
        return Err(flm_common::Error::Tensor(format!(
            "FP8 scale length {} does not match scale shape {scale_shape:?} ({expected_scales})",
            scale_vals.len()
        )));
    }

    let layout = resolve_fp8_scale_layout(out_features, in_features, scale_shape, preferred_block)?;
    if out_features == 0 || in_features == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(expected_elems);
    match layout {
        Fp8ScaleLayout::PerTensor => {
            let s = *scale_vals.first().ok_or_else(|| {
                flm_common::Error::Tensor("FP8 per-tensor scale slice is empty".to_owned())
            })?;
            for &b in raw_bytes {
                out.push(decode_fp8_byte(dtype, b)? * s);
            }
        }
        Fp8ScaleLayout::PerRow => {
            for (r, row_bytes) in raw_bytes.chunks_exact(in_features).enumerate() {
                let s = *scale_vals.get(r).ok_or_else(|| {
                    flm_common::Error::Tensor(format!("FP8 per-row scale missing row {r}"))
                })?;
                for &b in row_bytes {
                    out.push(decode_fp8_byte(dtype, b)? * s);
                }
            }
        }
        Fp8ScaleLayout::PerCol => {
            for row_bytes in raw_bytes.chunks_exact(in_features) {
                for (&b, &s) in row_bytes.iter().zip(scale_vals.iter()) {
                    out.push(decode_fp8_byte(dtype, b)? * s);
                }
            }
        }
        Fp8ScaleLayout::Block2D {
            block_rows,
            block_cols,
        } => {
            let scale_cols = in_features.div_ceil(block_cols);
            for (r, row_bytes) in raw_bytes.chunks_exact(in_features).enumerate() {
                let rb = r.div_euclid(block_rows);
                let scale_row_base = rb.saturating_mul(scale_cols);
                for (cb, col_chunk) in row_bytes.chunks(block_cols).enumerate() {
                    let s = *scale_vals.get(scale_row_base + cb).ok_or_else(|| {
                        flm_common::Error::Tensor(format!(
                            "FP8 2D block scale missing entry ({rb}, {cb})"
                        ))
                    })?;
                    for &b in col_chunk {
                        out.push(decode_fp8_byte(dtype, b)? * s);
                    }
                }
            }
        }
    }
    Ok(out)
}

fn find_fp8_companion_scale_name(st: &SafeTensors, weight_name: &str) -> Option<String> {
    let prefix = weight_name
        .strip_suffix(SUFFIX_WEIGHT)
        .unwrap_or(weight_name);
    let inv_name = format!("{prefix}{SUFFIX_WEIGHT_SCALE_INV}");
    if st.desc(&inv_name).is_some() {
        return Some(inv_name);
    }
    let scale_name = format!("{prefix}{SUFFIX_WEIGHT_SCALE}");
    if st.desc(&scale_name).is_some() {
        return Some(scale_name);
    }
    None
}

/// Load an FP8 (`F8_E4M3` or `F8_E5M2`) tensor from `SafeTensors` into `Vec<f32>`,
/// automatically applying any companion `.weight_scale_inv` or `.weight_scale` tensor.
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if the tensor is missing, non-FP8, or scale shapes mismatch.
pub fn load_fp8_tensor_as_f32(
    st: &SafeTensors,
    weight_name: &str,
    preferred_block: Option<(usize, usize)>,
) -> Result<Vec<f32>> {
    let desc = st.desc(weight_name).ok_or_else(|| {
        flm_common::Error::Tensor(format!("Tensor '{weight_name}' not found in safetensors"))
    })?;
    if !desc.dtype.is_fp8() {
        return Err(flm_common::Error::Tensor(format!(
            "Tensor '{weight_name}' has dtype {:?}, expected F8E4M3 or F8E5M2",
            desc.dtype
        )));
    }
    let raw_bytes = st.tensor_bytes(weight_name)?;
    let (out_features, in_features) = match desc.shape.as_slice() {
        [rows, cols] => (*rows, *cols),
        [] => (1, 1),
        [len] => (1, *len),
        dims => {
            let Some((&in_features, leading)) = dims.split_last() else {
                return Err(flm_common::Error::Tensor(format!(
                    "FP8 tensor '{weight_name}' has empty shape"
                )));
            };
            let out_features = leading.iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d).ok_or_else(|| {
                    flm_common::Error::Tensor(format!("FP8 tensor '{weight_name}' shape overflow"))
                })
            })?;
            (out_features, in_features)
        }
    };
    if let Some(scale_name) = find_fp8_companion_scale_name(st, weight_name) {
        let scale_desc = st.desc(&scale_name).ok_or_else(|| {
            flm_common::Error::Tensor(format!(
                "Scale tensor '{scale_name}' disappeared from safetensors"
            ))
        })?;
        let scale_vals = load_tensor_as_f32(st, &scale_name)?;
        dequant_fp8_tensor(
            desc.dtype,
            &raw_bytes,
            out_features,
            in_features,
            Some((&scale_vals, scale_desc.shape.as_slice())),
            preferred_block,
        )
    } else {
        dequant_fp8_tensor(
            desc.dtype,
            &raw_bytes,
            out_features,
            in_features,
            None,
            preferred_block,
        )
    }
}

/// Retrieve current peak resident set size in bytes.
#[must_use]
pub fn current_peak_rss_bytes() -> u64 {
    flm_safetensors::current_peak_rss_bytes()
}

/// Convert raw bytes into little-endian u32 vector.
#[must_use]
pub fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect()
}

/// Convert raw bytes into little-endian bf16 vector.
#[must_use]
pub fn bytes_to_bf16_vec(bytes: &[u8]) -> Vec<half::bf16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| half::bf16::from_le_bytes(chunk))
        .collect()
}

/// Convert raw bytes of bf16 into f32 vector.
#[must_use]
pub fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| half::bf16::from_le_bytes(chunk).to_f32())
        .collect()
}

/// Load raw tensor bytes converted to f32 according to the tensor descriptor dtype
/// (`F16`, `BF16`, `F32`, `F8E4M3`, or `F8E5M2` with optional companion `.weight_scale_inv`/`.weight_scale`).
///
/// # Errors
/// Returns an error if the tensor is missing or has an unsupported dtype.
pub fn load_tensor_as_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let desc = st.desc(name).ok_or_else(|| {
        flm_common::Error::Tensor(format!("Tensor '{name}' not found in safetensors"))
    })?;
    if desc.dtype.is_fp8() {
        return load_fp8_tensor_as_f32(st, name, None);
    }
    let bytes = st.tensor_bytes(name)?;
    match desc.dtype {
        DType::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| half::f16::from_le_bytes(chunk).to_f32())
            .collect()),
        DType::BF16 => Ok(bytes_to_f32_vec(&bytes)),
        DType::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect()),
        other => Err(flm_common::Error::Tensor(format!(
            "Unsupported dtype {other:?} for float tensor '{name}'"
        ))),
    }
}

#[inline]
fn quantize_group_nibble_fast(
    x: f32,
    scale: f32,
    bias: f32,
    inv_scale: f32,
    strictly_increasing: bool,
) -> u8 {
    if strictly_increasing && x.is_finite() {
        let q_raw = ((x - bias) * inv_scale).clamp(0.0_f32, 14.0_f32);
        let mut q_est = 0_u8;
        for cand in 1_u8..=14_u8 {
            if f32::from(cand) <= q_raw {
                q_est = cand;
            } else {
                break;
            }
        }
        let r0 = scale * f32::from(q_est) + bias;
        let r1 = scale * f32::from(q_est + 1) + bias;
        if r0 <= x && x <= r1 {
            return if (x - r1).abs() < (x - r0).abs() {
                q_est + 1
            } else {
                q_est
            };
        }
    }
    flm_quant::quantize_element_nibble(x, scale, bias)
}

pub(super) fn decode_row_to_f32(dtype: DType, row_bytes: &[u8], out_row: &mut [f32]) {
    match dtype {
        DType::BF16 => {
            for (dst, &chunk) in out_row.iter_mut().zip(row_bytes.as_chunks::<2>().0.iter()) {
                *dst = half::bf16::from_le_bytes(chunk).to_f32();
            }
        }
        DType::F16 => {
            for (dst, &chunk) in out_row.iter_mut().zip(row_bytes.as_chunks::<2>().0.iter()) {
                *dst = half::f16::from_le_bytes(chunk).to_f32();
            }
        }
        DType::F32 => {
            for (dst, &chunk) in out_row.iter_mut().zip(row_bytes.as_chunks::<4>().0.iter()) {
                *dst = f32::from_le_bytes(chunk);
            }
        }
        _ => {}
    }
}

fn quantize_f32_row_to_bf16(
    row_f32: &[f32],
    group_size: usize,
    out_w_q_row: &mut [u32],
    out_scales_row: &mut [half::bf16],
    out_biases_row: &mut [half::bf16],
) {
    let in_features = row_f32.len();
    let words_per_group = group_size.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = in_features.div_ceil(group_size);

    for g in 0..groups_per_row {
        let elem_start = g * group_size;
        let elem_end = (elem_start + group_size).min(in_features);
        let Some(group_slice) = row_f32.get(elem_start..elem_end) else {
            break;
        };
        let (scale, bias) =
            flm_quant::estimate_group_scale_bias(group_slice, flm_quant::Estimator::RoundToNearest);
        if let Some(s_dst) = out_scales_row.get_mut(g) {
            *s_dst = half::bf16::from_f32(scale);
        }
        if let Some(b_dst) = out_biases_row.get_mut(g) {
            *b_dst = half::bf16::from_f32(bias);
        }
        let has_pos_scale = scale > 0.0_f32 && scale.is_finite();
        let inv_scale = if has_pos_scale {
            1.0_f32 / scale
        } else {
            0.0_f32
        };
        let strictly_increasing = has_pos_scale
            && (bias + scale) > bias
            && (scale * 14.0_f32 + bias) < (scale * 15.0_f32 + bias);

        let group_word_start = g * words_per_group;
        let group_words = (elem_end - elem_start).div_ceil(NIBBLES_PER_U32);
        for w in 0..group_words {
            let mut word = 0u32;
            let base = w * NIBBLES_PER_U32;
            if has_pos_scale {
                for lane in 0..NIBBLES_PER_U32 {
                    if let Some(&val) = group_slice.get(base + lane) {
                        let nib = quantize_group_nibble_fast(
                            val,
                            scale,
                            bias,
                            inv_scale,
                            strictly_increasing,
                        );
                        word |= u32::from(nib & 0x0F) << (lane * 4);
                    }
                }
            }
            if let Some(word_dst) = out_w_q_row.get_mut(group_word_start + w) {
                *word_dst = word;
            }
        }
    }
}

fn quantize_f32_matrix_to_buffers(
    weights_f32: &[f32],
    w_name: &str,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> Result<(
    QuantBuffer<u32>,
    QuantBuffer<half::bf16>,
    QuantBuffer<half::bf16>,
)> {
    let expected_elems = out_features.saturating_mul(in_features);
    if weights_f32.len() != expected_elems {
        return Err(flm_common::Error::Tensor(format!(
            "Float tensor length mismatch for {w_name}: expected {expected_elems}, got {}",
            weights_f32.len()
        )));
    }
    if group_size == 0 || !group_size.is_multiple_of(NIBBLES_PER_U32) {
        return Err(flm_common::Error::Quant(format!(
            "Invalid group_size {group_size}: must be a positive multiple of {NIBBLES_PER_U32}"
        )));
    }
    let words_per_row = in_features.div_ceil(NIBBLES_PER_U32);
    let groups_per_row = if in_features == 0 {
        0
    } else {
        in_features.div_ceil(group_size)
    };
    let mut w_q = vec![0u32; out_features * words_per_row];
    let mut scales_bf16 = vec![half::bf16::ZERO; out_features * groups_per_row];
    let mut biases_bf16 = vec![half::bf16::ZERO; out_features * groups_per_row];
    for r in 0..out_features {
        if let (Some(row_f32), Some(wq_r), Some(sc_r), Some(bi_r)) = (
            weights_f32.get(r * in_features..(r + 1) * in_features),
            w_q.get_mut(r * words_per_row..(r + 1) * words_per_row),
            scales_bf16.get_mut(r * groups_per_row..(r + 1) * groups_per_row),
            biases_bf16.get_mut(r * groups_per_row..(r + 1) * groups_per_row),
        ) {
            quantize_f32_row_to_bf16(row_f32, group_size, wq_r, sc_r, bi_r);
        }
    }
    Ok((
        QuantBuffer::Owned(w_q.into()),
        QuantBuffer::Owned(scales_bf16.into()),
        QuantBuffer::Owned(biases_bf16.into()),
    ))
}

fn quantize_float_tensor_to_buffers(
    st: &SafeTensors,
    w_name: &str,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> Result<(
    QuantBuffer<u32>,
    QuantBuffer<half::bf16>,
    QuantBuffer<half::bf16>,
)> {
    let desc = st.desc(w_name).ok_or_else(|| {
        flm_common::Error::Tensor(format!("Tensor '{w_name}' not found in safetensors"))
    })?;
    if desc.dtype.is_fp8() {
        let weights_f32 = load_fp8_tensor_as_f32(st, w_name, None)?;
        return quantize_f32_matrix_to_buffers(
            &weights_f32,
            w_name,
            in_features,
            out_features,
            group_size,
        );
    }
    let elem_bytes = match desc.dtype {
        DType::F16 | DType::BF16 => 2usize,
        DType::F32 => 4usize,
        other => {
            return Err(flm_common::Error::Tensor(format!(
                "Unsupported dtype {other:?} for float tensor '{w_name}'"
            )));
        }
    };
    let bytes = st.tensor_bytes(w_name)?;
    let expected_elems = out_features.saturating_mul(in_features);
    let actual_elems = bytes.len().div_euclid(elem_bytes);
    if actual_elems != expected_elems {
        return Err(flm_common::Error::Tensor(format!(
            "Float tensor length mismatch for {w_name}: expected {expected_elems}, got {actual_elems}"
        )));
    }
    if group_size == 0 || !group_size.is_multiple_of(NIBBLES_PER_U32) {
        return Err(flm_common::Error::Quant(format!(
            "Invalid group_size {group_size}: must be a positive multiple of {NIBBLES_PER_U32}"
        )));
    }

    let words_per_row = in_features.div_ceil(NIBBLES_PER_U32);
    let groups_per_row = if in_features == 0 {
        0
    } else {
        in_features.div_ceil(group_size)
    };
    let mut w_q = vec![0u32; out_features * words_per_row];
    let mut scales_bf16 = vec![half::bf16::ZERO; out_features * groups_per_row];
    let mut biases_bf16 = vec![half::bf16::ZERO; out_features * groups_per_row];

    let row_byte_stride = in_features * elem_bytes;
    let num_threads = if expected_elems >= 65_536 && out_features >= 16 {
        std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(8)
            .min(out_features)
    } else {
        1
    };

    if num_threads <= 1 {
        let mut row_f32 = vec![0.0_f32; in_features];
        for r in 0..out_features {
            let b_start = r * row_byte_stride;
            if let (Some(rb), Some(wq_r), Some(sc_r), Some(bi_r)) = (
                bytes.get(b_start..b_start + row_byte_stride),
                w_q.get_mut(r * words_per_row..(r + 1) * words_per_row),
                scales_bf16.get_mut(r * groups_per_row..(r + 1) * groups_per_row),
                biases_bf16.get_mut(r * groups_per_row..(r + 1) * groups_per_row),
            ) {
                decode_row_to_f32(desc.dtype, rb, &mut row_f32);
                quantize_f32_row_to_bf16(&row_f32, group_size, wq_r, sc_r, bi_r);
            }
        }
    } else {
        let rows_per_chunk = out_features.div_ceil(num_threads);
        let dtype = desc.dtype;
        let bytes_ref: &[u8] = &bytes;
        std::thread::scope(|s| {
            let mut wq_rem = w_q.as_mut_slice();
            let mut sc_rem = scales_bf16.as_mut_slice();
            let mut bi_rem = biases_bf16.as_mut_slice();
            let mut row_start = 0usize;
            while row_start < out_features {
                let chunk_rows = rows_per_chunk.min(out_features - row_start);
                let (wq_chunk, wq_next) = wq_rem.split_at_mut(chunk_rows * words_per_row);
                let (sc_chunk, sc_next) = sc_rem.split_at_mut(chunk_rows * groups_per_row);
                let (bi_chunk, bi_next) = bi_rem.split_at_mut(chunk_rows * groups_per_row);
                wq_rem = wq_next;
                sc_rem = sc_next;
                bi_rem = bi_next;
                let b_offset = row_start * row_byte_stride;
                let b_len = chunk_rows * row_byte_stride;
                let Some(chunk_bytes) = bytes_ref.get(b_offset..b_offset + b_len) else {
                    break;
                };
                s.spawn(move || {
                    let mut row_f32 = vec![0.0_f32; in_features];
                    for r in 0..chunk_rows {
                        if let (Some(rb), Some(wq_r), Some(sc_r), Some(bi_r)) = (
                            chunk_bytes.get(r * row_byte_stride..(r + 1) * row_byte_stride),
                            wq_chunk.get_mut(r * words_per_row..(r + 1) * words_per_row),
                            sc_chunk.get_mut(r * groups_per_row..(r + 1) * groups_per_row),
                            bi_chunk.get_mut(r * groups_per_row..(r + 1) * groups_per_row),
                        ) {
                            decode_row_to_f32(dtype, rb, &mut row_f32);
                            quantize_f32_row_to_bf16(&row_f32, group_size, wq_r, sc_r, bi_r);
                        }
                    }
                });
                row_start += chunk_rows;
            }
        });
    }

    Ok((
        QuantBuffer::Owned(w_q.into()),
        QuantBuffer::Owned(scales_bf16.into()),
        QuantBuffer::Owned(biases_bf16.into()),
    ))
}

fn build_affine8_quant_linear(
    st: &SafeTensors,
    w_name: &str,
    s_name: &str,
    b_name: &str,
    w_bytes: &[u8],
    (in_features, out_features, group_size): (usize, usize, usize),
) -> Result<QuantLinear> {
    use crate::modules::linear::RepackedTiles;
    let w_u32 = bytes_to_u32_vec(w_bytes);
    let scales = load_tensor_as_f32(st, s_name)?;
    let biases = load_tensor_as_f32(st, b_name)?;
    let groups_per_row = scales.len().div_euclid(out_features);
    let src_group_size = if groups_per_row > 0 {
        in_features.div_ceil(groups_per_row)
    } else {
        group_size
    };
    let expected_groups = out_features.saturating_mul(in_features.div_ceil(src_group_size.max(1)));
    if scales.len() != expected_groups || biases.len() != expected_groups {
        return Err(flm_common::Error::Tensor(format!(
            "Affine8 scales/biases length mismatch for {w_name}: expected {expected_groups}, got {} / {}",
            scales.len(),
            biases.len()
        )));
    }
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(
        flm_quant::Affine8QuantizedMat {
            w_q: w_u32,
            scales,
            biases,
            scales_f16: Vec::new(),
            biases_f16: Vec::new(),
            out_features,
            in_features,
            group_size: src_group_size,
        },
    )))
}

fn try_load_hf_fp8_quant_linear(
    st: &SafeTensors,
    w_name: &str,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> Result<Option<QuantLinear>> {
    use crate::modules::linear::RepackedTiles;

    let Some(w_desc) = st.desc(w_name) else {
        return Ok(None);
    };
    if !w_desc.dtype.is_fp8() || out_features == 0 || in_features == 0 {
        return Ok(None);
    }
    let expected_bytes = out_features.saturating_mul(in_features);
    if w_desc.byte_size() != expected_bytes {
        return Err(flm_common::Error::Tensor(format!(
            "FP8 weight byte length mismatch for {w_name}: expected {expected_bytes}, got {}",
            w_desc.byte_size()
        )));
    }
    if w_desc.dtype == DType::F8E5M2 {
        let dequant = load_fp8_tensor_as_f32(st, w_name, None)?;
        let affine8_gs = group_size.max(flm_quant::BYTES_PER_U32);
        if in_features.is_multiple_of(flm_quant::BYTES_PER_U32)
            && affine8_gs.is_multiple_of(flm_quant::BYTES_PER_U32)
        {
            let mat = flm_quant::quantize_affine8(
                &dequant,
                out_features,
                in_features,
                affine8_gs,
                flm_quant::Estimator::RoundToNearest,
            )?;
            return Ok(Some(QuantLinear::from_repacked_tiles(
                RepackedTiles::Affine8(mat),
            )));
        }
        return Ok(None);
    }
    if !in_features.is_multiple_of(flm_quant::BYTES_PER_U32) {
        return Ok(None);
    }
    let (block_size, expanded_scales) =
        if let Some(scale_name) = find_fp8_companion_scale_name(st, w_name) {
            let scale_desc = st.desc(&scale_name).ok_or_else(|| {
                flm_common::Error::Tensor(format!(
                    "FP8 scale tensor '{scale_name}' disappeared from safetensors"
                ))
            })?;
            let raw_scales = load_tensor_as_f32(st, &scale_name)?;
            match resolve_fp8_scale_layout(
                out_features,
                in_features,
                scale_desc.shape.as_slice(),
                None,
            )? {
                Fp8ScaleLayout::PerTensor => {
                    let s = *raw_scales.first().ok_or_else(|| {
                        flm_common::Error::Tensor(format!("FP8 scale '{scale_name}' is empty"))
                    })?;
                    (in_features, vec![s; out_features])
                }
                Fp8ScaleLayout::PerRow => (in_features, raw_scales),
                Fp8ScaleLayout::PerCol => return Ok(None),
                Fp8ScaleLayout::Block2D {
                    block_rows,
                    block_cols,
                } => {
                    if !block_cols.is_multiple_of(flm_quant::BYTES_PER_U32) {
                        return Ok(None);
                    }
                    let scale_cols = in_features.div_ceil(block_cols);
                    let mut per_row_scales =
                        Vec::with_capacity(out_features.saturating_mul(scale_cols));
                    for r in 0..out_features {
                        let rb = r.div_euclid(block_rows);
                        let start = rb.saturating_mul(scale_cols);
                        let slice = raw_scales.get(start..start + scale_cols).ok_or_else(|| {
                            flm_common::Error::Tensor(format!(
                                "FP8 2D scale '{scale_name}' missing block row {rb}"
                            ))
                        })?;
                        per_row_scales.extend_from_slice(slice);
                    }
                    (block_cols, per_row_scales)
                }
            }
        } else {
            (in_features, vec![1.0_f32; out_features])
        };

    let w_bytes = st.tensor_bytes(w_name)?;
    let w_u32 = bytes_to_u32_vec(&w_bytes);
    Ok(Some(QuantLinear::from_repacked_tiles(
        RepackedTiles::Fp8E4m3(flm_quant::Fp8E4m3QuantizedMat {
            w_q: w_u32,
            scales: expanded_scales,
            out_features,
            in_features,
            block_size,
        }),
    )))
}

fn try_load_native_non_affine4_quant_linear(
    st: &SafeTensors,
    w_name: &str,
    s_name: &str,
    b_name: &str,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> Result<Option<QuantLinear>> {
    use crate::modules::linear::RepackedTiles;

    if let Some(fp8_linear) =
        try_load_hf_fp8_quant_linear(st, w_name, in_features, out_features, group_size)?
    {
        return Ok(Some(fp8_linear));
    }
    let Some(w_desc) = st.desc(w_name) else {
        return Ok(None);
    };
    let Some(s_desc) = st.desc(s_name) else {
        return Ok(None);
    };
    if w_desc.dtype != DType::U32 || out_features == 0 || in_features == 0 {
        return Ok(None);
    }
    let w_byte_len = w_desc.byte_size();
    let w_words = w_byte_len.div_euclid(size_of::<u32>());
    let expected_8bit_words =
        out_features.saturating_mul(in_features.div_ceil(flm_quant::BYTES_PER_U32));
    let expected_4bit_words = out_features.saturating_mul(in_features.div_ceil(NIBBLES_PER_U32));
    let has_biases = st.desc(b_name).is_some();

    if has_biases && w_words == expected_8bit_words && w_words != expected_4bit_words {
        let w_bytes = st.tensor_bytes(w_name)?;
        return build_affine8_quant_linear(
            st,
            w_name,
            s_name,
            b_name,
            &w_bytes,
            (in_features, out_features, group_size),
        )
        .map(Some);
    }

    if has_biases
        && let Some(affine_bits) = super::affine_bits::try_load_affine_bits_quant_linear(
            st,
            (w_name, s_name, b_name),
            (in_features, out_features, group_size),
        )?
    {
        return Ok(Some(affine_bits));
    }

    if !has_biases && s_desc.dtype == DType::U8 && w_words == expected_4bit_words {
        let w_bytes = st.tensor_bytes(w_name)?;
        let w_u32 = bytes_to_u32_vec(&w_bytes);
        let scales_e8m0 = st.tensor_bytes(s_name)?.to_vec();
        let expected_scales =
            out_features.saturating_mul(in_features.div_ceil(flm_quant::MXFP4_GROUP_SIZE));
        if scales_e8m0.len() != expected_scales {
            return Err(flm_common::Error::Tensor(format!(
                "MXFP4 scales length mismatch for {s_name}: expected {expected_scales}, got {}",
                scales_e8m0.len()
            )));
        }
        return Ok(Some(QuantLinear::from_repacked_tiles(
            RepackedTiles::Mxfp4(crate::modules::linear::Mxfp4Tile::Owned(
                flm_quant::Mxfp4QuantizedMat {
                    w_q: w_u32,
                    scales_e8m0,
                    out_features,
                    in_features,
                },
            )),
        )));
    }

    if !has_biases && s_desc.dtype == DType::F32 && w_words == expected_8bit_words {
        let w_bytes = st.tensor_bytes(w_name)?;
        let w_u32 = bytes_to_u32_vec(&w_bytes);
        let scales = load_tensor_as_f32(st, s_name)?;
        let groups_per_row = scales.len().div_euclid(out_features);
        let block_size = if groups_per_row > 0 {
            in_features.div_ceil(groups_per_row)
        } else {
            group_size
        };
        let expected_scales = out_features.saturating_mul(in_features.div_ceil(block_size.max(1)));
        if scales.len() != expected_scales {
            return Err(flm_common::Error::Tensor(format!(
                "Fp8E4m3 scales length mismatch for {s_name}: expected {expected_scales}, got {}",
                scales.len()
            )));
        }
        return Ok(Some(QuantLinear::from_repacked_tiles(
            RepackedTiles::Fp8E4m3(flm_quant::Fp8E4m3QuantizedMat {
                w_q: w_u32,
                scales,
                out_features,
                in_features,
                block_size,
            }),
        )));
    }

    Ok(None)
}

/// Load a `QuantLinear` layer from standard `{prefix}.weight`, `{prefix}.scales`, `{prefix}.biases`.
///
/// # Errors
/// Returns an error if any required tensor is missing or cannot be read.
pub fn load_quant_linear(
    st: &Arc<SafeTensors>,
    prefix: &str,
    in_features: usize,
    out_features: usize,
    group_size: usize,
) -> Result<QuantLinear> {
    load_quant_linear_with_context(st, prefix, in_features, out_features, group_size, None)
}

/// Loads a quantized linear projection (`Affine4`, `Gptq4`, `Awq4`, `Affine8`, `Mxfp4`, `Fp8E4m3`, or `Plain` float) with optional compute device context.
///
/// # Errors
/// Returns an error if weight tensors are missing, shapes mismatch, or GPU storage allocation fails.
pub fn load_quant_linear_with_context(
    st: &Arc<SafeTensors>,
    prefix: &str,
    in_features: usize,
    out_features: usize,
    group_size: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<QuantLinear> {
    let w_name = format!("{prefix}{SUFFIX_WEIGHT}");
    let s_name = format!("{prefix}{SUFFIX_SCALES}");
    let b_name = format!("{prefix}{SUFFIX_BIASES}");

    if let Some(native_linear) = try_load_native_non_affine4_quant_linear(
        st,
        &w_name,
        &s_name,
        &b_name,
        in_features,
        out_features,
        group_size,
    )? {
        return Ok(native_linear);
    }

    let (w_q, scales, biases) = if st.desc(&s_name).is_some() {
        (
            QuantBuffer::from_safetensors(st, &w_name)?,
            QuantBuffer::from_safetensors_float(st, &s_name)?,
            QuantBuffer::from_safetensors_float(st, &b_name)?,
        )
    } else {
        if super::float_quant::active_precision()
            == super::float_quant::FloatOnLoadPrecision::Affine8
            && let Some(affine8_linear) = super::float_quant::try_quantize_float_tensor_to_affine8(
                st,
                &w_name,
                in_features,
                out_features,
                group_size,
                context,
            )?
        {
            return Ok(affine8_linear);
        }
        quantize_float_tensor_to_buffers(st, &w_name, in_features, out_features, group_size)?
    };

    let expected_words = out_features * in_features.div_euclid(NIBBLES_PER_U32);
    let expected_groups = out_features * in_features.div_euclid(group_size);
    if w_q.len() != expected_words {
        return Err(flm_common::Error::Tensor(format!(
            "Weights length mismatch for {w_name}: expected {expected_words}, got {}",
            w_q.len()
        )));
    }
    if scales.len() != expected_groups {
        return Err(flm_common::Error::Tensor(format!(
            "Scales length mismatch for {s_name}: expected {expected_groups}, got {}",
            scales.len()
        )));
    }
    if biases.len() != expected_groups {
        return Err(flm_common::Error::Tensor(format!(
            "Biases length mismatch for {b_name}: expected {expected_groups}, got {}",
            biases.len()
        )));
    }

    let device_weights = match context {
        Some(ctx) if !matches!(ctx.caps().kind_hint, gpu_compute::DeviceKindHint::Cpu) => {
            const UPLOAD_CHUNK_WORDS: usize = 1024 * 1024;
            let buf = if w_q.is_mapped() {
                TypedBuffer::<u32>::storage_from_bytes(ctx, w_q.try_as_bytes()?)
                    .map_err(|err| flm_common::Error::Compute(err.to_string()))?
            } else {
                let mut copy_res = Ok(());
                let buf = TypedBuffer::<u32>::storage_with_chunks(
                    ctx,
                    expected_words,
                    UPLOAD_CHUNK_WORDS,
                    |word_offset, dst_words| {
                        if copy_res.is_ok() && !dst_words.is_empty() {
                            let end = word_offset.saturating_add(dst_words.len());
                            copy_res = w_q.copy_elem_range(word_offset..end, dst_words);
                        }
                    },
                )
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
                copy_res?;
                buf
            };
            w_q.advise_range_dontneed();
            Some(Arc::new(buf))
        }
        Some(_) | None => None,
    };

    Ok(QuantLinear::from_buffers(
        in_features,
        out_features,
        group_size,
        w_q,
        scales,
        biases,
        device_weights,
    ))
}

/// Load an `RmsNorm` module from a float weight tensor (`F16`, `BF16`, or `F32`).
///
/// # Errors
/// Returns an error if the weight tensor is missing or cannot be read.
pub fn load_rmsnorm(st: &SafeTensors, name: &str, dim: usize, eps: f32) -> Result<RmsNorm> {
    load_rmsnorm_with_kind(st, name, dim, eps, flm_common::NormKind::RmsNorm)
}

/// Load an `RmsNorm` module honoring [`flm_common::NormKind::GemmaRmsNorm`] `(1.0 + weight)` offset.
///
/// # Errors
/// Returns an error if the weight tensor is missing or cannot be read.
pub fn load_rmsnorm_with_kind(
    st: &SafeTensors,
    name: &str,
    dim: usize,
    eps: f32,
    kind: flm_common::NormKind,
) -> Result<RmsNorm> {
    let weight = load_tensor_as_f32(st, name)?;
    Ok(RmsNorm::new_with_kind(dim, eps, weight, kind))
}

/// Load a float vector (`F16`, `BF16`, or `F32`) converted to `f32`.
///
/// # Errors
/// Returns an error if the tensor is missing or cannot be read.
pub fn load_bf16_vec(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    load_tensor_as_f32(st, name)
}
