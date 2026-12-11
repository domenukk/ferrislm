//! 4-bit affine weight quantization (`quantize_affine4`) with `RoundToNearest` and `MseSearch` estimators.
//!
//! Implements the canonical CPU reference for Track L74.A.2 (`docs/design/training_and_quant.md` §3.1).
//! Every floating-point operation is structured without hardware division (`OpFDiv`) or fused
//! multiply-add ambiguity so that the companion WGSL kernel (`crates/flm-ops/shaders/quantize.tmpl.wgsl`)
//! reproduces packed 4-bit codes bit-for-bit and scales/biases within 1 ULP under any thread order.

use core::fmt;

use flm_common::{DType, Error, Result};
use serde::{Deserialize, Serialize};

use crate::{
    convert::{f32_to_bf16_bits, f32_to_f16_bits},
    format::{GROUP_SIZE, NIBBLES_PER_U32, num_groups, pack_nibbles, packed_row_words},
    shape::QuantizedShape,
};

/// Maximum unsigned 4-bit nibble code (`2^4 - 1 = 15`).
pub const MAX_NIBBLE_U8: u8 = 15;

/// Maximum unsigned 4-bit nibble value as `f32`.
pub const MAX_NIBBLE_F32: f32 = 15.0_f32;

/// Reciprocal of `15.0` (`1.0 / 15.0` in IEEE-754 `f32`, `0x3D888889`), slightly above exact `1/15`
/// so that `bias + 15.0 * scale >= max_val` covers the full `[min_val, max_val]` interval.
pub const INV_MAX_NIBBLE_F32: f32 = 1.0_f32 / MAX_NIBBLE_F32;

/// Number of range-shrink steps evaluated by [`Estimator::MseSearch`] (`step = 1..=MSE_SEARCH_GRID_STEPS`).
pub const MSE_SEARCH_GRID_STEPS: u32 = 16;

/// Shrink step per MSE grid iteration (`1.0 / 64.0 = 0.015625`, an exact power of two `2^-6`,
/// searching `[0.75, 1.00]` of the full range without FMA rounding variance).
pub const MSE_SEARCH_SHRINK_STEP: f32 = 0.015_625_f32;

/// Smallest positive normal float in IEEE-754 half-precision binary16 (`2^-14 = 0.00006103515625`).
pub const F16_MIN_POSITIVE_NORMAL: f32 = 6.103_515_6e-5_f32;

/// Exponent bitmask for IEEE-754 `f16` (bits 10..14).
const F16_EXPONENT_MASK: u16 = 0x7C00;

/// Sign bitmask for IEEE-754 `f16` (bit 15).
const F16_SIGN_MASK: u16 = 0x8000;

/// Mantissa bitmask for IEEE-754 `f16` (bits 0..9).
const F16_MANTISSA_MASK: u16 = 0x03FF;

/// Check whether a 16-bit IEEE-754 half-precision float bit pattern represents a subnormal value.
///
/// In IEEE-754 `binary16`, subnormal numbers have an exponent field of all zeros and a non-zero
/// mantissa field, representing non-zero magnitudes strictly less than `2^-14`.
#[inline]
#[must_use]
pub const fn is_f16_subnormal_bits(bits: u16) -> bool {
    (bits & F16_EXPONENT_MASK) == 0 && (bits & F16_MANTISSA_MASK) != 0
}

/// Detect whether an `f32` value converted to IEEE-754 `f16` would be a subnormal (denormal) number.
///
/// In IEEE-754 `binary16`, subnormal numbers have an exponent of 0 and non-zero mantissa,
/// spanning the range $0 < |x| < 2^{-14} \approx 6.1035156 \times 10^{-5}$.
#[inline]
#[must_use]
pub fn is_f16_subnormal(val: f32) -> bool {
    let bits = half::f16::from_f32(val).to_bits();
    is_f16_subnormal_bits(bits) || (val.abs() > 0.0_f32 && val.abs() < F16_MIN_POSITIVE_NORMAL)
}

/// Check whether any group scale or bias in a tensor requires escalation to [`DType::BF16`]
/// due to subnormal values in IEEE-754 `f16`.
#[must_use]
pub fn requires_subnormal_escalation(scales: &[f32], biases: &[f32]) -> bool {
    scales.iter().copied().any(is_f16_subnormal) || biases.iter().copied().any(is_f16_subnormal)
}

/// Resolve the per-tensor scale and bias storage [`DType`].
///
/// Returns [`DType::BF16`] if any group scale or additive bias would be subnormal in `f16`,
/// or [`DType::F16`] otherwise.
#[must_use]
pub fn resolve_scale_dtype(scales: &[f32], biases: &[f32]) -> DType {
    if requires_subnormal_escalation(scales, biases) {
        DType::BF16
    } else {
        DType::F16
    }
}

/// Simulates WGSL flush-to-zero (`FTZ`) on an IEEE-754 `f16` bit pattern: any subnormal
/// (`exponent == 0`) is flushed to signed zero (`bits & 0x8000`).
#[inline]
#[must_use]
pub const fn flush_f16_subnormal_to_zero(bits: u16) -> u16 {
    if (bits & F16_EXPONENT_MASK) == 0 {
        bits & F16_SIGN_MASK
    } else {
        bits
    }
}

/// Closed estimator enum governing per-group `(scale, bias)` selection in `quantize_affine4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Estimator {
    /// Direct min/max range mapping (`bias = min`, `scale = (max - min) / 15`).
    #[default]
    RoundToNearest,
    /// Deterministic bounded grid search over range shrink factors that minimizes group MSE.
    MseSearch,
}

impl Estimator {
    /// Integer discriminant shared with shader push constants (`0 = RoundToNearest`, `1 = MseSearch`).
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::RoundToNearest => 0,
            Self::MseSearch => 1,
        }
    }

    /// Canonical metadata identifier string (`"rtn"` or `"mse"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RoundToNearest => "rtn",
            Self::MseSearch => "mse",
        }
    }
}

impl fmt::Display for Estimator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output of 4-bit affine quantization over a 2D weight matrix `[out_features, in_features]`.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedAffine4 {
    /// Packed 4-bit unsigned nibbles (`8` nibbles per `u32`, LSB-first).
    pub w_q: Vec<u32>,
    /// Per-group `f32` scale factors (`[out_features, groups_per_row]`).
    pub scales: Vec<f32>,
    /// Per-group `f32` additive biases (`[out_features, groups_per_row]`).
    pub biases: Vec<f32>,
    /// Per-group IEEE-754 `f16` scale bit patterns (`[out_features, groups_per_row]`).
    pub scales_f16: Vec<u16>,
    /// Per-group IEEE-754 `f16` bias bit patterns (`[out_features, groups_per_row]`).
    pub biases_f16: Vec<u16>,
    /// Per-group `bf16` scale bit patterns (`[out_features, groups_per_row]`).
    pub scales_bf16: Vec<u16>,
    /// Per-group `bf16` bias bit patterns (`[out_features, groups_per_row]`).
    pub biases_bf16: Vec<u16>,
    /// Resolved scale/bias storage data type ([`DType::F16`] or escalated [`DType::BF16`], `L82.A`).
    pub scale_dtype: DType,
    /// Number of rows (`out_features`).
    pub out_features: usize,
    /// Number of columns (`in_features`).
    pub in_features: usize,
    /// Quantization group size (default [`GROUP_SIZE`] = 64).
    pub group_size: usize,
    /// Estimator used to produce the quantization parameters.
    pub estimator: Estimator,
}

impl QuantizedAffine4 {
    /// Dequantize the quantized matrix back to `f32` using the `f32` scales and biases.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if internal dimensions are inconsistent.
    pub fn dequant(&self) -> Result<Vec<f32>> {
        crate::dequant(
            &self.w_q,
            &self.scales,
            &self.biases,
            self.out_features,
            self.in_features,
            self.group_size,
        )
    }

    /// Dequantize the quantized matrix back to `f32` using 16-bit scales and biases.
    ///
    /// Dispatches to [`crate::dequant_row_bf16`] when `scale_dtype == DType::BF16`
    /// or [`crate::dequant_row_f16`] when `scale_dtype == DType::F16`.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if internal dimensions are inconsistent or scale dtype is unsupported.
    pub fn dequant_f16(&self) -> Result<Vec<f32>> {
        self.dequant_16()
    }

    /// Dequantize the quantized matrix back to `f32` using 16-bit scales and biases.
    ///
    /// Dispatches to [`crate::dequant_row_bf16`] when `scale_dtype == DType::BF16`
    /// or [`crate::dequant_row_f16`] when `scale_dtype == DType::F16`.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if internal dimensions are inconsistent or scale dtype is unsupported.
    pub fn dequant_16(&self) -> Result<Vec<f32>> {
        let total = self
            .out_features
            .checked_mul(self.in_features)
            .ok_or_else(|| Error::Quant("Matrix element count overflows usize".to_owned()))?;
        let mut out = vec![0.0_f32; total];
        let words_per_row = packed_row_words(self.in_features);
        let groups_per_row = num_groups(self.in_features, self.group_size)
            .map_err(|e| Error::Quant(e.to_string()))?;

        for (row_idx, out_row) in out.chunks_exact_mut(self.in_features).enumerate() {
            let w_start = row_idx * words_per_row;
            let s_start = row_idx * groups_per_row;
            match self.scale_dtype {
                DType::F16 => {
                    if let (Some(w_row), Some(s_row), Some(b_row)) = (
                        self.w_q.get(w_start..w_start + words_per_row),
                        self.scales_f16.get(s_start..s_start + groups_per_row),
                        self.biases_f16.get(s_start..s_start + groups_per_row),
                    ) {
                        crate::dequant_row_f16(
                            w_row,
                            s_row,
                            b_row,
                            self.in_features,
                            self.group_size,
                            out_row,
                        );
                    }
                }
                DType::BF16 => {
                    if let (Some(w_row), Some(s_row), Some(b_row)) = (
                        self.w_q.get(w_start..w_start + words_per_row),
                        self.scales_bf16.get(s_start..s_start + groups_per_row),
                        self.biases_bf16.get(s_start..s_start + groups_per_row),
                    ) {
                        crate::dequant_row_bf16(
                            w_row,
                            s_row,
                            b_row,
                            self.in_features,
                            self.group_size,
                            out_row,
                        );
                    }
                }
                other => {
                    return Err(Error::Quant(format!(
                        "Unsupported scale dtype {other:?} for 16-bit dequantization"
                    )));
                }
            }
        }
        Ok(out)
    }

    /// Returns the active 16-bit group scale bit patterns for this matrix.
    #[must_use]
    pub fn active_scales_16(&self) -> &[u16] {
        match self.scale_dtype {
            DType::BF16 => &self.scales_bf16,
            _ => &self.scales_f16,
        }
    }

    /// Returns the active 16-bit group bias bit patterns for this matrix.
    #[must_use]
    pub fn active_biases_16(&self) -> &[u16] {
        match self.scale_dtype {
            DType::BF16 => &self.biases_bf16,
            _ => &self.biases_f16,
        }
    }

    /// Simulates unescalated `f16` dequantization on a WGSL device with subnormal flush-to-zero (`FTZ`).
    ///
    /// Flushes any subnormal `f16` value (`|x| < 2^-14`) in `self.scales_f16` and `self.biases_f16`
    /// to `0.0` and dequantizes with [`crate::dequant_row_f16`].
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if internal dimensions are inconsistent.
    pub fn dequant_unescalated_f16_ftz(&self) -> Result<Vec<f32>> {
        let total = self
            .out_features
            .checked_mul(self.in_features)
            .ok_or_else(|| Error::Quant("Matrix element count overflows usize".to_owned()))?;
        let mut out = vec![0.0_f32; total];
        let words_per_row = packed_row_words(self.in_features);
        let groups_per_row = num_groups(self.in_features, self.group_size)
            .map_err(|e| Error::Quant(e.to_string()))?;

        let flushed_scales: Vec<u16> = self
            .scales_f16
            .iter()
            .copied()
            .map(flush_f16_subnormal_to_zero)
            .collect();
        let flushed_biases: Vec<u16> = self
            .biases_f16
            .iter()
            .copied()
            .map(flush_f16_subnormal_to_zero)
            .collect();

        for (row_idx, out_row) in out.chunks_exact_mut(self.in_features).enumerate() {
            let w_start = row_idx * words_per_row;
            let s_start = row_idx * groups_per_row;
            if let (Some(w_row), Some(s_row), Some(b_row)) = (
                self.w_q.get(w_start..w_start + words_per_row),
                flushed_scales.get(s_start..s_start + groups_per_row),
                flushed_biases.get(s_start..s_start + groups_per_row),
            ) {
                crate::dequant_row_f16(
                    w_row,
                    s_row,
                    b_row,
                    self.in_features,
                    self.group_size,
                    out_row,
                );
            }
        }
        Ok(out)
    }
}

/// Quantize a single `f32` element to its optimal 4-bit nibble in `0..=15` for `(scale, bias)`.
///
/// Evaluates `scale * f32(q) + bias` across `q in 0..=15` using only IEEE-754 multiply, add,
/// subtract, and abs operations (0 ULP in both CPU `f32` and WGSL), picking the lowest `q`
/// that minimizes `|x - (scale * q + bias)|`.
#[inline]
#[must_use]
pub fn quantize_element_nibble(x: f32, scale: f32, bias: f32) -> u8 {
    if scale <= 0.0_f32 || !scale.is_finite() {
        return 0;
    }
    let mut best_q: u8 = 0;
    let mut best_err: f32 = (x - bias).abs();
    let mut q: u8 = 1;
    while q <= MAX_NIBBLE_U8 {
        let scaled = scale * f32::from(q);
        let recon = scaled + bias;
        let err = (x - recon).abs();
        if err < best_err {
            best_err = err;
            best_q = q;
        }
        q += 1;
    }
    best_q
}

/// Compute the total squared reconstruction error (`sum_i (x_i - (scale * q_i + bias))^2`) for a group.
#[inline]
#[must_use]
pub fn compute_group_sq_err(group: &[f32], scale: f32, bias: f32) -> f32 {
    let mut total_sq_err = 0.0_f32;
    for &x in group {
        let q = quantize_element_nibble(x, scale, bias);
        let scaled = scale * f32::from(q);
        let recon = scaled + bias;
        let diff = x - recon;
        total_sq_err += diff * diff;
    }
    total_sq_err
}

/// Compute the mean squared reconstruction error (`MSE`) for a group under `(scale, bias)`.
#[inline]
#[must_use]
pub fn group_mse(group: &[f32], scale: f32, bias: f32) -> f32 {
    if group.is_empty() {
        return 0.0_f32;
    }
    let len_f32 = match u32::try_from(group.len()) {
        Ok(n) => {
            let hi = f32::from((n >> 16) as u16) * 65536.0_f32;
            let lo = f32::from((n & 0xFFFF) as u16);
            hi + lo
        }
        Err(err) => {
            tracing::trace!(error = %err, "group length exceeds u32");
            f32::from(u16::MAX)
        }
    };
    compute_group_sq_err(group, scale, bias) / len_f32
}

#[inline]
fn rtn_scale_bias_from_bounds(min_val: f32, max_val: f32) -> (f32, f32) {
    let range = max_val - min_val;
    if range <= 0.0_f32 || !range.is_finite() {
        return (0.0_f32, min_val);
    }
    let mut scale = range * INV_MAX_NIBBLE_F32;
    if scale * MAX_NIBBLE_F32 + min_val < max_val {
        scale = f32::from_bits(scale.to_bits().saturating_add(1));
    }
    (scale, min_val)
}

/// Estimate `(scale, bias)` for a single quantization group using `estimator`.
#[inline]
#[must_use]
pub fn estimate_group_scale_bias(group: &[f32], estimator: Estimator) -> (f32, f32) {
    let Some(&first) = group.first() else {
        return (0.0_f32, 0.0_f32);
    };
    let mut min_val = first;
    let mut max_val = first;
    for &x in group.iter().skip(1) {
        min_val = min_val.min(x);
        max_val = max_val.max(x);
    }

    let (rtn_scale, rtn_bias) = rtn_scale_bias_from_bounds(min_val, max_val);
    if estimator == Estimator::RoundToNearest || rtn_scale <= 0.0_f32 {
        return (rtn_scale, rtn_bias);
    }

    let mut best_scale = rtn_scale;
    let mut best_bias = rtn_bias;
    let mut best_sq_err = compute_group_sq_err(group, rtn_scale, rtn_bias);

    let mut step = 1u32;
    while step <= MSE_SEARCH_GRID_STEPS {
        let step_f32 = f32::from(match u8::try_from(step).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        });
        let shrink = (64.0_f32 - step_f32) * MSE_SEARCH_SHRINK_STEP;
        let cand_scale = rtn_scale * shrink;

        // Candidate 1: proportional shrink toward zero (clips symmetric / two-sided outliers)
        let prop_bias = min_val * shrink;
        let prop_err = compute_group_sq_err(group, cand_scale, prop_bias);
        if prop_err < best_sq_err {
            best_sq_err = prop_err;
            best_scale = cand_scale;
            best_bias = prop_bias;
        }

        // Candidate 2: upper-tail shrink (clips positive outliers while anchoring min_val)
        let up_err = compute_group_sq_err(group, cand_scale, min_val);
        if up_err < best_sq_err {
            best_sq_err = up_err;
            best_scale = cand_scale;
            best_bias = min_val;
        }

        step += 1;
    }

    (best_scale, best_bias)
}

/// Quantize a single row of `f32` weights into packed 4-bit words and per-group `f32` scales and biases.
///
/// # Errors
/// Returns [`Error::Quant`] if `group_size == 0`, `group_size % 8 != 0`, or output slices are undersized.
pub fn quantize_affine4_row(
    input_row: &[f32],
    group_size: usize,
    estimator: Estimator,
    out_w_q_row: &mut [u32],
    out_scales_row: &mut [f32],
    out_biases_row: &mut [f32],
) -> Result<()> {
    let in_features = input_row.len();
    if in_features == 0 {
        return Ok(());
    }
    if group_size == 0 || !group_size.is_multiple_of(NIBBLES_PER_U32) {
        return Err(Error::Quant(format!(
            "Invalid group_size {group_size}: must be a positive multiple of {NIBBLES_PER_U32}"
        )));
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let words_per_row = packed_row_words(in_features);

    if out_w_q_row.len() < words_per_row {
        return Err(Error::Quant(format!(
            "out_w_q_row length {} is smaller than required {words_per_row}",
            out_w_q_row.len()
        )));
    }
    if out_scales_row.len() < groups_per_row || out_biases_row.len() < groups_per_row {
        return Err(Error::Quant(format!(
            "out_scales_row ({}) or out_biases_row ({}) smaller than required {groups_per_row}",
            out_scales_row.len(),
            out_biases_row.len()
        )));
    }

    let words_per_group = group_size.div_euclid(NIBBLES_PER_U32);

    for g in 0..groups_per_row {
        let elem_start = g * group_size;
        let elem_end = (elem_start + group_size).min(in_features);
        let Some(group_slice) = input_row.get(elem_start..elem_end) else {
            break;
        };

        let (scale, bias) = estimate_group_scale_bias(group_slice, estimator);
        if let Some(s_dst) = out_scales_row.get_mut(g) {
            *s_dst = scale;
        }
        if let Some(b_dst) = out_biases_row.get_mut(g) {
            *b_dst = bias;
        }

        let group_word_start = g * words_per_group;
        let group_words = (elem_end - elem_start).div_ceil(NIBBLES_PER_U32);
        for w in 0..group_words {
            let mut nibbles = [0u8; NIBBLES_PER_U32];
            let base = w * NIBBLES_PER_U32;
            for (lane, nib_dst) in nibbles.iter_mut().enumerate() {
                if let Some(&val) = group_slice.get(base + lane) {
                    *nib_dst = quantize_element_nibble(val, scale, bias);
                }
            }
            if let Some(word_dst) = out_w_q_row.get_mut(group_word_start + w) {
                *word_dst = pack_nibbles(nibbles);
            }
        }
    }

    Ok(())
}

/// Quantize a single row of `f32` weights into packed 4-bit words and IEEE-754 `f16` scale/bias bit patterns.
///
/// # Errors
/// Returns [`Error::Quant`] if `group_size` is invalid or output buffers are undersized.
pub fn quantize_affine4_row_f16(
    input_row: &[f32],
    group_size: usize,
    estimator: Estimator,
    out_w_q_row: &mut [u32],
    out_scales_f16_row: &mut [u16],
    out_biases_f16_row: &mut [u16],
) -> Result<()> {
    let groups_per_row = if input_row.is_empty() {
        0
    } else {
        num_groups(input_row.len(), group_size).map_err(|e| Error::Quant(e.to_string()))?
    };
    let mut scales_f32 = vec![0.0_f32; groups_per_row];
    let mut biases_f32 = vec![0.0_f32; groups_per_row];
    quantize_affine4_row(
        input_row,
        group_size,
        estimator,
        out_w_q_row,
        &mut scales_f32,
        &mut biases_f32,
    )?;
    for (dst, &src) in out_scales_f16_row
        .iter_mut()
        .zip(scales_f32.iter())
        .take(groups_per_row)
    {
        *dst = f32_to_f16_bits(src);
    }
    for (dst, &src) in out_biases_f16_row
        .iter_mut()
        .zip(biases_f32.iter())
        .take(groups_per_row)
    {
        *dst = f32_to_f16_bits(src);
    }
    Ok(())
}

/// Quantize a single row of `f32` weights into packed 4-bit words and `bf16` scale/bias bit patterns.
///
/// # Errors
/// Returns [`Error::Quant`] if `group_size` is invalid or output buffers are undersized.
pub fn quantize_affine4_row_bf16(
    input_row: &[f32],
    group_size: usize,
    estimator: Estimator,
    out_w_q_row: &mut [u32],
    out_scales_bf16_row: &mut [u16],
    out_biases_bf16_row: &mut [u16],
) -> Result<()> {
    let groups_per_row = if input_row.is_empty() {
        0
    } else {
        num_groups(input_row.len(), group_size).map_err(|e| Error::Quant(e.to_string()))?
    };
    let mut scales_f32 = vec![0.0_f32; groups_per_row];
    let mut biases_f32 = vec![0.0_f32; groups_per_row];
    quantize_affine4_row(
        input_row,
        group_size,
        estimator,
        out_w_q_row,
        &mut scales_f32,
        &mut biases_f32,
    )?;
    for (dst, &src) in out_scales_bf16_row
        .iter_mut()
        .zip(scales_f32.iter())
        .take(groups_per_row)
    {
        *dst = f32_to_bf16_bits(src);
    }
    for (dst, &src) in out_biases_bf16_row
        .iter_mut()
        .zip(biases_f32.iter())
        .take(groups_per_row)
    {
        *dst = f32_to_bf16_bits(src);
    }
    Ok(())
}

/// Quantize a 2D weight matrix `[out_features, in_features]` into caller-supplied buffers.
///
/// `shape` carries the matrix dimensions and the quantization group size.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or buffer lengths do not match.
pub fn quantize_affine4_into(
    input: &[f32],
    shape: QuantizedShape,
    estimator: Estimator,
    out_w_q: &mut [u32],
    out_scales: &mut [f32],
    out_biases: &mut [f32],
) -> Result<()> {
    let QuantizedShape {
        out_features,
        in_features,
        group_size,
    } = shape;
    let total_elems = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::Quant("Matrix dimensions overflow usize".to_owned()))?;
    if input.len() < total_elems {
        return Err(Error::Quant(format!(
            "Input buffer length {} is smaller than required {total_elems}",
            input.len()
        )));
    }
    if total_elems == 0 {
        return Ok(());
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let words_per_row = packed_row_words(in_features);
    let total_words = out_features * words_per_row;
    let total_groups = out_features * groups_per_row;

    if out_w_q.len() < total_words {
        return Err(Error::Quant(format!(
            "out_w_q length {} is smaller than required {total_words}",
            out_w_q.len()
        )));
    }
    if out_scales.len() < total_groups || out_biases.len() < total_groups {
        return Err(Error::Quant(format!(
            "out_scales ({}) or out_biases ({}) smaller than required {total_groups}",
            out_scales.len(),
            out_biases.len()
        )));
    }

    for row in 0..out_features {
        let in_start = row * in_features;
        let w_start = row * words_per_row;
        let g_start = row * groups_per_row;
        if let (Some(in_row), Some(w_row), Some(s_row), Some(b_row)) = (
            input.get(in_start..in_start + in_features),
            out_w_q.get_mut(w_start..w_start + words_per_row),
            out_scales.get_mut(g_start..g_start + groups_per_row),
            out_biases.get_mut(g_start..g_start + groups_per_row),
        ) {
            quantize_affine4_row(in_row, group_size, estimator, w_row, s_row, b_row)?;
        }
    }
    Ok(())
}

/// Quantize a 2D weight matrix `[out_features, in_features]` using 4-bit affine quantization.
///
/// Performs a pre-write subnormal scale guard (`L82.A`): if any group in the tensor has a
/// scale or bias that would be subnormal in `f16` (`|x| < 2^-14`), escalates the tensor's
/// 16-bit scales and biases to `bf16` (`scale_dtype == DType::BF16`).
///
/// # Errors
/// Returns [`Error::Quant`] if `input` is undersized or `group_size` is invalid.
pub fn quantize_affine4(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    estimator: Estimator,
) -> Result<QuantizedAffine4> {
    let groups_per_row = if in_features == 0 {
        0
    } else {
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?
    };
    let words_per_row = packed_row_words(in_features);
    let total_words = out_features
        .checked_mul(words_per_row)
        .ok_or_else(|| Error::Quant("Packed words count overflows usize".to_owned()))?;
    let total_groups = out_features
        .checked_mul(groups_per_row)
        .ok_or_else(|| Error::Quant("Group count overflows usize".to_owned()))?;

    let mut w_q = vec![0u32; total_words];
    let mut scales = vec![0.0_f32; total_groups];
    let mut biases = vec![0.0_f32; total_groups];

    quantize_affine4_into(
        input,
        QuantizedShape::new(out_features, in_features, group_size),
        estimator,
        &mut w_q,
        &mut scales,
        &mut biases,
    )?;
    let scale_dtype = resolve_scale_dtype(&scales, &biases);

    Ok(QuantizedAffine4 {
        w_q,
        scales_f16: scales.iter().copied().map(f32_to_f16_bits).collect(),
        biases_f16: biases.iter().copied().map(f32_to_f16_bits).collect(),
        scales_bf16: scales.iter().copied().map(f32_to_bf16_bits).collect(),
        biases_bf16: biases.iter().copied().map(f32_to_bf16_bits).collect(),
        scales,
        biases,
        scale_dtype,
        out_features,
        in_features,
        group_size,
        estimator,
    })
}

/// Convenience helper quantizing with the canonical [`GROUP_SIZE`] (64).
///
/// # Errors
/// Returns [`Error::Quant`] if `input` is undersized.
pub fn quantize_affine4_default(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    estimator: Estimator,
) -> Result<QuantizedAffine4> {
    quantize_affine4(input, out_features, in_features, GROUP_SIZE, estimator)
}

/// Default fraction of MoE experts in a layer treated as hot head experts (`20%`, `L97.C.2`).
pub const DEFAULT_HOT_EXPERT_FRACTION: f32 = 0.20_f32;
/// Bit-width code for 2-bit cold tail experts (`L97.C.2`).
pub const BIT_WIDTH_2: u8 = 2;
/// Bit-width code for 3-bit cold tail experts (`L97.C.2`).
pub const BIT_WIDTH_3: u8 = 3;
/// Bit-width code for 4-bit hot head experts (`L97.C.2`).
pub const BIT_WIDTH_4: u8 = 4;
/// Maximum unsigned 2-bit code (`2^2 - 1 = 3`).
pub const MAX_Q2_U8: u8 = 3;
/// Maximum unsigned 2-bit value as `f32`.
pub const MAX_Q2_F32: f32 = 3.0_f32;
/// Maximum unsigned 3-bit code (`2^3 - 1 = 7`).
pub const MAX_Q3_U8: u8 = 7;
/// Maximum unsigned 3-bit value as `f32`.
pub const MAX_Q3_F32: f32 = 7.0_f32;

const BITS_PER_U32_WORD: usize = 32;
const BYTES_PER_U32_WORD: usize = 4;
const BYTES_PER_F16_PARAM: usize = 2;

/// Per-expert weight quantization bit width (`L97.C.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ExpertBitWidth {
    /// 2-bit affine quantization (`4` levels per weight, cold tail).
    TwoBit = BIT_WIDTH_2,
    /// 3-bit affine quantization (`8` levels per weight, cold tail).
    ThreeBit = BIT_WIDTH_3,
    /// 4-bit affine quantization (`16` levels per weight, hot head).
    FourBit = BIT_WIDTH_4,
}

impl ExpertBitWidth {
    /// Returns the numeric bit width (`2`, `3`, or `4`).
    #[must_use]
    pub const fn bits(self) -> u8 {
        self as u8
    }
    /// Returns the maximum unsigned quantization code (`2^b - 1`) as `u8`.
    #[must_use]
    pub const fn max_quant_level_u8(self) -> u8 {
        match self {
            Self::TwoBit => MAX_Q2_U8,
            Self::ThreeBit => MAX_Q3_U8,
            Self::FourBit => 15,
        }
    }
    /// Returns the maximum unsigned quantization code (`2^b - 1`) as `f32`.
    #[must_use]
    pub const fn max_quant_level_f32(self) -> f32 {
        match self {
            Self::TwoBit => MAX_Q2_F32,
            Self::ThreeBit => MAX_Q3_F32,
            Self::FourBit => 15.0_f32,
        }
    }
    /// Parses an [`ExpertBitWidth`] from a raw bit count (`2`, `3`, or `4`).
    #[must_use]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            BIT_WIDTH_2 => Some(Self::TwoBit),
            BIT_WIDTH_3 => Some(Self::ThreeBit),
            BIT_WIDTH_4 => Some(Self::FourBit),
            _ => None,
        }
    }
}

/// Per-layer expert activation histogram (`L97.C.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerExpertActivationHistogram {
    /// Zero-based transformer layer index.
    pub layer_idx: usize,
    /// Empirical token routing selection count for each expert `0..num_experts`.
    pub activation_counts: Vec<u64>,
}

impl LayerExpertActivationHistogram {
    /// Creates an empty activation histogram for `layer_idx` with `num_experts` experts.
    #[must_use]
    pub fn new(layer_idx: usize, num_experts: usize) -> Self {
        Self {
            layer_idx,
            activation_counts: vec![0; num_experts],
        }
    }
    /// Increments the activation count for `expert_id`.
    pub fn record_routed_expert(&mut self, expert_id: usize) {
        if let Some(slot) = self.activation_counts.get_mut(expert_id) {
            *slot = slot.saturating_add(1);
        }
    }
    /// Assigns [`ExpertBitWidth::FourBit`] to the top `hot_fraction` experts by activation frequency
    /// and `cold_bit_width` to the remaining tail experts.
    #[must_use]
    pub fn assign_stratified_bit_widths(
        &self,
        hot_fraction: f32,
        cold_bit_width: ExpertBitWidth,
    ) -> Vec<ExpertBitWidth> {
        let num_experts = self.activation_counts.len();
        if num_experts == 0 {
            return Vec::new();
        }
        let clamped_fraction = hot_fraction.clamp(0.0_f32, 1.0_f32);
        // NOLINT: num_experts * fraction is bounded by num_experts
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "num_experts * fraction is bounded by num_experts"
        )]
        let hot_count = if clamped_fraction <= 0.0_f32 {
            0
        } else {
            ((num_experts as f32) * clamped_fraction).ceil() as usize
        }
        .clamp(1, num_experts);
        let mut ranked: Vec<(usize, u64)> =
            self.activation_counts.iter().copied().enumerate().collect();
        ranked.sort_by(|&(idx_a, count_a), &(idx_b, count_b)| {
            count_b.cmp(&count_a).then_with(|| idx_a.cmp(&idx_b))
        });
        let mut assignment = vec![cold_bit_width; num_experts];
        for &(expert_id, _) in ranked.iter().take(hot_count) {
            if let Some(slot) = assignment.get_mut(expert_id) {
                *slot = ExpertBitWidth::FourBit;
            }
        }
        assignment
    }
    /// Computes the ratio of uniform 4-bit total bytes to frequency-stratified total bytes.
    #[must_use]
    pub fn estimate_slot_capacity_gain_ratio(
        &self,
        hot_fraction: f32,
        cold_bit_width: ExpertBitWidth,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> f64 {
        let assignment = self.assign_stratified_bit_widths(hot_fraction, cold_bit_width);
        if assignment.is_empty() {
            return 1.0;
        }
        let uniform_single = expert_bundle_bytes_for_bit_width(
            hidden_size,
            intermediate_size,
            ExpertBitWidth::FourBit,
        );
        let uniform_total = uniform_single.saturating_mul(assignment.len());
        let stratified_total: usize = assignment
            .iter()
            .map(|&bw| expert_bundle_bytes_for_bit_width(hidden_size, intermediate_size, bw))
            .sum();
        if stratified_total == 0 {
            return 1.0;
        }
        // NOLINT: Layer byte totals fit in f64
        #[expect(clippy::cast_precision_loss, reason = "Layer byte totals fit in f64")]
        {
            (uniform_total as f64) / (stratified_total as f64)
        }
    }
}

/// Compute byte size of one expert bundle (`L97.C.2`).
#[must_use]
pub const fn expert_bundle_bytes_for_bit_width(
    hidden_size: usize,
    intermediate_size: usize,
    bit_width: ExpertBitWidth,
) -> usize {
    let bw = bit_width.bits() as usize;
    let gate_up_w_bytes =
        (intermediate_size * hidden_size * bw).div_ceil(BITS_PER_U32_WORD) * BYTES_PER_U32_WORD;
    let gate_up_sb_bytes =
        intermediate_size * hidden_size.div_ceil(GROUP_SIZE) * BYTES_PER_F16_PARAM;
    let down_w_bytes =
        (hidden_size * intermediate_size * bw).div_ceil(BITS_PER_U32_WORD) * BYTES_PER_U32_WORD;
    let down_sb_bytes = hidden_size * intermediate_size.div_ceil(GROUP_SIZE) * BYTES_PER_F16_PARAM;
    2 * (gate_up_w_bytes + 2 * gate_up_sb_bytes) + (down_w_bytes + 2 * down_sb_bytes)
}

/// Packed affine matrix quantized to `2`, `3`, or `4` bits per weight (`L97.C.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedMixedAffine {
    /// Packed `u32` words storing `bit_width`-bit unsigned codes LSB-first.
    pub w_q: Vec<u32>,
    /// Per-group scale factors (`f16`-flushed `f32`).
    pub scales: Vec<f32>,
    /// Per-group additive biases (`f16`-flushed `f32`).
    pub biases: Vec<f32>,
    /// Number of output rows.
    pub out_features: usize,
    /// Number of input columns.
    pub in_features: usize,
    /// Quantization group size along `in_features`.
    pub group_size: usize,
    /// Quantization bit width (`2`, `3`, or `4` bits).
    pub bit_width: ExpertBitWidth,
}

impl QuantizedMixedAffine {
    /// Returns the serialized byte footprint (`w_q` + `f16` scales + `f16` biases).
    #[must_use]
    pub const fn byte_size(&self) -> usize {
        self.w_q.len() * BYTES_PER_U32_WORD
            + (self.scales.len() + self.biases.len()) * BYTES_PER_F16_PARAM
    }
}

/// Quantize a 2D matrix `[out_features, in_features]` at `bit_width` (`2`, `3`, or `4` bits) (`L97.C.2`).
///
/// # Errors
/// Returns [`Error::Quant`] if `input` dimensions or `group_size` are invalid.
pub fn quantize_mixed_affine(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    bit_width: ExpertBitWidth,
) -> Result<QuantizedMixedAffine> {
    let total_elems = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::Quant("Overflow".into()))?;
    if input.len() < total_elems {
        return Err(Error::Quant("Undersized input".into()));
    }
    if total_elems == 0 {
        return Ok(QuantizedMixedAffine {
            w_q: Vec::new(),
            scales: Vec::new(),
            biases: Vec::new(),
            out_features,
            in_features,
            group_size,
            bit_width,
        });
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let bw = bit_width.bits() as usize;
    let total_words = (total_elems * bw).div_ceil(BITS_PER_U32_WORD);
    let total_groups = out_features * groups_per_row;
    let mut w_q = vec![0u32; total_words];
    let (mut scales, mut biases) = (vec![0.0_f32; total_groups], vec![0.0_f32; total_groups]);

    for (r, row_slice) in input
        .chunks_exact(in_features)
        .take(out_features)
        .enumerate()
    {
        for (g, group) in row_slice.chunks(group_size).enumerate() {
            let row_elem_offset = r * in_features + g * group_size;
            let (scale, bias) =
                quantize_mixed_affine_group(group, row_elem_offset, bit_width, &mut w_q);
            if let Some(s_slot) = scales.get_mut(r * groups_per_row + g) {
                *s_slot = scale;
            }
            if let Some(b_slot) = biases.get_mut(r * groups_per_row + g) {
                *b_slot = bias;
            }
        }
    }
    Ok(QuantizedMixedAffine {
        w_q,
        scales,
        biases,
        out_features,
        in_features,
        group_size,
        bit_width,
    })
}

fn quantize_mixed_affine_group(
    group: &[f32],
    row_elem_offset: usize,
    bit_width: ExpertBitWidth,
    w_q: &mut [u32],
) -> (f32, f32) {
    let bw = bit_width.bits() as usize;
    let max_level_f32 = bit_width.max_quant_level_f32();
    let max_level_u8 = bit_width.max_quant_level_u8();
    let inv_max_level = 1.0_f32 / max_level_f32;
    let mask = (1u32 << bw) - 1;
    let (mut min_val, mut max_val) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in group {
        let finite = if v.is_finite() { v } else { 0.0_f32 };
        min_val = min_val.min(finite);
        max_val = max_val.max(finite);
    }
    let scale = half::f16::from_bits(flush_f16_subnormal_to_zero(
        half::f16::from_f32((max_val - min_val).max(0.0_f32) * inv_max_level).to_bits(),
    ))
    .to_f32();
    let bias = half::f16::from_bits(flush_f16_subnormal_to_zero(
        half::f16::from_f32(min_val).to_bits(),
    ))
    .to_f32();
    let inv_scale = if scale > 0.0_f32 {
        1.0_f32 / scale
    } else {
        0.0_f32
    };
    for (i, &x) in group.iter().enumerate() {
        let q = if scale > 0.0_f32 && x.is_finite() {
            let normalized = ((x - bias) * inv_scale + 0.5_f32)
                .floor()
                .clamp(0.0_f32, max_level_f32);
            // NOLINT: Clamped to u8 range
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Clamped to u8 range"
            )]
            let code = (normalized as u8).min(max_level_u8);
            code
        } else {
            0u8
        };
        let bit_offset = (row_elem_offset + i) * bw;
        let word_idx = bit_offset >> BITS_PER_U32_WORD.trailing_zeros();
        let shift = bit_offset % BITS_PER_U32_WORD;
        if let Some(w0) = w_q.get_mut(word_idx) {
            *w0 |= (u32::from(q) & mask) << shift;
        }
        if shift + bw > BITS_PER_U32_WORD
            && let Some(w1) = w_q.get_mut(word_idx + 1)
        {
            *w1 |= (u32::from(q) & mask) >> (BITS_PER_U32_WORD - shift);
        }
    }
    (scale, bias)
}

/// Dequantize a [`QuantizedMixedAffine`] matrix back into `f32` (`L97.C.2`).
#[must_use]
pub fn dequant_mixed_affine(mat: &QuantizedMixedAffine) -> Vec<f32> {
    let mut out = vec![0.0_f32; mat.out_features * mat.in_features];
    if out.is_empty() {
        return out;
    }
    let groups_per_row = mat.in_features.div_ceil(mat.group_size);
    let bw = mat.bit_width.bits() as usize;
    let mask = (1u32 << bw) - 1;
    for (r, out_row) in out.chunks_exact_mut(mat.in_features).enumerate() {
        for (g, group_out) in out_row.chunks_mut(mat.group_size).enumerate() {
            let (Some(&scale), Some(&bias)) = (
                mat.scales.get(r * groups_per_row + g),
                mat.biases.get(r * groups_per_row + g),
            ) else {
                continue;
            };
            for (i, slot) in group_out.iter_mut().enumerate() {
                let c = g * mat.group_size + i;
                let bit_offset = (r * mat.in_features + c) * bw;
                let word_idx = bit_offset >> BITS_PER_U32_WORD.trailing_zeros();
                let shift = bit_offset % BITS_PER_U32_WORD;
                let w0 = match mat.w_q.get(word_idx) {
                    Some(&w) => w,
                    None => 0,
                };
                let mut raw = (w0 >> shift) & mask;
                if shift + bw > BITS_PER_U32_WORD
                    && let Some(&w1) = mat.w_q.get(word_idx + 1)
                {
                    raw |= (w1 << (BITS_PER_U32_WORD - shift)) & mask;
                }
                let q_f32 = f32::from(match u8::try_from(raw).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
                *slot = q_f32.mul_add(scale, bias);
            }
        }
    }
    out
}

/// Mixed-precision quantized expert bundle (`gate`, `up`, `down`) (`L97.C.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct MixedPrecisionExpertBundle {
    /// Transformer layer index.
    pub layer_idx: usize,
    /// Expert index within the layer.
    pub expert_id: usize,
    /// Assigned quantization bit width (`2`, `3`, or `4` bits).
    pub bit_width: ExpertBitWidth,
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Expert intermediate feed-forward dimension.
    pub intermediate_size: usize,
    /// Quantized gate projection (`intermediate_size x hidden_size`).
    pub gate: QuantizedMixedAffine,
    /// Quantized up projection (`intermediate_size x hidden_size`).
    pub up: QuantizedMixedAffine,
    /// Quantized down projection (`hidden_size x intermediate_size`).
    pub down: QuantizedMixedAffine,
}

impl MixedPrecisionExpertBundle {
    /// Returns the total byte footprint for this bundle.
    #[must_use]
    pub const fn total_bundle_bytes(&self) -> usize {
        self.gate.byte_size() + self.up.byte_size() + self.down.byte_size()
    }
}

mod quantize_stratified;
pub use quantize_stratified::*;
