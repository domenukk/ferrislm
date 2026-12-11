//! 8-bit affine quantization, dequantization, and QMV routines.
//!
//! Format (`WeightScheme::Affine8`, `QuantScheme::Affine8Bit`):
//! - `GROUP_SIZE = 64` consecutive input elements share one `f16`/`bf16` scale and one `f16`/`bf16` bias.
//! - Each element is encoded as an 8-bit unsigned integer `q in 0..=255` such that
//!   `value ≈ f32(q) * scale + bias`.
//! - Four consecutive 8-bit codes are packed LSB-first into one `u32` word (`16 u32` words per group of 64).

mod matmul;

use flm_common::{Error, Result};
pub use matmul::{qmm_affine8, qmv_affine8, qmv_affine8_f16};

use crate::{
    convert::{f16_bits_to_f32, f32_to_f16_bits},
    format::{
        BYTES_PER_U32, GROUP_SIZE, num_groups, pack_bytes_u32, packed_affine8_row_words,
        unpack_u32_bytes_f32,
    },
    quantize::{Estimator, MSE_SEARCH_GRID_STEPS, MSE_SEARCH_SHRINK_STEP},
    shape::QuantizedShape,
};

/// Maximum unsigned 8-bit code (`2^8 - 1 = 255`).
pub const MAX_BYTE_U8: u8 = 255;

/// Maximum unsigned 8-bit code as `f32`.
pub const MAX_BYTE_F32: f32 = 255.0_f32;

/// Reciprocal of `255.0` (`1.0 / 255.0` in IEEE-754 `f32`).
pub const INV_MAX_BYTE_F32: f32 = 1.0_f32 / MAX_BYTE_F32;

pub(super) trait Affine8Param: Copy + Sync {
    fn to_f32(self) -> f32;
}

impl Affine8Param for f32 {
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
}

impl Affine8Param for u16 {
    #[inline]
    fn to_f32(self) -> f32 {
        f16_bits_to_f32(self)
    }
}

/// Output of `quantize_affine8` for a 2D `[out_features, in_features]` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Affine8QuantizedMat {
    /// Packed 8-bit weights (`[out_features, packed_affine8_row_words(in_features)]`), 4 codes per `u32`.
    pub w_q: Vec<u32>,
    /// Per-group `f32` scales (`[out_features, num_groups(in_features, group_size)]`).
    pub scales: Vec<f32>,
    /// Per-group `f32` biases (`[out_features, num_groups(in_features, group_size)]`).
    pub biases: Vec<f32>,
    /// Per-group IEEE-754 `f16` bit patterns for `scales`.
    pub scales_f16: Vec<u16>,
    /// Per-group IEEE-754 `f16` bit patterns for `biases`.
    pub biases_f16: Vec<u16>,
    /// Number of output rows (`out_features`).
    pub out_features: usize,
    /// Number of input columns (`in_features`).
    pub in_features: usize,
    /// Quantization group size (`GROUP_SIZE = 64`).
    pub group_size: usize,
}

impl Affine8QuantizedMat {
    /// Dequantize the matrix back to `[out_features * in_features]` `f32` values using the `f32` scales and biases.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if dimensions or buffer lengths are inconsistent.
    pub fn dequant(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; self.out_features * self.in_features];
        dequant_affine8(
            &self.w_q,
            &self.scales,
            &self.biases,
            self.out_features,
            self.in_features,
            self.group_size,
            &mut out,
        )?;
        Ok(out)
    }

    /// Compute `y = dequant(self) * x` for an input vector `x` of length `in_features`.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if dimensions do not match.
    pub fn qmv(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut y = vec![0.0_f32; self.out_features];
        qmv_affine8(
            &self.w_q,
            &self.scales,
            &self.biases,
            x,
            QuantizedShape::new(self.out_features, self.in_features, self.group_size),
            &mut y,
        )?;
        Ok(y)
    }
}

/// Quantize a single scalar `x` to an 8-bit unsigned code `0..=255` given group `(scale, bias)`.
///
/// Uses an exact 8-step monotonic binary search without hardware division (`OpFDiv`) so that the
/// WGSL device kernel produces bit-for-bit identical codes on every GPU vendor.
#[inline]
#[must_use]
pub fn quantize_element_byte(x: f32, scale: f32, bias: f32) -> u8 {
    if scale <= 0.0_f32 || !x.is_finite() {
        return 0;
    }
    let mut lo: u8 = 0;
    let mut hi: u8 = MAX_BYTE_U8;
    while lo + 1 < hi {
        let mid = u8::midpoint(lo, hi);
        let scaled = scale * f32::from(mid);
        let recon = scaled + bias;
        if recon <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let recon_lo = (scale * f32::from(lo)) + bias;
    let recon_hi = (scale * f32::from(hi)) + bias;
    let err_lo = (x - recon_lo).abs();
    let err_hi = (x - recon_hi).abs();
    if err_hi < err_lo { hi } else { lo }
}

#[inline]
fn compute_group_sq_err_affine8(group: &[f32], scale: f32, bias: f32) -> f32 {
    let mut total_sq_err = 0.0_f32;
    for &x in group {
        let q = quantize_element_byte(x, scale, bias);
        let recon = scale * f32::from(q) + bias;
        let diff = x - recon;
        total_sq_err += diff * diff;
    }
    total_sq_err
}

#[inline]
fn rtn_scale_bias_from_bounds_affine8(min_val: f32, max_val: f32) -> (f32, f32) {
    let range = max_val - min_val;
    if range <= 0.0_f32 || !range.is_finite() {
        return (0.0_f32, min_val);
    }
    let mut scale = range * INV_MAX_BYTE_F32;
    if scale * MAX_BYTE_F32 + min_val < max_val {
        scale = f32::from_bits(scale.to_bits().saturating_add(1));
    }
    (scale, min_val)
}

/// Estimate `(scale, bias)` for a single `Affine8` quantization group using `estimator`.
#[inline]
#[must_use]
pub fn estimate_group_scale_bias_affine8(group: &[f32], estimator: Estimator) -> (f32, f32) {
    let Some(&first) = group.first() else {
        return (0.0_f32, 0.0_f32);
    };
    let mut min_val = first;
    let mut max_val = first;
    for &x in group.iter().skip(1) {
        min_val = min_val.min(x);
        max_val = max_val.max(x);
    }

    let (rtn_scale, rtn_bias) = rtn_scale_bias_from_bounds_affine8(min_val, max_val);
    if estimator == Estimator::RoundToNearest || rtn_scale <= 0.0_f32 {
        return (rtn_scale, rtn_bias);
    }

    let mut best_scale = rtn_scale;
    let mut best_bias = rtn_bias;
    let mut best_sq_err = compute_group_sq_err_affine8(group, rtn_scale, rtn_bias);

    let mut step = 1u32;
    while step <= MSE_SEARCH_GRID_STEPS {
        let step_f32 = f32::from(match u8::try_from(step).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 16,
        });
        let shrink = (64.0_f32 - step_f32) * MSE_SEARCH_SHRINK_STEP;
        let cand_scale = rtn_scale * shrink;

        let prop_bias = min_val * shrink;
        let prop_err = compute_group_sq_err_affine8(group, cand_scale, prop_bias);
        if prop_err < best_sq_err {
            best_sq_err = prop_err;
            best_scale = cand_scale;
            best_bias = prop_bias;
        }

        let up_err = compute_group_sq_err_affine8(group, cand_scale, min_val);
        if up_err < best_sq_err {
            best_sq_err = up_err;
            best_scale = cand_scale;
            best_bias = min_val;
        }

        step += 1;
    }

    (best_scale, best_bias)
}

/// Quantize a single row of `f32` weights into packed `Affine8` `u32` words (`4` bytes per `u32`)
/// and per-group `f32` scales and biases.
///
/// # Errors
/// Returns [`Error::Quant`] if `group_size == 0`, `group_size % 4 != 0`, or output slices are undersized.
pub fn quantize_affine8_row(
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
    if group_size == 0 || !group_size.is_multiple_of(BYTES_PER_U32) {
        return Err(Error::Quant(format!(
            "Invalid Affine8 group_size {group_size}: must be a positive multiple of {BYTES_PER_U32}"
        )));
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(in_features);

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

    let words_per_group = group_size.div_euclid(BYTES_PER_U32);

    for g in 0..groups_per_row {
        let elem_start = g * group_size;
        let elem_end = (elem_start + group_size).min(in_features);
        let Some(group_slice) = input_row.get(elem_start..elem_end) else {
            break;
        };

        let (scale, bias) = estimate_group_scale_bias_affine8(group_slice, estimator);
        if let Some(s_slot) = out_scales_row.get_mut(g) {
            *s_slot = scale;
        }
        if let Some(b_slot) = out_biases_row.get_mut(g) {
            *b_slot = bias;
        }

        let group_word_start = g * words_per_group;
        let group_words = (elem_end - elem_start).div_ceil(BYTES_PER_U32);
        for w in 0..group_words {
            let mut bytes = [0u8; BYTES_PER_U32];
            for (j, byte_slot) in bytes.iter_mut().enumerate() {
                let idx_in_group = w * BYTES_PER_U32 + j;
                if let Some(&val) = group_slice.get(idx_in_group) {
                    *byte_slot = quantize_element_byte(val, scale, bias);
                }
            }
            if let Some(word_slot) = out_w_q_row.get_mut(group_word_start + w) {
                *word_slot = pack_bytes_u32(bytes);
            }
        }
    }

    Ok(())
}

/// Quantize a single row into packed `Affine8` `u32` words and IEEE-754 `f16` bit patterns.
///
/// # Errors
/// Returns [`Error::Quant`] if `group_size` is invalid or output slices are undersized.
pub fn quantize_affine8_row_f16(
    input_row: &[f32],
    group_size: usize,
    estimator: Estimator,
    out_w_q_row: &mut [u32],
    out_scales_f16: &mut [u16],
    out_biases_f16: &mut [u16],
) -> Result<()> {
    let groups_per_row =
        num_groups(input_row.len(), group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let mut scales_f32 = vec![0.0_f32; groups_per_row];
    let mut biases_f32 = vec![0.0_f32; groups_per_row];
    quantize_affine8_row(
        input_row,
        group_size,
        estimator,
        out_w_q_row,
        &mut scales_f32,
        &mut biases_f32,
    )?;
    for (dst, &src) in out_scales_f16.iter_mut().zip(scales_f32.iter()) {
        *dst = f32_to_f16_bits(src);
    }
    for (dst, &src) in out_biases_f16.iter_mut().zip(biases_f32.iter()) {
        *dst = f32_to_f16_bits(src);
    }
    Ok(())
}

/// Quantize a 2D `[out_features, in_features]` matrix into caller-provided `Affine8` buffers.
///
/// `shape` carries `out_features`, `in_features`, and the `Affine8` `group_size`.
///
/// # Errors
/// Returns [`Error::Quant`] if shapes or slice capacities do not match.
pub fn quantize_affine8_into(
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
    let expected_len = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::Quant("Affine8 input dimension overflow".to_owned()))?;
    if input.len() != expected_len {
        return Err(Error::Quant(format!(
            "Affine8 input length {} does not match out_features ({out_features}) * in_features ({in_features})",
            input.len()
        )));
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(in_features);

    if out_w_q.len() < out_features * words_per_row {
        return Err(Error::Quant(format!(
            "out_w_q length {} smaller than required {}",
            out_w_q.len(),
            out_features * words_per_row
        )));
    }
    if out_scales.len() < out_features * groups_per_row
        || out_biases.len() < out_features * groups_per_row
    {
        return Err(Error::Quant(format!(
            "out_scales ({}) or out_biases ({}) smaller than required {}",
            out_scales.len(),
            out_biases.len(),
            out_features * groups_per_row
        )));
    }

    for r in 0..out_features {
        let row_start = r * in_features;
        let row_end = row_start + in_features;
        let w_start = r * words_per_row;
        let w_end = w_start + words_per_row;
        let g_start = r * groups_per_row;
        let g_end = g_start + groups_per_row;
        if let (Some(in_row), Some(w_row), Some(s_row), Some(b_row)) = (
            input.get(row_start..row_end),
            out_w_q.get_mut(w_start..w_end),
            out_scales.get_mut(g_start..g_end),
            out_biases.get_mut(g_start..g_end),
        ) {
            quantize_affine8_row(in_row, group_size, estimator, w_row, s_row, b_row)?;
        }
    }

    Ok(())
}

/// Quantize a 2D `[out_features, in_features]` `f32` matrix into an [`Affine8QuantizedMat`].
///
/// # Errors
/// Returns [`Error::Quant`] if `input.len != out_features * in_features` or `group_size` is invalid.
pub fn quantize_affine8(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    estimator: Estimator,
) -> Result<Affine8QuantizedMat> {
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(in_features);
    let total_words = out_features * words_per_row;
    let total_groups = out_features * groups_per_row;

    let mut w_q = vec![0u32; total_words];
    let mut scales = vec![0.0_f32; total_groups];
    let mut biases = vec![0.0_f32; total_groups];

    quantize_affine8_into(
        input,
        QuantizedShape::new(out_features, in_features, group_size),
        estimator,
        &mut w_q,
        &mut scales,
        &mut biases,
    )?;

    let scales_f16: Vec<u16> = scales.iter().copied().map(f32_to_f16_bits).collect();
    let biases_f16: Vec<u16> = biases.iter().copied().map(f32_to_f16_bits).collect();

    Ok(Affine8QuantizedMat {
        w_q,
        scales,
        biases,
        scales_f16,
        biases_f16,
        out_features,
        in_features,
        group_size,
    })
}

/// Quantize a 2D `[out_features, in_features]` matrix using default `GROUP_SIZE = 64`.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid.
pub fn quantize_affine8_default(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    estimator: Estimator,
) -> Result<Affine8QuantizedMat> {
    quantize_affine8(input, out_features, in_features, GROUP_SIZE, estimator)
}

/// Dequantize a single row of `Affine8` packed words with `f32` scales and biases.
///
/// # Errors
/// Returns [`Error::Quant`] if slices are undersized or `group_size` is invalid.
pub fn dequant_affine8_row(
    w_q_row: &[u32],
    scales_row: &[f32],
    biases_row: &[f32],
    group_size: usize,
    out_row: &mut [f32],
) -> Result<()> {
    dequant_affine8_row_generic(w_q_row, scales_row, biases_row, group_size, out_row)
}

fn dequant_affine8_row_generic<P: Affine8Param>(
    w_q_row: &[u32],
    scales_row: &[P],
    biases_row: &[P],
    group_size: usize,
    out_row: &mut [f32],
) -> Result<()> {
    let in_features = out_row.len();
    if in_features == 0 {
        return Ok(());
    }
    if group_size == 0 || !group_size.is_multiple_of(BYTES_PER_U32) {
        return Err(Error::Quant(format!(
            "Invalid Affine8 group_size {group_size}: must be a positive multiple of {BYTES_PER_U32}"
        )));
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(in_features);
    if w_q_row.len() < words_per_row
        || scales_row.len() < groups_per_row
        || biases_row.len() < groups_per_row
    {
        return Err(Error::Quant(format!(
            "dequant_affine8_row buffer undersized: w_q={} (need {words_per_row}), scales={} (need {groups_per_row})",
            w_q_row.len(),
            scales_row.len()
        )));
    }

    let words_per_group = group_size.div_euclid(BYTES_PER_U32);
    for (g, (&scale_raw, &bias_raw)) in scales_row
        .iter()
        .zip(biases_row.iter())
        .take(groups_per_row)
        .enumerate()
    {
        let scale = scale_raw.to_f32();
        let bias = bias_raw.to_f32();
        let elem_start = g * group_size;
        let elem_end = (elem_start + group_size).min(in_features);
        let group_words = group_word_slice(w_q_row, g * words_per_group, elem_end - elem_start)?;
        for (w, &word) in group_words.iter().enumerate() {
            let codes = unpack_u32_bytes_f32(word);
            for (j, &c) in codes.iter().enumerate() {
                let dst_idx = elem_start + w * BYTES_PER_U32 + j;
                if let Some(dst) = out_row.get_mut(dst_idx) {
                    *dst = scale * c + bias;
                }
            }
        }
    }

    Ok(())
}

/// Borrow the packed words of one `Affine8` group holding `group_elems` codes, starting at
/// `group_word_start` (one bounds check per group instead of one per word).
fn group_word_slice(
    w_q_row: &[u32],
    group_word_start: usize,
    group_elems: usize,
) -> Result<&[u32]> {
    let group_words = group_elems.div_ceil(BYTES_PER_U32);
    w_q_row
        .get(group_word_start..group_word_start + group_words)
        .ok_or_else(|| {
            Error::Quant(format!(
                "Affine8 group words {group_word_start}..{} exceed packed row length {}",
                group_word_start + group_words,
                w_q_row.len()
            ))
        })
}

/// Dequantize a single row of `Affine8` packed words with `f16` bit-pattern scales and biases.
///
/// # Errors
/// Returns [`Error::Quant`] if slices are undersized or `group_size` is invalid.
pub fn dequant_affine8_row_f16(
    w_q_row: &[u32],
    scales_f16: &[u16],
    biases_f16: &[u16],
    group_size: usize,
    out_row: &mut [f32],
) -> Result<()> {
    dequant_affine8_row_generic(w_q_row, scales_f16, biases_f16, group_size, out_row)
}

/// Dequantize a 2D `[out_features, in_features]` `Affine8` matrix into `out`.
///
/// # Errors
/// Returns [`Error::Quant`] if shapes or buffer lengths are invalid.
pub fn dequant_affine8(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    out: &mut [f32],
) -> Result<()> {
    if out.len() < out_features * in_features {
        return Err(Error::Quant(format!(
            "dequant_affine8 output buffer length {} < {}",
            out.len(),
            out_features * in_features
        )));
    }
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let words_per_row = packed_affine8_row_words(in_features);
    if w_q.len() < out_features * words_per_row
        || scales.len() < out_features * groups_per_row
        || biases.len() < out_features * groups_per_row
    {
        return Err(Error::Quant(
            "dequant_affine8 input buffers undersized".to_owned(),
        ));
    }

    for r in 0..out_features {
        if let (Some(w_row), Some(s_row), Some(b_row), Some(out_row)) = (
            w_q.get(r * words_per_row..(r + 1) * words_per_row),
            scales.get(r * groups_per_row..(r + 1) * groups_per_row),
            biases.get(r * groups_per_row..(r + 1) * groups_per_row),
            out.get_mut(r * in_features..(r + 1) * in_features),
        ) {
            dequant_affine8_row(w_row, s_row, b_row, group_size, out_row)?;
        }
    }

    Ok(())
}
