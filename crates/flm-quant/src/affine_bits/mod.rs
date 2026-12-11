//! Arbitrary sub-byte MLX affine quantization (`2`, `3`, `5`, and `6` bits per weight).
//!
//! Matches the continuous little-endian `u32` bitstream layout used by MLX safetensors checkpoints
//! (for example `in_proj_qkv.weight: U32 [8192, 384]` for `in_features = 2048` at `6` bits):
//! - Row word count is `(in_features * bits) / 32`, requiring `(in_features * bits) % 32 == 0`.
//! - Group word count is `(group_size * bits) / 32`, requiring `group_size > 0` and
//!   `(group_size * bits) % 32 == 0` (true for `group_size` in `{32, 64, 128}` across all four bit
//!   widths: at `group_size = 64`, words per group are `4`, `6`, `10`, and `12`).
//! - Element `i` (`0..in_features`) starts at bit offset `i * bits` inside the row's `u32` slice,
//!   spanning across `row_words[wi]` and `row_words[wi + 1]` whenever `(bit & 31) + bits > 32`.
//! - Dequantization evaluates `f32(q) * scale + bias`, where per-group `scale` and `bias` are
//!   stored as either IEEE-754 `F16` or `BF16` (`scales_are_bf16 = true` avoids `BF16 -> F16`
//!   subnormal underflow).

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::{
    convert::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits},
    layout::num_groups,
    shape::QuantizedShape,
};

/// Number of bits packed into a single `u32` word (`32`).
pub const AFFINE_BITS_PER_U32: usize = 32;
const BITS_PER_U32_U32: u32 = 32;
const U32_BIT_SHIFT: u32 = 5;
const U32_BIT_MASK: usize = 31;
const HALVES_PER_U32: usize = 2;
const HIGH_HALF_SHIFT: u32 = 16;

const BITS_TWO_USIZE: usize = 2;
const BITS_THREE_USIZE: usize = 3;
const BITS_FIVE_USIZE: usize = 5;
const BITS_SIX_USIZE: usize = 6;

const MAX_LEVEL_2_U8: u8 = 3;
const MAX_LEVEL_3_U8: u8 = 7;
const MAX_LEVEL_5_U8: u8 = 31;
const MAX_LEVEL_6_U8: u8 = 63;

const MAX_LEVEL_2_F32: f32 = 3.0_f32;
const MAX_LEVEL_3_F32: f32 = 7.0_f32;
const MAX_LEVEL_5_F32: f32 = 31.0_f32;
const MAX_LEVEL_6_F32: f32 = 63.0_f32;

const INV_MAX_LEVEL_2_F32: f32 = 1.0_f32 / MAX_LEVEL_2_F32;
const INV_MAX_LEVEL_3_F32: f32 = 1.0_f32 / MAX_LEVEL_3_F32;
const INV_MAX_LEVEL_5_F32: f32 = 1.0_f32 / MAX_LEVEL_5_F32;
const INV_MAX_LEVEL_6_F32: f32 = 1.0_f32 / MAX_LEVEL_6_F32;

/// Canonical MLX affine sub-byte group sizes (`32`, `64`, `128`).
pub const AFFINE_BITS_SUPPORTED_GROUP_SIZES: [usize; 3] = [32, 64, 128];

const ERR_OVERFLOW: &str = "affine sub-byte dimension calculation overflow";
const ERR_NON_FINITE_INPUT: &str = "affine sub-byte quantization input contains non-finite value";
const ERR_EMPTY_SCALE_BIAS: &str = "affine sub-byte scale/bias buffer undersized";

/// Arbitrary non-power-of-two / sub-byte MLX affine quantization bit widths (`2`, `3`, `5`, `6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AffineSubByteBits {
    /// `2`-bit unsigned affine codes (`0..=3`, `4` words per `64`-element group).
    Two = 2,
    /// `3`-bit unsigned affine codes (`0..=7`, `6` words per `64`-element group).
    Three = 3,
    /// `5`-bit unsigned affine codes (`0..=31`, `10` words per `64`-element group).
    Five = 5,
    /// `6`-bit unsigned affine codes (`0..=63`, `12` words per `64`-element group).
    Six = 6,
}

impl AffineSubByteBits {
    /// All four supported sub-byte bit widths in ascending order.
    pub const ALL: [Self; 4] = [Self::Two, Self::Three, Self::Five, Self::Six];

    /// Bit width as `usize` (`2`, `3`, `5`, or `6`).
    #[inline]
    #[must_use]
    pub const fn bits(self) -> usize {
        match self {
            Self::Two => BITS_TWO_USIZE,
            Self::Three => BITS_THREE_USIZE,
            Self::Five => BITS_FIVE_USIZE,
            Self::Six => BITS_SIX_USIZE,
        }
    }

    /// Bit width as `u8` (`2`, `3`, `5`, or `6`).
    #[inline]
    #[must_use]
    pub const fn bits_u8(self) -> u8 {
        self as u8
    }

    /// Bit width as `u32` (`2`, `3`, `5`, or `6`).
    #[inline]
    #[must_use]
    pub const fn bits_u32(self) -> u32 {
        self as u32
    }

    /// Parse a raw bit width (`2`, `3`, `5`, or `6`) into [`Self`].
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: usize) -> Option<Self> {
        match bits {
            BITS_TWO_USIZE => Some(Self::Two),
            BITS_THREE_USIZE => Some(Self::Three),
            BITS_FIVE_USIZE => Some(Self::Five),
            BITS_SIX_USIZE => Some(Self::Six),
            _ => None,
        }
    }

    /// Low-bit extraction mask `((1 << bits) - 1)` (`0x03`, `0x07`, `0x1F`, `0x3F`).
    #[inline]
    #[must_use]
    pub const fn mask_u32(self) -> u32 {
        (1u32 << self.bits_u32()) - 1u32
    }

    /// Maximum quantized code level as `u8` (`3`, `7`, `31`, or `63`).
    #[inline]
    #[must_use]
    pub const fn max_level_u8(self) -> u8 {
        match self {
            Self::Two => MAX_LEVEL_2_U8,
            Self::Three => MAX_LEVEL_3_U8,
            Self::Five => MAX_LEVEL_5_U8,
            Self::Six => MAX_LEVEL_6_U8,
        }
    }

    /// Maximum quantized code level as `f32` (`3.0`, `7.0`, `31.0`, or `63.0`).
    #[inline]
    #[must_use]
    pub const fn max_level_f32(self) -> f32 {
        match self {
            Self::Two => MAX_LEVEL_2_F32,
            Self::Three => MAX_LEVEL_3_F32,
            Self::Five => MAX_LEVEL_5_F32,
            Self::Six => MAX_LEVEL_6_F32,
        }
    }

    /// Reciprocal of [`Self::max_level_f32`] (`1.0 / max_level`).
    #[inline]
    #[must_use]
    pub const fn inv_max_level_f32(self) -> f32 {
        match self {
            Self::Two => INV_MAX_LEVEL_2_F32,
            Self::Three => INV_MAX_LEVEL_3_F32,
            Self::Five => INV_MAX_LEVEL_5_F32,
            Self::Six => INV_MAX_LEVEL_6_F32,
        }
    }
}

/// Computes the exact number of packed `u32` words per row for `in_features` elements at `bits`.
///
/// Returns `None` when `in_features * bits` overflows or is not divisible by `32`.
#[inline]
#[must_use]
pub const fn packed_affine_bits_row_words(
    in_features: usize,
    bits: AffineSubByteBits,
) -> Option<usize> {
    let Some(total_bits) = in_features.checked_mul(bits.bits()) else {
        return None;
    };
    if (total_bits & U32_BIT_MASK) != 0 {
        return None;
    }
    Some(total_bits >> U32_BIT_SHIFT)
}

/// Computes the exact number of packed `u32` words per group for `group_size` elements at `bits`.
///
/// Returns `None` when `group_size == 0`, `group_size * bits` overflows, or
/// `(group_size * bits) % 32 != 0`.
#[inline]
#[must_use]
pub const fn affine_bits_words_per_group(
    group_size: usize,
    bits: AffineSubByteBits,
) -> Option<usize> {
    if group_size == 0 {
        return None;
    }
    packed_affine_bits_row_words(group_size, bits)
}

/// Number of packed `u32` words required to store `total_groups` `16`-bit (`F16` or `BF16`)
/// scales or biases two per `u32` word.
#[inline]
#[must_use]
pub const fn packed_affine_bits_sb_words(total_groups: usize) -> usize {
    total_groups.div_ceil(HALVES_PER_U32)
}

/// Packs raw `16`-bit (`F16` or `BF16`) scales or biases in little-endian pairs (`2` per `u32`).
///
/// If `values.len()` is odd, the trailing high `16` bits are zero-padded.
#[must_use]
pub fn pack_u16_sb_words(values: &[u16]) -> Vec<u32> {
    let mut out = Vec::with_capacity(packed_affine_bits_sb_words(values.len()));
    let (pairs, remainder) = values.as_chunks::<HALVES_PER_U32>();
    for &[lo, hi] in pairs {
        out.push(u32::from(lo) | (u32::from(hi) << HIGH_HALF_SHIFT));
    }
    if let [lo] = *remainder {
        out.push(u32::from(lo));
    }
    out
}

#[inline]
const fn bit_offset_u32(bit_index: usize) -> u32 {
    let [lo, ..] = (bit_index & U32_BIT_MASK).to_le_bytes();
    lo as u32
}

#[inline]
const fn code_u32_to_u8(code: u32, mask: u32) -> u8 {
    let [lo, ..] = (code & mask).to_le_bytes();
    lo
}

/// Unpacks element `elem_idx` from a packed row bitstream `row_words` at `bits`.
///
/// Returns `None` on index overflow or out-of-bounds `row_words` access.
#[inline]
#[must_use]
pub fn unpack_affine_bits_code(
    row_words: &[u32],
    elem_idx: usize,
    bits: AffineSubByteBits,
) -> Option<u32> {
    let b = bits.bits();
    let b_u32 = bits.bits_u32();
    let bit = elem_idx.checked_mul(b)?;
    let wi = bit >> U32_BIT_SHIFT;
    let sh = bit_offset_u32(bit);
    let lo = (*row_words.get(wi)?) >> sh;
    let combined = if sh + b_u32 > BITS_PER_U32_U32 {
        let hi_word = *row_words.get(wi.checked_add(1)?)?;
        lo | (hi_word << (BITS_PER_U32_U32 - sh))
    } else {
        lo
    };
    Some(combined & bits.mask_u32())
}

#[inline]
fn decode_sb_u16(raw: u16, scales_are_bf16: bool) -> f32 {
    if scales_are_bf16 {
        bf16_bits_to_f32(raw)
    } else {
        f16_bits_to_f32(raw)
    }
}

#[inline]
fn encode_sb_u16(val: f32, scales_are_bf16: bool) -> u16 {
    if scales_are_bf16 {
        f32_to_bf16_bits(val)
    } else {
        f32_to_f16_bits(val)
    }
}

/// Writes an already-clamped element code into a zero-initialized `row_words` bitstream.
///
/// # Errors
/// Returns [`Error::Quant`] if `elem_idx` overflows or writes outside `row_words`.
pub fn pack_affine_bits_code(
    row_words: &mut [u32],
    elem_idx: usize,
    code: u8,
    bits: AffineSubByteBits,
) -> Result<()> {
    let b = bits.bits();
    let b_u32 = bits.bits_u32();
    let bit = elem_idx
        .checked_mul(b)
        .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
    let wi = bit >> U32_BIT_SHIFT;
    let sh = bit_offset_u32(bit);
    let q = u32::from(code) & bits.mask_u32();

    let words_len = row_words.len();
    let lo_slot = row_words.get_mut(wi).ok_or_else(|| {
        Error::Quant(format!(
            "affine sub-byte write word index {wi} out of bounds for len {words_len}"
        ))
    })?;
    *lo_slot |= q << sh;

    if sh + b_u32 > BITS_PER_U32_U32 {
        let hi_idx = wi
            .checked_add(1)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let hi_slot = row_words.get_mut(hi_idx).ok_or_else(|| {
            Error::Quant(format!(
                "affine sub-byte straddling word index {hi_idx} out of bounds for len {words_len}"
            ))
        })?;
        *hi_slot |= q >> (BITS_PER_U32_U32 - sh);
    }
    Ok(())
}

/// Quantized `2`/`3`/`5`/`6`-bit MLX affine matrix `[out_features, in_features]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineBitsQuantizedMat {
    /// Sub-byte weight bit width (`2`, `3`, `5`, or `6`).
    pub bits: AffineSubByteBits,
    /// Number of output rows (`out_features`).
    pub out_features: usize,
    /// Number of input columns (`in_features`).
    pub in_features: usize,
    /// Quantization group size (elements per scale and bias, typically `32`, `64`, or `128`).
    pub group_size: usize,
    /// Continuous little-endian bitstream packed in `u32` words
    /// (`[out_features, packed_affine_bits_row_words(in_features, bits)]`).
    pub w_q: Vec<u32>,
    /// Per-group raw `16`-bit scale bits (`BF16` when `scales_are_bf16`, else IEEE-754 `F16`).
    pub scales_f16: Vec<u16>,
    /// Per-group raw `16`-bit bias bits (`BF16` when `scales_are_bf16`, else IEEE-754 `F16`).
    pub biases_f16: Vec<u16>,
    /// `true` when `scales_f16` and `biases_f16` carry `BF16` bit patterns (avoids `BF16 -> F16`
    /// subnormal underflow); `false` for IEEE-754 `F16`.
    pub scales_are_bf16: bool,
}

impl AffineBitsQuantizedMat {
    /// Returns the matrix dimensions as a [`QuantizedShape`].
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> QuantizedShape {
        QuantizedShape::new(self.out_features, self.in_features, self.group_size)
    }

    /// Decodes per-group `scales_f16` into `f32` respecting `self.scales_are_bf16`.
    #[must_use]
    pub fn scales_f32(&self) -> Vec<f32> {
        let is_bf16 = self.scales_are_bf16;
        self.scales_f16
            .iter()
            .copied()
            .map(|bits| decode_sb_u16(bits, is_bf16))
            .collect()
    }

    /// Decodes per-group `biases_f16` into `f32` respecting `self.scales_are_bf16`.
    #[must_use]
    pub fn biases_f32(&self) -> Vec<f32> {
        let is_bf16 = self.scales_are_bf16;
        self.biases_f16
            .iter()
            .copied()
            .map(|bits| decode_sb_u16(bits, is_bf16))
            .collect()
    }

    /// Packs `scales_f16` in little-endian pairs (`2` per `u32`) matching GPU upload layout.
    #[must_use]
    pub fn scales_packed_u32(&self) -> Vec<u32> {
        pack_u16_sb_words(&self.scales_f16)
    }

    /// Packs `biases_f16` in little-endian pairs (`2` per `u32`) matching GPU upload layout.
    #[must_use]
    pub fn biases_packed_u32(&self) -> Vec<u32> {
        pack_u16_sb_words(&self.biases_f16)
    }

    /// Dequantizes the entire matrix into `[out_features * in_features]` `f32` elements using
    /// its stored `BF16` or `F16` scales and biases.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if dimensions or buffer lengths are inconsistent.
    pub fn dequant(&self) -> Result<Vec<f32>> {
        let total = self
            .out_features
            .checked_mul(self.in_features)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let scales = self.scales_f32();
        let biases = self.biases_f32();
        let mut out = vec![0.0_f32; total];
        dequant_affine_bits(
            &self.w_q,
            &scales,
            &biases,
            self.shape(),
            self.bits,
            &mut out,
        )?;
        Ok(out)
    }

    /// Computes `y = dequant(self) * in_x` directly from packed `u16` scales and biases.
    ///
    /// # Errors
    /// Returns [`Error::Quant`] if dimensions or buffer lengths are inconsistent.
    pub fn qmv(&self, in_x: &[f32]) -> Result<Vec<f32>> {
        let mut out_y = vec![0.0_f32; self.out_features];
        qmv_affine_bits_packed_sb(self, in_x, &mut out_y)?;
        Ok(out_y)
    }
}

/// Quantizes a single scalar `x` to the nearest unsigned code in `0..=bit_width.max_level_u8()`.
///
/// Uses an exact monotonic binary search without division or float-to-integer truncation so every
/// target platform produces identical nearest-level rounding.
#[inline]
#[must_use]
pub fn quantize_affine_bits_element(
    x: f32,
    scale: f32,
    bias: f32,
    bit_width: AffineSubByteBits,
) -> u8 {
    if scale <= 0.0_f32 || !x.is_finite() || !scale.is_finite() || !bias.is_finite() {
        return 0;
    }
    let mut lo: u8 = 0;
    let mut hi: u8 = bit_width.max_level_u8();
    while lo + 1 < hi {
        let mid = u8::midpoint(lo, hi);
        let recon = scale * f32::from(mid) + bias;
        if recon <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let recon_lo = scale * f32::from(lo) + bias;
    let recon_hi = scale * f32::from(hi) + bias;
    let err_lo = (x - recon_lo).abs();
    let err_hi = (x - recon_hi).abs();
    if err_hi < err_lo { hi } else { lo }
}

fn validate_affine_bits_layout(
    in_features: usize,
    group_size: usize,
    bits: AffineSubByteBits,
) -> Result<(usize, usize)> {
    if affine_bits_words_per_group(group_size, bits).is_none() {
        return Err(Error::Quant(format!(
            "invalid {}-bit affine group_size {group_size}: must be > 0 with (group_size * bits) % {AFFINE_BITS_PER_U32} == 0",
            bits.bits()
        )));
    }
    let words_per_row = packed_affine_bits_row_words(in_features, bits).ok_or_else(|| {
        Error::Quant(format!(
            "invalid {}-bit affine in_features {in_features}: (in_features * bits) must be divisible by {AFFINE_BITS_PER_U32}",
            bits.bits()
        ))
    })?;
    let groups_per_row =
        num_groups(in_features, group_size).map_err(|err| Error::Quant(err.to_string()))?;
    Ok((words_per_row, groups_per_row))
}

#[inline]
fn estimate_group_scale_bias(group: &[f32], bits: AffineSubByteBits) -> (f32, f32) {
    let Some(&first) = group.first() else {
        return (0.0_f32, 0.0_f32);
    };
    let mut min_val = first;
    let mut max_val = first;
    for &val in group.iter().skip(1) {
        min_val = min_val.min(val);
        max_val = max_val.max(val);
    }
    let range = max_val - min_val;
    if range <= 0.0_f32 || !range.is_finite() {
        return (0.0_f32, min_val);
    }
    let scale = range * bits.inv_max_level_f32();
    (scale, min_val)
}

/// Quantizes a `[out_features, in_features]` `f32` matrix into an [`AffineBitsQuantizedMat`] with
/// IEEE-754 `F16` per-group scales and biases (`scales_are_bf16 = false`).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid, `input` length mismatches, or `input`
/// contains non-finite values.
pub fn quantize_affine_bits(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    bits: AffineSubByteBits,
) -> Result<AffineBitsQuantizedMat> {
    quantize_affine_bits_with_scale_dtype(input, out_features, in_features, group_size, bits, false)
}

/// Quantizes a `[out_features, in_features]` `f32` matrix into an [`AffineBitsQuantizedMat`] with
/// selectable `BF16` (`scales_are_bf16 = true`) or IEEE-754 `F16` (`scales_are_bf16 = false`)
/// per-group scales and biases.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid, `input` length mismatches, or `input`
/// contains non-finite values.
pub fn quantize_affine_bits_with_scale_dtype(
    input: &[f32],
    out_features: usize,
    in_features: usize,
    group_size: usize,
    bits: AffineSubByteBits,
    scales_are_bf16: bool,
) -> Result<AffineBitsQuantizedMat> {
    let expected_len = out_features
        .checked_mul(in_features)
        .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
    if input.len() != expected_len {
        return Err(Error::Quant(format!(
            "affine sub-byte input length {} does not match {out_features} * {in_features}",
            input.len()
        )));
    }
    if input.iter().any(|val| !val.is_finite()) {
        return Err(Error::Quant(ERR_NON_FINITE_INPUT.to_owned()));
    }
    let (words_per_row, groups_per_row) =
        validate_affine_bits_layout(in_features, group_size, bits)?;
    let total_words = out_features
        .checked_mul(words_per_row)
        .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
    let total_groups = out_features
        .checked_mul(groups_per_row)
        .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;

    let mut w_q = vec![0u32; total_words];
    let mut scales_f16 = vec![0u16; total_groups];
    let mut biases_f16 = vec![0u16; total_groups];

    for row in 0..out_features {
        let in_start = row * in_features;
        let w_start = row * words_per_row;
        let g_start = row * groups_per_row;
        let in_row = input
            .get(in_start..in_start + in_features)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let w_row = w_q
            .get_mut(w_start..w_start + words_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let s_row = scales_f16
            .get_mut(g_start..g_start + groups_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let b_row = biases_f16
            .get_mut(g_start..g_start + groups_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;

        for g in 0..groups_per_row {
            let elem_start = g * group_size;
            let elem_end = (elem_start + group_size).min(in_features);
            let group_slice = in_row
                .get(elem_start..elem_end)
                .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
            let (raw_scale, raw_bias) = estimate_group_scale_bias(group_slice, bits);
            let scale_bits = encode_sb_u16(raw_scale, scales_are_bf16);
            let bias_bits = encode_sb_u16(raw_bias, scales_are_bf16);
            if let Some(slot) = s_row.get_mut(g) {
                *slot = scale_bits;
            }
            if let Some(slot) = b_row.get_mut(g) {
                *slot = bias_bits;
            }
            let eff_scale = decode_sb_u16(scale_bits, scales_are_bf16);
            let eff_bias = decode_sb_u16(bias_bits, scales_are_bf16);
            for (offset, &val) in group_slice.iter().enumerate() {
                let code = quantize_affine_bits_element(val, eff_scale, eff_bias, bits);
                pack_affine_bits_code(w_row, elem_start + offset, code, bits)?;
            }
        }
    }

    Ok(AffineBitsQuantizedMat {
        bits,
        out_features,
        in_features,
        group_size,
        w_q,
        scales_f16,
        biases_f16,
        scales_are_bf16,
    })
}

fn checked_mul_quant(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))
}

fn dequant_row_with<T: Copy>(
    w_q_row: &[u32],
    scales_row: &[T],
    biases_row: &[T],
    (group_size, bits): (usize, AffineSubByteBits),
    out_row: &mut [f32],
    decode: impl Fn(T) -> f32,
) -> Result<()> {
    let in_features = out_row.len();
    let (words_per_row, groups_per_row) =
        validate_affine_bits_layout(in_features, group_size, bits)?;
    if in_features == 0 {
        return Ok(());
    }
    if w_q_row.len() < words_per_row
        || scales_row.len() < groups_per_row
        || biases_row.len() < groups_per_row
    {
        return Err(Error::Quant(format!(
            "{ERR_EMPTY_SCALE_BIAS}: w_q={} (need {words_per_row}), scales={}, biases={} (need {groups_per_row})",
            w_q_row.len(),
            scales_row.len(),
            biases_row.len()
        )));
    }
    let mask = bits.mask_u32();
    for g in 0..groups_per_row {
        let scale = decode(
            *scales_row
                .get(g)
                .ok_or_else(|| Error::Quant(ERR_EMPTY_SCALE_BIAS.to_owned()))?,
        );
        let group_bias = decode(
            *biases_row
                .get(g)
                .ok_or_else(|| Error::Quant(ERR_EMPTY_SCALE_BIAS.to_owned()))?,
        );
        let elem_start = g * group_size;
        let elem_end = (elem_start + group_size).min(in_features);
        let dst_slice = out_row
            .get_mut(elem_start..elem_end)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        for (offset, dst) in dst_slice.iter_mut().enumerate() {
            let q = unpack_affine_bits_code(w_q_row, elem_start + offset, bits)
                .ok_or_else(|| Error::Quant("dequant_affine_bits_row unpack OOB".to_owned()))?;
            *dst = f32::from(code_u32_to_u8(q, mask)) * scale + group_bias;
        }
    }
    Ok(())
}

/// Dequantizes a single row of sub-byte affine packed words with `f32` scales and biases.
///
/// # Errors
/// Returns [`Error::Quant`] if `group_size` or row length is invalid or input slices are undersized.
pub fn dequant_affine_bits_row(
    w_q_row: &[u32],
    scales_row: &[f32],
    biases_row: &[f32],
    group_size: usize,
    bits: AffineSubByteBits,
    out_row: &mut [f32],
) -> Result<()> {
    dequant_row_with(
        w_q_row,
        scales_row,
        biases_row,
        (group_size, bits),
        out_row,
        |val| val,
    )
}

/// Dequantizes a single row of sub-byte affine packed words directly from `BF16` or `F16` `u16`
/// scales and biases without intermediate heap allocation (suited for `embed_tokens` lookup).
///
/// # Errors
/// Returns [`Error::Quant`] if `group_size` or row length is invalid or input slices are undersized.
pub fn dequant_affine_bits_row_bf16_or_f16(
    w_q_row: &[u32],
    scales_u16: &[u16],
    biases_u16: &[u16],
    group_size: usize,
    bits: AffineSubByteBits,
    scales_are_bf16: bool,
    out_row: &mut [f32],
) -> Result<()> {
    dequant_row_with(
        w_q_row,
        scales_u16,
        biases_u16,
        (group_size, bits),
        out_row,
        |raw| decode_sb_u16(raw, scales_are_bf16),
    )
}

/// Dequantizes a 2D `[out_features, in_features]` sub-byte affine matrix into `out_f32`.
///
/// `shape` specifies `out_features`, `in_features`, and `group_size`.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid or any slice is undersized.
pub fn dequant_affine_bits(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    shape: QuantizedShape,
    bits: AffineSubByteBits,
    out_f32: &mut [f32],
) -> Result<()> {
    let QuantizedShape {
        out_features,
        in_features,
        group_size,
    } = shape;
    let (words_per_row, groups_per_row) =
        validate_affine_bits_layout(in_features, group_size, bits)?;
    let total_elems = checked_mul_quant(out_features, in_features)?;
    let total_words = checked_mul_quant(out_features, words_per_row)?;
    let total_groups = checked_mul_quant(out_features, groups_per_row)?;
    if out_f32.len() < total_elems
        || w_q.len() < total_words
        || scales.len() < total_groups
        || biases.len() < total_groups
    {
        return Err(Error::Quant(format!(
            "dequant_affine_bits buffers undersized: out={} (need {total_elems}), w_q={} (need {total_words}), scales={}, biases={} (need {total_groups})",
            out_f32.len(),
            w_q.len(),
            scales.len(),
            biases.len()
        )));
    }
    for row in 0..out_features {
        let w_row = w_q
            .get(row * words_per_row..(row + 1) * words_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let s_row = scales
            .get(row * groups_per_row..(row + 1) * groups_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let b_row = biases
            .get(row * groups_per_row..(row + 1) * groups_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let out_row = out_f32
            .get_mut(row * in_features..(row + 1) * in_features)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        dequant_affine_bits_row(w_row, s_row, b_row, group_size, bits, out_row)?;
    }
    Ok(())
}

fn qmv_with<T: Copy>(
    w_q: &[u32],
    scales: &[T],
    biases: &[T],
    in_x: &[f32],
    (shape, bits): (QuantizedShape, AffineSubByteBits),
    out_y: &mut [f32],
    decode: impl Fn(T) -> f32,
) -> Result<()> {
    let QuantizedShape {
        out_features,
        in_features,
        group_size,
    } = shape;
    if in_x.len() != in_features || out_y.len() != out_features {
        return Err(Error::Quant(format!(
            "qmv_affine_bits vector mismatch: in_x={} (expected {in_features}), out_y={} (expected {out_features})",
            in_x.len(),
            out_y.len()
        )));
    }
    let (words_per_row, groups_per_row) =
        validate_affine_bits_layout(in_features, group_size, bits)?;
    let total_words = checked_mul_quant(out_features, words_per_row)?;
    let total_groups = checked_mul_quant(out_features, groups_per_row)?;
    if w_q.len() < total_words || scales.len() < total_groups || biases.len() < total_groups {
        return Err(Error::Quant(
            "qmv_affine_bits weight/scale/bias buffers undersized".to_owned(),
        ));
    }
    let mask = bits.mask_u32();
    for (row, dst) in out_y.iter_mut().enumerate() {
        let w_row = w_q
            .get(row * words_per_row..(row + 1) * words_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let s_row = scales
            .get(row * groups_per_row..(row + 1) * groups_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let b_row = biases
            .get(row * groups_per_row..(row + 1) * groups_per_row)
            .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
        let mut row_acc = 0.0_f32;
        for g in 0..groups_per_row {
            let scale = decode(
                *s_row
                    .get(g)
                    .ok_or_else(|| Error::Quant(ERR_EMPTY_SCALE_BIAS.to_owned()))?,
            );
            let group_bias = decode(
                *b_row
                    .get(g)
                    .ok_or_else(|| Error::Quant(ERR_EMPTY_SCALE_BIAS.to_owned()))?,
            );
            let elem_start = g * group_size;
            let elem_end = (elem_start + group_size).min(in_features);
            let x_group = in_x
                .get(elem_start..elem_end)
                .ok_or_else(|| Error::Quant(ERR_OVERFLOW.to_owned()))?;
            let mut dot_qx = 0.0_f32;
            let mut sum_x = 0.0_f32;
            for (offset, &x_val) in x_group.iter().enumerate() {
                let q = unpack_affine_bits_code(w_row, elem_start + offset, bits)
                    .ok_or_else(|| Error::Quant("qmv_affine_bits unpack OOB".to_owned()))?;
                dot_qx += f32::from(code_u32_to_u8(q, mask)) * x_val;
                sum_x += x_val;
            }
            row_acc += scale * dot_qx + group_bias * sum_x;
        }
        *dst = row_acc;
    }
    Ok(())
}

/// Computes `out_y = dequant_affine_bits(w_q, scales, biases) * in_x` with `f32` scales and biases.
///
/// Uses the per-group two-sum identity `scale * sum(q_j * x_j) + bias * sum(x_j)`.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or buffer lengths do not match.
pub fn qmv_affine_bits(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    in_x: &[f32],
    shape: QuantizedShape,
    bits: AffineSubByteBits,
    out_y: &mut [f32],
) -> Result<()> {
    qmv_with(w_q, scales, biases, in_x, (shape, bits), out_y, |val| val)
}

/// Computes `out_y = dequant(mat) * in_x` directly from packed `BF16` or `F16` `u16` scales and
/// biases stored in `mat` without heap allocation.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or buffer lengths do not match.
pub fn qmv_affine_bits_packed_sb(
    mat: &AffineBitsQuantizedMat,
    in_x: &[f32],
    out_y: &mut [f32],
) -> Result<()> {
    let is_bf16 = mat.scales_are_bf16;
    qmv_with(
        &mat.w_q,
        &mat.scales_f16,
        &mat.biases_f16,
        in_x,
        (mat.shape(), mat.bits),
        out_y,
        |raw| decode_sb_u16(raw, is_bf16),
    )
}

#[cfg(test)]
mod tests;
