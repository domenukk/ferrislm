//! Microscaling FP4 and Block FP8 weight quantization routines.
//!
//! Canonical CPU references for `WeightScheme::Mxfp4` and `WeightScheme::Fp8E4m3`.

mod gguf_matmul;

use flm_common::{Error, Result};
pub use gguf_matmul::{
    GGUF_MXFP4_AFFINE8_BIAS_UNITS, GGUF_MXFP4_AFFINE8_CODES, GGUF_MXFP4_BLOCK_BYTES,
    GGUF_MXFP4_KVALUES, GGUF_MXFP4_QS_BYTES, GGUF_MXFP4_TYPE_ID, dequant_gguf_mxfp4,
    dequant_gguf_mxfp4_block, ggml_e8m0_to_fp32_half, gguf_mxfp4_kvalue,
    gguf_mxfp4_nibble_to_affine8_code, gguf_mxfp4_to_quantized_mat,
    pack_e8m0_scales_zero_padded_into, qmm_gguf_mxfp4, qmm_mxfp4, qmv_gguf_mxfp4, qmv_mxfp4,
    quantize_gguf_mxfp4_block, repack_gguf_mxfp4_into_packed_u32, repack_gguf_mxfp4_into_slices,
    repack_gguf_mxfp4_into_slot_bytes,
};

use crate::format::{BYTES_PER_U32, NIBBLES_PER_U32, unpack_u32_bytes, unpack_u32_nibbles};

/// Fixed group size for `MXFP4` microscaling blocks (`32` elements sharing an `E8M0` scale).
pub const MXFP4_GROUP_SIZE: usize = 32;

/// Number of packed 32-bit words per 32-element `MXFP4` group (`32 / 8 = 4` words).
pub const MXFP4_WORDS_PER_GROUP: usize = 4;

/// Default block size for `Fp8E4m3` weight quantization (`64` elements).
pub const DEFAULT_FP8_BLOCK_SIZE: usize = 64;

/// Neutral `E8M0` exponent byte representing `2^0 = 1.0` (`127`).
pub const E8M0_BIAS: u8 = 127;

/// Minimum non-subnormal `E8M0` exponent byte (`1`, representing `2^-126`).
pub const E8M0_MIN: u8 = 1;

/// Maximum finite `E8M0` exponent byte (`254`, representing `2^127`).
pub const E8M0_MAX: u8 = 254;

/// Maximum finite magnitude representable by a 4-bit `E2M1` signed float (`6.0`).
pub const E2M1_MAX_MAG: f32 = 6.0;

/// Maximum finite magnitude representable by an 8-bit `Fp8E4m3` float (`448.0`).
pub const FP8_E4M3_MAX_FINITE: f32 = 448.0;

/// Exponent bias of `Fp8E4m3` (`7`).
pub const FP8_E4M3_EXP_BIAS: i32 = 7;

/// Subnormal step size of `Fp8E4m3` (`2^-9 = 1 / 512`).
pub const FP8_E4M3_SUBNORMAL_STEP: f32 = 1.0 / 512.0;

/// Lookup table mapping 4-bit `E2M1` nibble (`0..16`) to its exact `f32` value.
///
/// Low 3 bits encode magnitude (`{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`), bit 3 encodes sign.
pub const E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decode a 4-bit `E2M1` code (`0..16`) into its exact `f32` value.
#[inline]
#[must_use]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_TABLE
        .get(usize::from(nibble & 0x0F))
        .copied()
        .unwrap_or(0.0)
}

/// Encode a normalized `f32` value into the nearest 4-bit `E2M1` signed float code (`0..16`).
#[inline]
#[must_use]
pub fn f32_to_e2m1(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign_bit: u8 = if val < 0.0 { 0x08 } else { 0x00 };
    let mag = val.abs();
    let mag_code: u8 = if mag < 0.25 {
        0
    } else if mag < 0.75 {
        1
    } else if mag < 1.25 {
        2
    } else if mag < 1.75 {
        3
    } else if mag < 2.5 {
        4
    } else if mag < 3.5 {
        5
    } else if mag < 5.0 {
        6
    } else {
        7
    };
    if mag_code == 0 {
        0
    } else {
        sign_bit | mag_code
    }
}

/// IEEE-754 `f32` bit pattern for `2^-127` (`E8M0` code `0` subnormal, matching `2 * GGML_E8M0_TO_FP32_HALF(0)`).
const E8M0_ZERO_SUBNORMAL_BITS: u32 = 0x0040_0000;

/// Decode an 8-bit `E8M0` shared exponent byte into its exact `f32` power-of-two scale.
#[inline]
#[must_use]
pub const fn e8m0_to_f32(byte: u8) -> f32 {
    if byte == 0 {
        return f32::from_bits(E8M0_ZERO_SUBNORMAL_BITS);
    }
    let clamped = if byte > E8M0_MAX { E8M0_MAX } else { byte };
    f32::from_bits((clamped as u32) << 23)
}

/// Compute the shared 8-bit `E8M0` power-of-two scale for a block whose maximum absolute value is `max_abs`.
#[inline]
#[must_use]
pub fn f32_to_e8m0_scale(max_abs: f32) -> u8 {
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return E8M0_BIAS;
    }
    let target = max_abs * (1.0 / E2M1_MAX_MAG);
    let bits = target.to_bits();
    let biased_exp = ((bits >> 23) & 0xFF).cast_signed();
    let mantissa = bits & 0x007F_FFFF;
    let rounded_exp = if mantissa > 0 {
        biased_exp + 1
    } else {
        biased_exp
    };
    let clamped_exp = rounded_exp.clamp(i32::from(E8M0_MIN), i32::from(E8M0_MAX));
    u8::try_from(clamped_exp).unwrap_or(E8M0_BIAS)
}

/// Decode an 8-bit `Fp8E4m3` (OCP E4M3FN) byte into its exact IEEE-754 `f32` value.
#[inline]
#[must_use]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let u = u32::from(byte);
    let s = (u >> 7) & 1;
    let e = (u >> 3) & 0x0F;
    let mut m = u & 0x07;
    if e == 15 && m == 7 {
        m = 6;
    }
    if e == 0 {
        if m == 0 {
            return 0.0;
        }
        let mag = f32::from(match u8::try_from(m).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) * FP8_E4M3_SUBNORMAL_STEP;
        return if s != 0 { -mag } else { mag };
    }
    let f32_bits = (s << 31) | ((e + 120) << 23) | (m << 20);
    f32::from_bits(f32_bits)
}

/// Encode an `f32` value into the nearest 8-bit `Fp8E4m3` (OCP E4M3FN, max finite `±448.0`) byte.
#[inline]
#[must_use]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign_bit: u8 = if val < 0.0 { 0x80 } else { 0x00 };
    let mag = val.abs().min(FP8_E4M3_MAX_FINITE);
    let min_normal = 1.0 / 64.0;
    if mag < min_normal {
        let sub = (mag * 512.0).round();
        // NOLINT: sub is clamped to 0..=7
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "sub is clamped to 0.0..=7.0 before cast to u8"
        )]
        let m = sub.clamp(0.0, 7.0) as u8;
        return if m == 0 { 0 } else { sign_bit | m };
    }
    let bits = mag.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF).cast_signed() - 127;
    let biased_e4m3 = (f32_exp + FP8_E4M3_EXP_BIAS).clamp(1, 15);
    let scale = f32::from_bits((biased_e4m3 - FP8_E4M3_EXP_BIAS + 127).cast_unsigned() << 23);
    let norm_mant = ((mag / scale) - 1.0) * 8.0;
    // NOLINT: norm_mant is rounded and clamped to 0..=8
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "norm_mant is clamped to 0.0..=8.0 before cast to u8"
    )]
    let mut m = norm_mant.round().clamp(0.0, 8.0) as u8;
    let mut e = u8::try_from(biased_e4m3).unwrap_or(1);
    if m == 8 {
        if e < 15 {
            e += 1;
            m = 0;
        } else {
            m = 6;
        }
    }
    if e == 15 && m >= 7 {
        m = 6;
    }
    sign_bit | (e << 3) | (m & 0x07)
}

/// Quantized matrix in `MXFP4` (`WeightScheme::Mxfp4`) format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mxfp4QuantizedMat {
    /// Packed 4-bit `E2M1` nibbles (`8` elements per `u32` word, shape `[out_features, in_features / 8]`).
    pub w_q: Vec<u32>,
    /// Shared 8-bit `E8M0` exponent bytes (`1` byte per 32 elements, shape `[out_features, in_features / 32]`).
    pub scales_e8m0: Vec<u8>,
    /// Number of output rows.
    pub out_features: usize,
    /// Number of input columns.
    pub in_features: usize,
}

impl Mxfp4QuantizedMat {
    /// Pack the 8-bit `E8M0` scales into 32-bit words (`4` `E8M0` bytes per `u32`) for GPU storage buffers.
    #[must_use]
    pub fn scales_packed_u32(&self) -> Vec<u32> {
        pack_u8_slice_to_u32(&self.scales_e8m0)
    }
}

pub(super) fn checked_dim_mul(a: usize, b: usize, fn_name: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::Quant(format!("{fn_name}: dimension product overflow")))
}

/// Pack a slice of `u8` bytes into little-endian `u32` words (`4` bytes per word).
#[must_use]
pub fn pack_u8_slice_to_u32(bytes: &[u8]) -> Vec<u32> {
    let words_len = bytes.len().div_ceil(BYTES_PER_U32);
    let mut out = vec![0u32; words_len];
    for (slot, chunk) in out.iter_mut().zip(bytes.chunks(BYTES_PER_U32)) {
        let mut padded = [E8M0_BIAS; BYTES_PER_U32];
        for (dst, &src) in padded.iter_mut().zip(chunk) {
            *dst = src;
        }
        *slot = u32::from_le_bytes(padded);
    }
    out
}

/// Quantize a 2D `f32` matrix `[out_features, in_features]` into `MXFP4` (`WeightScheme::Mxfp4`).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are zero, not divisible by `MXFP4_GROUP_SIZE` (`32`), or slice lengths mismatch.
pub fn quantize_mxfp4(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Mxfp4QuantizedMat> {
    if out_features == 0 || in_features == 0 {
        return Err(Error::Quant(
            "quantize_mxfp4: out_features and in_features must be > 0".to_owned(),
        ));
    }
    if !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
        return Err(Error::Quant(format!(
            "quantize_mxfp4: in_features ({in_features}) must be a multiple of {MXFP4_GROUP_SIZE}"
        )));
    }
    let expected_len = checked_dim_mul(out_features, in_features, "quantize_mxfp4")?;
    if weights.len() != expected_len {
        return Err(Error::Quant(format!(
            "quantize_mxfp4: weights len {} != expected {expected_len}",
            weights.len()
        )));
    }

    let groups_per_row = in_features >> 5;
    let words_per_row = in_features >> 3;
    let total_words = checked_dim_mul(out_features, words_per_row, "quantize_mxfp4")?;
    let total_groups = checked_dim_mul(out_features, groups_per_row, "quantize_mxfp4")?;
    let mut w_q = vec![0u32; total_words];
    let mut scales_e8m0 = vec![E8M0_BIAS; total_groups];

    for ((row_src, row_wq), row_scales) in weights
        .chunks_exact(in_features)
        .zip(w_q.chunks_exact_mut(words_per_row))
        .zip(scales_e8m0.chunks_exact_mut(groups_per_row))
    {
        for ((group_src, group_wq), s_slot) in row_src
            .as_chunks::<MXFP4_GROUP_SIZE>()
            .0
            .iter()
            .zip(row_wq.as_chunks_mut::<MXFP4_WORDS_PER_GROUP>().0.iter_mut())
            .zip(row_scales.iter_mut())
        {
            let mut max_abs = 0.0f32;
            for &v in group_src {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let e8m0 = f32_to_e8m0_scale(max_abs);
            let scale = e8m0_to_f32(e8m0);
            let inv_scale = 1.0 / scale;
            *s_slot = e8m0;

            for (word_src, w_slot) in group_src
                .as_chunks::<NIBBLES_PER_U32>()
                .0
                .iter()
                .zip(group_wq.iter_mut())
            {
                let mut word = 0u32;
                for (nib_idx, &v) in word_src.iter().enumerate() {
                    let code = u32::from(f32_to_e2m1(v * inv_scale));
                    word |= (code & 0x0F) << (nib_idx * 4);
                }
                *w_slot = word;
            }
        }
    }

    Ok(Mxfp4QuantizedMat {
        w_q,
        scales_e8m0,
        out_features,
        in_features,
    })
}

/// Dequantize a packed `MXFP4` matrix `[out_features, in_features]` into `out`.
///
/// # Errors
/// Returns [`Error::Quant`] if slice dimensions do not match `out_features` and `in_features`.
pub fn dequant_mxfp4(
    w_q: &[u32],
    scales_e8m0: &[u8],
    out_features: usize,
    in_features: usize,
    out: &mut [f32],
) -> Result<()> {
    if in_features == 0 || !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
        return Err(Error::Quant(format!(
            "dequant_mxfp4: in_features ({in_features}) must be a non-zero multiple of {MXFP4_GROUP_SIZE}"
        )));
    }
    let groups_per_row = in_features >> 5;
    let words_per_row = in_features >> 3;
    let expected_wq = checked_dim_mul(out_features, words_per_row, "dequant_mxfp4")?;
    let expected_scales = checked_dim_mul(out_features, groups_per_row, "dequant_mxfp4")?;
    let expected_out = checked_dim_mul(out_features, in_features, "dequant_mxfp4")?;
    if w_q.len() != expected_wq || scales_e8m0.len() != expected_scales || out.len() != expected_out
    {
        return Err(Error::Quant(
            "dequant_mxfp4: buffer length mismatch".to_owned(),
        ));
    }

    for ((row_wq, row_scales), row_out) in w_q
        .chunks_exact(words_per_row)
        .zip(scales_e8m0.chunks_exact(groups_per_row))
        .zip(out.chunks_exact_mut(in_features))
    {
        dequant_mxfp4_row(row_wq, row_scales, row_out);
    }
    Ok(())
}

/// Dequantize a single `MXFP4` row into `row_out`.
///
/// Walks the row one 32-element group at a time; each group is a bounds-checked slice of
/// [`MXFP4_WORDS_PER_GROUP`] packed words and [`MXFP4_GROUP_SIZE`] outputs.
pub fn dequant_mxfp4_row(row_wq: &[u32], row_scales: &[u8], row_out: &mut [f32]) {
    let groups = row_scales
        .iter()
        .zip(row_wq.as_chunks::<MXFP4_WORDS_PER_GROUP>().0.iter())
        .zip(row_out.as_chunks_mut::<MXFP4_GROUP_SIZE>().0.iter_mut());
    for ((&e8m0, group_words), group_out) in groups {
        let scale = e8m0_to_f32(e8m0);
        for (&word, word_out) in group_words
            .iter()
            .zip(group_out.as_chunks_mut::<NIBBLES_PER_U32>().0.iter_mut())
        {
            let codes = unpack_u32_nibbles(word);
            for (dst, &code) in word_out.iter_mut().zip(&codes) {
                *dst = scale * e2m1_to_f32(code);
            }
        }
    }
}

/// Quantized matrix in `Fp8E4m3` (`WeightScheme::Fp8E4m3`) format.
#[derive(Debug, Clone, PartialEq)]
pub struct Fp8E4m3QuantizedMat {
    /// Packed 8-bit `Fp8E4m3` bytes (`4` elements per `u32` word, shape `[out_features, in_features / 4]`).
    pub w_q: Vec<u32>,
    /// Per-block `f32` scales (`1` scale per `block_size` elements, shape `[out_features, in_features.div_ceil(block_size)]`).
    pub scales: Vec<f32>,
    /// Number of output rows.
    pub out_features: usize,
    /// Number of input columns.
    pub in_features: usize,
    /// Block size sharing a single `f32` scale.
    pub block_size: usize,
}

/// Quantize a 2D `f32` matrix `[out_features, in_features]` into `Fp8E4m3` (`WeightScheme::Fp8E4m3`).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or `block_size` are invalid or slice lengths mismatch.
pub fn quantize_fp8_e4m3(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    block_size: usize,
) -> Result<Fp8E4m3QuantizedMat> {
    if out_features == 0 || in_features == 0 || block_size == 0 {
        return Err(Error::Quant(
            "quantize_fp8_e4m3: dimensions and block_size must be > 0".to_owned(),
        ));
    }
    if !in_features.is_multiple_of(BYTES_PER_U32) || !block_size.is_multiple_of(BYTES_PER_U32) {
        return Err(Error::Quant(format!(
            "quantize_fp8_e4m3: in_features ({in_features}) and block_size ({block_size}) must be multiples of 4"
        )));
    }
    let expected_weights = checked_dim_mul(out_features, in_features, "quantize_fp8_e4m3")?;
    if weights.len() != expected_weights {
        return Err(Error::Quant(
            "quantize_fp8_e4m3: weights length mismatch".to_owned(),
        ));
    }

    let blocks_per_row = in_features.div_ceil(block_size);
    let words_per_block = block_size >> 2;
    let words_per_row = in_features >> 2;
    let total_wq = checked_dim_mul(out_features, words_per_row, "quantize_fp8_e4m3")?;
    let total_scales = checked_dim_mul(out_features, blocks_per_row, "quantize_fp8_e4m3")?;
    let mut w_q = vec![0u32; total_wq];
    let mut scales = vec![1.0f32; total_scales];

    for ((row_src, row_wq), row_scales) in weights
        .chunks_exact(in_features)
        .zip(w_q.chunks_exact_mut(words_per_row))
        .zip(scales.chunks_exact_mut(blocks_per_row))
    {
        for ((block_src, block_wq), s_slot) in row_src
            .chunks(block_size)
            .zip(row_wq.chunks_mut(words_per_block))
            .zip(row_scales.iter_mut())
        {
            let mut max_abs = 0.0f32;
            for &v in block_src {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = if max_abs > 0.0 {
                max_abs * (1.0 / FP8_E4M3_MAX_FINITE)
            } else {
                1.0
            };
            let inv_scale = 1.0 / scale;
            *s_slot = scale;

            for (word_src, w_slot) in block_src
                .as_chunks::<BYTES_PER_U32>()
                .0
                .iter()
                .zip(block_wq.iter_mut())
            {
                let mut word = 0u32;
                for (byte_idx, &v) in word_src.iter().enumerate() {
                    let code = u32::from(f32_to_fp8_e4m3(v * inv_scale));
                    word |= (code & 0xFF) << (byte_idx * 8);
                }
                *w_slot = word;
            }
        }
    }

    Ok(Fp8E4m3QuantizedMat {
        w_q,
        scales,
        out_features,
        in_features,
        block_size,
    })
}

/// Dequantize a packed `Fp8E4m3` matrix `[out_features, in_features]` into `out`.
///
/// # Errors
/// Returns [`Error::Quant`] if slice dimensions do not match `out_features`, `in_features`, and `block_size`.
pub fn dequant_fp8_e4m3(
    w_q: &[u32],
    scales: &[f32],
    out_features: usize,
    in_features: usize,
    block_size: usize,
    out: &mut [f32],
) -> Result<()> {
    if block_size == 0
        || in_features == 0
        || !in_features.is_multiple_of(BYTES_PER_U32)
        || !block_size.is_multiple_of(BYTES_PER_U32)
    {
        return Err(Error::Quant(
            "dequant_fp8_e4m3: invalid block_size or in_features".to_owned(),
        ));
    }
    let blocks_per_row = in_features.div_ceil(block_size);
    let words_per_row = in_features >> 2;
    let expected_wq = checked_dim_mul(out_features, words_per_row, "dequant_fp8_e4m3")?;
    let expected_scales = checked_dim_mul(out_features, blocks_per_row, "dequant_fp8_e4m3")?;
    let expected_out = checked_dim_mul(out_features, in_features, "dequant_fp8_e4m3")?;
    if w_q.len() != expected_wq || scales.len() != expected_scales || out.len() != expected_out {
        return Err(Error::Quant(
            "dequant_fp8_e4m3: buffer length mismatch".to_owned(),
        ));
    }

    let words_per_block = block_size >> 2;
    for ((row_wq, row_scales), row_out) in w_q
        .chunks_exact(words_per_row)
        .zip(scales.chunks_exact(blocks_per_row))
        .zip(out.chunks_exact_mut(in_features))
    {
        dequant_fp8_e4m3_row(row_wq, row_scales, words_per_block, block_size, row_out);
    }
    Ok(())
}

/// Dequantize one `Fp8E4m3` row block by block: each block (including a partial tail block when
/// `in_features < block_size`) uses `words_per_block` packed words and `block_size` outputs.
fn dequant_fp8_e4m3_row(
    row_wq: &[u32],
    row_scales: &[f32],
    words_per_block: usize,
    block_size: usize,
    row_out: &mut [f32],
) {
    let blocks = row_scales
        .iter()
        .zip(row_wq.chunks(words_per_block))
        .zip(row_out.chunks_mut(block_size));
    for ((&scale, block_words), block_out) in blocks {
        for (&word, word_out) in block_words
            .iter()
            .zip(block_out.as_chunks_mut::<BYTES_PER_U32>().0.iter_mut())
        {
            let codes = unpack_u32_bytes(word);
            for (dst, &code) in word_out.iter_mut().zip(&codes) {
                *dst = scale * fp8_e4m3_to_f32(code);
            }
        }
    }
}

/// Dot product of one `Fp8E4m3` row (`row_wq`, `row_scales`) with `x` (`x.len == in_features`).
fn qmv_fp8_e4m3_row(
    row_wq: &[u32],
    row_scales: &[f32],
    words_per_block: usize,
    block_size: usize,
    x: &[f32],
) -> f32 {
    let mut sum = 0.0f32;
    let blocks = row_scales
        .iter()
        .zip(row_wq.chunks(words_per_block))
        .zip(x.chunks(block_size));
    for ((&scale, block_words), x_block) in blocks {
        let mut block_dot = 0.0f32;
        for (&word, x_word) in block_words
            .iter()
            .zip(x_block.as_chunks::<BYTES_PER_U32>().0.iter())
        {
            let codes = unpack_u32_bytes(word);
            for (&code, &xv) in codes.iter().zip(x_word) {
                block_dot += fp8_e4m3_to_f32(code) * xv;
            }
        }
        sum += scale * block_dot;
    }
    sum
}

/// Canonical CPU matrix-vector multiplication (`y = W * x`) for `Fp8E4m3` weights.
///
/// # Errors
/// Returns [`Error::Quant`] if slice dimensions do not match `out_features`, `in_features`, and `block_size`.
pub fn qmv_fp8_e4m3(
    w_q: &[u32],
    scales: &[f32],
    x: &[f32],
    out_features: usize,
    in_features: usize,
    block_size: usize,
    y: &mut [f32],
) -> Result<()> {
    if block_size == 0
        || in_features == 0
        || !in_features.is_multiple_of(BYTES_PER_U32)
        || !block_size.is_multiple_of(BYTES_PER_U32)
    {
        return Err(Error::Quant(
            "qmv_fp8_e4m3: invalid block_size or in_features".to_owned(),
        ));
    }
    let blocks_per_row = in_features.div_ceil(block_size);
    let words_per_row = in_features >> 2;
    let expected_wq = checked_dim_mul(out_features, words_per_row, "qmv_fp8_e4m3")?;
    let expected_scales = checked_dim_mul(out_features, blocks_per_row, "qmv_fp8_e4m3")?;
    if w_q.len() != expected_wq
        || scales.len() != expected_scales
        || x.len() != in_features
        || y.len() != out_features
    {
        return Err(Error::Quant(
            "qmv_fp8_e4m3: buffer length mismatch".to_owned(),
        ));
    }

    let words_per_block = block_size >> 2;
    for ((row_wq, row_scales), y_slot) in w_q
        .chunks_exact(words_per_row)
        .zip(scales.chunks_exact(blocks_per_row))
        .zip(y.iter_mut())
    {
        *y_slot = qmv_fp8_e4m3_row(row_wq, row_scales, words_per_block, block_size, x);
    }
    Ok(())
}
