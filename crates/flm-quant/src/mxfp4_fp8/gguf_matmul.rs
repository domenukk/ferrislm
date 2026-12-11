//! GGUF `GGML_TYPE_MXFP4` (`39`) block codec and parallel SIMD `MXFP4` GEMV/GEMM routines.

use flm_common::{Error, Result};

use super::{
    MXFP4_GROUP_SIZE, MXFP4_WORDS_PER_GROUP, Mxfp4QuantizedMat, checked_dim_mul, e8m0_to_f32,
    f32_to_e2m1, f32_to_e8m0_scale,
};
use crate::format::{BYTES_PER_U32, NIBBLE_BITS, NIBBLES_PER_U32, unpack_u32_nibbles};

/// Raw `ggml_type` discriminant for `GGML_TYPE_MXFP4` (`39`).
pub const GGUF_MXFP4_TYPE_ID: u32 = 39;
/// Packed nibble bytes per 32-element `GGML_TYPE_MXFP4` block (`16` bytes).
pub const GGUF_MXFP4_QS_BYTES: usize = MXFP4_GROUP_SIZE >> 1;
/// Total wire byte size of one `GGML_TYPE_MXFP4` block (`1` E8M0 scale + `16` nibble bytes = `17` bytes).
pub const GGUF_MXFP4_BLOCK_BYTES: usize = 1 + GGUF_MXFP4_QS_BYTES;
/// Exact `ggml` `kvalues_mxfp4` integer lookup table (`2 * E2M1_TABLE`).
pub const GGUF_MXFP4_KVALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
/// Exact shifted `Affine8` codes (`kvalues_mxfp4 + 12`) for bit-exact `Affine8` (`group_size = 32`) conversion.
pub const GGUF_MXFP4_AFFINE8_CODES: [u8; 16] =
    [12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0];
/// Bias multiplier (`-12.0 * ggml_e8m0_to_fp32_half(e)`) paired with [`GGUF_MXFP4_AFFINE8_CODES`].
pub const GGUF_MXFP4_AFFINE8_BIAS_UNITS: f32 = -12.0;

const NIBBLE_MASK_U8: u8 = 0x0F;
const NIBBLE_SHIFT_U8: u8 = 4;
const E8M0_SUBNORMAL_BASE_BITS: u32 = 0x0020_0000;
const E8M0_SUBNORMAL_THRESHOLD: u8 = 2;
const F32_EXP_SHIFT: u32 = 23;
const MXFP4_QMM_TOK_TILE: usize = 4;
const MXFP4_QMM_ROW_TILE: usize = 16;
#[cfg(not(target_arch = "wasm32"))]
const MIN_PARALLEL_MXFP4_ROWS: usize = 64;
#[cfg(not(target_arch = "wasm32"))]
const MXFP4_PARALLEL_CHUNKS_PER_THREAD: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const MXFP4_PARALLEL_ROW_ALIGN: usize = 16;

#[derive(Clone, Copy)]
struct Mxfp4MatView<'a> {
    w_q: &'a [u32],
    scales_e8m0: &'a [u8],
    out_features: usize,
    in_features: usize,
    words_per_row: usize,
    groups_per_row: usize,
}

#[derive(Clone, Copy)]
struct GgufMxfp4RawView<'a> {
    raw: &'a [u8],
    out_features: usize,
    in_features: usize,
    row_bytes: usize,
}

/// Decode a 4-bit `E2M1` nibble into its exact `ggml` doubled integer code (`kvalues_mxfp4`).
#[inline]
#[must_use]
pub const fn gguf_mxfp4_kvalue(nibble: u8) -> i8 {
    match nibble & NIBBLE_MASK_U8 {
        0 | 8 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 => 8,
        7 => 12,
        9 => -1,
        10 => -2,
        11 => -3,
        12 => -4,
        13 => -6,
        14 => -8,
        _ => -12,
    }
}

/// Map a 4-bit `E2M1` nibble directly to its bit-exact shifted `Affine8` code (`kvalues_mxfp4 + 12`).
#[inline]
#[must_use]
pub const fn gguf_mxfp4_nibble_to_affine8_code(nibble: u8) -> u8 {
    match nibble & NIBBLE_MASK_U8 {
        0 | 8 => 12,
        1 => 13,
        2 => 14,
        3 => 15,
        4 => 16,
        5 => 18,
        6 => 20,
        7 => 24,
        9 => 11,
        10 => 10,
        11 => 9,
        12 => 8,
        13 => 6,
        14 => 4,
        _ => 0,
    }
}

#[inline]
const fn decode_e2m1_const(nibble: u8) -> f32 {
    match nibble & NIBBLE_MASK_U8 {
        0 | 8 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        7 => 6.0,
        9 => -0.5,
        10 => -1.0,
        11 => -1.5,
        12 => -2.0,
        13 => -3.0,
        14 => -4.0,
        _ => -6.0,
    }
}

/// Decode an 8-bit `E8M0` scale byte into `0.5 * 2^(e - 127)` matching `ggml`'s
/// `GGML_E8M0_TO_FP32_HALF(x)`.
///
/// Multiplied by [`gguf_mxfp4_kvalue`] (`2 * E2M1`), recovers exact `2^(e - 127) * E2M1` for
/// every `e in 0..=254`, including subnormals `e == 0` (`2^-128`) and `e == 1` (`2^-127`).
#[inline]
#[must_use]
pub const fn ggml_e8m0_to_fp32_half(byte: u8) -> f32 {
    let bits = if byte < E8M0_SUBNORMAL_THRESHOLD {
        E8M0_SUBNORMAL_BASE_BITS << (byte as u32)
    } else {
        ((byte - 1) as u32) << F32_EXP_SHIFT
    };
    f32::from_bits(bits)
}

/// Dequantize one 17-byte `GGML_TYPE_MXFP4` (`39`) block into `32` `f32` values using `ggml`'s
/// split-half nibble layout (`qs[j] & 0x0F -> out[j]`, `qs[j] >> 4 -> out[j + 16]`).
#[inline]
pub fn dequant_gguf_mxfp4_block(
    src: &[u8; GGUF_MXFP4_BLOCK_BYTES],
    out: &mut [f32; MXFP4_GROUP_SIZE],
) {
    let [e_byte, qs @ ..] = src;
    let d = ggml_e8m0_to_fp32_half(*e_byte);
    let (out_lo, out_hi) = out.split_at_mut(GGUF_MXFP4_QS_BYTES);
    for ((&packed, dst_lo), dst_hi) in qs.iter().zip(out_lo.iter_mut()).zip(out_hi.iter_mut()) {
        *dst_lo = f32::from(gguf_mxfp4_kvalue(packed)) * d;
        *dst_hi = f32::from(gguf_mxfp4_kvalue(packed >> NIBBLE_SHIFT_U8)) * d;
    }
}

/// Quantize `32` `f32` values into one 17-byte `GGML_TYPE_MXFP4` (`39`) wire block using
/// `ggml`'s split-half nibble layout.
#[inline]
#[must_use]
pub fn quantize_gguf_mxfp4_block(src: &[f32; MXFP4_GROUP_SIZE]) -> [u8; GGUF_MXFP4_BLOCK_BYTES] {
    let mut max_abs = 0.0_f32;
    for &v in src {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let e8m0 = f32_to_e8m0_scale(max_abs);
    let inv_scale = 1.0_f32 / e8m0_to_f32(e8m0);
    let mut out = [0_u8; GGUF_MXFP4_BLOCK_BYTES];
    let [e_slot, qs_dst @ ..] = &mut out;
    *e_slot = e8m0;
    let (src_lo, src_hi) = src.split_at(GGUF_MXFP4_QS_BYTES);
    for ((dst, &v_lo), &v_hi) in qs_dst.iter_mut().zip(src_lo.iter()).zip(src_hi.iter()) {
        let lo = f32_to_e2m1(v_lo * inv_scale) & NIBBLE_MASK_U8;
        let hi = f32_to_e2m1(v_hi * inv_scale) & NIBBLE_MASK_U8;
        *dst = lo | (hi << NIBBLE_SHIFT_U8);
    }
    out
}

/// Dequantize a contiguous raw `GGML_TYPE_MXFP4` (`39`) byte slice into `out`.
///
/// # Errors
/// Returns [`Error::Quant`] if `out.len()` is not a multiple of `32` or `raw.len()` mismatches.
pub fn dequant_gguf_mxfp4(raw: &[u8], out: &mut [f32]) -> Result<()> {
    if !out.len().is_multiple_of(MXFP4_GROUP_SIZE) {
        return Err(Error::Quant(format!(
            "dequant_gguf_mxfp4: out len {} not a multiple of {MXFP4_GROUP_SIZE}",
            out.len()
        )));
    }
    let n_blocks = out.len() >> 5;
    let expected_bytes = checked_dim_mul(n_blocks, GGUF_MXFP4_BLOCK_BYTES, "dequant_gguf_mxfp4")?;
    if raw.len() != expected_bytes {
        return Err(Error::Quant(format!(
            "dequant_gguf_mxfp4: raw len {} != expected {expected_bytes}",
            raw.len()
        )));
    }
    let (raw_blocks, _) = raw.as_chunks::<GGUF_MXFP4_BLOCK_BYTES>();
    let (out_blocks, _) = out.as_chunks_mut::<MXFP4_GROUP_SIZE>();
    for (src_blk, dst_blk) in raw_blocks.iter().zip(out_blocks.iter_mut()) {
        dequant_gguf_mxfp4_block(src_blk, dst_blk);
    }
    Ok(())
}

#[inline]
fn repack_gguf_mxfp4_qs_to_words(qs: &[u8; GGUF_MXFP4_QS_BYTES]) -> [u32; MXFP4_WORDS_PER_GROUP] {
    let (lo_half, hi_half) = qs.split_at(NIBBLES_PER_U32);
    let mut w0 = 0_u32;
    let mut w2 = 0_u32;
    for (j, &byte) in lo_half.iter().enumerate() {
        let shift = j * NIBBLE_BITS;
        w0 |= u32::from(byte & NIBBLE_MASK_U8) << shift;
        w2 |= u32::from(byte >> NIBBLE_SHIFT_U8) << shift;
    }
    let mut w1 = 0_u32;
    let mut w3 = 0_u32;
    for (j, &byte) in hi_half.iter().enumerate() {
        let shift = j * NIBBLE_BITS;
        w1 |= u32::from(byte & NIBBLE_MASK_U8) << shift;
        w3 |= u32::from(byte >> NIBBLE_SHIFT_U8) << shift;
    }
    [w0, w1, w2, w3]
}

fn validate_gguf_mxfp4_raw(
    raw: &[u8],
    out_features: usize,
    in_features: usize,
    fn_name: &str,
) -> Result<(usize, usize)> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
        return Err(Error::Quant(format!(
            "{fn_name}: invalid shape [{out_features}, {in_features}] (in_features must be a non-zero multiple of {MXFP4_GROUP_SIZE})"
        )));
    }
    let groups_per_row = in_features >> 5;
    let total_groups = checked_dim_mul(out_features, groups_per_row, fn_name)?;
    let expected_bytes = checked_dim_mul(total_groups, GGUF_MXFP4_BLOCK_BYTES, fn_name)?;
    if raw.len() != expected_bytes {
        return Err(Error::Quant(format!(
            "{fn_name}: raw len {} != expected {expected_bytes}",
            raw.len()
        )));
    }
    Ok((groups_per_row, total_groups))
}

/// Stream-repack raw `GGML_TYPE_MXFP4` (`39`) bytes `[out_features, in_features]` directly into
/// caller-owned `dst_w_q` (`u32` words) and `dst_scales_e8m0` (`u8` bytes) with zero intermediate
/// allocations.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid or any slice length mismatches.
pub fn repack_gguf_mxfp4_into_slices(
    raw: &[u8],
    out_features: usize,
    in_features: usize,
    dst_w_q: &mut [u32],
    dst_scales_e8m0: &mut [u8],
) -> Result<()> {
    let (_, total_groups) = validate_gguf_mxfp4_raw(
        raw,
        out_features,
        in_features,
        "repack_gguf_mxfp4_into_slices",
    )?;
    let total_words = checked_dim_mul(
        total_groups,
        MXFP4_WORDS_PER_GROUP,
        "repack_gguf_mxfp4_into_slices",
    )?;
    if dst_w_q.len() != total_words || dst_scales_e8m0.len() != total_groups {
        return Err(Error::Quant(format!(
            "repack_gguf_mxfp4_into_slices: dst lengths ({}, {}) != expected ({total_words}, {total_groups})",
            dst_w_q.len(),
            dst_scales_e8m0.len()
        )));
    }
    let (raw_blocks, _) = raw.as_chunks::<GGUF_MXFP4_BLOCK_BYTES>();
    let (wq_groups, _) = dst_w_q.as_chunks_mut::<MXFP4_WORDS_PER_GROUP>();
    for ((src_blk, dst_words), dst_scale) in raw_blocks
        .iter()
        .zip(wq_groups.iter_mut())
        .zip(dst_scales_e8m0.iter_mut())
    {
        let [e_byte, qs @ ..] = src_blk;
        *dst_scale = *e_byte;
        *dst_words = repack_gguf_mxfp4_qs_to_words(qs);
    }
    Ok(())
}

/// Stream-repack raw `GGML_TYPE_MXFP4` (`39`) bytes directly into little-endian byte slices for
/// `SlotPool` expert streaming with zero intermediate `Vec` allocations.
///
/// `dst_scale_bytes` must have length `total_groups.next_multiple_of(4)` (any trailing alignment
/// padding bytes beyond `total_groups` are zeroed).
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid or destination slice lengths mismatch.
pub fn repack_gguf_mxfp4_into_slot_bytes(
    raw: &[u8],
    out_features: usize,
    in_features: usize,
    dst_w_bytes: &mut [u8],
    dst_scale_bytes: &mut [u8],
) -> Result<()> {
    const GROUP_W_BYTES: usize = MXFP4_WORDS_PER_GROUP * BYTES_PER_U32;
    let (_, total_groups) = validate_gguf_mxfp4_raw(
        raw,
        out_features,
        in_features,
        "repack_gguf_mxfp4_into_slot_bytes",
    )?;
    let expected_weight_bytes = checked_dim_mul(
        total_groups,
        GROUP_W_BYTES,
        "repack_gguf_mxfp4_into_slot_bytes",
    )?;
    let expected_scale_bytes = total_groups.next_multiple_of(BYTES_PER_U32);
    if dst_w_bytes.len() != expected_weight_bytes || dst_scale_bytes.len() != expected_scale_bytes {
        return Err(Error::Quant(format!(
            "repack_gguf_mxfp4_into_slot_bytes: dst byte lengths ({}, {}) != expected ({expected_weight_bytes}, {expected_scale_bytes})",
            dst_w_bytes.len(),
            dst_scale_bytes.len()
        )));
    }
    let (s_active, s_pad) = dst_scale_bytes.split_at_mut(total_groups);
    let (raw_blocks, _) = raw.as_chunks::<GGUF_MXFP4_BLOCK_BYTES>();
    let (w_chunks, _) = dst_w_bytes.as_chunks_mut::<GROUP_W_BYTES>();
    for ((src_blk, dst_w_grp), dst_s) in raw_blocks
        .iter()
        .zip(w_chunks.iter_mut())
        .zip(s_active.iter_mut())
    {
        let [e_byte, qs @ ..] = src_blk;
        *dst_s = *e_byte;
        let [w0, w1, w2, w3] = repack_gguf_mxfp4_qs_to_words(qs);
        let packed: [[u8; BYTES_PER_U32]; MXFP4_WORDS_PER_GROUP] = [
            w0.to_le_bytes(),
            w1.to_le_bytes(),
            w2.to_le_bytes(),
            w3.to_le_bytes(),
        ];
        *dst_w_grp = bytemuck::cast(packed);
    }
    s_pad.fill(0);
    Ok(())
}

/// Pack raw `E8M0` scale bytes into 4-byte-aligned little-endian `u32` words (zero-padded tail)
/// directly into `dst_scales_u32` with zero heap allocation.
///
/// # Errors
/// Returns [`Error::Quant`] if `dst_scales_u32.len() != scales_e8m0.len().div_ceil(4)`.
pub fn pack_e8m0_scales_zero_padded_into(
    scales_e8m0: &[u8],
    dst_scales_u32: &mut [u32],
) -> Result<()> {
    let expected = scales_e8m0.len().div_ceil(BYTES_PER_U32);
    if dst_scales_u32.len() != expected {
        return Err(Error::Quant(format!(
            "pack_e8m0_scales_zero_padded_into: dst len {} != expected {expected}",
            dst_scales_u32.len()
        )));
    }
    for (slot, chunk) in dst_scales_u32
        .iter_mut()
        .zip(scales_e8m0.chunks(BYTES_PER_U32))
    {
        let mut bytes = [0_u8; BYTES_PER_U32];
        for (dst, &src) in bytes.iter_mut().zip(chunk) {
            *dst = src;
        }
        *slot = u32::from_le_bytes(bytes);
    }
    Ok(())
}

/// Stream-repack raw `GGML_TYPE_MXFP4` (`39`) bytes directly into GPU-ready `dst_w_q` (`u32`) and
/// 4-byte-packed `dst_scales_u32` (`u32`, zero-padded tail) in one pass with zero temporary
/// allocations.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are invalid or destination slice lengths mismatch.
pub fn repack_gguf_mxfp4_into_packed_u32(
    raw: &[u8],
    out_features: usize,
    in_features: usize,
    dst_w_q: &mut [u32],
    dst_scales_u32: &mut [u32],
) -> Result<()> {
    let (_, total_groups) = validate_gguf_mxfp4_raw(
        raw,
        out_features,
        in_features,
        "repack_gguf_mxfp4_into_packed_u32",
    )?;
    let total_words = checked_dim_mul(
        total_groups,
        MXFP4_WORDS_PER_GROUP,
        "repack_gguf_mxfp4_into_packed_u32",
    )?;
    let total_scale_words = total_groups.div_ceil(BYTES_PER_U32);
    if dst_w_q.len() != total_words || dst_scales_u32.len() != total_scale_words {
        return Err(Error::Quant(format!(
            "repack_gguf_mxfp4_into_packed_u32: dst lengths ({}, {}) != expected ({total_words}, {total_scale_words})",
            dst_w_q.len(),
            dst_scales_u32.len()
        )));
    }
    let (raw_blocks, _) = raw.as_chunks::<GGUF_MXFP4_BLOCK_BYTES>();
    let (wq_groups, _) = dst_w_q.as_chunks_mut::<MXFP4_WORDS_PER_GROUP>();
    for (s_slot, (blk_chunk, wq_chunk)) in dst_scales_u32.iter_mut().zip(
        raw_blocks
            .chunks(BYTES_PER_U32)
            .zip(wq_groups.chunks_mut(BYTES_PER_U32)),
    ) {
        let mut s_bytes = [0_u8; BYTES_PER_U32];
        for ((src_blk, dst_words), s_byte) in blk_chunk
            .iter()
            .zip(wq_chunk.iter_mut())
            .zip(s_bytes.iter_mut())
        {
            let [e_byte, qs @ ..] = src_blk;
            *s_byte = *e_byte;
            *dst_words = repack_gguf_mxfp4_qs_to_words(qs);
        }
        *s_slot = u32::from_le_bytes(s_bytes);
    }
    Ok(())
}

/// Convert raw `GGML_TYPE_MXFP4` (`39`) tensor bytes `[out_features, in_features]` into an
/// [`Mxfp4QuantizedMat`], reordering each block's split-half nibbles into sequential `u32` words.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions are zero, not divisible by `32`, or `raw.len()` mismatches.
pub fn gguf_mxfp4_to_quantized_mat(
    raw: &[u8],
    out_features: usize,
    in_features: usize,
) -> Result<Mxfp4QuantizedMat> {
    let (_, total_groups) = validate_gguf_mxfp4_raw(
        raw,
        out_features,
        in_features,
        "gguf_mxfp4_to_quantized_mat",
    )?;
    let total_words = checked_dim_mul(
        total_groups,
        MXFP4_WORDS_PER_GROUP,
        "gguf_mxfp4_to_quantized_mat",
    )?;
    let mut w_q = vec![0_u32; total_words];
    let mut scales_e8m0 = vec![0_u8; total_groups];
    repack_gguf_mxfp4_into_slices(raw, out_features, in_features, &mut w_q, &mut scales_e8m0)?;
    Ok(Mxfp4QuantizedMat {
        w_q,
        scales_e8m0,
        out_features,
        in_features,
    })
}

#[inline]
const fn unpack_e2m1_word_f32x8(word: u32) -> wide::f32x8 {
    let [c0, c1, c2, c3, c4, c5, c6, c7] = unpack_u32_nibbles(word);
    wide::f32x8::new([
        decode_e2m1_const(c0),
        decode_e2m1_const(c1),
        decode_e2m1_const(c2),
        decode_e2m1_const(c3),
        decode_e2m1_const(c4),
        decode_e2m1_const(c5),
        decode_e2m1_const(c6),
        decode_e2m1_const(c7),
    ])
}

#[inline]
fn mxfp4_group_dot_simd(
    [w0, w1, w2, w3]: [u32; MXFP4_WORDS_PER_GROUP],
    x_group: &[f32; MXFP4_GROUP_SIZE],
) -> f32 {
    let [x0, x1, x2, x3]: [[f32; NIBBLES_PER_U32]; MXFP4_WORDS_PER_GROUP] =
        bytemuck::cast(*x_group);
    let d0 = unpack_e2m1_word_f32x8(w0) * wide::f32x8::new(x0);
    let d1 = unpack_e2m1_word_f32x8(w1) * wide::f32x8::new(x1);
    let d2 = unpack_e2m1_word_f32x8(w2) * wide::f32x8::new(x2);
    let d3 = unpack_e2m1_word_f32x8(w3) * wide::f32x8::new(x3);
    ((d0 + d1) + (d2 + d3)).reduce_add()
}

#[inline]
fn mxfp4_group_accum_simd_x4(
    [w0, w1, w2, w3]: [u32; MXFP4_WORDS_PER_GROUP],
    e8m0: u8,
    xs: [&[f32; MXFP4_GROUP_SIZE]; MXFP4_QMM_TOK_TILE],
    sums: &mut [f32; MXFP4_QMM_TOK_TILE],
) {
    let q0 = unpack_e2m1_word_f32x8(w0);
    let q1 = unpack_e2m1_word_f32x8(w1);
    let q2 = unpack_e2m1_word_f32x8(w2);
    let q3 = unpack_e2m1_word_f32x8(w3);
    let scale = e8m0_to_f32(e8m0);
    for (dst, &xg) in sums.iter_mut().zip(xs.iter()) {
        let [a0, a1, a2, a3]: [[f32; NIBBLES_PER_U32]; MXFP4_WORDS_PER_GROUP] = bytemuck::cast(*xg);
        let dot = ((q0 * wide::f32x8::new(a0) + q1 * wide::f32x8::new(a1))
            + (q2 * wide::f32x8::new(a2) + q3 * wide::f32x8::new(a3)))
        .reduce_add();
        *dst += scale * dot;
    }
}

#[inline]
fn qmv_mxfp4_row_simd(row_wq: &[u32], row_scales: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let groups = row_scales
        .iter()
        .zip(row_wq.as_chunks::<MXFP4_WORDS_PER_GROUP>().0.iter())
        .zip(x.as_chunks::<MXFP4_GROUP_SIZE>().0.iter());
    for ((&e8m0, &words), x_group) in groups {
        sum += e8m0_to_f32(e8m0) * mxfp4_group_dot_simd(words, x_group);
    }
    sum
}

#[inline]
fn qmv_gguf_mxfp4_row_simd(raw_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    let (raw_blocks, _) = raw_row.as_chunks::<GGUF_MXFP4_BLOCK_BYTES>();
    let (x_groups, _) = x.as_chunks::<MXFP4_GROUP_SIZE>();
    for (blk, x_group) in raw_blocks.iter().zip(x_groups.iter()) {
        let [e_byte, qs @ ..] = blk;
        let words = repack_gguf_mxfp4_qs_to_words(qs);
        sum += e8m0_to_f32(*e_byte) * mxfp4_group_dot_simd(words, x_group);
    }
    sum
}

#[inline]
fn qmv_mxfp4_row_simd_x4(
    row_wq: &[u32],
    row_scales: &[u8],
    x_rows: [&[f32]; MXFP4_QMM_TOK_TILE],
) -> [f32; MXFP4_QMM_TOK_TILE] {
    let [x0, x1, x2, x3] = x_rows;
    let mut sums = [0.0_f32; MXFP4_QMM_TOK_TILE];
    let (xg0s, _) = x0.as_chunks::<MXFP4_GROUP_SIZE>();
    let (xg1s, _) = x1.as_chunks::<MXFP4_GROUP_SIZE>();
    let (xg2s, _) = x2.as_chunks::<MXFP4_GROUP_SIZE>();
    let (xg3s, _) = x3.as_chunks::<MXFP4_GROUP_SIZE>();
    let (w_groups, _) = row_wq.as_chunks::<MXFP4_WORDS_PER_GROUP>();
    for (((((&e8m0, &words), g0), g1), g2), g3) in row_scales
        .iter()
        .zip(w_groups.iter())
        .zip(xg0s.iter())
        .zip(xg1s.iter())
        .zip(xg2s.iter())
        .zip(xg3s.iter())
    {
        mxfp4_group_accum_simd_x4(words, e8m0, [g0, g1, g2, g3], &mut sums);
    }
    sums
}

#[inline]
fn qmv_gguf_mxfp4_row_simd_x4(
    raw_row: &[u8],
    x_rows: [&[f32]; MXFP4_QMM_TOK_TILE],
) -> [f32; MXFP4_QMM_TOK_TILE] {
    let [x0, x1, x2, x3] = x_rows;
    let mut sums = [0.0_f32; MXFP4_QMM_TOK_TILE];
    let (xg0s, _) = x0.as_chunks::<MXFP4_GROUP_SIZE>();
    let (xg1s, _) = x1.as_chunks::<MXFP4_GROUP_SIZE>();
    let (xg2s, _) = x2.as_chunks::<MXFP4_GROUP_SIZE>();
    let (xg3s, _) = x3.as_chunks::<MXFP4_GROUP_SIZE>();
    let (raw_blocks, _) = raw_row.as_chunks::<GGUF_MXFP4_BLOCK_BYTES>();
    for ((((blk, g0), g1), g2), g3) in raw_blocks
        .iter()
        .zip(xg0s.iter())
        .zip(xg1s.iter())
        .zip(xg2s.iter())
        .zip(xg3s.iter())
    {
        let [e_byte, qs @ ..] = blk;
        let words = repack_gguf_mxfp4_qs_to_words(qs);
        mxfp4_group_accum_simd_x4(words, *e_byte, [g0, g1, g2, g3], &mut sums);
    }
    sums
}

fn validate_mxfp4_mat<'a>(
    w_q: &'a [u32],
    scales_e8m0: &'a [u8],
    out_features: usize,
    in_features: usize,
    fn_name: &str,
) -> Result<Mxfp4MatView<'a>> {
    if in_features == 0 || !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
        return Err(Error::Quant(format!(
            "{fn_name}: in_features ({in_features}) must be a non-zero multiple of {MXFP4_GROUP_SIZE}"
        )));
    }
    let groups_per_row = in_features >> 5;
    let words_per_row = in_features >> 3;
    let expected_wq = checked_dim_mul(out_features, words_per_row, fn_name)?;
    let expected_scales = checked_dim_mul(out_features, groups_per_row, fn_name)?;
    if w_q.len() != expected_wq || scales_e8m0.len() != expected_scales {
        return Err(Error::Quant(format!("{fn_name}: buffer length mismatch")));
    }
    Ok(Mxfp4MatView {
        w_q,
        scales_e8m0,
        out_features,
        in_features,
        words_per_row,
        groups_per_row,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn should_parallelize_mxfp4(out_features: usize, words_per_row: usize, num_tokens: usize) -> bool {
    out_features >= MIN_PARALLEL_MXFP4_ROWS
        && out_features
            .saturating_mul(words_per_row)
            .saturating_mul(num_tokens.max(1))
            >= crate::matmul::MIN_PARALLEL_WORDS
        && flm_common::parallelism::active_parallel_scopes() == 0
        && flm_common::parallelism::CpuThreadPool::global_num_threads() > 1
}

#[cfg(not(target_arch = "wasm32"))]
fn mxfp4_parallel_chunk_rows(out_features: usize) -> usize {
    let threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
    let target_chunks = threads
        .saturating_mul(MXFP4_PARALLEL_CHUNKS_PER_THREAD)
        .max(1);
    out_features
        .div_ceil(target_chunks)
        .next_multiple_of(MXFP4_PARALLEL_ROW_ALIGN)
        .max(MXFP4_PARALLEL_ROW_ALIGN)
}

fn eval_mxfp4_rows_slice(
    mat: &Mxfp4MatView<'_>,
    x: &[f32],
    row_offset: usize,
    y_chunk: &mut [f32],
) {
    let wpr = mat.words_per_row;
    let gpr = mat.groups_per_row;
    for (local_r, y_slot) in y_chunk.iter_mut().enumerate() {
        let r = row_offset + local_r;
        if let (Some(row_wq), Some(row_scales)) = (
            mat.w_q.get(r * wpr..(r + 1) * wpr),
            mat.scales_e8m0.get(r * gpr..(r + 1) * gpr),
        ) {
            *y_slot = qmv_mxfp4_row_simd(row_wq, row_scales, x);
        }
    }
}

fn eval_mxfp4_qmm_tok4(
    mat: &Mxfp4MatView<'_>,
    x_rows: [&[f32]; MXFP4_QMM_TOK_TILE],
    tok_base: usize,
    block: &mut flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
) {
    let col_start = block.col_start();
    let cols = block.cols();
    let wpr = mat.words_per_row;
    let gpr = mat.groups_per_row;
    let mut local_base = 0usize;
    while local_base < cols {
        let tile_cols = (cols - local_base).min(MXFP4_QMM_ROW_TILE);
        let mut tile_buf = [[0.0_f32; MXFP4_QMM_ROW_TILE]; MXFP4_QMM_TOK_TILE];
        for offset in 0..tile_cols {
            let r = col_start + local_base + offset;
            if let (Some(row_wq), Some(row_scales)) = (
                mat.w_q.get(r * wpr..(r + 1) * wpr),
                mat.scales_e8m0.get(r * gpr..(r + 1) * gpr),
            ) {
                let vals = qmv_mxfp4_row_simd_x4(row_wq, row_scales, x_rows);
                for (t_slot, &v) in tile_buf.iter_mut().zip(vals.iter()) {
                    if let Some(cell) = t_slot.get_mut(offset) {
                        *cell = v;
                    }
                }
            }
        }
        for (t_off, t_row) in tile_buf.iter().enumerate() {
            if let (Some(dst_row), Some(src_slice)) =
                (block.row_mut(tok_base + t_off), t_row.get(..tile_cols))
                && let Some(dst_slice) = dst_row.get_mut(local_base..local_base + tile_cols)
            {
                dst_slice.copy_from_slice(src_slice);
            }
        }
        local_base += tile_cols;
    }
}

fn eval_mxfp4_qmm_block(
    mat: &Mxfp4MatView<'_>,
    x: &[f32],
    num_tokens: usize,
    mut block: flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
) {
    let col_start = block.col_start();
    let in_f = mat.in_features;
    let mut tok = 0usize;
    while tok + MXFP4_QMM_TOK_TILE <= num_tokens {
        if let (Some(x0), Some(x1), Some(x2), Some(x3)) = (
            x.get(tok * in_f..(tok + 1) * in_f),
            x.get((tok + 1) * in_f..(tok + 2) * in_f),
            x.get((tok + 2) * in_f..(tok + 3) * in_f),
            x.get((tok + 3) * in_f..(tok + 4) * in_f),
        ) {
            eval_mxfp4_qmm_tok4(mat, [x0, x1, x2, x3], tok, &mut block);
        }
        tok += MXFP4_QMM_TOK_TILE;
    }
    while tok < num_tokens {
        if let (Some(x_tok), Some(y_chunk)) =
            (x.get(tok * in_f..(tok + 1) * in_f), block.row_mut(tok))
        {
            eval_mxfp4_rows_slice(mat, x_tok, col_start, y_chunk);
        }
        tok += 1;
    }
}

/// Canonical parallel SIMD CPU matrix-vector multiplication (`y = W * x`) for `MXFP4` weights.
///
/// # Errors
/// Returns [`Error::Quant`] if slice dimensions do not match `out_features` and `in_features`.
pub fn qmv_mxfp4(
    w_q: &[u32],
    scales_e8m0: &[u8],
    x: &[f32],
    out_features: usize,
    in_features: usize,
    y: &mut [f32],
) -> Result<()> {
    let mat = validate_mxfp4_mat(w_q, scales_e8m0, out_features, in_features, "qmv_mxfp4")?;
    if x.len() != in_features || y.len() != out_features {
        return Err(Error::Quant("qmv_mxfp4: buffer length mismatch".to_owned()));
    }
    if out_features == 0 {
        return Ok(());
    }
    #[cfg(not(target_arch = "wasm32"))]
    if should_parallelize_mxfp4(out_features, mat.words_per_row, 1) {
        let chunk_rows = mxfp4_parallel_chunk_rows(out_features);
        if out_features > chunk_rows {
            flm_common::parallel_scoped::scoped_chunks_mut(y, chunk_rows, |chunk_idx, y_chunk| {
                let _worker_guard = crate::matmul::enter_matmul_worker();
                eval_mxfp4_rows_slice(&mat, x, chunk_idx * chunk_rows, y_chunk);
            });
            return Ok(());
        }
    }
    eval_mxfp4_rows_slice(&mat, x, 0, y);
    Ok(())
}

/// Parallel SIMD batched matrix-matrix multiplication (`Y = X @ W^T`) for `MXFP4` weights.
///
/// Reuses each unpacked 32-element `E2M1` group across 4 token rows in L1 cache and parallelizes
/// across output row blocks on multi-core hosts.
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or buffer lengths are invalid or undersized.
pub fn qmm_mxfp4(
    w_q: &[u32],
    scales_e8m0: &[u8],
    x: &[f32],
    out_features: usize,
    in_features: usize,
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    let mat = validate_mxfp4_mat(w_q, scales_e8m0, out_features, in_features, "qmm_mxfp4")?;
    let expected_x = checked_dim_mul(num_tokens, in_features, "qmm_mxfp4")?;
    let expected_y = checked_dim_mul(num_tokens, out_features, "qmm_mxfp4")?;
    if x.len() < expected_x || y.len() < expected_y {
        return Err(Error::Quant("qmm_mxfp4: buffer length mismatch".to_owned()));
    }
    if num_tokens == 0 || out_features == 0 {
        return Ok(());
    }
    if num_tokens == 1 {
        let (Some(x_one), Some(y_one)) = (x.get(..in_features), y.get_mut(..out_features)) else {
            return Err(Error::Quant(
                "qmm_mxfp4: single-token slice error".to_owned(),
            ));
        };
        return qmv_mxfp4(w_q, scales_e8m0, x_one, out_features, in_features, y_one);
    }
    let (Some(x_active), Some(y_active)) = (x.get(..expected_x), y.get_mut(..expected_y)) else {
        return Err(Error::Quant("qmm_mxfp4: slice bounds error".to_owned()));
    };
    #[cfg(not(target_arch = "wasm32"))]
    if should_parallelize_mxfp4(out_features, mat.words_per_row, num_tokens) {
        let block_cols = mxfp4_parallel_chunk_rows(out_features);
        if out_features > block_cols {
            flm_common::parallel_scoped::scoped_column_blocks_mut(
                flm_common::parallel_scoped::ColumnSplit {
                    data: y_active,
                    row_len: out_features,
                    block_cols,
                    block_rows: flm_common::parallel_scoped::ColumnSplit::<f32>::ALL_ROWS,
                },
                |_block_idx, block| {
                    let _worker_guard = crate::matmul::enter_matmul_worker();
                    eval_mxfp4_qmm_block(&mat, x_active, num_tokens, block);
                },
            );
            return Ok(());
        }
    }
    let whole = flm_common::parallel_scoped::ColumnBlockMut::whole(y_active, mat.out_features);
    eval_mxfp4_qmm_block(&mat, x_active, num_tokens, whole);
    Ok(())
}

fn validate_gguf_mxfp4_view<'a>(
    raw: &'a [u8],
    out_features: usize,
    in_features: usize,
    fn_name: &str,
) -> Result<GgufMxfp4RawView<'a>> {
    if in_features == 0 || !in_features.is_multiple_of(MXFP4_GROUP_SIZE) {
        return Err(Error::Quant(format!(
            "{fn_name}: in_features ({in_features}) must be a non-zero multiple of {MXFP4_GROUP_SIZE}"
        )));
    }
    let groups_per_row = in_features >> 5;
    let row_bytes = checked_dim_mul(groups_per_row, GGUF_MXFP4_BLOCK_BYTES, fn_name)?;
    let expected_bytes = checked_dim_mul(out_features, row_bytes, fn_name)?;
    if raw.len() != expected_bytes {
        return Err(Error::Quant(format!(
            "{fn_name}: raw len {} != expected {expected_bytes}",
            raw.len()
        )));
    }
    Ok(GgufMxfp4RawView {
        raw,
        out_features,
        in_features,
        row_bytes,
    })
}

fn eval_gguf_mxfp4_rows_slice(
    mat: &GgufMxfp4RawView<'_>,
    x: &[f32],
    row_offset: usize,
    y_chunk: &mut [f32],
) {
    let rb = mat.row_bytes;
    for (local_r, y_slot) in y_chunk.iter_mut().enumerate() {
        let r = row_offset + local_r;
        if let Some(raw_row) = mat.raw.get(r * rb..(r + 1) * rb) {
            *y_slot = qmv_gguf_mxfp4_row_simd(raw_row, x);
        }
    }
}

fn eval_gguf_mxfp4_qmm_tok4(
    mat: &GgufMxfp4RawView<'_>,
    x_rows: [&[f32]; MXFP4_QMM_TOK_TILE],
    tok_base: usize,
    block: &mut flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
) {
    let col_start = block.col_start();
    let cols = block.cols();
    let rb = mat.row_bytes;
    let mut local_base = 0usize;
    while local_base < cols {
        let tile_cols = (cols - local_base).min(MXFP4_QMM_ROW_TILE);
        let mut tile_buf = [[0.0_f32; MXFP4_QMM_ROW_TILE]; MXFP4_QMM_TOK_TILE];
        for offset in 0..tile_cols {
            let r = col_start + local_base + offset;
            if let Some(raw_row) = mat.raw.get(r * rb..(r + 1) * rb) {
                let vals = qmv_gguf_mxfp4_row_simd_x4(raw_row, x_rows);
                for (t_slot, &v) in tile_buf.iter_mut().zip(vals.iter()) {
                    if let Some(cell) = t_slot.get_mut(offset) {
                        *cell = v;
                    }
                }
            }
        }
        for (t_off, t_row) in tile_buf.iter().enumerate() {
            if let (Some(dst_row), Some(src_slice)) =
                (block.row_mut(tok_base + t_off), t_row.get(..tile_cols))
                && let Some(dst_slice) = dst_row.get_mut(local_base..local_base + tile_cols)
            {
                dst_slice.copy_from_slice(src_slice);
            }
        }
        local_base += tile_cols;
    }
}

fn eval_gguf_mxfp4_qmm_block(
    mat: &GgufMxfp4RawView<'_>,
    x: &[f32],
    num_tokens: usize,
    mut block: flm_common::parallel_scoped::ColumnBlockMut<'_, f32>,
) {
    let col_start = block.col_start();
    let in_f = mat.in_features;
    let mut tok = 0usize;
    while tok + MXFP4_QMM_TOK_TILE <= num_tokens {
        if let (Some(x0), Some(x1), Some(x2), Some(x3)) = (
            x.get(tok * in_f..(tok + 1) * in_f),
            x.get((tok + 1) * in_f..(tok + 2) * in_f),
            x.get((tok + 2) * in_f..(tok + 3) * in_f),
            x.get((tok + 3) * in_f..(tok + 4) * in_f),
        ) {
            eval_gguf_mxfp4_qmm_tok4(mat, [x0, x1, x2, x3], tok, &mut block);
        }
        tok += MXFP4_QMM_TOK_TILE;
    }
    while tok < num_tokens {
        if let (Some(x_tok), Some(y_chunk)) =
            (x.get(tok * in_f..(tok + 1) * in_f), block.row_mut(tok))
        {
            eval_gguf_mxfp4_rows_slice(mat, x_tok, col_start, y_chunk);
        }
        tok += 1;
    }
}

/// Zero-copy parallel SIMD CPU matrix-vector multiplication (`y = W * x`) directly over raw
/// `GGML_TYPE_MXFP4` (`39`) 17-byte blocks without allocating repacked heap buffers (`L203.F(1)`).
///
/// Bit-exact with [`qmv_mxfp4`] over [`gguf_mxfp4_to_quantized_mat`].
///
/// # Errors
/// Returns [`Error::Quant`] if slice dimensions do not match `out_features` and `in_features`.
pub fn qmv_gguf_mxfp4(
    raw: &[u8],
    x: &[f32],
    out_features: usize,
    in_features: usize,
    y: &mut [f32],
) -> Result<()> {
    let mat = validate_gguf_mxfp4_view(raw, out_features, in_features, "qmv_gguf_mxfp4")?;
    if x.len() != in_features || y.len() != out_features {
        return Err(Error::Quant(
            "qmv_gguf_mxfp4: buffer length mismatch".to_owned(),
        ));
    }
    if out_features == 0 {
        return Ok(());
    }
    #[cfg(not(target_arch = "wasm32"))]
    if should_parallelize_mxfp4(out_features, in_features >> 3, 1) {
        let chunk_rows = mxfp4_parallel_chunk_rows(out_features);
        if out_features > chunk_rows {
            flm_common::parallel_scoped::scoped_chunks_mut(y, chunk_rows, |chunk_idx, y_chunk| {
                let _worker_guard = crate::matmul::enter_matmul_worker();
                eval_gguf_mxfp4_rows_slice(&mat, x, chunk_idx * chunk_rows, y_chunk);
            });
            return Ok(());
        }
    }
    eval_gguf_mxfp4_rows_slice(&mat, x, 0, y);
    Ok(())
}

/// Zero-copy parallel SIMD batched matrix-matrix multiplication (`Y = X @ W^T`) directly over raw
/// `GGML_TYPE_MXFP4` (`39`) 17-byte blocks without allocating repacked heap buffers (`L203.F(1)`).
///
/// Bit-exact with [`qmm_mxfp4`] over [`gguf_mxfp4_to_quantized_mat`].
///
/// # Errors
/// Returns [`Error::Quant`] if dimensions or buffer lengths are invalid or undersized.
pub fn qmm_gguf_mxfp4(
    raw: &[u8],
    x: &[f32],
    out_features: usize,
    in_features: usize,
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    let mat = validate_gguf_mxfp4_view(raw, out_features, in_features, "qmm_gguf_mxfp4")?;
    let expected_x = checked_dim_mul(num_tokens, in_features, "qmm_gguf_mxfp4")?;
    let expected_y = checked_dim_mul(num_tokens, out_features, "qmm_gguf_mxfp4")?;
    if x.len() < expected_x || y.len() < expected_y {
        return Err(Error::Quant(
            "qmm_gguf_mxfp4: buffer length mismatch".to_owned(),
        ));
    }
    if num_tokens == 0 || out_features == 0 {
        return Ok(());
    }
    if num_tokens == 1 {
        let (Some(x_one), Some(y_one)) = (x.get(..in_features), y.get_mut(..out_features)) else {
            return Err(Error::Quant(
                "qmm_gguf_mxfp4: single-token slice error".to_owned(),
            ));
        };
        return qmv_gguf_mxfp4(raw, x_one, out_features, in_features, y_one);
    }
    let (Some(x_active), Some(y_active)) = (x.get(..expected_x), y.get_mut(..expected_y)) else {
        return Err(Error::Quant(
            "qmm_gguf_mxfp4: slice bounds error".to_owned(),
        ));
    };
    #[cfg(not(target_arch = "wasm32"))]
    if should_parallelize_mxfp4(out_features, in_features >> 3, num_tokens) {
        let block_cols = mxfp4_parallel_chunk_rows(out_features);
        if out_features > block_cols {
            flm_common::parallel_scoped::scoped_column_blocks_mut(
                flm_common::parallel_scoped::ColumnSplit {
                    data: y_active,
                    row_len: out_features,
                    block_cols,
                    block_rows: flm_common::parallel_scoped::ColumnSplit::<f32>::ALL_ROWS,
                },
                |_block_idx, block| {
                    let _worker_guard = crate::matmul::enter_matmul_worker();
                    eval_gguf_mxfp4_qmm_block(&mat, x_active, num_tokens, block);
                },
            );
            return Ok(());
        }
    }
    let whole = flm_common::parallel_scoped::ColumnBlockMut::whole(y_active, mat.out_features);
    eval_gguf_mxfp4_qmm_block(&mat, x_active, num_tokens, whole);
    Ok(())
}
