//! `modelopt` (`NVFP4` & `MXFP8`) and unquantized expert/spine tensor decoding and layout
//! conversions for `thinkingmachines/Inkling-2-Mini` `SafeTensors` checkpoints (`Track L202`).
//!
//! Layout transforms match `thinkingmachines/Inkling-2-Mini` / `llama.cpp` `conversion/inkling2.py`:
//! - `w13_weight` rows are interleaved (`0::2` = gate, `1::2` = up) and de-interleaved into
//!   contiguous `[gate_rows, up_rows]`.
//! - `modelopt` `NVFP4` (`U8` interleaved nibbles + `F8_E4M3` per-16 scales + optional `amax` /
//!   `outer_scale_denominator`) repacks losslessly into canonical `GGML_TYPE_NVFP4` (`BlockNvfp4`,
//!   36 bytes per 64 elements with split-half nibbles) whenever `cols % 64 == 0`, or dequantizes
//!   exactly to `F32` when `cols % 16 == 0`.
//! - `modelopt` `MXFP8` (`F8_E4M3` weights + `U8` `UE8M0` per-32 power-of-two scales) dequantizes
//!   lazily per expert to exact finite `F32` with strict NaN/Inf rejection.
//! - Global `k_sconv.static_w` / `v_sconv.static_w` `[sconv, kv_dim]` are flipped along axis 0 and
//!   transposed to `[kv_dim, sconv]`.
//! - `rel_logits_proj.proj` `[d_rel, rel_extent]` is transposed to `[rel_extent, d_rel]`.
//! - `middle_cycle_cross_pass_queries` + `middle_cycle_cross_pass_kv_queries` stack per core layer
//!   as `[q[2*i], kv[2*i], kv[2*i+1], q[2*i+1]]`.

#![forbid(unsafe_code)]

use flm_common::{DType, Error, Result};
use flm_quant::{
    NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, NVFP4_FP4_E2M1_LUT, NVFP4_PACKED_BYTES,
    NVFP4_SUBBLOCK_ELEMS, NVFP4_SUBBLOCK_PACKED_BYTES, NVFP4_SUBBLOCKS_PER_BLOCK,
    NVFP4_UE4M3_NAN_CODE, bf16_bytes_to_f32_slice, f16_bytes_to_f32_slice, fp8_e4m3_to_f32,
    ue4m3_to_f32,
};

use crate::modules::looped_core::kv_f32::{
    ONE_USIZE, ZERO_F32, ZERO_USIZE, checked_mul, shape_err,
};

/// Number of input elements sharing one `UE8M0` scale byte in `modelopt` `MXFP8`.
pub const MXFP8_BLOCK_ELEMS: usize = 32;
/// `UE8M0` exponent byte encoding `NaN` (rejected loudly).
pub const UE8M0_NAN_CODE: u8 = 255;
/// IEEE-754 `f32` bit pattern for `2^-127` (`UE8M0` code `0`).
const UE8M0_EXP0_F32_BITS: u32 = 0x0040_0000;
const F32_EXP_SHIFT: u32 = 23;
const F32_BYTES: usize = size_of::<f32>();
const E4M3_MAG_MASK: u8 = 0x7F;
const E4M3_NAN_MAG: u8 = 0x7F;
const UE4M3_SIGN_MASK: u8 = 0x80;
const NIBBLE_MASK: u8 = 0x0F;
const NIBBLE_SHIFT: u8 = 4;
const TWO_USIZE: usize = 2;
const CROSS_PASS_QUERY_ROWS: usize = 4;

const ERR_UNSUPPORTED_DTYPE: &str = "unsupported Inkling SafeTensors dtype";
const ERR_BYTE_LEN: &str = "Inkling SafeTensors byte length mismatch";
const ERR_NON_FINITE: &str = "Inkling SafeTensors tensor contains non-finite value";
const ERR_NVFP4_SCALE_INVALID: &str = "Inkling SafeTensors NVFP4 scale must be finite nonnegative";
const ERR_MXFP8_NAN_WEIGHT: &str = "Inkling SafeTensors MXFP8 weight contains E4M3 NaN";
const ERR_MXFP8_NAN_SCALE: &str = "Inkling SafeTensors MXFP8 scale contains UE8M0 NaN (255)";
const ERR_SLICE_OOB: &str = "Inkling SafeTensors internal slice out of bounds";

/// Strictly decodes an `8`-bit unsigned `UE8M0` power-of-two scale (`2^(code - 127)`), rejecting
/// `255` (`NaN`).
///
/// # Errors
/// Returns [`Error::Tensor`] if `code == 255`.
#[inline]
pub fn ue8m0_to_f32_strict(code: u8, name: &str) -> Result<f32> {
    if code == UE8M0_NAN_CODE {
        return Err(Error::Tensor(format!("{ERR_MXFP8_NAN_SCALE} in '{name}'")));
    }
    if code == 0 {
        return Ok(f32::from_bits(UE8M0_EXP0_F32_BITS));
    }
    Ok(f32::from_bits(u32::from(code) << F32_EXP_SHIFT))
}

/// Strictly decodes an `8`-bit `OCP FP8 E4M3FN` byte into `f32`, rejecting `0x7F` / `0xFF` (`NaN`).
///
/// # Errors
/// Returns [`Error::Tensor`] if `(code & 0x7F) == 0x7F`.
#[inline]
pub fn e4m3_to_f32_strict(code: u8, name: &str) -> Result<f32> {
    if (code & E4M3_MAG_MASK) == E4M3_NAN_MAG {
        return Err(Error::Tensor(format!(
            "{ERR_MXFP8_NAN_WEIGHT} (0x{code:02x}) in '{name}'"
        )));
    }
    Ok(fp8_e4m3_to_f32(code))
}

/// Validates and decodes an `F32` / `BF16` / `F16` `SafeTensors` byte buffer into `out`.
///
/// # Errors
/// Returns [`Error::Tensor`] on unsupported dtype, byte length mismatch, or non-finite values.
pub fn decode_float_slice_f32(dtype: DType, raw: &[u8], out: &mut [f32], name: &str) -> Result<()> {
    match dtype {
        DType::F32 => {
            let expected = checked_mul(out.len(), F32_BYTES, name)?;
            if raw.len() != expected {
                return Err(Error::Tensor(format!(
                    "{ERR_BYTE_LEN}: '{name}' got {}, expected {expected}",
                    raw.len()
                )));
            }
            let (chunks, rem) = raw.as_chunks::<F32_BYTES>();
            if !rem.is_empty() || chunks.len() != out.len() {
                return Err(Error::Tensor(format!("{ERR_BYTE_LEN}: '{name}'")));
            }
            for (&arr, dst) in chunks.iter().zip(out.iter_mut()) {
                let v = f32::from_le_bytes(arr);
                if !v.is_finite() {
                    return Err(Error::Tensor(format!("{ERR_NON_FINITE} in '{name}': {v}")));
                }
                *dst = v;
            }
            Ok(())
        }
        DType::BF16 => {
            bf16_bytes_to_f32_slice(raw, out)?;
            validate_all_finite(out, name)
        }
        DType::F16 => {
            f16_bytes_to_f32_slice(raw, out)?;
            validate_all_finite(out, name)
        }
        other => Err(Error::Tensor(format!(
            "{ERR_UNSUPPORTED_DTYPE}: '{name}' has {other:?}"
        ))),
    }
}

/// Validates that every element in `values` is finite (`!NaN && !Inf`).
///
/// # Errors
/// Returns [`Error::Tensor`] naming the offending tensor and element index.
pub fn validate_all_finite(values: &[f32], name: &str) -> Result<()> {
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::Tensor(format!(
                "{ERR_NON_FINITE} in '{name}' at index {idx}: {v}"
            )));
        }
    }
    Ok(())
}

/// Maps logical output row `logical_row` (`0..rows`) into its source row index in `w13` or `w2`.
///
/// For `w13` (`deinterleave_w13 == true`), logical rows `[0..rows/2]` are even HF rows (`0::2`,
/// gate) and `[rows/2..rows]` are odd HF rows (`1::2`, up).
#[inline]
const fn source_row_index(logical_row: usize, rows: usize, deinterleave_w13: bool) -> usize {
    if !deinterleave_w13 {
        return logical_row;
    }
    let half = rows.div_euclid(TWO_USIZE);
    if logical_row < half {
        logical_row * TWO_USIZE
    } else {
        (logical_row - half) * TWO_USIZE + ONE_USIZE
    }
}

/// De-interleaves an unquantized `w13` expert byte slice `[2*inter, row_bytes]` into
/// `[gate (0::2), up (1::2)]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `rows` is odd or byte lengths do not match.
pub fn deinterleave_w13_row_bytes(
    raw: &[u8],
    rows: usize,
    row_bytes: usize,
    name: &str,
) -> Result<Vec<u8>> {
    if !rows.is_multiple_of(TWO_USIZE) {
        return Err(shape_err(format!(
            "w13 expert '{name}' row count {rows} must be even"
        )));
    }
    let expected = checked_mul(rows, row_bytes, name)?;
    if raw.len() != expected {
        return Err(Error::Tensor(format!(
            "{ERR_BYTE_LEN}: '{name}' got {}, expected {expected}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(expected);
    for logical_row in ZERO_USIZE..rows {
        let src_row = source_row_index(logical_row, rows, true);
        let start = checked_mul(src_row, row_bytes, name)?;
        let slice = raw
            .get(start..start + row_bytes)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: '{name}' row {src_row}")))?;
        out.extend_from_slice(slice);
    }
    Ok(out)
}

/// Losslessly repacks one `modelopt` `NVFP4` expert into canonical `GGML_TYPE_NVFP4`.
///
/// Converts `U8 [rows, cols/2]` + `F8_E4M3 [rows, cols/16]` into `BlockNvfp4` (`36` bytes per
/// `64` elements with split-half nibbles), de-interleaving `w13` rows when `deinterleave_w13`
/// is `true`.
///
/// # Errors
/// Returns [`Error`] if `cols` is not divisible by `64`, slice lengths mismatch, or any `FP8`
/// micro-scale byte is negative or `NaN`.
pub fn repack_modelopt_nvfp4_expert(
    packed: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    deinterleave_w13: bool,
    name: &str,
) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(NVFP4_BLOCK_ELEMS) {
        return Err(shape_err(format!(
            "NVFP4 native repack '{name}' requires cols ({cols}) divisible by {NVFP4_BLOCK_ELEMS}"
        )));
    }
    if deinterleave_w13 && !rows.is_multiple_of(TWO_USIZE) {
        return Err(shape_err(format!(
            "NVFP4 w13 '{name}' requires even rows, got {rows}"
        )));
    }
    let packed_row_bytes = cols.div_euclid(TWO_USIZE);
    let scale_row_bytes = cols.div_euclid(NVFP4_SUBBLOCK_ELEMS);
    let super_blocks_per_row = cols.div_euclid(NVFP4_BLOCK_ELEMS);
    let expected_packed = checked_mul(rows, packed_row_bytes, name)?;
    let expected_scales = checked_mul(rows, scale_row_bytes, name)?;
    if packed.len() != expected_packed || scales.len() != expected_scales {
        return Err(Error::Tensor(format!(
            "{ERR_BYTE_LEN}: NVFP4 '{name}' packed={} (want {expected_packed}), scales={} (want {expected_scales})",
            packed.len(),
            scales.len()
        )));
    }
    let out_row_bytes = checked_mul(super_blocks_per_row, NVFP4_BLOCK_BYTES, name)?;
    let total_out = checked_mul(rows, out_row_bytes, name)?;
    let mut out = Vec::with_capacity(total_out);

    for logical_row in ZERO_USIZE..rows {
        let src_row = source_row_index(logical_row, rows, deinterleave_w13);
        let p_start = checked_mul(src_row, packed_row_bytes, name)?;
        let s_start = checked_mul(src_row, scale_row_bytes, name)?;
        let p_row = packed
            .get(p_start..p_start + packed_row_bytes)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 packed '{name}'")))?;
        let s_row = scales
            .get(s_start..s_start + scale_row_bytes)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 scales '{name}'")))?;

        for sb_idx in ZERO_USIZE..super_blocks_per_row {
            let s_off = sb_idx * NVFP4_SUBBLOCKS_PER_BLOCK;
            let p_off = sb_idx * NVFP4_PACKED_BYTES;
            let d_slice = s_row
                .get(s_off..s_off + NVFP4_SUBBLOCKS_PER_BLOCK)
                .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 d '{name}'")))?;
            for &scale_byte in d_slice {
                if (scale_byte & UE4M3_SIGN_MASK) != 0 || scale_byte == NVFP4_UE4M3_NAN_CODE {
                    return Err(Error::Tensor(format!(
                        "{ERR_NVFP4_SCALE_INVALID}: '{name}' got 0x{scale_byte:02x}"
                    )));
                }
            }
            out.extend_from_slice(d_slice);

            for sub in ZERO_USIZE..NVFP4_SUBBLOCKS_PER_BLOCK {
                let sub_off = p_off + sub * NVFP4_SUBBLOCK_PACKED_BYTES;
                let hf_sub = p_row
                    .get(sub_off..sub_off + NVFP4_SUBBLOCK_PACKED_BYTES)
                    .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 qs '{name}'")))?;
                let mut nibbles = [0u8; NVFP4_SUBBLOCK_ELEMS];
                for (pair_idx, &byte) in hf_sub.iter().enumerate() {
                    let lo_idx = pair_idx * TWO_USIZE;
                    let hi_idx = lo_idx + ONE_USIZE;
                    if let Some(slot) = nibbles.get_mut(lo_idx) {
                        *slot = byte & NIBBLE_MASK;
                    }
                    if let Some(slot) = nibbles.get_mut(hi_idx) {
                        *slot = (byte >> NIBBLE_SHIFT) & NIBBLE_MASK;
                    }
                }
                for j in ZERO_USIZE..NVFP4_SUBBLOCK_PACKED_BYTES {
                    let lo = nibbles.get(j).copied().ok_or_else(|| {
                        Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 lo nibble"))
                    })?;
                    let hi = nibbles
                        .get(j + NVFP4_SUBBLOCK_PACKED_BYTES)
                        .copied()
                        .ok_or_else(|| {
                            Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 hi nibble"))
                        })?;
                    out.push(lo | (hi << NIBBLE_SHIFT));
                }
            }
        }
    }
    Ok(out)
}

/// Dequantizes one `modelopt` `NVFP4` expert directly into exact `f32` (`cols % 16 == 0`),
/// applying per-16 `F8_E4M3` micro-scales and per-expert `outer_scale`.
///
/// # Errors
/// Returns [`Error`] on invalid alignment, byte length mismatch, invalid `E4M3` scales, or
/// non-finite outputs.
pub fn dequant_modelopt_nvfp4_expert_f32(
    packed: &[u8],
    scales: &[u8],
    outer_scale: f32,
    rows: usize,
    cols: usize,
    deinterleave_w13: bool,
    name: &str,
) -> Result<Vec<f32>> {
    if !outer_scale.is_finite() {
        return Err(Error::Tensor(format!(
            "{ERR_NON_FINITE}: NVFP4 outer_scale for '{name}' = {outer_scale}"
        )));
    }
    if !cols.is_multiple_of(NVFP4_SUBBLOCK_ELEMS) {
        return Err(shape_err(format!(
            "NVFP4 '{name}' requires cols ({cols}) divisible by {NVFP4_SUBBLOCK_ELEMS}"
        )));
    }
    if deinterleave_w13 && !rows.is_multiple_of(TWO_USIZE) {
        return Err(shape_err(format!(
            "NVFP4 w13 '{name}' requires even rows, got {rows}"
        )));
    }
    let packed_row_bytes = cols.div_euclid(TWO_USIZE);
    let scale_row_bytes = cols.div_euclid(NVFP4_SUBBLOCK_ELEMS);
    let expected_packed = checked_mul(rows, packed_row_bytes, name)?;
    let expected_scales = checked_mul(rows, scale_row_bytes, name)?;
    if packed.len() != expected_packed || scales.len() != expected_scales {
        return Err(Error::Tensor(format!(
            "{ERR_BYTE_LEN}: NVFP4 '{name}' packed={} (want {expected_packed}), scales={} (want {expected_scales})",
            packed.len(),
            scales.len()
        )));
    }
    let total_elems = checked_mul(rows, cols, name)?;
    let mut out = vec![ZERO_F32; total_elems];

    for logical_row in ZERO_USIZE..rows {
        let src_row = source_row_index(logical_row, rows, deinterleave_w13);
        let p_start = checked_mul(src_row, packed_row_bytes, name)?;
        let s_start = checked_mul(src_row, scale_row_bytes, name)?;
        let o_start = checked_mul(logical_row, cols, name)?;
        let p_row = packed
            .get(p_start..p_start + packed_row_bytes)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 packed '{name}'")))?;
        let s_row = scales
            .get(s_start..s_start + scale_row_bytes)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 scales '{name}'")))?;
        let o_row = out
            .get_mut(o_start..o_start + cols)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 out '{name}'")))?;

        let (out_blocks, _) = o_row.as_chunks_mut::<NVFP4_SUBBLOCK_ELEMS>();
        for (blk_idx, (&scale_byte, out_blk)) in s_row.iter().zip(out_blocks.iter_mut()).enumerate()
        {
            if (scale_byte & UE4M3_SIGN_MASK) != 0 || scale_byte == NVFP4_UE4M3_NAN_CODE {
                return Err(Error::Tensor(format!(
                    "{ERR_NVFP4_SCALE_INVALID}: '{name}' got 0x{scale_byte:02x}"
                )));
            }
            let eff_scale = ue4m3_to_f32(scale_byte) * outer_scale;
            if !eff_scale.is_finite() {
                return Err(Error::Tensor(format!(
                    "{ERR_NON_FINITE}: NVFP4 effective scale in '{name}'"
                )));
            }
            let p_blk_off = blk_idx * NVFP4_SUBBLOCK_PACKED_BYTES;
            let p_blk = p_row
                .get(p_blk_off..p_blk_off + NVFP4_SUBBLOCK_PACKED_BYTES)
                .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 block '{name}'")))?;
            for (pair_idx, &byte) in p_blk.iter().enumerate() {
                let lo_mag = *NVFP4_FP4_E2M1_LUT
                    .get(usize::from(byte & NIBBLE_MASK))
                    .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 lo LUT")))?;
                let hi_mag = *NVFP4_FP4_E2M1_LUT
                    .get(usize::from((byte >> NIBBLE_SHIFT) & NIBBLE_MASK))
                    .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 hi LUT")))?;
                let lo = lo_mag * eff_scale;
                let hi = hi_mag * eff_scale;
                if !lo.is_finite() || !hi.is_finite() {
                    return Err(Error::Tensor(format!("{ERR_NON_FINITE} in '{name}'")));
                }
                let lo_slot = out_blk
                    .get_mut(pair_idx * TWO_USIZE)
                    .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 lo out")))?;
                *lo_slot = lo;
                let hi_slot = out_blk
                    .get_mut(pair_idx * TWO_USIZE + ONE_USIZE)
                    .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: NVFP4 hi out")))?;
                *hi_slot = hi;
            }
        }
    }
    Ok(out)
}

/// Dequantizes one `modelopt` `MXFP8` expert (`F8_E4M3 [rows, cols]` + `U8 UE8M0 [rows, cols/32]`)
/// into exact finite `f32`, de-interleaving `w13` rows when `deinterleave_w13` is `true`.
///
/// # Errors
/// Returns [`Error`] on invalid alignment, byte length mismatch, `E4M3`/`UE8M0` `NaN`, or
/// non-finite product.
pub fn dequant_modelopt_mxfp8_expert_f32(
    weights: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    deinterleave_w13: bool,
    name: &str,
) -> Result<Vec<f32>> {
    if !cols.is_multiple_of(MXFP8_BLOCK_ELEMS) {
        return Err(shape_err(format!(
            "MXFP8 '{name}' requires cols ({cols}) divisible by {MXFP8_BLOCK_ELEMS}"
        )));
    }
    if deinterleave_w13 && !rows.is_multiple_of(TWO_USIZE) {
        return Err(shape_err(format!(
            "MXFP8 w13 '{name}' requires even rows, got {rows}"
        )));
    }
    let scale_row_bytes = cols.div_euclid(MXFP8_BLOCK_ELEMS);
    let expected_weights = checked_mul(rows, cols, name)?;
    let expected_scales = checked_mul(rows, scale_row_bytes, name)?;
    if weights.len() != expected_weights || scales.len() != expected_scales {
        return Err(Error::Tensor(format!(
            "{ERR_BYTE_LEN}: MXFP8 '{name}' weights={} (want {expected_weights}), scales={} (want {expected_scales})",
            weights.len(),
            scales.len()
        )));
    }
    let mut out = vec![ZERO_F32; expected_weights];

    for logical_row in ZERO_USIZE..rows {
        let src_row = source_row_index(logical_row, rows, deinterleave_w13);
        let w_start = checked_mul(src_row, cols, name)?;
        let s_start = checked_mul(src_row, scale_row_bytes, name)?;
        let o_start = checked_mul(logical_row, cols, name)?;
        let w_row = weights
            .get(w_start..w_start + cols)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: MXFP8 weights '{name}'")))?;
        let s_row = scales
            .get(s_start..s_start + scale_row_bytes)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: MXFP8 scales '{name}'")))?;
        let o_row = out
            .get_mut(o_start..o_start + cols)
            .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: MXFP8 out '{name}'")))?;

        let (w_blocks, _) = w_row.as_chunks::<MXFP8_BLOCK_ELEMS>();
        let (o_blocks, _) = o_row.as_chunks_mut::<MXFP8_BLOCK_ELEMS>();
        for ((&scale_byte, w_blk), o_blk) in
            s_row.iter().zip(w_blocks.iter()).zip(o_blocks.iter_mut())
        {
            let scale = ue8m0_to_f32_strict(scale_byte, name)?;
            for (&w_byte, dst) in w_blk.iter().zip(o_blk.iter_mut()) {
                let val = e4m3_to_f32_strict(w_byte, name)? * scale;
                if !val.is_finite() {
                    return Err(Error::Tensor(format!(
                        "{ERR_NON_FINITE} in MXFP8 '{name}': {val}"
                    )));
                }
                *dst = val;
            }
        }
    }
    Ok(out)
}

/// Transposes a row-major `[rows, cols]` `f32` matrix into `[cols, rows]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `src.len() != rows * cols`.
pub fn transpose_2d_f32(src: &[f32], rows: usize, cols: usize, name: &str) -> Result<Vec<f32>> {
    let expected = checked_mul(rows, cols, name)?;
    if src.len() != expected {
        return Err(shape_err(format!(
            "transpose_2d_f32 '{name}': len {} != {rows}*{cols}",
            src.len()
        )));
    }
    let mut out = vec![ZERO_F32; expected];
    for r in ZERO_USIZE..rows {
        let r_base = r * cols;
        for c in ZERO_USIZE..cols {
            let val = *src
                .get(r_base + c)
                .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: transpose src")))?;
            let dst = out
                .get_mut(c * rows + r)
                .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: transpose dst")))?;
            *dst = val;
        }
    }
    Ok(out)
}

/// Reverses axis `0` and transposes a row-major `[rows, cols]` `f32` matrix into `[cols, rows]`
/// (matches `static_w.flip(0).T.contiguous()` for global `k_sconv`/`v_sconv`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `src.len() != rows * cols`.
pub fn flip_axis0_and_transpose_2d_f32(
    src: &[f32],
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<Vec<f32>> {
    let expected = checked_mul(rows, cols, name)?;
    if src.len() != expected {
        return Err(shape_err(format!(
            "flip_axis0_and_transpose_2d_f32 '{name}': len {} != {rows}*{cols}",
            src.len()
        )));
    }
    let mut out = vec![ZERO_F32; expected];
    for r in ZERO_USIZE..rows {
        let src_r = rows - ONE_USIZE - r;
        let src_base = src_r * cols;
        for c in ZERO_USIZE..cols {
            let val = *src
                .get(src_base + c)
                .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: flip src")))?;
            let dst = out
                .get_mut(c * rows + r)
                .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: flip dst")))?;
            *dst = val;
        }
    }
    Ok(out)
}

/// Stacks the 4 cross-pass message queries for core layer `core_offset` (`0..core_len`) in exact
/// `[q, k, v, ffn]` order:
/// `[q_all[2*i], kv_all[2*i], kv_all[2*i+1], q_all[2*i+1]]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if slice bounds do not cover `2 * core_offset + 1`.
pub fn stack_cross_pass_msg_queries(
    q_all: &[f32],
    kv_all: &[f32],
    core_offset: usize,
    hidden: usize,
) -> Result<Vec<f32>> {
    let even_idx = checked_mul(core_offset, TWO_USIZE, "cross_pass even row")?;
    let odd_idx = even_idx + ONE_USIZE;
    let even_start = checked_mul(even_idx, hidden, "cross_pass even start")?;
    let odd_start = checked_mul(odd_idx, hidden, "cross_pass odd start")?;
    let total = checked_mul(CROSS_PASS_QUERY_ROWS, hidden, "loop_msg_query len")?;
    let mut out = Vec::with_capacity(total);
    let q_even = q_all
        .get(even_start..even_start + hidden)
        .ok_or_else(|| shape_err("middle_cycle_cross_pass_queries even row OOB".to_owned()))?;
    let kv_even = kv_all
        .get(even_start..even_start + hidden)
        .ok_or_else(|| shape_err("middle_cycle_cross_pass_kv_queries even row OOB".to_owned()))?;
    let kv_odd = kv_all
        .get(odd_start..odd_start + hidden)
        .ok_or_else(|| shape_err("middle_cycle_cross_pass_kv_queries odd row OOB".to_owned()))?;
    let q_odd = q_all
        .get(odd_start..odd_start + hidden)
        .ok_or_else(|| shape_err("middle_cycle_cross_pass_queries odd row OOB".to_owned()))?;
    out.extend_from_slice(q_even);
    out.extend_from_slice(kv_even);
    out.extend_from_slice(kv_odd);
    out.extend_from_slice(q_odd);
    Ok(out)
}
