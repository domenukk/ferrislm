//! `F8_E4M3` (`e4m3fn`), `NVFP4` (`block_nvfp4`), and `nvfp4x16` PLE codecs (`L189.A`).
//!
//! Provides compile-time `F8_E4M3` and `UE4M3` decode functions, 36-byte 64-weight `NVFP4`
//! block codecs, 16-byte per-expert scale tails, and integer dot-product / SwiGLU row sweeps.

use flm_common::{Error, Result};
use flm_cpu_kernels::blocks::BlockQ8_1;

use crate::calibration::quantizers::i32_to_f32;

/// Elements per `NVFP4` block (`64` = `4` sub-blocks of `16`).
pub const BLOCK_NVFP4_ELEMS: usize = 64;
/// Sub-blocks per `NVFP4` block (`4`).
pub const NVFP4_SUBBLOCKS: usize = 4;
/// Elements per `NVFP4` sub-block (`16`).
pub const NVFP4_SUBBLOCK_ELEMS: usize = 16;
/// Packed 4-bit `E2M1` code bytes per `NVFP4` block (`32`).
pub const NVFP4_QS_BYTES: usize = 32;
/// Total byte length of a single `NVFP4` block (`4 B` `UE4M3` scales + `32 B` `qs` = `36 B`).
pub const BLOCK_NVFP4_BYTES: usize = NVFP4_SUBBLOCKS + NVFP4_QS_BYTES;
/// Floats stored in a native `NVFP4` expert blob's trailing scale record (`[s_gate, s_up, s_down, 0]`).
pub const NVFP4_EXPERT_TAIL_FLOATS: usize = 4;
/// Byte length of a native `NVFP4` expert blob's trailing scale record (`16 B`).
pub const NVFP4_EXPERT_TAIL_BYTES: usize = NVFP4_EXPERT_TAIL_FLOATS * size_of::<f32>();

/// Canonical `qwen4exp` per-layer embedding head width (`160`).
pub const PLE_HEAD_DIM_DEFAULT: usize = 160;
/// Bytes per `F8_E4M3` PLE table row (`160 B`).
pub const PLE_FP8_ROW_BYTES: usize = PLE_HEAD_DIM_DEFAULT;
/// Bytes per `nvfp4x16` PLE table row (`80 B` `E2M1` nibbles + `10 B` `E4M3` scales = `90 B`).
pub const PLE_NVFP4X16_ROW_BYTES: usize =
    (PLE_HEAD_DIM_DEFAULT >> 1) + PLE_HEAD_DIM_DEFAULT.div_euclid(NVFP4_SUBBLOCK_ELEMS);

/// Packed code bytes per `NVFP4` 16-element sub-block (`8 B`: low nibble = `j`, high nibble = `j + 8`).
const NVFP4_SUBBLOCK_CODE_BYTES: usize = 8;
/// Low-nibble bitmask (`0x0F`).
const LOW_NIBBLE_MASK: u8 = 0x0F;
/// Nibble shift (`4`).
const NIBBLE_SHIFT: u32 = 4;
/// Sign-bit mask in a 4-bit `E2M1` nibble (`0x08`).
const E2M1_SIGN_MASK: u8 = 0x08;
/// Sign-bit shift in an 8-bit `F8_E4M3` byte (`7`).
const FP8_SIGN_SHIFT: u32 = 7;
/// Exponent shift in `F8_E4M3` / `UE4M3` (`3`).
const FP8_EXP_SHIFT: u32 = 3;
/// Exponent mask (`0x0F`).
const FP8_EXP_MASK: u8 = 0x0F;
/// Mantissa mask (`0x07`).
const FP8_MAN_MASK: u8 = 0x07;
/// `e4m3fn` exponent bias (`7`).
const FP8_E4M3_BIAS: i32 = 7;
/// Unsigned `UE4M3` NaN encoding (`0x7F`), read as `0.0` per `ggml_ue4m3_to_fp32`.
const UE4M3_NAN_BYTE: u8 = 0x7F;
/// Exponent value for `e4m3fn` NaN when mantissa == 7 (`15`).
const FP8_MAX_EXP: u8 = 15;
/// Mantissa value for `e4m3fn` NaN when exponent == 15 (`7`).
const FP8_MAX_MAN: u8 = 7;
/// Subnormal scale `2^-9 = (1/8) * 2^-6` for `e4m3fn`.
const FP8_SUBNORMAL_UNIT: f32 = 1.0 / 512.0;
/// Inverse mantissa denominator (`1 / 8`).
const FP8_INV_MAN_DENOM: f32 = 0.125;
/// Factor `0.5` compensating for the doubled integer `E2M1` codebook [`KVALUES_NVFP4_I8`].
const HALF_SCALE: f32 = 0.5;
/// Factor `2.0` recovering raw `UE4M3` from `ue4m3_half`.
const DOUBLE_SCALE: f32 = 2.0;
/// Maximum raw `UE4M3` finite value (`448.0`).
const MAX_UE4M3_FINITE: f32 = 448.0;
/// Maximum `E2M1` magnitude (`6.0`).
const MAX_E2M1_FINITE: f32 = 6.0;
/// Headroom divisor choosing a conservative global scale during synthetic `NVFP4` quantization (`32.0`).
const SYNTH_GLOBAL_SCALE_DIV: f32 = 32.0;
/// Number of `BlockQ8_1` blocks per `64`-element `NVFP4` block (`2`).
const Q8_BLOCKS_PER_NVFP4: usize = 2;

/// Doubled `E2M1` signed codebook (`kvalues_fp4`), paired with [`ue4m3_half_to_f32`].
pub const KVALUES_NVFP4_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Exact non-negative `E2M1` magnitudes paired with their 3-bit code (`0..8`).
const E2M1_CODE_MAGS: [(u8, f32); 8] = [
    (0, 0.0),
    (1, 0.5),
    (2, 1.0),
    (3, 1.5),
    (4, 2.0),
    (5, 3.0),
    (6, 4.0),
    (7, 6.0),
];

const fn pow2_const(mut exp: i32) -> f32 {
    let mut val = 1.0f32;
    while exp > 0 {
        val *= DOUBLE_SCALE;
        exp -= 1;
    }
    while exp < 0 {
        val *= HALF_SCALE;
        exp += 1;
    }
    val
}

#[inline]
const fn e2m1_doubled_i8(nibble: u8) -> i8 {
    let mag: i8 = match nibble & FP8_MAN_MASK {
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 => 8,
        7 => 12,
        _ => 0,
    };
    if (nibble & E2M1_SIGN_MASK) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
const fn e2m1_signed_f32(nibble: u8) -> f32 {
    let mag: f32 = match nibble & FP8_MAN_MASK {
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        7 => 6.0,
        _ => 0.0,
    };
    if (nibble & E2M1_SIGN_MASK) != 0 {
        -mag
    } else {
        mag
    }
}

/// Convert a single `e4m3fn` byte to `f32` (`0x7F`/`0xFF` -> `0.0`, exact `ngram.cpp` convention).
#[inline]
#[must_use]
pub const fn fp8_e4m3fn_to_f32(byte: u8) -> f32 {
    let sign = (byte >> FP8_SIGN_SHIFT) & 1;
    let exp = (byte >> FP8_EXP_SHIFT) & FP8_EXP_MASK;
    let man = byte & FP8_MAN_MASK;
    let mag = if exp == FP8_MAX_EXP && man == FP8_MAX_MAN {
        0.0
    } else if exp == 0 {
        (man as f32) * FP8_SUBNORMAL_UNIT
    } else {
        (1.0 + (man as f32) * FP8_INV_MAN_DENOM) * pow2_const((exp as i32) - FP8_E4M3_BIAS)
    };
    if sign != 0 { -mag } else { mag }
}

/// Convert a single `NVFP4` unsigned `UE4M3` sub-block scale byte to `0.5 * ue4m3(byte)`.
#[inline]
#[must_use]
pub const fn ue4m3_half_to_f32(byte: u8) -> f32 {
    if byte == 0 || byte == UE4M3_NAN_BYTE {
        return 0.0;
    }
    let exp = (byte >> FP8_EXP_SHIFT) & FP8_EXP_MASK;
    let man = byte & FP8_MAN_MASK;
    let raw = if exp == 0 {
        (man as f32) * FP8_SUBNORMAL_UNIT
    } else {
        (1.0 + (man as f32) * FP8_INV_MAN_DENOM) * pow2_const((exp as i32) - FP8_E4M3_BIAS)
    };
    raw * HALF_SCALE
}

/// Per-expert global projection scales stored in the trailing 16 bytes of an `NVFP4` expert blob.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nvfp4ExpertTail {
    /// Global multiplier applied to the `gate` projection before `SiLU`.
    pub s_gate: f32,
    /// Global multiplier applied to the `up` projection before the elementwise product.
    pub s_up: f32,
    /// Global multiplier applied to the `down` projection output.
    pub s_down: f32,
}

impl Default for Nvfp4ExpertTail {
    fn default() -> Self {
        Self {
            s_gate: 1.0,
            s_up: 1.0,
            s_down: 1.0,
        }
    }
}

/// Parse the 16-byte `[s_gate, s_up, s_down, pad]` tail at the end of an `NVFP4` expert blob.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `tail_bytes` is shorter than [`NVFP4_EXPERT_TAIL_BYTES`].
#[inline]
pub fn parse_nvfp4_expert_tail(tail_bytes: &[u8]) -> Result<Nvfp4ExpertTail> {
    let (quads, _) = tail_bytes.as_chunks::<4>();
    let [g, u, d, _pad, ..] = quads else {
        return Err(Error::InvalidShape(format!(
            "NVFP4 expert tail requires at least {NVFP4_EXPERT_TAIL_BYTES} bytes, got {}",
            tail_bytes.len()
        )));
    };
    Ok(Nvfp4ExpertTail {
        s_gate: f32::from_le_bytes(*g),
        s_up: f32::from_le_bytes(*u),
        s_down: f32::from_le_bytes(*d),
    })
}

/// Dequantize one `F8_E4M3` PLE table row into `out` scaled by `table_scale`.
#[inline]
pub fn dequant_ple_fp8_e4m3_row(row: &[u8], table_scale: f32, out: &mut [f32]) {
    for (dst, &byte) in out.iter_mut().zip(row.iter()) {
        *dst = fp8_e4m3fn_to_f32(byte) * table_scale;
    }
}

/// Dequantize one `nvfp4x16` PLE row (`dim/2` `E2M1` bytes + `dim/16` `E4M3` bytes) into `out`.
#[inline]
pub fn dequant_ple_nvfp4x16_row(row: &[u8], table_scale: f32, out: &mut [f32]) {
    let scales_off = out.len() >> 1;
    for (j, dst) in out.iter_mut().enumerate() {
        let code_byte = row.get(j >> 1).map_or(0u8, |&b| b);
        let code = if (j & 1) != 0 {
            code_byte >> NIBBLE_SHIFT
        } else {
            code_byte & LOW_NIBBLE_MASK
        };
        let scale_byte = row
            .get(scales_off + (j >> NIBBLE_SHIFT))
            .map_or(0u8, |&b| b);
        *dst = e2m1_signed_f32(code) * fp8_e4m3fn_to_f32(scale_byte) * table_scale;
    }
}

/// Dequantize one 36-byte `NVFP4` block into 64 `f32` values (`block_nvfp4`, `quant.metal`).
#[inline]
pub fn dequant_block_nvfp4(block: &[u8; BLOCK_NVFP4_BYTES], out: &mut [f32; BLOCK_NVFP4_ELEMS]) {
    let [s0, s1, s2, s3, qs @ ..] = block;
    let scales = [*s0, *s1, *s2, *s3];
    let (code_subs, _) = qs.as_chunks::<NVFP4_SUBBLOCK_CODE_BYTES>();
    let (out_subs, _) = out.as_chunks_mut::<NVFP4_SUBBLOCK_ELEMS>();
    for ((&sc_byte, code8), dst16) in scales.iter().zip(code_subs.iter()).zip(out_subs.iter_mut()) {
        let scale_half = ue4m3_half_to_f32(sc_byte);
        let (dst_lo, dst_hi) = dst16.split_at_mut(NVFP4_SUBBLOCK_CODE_BYTES);
        for ((lo_slot, hi_slot), &byte) in
            dst_lo.iter_mut().zip(dst_hi.iter_mut()).zip(code8.iter())
        {
            *lo_slot = f32::from(e2m1_doubled_i8(byte & LOW_NIBBLE_MASK)) * scale_half;
            *hi_slot = f32::from(e2m1_doubled_i8(byte >> NIBBLE_SHIFT)) * scale_half;
        }
    }
}

/// Dequantize a row of 36-byte `NVFP4` blocks into `out` multiplied by `global_scale`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if lengths do not match whole 64-element `NVFP4` blocks.
pub fn dequant_nvfp4_row(row_bytes: &[u8], global_scale: f32, out: &mut [f32]) -> Result<()> {
    if !out.len().is_multiple_of(BLOCK_NVFP4_ELEMS) {
        return Err(Error::InvalidShape(format!(
            "dequant_nvfp4_row: len {} must be a multiple of {BLOCK_NVFP4_ELEMS}",
            out.len()
        )));
    }
    let want_bytes = out.len().div_euclid(BLOCK_NVFP4_ELEMS) * BLOCK_NVFP4_BYTES;
    if row_bytes.len() != want_bytes {
        return Err(Error::InvalidShape(format!(
            "dequant_nvfp4_row: expected {want_bytes} bytes, got {}",
            row_bytes.len()
        )));
    }
    let (blk_chunks, _) = row_bytes.as_chunks::<BLOCK_NVFP4_BYTES>();
    let (out_chunks, _) = out.as_chunks_mut::<BLOCK_NVFP4_ELEMS>();
    let scaled = (global_scale - 1.0).abs() > 0.0;
    for (blk, dst) in blk_chunks.iter().zip(out_chunks.iter_mut()) {
        dequant_block_nvfp4(blk, dst);
        if scaled {
            for v in dst.iter_mut() {
                *v *= global_scale;
            }
        }
    }
    Ok(())
}

fn nearest_ue4m3_byte(target_scale: f32) -> u8 {
    if target_scale <= 0.0 || !target_scale.is_finite() {
        return 0;
    }
    let clamped = target_scale.min(MAX_UE4M3_FINITE);
    let mut best_byte = 0u8;
    let mut best_err = f32::INFINITY;
    for b in 0u8..UE4M3_NAN_BYTE {
        let raw = ue4m3_half_to_f32(b) * DOUBLE_SCALE;
        let err = (raw - clamped).abs();
        if err < best_err {
            best_err = err;
            best_byte = b;
        }
    }
    best_byte
}

fn encode_e2m1_nibble(scaled: f32) -> u8 {
    let sign_bit = if scaled < 0.0 { E2M1_SIGN_MASK } else { 0u8 };
    let mag = scaled.abs();
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for &(code, cand) in &E2M1_CODE_MAGS {
        let err = (mag - cand).abs();
        if err < best_err {
            best_err = err;
            best = code;
        }
    }
    sign_bit | best
}

/// Quantize 64 `f32` values into a single 36-byte `NVFP4` block (`block_nvfp4`).
#[must_use]
pub fn quantize_block_nvfp4(src: &[f32; BLOCK_NVFP4_ELEMS]) -> [u8; BLOCK_NVFP4_BYTES] {
    let mut out = [0u8; BLOCK_NVFP4_BYTES];
    let (sc_out, qs_out) = out.split_at_mut(NVFP4_SUBBLOCKS);
    let (src_subs, _) = src.as_chunks::<NVFP4_SUBBLOCK_ELEMS>();
    let (qs_subs, _) = qs_out.as_chunks_mut::<NVFP4_SUBBLOCK_CODE_BYTES>();
    for ((sc_slot, src16), code8) in sc_out
        .iter_mut()
        .zip(src_subs.iter())
        .zip(qs_subs.iter_mut())
    {
        let amax = src16.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc_byte = nearest_ue4m3_byte(amax / MAX_E2M1_FINITE);
        *sc_slot = sc_byte;
        let raw_scale = ue4m3_half_to_f32(sc_byte) * DOUBLE_SCALE;
        let inv_scale = if raw_scale > 0.0 {
            1.0 / raw_scale
        } else {
            0.0
        };
        let (src_lo, src_hi) = src16.split_at(NVFP4_SUBBLOCK_CODE_BYTES);
        for ((dst_b, &v_lo), &v_hi) in code8.iter_mut().zip(src_lo.iter()).zip(src_hi.iter()) {
            let lo = encode_e2m1_nibble(v_lo * inv_scale);
            let hi = encode_e2m1_nibble(v_hi * inv_scale);
            *dst_b = (lo & LOW_NIBBLE_MASK) | ((hi & LOW_NIBBLE_MASK) << NIBBLE_SHIFT);
        }
    }
    out
}

/// Quantize an `f32` row (multiple of `64`) into raw `NVFP4` bytes plus a global `f32` scale.
#[must_use]
pub fn quantize_nvfp4_row(src: &[f32]) -> (Vec<u8>, f32) {
    let amax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let global_scale = if amax > 0.0 && amax.is_finite() {
        amax / (MAX_E2M1_FINITE * SYNTH_GLOBAL_SCALE_DIV)
    } else {
        1.0
    };
    let inv_global = 1.0 / global_scale;
    let (chunks, _) = src.as_chunks::<BLOCK_NVFP4_ELEMS>();
    let mut bytes = Vec::with_capacity(chunks.len() * BLOCK_NVFP4_BYTES);
    for chunk in chunks {
        let mut scaled = [0.0f32; BLOCK_NVFP4_ELEMS];
        for (dst, &v) in scaled.iter_mut().zip(chunk.iter()) {
            *dst = v * inv_global;
        }
        bytes.extend_from_slice(&quantize_block_nvfp4(&scaled));
    }
    (bytes, global_scale)
}

#[inline]
fn dot_nvfp4_sub16(code8: [u8; NVFP4_SUBBLOCK_CODE_BYTES], x16: &[i8]) -> i32 {
    let (x_lo, x_hi) = x16.split_at(NVFP4_SUBBLOCK_CODE_BYTES);
    let mut dot = 0i32;
    for ((b, &xl), &xh) in code8.into_iter().zip(x_lo.iter()).zip(x_hi.iter()) {
        let w_lo = i32::from(e2m1_doubled_i8(b & LOW_NIBBLE_MASK));
        let w_hi = i32::from(e2m1_doubled_i8(b >> NIBBLE_SHIFT));
        dot += w_lo * i32::from(xl) + w_hi * i32::from(xh);
    }
    dot
}

/// Compute the dot product of one `NVFP4` row against [`BlockQ8_1`] activations (unscaled by tail).
#[inline]
#[must_use]
pub fn vec_dot_nvfp4_q8_1(row_bytes: &[u8], x_q8_1: &[BlockQ8_1]) -> f32 {
    let (w_chunks, _) = row_bytes.as_chunks::<BLOCK_NVFP4_BYTES>();
    let (x_pairs, _) = x_q8_1.as_chunks::<Q8_BLOCKS_PER_NVFP4>();
    let mut acc = 0.0f32;
    for (wb, [x0, x1]) in w_chunks.iter().zip(x_pairs.iter()) {
        let [s0, s1, s2, s3, qs @ ..] = wb;
        let ([c0, c1, c2, c3], _) = qs.as_chunks::<NVFP4_SUBBLOCK_CODE_BYTES>() else {
            continue;
        };
        if x0.d != 0.0 {
            let (x0_a, x0_b) = x0.qs.split_at(NVFP4_SUBBLOCK_ELEMS);
            let d0 = dot_nvfp4_sub16(*c0, x0_a);
            let d1 = dot_nvfp4_sub16(*c1, x0_b);
            acc += x0.d
                * ue4m3_half_to_f32(*s0)
                    .mul_add(i32_to_f32(d0), ue4m3_half_to_f32(*s1) * i32_to_f32(d1));
        }
        if x1.d != 0.0 {
            let (x1_a, x1_b) = x1.qs.split_at(NVFP4_SUBBLOCK_ELEMS);
            let d2 = dot_nvfp4_sub16(*c2, x1_a);
            let d3 = dot_nvfp4_sub16(*c3, x1_b);
            acc += x1.d
                * ue4m3_half_to_f32(*s2)
                    .mul_add(i32_to_f32(d2), ue4m3_half_to_f32(*s3) * i32_to_f32(d3));
        }
    }
    acc
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Fused `NVFP4` `gate` + `up` + `SwiGLU` sweep (`out[r] = silu(gate[r]*s_gate) * (up[r]*s_up)`).
pub fn nvfp4_gate_up_swiglu_rows_q8_1(
    gate_bytes: &[u8],
    up_bytes: &[u8],
    row_bytes: usize,
    x_q8_1: &[BlockQ8_1],
    s_gate: f32,
    s_up: f32,
    out: &mut [f32],
) {
    if row_bytes == 0 {
        out.fill(0.0);
        return;
    }
    for ((dst, g_row), u_row) in out
        .iter_mut()
        .zip(gate_bytes.chunks_exact(row_bytes))
        .zip(up_bytes.chunks_exact(row_bytes))
    {
        let g = vec_dot_nvfp4_q8_1(g_row, x_q8_1) * s_gate;
        let u = vec_dot_nvfp4_q8_1(u_row, x_q8_1) * s_up;
        *dst = silu_scalar(g) * u;
    }
}

/// `NVFP4` expert `down` row sweep (`out[r] = (down[r] . h_q8_1) * s_down`).
pub fn nvfp4_down_rows_q8_1(
    down_bytes: &[u8],
    row_bytes: usize,
    h_q8_1: &[BlockQ8_1],
    s_down: f32,
    out: &mut [f32],
) {
    if row_bytes == 0 {
        out.fill(0.0);
        return;
    }
    for (dst, d_row) in out.iter_mut().zip(down_bytes.chunks_exact(row_bytes)) {
        *dst = vec_dot_nvfp4_q8_1(d_row, h_q8_1) * s_down;
    }
}
