//! `PrismML` `Ternary-Bonsai` block quantization codecs (`Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`)
//! (`Track L207.C`).
//!
//! Implements bit-exact block layouts matching `PrismML-Eng/llama.cpp` (`prism-b12220-41c86f7`):
//! - `GGML_TYPE_Q1_0 = 41`: `QK = 128`, `18 B` (`f16 d` + `qs[16]` 1-bit `{-1, +1}` signs)
//! - `GGML_TYPE_Q2_0 = 42`: `QK = 64`, `18 B` (`f16 d` + `qs[16]` 2-bit `(q - 1) in {-1, 0, +1, +2}`)
//! - `GGML_TYPE_PQ2_0 = 142`: `QK = 128`, `34 B` (`f16 d` + `qs[32]` 2-bit `(q - 1) in {-1, 0, +1, +2}`)
//! - `GGML_TYPE_PTQ1_0 = 143`: `QK = 128`, `28 B` (`qs[24]` + `qh[2]` base-3 trits + `f16 d`, `1.75 bpw`)

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};
use flm_safetensors::{GgufTensorType, gguf::validate_q2_0_tensor_byte_len};
use wide::f32x8;

use crate::convert::{f16_bits_to_f32, f32_to_f16_bits};

/// `GGML_TYPE_Q1_0` wire code (`41`).
pub const Q1_0_TYPE_CODE: u32 = 41;
/// Elements per `Q1_0` block (`128`).
pub const Q1_0_BLOCK_ELEMS: usize = 128;
/// Encoded byte size per `Q1_0` block (`18 B`: `f16 d` + `16 B` sign bits).
pub const Q1_0_BLOCK_BYTES: usize = 18;
/// Packed sign payload bytes per `Q1_0` block (`16`).
pub const Q1_0_QS_BYTES: usize = 16;

/// `GGML_TYPE_Q2_0` wire code (`42`, mainline `llama.cpp` group-64 layout).
pub const Q2_0_TYPE_CODE: u32 = 42;
/// Elements per `Q2_0` block (`64`).
pub const Q2_0_BLOCK_ELEMS: usize = 64;
/// Encoded byte size per `Q2_0` block (`18 B`: `f16 d` + `16 B` 2-bit codes).
pub const Q2_0_BLOCK_BYTES: usize = 18;
/// Packed 2-bit payload bytes per `Q2_0` block (`16`).
pub const Q2_0_QS_BYTES: usize = 16;

/// `GGML_TYPE_PQ2_0` wire code (`142`, `PrismML` group-128 layout).
pub const PQ2_0_TYPE_CODE: u32 = 142;
/// Elements per `PQ2_0` block (`128`).
pub const PQ2_0_BLOCK_ELEMS: usize = 128;
/// Encoded byte size per `PQ2_0` block (`34 B`: `f16 d` + `32 B` 2-bit codes).
pub const PQ2_0_BLOCK_BYTES: usize = 34;
/// Packed 2-bit payload bytes per `PQ2_0` block (`32`).
pub const PQ2_0_QS_BYTES: usize = 32;

/// `GGML_TYPE_PTQ1_0` wire code (`143`, `PrismML` 1.75 bpw ternary layout).
pub const PTQ1_0_TYPE_CODE: u32 = 143;
/// Elements per `PTQ1_0` block (`128`).
pub const PTQ1_0_BLOCK_ELEMS: usize = 128;
/// Encoded byte size per `PTQ1_0` block (`28 B`: `qs[24]` + `qh[2]` + `f16 d`).
pub const PTQ1_0_BLOCK_BYTES: usize = 28;
/// Base-3 5-trit payload bytes per `PTQ1_0` block (`24`).
pub const PTQ1_0_QS_BYTES: usize = 24;
/// Base-3 4-trit tail payload bytes per `PTQ1_0` block (`2`).
pub const PTQ1_0_QH_BYTES: usize = 2;
/// Byte offset of `qh` inside a `PTQ1_0` block (`24`).
pub const PTQ1_0_QH_OFFSET: usize = 24;
/// Byte offset of `f16 d` inside a `PTQ1_0` block (`26`).
pub const PTQ1_0_D_OFFSET: usize = 26;

/// Base-3 powers used for fixed-point `(q * pow3[n] * 3) >> 8` trit extraction in `PTQ1_0`.
pub const PTQ1_0_POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
/// Stage widths matching `PrismML` `ptq1_0_stages = {32, 16, 8}` (`qs[0..16]` -> 80, `qs[16..24]` -> 40).
pub const PTQ1_0_STAGES: [usize; 3] = [32, 16, 8];

/// 2-bit `Q2_0` / `PQ2_0` decode lookup table: `q - 1` maps `0..=3` to `{-1, 0, +1, +2}`.
pub const Q2_0_CODE_LUT: [f32; 4] = [-1.0, 0.0, 1.0, 2.0];
/// Base-3 `PTQ1_0` trit decode lookup table: `xi - 1` maps `0..=2` to `{-1, 0, +1}`.
pub const PTQ1_0_TRIT_LUT: [f32; 3] = [-1.0, 0.0, 1.0];

const SCALE_F16_BYTES: usize = 2;
const SIMD_LANES: usize = 8;
const Q2_ELEMS_PER_BYTE: usize = 4;
const Q2_BYTES_PER_SIMD: usize = 2;
const Q2_MASK: u8 = 0x03;
const Q1_ELEMS_PER_BYTE: usize = 8;
const PTQ1_QS_TRITS_PER_BYTE: usize = 5;
const PTQ1_QH_TRITS_PER_BYTE: usize = 4;
const PTQ1_MUL3: u16 = 3;
const PTQ1_SHIFT8: u32 = 8;
const PTQ1_BASE3_5_DENOM: u16 = 243;
const PTQ1_BASE3_5_ROUND: u16 = 242;
const PTQ1_BASE3_4_DENOM: u16 = 81;
const PTQ1_BASE3_4_ROUND: u16 = 80;
const PTQ1_ENC_SCALE: u16 = 256;
const HALF_THRESHOLD: f32 = 0.5;
const POS_ONE_F32: f32 = 1.0;
const NEG_ONE_F32: f32 = -1.0;
const ZERO_F32: f32 = 0.0;
const TWO_F32: f32 = 2.0;

const Q1_0_BLOCK_ELEMS_F64: f64 = 128.0;

#[inline]
const fn low_byte(val: u16) -> u8 {
    val.to_le_bytes()[0]
}

#[inline]
fn decode_le_f16(bytes: [u8; SCALE_F16_BYTES]) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes(bytes))
}

#[inline]
const fn decode_q2_lut(code: u8) -> f32 {
    match code & Q2_MASK {
        0 => Q2_0_CODE_LUT[0],
        1 => Q2_0_CODE_LUT[1],
        2 => Q2_0_CODE_LUT[2],
        _ => Q2_0_CODE_LUT[3],
    }
}

#[inline]
const fn decode_ptq1_trit(byte: u8, pow3: u8) -> f32 {
    let q = byte.wrapping_mul(pow3);
    let xi = (u16::from_le_bytes([q, 0]) * PTQ1_MUL3) >> PTQ1_SHIFT8;
    match xi {
        0 => PTQ1_0_TRIT_LUT[0],
        1 => PTQ1_0_TRIT_LUT[1],
        _ => PTQ1_0_TRIT_LUT[2],
    }
}

#[inline]
const fn encode_ptq1_5_trits(t: [u8; PTQ1_QS_TRITS_PER_BYTE]) -> u8 {
    let base3 = u16::from_le_bytes([t[0], 0]) * 81
        + u16::from_le_bytes([t[1], 0]) * 27
        + u16::from_le_bytes([t[2], 0]) * 9
        + u16::from_le_bytes([t[3], 0]) * 3
        + u16::from_le_bytes([t[4], 0]);
    low_byte((base3 * PTQ1_ENC_SCALE + PTQ1_BASE3_5_ROUND).div_euclid(PTQ1_BASE3_5_DENOM))
}

#[inline]
const fn encode_ptq1_4_trits(t: [u8; PTQ1_QH_TRITS_PER_BYTE]) -> u8 {
    let base3 = u16::from_le_bytes([t[0], 0]) * 27
        + u16::from_le_bytes([t[1], 0]) * 9
        + u16::from_le_bytes([t[2], 0]) * 3
        + u16::from_le_bytes([t[3], 0]);
    low_byte((base3 * PTQ1_ENC_SCALE + PTQ1_BASE3_4_ROUND).div_euclid(PTQ1_BASE3_4_DENOM))
}

#[inline]
fn quantize_trit_code(val: f32, inv_scale: f32) -> u8 {
    let scaled = val * inv_scale;
    if scaled < -HALF_THRESHOLD {
        0
    } else if scaled > HALF_THRESHOLD {
        2
    } else {
        1
    }
}

#[inline]
fn quantize_q2_code(val: f32, inv_scale: f32, allow_plus_two: bool) -> u8 {
    let scaled = val * inv_scale;
    if scaled < -HALF_THRESHOLD {
        0
    } else if scaled < HALF_THRESHOLD {
        1
    } else if !allow_plus_two || scaled < 1.5 {
        2
    } else {
        3
    }
}

/// Dequantizes a single `Q1_0` block (`18 B` -> `128` floats).
#[inline]
pub fn dequant_q1_0_block(src: &[u8; Q1_0_BLOCK_BYTES], out: &mut [f32; Q1_0_BLOCK_ELEMS]) {
    let d = decode_le_f16([src[0], src[1]]);
    let pos_d = d;
    let neg_d = -d;
    let (out_chunks, _) = out.as_chunks_mut::<Q1_ELEMS_PER_BYTE>();
    for (dst, &byte) in out_chunks.iter_mut().zip(src[SCALE_F16_BYTES..].iter()) {
        for (bit_idx, slot) in dst.iter_mut().enumerate() {
            *slot = if ((byte >> bit_idx) & 1) != 0 {
                pos_d
            } else {
                neg_d
            };
        }
    }
}

/// Quantizes `128` floats into a single `Q1_0` block (`18 B`) using mean-absolute scale.
#[must_use]
pub fn quantize_q1_0_block(src: &[f32; Q1_0_BLOCK_ELEMS]) -> [u8; Q1_0_BLOCK_BYTES] {
    let mut abs_sum = 0.0_f64;
    for &v in src {
        abs_sum += f64::from(v.abs());
    }
    let scale = f16_bits_to_f32(f32_to_f16_bits(f64_to_f32_lossy(
        abs_sum / Q1_0_BLOCK_ELEMS_F64,
        ZERO_F32,
    )));
    let mut out = [0u8; Q1_0_BLOCK_BYTES];
    let d_bytes = f32_to_f16_bits(scale).to_le_bytes();
    out[0] = d_bytes[0];
    out[1] = d_bytes[1];
    let (chunks, _) = src.as_chunks::<Q1_ELEMS_PER_BYTE>();
    for (dst_byte, chunk) in out[SCALE_F16_BYTES..].iter_mut().zip(chunks.iter()) {
        let mut mask = 0u8;
        for (bit_idx, &v) in chunk.iter().enumerate() {
            if v >= ZERO_F32 {
                mask |= 1u8 << bit_idx;
            }
        }
        *dst_byte = mask;
    }
    out
}

/// SIMD inner product of a `Q1_0` block against `128` `f32` activations.
#[inline]
#[must_use]
pub fn dot_q1_0_block_simd(src: &[u8; Q1_0_BLOCK_BYTES], x: &[f32; Q1_0_BLOCK_ELEMS]) -> f32 {
    let d = decode_le_f16([src[0], src[1]]);
    let mut acc = f32x8::splat(ZERO_F32);
    let (x_chunks, _) = x.as_chunks::<SIMD_LANES>();
    for (&byte, &xv) in src[SCALE_F16_BYTES..].iter().zip(x_chunks.iter()) {
        let signs = [
            if (byte & 1) != 0 {
                POS_ONE_F32
            } else {
                NEG_ONE_F32
            },
            if (byte & 2) != 0 {
                POS_ONE_F32
            } else {
                NEG_ONE_F32
            },
            if (byte & 4) != 0 {
                POS_ONE_F32
            } else {
                NEG_ONE_F32
            },
            if (byte & 8) != 0 {
                POS_ONE_F32
            } else {
                NEG_ONE_F32
            },
            if (byte & 16) != 0 {
                POS_ONE_F32
            } else {
                NEG_ONE_F32
            },
            if (byte & 32) != 0 {
                POS_ONE_F32
            } else {
                NEG_ONE_F32
            },
            if (byte & 64) != 0 {
                POS_ONE_F32
            } else {
                NEG_ONE_F32
            },
            if (byte & 128) != 0 {
                POS_ONE_F32
            } else {
                NEG_ONE_F32
            },
        ];
        acc += f32x8::new(signs) * f32x8::new(xv);
    }
    acc.reduce_add() * d
}

#[inline]
fn dequant_packed_2bit_qs(d: f32, qs: &[u8], out: &mut [f32]) {
    let (out_quads, _) = out.as_chunks_mut::<Q2_ELEMS_PER_BYTE>();
    for (dst, &byte) in out_quads.iter_mut().zip(qs.iter()) {
        dst[0] = decode_q2_lut(byte) * d;
        dst[1] = decode_q2_lut(byte >> 2) * d;
        dst[2] = decode_q2_lut(byte >> 4) * d;
        dst[3] = decode_q2_lut(byte >> 6) * d;
    }
}

#[inline]
fn dot_packed_2bit_qs_simd(d: f32, qs: &[u8], x: &[f32]) -> f32 {
    let mut acc = f32x8::splat(ZERO_F32);
    let (qs_pairs, _) = qs.as_chunks::<Q2_BYTES_PER_SIMD>();
    let (x_chunks, _) = x.as_chunks::<SIMD_LANES>();
    for (&[b0, b1], &xv) in qs_pairs.iter().zip(x_chunks.iter()) {
        let w = [
            decode_q2_lut(b0),
            decode_q2_lut(b0 >> 2),
            decode_q2_lut(b0 >> 4),
            decode_q2_lut(b0 >> 6),
            decode_q2_lut(b1),
            decode_q2_lut(b1 >> 2),
            decode_q2_lut(b1 >> 4),
            decode_q2_lut(b1 >> 6),
        ];
        acc += f32x8::new(w) * f32x8::new(xv);
    }
    acc.reduce_add() * d
}

fn quantize_packed_2bit_slice(
    src: &[f32],
    allow_plus_two: bool,
    dst_d: &mut [u8],
    dst_qs: &mut [u8],
) {
    let mut max_neg = ZERO_F32;
    let mut max_pos = ZERO_F32;
    for &v in src {
        if v < ZERO_F32 {
            max_neg = max_neg.max(-v);
        } else {
            max_pos = max_pos.max(v);
        }
    }
    let raw_scale = if allow_plus_two {
        max_neg.max(max_pos / TWO_F32)
    } else {
        max_neg.max(max_pos)
    };
    let d_bits = f32_to_f16_bits(raw_scale);
    let d_bytes = d_bits.to_le_bytes();
    if let [b0, b1, ..] = dst_d {
        *b0 = d_bytes[0];
        *b1 = d_bytes[1];
    }
    let eff_d = f16_bits_to_f32(d_bits);
    let inv_d = if eff_d > ZERO_F32 {
        POS_ONE_F32 / eff_d
    } else {
        ZERO_F32
    };
    let (quads, _) = src.as_chunks::<Q2_ELEMS_PER_BYTE>();
    for (out_b, &q) in dst_qs.iter_mut().zip(quads.iter()) {
        let c0 = quantize_q2_code(q[0], inv_d, allow_plus_two);
        let c1 = quantize_q2_code(q[1], inv_d, allow_plus_two);
        let c2 = quantize_q2_code(q[2], inv_d, allow_plus_two);
        let c3 = quantize_q2_code(q[3], inv_d, allow_plus_two);
        *out_b = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
    }
}

/// Dequantizes a single mainline `Q2_0` (group-64) block (`18 B` -> `64` floats).
#[inline]
pub fn dequant_q2_0_block(src: &[u8; Q2_0_BLOCK_BYTES], out: &mut [f32; Q2_0_BLOCK_ELEMS]) {
    let d = decode_le_f16([src[0], src[1]]);
    dequant_packed_2bit_qs(d, &src[SCALE_F16_BYTES..], out);
}

/// Quantizes `64` floats into a mainline `Q2_0` block (`18 B`) using symmetric ternary codes
/// `{-1, 0, +1}` (codes `{0, 1, 2}`, matching `Ternary-Bonsai`).
#[must_use]
pub fn quantize_q2_0_ternary_block(src: &[f32; Q2_0_BLOCK_ELEMS]) -> [u8; Q2_0_BLOCK_BYTES] {
    let mut out = [0u8; Q2_0_BLOCK_BYTES];
    let (d_slice, qs_slice) = out.split_at_mut(SCALE_F16_BYTES);
    quantize_packed_2bit_slice(src, false, d_slice, qs_slice);
    out
}

/// Quantizes `64` floats into a mainline `Q2_0` block (`18 B`) allowing full 2-bit codes
/// `{-1, 0, +1, +2}` (codes `{0, 1, 2, 3}`).
#[must_use]
pub fn quantize_q2_0_block(src: &[f32; Q2_0_BLOCK_ELEMS]) -> [u8; Q2_0_BLOCK_BYTES] {
    let mut out = [0u8; Q2_0_BLOCK_BYTES];
    let (d_slice, qs_slice) = out.split_at_mut(SCALE_F16_BYTES);
    quantize_packed_2bit_slice(src, true, d_slice, qs_slice);
    out
}

/// SIMD inner product of a mainline `Q2_0` block (`18 B`) against `64` `f32` activations.
#[inline]
#[must_use]
pub fn dot_q2_0_block_simd(src: &[u8; Q2_0_BLOCK_BYTES], x: &[f32; Q2_0_BLOCK_ELEMS]) -> f32 {
    let d = decode_le_f16([src[0], src[1]]);
    dot_packed_2bit_qs_simd(d, &src[SCALE_F16_BYTES..], x)
}

/// Dequantizes a single `PrismML` `PQ2_0` (group-128) block (`34 B` -> `128` floats).
#[inline]
pub fn dequant_pq2_0_block(src: &[u8; PQ2_0_BLOCK_BYTES], out: &mut [f32; PQ2_0_BLOCK_ELEMS]) {
    let d = decode_le_f16([src[0], src[1]]);
    dequant_packed_2bit_qs(d, &src[SCALE_F16_BYTES..], out);
}

/// Quantizes `128` floats into a `PrismML` `PQ2_0` block (`34 B`) using symmetric ternary codes
/// `{-1, 0, +1}` (codes `{0, 1, 2}`).
#[must_use]
pub fn quantize_pq2_0_ternary_block(src: &[f32; PQ2_0_BLOCK_ELEMS]) -> [u8; PQ2_0_BLOCK_BYTES] {
    let mut out = [0u8; PQ2_0_BLOCK_BYTES];
    let (d_slice, qs_slice) = out.split_at_mut(SCALE_F16_BYTES);
    quantize_packed_2bit_slice(src, false, d_slice, qs_slice);
    out
}

/// Quantizes `128` floats into a `PrismML` `PQ2_0` block (`34 B`) using full 2-bit codes `{-1, 0, +1, +2}`.
#[must_use]
pub fn quantize_pq2_0_block(src: &[f32; PQ2_0_BLOCK_ELEMS]) -> [u8; PQ2_0_BLOCK_BYTES] {
    let mut out = [0u8; PQ2_0_BLOCK_BYTES];
    let (d_slice, qs_slice) = out.split_at_mut(SCALE_F16_BYTES);
    quantize_packed_2bit_slice(src, true, d_slice, qs_slice);
    out
}

/// SIMD inner product of a `PrismML` `PQ2_0` block (`34 B`) against `128` `f32` activations.
#[inline]
#[must_use]
pub fn dot_pq2_0_block_simd(src: &[u8; PQ2_0_BLOCK_BYTES], x: &[f32; PQ2_0_BLOCK_ELEMS]) -> f32 {
    let d = decode_le_f16([src[0], src[1]]);
    dot_packed_2bit_qs_simd(d, &src[SCALE_F16_BYTES..], x)
}

/// Dequantizes a single `PrismML` `PTQ1_0` block (`28 B` -> `128` floats, `1.75 bpw`).
#[inline]
pub fn dequant_ptq1_0_block(src: &[u8; PTQ1_0_BLOCK_BYTES], out: &mut [f32; PTQ1_0_BLOCK_ELEMS]) {
    let d = decode_le_f16([src[PTQ1_0_D_OFFSET], src[PTQ1_0_D_OFFSET + 1]]);
    let qs = &src[..PTQ1_0_QS_BYTES];
    let qh = &src[PTQ1_0_QH_OFFSET..PTQ1_0_QH_OFFSET + PTQ1_0_QH_BYTES];
    let mut out_idx = 0usize;
    let mut j = 0usize;
    for &stage_c in &PTQ1_0_STAGES {
        while j + stage_c <= PTQ1_0_QS_BYTES {
            if let Some(qs_chunk) = qs.get(j..j + stage_c) {
                for &p3 in &PTQ1_0_POW3[..PTQ1_QS_TRITS_PER_BYTE] {
                    for &qs_byte in qs_chunk {
                        if let Some(slot) = out.get_mut(out_idx) {
                            *slot = decode_ptq1_trit(qs_byte, p3) * d;
                        }
                        out_idx += 1;
                    }
                }
            }
            j += stage_c;
        }
    }
    for &p3 in &PTQ1_0_POW3[..PTQ1_QH_TRITS_PER_BYTE] {
        for &qh_byte in qh {
            if let Some(slot) = out.get_mut(out_idx) {
                *slot = decode_ptq1_trit(qh_byte, p3) * d;
            }
            out_idx += 1;
        }
    }
}

/// Quantizes `128` floats into a single `PrismML` `PTQ1_0` block (`28 B`, `1.75 bpw`).
#[must_use]
pub fn quantize_ptq1_0_block(src: &[f32; PTQ1_0_BLOCK_ELEMS]) -> [u8; PTQ1_0_BLOCK_BYTES] {
    let mut max_abs = ZERO_F32;
    for &v in src {
        max_abs = max_abs.max(v.abs());
    }
    let d_bits = f32_to_f16_bits(max_abs);
    let eff_d = f16_bits_to_f32(d_bits);
    let inv_d = if eff_d > ZERO_F32 {
        POS_ONE_F32 / eff_d
    } else {
        ZERO_F32
    };
    let mut trits = [1u8; PTQ1_0_BLOCK_ELEMS];
    for (dst, &val) in trits.iter_mut().zip(src.iter()) {
        *dst = quantize_trit_code(val, inv_d);
    }

    let mut out = [0u8; PTQ1_0_BLOCK_BYTES];
    let mut src_base = 0usize;
    let mut j = 0usize;
    let trit_at = |idx: usize| -> u8 {
        match trits.get(idx) {
            Some(&val) => val,
            None => 1,
        }
    };
    for &stage_c in &PTQ1_0_STAGES {
        while j + stage_c <= PTQ1_0_QS_BYTES {
            for m in 0..stage_c {
                let pack = [
                    trit_at(src_base + m),
                    trit_at(src_base + stage_c + m),
                    trit_at(src_base + 2 * stage_c + m),
                    trit_at(src_base + 3 * stage_c + m),
                    trit_at(src_base + 4 * stage_c + m),
                ];
                if let Some(dst) = out.get_mut(j + m) {
                    *dst = encode_ptq1_5_trits(pack);
                }
            }
            src_base += PTQ1_QS_TRITS_PER_BYTE * stage_c;
            j += stage_c;
        }
    }
    for h in 0..PTQ1_0_QH_BYTES {
        let pack = [
            trit_at(src_base + h),
            trit_at(src_base + PTQ1_0_QH_BYTES + h),
            trit_at(src_base + 2 * PTQ1_0_QH_BYTES + h),
            trit_at(src_base + 3 * PTQ1_0_QH_BYTES + h),
        ];
        if let Some(dst) = out.get_mut(PTQ1_0_QH_OFFSET + h) {
            *dst = encode_ptq1_4_trits(pack);
        }
    }
    let d_bytes = d_bits.to_le_bytes();
    out[PTQ1_0_D_OFFSET] = d_bytes[0];
    out[PTQ1_0_D_OFFSET + 1] = d_bytes[1];
    out
}

/// SIMD inner product of a `PrismML` `PTQ1_0` block (`28 B`) against `128` `f32` activations.
#[inline]
#[must_use]
pub fn dot_ptq1_0_block_simd(src: &[u8; PTQ1_0_BLOCK_BYTES], x: &[f32; PTQ1_0_BLOCK_ELEMS]) -> f32 {
    let mut deq = [ZERO_F32; PTQ1_0_BLOCK_ELEMS];
    dequant_ptq1_0_block(src, &mut deq);
    let mut acc = f32x8::splat(ZERO_F32);
    let (w_chunks, _) = deq.as_chunks::<SIMD_LANES>();
    let (x_chunks, _) = x.as_chunks::<SIMD_LANES>();
    for (&wv, &xv) in w_chunks.iter().zip(x_chunks.iter()) {
        acc += f32x8::new(wv) * f32x8::new(xv);
    }
    acc.reduce_add()
}

fn validate_row_io(dtype: GgufTensorType, raw: &[u8], elems: usize, label: &str) -> Result<()> {
    let (block_elems, _, _) = dtype.block_traits();
    if elems == 0 || !elems.is_multiple_of(block_elems) {
        return Err(Error::InvalidShape(format!(
            "{label} requires non-zero length divisible by {block_elems} for {dtype:?}, got {elems}"
        )));
    }
    if dtype == GgufTensorType::Q2_0 {
        validate_q2_0_tensor_byte_len(elems, raw.len())?;
    } else {
        let expected = dtype.byte_len_for_numel(elems)?;
        if raw.len() != expected {
            return Err(Error::InvalidShape(format!(
                "{label} byte length {} != expected {expected} for {dtype:?} ({elems} elems)",
                raw.len()
            )));
        }
    }
    Ok(())
}

/// Dequantizes a row of `Q2_0` blocks (`18 B / 64 elems`) into `out`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Tensor`] on misaligned length or legacy group-128 mismatch.
pub fn dequant_q2_0_row(src: &[u8], out: &mut [f32]) -> Result<()> {
    validate_row_io(GgufTensorType::Q2_0, src, out.len(), "dequant_q2_0_row")?;
    let (raw_blocks, _) = src.as_chunks::<Q2_0_BLOCK_BYTES>();
    let (out_blocks, _) = out.as_chunks_mut::<Q2_0_BLOCK_ELEMS>();
    for (rb, ob) in raw_blocks.iter().zip(out_blocks.iter_mut()) {
        dequant_q2_0_block(rb, ob);
    }
    Ok(())
}

/// Dequantizes a row of `PQ2_0` blocks (`34 B / 128 elems`) into `out`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on misaligned or mismatched lengths.
pub fn dequant_pq2_0_row(src: &[u8], out: &mut [f32]) -> Result<()> {
    validate_row_io(GgufTensorType::Pq2_0, src, out.len(), "dequant_pq2_0_row")?;
    let (raw_blocks, _) = src.as_chunks::<PQ2_0_BLOCK_BYTES>();
    let (out_blocks, _) = out.as_chunks_mut::<PQ2_0_BLOCK_ELEMS>();
    for (rb, ob) in raw_blocks.iter().zip(out_blocks.iter_mut()) {
        dequant_pq2_0_block(rb, ob);
    }
    Ok(())
}

/// Dequantizes a row of `PTQ1_0` blocks (`28 B / 128 elems`) into `out`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on misaligned or mismatched lengths.
pub fn dequant_ptq1_0_row(src: &[u8], out: &mut [f32]) -> Result<()> {
    validate_row_io(GgufTensorType::Ptq1_0, src, out.len(), "dequant_ptq1_0_row")?;
    let (raw_blocks, _) = src.as_chunks::<PTQ1_0_BLOCK_BYTES>();
    let (out_blocks, _) = out.as_chunks_mut::<PTQ1_0_BLOCK_ELEMS>();
    for (rb, ob) in raw_blocks.iter().zip(out_blocks.iter_mut()) {
        dequant_ptq1_0_block(rb, ob);
    }
    Ok(())
}

/// Dequantizes a row of `Q1_0` blocks (`18 B / 128 elems`) into `out`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on misaligned or mismatched lengths.
pub fn dequant_q1_0_row(src: &[u8], out: &mut [f32]) -> Result<()> {
    validate_row_io(GgufTensorType::Q1_0, src, out.len(), "dequant_q1_0_row")?;
    let (raw_blocks, _) = src.as_chunks::<Q1_0_BLOCK_BYTES>();
    let (out_blocks, _) = out.as_chunks_mut::<Q1_0_BLOCK_ELEMS>();
    for (rb, ob) in raw_blocks.iter().zip(out_blocks.iter_mut()) {
        dequant_q1_0_block(rb, ob);
    }
    Ok(())
}

/// Computes the SIMD dot product of a `Q2_0` weight row with `x`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Tensor`] on length or legacy-type-42 mismatch.
pub fn dot_q2_0_f32(raw_row: &[u8], x: &[f32]) -> Result<f32> {
    validate_row_io(GgufTensorType::Q2_0, raw_row, x.len(), "dot_q2_0_f32")?;
    let (raw_blocks, _) = raw_row.as_chunks::<Q2_0_BLOCK_BYTES>();
    let (x_blocks, _) = x.as_chunks::<Q2_0_BLOCK_ELEMS>();
    let mut sum = ZERO_F32;
    for (rb, xb) in raw_blocks.iter().zip(x_blocks.iter()) {
        sum += dot_q2_0_block_simd(rb, xb);
    }
    Ok(sum)
}

/// Computes the SIMD dot product of a `PQ2_0` weight row with `x`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on length mismatch.
pub fn dot_pq2_0_f32(raw_row: &[u8], x: &[f32]) -> Result<f32> {
    validate_row_io(GgufTensorType::Pq2_0, raw_row, x.len(), "dot_pq2_0_f32")?;
    let (raw_blocks, _) = raw_row.as_chunks::<PQ2_0_BLOCK_BYTES>();
    let (x_blocks, _) = x.as_chunks::<PQ2_0_BLOCK_ELEMS>();
    let mut sum = ZERO_F32;
    for (rb, xb) in raw_blocks.iter().zip(x_blocks.iter()) {
        sum += dot_pq2_0_block_simd(rb, xb);
    }
    Ok(sum)
}

/// Computes the SIMD dot product of a `PTQ1_0` weight row with `x`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on length mismatch.
pub fn dot_ptq1_0_f32(raw_row: &[u8], x: &[f32]) -> Result<f32> {
    validate_row_io(GgufTensorType::Ptq1_0, raw_row, x.len(), "dot_ptq1_0_f32")?;
    let (raw_blocks, _) = raw_row.as_chunks::<PTQ1_0_BLOCK_BYTES>();
    let (x_blocks, _) = x.as_chunks::<PTQ1_0_BLOCK_ELEMS>();
    let mut sum = ZERO_F32;
    for (rb, xb) in raw_blocks.iter().zip(x_blocks.iter()) {
        sum += dot_ptq1_0_block_simd(rb, xb);
    }
    Ok(sum)
}

/// Computes the SIMD dot product of a `Q1_0` weight row with `x`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on length mismatch.
pub fn dot_q1_0_f32(raw_row: &[u8], x: &[f32]) -> Result<f32> {
    validate_row_io(GgufTensorType::Q1_0, raw_row, x.len(), "dot_q1_0_f32")?;
    let (raw_blocks, _) = raw_row.as_chunks::<Q1_0_BLOCK_BYTES>();
    let (x_blocks, _) = x.as_chunks::<Q1_0_BLOCK_ELEMS>();
    let mut sum = ZERO_F32;
    for (rb, xb) in raw_blocks.iter().zip(x_blocks.iter()) {
        sum += dot_q1_0_block_simd(rb, xb);
    }
    Ok(sum)
}

/// Matrix-vector product `y = W * x` for any `PrismML` bonsai tensor type (`Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] if `dtype` is unsupported or
/// dimensions/byte lengths mismatch.
pub fn qmv_bonsai_f32(
    dtype: GgufTensorType,
    weights: &[u8],
    x: &[f32],
    out_y: &mut [f32],
) -> Result<()> {
    let out_rows = out_y.len();
    let in_cols = x.len();
    if out_rows == 0 || in_cols == 0 {
        return Err(Error::InvalidShape(format!(
            "qmv_bonsai_f32 requires non-empty dims (out={out_rows}, in={in_cols})"
        )));
    }
    let row_bytes = dtype.byte_len_for_numel(in_cols)?;
    let expected_bytes = row_bytes
        .checked_mul(out_rows)
        .ok_or_else(|| Error::InvalidShape("qmv_bonsai_f32 weight byte overflow".to_owned()))?;
    if weights.len() != expected_bytes {
        return Err(Error::InvalidShape(format!(
            "qmv_bonsai_f32 weight bytes {} != expected {expected_bytes} for {dtype:?} [{out_rows}, {in_cols}]",
            weights.len()
        )));
    }
    for (row_idx, dst) in out_y.iter_mut().enumerate() {
        let start = row_idx * row_bytes;
        let row_slice = weights
            .get(start..start + row_bytes)
            .ok_or_else(|| Error::InvalidShape("qmv_bonsai_f32 row out of bounds".to_owned()))?;
        *dst = match dtype {
            GgufTensorType::Q1_0 => dot_q1_0_f32(row_slice, x)?,
            GgufTensorType::Q2_0 => dot_q2_0_f32(row_slice, x)?,
            GgufTensorType::Pq2_0 => dot_pq2_0_f32(row_slice, x)?,
            GgufTensorType::Ptq1_0 => dot_ptq1_0_f32(row_slice, x)?,
            other => {
                return Err(Error::InvalidArgument(format!(
                    "qmv_bonsai_f32 does not support GgufTensorType::{other:?}"
                )));
            }
        };
    }
    Ok(())
}

/// Quantizes a dense `f32` matrix `[out_rows, in_cols]` into contiguous `Q2_0` ternary blocks.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_cols` is not divisible by `64` or `matrix.len() != out_rows * in_cols`.
pub fn quantize_matrix_q2_0_ternary(
    matrix: &[f32],
    out_rows: usize,
    in_cols: usize,
) -> Result<Vec<u8>> {
    if in_cols == 0
        || !in_cols.is_multiple_of(Q2_0_BLOCK_ELEMS)
        || matrix.len() != out_rows * in_cols
    {
        return Err(Error::InvalidShape(format!(
            "quantize_matrix_q2_0_ternary shape mismatch: len={}, out={out_rows}, in={in_cols}",
            matrix.len()
        )));
    }
    let blocks = matrix.len().div_euclid(Q2_0_BLOCK_ELEMS);
    let mut out = Vec::with_capacity(blocks * Q2_0_BLOCK_BYTES);
    let (chunks, _) = matrix.as_chunks::<Q2_0_BLOCK_ELEMS>();
    for blk in chunks {
        out.extend_from_slice(&quantize_q2_0_ternary_block(blk));
    }
    Ok(out)
}

/// Quantizes a dense `f32` matrix `[out_rows, in_cols]` into contiguous `PQ2_0` ternary blocks.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_cols` is not divisible by `128` or length mismatches.
pub fn quantize_matrix_pq2_0_ternary(
    matrix: &[f32],
    out_rows: usize,
    in_cols: usize,
) -> Result<Vec<u8>> {
    if in_cols == 0
        || !in_cols.is_multiple_of(PQ2_0_BLOCK_ELEMS)
        || matrix.len() != out_rows * in_cols
    {
        return Err(Error::InvalidShape(format!(
            "quantize_matrix_pq2_0_ternary shape mismatch: len={}, out={out_rows}, in={in_cols}",
            matrix.len()
        )));
    }
    let blocks = matrix.len().div_euclid(PQ2_0_BLOCK_ELEMS);
    let mut out = Vec::with_capacity(blocks * PQ2_0_BLOCK_BYTES);
    let (chunks, _) = matrix.as_chunks::<PQ2_0_BLOCK_ELEMS>();
    for blk in chunks {
        out.extend_from_slice(&quantize_pq2_0_ternary_block(blk));
    }
    Ok(out)
}

/// Quantizes a dense `f32` matrix `[out_rows, in_cols]` into contiguous `PTQ1_0` blocks (`1.75 bpw`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_cols` is not divisible by `128` or length mismatches.
pub fn quantize_matrix_ptq1_0(matrix: &[f32], out_rows: usize, in_cols: usize) -> Result<Vec<u8>> {
    if in_cols == 0
        || !in_cols.is_multiple_of(PTQ1_0_BLOCK_ELEMS)
        || matrix.len() != out_rows * in_cols
    {
        return Err(Error::InvalidShape(format!(
            "quantize_matrix_ptq1_0 shape mismatch: len={}, out={out_rows}, in={in_cols}",
            matrix.len()
        )));
    }
    let blocks = matrix.len().div_euclid(PTQ1_0_BLOCK_ELEMS);
    let mut out = Vec::with_capacity(blocks * PTQ1_0_BLOCK_BYTES);
    let (chunks, _) = matrix.as_chunks::<PTQ1_0_BLOCK_ELEMS>();
    for blk in chunks {
        out.extend_from_slice(&quantize_ptq1_0_block(blk));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptq1_0_base3_packing_is_exhaustive_lossless_for_all_243_and_81_combinations() {
        for t0 in 0..3u8 {
            for t1 in 0..3u8 {
                for t2 in 0..3u8 {
                    for t3 in 0..3u8 {
                        for t4 in 0..3u8 {
                            let byte = encode_ptq1_5_trits([t0, t1, t2, t3, t4]);
                            let expect = [t0, t1, t2, t3, t4];
                            for (n, &exp) in expect.iter().enumerate() {
                                let got = decode_ptq1_trit(byte, PTQ1_0_POW3[n]);
                                let exp_f = PTQ1_0_TRIT_LUT[usize::from(exp)];
                                assert!(
                                    (got - exp_f).abs() < 1e-6,
                                    "5-trit mismatch at {expect:?} n={n}: got {got}, exp {exp_f}"
                                );
                            }
                        }
                    }
                }
            }
        }
        for t0 in 0..3u8 {
            for t1 in 0..3u8 {
                for t2 in 0..3u8 {
                    for t3 in 0..3u8 {
                        let byte = encode_ptq1_4_trits([t0, t1, t2, t3]);
                        let expect = [t0, t1, t2, t3];
                        for (n, &exp) in expect.iter().enumerate() {
                            let got = decode_ptq1_trit(byte, PTQ1_0_POW3[n]);
                            let exp_f = PTQ1_0_TRIT_LUT[usize::from(exp)];
                            assert!(
                                (got - exp_f).abs() < 1e-6,
                                "4-trit mismatch at {expect:?} n={n}: got {got}, exp {exp_f}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn idx_f32(i: usize) -> f32 {
        match u16::try_from(i) {
            Ok(v) => f32::from(v),
            Err(_overflow) => 0.0,
        }
    }

    #[test]
    fn q2_0_pq2_0_ptq1_0_q1_0_exact_roundtrip_and_simd_dot_parity() -> Result<()> {
        let scale = 0.25_f32;
        let mut q2_src = [0.0_f32; Q2_0_BLOCK_ELEMS];
        let mut x64 = [0.0_f32; Q2_0_BLOCK_ELEMS];
        for (i, (q_slot, x_slot)) in q2_src.iter_mut().zip(x64.iter_mut()).enumerate() {
            *q_slot = Q2_0_CODE_LUT[i % 4] * scale;
            *x_slot = (idx_f32(i) * 0.13).sin();
        }
        let q2_blk = quantize_q2_0_block(&q2_src);
        let mut q2_deq = [0.0_f32; Q2_0_BLOCK_ELEMS];
        dequant_q2_0_block(&q2_blk, &mut q2_deq);
        for (a, b) in q2_src.iter().zip(q2_deq.iter()) {
            assert!((a - b).abs() < 1e-5, "Q2_0 roundtrip: {a} vs {b}");
        }
        let ref_dot64: f32 = q2_deq.iter().zip(x64.iter()).map(|(w, x)| w * x).sum();
        let simd_dot64 = dot_q2_0_f32(&q2_blk, &x64)?;
        assert!((ref_dot64 - simd_dot64).abs() < 1e-5);

        let mut src128 = [0.0_f32; PQ2_0_BLOCK_ELEMS];
        let mut x128 = [0.0_f32; PQ2_0_BLOCK_ELEMS];
        for (i, (s_slot, x_slot)) in src128.iter_mut().zip(x128.iter_mut()).enumerate() {
            *s_slot = PTQ1_0_TRIT_LUT[i % 3] * scale;
            *x_slot = (idx_f32(i) * 0.17).cos();
        }
        let pq2_blk = quantize_pq2_0_ternary_block(&src128);
        let mut pq2_deq = [0.0_f32; PQ2_0_BLOCK_ELEMS];
        dequant_pq2_0_block(&pq2_blk, &mut pq2_deq);
        for (a, b) in src128.iter().zip(pq2_deq.iter()) {
            assert!((a - b).abs() < 1e-5, "PQ2_0 roundtrip: {a} vs {b}");
        }
        let ref_pq2: f32 = pq2_deq.iter().zip(x128.iter()).map(|(w, x)| w * x).sum();
        assert!((ref_pq2 - dot_pq2_0_f32(&pq2_blk, &x128)?).abs() < 1e-5);

        let ptq_blk = quantize_ptq1_0_block(&src128);
        let mut ptq_deq = [0.0_f32; PTQ1_0_BLOCK_ELEMS];
        dequant_ptq1_0_block(&ptq_blk, &mut ptq_deq);
        for (a, b) in src128.iter().zip(ptq_deq.iter()) {
            assert!((a - b).abs() < 1e-5, "PTQ1_0 roundtrip: {a} vs {b}");
        }
        let ref_ptq: f32 = ptq_deq.iter().zip(x128.iter()).map(|(w, x)| w * x).sum();
        assert!((ref_ptq - dot_ptq1_0_f32(&ptq_blk, &x128)?).abs() < 1e-5);

        let mut q1_src = [0.0_f32; Q1_0_BLOCK_ELEMS];
        for (i, slot) in q1_src.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { scale } else { -scale };
        }
        let q1_blk = quantize_q1_0_block(&q1_src);
        let mut q1_deq = [0.0_f32; Q1_0_BLOCK_ELEMS];
        dequant_q1_0_block(&q1_blk, &mut q1_deq);
        for (a, b) in q1_src.iter().zip(q1_deq.iter()) {
            assert!((a - b).abs() < 1e-5, "Q1_0 roundtrip: {a} vs {b}");
        }
        let ref_q1: f32 = q1_deq.iter().zip(x128.iter()).map(|(w, x)| w * x).sum();
        assert!((ref_q1 - dot_q1_0_f32(&q1_blk, &x128)?).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn q2_0_row_rejects_deprecated_legacy_group128_byte_size() {
        let legacy_128_bytes = vec![0u8; PQ2_0_BLOCK_BYTES];
        let mut out = vec![0.0_f32; PQ2_0_BLOCK_ELEMS];
        let err = dequant_q2_0_row(&legacy_128_bytes, &mut out)
            .expect_err("Q2_0 must reject legacy 34 B / 128-elem payload");
        assert!(
            err.to_string().contains("legacy group-128"),
            "unexpected error: {err}"
        );
    }
}
