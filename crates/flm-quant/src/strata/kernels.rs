//! Raw-byte dequantizers and SIMD GEMV/GEMM kernels for Strata packs (`L189.A`).
//!
//! Covers `Q8_0`, `Q4_0`, `IQ4_NL`, `Q3_K`, `BF16`, `F16`, and `F32` trunk, latent `D`/`U`, and
//! routed expert rows with zero bounds-checked slice indexing.

use flm_common::{Error, Result};
use flm_cpu_kernels::blocks::BlockQ8_1;
use flm_simd::Q8_BLOCK_ELEMS;
use wide::{f32x8, i16x8, u32x8};

use crate::{
    calibration::quantizers::{i32_to_f32, round_clamp_i8, round_clamp_u8, unpack_scales_q3_k},
    convert::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_f16_bits},
    iq4_nl::{BLOCK_IQ4_NL_BYTES, KVALUES_IQ4NL},
    k_quants::{BLOCK_Q3_K_BYTES, BlockQ8_K, QK_K},
};

/// GGUF tensor type ID for `F32` (`0`).
pub const STRATA_TYPE_F32: u32 = 0;
/// GGUF tensor type ID for `F16` (`1`).
pub const STRATA_TYPE_F16: u32 = 1;
/// GGUF tensor type ID for `Q4_0` (`2`).
pub const STRATA_TYPE_Q4_0: u32 = 2;
/// GGUF tensor type ID for `Q8_0` (`8`).
pub const STRATA_TYPE_Q8_0: u32 = 8;
/// GGUF tensor type ID for `Q3_K` (`11`).
pub const STRATA_TYPE_Q3_K: u32 = 11;
/// GGUF tensor type ID for `IQ4_NL` (`20`).
pub const STRATA_TYPE_IQ4_NL: u32 = 20;
/// GGUF tensor type ID for `I8` (`24`, used for `F8_E4M3` and `nvfp4x16` PLE tables).
pub const STRATA_TYPE_I8: u32 = 24;
/// GGUF tensor type ID for `BF16` (`30`).
pub const STRATA_TYPE_BF16: u32 = 30;
/// GGUF/GGML tensor type ID for `MXFP4` (`39`).
pub const STRATA_TYPE_MXFP4: u32 = crate::mxfp4_fp8::GGUF_MXFP4_TYPE_ID;
/// Strata/GGML tensor type ID for `NVFP4` (`40`).
pub const STRATA_TYPE_NVFP4: u32 = 40;

/// Exact raw wire byte length of a 32-element `Q8_0` block (`34 B`).
pub const BLOCK_Q8_0_RAW_BYTES: usize = 34;
/// Exact raw wire byte length of a 32-element `Q4_0` block (`18 B`).
pub const BLOCK_Q4_0_RAW_BYTES: usize = 18;

const BYTES_PER_16BIT: usize = 2;
const BYTES_PER_F32: usize = 4;
const Q4_QS_BYTES: usize = 16;
const LOW_NIBBLE_MASK: u8 = 0x0F;
const Q4_0_BIAS: i8 = 8;
const Q8_0_MAX_F32: f32 = 127.0;
const Q4_0_MAX_ABS_F32: f32 = 8.0;
const F32X8_LANES: usize = 8;
const BF16_TO_F32_SHIFT: u32 = 16;
const Q3_K_HM_BYTES: usize = 32;
const Q3_K_QS_BYTES: usize = 64;
const Q3_K_SCALE_BYTES: usize = 12;
const Q3_K_SUB_ELEMS: usize = 16;
const Q3_K_HALF_QS: usize = 32;

/// Compute the exact raw byte size of one row of `n_elems` values in `strata_type`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `strata_type` is unsupported or `n_elems` is misaligned.
pub fn strata_type_row_bytes(strata_type: u32, n_elems: usize) -> Result<usize> {
    let ggml_type = flm_safetensors::GgufTensorType::from_u32(strata_type).map_err(|err| {
        Error::InvalidShape(format!(
            "unsupported strata/GGUF tensor type id {strata_type}: {err}"
        ))
    })?;
    let (block_elems, _, block_bytes) = ggml_type.block_traits();
    if !n_elems.is_multiple_of(block_elems) {
        return Err(Error::InvalidShape(format!(
            "row length {n_elems} is not a multiple of block size {block_elems} for type {strata_type}"
        )));
    }
    n_elems
        .div_euclid(block_elems)
        .checked_mul(block_bytes)
        .ok_or_else(|| Error::InvalidShape("strata row byte count overflows usize".to_owned()))
}

/// Minimum weight bytes per worker (`64 KiB`) before widening a parallel `M == 1` GEMV (`L196.C`).
///
/// Prevents tiny projections (`inject [4, 10240]`, `alpha [48, 2560]`) from oversubscribing all
/// CCDs while allowing multi-megabyte sweeps to engage the full physical-core pool width.
pub const MIN_BYTES_PER_GEMV_WORKER: usize = 65_536;

/// Full physical-core worker count for Strata GEMV, GDN, and routed MoE sweeps (`L196.C`).
///
/// Matches the global [`flm_common::parallelism::CpuThreadPool`] width (`64` on 64C/128T 8-CCD Zen 4,
/// `8` on 8-core ARM64, or explicit `FLM_CPU_THREADS`), engaging every memory controller.
#[inline]
#[must_use]
pub fn strata_worker_count() -> usize {
    flm_common::parallelism::CpuThreadPool::global_num_threads().max(1)
}

/// Bandwidth-scaled worker count capped smoothly by `total_bytes / MIN_BYTES_PER_GEMV_WORKER` (`L196.C`).
#[inline]
#[must_use]
pub fn strata_worker_count_for_bytes(total_bytes: usize) -> usize {
    let pool = strata_worker_count();
    if total_bytes < MIN_BYTES_PER_GEMV_WORKER || pool <= 1 {
        return 1;
    }
    pool.min(total_bytes.div_euclid(MIN_BYTES_PER_GEMV_WORKER).max(1))
}

/// Physical-core-scaled worker count (`<= 64`) for `M > 1` batched Strata GEMMs and 48-head GDN (`L195.C`).
#[inline]
#[must_use]
pub fn strata_gemm_worker_count(m: usize) -> usize {
    if m <= 1 {
        strata_worker_count()
    } else {
        flm_common::parallelism::CpuThreadPool::global_num_threads().max(1)
    }
}

#[inline]
fn iq4_nl_lookup(nib: u8) -> i8 {
    KVALUES_IQ4NL
        .get(usize::from(nib & LOW_NIBBLE_MASK))
        .map_or(0i8, |&v| v)
}

#[inline]
fn split_q3_k_block(blk: &[u8; BLOCK_Q3_K_BYTES]) -> (&[u8], &[u8], [i8; 16], f32) {
    let (hm, rest1) = blk.split_at(Q3_K_HM_BYTES);
    let (qs, rest2) = rest1.split_at(Q3_K_QS_BYTES);
    let (sc_raw, d_raw) = rest2.split_at(Q3_K_SCALE_BYTES);
    let mut scale_arr = [0u8; Q3_K_SCALE_BYTES];
    scale_arr.copy_from_slice(sc_raw);
    let d_bits = match d_raw {
        [b0, b1, ..] => u16::from_le_bytes([*b0, *b1]),
        _ => 0,
    };
    (
        hm,
        qs,
        unpack_scales_q3_k(&scale_arr),
        f16_bits_to_f32(d_bits),
    )
}

/// Dequantize a raw `Q8_0` row (`34 B` per `32` elements) into `out`.
pub fn dequant_q8_0_row_raw(raw: &[u8], out: &mut [f32]) {
    let (blocks, _) = raw.as_chunks::<BLOCK_Q8_0_RAW_BYTES>();
    let (dst_chunks, _) = out.as_chunks_mut::<Q8_BLOCK_ELEMS>();
    for (blk, dst) in blocks.iter().zip(dst_chunks.iter_mut()) {
        let [d0, d1, qs_u8 @ ..] = blk;
        let d = f16_bits_to_f32(u16::from_le_bytes([*d0, *d1]));
        let qs: &[i8] = bytemuck::cast_slice(qs_u8);
        for (y, &q) in dst.iter_mut().zip(qs.iter()) {
            *y = d * f32::from(q);
        }
    }
}

/// Dequantize a raw `Q4_0` row (`18 B` per `32` elements, split-half nibbles) into `out`.
pub fn dequant_q4_0_row_raw(raw: &[u8], out: &mut [f32]) {
    let (blocks, _) = raw.as_chunks::<BLOCK_Q4_0_RAW_BYTES>();
    let (dst_chunks, _) = out.as_chunks_mut::<Q8_BLOCK_ELEMS>();
    for (blk, dst) in blocks.iter().zip(dst_chunks.iter_mut()) {
        let [d0, d1, qs @ ..] = blk;
        let d = f16_bits_to_f32(u16::from_le_bytes([*d0, *d1]));
        let (dst_lo, dst_hi) = dst.split_at_mut(Q4_QS_BYTES);
        for ((y_lo, y_hi), &b) in dst_lo.iter_mut().zip(dst_hi.iter_mut()).zip(qs.iter()) {
            let lo = (b & LOW_NIBBLE_MASK).cast_signed() - Q4_0_BIAS;
            let hi = (b >> 4).cast_signed() - Q4_0_BIAS;
            *y_lo = d * f32::from(lo);
            *y_hi = d * f32::from(hi);
        }
    }
}

/// Dequantize a raw `IQ4_NL` row (`18 B` per `32` elements, split-half codebook) into `out`.
pub fn dequant_iq4_nl_row_raw(raw: &[u8], out: &mut [f32]) {
    let (blocks, _) = raw.as_chunks::<BLOCK_IQ4_NL_BYTES>();
    let (dst_chunks, _) = out.as_chunks_mut::<Q8_BLOCK_ELEMS>();
    for (blk, dst) in blocks.iter().zip(dst_chunks.iter_mut()) {
        let [d0, d1, qs @ ..] = blk;
        let d = f16_bits_to_f32(u16::from_le_bytes([*d0, *d1]));
        let (dst_lo, dst_hi) = dst.split_at_mut(Q4_QS_BYTES);
        for ((y_lo, y_hi), &b) in dst_lo.iter_mut().zip(dst_hi.iter_mut()).zip(qs.iter()) {
            *y_lo = d * f32::from(iq4_nl_lookup(b & LOW_NIBBLE_MASK));
            *y_hi = d * f32::from(iq4_nl_lookup(b >> 4));
        }
    }
}

/// Dequantize a raw `Q3_K` row (`110 B` per `256` elements, exact `ggml-quants.c` layout) into `out`.
pub fn dequant_q3_k_row_raw(raw: &[u8], out: &mut [f32]) {
    let (blocks, _) = raw.as_chunks::<BLOCK_Q3_K_BYTES>();
    let (dst_chunks, _) = out.as_chunks_mut::<QK_K>();
    for (blk, dst) in blocks.iter().zip(dst_chunks.iter_mut()) {
        let (hm, qs, sc, d_all) = split_q3_k_block(blk);
        let (hm0, hm1) = hm.split_at(Q3_K_SUB_ELEMS);
        let (sc_pairs, _) = sc.as_chunks::<2>();
        let (dst_pairs, _) = dst.as_chunks_mut::<Q3_K_HALF_QS>();
        let mut m = 1u8;
        for (half_idx, q_half) in qs.as_chunks::<Q3_K_HALF_QS>().0.iter().enumerate() {
            let (qh0, qh1) = q_half.split_at(Q3_K_SUB_ELEMS);
            let mut shift = 0u32;
            for step in 0..4usize {
                let pair_idx = half_idx * 4 + step;
                if let (Some(&[sc0, sc1]), Some(dst32)) =
                    (sc_pairs.get(pair_idx), dst_pairs.get_mut(pair_idx))
                {
                    let (d_out0, d_out1) = dst32.split_at_mut(Q3_K_SUB_ELEMS);
                    let dl0 = d_all * f32::from(sc0);
                    for ((y, &qb), &hb) in d_out0.iter_mut().zip(qh0.iter()).zip(hm0.iter()) {
                        let q2 = ((qb >> shift) & 3).cast_signed();
                        let h_sub = if (hb & m) != 0 { 0i8 } else { 4i8 };
                        *y = dl0 * f32::from(q2 - h_sub);
                    }
                    let dl1 = d_all * f32::from(sc1);
                    for ((y, &qb), &hb) in d_out1.iter_mut().zip(qh1.iter()).zip(hm1.iter()) {
                        let q2 = ((qb >> shift) & 3).cast_signed();
                        let h_sub = if (hb & m) != 0 { 0i8 } else { 4i8 };
                        *y = dl1 * f32::from(q2 - h_sub);
                    }
                }
                shift += 2;
                m = m.wrapping_shl(1);
            }
        }
    }
}

/// Dequantize a little-endian `BF16` row into `out`.
pub fn dequant_bf16_row_le(raw: &[u8], out: &mut [f32]) {
    let (w_chunks, w_rem) = raw.as_chunks::<16>();
    let (dst_chunks, dst_rem) = out.as_chunks_mut::<F32X8_LANES>();
    for (dst, wb) in dst_chunks.iter_mut().zip(w_chunks.iter()) {
        *dst = widen_bf16x8(wb).to_array();
    }
    let (pairs, _) = w_rem.as_chunks::<BYTES_PER_16BIT>();
    for (dst, pair) in dst_rem.iter_mut().zip(pairs.iter()) {
        *dst = bf16_bits_to_f32(u16::from_le_bytes(*pair));
    }
}

/// Dequantize a little-endian `F16` row into `out`.
pub fn dequant_f16_row_le(raw: &[u8], out: &mut [f32]) {
    let (pairs, _) = raw.as_chunks::<BYTES_PER_16BIT>();
    for (dst, pair) in out.iter_mut().zip(pairs.iter()) {
        *dst = f16_bits_to_f32(u16::from_le_bytes(*pair));
    }
}

/// Dequantize a little-endian `F32` row into `out`.
pub fn dequant_f32_row_le(raw: &[u8], out: &mut [f32]) {
    let (quads, _) = raw.as_chunks::<BYTES_PER_F32>();
    for (dst, quad) in out.iter_mut().zip(quads.iter()) {
        *dst = f32::from_le_bytes(*quad);
    }
}

/// Quantize an `f32` row (multiple of `32`) into raw 34-byte `Q8_0` blocks.
#[must_use]
pub fn quantize_q8_0_row_raw(src: &[f32]) -> Vec<u8> {
    let (chunks, _) = src.as_chunks::<Q8_BLOCK_ELEMS>();
    let mut out = Vec::with_capacity(chunks.len() * BLOCK_Q8_0_RAW_BYTES);
    for chunk in chunks {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_bits = if amax > 0.0 && amax.is_finite() {
            f32_to_f16_bits(amax / Q8_0_MAX_F32)
        } else {
            0
        };
        let d = f16_bits_to_f32(d_bits);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_bits.to_le_bytes());
        for &v in chunk {
            out.push(round_clamp_i8(v * inv, -127, 127).cast_unsigned());
        }
    }
    out
}

/// Quantize an `f32` row (multiple of `32`) into raw 18-byte `Q4_0` blocks (split-half nibbles).
#[must_use]
pub fn quantize_q4_0_row_raw(src: &[f32]) -> Vec<u8> {
    let (chunks, _) = src.as_chunks::<Q8_BLOCK_ELEMS>();
    let mut out = Vec::with_capacity(chunks.len() * BLOCK_Q4_0_RAW_BYTES);
    for chunk in chunks {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_bits = if amax > 0.0 && amax.is_finite() {
            f32_to_f16_bits(amax / Q4_0_MAX_ABS_F32)
        } else {
            0
        };
        let d = f16_bits_to_f32(d_bits);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_bits.to_le_bytes());
        let (src_lo, src_hi) = chunk.split_at(Q4_QS_BYTES);
        for (&v_lo, &v_hi) in src_lo.iter().zip(src_hi.iter()) {
            let lo = round_clamp_u8(v_lo.mul_add(inv, Q4_0_MAX_ABS_F32), 15);
            let hi = round_clamp_u8(v_hi.mul_add(inv, Q4_0_MAX_ABS_F32), 15);
            out.push((lo & LOW_NIBBLE_MASK) | ((hi & LOW_NIBBLE_MASK) << 4));
        }
    }
    out
}

/// Hardware-dispatched whole-row SIMD dot product of one raw `Q8_0` row against [`BlockQ8_1`] (`L196.C`).
#[inline]
#[must_use]
pub fn vec_dot_q8_0_raw_q8_1(row_bytes: &[u8], x_q8_1: &[BlockQ8_1]) -> f32 {
    flm_cpu_kernels::active_table().dot_row_q8_0_q8_1(row_bytes, x_q8_1)
}

/// Hardware-dispatched whole-row SIMD dot product of one raw `Q4_0` row against [`BlockQ8_1`] (`L196.C`).
#[inline]
#[must_use]
pub fn vec_dot_q4_0_raw_q8_1(row_bytes: &[u8], x_q8_1: &[BlockQ8_1]) -> f32 {
    flm_cpu_kernels::active_table().dot_row_q4_0_q8_1(row_bytes, x_q8_1)
}

/// Hardware-dispatched whole-row SIMD dot product of one raw `IQ4_NL` row against [`BlockQ8_1`].
#[inline]
#[must_use]
pub fn vec_dot_iq4_nl_raw_q8_1(row_bytes: &[u8], x_q8_1: &[BlockQ8_1]) -> f32 {
    flm_cpu_kernels::active_table().dot_row_iq4_nl_q8_1(row_bytes, x_q8_1)
}

#[inline]
fn dot_q3_lane8(qh8: [u8; 8], hm8: [u8; 8], xq8: [i8; 8], shift: u32, m: u8) -> i16x8 {
    let qv = i16x8::new([
        i16::from((qh8[0] >> shift) & 3) | (i16::from((hm8[0] & m) != 0) << 2),
        i16::from((qh8[1] >> shift) & 3) | (i16::from((hm8[1] & m) != 0) << 2),
        i16::from((qh8[2] >> shift) & 3) | (i16::from((hm8[2] & m) != 0) << 2),
        i16::from((qh8[3] >> shift) & 3) | (i16::from((hm8[3] & m) != 0) << 2),
        i16::from((qh8[4] >> shift) & 3) | (i16::from((hm8[4] & m) != 0) << 2),
        i16::from((qh8[5] >> shift) & 3) | (i16::from((hm8[5] & m) != 0) << 2),
        i16::from((qh8[6] >> shift) & 3) | (i16::from((hm8[6] & m) != 0) << 2),
        i16::from((qh8[7] >> shift) & 3) | (i16::from((hm8[7] & m) != 0) << 2),
    ]);
    let xv = i16x8::new([
        i16::from(xq8[0]),
        i16::from(xq8[1]),
        i16::from(xq8[2]),
        i16::from(xq8[3]),
        i16::from(xq8[4]),
        i16::from(xq8[5]),
        i16::from(xq8[6]),
        i16::from(xq8[7]),
    ]);
    qv * xv
}

#[inline]
fn dot_q3_sub16(
    qh: &[u8; Q3_K_SUB_ELEMS],
    hm: &[u8; Q3_K_SUB_ELEMS],
    xq: &[i8; Q3_K_SUB_ELEMS],
    shift: u32,
    m: u8,
) -> i32 {
    // Max magnitude per lane is 7 * 128 = 896; sum of 16 lanes <= 14,336 < i16::MAX (32,767).
    let ([qa, qb], _) = qh.as_chunks::<8>() else {
        return 0;
    };
    let ([ha, hb], _) = hm.as_chunks::<8>() else {
        return 0;
    };
    let ([xa, xb], _) = xq.as_chunks::<8>() else {
        return 0;
    };
    let sum8: [i16; 8] =
        (dot_q3_lane8(*qa, *ha, *xa, shift, m) + dot_q3_lane8(*qb, *hb, *xb, shift, m)).to_array();
    let [s0, s1, s2, s3, s4, s5, s6, s7] = sum8;
    i32::from(s0)
        + i32::from(s1)
        + i32::from(s2)
        + i32::from(s3)
        + i32::from(s4)
        + i32::from(s5)
        + i32::from(s6)
        + i32::from(s7)
}

/// Fast integer dot product of one raw `Q3_K` row against [`BlockQ8_K`] using `bsums` subtraction.
#[inline]
#[must_use]
pub fn vec_dot_q3_k_raw_q8_k(row_bytes: &[u8], x_q8_k: &[BlockQ8_K]) -> f32 {
    let (w_blocks, _) = row_bytes.as_chunks::<BLOCK_Q3_K_BYTES>();
    let mut total = 0.0f32;
    for (blk, x) in w_blocks.iter().zip(x_q8_k.iter()) {
        if x.d == 0.0 {
            continue;
        }
        let (hm, qs, sc, d_w) = split_q3_k_block(blk);
        let ([hm0, hm1], _) = hm.as_chunks::<Q3_K_SUB_ELEMS>() else {
            continue;
        };
        let (sc_pairs, _) = sc.as_chunks::<2>();
        let (bs_pairs, _) = x.bsums.as_chunks::<2>();
        let (x_pairs, _) = x.qs.as_chunks::<Q3_K_HALF_QS>();
        let mut block_sum = 0i32;
        let mut m = 1u8;
        for (half_idx, q_half) in qs.as_chunks::<Q3_K_HALF_QS>().0.iter().enumerate() {
            let ([qh0, qh1], _) = q_half.as_chunks::<Q3_K_SUB_ELEMS>() else {
                continue;
            };
            let mut shift = 0u32;
            for step in 0..4usize {
                let pair_idx = half_idx * 4 + step;
                if let (Some(&[sc0, sc1]), Some(&[bs0, bs1]), Some(x32)) = (
                    sc_pairs.get(pair_idx),
                    bs_pairs.get(pair_idx),
                    x_pairs.get(pair_idx),
                ) && let ([x0, x1], _) = x32.as_chunks::<Q3_K_SUB_ELEMS>()
                {
                    let signed0 = dot_q3_sub16(qh0, hm0, x0, shift, m) - 4 * i32::from(bs0);
                    let signed1 = dot_q3_sub16(qh1, hm1, x1, shift, m) - 4 * i32::from(bs1);
                    block_sum += i32::from(sc0) * signed0 + i32::from(sc1) * signed1;
                }
                shift += 2;
                m = m.wrapping_shl(1);
            }
        }
        total += (d_w * x.d) * i32_to_f32(block_sum);
    }
    total
}

/// Fused `Q3_K` expert `gate` + `up` + `SwiGLU` sweep (`out[r] = silu(gate[r] . x) * (up[r] . x)`).
pub fn q3_k_gate_up_swiglu_rows_q8_k(
    gate_bytes: &[u8],
    up_bytes: &[u8],
    row_bytes: usize,
    x_q8_k: &[BlockQ8_K],
    out: &mut [f32],
) {
    super::tiled_experts::q3_k_gate_up_swiglu_rows_q8_k_tiled(
        gate_bytes, up_bytes, row_bytes, x_q8_k, out,
    );
}

/// `IQ4_NL` expert `down` sweep (`out[r] = down[r] . h_q8_1`).
pub fn iq4_nl_down_rows_q8_1(
    down_bytes: &[u8],
    row_bytes: usize,
    h_q8_1: &[BlockQ8_1],
    out: &mut [f32],
) {
    super::tiled_experts::iq4_nl_down_rows_q8_1_tiled(down_bytes, row_bytes, h_q8_1, out);
}

#[inline]
fn widen_bf16x8(bytes16: &[u8; 16]) -> f32x8 {
    let raw_u16: [u16; F32X8_LANES] = bytemuck::cast(*bytes16);
    let u = u32x8::new(raw_u16.map(|v| u32::from(u16::from_le(v)) << BF16_TO_F32_SHIFT));
    bytemuck::cast(u)
}

pub use flm_cpu_kernels::{GDN_FAST_STATE_DIM, GdnHeadStepParams, MAX_BF16_STACK_COLS};

/// Hardware-dispatched L1D-tiled `s = 128` Gated `DeltaNet` recurrence step (`L195.C`, `L196.C`).
#[inline]
pub fn gdn_update_head_s128(state_h: &mut [f32], step: GdnHeadStepParams<'_>, y_h: &mut [f32]) {
    flm_cpu_kernels::active_table().gdn_update_head_s128(state_h, step, y_h);
}

/// Hardware-dispatched SIMD L2-normalization of `rows` heads of width `cols` (`L196.C`).
#[inline]
pub fn gdn_l2_norm_heads_simd(
    data: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
    post_scale: f32,
) {
    flm_cpu_kernels::active_table().gdn_l2_norm_heads(data, rows, cols, eps, post_scale);
}

/// Hardware-dispatched vectorized Hyper-Connection stream mixing (`L195.C`, `L196.C`).
#[inline]
pub fn hc_mix_streams(
    xn: &[f32],
    up: &[f32],
    streams: usize,
    width: usize,
    inv_hc: f32,
    mixed_out: &mut [f32],
) {
    flm_cpu_kernels::active_table().hc_mix_streams(xn, up, streams, width, inv_hc, mixed_out);
}

/// Hardware-dispatched `F32 -> BF16` round-to-nearest-even row conversion (`VCVTNE2PS2BF16`, `L196.C`).
#[inline]
pub fn quantize_row_bf16(src: &[f32], dst_bf16: &mut [u16]) {
    flm_cpu_kernels::active_table().quantize_f32_to_bf16(src, dst_bf16);
}

/// Hardware-dispatched single-row `BF16 × BF16 -> F32` dot product (`VDPBF16PS` / `BFDOT`, `L196.C`).
#[inline]
#[must_use]
pub fn dot_bf16_row_bf16(row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    flm_cpu_kernels::active_table().dot_bf16_bf16(row_bytes, x_bf16)
}

/// Parallel hardware-dispatched 8-row `BF16 × BF16 -> F32` GEMV (`VDPBF16PS` / `BFDOT`), 0-ULP
/// bit-identical to [`gemm_bf16_act`] (`L196.C`).
pub fn gemv_bf16_act(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_bf16: &[u16],
    y: &mut [f32],
) {
    super::tiled_q8_q4::gemv_bf16_act_tiled(weights, in_cols, out_rows, x_bf16, y);
}

/// Parallel L2-blocked `4 × 4` `BF16 × BF16 -> F32` GEMM (`VDPBF16PS` / `BFDOT`, `L196.C`).
pub fn gemm_bf16_act(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x_bf16: &[u16],
    y: &mut [f32],
) {
    if m == 0 || out_rows == 0 || in_cols == 0 {
        return;
    }
    if m == 1 {
        gemv_bf16_act(weights, in_cols, out_rows, x_bf16, y);
        return;
    }
    super::tiled_q8_q4::gemm_bf16_act_tiled(weights, in_cols, out_rows, m, x_bf16, y);
}

/// Hardware-dispatched SIMD dot product of one little-endian `BF16` weight row against `f32` `x` (`L195.C`).
#[inline]
#[must_use]
pub fn dot_bf16_row_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    flm_cpu_kernels::active_table().dot_bf16_f32(row_bytes, x)
}

/// Parallel hardware-dispatched `BF16 × F32 -> F32` GEMV (`y = W @ x`), bit-identical to [`gemm_bf16_f32`].
pub fn gemv_bf16_f32(weights: &[u8], in_cols: usize, out_rows: usize, x: &[f32], y: &mut [f32]) {
    super::tiled_q8_q4::gemv_bf16_f32_tiled(weights, in_cols, out_rows, x, y);
}

/// Parallel multi-token `BF16` GEMM (`y[m, out_rows] = x[m, in_cols] @ W[out_rows, in_cols]^T`).
pub fn gemm_bf16_f32(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x: &[f32],
    y: &mut [f32],
) {
    if m == 0 || out_rows == 0 || in_cols == 0 {
        return;
    }
    if m == 1 {
        gemv_bf16_f32(weights, in_cols, out_rows, x, y);
        return;
    }
    super::tiled_q8_q4::gemm_bf16_f32_tiled(weights, in_cols, out_rows, m, x, y);
}

/// Fused single-barrier active-group down-projection `xl[a] = (D[g_a] @ x) * inv_scale`.
pub fn gemv_active_groups_d(
    d_slices: &[&[u8]],
    in_cols: usize,
    ell: usize,
    is_q4: bool,
    x_q8_1: &[BlockQ8_1],
    inv_scale: Option<&[f32]>,
    out_packed: &mut [f32],
) {
    super::tiled_q8_q4::gemv_active_groups_d_tiled(
        d_slices, in_cols, ell, is_q4, x_q8_1, inv_scale, out_packed,
    );
}

/// Fused single-barrier active-group up-projection `out[r] = sum_a dot(U[g_a, r], yl_q8_1[a])`.
pub fn gemv_active_groups_u(
    u_slices: &[&[u8]],
    ell: usize,
    out_rows: usize,
    is_q4: bool,
    yl_packed_q8_1: &[BlockQ8_1],
    out: &mut [f32],
) {
    super::tiled_q8_q4::gemv_active_groups_u_tiled(
        u_slices,
        ell,
        out_rows,
        is_q4,
        yl_packed_q8_1,
        out,
    );
}

/// Parallel hardware-dispatched (`Avx512Vnni` / `NeonDotprod`) `Q8_0 × Q8_1 -> F32` GEMV.
pub fn gemv_q8_0_q8_1(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    super::tiled_q8_q4::gemv_q8_0_q8_1_tiled(weights, in_cols, out_rows, x_q8_1, y);
}

/// Parallel multi-token `Q8_0 × Q8_1 -> F32` GEMM (`y[m, out_rows]`).
pub fn gemm_q8_0_q8_1(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    super::tiled_q8_q4::gemm_q8_0_q8_1_tiled(weights, in_cols, out_rows, m, x_q8_1, y);
}

/// Parallel hardware-dispatched `Q4_0 × Q8_1 -> F32` GEMV.
pub fn gemv_q4_0_q8_1(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    super::tiled_q8_q4::gemv_q4_0_q8_1_tiled(weights, in_cols, out_rows, x_q8_1, y);
}

/// Parallel multi-token `Q4_0 × Q8_1 -> F32` GEMM (`y[m, out_rows]`).
pub fn gemm_q4_0_q8_1(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    super::tiled_q8_q4::gemm_q4_0_q8_1_tiled(weights, in_cols, out_rows, m, x_q8_1, y);
}

/// Parallel `IQ4_NL × Q8_1 -> F32` GEMV.
pub fn gemv_iq4_nl_q8_1(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) {
    super::tiled_experts::gemv_iq4_nl_q8_1_tiled(weights, in_cols, out_rows, x_q8_1, y);
}

/// Parallel `Q8_0 × F32 -> F32` GEMV matching GPU `moe_kquant` unquantized `SwiGLU` `down_proj` (`L195.C`).
pub fn gemv_q8_0_f32(weights: &[u8], in_cols: usize, out_rows: usize, x: &[f32], y: &mut [f32]) {
    super::tiled_q8_q4::gemv_block_f32_tiled(weights, in_cols, out_rows, false, x, y);
}

/// Parallel multi-token `Q8_0 × F32 -> F32` GEMM (`L195.C`).
pub fn gemm_q8_0_f32(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x: &[f32],
    y: &mut [f32],
) {
    super::tiled_q8_q4::gemm_block_f32_tiled(weights, in_cols, out_rows, m, false, x, y);
}

/// Parallel `Q4_0 × F32 -> F32` GEMV matching GPU `moe_kquant` unquantized `SwiGLU` `down_proj` (`L195.C`).
pub fn gemv_q4_0_f32(weights: &[u8], in_cols: usize, out_rows: usize, x: &[f32], y: &mut [f32]) {
    super::tiled_q8_q4::gemv_block_f32_tiled(weights, in_cols, out_rows, true, x, y);
}

/// Parallel multi-token `Q4_0 × F32 -> F32` GEMM (`L195.C`).
pub fn gemm_q4_0_f32(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    m: usize,
    x: &[f32],
    y: &mut [f32],
) {
    super::tiled_q8_q4::gemm_block_f32_tiled(weights, in_cols, out_rows, m, true, x, y);
}

/// Parallel `Q3_K × Q8_K -> F32` GEMV.
pub fn gemv_q3_k_q8_k(
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_q8_k: &[BlockQ8_K],
    y: &mut [f32],
) {
    super::tiled_experts::gemv_q3_k_q8_k_tiled(weights, in_cols, out_rows, x_q8_k, y);
}
