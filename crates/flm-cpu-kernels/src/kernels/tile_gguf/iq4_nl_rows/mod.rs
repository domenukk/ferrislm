//! Zero-copy contiguous 8-row, 4-row, 1-row, and 4×4 batched `IQ4_NL × Q8_1` GEMV/GEMM kernels
//! with software L1 prefetching, hardware 16-entry LUT decode (`vqtbl1q_s8` / `vpshufb`), and
//! hardware `FCVTL` / `F16C` scale widening.
//!
//! Operates directly on contiguous raw `18 B` (`IQ4_NL`) wire row slices with zero stack
//! pointer-transpose arrays, keeping routed MoE expert `down` projections strictly register-bound.

#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use half::f16;
use wide::{f32x4, i8x16, i32x4};

use super::fused::iq4_nl_codes;
use crate::{
    blocks::{KVALUES_IQ4NL, i32_to_f32},
    kernels::{
        simd::{I8x32, IntDot, load_i8x32, with_int_dot},
        tile_qmv::{Q8_1Block, TILE_LANES},
    },
    tier::CpuKernelTier,
};

/// Exact byte length of one raw `IQ4_NL` 32-element block (`2 B` `f16` scale + `16 B` nibbles).
pub const RAW_IQ4_NL_BLOCK_BYTES: usize = 18;
/// Output rows processed simultaneously per 8-row `IQ4_NL` GEMV tile (`8`).
pub const IQ4_TILE8_LANES: usize = 8;
/// Tokens processed simultaneously per 4-row × 4-token `IQ4_NL` GEMM tile (`4`).
pub const IQ4_GEMM_TOK_LANES: usize = 4;

#[cfg(target_arch = "x86_64")]
const IQ4_QS_BYTES: usize = 16;

#[inline]
fn decode_iq4_nl_block(blk: &[u8; RAW_IQ4_NL_BLOCK_BYTES], lut: i8x16) -> (u16, I8x32) {
    let [d0, d1, qs @ ..] = blk;
    (u16::from_le_bytes([*d0, *d1]), iq4_nl_codes(qs, lut))
}

#[inline]
fn f16x4(bits: [u16; TILE_LANES]) -> f32x4 {
    f32x4::new(bits.map(|b| f16::from_bits(b).to_f32()))
}

#[inline]
fn dot_iq4_nl_generic<D: IntDot, X: Q8_1Block>(dot: D, row: &[u8], x: &[X]) -> f32 {
    let (wc, _) = row.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let lut = i8x16::new(KVALUES_IQ4NL);
    let mut acc = 0.0f32;
    for (wb, xb) in wc.iter().zip(x.iter()) {
        let (d_bits, wq) = decode_iq4_nl_block(wb, lut);
        let wd = f16::from_bits(d_bits).to_f32();
        let prod = dot.dot32(i32x4::ZERO, wq, load_i8x32(xb.qs())).reduce_add();
        acc += (wd * xb.d()) * i32_to_f32(prod);
    }
    acc
}

#[inline]
fn rows4_iq4_nl_generic<D: IntDot, X: Q8_1Block>(
    dot: D,
    rows: [&[u8]; TILE_LANES],
    x: &[X],
) -> [f32; TILE_LANES] {
    let [r0, r1, r2, r3] = rows;
    let (c0, _) = r0.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let lut = i8x16::new(KVALUES_IQ4NL);
    let mut acc = f32x4::ZERO;
    for ((((b0, b1), b2), b3), xb) in c0.iter().zip(c1).zip(c2).zip(c3).zip(x) {
        let (d0, w0) = decode_iq4_nl_block(b0, lut);
        let (d1, w1) = decode_iq4_nl_block(b1, lut);
        let (d2, w2) = decode_iq4_nl_block(b2, lut);
        let (d3, w3) = decode_iq4_nl_block(b3, lut);
        let dots = dot.dot32_rows4(&[w0, w1, w2, w3], load_i8x32(xb.qs()));
        acc += (f16x4([d0, d1, d2, d3]) * f32x4::splat(xb.d())) * dots.round_float();
    }
    acc.to_array()
}

#[inline]
fn rows8_iq4_nl_generic<D: IntDot, X: Q8_1Block>(
    dot: D,
    rows: [&[u8]; IQ4_TILE8_LANES],
    x: &[X],
) -> [f32; IQ4_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let (c0, _) = r0.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c4, _) = r4.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c5, _) = r5.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c6, _) = r6.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c7, _) = r7.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let lut = i8x16::new(KVALUES_IQ4NL);
    let (mut acc_a, mut acc_b) = (f32x4::ZERO, f32x4::ZERO);
    for (idx, xb) in x.iter().enumerate() {
        let (Some(b0), Some(b1), Some(b2), Some(b3), Some(b4), Some(b5), Some(b6), Some(b7)) = (
            c0.get(idx),
            c1.get(idx),
            c2.get(idx),
            c3.get(idx),
            c4.get(idx),
            c5.get(idx),
            c6.get(idx),
            c7.get(idx),
        ) else {
            break;
        };
        let q = load_i8x32(xb.qs());
        let xd = f32x4::splat(xb.d());
        let ((d0, w0), (d1, w1), (d2, w2), (d3, w3)) = (
            decode_iq4_nl_block(b0, lut),
            decode_iq4_nl_block(b1, lut),
            decode_iq4_nl_block(b2, lut),
            decode_iq4_nl_block(b3, lut),
        );
        let ((d4, w4), (d5, w5), (d6, w6), (d7, w7)) = (
            decode_iq4_nl_block(b4, lut),
            decode_iq4_nl_block(b5, lut),
            decode_iq4_nl_block(b6, lut),
            decode_iq4_nl_block(b7, lut),
        );
        let da = dot.dot32_rows4(&[w0, w1, w2, w3], q);
        let db = dot.dot32_rows4(&[w4, w5, w6, w7], q);
        acc_a += (f16x4([d0, d1, d2, d3]) * xd) * da.round_float();
        acc_b += (f16x4([d4, d5, d6, d7]) * xd) * db.round_float();
    }
    let (la, lb) = (acc_a.to_array(), acc_b.to_array());
    [la[0], la[1], la[2], la[3], lb[0], lb[1], lb[2], lb[3]]
}

#[inline]
fn qmm_rows4_tok4_iq4_nl_generic<D: IntDot, X: Q8_1Block>(
    dot: D,
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; IQ4_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES],
) {
    let [r0, r1, r2, r3] = rows;
    let [x0_s, x1_s, x2_s, x3_s] = xs;
    let (c0, _) = r0.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c1, _) = r1.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c2, _) = r2.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let (c3, _) = r3.as_chunks::<RAW_IQ4_NL_BLOCK_BYTES>();
    let n_blocks = c0
        .len()
        .min(c1.len())
        .min(c2.len())
        .min(c3.len())
        .min(x0_s.len())
        .min(x1_s.len())
        .min(x2_s.len())
        .min(x3_s.len());
    let lut = i8x16::new(KVALUES_IQ4NL);
    let [init0, init1, init2, init3] = *acc;
    let mut a0 = f32x4::new(init0);
    let mut a1 = f32x4::new(init1);
    let mut a2 = f32x4::new(init2);
    let mut a3 = f32x4::new(init3);
    for idx in 0..n_blocks {
        let (Some(b0), Some(b1), Some(b2), Some(b3)) =
            (c0.get(idx), c1.get(idx), c2.get(idx), c3.get(idx))
        else {
            break;
        };
        let (Some(xt0), Some(xt1), Some(xt2), Some(xt3)) =
            (x0_s.get(idx), x1_s.get(idx), x2_s.get(idx), x3_s.get(idx))
        else {
            break;
        };
        let ((d0, w0), (d1, w1), (d2, w2), (d3, w3)) = (
            decode_iq4_nl_block(b0, lut),
            decode_iq4_nl_block(b1, lut),
            decode_iq4_nl_block(b2, lut),
            decode_iq4_nl_block(b3, lut),
        );
        let ws = [w0, w1, w2, w3];
        let wd = f16x4([d0, d1, d2, d3]);
        a0 +=
            (wd * f32x4::splat(xt0.d())) * dot.dot32_rows4(&ws, load_i8x32(xt0.qs())).round_float();
        a1 +=
            (wd * f32x4::splat(xt1.d())) * dot.dot32_rows4(&ws, load_i8x32(xt1.qs())).round_float();
        a2 +=
            (wd * f32x4::splat(xt2.d())) * dot.dot32_rows4(&ws, load_i8x32(xt2.qs())).round_float();
        a3 +=
            (wd * f32x4::splat(xt3.d())) * dot.dot32_rows4(&ws, load_i8x32(xt3.qs())).round_float();
    }
    *acc = [a0.to_array(), a1.to_array(), a2.to_array(), a3.to_array()];
}

/// Pure scalar single-row contiguous raw `IQ4_NL × Q8_1 -> f32` dot product reference.
#[must_use]
pub fn dot_row_iq4_nl_q8_1_scalar<X: Q8_1Block>(row: &[u8], x: &[X]) -> f32 {
    dot_iq4_nl_generic(crate::kernels::simd::Portable, row, x)
}

/// Pure scalar 8-row contiguous raw `IQ4_NL × Q8_1 -> [f32; 8]` GEMV reference.
#[must_use]
pub fn qmv_rows8_iq4_nl_q8_1_scalar<X: Q8_1Block>(
    rows: [&[u8]; IQ4_TILE8_LANES],
    x: &[X],
) -> [f32; IQ4_TILE8_LANES] {
    rows.map(|r| dot_row_iq4_nl_q8_1_scalar(r, x))
}

/// Pure scalar 4-row × 4-token contiguous raw `IQ4_NL × Q8_1 -> [[f32; 4]; 4]` GEMM reference.
#[must_use]
pub fn qmm_rows4_tok4_iq4_nl_q8_1_scalar<X: Q8_1Block>(
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; IQ4_GEMM_TOK_LANES],
) -> [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES] {
    let mut acc = [[0.0f32; TILE_LANES]; IQ4_GEMM_TOK_LANES];
    qmm_rows4_tok4_iq4_nl_generic(crate::kernels::simd::Portable, rows, xs, &mut acc);
    acc
}

/// Hardware-dispatched single-row contiguous raw `IQ4_NL × Q8_1 -> f32` dot product.
#[inline]
#[must_use]
pub fn dot_row_iq4_nl_q8_1_for_tier<X: Q8_1Block>(tier: CpuKernelTier, row: &[u8], x: &[X]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if let Some(v) = x86::try_dot1_iq4_nl(tier, row, x) {
        return v;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(v) = arm::try_dot1_iq4_nl(tier, row, x) {
        return v;
    }
    with_int_dot!(tier, |dot| dot_iq4_nl_generic(dot, row, x))
}

/// Hardware-dispatched 4-row contiguous raw `IQ4_NL × Q8_1 -> [f32; 4]` GEMV tile.
#[inline]
#[must_use]
pub fn qmv_rows4_iq4_nl_q8_1_for_tier<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[X],
) -> [f32; TILE_LANES] {
    #[cfg(target_arch = "x86_64")]
    if let Some(v) = x86::try_rows4_iq4_nl(tier, rows, x) {
        return v;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(v) = arm::try_rows4_iq4_nl(tier, rows, x) {
        return v;
    }
    with_int_dot!(tier, |dot| rows4_iq4_nl_generic(dot, rows, x))
}

/// Hardware-dispatched 8-row contiguous raw `IQ4_NL × Q8_1 -> [f32; 8]` GEMV tile.
#[inline]
#[must_use]
pub fn qmv_rows8_iq4_nl_q8_1_for_tier<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; IQ4_TILE8_LANES],
    x: &[X],
) -> [f32; IQ4_TILE8_LANES] {
    #[cfg(target_arch = "x86_64")]
    if let Some(v) = x86::try_rows8_iq4_nl(tier, rows, x) {
        return v;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(v) = arm::try_rows8_iq4_nl(tier, rows, x) {
        return v;
    }
    with_int_dot!(tier, |dot| rows8_iq4_nl_generic(dot, rows, x))
}

/// Hardware-dispatched 4-row × 4-token contiguous raw `IQ4_NL × Q8_1` accumulating GEMM tile.
#[inline]
pub fn qmm_rows4_tok4_iq4_nl_q8_1_acc_for_tier<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; IQ4_GEMM_TOK_LANES],
    acc: &mut [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES],
) {
    #[cfg(target_arch = "x86_64")]
    if x86::try_qmm_rows4_tok4_iq4_nl_acc(tier, rows, xs, acc) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if arm::try_qmm_rows4_tok4_iq4_nl_acc(tier, rows, xs, acc) {
        return;
    }
    with_int_dot!(tier, |dot| qmm_rows4_tok4_iq4_nl_generic(
        dot, rows, xs, acc
    ));
}

/// Hardware-dispatched 4-row × 4-token contiguous raw `IQ4_NL × Q8_1 -> [[f32; 4]; 4]` GEMM tile.
#[inline]
#[must_use]
pub fn qmm_rows4_tok4_iq4_nl_q8_1_for_tier<X: Q8_1Block>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    xs: [&[X]; IQ4_GEMM_TOK_LANES],
) -> [[f32; TILE_LANES]; IQ4_GEMM_TOK_LANES] {
    let mut acc = [[0.0f32; TILE_LANES]; IQ4_GEMM_TOK_LANES];
    qmm_rows4_tok4_iq4_nl_q8_1_acc_for_tier(tier, rows, xs, &mut acc);
    acc
}
