//! Hardware-accelerated `BF16` SIMD GEMV/GEMM tile kernels (`L195.C`, `L196.C`).
//!
//! Dispatches across runtime-detected SIMD tiers with zero heap allocations:
//! - `x86_64` `avx512bf16`: hardware `VCVTNE2PS2BF16` + 8-row/4-row/4×4 `VDPBF16PS` (`_mm512_dpbf16_ps`)
//!   with software L1 prefetching, both in single-pass pre-converted `BF16` mode (`*_bf16_bf16_*`)
//!   and dual-term high-precision `F32` mode (`*_bf16_f32_*`, `rel_l2 < 5e-6`).
//! - `x86_64` `avx512f+bw+vl+fma`: 8-row/4-row/4×4 ZMM register-widened FMA fallback.
//! - `x86_64` `avx2+fma`: 4-row/4×2 YMM register-widened FMA fallback.
//! - `aarch64` `neon+bf16`: hardware 8-row/4-row/4×4 `BFDOT` with clean 4-row/4×4 NEON `FMLA` fallback.
//! - Portable / `Scalar` / `wasm32`: safe `wide::f32x8` SIMD and pure scalar references.
//!
//! Every tier preserves identical per-`(row, token)` IEEE-754 reduction order across single-row,
//! 4-row, 8-row, and multi-token GEMM entry points so prefill matches decode bit-for-bit.

#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86_bf16;
#[cfg(target_arch = "x86_64")]
mod x86_fma;

use wide::{bytemuck::cast, f32x8, u32x8};

use crate::{kernels::tile_qmv::TILE_LANES, tier::CpuKernelTier};

/// Bytes per `BF16` element (`2`).
pub const BF16_ELEM_BYTES: usize = 2;
/// Output rows evaluated simultaneously by 8-row `BF16` GEMV kernels (`8`).
pub const BF16_TILE8_LANES: usize = 8;
/// Maximum `BF16` elements per single stack strip (`8,192` `u16`s = `16 KiB`, strictly within L1D
/// and `clippy::large_stack_arrays`). Two strips cover `K <= 16,384` with zero heap allocation.
pub const MAX_BF16_STACK_COLS: usize = 8_192;

/// `f32` lanes per `256`-bit / portable SIMD step (`8`).
pub(super) const LANES_8: usize = 8;
/// `BF16` bytes per `8`-lane step (`16`).
pub(super) const BF16_CHUNK_16B: usize = LANES_8 * BF16_ELEM_BYTES;
/// Bit shift converting `BF16` bits (`u16`) to IEEE-754 `F32` bits (`u32`).
pub(super) const BF16_TO_F32_SHIFT: u32 = 16;

const F32_EXP_MASK: u32 = 0x7F80_0000;
const F32_MANT_MASK: u32 = 0x007F_FFFF;
const BF16_QUIET_NAN_BIT: u32 = 0x0040_0000;
const BF16_RNE_BIAS: u32 = 0x0000_7FFF;
const LOW_U16_MASK: u32 = 0x0000_FFFF;

#[inline]
pub(super) const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << BF16_TO_F32_SHIFT)
}

#[inline]
pub(super) const fn bf16_pair_to_f32(pair: [u8; BF16_ELEM_BYTES]) -> f32 {
    bf16_bits_to_f32(u16::from_le_bytes(pair))
}

/// Convert one `f32` scalar to IEEE-754 round-to-nearest-even `BF16` bits (flushing `f32`
/// subnormals to signed zero and quietening NaNs to match `VCVTNE2PS2BF16` / `BFCVTN`).
#[inline]
#[must_use]
pub const fn f32_to_bf16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = bits & F32_EXP_MASK;
    if exp == 0 {
        return ((bits >> BF16_TO_F32_SHIFT) & LOW_U16_MASK) as u16;
    }
    if exp == F32_EXP_MASK {
        let out_bits = if (bits & F32_MANT_MASK) != 0 {
            bits | BF16_QUIET_NAN_BIT
        } else {
            bits
        };
        return ((out_bits >> BF16_TO_F32_SHIFT) & LOW_U16_MASK) as u16;
    }
    let lsb = (bits >> BF16_TO_F32_SHIFT) & 1;
    let rounded = bits.wrapping_add(BF16_RNE_BIAS + lsb);
    ((rounded >> BF16_TO_F32_SHIFT) & LOW_U16_MASK) as u16
}

/// Decompose one `f32` into two `BF16` terms `(hi, lo)` such that `f32(hi) + f32(lo)` captures
/// 16 bits of mantissa (`|x - (hi + lo)| <= 2^-16 |x|` for normal finite inputs).
#[inline]
#[must_use]
pub const fn split_f32_to_bf16_pair(val: f32) -> (u16, u16) {
    let hi = f32_to_bf16_rne(val);
    let hi_bits = (hi as u32) << BF16_TO_F32_SHIFT;
    if (hi_bits & F32_EXP_MASK) == F32_EXP_MASK {
        return (hi, 0);
    }
    let rem = val - f32::from_bits(hi_bits);
    (hi, f32_to_bf16_rne(rem))
}

/// Pure scalar `f32 -> bf16` round-to-nearest-even slice conversion.
#[inline]
pub fn quantize_f32_to_bf16_scalar(src: &[f32], dst: &mut [u16]) {
    for (out, &val) in dst.iter_mut().zip(src.iter()) {
        *out = f32_to_bf16_rne(val);
    }
}

/// Pure scalar dual-term `f32 -> (bf16_hi, bf16_lo)` slice decomposition.
#[inline]
pub fn split_f32_to_bf16_pair_scalar(src: &[f32], dst_hi: &mut [u16], dst_lo: &mut [u16]) {
    for ((oh, ol), &val) in dst_hi.iter_mut().zip(dst_lo.iter_mut()).zip(src.iter()) {
        let (hi, lo) = split_f32_to_bf16_pair(val);
        *oh = hi;
        *ol = lo;
    }
}

#[inline]
pub(crate) fn widen_bf16x8_portable(bytes16: &[u8; BF16_CHUNK_16B]) -> f32x8 {
    let raw_u16: [u16; LANES_8] = cast(*bytes16);
    let u = u32x8::new(raw_u16.map(|v| u32::from(u16::from_le(v)) << BF16_TO_F32_SHIFT));
    cast(u)
}

#[inline]
pub(crate) fn widen_bf16_u16x8_portable(vals: &[u16; LANES_8]) -> f32x8 {
    let u = u32x8::new(vals.map(|v| u32::from(v) << BF16_TO_F32_SHIFT));
    cast(u)
}

#[inline]
pub(crate) const fn pairwise_sum8(v: [f32; LANES_8]) -> f32 {
    let s0 = v[0] + v[4];
    let s1 = v[1] + v[5];
    let s2 = v[2] + v[6];
    let s3 = v[3] + v[7];
    (s0 + s2) + (s1 + s3)
}

#[inline]
pub(crate) fn dot_bf16_tail_scalar(w_rem: &[u8], x_rem: &[f32], mut acc: f32) -> f32 {
    let (pairs, _) = w_rem.as_chunks::<BF16_ELEM_BYTES>();
    for (&pair, &xv) in pairs.iter().zip(x_rem.iter()) {
        acc = bf16_pair_to_f32(pair).mul_add(xv, acc);
    }
    acc
}

#[inline]
pub(crate) fn dot_bf16_u16_tail_scalar(w_rem: &[u8], x_rem: &[u16], mut acc: f32) -> f32 {
    let (pairs, _) = w_rem.as_chunks::<BF16_ELEM_BYTES>();
    for (&pair, &xb) in pairs.iter().zip(x_rem.iter()) {
        acc = bf16_pair_to_f32(pair).mul_add(bf16_bits_to_f32(xb), acc);
    }
    acc
}

#[inline]
pub(super) fn common_cols(row_bytes_len: usize, x_len: usize) -> usize {
    row_bytes_len.div_euclid(BF16_ELEM_BYTES).min(x_len)
}

#[inline]
pub(super) fn min_rows_cols<const NR: usize, const NT: usize, X>(
    rows: &[&[u8]; NR],
    x_rows: &[&[X]; NT],
) -> usize {
    let mut cols = usize::MAX;
    for r in rows {
        cols = cols.min(r.len().div_euclid(BF16_ELEM_BYTES));
    }
    for xt in x_rows {
        cols = cols.min(xt.len());
    }
    if cols == usize::MAX { 0 } else { cols }
}

/// Pure scalar `BF16 × F32` single-row reference dot product.
#[must_use]
pub fn dot_bf16_f32_scalar(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = common_cols(row_bytes.len(), x.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x.get(..cols)) else {
        return 0.0;
    };
    dot_bf16_tail_scalar(w_s, x_s, 0.0)
}

/// Pure scalar 4-row `BF16 × F32` GEMV reference.
#[must_use]
pub fn qmv_tile_bf16_f32_scalar(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
    rows.map(|r| dot_bf16_f32_scalar(r, x))
}

/// Pure scalar 8-row `BF16 × F32` GEMV reference.
#[must_use]
pub fn qmv_tile8_bf16_f32_scalar(
    rows: [&[u8]; BF16_TILE8_LANES],
    x: &[f32],
) -> [f32; BF16_TILE8_LANES] {
    rows.map(|r| dot_bf16_f32_scalar(r, x))
}

/// Pure scalar 4-row × `NT`-token `BF16 × F32` GEMM reference.
#[must_use]
pub fn qmm_tile_bf16_f32_scalar<const NT: usize>(
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> [[f32; TILE_LANES]; NT] {
    x_rows.map(|xt| qmv_tile_bf16_f32_scalar(rows, xt))
}

/// Pure scalar `BF16 × BF16 -> F32` single-row reference dot product.
#[must_use]
pub fn dot_bf16_bf16_scalar(row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_bf16.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x_bf16.get(..cols))
    else {
        return 0.0;
    };
    dot_bf16_u16_tail_scalar(w_s, x_s, 0.0)
}

/// Portable `wide::f32x8` single-row `BF16 × F32` dot product.
#[inline]
#[must_use]
pub fn dot_bf16_f32_portable(row_bytes: &[u8], x: &[f32]) -> f32 {
    let cols = common_cols(row_bytes.len(), x.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x.get(..cols)) else {
        return 0.0;
    };
    let (w_chunks, w_rem) = w_s.as_chunks::<BF16_CHUNK_16B>();
    let (x_chunks, x_rem) = x_s.as_chunks::<LANES_8>();
    let mut acc = f32x8::ZERO;
    for (wb, xb) in w_chunks.iter().zip(x_chunks.iter()) {
        acc = widen_bf16x8_portable(wb).mul_add(f32x8::new(*xb), acc);
    }
    dot_bf16_tail_scalar(w_rem, x_rem, pairwise_sum8(acc.to_array()))
}

/// Portable `wide::f32x8` 4-row `BF16 × F32` tile GEMV.
#[inline]
#[must_use]
pub fn qmv_tile_bf16_f32_portable(rows: [&[u8]; TILE_LANES], x: &[f32]) -> [f32; TILE_LANES] {
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &[x]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(x_s)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x.get(..cols),
    ) else {
        return [0.0; TILE_LANES];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (xc, x_rem) = x_s.as_chunks::<LANES_8>();
    let (mut a0, mut a1, mut a2, mut a3) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
    for ((((b0, b1), b2), b3), xb) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc) {
        let xv = f32x8::new(*xb);
        a0 = widen_bf16x8_portable(b0).mul_add(xv, a0);
        a1 = widen_bf16x8_portable(b1).mul_add(xv, a1);
        a2 = widen_bf16x8_portable(b2).mul_add(xv, a2);
        a3 = widen_bf16x8_portable(b3).mul_add(xv, a3);
    }
    [
        dot_bf16_tail_scalar(rem0, x_rem, pairwise_sum8(a0.to_array())),
        dot_bf16_tail_scalar(rem1, x_rem, pairwise_sum8(a1.to_array())),
        dot_bf16_tail_scalar(rem2, x_rem, pairwise_sum8(a2.to_array())),
        dot_bf16_tail_scalar(rem3, x_rem, pairwise_sum8(a3.to_array())),
    ]
}

/// Portable `wide::f32x8` 8-row `BF16 × F32` tile GEMV (bit-identical to [`qmv_tile_bf16_f32_portable`]).
#[inline]
#[must_use]
pub fn qmv_tile8_bf16_f32_portable(
    rows: [&[u8]; BF16_TILE8_LANES],
    x: &[f32],
) -> [f32; BF16_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let lo = qmv_tile_bf16_f32_portable([r0, r1, r2, r3], x);
    let hi = qmv_tile_bf16_f32_portable([r4, r5, r6, r7], x);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

/// Portable `wide::f32x8` 4-row × `NT`-token `BF16 × F32` tile GEMM.
#[inline]
#[must_use]
pub fn qmm_tile_bf16_f32_portable<const NT: usize>(
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> [[f32; TILE_LANES]; NT] {
    if NT == 0 {
        return [[0.0; TILE_LANES]; NT];
    }
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &x_rows);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3)) =
        (r0.get(..wb), r1.get(..wb), r2.get(..wb), r3.get(..wb))
    else {
        return [[0.0; TILE_LANES]; NT];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let n_chunks = c0.len();

    let mut acc = [[f32x8::ZERO; TILE_LANES]; NT];
    for chunk_idx in 0..n_chunks {
        let (Some(b0), Some(b1), Some(b2), Some(b3)) = (
            c0.get(chunk_idx),
            c1.get(chunk_idx),
            c2.get(chunk_idx),
            c3.get(chunk_idx),
        ) else {
            break;
        };
        let v0 = widen_bf16x8_portable(b0);
        let v1 = widen_bf16x8_portable(b1);
        let v2 = widen_bf16x8_portable(b2);
        let v3 = widen_bf16x8_portable(b3);
        let x_off = chunk_idx * LANES_8;
        for (acc_t, xt) in acc.iter_mut().zip(x_rows.iter()) {
            if let Some(xb) = xt
                .get(x_off..x_off + LANES_8)
                .and_then(|s| s.first_chunk::<LANES_8>())
            {
                let xv = f32x8::new(*xb);
                acc_t[0] = v0.mul_add(xv, acc_t[0]);
                acc_t[1] = v1.mul_add(xv, acc_t[1]);
                acc_t[2] = v2.mul_add(xv, acc_t[2]);
                acc_t[3] = v3.mul_add(xv, acc_t[3]);
            }
        }
    }

    let tail_start = n_chunks * LANES_8;
    let mut out = [[0.0f32; TILE_LANES]; NT];
    for ((out_t, acc_t), xt) in out.iter_mut().zip(acc.iter()).zip(x_rows.iter()) {
        let x_rem = xt.get(tail_start..cols).unwrap_or(&[]);
        out_t[0] = dot_bf16_tail_scalar(rem0, x_rem, pairwise_sum8(acc_t[0].to_array()));
        out_t[1] = dot_bf16_tail_scalar(rem1, x_rem, pairwise_sum8(acc_t[1].to_array()));
        out_t[2] = dot_bf16_tail_scalar(rem2, x_rem, pairwise_sum8(acc_t[2].to_array()));
        out_t[3] = dot_bf16_tail_scalar(rem3, x_rem, pairwise_sum8(acc_t[3].to_array()));
    }
    out
}

/// Portable `wide::f32x8` single-row `BF16 × BF16 -> F32` dot product.
#[inline]
#[must_use]
pub fn dot_bf16_bf16_portable(row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    let cols = common_cols(row_bytes.len(), x_bf16.len());
    let (Some(w_s), Some(x_s)) = (row_bytes.get(..cols * BF16_ELEM_BYTES), x_bf16.get(..cols))
    else {
        return 0.0;
    };
    let (wc, w_rem) = w_s.as_chunks::<BF16_CHUNK_16B>();
    let (xc, x_rem) = x_s.as_chunks::<LANES_8>();
    let mut acc = f32x8::ZERO;
    for (wb, xb) in wc.iter().zip(xc.iter()) {
        acc = widen_bf16x8_portable(wb).mul_add(widen_bf16_u16x8_portable(xb), acc);
    }
    dot_bf16_u16_tail_scalar(w_rem, x_rem, pairwise_sum8(acc.to_array()))
}

/// Portable `wide::f32x8` 4-row `BF16 × BF16 -> [f32; 4]` tile GEMV.
#[inline]
#[must_use]
pub fn qmv_tile_bf16_bf16_portable(rows: [&[u8]; TILE_LANES], x_bf16: &[u16]) -> [f32; TILE_LANES] {
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &[x_bf16]);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3), Some(x_s)) = (
        r0.get(..wb),
        r1.get(..wb),
        r2.get(..wb),
        r3.get(..wb),
        x_bf16.get(..cols),
    ) else {
        return [0.0; TILE_LANES];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let (xc, x_rem) = x_s.as_chunks::<LANES_8>();
    let (mut a0, mut a1, mut a2, mut a3) = (f32x8::ZERO, f32x8::ZERO, f32x8::ZERO, f32x8::ZERO);
    for ((((b0, b1), b2), b3), xb) in c0.iter().zip(c1).zip(c2).zip(c3).zip(xc) {
        let xv = widen_bf16_u16x8_portable(xb);
        a0 = widen_bf16x8_portable(b0).mul_add(xv, a0);
        a1 = widen_bf16x8_portable(b1).mul_add(xv, a1);
        a2 = widen_bf16x8_portable(b2).mul_add(xv, a2);
        a3 = widen_bf16x8_portable(b3).mul_add(xv, a3);
    }
    [
        dot_bf16_u16_tail_scalar(rem0, x_rem, pairwise_sum8(a0.to_array())),
        dot_bf16_u16_tail_scalar(rem1, x_rem, pairwise_sum8(a1.to_array())),
        dot_bf16_u16_tail_scalar(rem2, x_rem, pairwise_sum8(a2.to_array())),
        dot_bf16_u16_tail_scalar(rem3, x_rem, pairwise_sum8(a3.to_array())),
    ]
}

/// Portable `wide::f32x8` 8-row `BF16 × BF16 -> [f32; 8]` tile GEMV.
#[inline]
#[must_use]
pub fn qmv_tile8_bf16_bf16_portable(
    rows: [&[u8]; BF16_TILE8_LANES],
    x_bf16: &[u16],
) -> [f32; BF16_TILE8_LANES] {
    let [r0, r1, r2, r3, r4, r5, r6, r7] = rows;
    let lo = qmv_tile_bf16_bf16_portable([r0, r1, r2, r3], x_bf16);
    let hi = qmv_tile_bf16_bf16_portable([r4, r5, r6, r7], x_bf16);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

/// Portable `wide::f32x8` 4-row × `NT`-token `BF16 × BF16 -> [[f32; 4]; NT]` tile GEMM.
#[inline]
#[must_use]
pub fn qmm_tile_bf16_bf16_portable<const NT: usize>(
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[u16]; NT],
) -> [[f32; TILE_LANES]; NT] {
    if NT == 0 {
        return [[0.0; TILE_LANES]; NT];
    }
    let [r0, r1, r2, r3] = rows;
    let cols = min_rows_cols(&rows, &x_rows);
    let wb = cols * BF16_ELEM_BYTES;
    let (Some(w0), Some(w1), Some(w2), Some(w3)) =
        (r0.get(..wb), r1.get(..wb), r2.get(..wb), r3.get(..wb))
    else {
        return [[0.0; TILE_LANES]; NT];
    };
    let (c0, rem0) = w0.as_chunks::<BF16_CHUNK_16B>();
    let (c1, rem1) = w1.as_chunks::<BF16_CHUNK_16B>();
    let (c2, rem2) = w2.as_chunks::<BF16_CHUNK_16B>();
    let (c3, rem3) = w3.as_chunks::<BF16_CHUNK_16B>();
    let n_chunks = c0.len();

    let mut acc = [[f32x8::ZERO; TILE_LANES]; NT];
    for chunk_idx in 0..n_chunks {
        let (Some(b0), Some(b1), Some(b2), Some(b3)) = (
            c0.get(chunk_idx),
            c1.get(chunk_idx),
            c2.get(chunk_idx),
            c3.get(chunk_idx),
        ) else {
            break;
        };
        let v0 = widen_bf16x8_portable(b0);
        let v1 = widen_bf16x8_portable(b1);
        let v2 = widen_bf16x8_portable(b2);
        let v3 = widen_bf16x8_portable(b3);
        let x_off = chunk_idx * LANES_8;
        for (acc_t, xt) in acc.iter_mut().zip(x_rows.iter()) {
            if let Some(xb) = xt
                .get(x_off..x_off + LANES_8)
                .and_then(|s| s.first_chunk::<LANES_8>())
            {
                let xv = widen_bf16_u16x8_portable(xb);
                acc_t[0] = v0.mul_add(xv, acc_t[0]);
                acc_t[1] = v1.mul_add(xv, acc_t[1]);
                acc_t[2] = v2.mul_add(xv, acc_t[2]);
                acc_t[3] = v3.mul_add(xv, acc_t[3]);
            }
        }
    }

    let tail_start = n_chunks * LANES_8;
    let mut out = [[0.0f32; TILE_LANES]; NT];
    for ((out_t, acc_t), xt) in out.iter_mut().zip(acc.iter()).zip(x_rows.iter()) {
        let x_rem = xt.get(tail_start..cols).unwrap_or(&[]);
        out_t[0] = dot_bf16_u16_tail_scalar(rem0, x_rem, pairwise_sum8(acc_t[0].to_array()));
        out_t[1] = dot_bf16_u16_tail_scalar(rem1, x_rem, pairwise_sum8(acc_t[1].to_array()));
        out_t[2] = dot_bf16_u16_tail_scalar(rem2, x_rem, pairwise_sum8(acc_t[2].to_array()));
        out_t[3] = dot_bf16_u16_tail_scalar(rem3, x_rem, pairwise_sum8(acc_t[3].to_array()));
    }
    out
}

/// Returns `true` when the active host CPU supports native `BF16` dot-product instructions
/// (`AVX-512 BF16` `VDPBF16PS` on `x86_64`, `FEAT_BF16` `BFDOT` on `aarch64`) for `tier` (`L196.C`).
#[inline]
#[must_use]
pub fn has_hw_bf16_dot_for_tier(tier: CpuKernelTier) -> bool {
    if tier == CpuKernelTier::Scalar {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_bf16::tier_uses_avx512_bf16(tier)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::tier_uses_neon_bf16(tier)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// Hardware-dispatched `F32 -> BF16` round-to-nearest-even conversion (`VCVTNE2PS2BF16` on
/// `avx512bf16`, vectorized IEEE-754 RNE elsewhere, `L196.C`).
#[inline]
pub fn quantize_f32_to_bf16_for_tier(tier: CpuKernelTier, src: &[f32], dst: &mut [u16]) {
    if tier == CpuKernelTier::Scalar {
        quantize_f32_to_bf16_scalar(src, dst);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_bf16::quantize_f32_to_bf16_x86(tier, src, dst);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        quantize_f32_to_bf16_scalar(src, dst);
    }
}

/// Hardware-dispatched dual-term `F32 -> (BF16_hi, BF16_lo)` decomposition for `tier` (`L196.C`).
#[inline]
pub fn split_f32_to_bf16_pair_for_tier(
    tier: CpuKernelTier,
    src: &[f32],
    dst_hi: &mut [u16],
    dst_lo: &mut [u16],
) {
    if tier == CpuKernelTier::Scalar {
        split_f32_to_bf16_pair_scalar(src, dst_hi, dst_lo);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_bf16::split_f32_to_bf16_pair_x86(tier, src, dst_hi, dst_lo);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        split_f32_to_bf16_pair_scalar(src, dst_hi, dst_lo);
    }
}

/// Hardware-dispatched single-row `BF16 × F32 -> F32` dot product for `tier`.
#[inline]
#[must_use]
pub fn dot_bf16_f32_for_tier(tier: CpuKernelTier, row_bytes: &[u8], x: &[f32]) -> f32 {
    if tier == CpuKernelTier::Scalar {
        return dot_bf16_f32_portable(row_bytes, x);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_fma::dot_bf16_f32_x86(tier, row_bytes, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::dot_bf16_f32_arm(tier, row_bytes, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_bf16_f32_portable(row_bytes, x)
    }
}

/// Hardware-dispatched 4-row `BF16 × F32 -> [f32; 4]` GEMV tile for `tier`.
#[inline]
#[must_use]
pub fn qmv_tile_bf16_f32_for_tier(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x: &[f32],
) -> [f32; TILE_LANES] {
    if tier == CpuKernelTier::Scalar {
        return qmv_tile_bf16_f32_portable(rows, x);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_fma::qmv_tile4_bf16_f32_x86(tier, rows, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::qmv_tile4_bf16_f32_arm(tier, rows, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        qmv_tile_bf16_f32_portable(rows, x)
    }
}

/// Hardware-dispatched 8-row `BF16 × F32 -> [f32; 8]` GEMV tile for `tier` (`L196.C`).
#[inline]
#[must_use]
pub fn qmv_tile8_bf16_f32_for_tier(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x: &[f32],
) -> [f32; BF16_TILE8_LANES] {
    if tier == CpuKernelTier::Scalar {
        return qmv_tile8_bf16_f32_portable(rows, x);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_fma::qmv_tile8_bf16_f32_x86(tier, rows, x)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::qmv_tile8_bf16_f32_arm(tier, rows, x)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        qmv_tile8_bf16_f32_portable(rows, x)
    }
}

/// Hardware-dispatched 8-row dual-term `BF16 × (BF16_hi, BF16_lo) -> [f32; 8]` GEMV tile using a
/// once-decomposed activation pair (`0-ULP` identical to [`qmv_tile8_bf16_f32_for_tier`], `L196.C`).
#[inline]
#[must_use]
pub fn qmv_tile8_bf16_pair_for_tier(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x_f32: &[f32],
    x_hi: &[u16],
    x_lo: &[u16],
) -> [f32; BF16_TILE8_LANES] {
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = x86_bf16::try_qmv_tile8_bf16_pair(tier, rows, x_hi, x_lo) {
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(out) = arm::try_qmv_tile8_bf16_pair(tier, rows, x_hi, x_lo) {
        return out;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    if x_hi.is_empty() && x_lo.is_empty() {
        return [0.0; BF16_TILE8_LANES];
    }
    qmv_tile8_bf16_f32_for_tier(tier, rows, x_f32)
}

/// Hardware-dispatched 4-row dual-term `BF16 × (BF16_hi, BF16_lo) -> [f32; 4]` GEMV tile (`L196.C`).
#[inline]
#[must_use]
pub fn qmv_tile_bf16_pair_for_tier(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_f32: &[f32],
    x_hi: &[u16],
    x_lo: &[u16],
) -> [f32; TILE_LANES] {
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = x86_bf16::try_qmv_tile4_bf16_pair(tier, rows, x_hi, x_lo) {
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(out) = arm::try_qmv_tile4_bf16_pair(tier, rows, x_hi, x_lo) {
        return out;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    if x_hi.is_empty() && x_lo.is_empty() {
        return [0.0; TILE_LANES];
    }
    qmv_tile_bf16_f32_for_tier(tier, rows, x_f32)
}

/// Hardware-dispatched single-row dual-term `BF16 × (BF16_hi, BF16_lo) -> f32` dot (`L196.C`).
#[inline]
#[must_use]
pub fn dot_bf16_pair_for_tier(
    tier: CpuKernelTier,
    row_bytes: &[u8],
    x_f32: &[f32],
    x_hi: &[u16],
    x_lo: &[u16],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = x86_bf16::try_dot_bf16_pair(tier, row_bytes, x_hi, x_lo) {
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(out) = arm::try_dot_bf16_pair(tier, row_bytes, x_hi, x_lo) {
        return out;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    if x_hi.is_empty() && x_lo.is_empty() {
        return 0.0;
    }
    dot_bf16_f32_for_tier(tier, row_bytes, x_f32)
}

/// Hardware-dispatched 4-row × `NT`-token `BF16 × F32 -> [[f32; 4]; NT]` GEMM tile for `tier`.
#[inline]
#[must_use]
pub fn qmm_tile_bf16_f32_for_tier<const NT: usize>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[f32]; NT],
) -> [[f32; TILE_LANES]; NT] {
    if tier == CpuKernelTier::Scalar {
        return qmm_tile_bf16_f32_portable(rows, x_rows);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_fma::qmm_tile4_bf16_f32_x86(tier, rows, x_rows)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::qmm_tile4_bf16_f32_arm(tier, rows, x_rows)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        qmm_tile_bf16_f32_portable(rows, x_rows)
    }
}

/// Hardware-dispatched single-row `BF16 × BF16 -> F32` dot product (`VDPBF16PS` / `BFDOT`, `L196.C`).
#[inline]
#[must_use]
pub fn dot_bf16_bf16_for_tier(tier: CpuKernelTier, row_bytes: &[u8], x_bf16: &[u16]) -> f32 {
    if tier == CpuKernelTier::Scalar {
        return dot_bf16_bf16_portable(row_bytes, x_bf16);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_bf16::dot_bf16_bf16_x86(tier, row_bytes, x_bf16)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::dot_bf16_bf16_arm(tier, row_bytes, x_bf16)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        dot_bf16_bf16_portable(row_bytes, x_bf16)
    }
}

/// Hardware-dispatched 4-row `BF16 × BF16 -> [f32; 4]` GEMV tile (`VDPBF16PS` / `BFDOT`, `L196.C`).
#[inline]
#[must_use]
pub fn qmv_tile_bf16_bf16_for_tier(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_bf16: &[u16],
) -> [f32; TILE_LANES] {
    if tier == CpuKernelTier::Scalar {
        return qmv_tile_bf16_bf16_portable(rows, x_bf16);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_bf16::qmv_tile4_bf16_bf16_x86(tier, rows, x_bf16)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::qmv_tile4_bf16_bf16_arm(tier, rows, x_bf16)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        qmv_tile_bf16_bf16_portable(rows, x_bf16)
    }
}

/// Hardware-dispatched 8-row `BF16 × BF16 -> [f32; 8]` GEMV tile (`VDPBF16PS` / `BFDOT`, `L196.C`).
#[inline]
#[must_use]
pub fn qmv_tile8_bf16_bf16_for_tier(
    tier: CpuKernelTier,
    rows: [&[u8]; BF16_TILE8_LANES],
    x_bf16: &[u16],
) -> [f32; BF16_TILE8_LANES] {
    if tier == CpuKernelTier::Scalar {
        return qmv_tile8_bf16_bf16_portable(rows, x_bf16);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_bf16::qmv_tile8_bf16_bf16_x86(tier, rows, x_bf16)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::qmv_tile8_bf16_bf16_arm(tier, rows, x_bf16)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        qmv_tile8_bf16_bf16_portable(rows, x_bf16)
    }
}

/// Hardware-dispatched 4-row × `NT`-token `BF16 × BF16 -> [[f32; 4]; NT]` GEMM tile (`L196.C`).
#[inline]
#[must_use]
pub fn qmm_tile_bf16_bf16_for_tier<const NT: usize>(
    tier: CpuKernelTier,
    rows: [&[u8]; TILE_LANES],
    x_rows: [&[u16]; NT],
) -> [[f32; TILE_LANES]; NT] {
    if tier == CpuKernelTier::Scalar {
        return qmm_tile_bf16_bf16_portable(rows, x_rows);
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_bf16::qmm_tile4_bf16_bf16_x86(tier, rows, x_rows)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::qmm_tile4_bf16_bf16_arm(tier, rows, x_rows)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        qmm_tile_bf16_bf16_portable(rows, x_rows)
    }
}
