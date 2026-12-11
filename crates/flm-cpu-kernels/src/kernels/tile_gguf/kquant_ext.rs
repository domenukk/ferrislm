//! Fused 4-row tile `Q5_K`, `Q3_K`, `Q2_K`, and `IQ4_XS × Q8_K` SIMD kernels (`L180.B`).
#![forbid(unsafe_code)]

use half::f16;
use wide::{bytemuck::cast, f32x4, i8x16, i32x4, u8x16};

use super::{
    Q8kBlock,
    fused::{f16x4, iq4_nl_codes, q8_k_subblocks, scale_accumulate, shl_bytes},
    unpack_q4_k_scales_mins,
};
use crate::{
    blocks::{K_SCALE_BYTES, KVALUES_IQ4NL, Q8_BLOCK_ELEMS, i32_to_f32},
    kernels::{
        simd::{IntDot, load_u8x32, split_nibbles, with_int_dot},
        tile_qmv::{TILE_LANES, TileLanes},
    },
    tier::CpuKernelTier,
};

/// High-bit mask bytes per `Q5_K` super-block (`32`).
pub const Q5_K_QH_BYTES: usize = 32;
const SUB_SHIFTS_4: [u32; 4] = [0, 2, 4, 6];
/// Low-nibble bytes per `Q5_K` super-block (`128`).
pub const Q5_K_QS_BYTES: usize = 128;
/// High-bit mask bytes per `Q3_K` super-block (`32`).
pub const Q3_K_HMASK_BYTES: usize = 32;
/// Low 2-bit bytes per `Q3_K` super-block (`64`).
pub const Q3_K_QS_BYTES: usize = 64;
/// Sub-block scale/min bytes per `Q2_K` super-block (`16`).
pub const Q2_K_SCALES_BYTES: usize = 16;
/// Packed 2-bit weight bytes per `Q2_K` super-block (`64`).
pub const Q2_K_QS_BYTES: usize = 64;
/// Low 4-bit scale bytes per `IQ4_XS` super-block (`4`).
pub const IQ4_XS_SCALES_L_BYTES: usize = 4;
/// Packed 4-bit codebook index bytes per `IQ4_XS` super-block (`128`).
pub const IQ4_XS_QS_BYTES: usize = 128;
/// Number of 16-element sub-blocks per `Q3_K` / `Q2_K` super-block (`16`).
const K_SUBS_16: usize = 16;
/// Number of 32-element sub-blocks per `Q5_K` / `IQ4_XS` super-block (`8`).
const K_SUBS_8: usize = 8;

/// Read access to a 256-element `Q5_K` weight super-block (`176` bytes).
pub trait Q5kBlock {
    /// IEEE 754 `f16` bits of super-block scale `d`.
    fn d_bits(&self) -> u16;
    /// IEEE 754 `f16` bits of super-block minimum scale `dmin`.
    fn dmin_bits(&self) -> u16;
    /// Packed 6-bit unsigned sub-block scales and mins (`12` bytes).
    fn scales(&self) -> &[u8; K_SCALE_BYTES];
    /// High (5th) bit of each of the 256 weights (`32` bytes).
    fn qh(&self) -> &[u8; Q5_K_QH_BYTES];
    /// Low 4 bits of each of the 256 weights (`128` bytes).
    fn qs(&self) -> &[u8; Q5_K_QS_BYTES];
}

/// Read access to a 256-element `Q3_K` weight super-block (`110` bytes).
pub trait Q3kBlock {
    /// IEEE 754 `f16` bits of super-block scale `d`.
    fn d_bits(&self) -> u16;
    /// High (3rd) bit of each of the 256 weights (`32` bytes).
    fn hmask(&self) -> &[u8; Q3_K_HMASK_BYTES];
    /// Low 2 bits of each of the 256 weights (`64` bytes).
    fn qs(&self) -> &[u8; Q3_K_QS_BYTES];
    /// Packed 6-bit signed sub-block scales (`12` bytes).
    fn scales(&self) -> &[u8; K_SCALE_BYTES];
}

/// Read access to a 256-element `Q2_K` weight super-block (`84` bytes).
pub trait Q2kBlock {
    /// IEEE 754 `f16` bits of super-block scale `d`.
    fn d_bits(&self) -> u16;
    /// IEEE 754 `f16` bits of super-block minimum scale `dmin`.
    fn dmin_bits(&self) -> u16;
    /// Packed 4-bit unsigned sub-block scales (low nibble) and mins (high nibble) (`16` bytes).
    fn scales(&self) -> &[u8; Q2_K_SCALES_BYTES];
    /// Packed 2-bit unsigned weights (`64` bytes).
    fn qs(&self) -> &[u8; Q2_K_QS_BYTES];
}

/// Read access to a 256-element `IQ4_XS` weight super-block (`136` bytes).
pub trait Iq4XsBlock {
    /// IEEE 754 `f16` bits of super-block scale `d`.
    fn d_bits(&self) -> u16;
    /// High 2 bits of each of the 8 6-bit signed sub-block scales.
    fn scales_h(&self) -> u16;
    /// Low 4 bits of each of the 8 6-bit signed sub-block scales (`4` bytes).
    fn scales_l(&self) -> &[u8; IQ4_XS_SCALES_L_BYTES];
    /// Packed 4-bit [`KVALUES_IQ4NL`] codebook indices (`128` bytes).
    fn qs(&self) -> &[u8; IQ4_XS_QS_BYTES];
}

#[inline]
fn u8_at(slice: &[u8], idx: usize) -> u8 {
    match slice.get(idx) {
        Some(&val) => val,
        None => 0,
    }
}

#[inline]
fn i8_at(slice: &[i8], idx: usize) -> i8 {
    match slice.get(idx) {
        Some(&val) => val,
        None => 0,
    }
}

#[inline]
fn i16_at(slice: &[i16], idx: usize) -> i16 {
    match slice.get(idx) {
        Some(&val) => val,
        None => 0,
    }
}

/// Unpack the 12-byte packed 6-bit signed scales (`-32..=31`) of a `Q3_K` super-block.
#[inline]
#[must_use]
pub fn unpack_q3_k_scales(scales: &[u8; K_SCALE_BYTES]) -> [i8; K_SUBS_16] {
    crate::kernels::strata_q3k::unpack_q3_k_scales_fast(scales)
}

/// Unpack the 8 signed 6-bit sub-block scales (`-32..=31`) of an `IQ4_XS` super-block.
#[inline]
#[must_use]
pub fn unpack_iq4_xs_scales(
    scales_h: u16,
    scales_l: &[u8; IQ4_XS_SCALES_L_BYTES],
) -> [i8; K_SUBS_8] {
    let mut out = [0i8; K_SUBS_8];
    for (j, slot) in out.iter_mut().enumerate() {
        let sl_byte = u8_at(scales_l, j >> 1);
        let low4 = (sl_byte >> ((j & 1) * 4)) & 0x0F;
        let high2 = (scales_h >> (j * 2)).to_le_bytes()[0] & 0x03;
        let raw6 = low4 | (high2 << 4);
        *slot = raw6.cast_signed().wrapping_sub(32);
    }
    out
}

/// Portable scalar reference for a 4-row `Q5_K × Q8_K` tile.
#[must_use]
pub fn qmv_tile_q5_k_q8_k_scalar<W: Q5kBlock, X: Q8kBlock>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let mut acc = [0.0f32; TILE_LANES];
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let x_qs = x_blk.qs();
        let x_bsums = x_blk.bsums();
        for (acc_l, w_blk) in acc.iter_mut().zip(pack) {
            let (sc, mins) = unpack_q4_k_scales_mins(w_blk.scales());
            let qh = w_blk.qh();
            let qs = w_blk.qs();
            let (mut sum_scaled, mut sum_min) = (0i32, 0i32);
            for chunk in 0..4 {
                let (j_lo, j_hi) = (chunk * 2, chunk * 2 + 1);
                let (mut dot_lo, mut dot_hi) = (0i32, 0i32);
                for k in 0..Q8_BLOCK_ELEMS {
                    let qb = u8_at(qs, chunk * Q8_BLOCK_ELEMS + k);
                    let hb = u8_at(qh, k);
                    let q_lo = i32::from((qb & 0x0F) | (((hb >> j_lo) & 1) << 4));
                    let q_hi = i32::from(((qb >> 4) & 0x0F) | (((hb >> j_hi) & 1) << 4));
                    dot_lo += q_lo * i32::from(i8_at(x_qs, j_lo * Q8_BLOCK_ELEMS + k));
                    dot_hi += q_hi * i32::from(i8_at(x_qs, j_hi * Q8_BLOCK_ELEMS + k));
                }
                sum_scaled +=
                    i32::from(u8_at(&sc, j_lo)) * dot_lo + i32::from(u8_at(&sc, j_hi)) * dot_hi;
                let bsum_lo =
                    i32::from(i16_at(x_bsums, j_lo * 2)) + i32::from(i16_at(x_bsums, j_lo * 2 + 1));
                let bsum_hi =
                    i32::from(i16_at(x_bsums, j_hi * 2)) + i32::from(i16_at(x_bsums, j_hi * 2 + 1));
                sum_min += i32::from(u8_at(&mins, j_lo)) * bsum_lo
                    + i32::from(u8_at(&mins, j_hi)) * bsum_hi;
            }
            let d_all = f16::from_bits(w_blk.d_bits()).to_f32() * x_d;
            let dmin_all = f16::from_bits(w_blk.dmin_bits()).to_f32() * x_d;
            *acc_l += d_all * i32_to_f32(sum_scaled) - dmin_all * i32_to_f32(sum_min);
        }
    }
    acc
}

/// Portable scalar reference for a 4-row `Q3_K × Q8_K` tile.
#[must_use]
pub fn qmv_tile_q3_k_q8_k_scalar<W: Q3kBlock, X: Q8kBlock>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let mut acc = [0.0f32; TILE_LANES];
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let x_qs = x_blk.qs();
        for (acc_l, w_blk) in acc.iter_mut().zip(pack) {
            let sc_i8 = unpack_q3_k_scales(w_blk.scales());
            let hmask = w_blk.hmask();
            let qs = w_blk.qs();
            let mut sum_i32 = 0i32;
            for (j, &sc) in sc_i8.iter().enumerate() {
                let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
                let (shift, h_bit) = ((s_idx * 2) & 7, (half * 4 + s_idx) & 7);
                let mut sub_dot = 0i32;
                for l in 0..16 {
                    let byte_idx = sub_half * 16 + l;
                    let q_low = (u8_at(qs, half * 32 + byte_idx) >> shift) & 0x03;
                    let q_hi = ((u8_at(hmask, byte_idx) >> h_bit) & 0x01) << 2;
                    let q_signed = i32::from(q_low | q_hi) - 4;
                    sub_dot += q_signed * i32::from(i8_at(x_qs, j * 16 + l));
                }
                sum_i32 += i32::from(sc) * sub_dot;
            }
            let d_all = f16::from_bits(w_blk.d_bits()).to_f32() * x_d;
            *acc_l += d_all * i32_to_f32(sum_i32);
        }
    }
    acc
}

/// Portable scalar reference for a 4-row `Q2_K × Q8_K` tile.
#[must_use]
pub fn qmv_tile_q2_k_q8_k_scalar<W: Q2kBlock, X: Q8kBlock>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let mut acc = [0.0f32; TILE_LANES];
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let x_qs = x_blk.qs();
        let x_bsums = x_blk.bsums();
        for (acc_l, w_blk) in acc.iter_mut().zip(pack) {
            let scales = w_blk.scales();
            let qs = w_blk.qs();
            let (mut sum_scaled, mut sum_min) = (0i32, 0i32);
            for j in 0..K_SUBS_16 {
                let sc_byte = u8_at(scales, j);
                let (sc_j, m_j) = (i32::from(sc_byte & 0x0F), i32::from(sc_byte >> 4));
                let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
                let shift = (s_idx * 2) & 7;
                let mut sub_dot = 0i32;
                for l in 0..16 {
                    let q = i32::from((u8_at(qs, half * 32 + sub_half * 16 + l) >> shift) & 0x03);
                    sub_dot += q * i32::from(i8_at(x_qs, j * 16 + l));
                }
                sum_scaled += sc_j * sub_dot;
                sum_min += m_j * i32::from(i16_at(x_bsums, j));
            }
            let d_all = f16::from_bits(w_blk.d_bits()).to_f32() * x_d;
            let dmin_all = f16::from_bits(w_blk.dmin_bits()).to_f32() * x_d;
            *acc_l += d_all * i32_to_f32(sum_scaled) - dmin_all * i32_to_f32(sum_min);
        }
    }
    acc
}

/// Portable scalar reference for a 4-row `IQ4_XS × Q8_K` tile.
#[must_use]
pub fn qmv_tile_iq4_xs_q8_k_scalar<W: Iq4XsBlock, X: Q8kBlock>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let mut acc = [0.0f32; TILE_LANES];
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let x_qs = x_blk.qs();
        for (acc_l, w_blk) in acc.iter_mut().zip(pack) {
            let sc_i8 = unpack_iq4_xs_scales(w_blk.scales_h(), w_blk.scales_l());
            let (qs_subs, _) = w_blk.qs().as_chunks::<16>();
            let mut sum_i32 = 0i32;
            for (j, (&sc, sub_qs)) in sc_i8.iter().zip(qs_subs).enumerate() {
                let codes = super::unpack_iq4_nl_codes(sub_qs);
                let mut sub_dot = 0i32;
                for (k, &c) in codes.iter().enumerate() {
                    sub_dot += i32::from(c) * i32::from(i8_at(x_qs, j * Q8_BLOCK_ELEMS + k));
                }
                sum_i32 += i32::from(sc) * sub_dot;
            }
            let d_all = f16::from_bits(w_blk.d_bits()).to_f32() * x_d;
            *acc_l += d_all * i32_to_f32(sum_i32);
        }
    }
    acc
}

#[inline]
fn q5_k_row<D: IntDot, W: Q5kBlock>(
    dot: D,
    w_blk: &W,
    x_subs: &[[i8x16; 2]; K_SUBS_8],
    pair_sums: &[i32; K_SUBS_8],
) -> (i32, i32) {
    let (sc, mins) = unpack_q4_k_scales_mins(w_blk.scales());
    let [qh_a, qh_b] = load_u8x32(w_blk.qh());
    let (chunks, _) = w_blk.qs().as_chunks::<32>();
    let (sub_pairs, _) = x_subs.as_chunks::<2>();
    let (sc_pairs, _) = sc.as_chunks::<2>();
    let one = u8x16::splat(1);
    let mut scaled = 0i32;
    for (&shift_even, ((chunk, &[x_even, x_odd]), &[sc_even, sc_odd])) in SUB_SHIFTS_4
        .iter()
        .zip(chunks.iter().zip(sub_pairs).zip(sc_pairs))
    {
        let shift_odd = shift_even + 1;
        let [ra, rb] = load_u8x32(chunk);
        let ((lo_a, hi_a), (lo_b, hi_b)) = (split_nibbles(ra), split_nibbles(rb));
        let hi5_even_a: i8x16 = cast(shl_bytes(qh_a.unbounded_shr_scalar(shift_even) & one, 4));
        let hi5_even_b: i8x16 = cast(shl_bytes(qh_b.unbounded_shr_scalar(shift_even) & one, 4));
        let hi5_odd_a: i8x16 = cast(shl_bytes(qh_a.unbounded_shr_scalar(shift_odd) & one, 4));
        let hi5_odd_b: i8x16 = cast(shl_bytes(qh_b.unbounded_shr_scalar(shift_odd) & one, 4));
        let z = i32x4::ZERO;
        let dot_even = dot
            .dot32(z, [lo_a | hi5_even_a, lo_b | hi5_even_b], x_even)
            .reduce_add();
        let dot_odd = dot
            .dot32(z, [hi_a | hi5_odd_a, hi_b | hi5_odd_b], x_odd)
            .reduce_add();
        scaled = scaled
            .wrapping_add(i32::from(sc_even).wrapping_mul(dot_even))
            .wrapping_add(i32::from(sc_odd).wrapping_mul(dot_odd));
    }
    let min = mins.iter().zip(pair_sums).fold(0i32, |acc, (&m, &s)| {
        acc.wrapping_add(i32::from(m).wrapping_mul(s))
    });
    (scaled, min)
}

#[inline]
fn qmv_tile_q5_k<D: IntDot, W: Q5kBlock, X: Q8kBlock>(
    dot: D,
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let mut acc = f32x4::ZERO;
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let (x_subs, pair_sums) = q8_k_subblocks(x_blk);
        let [w0, w1, w2, w3] = pack;
        let rows = [w0, w1, w2, w3].map(|w| q5_k_row(dot, w, &x_subs, &pair_sums));
        let scaled = i32x4::new(rows.map(|(s, _)| s));
        let min = i32x4::new(rows.map(|(_, m)| m));
        let x_d_v = f32x4::splat(x_d);
        let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
        let w_dmin = f16x4([
            w0.dmin_bits(),
            w1.dmin_bits(),
            w2.dmin_bits(),
            w3.dmin_bits(),
        ]);
        acc += (w_d * x_d_v) * scaled.round_float() - (w_dmin * x_d_v) * min.round_float();
    }
    acc.to_array()
}

#[inline]
fn x_chunks_16<X: Q8kBlock>(x_blk: &X) -> [i8x16; K_SUBS_16] {
    let (chunks, _) = x_blk.qs().as_chunks::<16>();
    std::array::from_fn(|j| chunks.get(j).map_or(i8x16::ZERO, |&c| i8x16::new(c)))
}

#[inline]
fn q2_k_row<D: IntDot, W: Q2kBlock>(
    dot: D,
    w_blk: &W,
    x16: &[i8x16; K_SUBS_16],
    bsums: &[i16; K_SUBS_16],
) -> (i32, i32) {
    let scales = w_blk.scales();
    let (qs_chunks, _) = w_blk.qs().as_chunks::<16>();
    let mask2 = u8x16::splat(0x03);
    let mut acc_scaled = i32x4::ZERO;
    let mut sum_min = 0i32;
    for (j, ((&sc_byte, &xv), &bs)) in scales.iter().zip(x16).zip(bsums).enumerate() {
        let sc_j = i32::from(sc_byte & 0x0F);
        let m_j = i32::from(sc_byte >> 4);
        let (half, s_idx, sub_half) = (j >> 3, (j >> 1) & 3, j & 1);
        let q_chunk = qs_chunks
            .get(half * 2 + sub_half)
            .map_or(u8x16::ZERO, |&c| u8x16::new(c));
        let shift = match SUB_SHIFTS_4.get(s_idx) {
            Some(&val) => val,
            None => 0,
        };
        let q_u: i8x16 = cast(q_chunk.unbounded_shr_scalar(shift) & mask2);
        acc_scaled += dot.dot4(i32x4::ZERO, q_u, xv) * i32x4::splat(sc_j);
        sum_min = sum_min.wrapping_add(m_j.wrapping_mul(i32::from(bs)));
    }
    (acc_scaled.reduce_add(), sum_min)
}

#[inline]
fn qmv_tile_q2_k<D: IntDot, W: Q2kBlock, X: Q8kBlock>(
    dot: D,
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let mut acc = f32x4::ZERO;
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let x16 = x_chunks_16(x_blk);
        let bsums = x_blk.bsums();
        let [w0, w1, w2, w3] = pack;
        let rows = [w0, w1, w2, w3].map(|w| q2_k_row(dot, w, &x16, bsums));
        let scaled = i32x4::new(rows.map(|(s, _)| s));
        let min = i32x4::new(rows.map(|(_, m)| m));
        let x_d_v = f32x4::splat(x_d);
        let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
        let w_dmin = f16x4([
            w0.dmin_bits(),
            w1.dmin_bits(),
            w2.dmin_bits(),
            w3.dmin_bits(),
        ]);
        acc += (w_d * x_d_v) * scaled.round_float() - (w_dmin * x_d_v) * min.round_float();
    }
    acc.to_array()
}

#[inline]
fn iq4_xs_row<D: IntDot, W: Iq4XsBlock>(
    dot: D,
    w_blk: &W,
    x_subs: &[[i8x16; 2]; K_SUBS_8],
    lut: i8x16,
) -> i32 {
    let sc_i8 = unpack_iq4_xs_scales(w_blk.scales_h(), w_blk.scales_l());
    let (qs_subs, _) = w_blk.qs().as_chunks::<16>();
    let mut sum = 0i32;
    for ((&sc, sub_qs), &x_sub) in sc_i8.iter().zip(qs_subs).zip(x_subs) {
        let codes = iq4_nl_codes(sub_qs, lut);
        let sub_dot = dot.dot32(i32x4::ZERO, codes, x_sub).reduce_add();
        sum = sum.wrapping_add(i32::from(sc).wrapping_mul(sub_dot));
    }
    sum
}

#[inline]
fn qmv_tile_iq4_xs<D: IntDot, W: Iq4XsBlock, X: Q8kBlock>(
    dot: D,
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let lut = i8x16::new(KVALUES_IQ4NL);
    let mut acc = f32x4::ZERO;
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            continue;
        }
        let (x_subs, _pair_sums) = q8_k_subblocks(x_blk);
        let [w0, w1, w2, w3] = pack;
        let sums = i32x4::new([w0, w1, w2, w3].map(|w| iq4_xs_row(dot, w, &x_subs, lut)));
        let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
        acc = scale_accumulate(acc, w_d, x_d, sums);
    }
    acc.to_array()
}

/// Evaluate one 4-row `Q5_K` tile against `x` (`Q8_K`) using the fastest kernel for `tier`.
#[must_use]
pub fn qmv_tile_q5_k_q8_k_for_tier<W: Q5kBlock, X: Q8kBlock>(
    tier: CpuKernelTier,
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    with_int_dot!(tier, |dot| qmv_tile_q5_k(dot, tile_blocks, x))
}

/// Evaluate one 4-row `Q3_K` tile against `x` (`Q8_K`) using the fastest kernel for `tier`.
#[must_use]
pub fn qmv_tile_q3_k_q8_k_for_tier<W: Q3kBlock, X: Q8kBlock>(
    tier: CpuKernelTier,
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    crate::kernels::strata_q3k::qmv_tile_q3_k_q8_k_direct(tier, tile_blocks, x)
}

/// Evaluate one 4-row `Q2_K` tile against `x` (`Q8_K`) using the fastest kernel for `tier`.
#[must_use]
pub fn qmv_tile_q2_k_q8_k_for_tier<W: Q2kBlock, X: Q8kBlock>(
    tier: CpuKernelTier,
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    with_int_dot!(tier, |dot| qmv_tile_q2_k(dot, tile_blocks, x))
}

/// Evaluate one 4-row `IQ4_XS` tile against `x` (`Q8_K`) using the fastest kernel for `tier`.
#[must_use]
pub fn qmv_tile_iq4_xs_q8_k_for_tier<W: Iq4XsBlock, X: Q8kBlock>(
    tier: CpuKernelTier,
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    with_int_dot!(tier, |dot| qmv_tile_iq4_xs(dot, tile_blocks, x))
}
