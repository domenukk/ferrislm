//! Fused 4-row tile `Q8_0`/`IQ4_NL × Q8_1` and `Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_K`/`IQ4_XS × Q8_K`
//! matrix-vector kernels (`L141.C.1`, `L180.B`).
//!
//! Evaluates an entire 4-row (or 8-row pair) GGUF weight tile across all column blocks in a single
//! call inside `IntDot::run_tile`, sharing activation loads across rows,
//! converting `f16` block scales once per block, and reducing all 4 row accumulators into one
//! `i32x4` without per-block function calls or register spills.

mod iq4_nl_rows;
mod kquant_ext;
mod q8_0_f32;
mod q8_0_rows;

use half::f16;
pub use iq4_nl_rows::{
    IQ4_GEMM_TOK_LANES, IQ4_TILE8_LANES, RAW_IQ4_NL_BLOCK_BYTES, dot_row_iq4_nl_q8_1_for_tier,
    dot_row_iq4_nl_q8_1_scalar, qmm_rows4_tok4_iq4_nl_q8_1_acc_for_tier,
    qmm_rows4_tok4_iq4_nl_q8_1_for_tier, qmm_rows4_tok4_iq4_nl_q8_1_scalar,
    qmv_rows4_iq4_nl_q8_1_for_tier, qmv_rows8_iq4_nl_q8_1_for_tier, qmv_rows8_iq4_nl_q8_1_scalar,
};
pub use kquant_ext::{
    IQ4_XS_QS_BYTES, IQ4_XS_SCALES_L_BYTES, Iq4XsBlock, Q2_K_QS_BYTES, Q2_K_SCALES_BYTES, Q2kBlock,
    Q3_K_HMASK_BYTES, Q3_K_QS_BYTES, Q3kBlock, Q5_K_QH_BYTES, Q5_K_QS_BYTES, Q5kBlock,
    qmv_tile_iq4_xs_q8_k_for_tier, qmv_tile_iq4_xs_q8_k_scalar, qmv_tile_q2_k_q8_k_for_tier,
    qmv_tile_q2_k_q8_k_scalar, qmv_tile_q3_k_q8_k_for_tier, qmv_tile_q3_k_q8_k_scalar,
    qmv_tile_q5_k_q8_k_for_tier, qmv_tile_q5_k_q8_k_scalar, unpack_iq4_xs_scales,
    unpack_q3_k_scales,
};
pub use q8_0_f32::{
    dot_row_q4_0_f32_for_tier, dot_row_q8_0_f32_for_tier, qmv_rows4_q4_0_f32_for_tier,
    qmv_rows4_q8_0_f32_for_tier,
};
pub use q8_0_rows::{
    Q8_GEMM_TOK_LANES, Q8_TILE8_LANES, RAW_Q4_0_BLOCK_BYTES, RAW_Q8_0_BLOCK_BYTES,
    dot_row_q4_0_q8_1_for_tier, dot_row_q4_0_q8_1_scalar, dot_row_q8_0_q8_1_for_tier,
    dot_row_q8_0_q8_1_scalar, qmm_rows4_tok4_q8_0_q8_1_acc_for_tier,
    qmm_rows4_tok4_q8_0_q8_1_for_tier, qmm_rows4_tok4_q8_0_q8_1_scalar,
    qmv_rows4_q4_0_q8_1_for_tier, qmv_rows4_q8_0_q8_1_for_tier, qmv_rows8_q4_0_q8_1_for_tier,
    qmv_rows8_q4_0_q8_1_scalar, qmv_rows8_q8_0_q8_1_for_tier, qmv_rows8_q8_0_q8_1_scalar,
};

use crate::{
    blocks::{
        BlockIQ4_NL, BlockQ4_K, BlockQ8_0, BlockQ8_K, K_SCALE_BYTES, KVALUES_IQ4NL, Q8_BLOCK_ELEMS,
        QK_K, i32_to_f32,
    },
    kernels::{
        simd::with_int_dot,
        tile_qmv::{Q8_1Block, TILE_LANES, TileLanes},
    },
    tier::CpuKernelTier,
};

/// Bytes per `Q6_K` low-bits array (`128`).
pub const Q6_K_QL_BYTES: usize = 128;
/// Bytes per `Q6_K` high-bits array (`64`).
pub const Q6_K_QH_BYTES: usize = 64;
/// Sub-block scales per `Q6_K` super-block (`16`).
pub const Q6_K_SCALES: usize = 16;
/// Packed 4-bit nibble bytes per `Q4_K` super-block (`128`).
pub const Q4_K_QS_BYTES: usize = 128;
/// Packed 4-bit nibble bytes per `IQ4_NL` / `Q4_0` block (`16`).
pub const IQ4_NL_QS_BYTES: usize = 16;
/// Packed 4-bit nibble bytes per `Q4_0` block (`16`).
pub const Q4_0_QS_BYTES: usize = 16;
/// 16-element sub-segment sums per `Q8_K` super-block (`16`).
pub const Q8_K_BSUMS: usize = 16;

/// Read access to a 32-element `Q4_0` weight block (`d: f16` bits, `qs: [u8; 16]`, `L195.C`).
pub trait Q4_0Block {
    /// IEEE 754 `f16` bits of the block scale `d`.
    fn d_bits(&self) -> u16;
    /// Packed 4-bit unsigned codes (`code - 8`, low nibbles `0..16`, high nibbles `16..32`).
    fn qs(&self) -> &[u8; Q4_0_QS_BYTES];
}

/// Read access to a 32-element `Q8_0` weight block (`d: f16` bits, `qs: [i8; 32]`).
pub trait Q8_0Block {
    /// IEEE 754 `f16` bits of the block scale `d`.
    fn d_bits(&self) -> u16;
    /// Quantized signed 8-bit weights.
    fn qs(&self) -> &[i8; Q8_BLOCK_ELEMS];
}

impl Q8_0Block for BlockQ8_0 {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }

    #[inline]
    fn qs(&self) -> &[i8; Q8_BLOCK_ELEMS] {
        &self.qs
    }
}

/// Read access to a 32-element `IQ4_NL` weight block (`d: f16` bits, `qs: [u8; 16]`).
pub trait Iq4NlBlock {
    /// IEEE 754 `f16` bits of the block scale `d`.
    fn d_bits(&self) -> u16;
    /// Packed 4-bit codebook indices (`16` bytes = `32` weights).
    fn qs(&self) -> &[u8; IQ4_NL_QS_BYTES];
}

impl Iq4NlBlock for BlockIQ4_NL {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }

    #[inline]
    fn qs(&self) -> &[u8; IQ4_NL_QS_BYTES] {
        &self.qs
    }
}

/// Read access to a 256-element `Q4_K` weight super-block (`144` bytes).
pub trait Q4kBlock {
    /// IEEE 754 `f16` bits of the super-block scale `d`.
    fn d_bits(&self) -> u16;
    /// IEEE 754 `f16` bits of the super-block minimum scale `dmin`.
    fn dmin_bits(&self) -> u16;
    /// Packed 6-bit unsigned sub-block scales and mins (`12` bytes).
    fn scales(&self) -> &[u8; K_SCALE_BYTES];
    /// Packed 4-bit unsigned weights (`128` bytes).
    fn qs(&self) -> &[u8; Q4_K_QS_BYTES];
}

impl Q4kBlock for BlockQ4_K {
    #[inline]
    fn d_bits(&self) -> u16 {
        self.d
    }

    #[inline]
    fn dmin_bits(&self) -> u16 {
        self.dmin
    }

    #[inline]
    fn scales(&self) -> &[u8; K_SCALE_BYTES] {
        &self.scales
    }

    #[inline]
    fn qs(&self) -> &[u8; Q4_K_QS_BYTES] {
        &self.qs
    }
}

/// Read access to a 256-element `Q6_K` weight super-block.
pub trait Q6kBlock {
    /// IEEE 754 `f16` bits of the super-block scale `d`.
    fn d_bits(&self) -> u16;
    /// Low 4 bits of the 256 6-bit weights (`128` bytes).
    fn ql(&self) -> &[u8; Q6_K_QL_BYTES];
    /// High 2 bits of the 256 6-bit weights (`64` bytes).
    fn qh(&self) -> &[u8; Q6_K_QH_BYTES];
    /// Signed 8-bit sub-block scales (`16` bytes).
    fn scales(&self) -> &[i8; Q6_K_SCALES];
}

/// Read access to a 256-element `Q8_K` activation super-block.
pub trait Q8kBlock {
    /// Super-block scale `d`.
    fn d(&self) -> f32;
    /// Quantized signed 8-bit activations (`256` bytes).
    fn qs(&self) -> &[i8; QK_K];
    /// Pre-computed 16-bit signed sums of each 16-element sub-segment (`16` × `i16`).
    fn bsums(&self) -> &[i16; Q8_K_BSUMS];
}

impl Q8kBlock for BlockQ8_K {
    #[inline]
    fn d(&self) -> f32 {
        self.d
    }

    #[inline]
    fn qs(&self) -> &[i8; QK_K] {
        &self.qs
    }

    #[inline]
    fn bsums(&self) -> &[i16; Q8_K_BSUMS] {
        &self.bsums
    }
}

#[inline]
fn qmv_tile_q8_0_with<W: Q8_0Block, X: Q8_1Block>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
    mut dot_fn: impl FnMut(&[i8; Q8_BLOCK_ELEMS], &[i8; Q8_BLOCK_ELEMS]) -> i32,
) -> TileLanes {
    let mut acc = [0.0f32; TILE_LANES];
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        let x_qs = x_blk.qs();
        for (acc_l, w_blk) in acc.iter_mut().zip(pack) {
            let w_d = f16::from_bits(w_blk.d_bits()).to_f32();
            *acc_l += (w_d * x_d) * i32_to_f32(dot_fn(w_blk.qs(), x_qs));
        }
    }
    acc
}

#[inline]
fn qmv_tile_pair_q8_0_with<W: Q8_0Block, X: Q8_1Block>(
    tile_a: &[[W; TILE_LANES]],
    tile_b: &[[W; TILE_LANES]],
    x: &[X],
    mut dot_fn: impl FnMut(&[i8; Q8_BLOCK_ELEMS], &[i8; Q8_BLOCK_ELEMS]) -> i32,
) -> (TileLanes, TileLanes) {
    let mut acc_a = [0.0f32; TILE_LANES];
    let mut acc_b = [0.0f32; TILE_LANES];
    for ((pack_a, pack_b), x_blk) in tile_a.iter().zip(tile_b).zip(x) {
        let x_d = x_blk.d();
        let x_qs = x_blk.qs();
        for (acc_l, w_blk) in acc_a.iter_mut().zip(pack_a) {
            let w_d = f16::from_bits(w_blk.d_bits()).to_f32();
            *acc_l += (w_d * x_d) * i32_to_f32(dot_fn(w_blk.qs(), x_qs));
        }
        for (acc_l, w_blk) in acc_b.iter_mut().zip(pack_b) {
            let w_d = f16::from_bits(w_blk.d_bits()).to_f32();
            *acc_l += (w_d * x_d) * i32_to_f32(dot_fn(w_blk.qs(), x_qs));
        }
    }
    (acc_a, acc_b)
}

#[inline]
pub(super) fn unpack_iq4_nl_codes(qs: &[u8; IQ4_NL_QS_BYTES]) -> [i8; Q8_BLOCK_ELEMS] {
    let mut codes = [0i8; Q8_BLOCK_ELEMS];
    let ([lo_half, hi_half, ..], _) = codes.as_chunks_mut::<16>() else {
        return codes;
    };
    for ((dst_lo, dst_hi), &byte) in lo_half.iter_mut().zip(hi_half.iter_mut()).zip(qs.iter()) {
        *dst_lo = match KVALUES_IQ4NL.get(usize::from(byte & 0x0F)) {
            Some(&val) => val,
            None => 0,
        };
        *dst_hi = match KVALUES_IQ4NL.get(usize::from((byte >> 4) & 0x0F)) {
            Some(&val) => val,
            None => 0,
        };
    }
    codes
}

#[inline]
fn qmv_tile_iq4_nl_with<W: Iq4NlBlock, X: Q8_1Block>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
    mut dot_fn: impl FnMut(&[i8; Q8_BLOCK_ELEMS], &[i8; Q8_BLOCK_ELEMS]) -> i32,
) -> TileLanes {
    let mut acc = [0.0f32; TILE_LANES];
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        let x_d = x_blk.d();
        let x_qs = x_blk.qs();
        for (acc_l, w_blk) in acc.iter_mut().zip(pack) {
            let w_d = f16::from_bits(w_blk.d_bits()).to_f32();
            let codes = unpack_iq4_nl_codes(w_blk.qs());
            *acc_l += (w_d * x_d) * i32_to_f32(dot_fn(&codes, x_qs));
        }
    }
    acc
}

/// Portable scalar reference for a 4-row `Q8_0 × Q8_1` tile.
#[inline]
#[must_use]
pub fn qmv_tile_q8_0_q8_1_scalar<W: Q8_0Block, X: Q8_1Block>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    qmv_tile_q8_0_with(tile_blocks, x, |wq, xq| {
        crate::kernels::scalar::vec_dot_i8(wq, xq)
    })
}

/// Portable single-pass scalar reference for two 4-row `Q8_0 × Q8_1` tiles.
#[inline]
#[must_use]
pub fn qmv_tile_pair_q8_0_q8_1_scalar<W: Q8_0Block, X: Q8_1Block>(
    tile_a: &[[W; TILE_LANES]],
    tile_b: &[[W; TILE_LANES]],
    x: &[X],
) -> (TileLanes, TileLanes) {
    qmv_tile_pair_q8_0_with(tile_a, tile_b, x, |wq, xq| {
        crate::kernels::scalar::vec_dot_i8(wq, xq)
    })
}

/// Portable scalar reference for a 4-row `IQ4_NL × Q8_1` tile.
#[inline]
#[must_use]
pub fn qmv_tile_iq4_nl_q8_1_scalar<W: Iq4NlBlock, X: Q8_1Block>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    qmv_tile_iq4_nl_with(tile_blocks, x, |codes, xq| {
        crate::kernels::scalar::vec_dot_i8(codes, xq)
    })
}

/// Unpack the 12-byte packed `Q4_K`/`Q5_K` scale/min table into 8 sub-block scales and 8 mins.
#[inline]
#[must_use]
pub(super) const fn unpack_q4_k_scales_mins(scales: &[u8; K_SCALE_BYTES]) -> ([u8; 8], [u8; 8]) {
    let &[s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11] = scales;
    let sc = [
        s0 & 0x3F,
        s1 & 0x3F,
        s2 & 0x3F,
        s3 & 0x3F,
        (s8 & 0x0F) | ((s0 >> 6) << 4),
        (s9 & 0x0F) | ((s1 >> 6) << 4),
        (s10 & 0x0F) | ((s2 >> 6) << 4),
        (s11 & 0x0F) | ((s3 >> 6) << 4),
    ];
    let mins = [
        s4 & 0x3F,
        s5 & 0x3F,
        s6 & 0x3F,
        s7 & 0x3F,
        (s8 >> 4) | ((s4 >> 6) << 4),
        (s9 >> 4) | ((s5 >> 6) << 4),
        (s10 >> 4) | ((s6 >> 6) << 4),
        (s11 >> 4) | ((s7 >> 6) << 4),
    ];
    (sc, mins)
}

/// Portable scalar reference for a 4-row `Q4_K × Q8_K` tile.
#[inline]
#[must_use]
pub fn qmv_tile_q4_k_q8_k_scalar<W: Q4kBlock, X: Q8kBlock>(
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
            let w_d = f16::from_bits(w_blk.d_bits()).to_f32();
            let w_dmin = f16::from_bits(w_blk.dmin_bits()).to_f32();
            *acc_l += crate::kernels::scalar::vec_dot_q4_k_q8_k(
                w_d,
                w_dmin,
                w_blk.scales(),
                w_blk.qs(),
                x_d,
                x_qs,
                x_bsums,
            );
        }
    }
    acc
}

/// Portable scalar reference for a single `Q6_K × Q8_K` super-block dot product.
#[inline]
#[must_use]
pub fn vec_dot_q6_k_q8_k_scalar<W: Q6kBlock, X: Q8kBlock>(w_blk: &W, x_blk: &X) -> f32 {
    dot_block_q6_k_q8_k_scalar(w_blk, x_blk)
}

#[inline]
fn unpack_q6_k_chunk8(low: [u8; 8], high: [u8; 8], low_shift: u32, high_shift: u32) -> wide::i32x8 {
    let [l0, l1, l2, l3, l4, l5, l6, l7] = low;
    let [h0, h1, h2, h3, h4, h5, h6, h7] = high;
    let decode = |lb: u8, hb: u8| -> i32 {
        i32::from(((lb >> low_shift) & 0x0F) | (((hb >> high_shift) & 0x03) << 4)) - 32
    };
    wide::i32x8::new([
        decode(l0, h0),
        decode(l1, h1),
        decode(l2, h2),
        decode(l3, h3),
        decode(l4, h4),
        decode(l5, h5),
        decode(l6, h6),
        decode(l7, h7),
    ])
}

#[inline]
fn dot_q6_k_sub16(ql: &[u8; 16], qh: &[u8; 16], x: &[i8; 16], l_sh: u32, h_sh: u32) -> i32 {
    let ([ql0, ql1, ..], _) = ql.as_chunks::<8>() else {
        return 0;
    };
    let ([qh0, qh1, ..], _) = qh.as_chunks::<8>() else {
        return 0;
    };
    let ([x0, x1, ..], _) = x.as_chunks::<8>() else {
        return 0;
    };
    let p0 = unpack_q6_k_chunk8(*ql0, *qh0, l_sh, h_sh) * wide::i32x8::new(x0.map(i32::from));
    let p1 = unpack_q6_k_chunk8(*ql1, *qh1, l_sh, h_sh) * wide::i32x8::new(x1.map(i32::from));
    (p0 + p1).reduce_add()
}

/// Portable `wide::i32x8` reference for a single `Q6_K × Q8_K` super-block dot product.
#[inline]
#[must_use]
pub fn dot_block_q6_k_q8_k_scalar<W: Q6kBlock, X: Q8kBlock>(w_blk: &W, x_blk: &X) -> f32 {
    let x_d = x_blk.d();
    if x_d == 0.0 {
        return 0.0;
    }
    let d_all = f16::from_bits(w_blk.d_bits()).to_f32() * x_d;
    let mut sum_i32 = 0i32;
    let (low_chunks, _) = w_blk.ql().as_chunks::<16>();
    let (high_chunks, _) = w_blk.qh().as_chunks::<16>();
    let (x_chunks, _) = x_blk.qs().as_chunks::<16>();
    let scales = w_blk.scales();

    for half in 0..2 {
        let (sc_base, low_base, high_base, x_base) = (half * 8, half * 4, half * 2, half * 8);
        for is in 0..2 {
            let (Some(ql0_s), Some(ql32_s), Some(qh_s)) = (
                low_chunks.get(low_base + is),
                low_chunks.get(low_base + 2 + is),
                high_chunks.get(high_base + is),
            ) else {
                continue;
            };
            let (Some(x1_s), Some(x2_s), Some(x3_s), Some(x4_s)) = (
                x_chunks.get(x_base + is),
                x_chunks.get(x_base + 2 + is),
                x_chunks.get(x_base + 4 + is),
                x_chunks.get(x_base + 6 + is),
            ) else {
                continue;
            };
            let (Some(&s1), Some(&s2), Some(&s3), Some(&s4)) = (
                scales.get(sc_base + is),
                scales.get(sc_base + is + 2),
                scales.get(sc_base + is + 4),
                scales.get(sc_base + is + 6),
            ) else {
                continue;
            };
            sum_i32 += i32::from(s1) * dot_q6_k_sub16(ql0_s, qh_s, x1_s, 0, 0)
                + i32::from(s2) * dot_q6_k_sub16(ql32_s, qh_s, x2_s, 0, 2)
                + i32::from(s3) * dot_q6_k_sub16(ql0_s, qh_s, x3_s, 4, 4)
                + i32::from(s4) * dot_q6_k_sub16(ql32_s, qh_s, x4_s, 4, 6);
        }
    }
    d_all * i32_to_f32(sum_i32)
}

/// Portable scalar reference for a 4-row `Q6_K × Q8_K` tile.
#[inline]
#[must_use]
pub fn qmv_tile_q6_k_q8_k_scalar<W: Q6kBlock, X: Q8kBlock>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    let mut acc = [0.0f32; TILE_LANES];
    for (pack, x_blk) in tile_blocks.iter().zip(x) {
        for (acc_l, w_blk) in acc.iter_mut().zip(pack) {
            *acc_l += dot_block_q6_k_q8_k_scalar(w_blk, x_blk);
        }
    }
    acc
}

/// Portable SIMD tile kernels shared by every tier, generic over [`crate::kernels::simd::IntDot`].
pub(super) mod fused {
    use half::f16;
    use wide::{bytemuck::cast, f32x4, i8x16, i32x4, u8x16};

    use super::{
        Iq4NlBlock, KVALUES_IQ4NL, Q4_0Block, Q4kBlock, Q6kBlock, Q8_0Block, Q8_1Block, Q8kBlock,
        TILE_LANES, TileLanes, unpack_q4_k_scales_mins,
    };
    use crate::kernels::simd::{I8x32, IntDot, load_i8x32, load_u8x32, split_nibbles};

    /// `Q8_K` sub-blocks (32 activations each) per super-block.
    pub(super) const Q8_K_SUBS: usize = 8;
    /// 16-byte `Q6_K` chunks per super-block quarter.
    const Q6_K_QUARTERS: usize = 4;

    /// Four `f16` bit patterns widened to `f32` lanes.
    #[inline]
    pub(super) fn f16x4(bits: [u16; TILE_LANES]) -> f32x4 {
        f32x4::new(bits.map(|b| f16::from_bits(b).to_f32()))
    }

    /// `acc + (w_d · x_d) · dot` on four lanes, in scalar reference order.
    #[inline]
    pub(super) fn scale_accumulate(acc: f32x4, w_d: f32x4, x_d: f32, dots: i32x4) -> f32x4 {
        acc + (w_d * f32x4::splat(x_d)) * dots.round_float()
    }

    #[inline]
    fn q8_0_dots<D: IntDot, W: Q8_0Block>(dot: D, pack: &[W; TILE_LANES], q: I8x32) -> i32x4 {
        let [w0, w1, w2, w3] = pack;
        let rows = [
            load_i8x32(w0.qs()),
            load_i8x32(w1.qs()),
            load_i8x32(w2.qs()),
            load_i8x32(w3.qs()),
        ];
        dot.dot32_rows4(&rows, q)
    }

    #[inline]
    fn q8_0_scales<W: Q8_0Block>(pack: &[W; TILE_LANES]) -> f32x4 {
        let [w0, w1, w2, w3] = pack;
        f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()])
    }

    #[inline]
    pub(super) fn qmv_tile_q8_0<D: IntDot, W: Q8_0Block, X: Q8_1Block>(
        dot: D,
        tile_blocks: &[[W; TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        let mut acc = f32x4::ZERO;
        for (pack, x_blk) in tile_blocks.iter().zip(x) {
            let dots = q8_0_dots(dot, pack, load_i8x32(x_blk.qs()));
            acc = scale_accumulate(acc, q8_0_scales(pack), x_blk.d(), dots);
        }
        acc.to_array()
    }

    #[inline]
    pub(super) fn qmv_tile_pair_q8_0<D: IntDot, W: Q8_0Block, X: Q8_1Block>(
        dot: D,
        tile_a: &[[W; TILE_LANES]],
        tile_b: &[[W; TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        let mut acc_a = f32x4::ZERO;
        let mut acc_b = f32x4::ZERO;
        for ((pack_a, pack_b), x_blk) in tile_a.iter().zip(tile_b).zip(x) {
            let q = load_i8x32(x_blk.qs());
            let x_d = x_blk.d();
            acc_a = scale_accumulate(acc_a, q8_0_scales(pack_a), x_d, q8_0_dots(dot, pack_a, q));
            acc_b = scale_accumulate(acc_b, q8_0_scales(pack_b), x_d, q8_0_dots(dot, pack_b, q));
        }
        (acc_a.to_array(), acc_b.to_array())
    }

    /// Decode 32 `IQ4_NL` / `IQ4_XS` weights through the 16-entry codebook (low nibbles first).
    #[inline]
    pub(super) fn iq4_nl_codes(qs: &[u8; 16], lut: i8x16) -> I8x32 {
        let raw: u8x16 = cast(*qs);
        let (lo, hi) = split_nibbles(raw);
        [
            lut.shuffle(cast::<i8x16, u8x16>(lo)),
            lut.shuffle(cast::<i8x16, u8x16>(hi)),
        ]
    }

    #[inline]
    pub(super) fn qmv_tile_iq4_nl<D: IntDot, W: Iq4NlBlock, X: Q8_1Block>(
        dot: D,
        tile_blocks: &[[W; TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        let lut = i8x16::new(KVALUES_IQ4NL);
        let mut acc = f32x4::ZERO;
        for (pack, x_blk) in tile_blocks.iter().zip(x) {
            let [w0, w1, w2, w3] = pack;
            let q = load_i8x32(x_blk.qs());
            let rows = [
                iq4_nl_codes(w0.qs(), lut),
                iq4_nl_codes(w1.qs(), lut),
                iq4_nl_codes(w2.qs(), lut),
                iq4_nl_codes(w3.qs(), lut),
            ];
            let dots = dot.dot32_rows4(&rows, q);
            let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
            acc = scale_accumulate(acc, w_d, x_blk.d(), dots);
        }
        acc.to_array()
    }

    /// One `Q8_K` super-block split into its eight 32-element sub-blocks and their sums.
    #[inline]
    pub(super) fn q8_k_subblocks<X: Q8kBlock>(x_blk: &X) -> ([I8x32; Q8_K_SUBS], [i32; Q8_K_SUBS]) {
        let (chunks, _) = x_blk.qs().as_chunks::<32>();
        let mut subs = [[i8x16::ZERO; 2]; Q8_K_SUBS];
        for (dst, chunk) in subs.iter_mut().zip(chunks) {
            *dst = load_i8x32(chunk);
        }
        let bsums = x_blk.bsums();
        let at = |i: usize| bsums.get(i).map_or(0, |&v| i32::from(v));
        let pair_sums = std::array::from_fn(|j| at(j * 2).wrapping_add(at(j * 2 + 1)));
        (subs, pair_sums)
    }

    /// `(Σ_j sc_j · dot_j, Σ_j m_j · bsum_j)` of one `Q4_K` super-block row.
    #[inline]
    fn q4_k_row<D: IntDot, W: Q4kBlock>(
        dot: D,
        w_blk: &W,
        x_subs: &[I8x32; Q8_K_SUBS],
        pair_sums: &[i32; Q8_K_SUBS],
    ) -> (i32, i32) {
        let (sc, mins) = unpack_q4_k_scales_mins(w_blk.scales());
        let (chunks, _) = w_blk.qs().as_chunks::<32>();
        let (sub_pairs, _) = x_subs.as_chunks::<2>();
        let (sc_pairs, _) = sc.as_chunks::<2>();
        let mut scaled = 0i32;
        for ((chunk, &[x_even, x_odd]), &[sc_even, sc_odd]) in
            chunks.iter().zip(sub_pairs).zip(sc_pairs)
        {
            let [ra, rb] = load_u8x32(chunk);
            let ((lo_a, hi_a), (lo_b, hi_b)) = (split_nibbles(ra), split_nibbles(rb));
            let z = i32x4::ZERO;
            let dot_even = dot.dot32(z, [lo_a, lo_b], x_even).reduce_add();
            let dot_odd = dot.dot32(z, [hi_a, hi_b], x_odd).reduce_add();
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
    pub(super) fn qmv_tile_q4_k<D: IntDot, W: Q4kBlock, X: Q8kBlock>(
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
            let rows = [w0, w1, w2, w3].map(|w| q4_k_row(dot, w, &x_subs, &pair_sums));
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

    /// `2^k · v` per byte (wrapping), i.e. a left shift by `k` bits.
    #[inline]
    pub(super) fn shl_bytes(v: u8x16, k: u32) -> u8x16 {
        (0..k).fold(v, |acc, _| acc + acc)
    }

    /// Signed 6-bit `Q6_K` weights `((lo & 0xF) | (hi & 0x30)) − 32`.
    #[inline]
    fn q6_values(lo: u8x16, hi: u8x16) -> i8x16 {
        let low = lo & u8x16::splat(0x0F);
        let high = hi & u8x16::splat(0x30);
        cast::<u8x16, i8x16>(low | high) - i8x16::splat(32)
    }

    /// `Σ s · (q · x)` over one 64-weight quarter of a `Q6_K` super-block.
    #[inline]
    fn q6_k_quarter<D: IntDot>(
        dot: D,
        (ql0, ql32, qh): (u8x16, u8x16, u8x16),
        scales: [i8; 4],
        xs: [i8x16; 4],
        acc: i32x4,
    ) -> i32x4 {
        let weights = [
            q6_values(ql0, shl_bytes(qh, 4)),
            q6_values(ql32, shl_bytes(qh, 2)),
            q6_values(ql0.unbounded_shr_scalar(4), qh),
            q6_values(ql32.unbounded_shr_scalar(4), qh.unbounded_shr_scalar(2)),
        ];
        weights
            .into_iter()
            .zip(xs)
            .zip(scales)
            .fold(acc, |acc, ((w, xv), s)| {
                acc + dot.dot4(i32x4::ZERO, w, xv) * i32x4::splat(i32::from(s))
            })
    }

    /// The activation chunks each `Q6_K` quarter multiplies: quarter `(half, is)` uses 16-byte
    /// chunks `8·half + is + {0, 2, 4, 6}`.
    #[inline]
    fn q6_k_activations<X: Q8kBlock>(x_blk: &X) -> [[i8x16; 4]; Q6_K_QUARTERS] {
        let (chunks, _) = x_blk.qs().as_chunks::<16>();
        let at = |i: usize| chunks.get(i).map_or(i8x16::ZERO, |&c| i8x16::new(c));
        std::array::from_fn(|quarter| {
            let base = quarter.div_euclid(2) * 8 + quarter % 2;
            [at(base), at(base + 2), at(base + 4), at(base + 6)]
        })
    }

    /// Exact `Σ scale · q · x` of one `Q6_K` super-block row.
    #[inline]
    fn q6_k_row<D: IntDot, W: Q6kBlock>(
        dot: D,
        w_blk: &W,
        xs: &[[i8x16; 4]; Q6_K_QUARTERS],
    ) -> i32 {
        let (ql, _) = w_blk.ql().as_chunks::<16>();
        let (qh, _) = w_blk.qh().as_chunks::<16>();
        let scales = w_blk.scales();
        let mut acc = i32x4::ZERO;
        for (quarter, &x_quarter) in xs.iter().enumerate() {
            let (half, is) = (quarter.div_euclid(2), quarter % 2);
            let low = |i: usize| ql.get(i).map_or(u8x16::ZERO, |&c| u8x16::new(c));
            let ql0 = low(half * 4 + is);
            let ql32 = low(half * 4 + 2 + is);
            let qh_v = qh
                .get(half * 2 + is)
                .map_or(u8x16::ZERO, |&c| u8x16::new(c));
            let sc = |k: usize| scales.get(half * 8 + is + k).map_or(0, |&v| v);
            acc = q6_k_quarter(
                dot,
                (ql0, ql32, qh_v),
                [sc(0), sc(2), sc(4), sc(6)],
                x_quarter,
                acc,
            );
        }
        acc.reduce_add()
    }

    #[inline]
    pub(super) fn dot_block_q6_k<D: IntDot, W: Q6kBlock, X: Q8kBlock>(
        dot: D,
        w_blk: &W,
        x_blk: &X,
    ) -> f32 {
        let x_d = x_blk.d();
        if x_d == 0.0 {
            return 0.0;
        }
        let d_all = f16::from_bits(w_blk.d_bits()).to_f32() * x_d;
        d_all * crate::blocks::i32_to_f32(q6_k_row(dot, w_blk, &q6_k_activations(x_blk)))
    }

    #[inline]
    pub(super) fn qmv_tile_q6_k<D: IntDot, W: Q6kBlock, X: Q8kBlock>(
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
            let xs = q6_k_activations(x_blk);
            let [w0, w1, w2, w3] = pack;
            let sums = i32x4::new([w0, w1, w2, w3].map(|w| q6_k_row(dot, w, &xs)));
            let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
            acc = scale_accumulate(acc, w_d, x_d, sums);
        }
        acc.to_array()
    }

    const ZERO_CODE_Q4_0: f32 = 8.0;

    #[inline]
    fn q4_0_codes(qs: &[u8; 16]) -> I8x32 {
        I8x32::from(split_nibbles(cast(*qs)))
    }

    #[inline]
    fn q4_0_accumulate<X: Q8_1Block>(acc: f32x4, dots: i32x4, w_d: f32x4, x_blk: &X) -> f32x4 {
        let corrected = dots.round_float().mul_add(
            f32x4::splat(x_blk.d()),
            f32x4::splat(-(ZERO_CODE_Q4_0 * x_blk.sum())),
        );
        corrected.mul_add(w_d, acc)
    }

    #[inline]
    pub(super) fn qmv_tile_q4_0<D: IntDot, W: Q4_0Block, X: Q8_1Block>(
        dot: D,
        tile_blocks: &[[W; TILE_LANES]],
        x: &[X],
    ) -> TileLanes {
        let mut acc = f32x4::ZERO;
        for (pack, x_blk) in tile_blocks.iter().zip(x) {
            let [w0, w1, w2, w3] = pack;
            let q = load_i8x32(x_blk.qs());
            let rows = [
                q4_0_codes(w0.qs()),
                q4_0_codes(w1.qs()),
                q4_0_codes(w2.qs()),
                q4_0_codes(w3.qs()),
            ];
            let dots = dot.dot32_rows4(&rows, q);
            let w_d = f16x4([w0.d_bits(), w1.d_bits(), w2.d_bits(), w3.d_bits()]);
            acc = q4_0_accumulate(acc, dots, w_d, x_blk);
        }
        acc.to_array()
    }

    #[inline]
    pub(super) fn qmv_tile_pair_q4_0<D: IntDot, W: Q4_0Block, X: Q8_1Block>(
        dot: D,
        tile_a: &[[W; TILE_LANES]],
        tile_b: &[[W; TILE_LANES]],
        x: &[X],
    ) -> (TileLanes, TileLanes) {
        let mut acc_a = f32x4::ZERO;
        let mut acc_b = f32x4::ZERO;
        for ((pack_a, pack_b), x_blk) in tile_a.iter().zip(tile_b).zip(x) {
            let q = load_i8x32(x_blk.qs());
            let [a0, a1, a2, a3] = pack_a;
            let [b0, b1, b2, b3] = pack_b;
            let rows_a = [
                q4_0_codes(a0.qs()),
                q4_0_codes(a1.qs()),
                q4_0_codes(a2.qs()),
                q4_0_codes(a3.qs()),
            ];
            let rows_b = [
                q4_0_codes(b0.qs()),
                q4_0_codes(b1.qs()),
                q4_0_codes(b2.qs()),
                q4_0_codes(b3.qs()),
            ];
            let wd_a = f16x4([a0.d_bits(), a1.d_bits(), a2.d_bits(), a3.d_bits()]);
            let wd_b = f16x4([b0.d_bits(), b1.d_bits(), b2.d_bits(), b3.d_bits()]);
            acc_a = q4_0_accumulate(acc_a, dot.dot32_rows4(&rows_a, q), wd_a, x_blk);
            acc_b = q4_0_accumulate(acc_b, dot.dot32_rows4(&rows_b, q), wd_b, x_blk);
        }
        (acc_a.to_array(), acc_b.to_array())
    }
}

/// Portable scalar reference for a 4-row `Q4_0 × Q8_1` tile (`L195.C`).
#[must_use]
pub fn qmv_tile_q4_0_q8_1_scalar<W: Q4_0Block, X: Q8_1Block>(
    tile_blocks: &[[W; TILE_LANES]],
    x: &[X],
) -> TileLanes {
    fused::qmv_tile_q4_0(crate::kernels::simd::Portable, tile_blocks, x)
}

/// Generate a tier dispatcher that runs the shared fused kernel with the tier's dot strategy.
macro_rules! define_gguf_tile_dispatcher {
    (
        $(#[$doc:meta])*
        fn $name:ident<$w_bound:ident, $x_bound:ident> => $kernel:ident
    ) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name<W: $w_bound, X: $x_bound>(
            tier: CpuKernelTier,
            tile_blocks: &[[W; TILE_LANES]],
            x: &[X],
        ) -> TileLanes {
            with_int_dot!(tier, |dot| fused::$kernel(dot, tile_blocks, x))
        }
    };
}

define_gguf_tile_dispatcher!(
    /// Evaluate one 4-row `Q8_0` tile against `x` (`Q8_1`) using the fastest kernel for `tier`.
    fn qmv_tile_q8_0_q8_1_for_tier<Q8_0Block, Q8_1Block> => qmv_tile_q8_0
);

/// Evaluate two 4-row `Q8_0` tiles (`tile_a`, `tile_b`) against `x` (`Q8_1`) in a single pass.
#[must_use]
pub fn qmv_tile_pair_q8_0_q8_1_for_tier<W: Q8_0Block, X: Q8_1Block>(
    tier: CpuKernelTier,
    tile_a: &[[W; TILE_LANES]],
    tile_b: &[[W; TILE_LANES]],
    x: &[X],
) -> (TileLanes, TileLanes) {
    with_int_dot!(tier, |dot| fused::qmv_tile_pair_q8_0(
        dot, tile_a, tile_b, x
    ))
}

define_gguf_tile_dispatcher!(
    /// Evaluate one 4-row `IQ4_NL` tile against `x` (`Q8_1`) using the fastest kernel for `tier`.
    fn qmv_tile_iq4_nl_q8_1_for_tier<Iq4NlBlock, Q8_1Block> => qmv_tile_iq4_nl
);

define_gguf_tile_dispatcher!(
    /// Evaluate one 4-row zero-copy `Q4_0` tile against `x` (`Q8_1`) using the fastest kernel for `tier` (`L195.C`).
    fn qmv_tile_q4_0_q8_1_for_tier<Q4_0Block, Q8_1Block> => qmv_tile_q4_0
);

/// Evaluate two 4-row zero-copy `Q4_0` tiles (`tile_a`, `tile_b`) against `x` (`Q8_1`) in one pass (`L195.C`).
#[must_use]
pub fn qmv_tile_pair_q4_0_q8_1_for_tier<W: Q4_0Block, X: Q8_1Block>(
    tier: CpuKernelTier,
    tile_a: &[[W; TILE_LANES]],
    tile_b: &[[W; TILE_LANES]],
    x: &[X],
) -> (TileLanes, TileLanes) {
    with_int_dot!(tier, |dot| fused::qmv_tile_pair_q4_0(
        dot, tile_a, tile_b, x
    ))
}

define_gguf_tile_dispatcher!(
    /// Evaluate one 4-row `Q4_K` tile against `x` (`Q8_K`) using the fastest kernel for `tier`.
    fn qmv_tile_q4_k_q8_k_for_tier<Q4kBlock, Q8kBlock> => qmv_tile_q4_k
);

/// Evaluate one `Q6_K × Q8_K` super-block dot product using the fastest kernel for `tier`.
#[must_use]
pub fn vec_dot_q6_k_q8_k_for_tier<W: Q6kBlock, X: Q8kBlock>(
    tier: CpuKernelTier,
    w_blk: &W,
    x_blk: &X,
) -> f32 {
    with_int_dot!(tier, |dot| fused::dot_block_q6_k(dot, w_blk, x_blk))
}

define_gguf_tile_dispatcher!(
    /// Evaluate one 4-row `Q6_K` tile against `x` (`Q8_K`) using the fastest kernel for `tier`.
    fn qmv_tile_q6_k_q8_k_for_tier<Q6kBlock, Q8kBlock> => qmv_tile_q6_k
);
