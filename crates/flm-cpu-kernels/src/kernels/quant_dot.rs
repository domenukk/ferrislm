//! Quantized integer dot-product kernels shared by every tier (`L141.B.2`, `L152.A`).
//!
//! Each kernel is written once against the [`IntDot`] strategy and instantiated per tier through
//! [`with_int_dot!`](crate::kernels::simd::with_int_dot): portable `wide` code everywhere, plus
//! `sdot` on `AArch64` CPUs with `FEAT_DotProd`. Integer sums are exact, so every tier is
//! bit-identical to [`crate::kernels::scalar`].
#![forbid(unsafe_code)]

use wide::i32x4;

use crate::{
    blocks::{Q8_BLOCK_ELEMS, get_scale_min_k4, i32_to_f32},
    kernels::{
        scalar,
        simd::{
            IntDot, first_words, load_i8x32, load_u8x32, split_nibbles, unpack_nibble_words,
            with_int_dot,
        },
    },
    tier::CpuKernelTier,
};

/// Packed nibble words per 32-element block.
const BLOCK_WORDS: usize = Q8_BLOCK_ELEMS.div_euclid(8);
/// `Q4_K` packed weight bytes per super-block.
const Q4_K_QS_BYTES: usize = 128;
/// `Q8_K` activations per super-block.
const Q8_K_QS: usize = 256;
/// `Q4_K` packed scale bytes.
const Q4_K_SCALE_BYTES: usize = 12;
/// `Q8_K` 16-element sums per super-block.
const Q8_K_BSUMS: usize = 16;

/// Signed `i8 · i8` dot product over the common length of `a` and `b`.
#[inline]
fn dot_i8_with<D: IntDot>(dot: D, a: &[i8], b: &[i8]) -> i32 {
    let (a_blocks, a_tail) = a.as_chunks::<Q8_BLOCK_ELEMS>();
    let (b_blocks, b_tail) = b.as_chunks::<Q8_BLOCK_ELEMS>();
    let mut acc = i32x4::ZERO;
    for (ab, bb) in a_blocks.iter().zip(b_blocks) {
        acc = dot.dot32(acc, load_i8x32(ab), load_i8x32(bb));
    }
    let mut sum = acc.reduce_add();
    let full = a_blocks.len().min(b_blocks.len()) * Q8_BLOCK_ELEMS;
    let (a_rest, b_rest) = if a_blocks.len() == b_blocks.len() {
        (a_tail, b_tail)
    } else {
        (a.get(full..).unwrap_or(&[]), b.get(full..).unwrap_or(&[]))
    };
    for (&x, &y) in a_rest.iter().zip(b_rest) {
        sum = sum.wrapping_add(i32::from(x) * i32::from(y));
    }
    sum
}

/// `Affine4` (`0..=15` nibbles) single-row dot product.
#[inline]
fn dot_affine4_with<D: IntDot>(dot: D, qs: &[i8], packed_u4: &[u32]) -> i32 {
    let (q_blocks, _) = qs.as_chunks::<Q8_BLOCK_ELEMS>();
    let (w_blocks, _) = packed_u4.as_chunks::<BLOCK_WORDS>();
    let mut acc = i32x4::ZERO;
    for (qb, &wb) in q_blocks.iter().zip(w_blocks) {
        acc = dot.dot32(acc, unpack_nibble_words(wb), load_i8x32(qb));
    }
    let done = q_blocks.len().min(w_blocks.len());
    acc.reduce_add().wrapping_add(scalar::dot_affine4_q8_1(
        qs.get(done * Q8_BLOCK_ELEMS..).unwrap_or(&[]),
        packed_u4.get(done * BLOCK_WORDS..).unwrap_or(&[]),
    ))
}

/// `Affine4` 4-row dot product sharing each activation block across the rows.
#[inline]
fn dot_affine4_x4_with<D: IntDot>(dot: D, qs: &[i8], w: [&[u32]; 4]) -> [i32; 4] {
    let [w0, w1, w2, w3] = w;
    let (q_blocks, _) = qs.as_chunks::<Q8_BLOCK_ELEMS>();
    let blocks = [w0, w1, w2, w3].iter().fold(q_blocks.len(), |n, row| {
        n.min(row.len().div_euclid(BLOCK_WORDS))
    });
    let mut acc = i32x4::ZERO;
    for (b, qb) in q_blocks.iter().take(blocks).enumerate() {
        let q = load_i8x32(qb);
        let off = b * BLOCK_WORDS;
        let rows = [w0, w1, w2, w3]
            .map(|row| unpack_nibble_words(first_words(row.get(off..).unwrap_or(&[]))));
        acc += dot.dot32_rows4(&rows, q);
    }
    let mut out = acc.to_array();
    let q_rest = qs.get(blocks * Q8_BLOCK_ELEMS..).unwrap_or(&[]);
    if !q_rest.is_empty() {
        let w_off = blocks * BLOCK_WORDS;
        let [r0, r1, r2, r3] = [w0, w1, w2, w3].map(|row| row.get(w_off..).unwrap_or(&[]));
        let tail = scalar::dot_affine4_q8_1_x4(q_rest, r0, r1, r2, r3);
        for (dst, t) in out.iter_mut().zip(tail) {
            *dst = dst.wrapping_add(t);
        }
    }
    out
}

#[inline]
fn bsum_pair(bsums: &[i16], j: usize) -> i32 {
    let at = |i: usize| bsums.get(i).map_or(0, |&v| i32::from(v));
    at(j * 2).wrapping_add(at(j * 2 + 1))
}

/// `Q4_K × Q8_K` super-block dot product (same float epilogue as the scalar reference).
#[inline]
fn vec_dot_q4_k_with<D: IntDot>(
    dot: D,
    w: (f32, f32, &[u8], &[u8]),
    x: (f32, &[i8], &[i16]),
) -> f32 {
    let (w_d, w_dmin, w_scales, w_qs) = w;
    let (x_d, x_qs, x_bsums) = x;
    if w_qs.len() < Q4_K_QS_BYTES
        || x_qs.len() < Q8_K_QS
        || w_scales.len() < Q4_K_SCALE_BYTES
        || x_bsums.len() < Q8_K_BSUMS
    {
        return scalar::vec_dot_q4_k_q8_k(w_d, w_dmin, w_scales, w_qs, x_d, x_qs, x_bsums);
    }
    let (mut sum_scaled, mut sum_min) = (0i32, 0i32);
    let (w_chunks, _) = w_qs.as_chunks::<32>();
    let (x_chunks, _) = x_qs.as_chunks::<32>();
    for (chunk, w_raw) in w_chunks.iter().take(4).enumerate() {
        let (j0, j1) = (chunk * 2, chunk * 2 + 1);
        let (Some(x0), Some(x1)) = (x_chunks.get(j0), x_chunks.get(j1)) else {
            break;
        };
        let [ra, rb] = load_u8x32(w_raw);
        let ((lo_a, hi_a), (lo_b, hi_b)) = (split_nibbles(ra), split_nibbles(rb));
        let dot0 = dot
            .dot32(i32x4::ZERO, [lo_a, lo_b], load_i8x32(x0))
            .reduce_add();
        let dot1 = dot
            .dot32(i32x4::ZERO, [hi_a, hi_b], load_i8x32(x1))
            .reduce_add();
        let (sc0, m0) = get_scale_min_k4(j0, w_scales);
        let (sc1, m1) = get_scale_min_k4(j1, w_scales);
        sum_scaled = sum_scaled
            .wrapping_add(i32::from(sc0).wrapping_mul(dot0))
            .wrapping_add(i32::from(sc1).wrapping_mul(dot1));
        sum_min = sum_min
            .wrapping_add(i32::from(m0).wrapping_mul(bsum_pair(x_bsums, j0)))
            .wrapping_add(i32::from(m1).wrapping_mul(bsum_pair(x_bsums, j1)));
    }
    (w_d * x_d) * i32_to_f32(sum_scaled) - (w_dmin * x_d) * i32_to_f32(sum_min)
}

/// Signed `i8` dot product with the fastest strategy for `tier`.
#[inline]
#[must_use]
pub(crate) fn dot_i8(tier: CpuKernelTier, a: &[i8], b: &[i8]) -> i32 {
    with_int_dot!(tier, |dot| dot_i8_with(dot, a, b))
}

/// `Affine4` single-row dot product with the fastest strategy for `tier`.
#[inline]
#[must_use]
pub(crate) fn dot_affine4(tier: CpuKernelTier, qs: &[i8], packed_u4: &[u32]) -> i32 {
    with_int_dot!(tier, |dot| dot_affine4_with(dot, qs, packed_u4))
}

/// `Affine4` 4-row dot product with the fastest strategy for `tier`.
#[inline]
#[must_use]
pub(crate) fn dot_affine4_x4(tier: CpuKernelTier, qs: &[i8], w: [&[u32]; 4]) -> [i32; 4] {
    with_int_dot!(tier, |dot| dot_affine4_x4_with(dot, qs, w))
}

/// `Q4_K × Q8_K` super-block dot product with the fastest strategy for `tier`.
#[inline]
#[must_use]
pub(crate) fn vec_dot_q4_k(
    tier: CpuKernelTier,
    w: (f32, f32, &[u8], &[u8]),
    x: (f32, &[i8], &[i16]),
) -> f32 {
    with_int_dot!(tier, |dot| vec_dot_q4_k_with(dot, w, x))
}

/// Generate the 9 public quantized dot entry points of one tier; every tier shares the kernels
/// above and differs only in the [`IntDot`] strategy its tier selects.
macro_rules! define_quant_tier_public_wrappers {
    (
        tier =
        $tier:expr,dot_affine4 =
        $dot_affine4:ident,dot_affine4_x4 =
        $dot_affine4_x4:ident,dot_q4_k_subblock =
        $dot_q4_k_subblock:ident,vec_dot_q4_k =
        $vec_dot_q4_k:ident,dot_iq4_nl =
        $dot_iq4_nl:ident,vec_dot_iq4_nl =
        $vec_dot_iq4_nl:ident,dot_q8_0 =
        $dot_q8_0:ident,vec_dot_q8_0 =
        $vec_dot_q8_0:ident $(,)?
    ) => {
        /// Dot product of 4-bit unsigned nibbles with signed 8-bit activations.
        #[must_use]
        pub fn $dot_affine4(qs: &[i8], packed_u4: &[u32]) -> i32 {
            $crate::kernels::quant_dot::dot_affine4($tier, qs, packed_u4)
        }

        /// 4-row simultaneous dot product of 4-bit nibbles with signed 8-bit activations.
        #[must_use]
        pub fn $dot_affine4_x4(
            qs: &[i8],
            w0: &[u32],
            w1: &[u32],
            w2: &[u32],
            w3: &[u32],
        ) -> [i32; 4] {
            $crate::kernels::quant_dot::dot_affine4_x4($tier, qs, [w0, w1, w2, w3])
        }

        /// `Q4_K` subblock integer dot product.
        #[must_use]
        pub fn $dot_q4_k_subblock(qs: &[i8], packed_u4: &[u32]) -> i32 {
            $crate::kernels::quant_dot::dot_affine4($tier, qs, packed_u4)
        }

        /// `Q4_K` superblock dot product against a `Q8_K` superblock.
        #[must_use]
        pub fn $vec_dot_q4_k(
            w_d: f32,
            w_dmin: f32,
            w_scales: &[u8],
            w_qs: &[u8],
            x_d: f32,
            x_qs: &[i8],
            x_bsums: &[i16],
        ) -> f32 {
            $crate::kernels::quant_dot::vec_dot_q4_k(
                $tier,
                (w_d, w_dmin, w_scales, w_qs),
                (x_d, x_qs, x_bsums),
            )
        }

        /// `IQ4_NL` integer dot product of decoded codebook values.
        #[must_use]
        pub fn $dot_iq4_nl(codes: &[i8], qs: &[i8], _q_sum: i32) -> i32 {
            $crate::kernels::quant_dot::dot_i8($tier, codes, qs)
        }

        /// `IQ4_NL` block dot product returning `f32`.
        #[must_use]
        pub fn $vec_dot_iq4_nl(w_d: f32, codes: &[i8], x_d: f32, _x_sum: f32, x_qs: &[i8]) -> f32 {
            (w_d * x_d)
                * $crate::blocks::i32_to_f32($crate::kernels::quant_dot::dot_i8($tier, codes, x_qs))
        }

        /// `Q8_0` integer dot product.
        #[must_use]
        pub fn $dot_q8_0(w_qs: &[i8], x_qs: &[i8], _q_sum: i32) -> i32 {
            $crate::kernels::quant_dot::dot_i8($tier, w_qs, x_qs)
        }

        /// `Q8_0` block dot product returning `f32`.
        #[must_use]
        pub fn $vec_dot_q8_0(w_d: f32, w_qs: &[i8], x_d: f32, _x_sum: f32, x_qs: &[i8]) -> f32 {
            (w_d * x_d)
                * $crate::blocks::i32_to_f32($crate::kernels::quant_dot::dot_i8($tier, w_qs, x_qs))
        }
    };
}
pub(crate) use define_quant_tier_public_wrappers;
