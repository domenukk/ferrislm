//! Integer SIMD dot-product kernels (`Q4 × Q8_1 -> i32` and `i8 × i8 -> i32`) (`L110.A.1`).
//!
//! Evaluates 1-row and 4-row register-blocked integer dot products between 4-bit packed weights
//! (`u32` words of 8 nibbles) or signed `i8` codebook weights and quantized `i8` activations
//! (`BlockQ8_1` / `BlockQ8_K`).
//!
//! Powered by [`wide::i32x8`], which lowers at compile time to `AVX2` on `x86_64`, `NEON` on
//! `aarch64`, and `simd128` (`v128`) on `wasm32-unknown-unknown` with zero `unsafe` code and
//! **bit-for-bit identical `i32` sums** across all targets.

use wide::i32x8;

pub use crate::layout::unpack_word_i32x8;
use crate::layout::{LANES, NIBBLE_BITS, NIBBLE_MASK, NIBBLES_PER_WORD};

/// Number of `i8` elements in a canonical `Q8_1` / `Q4` block.
pub const Q8_BLOCK_ELEMS: usize = 32;

/// Number of packed `u32` words (8 nibbles/word) in a 32-element 4-bit block.
pub const Q4_WORDS_PER_BLOCK32: usize = 4;

/// Integer dot-product backend tier (`L110.A.1`).
///
/// [`wide::i32x8`] lowers automatically to the target's native SIMD ISA (`AVX2`, `NEON`, `wasm32`
/// `simd128`), so only `PortableScalar` (reference) and `PortableWideSimd` (`wide`) exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Int8DotIsa {
    /// Portable scalar reference implementation.
    PortableScalar,
    /// Portable 256-bit [`wide::i32x8`] vector implementation (`AVX2` / `NEON` / `wasm32` `simd128`).
    PortableWideSimd,
}

impl Int8DotIsa {
    /// Alias for [`Self::PortableScalar`].
    pub const SCALAR: Self = Self::PortableScalar;
    /// Alias for [`Self::PortableWideSimd`].
    pub const WIDE: Self = Self::PortableWideSimd;
    /// Backwards-compatible alias for [`Self::PortableWideSimd`] (`wide` lowers to `NEON`).
    pub const ARM64_DOT_PROD: Self = Self::PortableWideSimd;
    /// Backwards-compatible alias for [`Self::PortableWideSimd`] (`wide` lowers to `NEON`).
    pub const ARM64_I8MM: Self = Self::PortableWideSimd;
    /// Backwards-compatible alias for [`Self::PortableWideSimd`] (`wide` lowers to `AVX2`).
    pub const X86_AVX2_VNNI: Self = Self::PortableWideSimd;

    /// All backend variants available for parity testing on any host.
    #[must_use]
    pub const fn all_variants() -> &'static [Self] {
        &[Self::PortableScalar, Self::PortableWideSimd]
    }

    /// Select the [`wide::i32x8`] SIMD backend (compile-time lowered to `AVX2` / `NEON` / `simd128`).
    #[inline]
    #[must_use]
    pub const fn detect() -> Self {
        Self::PortableWideSimd
    }

    /// Human-readable identifier for telemetry and parity reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PortableScalar => "scalar-i32",
            Self::PortableWideSimd => "wide-i32x8",
        }
    }

    /// Single-row integer dot product of signed `i8` activations `qs` with 4-bit nibbles in `packed_u4`.
    #[inline]
    #[must_use]
    pub fn group_dot_q4_q8(self, qs: &[i8], packed_u4: &[u32]) -> i32 {
        match self {
            Self::PortableScalar => group_dot_q4_q8_scalar(qs, packed_u4),
            Self::PortableWideSimd => group_dot_q4_q8_wide(qs, packed_u4),
        }
    }

    /// Simultaneous 4-row integer dot product of signed `i8` activations `qs` with 4 rows of
    /// 4-bit packed weights (`w0`, `w1`, `w2`, `w3`).
    #[inline]
    #[must_use]
    pub fn group_dot_q4_q8_x4(
        self,
        qs: &[i8],
        w0: &[u32],
        w1: &[u32],
        w2: &[u32],
        w3: &[u32],
    ) -> [i32; 4] {
        match self {
            Self::PortableScalar => group_dot_q4_q8_x4_scalar(qs, w0, w1, w2, w3),
            Self::PortableWideSimd => group_dot_q4_q8_x4_wide(qs, w0, w1, w2, w3),
        }
    }

    /// Signed `i8 × i8 -> i32` dot product on this backend.
    #[inline]
    #[must_use]
    pub fn dot_i8(self, a: &[i8], b: &[i8]) -> i32 {
        match self {
            Self::PortableScalar => dot_i8_scalar(a, b),
            Self::PortableWideSimd => dot_i8_wide(a, b),
        }
    }
}

/// Widen an 8-element `i8` slice chunk into an 8-lane [`i32x8`] vector.
#[inline]
#[must_use]
pub fn widen_i8x8_to_i32x8(chunk: [i8; LANES]) -> i32x8 {
    i32x8::new(chunk.map(i32::from))
}

/// Reduce an 8-lane [`i32x8`] accumulator vector to a scalar `i32` via [`i32x8::reduce_add`].
#[inline]
#[must_use]
pub fn reduce_lanes_i32x8(lanes: i32x8) -> i32 {
    lanes.reduce_add()
}

/// Scalar reference for `group_dot_q4_q8`.
#[inline]
#[must_use]
pub fn group_dot_q4_q8_scalar(qs: &[i8], packed_u4: &[u32]) -> i32 {
    let mut sum: i32 = 0;
    let (q_chunks, q_rem) = qs.as_chunks::<NIBBLES_PER_WORD>();
    let mut w_iter = packed_u4.iter();

    for (q_chunk, &word) in q_chunks.iter().zip(w_iter.by_ref()) {
        let mut rest = word;
        for &q in q_chunk {
            let nibble = (rest & u32::from(NIBBLE_MASK)).cast_signed();
            sum = sum.wrapping_add(i32::from(q) * nibble);
            rest >>= NIBBLE_BITS;
        }
    }

    if !q_rem.is_empty()
        && let Some(&word) = w_iter.next()
    {
        let mut rest = word;
        for &q in q_rem {
            let nibble = (rest & u32::from(NIBBLE_MASK)).cast_signed();
            sum = sum.wrapping_add(i32::from(q) * nibble);
            rest >>= NIBBLE_BITS;
        }
    }

    sum
}

/// Vectorized [`wide::i32x8`] implementation of `group_dot_q4_q8`.
#[inline]
#[must_use]
pub fn group_dot_q4_q8_wide(qs: &[i8], packed_u4: &[u32]) -> i32 {
    let mut acc = i32x8::ZERO;
    let (q_chunks, q_rem) = qs.as_chunks::<LANES>();
    let mut w_iter = packed_u4.iter();

    for (&q_arr, &word) in q_chunks.iter().zip(w_iter.by_ref()) {
        acc += widen_i8x8_to_i32x8(q_arr) * unpack_word_i32x8(word);
    }

    let mut sum = acc.reduce_add();
    if !q_rem.is_empty()
        && let Some(&word) = w_iter.next()
    {
        sum = sum.wrapping_add(group_dot_q4_q8_scalar(q_rem, &[word]));
    }
    sum
}

/// Scalar reference for 4-row `group_dot_q4_q8_x4`.
#[inline]
#[must_use]
pub fn group_dot_q4_q8_x4_scalar(
    qs: &[i8],
    w0: &[u32],
    w1: &[u32],
    w2: &[u32],
    w3: &[u32],
) -> [i32; 4] {
    [
        group_dot_q4_q8_scalar(qs, w0),
        group_dot_q4_q8_scalar(qs, w1),
        group_dot_q4_q8_scalar(qs, w2),
        group_dot_q4_q8_scalar(qs, w3),
    ]
}

/// Simultaneous 4-row integer dot product using [`wide::i32x8`] register blocking (`L110.A.1`).
///
/// Loads each 8-element `i8` activation chunk into an [`i32x8`] register once and multiplies across
/// 4 weight rows simultaneously, cutting activation load instructions by 4x.
#[inline]
#[must_use]
pub fn group_dot_q4_q8_x4_wide(
    qs: &[i8],
    w0: &[u32],
    w1: &[u32],
    w2: &[u32],
    w3: &[u32],
) -> [i32; 4] {
    let mut acc0 = i32x8::ZERO;
    let mut acc1 = i32x8::ZERO;
    let mut acc2 = i32x8::ZERO;
    let mut acc3 = i32x8::ZERO;

    let (q_chunks, q_rem) = qs.as_chunks::<LANES>();
    let mut i0 = w0.iter();
    let mut i1 = w1.iter();
    let mut i2 = w2.iter();
    let mut i3 = w3.iter();

    for ((((&q_arr, &u0), &u1), &u2), &u3) in q_chunks
        .iter()
        .zip(i0.by_ref())
        .zip(i1.by_ref())
        .zip(i2.by_ref())
        .zip(i3.by_ref())
    {
        let q_vec = widen_i8x8_to_i32x8(q_arr);
        acc0 += q_vec * unpack_word_i32x8(u0);
        acc1 += q_vec * unpack_word_i32x8(u1);
        acc2 += q_vec * unpack_word_i32x8(u2);
        acc3 += q_vec * unpack_word_i32x8(u3);
    }

    let mut s0 = acc0.reduce_add();
    let mut s1 = acc1.reduce_add();
    let mut s2 = acc2.reduce_add();
    let mut s3 = acc3.reduce_add();

    if !q_rem.is_empty() {
        if let Some(&u0) = i0.next() {
            s0 = s0.wrapping_add(group_dot_q4_q8_scalar(q_rem, &[u0]));
        }
        if let Some(&u1) = i1.next() {
            s1 = s1.wrapping_add(group_dot_q4_q8_scalar(q_rem, &[u1]));
        }
        if let Some(&u2) = i2.next() {
            s2 = s2.wrapping_add(group_dot_q4_q8_scalar(q_rem, &[u2]));
        }
        if let Some(&u3) = i3.next() {
            s3 = s3.wrapping_add(group_dot_q4_q8_scalar(q_rem, &[u3]));
        }
    }

    [s0, s1, s2, s3]
}

/// Runtime-dispatched single-row `Q4 × Q8_1 -> i32` dot product.
#[inline]
#[must_use]
pub fn group_dot_q4_q8(qs: &[i8], packed_u4: &[u32]) -> i32 {
    group_dot_q4_q8_wide(qs, packed_u4)
}

/// Runtime-dispatched 4-row `Q4 × Q8_1 -> [i32; 4]` dot product (`L110.A.1`).
#[inline]
#[must_use]
pub fn group_dot_q4_q8_x4(qs: &[i8], w0: &[u32], w1: &[u32], w2: &[u32], w3: &[u32]) -> [i32; 4] {
    group_dot_q4_q8_x4_wide(qs, w0, w1, w2, w3)
}

/// Pre-widened 32-element `i8` / `u4` block stored as two 16-lane [`wide::i16x16`] vectors.
pub type WidenedBlock32 = [wide::i16x16; 2];

#[inline]
const fn unpack_u64_nibbles_i16(pair: u64) -> [i16; 16] {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = pair.to_le_bytes();
    [
        (b0 & 0x0F) as i16,
        (b0 >> 4) as i16,
        (b1 & 0x0F) as i16,
        (b1 >> 4) as i16,
        (b2 & 0x0F) as i16,
        (b2 >> 4) as i16,
        (b3 & 0x0F) as i16,
        (b3 >> 4) as i16,
        (b4 & 0x0F) as i16,
        (b4 >> 4) as i16,
        (b5 & 0x0F) as i16,
        (b5 >> 4) as i16,
        (b6 & 0x0F) as i16,
        (b6 >> 4) as i16,
        (b7 & 0x0F) as i16,
        (b7 >> 4) as i16,
    ]
}

/// Pre-widen a 32-element signed `i8` block once for reuse across all output rows in batched `QMM`.
#[inline]
#[must_use]
pub fn widen_block32_i8(qs: &[i8; Q8_BLOCK_ELEMS]) -> WidenedBlock32 {
    let &[lo, hi] = qs.as_chunks::<16>().0 else {
        return [wide::i16x16::ZERO; 2];
    };
    [
        wide::i16x16::new(lo.map(i16::from)),
        wide::i16x16::new(hi.map(i16::from)),
    ]
}

/// Pre-unpack four packed `u32` weight words (32 4-bit nibbles) once for reuse across `M` tokens in batched `QMM`.
#[inline]
#[must_use]
pub fn unpack_block32_u4(words: &[u32; Q4_WORDS_PER_BLOCK32]) -> WidenedBlock32 {
    let lo_pair = u64::from(words[0]) | (u64::from(words[1]) << 32);
    let hi_pair = u64::from(words[2]) | (u64::from(words[3]) << 32);
    [
        wide::i16x16::new(unpack_u64_nibbles_i16(lo_pair)),
        wide::i16x16::new(unpack_u64_nibbles_i16(hi_pair)),
    ]
}

/// Simultaneous 4-row dot product between one pre-widened activation block and four pre-unpacked weight blocks.
#[inline]
#[must_use]
pub fn dot_prewidened_block32_x4(
    q: &WidenedBlock32,
    w0: &WidenedBlock32,
    w1: &WidenedBlock32,
    w2: &WidenedBlock32,
    w3: &WidenedBlock32,
) -> [i32; 4] {
    let [q0, q1] = *q;
    [
        (q0.dot(w0[0]) + q1.dot(w0[1])).reduce_add(),
        (q0.dot(w1[0]) + q1.dot(w1[1])).reduce_add(),
        (q0.dot(w2[0]) + q1.dot(w2[1])).reduce_add(),
        (q0.dot(w3[0]) + q1.dot(w3[1])).reduce_add(),
    ]
}

/// Scalar reference for signed `i8 × i8 -> i32` dot product.
#[inline]
#[must_use]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b.iter()).fold(0i32, |acc, (&x, &y)| {
        acc.wrapping_add(i32::from(x) * i32::from(y))
    })
}

/// Vectorized [`wide::i32x8`] implementation of signed `i8 × i8 -> i32` dot product.
#[inline]
#[must_use]
pub fn dot_i8_wide(a: &[i8], b: &[i8]) -> i32 {
    let len = a.len().min(b.len());
    let a = a.get(..len).unwrap_or(&[]);
    let b = b.get(..len).unwrap_or(&[]);
    let mut acc = i32x8::ZERO;
    let (a_chunks, a_rem) = a.as_chunks::<LANES>();
    let (b_chunks, b_rem) = b.as_chunks::<LANES>();

    for (&ca, &cb) in a_chunks.iter().zip(b_chunks.iter()) {
        acc += widen_i8x8_to_i32x8(ca) * widen_i8x8_to_i32x8(cb);
    }

    acc.reduce_add().wrapping_add(dot_i8_scalar(a_rem, b_rem))
}

/// Runtime-dispatched signed `i8 × i8 -> i32` dot product.
#[inline]
#[must_use]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    dot_i8_wide(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_int8_dot_isa_all_variants_bit_exact() {
        let mut qs = [0i8; 64];
        for (i, slot) in qs.iter_mut().enumerate() {
            let idx_i32 = match i32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            *slot = match i8::try_from((idx_i32 * 7 - 110) % 127).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
        }
        let w0 = [
            0x0123_4567,
            0x89AB_CDEF,
            0xFEDC_BA98,
            0x7654_3210,
            0x1357_9BDF,
            0x2468_ACE0,
            0x0F0F_0F0F,
            0xF0F0_F0F0,
        ];
        let w1 = [
            0x1111_2222,
            0x3333_4444,
            0x5555_6666,
            0x7777_8888,
            0x9999_AAAA,
            0xBBBB_CCCC,
            0xDDDD_EEEE,
            0xFFFF_0000,
        ];
        let w2 = [
            0xA5A5_5A5A,
            0x3C3C_C3C3,
            0x0F00_F00F,
            0x1234_5678,
            0x9ABC_DEF0,
            0x0FED_CBA9,
            0x8765_4321,
            0x5555_AAAA,
        ];
        let w3 = [
            0xFFFF_FFFF,
            0x0000_0000,
            0x8888_8888,
            0x7777_7777,
            0x1212_3434,
            0x5656_7878,
            0x9A9A_BCBC,
            0xDEDE_F0F0,
        ];

        let expected_single = group_dot_q4_q8_scalar(&qs, &w0);
        let expected_x4 = group_dot_q4_q8_x4_scalar(&qs, &w0, &w1, &w2, &w3);

        for &isa in Int8DotIsa::all_variants() {
            assert_eq!(
                isa.group_dot_q4_q8(&qs, &w0),
                expected_single,
                "ISA {} diverged on single-row dot",
                isa.name()
            );
            assert_eq!(
                isa.group_dot_q4_q8_x4(&qs, &w0, &w1, &w2, &w3),
                expected_x4,
                "ISA {} diverged on 4-row dot",
                isa.name()
            );
        }
    }
}
