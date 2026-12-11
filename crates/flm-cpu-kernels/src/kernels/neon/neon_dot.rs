//! `AArch64` NEON quantized dot entry points (`L152.A.2`).
//!
//! The `neon_dotprod_*` and `neon_i8mm_*` entry points run the shared
//! `crate::kernels::quant_dot` kernels with the `sdot` strategy whenever the CPU implements
//! `FEAT_DotProd` (always true for these tiers), falling back to portable `wide` code otherwise.
#![forbid(unsafe_code)]

use crate::{kernels::quant_dot::define_quant_tier_public_wrappers, tier::CpuKernelTier};

/// Unpack one 32-bit word of 8 packed 4-bit unsigned nibbles into 8 signed 8-bit integers (`0..=15`) via SWAR.
#[inline]
#[must_use]
pub const fn unpack_word_nibbles_8(w: u32) -> [i8; 8] {
    let [e0, e1, e2, e3] = (w & 0x0F0F_0F0F).to_le_bytes();
    let [o0, o1, o2, o3] = ((w >> 4) & 0x0F0F_0F0F).to_le_bytes();
    [
        e0.cast_signed(),
        o0.cast_signed(),
        e1.cast_signed(),
        o1.cast_signed(),
        e2.cast_signed(),
        o2.cast_signed(),
        e3.cast_signed(),
        o3.cast_signed(),
    ]
}

/// Unpack 4 packed u32 words into 32 signed 8-bit integers (values 0..=15).
#[inline]
#[must_use]
pub const fn unpack_nibbles_32(packed_u4: &[u32]) -> [i8; 32] {
    let (w0, w1, w2, w3) = match packed_u4 {
        [a, b, c, d, ..] => (*a, *b, *c, *d),
        [a, b, c] => (*a, *b, *c, 0),
        [a, b] => (*a, *b, 0, 0),
        [a] => (*a, 0, 0, 0),
        [] => (0, 0, 0, 0),
    };
    let r0 = unpack_word_nibbles_8(w0);
    let r1 = unpack_word_nibbles_8(w1);
    let r2 = unpack_word_nibbles_8(w2);
    let r3 = unpack_word_nibbles_8(w3);
    [
        r0[0], r0[1], r0[2], r0[3], r0[4], r0[5], r0[6], r0[7], r1[0], r1[1], r1[2], r1[3], r1[4],
        r1[5], r1[6], r1[7], r2[0], r2[1], r2[2], r2[3], r2[4], r2[5], r2[6], r2[7], r3[0], r3[1],
        r3[2], r3[3], r3[4], r3[5], r3[6], r3[7],
    ]
}

/// Portable simulation of the ARMv8.0 pairwise addition tree using `wide::i32x8`.
#[must_use]
pub fn portable_pairwise_dot_i8(a: &[i8], b: &[i8]) -> i32 {
    crate::kernels::scalar::vec_dot_i8(a, b)
}

define_quant_tier_public_wrappers!(
    tier = CpuKernelTier::NeonDotprod,
    dot_affine4 = neon_dotprod_dot_affine4_q8_1,
    dot_affine4_x4 = neon_dotprod_dot_affine4_q8_1_x4,
    dot_q4_k_subblock = neon_dotprod_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k = neon_dotprod_vec_dot_q4_k_q8_k,
    dot_iq4_nl = neon_dotprod_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl = neon_dotprod_vec_dot_iq4_nl_q8_1,
    dot_q8_0 = neon_dotprod_dot_q8_0_q8_1,
    vec_dot_q8_0 = neon_dotprod_vec_dot_q8_0_q8_1,
);

define_quant_tier_public_wrappers!(
    tier = CpuKernelTier::NeonI8mm,
    dot_affine4 = neon_i8mm_dot_affine4_q8_1,
    dot_affine4_x4 = neon_i8mm_dot_affine4_q8_1_x4,
    dot_q4_k_subblock = neon_i8mm_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k = neon_i8mm_vec_dot_q4_k_q8_k,
    dot_iq4_nl = neon_i8mm_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl = neon_i8mm_vec_dot_iq4_nl_q8_1,
    dot_q8_0 = neon_i8mm_dot_q8_0_q8_1,
    vec_dot_q8_0 = neon_i8mm_vec_dot_q8_0_q8_1,
);
