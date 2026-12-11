//! AVX-VNNI and AVX-512 VNNI tier integer dot entry points (`L141.B.2`).
//!
//! Shares the portable `wide` kernels with every other tier; see [`crate::kernels::avx2`].
#![forbid(unsafe_code)]

use crate::{kernels::quant_dot::define_quant_tier_public_wrappers, tier::CpuKernelTier};

/// Distance, in bytes, that streaming integer-dot kernels may run ahead of the current weight
/// block (`L152.A.1`); sequential streams are covered by the hardware prefetchers.
pub const L1D_PREFETCH_STRIDE_BYTES: usize = 128;

/// Offset that maps signed `i8` weights onto the unsigned operand range of `vpdpbusd`.
const UNSIGNED_OFFSET: i32 = 128;
/// `i32` lanes per vector chunk.
const LANES: usize = 8;

/// `Σ (w + 128) · x`: the raw unsigned-offset `vpdpbusd` sum before its `128 · Σx` correction.
#[inline]
fn raw_u8_i8_dot(w_qs: &[i8], x_qs: &[i8]) -> i32 {
    let len = w_qs.len().min(x_qs.len());
    let (Some(w_qs), Some(x_qs)) = (w_qs.get(..len), x_qs.get(..len)) else {
        return 0;
    };
    let (w_lanes, w_tail) = w_qs.as_chunks::<LANES>();
    let (x_lanes, x_tail) = x_qs.as_chunks::<LANES>();
    let mut acc = wide::i32x8::ZERO;
    let bias = wide::i32x8::splat(UNSIGNED_OFFSET);
    for (&wv, &xv) in w_lanes.iter().zip(x_lanes) {
        let w_u = wide::i32x8::new(wv.map(i32::from)) + bias;
        acc += w_u * wide::i32x8::new(xv.map(i32::from));
    }
    let mut s = acc.reduce_add();
    for (&w, &x) in w_tail.iter().zip(x_tail) {
        s = s.wrapping_add((i32::from(w) + UNSIGNED_OFFSET).wrapping_mul(i32::from(x)));
    }
    s
}

define_quant_tier_public_wrappers!(
    tier = CpuKernelTier::AvxVnni,
    dot_affine4 = avx_vnni_dot_affine4_q8_1,
    dot_affine4_x4 = avx_vnni_dot_affine4_q8_1_x4,
    dot_q4_k_subblock = avx_vnni_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k = avx_vnni_vec_dot_q4_k_q8_k,
    dot_iq4_nl = avx_vnni_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl = avx_vnni_vec_dot_iq4_nl_q8_1,
    dot_q8_0 = avx_vnni_dot_q8_0_q8_1,
    vec_dot_q8_0 = avx_vnni_vec_dot_q8_0_q8_1,
);

define_quant_tier_public_wrappers!(
    tier = CpuKernelTier::Avx512Vnni,
    dot_affine4 = avx512_vnni_dot_affine4_q8_1,
    dot_affine4_x4 = avx512_vnni_dot_affine4_q8_1_x4,
    dot_q4_k_subblock = avx512_vnni_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k = avx512_vnni_vec_dot_q4_k_q8_k,
    dot_iq4_nl = avx512_vnni_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl = avx512_vnni_vec_dot_iq4_nl_q8_1,
    dot_q8_0 = avx512_vnni_dot_q8_0_q8_1,
    vec_dot_q8_0 = avx512_vnni_vec_dot_q8_0_q8_1,
);

/// AVX-VNNI raw `Q8_0` integer dot product WITHOUT unsigned-offset correction (Gate R verification).
#[must_use]
pub fn avx_vnni_dot_q8_0_q8_1_raw(w_qs: &[i8], x_qs: &[i8]) -> i32 {
    raw_u8_i8_dot(w_qs, x_qs)
}

/// AVX-512 VNNI raw `Q8_0` integer dot product WITHOUT unsigned-offset correction (Gate R verification).
#[must_use]
pub fn avx512_vnni_dot_q8_0_q8_1_raw(w_qs: &[i8], x_qs: &[i8]) -> i32 {
    raw_u8_i8_dot(w_qs, x_qs)
}
