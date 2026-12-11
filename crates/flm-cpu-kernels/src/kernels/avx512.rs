//! AVX-512 tier entry points (`L141.B.1`).
//!
//! Shares the portable `wide` kernels with every other tier; see [`crate::kernels::avx2`].
#![forbid(unsafe_code)]

use crate::{
    kernels::{
        avx2_math::define_float_tier_public_wrappers, quant_dot::define_quant_tier_public_wrappers,
    },
    tier::CpuKernelTier,
};

/// Distance, in bytes, that streaming integer-dot kernels may run ahead of the current weight
/// block (`L152.A.1`); sequential streams are covered by the hardware prefetchers.
pub const L1D_PREFETCH_STRIDE_BYTES: usize = 128;

define_float_tier_public_wrappers!(
    tier = CpuKernelTier::Avx512,
    vec_dot_f32 = avx512_vec_dot_f32,
    vec_dot_i8 = avx512_vec_dot_i8,
    rmsnorm = avx512_rmsnorm,
    softmax = avx512_softmax,
    silu = avx512_silu,
    silu_mul = avx512_silu_mul,
    gelu = avx512_gelu,
    rope = avx512_rope,
    silu_mul_inplace = avx512_silu_mul_inplace,
    geglu_mul_inplace = avx512_geglu_mul_inplace,
    exp_shifted = avx512_exp_shifted,
);

define_quant_tier_public_wrappers!(
    tier = CpuKernelTier::Avx512,
    dot_affine4 = avx512_dot_affine4_q8_1,
    dot_affine4_x4 = avx512_dot_affine4_q8_1_x4,
    dot_q4_k_subblock = avx512_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k = avx512_vec_dot_q4_k_q8_k,
    dot_iq4_nl = avx512_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl = avx512_vec_dot_iq4_nl_q8_1,
    dot_q8_0 = avx512_dot_q8_0_q8_1,
    vec_dot_q8_0 = avx512_vec_dot_q8_0_q8_1,
);
