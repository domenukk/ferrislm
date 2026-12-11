//! AVX2 + FMA3 tier entry points (`L141.B.1`).
//!
//! The kernels are the shared portable `wide` implementations; they lower to AVX2/FMA code when
//! the build enables those target features (for example `-C target-cpu=x86-64-v3`) and to SSE2
//! otherwise, so this tier never executes an instruction the CPU might lack.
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
    tier = CpuKernelTier::Avx2Fma,
    vec_dot_f32 = avx2_vec_dot_f32,
    vec_dot_i8 = avx2_vec_dot_i8,
    rmsnorm = avx2_rmsnorm,
    softmax = avx2_softmax,
    silu = avx2_silu,
    silu_mul = avx2_silu_mul,
    gelu = avx2_gelu,
    rope = avx2_rope,
    silu_mul_inplace = avx2_silu_mul_inplace,
    geglu_mul_inplace = avx2_geglu_mul_inplace,
    exp_shifted = avx2_exp_shifted,
);

define_quant_tier_public_wrappers!(
    tier = CpuKernelTier::Avx2Fma,
    dot_affine4 = avx2_dot_affine4_q8_1,
    dot_affine4_x4 = avx2_dot_affine4_q8_1_x4,
    dot_q4_k_subblock = avx2_dot_q4_k_q8_k_subblock,
    vec_dot_q4_k = avx2_vec_dot_q4_k_q8_k,
    dot_iq4_nl = avx2_dot_iq4_nl_q8_1,
    vec_dot_iq4_nl = avx2_vec_dot_iq4_nl_q8_1,
    dot_q8_0 = avx2_dot_q8_0_q8_1,
    vec_dot_q8_0 = avx2_vec_dot_q8_0_q8_1,
);
