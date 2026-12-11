//! `AArch64` NEON tier entry points (`L141.B.1`).
#![forbid(unsafe_code)]

use crate::{kernels::avx2_math::define_float_tier_public_wrappers, tier::CpuKernelTier};

define_float_tier_public_wrappers!(
    tier = CpuKernelTier::NeonDotprod,
    vec_dot_f32 = neon_vec_dot_f32,
    vec_dot_i8 = neon_vec_dot_i8,
    rmsnorm = neon_rmsnorm,
    softmax = neon_softmax,
    silu = neon_silu,
    silu_mul = neon_silu_mul,
    gelu = neon_gelu,
    rope = neon_rope,
    silu_mul_inplace = neon_silu_mul_inplace,
    geglu_mul_inplace = neon_geglu_mul_inplace,
    exp_shifted = neon_exp_shifted,
);

pub mod neon_dot;

pub use neon_dot::*;
