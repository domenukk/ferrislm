//! Runtime-dispatched `#[target_feature]` `x86_64` float kernels (`AVX2+FMA` and `AVX-512`) so
//! baseline `x86_64` builds (`x86_64-linux-android`, `x86_64-unknown-linux-musl`) emit genuine
//! 256-bit `%ymm` / 512-bit `%zmm` vector instructions instead of `wide`'s 128-bit SSE2 fallback.

use crate::tier::CpuKernelTier;

#[cfg(target_arch = "x86_64")]
mod imp {
    use crate::{
        features::CpuFeatureSet,
        kernels::{avx2_math, scalar::usize_to_f32_exact_hi_lo},
        tier::CpuKernelTier,
    };

    const LANES: usize = 8;
    const ROPE_PAIRS_PER_VEC: usize = 4;

    #[inline]
    const fn pairwise_sum8(v: [f32; LANES]) -> f32 {
        let s0 = v[0] + v[4];
        let s1 = v[1] + v[5];
        let s2 = v[2] + v[6];
        let s3 = v[3] + v[7];
        (s0 + s2) + (s1 + s3)
    }

    macro_rules! define_x86_float_tier {
        ($feat:literal, $vec_dot:ident, $rmsnorm:ident, $rope:ident) => {
            #[target_feature(enable = $feat)]
            fn $vec_dot(a: &[f32], b: &[f32]) -> f32 {
                let len = a.len().min(b.len());
                let (Some(a), Some(b)) = (a.get(..len), b.get(..len)) else {
                    return 0.0;
                };
                let (a_lanes, a_tail) = a.as_chunks::<LANES>();
                let (b_lanes, b_tail) = b.as_chunks::<LANES>();
                let mut acc = [0.0_f32; LANES];
                for (&av, &bv) in a_lanes.iter().zip(b_lanes) {
                    acc = [
                        acc[0] + av[0] * bv[0],
                        acc[1] + av[1] * bv[1],
                        acc[2] + av[2] * bv[2],
                        acc[3] + av[3] * bv[3],
                        acc[4] + av[4] * bv[4],
                        acc[5] + av[5] * bv[5],
                        acc[6] + av[6] * bv[6],
                        acc[7] + av[7] * bv[7],
                    ];
                }
                let mut sum = pairwise_sum8(acc);
                for (&ai, &bi) in a_tail.iter().zip(b_tail) {
                    sum += ai * bi;
                }
                sum
            }

            #[target_feature(enable = $feat)]
            fn $rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
                if x.is_empty() {
                    return;
                }
                let denom = usize_to_f32_exact_hi_lo(x.len());
                let (x_lanes, x_tail) = x.as_chunks::<LANES>();
                let mut sq_acc = [0.0_f32; LANES];
                for &xv in x_lanes {
                    sq_acc = [
                        sq_acc[0] + xv[0] * xv[0],
                        sq_acc[1] + xv[1] * xv[1],
                        sq_acc[2] + xv[2] * xv[2],
                        sq_acc[3] + xv[3] * xv[3],
                        sq_acc[4] + xv[4] * xv[4],
                        sq_acc[5] + xv[5] * xv[5],
                        sq_acc[6] + xv[6] * xv[6],
                        sq_acc[7] + xv[7] * xv[7],
                    ];
                }
                let mut sum_sq = pairwise_sum8(sq_acc);
                for &xi in x_tail {
                    sum_sq += xi * xi;
                }
                let inv_rms = 1.0_f32 / (sum_sq / denom + eps).sqrt();
                let len = out.len().min(x.len()).min(weight.len());
                let (Some(out_s), Some(x_s), Some(w_s)) =
                    (out.get_mut(..len), x.get(..len), weight.get(..len))
                else {
                    return;
                };
                let (o_chunks, o_rem) = out_s.as_chunks_mut::<LANES>();
                let (x_chunks, x_rem) = x_s.as_chunks::<LANES>();
                let (w_chunks, w_rem) = w_s.as_chunks::<LANES>();
                for ((ov, &xv), &wv) in o_chunks.iter_mut().zip(x_chunks).zip(w_chunks) {
                    *ov = [
                        (xv[0] * inv_rms) * wv[0],
                        (xv[1] * inv_rms) * wv[1],
                        (xv[2] * inv_rms) * wv[2],
                        (xv[3] * inv_rms) * wv[3],
                        (xv[4] * inv_rms) * wv[4],
                        (xv[5] * inv_rms) * wv[5],
                        (xv[6] * inv_rms) * wv[6],
                        (xv[7] * inv_rms) * wv[7],
                    ];
                }
                for ((dst, &xi), &wi) in o_rem.iter_mut().zip(x_rem).zip(w_rem) {
                    *dst = (xi * inv_rms) * wi;
                }
            }

            #[target_feature(enable = $feat)]
            fn $rope(
                out: &mut [f32],
                x: &[f32],
                cos: &[f32],
                sin: &[f32],
                n_heads: usize,
                head_dim: usize,
            ) {
                if head_dim == 0 || n_heads == 0 {
                    return;
                }
                let active_len = n_heads.saturating_mul(head_dim).min(out.len()).min(x.len());
                let (Some(out_active), Some(x_active)) =
                    (out.get_mut(..active_len), x.get(..active_len))
                else {
                    return;
                };
                let rot_pairs = cos.len().min(sin.len()).min(head_dim >> 1);
                let rotated_elems = rot_pairs * 2;
                let (Some(cos_rot), Some(sin_rot)) = (cos.get(..rot_pairs), sin.get(..rot_pairs))
                else {
                    return;
                };
                let (cos_vec4, cos_rem) = cos_rot.as_chunks::<ROPE_PAIRS_PER_VEC>();
                let (sin_vec4, sin_rem) = sin_rot.as_chunks::<ROPE_PAIRS_PER_VEC>();

                let mut out_heads = out_active.chunks_exact_mut(head_dim);
                let mut x_heads = x_active.chunks_exact(head_dim);
                for (out_head, x_head) in out_heads.by_ref().zip(x_heads.by_ref()) {
                    if let (Some(out_rot), Some(x_rot)) = (
                        out_head.get_mut(..rotated_elems),
                        x_head.get(..rotated_elems),
                    ) {
                        let (out_lanes, out_tail) = out_rot.as_chunks_mut::<LANES>();
                        let (x_lanes, x_tail) = x_rot.as_chunks::<LANES>();
                        for (((ov, &xv), &cv), &sv) in out_lanes
                            .iter_mut()
                            .zip(x_lanes)
                            .zip(cos_vec4)
                            .zip(sin_vec4)
                        {
                            *ov = [
                                xv[0] * cv[0] - xv[1] * sv[0],
                                xv[0] * sv[0] + xv[1] * cv[0],
                                xv[2] * cv[1] - xv[3] * sv[1],
                                xv[2] * sv[1] + xv[3] * cv[1],
                                xv[4] * cv[2] - xv[5] * sv[2],
                                xv[4] * sv[2] + xv[5] * cv[2],
                                xv[6] * cv[3] - xv[7] * sv[3],
                                xv[6] * sv[3] + xv[7] * cv[3],
                            ];
                        }
                        let (out_pairs, _) = out_tail.as_chunks_mut::<2>();
                        let (x_pairs, _) = x_tail.as_chunks::<2>();
                        for ((([o0, o1], &[x0, x1]), &c), &s) in
                            out_pairs.iter_mut().zip(x_pairs).zip(cos_rem).zip(sin_rem)
                        {
                            *o0 = x0 * c - x1 * s;
                            *o1 = x0 * s + x1 * c;
                        }
                    }
                    if let (Some(out_pass), Some(x_pass)) = (
                        out_head.get_mut(rotated_elems..),
                        x_head.get(rotated_elems..),
                    ) {
                        out_pass.copy_from_slice(x_pass);
                    }
                }
                let out_rem = out_heads.into_remainder();
                let x_rem = x_heads.remainder();
                if !out_rem.is_empty() && out_rem.len() == x_rem.len() {
                    out_rem.copy_from_slice(x_rem);
                }
            }
        };
    }

    define_x86_float_tier!("avx2,fma", vec_dot_avx2, rmsnorm_avx2, rope_avx2);
    define_x86_float_tier!(
        "avx512f,avx512bw,avx512vl,fma",
        vec_dot_avx512,
        rmsnorm_avx512,
        rope_avx512
    );

    #[inline]
    pub(crate) fn vec_dot_f32_for_tier(tier: CpuKernelTier, a: &[f32], b: &[f32]) -> f32 {
        let feats = CpuFeatureSet::detect();
        match tier {
            CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
            {
                // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
                unsafe { vec_dot_avx512(a, b) }
            }
            CpuKernelTier::Avx2Fma
            | CpuKernelTier::AvxVnni
            | CpuKernelTier::Avx512
            | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma`.
                unsafe { vec_dot_avx2(a, b) }
            }
            _ => avx2_math::vec_dot_f32_portable(a, b),
        }
    }

    #[inline]
    pub(crate) fn rmsnorm_for_tier(
        tier: CpuKernelTier,
        out: &mut [f32],
        x: &[f32],
        weight: &[f32],
        eps: f32,
    ) {
        let feats = CpuFeatureSet::detect();
        match tier {
            CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
            {
                // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
                unsafe { rmsnorm_avx512(out, x, weight, eps) };
            }
            CpuKernelTier::Avx2Fma
            | CpuKernelTier::AvxVnni
            | CpuKernelTier::Avx512
            | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma`.
                unsafe { rmsnorm_avx2(out, x, weight, eps) };
            }
            _ => avx2_math::rmsnorm_portable(out, x, weight, eps),
        }
    }

    #[inline]
    pub(crate) fn rope_for_tier(
        tier: CpuKernelTier,
        out: &mut [f32],
        x: &[f32],
        cos: &[f32],
        sin: &[f32],
        n_heads: usize,
        head_dim: usize,
    ) {
        let feats = CpuFeatureSet::detect();
        match tier {
            CpuKernelTier::Avx512 | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx512) && feats.fma() =>
            {
                // SAFETY: Verified runtime support for `avx512f,avx512bw,avx512vl,fma`.
                unsafe { rope_avx512(out, x, cos, sin, n_heads, head_dim) };
            }
            CpuKernelTier::Avx2Fma
            | CpuKernelTier::AvxVnni
            | CpuKernelTier::Avx512
            | CpuKernelTier::Avx512Vnni
                if feats.supports_tier(CpuKernelTier::Avx2Fma) =>
            {
                // SAFETY: Verified runtime support for `avx2,fma`.
                unsafe { rope_avx2(out, x, cos, sin, n_heads, head_dim) };
            }
            _ => avx2_math::rope_portable(out, x, cos, sin, n_heads, head_dim),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn test_x86_float_tier_inlined_rope_pairwise_dot_and_u64_len() {
            assert!(usize_to_f32_exact_hi_lo(0).abs() <= f32::EPSILON);
            assert!((usize_to_f32_exact_hi_lo(65_537) - 65_537.0).abs() <= f32::EPSILON);
            #[cfg(target_pointer_width = "64")]
            {
                let over_u32: usize = 1usize << 33;
                assert!(
                    (usize_to_f32_exact_hi_lo(over_u32) - f32::from_bits(0x5000_0000)).abs()
                        <= f32::EPSILON
                );
            }
            // Pairwise tree reduction `(s0 + s2) + (s1 + s3)` where `s_i = v[i] + v[i+4]`
            // preserves small addends across 8 lanes better than sequential left-fold!
            let lanes = [16_777_216.0_f32, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5];
            let ones = [1.0_f32; 8];
            let dot = vec_dot_f32_for_tier(CpuKernelTier::Avx2Fma, &lanes, &ones);
            assert!(
                (dot - 16_777_218.0_f32).abs() <= f32::EPSILON,
                "pairwise 8-lane tree sum must retain (s1 + s3) = (1.0 + 1.0) = 2.0 in right subtree"
            );

            // Odd rotary pair count + passthrough tail parity against rope_portable
            let n_heads = 2;
            let head_dim = 14;
            let x: Vec<f32> = (0..(n_heads * head_dim))
                .map(|i| f32::from(u8::try_from(i).expect("idx")) * 0.17 - 1.2)
                .collect();
            let cos = [0.8_f32, -0.3, 0.5, 0.9, -0.6];
            let sin = [0.6_f32, 0.953_939_2, 0.866_025_4, -0.435_889_9, 0.8];
            let mut out_ref = vec![0.0_f32; x.len()];
            let mut out_avx2 = vec![0.0_f32; x.len()];
            let mut out_avx512 = vec![0.0_f32; x.len()];
            avx2_math::rope_portable(&mut out_ref, &x, &cos, &sin, n_heads, head_dim);
            rope_for_tier(
                CpuKernelTier::Avx2Fma,
                &mut out_avx2,
                &x,
                &cos,
                &sin,
                n_heads,
                head_dim,
            );
            rope_for_tier(
                CpuKernelTier::Avx512,
                &mut out_avx512,
                &x,
                &cos,
                &sin,
                n_heads,
                head_dim,
            );
            for i in 0..x.len() {
                assert!((out_avx2[i] - out_ref[i]).abs() < 1e-6);
                assert!((out_avx512[i] - out_ref[i]).abs() < 1e-6);
            }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    #![forbid(unsafe_code)]

    use crate::{kernels::avx2_math, tier::CpuKernelTier};

    #[inline]
    pub(crate) fn vec_dot_f32_for_tier(_tier: CpuKernelTier, a: &[f32], b: &[f32]) -> f32 {
        avx2_math::vec_dot_f32_portable(a, b)
    }

    #[inline]
    pub(crate) fn rmsnorm_for_tier(
        _tier: CpuKernelTier,
        out: &mut [f32],
        x: &[f32],
        weight: &[f32],
        eps: f32,
    ) {
        avx2_math::rmsnorm_portable(out, x, weight, eps);
    }

    #[inline]
    pub(crate) fn rope_for_tier(
        _tier: CpuKernelTier,
        out: &mut [f32],
        x: &[f32],
        cos: &[f32],
        sin: &[f32],
        n_heads: usize,
        head_dim: usize,
    ) {
        avx2_math::rope_portable(out, x, cos, sin, n_heads, head_dim);
    }
}

pub(crate) fn vec_dot_f32(tier: CpuKernelTier, a: &[f32], b: &[f32]) -> f32 {
    imp::vec_dot_f32_for_tier(tier, a, b)
}

pub(crate) fn rmsnorm(tier: CpuKernelTier, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    imp::rmsnorm_for_tier(tier, out, x, weight, eps);
}

pub(crate) fn rope(
    tier: CpuKernelTier,
    out: &mut [f32],
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    n_heads: usize,
    head_dim: usize,
) {
    imp::rope_for_tier(tier, out, x, cos, sin, n_heads, head_dim);
}
