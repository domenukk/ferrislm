//! ARMv8.6 `FEAT_I8MM` (`smmla` / `usmmla`) 2×8 × 8×2 matrix-multiply integer dot-product strategy (`L180.B`).
//!
//! [`I8mm`] is a zero-sized proof token constructible solely through [`I8mm::detect`] after
//! verifying `is_aarch64_feature_detected!("i8mm")` (plus `neon` and `dotprod`) via
//! [`crate::features::CpuFeatureSet`]. Holding an [`I8mm`] token proves that `smmla` and `usmmla`
//! instructions are legal on the running CPU. Off `AArch64`, [`I8mm`] is uninhabited and compiles
//! away cleanly without `cfg` clutter at call sites.

#[cfg(target_arch = "aarch64")]
mod imp {
    use core::arch::aarch64::{
        int8x16_t, int32x4_t, uint8x16_t, vaddq_s32, vdupq_n_s32, vreinterpretq_s8_s64,
        vreinterpretq_s32_s8, vreinterpretq_s64_s8, vreinterpretq_u8_u32, vreinterpretq_u32_s8,
        vuzp1q_s32, vzip1q_s32, vzip1q_s64, vzip1q_u32, vzip2q_s64, vzip2q_u32,
    };

    use bytemuck::cast;
    use wide::{i8x16, i32x4, i32x8};

    use crate::{
        features::CpuFeatureSet,
        kernels::{
            arm_dotprod::sdot_s32,
            simd::{I8x32, IntDot},
        },
        tier::CpuKernelTier,
    };

    /// Proof that the running `AArch64` CPU implements `FEAT_I8MM` (`neon` + `dotprod` + `i8mm`).
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct I8mm {
        _proof: (),
    }

    impl I8mm {
        /// Obtain the `FEAT_I8MM` token when supported by the host CPU.
        #[inline]
        pub(crate) fn detect() -> Option<Self> {
            CpuFeatureSet::detect()
                .supports_tier(CpuKernelTier::NeonI8mm)
                .then_some(Self { _proof: () })
        }
    }

    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    fn smmla_s32(mut acc: int32x4_t, mat_a: int8x16_t, mat_b: int8x16_t) -> int32x4_t {
        // SAFETY: Caller holds `I8mm` token (`neon,dotprod,i8mm` verified at runtime); `smmla`
        // multiplies 2x8 signed `i8` matrix `mat_a` by 8x2 transposed signed `i8` matrix `mat_b`
        // purely in vector registers (`pure, nomem, nostack`).
        unsafe {
            core::arch::asm!(
                ".arch_extension i8mm",
                "smmla {acc:v}.4s, {mat_a:v}.16b, {mat_b:v}.16b",
                acc = inout(vreg) acc,
                mat_a = in(vreg) mat_a,
                mat_b = in(vreg) mat_b,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    fn usmmla_s32(mut acc: int32x4_t, mat_a: uint8x16_t, mat_b: int8x16_t) -> int32x4_t {
        // SAFETY: Caller holds `I8mm` token (`neon,dotprod,i8mm` verified at runtime); `usmmla`
        // multiplies 2x8 unsigned `u8` matrix `mat_a` by 8x2 transposed signed `i8` matrix `mat_b`
        // purely in vector registers (`pure, nomem, nostack`).
        unsafe {
            core::arch::asm!(
                ".arch_extension i8mm",
                "usmmla {acc:v}.4s, {mat_a:v}.16b, {mat_b:v}.16b",
                acc = inout(vreg) acc,
                mat_a = in(vreg) mat_a,
                mat_b = in(vreg) mat_b,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    fn dot4_i8mm_inner(acc: i32x4, lhs: i8x16, rhs: i8x16) -> i32x4 {
        cast(sdot_s32(cast(acc), cast(lhs), cast(rhs)))
    }

    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    fn dot32_i8mm_inner(acc: i32x4, lhs: I8x32, rhs: I8x32) -> i32x4 {
        let [first_a, second_a] = lhs;
        let [first_b, second_b] = rhs;
        let step0 = sdot_s32(cast(acc), cast(first_a), cast(first_b));
        cast(sdot_s32(step0, cast(second_a), cast(second_b)))
    }

    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    fn pair_rows_smmla16(
        acc: int32x4_t,
        row_even: int8x16_t,
        row_odd: int8x16_t,
        act: int8x16_t,
    ) -> int32x4_t {
        let even_s64 = vreinterpretq_s64_s8(row_even);
        let odd_s64 = vreinterpretq_s64_s8(row_odd);
        let act_s64 = vreinterpretq_s64_s8(act);
        let mat_lo = vreinterpretq_s8_s64(vzip1q_s64(even_s64, odd_s64));
        let mat_hi = vreinterpretq_s8_s64(vzip2q_s64(even_s64, odd_s64));
        let act_lo = vreinterpretq_s8_s64(vzip1q_s64(act_s64, act_s64));
        let act_hi = vreinterpretq_s8_s64(vzip2q_s64(act_s64, act_s64));
        smmla_s32(smmla_s32(acc, mat_lo, act_lo), mat_hi, act_hi)
    }

    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    fn dot32_rows4_i8mm_inner(rows: &[I8x32; 4], act: I8x32) -> i32x4 {
        let [
            [r0_first, r0_second],
            [r1_first, r1_second],
            [r2_first, r2_second],
            [r3_first, r3_second],
        ] = *rows;
        let [act_first, act_second] = act;
        let act0: int8x16_t = cast(act_first);
        let act1: int8x16_t = cast(act_second);
        let zero = vdupq_n_s32(0);
        let acc_01 = pair_rows_smmla16(
            pair_rows_smmla16(zero, cast(r0_first), cast(r1_first), act0),
            cast(r0_second),
            cast(r1_second),
            act1,
        );
        let acc_23 = pair_rows_smmla16(
            pair_rows_smmla16(zero, cast(r2_first), cast(r3_first), act0),
            cast(r2_second),
            cast(r3_second),
            act1,
        );
        cast(vuzp1q_s32(acc_01, acc_23))
    }

    #[target_feature(enable = "neon,dotprod,i8mm")]
    #[inline]
    fn dot_rows8_i8mm_inner(cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
        let zero = vdupq_n_s32(0);
        let mut acc_01 = zero;
        let mut acc_23 = zero;
        let mut acc_45 = zero;
        let mut acc_67 = zero;
        let (col_pairs, _) = cols.as_chunks::<2>();
        let (act_pairs, _) = acts.as_chunks::<2>();
        for (&[(lo_even, hi_even), (lo_odd, hi_odd)], &[act_even, act_odd]) in
            col_pairs.iter().zip(act_pairs)
        {
            let low_even_u32 = vreinterpretq_u32_s8(cast(lo_even));
            let low_odd_u32 = vreinterpretq_u32_s8(cast(lo_odd));
            let high_even_u32 = vreinterpretq_u32_s8(cast(hi_even));
            let high_odd_u32 = vreinterpretq_u32_s8(cast(hi_odd));
            let rows_01 = vreinterpretq_u8_u32(vzip1q_u32(low_even_u32, low_odd_u32));
            let rows_23 = vreinterpretq_u8_u32(vzip2q_u32(low_even_u32, low_odd_u32));
            let rows_45 = vreinterpretq_u8_u32(vzip1q_u32(high_even_u32, high_odd_u32));
            let rows_67 = vreinterpretq_u8_u32(vzip2q_u32(high_even_u32, high_odd_u32));
            let act_pair: int8x16_t = cast::<i32x4, int8x16_t>(cast(vzip1q_s32(
                vreinterpretq_s32_s8(cast(act_even)),
                vreinterpretq_s32_s8(cast(act_odd)),
            )));
            acc_01 = usmmla_s32(acc_01, rows_01, act_pair);
            acc_23 = usmmla_s32(acc_23, rows_23, act_pair);
            acc_45 = usmmla_s32(acc_45, rows_45, act_pair);
            acc_67 = usmmla_s32(acc_67, rows_67, act_pair);
        }
        let low_lanes: i32x4 = cast(vaddq_s32(zero, vuzp1q_s32(acc_01, acc_23)));
        let high_lanes: i32x4 = cast(vaddq_s32(zero, vuzp1q_s32(acc_45, acc_67)));
        cast([low_lanes, high_lanes])
    }

    #[target_feature(enable = "neon,dotprod,i8mm")]
    fn run_i8mm_tile<R, F: FnOnce(I8mm) -> R>(dot: I8mm, f: F) -> R {
        f(dot)
    }

    impl IntDot for I8mm {
        #[inline]
        fn run_tile<R, F: FnOnce(Self) -> R>(self, f: F) -> R {
            // SAFETY: `self` was constructed via `I8mm::detect()`, proving `neon,dotprod,i8mm`.
            unsafe { run_i8mm_tile(self, f) }
        }

        #[inline]
        fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
            // SAFETY: `self` was constructed via `I8mm::detect()`, proving `neon,dotprod,i8mm`.
            unsafe { dot4_i8mm_inner(acc, a, b) }
        }

        #[inline]
        fn dot32(self, acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `I8mm::detect()`, proving `neon,dotprod,i8mm`.
            unsafe { dot32_i8mm_inner(acc, a, b) }
        }

        #[inline]
        fn dot32_rows4(self, rows: &[I8x32; 4], q: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `I8mm::detect()`, proving `neon,dotprod,i8mm`.
            unsafe { dot32_rows4_i8mm_inner(rows, q) }
        }

        #[inline]
        fn dot_rows8(self, cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
            // SAFETY: `self` was constructed via `I8mm::detect()`, proving `neon,dotprod,i8mm`.
            unsafe { dot_rows8_i8mm_inner(cols, acts) }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod imp {
    #![forbid(unsafe_code)]

    use wide::{i8x16, i32x4};

    use crate::kernels::simd::IntDot;

    /// Uninhabited off `AArch64`: `FEAT_I8MM` does not exist there.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct I8mm(core::convert::Infallible);

    impl I8mm {
        /// Always `None` off `AArch64`.
        #[inline]
        pub(crate) const fn detect() -> Option<Self> {
            None
        }
    }

    impl IntDot for I8mm {
        #[inline]
        fn dot4(self, _acc: i32x4, _a: i8x16, _b: i8x16) -> i32x4 {
            match self.0 {}
        }
    }
}

pub(crate) use imp::I8mm;

/// Portable bit-exact model of ARMv8.6 `SMMLA` (`2×8` signed `i8` × `2×8` signed `i8`^T -> `2×2` `i32`)
/// used by cross-architecture parity tests to verify `I8mm` operand packing.
#[cfg(test)]
pub(crate) fn smmla_2x8x2_reference(acc: [i32; 4], mat_a: [i8; 16], mat_b: [i8; 16]) -> [i32; 4] {
    let mut out = acc;
    for r in 0..2 {
        for c in 0..2 {
            let mut sum = 0i32;
            if let (Some(row_a), Some(row_b)) =
                (mat_a.get(r * 8..r * 8 + 8), mat_b.get(c * 8..c * 8 + 8))
            {
                for (&va, &vb) in row_a.iter().zip(row_b) {
                    sum += i32::from(va) * i32::from(vb);
                }
            }
            if let Some(slot) = out.get_mut(r * 2 + c) {
                *slot = slot.wrapping_add(sum);
            }
        }
    }
    out
}

/// Portable bit-exact model of ARMv8.6 `USMMLA` (`2×8` unsigned `u8` × `2×8` signed `i8`^T -> `2×2` `i32`).
#[cfg(test)]
pub(crate) fn usmmla_2x8x2_reference(acc: [i32; 4], mat_a: [u8; 16], mat_b: [i8; 16]) -> [i32; 4] {
    let mut out = acc;
    for r in 0..2 {
        for c in 0..2 {
            let mut sum = 0i32;
            if let (Some(row_a), Some(row_b)) =
                (mat_a.get(r * 8..r * 8 + 8), mat_b.get(c * 8..c * 8 + 8))
            {
                for (&va, &vb) in row_a.iter().zip(row_b) {
                    sum += i32::from(va) * i32::from(vb);
                }
            }
            if let Some(slot) = out.get_mut(r * 2 + c) {
                *slot = slot.wrapping_add(sum);
            }
        }
    }
    out
}
