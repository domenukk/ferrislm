//! ARMv8.2 `sdot` (`FEAT_DotProd`) integer dot-product strategy (`L180.B`).
//!
//! [`Sdot`] is a zero-sized proof token constructible only through [`Sdot::detect`]; holding one
//! proves at runtime that `neon` and `dotprod` are available, enabling whole-tile
//! `#[target_feature(enable = "neon,dotprod")]` execution and `sdot` inlining. On every other
//! architecture `Sdot` is uninhabited, so the strategy compiles away cleanly.

#[cfg(target_arch = "aarch64")]
mod imp {
    use core::arch::aarch64::{int8x16_t, int32x4_t};

    use bytemuck::cast;
    use wide::{i8x16, i32x4};

    use crate::{
        features::CpuFeatureSet,
        kernels::simd::{I8x32, IntDot},
        tier::CpuKernelTier,
    };

    /// Proof that the running CPU implements `FEAT_DotProd` (`neon` + `dotprod`).
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Sdot {
        _proof: (),
    }

    impl Sdot {
        /// The token, if the running CPU implements `FEAT_DotProd`.
        #[inline]
        pub(crate) fn detect() -> Option<Self> {
            CpuFeatureSet::detect()
                .supports_tier(CpuKernelTier::NeonDotprod)
                .then_some(Self { _proof: () })
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    pub(crate) fn sdot_s32(mut acc: int32x4_t, lhs: int8x16_t, rhs: int8x16_t) -> int32x4_t {
        // SAFETY: Caller holds `Sdot` or `I8mm` proof token (`neon,dotprod` verified at runtime);
        // `sdot` reads and writes only the three vector registers named (`pure, nomem, nostack`).
        unsafe {
            core::arch::asm!(
                ".arch_extension dotprod",
                "sdot {acc:v}.4s, {lhs:v}.16b, {rhs:v}.16b",
                acc = inout(vreg) acc,
                lhs = in(vreg) lhs,
                rhs = in(vreg) rhs,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    fn dot4_sdot_inner(acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
        cast(sdot_s32(cast(acc), cast(a), cast(b)))
    }

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    fn dot32_sdot_inner(acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
        let [first_a, second_a] = a;
        let [first_b, second_b] = b;
        let step0 = sdot_s32(cast(acc), cast(first_a), cast(first_b));
        cast(sdot_s32(step0, cast(second_a), cast(second_b)))
    }

    #[target_feature(enable = "neon,dotprod")]
    fn run_sdot_tile<R, F: FnOnce(Sdot) -> R>(dot: Sdot, f: F) -> R {
        f(dot)
    }

    impl IntDot for Sdot {
        #[inline]
        fn run_tile<R, F: FnOnce(Self) -> R>(self, f: F) -> R {
            // SAFETY: `self` was constructed via `Sdot::detect()`, proving `neon,dotprod`.
            unsafe { run_sdot_tile(self, f) }
        }

        #[inline]
        fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
            // SAFETY: `self` was constructed via `Sdot::detect()`, proving `neon,dotprod`.
            unsafe { dot4_sdot_inner(acc, a, b) }
        }

        #[inline]
        fn dot32(self, acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `Sdot::detect()`, proving `neon,dotprod`.
            unsafe { dot32_sdot_inner(acc, a, b) }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod imp {
    #![forbid(unsafe_code)]

    use wide::{i8x16, i32x4};

    use crate::kernels::simd::IntDot;

    /// Uninhabited off `AArch64`: `sdot` does not exist there.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Sdot(core::convert::Infallible);

    impl Sdot {
        /// Always `None` off `AArch64`.
        #[inline]
        pub(crate) const fn detect() -> Option<Self> {
            None
        }
    }

    impl IntDot for Sdot {
        #[inline]
        fn dot4(self, _acc: i32x4, _a: i8x16, _b: i8x16) -> i32x4 {
            match self.0 {}
        }
    }
}

pub(crate) use imp::Sdot;
#[cfg(target_arch = "aarch64")]
pub(crate) use imp::sdot_s32;
