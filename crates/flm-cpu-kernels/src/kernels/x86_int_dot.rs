//! Runtime-detected `x86_64` `#[target_feature]` integer dot-product strategies (`AVX2+FMA`,
//! `AVX-VNNI`, and `AVX-512 VNNI`) with whole-tile target-feature hoisting (`L180.B`).
//!
//! Each strategy is a zero-sized proof token constructible solely after verifying the host CPU
//! features via [`crate::features::CpuFeatureSet::detect`]. [`IntDot::run_tile`] enters a single
//! `#[target_feature(...)]` frame covering the entire outer tile loop so LLVM keeps activation
//! vectors and accumulators resident in `ymm` / `zmm` registers without per-block call boundaries.

#[cfg(target_arch = "x86_64")]
mod imp {
    use core::arch::x86_64::{
        __m128i, __m256i, __m512i, _mm_add_epi32, _mm_hadd_epi32, _mm256_add_epi16,
        _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_extracti128_si256,
        _mm256_hadd_epi32, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi8,
        _mm256_set1_epi16, _mm256_setzero_si256, _mm256_sub_epi32, _mm256_xor_si256,
        _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_dpbusd_epi32,
        _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_sub_epi32, _mm512_xor_si512,
    };

    use bytemuck::cast;
    use wide::{i8x16, i32x4, i32x8};

    use crate::{
        features::CpuFeatureSet,
        kernels::simd::{I8x32, IntDot},
        tier::CpuKernelTier,
    };

    const UNSIGNED_SIGN_FLIP_I8: i8 = -128;
    const UNSIGNED_OFFSET_I16: i16 = 128;

    #[target_feature(enable = "avx2")]
    #[inline]
    fn hadd_4x_m256i(p0: __m256i, p1: __m256i, p2: __m256i, p3: __m256i) -> i32x4 {
        let h01 = _mm256_hadd_epi32(p0, p1);
        let h23 = _mm256_hadd_epi32(p2, p3);
        let h0123 = _mm256_hadd_epi32(h01, h23);
        let sum128 = _mm_add_epi32(
            _mm256_castsi256_si128(h0123),
            _mm256_extracti128_si256::<1>(h0123),
        );
        cast(sum128)
    }

    /// Proof that the running CPU implements `AVX2` + `FMA`.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Avx2Dot {
        _proof: (),
    }

    impl Avx2Dot {
        #[inline]
        pub(crate) fn detect() -> Option<Self> {
            CpuFeatureSet::detect()
                .supports_tier(CpuKernelTier::Avx2Fma)
                .then_some(Self { _proof: () })
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot4_avx2_inner(acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
        let a_mm: __m128i = cast(a);
        let b_mm: __m128i = cast(b);
        let prod_pairs = _mm256_madd_epi16(_mm256_cvtepi8_epi16(a_mm), _mm256_cvtepi8_epi16(b_mm));
        let lo = _mm256_castsi256_si128(prod_pairs);
        let hi = _mm256_extracti128_si256::<1>(prod_pairs);
        let quad = _mm_hadd_epi32(lo, hi);
        cast(_mm_add_epi32(cast(acc), quad))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot32_avx2_inner(acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
        let [a0, a1] = a;
        let [b0, b1] = b;
        let p0 = _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(cast(a0)),
            _mm256_cvtepi8_epi16(cast(b0)),
        );
        let p1 = _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(cast(a1)),
            _mm256_cvtepi8_epi16(cast(b1)),
        );
        let sum256 = _mm256_add_epi32(p0, p1);
        let folded = _mm_add_epi32(
            _mm256_castsi256_si128(sum256),
            _mm256_extracti128_si256::<1>(sum256),
        );
        cast(_mm_add_epi32(cast(acc), folded))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot32_rows4_avx2_inner(rows: &[I8x32; 4], q: I8x32) -> i32x4 {
        let [q0, q1] = q;
        let q0_16 = _mm256_cvtepi8_epi16(cast(q0));
        let q1_16 = _mm256_cvtepi8_epi16(cast(q1));
        let [[r0a, r0b], [r1a, r1b], [r2a, r2b], [r3a, r3b]] = *rows;
        let p0 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(r0a)), q0_16),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(r0b)), q1_16),
        );
        let p1 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(r1a)), q0_16),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(r1b)), q1_16),
        );
        let p2 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(r2a)), q0_16),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(r2b)), q1_16),
        );
        let p3 = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(r3a)), q0_16),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(cast(r3b)), q1_16),
        );
        hadd_4x_m256i(p0, p1, p2, p3)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot_rows8_avx2_inner(cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
        let mut acc_i16 = _mm256_setzero_si256();
        for (&col, &a) in cols.iter().zip(acts) {
            let w_ymm: __m256i = cast(I8x32::from(col));
            let a_ymm: __m256i = cast([a, a]);
            acc_i16 = _mm256_add_epi16(acc_i16, _mm256_maddubs_epi16(w_ymm, a_ymm));
        }
        cast(_mm256_madd_epi16(acc_i16, _mm256_set1_epi16(1)))
    }

    #[target_feature(enable = "avx2,fma")]
    fn run_avx2_tile<R, F: FnOnce(Avx2Dot) -> R>(dot: Avx2Dot, f: F) -> R {
        f(dot)
    }

    impl IntDot for Avx2Dot {
        #[inline]
        fn run_tile<R, F: FnOnce(Self) -> R>(self, f: F) -> R {
            // SAFETY: `self` was constructed via `Avx2Dot::detect()`, proving `avx2,fma`.
            unsafe { run_avx2_tile(self, f) }
        }

        #[inline]
        fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
            // SAFETY: `self` was constructed via `Avx2Dot::detect()`, proving `avx2` + `fma` support.
            unsafe { dot4_avx2_inner(acc, a, b) }
        }

        #[inline]
        fn dot32(self, acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `Avx2Dot::detect()`, proving `avx2` + `fma` support.
            unsafe { dot32_avx2_inner(acc, a, b) }
        }

        #[inline]
        fn dot32_rows4(self, rows: &[I8x32; 4], q: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `Avx2Dot::detect()`, proving `avx2` + `fma` support.
            unsafe { dot32_rows4_avx2_inner(rows, q) }
        }

        #[inline]
        fn dot_rows8(self, cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
            // SAFETY: `self` was constructed via `Avx2Dot::detect()`, proving `avx2` + `fma` support.
            unsafe { dot_rows8_avx2_inner(cols, acts) }
        }
    }

    /// Proof that the running CPU implements `AVX-VNNI` (`{vex} vpdpbusd`).
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct AvxVnniDot {
        _proof: (),
    }

    impl AvxVnniDot {
        #[inline]
        pub(crate) fn detect() -> Option<Self> {
            CpuFeatureSet::detect()
                .supports_tier(CpuKernelTier::AvxVnni)
                .then_some(Self { _proof: () })
        }
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    #[inline]
    fn vpdpbusd_vex_m256i(mut dp: __m256i, a_u: __m256i, b: __m256i) -> __m256i {
        // SAFETY: Caller verified `avxvnni` at runtime; VEX `vpdpbusd` operates purely on `ymm` registers.
        unsafe {
            core::arch::asm!(
                "{{vex}} vpdpbusd {dp:y}, {au:y}, {b:y}",
                dp = inout(ymm_reg) dp,
                au = in(ymm_reg) a_u,
                b = in(ymm_reg) b,
                options(pure, nomem, nostack),
            );
        }
        dp
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    #[inline]
    fn dot32_avx_vnni_inner(acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
        let a_ymm: __m256i = cast(a);
        let b_ymm: __m256i = cast(b);
        let a_u = _mm256_xor_si256(a_ymm, _mm256_set1_epi8(UNSIGNED_SIGN_FLIP_I8));
        let dp = vpdpbusd_vex_m256i(_mm256_setzero_si256(), a_u, b_ymm);
        let b_pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), b_ymm);
        let b_bias = _mm256_madd_epi16(b_pairs, _mm256_set1_epi16(UNSIGNED_OFFSET_I16));
        let corrected = _mm256_sub_epi32(dp, b_bias);
        let folded = _mm_add_epi32(
            _mm256_castsi256_si128(corrected),
            _mm256_extracti128_si256::<1>(corrected),
        );
        cast(_mm_add_epi32(cast(acc), folded))
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    #[inline]
    fn dot32_rows4_avx_vnni_inner(rows: &[I8x32; 4], q: I8x32) -> i32x4 {
        let q_ymm: __m256i = cast(q);
        let flip = _mm256_set1_epi8(UNSIGNED_SIGN_FLIP_I8);
        let q_pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), q_ymm);
        let q_bias = _mm256_madd_epi16(q_pairs, _mm256_set1_epi16(UNSIGNED_OFFSET_I16));
        let z = _mm256_setzero_si256();
        let [r0, r1, r2, r3] = *rows;
        let row_dp = |r: I8x32| {
            let r_u = _mm256_xor_si256(cast(r), flip);
            _mm256_sub_epi32(vpdpbusd_vex_m256i(z, r_u, q_ymm), q_bias)
        };
        hadd_4x_m256i(row_dp(r0), row_dp(r1), row_dp(r2), row_dp(r3))
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    #[inline]
    fn dot_rows8_avx_vnni_inner(cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
        let mut dp = _mm256_setzero_si256();
        for (&col, &a) in cols.iter().zip(acts) {
            let w_ymm: __m256i = cast(I8x32::from(col));
            let a_ymm: __m256i = cast([a, a]);
            dp = vpdpbusd_vex_m256i(dp, w_ymm, a_ymm);
        }
        cast(dp)
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    fn run_avx_vnni_tile<R, F: FnOnce(AvxVnniDot) -> R>(dot: AvxVnniDot, f: F) -> R {
        f(dot)
    }

    impl IntDot for AvxVnniDot {
        #[inline]
        fn run_tile<R, F: FnOnce(Self) -> R>(self, f: F) -> R {
            // SAFETY: `self` was constructed via `AvxVnniDot::detect()`, proving `avx2,fma,avxvnni`.
            unsafe { run_avx_vnni_tile(self, f) }
        }

        #[inline]
        fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
            // SAFETY: `AvxVnni` implies `avx2` + `fma` (`CpuFeatureSet::supports_tier`).
            unsafe { dot4_avx2_inner(acc, a, b) }
        }

        #[inline]
        fn dot32(self, acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `AvxVnniDot::detect()`, proving `avx2,fma,avxvnni`.
            unsafe { dot32_avx_vnni_inner(acc, a, b) }
        }

        #[inline]
        fn dot32_rows4(self, rows: &[I8x32; 4], q: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `AvxVnniDot::detect()`, proving `avx2,fma,avxvnni`.
            unsafe { dot32_rows4_avx_vnni_inner(rows, q) }
        }

        #[inline]
        fn dot_rows8(self, cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
            // SAFETY: `self` was constructed via `AvxVnniDot::detect()`, proving `avx2,fma,avxvnni`.
            unsafe { dot_rows8_avx_vnni_inner(cols, acts) }
        }
    }

    /// Proof that the running CPU implements `AVX-512 VNNI` (`vpdpbusd` + `fma`).
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Avx512VnniDot {
        _proof: (),
    }

    impl Avx512VnniDot {
        #[inline]
        pub(crate) fn detect() -> Option<Self> {
            let feats = CpuFeatureSet::detect();
            (feats.supports_tier(CpuKernelTier::Avx512Vnni)
                && feats.supports_tier(CpuKernelTier::Avx2Fma))
            .then_some(Self { _proof: () })
        }
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn dot32_avx512_vnni_inner(acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
        let a_ymm: __m256i = cast(a);
        let b_ymm: __m256i = cast(b);
        let a_u = _mm256_xor_si256(a_ymm, _mm256_set1_epi8(UNSIGNED_SIGN_FLIP_I8));
        let mut dp = _mm256_setzero_si256();
        // SAFETY: Caller holds `Avx512VnniDot` token (`avx512f,avx512bw,avx512vl,avx512vnni` verified);
        // EVEX `vpdpbusd` operates purely on `ymm` registers without touching memory or stack.
        unsafe {
            core::arch::asm!(
                "vpdpbusd {dp:y}, {au:y}, {b:y}",
                dp = inout(ymm_reg) dp,
                au = in(ymm_reg) a_u,
                b = in(ymm_reg) b_ymm,
                options(pure, nomem, nostack),
            );
        }
        let b_pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), b_ymm);
        let b_bias = _mm256_madd_epi16(b_pairs, _mm256_set1_epi16(UNSIGNED_OFFSET_I16));
        let corrected = _mm256_sub_epi32(dp, b_bias);
        let folded = _mm_add_epi32(
            _mm256_castsi256_si128(corrected),
            _mm256_extracti128_si256::<1>(corrected),
        );
        cast(_mm_add_epi32(cast(acc), folded))
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn dot32_rows4_avx512_vnni_inner(rows: &[I8x32; 4], q: I8x32) -> i32x4 {
        let act256: __m256i = cast(q);
        let act512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(act256), act256);
        let q_pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), act256);
        let q_bias256 = _mm256_madd_epi16(q_pairs, _mm256_set1_epi16(UNSIGNED_OFFSET_I16));
        let q_bias512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_bias256), q_bias256);
        let flip512 = _mm512_set1_epi8(UNSIGNED_SIGN_FLIP_I8);
        let z512 = _mm512_setzero_si512();
        let [r0, r1, r2, r3] = *rows;
        let r01 = _mm512_xor_si512(
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(cast(r0)), cast(r1)),
            flip512,
        );
        let r23 = _mm512_xor_si512(
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(cast(r2)), cast(r3)),
            flip512,
        );
        let dp01 = _mm512_sub_epi32(_mm512_dpbusd_epi32(z512, r01, act512), q_bias512);
        let dp23 = _mm512_sub_epi32(_mm512_dpbusd_epi32(z512, r23, act512), q_bias512);
        hadd_4x_m256i(
            _mm512_castsi512_si256(dp01),
            _mm512_extracti64x4_epi64::<1>(dp01),
            _mm512_castsi512_si256(dp23),
            _mm512_extracti64x4_epi64::<1>(dp23),
        )
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn dot_rows8_avx512_vnni_inner(cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
        let mut acc_zmm: __m512i = _mm512_setzero_si512();
        let (col_pairs, _) = cols.as_chunks::<2>();
        let (act_pairs, _) = acts.as_chunks::<2>();
        for (&[col0, col1], &[a0, a1]) in col_pairs.iter().zip(act_pairs) {
            let w0_ymm: __m256i = cast(I8x32::from(col0));
            let w1_ymm: __m256i = cast(I8x32::from(col1));
            let a0_ymm: __m256i = cast([a0, a0]);
            let a1_ymm: __m256i = cast([a1, a1]);
            let w_zmm = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0_ymm), w1_ymm);
            let a_zmm = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a0_ymm), a1_ymm);
            acc_zmm = _mm512_dpbusd_epi32(acc_zmm, w_zmm, a_zmm);
        }
        let lo_256 = _mm512_castsi512_si256(acc_zmm);
        let hi_256 = _mm512_extracti64x4_epi64::<1>(acc_zmm);
        cast(_mm256_add_epi32(lo_256, hi_256))
    }

    #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
    fn run_avx512_vnni_tile<R, F: FnOnce(Avx512VnniDot) -> R>(dot: Avx512VnniDot, f: F) -> R {
        f(dot)
    }

    impl IntDot for Avx512VnniDot {
        #[inline]
        fn run_tile<R, F: FnOnce(Self) -> R>(self, f: F) -> R {
            // SAFETY: `self` was constructed via `Avx512VnniDot::detect()`.
            unsafe { run_avx512_vnni_tile(self, f) }
        }

        #[inline]
        fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
            // SAFETY: `Avx512VnniDot::detect()` verified `avx2,fma` alongside `avx512vnni`.
            unsafe { dot4_avx2_inner(acc, a, b) }
        }

        #[inline]
        fn dot32(self, acc: i32x4, a: I8x32, b: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `Avx512VnniDot::detect()`.
            unsafe { dot32_avx512_vnni_inner(acc, a, b) }
        }

        #[inline]
        fn dot32_rows4(self, rows: &[I8x32; 4], q: I8x32) -> i32x4 {
            // SAFETY: `self` was constructed via `Avx512VnniDot::detect()`.
            unsafe { dot32_rows4_avx512_vnni_inner(rows, q) }
        }

        #[inline]
        fn dot_rows8(self, cols: &[(i8x16, i8x16); 8], acts: &[i8x16; 8]) -> i32x8 {
            // SAFETY: `self` was constructed via `Avx512VnniDot::detect()`.
            unsafe { dot_rows8_avx512_vnni_inner(cols, acts) }
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    #![forbid(unsafe_code)]

    use wide::{i8x16, i32x4};

    use crate::kernels::simd::{IntDot, Portable};

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Avx2Dot;
    impl Avx2Dot {
        #[inline]
        pub(crate) const fn detect() -> Option<Self> {
            None
        }
    }
    impl IntDot for Avx2Dot {
        #[inline]
        fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
            Portable.dot4(acc, a, b)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct AvxVnniDot;
    impl AvxVnniDot {
        #[inline]
        pub(crate) const fn detect() -> Option<Self> {
            None
        }
    }
    impl IntDot for AvxVnniDot {
        #[inline]
        fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
            Portable.dot4(acc, a, b)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Avx512VnniDot;
    impl Avx512VnniDot {
        #[inline]
        pub(crate) const fn detect() -> Option<Self> {
            None
        }
    }
    impl IntDot for Avx512VnniDot {
        #[inline]
        fn dot4(self, acc: i32x4, a: i8x16, b: i8x16) -> i32x4 {
            Portable.dot4(acc, a, b)
        }
    }
}

pub(crate) use imp::{Avx2Dot, Avx512VnniDot, AvxVnniDot};
