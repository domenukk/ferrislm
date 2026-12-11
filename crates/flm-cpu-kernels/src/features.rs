//! CPU instruction set extension detection and query facilities (`L141.B.1`).
#![forbid(unsafe_code)]

use std::sync::OnceLock;

use crate::tier::CpuKernelTier;

/// Bitmask flag for x86 AVX2.
pub const FEAT_AVX2: u32 = 1 << 0;
/// Bitmask flag for x86 FMA3.
pub const FEAT_FMA: u32 = 1 << 1;
/// Bitmask flag for x86 AVX-VNNI.
pub const FEAT_AVX_VNNI: u32 = 1 << 2;
/// Bitmask flag for x86 AVX-512 Foundation.
pub const FEAT_AVX512F: u32 = 1 << 3;
/// Bitmask flag for x86 AVX-512 VNNI.
pub const FEAT_AVX512VNNI: u32 = 1 << 4;
/// Bitmask flag for x86 AVX-512 Byte and Word.
pub const FEAT_AVX512BW: u32 = 1 << 5;
/// Bitmask flag for x86 AVX-512 Vector Length Extensions.
pub const FEAT_AVX512VL: u32 = 1 << 6;
/// Bitmask flag for `AArch64` ARM NEON.
pub const FEAT_NEON: u32 = 1 << 7;
/// Bitmask flag for `AArch64` Dot Product (`FEAT_DotProd`).
pub const FEAT_DOTPROD: u32 = 1 << 8;
/// Bitmask flag for `AArch64` 8-bit Integer Matrix Multiply (`FEAT_I8MM`).
pub const FEAT_I8MM: u32 = 1 << 9;
/// Bitmask flag for x86 F16C (`f16` ⇄ `f32` vector conversion).
pub const FEAT_F16C: u32 = 1 << 10;

/// Set of CPU instruction set extensions detected on the host system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuFeatureSet {
    bits: u32,
}

impl CpuFeatureSet {
    /// Construct a feature set directly from raw feature bits.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self { bits }
    }

    /// Return the raw bitmask representation of detected features.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    /// Whether x86 AVX2 256-bit SIMD is available.
    #[must_use]
    pub const fn avx2(self) -> bool {
        (self.bits & FEAT_AVX2) != 0
    }

    /// Whether x86 Fused Multiply-Add (FMA3) is available.
    #[must_use]
    pub const fn fma(self) -> bool {
        (self.bits & FEAT_FMA) != 0
    }

    /// Whether x86 F16C half-precision conversion is available.
    #[must_use]
    pub const fn f16c(self) -> bool {
        (self.bits & FEAT_F16C) != 0
    }

    /// Whether x86 AVX-VNNI is available.
    #[must_use]
    pub const fn avx_vnni(self) -> bool {
        (self.bits & FEAT_AVX_VNNI) != 0
    }

    /// Whether x86 AVX-512 Foundation is available.
    #[must_use]
    pub const fn avx512f(self) -> bool {
        (self.bits & FEAT_AVX512F) != 0
    }

    /// Whether x86 AVX-512 VNNI is available.
    #[must_use]
    pub const fn avx512vnni(self) -> bool {
        (self.bits & FEAT_AVX512VNNI) != 0
    }

    /// Whether x86 AVX-512 Byte/Word extensions are available.
    #[must_use]
    pub const fn avx512bw(self) -> bool {
        (self.bits & FEAT_AVX512BW) != 0
    }

    /// Whether x86 AVX-512 Vector Length extensions are available.
    #[must_use]
    pub const fn avx512vl(self) -> bool {
        (self.bits & FEAT_AVX512VL) != 0
    }

    /// Whether `AArch64` ARM NEON is available.
    #[must_use]
    pub const fn neon(self) -> bool {
        (self.bits & FEAT_NEON) != 0
    }

    /// Whether `AArch64` Dot Product (`FEAT_DotProd`) is available.
    #[must_use]
    pub const fn dotprod(self) -> bool {
        (self.bits & FEAT_DOTPROD) != 0
    }

    /// Whether `AArch64` 8-bit Integer Matrix Multiply (`FEAT_I8MM`) is available.
    #[must_use]
    pub const fn i8mm(self) -> bool {
        (self.bits & FEAT_I8MM) != 0
    }

    /// Detect host CPU features once, caching the result in a static [`OnceLock`].
    #[must_use]
    pub fn detect() -> Self {
        *Self::get()
    }

    /// Obtain a static reference to the detected CPU feature set.
    #[must_use]
    pub fn get() -> &'static Self {
        static DETECTED: OnceLock<CpuFeatureSet> = OnceLock::new();
        DETECTED.get_or_init(Self::detect_uncached)
    }

    /// Query the host CPU features directly without accessing the static cache.
    #[must_use]
    pub fn detect_uncached() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let bits = {
            let mut bits = 0_u32;
            if std::arch::is_x86_feature_detected!("avx2") {
                bits |= FEAT_AVX2;
            }
            if std::arch::is_x86_feature_detected!("fma") {
                bits |= FEAT_FMA;
            }
            if std::arch::is_x86_feature_detected!("f16c") {
                bits |= FEAT_F16C;
            }
            if std::arch::is_x86_feature_detected!("avxvnni") {
                bits |= FEAT_AVX_VNNI;
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                bits |= FEAT_AVX512F;
            }
            if std::arch::is_x86_feature_detected!("avx512vnni") {
                bits |= FEAT_AVX512VNNI;
            }
            if std::arch::is_x86_feature_detected!("avx512bw") {
                bits |= FEAT_AVX512BW;
            }
            if std::arch::is_x86_feature_detected!("avx512vl") {
                bits |= FEAT_AVX512VL;
            }
            bits
        };

        #[cfg(target_arch = "aarch64")]
        let bits = {
            let mut bits = 0_u32;
            if std::arch::is_aarch64_feature_detected!("neon") {
                bits |= FEAT_NEON;
            }
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                bits |= FEAT_DOTPROD;
            }
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                bits |= FEAT_I8MM;
            }
            bits
        };

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        let bits = {
            tracing::trace!("CPU SIMD feature detection is unavailable on this target");
            0_u32
        };

        Self { bits }
    }

    /// Construct a synthetic feature set with no SIMD features enabled.
    #[must_use]
    pub const fn empty() -> Self {
        Self { bits: 0 }
    }

    /// Instruction set extensions this binary was compiled to require (via `-C target-cpu` /
    /// `-C target-feature`) that the running CPU lacks. Executing such a binary would fault with
    /// an illegal instruction, so entry points call this first and exit with a clear error when
    /// the list is non-empty.
    #[must_use]
    pub fn missing_compiled_features() -> Vec<&'static str> {
        let detected = Self::detect();
        let required = [
            ("avx2", cfg!(target_feature = "avx2"), detected.avx2()),
            ("fma", cfg!(target_feature = "fma"), detected.fma()),
            ("f16c", cfg!(target_feature = "f16c"), detected.f16c()),
            (
                "dotprod",
                cfg!(target_feature = "dotprod"),
                detected.dotprod(),
            ),
        ];
        required
            .into_iter()
            .filter(|&(_, compiled, present)| compiled && !present)
            .map(|(name, _, _)| name)
            .collect()
    }

    /// Builder helper to set or clear a feature bit.
    #[must_use]
    pub const fn with_feature(mut self, flag: u32, enabled: bool) -> Self {
        if enabled {
            self.bits |= flag;
        } else {
            self.bits &= !flag;
        }
        self
    }

    /// Check whether this feature set supports the given kernel tier.
    #[must_use]
    pub const fn supports_tier(&self, tier: CpuKernelTier) -> bool {
        match tier {
            CpuKernelTier::Scalar => true,
            CpuKernelTier::Avx2Fma => self.avx2() && self.fma(),
            CpuKernelTier::AvxVnni => self.avx2() && self.fma() && self.avx_vnni(),
            CpuKernelTier::Avx512 => self.avx512f() && self.avx512bw() && self.avx512vl(),
            CpuKernelTier::Avx512Vnni => {
                self.avx512f() && self.avx512bw() && self.avx512vl() && self.avx512vnni()
            }
            CpuKernelTier::NeonDotprod => self.neon() && self.dotprod(),
            CpuKernelTier::NeonI8mm => self.neon() && self.dotprod() && self.i8mm(),
        }
    }

    /// Determine the highest capability kernel tier supported by this feature set.
    #[must_use]
    pub const fn highest_tier(&self) -> CpuKernelTier {
        if self.supports_tier(CpuKernelTier::Avx512Vnni) {
            CpuKernelTier::Avx512Vnni
        } else if self.supports_tier(CpuKernelTier::Avx512) {
            CpuKernelTier::Avx512
        } else if self.supports_tier(CpuKernelTier::AvxVnni) {
            CpuKernelTier::AvxVnni
        } else if self.supports_tier(CpuKernelTier::Avx2Fma) {
            CpuKernelTier::Avx2Fma
        } else if self.supports_tier(CpuKernelTier::NeonI8mm) {
            CpuKernelTier::NeonI8mm
        } else if self.supports_tier(CpuKernelTier::NeonDotprod) {
            CpuKernelTier::NeonDotprod
        } else {
            CpuKernelTier::Scalar
        }
    }

    /// List all kernel tiers supported by this feature set.
    #[must_use]
    pub fn supported_tiers(&self) -> Vec<CpuKernelTier> {
        let mut list = Vec::with_capacity(CpuKernelTier::ALL.len());
        for &tier in &CpuKernelTier::ALL {
            if self.supports_tier(tier) {
                list.push(tier);
            }
        }
        list
    }

    /// Human-readable summary of detected features.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut feats = Vec::new();
        if self.avx2() {
            feats.push("avx2");
        }
        if self.fma() {
            feats.push("fma");
        }
        if self.f16c() {
            feats.push("f16c");
        }
        if self.avx_vnni() {
            feats.push("avx_vnni");
        }
        if self.avx512f() {
            feats.push("avx512f");
        }
        if self.avx512vnni() {
            feats.push("avx512vnni");
        }
        if self.avx512bw() {
            feats.push("avx512bw");
        }
        if self.avx512vl() {
            feats.push("avx512vl");
        }
        if self.neon() {
            feats.push("neon");
        }
        if self.dotprod() {
            feats.push("dotprod");
        }
        if self.i8mm() {
            feats.push("i8mm");
        }

        if feats.is_empty() {
            "baseline (no detected SIMD features)".to_owned()
        } else {
            feats.join(", ")
        }
    }
}
