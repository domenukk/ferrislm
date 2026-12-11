//! CPU kernel tier representation, parsing, and validation (`L141.B.1`).
#![forbid(unsafe_code)]

use std::{fmt, str::FromStr};

use crate::{features::CpuFeatureSet, table::CpuKernelTable};

/// Hardware-accelerated CPU SIMD execution tier.
///
/// Tiers are ordered by capability within their target architecture family.
/// Runtime dispatch verifies that the host CPU provides all necessary instruction
/// set extensions before assigning a tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuKernelTier {
    /// Portable scalar baseline (always available on every target).
    Scalar = 0,
    /// x86-64 AVX2 + FMA3 (256-bit SIMD, fused multiply-add).
    Avx2Fma = 1,
    /// x86-64 AVX2 + FMA3 + AVX-VNNI (8-bit integer dot products).
    AvxVnni = 2,
    /// x86-64 AVX-512 foundation, byte/word, and vector-length extensions.
    Avx512 = 3,
    /// x86-64 AVX-512 with AVX-512 VNNI vector neural network instructions.
    Avx512Vnni = 4,
    /// `AArch64` ARM NEON with dot product extensions (`FEAT_DotProd`).
    NeonDotprod = 5,
    /// `AArch64` ARM NEON with 8-bit integer matrix multiplication (`FEAT_I8MM`).
    NeonI8mm = 6,
}

/// Errors occurring during tier parsing, validation, or selection.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum KernelTierError {
    /// The requested tier name is unknown or invalid.
    #[error(
        "Unknown CPU kernel tier '{0}'. Available tiers: auto, scalar, avx2_fma, avx_vnni, avx512, avx512_vnni, neon_dotprod, neon_i8mm"
    )]
    UnknownTier(String),

    /// The requested tier is not supported by the detected CPU features.
    #[error(
        "CPU kernel tier '{requested}' is unsupported by the current CPU (detected features: {features})"
    )]
    UnsupportedTier {
        /// The tier requested by configuration or argument.
        requested: CpuKernelTier,
        /// Human-readable summary of detected CPU features.
        features: String,
    },
}

impl CpuKernelTier {
    /// All defined kernel tiers in canonical declaration order.
    pub const ALL: [Self; 7] = [
        Self::Scalar,
        Self::Avx2Fma,
        Self::AvxVnni,
        Self::Avx512,
        Self::Avx512Vnni,
        Self::NeonDotprod,
        Self::NeonI8mm,
    ];

    /// Canonical kebab-case / `snake_case` name of this tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2Fma => "avx2_fma",
            Self::AvxVnni => "avx_vnni",
            Self::Avx512 => "avx512",
            Self::Avx512Vnni => "avx512_vnni",
            Self::NeonDotprod => "neon_dotprod",
            Self::NeonI8mm => "neon_i8mm",
        }
    }

    /// Whether this tier is supported by the active host CPU.
    #[must_use]
    pub fn is_supported(self) -> bool {
        CpuFeatureSet::detect().supports_tier(self)
    }

    /// Obtain the kernel dispatch table for this tier, verifying host CPU support.
    ///
    /// # Errors
    /// Returns [`KernelTierError::UnsupportedTier`] if the host CPU lacks required features.
    pub fn table(self) -> Result<&'static CpuKernelTable, KernelTierError> {
        let features = CpuFeatureSet::detect();
        if !features.supports_tier(self) {
            return Err(KernelTierError::UnsupportedTier {
                requested: self,
                features: features.summary(),
            });
        }
        Ok(CpuKernelTable::for_tier(self))
    }

    /// Parse a tier identifier without validating hardware support on the active CPU.
    ///
    /// # Errors
    /// Returns [`KernelTierError::UnknownTier`] if the identifier does not match any tier.
    pub fn parse_unvalidated(input: &str) -> Result<Self, KernelTierError> {
        let normalized = input.trim().to_ascii_lowercase().replace('-', "_");
        match normalized.as_str() {
            "scalar" => Ok(Self::Scalar),
            "avx2" | "avx2_fma" | "avx2fma" => Ok(Self::Avx2Fma),
            "avx_vnni" | "avxvnni" => Ok(Self::AvxVnni),
            "avx512" | "avx_512" => Ok(Self::Avx512),
            "avx512_vnni" | "avx512vnni" | "avx_512_vnni" => Ok(Self::Avx512Vnni),
            "neon" | "dotprod" | "neon_dotprod" | "neondotprod" => Ok(Self::NeonDotprod),
            "i8mm" | "neon_i8mm" | "neoni8mm" => Ok(Self::NeonI8mm),
            _ => Err(KernelTierError::UnknownTier(input.to_owned())),
        }
    }

    /// Resolve a tier selection string (e.g. `"auto"` or specific tier name).
    ///
    /// When `"auto"` is provided, the highest supported tier for the active CPU is selected.
    /// When a specific tier is named, it is validated against the active CPU's detected features;
    /// if unsupported, an explicit [`KernelTierError::UnsupportedTier`] error is returned.
    ///
    /// # Errors
    /// Returns [`KernelTierError::UnknownTier`] if the input is unrecognized, or
    /// [`KernelTierError::UnsupportedTier`] if the requested tier is unsupported.
    pub fn select(input: &str) -> Result<Self, KernelTierError> {
        let trimmed = input.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(CpuFeatureSet::detect().highest_tier());
        }

        let tier = Self::parse_unvalidated(trimmed)?;
        let features = CpuFeatureSet::detect();
        if !features.supports_tier(tier) {
            return Err(KernelTierError::UnsupportedTier {
                requested: tier,
                features: features.summary(),
            });
        }

        Ok(tier)
    }
}

impl fmt::Display for CpuKernelTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CpuKernelTier {
    type Err = KernelTierError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::select(s)
    }
}
