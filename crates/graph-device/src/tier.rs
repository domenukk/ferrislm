//! Oracle execution tiers and hardware backend identifiers.

use core::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// Kebab-case identifier string for [`OracleTier::Tier1VendorNpu`].
pub const TIER1_VENDOR_NPU_STR: &str = "tier1-vendor-npu";

/// Kebab-case identifier string for [`OracleTier::Tier2AsyncVulkanQueue`].
pub const TIER2_ASYNC_VULKAN_QUEUE_STR: &str = "tier2-async-vulkan-queue";

/// Kebab-case identifier string for [`OracleTier::Tier3InlineVulkan`].
pub const TIER3_INLINE_VULKAN_STR: &str = "tier3-inline-vulkan";

/// Kebab-case identifier string for [`OracleTier::Tier4CpuScalarReference`].
pub const TIER4_CPU_SCALAR_REFERENCE_STR: &str = "tier4-cpu-scalar-reference";

/// Kebab-case identifier string for [`BackendId::TensorNpu`].
pub const BACKEND_TENSOR_NPU_STR: &str = "tensor-npu";

/// Kebab-case identifier string for [`BackendId::Hexagon`].
pub const BACKEND_HEXAGON_STR: &str = "hexagon";

/// Kebab-case identifier string for [`BackendId::NeuroPilot`].
pub const BACKEND_NEUROPILOT_STR: &str = "neuropilot";

/// Kebab-case identifier string for [`BackendId::CoreMl`].
pub const BACKEND_CORE_ML_STR: &str = "core-ml";

/// Kebab-case identifier string for [`BackendId::VulkanAsync`].
pub const BACKEND_VULKAN_ASYNC_STR: &str = "vulkan-async";

/// Kebab-case identifier string for [`BackendId::VulkanInline`].
pub const BACKEND_VULKAN_INLINE_STR: &str = "vulkan-inline";

/// Kebab-case identifier string for [`BackendId::CpuScalar`].
pub const BACKEND_CPU_SCALAR_STR: &str = "cpu-scalar";

/// Execution tier classification for speculative coprocessor work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OracleTier {
    /// Tier 1: Hardware vendor NPU (Tensor NPU, Qualcomm Hexagon, `MediaTek` `NeuroPilot`, Apple ANE via Core ML).
    #[serde(rename = "tier1-vendor-npu")]
    Tier1VendorNpu,
    /// Tier 2: Asynchronous secondary compute queue on Vulkan device.
    #[serde(rename = "tier2-async-vulkan-queue")]
    Tier2AsyncVulkanQueue,
    /// Tier 3: Inline compute shader executed on primary Vulkan timeline.
    #[serde(rename = "tier3-inline-vulkan")]
    Tier3InlineVulkan,
    /// Tier 4: Single-threaded CPU scalar reference execution.
    #[serde(rename = "tier4-cpu-scalar-reference")]
    Tier4CpuScalarReference,
}

impl OracleTier {
    /// Returns the canonical kebab-case string representation of this tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier1VendorNpu => TIER1_VENDOR_NPU_STR,
            Self::Tier2AsyncVulkanQueue => TIER2_ASYNC_VULKAN_QUEUE_STR,
            Self::Tier3InlineVulkan => TIER3_INLINE_VULKAN_STR,
            Self::Tier4CpuScalarReference => TIER4_CPU_SCALAR_REFERENCE_STR,
        }
    }

    /// Returns the numeric tier priority (1 = highest hardware offload, 4 = baseline CPU fallback).
    #[must_use]
    pub const fn tier_number(self) -> u8 {
        match self {
            Self::Tier1VendorNpu => 1,
            Self::Tier2AsyncVulkanQueue => 2,
            Self::Tier3InlineVulkan => 3,
            Self::Tier4CpuScalarReference => 4,
        }
    }

    /// Returns `true` if this tier executes asynchronously off the main engine timeline.
    #[must_use]
    pub const fn is_off_timeline(self) -> bool {
        matches!(self, Self::Tier1VendorNpu | Self::Tier2AsyncVulkanQueue)
    }

    /// Returns `true` if this tier uses hardware acceleration (GPU or NPU).
    #[must_use]
    pub const fn is_hardware_accelerated(self) -> bool {
        !matches!(self, Self::Tier4CpuScalarReference)
    }

    /// Returns `true` if this tier targets a dedicated hardware NPU accelerator.
    #[must_use]
    pub const fn is_npu(self) -> bool {
        matches!(self, Self::Tier1VendorNpu)
    }

    /// Returns `true` if this tier runs via a Vulkan compute pipeline.
    #[must_use]
    pub const fn is_gpu(self) -> bool {
        matches!(self, Self::Tier2AsyncVulkanQueue | Self::Tier3InlineVulkan)
    }

    /// Returns `true` if this tier maps to the in-stream GPU decode path (`L100.B.4`).
    #[must_use]
    pub const fn is_in_stream(self) -> bool {
        matches!(self, Self::Tier2AsyncVulkanQueue | Self::Tier3InlineVulkan)
    }

    /// Returns the default [`BackendId`] associated with this tier, or `None` if device-dependent.
    #[must_use]
    pub const fn default_backend(self) -> Option<BackendId> {
        match self {
            Self::Tier1VendorNpu => None,
            Self::Tier2AsyncVulkanQueue => Some(BackendId::VulkanAsync),
            Self::Tier3InlineVulkan => Some(BackendId::VulkanInline),
            Self::Tier4CpuScalarReference => Some(BackendId::CpuScalar),
        }
    }
}

impl fmt::Display for OracleTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OracleTier {
    type Err = ParseTierError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "tier1-vendor-npu" | "tier-1-vendor-npu" | "tier1" | "coprocessor" | "npu" => {
                Ok(Self::Tier1VendorNpu)
            }
            "tier2-async-vulkan-queue"
            | "tier-2-async-vulkan-queue"
            | "tier2"
            | "async-queue"
            | "async-vulkan" => Ok(Self::Tier2AsyncVulkanQueue),
            "tier3-inline-vulkan"
            | "tier-3-inline-vulkan"
            | "tier3"
            | "inline"
            | "inline-vulkan" => Ok(Self::Tier3InlineVulkan),
            "tier4-cpu-scalar-reference"
            | "tier-4-cpu-scalar-reference"
            | "tier4"
            | "cpu"
            | "cpu-scalar" => Ok(Self::Tier4CpuScalarReference),
            _ => Err(ParseTierError(s.to_owned())),
        }
    }
}

impl TryFrom<&str> for OracleTier {
    type Error = ParseTierError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::from_str(value)
    }
}

/// Hardware backend identifier for coprocessor implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BackendId {
    /// Tensor NPU accelerator via `LiteRT`.
    #[serde(rename = "tensor-npu")]
    TensorNpu,
    /// Qualcomm Hexagon DSP / NPU via `LiteRT` QNN delegate.
    #[serde(rename = "hexagon")]
    Hexagon,
    /// `MediaTek` `NeuroPilot` NPU via `LiteRT` delegate.
    #[serde(rename = "neuropilot")]
    NeuroPilot,
    /// Apple Neural Engine (ANE) via Core ML `MLProgram`.
    #[serde(rename = "core-ml")]
    CoreMl,
    /// Asynchronous secondary Vulkan compute queue.
    #[serde(rename = "vulkan-async")]
    VulkanAsync,
    /// Synchronous inline Vulkan compute shader.
    #[serde(rename = "vulkan-inline")]
    VulkanInline,
    /// Single-threaded CPU scalar reference.
    #[serde(rename = "cpu-scalar")]
    CpuScalar,
}

impl BackendId {
    /// Returns the canonical kebab-case string representation of this backend.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TensorNpu => BACKEND_TENSOR_NPU_STR,
            Self::Hexagon => BACKEND_HEXAGON_STR,
            Self::NeuroPilot => BACKEND_NEUROPILOT_STR,
            Self::CoreMl => BACKEND_CORE_ML_STR,
            Self::VulkanAsync => BACKEND_VULKAN_ASYNC_STR,
            Self::VulkanInline => BACKEND_VULKAN_INLINE_STR,
            Self::CpuScalar => BACKEND_CPU_SCALAR_STR,
        }
    }

    /// Returns the [`OracleTier`] that this backend implements.
    #[must_use]
    pub const fn tier(self) -> OracleTier {
        match self {
            Self::TensorNpu | Self::Hexagon | Self::NeuroPilot | Self::CoreMl => {
                OracleTier::Tier1VendorNpu
            }
            Self::VulkanAsync => OracleTier::Tier2AsyncVulkanQueue,
            Self::VulkanInline => OracleTier::Tier3InlineVulkan,
            Self::CpuScalar => OracleTier::Tier4CpuScalarReference,
        }
    }

    /// Returns `true` if this backend is a vendor NPU accelerator.
    #[must_use]
    pub const fn is_vendor_npu(self) -> bool {
        matches!(
            self,
            Self::TensorNpu | Self::Hexagon | Self::NeuroPilot | Self::CoreMl
        )
    }

    /// Returns `true` if an in-tree [`crate::GraphDevice`] implementation is compiled for this backend.
    #[must_use]
    pub const fn is_compiled(self) -> bool {
        match self {
            Self::TensorNpu | Self::Hexagon | Self::NeuroPilot | Self::CoreMl => false,
            Self::VulkanAsync | Self::VulkanInline => cfg!(not(target_arch = "wasm32")),
            Self::CpuScalar => true,
        }
    }
}

impl fmt::Display for BackendId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BackendId {
    type Err = ParseBackendError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "tensor-npu" | "tensornpu" | "tensor" => Ok(Self::TensorNpu),
            "hexagon" => Ok(Self::Hexagon),
            "neuropilot" => Ok(Self::NeuroPilot),
            "core-ml" | "coreml" => Ok(Self::CoreMl),
            "vulkan-async" => Ok(Self::VulkanAsync),
            "vulkan-inline" => Ok(Self::VulkanInline),
            "cpu-scalar" => Ok(Self::CpuScalar),
            _ => Err(ParseBackendError(s.to_owned())),
        }
    }
}

impl TryFrom<&str> for BackendId {
    type Error = ParseBackendError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::from_str(value)
    }
}

/// Error returned when parsing an invalid oracle tier identifier string.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown oracle tier: '{0}'")]
pub struct ParseTierError(pub String);

/// Error returned when parsing an invalid backend identifier string.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown backend identifier: '{0}'")]
pub struct ParseBackendError(pub String);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_smoke_test() {
        assert_eq!(OracleTier::Tier1VendorNpu.as_str(), TIER1_VENDOR_NPU_STR);
        assert_eq!(BackendId::TensorNpu.as_str(), BACKEND_TENSOR_NPU_STR);
        assert!(!BackendId::TensorNpu.is_compiled());
        assert!(!BackendId::Hexagon.is_compiled());
        assert!(!BackendId::NeuroPilot.is_compiled());
        assert!(!BackendId::CoreMl.is_compiled());
        assert!(BackendId::CpuScalar.is_compiled());
        assert_eq!(
            BackendId::VulkanInline.is_compiled(),
            cfg!(not(target_arch = "wasm32"))
        );
        assert_eq!(
            BackendId::VulkanAsync.is_compiled(),
            cfg!(not(target_arch = "wasm32"))
        );
    }
}
