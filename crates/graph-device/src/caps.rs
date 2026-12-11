//! Capabilities, concurrency limits, and supported tiers for graph execution devices.

use crate::tier::OracleTier;

/// Default maximum batch size for graph execution (1).
pub const DEFAULT_MAX_BATCH_SIZE: u32 = 1;

/// Default maximum sequence length supported by prepared graphs (4096).
pub const DEFAULT_MAX_SEQUENCE_LENGTH: u32 = 4096;

/// Default maximum number of concurrent in-flight graph executions (4).
pub const DEFAULT_CONCURRENCY_LIMIT: u32 = 4;

/// Default CPU scalar reference typical execution latency in microseconds (1000 µs = 1 ms).
pub const DEFAULT_CPU_TYPICAL_LATENCY_MICROS: u64 = 1000;

/// Default inline Vulkan typical execution latency in microseconds (300 µs).
pub const DEFAULT_INLINE_VULKAN_TYPICAL_LATENCY_MICROS: u64 = 300;

/// Default async Vulkan queue typical execution latency in microseconds (250 µs).
pub const DEFAULT_ASYNC_VULKAN_TYPICAL_LATENCY_MICROS: u64 = 250;

/// Default vendor NPU typical execution latency in microseconds (100 µs).
pub const DEFAULT_VENDOR_NPU_TYPICAL_LATENCY_MICROS: u64 = 100;

/// Capabilities, bounds, and performance profile of a [`crate::GraphDevice`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphCaps {
    /// Ordered list of [`OracleTier`] variants supported by this device.
    pub supported_tiers: Vec<OracleTier>,
    /// Maximum batch size supported in a single submission.
    pub max_batch_size: u32,
    /// Maximum sequence length supported by the prepared graph.
    pub max_sequence_length: u32,
    /// Maximum number of concurrent in-flight submissions permitted.
    pub concurrency_limit: u32,
    /// Typical execution latency in microseconds.
    pub typical_latency_micros: u64,
}

impl GraphCaps {
    /// Constructs a new [`GraphCaps`] instance with explicit parameters.
    #[must_use]
    pub const fn new(
        supported_tiers: Vec<OracleTier>,
        max_batch_size: u32,
        max_sequence_length: u32,
        concurrency_limit: u32,
        typical_latency_micros: u64,
    ) -> Self {
        Self {
            supported_tiers,
            max_batch_size,
            max_sequence_length,
            concurrency_limit,
            typical_latency_micros,
        }
    }

    /// Returns `true` if the device supports the specified [`OracleTier`].
    #[must_use]
    pub fn supports_tier(&self, tier: OracleTier) -> bool {
        self.supported_tiers.contains(&tier)
    }

    /// Standard capabilities for single-threaded CPU reference execution (Tier 4).
    #[must_use]
    pub fn cpu_reference() -> Self {
        Self {
            supported_tiers: vec![OracleTier::Tier4CpuScalarReference],
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_sequence_length: DEFAULT_MAX_SEQUENCE_LENGTH,
            concurrency_limit: 1,
            typical_latency_micros: DEFAULT_CPU_TYPICAL_LATENCY_MICROS,
        }
    }

    /// Standard capabilities for synchronous inline Vulkan compute shader execution (Tier 3).
    #[must_use]
    pub fn inline_vulkan() -> Self {
        Self {
            supported_tiers: vec![
                OracleTier::Tier3InlineVulkan,
                OracleTier::Tier4CpuScalarReference,
            ],
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_sequence_length: DEFAULT_MAX_SEQUENCE_LENGTH,
            concurrency_limit: 1,
            typical_latency_micros: DEFAULT_INLINE_VULKAN_TYPICAL_LATENCY_MICROS,
        }
    }

    /// Standard capabilities for asynchronous secondary Vulkan compute queue execution (Tier 2).
    #[must_use]
    pub fn async_vulkan() -> Self {
        Self {
            supported_tiers: vec![
                OracleTier::Tier2AsyncVulkanQueue,
                OracleTier::Tier3InlineVulkan,
                OracleTier::Tier4CpuScalarReference,
            ],
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_sequence_length: DEFAULT_MAX_SEQUENCE_LENGTH,
            concurrency_limit: DEFAULT_CONCURRENCY_LIMIT,
            typical_latency_micros: DEFAULT_ASYNC_VULKAN_TYPICAL_LATENCY_MICROS,
        }
    }

    /// Standard capabilities for vendor hardware NPU accelerators (Tier 1).
    #[must_use]
    pub fn vendor_npu(typical_latency_micros: u64) -> Self {
        Self {
            supported_tiers: vec![
                OracleTier::Tier1VendorNpu,
                OracleTier::Tier4CpuScalarReference,
            ],
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_sequence_length: DEFAULT_MAX_SEQUENCE_LENGTH,
            concurrency_limit: DEFAULT_CONCURRENCY_LIMIT,
            typical_latency_micros,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_constructors_and_tier_support() {
        let cpu_caps = GraphCaps::cpu_reference();
        assert!(cpu_caps.supports_tier(OracleTier::Tier4CpuScalarReference));
        assert!(!cpu_caps.supports_tier(OracleTier::Tier1VendorNpu));

        let vk_async = GraphCaps::async_vulkan();
        assert!(vk_async.supports_tier(OracleTier::Tier2AsyncVulkanQueue));
        assert!(vk_async.supports_tier(OracleTier::Tier3InlineVulkan));
        assert!(vk_async.supports_tier(OracleTier::Tier4CpuScalarReference));

        let npu = GraphCaps::vendor_npu(DEFAULT_VENDOR_NPU_TYPICAL_LATENCY_MICROS);
        assert!(npu.supports_tier(OracleTier::Tier1VendorNpu));
        assert_eq!(npu.typical_latency_micros, 100);
    }
}
