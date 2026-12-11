// verification-level: V5
//! Unit and integration tests for `OracleTier` and `BackendId`.
#![cfg(test)]

use std::str::FromStr;

use graph_device::{BackendId, OracleTier};

#[test]
fn oracle_tier_properties_and_parsing() {
    let tiers = [
        (
            OracleTier::Tier1VendorNpu,
            "tier1-vendor-npu",
            1,
            true,
            true,
        ),
        (
            OracleTier::Tier2AsyncVulkanQueue,
            "tier2-async-vulkan-queue",
            2,
            true,
            true,
        ),
        (
            OracleTier::Tier3InlineVulkan,
            "tier3-inline-vulkan",
            3,
            false,
            true,
        ),
        (
            OracleTier::Tier4CpuScalarReference,
            "tier4-cpu-scalar-reference",
            4,
            false,
            false,
        ),
    ];

    for (tier, expected_str, num, off_tl, hw) in tiers {
        assert_eq!(tier.as_str(), expected_str);
        assert_eq!(tier.to_string(), expected_str);
        assert_eq!(tier.tier_number(), num);
        assert_eq!(tier.is_off_timeline(), off_tl);
        assert_eq!(tier.is_hardware_accelerated(), hw);
        assert_eq!(OracleTier::from_str(expected_str).unwrap(), tier);
        assert_eq!(OracleTier::try_from(expected_str).unwrap(), tier);
    }

    assert!(OracleTier::from_str("invalid-tier").is_err());
}

#[test]
fn backend_id_properties_and_parsing() {
    let backends = [
        (
            BackendId::TensorNpu,
            "tensor-npu",
            OracleTier::Tier1VendorNpu,
            true,
        ),
        (
            BackendId::Hexagon,
            "hexagon",
            OracleTier::Tier1VendorNpu,
            true,
        ),
        (
            BackendId::NeuroPilot,
            "neuropilot",
            OracleTier::Tier1VendorNpu,
            true,
        ),
        (
            BackendId::CoreMl,
            "core-ml",
            OracleTier::Tier1VendorNpu,
            true,
        ),
        (
            BackendId::VulkanAsync,
            "vulkan-async",
            OracleTier::Tier2AsyncVulkanQueue,
            false,
        ),
        (
            BackendId::VulkanInline,
            "vulkan-inline",
            OracleTier::Tier3InlineVulkan,
            false,
        ),
        (
            BackendId::CpuScalar,
            "cpu-scalar",
            OracleTier::Tier4CpuScalarReference,
            false,
        ),
    ];

    for (backend, expected_str, expected_tier, is_npu) in backends {
        assert_eq!(backend.as_str(), expected_str);
        assert_eq!(backend.to_string(), expected_str);
        assert_eq!(backend.tier(), expected_tier);
        assert_eq!(backend.is_vendor_npu(), is_npu);
        assert_eq!(BackendId::from_str(expected_str).unwrap(), backend);
        assert_eq!(BackendId::try_from(expected_str).unwrap(), backend);

        let json = serde_json::to_string(&backend).unwrap();
        assert_eq!(json, format!("\"{expected_str}\""));
        let de: BackendId = serde_json::from_str(&json).unwrap();
        assert_eq!(de, backend);
    }

    assert!(BackendId::from_str("unknown-backend").is_err());
}

#[test]
fn oracle_tier_serde_roundtrip() {
    let tiers = [
        (OracleTier::Tier1VendorNpu, "\"tier1-vendor-npu\""),
        (
            OracleTier::Tier2AsyncVulkanQueue,
            "\"tier2-async-vulkan-queue\"",
        ),
        (OracleTier::Tier3InlineVulkan, "\"tier3-inline-vulkan\""),
        (
            OracleTier::Tier4CpuScalarReference,
            "\"tier4-cpu-scalar-reference\"",
        ),
    ];
    for (tier, expected_json) in tiers {
        let json = serde_json::to_string(&tier).unwrap();
        assert_eq!(json, expected_json);
        let de: OracleTier = serde_json::from_str(&json).unwrap();
        assert_eq!(de, tier);
    }
}
