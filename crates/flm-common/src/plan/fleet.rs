//! Heterogeneous mobile/edge cluster node capability and placement ranking helpers.
//!
//! Single Source of Truth for Android SDK Vulkan `maxStorageBufferRange` tiers,
//! USB root-hub bus extraction, and deterministic node ordering across CLI cluster
//! planning and bootstrap emitters.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

/// Minimum Android API level (Android 15+) exposing a `2 GiB` Vulkan SSBO range.
///
/// Legacy Android 13/14 (SDK 33/34) devices cap Vulkan storage buffers at `256 MiB`.
pub const ANDROID_SDK_LARGE_SSBO_MIN: u32 = 35;

/// Typical Vulkan `maxStorageBufferRange` (`2 GiB`) on modern Android SDK >= 35 devices.
pub const VULKAN_SSBO_LIMIT_SDK37_BYTES: u64 = 2 * 1_073_741_824;

/// Typical Vulkan `maxStorageBufferRange` (`256 MiB`) on legacy Android SDK < 35 devices.
pub const VULKAN_SSBO_LIMIT_LEGACY_SDK_BYTES: u64 = 256 * 1_048_576;

/// Default maximum total concurrent `adb push -z none` transfers across a multi-phone fleet.
pub const DEFAULT_FLEET_MAX_PARALLEL_PUSHES: usize = 4;

/// Default maximum concurrent `adb push -z none` transfers per USB root-hub bus (`usb:<bus>-*`).
pub const DEFAULT_USB_BUS_MAX_PARALLEL_PUSHES: usize = 2;

/// Android Vulkan storage-buffer tier inferred from `ro.build.version.sdk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AndroidSdkSsboTier {
    /// Legacy Android SDK (`< 35`, e.g. Android 13 SDK 33): `256 MiB` Vulkan SSBO ceiling.
    Legacy256MiB = 0,
    /// Unknown or non-Android peer where SDK level was not probed.
    Unknown = 1,
    /// Modern Android SDK (`>= 35`, e.g. Android 17 SDK 37): `2 GiB` Vulkan SSBO ceiling.
    Modern2GiB = 2,
}

impl AndroidSdkSsboTier {
    /// Classifies an optional Android API level into its Vulkan SSBO tier.
    #[must_use]
    pub const fn from_sdk_level(sdk_level: Option<u32>) -> Self {
        match sdk_level {
            Some(sdk) if sdk >= ANDROID_SDK_LARGE_SSBO_MIN => Self::Modern2GiB,
            Some(sdk) if sdk > 0 => Self::Legacy256MiB,
            _ => Self::Unknown,
        }
    }

    /// Returns the inferred Vulkan `maxStorageBufferRange` limit in bytes, or `None` when unknown.
    #[must_use]
    pub const fn inferred_ssbo_limit_bytes(self) -> Option<u64> {
        match self {
            Self::Modern2GiB => Some(VULKAN_SSBO_LIMIT_SDK37_BYTES),
            Self::Legacy256MiB => Some(VULKAN_SSBO_LIMIT_LEGACY_SDK_BYTES),
            Self::Unknown => None,
        }
    }
}

/// Maps an Android `ro.build.version.sdk` level to its expected Vulkan `maxStorageBufferRange` cap.
#[must_use]
pub const fn android_sdk_vulkan_ssbo_limit_bytes(sdk_level: Option<u32>) -> Option<u64> {
    AndroidSdkSsboTier::from_sdk_level(sdk_level).inferred_ssbo_limit_bytes()
}

/// Extracts the Linux USB root-hub bus identifier from an `adb devices -l` `usb:<port>` value
/// (e.g. `"4-1.3.4.3"` -> `Some("4")`, `"usb:2-2.2.1"` -> `Some("2")`).
#[must_use]
pub fn extract_usb_bus_from_port(usb_port: &str) -> Option<String> {
    const USB_PREFIX: &str = "usb:";
    let trimmed = usb_port.trim();
    let port = trimmed.strip_prefix(USB_PREFIX).unwrap_or(trimmed);
    let bus = port.split('-').next()?.trim();
    (!bus.is_empty() && bus.chars().all(|c| c.is_ascii_digit())).then(|| bus.to_owned())
}

/// Ranking input describing one candidate cluster node for head/stage priority ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FleetNodeRankInput {
    /// Original discovery index used as a stable deterministic tie-breaker.
    pub original_index: usize,
    /// Probed Android API level (`ro.build.version.sdk`), if available.
    pub android_sdk_level: Option<u32>,
    /// Realistic usable RAM budget in bytes.
    pub usable_ram_bytes: u64,
    /// Measured USB or LAN link speed in Mbps (`0` when unknown).
    pub link_mbps: u32,
    /// Whether an active `flm serve` process is already running on this device.
    pub active_flm_serve: bool,
}

impl FleetNodeRankInput {
    /// Compares two fleet nodes in descending priority order:
    /// 1. Idle devices before devices already running an active `flm serve`.
    /// 2. Higher Android SDK Vulkan SSBO tier (`SDK >= 35` `2 GiB` > unknown > `SDK < 35` `256 MiB`),
    ///    then higher raw Android SDK level.
    /// 3. When `sort_by_ram` is true (or SDK tiers differ), higher `usable_ram_bytes` then higher `link_mbps`.
    /// 4. Stable `original_index` tie-breaker.
    #[must_use]
    pub fn cmp_priority(&self, other: &Self, sort_by_ram: bool) -> Ordering {
        let idle_cmp = self.active_flm_serve.cmp(&other.active_flm_serve);
        if idle_cmp != Ordering::Equal {
            return idle_cmp;
        }
        let tier_a = AndroidSdkSsboTier::from_sdk_level(self.android_sdk_level);
        let tier_b = AndroidSdkSsboTier::from_sdk_level(other.android_sdk_level);
        let tier_cmp = tier_b.cmp(&tier_a);
        if tier_cmp != Ordering::Equal {
            return tier_cmp;
        }
        let sdk_cmp = other.android_sdk_level.cmp(&self.android_sdk_level);
        if sdk_cmp != Ordering::Equal {
            return sdk_cmp;
        }
        if sort_by_ram {
            let ram_cmp = other.usable_ram_bytes.cmp(&self.usable_ram_bytes);
            if ram_cmp != Ordering::Equal {
                return ram_cmp;
            }
            let bw_cmp = other.link_mbps.cmp(&self.link_mbps);
            if bw_cmp != Ordering::Equal {
                return bw_cmp;
            }
        }
        self.original_index.cmp(&other.original_index)
    }
}

/// Returns indices sorted in descending head/stage priority order.
///
/// Guarantees that SDK 37 (`2 GiB` Vulkan SSBO) idle phones are always placed ahead of SDK 33
/// (`256 MiB` SSBO) or busy phones, while preserving deterministic discovery order across equal peers.
#[must_use]
pub fn rank_fleet_node_indices(nodes: &[FleetNodeRankInput], sort_by_ram: bool) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..nodes.len()).collect();
    indices.sort_by(|&a, &b| match (nodes.get(a), nodes.get(b)) {
        (Some(na), Some(nb)) => na.cmp_priority(nb, sort_by_ram),
        _ => a.cmp(&b),
    });
    indices
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1_073_741_824;

    #[test]
    fn android_sdk_ssbo_tiers_and_usb_bus_parsing() {
        assert_eq!(
            android_sdk_vulkan_ssbo_limit_bytes(Some(37)),
            Some(VULKAN_SSBO_LIMIT_SDK37_BYTES)
        );
        assert_eq!(
            android_sdk_vulkan_ssbo_limit_bytes(Some(33)),
            Some(VULKAN_SSBO_LIMIT_LEGACY_SDK_BYTES)
        );
        assert_eq!(android_sdk_vulkan_ssbo_limit_bytes(None), None);
        assert_eq!(extract_usb_bus_from_port("4-1.3.4.3").as_deref(), Some("4"));
        assert_eq!(
            extract_usb_bus_from_port("usb:2-2.2.1").as_deref(),
            Some("2")
        );
        assert_eq!(extract_usb_bus_from_port("invalid"), None);
    }

    #[test]
    fn rank_fleet_prioritizes_idle_sdk37_over_sdk33_and_busy_peers() {
        let nodes = vec![
            FleetNodeRankInput {
                original_index: 0,
                android_sdk_level: Some(33),
                usable_ram_bytes: 7 * GIB,
                link_mbps: 10_000,
                active_flm_serve: false,
            },
            FleetNodeRankInput {
                original_index: 1,
                android_sdk_level: Some(37),
                usable_ram_bytes: 6 * GIB,
                link_mbps: 5_000,
                active_flm_serve: true,
            },
            FleetNodeRankInput {
                original_index: 2,
                android_sdk_level: Some(37),
                usable_ram_bytes: 6 * GIB,
                link_mbps: 5_000,
                active_flm_serve: false,
            },
            FleetNodeRankInput {
                original_index: 3,
                android_sdk_level: Some(37),
                usable_ram_bytes: 7 * GIB,
                link_mbps: 10_000,
                active_flm_serve: false,
            },
        ];

        // With `sort_by_ram = true`: idle SDK 37 7GiB (#3) -> idle SDK 37 6GiB (#2) -> idle SDK 33 (#0) -> busy SDK 37 (#1)
        assert_eq!(rank_fleet_node_indices(&nodes, true), vec![3, 2, 0, 1]);
        // With `sort_by_ram = false`: idle SDK 37s preserve relative order (#2, #3) ahead of SDK 33 (#0) and busy (#1).
        assert_eq!(rank_fleet_node_indices(&nodes, false), vec![2, 3, 0, 1]);
    }
}
