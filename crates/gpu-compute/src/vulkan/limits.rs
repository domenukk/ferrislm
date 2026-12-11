//! Device limits and memory introspection.

use ash::vk;

/// Information about a Vulkan memory heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryHeapInfo {
    /// The index of this heap in the physical device's memory properties.
    pub index: u32,
    /// The total capacity of this memory heap, in bytes.
    pub size: u64,
    /// Whether this heap resides directly in device-local memory (e.g. VRAM).
    pub is_device_local: bool,
    /// Whether this heap resides in multi-instance memory.
    pub is_multi_instance: bool,
}

impl MemoryHeapInfo {
    pub(crate) const fn from_vk(index: u32, heap: &vk::MemoryHeap) -> Self {
        Self {
            index,
            size: heap.size,
            is_device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            is_multi_instance: heap.flags.contains(vk::MemoryHeapFlags::MULTI_INSTANCE),
        }
    }
}

/// Information about a Vulkan memory type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryTypeInfo {
    /// The index of this memory type.
    pub index: u32,
    /// The index of the memory heap this type allocates from.
    pub heap_index: u32,
    /// Whether allocations from this memory type are located on the device.
    pub is_device_local: bool,
    /// Whether the host can map this memory.
    pub is_host_visible: bool,
    /// Whether host writes and device writes are automatically coherent.
    pub is_host_coherent: bool,
    /// Whether host accesses to this memory are cached by CPU caches.
    pub is_host_cached: bool,
}

impl MemoryTypeInfo {
    pub(crate) const fn from_vk(index: u32, ty: vk::MemoryType) -> Self {
        Self {
            index,
            heap_index: ty.heap_index,
            is_device_local: ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            is_host_visible: ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
            is_host_coherent: ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
            is_host_cached: ty
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_CACHED),
        }
    }
}

/// Budget and usage status for a single memory heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapBudget {
    /// Index of this memory heap.
    pub heap_index: u32,
    /// Estimated memory budget available to the application on this heap, in bytes.
    pub budget: u64,
    /// Memory currently allocated and in use by the application on this heap, in bytes.
    pub usage: u64,
    /// Whether this heap resides directly in device-local memory.
    pub is_device_local: bool,
}

impl HeapBudget {
    /// Available memory remaining in this heap (budget - usage, clamped to zero).
    #[must_use]
    pub const fn available(&self) -> u64 {
        self.budget.saturating_sub(self.usage)
    }
}

/// A snapshot report of device memory budget and usage from `VK_EXT_memory_budget`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudgetReport {
    /// Total budget across all device-local heaps, in bytes.
    pub total_device_memory: u64,
    /// Currently available memory across all device-local heaps (budget - usage), in bytes.
    pub available_device_memory: u64,
    /// Total memory usage across all device-local heaps, in bytes.
    pub total_device_usage: u64,
    /// Per-heap budget and usage breakdown.
    pub heaps: Vec<HeapBudget>,
    /// Whether the Vulkan physical device reported `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`.
    pub is_integrated: bool,
}

impl MemoryBudgetReport {
    /// Returns the total device-local memory budget, in bytes.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.total_device_memory
    }

    /// Returns the available device-local memory, in bytes.
    #[must_use]
    pub const fn available(&self) -> u64 {
        self.available_device_memory
    }

    /// Returns the total device-local memory usage, in bytes.
    #[must_use]
    pub const fn usage(&self) -> u64 {
        self.total_device_usage
    }

    /// Evaluates whether this `VK_EXT_memory_budget` report corresponds to an integrated AMD APU
    /// (`is_integrated && vram_total <= 4 GiB && gtt_total >= 8 GiB && gtt_total >= 4 * vram_total`),
    /// promoting the device to unified memory with `device_local_budget_bytes = gtt_total - gtt_used` (`L106.F.1`).
    #[must_use]
    pub fn evaluate_amd_apu_gtt_promotion(&self) -> AmdApuGttPromotion {
        let mut vram_total_bytes: u64 = 0;
        let mut vram_available_bytes: u64 = 0;
        let mut gtt_total_bytes: u64 = 0;
        let mut gtt_used_bytes: u64 = 0;

        for heap in &self.heaps {
            if heap.is_device_local {
                vram_total_bytes = vram_total_bytes.saturating_add(heap.budget);
                vram_available_bytes = vram_available_bytes.saturating_add(heap.available());
            } else {
                gtt_total_bytes = gtt_total_bytes.saturating_add(heap.budget);
                gtt_used_bytes = gtt_used_bytes.saturating_add(heap.usage);
            }
        }
        if vram_total_bytes == 0 {
            vram_total_bytes = self.total_device_memory;
            vram_available_bytes = self.available_device_memory;
        }
        evaluate_amd_apu_gtt_promotion_for_kind(
            self.is_integrated,
            vram_total_bytes,
            vram_available_bytes,
            gtt_total_bytes,
            gtt_used_bytes,
        )
    }
}

/// Maximum dedicated VRAM carveout (`4 GiB`) for AMD APU `GTT` unified promotion (`L106.F.1`).
pub const AMD_APU_MAX_CARVEOUT_VRAM_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Minimum `GTT` heap capacity (`8 GiB`) required for AMD APU `GTT` unified promotion (`L106.F.1`).
pub const AMD_APU_MIN_GTT_TOTAL_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Minimum `gtt_total / vram_total` ratio (`4`) required for AMD APU `GTT` unified promotion (`L106.F.1`).
pub const AMD_APU_MIN_GTT_TO_VRAM_RATIO: u64 = 4;

/// Default Linux DRM sysfs directory containing `renderD*/device/mem_info_gtt_{total,used}` (`L106.F.1`).
pub const DRM_SYSFS_CLASS_PATH: &str = "/sys/class/drm";

/// Result of evaluating AMD APU `GTT` heap promotion (`L106.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmdApuGttPromotion {
    /// Whether the device qualifies for promotion to `MemoryArchitecture::Unified`.
    pub promoted_to_unified: bool,
    /// Total dedicated VRAM carveout in bytes.
    pub vram_total_bytes: u64,
    /// Total GTT aperture/heap capacity in bytes.
    pub gtt_total_bytes: u64,
    /// Currently used GTT bytes.
    pub gtt_used_bytes: u64,
    /// Effective `device_local_budget_bytes` (`gtt_total - gtt_used` when promoted, else `vram_available`).
    pub device_local_budget_bytes: u64,
}

impl AmdApuGttPromotion {
    /// Reads `mem_info_vram_total`, `mem_info_vram_used`, `mem_info_gtt_total`, and `mem_info_gtt_used`
    /// from a Linux DRM device sysfs directory (e.g. `/sys/class/drm/renderD128/device`) (`L106.F.1`).
    ///
    /// Discrete `PCIe` BAR cards whose CPU-visible BAR (`mem_info_vis_vram_total`) is smaller than
    /// `mem_info_vram_total` (e.g. Radeon PRO W6400: 256 MiB BAR vs 3.98 GiB VRAM) are excluded.
    #[must_use]
    pub fn from_sysfs_drm_device_dir(device_dir: &std::path::Path) -> Option<Self> {
        let gtt_total = read_sysfs_u64(&device_dir.join("mem_info_gtt_total"))?;
        let gtt_used = read_optional_sysfs_u64(&device_dir.join("mem_info_gtt_used"));
        let vram_total = read_sysfs_u64(&device_dir.join("mem_info_vram_total"))?;
        let vram_used = read_optional_sysfs_u64(&device_dir.join("mem_info_vram_used"));
        let vram_avail = vram_total.saturating_sub(vram_used);
        let is_uma_visible = read_sysfs_u64(&device_dir.join("mem_info_vis_vram_total"))
            .is_none_or(|vis_vram| vis_vram >= vram_total);
        Some(evaluate_amd_apu_gtt_promotion_for_kind(
            is_uma_visible,
            vram_total,
            vram_avail,
            gtt_total,
            gtt_used,
        ))
    }
}

/// Evaluates whether an integrated/UMA Vulkan/Linux device qualifies as an AMD APU (`L106.F.1`).
///
/// Requires `is_integrated` (`DeviceKind::Integrated` / full UMA visibility) in addition to
/// `vram_total <= 4 GiB && gtt_total >= 8 GiB && gtt_total >= 4 * vram_total` so 4 GiB discrete
/// `PCIe` cards (such as Radeon PRO W6400) are never mis-promoted to unified memory.
#[must_use]
pub const fn evaluate_amd_apu_gtt_promotion_for_kind(
    is_integrated: bool,
    vram_total_bytes: u64,
    vram_available_bytes: u64,
    gtt_total_bytes: u64,
    gtt_used_bytes: u64,
) -> AmdApuGttPromotion {
    let is_apu = is_integrated
        && vram_total_bytes <= AMD_APU_MAX_CARVEOUT_VRAM_BYTES
        && gtt_total_bytes >= AMD_APU_MIN_GTT_TOTAL_BYTES
        && gtt_total_bytes >= vram_total_bytes.saturating_mul(AMD_APU_MIN_GTT_TO_VRAM_RATIO);
    let device_local_budget_bytes = if is_apu {
        gtt_total_bytes.saturating_sub(gtt_used_bytes)
    } else {
        vram_available_bytes
    };
    AmdApuGttPromotion {
        promoted_to_unified: is_apu,
        vram_total_bytes,
        gtt_total_bytes,
        gtt_used_bytes,
        device_local_budget_bytes,
    }
}

/// Evaluates whether an integrated AMD APU carveout + GTT configuration qualifies for unified promotion (`L106.F.1`).
#[must_use]
pub const fn evaluate_amd_apu_gtt_promotion(
    vram_total_bytes: u64,
    vram_available_bytes: u64,
    gtt_total_bytes: u64,
    gtt_used_bytes: u64,
) -> AmdApuGttPromotion {
    evaluate_amd_apu_gtt_promotion_for_kind(
        true,
        vram_total_bytes,
        vram_available_bytes,
        gtt_total_bytes,
        gtt_used_bytes,
    )
}

/// Scans `/sys/class/drm/renderD*/device` on Linux for AMD APU `mem_info_gtt_{total,used}` counters (`L106.F.1`).
#[must_use]
pub fn probe_linux_sysfs_amd_apu_gtt() -> Option<AmdApuGttPromotion> {
    probe_sysfs_amd_apu_gtt_in_dir(std::path::Path::new(DRM_SYSFS_CLASS_PATH))
}

/// Scans a custom DRM class directory (`renderD*/device`) for AMD APU `mem_info_gtt_{total,used}` counters (`L106.F.1`).
#[must_use]
pub fn probe_sysfs_amd_apu_gtt_in_dir(drm_dir: &std::path::Path) -> Option<AmdApuGttPromotion> {
    let entries = match std::fs::read_dir(drm_dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(path = %drm_dir.display(), error = %err, "Failed to read DRM sysfs directory");
            return None;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read DRM sysfs dir entry");
                continue;
            }
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if !name_str.starts_with("renderD") {
            continue;
        }
        let dev_dir = entry.path().join("device");
        if let Some(promo) = AmdApuGttPromotion::from_sysfs_drm_device_dir(&dev_dir) {
            return Some(promo);
        }
    }
    None
}

fn read_optional_sysfs_u64(path: &std::path::Path) -> u64 {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(err) => {
            tracing::debug!(path = %path.display(), error = %err, "Optional sysfs u64 counter unavailable");
            return 0;
        }
    };
    match content.trim().parse::<u64>() {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(path = %path.display(), error = %err, "Failed to parse optional sysfs u64 counter");
            0
        }
    }
}

fn read_sysfs_u64(path: &std::path::Path) -> Option<u64> {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(err) => {
            tracing::debug!(path = %path.display(), error = %err, "Failed to read sysfs u64 counter");
            return None;
        }
    };
    match content.trim().parse::<u64>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(path = %path.display(), error = %err, "Failed to parse sysfs u64 counter");
            None
        }
    }
}
