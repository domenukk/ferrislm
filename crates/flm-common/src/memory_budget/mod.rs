//! Single-planner memory budget types and derivation (`docs/design/memory_budget_and_hot_path.md` §1, Track L75.G.1).
//!
//! Produced exclusively by [`crate::policy::plan_with_config`].

use std::{
    fmt,
    hash::{Hash, Hasher},
};

pub use flm_config::{
    ByteSize, ConfigError, DEFAULT_EXPERT_CACHE_FRACTION, GIB_BYTES, KEY_EXPERT_CACHE_FRACTION,
    KEY_EXPERT_CACHE_MAX_BYTES, KEY_HOST_RESERVE_BYTES, KEY_IO_STAGING_BYTES,
    KEY_KV_CACHE_MAX_BYTES, KIB_BYTES, MIB_BYTES, MIN_HOST_RESERVE_BYTES, MemoryConfig,
    UnitFraction,
};
use serde::{Deserialize, Serialize};

use crate::{
    policy::{DEFAULT_IO_THREADS, DeviceProfile, MemoryArchitecture, MemoryPressure, ThermalState},
    spec::ModelSpec,
};

/// Numerator for default host reserve watermark (`3/16` of `MemTotal`).
pub const HOST_RESERVE_WATERMARK_NUMERATOR: u64 = 3;
/// Denominator shift for default host reserve watermark (`16 == 1 << 4`).
pub const HOST_RESERVE_WATERMARK_SHIFT: u32 = 4;
/// Maximum default KV cache budget on large unified-memory desktops (`8 GiB`).
pub const MAX_DERIVED_KV_CACHE_BYTES: u64 = 8 * GIB_BYTES;
/// Recovery window in milliseconds of sustained `MemoryPressure::Normal` before restoring baseline residency (`docs/design/memory_budget_and_hot_path.md` §1.3).
pub const PRESSURE_RECOVERY_MS: u64 = 5_000;
/// Memory at or above which a host is desktop-class for IO staging sizing (`32 GiB`; total RAM on discrete, usable pool on unified) (`L80.C.1`).
pub const DESKTOP_CLASS_MEMORY_THRESHOLD_BYTES: u64 = 32 * GIB_BYTES;
/// Usable unified pool at or above which a device is phone/tablet-class rather than low-RAM (`7 GiB`, i.e. an 8 GiB phone after OS reserve) (`L80.C.1`).
pub const PHONE_CLASS_POOL_THRESHOLD_BYTES: u64 = 7 * GIB_BYTES;
/// Default IO staging budget on desktop-class discrete-GPU hosts (`1 GiB`).
pub const IO_STAGING_DISCRETE_DESKTOP_BYTES: u64 = GIB_BYTES;
/// Default IO staging budget on sub-desktop discrete-GPU hosts (`256 MiB`).
pub const IO_STAGING_DISCRETE_DEFAULT_BYTES: u64 = 256 * MIB_BYTES;
/// Default IO staging budget on desktop-class unified-memory devices (`512 MiB`).
pub const IO_STAGING_UNIFIED_DESKTOP_BYTES: u64 = 512 * MIB_BYTES;
/// Default IO staging budget on phone/tablet-class unified-memory devices (`256 MiB`).
pub const IO_STAGING_UNIFIED_PHONE_BYTES: u64 = 256 * MIB_BYTES;
/// Default IO staging budget on low-RAM unified-memory devices below [`PHONE_CLASS_POOL_THRESHOLD_BYTES`] (`128 MiB`).
pub const IO_STAGING_UNIFIED_LOW_RAM_BYTES: u64 = 128 * MIB_BYTES;
/// Numerator of the share of the post-expert-cache discrete pool granted to the derived KV cache (`3/4`).
pub const DISCRETE_KV_CACHE_SHARE_NUMERATOR: u64 = 3;
/// Denominator shift of the discrete derived KV cache share (`4 == 1 << 2`).
pub const DISCRETE_KV_CACHE_SHARE_SHIFT: u32 = 2;
/// Default capacity for device-resident anchor ring slots (`2`) (`L153.B.1`).
pub const DEFAULT_ANCHOR_RING_CAPACITY: usize = 2;

/// Byte budget ceiling for a single engine subsystem (`docs/design/memory_budget_and_hot_path.md` §1.2).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct ByteBudget {
    /// Maximum bytes allocated to this subsystem.
    pub max: u64,
}

impl ByteBudget {
    /// Create a new [`ByteBudget`] with `max` bytes.
    #[must_use]
    pub const fn new(max: u64) -> Self {
        Self { max }
    }

    /// Return the maximum byte capacity.
    #[must_use]
    pub const fn as_bytes(self) -> u64 {
        self.max
    }

    /// Return the maximum byte capacity.
    #[must_use]
    pub const fn max_bytes(self) -> u64 {
        self.max
    }
}

impl From<u64> for ByteBudget {
    fn from(max: u64) -> Self {
        Self { max }
    }
}

impl From<ByteBudget> for u64 {
    fn from(budget: ByteBudget) -> Self {
        budget.max
    }
}

impl PartialEq<u64> for ByteBudget {
    fn eq(&self, other: &u64) -> bool {
        self.max == *other
    }
}

impl PartialOrd<u64> for ByteBudget {
    fn partial_cmp(&self, other: &u64) -> Option<std::cmp::Ordering> {
        self.max.partial_cmp(other)
    }
}

impl fmt::Display for ByteBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&ByteSize(self.max), f)
    }
}

/// Provenance tag recording how a [`MemoryBudget`] was determined (`docs/design/memory_budget_and_hot_path.md` §1.2).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BudgetSource {
    /// Automatically derived from the measured [`DeviceProfile`].
    Derived {
        /// Deterministic 64-bit hash of the measured [`DeviceProfile`].
        profile_hash: u64,
    },
    /// Explicitly configured via `[memory]` in `agent.toml`.
    Configured {
        /// Dotted configuration key that governed the budget.
        field: String,
    },
    /// Dynamically shrunk from an unpressured budget due to OS memory pressure.
    PressureShrunk {
        /// Unpressured expert cache byte budget prior to contraction.
        from: u64,
        /// Active OS [`MemoryPressure`] level.
        level: MemoryPressure,
    },
    /// Default derivation failed inside the infallible [`crate::policy::plan_with_config`] path; every subsystem budget is zero (`L80.C.1`).
    DerivationFailed {
        /// Rendered [`ConfigError`] that aborted [`derive_memory_budget`].
        reason: String,
    },
}

/// Type alias for [`BudgetSource`] (`L75.G.1`).
pub type MemoryBudgetSource = BudgetSource;

impl fmt::Display for BudgetSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Derived { profile_hash } => {
                write!(f, "Derived {{ profile_hash: 0x{profile_hash:016x} }}")
            }
            Self::Configured { field } => write!(f, "Configured {{ field: \"{field}\" }}"),
            Self::PressureShrunk { from, level } => {
                write!(f, "PressureShrunk {{ from: {from}, level: {level:?} }}")
            }
            Self::DerivationFailed { reason } => {
                write!(f, "DerivationFailed {{ reason: \"{reason}\" }}")
            }
        }
    }
}

/// Default prefill chunk size in tokens (`2048`) (`L80.D.10`).
pub const DEFAULT_PREFILL_CHUNK: usize = 2048;

/// Medium VRAM prefill chunk size in tokens (`1024`) (`L106.G.1`).
pub const PREFILL_CHUNK_MEDIUM_VRAM: usize = 1024;

/// Low VRAM prefill chunk size in tokens (`512`) (`L106.G.1`).
pub const PREFILL_CHUNK_LOW_VRAM: usize = 512;

/// Maximum `Class S` streaming prefill chunk size in tokens (`64`) (`L106.G.1`).
pub const PREFILL_CHUNK_CLASS_S_MAX: usize = 64;

/// Mid `Class S` streaming prefill chunk size in tokens (`32`) (`L106.G.1`).
pub const PREFILL_CHUNK_CLASS_S_MID: usize = 32;

/// Minimum `Class S` streaming prefill chunk size in tokens (`16`) (`L106.G.1`).
pub const PREFILL_CHUNK_CLASS_S_MIN: usize = 16;

/// Free VRAM headroom threshold for `2048`-token prefill chunks (`4 GiB`, `L106.G.1`).
pub const PREFILL_HEADROOM_HIGH_BYTES: u64 = 4 * GIB_BYTES;

/// Free VRAM headroom threshold for `1024`-token prefill chunks (`1536 MiB`, `L106.G.1`).
pub const PREFILL_HEADROOM_MEDIUM_BYTES: u64 = 1536 * MIB_BYTES;

/// Free VRAM headroom threshold for `64`-token `Class S` prefill chunks (`512 MiB`, `L106.G.1`).
pub const PREFILL_HEADROOM_CLASS_S_HIGH_BYTES: u64 = 512 * MIB_BYTES;

/// Free VRAM headroom threshold for `32`-token `Class S` prefill chunks (`256 MiB`, `L106.G.1`).
pub const PREFILL_HEADROOM_CLASS_S_MID_BYTES: u64 = 256 * MIB_BYTES;

/// Dynamically scale `prefill_chunk` (`2048` / `1024` / `512` or `16..=64` in `Class S`) from free VRAM headroom (`L106.G.1`).
#[must_use]
pub const fn scale_prefill_chunk_for_headroom(
    free_vram_headroom_bytes: u64,
    class_s_streaming: bool,
) -> usize {
    if class_s_streaming {
        if free_vram_headroom_bytes >= PREFILL_HEADROOM_CLASS_S_HIGH_BYTES {
            PREFILL_CHUNK_CLASS_S_MAX
        } else if free_vram_headroom_bytes >= PREFILL_HEADROOM_CLASS_S_MID_BYTES {
            PREFILL_CHUNK_CLASS_S_MID
        } else {
            PREFILL_CHUNK_CLASS_S_MIN
        }
    } else if free_vram_headroom_bytes >= PREFILL_HEADROOM_HIGH_BYTES {
        DEFAULT_PREFILL_CHUNK
    } else if free_vram_headroom_bytes >= PREFILL_HEADROOM_MEDIUM_BYTES {
        PREFILL_CHUNK_MEDIUM_VRAM
    } else {
        PREFILL_CHUNK_LOW_VRAM
    }
}

/// Complete per-purpose memory budget produced exclusively by [`crate::policy::plan_with_config`] (`docs/design/memory_budget_and_hot_path.md` §1.2).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemoryBudget {
    /// Maximum bytes for GPU-resident MoE expert bundles (`slots * BUNDLE_BYTES <= expert_cache.max`).
    pub expert_cache: ByteBudget,
    /// Maximum bytes for paged KV and recurrent state across sessions.
    pub kv_cache: ByteBudget,
    /// Maximum bytes for IO upload staging buffers.
    pub io_staging: ByteBudget,
    /// Host RAM reserved for the OS and application shell.
    pub host_reserve: ByteBudget,
    /// Maximum bytes for device-resident anchor ring recurrent state buffers (`L153.B.1`).
    pub anchor_ring_bytes: ByteBudget,
    /// Usable pool bytes (`min(device_local, host_available - host_reserve)` on unified, `device_local` on discrete).
    pub usable_pool_bytes: u64,
    /// Default or derived prefill chunk size in tokens (`L80.D.10`, `L106.G.1`).
    pub prefill_chunk: usize,
    /// Provenance of this budget (`Derived`, `Configured`, or `PressureShrunk`).
    pub source: BudgetSource,
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self {
            expert_cache: ByteBudget::new(0),
            kv_cache: ByteBudget::new(0),
            io_staging: ByteBudget::new(0),
            host_reserve: ByteBudget::new(0),
            anchor_ring_bytes: ByteBudget::new(0),
            usable_pool_bytes: 0,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            source: BudgetSource::Derived { profile_hash: 0 },
        }
    }
}

impl MemoryBudget {
    /// Default prefill chunk size in tokens (`2048`) (`L80.D.10`).
    pub const DEFAULT_PREFILL_CHUNK: usize = DEFAULT_PREFILL_CHUNK;

    /// Dynamically update `self.prefill_chunk` (`2048` / `1024` / `512` or `16..=64` in `Class S`)
    /// from `free_vram_headroom_bytes` (`L106.G.1`).
    pub const fn scale_prefill_chunk(
        &mut self,
        free_vram_headroom_bytes: u64,
        class_s_streaming: bool,
    ) -> usize {
        self.prefill_chunk =
            scale_prefill_chunk_for_headroom(free_vram_headroom_bytes, class_s_streaming);
        self.prefill_chunk
    }

    /// Builder returning `Self` with `prefill_chunk` dynamically scaled from `free_vram_headroom_bytes` (`L106.G.1`).
    #[must_use]
    pub const fn with_scaled_prefill_chunk(
        mut self,
        free_vram_headroom_bytes: u64,
        class_s_streaming: bool,
    ) -> Self {
        self.prefill_chunk =
            scale_prefill_chunk_for_headroom(free_vram_headroom_bytes, class_s_streaming);
        self
    }

    /// Computes the Metal wired residency limit after weight load (`L106.F.1`):
    /// `min(active_trunk_weights_bytes + slot_pool_bytes, recommendedMaxWorkingSetSize)`
    /// where `slot_pool_bytes == self.expert_cache.max`.
    #[must_use]
    pub const fn metal_wired_residency_limit_bytes(
        &self,
        active_trunk_weights_bytes: u64,
        recommended_max_working_set_size: u64,
    ) -> u64 {
        compute_metal_wired_residency_limit(
            active_trunk_weights_bytes,
            self.expert_cache.max,
            recommended_max_working_set_size,
        )
    }
}

/// Caps `profile.memory.device_local_budget_bytes` to `MTLDevice.recommendedMaxWorkingSetSize`
/// on Apple Silicon unified memory devices (`L106.F.1`).
pub fn cap_apple_silicon_device_local_budget(
    profile: &mut DeviceProfile,
    recommended_max_working_set_size: u64,
) -> u64 {
    let capped = gpu_compute::metal::cap_device_local_budget_with_working_set(
        profile.memory.device_local_budget_bytes,
        recommended_max_working_set_size,
    );
    profile.memory.device_local_budget_bytes = capped;
    if profile.memory.available_budget_bytes > 0 && capped > 0 {
        profile.memory.available_budget_bytes = profile.memory.available_budget_bytes.min(capped);
    }
    capped
}

/// Computes the Apple Silicon Metal wired residency limit after weight load (`L106.F.1`):
/// `min(active_trunk_weights_bytes + slot_pool_bytes, recommendedMaxWorkingSetSize)`.
#[must_use]
pub const fn compute_metal_wired_residency_limit(
    active_trunk_weights_bytes: u64,
    slot_pool_bytes: u64,
    recommended_max_working_set_size: u64,
) -> u64 {
    gpu_compute::metal::clamp_wired_residency_to_working_set(
        active_trunk_weights_bytes.saturating_add(slot_pool_bytes),
        recommended_max_working_set_size,
    )
}

/// Maximum dedicated VRAM carveout (`4 GiB`) for AMD APU `GTT` unified promotion (`L106.F.1`).
pub const AMD_APU_MAX_CARVEOUT_VRAM_BYTES: u64 = 4 * GIB_BYTES;

/// Minimum `GTT` total capacity (`8 GiB`) required for AMD APU `GTT` unified promotion (`L106.F.1`).
pub const AMD_APU_MIN_GTT_TOTAL_BYTES: u64 = 8 * GIB_BYTES;

/// Minimum `gtt_total / vram_total` ratio (`4`) required for AMD APU `GTT` unified promotion (`L106.F.1`).
pub const AMD_APU_MIN_GTT_TO_VRAM_RATIO: u64 = 4;

/// Evaluates AMD APU `GTT` unified memory promotion (`L106.F.1`) with an explicit integrated-GPU gate.
///
/// Discrete `PCIe` GPUs (`is_integrated_gpu == false`, e.g. 4 GiB Radeon PRO W6400 with 125 GiB GTT)
/// are never promoted to `MemoryArchitecture::Unified`.
pub fn promote_amd_apu_gtt_profile_for_device(
    profile: &mut DeviceProfile,
    is_integrated_gpu: bool,
    vram_total_bytes: u64,
    gtt_total_bytes: u64,
    gtt_used_bytes: u64,
) -> bool {
    let is_amd_apu = is_integrated_gpu
        && vram_total_bytes <= AMD_APU_MAX_CARVEOUT_VRAM_BYTES
        && gtt_total_bytes >= AMD_APU_MIN_GTT_TOTAL_BYTES
        && gtt_total_bytes >= vram_total_bytes.saturating_mul(AMD_APU_MIN_GTT_TO_VRAM_RATIO);
    if is_amd_apu {
        let gtt_available = gtt_total_bytes.saturating_sub(gtt_used_bytes);
        profile.memory.architecture = MemoryArchitecture::Unified;
        profile.memory.device_local_budget_bytes = gtt_available;
        profile.memory.total_ram_bytes = profile.memory.total_ram_bytes.max(gtt_total_bytes);
        let reserve = default_host_reserve_bytes(profile.memory.total_ram_bytes);
        profile.memory.available_budget_bytes = profile
            .memory
            .available_budget_bytes
            .max(gtt_available.saturating_add(reserve));
    }
    is_amd_apu
}

/// Evaluates AMD APU `GTT` unified memory promotion (`L106.F.1`) for an integrated APU device.
///
/// Checks `vram_total <= 4 GiB && gtt_total >= 8 GiB && gtt_total >= 4 * vram_total`
/// and promotes `profile` to `MemoryArchitecture::Unified` with `device_local_budget_bytes = gtt_total - gtt_used`.
pub fn promote_amd_apu_gtt_profile(
    profile: &mut DeviceProfile,
    vram_total_bytes: u64,
    gtt_total_bytes: u64,
    gtt_used_bytes: u64,
) -> bool {
    promote_amd_apu_gtt_profile_for_device(
        profile,
        true,
        vram_total_bytes,
        gtt_total_bytes,
        gtt_used_bytes,
    )
}

/// Builds a [`DeviceProfile`] fixture for an AMD APU (`vram_total_bytes`, `gtt_total_bytes`, `gtt_used_bytes`)
/// and applies `GTT` unified promotion (`L106.F.1`).
#[must_use]
pub fn apply_amd_apu_gtt_fixture(
    vram_total_bytes: u64,
    gtt_total_bytes: u64,
    gtt_used_bytes: u64,
) -> DeviceProfile {
    let mut profile = DeviceProfile {
        memory: crate::policy::MemoryProfile {
            total_ram_bytes: gtt_total_bytes,
            available_budget_bytes: gtt_total_bytes.saturating_sub(gtt_used_bytes),
            device_local_budget_bytes: vram_total_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        storage: crate::policy::StorageProfile::default(),
        compute: crate::policy::ComputeProfile::default(),
        limits: crate::policy::DeviceLimits::default(),
        thermal: crate::policy::ThermalProfile::default(),
    };
    let _promoted = promote_amd_apu_gtt_profile(
        &mut profile,
        vram_total_bytes,
        gtt_total_bytes,
        gtt_used_bytes,
    );
    profile
}

/// Compute default host RAM safety watermark (`3/16` of `total_ram_bytes`, minimum `256 MiB`).
#[must_use]
pub const fn default_host_reserve_bytes(total_ram_bytes: u64) -> u64 {
    let proportional = total_ram_bytes.saturating_mul(HOST_RESERVE_WATERMARK_NUMERATOR)
        >> HOST_RESERVE_WATERMARK_SHIFT;
    if proportional > MIN_HOST_RESERVE_BYTES {
        proportional
    } else {
        MIN_HOST_RESERVE_BYTES
    }
}

/// Whether this build targets a platform whose OS kills a process that exceeds its memory budget
/// (iOS Jetsam, Android low-memory killer) instead of paging it out.
pub const OS_MEMORY_KILLER_PLATFORM: bool = cfg!(any(target_os = "ios", target_os = "android"));

/// Minimum memory left unplanned on [`OS_MEMORY_KILLER_PLATFORM`]s.
///
/// Equal to [`LIVE_UMA_HEADROOM_BYTES`], which the mount plan already withholds from live
/// budgets, so the expert slot pool sized from the live budget never claims memory the mount plan
/// counts as reserved.
pub const MOBILE_UNPLANNED_HEADROOM_FLOOR_BYTES: u64 = LIVE_UMA_HEADROOM_BYTES;

/// Right shift giving the proportional unplanned headroom (`available / 8`).
pub const MOBILE_UNPLANNED_HEADROOM_SHIFT: u32 = 3;

/// Memory kept out of the expert-cache and context plans on a platform that kills over-budget
/// processes: `max(available / 8, 512 MiB)`.
///
/// Mount planning fills the reported budget almost completely, while Metal/Vulkan driver
/// objects, pipeline compilation, transient prefill scratch and the app's own heap are not in
/// the plan. On an iPhone 16 Pro a plan at 99.3 % of the reported budget failed every GPU
/// allocation of the first prefill (all-zero logits) and ended in a Jetsam kill, while the same
/// build ran correctly with about 360 MiB left unplanned.
#[must_use]
pub const fn mobile_unplanned_headroom_bytes(available_bytes: u64) -> u64 {
    let proportional = available_bytes >> MOBILE_UNPLANNED_HEADROOM_SHIFT;
    if proportional > MOBILE_UNPLANNED_HEADROOM_FLOOR_BYTES {
        proportional
    } else {
        MOBILE_UNPLANNED_HEADROOM_FLOOR_BYTES
    }
}

/// Budget the planners may fill out of `available_bytes`.
///
/// Desktops and servers page under pressure and plan everything; when `memory_killer_platform`
/// (pass [`OS_MEMORY_KILLER_PLATFORM`]) [`mobile_unplanned_headroom_bytes`] stays unplanned.
#[must_use]
pub const fn plannable_memory_bytes(available_bytes: u64, memory_killer_platform: bool) -> u64 {
    if memory_killer_platform {
        available_bytes.saturating_sub(mobile_unplanned_headroom_bytes(available_bytes))
    } else {
        available_bytes
    }
}

/// Memory an Android live budget withholds.
///
/// That is the safety watermark ([`default_host_reserve_bytes`] of the device RAM), at most a
/// quarter of `available_bytes`, never below [`LIVE_UMA_HEADROOM_BYTES`].
///
/// Android keeps the watermark out of every committed allocation (`docs/android.md` §1.3.3): the
/// page cache that holds mapped weights, the runtime heap and the app itself live in it, and
/// committing raw `MemAvailable` ends in a low-memory or `MemoryLimiter:AnonSwap` kill.
#[must_use]
pub const fn android_live_headroom_bytes(available_bytes: u64, total_ram_bytes: u64) -> u64 {
    let watermark = default_host_reserve_bytes(total_ram_bytes);
    let quarter = available_bytes >> 2;
    let capped = if watermark < quarter {
        watermark
    } else {
        quarter
    };
    if capped > LIVE_UMA_HEADROOM_BYTES {
        capped
    } else {
        LIVE_UMA_HEADROOM_BYTES
    }
}

/// Memory withheld from a live (OS-reported) budget on this build: the Android safety watermark
/// ([`android_live_headroom_bytes`]) on Android, [`LIVE_UMA_HEADROOM_BYTES`] elsewhere.
#[must_use]
pub const fn live_headroom_bytes(available_bytes: u64, total_ram_bytes: u64) -> u64 {
    if cfg!(target_os = "android") {
        android_live_headroom_bytes(available_bytes, total_ram_bytes)
    } else {
        LIVE_UMA_HEADROOM_BYTES
    }
}

/// Numerator of the share of physical RAM (`9/16`) an iOS app's `phys_footprint` may reach.
pub const IOS_SYSTEM_SAFE_FOOTPRINT_NUMERATOR: u64 = 9;

/// Right shift giving the denominator (`16`) of [`IOS_SYSTEM_SAFE_FOOTPRINT_NUMERATOR`].
pub const IOS_SYSTEM_SAFE_FOOTPRINT_SHIFT: u32 = 4;

/// Memory an iOS app can still commit without starving the rest of the system.
///
/// `os_proc_available_memory()` reports the per-process Jetsam limit, which the
/// `increased-memory-limit` entitlement raises above what the system can actually supply. On an
/// 8 GiB iPhone 16 Pro, a footprint of 5.18 GB (60 % of RAM) made Jetsam kill system daemons for
/// compressor thrashing, and 5.32 GB (62 %) killed the app for `vm-pageshortage` with half of its
/// Jetsam headroom unused. The footprint therefore stays under 9/16 of physical RAM, and the result
/// is the smaller of that remainder and `jetsam_available_bytes`.
#[must_use]
pub const fn ios_system_safe_available_bytes(
    jetsam_available_bytes: u64,
    total_ram_bytes: u64,
    phys_footprint_bytes: u64,
) -> u64 {
    let ceiling = (total_ram_bytes >> IOS_SYSTEM_SAFE_FOOTPRINT_SHIFT)
        .saturating_mul(IOS_SYSTEM_SAFE_FOOTPRINT_NUMERATOR);
    let system_remainder = ceiling.saturating_sub(phys_footprint_bytes);
    if system_remainder < jetsam_available_bytes {
        system_remainder
    } else {
        jetsam_available_bytes
    }
}

/// Budget the expert slot pool may fill out of a live `available_bytes` reading.
///
/// Android withholds its safety watermark ([`android_live_headroom_bytes`]); other platforms
/// follow [`plannable_memory_bytes`].
#[must_use]
pub const fn plannable_live_memory_bytes(available_bytes: u64, total_ram_bytes: u64) -> u64 {
    if cfg!(target_os = "android") {
        available_bytes.saturating_sub(android_live_headroom_bytes(
            available_bytes,
            total_ram_bytes,
        ))
    } else {
        plannable_memory_bytes(available_bytes, OS_MEMORY_KILLER_PLATFORM)
    }
}

/// Derive I/O worker thread count from `DeviceProfile` (`io_threads = clamp(storage.parallelism, 1, cores / 2)`).
#[must_use]
pub fn derive_io_threads(profile: &DeviceProfile) -> usize {
    match profile.thermal.state {
        ThermalState::Critical => 1,
        ThermalState::Throttled => 2,
        ThermalState::Nominal => {
            let max_from_cores = (profile.compute.cores >> 1).max(1);
            let target = if profile.storage.parallelism > 0 {
                profile.storage.parallelism
            } else {
                DEFAULT_IO_THREADS
            };
            target.clamp(1, max_from_cores)
        }
    }
}

/// Compute a deterministic 64-bit hash of the memory, storage, and compute profile.
#[must_use]
pub fn compute_profile_hash(profile: &DeviceProfile) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    profile.memory.hash(&mut hasher);
    profile.storage.hash(&mut hasher);
    profile.compute.hash(&mut hasher);
    profile.limits.hash(&mut hasher);
    hasher.finish()
}

/// Derive and validate [`MemoryBudget`] from `profile`, `model`, and `config` (`docs/design/memory_budget_and_hot_path.md` §1.1–§1.4).
fn resolve_usable_pool_bytes(
    profile: &DeviceProfile,
    config: &MemoryConfig,
    host_reserve_bytes: u64,
    max_total_cap: Option<u64>,
) -> u64 {
    let raw_dev_local = profile.memory.effective_device_local_budget_bytes();
    let dev_local = match gpu_compute::metal::simulated_metal_recommended_max_working_set_size() {
        Some(rec_max) if profile.memory.architecture == MemoryArchitecture::Unified => {
            gpu_compute::metal::cap_device_local_budget_with_working_set(raw_dev_local, rec_max)
        }
        _ => raw_dev_local,
    };
    if let Some(breakdown) = profile.memory.reclaimable_breakdown {
        let mode = config.effective_mode();
        breakdown.compute_usable_pool(mode, host_reserve_bytes, max_total_cap)
    } else if config.mode.is_some() || config.max_total_bytes.is_some() {
        let breakdown =
            crate::sys_mem::ReclaimableMemoryBreakdown::from_memory_profile(&profile.memory);
        let mode = config.effective_mode();
        breakdown.compute_usable_pool(mode, host_reserve_bytes, max_total_cap)
    } else {
        match profile.memory.architecture {
            MemoryArchitecture::Unified => {
                if profile.memory.device_local_budget_bytes > 0
                    || config.host_reserve_bytes.is_some()
                    || gpu_compute::metal::simulated_metal_recommended_max_working_set_size()
                        .is_some()
                {
                    let host_after_reserve = profile
                        .memory
                        .available_budget_bytes
                        .saturating_sub(host_reserve_bytes);
                    let single_heap_cap =
                        profile.limits.max_storage_buffer_range.max(4 * GIB_BYTES);
                    if dev_local <= single_heap_cap && host_after_reserve > single_heap_cap {
                        host_after_reserve
                    } else {
                        dev_local.min(host_after_reserve)
                    }
                } else {
                    profile.memory.available_budget_bytes
                }
            }
            MemoryArchitecture::Discrete => dev_local,
        }
    }
}

fn resolve_io_staging_bytes(
    profile: &DeviceProfile,
    config: &MemoryConfig,
    usable_pool_bytes: u64,
    host_reserve_bytes: u64,
    max_total_cap: Option<u64>,
) -> Result<u64, ConfigError> {
    let staging_ceiling = match profile.memory.architecture {
        MemoryArchitecture::Unified => usable_pool_bytes,
        MemoryArchitecture::Discrete => profile
            .memory
            .total_ram_bytes
            .max(profile.memory.available_budget_bytes)
            .saturating_sub(host_reserve_bytes)
            .max(usable_pool_bytes),
    };
    if let Some(req) = config.io_staging_bytes {
        let req_bytes = req.as_bytes();
        if req_bytes > staging_ceiling {
            return Err(ConfigError::MemoryBudgetExceedsDevice {
                field: KEY_IO_STAGING_BYTES.to_owned(),
                requested: req_bytes,
                available: staging_ceiling,
            });
        }
        Ok(req_bytes)
    } else {
        let base_staging = match profile.memory.architecture {
            MemoryArchitecture::Discrete => {
                if profile.memory.total_ram_bytes >= DESKTOP_CLASS_MEMORY_THRESHOLD_BYTES {
                    IO_STAGING_DISCRETE_DESKTOP_BYTES
                } else {
                    IO_STAGING_DISCRETE_DEFAULT_BYTES
                }
            }
            MemoryArchitecture::Unified => {
                if usable_pool_bytes >= DESKTOP_CLASS_MEMORY_THRESHOLD_BYTES {
                    IO_STAGING_UNIFIED_DESKTOP_BYTES
                } else if usable_pool_bytes >= PHONE_CLASS_POOL_THRESHOLD_BYTES {
                    IO_STAGING_UNIFIED_PHONE_BYTES
                } else {
                    IO_STAGING_UNIFIED_LOW_RAM_BYTES
                }
            }
        };
        Ok(if let Some(cap) = max_total_cap {
            base_staging.min(cap >> 3)
        } else {
            base_staging
        })
    }
}

fn resolve_kv_cache_bytes(
    profile: &DeviceProfile,
    config: &MemoryConfig,
    usable_pool_bytes: u64,
    unpressured_expert_bytes: u64,
    io_staging_bytes: u64,
    max_total_cap: Option<u64>,
) -> Result<u64, ConfigError> {
    if let Some(req) = config.kv_cache_max_bytes {
        let req_bytes = req.as_bytes();
        if req_bytes > usable_pool_bytes {
            return Err(ConfigError::MemoryBudgetExceedsDevice {
                field: KEY_KV_CACHE_MAX_BYTES.to_owned(),
                requested: req_bytes,
                available: usable_pool_bytes,
            });
        }
        if config.expert_cache_max_bytes.is_some()
            && unpressured_expert_bytes.saturating_add(req_bytes) > usable_pool_bytes
        {
            return Err(ConfigError::MemoryBudgetExceedsDevice {
                field: KEY_KV_CACHE_MAX_BYTES.to_owned(),
                requested: unpressured_expert_bytes.saturating_add(req_bytes),
                available: usable_pool_bytes,
            });
        }
        Ok(req_bytes)
    } else {
        Ok(match profile.memory.architecture {
            MemoryArchitecture::Unified => usable_pool_bytes
                .saturating_sub(unpressured_expert_bytes)
                .saturating_sub(io_staging_bytes)
                .min(MAX_DERIVED_KV_CACHE_BYTES),
            MemoryArchitecture::Discrete => {
                let raw_kv = (usable_pool_bytes
                    .saturating_sub(unpressured_expert_bytes)
                    .saturating_mul(DISCRETE_KV_CACHE_SHARE_NUMERATOR)
                    >> DISCRETE_KV_CACHE_SHARE_SHIFT)
                    .min(MAX_DERIVED_KV_CACHE_BYTES);
                if max_total_cap.is_some() {
                    raw_kv.min(
                        usable_pool_bytes
                            .saturating_sub(unpressured_expert_bytes)
                            .saturating_sub(io_staging_bytes),
                    )
                } else {
                    raw_kv
                }
            }
        })
    }
}

fn resolve_budget_source(
    profile: &DeviceProfile,
    config: &MemoryConfig,
    unpressured_expert_bytes: u64,
) -> BudgetSource {
    if profile.memory.pressure != MemoryPressure::Normal {
        BudgetSource::PressureShrunk {
            from: unpressured_expert_bytes,
            level: profile.memory.pressure,
        }
    } else if config.expert_cache_max_bytes.is_some() {
        BudgetSource::Configured {
            field: KEY_EXPERT_CACHE_MAX_BYTES.to_owned(),
        }
    } else if config.expert_cache_fraction.is_some() {
        BudgetSource::Configured {
            field: KEY_EXPERT_CACHE_FRACTION.to_owned(),
        }
    } else if config.kv_cache_max_bytes.is_some() {
        BudgetSource::Configured {
            field: KEY_KV_CACHE_MAX_BYTES.to_owned(),
        }
    } else if config.host_reserve_bytes.is_some() {
        BudgetSource::Configured {
            field: KEY_HOST_RESERVE_BYTES.to_owned(),
        }
    } else if config.io_staging_bytes.is_some() {
        BudgetSource::Configured {
            field: KEY_IO_STAGING_BYTES.to_owned(),
        }
    } else {
        BudgetSource::Derived {
            profile_hash: compute_profile_hash(profile),
        }
    }
}

fn resolve_host_reserve_bytes(
    profile: &DeviceProfile,
    config: &MemoryConfig,
) -> Result<u64, ConfigError> {
    let host_ceiling = profile
        .memory
        .total_ram_bytes
        .max(profile.memory.available_budget_bytes);
    if let Some(req) = config.host_reserve_bytes {
        let req_bytes = req.as_bytes();
        let validation_ceiling = if profile.memory.reclaimable_breakdown.is_some()
            || config.mode.is_some()
            || config.max_total_bytes.is_some()
        {
            host_ceiling
        } else {
            host_ceiling.min(
                profile
                    .memory
                    .available_budget_bytes
                    .max(profile.memory.total_ram_bytes),
            )
        };
        if req_bytes > validation_ceiling {
            return Err(ConfigError::MemoryBudgetExceedsDevice {
                field: KEY_HOST_RESERVE_BYTES.to_owned(),
                requested: req_bytes,
                available: validation_ceiling,
            });
        }
        Ok(req_bytes)
    } else {
        Ok(default_host_reserve_bytes(profile.memory.total_ram_bytes))
    }
}

/// # Errors
/// Returns [`ConfigError::MemoryBudgetExceedsDevice`] if any configured `[memory]` field exceeds
/// the measured device or host capacity (never silently clamps).
pub fn derive_memory_budget(
    profile: &DeviceProfile,
    model: &ModelSpec,
    config: &MemoryConfig,
) -> Result<MemoryBudget, ConfigError> {
    config.validate()?;

    let host_reserve_bytes = resolve_host_reserve_bytes(profile, config)?;
    let max_total_cap = config.max_total_bytes.map(ByteSize::as_bytes);
    let usable_pool_bytes =
        resolve_usable_pool_bytes(profile, config, host_reserve_bytes, max_total_cap);
    let io_staging_bytes = resolve_io_staging_bytes(
        profile,
        config,
        usable_pool_bytes,
        host_reserve_bytes,
        max_total_cap,
    )?;

    let fraction = config.effective_expert_cache_fraction();
    let pool_after_staging = if max_total_cap.is_some() {
        usable_pool_bytes.saturating_sub(io_staging_bytes)
    } else {
        usable_pool_bytes
    };
    let unpressured_expert_bytes = if let Some(req) = config.expert_cache_max_bytes {
        let req_bytes = req.as_bytes();
        if req_bytes > usable_pool_bytes {
            return Err(ConfigError::MemoryBudgetExceedsDevice {
                field: KEY_EXPERT_CACHE_MAX_BYTES.to_owned(),
                requested: req_bytes,
                available: usable_pool_bytes,
            });
        }
        req_bytes.min(pool_after_staging)
    } else {
        fraction.scale_bytes(pool_after_staging)
    };

    let kv_cache_bytes = resolve_kv_cache_bytes(
        profile,
        config,
        usable_pool_bytes,
        unpressured_expert_bytes,
        io_staging_bytes,
        max_total_cap,
    )?;

    let min_slots_bytes = crate::policy::compute_feasibility_floor(
        model,
        &crate::policy::SessionShape::from_memory_config(config),
        DEFAULT_IO_THREADS,
    )
    .min_slots_bytes;
    let expert_cache_bytes = match profile.memory.pressure {
        MemoryPressure::Normal => unpressured_expert_bytes,
        MemoryPressure::Moderate => (unpressured_expert_bytes >> 1).max(min_slots_bytes),
        MemoryPressure::Critical => min_slots_bytes.min(unpressured_expert_bytes),
    };

    let source = resolve_budget_source(profile, config, unpressured_expert_bytes);

    let total_routed_bytes =
        (model.total_routed_experts() as u64).saturating_mul(model.expert_bundle_bytes() as u64);
    let class_s_streaming = !model.is_dense() && total_routed_bytes > usable_pool_bytes;
    let prefill_chunk = if class_s_streaming {
        scale_prefill_chunk_for_headroom(kv_cache_bytes, true)
    } else {
        match profile.memory.pressure {
            MemoryPressure::Normal => scale_prefill_chunk_for_headroom(usable_pool_bytes, false),
            MemoryPressure::Moderate | MemoryPressure::Critical => {
                scale_prefill_chunk_for_headroom(kv_cache_bytes, false)
            }
        }
    };

    let anchor_ring_bytes =
        (DEFAULT_ANCHOR_RING_CAPACITY as u64).saturating_mul(model.recurrent_state_bytes() as u64);

    Ok(MemoryBudget {
        expert_cache: ByteBudget::new(expert_cache_bytes),
        kv_cache: ByteBudget::new(kv_cache_bytes),
        io_staging: ByteBudget::new(io_staging_bytes),
        host_reserve: ByteBudget::new(host_reserve_bytes),
        anchor_ring_bytes: ByteBudget::new(anchor_ring_bytes),
        usable_pool_bytes,
        prefill_chunk,
        source,
    })
}

/// Message logged when the default derivation fails inside the infallible [`crate::policy::plan_with_config`] path (`L80.C.1`).
pub const DEFAULT_BUDGET_DERIVATION_FAILED_MSG: &str =
    "default MemoryBudget derivation failed; returning zero budget tagged DerivationFailed";

/// Derive the default [`MemoryBudget`] without explicit byte overrides (infallible).
///
/// `L80.C.1`: the sole caller is [`crate::policy::plan_with_config`], whose signature cannot return an error
/// yet. If [`derive_memory_budget`] fails even with [`MemoryConfig::default`] (no override can
/// exceed the device, so this indicates a broken [`DeviceProfile`]), this does **not** hide it: it
/// logs at `error` level and returns an all-zero budget whose [`MemoryBudget::source`] is
/// [`BudgetSource::DerivationFailed`], which `flm inspect --plan` prints verbatim.
#[must_use]
pub fn derive_default_memory_budget(profile: &DeviceProfile, model: &ModelSpec) -> MemoryBudget {
    match derive_memory_budget(profile, model, &MemoryConfig::default()) {
        Ok(budget) => budget,
        Err(err) => {
            tracing::error!(error = %err, "{DEFAULT_BUDGET_DERIVATION_FAILED_MSG}");
            MemoryBudget {
                expert_cache: ByteBudget::new(0),
                kv_cache: ByteBudget::new(0),
                io_staging: ByteBudget::new(0),
                host_reserve: ByteBudget::new(default_host_reserve_bytes(
                    profile.memory.total_ram_bytes,
                )),
                anchor_ring_bytes: ByteBudget::new(0),
                usable_pool_bytes: profile.memory.effective_device_local_budget_bytes(),
                prefill_chunk: DEFAULT_PREFILL_CHUNK,
                source: BudgetSource::DerivationFailed {
                    reason: err.to_string(),
                },
            }
        }
    }
}

/// Memory budget error types (`L80.C.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MemoryBudgetError {
    /// Configured or requested sessions do not fit within the memory budget.
    #[error("configured sessions do not fit within the memory budget")]
    SessionsDoNotFit,
}

/// Validate whether the given session shape and model spec fit within the memory budget (`L80.C.5`).
///
/// # Errors
/// Returns [`MemoryBudgetError::SessionsDoNotFit`] if the required KV and recurrent state bytes
/// exceed the derived KV cache budget.
pub fn check_session_budget(
    spec: &ModelSpec,
    profile: &DeviceProfile,
    config: &MemoryConfig,
    shape: &crate::policy::SessionShape,
) -> Result<(), MemoryBudgetError> {
    let budget = derive_memory_budget(profile, spec, config)
        .map_err(|_err| MemoryBudgetError::SessionsDoNotFit)?;
    let per_session_bytes = spec.session_state_bytes(shape.max_context_tokens) as u64;
    let required_bytes = (shape.active_sessions as u64).saturating_mul(per_session_bytes);
    if required_bytes > budget.kv_cache.max {
        return Err(MemoryBudgetError::SessionsDoNotFit);
    }
    Ok(())
}

mod memory_budget_fit;
/// Closed-form residency and low-RAM streaming planner for `strata` Latent Sparse MoE packs (`L189.A`).
pub mod strata_fit;
pub use memory_budget_fit::*;
pub use strata_fit::{
    ResolvedStrataResidency, STRATA_DOUBLE_BUFFER_SLOTS, STRATA_GPU_VRAM_RESERVE_BYTES,
    STRATA_LM_HEAD_STREAM_CHUNK_BYTES, STRATA_LOWRAM_DEFAULT_CONTEXT_LEN,
    STRATA_MOBILE_TARGET_VMRSS_CAP_BYTES, STRATA_PLE_CACHE_LOWRAM_BYTES,
    STRATA_PLE_CACHE_RESIDENT_BYTES, STRATA_RESIDENT_DEFAULT_CONTEXT_LEN,
    STRATA_RESIDENT_HEADROOM_BYTES, STRATA_RUNTIME_WORKSPACE_BYTES, StrataDuChoice, StrataFitPlan,
    StrataPackSizing, StrataResidencyMode,
};
