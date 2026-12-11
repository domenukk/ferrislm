//! Startup `MemAvailable` dip stabilization and post-preload `prefetch_depth` sizing (`L183.C`).

use serde::{Deserialize, Serialize};

use crate::memory_budget::default_host_reserve_bytes;

/// Startup transient dip trigger numerator (`3/4` = `75%`, `L183.C`).
///
/// If post-trunk live `MemAvailable` covers less than this share of the pre-trunk planned usable
/// budget, startup dip stabilization reclaims clean trunk page cache and re-samples before sizing
/// the `SlotPool`.
pub const STARTUP_DIP_TRIGGER_NUM: u64 = 3;

/// Startup transient dip trigger denominator (`3/4` = `75%`, `L183.C`).
pub const STARTUP_DIP_TRIGGER_DEN: u64 = 4;

/// Conservative numerator (`1/4` = `25%`) of clean reclaimable file cache credited on startup dip (`L183.C`).
///
/// Applies to `(Cached - Shmem) + SReclaimable` only while process `VmSwap == 0`.
pub const RECLAIMABLE_CACHE_DIP_CREDIT_NUM: u64 = 1;

/// Conservative denominator (`1/4` = `25%`) of clean reclaimable file page cache credited on dip (`L183.C`).
pub const RECLAIMABLE_CACHE_DIP_CREDIT_DEN: u64 = 4;

/// Minimum clean reclaimable file page cache (`256 MiB`) required before granting dip credit (`L183.C`).
pub const MIN_RECLAIMABLE_CACHE_FOR_DIP_CREDIT_BYTES: u64 = 256 * 1024 * 1024;

/// Strongly-typed startup host memory counters for transient `MemAvailable` dip stabilization (`L183.C`).
///
/// Distinguishes a transient post-trunk dip (high clean reclaimable page cache, `VmSwap == 0`)
/// from sustained memory pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LiveMemoryDipInput {
    /// Initial instantaneous `MemAvailable` reading in bytes.
    pub instant_avail_bytes: u64,
    /// Peak `MemAvailable` observed across bounded post-`DontNeed` resamples in bytes.
    pub resampled_peak_avail_bytes: u64,
    /// Clean reclaimable file page cache bytes (`(Cached - Shmem) + SReclaimable`).
    pub reclaimable_file_cache_bytes: u64,
    /// Total physical RAM (`MemTotal`) in bytes.
    pub total_ram_bytes: u64,
    /// Process anonymous and GPU footprint already committed in bytes (`RssAnon + gpu_allocated`).
    pub committed_process_bytes: u64,
    /// Process swap usage (`VmSwap`) in bytes; any non-zero value disables dip credit.
    pub process_vm_swap_bytes: u64,
    /// Pre-trunk planned usable budget in bytes (upper cap so dip resilience never exceeds plan).
    pub planned_usable_bytes: u64,
}

/// Resolved startup available-memory estimate after transient dip stabilization (`L183.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LiveMemoryDipResolution {
    /// Stabilized usable `MemAvailable` estimate in bytes (before platform watermark headroom).
    pub effective_avail_bytes: u64,
    /// Bytes recovered via bounded post-`DontNeed` resampling.
    pub recovered_by_resample_bytes: u64,
    /// Conservative bytes credited from clean reclaimable file page cache (`0` when `VmSwap > 0`).
    pub reclaimable_cache_credit_bytes: u64,
    /// Hard safety ceiling (`total_ram - host_reserve - committed_process`) enforced on credits.
    pub hard_ceiling_bytes: u64,
}

/// Return `true` when `instant_avail_bytes` has dipped below `75%` of `planned_usable_bytes` (`L183.C`).
#[must_use]
pub const fn is_live_avail_dipped(instant_avail_bytes: u64, planned_usable_bytes: u64) -> bool {
    if planned_usable_bytes == 0 {
        return false;
    }
    let dip_threshold = planned_usable_bytes
        .saturating_mul(STARTUP_DIP_TRIGGER_NUM)
        .div_euclid(STARTUP_DIP_TRIGGER_DEN);
    instant_avail_bytes < dip_threshold
}

/// Stabilize a transient startup `MemAvailable` reading against post-trunk page-cache dips while
/// strictly respecting hard physical RAM safety ceilings and `VmSwap == 0` (`L183.C`).
#[must_use]
pub const fn resolve_dip_resilient_live_avail_bytes(
    input: &LiveMemoryDipInput,
) -> LiveMemoryDipResolution {
    let host_reserve = default_host_reserve_bytes(input.total_ram_bytes);
    let hard_ceiling_bytes = if input.total_ram_bytes > 0 {
        input
            .total_ram_bytes
            .saturating_sub(host_reserve)
            .saturating_sub(input.committed_process_bytes)
    } else if input.resampled_peak_avail_bytes > input.instant_avail_bytes {
        input.resampled_peak_avail_bytes
    } else {
        input.instant_avail_bytes
    };

    if input.process_vm_swap_bytes > 0 {
        return LiveMemoryDipResolution {
            effective_avail_bytes: input.instant_avail_bytes,
            recovered_by_resample_bytes: 0,
            reclaimable_cache_credit_bytes: 0,
            hard_ceiling_bytes,
        };
    }

    let stabilized = if input.resampled_peak_avail_bytes > input.instant_avail_bytes {
        input.resampled_peak_avail_bytes
    } else {
        input.instant_avail_bytes
    };
    let recovered_by_resample_bytes = stabilized.saturating_sub(input.instant_avail_bytes);

    let (effective_avail_bytes, reclaimable_cache_credit_bytes) =
        if is_live_avail_dipped(stabilized, input.planned_usable_bytes)
            && input.reclaimable_file_cache_bytes >= MIN_RECLAIMABLE_CACHE_FOR_DIP_CREDIT_BYTES
        {
            let raw_credit = input
                .reclaimable_file_cache_bytes
                .saturating_mul(RECLAIMABLE_CACHE_DIP_CREDIT_NUM)
                .div_euclid(RECLAIMABLE_CACHE_DIP_CREDIT_DEN);
            let ceiling_cap = if input.planned_usable_bytes < hard_ceiling_bytes {
                input.planned_usable_bytes
            } else {
                hard_ceiling_bytes
            };
            let upper_bound = if ceiling_cap > stabilized {
                ceiling_cap
            } else {
                stabilized
            };
            let candidate = stabilized.saturating_add(raw_credit);
            let bounded = if candidate < upper_bound {
                candidate
            } else {
                upper_bound
            };
            (bounded, bounded.saturating_sub(stabilized))
        } else {
            (stabilized, 0)
        };

    LiveMemoryDipResolution {
        effective_avail_bytes,
        recovered_by_resample_bytes,
        reclaimable_cache_credit_bytes,
        hard_ceiling_bytes,
    }
}

/// Minimum lookahead prefetch depth (`2` layers) deterministically activated when a streamed `MoE`
/// checkpoint with prerouter heads realizes a `SlotPool` smaller than `total_routed_experts` (`L183.C`).
pub const STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH: usize = 2;

/// Minimum lookahead prefetch depth (`1` layer) activated when a streamed `MoE` checkpoint without
/// prerouter heads transitions from `Resident` to `StreamedMoe` after post-trunk slot sizing (`L183.C`).
pub const STREAMED_MOE_FALLBACK_MIN_PREFETCH_DEPTH: usize = crate::policy::DEFAULT_PREFETCH_DEPTH;

/// Whether the loaded model carries prerouter heads (per-layer or batched) (`L183.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrerouterPresence {
    /// Model has at least one prerouter head for lookahead expert prediction.
    Present,
    /// Model ships no prerouter heads.
    Absent,
}

impl PrerouterPresence {
    /// Convert a `Model::has_prerouter()` boolean into [`Self`].
    #[must_use]
    pub const fn from_bool(has_prerouter: bool) -> Self {
        if has_prerouter {
            Self::Present
        } else {
            Self::Absent
        }
    }
}

/// Pre-preload residency mode before post-trunk slot sizing ran (`L183.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InitialStreamResidencyMode {
    /// Pre-load plan assumed full expert residency (`prefetch_depth == 0`).
    Resident,
    /// Pre-load plan already selected streaming (`Verify`, `Replace`, or `SoftMiss`).
    Streaming,
}

/// Whether the caller explicitly pinned slot sizing or allowed automatic policy sizing (`L183.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlotBudgetPolicy {
    /// Policy-derived automatic slot sizing.
    Auto,
    /// Caller explicitly fixed the slot count.
    Explicit,
}

/// Deterministic post-preload lookahead prefetch depth decision (`L183.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamedPrefetchResolution {
    /// Final `StreamOptions::prefetch_depth` applied to the streaming coordinator.
    pub effective_depth: usize,
    /// True when a pre-load `Resident` plan (`prefetch_depth == 0`) was upgraded to streaming lookahead.
    pub activated_from_resident_downgrade: bool,
    /// True when `0` or `DEFAULT_PREFETCH_DEPTH` (`1`) was promoted to `>= 2` for a prerouter model.
    pub promoted_for_prerouter: bool,
}

/// Resolve deterministic post-preload `prefetch_depth` from realized `SlotPool` capacity (`L183.C`).
///
/// Whenever realized `SlotPool` capacity is strictly smaller than `total_experts`, transitions a
/// pre-load `Resident` plan (`prefetch_depth == 0`) or `DEFAULT_PREFETCH_DEPTH` (`1`) to active
/// lookahead prefetching (`>= 2` when prerouter heads exist, `>= 1` otherwise), while honouring
/// explicit `prefetch_depth == 0` ablations requested under non-`Resident` explicit configurations.
#[must_use]
pub const fn resolve_post_preload_prefetch_depth(
    current_depth: usize,
    initial_mode: InitialStreamResidencyMode,
    slot_policy: SlotBudgetPolicy,
    realised_slots: usize,
    total_experts: usize,
    is_fully_resident: bool,
    prerouter: PrerouterPresence,
) -> StreamedPrefetchResolution {
    if total_experts == 0 || is_fully_resident || realised_slots >= total_experts {
        return StreamedPrefetchResolution {
            effective_depth: 0,
            activated_from_resident_downgrade: false,
            promoted_for_prerouter: false,
        };
    }
    let downgraded_from_resident = matches!(initial_mode, InitialStreamResidencyMode::Resident);
    let explicit_zero_ablation = matches!(slot_policy, SlotBudgetPolicy::Explicit)
        && !downgraded_from_resident
        && current_depth == 0;
    if explicit_zero_ablation {
        return StreamedPrefetchResolution {
            effective_depth: 0,
            activated_from_resident_downgrade: false,
            promoted_for_prerouter: false,
        };
    }
    let min_depth = match prerouter {
        PrerouterPresence::Present => STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH,
        PrerouterPresence::Absent => STREAMED_MOE_FALLBACK_MIN_PREFETCH_DEPTH,
    };
    let effective_depth = if current_depth < min_depth {
        min_depth
    } else {
        current_depth
    };
    StreamedPrefetchResolution {
        effective_depth,
        activated_from_resident_downgrade: downgraded_from_resident && current_depth == 0,
        promoted_for_prerouter: matches!(prerouter, PrerouterPresence::Present)
            && effective_depth > current_depth,
    }
}
