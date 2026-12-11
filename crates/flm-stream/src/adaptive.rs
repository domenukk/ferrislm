//! Adaptive UMA memory accounting (`GraphicsOrDmaBuf` vs `BilledToRssAnon`) and inclusive-disjoint
//! two-tier (`SlotPool` Tier-1 + `RssFile` Tier-2) residency budget controller (`L103.C.1`).
//!
//! Defends against Android 17 (`API 37`) `MemoryLimiter:AnonSwap` background `SIGKILL` on unified
//! memory drivers that bill `vkAllocateMemory(DEVICE_LOCAL | HOST_VISIBLE)` to `RssAnon`
//! (such as Tensor G5 `PowerVR` `vulkan.powervr.so`), while preserving full `80%` `SlotPool`
//! allocation on drivers backed by `DMA-BUF` / `Graphics` pools (Qualcomm Adreno, Arm Mali,
//! Apple Silicon).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use flm_common::SlotId;
use flm_safetensors::{Advice, ByteSource};
use gpu_compute::ComputeDevice;

use crate::{
    error::{Result, StreamError},
    meminfo::KIB_TO_BYTES,
};

/// Path to `/proc/self/status` on Linux and Android for inspecting `RssAnon` and `VmRSS`.
pub const PROC_SELF_STATUS_PATH: &str = "/proc/self/status";

/// Prefix for anonymous resident set size in `/proc/self/status`.
pub const RSS_ANON_PREFIX: &str = "RssAnon:";

/// Prefix for total resident set size in `/proc/self/status` (fallback when `RssAnon:` is absent).
pub const VM_RSS_PREFIX: &str = "VmRSS:";

/// Default allocation size (`16 MiB`) used by [`probe_vulkan_anon_billing`] to classify UMA drivers.
pub const DEFAULT_ANON_PROBE_BUFFER_BYTES: usize = 16 * 1024 * 1024;

/// Minimum `RssAnon` delta (`8 MiB`, i.e. `50%` of [`DEFAULT_ANON_PROBE_BUFFER_BYTES`]) that classifies
/// a driver as [`UmaAllocationAccounting::BilledToRssAnon`].
pub const ANON_BILLING_DELTA_THRESHOLD_BYTES: u64 = 8 * 1024 * 1024;

/// Numerator for `SlotPool` share (`80%`) on [`UmaAllocationAccounting::GraphicsOrDmaBuf`].
pub const GRAPHICS_SLOT_POOL_SHARE_NUM: u64 = 80;

/// Numerator for `SlotPool` headroom cap (`75%`) on [`UmaAllocationAccounting::BilledToRssAnon`].
pub const ANON_BILLED_HEADROOM_CAP_NUM: u64 = 75;

/// Numerator for `SlotPool` `mem_not_visible - base_anon` cap (`80%`) on [`UmaAllocationAccounting::BilledToRssAnon`].
pub const ANON_BILLED_NOT_VISIBLE_CAP_NUM: u64 = 80;

/// Numerator for `SlotPool` share (`78%`) on [`UmaAllocationAccounting::XnuPhysFootprint`].
pub const XNU_SLOT_POOL_SHARE_NUM: u64 = 78;

/// Percentage denominator (`100`).
pub const PERCENT_DENOMINATOR: u64 = 100;

/// Reference 16 GB Tensor G5 usable headroom (`10 GiB`).
pub const TENSOR_G5_16GB_HEADROOM_BYTES: u64 = 10 * 1024 * 1024 * 1024;

/// Reference 16 GB Tensor G5 Android 17 `MemoryLimiter:AnonSwap` background limit (`5,120 MiB` = `5 GiB`).
pub const TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES: u64 = 5_120 * 1024 * 1024;

/// Reference 16 GB Tensor G5 baseline anonymous RSS (`320 MiB` for runtime, KV arena, and resident layers).
///
/// Yields `0.80 * (5,120 MiB - 320 MiB) = 3,840 MiB` maximum `SlotPool` budget.
pub const TENSOR_G5_16GB_BASE_ANON_BYTES: u64 = 320 * 1024 * 1024;

/// Maximum `SlotPool` ceiling (`3,840 MiB`) on a 16 GB Tensor G5 profile under Android 17 `AnonSwap`.
pub const TENSOR_G5_16GB_MAX_SLOT_POOL_BYTES: u64 = 3_840 * 1024 * 1024;

/// Reference 8 GB Tensor G5 usable headroom (`4.5 GiB`).
pub const TENSOR_G5_8GB_HEADROOM_BYTES: u64 = 4_608 * 1024 * 1024;

/// Reference 8 GB Tensor G5 Android 17 `MemoryLimiter:AnonSwap` background limit (`3,072 MiB` = `3 GiB`).
pub const TENSOR_G5_8GB_MEM_NOT_VISIBLE_BYTES: u64 = 3_072 * 1024 * 1024;

/// Reference 8 GB Tensor G5 baseline anonymous RSS (`320 MiB`).
pub const TENSOR_G5_8GB_BASE_ANON_BYTES: u64 = 320 * 1024 * 1024;

/// Classification of how the OS kernel bills unified GPU allocations (`L103.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UmaAllocationAccounting {
    /// Driver allocates unified GPU buffers from `DMA-BUF` / `Graphics` / Metal heaps that bill
    /// `0%` to `/proc/self/status` `RssAnon` (`MemoryLimiter:AnonSwap`).
    /// Applies to Apple Silicon, Qualcomm Adreno (`kgsl`), and Arm Mali (`mali_kbase`/`csf`).
    GraphicsOrDmaBuf,
    /// Driver maps unified GPU buffers into the process anonymous memory space (`100%` billed
    /// to `RssAnon` / `MemoryLimiter:AnonSwap`).
    /// Applies to Google Tensor G5 `PowerVR` (`vulkan.powervr.so`).
    BilledToRssAnon,
    /// Apple XNU `phys_footprint` accounting (`os_proc_available_memory()`).
    XnuPhysFootprint,
}

/// Sampled `/proc/self/status` `RssAnon` / `VmRSS` measurements around a probe allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnonBillingProbeSample {
    /// `RssAnon` or `VmRSS` in bytes before the probe buffer allocation.
    pub rss_anon_before_bytes: u64,
    /// `RssAnon` or `VmRSS` in bytes while the probe buffer is allocated and faulted in.
    pub rss_anon_after_bytes: u64,
    /// Size of the probe allocation in bytes.
    pub probe_allocation_bytes: u64,
}

impl AnonBillingProbeSample {
    /// Observed non-negative growth in `RssAnon` / `VmRSS` during the probe.
    #[must_use]
    pub const fn delta_bytes(&self) -> u64 {
        self.rss_anon_after_bytes
            .saturating_sub(self.rss_anon_before_bytes)
    }
}

/// Classify an [`AnonBillingProbeSample`] into [`UmaAllocationAccounting`].
///
/// If the observed `RssAnon` / `VmRSS` delta is at least half of `probe_allocation_bytes`
/// (or `>= 8 MiB` for a `16 MiB` probe), the driver bills unified buffers to `RssAnon`.
#[must_use]
pub const fn classify_anon_billing_sample(
    sample: AnonBillingProbeSample,
) -> UmaAllocationAccounting {
    let threshold = if sample.probe_allocation_bytes > 0 {
        sample.probe_allocation_bytes.div_euclid(2)
    } else {
        ANON_BILLING_DELTA_THRESHOLD_BYTES
    };
    if sample.delta_bytes() >= threshold && threshold > 0 {
        UmaAllocationAccounting::BilledToRssAnon
    } else {
        UmaAllocationAccounting::GraphicsOrDmaBuf
    }
}

/// Parse `RssAnon:` (or fallback `VmRSS:`) in bytes from `/proc/self/status` text.
///
/// # Errors
/// Returns [`StreamError::Io`] if neither `RssAnon:` nor `VmRSS:` can be parsed.
pub fn parse_proc_status_rss_anon_bytes(status_text: &str) -> Result<u64> {
    if let Some(kib) = parse_status_field_kib(status_text, RSS_ANON_PREFIX) {
        return Ok(kib.saturating_mul(KIB_TO_BYTES));
    }
    if let Some(kib) = parse_status_field_kib(status_text, VM_RSS_PREFIX) {
        return Ok(kib.saturating_mul(KIB_TO_BYTES));
    }
    Err(StreamError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "Neither RssAnon: nor VmRSS: found in /proc/self/status",
    )))
}

fn parse_status_field_kib(status_text: &str, prefix: &str) -> Option<u64> {
    for line in status_text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let number_token = rest.split_whitespace().next()?;
            match number_token.parse::<u64>() {
                Ok(val) => return Some(val),
                Err(err) => {
                    tracing::debug!(prefix, token = number_token, %err, "Failed to parse /proc/self/status integer token");
                }
            }
        }
    }
    None
}

/// Read current `RssAnon` (or fallback `VmRSS`) in bytes from `/proc/self/status`.
///
/// # Errors
/// Returns [`StreamError::Io`] if `/proc/self/status` cannot be read or parsed.
pub fn read_proc_self_rss_anon_bytes() -> Result<u64> {
    let status_text = std::fs::read_to_string(PROC_SELF_STATUS_PATH).map_err(StreamError::Io)?;
    parse_proc_status_rss_anon_bytes(&status_text)
}

/// Probe whether unified memory allocations bill to `/proc/self/status` `RssAnon` (`L103.C.1`).
///
/// If `probed_sample` is `Some`, classifies that sample directly (used for deterministic cross-device
/// testing and pre-sampled telemetry). Otherwise measures `/proc/self/status` `RssAnon` before and
/// after allocating and touching a `16 MiB` page-faulted probe buffer.
///
/// # Errors
/// Returns [`StreamError`] if reading `/proc/self/status` fails when no sample override is given.
pub fn probe_vulkan_anon_billing(
    probed_sample: Option<AnonBillingProbeSample>,
) -> Result<UmaAllocationAccounting> {
    if let Some(sample) = probed_sample {
        return Ok(classify_anon_billing_sample(sample));
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        tracing::trace!("UMA allocation accounting on Apple host: XnuPhysFootprint");
        Ok(UmaAllocationAccounting::XnuPhysFootprint)
    }
    #[cfg(target_os = "windows")]
    {
        tracing::trace!("UMA allocation accounting on Windows host: GraphicsOrDmaBuf");
        Ok(UmaAllocationAccounting::GraphicsOrDmaBuf)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "windows")))]
    {
        let before = read_proc_self_rss_anon_bytes()?;
        let mut probe_buf = vec![1u8; DEFAULT_ANON_PROBE_BUFFER_BYTES];
        for page in probe_buf.chunks_mut(4096) {
            if let Some(first) = page.first_mut() {
                *first = first.wrapping_add(1);
            }
        }
        std::hint::black_box(&probe_buf);
        let after = read_proc_self_rss_anon_bytes()?;
        drop(probe_buf);
        let sample = AnonBillingProbeSample {
            rss_anon_before_bytes: before,
            rss_anon_after_bytes: after,
            probe_allocation_bytes: DEFAULT_ANON_PROBE_BUFFER_BYTES as u64,
        };
        Ok(classify_anon_billing_sample(sample))
    }
}

/// Probe whether a specific [`ComputeDevice`]'s storage buffer allocations bill to `RssAnon`.
///
/// # Errors
/// Returns [`StreamError`] if buffer allocation or `/proc/self/status` reading fails.
pub fn probe_vulkan_anon_billing_for_device(
    device: &dyn ComputeDevice,
    probed_sample: Option<AnonBillingProbeSample>,
) -> Result<UmaAllocationAccounting> {
    if let Some(sample) = probed_sample {
        return Ok(classify_anon_billing_sample(sample));
    }
    if device.is_lost() {
        return Err(StreamError::InvalidArgument(
            "cannot probe UMA allocation accounting on a lost compute device".to_owned(),
        ));
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        Ok(UmaAllocationAccounting::XnuPhysFootprint)
    }
    #[cfg(target_os = "windows")]
    {
        Ok(UmaAllocationAccounting::GraphicsOrDmaBuf)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "windows")))]
    {
        let before = read_proc_self_rss_anon_bytes()?;
        let probe_buf =
            crate::slots::alloc_streaming_arena_buffer(device, DEFAULT_ANON_PROBE_BUFFER_BYTES)?;
        probe_buf.fill(1u8)?;
        let after = read_proc_self_rss_anon_bytes()?;
        drop(probe_buf);
        let sample = AnonBillingProbeSample {
            rss_anon_before_bytes: before,
            rss_anon_after_bytes: after,
            probe_allocation_bytes: DEFAULT_ANON_PROBE_BUFFER_BYTES as u64,
        };
        Ok(classify_anon_billing_sample(sample))
    }
}

#[must_use]
const fn scale_percent_u64(value: u64, numerator: u64) -> u64 {
    let whole = value
        .div_euclid(PERCENT_DENOMINATOR)
        .saturating_mul(numerator);
    let rem =
        ((value % PERCENT_DENOMINATOR).saturating_mul(numerator)).div_euclid(PERCENT_DENOMINATOR);
    whole.saturating_add(rem)
}

/// Computed Tier-1 (`SlotPool`) and Tier-2 (`RssFile` disk-backed bundle cache) byte budgets (`L103.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierBudgetTargets {
    /// Active UMA allocation accounting regime.
    pub accounting: UmaAllocationAccounting,
    /// Total usable memory headroom in bytes (`MemAvailable - SafetyWatermark`).
    pub headroom_bytes: u64,
    /// Background anonymous memory ceiling (`MemoryLimiter:AnonSwap` / `memNotVisible`) in bytes.
    pub mem_not_visible_bytes: u64,
    /// Baseline non-evictable anonymous RSS in bytes (runtime + KV cache + resident layers).
    pub base_anon_bytes: u64,
    /// Target byte budget allocated to Tier-1 GPU `SlotPool`.
    pub slot_pool_bytes: u64,
    /// Target byte budget allocated to Tier-2 disk-backed `RssFile` bundle cache.
    pub rss_file_bytes: u64,
}

impl TierBudgetTargets {
    /// Number of assignable Tier-1 `SlotPool` slots that fit within `slot_pool_bytes`.
    #[must_use]
    pub fn slot_pool_slots(&self, slot_stride_bytes: usize) -> usize {
        if slot_stride_bytes == 0 {
            return 0;
        }
        let slots_u64 = self
            .slot_pool_bytes
            .div_euclid(slot_stride_bytes as u64)
            .min(usize::MAX as u64);
        match usize::try_from(slots_u64) {
            Ok(slots) => slots,
            Err(err) => {
                tracing::warn!(slots_u64 = slots_u64, error = %err, "slots_u64 exceeded usize::MAX");
                usize::MAX
            }
        }
    }

    /// Number of Tier-2 `RssFile` cached expert bundles that fit within `rss_file_bytes`.
    #[must_use]
    pub fn rss_file_bundles(&self, bundle_bytes: usize) -> usize {
        if bundle_bytes == 0 {
            return 0;
        }
        let bundles_u64 = self
            .rss_file_bytes
            .div_euclid(bundle_bytes as u64)
            .min(usize::MAX as u64);
        match usize::try_from(bundles_u64) {
            Ok(bundles) => bundles,
            Err(err) => {
                tracing::warn!(bundles_u64 = bundles_u64, error = %err, "bundles_u64 exceeded usize::MAX");
                usize::MAX
            }
        }
    }
}

/// Adaptive two-tier memory budget controller (`L103.C.1`).
///
/// Computes and updates Tier-1 `SlotPool` and Tier-2 `RssFile` byte targets according to
/// [`UmaAllocationAccounting`]:
/// - [`UmaAllocationAccounting::GraphicsOrDmaBuf`]: `80%` `SlotPool` / `0%` `RssFile`
///   (Apple Silicon, Qualcomm Adreno, Arm Mali).
/// - [`UmaAllocationAccounting::BilledToRssAnon`]: caps `SlotPool` at
///   `min(0.75 * Headroom, 0.80 * (mem_not_visible_bytes - base_anon_bytes))`
///   (`<= 3,840 MiB` on a 16 GB Tensor G5 profile) and assigns the remainder of `Headroom`
///   to the disk-backed `RssFile` bundle cache.
#[derive(Debug, Clone)]
pub struct AdaptiveBudgetController {
    accounting: UmaAllocationAccounting,
    headroom_bytes: u64,
    mem_not_visible_bytes: u64,
    base_anon_bytes: u64,
    last_targets: TierBudgetTargets,
}

impl AdaptiveBudgetController {
    /// Construct a new [`AdaptiveBudgetController`] and compute initial tier targets.
    #[must_use]
    pub const fn new(
        accounting: UmaAllocationAccounting,
        headroom_bytes: u64,
        mem_not_visible_bytes: u64,
        base_anon_bytes: u64,
    ) -> Self {
        let last_targets = Self::compute_targets(
            accounting,
            headroom_bytes,
            mem_not_visible_bytes,
            base_anon_bytes,
        );
        Self {
            accounting,
            headroom_bytes,
            mem_not_visible_bytes,
            base_anon_bytes,
            last_targets,
        }
    }

    /// Construct a preset controller for a 16 GB Google Tensor G5 (`BilledToRssAnon`) profile.
    #[must_use]
    pub const fn tensor_g5_16gb() -> Self {
        Self::new(
            UmaAllocationAccounting::BilledToRssAnon,
            TENSOR_G5_16GB_HEADROOM_BYTES,
            TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES,
            TENSOR_G5_16GB_BASE_ANON_BYTES,
        )
    }

    /// Construct a preset controller for an 8 GB Google Tensor G5 (`BilledToRssAnon`) profile.
    #[must_use]
    pub const fn tensor_g5_8gb() -> Self {
        Self::new(
            UmaAllocationAccounting::BilledToRssAnon,
            TENSOR_G5_8GB_HEADROOM_BYTES,
            TENSOR_G5_8GB_MEM_NOT_VISIBLE_BYTES,
            TENSOR_G5_8GB_BASE_ANON_BYTES,
        )
    }

    /// Construct a preset controller for a 16 GB Adreno / Mali / Apple Silicon (`GraphicsOrDmaBuf`) profile.
    #[must_use]
    pub const fn graphics_or_dmabuf_16gb() -> Self {
        Self::new(
            UmaAllocationAccounting::GraphicsOrDmaBuf,
            TENSOR_G5_16GB_HEADROOM_BYTES,
            TENSOR_G5_16GB_MEM_NOT_VISIBLE_BYTES,
            TENSOR_G5_16GB_BASE_ANON_BYTES,
        )
    }

    /// Return the active [`UmaAllocationAccounting`] mode.
    #[must_use]
    pub const fn accounting(&self) -> UmaAllocationAccounting {
        self.accounting
    }

    /// Return the most recently computed [`TierBudgetTargets`].
    #[must_use]
    pub const fn current_targets(&self) -> TierBudgetTargets {
        self.last_targets
    }

    /// Recompute Tier-1 (`SlotPool`) and Tier-2 (`RssFile`) byte targets (`L103.C.1`).
    ///
    /// - When [`UmaAllocationAccounting::GraphicsOrDmaBuf`]: allocates `80%` of `headroom_bytes`
    ///   to `SlotPool` and `0%` (`0 B`) to `RssFile`.
    /// - When [`UmaAllocationAccounting::BilledToRssAnon`]: caps `SlotPool` at
    ///   `min(0.75 * headroom_bytes, 0.80 * (mem_not_visible_bytes - base_anon_bytes))` and
    ///   assigns the remaining headroom (`headroom_bytes - slot_pool_bytes`) to the disk-backed
    ///   `RssFile` bundle cache.
    pub const fn recompute_tier_targets(
        &mut self,
        headroom_bytes: u64,
        mem_not_visible_bytes: u64,
        base_anon_bytes: u64,
    ) -> TierBudgetTargets {
        self.headroom_bytes = headroom_bytes;
        self.mem_not_visible_bytes = mem_not_visible_bytes;
        self.base_anon_bytes = base_anon_bytes;
        self.last_targets = Self::compute_targets(
            self.accounting,
            headroom_bytes,
            mem_not_visible_bytes,
            base_anon_bytes,
        );
        self.last_targets
    }

    /// Pure calculation of [`TierBudgetTargets`] for the given accounting mode and memory parameters.
    #[must_use]
    pub const fn compute_targets(
        accounting: UmaAllocationAccounting,
        headroom_bytes: u64,
        mem_not_visible_bytes: u64,
        base_anon_bytes: u64,
    ) -> TierBudgetTargets {
        let (slot_pool_bytes, rss_file_bytes) = match accounting {
            UmaAllocationAccounting::GraphicsOrDmaBuf => {
                let slot_pool = scale_percent_u64(headroom_bytes, GRAPHICS_SLOT_POOL_SHARE_NUM);
                (slot_pool, 0)
            }
            UmaAllocationAccounting::BilledToRssAnon => {
                let headroom_cap = scale_percent_u64(headroom_bytes, ANON_BILLED_HEADROOM_CAP_NUM);
                let anon_margin = mem_not_visible_bytes.saturating_sub(base_anon_bytes);
                let not_visible_cap =
                    scale_percent_u64(anon_margin, ANON_BILLED_NOT_VISIBLE_CAP_NUM);
                let slot_pool = if headroom_cap < not_visible_cap {
                    headroom_cap
                } else {
                    not_visible_cap
                };
                let rss_file = headroom_bytes.saturating_sub(slot_pool);
                (slot_pool, rss_file)
            }
            UmaAllocationAccounting::XnuPhysFootprint => {
                let slot_pool = scale_percent_u64(headroom_bytes, XNU_SLOT_POOL_SHARE_NUM);
                let rss_file = headroom_bytes.saturating_sub(slot_pool);
                (slot_pool, rss_file)
            }
        };

        TierBudgetTargets {
            accounting,
            headroom_bytes,
            mem_not_visible_bytes,
            base_anon_bytes,
            slot_pool_bytes,
            rss_file_bytes,
        }
    }
}

/// Inclusive-disjoint Tier-1 (`SlotPool`) and Tier-2 (`RssFile`) expert residency state (`L103.C.1`).
#[derive(Debug, Clone)]
pub struct DisjointTierState {
    tier1_set: BTreeSet<(usize, u32)>,
    tier2_set: BTreeSet<(usize, u32)>,
    slot_to_expert: BTreeMap<SlotId, (usize, u32)>,
    expert_to_slot: BTreeMap<(usize, u32), SlotId>,
    tier2_lru: VecDeque<(usize, u32)>,
    tier2_capacity_bundles: usize,
    tier2_evictions_on_promote: u64,
    tier2_demotions_on_evict: u64,
}

impl Default for DisjointTierState {
    fn default() -> Self {
        Self::new(usize::MAX)
    }
}

impl DisjointTierState {
    /// Create a new [`DisjointTierState`] with a maximum Tier-2 bundle capacity.
    #[must_use]
    pub const fn new(tier2_capacity_bundles: usize) -> Self {
        Self {
            tier1_set: BTreeSet::new(),
            tier2_set: BTreeSet::new(),
            slot_to_expert: BTreeMap::new(),
            expert_to_slot: BTreeMap::new(),
            tier2_lru: VecDeque::new(),
            tier2_capacity_bundles,
            tier2_evictions_on_promote: 0,
            tier2_demotions_on_evict: 0,
        }
    }

    /// Immutable reference to the set of experts currently resident in Tier-1 `SlotPool`.
    #[must_use]
    pub const fn tier1_set(&self) -> &BTreeSet<(usize, u32)> {
        &self.tier1_set
    }

    /// Immutable reference to the set of experts currently cached in Tier-2 `RssFile`.
    #[must_use]
    pub const fn tier2_set(&self) -> &BTreeSet<(usize, u32)> {
        &self.tier2_set
    }

    /// Count of experts simultaneously present in both Tier-1 and Tier-2 (strictly `0`).
    #[must_use]
    pub fn intersection_count(&self) -> usize {
        self.tier1_set.intersection(&self.tier2_set).count()
    }

    /// Total number of Tier-2 pages evicted/unmapped due to promotion into Tier-1.
    #[must_use]
    pub const fn tier2_evictions_on_promote(&self) -> u64 {
        self.tier2_evictions_on_promote
    }

    /// Total number of Tier-1 warm experts demoted into Tier-2 upon eviction from `SlotPool`.
    #[must_use]
    pub const fn tier2_demotions_on_evict(&self) -> u64 {
        self.tier2_demotions_on_evict
    }

    /// Look up the Tier-1 [`SlotId`] currently holding `(layer_idx, expert_id)`.
    #[must_use]
    pub fn slot_for_expert(&self, layer_idx: usize, expert_id: u32) -> Option<SlotId> {
        self.expert_to_slot.get(&(layer_idx, expert_id)).copied()
    }

    /// Update the maximum number of bundles retained in Tier-2 `RssFile`, evicting LRU entries if needed.
    pub fn set_tier2_capacity_bundles(&mut self, capacity: usize) {
        self.tier2_capacity_bundles = capacity;
        while self.tier2_set.len() > self.tier2_capacity_bundles {
            if let Some(oldest) = self.tier2_lru.pop_front() {
                self.tier2_set.remove(&oldest);
            } else {
                break;
            }
        }
    }

    /// Seed an expert into Tier-2 `RssFile` if not already resident in Tier-1 `SlotPool`.
    pub fn insert_tier2_warm(&mut self, layer_idx: usize, expert_id: u32) -> bool {
        let key = (layer_idx, expert_id);
        if self.tier1_set.contains(&key) || self.tier2_capacity_bundles == 0 {
            return false;
        }
        self.demote_key_into_tier2(key);
        true
    }

    /// Promote `(layer_idx, expert_id)` into `slot` in Tier-1 `SlotPool`.
    ///
    /// # Errors
    /// Returns [`StreamError`] if issuing `advise(DontNeed)` on `source` fails.
    pub fn promote_to_tier1(
        &mut self,
        layer_idx: usize,
        expert_id: u32,
        slot: SlotId,
        source: Option<(&dyn ByteSource, std::ops::Range<usize>)>,
    ) -> Result<Option<(usize, u32)>> {
        let key = (layer_idx, expert_id);

        if self.tier2_set.remove(&key) {
            self.tier2_lru.retain(|&k| k != key);
            self.tier2_evictions_on_promote = self.tier2_evictions_on_promote.saturating_add(1);
        }
        if let Some((byte_source, range)) = source
            && range.end > range.start
        {
            byte_source.advise(range, Advice::DontNeed)?;
        }

        if let Some(prev_slot) = self.expert_to_slot.remove(&key) {
            self.slot_to_expert.remove(&prev_slot);
        }

        let displaced_expert = if let Some(prev_key) = self.slot_to_expert.remove(&slot)
            && prev_key != key
        {
            self.tier1_set.remove(&prev_key);
            self.expert_to_slot.remove(&prev_key);
            self.demote_key_into_tier2(prev_key);
            self.tier2_demotions_on_evict = self.tier2_demotions_on_evict.saturating_add(1);
            Some(prev_key)
        } else {
            None
        };

        self.tier1_set.insert(key);
        self.slot_to_expert.insert(slot, key);
        self.expert_to_slot.insert(key, slot);

        Ok(displaced_expert)
    }

    /// Evict `(layer_idx, expert_id)` from Tier-1 `SlotPool` and demote it into Tier-2 `RssFile`.
    ///
    /// # Errors
    /// Returns [`StreamError`] if issuing `advise(WillNeed)` on `source` fails.
    pub fn evict_from_tier1_to_tier2(
        &mut self,
        layer_idx: usize,
        expert_id: u32,
        source: Option<(&dyn ByteSource, std::ops::Range<usize>)>,
    ) -> Result<Option<SlotId>> {
        let key = (layer_idx, expert_id);
        if !self.tier1_set.remove(&key) {
            return Ok(None);
        }
        let freed_slot = self.expert_to_slot.remove(&key);
        if let Some(slot) = freed_slot {
            self.slot_to_expert.remove(&slot);
        }

        if self.tier2_capacity_bundles > 0 {
            if let Some((byte_source, range)) = source
                && range.end > range.start
            {
                byte_source.advise(range, Advice::WillNeed)?;
            }
            self.demote_key_into_tier2(key);
            self.tier2_demotions_on_evict = self.tier2_demotions_on_evict.saturating_add(1);
        }

        Ok(freed_slot)
    }

    fn demote_key_into_tier2(&mut self, key: (usize, u32)) {
        if self.tier2_capacity_bundles == 0 || self.tier1_set.contains(&key) {
            return;
        }
        if self.tier2_set.contains(&key) {
            self.tier2_lru.retain(|&k| k != key);
            self.tier2_lru.push_back(key);
            return;
        }
        while self.tier2_set.len() >= self.tier2_capacity_bundles {
            if let Some(oldest) = self.tier2_lru.pop_front() {
                self.tier2_set.remove(&oldest);
            } else {
                break;
            }
        }
        self.tier2_set.insert(key);
        self.tier2_lru.push_back(key);
    }
}

/// Location of an expert slot within a potentially multi-chunk slot pool.
#[derive(Debug)]
pub struct SlotLocation<'a> {
    /// Index of the chunk buffer containing this slot (`0..num_chunks`).
    pub chunk_idx: usize,
    /// Intra-chunk local slot identifier (`0..slots_per_chunk`).
    pub local_slot: SlotId,
    /// Device buffer binding slice covering the backing chunk buffer.
    pub buffer: gpu_compute::TypedSlice<'a, u8>,
}

/// Common slot pool trait abstracting residency slot operations over [`ComputeDevice`] and [`gpu_compute::TypedSlice`].
pub trait SlotPool: Send + Sync + std::fmt::Debug {
    /// Number of assignable expert slots (excluding the overflow slot).
    fn num_slots(&self) -> usize;
    /// Current number of admitted assignable slots under the active memory pressure budget (`L75.G.2`).
    fn admitted(&self) -> usize {
        self.num_slots()
    }
    /// Update the admitted assignable slot ceiling after [`crate::ResidencyManager::shrink_to`] or restore (`L75.G.2`).
    fn set_admitted(&self, _admitted: usize) {}
    /// Total number of allocated slots including the overflow slot (`num_slots + 1`).
    fn total_slots(&self) -> usize;
    /// Usable byte size of each slot (holds one [`crate::store::ExpertBundleRef`]).
    fn slot_bytes(&self) -> usize;
    /// Aligned stride in bytes between adjacent slots in the arena.
    fn stride_bytes(&self) -> usize;
    /// Identifier of the allocated overflow zero slot (index `num_slots`, Trap T8).
    fn overflow_slot(&self) -> SlotId;
    /// Returns `true` if the given slot is the designated overflow zero slot.
    fn is_overflow(&self, slot: SlotId) -> bool;
    /// Calculate the base byte offset in the underlying buffer for the given slot.
    ///
    /// # Errors
    /// Returns [`StreamError::InvalidSlot`] if `slot >= total_slots`.
    fn slot_offset(&self, slot: SlotId) -> Result<u64>;
    /// Create a device binding for this slot.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot pool is host-only or the slot is invalid.
    fn slot_slice(&self, slot: SlotId) -> Result<gpu_compute::TypedSlice<'_, u8>>;
    /// Alias for [`Self::slot_slice`] returning a device binding for the given slot.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot pool is host-only or the slot is invalid.
    fn slot_binding(&self, slot: SlotId) -> Result<gpu_compute::TypedSlice<'_, u8>> {
        self.slot_slice(slot)
    }
    /// Create a device binding spanning the entire slot pool arena.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot pool is host-only or non-contiguous.
    fn arena_slice(&self) -> Result<gpu_compute::TypedSlice<'_, u8>>;
    /// Largest number of contiguous slots that a single dispatch can bind at once.
    fn max_window_slots(&self) -> usize;
    /// Create a device binding spanning `count` contiguous slots starting at `base`.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the window is empty, leaves the arena, or is host-only.
    fn window_slice(&self, base: SlotId, count: usize) -> Result<gpu_compute::TypedSlice<'_, u8>>;
    /// Locate a slot, returning its chunk index, local slot ID, and backing chunk buffer slice.
    ///
    /// # Errors
    /// Returns [`StreamError`] if `slot` is invalid or the backing chunk buffer cannot be sliced.
    fn locate_slot(&self, slot: SlotId) -> Result<SlotLocation<'_>>;
    /// Return the number of chunk buffers backing this slot pool (default 1 for single-buffer pools).
    fn num_chunks(&self) -> usize {
        1
    }
    /// Return the number of slots per full chunk (default `total_slots`).
    fn slots_per_chunk(&self) -> usize {
        self.total_slots()
    }
    /// Return a device slice spanning the given chunk index.
    ///
    /// # Errors
    /// Returns [`StreamError`] if `chunk_idx` is out of bounds or the pool is host-only.
    fn chunk_slice(&self, chunk_idx: usize) -> Result<gpu_compute::TypedSlice<'_, u8>> {
        if chunk_idx == 0 {
            self.arena_slice()
        } else {
            Err(StreamError::IoTask(format!(
                "Chunk index {chunk_idx} out of bounds (single-chunk pool has 1 chunk)"
            )))
        }
    }
    /// Write raw byte data into a slot.
    ///
    /// # Errors
    /// Returns [`StreamError`] on out of bounds, invalid slot, or unmapped memory.
    fn write_slot(&self, slot: SlotId, data: &[u8]) -> Result<()>;
    /// Write directly into mapped slot memory using a writer closure.
    ///
    /// # Errors
    /// Returns [`StreamError`] if slot is invalid, buffer is unmapped, or writer fails.
    fn write_slot_with(
        &self,
        slot: SlotId,
        expected_bytes: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<usize>;
    /// Write `data` into `slot` starting `offset` bytes in, leaving the rest of the slot intact.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot is invalid, the range exceeds the slot, or a range
    /// uploaded through an unmapped device buffer is not
    /// [`crate::slots::SLOT_RANGE_WRITE_ALIGNMENT`]-aligned.
    fn write_slot_range(&self, slot: SlotId, offset: usize, data: &[u8]) -> Result<()>;
    /// Write `len` bytes directly into `slot` at `offset..offset + len` via `writer` (zero-copy on
    /// persistently mapped arenas; safe for concurrent disjoint sub-range writes).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot is invalid, the range exceeds the slot, an unmapped
    /// upload is misaligned, or `writer` fails.
    fn write_slot_range_with(
        &self,
        slot: SlotId,
        offset: usize,
        len: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<()>;
    /// Write an entire expert bundle into a slot in up-first order.
    ///
    /// # Errors
    /// Returns [`StreamError`] on out of bounds, invalid slot, or incomplete write.
    fn write_slot_bundle(
        &self,
        slot: SlotId,
        bundle: &crate::store::ExpertBundleRef<'_>,
    ) -> Result<usize>;
    /// Read raw byte data from a slot into the output buffer.
    ///
    /// # Errors
    /// Returns [`StreamError`] on out of bounds or invalid slot.
    fn read_slot(&self, slot: SlotId, out: &mut [u8]) -> Result<()>;
    /// Verifies that the overflow slot contains genuine zeros.
    ///
    /// # Errors
    /// Returns [`StreamError`] if reading the slot fails.
    fn is_overflow_zeroed(&self) -> Result<bool>;
    /// Zero the entire memory range of a specific slot.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the slot is invalid or clearing memory fails.
    fn zero_slot(&self, slot: SlotId) -> Result<()>;
    /// Check if the underlying GPU memory is persistently mapped for host access.
    fn is_mapped(&self) -> bool;
    /// Check whether asynchronous [`crate::UploadTimelineGate`] signaling is supported (`L180.D`).
    fn supports_upload_timeline_gate(&self) -> bool {
        self.is_mapped()
    }
    /// GPU residency priority hint applied to this slot pool's backing memory (`L180.D`).
    fn memory_priority(&self) -> gpu_compute::device::MemoryPriority {
        gpu_compute::device::MemoryPriority::Low
    }
    /// Return the underlying [`gpu_compute::DeviceBuffer`] if backed by `SlotStorage::Device`.
    fn device_buffer(&self) -> Option<&std::sync::Arc<dyn gpu_compute::DeviceBuffer>>;
    /// Monotonic mutation epoch counter incremented whenever slot contents change.
    fn mutation_epoch(&self) -> u64;
}

impl SlotPool for crate::VulkanSlotPool {
    fn num_slots(&self) -> usize {
        self.num_slots()
    }
    fn admitted(&self) -> usize {
        self.admitted()
    }
    fn set_admitted(&self, admitted: usize) {
        self.set_admitted(admitted);
    }
    fn total_slots(&self) -> usize {
        self.total_slots()
    }
    fn slot_bytes(&self) -> usize {
        self.slot_bytes()
    }
    fn stride_bytes(&self) -> usize {
        self.stride_bytes()
    }
    fn overflow_slot(&self) -> SlotId {
        self.overflow_slot()
    }
    fn is_overflow(&self, slot: SlotId) -> bool {
        self.is_overflow(slot)
    }
    fn slot_offset(&self, slot: SlotId) -> Result<u64> {
        self.slot_offset(slot)
    }
    fn slot_slice(&self, slot: SlotId) -> Result<gpu_compute::TypedSlice<'_, u8>> {
        self.slot_slice(slot)
    }
    fn arena_slice(&self) -> Result<gpu_compute::TypedSlice<'_, u8>> {
        self.arena_slice()
    }
    fn max_window_slots(&self) -> usize {
        self.total_slots()
    }
    fn window_slice(&self, base: SlotId, count: usize) -> Result<gpu_compute::TypedSlice<'_, u8>> {
        self.window_slice(base, count)
    }
    fn locate_slot(&self, slot: SlotId) -> Result<SlotLocation<'_>> {
        if slot.get() >= self.total_slots() {
            return Err(StreamError::InvalidSlot {
                slot,
                capacity: self.total_slots(),
            });
        }
        let buffer = self.arena_slice()?;
        Ok(SlotLocation {
            chunk_idx: 0,
            local_slot: slot,
            buffer,
        })
    }
    fn write_slot(&self, slot: SlotId, data: &[u8]) -> Result<()> {
        self.write_slot(slot, data)
    }
    fn write_slot_with(
        &self,
        slot: SlotId,
        expected_bytes: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<usize> {
        self.write_slot_with(slot, expected_bytes, writer)
    }
    fn write_slot_range(&self, slot: SlotId, offset: usize, data: &[u8]) -> Result<()> {
        self.write_slot_range(slot, offset, data)
    }
    fn write_slot_range_with(
        &self,
        slot: SlotId,
        offset: usize,
        len: usize,
        writer: &mut dyn FnMut(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        self.write_slot_range_with(slot, offset, len, writer)
    }
    fn write_slot_bundle(
        &self,
        slot: SlotId,
        bundle: &crate::store::ExpertBundleRef<'_>,
    ) -> Result<usize> {
        self.write_slot_bundle(slot, bundle)
    }
    fn read_slot(&self, slot: SlotId, out: &mut [u8]) -> Result<()> {
        self.read_slot(slot, out)
    }
    fn is_overflow_zeroed(&self) -> Result<bool> {
        self.is_overflow_zeroed()
    }
    fn zero_slot(&self, slot: SlotId) -> Result<()> {
        self.zero_slot(slot)
    }
    fn is_mapped(&self) -> bool {
        self.is_mapped()
    }
    fn supports_upload_timeline_gate(&self) -> bool {
        self.supports_upload_timeline_gate()
    }
    fn memory_priority(&self) -> gpu_compute::device::MemoryPriority {
        self.memory_priority()
    }
    fn device_buffer(&self) -> Option<&std::sync::Arc<dyn gpu_compute::DeviceBuffer>> {
        self.device_buffer()
    }
    fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch()
    }
}

impl crate::slots::VulkanSlotPool {
    /// Promote `(layer_idx, expert_id)` into Tier-1 `SlotPool` at `slot`, immediately evicting/unmapping
    /// its Tier-2 `RssFile` page and demoting any displaced warm expert into Tier-2 (`L103.C.1`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if `slot` is invalid, writing `bundle_data` fails, or `source.advise` fails.
    pub fn promote_expert_to_tier1(
        &self,
        layer_idx: usize,
        expert_id: u32,
        slot: SlotId,
        bundle_data: Option<&[u8]>,
        source: Option<(&dyn ByteSource, std::ops::Range<usize>)>,
    ) -> Result<Option<(usize, u32)>> {
        if self.is_overflow(slot) || slot.get() >= self.admitted() {
            return Err(StreamError::InvalidSlot {
                slot,
                capacity: self.admitted(),
            });
        }
        if let Some(bytes) = bundle_data {
            self.write_slot(slot, bytes)?;
        }
        self.tier_state
            .write()
            .map_err(|e| StreamError::IoTask(format!("DisjointTierState lock poisoned: {e}")))?
            .promote_to_tier1(layer_idx, expert_id, slot, source)
    }

    /// Evict a warm expert `(layer_idx, expert_id)` from Tier-1 `SlotPool` and demote it into
    /// the Tier-2 `RssFile` bundle cache (`L103.C.1`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if clearing the slot or `source.advise` fails.
    pub fn evict_expert_from_tier1(
        &self,
        layer_idx: usize,
        expert_id: u32,
        source: Option<(&dyn ByteSource, std::ops::Range<usize>)>,
    ) -> Result<Option<SlotId>> {
        let freed_slot = self
            .tier_state
            .write()
            .map_err(|e| StreamError::IoTask(format!("DisjointTierState lock poisoned: {e}")))?
            .evict_from_tier1_to_tier2(layer_idx, expert_id, source)?;
        if let Some(slot) = freed_slot {
            self.zero_slot(slot)?;
        }
        Ok(freed_slot)
    }

    /// Seed an expert `(layer_idx, expert_id)` into the Tier-2 `RssFile` bundle cache if not in Tier-1 (`L103.C.1`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the tier state lock is poisoned.
    pub fn seed_tier2_expert(&self, layer_idx: usize, expert_id: u32) -> Result<bool> {
        Ok(self
            .tier_state
            .write()
            .map_err(|e| StreamError::IoTask(format!("DisjointTierState lock poisoned: {e}")))?
            .insert_tier2_warm(layer_idx, expert_id))
    }

    /// Configure the maximum number of bundles held in Tier-2 `RssFile` (`L103.C.1`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the tier state lock is poisoned.
    pub fn set_tier2_capacity_bundles(&self, capacity_bundles: usize) -> Result<()> {
        self.tier_state
            .write()
            .map_err(|e| StreamError::IoTask(format!("DisjointTierState lock poisoned: {e}")))?
            .set_tier2_capacity_bundles(capacity_bundles);
        Ok(())
    }

    /// Apply [`TierBudgetTargets`] computed by [`AdaptiveBudgetController::recompute_tier_targets`] (`L103.C.1`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the tier state lock is poisoned.
    pub fn apply_tier_budget_targets(
        &self,
        targets: &TierBudgetTargets,
        bundle_bytes: usize,
    ) -> Result<()> {
        let target_slots = targets
            .slot_pool_slots(self.stride_bytes.max(1))
            .min(self.num_slots);
        self.set_admitted(target_slots);
        let target_bundles = targets.rss_file_bundles(bundle_bytes.max(1));
        self.set_tier2_capacity_bundles(target_bundles)
    }

    /// Snapshot of all `(layer_idx, expert_id)` pairs currently resident in Tier-1 `SlotPool`.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the tier state lock is poisoned.
    pub fn tier1_set(&self) -> Result<BTreeSet<(usize, u32)>> {
        Ok(self
            .tier_state
            .read()
            .map_err(|e| StreamError::IoTask(format!("DisjointTierState lock poisoned: {e}")))?
            .tier1_set()
            .clone())
    }

    /// Snapshot of all `(layer_idx, expert_id)` pairs currently cached in Tier-2 `RssFile`.
    ///
    /// # Errors
    /// Returns [`StreamError`] if the tier state lock is poisoned.
    pub fn tier2_set(&self) -> Result<BTreeSet<(usize, u32)>> {
        Ok(self
            .tier_state
            .read()
            .map_err(|e| StreamError::IoTask(format!("DisjointTierState lock poisoned: {e}")))?
            .tier2_set()
            .clone())
    }

    /// Return `tier1_set.intersection(&tier2_set).count()` (strictly `0` under inclusive-disjoint discipline).
    ///
    /// # Errors
    /// Returns [`StreamError`] if the tier state lock is poisoned.
    pub fn tier_intersection_count(&self) -> Result<usize> {
        Ok(self
            .tier_state
            .read()
            .map_err(|e| StreamError::IoTask(format!("DisjointTierState lock poisoned: {e}")))?
            .intersection_count())
    }
}

/// Win32 `CreateMemoryResourceNotification(LowMemoryResourceNotification)` memory-pressure source (`L111.A.3`).
#[derive(Debug)]
pub struct WindowsResourceNotification {
    #[cfg(windows)]
    handle: usize,
    simulated_low_memory: std::sync::atomic::AtomicBool,
}

impl WindowsResourceNotification {
    /// Open a Win32 `LowMemoryResourceNotification` kernel object (`CreateMemoryResourceNotification(0)`).
    #[must_use]
    #[cfg(windows)]
    pub fn new() -> Self {
        unsafe extern "system" {
            fn CreateMemoryResourceNotification(notification_type: i32) -> *mut core::ffi::c_void;
        }
        const LOW_MEMORY_RESOURCE_NOTIFICATION: i32 = 0;
        // SAFETY: `LOW_MEMORY_RESOURCE_NOTIFICATION` (0) is the standard Win32 enum constant.
        let raw_handle =
            unsafe { CreateMemoryResourceNotification(LOW_MEMORY_RESOURCE_NOTIFICATION) };
        Self {
            handle: raw_handle as usize,
            simulated_low_memory: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Construct a [`WindowsResourceNotification`] on non-Windows targets for cross-platform testing.
    #[must_use]
    #[cfg(not(windows))]
    pub const fn new() -> Self {
        Self {
            simulated_low_memory: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Override the simulated low-memory state (used in unit tests on non-Windows hosts).
    pub fn set_simulated_low_memory(&self, low_memory: bool) {
        self.simulated_low_memory
            .store(low_memory, std::sync::atomic::Ordering::Release);
    }
}

impl Default for WindowsResourceNotification {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(windows)]
impl Drop for WindowsResourceNotification {
    fn drop(&mut self) {
        unsafe extern "system" {
            fn CloseHandle(h_object: *mut core::ffi::c_void) -> i32;
        }
        if self.handle != 0 {
            // SAFETY: `self.handle` was returned by `CreateMemoryResourceNotification` and is non-null.
            let closed = unsafe { CloseHandle(self.handle as *mut core::ffi::c_void) };
            if closed == 0 {
                tracing::warn!("CloseHandle failed for WindowsResourceNotification");
            }
        }
    }
}

impl flm_common::policy::PressureSource for WindowsResourceNotification {
    fn poll_pressure(&self) -> flm_common::policy::MemoryPressure {
        if self
            .simulated_low_memory
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return flm_common::policy::classify_windows_resource_notification(true, 1);
        }
        #[cfg(windows)]
        {
            unsafe extern "system" {
                fn QueryMemoryResourceNotification(
                    resource_notification_handle: *mut core::ffi::c_void,
                    resource_state: *mut i32,
                ) -> i32;
            }
            if self.handle != 0 {
                let mut signaled: i32 = 0;
                // SAFETY: `self.handle` is a valid notification handle and `signaled` is stack-allocated.
                let ok = unsafe {
                    QueryMemoryResourceNotification(
                        self.handle as *mut core::ffi::c_void,
                        &raw mut signaled,
                    )
                };
                return flm_common::policy::classify_windows_resource_notification(
                    ok != 0,
                    signaled,
                );
            }
        }
        flm_common::policy::classify_windows_resource_notification(true, 0)
    }
}
