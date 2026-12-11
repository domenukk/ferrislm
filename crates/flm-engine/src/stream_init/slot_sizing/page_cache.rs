//! Post-preload `RssFile` page-cache eviction policy and startup `MemAvailable` dip resilience.

use flm_model::model::Model;

/// Minimum host memory headroom (`2 GiB`) required to issue `Advice::WillNeed` on host-resident
/// `word_embeddings` mappings on non-mobile platforms.
pub const MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Maximum bounded `/proc/meminfo` resamples after trunk page-cache reclaim during a transient
/// startup `MemAvailable` dip (`L183.C`).
pub const STARTUP_DIP_RESAMPLE_ATTEMPTS: usize = 3;

/// Delay in milliseconds between bounded startup dip resamples (`25 ms`, `L183.C`).
pub const STARTUP_DIP_RESAMPLE_DELAY_MS: u64 = 25;

const PROC_MEMINFO_CACHED_PREFIX: &str = "Cached:";
const PROC_MEMINFO_SHMEM_PREFIX: &str = "Shmem:";
const PROC_MEMINFO_SRECLAIMABLE_PREFIX: &str = "SReclaimable:";
const PROC_STATUS_VM_SWAP_PREFIX: &str = "VmSwap:";
#[cfg(any(target_os = "linux", target_os = "android"))]
const PROC_SELF_STATUS_PATH: &str = "/proc/self/status";

/// Inputs governing post-preload `SafeTensors` `RssFile` duplicate eviction and Tier-2 warmup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostPreloadPageCacheInputs {
    /// Number of experts written into the Tier-1 GPU `SlotPool` during preload.
    pub preloaded_experts: usize,
    /// Total routed experts across all active MoE layers.
    pub total_experts: usize,
    /// Byte stride of a single expert bundle.
    pub slot_bytes: usize,
    /// Probed host `MemAvailable` in bytes after preload (`None` when unavailable).
    pub post_preload_avail_bytes: Option<u64>,
    /// Host safety watermark in bytes.
    pub safety_watermark_bytes: u64,
    /// Whether `StreamOptions::warm_on_start` requested Tier-2 OS page-cache warming.
    pub warm_on_start: bool,
    /// Whether the target OS kills over-budget processes based on `PSS` / `phys_footprint`
    /// (`Android` `lmkd` / `ActivityManager`, `iOS` `Jetsam`).
    pub os_memory_killer_platform: bool,
    /// Whether `word_embeddings` is already uploaded on GPU (`GraphWeights`) or tied to `lm_head`.
    pub gpu_or_tied_word_embeddings: bool,
}

/// Scope of post-preload `SafeTensors` `RssFile` duplicate eviction (`Advice::DontNeed`, `L195.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostPreloadEvictScope {
    /// Do not issue `Advice::DontNeed` on expert archive mappings.
    None,
    /// Evict ONLY the byte ranges of already-preloaded Tier-1 experts (plus GPU-uploaded
    /// `lm_head` / `word_embeddings`), preserving all unplaced Tier-2 experts in the OS page cache.
    PreloadedRangesOnly,
    /// Evict the entire `SafeTensors` archive (`advise_all(Advice::DontNeed)`): used when
    /// `is_fully_resident`, `cannot_cache_all_unplaced`, or `os_memory_killer_platform`.
    FullArchive,
}

/// Post-preload `RssFile` eviction and Tier-2 warmup actions derived from [`PostPreloadPageCacheInputs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostPreloadPageCacheActions {
    /// Evict mapped `SafeTensors` pages (`Advice::DontNeed`) to drop duplicate Tier-1 / spine `RssFile`.
    pub evict_duplicate_rss_file: bool,
    /// Exact archive eviction scope (`None`, `PreloadedRangesOnly`, or `FullArchive`).
    pub evict_scope: PostPreloadEvictScope,
    /// Warm disjoint unplaced experts into the Tier-2 OS page cache (`RssFile`).
    pub warm_disjoint_page_cache: bool,
    /// Issue `Advice::WillNeed` on host-resident `word_embeddings`.
    pub warm_host_word_embeddings: bool,
}

/// Pure policy determining post-preload `RssFile` duplicate eviction and disjoint Tier-2 warmup.
///
/// On `os_memory_killer_platform` (`Android` / `iOS`), unified-memory (`!inputs.warm_on_start`),
/// RAM-constrained hosts (`cannot_cache_all_unplaced`), or fully-resident preloads, evicts the
/// full archive ([`PostPreloadEvictScope::FullArchive`]). On non-Android discrete-GPU desktop hosts
/// with ample `MemAvailable` (`inputs.warm_on_start`), restricts `DontNeed` strictly to
/// already-preloaded expert ranges ([`PostPreloadEvictScope::PreloadedRangesOnly`]) so unplaced
/// Tier-2 experts stay warm in the OS page cache (`0` SSD major page faults).
#[must_use]
pub const fn derive_post_preload_page_cache_actions(
    inputs: PostPreloadPageCacheInputs,
) -> PostPreloadPageCacheActions {
    let is_fully_resident =
        inputs.total_experts > 0 && inputs.preloaded_experts >= inputs.total_experts;
    let unplaced_experts = inputs
        .total_experts
        .saturating_sub(inputs.preloaded_experts);
    let unplaced_bytes = (unplaced_experts as u64).saturating_mul(inputs.slot_bytes as u64);
    let cannot_cache_all_unplaced = match inputs.post_preload_avail_bytes {
        Some(avail) => avail.saturating_sub(inputs.safety_watermark_bytes) < unplaced_bytes,
        None => false,
    };
    let evict_scope = if is_fully_resident
        || cannot_cache_all_unplaced
        || inputs.os_memory_killer_platform
        || (!inputs.warm_on_start && inputs.preloaded_experts > 0)
    {
        PostPreloadEvictScope::FullArchive
    } else if inputs.preloaded_experts > 0 {
        PostPreloadEvictScope::PreloadedRangesOnly
    } else {
        PostPreloadEvictScope::None
    };
    let evict_duplicate_rss_file = !matches!(evict_scope, PostPreloadEvictScope::None);
    let warm_disjoint_page_cache = !inputs.os_memory_killer_platform
        && !is_fully_resident
        && !cannot_cache_all_unplaced
        && inputs.warm_on_start;
    let warm_host_word_embeddings = !inputs.os_memory_killer_platform
        && !inputs.gpu_or_tied_word_embeddings
        && match inputs.post_preload_avail_bytes {
            Some(avail) => {
                avail
                    >= inputs
                        .safety_watermark_bytes
                        .saturating_add(MIN_MEM_AVAILABLE_FOR_EMBED_WILLNEED_BYTES)
            }
            None => false,
        };
    PostPreloadPageCacheActions {
        evict_duplicate_rss_file,
        evict_scope,
        warm_disjoint_page_cache,
        warm_host_word_embeddings,
    }
}

fn parse_proc_kib_field_bytes(text: &str, prefix: &str) -> u64 {
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(prefix)
            && let Some(tok) = rest.split_whitespace().next()
        {
            match tok.parse::<u64>() {
                Ok(kib) => return kib.saturating_mul(flm_common::sys_mem::KIB_TO_BYTES),
                Err(err) => {
                    tracing::debug!(
                        prefix,
                        token = tok,
                        error = %err,
                        "Failed parsing /proc KiB field"
                    );
                }
            }
        }
    }
    0
}

/// Parse clean reclaimable file page-cache bytes (`(Cached - Shmem) + SReclaimable`) from
/// `/proc/meminfo` text (`L183.C`).
#[must_use]
pub fn parse_proc_meminfo_reclaimable_file_cache_bytes(meminfo: &str) -> u64 {
    let cached = parse_proc_kib_field_bytes(meminfo, PROC_MEMINFO_CACHED_PREFIX);
    let shmem = parse_proc_kib_field_bytes(meminfo, PROC_MEMINFO_SHMEM_PREFIX);
    let sreclaimable = parse_proc_kib_field_bytes(meminfo, PROC_MEMINFO_SRECLAIMABLE_PREFIX);
    cached.saturating_sub(shmem).saturating_add(sreclaimable)
}

/// Parse process swap footprint (`VmSwap`) in bytes from `/proc/self/status` text (`L183.C`).
#[must_use]
pub fn parse_proc_status_vm_swap_bytes(status: &str) -> u64 {
    parse_proc_kib_field_bytes(status, PROC_STATUS_VM_SWAP_PREFIX)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn probe_dip_reclaim_and_resample(
    model: &Model,
    instant_avail_bytes: u64,
    planned_usable_bytes: u64,
    mobile_budget: bool,
) -> (u64, u64, u64, u64) {
    if mobile_budget || instant_avail_bytes.saturating_mul(2) < planned_usable_bytes {
        model.lm_head.advise_archive_dontneed();
        if let Some(store) = &model.expert_store {
            if let Err(err) = store
                .safetensors()
                .advise_all(flm_safetensors::Advice::DontNeed)
            {
                tracing::debug!(error = %err, "Advisory DontNeed during startup dip returned warning");
            }
        } else {
            let advised_gguf =
                super::gguf_mapped::advise_zero_copy_mapped_routed_experts_dontneed(model);
            if advised_gguf > 0 {
                tracing::debug!(
                    advised_gguf,
                    "Evicted zero-copy mapped GGUF expert pages during startup MemAvailable dip"
                );
            }
        }
    } else {
        model.lm_head.w_q.advise_range_dontneed();
        model.lm_head.scales.advise_range_dontneed();
        model.lm_head.biases.advise_range_dontneed();
    }
    let mut peak = instant_avail_bytes;
    for _ in 0..STARTUP_DIP_RESAMPLE_ATTEMPTS {
        std::thread::sleep(std::time::Duration::from_millis(
            STARTUP_DIP_RESAMPLE_DELAY_MS,
        ));
        match flm_stream::read_mem_available_bytes() {
            Ok(sample) => {
                peak = peak.max(sample);
                if !flm_common::memory_budget::is_live_avail_dipped(peak, planned_usable_bytes) {
                    break;
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed resampling MemAvailable during startup dip");
                break;
            }
        }
    }
    let reclaimable = std::fs::read_to_string(flm_common::sys_mem::PROC_MEMINFO_PATH).map_or_else(
        |err| {
            tracing::debug!(error = %err, "Failed reading /proc/meminfo for dip resilience");
            0
        },
        |text| parse_proc_meminfo_reclaimable_file_cache_bytes(&text),
    );
    let vm_swap = std::fs::read_to_string(PROC_SELF_STATUS_PATH).map_or_else(
        |err| {
            tracing::debug!(error = %err, "Failed reading /proc/self/status for VmSwap check");
            0
        },
        |text| parse_proc_status_vm_swap_bytes(&text),
    );
    let anon = flm_stream::adaptive::read_proc_self_rss_anon_bytes().unwrap_or_else(|err| {
        tracing::debug!(error = %err, "Failed reading RssAnon during startup dip");
        0
    });
    (peak, reclaimable, vm_swap, anon)
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
const fn probe_dip_reclaim_and_resample(
    _model: &Model,
    instant_avail_bytes: u64,
    _planned_usable_bytes: u64,
    _mobile_budget: bool,
) -> (u64, u64, u64, u64) {
    (instant_avail_bytes, 0, 0, 0)
}

pub(super) fn stabilize_live_os_avail_on_startup_dip(
    model: &Model,
    instant_avail_bytes: u64,
    total_ram_bytes: u64,
    planned_usable_bytes: u64,
    mobile_budget: bool,
) -> u64 {
    if !flm_common::memory_budget::is_live_avail_dipped(instant_avail_bytes, planned_usable_bytes) {
        return instant_avail_bytes;
    }
    let (resampled_peak_avail_bytes, reclaimable_file_cache_bytes, process_vm_swap_bytes, rss_anon) =
        probe_dip_reclaim_and_resample(
            model,
            instant_avail_bytes,
            planned_usable_bytes,
            mobile_budget,
        );
    let gpu_allocated = model
        .context
        .memory_usage()
        .map_or(0, |u| u.allocated_bytes);
    let resolution = flm_common::memory_budget::resolve_dip_resilient_live_avail_bytes(
        &flm_common::memory_budget::LiveMemoryDipInput {
            instant_avail_bytes,
            resampled_peak_avail_bytes,
            reclaimable_file_cache_bytes,
            total_ram_bytes,
            committed_process_bytes: rss_anon.saturating_add(gpu_allocated),
            process_vm_swap_bytes,
            planned_usable_bytes,
        },
    );
    tracing::info!(
        instant_avail_bytes,
        resampled_peak_avail_bytes,
        reclaimable_file_cache_bytes,
        process_vm_swap_bytes,
        recovered_by_resample_bytes = resolution.recovered_by_resample_bytes,
        reclaimable_cache_credit_bytes = resolution.reclaimable_cache_credit_bytes,
        effective_avail_bytes = resolution.effective_avail_bytes,
        hard_ceiling_bytes = resolution.hard_ceiling_bytes,
        planned_usable_bytes,
        "Stabilized post-trunk MemAvailable against transient startup dip"
    );
    resolution.effective_avail_bytes
}
