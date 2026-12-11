//! Centralized host system memory probing, `/proc/meminfo` parsing, and memory pressure detection.
//!
//! Consolidates `/proc/meminfo` (Linux/Android), Mach `host_statistics64` (Darwin),
//! and `GlobalMemoryStatusEx` (Windows) probing into a single unified probe (`L76.B.5`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::{
    Error, Result,
    policy::{MIN_HOST_RESERVE_BYTES, MemoryPressure},
};

/// Linux/Android procfs path for system memory counters.
pub const PROC_MEMINFO_PATH: &str = "/proc/meminfo";

/// Line prefix for total physical memory in `/proc/meminfo`.
pub const MEM_TOTAL_PREFIX: &str = "MemTotal:";

/// Line prefix for available physical memory in `/proc/meminfo`.
pub const MEM_AVAILABLE_PREFIX: &str = "MemAvailable:";

/// Line prefix for unallocated free physical pages in `/proc/meminfo`.
pub const MEM_FREE_PREFIX: &str = "MemFree:";

/// Conversion factor from KiB (`kB` in `/proc/meminfo`) to bytes.
pub const KIB_TO_BYTES: u64 = 1024;

/// Default baseline fallback total RAM bytes on non-Linux hosts (`16 GiB`).
pub const BASELINE_FALLBACK_TOTAL_RAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Default baseline fallback available RAM bytes on non-Linux hosts (`8 GiB`).
pub const BASELINE_FALLBACK_AVAILABLE_RAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Proportional threshold for moderate memory pressure (`20%` available).
const PRESSURE_MODERATE_RATIO_PERCENT: u64 = 20;

/// Proportional threshold for critical memory pressure (`10%` available).
const PRESSURE_CRITICAL_RATIO_PERCENT: u64 = 10;

/// Percent denominator.
const PERCENT_DENOMINATOR: u64 = 100;

/// Error message indicating memory probing is unsupported on wasm32.
pub const ERR_WASM_MEMINFO_UNSUPPORTED: &str =
    "probing host memory via /proc/meminfo is unsupported on wasm32";

static SIMULATED_MEM_AVAILABLE_ACTIVE: AtomicBool = AtomicBool::new(false);
static SIMULATED_MEM_AVAILABLE_BYTES: AtomicU64 = AtomicU64::new(0);
static HOST_REPORTED_TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);
static HOST_REPORTED_AVAILABLE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Record the memory an embedding host reports for a process that cannot probe the operating
/// system itself, such as a browser tab (wasm has neither `/proc/meminfo` nor Mach statistics).
///
/// Memory probes return it where no OS probe exists. `total_bytes == 0` clears it.
pub fn set_host_reported_memory(total_bytes: u64, available_bytes: u64) {
    HOST_REPORTED_AVAILABLE_BYTES.store(available_bytes.min(total_bytes), Ordering::SeqCst);
    HOST_REPORTED_TOTAL_BYTES.store(total_bytes, Ordering::SeqCst);
}

/// Memory recorded through [`set_host_reported_memory`], if any.
#[must_use]
pub fn host_reported_memory() -> Option<SysMemInfo> {
    let total_bytes = HOST_REPORTED_TOTAL_BYTES.load(Ordering::SeqCst);
    (total_bytes > 0).then(|| {
        let available_bytes = HOST_REPORTED_AVAILABLE_BYTES
            .load(Ordering::SeqCst)
            .min(total_bytes);
        SysMemInfo {
            total_bytes,
            available_bytes,
            free_bytes: available_bytes,
        }
    })
}

/// Snapshot of host operating system physical memory counters in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct SysMemInfo {
    /// Total physical RAM installed in the host system.
    pub total_bytes: u64,
    /// Memory currently available for allocation without swapping.
    pub available_bytes: u64,
    /// Unallocated free memory pages.
    pub free_bytes: u64,
}

impl SysMemInfo {
    /// Construct a new memory snapshot with explicit bytes.
    #[must_use]
    pub const fn new(total_bytes: u64, available_bytes: u64, free_bytes: u64) -> Self {
        Self {
            total_bytes,
            available_bytes,
            free_bytes,
        }
    }

    /// Derive the [`MemoryPressure`] classification for this memory snapshot.
    #[must_use]
    pub fn pressure(&self) -> MemoryPressure {
        if self.total_bytes == 0 {
            return MemoryPressure::Normal;
        }

        let critical_cutoff = self
            .total_bytes
            .saturating_mul(PRESSURE_CRITICAL_RATIO_PERCENT)
            .div_euclid(PERCENT_DENOMINATOR);
        let floor = MIN_HOST_RESERVE_BYTES;
        let effective_critical = critical_cutoff.max(floor);

        if self.available_bytes <= effective_critical {
            return MemoryPressure::Critical;
        }

        let moderate_cutoff = self
            .total_bytes
            .saturating_mul(PRESSURE_MODERATE_RATIO_PERCENT)
            .div_euclid(PERCENT_DENOMINATOR);

        if self.available_bytes <= moderate_cutoff {
            return MemoryPressure::Moderate;
        }

        MemoryPressure::Normal
    }

    /// Construct a [`ReclaimableMemoryBreakdown`] from this snapshot and explicit kernel/peer counters (`L115.E.1`).
    #[must_use]
    pub const fn with_reclaimable_counters(
        self,
        wired_kernel_bytes: u64,
        active_peer_anon_bytes: u64,
    ) -> ReclaimableMemoryBreakdown {
        ReclaimableMemoryBreakdown::new(
            self.total_bytes,
            self.available_bytes,
            wired_kernel_bytes,
            active_peer_anon_bytes,
        )
    }
}

/// Detailed host physical & reclaimable memory breakdown (`L115.E.1`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub struct ReclaimableMemoryBreakdown {
    /// Physical `MemTotal` (clamped to `cgroup v2` `memory.max`).
    pub total_bytes: u64,
    /// Immediate swap-free available RAM (`MemAvailable` / `os_proc_available_memory`).
    pub instant_available_bytes: u64,
    /// Non-reclaimable kernel + GPU driver + wired pages (`Slab - SReclaimable + KernelStack + PageTables` on Linux/Android; `vm_stat.wire_count` on macOS).
    pub wired_kernel_bytes: u64,
    /// Active anonymous + compressed pages belonging to *other* foreground/desktop processes (`Active(anon) + VmSwap - self_rss_anon` on Linux; `active_count + compressor_page_count - self_footprint` on macOS).
    pub active_peer_anon_bytes: u64,
    /// Maximum RAM the OS can hand to `ferrisLM` by evicting clean page cache + `oom_score_adj >= 700` background cached apps (`total_bytes - wired_kernel_bytes - min_os_floor_bytes`).
    pub reclaimable_ceiling_bytes: u64,
}

/// Canonical type alias for [`ReclaimableMemoryBreakdown`] (`L115.E.1`).
pub type ReclaimableMemoryPool = ReclaimableMemoryBreakdown;

impl ReclaimableMemoryBreakdown {
    /// Construct a [`ReclaimableMemoryBreakdown`] and compute `reclaimable_ceiling_bytes` (`L115.E.1`).
    #[must_use]
    pub const fn new(
        total_bytes: u64,
        instant_available_bytes: u64,
        wired_kernel_bytes: u64,
        active_peer_anon_bytes: u64,
    ) -> Self {
        let ceiling = total_bytes
            .saturating_sub(wired_kernel_bytes)
            .saturating_sub(MIN_HOST_RESERVE_BYTES);
        let reclaimable_ceiling_bytes = if ceiling > instant_available_bytes {
            ceiling
        } else {
            instant_available_bytes
        };
        Self {
            total_bytes,
            instant_available_bytes,
            wired_kernel_bytes,
            active_peer_anon_bytes,
            reclaimable_ceiling_bytes,
        }
    }

    /// Override `reclaimable_ceiling_bytes` explicitly (`L115.E.1`).
    #[must_use]
    pub const fn with_reclaimable_ceiling(mut self, reclaimable_ceiling_bytes: u64) -> Self {
        self.reclaimable_ceiling_bytes = reclaimable_ceiling_bytes;
        self
    }

    /// Derive a baseline [`ReclaimableMemoryBreakdown`] from a [`crate::policy::MemoryProfile`] (`L115.E.1`).
    #[must_use]
    pub const fn from_memory_profile(profile: &crate::policy::MemoryProfile) -> Self {
        Self::new(
            profile.total_ram_bytes,
            profile.available_budget_bytes,
            0,
            0,
        )
    }

    /// Compute the usable memory pool in bytes for `mode`, `host_reserve_bytes`, and optional `max_total_cap` (`L115.E.1`).
    #[must_use]
    pub fn compute_usable_pool(
        &self,
        mode: flm_config::MemoryCoexistenceMode,
        host_reserve_bytes: u64,
        max_total_cap: Option<u64>,
    ) -> u64 {
        let raw_pool = match mode {
            flm_config::MemoryCoexistenceMode::MaxPerformance => {
                let already_deducted_floor = self
                    .total_bytes
                    .saturating_sub(self.wired_kernel_bytes)
                    .saturating_sub(self.reclaimable_ceiling_bytes)
                    .min(MIN_HOST_RESERVE_BYTES);
                let remaining_reserve = host_reserve_bytes.saturating_sub(already_deducted_floor);
                self.reclaimable_ceiling_bytes
                    .saturating_sub(remaining_reserve)
            }
            flm_config::MemoryCoexistenceMode::BalancedAuto => {
                // 85% of active peer anonymous footprint kept untouched in physical RAM.
                let peer_anon_protected =
                    u64::try_from((u128::from(self.active_peer_anon_bytes) * 85).div_ceil(100))
                        .unwrap_or(self.active_peer_anon_bytes);
                let reclaimable_after_peers = self
                    .total_bytes
                    .saturating_sub(self.wired_kernel_bytes)
                    .saturating_sub(peer_anon_protected)
                    .saturating_sub(host_reserve_bytes);
                self.instant_available_bytes.max(reclaimable_after_peers)
            }
            flm_config::MemoryCoexistenceMode::CoexistFriendly => self.instant_available_bytes,
        };
        if let Some(cap) = max_total_cap {
            raw_pool.min(cap)
        } else {
            raw_pool
        }
    }
}

/// Configure a simulated available memory override in bytes for deterministic testing.
///
/// Passing `Some(bytes)` forces memory probes to return `bytes`.
/// Passing `None` restores live OS memory probing.
pub fn set_simulated_mem_available(override_bytes: Option<u64>) {
    match override_bytes {
        Some(bytes) => {
            SIMULATED_MEM_AVAILABLE_BYTES.store(bytes, Ordering::SeqCst);
            SIMULATED_MEM_AVAILABLE_ACTIVE.store(true, Ordering::SeqCst);
        }
        None => {
            SIMULATED_MEM_AVAILABLE_ACTIVE.store(false, Ordering::SeqCst);
        }
    }
}

/// Return the currently configured simulated available memory override, if active.
#[must_use]
pub fn simulated_mem_available() -> Option<u64> {
    if SIMULATED_MEM_AVAILABLE_ACTIVE.load(Ordering::SeqCst) {
        Some(SIMULATED_MEM_AVAILABLE_BYTES.load(Ordering::SeqCst))
    } else {
        None
    }
}

/// Parses a single numeric KiB field value from a `/proc/meminfo` line after the prefix.
fn parse_kib_line(rest: &str) -> Option<u64> {
    let token = rest.split_whitespace().next()?;
    match token.parse::<u64>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(token, error = %err, "failed to parse /proc/meminfo KiB value");
            None
        }
    }
}

/// Parses a specific named field in bytes from the text content of `/proc/meminfo`.
fn parse_meminfo_field_bytes(meminfo_text: &str, field_prefix: &str) -> Result<u64> {
    for line in meminfo_text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(field_prefix) {
            let token = rest.split_whitespace().next().ok_or_else(|| {
                Error::Config(format!(
                    "Missing numeric value after {field_prefix} in /proc/meminfo"
                ))
            })?;
            let kib: u64 = token.parse().map_err(|err| {
                Error::Config(format!(
                    "Failed to parse {field_prefix} value '{token}': {err}"
                ))
            })?;
            return kib.checked_mul(KIB_TO_BYTES).ok_or_else(|| {
                Error::Config(format!(
                    "{field_prefix} overflow converting {kib} KiB to bytes"
                ))
            });
        }
    }
    Err(Error::Config(format!(
        "{field_prefix} entry not found in /proc/meminfo"
    )))
}

/// Parse `MemTotal:` in bytes from the text content of `/proc/meminfo`.
///
/// # Errors
/// Returns [`Error::Config`] if `MemTotal:` is missing or invalid.
pub fn parse_mem_total_bytes(meminfo_text: &str) -> Result<u64> {
    parse_meminfo_field_bytes(meminfo_text, MEM_TOTAL_PREFIX)
}

/// Parse `MemAvailable:` in bytes from the text content of `/proc/meminfo`.
///
/// # Errors
/// Returns [`Error::Config`] if `MemAvailable:` is missing or invalid.
pub fn parse_mem_available_bytes(meminfo_text: &str) -> Result<u64> {
    parse_meminfo_field_bytes(meminfo_text, MEM_AVAILABLE_PREFIX)
}

/// Parse `MemFree:` in bytes from the text content of `/proc/meminfo`.
///
/// # Errors
/// Returns [`Error::Config`] if `MemFree:` is missing or invalid.
pub fn parse_mem_free_bytes(meminfo_text: &str) -> Result<u64> {
    parse_meminfo_field_bytes(meminfo_text, MEM_FREE_PREFIX)
}

/// Linux `cgroup v2` path for hard container memory limit in bytes (`"max"` when unlimited).
pub const CGROUP_V2_MEMORY_MAX_PATH: &str = "/sys/fs/cgroup/memory.max";

/// Linux `cgroup v2` path for current container memory usage in bytes.
pub const CGROUP_V2_MEMORY_CURRENT_PATH: &str = "/sys/fs/cgroup/memory.current";

/// Token indicating an unlimited `cgroup v2` `memory.max` ceiling.
pub const CGROUP_V2_UNLIMITED_TOKEN: &str = "max";

/// Parses a `cgroup v2` `memory.max` file payload into `Option<u64>` (`None` for `"max"` or unparseable).
#[must_use]
pub fn parse_cgroup_v2_memory_max(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(CGROUP_V2_UNLIMITED_TOKEN) {
        return None;
    }
    match trimmed.parse::<u64>() {
        Ok(val) if val > 0 => Some(val),
        Ok(_) => None,
        Err(err) => {
            tracing::debug!(trimmed, error = %err, "failed to parse cgroup v2 memory.max");
            None
        }
    }
}

/// Parses a `cgroup v2` `memory.current` file payload into `Option<u64>`.
#[must_use]
pub fn parse_cgroup_v2_memory_current(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<u64>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(trimmed, error = %err, "failed to parse cgroup v2 memory.current");
            None
        }
    }
}

/// Clamps a host [`SysMemInfo`] snapshot to a Linux `cgroup v2` container ceiling (`L106.F.1`).
///
/// Sets `total_bytes = min(total_bytes, cgroup_max)` and
/// `available_bytes = min(available_bytes, cgroup_max.saturating_sub(cgroup_current))`.
#[must_use]
pub fn apply_cgroup_v2_ceiling(
    mem: SysMemInfo,
    cgroup_max_bytes: Option<u64>,
    cgroup_current_bytes: Option<u64>,
) -> SysMemInfo {
    let Some(cgroup_max) = cgroup_max_bytes.filter(|&m| m > 0) else {
        return mem;
    };
    let total_bytes = mem.total_bytes.min(cgroup_max);
    let cgroup_remaining = match cgroup_current_bytes {
        Some(current) => cgroup_max.saturating_sub(current),
        None => cgroup_max,
    };
    let available_bytes = mem.available_bytes.min(cgroup_remaining).min(total_bytes);
    let free_bytes = mem.free_bytes.min(available_bytes);
    SysMemInfo {
        total_bytes,
        available_bytes,
        free_bytes,
    }
}

/// Parses `/proc/meminfo` text together with optional `cgroup v2` `memory.max` and `memory.current`
/// payloads, clamping `total_bytes` and `available_bytes` to the container budget (`L106.F.1`).
#[must_use]
pub fn parse_proc_meminfo_with_cgroup_texts(
    meminfo_content: &str,
    cgroup_max_text: Option<&str>,
    cgroup_current_text: Option<&str>,
) -> Option<SysMemInfo> {
    let base = parse_proc_meminfo(meminfo_content)?;
    let cgroup_max = cgroup_max_text.and_then(parse_cgroup_v2_memory_max);
    let cgroup_current = cgroup_current_text.and_then(parse_cgroup_v2_memory_current);
    Some(apply_cgroup_v2_ceiling(base, cgroup_max, cgroup_current))
}

/// Probes host memory from explicit filesystem paths (`meminfo_path`, `cgroup_max_path`, `cgroup_current_path`)
/// for deterministic fixture testing (`L106.F.1`).
#[must_use]
pub fn probe_host_memory_from_paths(
    meminfo_path: &std::path::Path,
    cgroup_max_path: &std::path::Path,
    cgroup_current_path: &std::path::Path,
) -> Option<SysMemInfo> {
    let meminfo_content = match std::fs::read_to_string(meminfo_path) {
        Ok(content) => content,
        Err(err) => {
            tracing::debug!(path = %meminfo_path.display(), error = %err, "Failed to read meminfo path");
            return None;
        }
    };
    let cgroup_max_text = match std::fs::read_to_string(cgroup_max_path) {
        Ok(content) => Some(content),
        Err(err) => {
            tracing::debug!(path = %cgroup_max_path.display(), error = %err, "cgroup v2 memory.max not present");
            None
        }
    };
    let cgroup_current_text = match std::fs::read_to_string(cgroup_current_path) {
        Ok(content) => Some(content),
        Err(err) => {
            tracing::debug!(path = %cgroup_current_path.display(), error = %err, "cgroup v2 memory.current not present");
            None
        }
    };
    parse_proc_meminfo_with_cgroup_texts(
        &meminfo_content,
        cgroup_max_text.as_deref(),
        cgroup_current_text.as_deref(),
    )
}

/// Canonical parser for Linux/Android `/proc/meminfo` text into [`SysMemInfo`].
///
/// Requires `MemTotal:` and at least one of `MemAvailable:` or `MemFree:` to be present.
#[must_use]
pub fn parse_proc_meminfo(content: &str) -> Option<SysMemInfo> {
    let mut total_kb = None;
    let mut avail_kb = None;
    let mut free_kb = None;

    for line in content.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix(MEM_TOTAL_PREFIX) {
            total_kb = parse_kib_line(rest);
        } else if let Some(rest) = trimmed.strip_prefix(MEM_AVAILABLE_PREFIX) {
            avail_kb = parse_kib_line(rest);
        } else if let Some(rest) = trimmed.strip_prefix(MEM_FREE_PREFIX) {
            free_kb = parse_kib_line(rest);
        }
    }

    let total_bytes = total_kb.filter(|&kb| kb > 0)?.checked_mul(KIB_TO_BYTES)?;
    let free_bytes = free_kb.or(avail_kb)?.checked_mul(KIB_TO_BYTES)?;
    let available_bytes = avail_kb.or(free_kb)?.checked_mul(KIB_TO_BYTES)?;

    Some(SysMemInfo {
        total_bytes,
        available_bytes: available_bytes.min(total_bytes),
        free_bytes: free_bytes.min(total_bytes),
    })
}

/// Probe host operating system memory counters without placeholder fallbacks.
///
/// Returns `None` if the platform memory subsystem cannot be queried.
#[must_use]
pub fn probe_host_memory() -> Option<SysMemInfo> {
    if let Some(sim) = simulated_mem_available() {
        return Some(SysMemInfo {
            total_bytes: sim.max(BASELINE_FALLBACK_TOTAL_RAM_BYTES),
            available_bytes: sim,
            free_bytes: sim,
        });
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        static CGROUP_V2_AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let has_cgroup = *CGROUP_V2_AVAILABLE
            .get_or_init(|| std::path::Path::new(CGROUP_V2_MEMORY_MAX_PATH).exists());
        if has_cgroup {
            probe_host_memory_from_paths(
                std::path::Path::new(PROC_MEMINFO_PATH),
                std::path::Path::new(CGROUP_V2_MEMORY_MAX_PATH),
                std::path::Path::new(CGROUP_V2_MEMORY_CURRENT_PATH),
            )
        } else {
            let content = match std::fs::read_to_string(PROC_MEMINFO_PATH) {
                Ok(text) => text,
                Err(err) => {
                    tracing::debug!(error = %err, "Failed to read /proc/meminfo");
                    return None;
                }
            };
            parse_proc_meminfo(&content)
        }
    }

    #[cfg(target_vendor = "apple")]
    {
        crate::telemetry::probe_os_meminfo_bytes().map(|m| SysMemInfo {
            total_bytes: m.total_bytes,
            available_bytes: m.available_bytes,
            free_bytes: m.free_bytes,
        })
    }

    #[cfg(all(
        unix,
        not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
    ))]
    {
        crate::telemetry::probe_os_meminfo_bytes().map(|m| SysMemInfo {
            total_bytes: m.total_bytes,
            available_bytes: m.available_bytes,
            free_bytes: m.free_bytes,
        })
    }

    #[cfg(windows)]
    {
        crate::telemetry::probe_os_meminfo_bytes().map(|m| SysMemInfo {
            total_bytes: m.total_bytes,
            available_bytes: m.available_bytes,
            free_bytes: m.free_bytes,
        })
    }

    #[cfg(not(any(unix, windows)))]
    {
        host_reported_memory()
    }
}

/// Probes the byte budget for clean OS page-cache retention on positional-read (`FilePreadSource`)
/// weight files (`L170.B.1`).
///
/// Respects [`simulated_mem_available`] for deterministic tests (`3/5` of simulated available RAM).
/// On Apple targets (`iOS`/`macOS`), queries `vm_statistics64` directly via
/// [`crate::host_os::probe_apple_ubc_cache_budget_bytes`] because clean Unified Buffer Cache pages
/// are excluded from the iOS Jetsam `phys_footprint` limit.
#[must_use]
pub fn probe_pread_page_cache_budget_bytes() -> Option<u64> {
    if let Some(sim) = simulated_mem_available() {
        return Some(sim.saturating_mul(3).div_euclid(5));
    }
    #[cfg(target_vendor = "apple")]
    {
        crate::host_os::probe_apple_ubc_cache_budget_bytes()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        probe_host_memory().map(|m| m.available_bytes.saturating_mul(3).div_euclid(5))
    }
}

/// Read host available physical RAM in bytes, respecting active simulated overrides.
///
/// # Errors
/// Returns [`Error::Config`] on wasm32 without simulation or if reading fails on native.
pub fn read_mem_available_bytes() -> Result<u64> {
    if let Some(sim) = simulated_mem_available() {
        return Ok(sim);
    }

    #[cfg(target_arch = "wasm32")]
    {
        host_reported_memory()
            .map(|mem| mem.available_bytes)
            .ok_or_else(|| Error::Config(ERR_WASM_MEMINFO_UNSUPPORTED.to_owned()))
    }

    #[cfg(all(
        not(target_arch = "wasm32"),
        any(target_os = "linux", target_os = "android")
    ))]
    {
        if let Some(mem) = probe_host_memory() {
            return Ok(mem.available_bytes);
        }
        let content = std::fs::read_to_string(PROC_MEMINFO_PATH)
            .map_err(|err| Error::Config(format!("Failed to read {PROC_MEMINFO_PATH}: {err}")))?;
        parse_mem_available_bytes(&content)
    }

    #[cfg(all(
        not(target_arch = "wasm32"),
        not(any(target_os = "linux", target_os = "android"))
    ))]
    {
        probe_host_memory()
            .map(|m| m.available_bytes)
            .ok_or_else(|| Error::Config("Failed to probe host available memory".to_owned()))
    }
}

/// Read host total physical RAM in bytes, respecting active simulated overrides.
///
/// # Errors
/// Returns [`Error::Config`] on wasm32 without simulation or if reading fails on native.
pub fn read_mem_total_bytes() -> Result<u64> {
    if let Some(sim) = simulated_mem_available() {
        return Ok(sim.max(BASELINE_FALLBACK_TOTAL_RAM_BYTES));
    }

    #[cfg(target_arch = "wasm32")]
    {
        host_reported_memory()
            .map(|mem| mem.total_bytes)
            .ok_or_else(|| Error::Config(ERR_WASM_MEMINFO_UNSUPPORTED.to_owned()))
    }

    #[cfg(all(
        not(target_arch = "wasm32"),
        any(target_os = "linux", target_os = "android")
    ))]
    {
        if let Some(mem) = probe_host_memory() {
            return Ok(mem.total_bytes);
        }
        let content = std::fs::read_to_string(PROC_MEMINFO_PATH)
            .map_err(|err| Error::Config(format!("Failed to read {PROC_MEMINFO_PATH}: {err}")))?;
        parse_mem_total_bytes(&content)
    }

    #[cfg(all(
        not(target_arch = "wasm32"),
        not(any(target_os = "linux", target_os = "android"))
    ))]
    {
        probe_host_memory()
            .map(|m| m.total_bytes)
            .ok_or_else(|| Error::Config("Failed to probe host total memory".to_owned()))
    }
}

/// Read host free physical RAM in bytes, respecting active simulated overrides.
///
/// # Errors
/// Returns [`Error::Config`] on wasm32 without simulation or if reading fails on native.
pub fn read_mem_free_bytes() -> Result<u64> {
    if let Some(sim) = simulated_mem_available() {
        return Ok(sim);
    }

    #[cfg(target_arch = "wasm32")]
    {
        host_reported_memory()
            .map(|mem| mem.free_bytes)
            .ok_or_else(|| Error::Config(ERR_WASM_MEMINFO_UNSUPPORTED.to_owned()))
    }

    #[cfg(all(
        not(target_arch = "wasm32"),
        any(target_os = "linux", target_os = "android")
    ))]
    {
        let content = std::fs::read_to_string(PROC_MEMINFO_PATH)
            .map_err(|err| Error::Config(format!("Failed to read {PROC_MEMINFO_PATH}: {err}")))?;
        parse_mem_free_bytes(&content)
    }

    #[cfg(all(
        not(target_arch = "wasm32"),
        not(any(target_os = "linux", target_os = "android"))
    ))]
    {
        probe_host_memory()
            .map(|m| m.free_bytes)
            .ok_or_else(|| Error::Config("Failed to probe host free memory".to_owned()))
    }
}

/// Detect the current [`MemoryPressure`] level on the host system.
#[must_use]
pub fn detect_memory_pressure() -> MemoryPressure {
    let meminfo_pressure = if cfg!(target_os = "android") {
        MemoryPressure::Normal
    } else {
        probe_host_memory().map_or(MemoryPressure::Normal, |m| m.pressure())
    };
    let psi_source = crate::psi_monitor::default_pressure_source();
    let psi_snapshot = psi_source.poll_pressure(0);
    match (meminfo_pressure, psi_snapshot.pressure_level) {
        (MemoryPressure::Critical, _) | (_, MemoryPressure::Critical) => MemoryPressure::Critical,
        (MemoryPressure::Moderate, _) | (_, MemoryPressure::Moderate) => MemoryPressure::Moderate,
        (MemoryPressure::Normal, MemoryPressure::Normal) => MemoryPressure::Normal,
    }
}

/// Poll `/proc/pressure/memory` and `/proc/self/status` (`RssAnon + VmSwap + VmPin`) via [`crate::psi_monitor::PressureSource`] (`L110.H.1`).
#[must_use]
pub fn poll_android_psi_and_anon_swap(
    source: &dyn crate::psi_monitor::PressureSource,
    anon_budget_bytes: u64,
) -> crate::psi_monitor::PressurePollSnapshot {
    source.poll_pressure(anon_budget_bytes)
}

/// Environment variables checked in order when resolving the device or host name.
const HOSTNAME_ENV_VARS: &[&str] = &[
    "FLM_DEVICE_NAME",
    "DEVICE_NAME",
    "HOSTNAME",
    "COMPUTERNAME",
    "HOST",
];

/// Linux/Android kernel and `/etc` hostname paths.
const HOSTNAME_FS_PATHS: &[&str] = &["/proc/sys/kernel/hostname", "/etc/hostname"];

/// Hardware/`SoC`/DMI device model paths on Linux, Android, ARM64, and x86.
const HARDWARE_MODEL_FS_PATHS: &[&str] = &[
    "/sys/devices/soc0/machine",
    "/proc/device-tree/model",
    "/sys/class/dmi/id/product_name",
    "/sys/class/dmi/id/board_name",
];

/// Environment variables checked in order when resolving the OS username.
const USERNAME_ENV_VARS: &[&str] = &["USER", "LOGNAME", "USERNAME"];

/// Default fallback username when running in an anonymous mobile or browser sandbox.
const DEFAULT_SANDBOX_USERNAME: &str = "ferris";

fn is_meaningful_device_name(candidate: &str) -> bool {
    let trimmed = candidate.trim_matches(|c: char| c.is_whitespace() || c == '\0');
    !trimmed.is_empty()
        && !trimmed.eq_ignore_ascii_case("localhost")
        && !trimmed.eq_ignore_ascii_case("localhost.localdomain")
        && !trimmed.eq_ignore_ascii_case("unknown")
}

/// Queries the actual device or machine name dynamically at runtime across Linux, macOS,
/// Windows, Android, iOS, and Web (`wasm32`).
///
/// Resolution order:
/// 1. Explicit environment variables (`FLM_DEVICE_NAME`, `DEVICE_NAME`, `HOSTNAME`, `COMPUTERNAME`, `HOST`).
/// 2. OS `gethostname` / `GetComputerNameExW` via [`hostname::get`] on native targets (when not `"localhost"`).
/// 3. `/proc/sys/kernel/hostname` and `/etc/hostname` (when not `"localhost"`).
/// 4. Hardware `SoC` / Device-Tree / DMI model name (`/sys/devices/soc0/machine`, `/proc/device-tree/model`,
///    `/sys/class/dmi/id/product_name`, `/sys/class/dmi/id/board_name`) — e.g. on Android where the kernel
///    hostname defaults to `"localhost"`.
/// 5. `globalThis.location.hostname` or `globalThis.navigator.platform` on `wasm32`.
/// 6. Any raw value from `hostname::get()` or `std::env::consts::OS`.
#[must_use]
pub fn probe_device_hostname() -> String {
    for &var in HOSTNAME_ENV_VARS {
        match std::env::var(var) {
            Ok(val) if is_meaningful_device_name(&val) => {
                return val
                    .trim_matches(|c: char| c.is_whitespace() || c == '\0')
                    .to_owned();
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, var, "env var not set during probe_device_hostname");
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let raw_os_hostname = match hostname::get() {
        Ok(os_str) => {
            let lossy = os_str.to_string_lossy();
            let trimmed = lossy
                .trim_matches(|c: char| c.is_whitespace() || c == '\0')
                .to_owned();
            if is_meaningful_device_name(&trimmed) {
                return trimmed;
            }
            (!trimmed.is_empty()).then_some(trimmed)
        }
        Err(err) => {
            tracing::trace!(error = %err, "hostname::get unavailable during probe_device_hostname");
            None
        }
    };

    #[cfg(target_arch = "wasm32")]
    let raw_os_hostname: Option<String> = {
        let global = js_sys::global();
        let loc_host =
            match js_sys::Reflect::get(&global, &wasm_bindgen::JsValue::from_str("location")) {
                Ok(loc) => {
                    match js_sys::Reflect::get(&loc, &wasm_bindgen::JsValue::from_str("hostname")) {
                        Ok(v) => v.as_string(),
                        Err(err) => {
                            tracing::trace!(
                                ?err,
                                "globalThis.location.hostname unavailable on wasm32"
                            );
                            None
                        }
                    }
                }
                Err(err) => {
                    tracing::trace!(?err, "globalThis.location unavailable on wasm32");
                    None
                }
            };
        if let Some(ref h) = loc_host
            && is_meaningful_device_name(h)
        {
            return h.trim().to_owned();
        }
        loc_host.filter(|h| !h.trim().is_empty())
    };

    for &path in HOSTNAME_FS_PATHS
        .iter()
        .chain(HARDWARE_MODEL_FS_PATHS.iter())
    {
        match std::fs::read_to_string(path) {
            Ok(contents) if is_meaningful_device_name(&contents) => {
                return contents
                    .trim_matches(|c: char| c.is_whitespace() || c == '\0')
                    .to_owned();
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, path, "hostname/model path unavailable");
            }
        }
    }

    raw_os_hostname.unwrap_or_else(|| std::env::consts::OS.to_owned())
}

/// Queries the active OS username dynamically at runtime (`USER`, `LOGNAME`, `USERNAME`).
#[must_use]
pub fn probe_os_username() -> String {
    for &var in USERNAME_ENV_VARS {
        match std::env::var(var) {
            Ok(val) => {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return trimmed.to_owned();
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, var, "username env var not set");
            }
        }
    }
    DEFAULT_SANDBOX_USERNAME.to_owned()
}

/// Sanitizes a raw device or host name into a valid RFC-5322 email domain/host token.
#[must_use]
pub fn sanitize_hostname_for_email(raw_host: &str) -> String {
    let mut out = String::with_capacity(raw_host.len());
    let mut prev_dash = false;
    for ch in raw_host.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches(['-', '.']);
    if trimmed.is_empty() {
        std::env::consts::OS.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn parse_git_config_user_email(config_text: &str) -> Option<String> {
    let mut in_user_section = false;
    for line in config_text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('[')
            && let Some(section) = rest.strip_suffix(']')
        {
            let sec_name = section.split_whitespace().next().unwrap_or("");
            in_user_section = sec_name.eq_ignore_ascii_case("user");
            continue;
        }
        if in_user_section
            && let Some((key, val)) = trimmed.split_once('=')
            && key.trim().eq_ignore_ascii_case("email")
        {
            let email = val.trim().trim_matches('"');
            if !email.is_empty() && email.contains('@') {
                return Some(email.to_owned());
            }
        }
    }
    None
}

/// Resolves the commit author identity dynamically at runtime using the actual device name:
/// 1. `<workspace_root>/.git/config` `[user] email` when a workspace-local Git config is present.
/// 2. `"{os_username}@{device_hostname}"` using [`probe_os_username`] and [`probe_device_hostname`].
#[must_use]
pub fn probe_default_commit_author(workspace_root: Option<&std::path::Path>) -> String {
    if let Some(root) = workspace_root {
        let repo_git_config = root.join(".git").join("config");
        match std::fs::read_to_string(&repo_git_config) {
            Ok(text) => {
                if let Some(email) = parse_git_config_user_email(&text) {
                    return email;
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "workspace .git/config not present during probe_default_commit_author");
            }
        }
    }
    let user = sanitize_hostname_for_email(&probe_os_username());
    let host = sanitize_hostname_for_email(&probe_device_hostname());
    format!("{user}@{host}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MEMINFO: &str = "\
MemTotal:       16384000 kB
MemFree:         4096000 kB
MemAvailable:    8192000 kB
Buffers:          500000 kB
Cached:          2000000 kB
";

    #[test]
    fn test_parse_proc_meminfo() {
        let mem = parse_proc_meminfo(SAMPLE_MEMINFO).expect("parse meminfo");
        assert_eq!(mem.total_bytes, 16_384_000 * 1024);
        assert_eq!(mem.available_bytes, 8_192_000 * 1024);
        assert_eq!(mem.free_bytes, 4_096_000 * 1024);
    }

    #[test]
    fn test_parse_individual_fields() {
        let total = parse_mem_total_bytes(SAMPLE_MEMINFO).expect("total");
        let avail = parse_mem_available_bytes(SAMPLE_MEMINFO).expect("available");
        let free = parse_mem_free_bytes(SAMPLE_MEMINFO).expect("free");

        assert_eq!(total, 16_384_000 * 1024);
        assert_eq!(avail, 8_192_000 * 1024);
        assert_eq!(free, 4_096_000 * 1024);
    }

    #[test]
    fn test_pressure_calculation() {
        let total = 16 * 1024 * 1024 * 1024u64;

        // 50% available -> Normal
        let mem_normal = SysMemInfo::new(total, 8 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
        assert_eq!(mem_normal.pressure(), MemoryPressure::Normal);

        // 15% available -> Moderate
        let mem_mod = SysMemInfo::new(total, (total * 15).div_euclid(100), 1024 * 1024 * 1024);
        assert_eq!(mem_mod.pressure(), MemoryPressure::Moderate);

        // 5% available -> Critical
        let mem_crit = SysMemInfo::new(total, (total * 5).div_euclid(100), 200 * 1024 * 1024);
        assert_eq!(mem_crit.pressure(), MemoryPressure::Critical);
    }

    #[test]
    fn test_simulated_override() {
        set_simulated_mem_available(Some(123_456_789));
        assert_eq!(simulated_mem_available(), Some(123_456_789));
        let read = read_mem_available_bytes().expect("read simulated");
        assert_eq!(read, 123_456_789);

        set_simulated_mem_available(None);
        assert_eq!(simulated_mem_available(), None);
    }

    #[test]
    fn test_host_reported_memory_clamps_available_to_total_and_clears_on_zero() {
        const GIB_U64: u64 = 1024 * 1024 * 1024;
        set_host_reported_memory(8 * GIB_U64, 3 * GIB_U64);
        assert_eq!(
            host_reported_memory(),
            Some(SysMemInfo {
                total_bytes: 8 * GIB_U64,
                available_bytes: 3 * GIB_U64,
                free_bytes: 3 * GIB_U64,
            })
        );

        set_host_reported_memory(GIB_U64, 4 * GIB_U64);
        assert_eq!(
            host_reported_memory().map(|mem| mem.available_bytes),
            Some(GIB_U64),
            "a host cannot report more available memory than it has"
        );

        set_host_reported_memory(0, GIB_U64);
        assert_eq!(host_reported_memory(), None);
    }

    #[test]
    fn test_darwin_ubc_budget_ignores_jetsam_dirty_cap() {
        let total_8gib = 8 * 1024 * 1024 * 1024_u64;
        let page_16k = 16_384_u64;
        // ~5.8 GiB clean + free pages on an 8 GiB iPhone where os_proc_available_memory is 2.8 GiB.
        let counts = crate::host_os::DarwinHostVmPageCounts {
            free_count: 180_000,
            speculative_count: 10_000,
            inactive_count: 80_000,
            purgeable_count: 10_000,
            external_page_count: 140_000,
        };
        let dirty_mem = crate::host_os::compute_darwin_host_vm_meminfo(
            total_8gib,
            page_16k,
            counts,
            Some(2_800_000_000),
        );
        assert_eq!(dirty_mem.available_bytes, 2_800_000_000);
        let ubc_budget =
            crate::host_os::compute_darwin_ubc_cache_budget_bytes(total_8gib, page_16k, counts);
        assert!(
            ubc_budget >= 4_520_000_000,
            "8 GiB iPhone UBC clean-page budget ({ubc_budget}) must fit Meta-Llama-3.1-8B-Instruct-4bit (4.52 GB)"
        );
        assert!(
            ubc_budget <= total_8gib.saturating_mul(9).div_euclid(16),
            "UBC budget ({ubc_budget}) must stay bounded below cyclic eviction threshold"
        );
    }

    #[test]
    fn test_probe_device_hostname_and_default_commit_author_use_real_device_name() {
        let host = probe_device_hostname();
        assert_ne!(host.trim(), "");
        assert_ne!(host.trim(), "ferrislm-host");

        let sanitized = sanitize_hostname_for_email("Pixel 9 Pro ( fold )");
        assert_eq!(sanitized, "pixel-9-pro-fold");

        let author = probe_default_commit_author(None);
        assert!(author.contains('@'));
        let (_, domain) = author.split_once('@').expect("author contains @");
        assert_ne!(domain, "");
        assert_eq!(domain, sanitize_hostname_for_email(&host));
    }
}
