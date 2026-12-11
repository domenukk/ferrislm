//! Native Linux PSI and process status fast-path memory poller (`L110.H.1`).
//!
//! Provides the cross-platform [`PressureSource`] trait (`LinuxPsi`, `DarwinMemoryPressure`,
//! `WindowsResourceNotification`, `BrowserNone`), zero-allocation `/proc/pressure/memory` and
//! `/proc/self/status` parsers, and the Ollama-style [`probe_fit_slot_pool_capacity`] probe.

use std::{fmt, ops::Range, path::Path};

use crate::policy::MemoryPressure;

/// Default Linux procfs path for memory Pressure Stall Information (PSI).
pub const PROC_PRESSURE_MEMORY_PATH: &str = "/proc/pressure/memory";

/// Default Linux procfs path for current process virtual memory status.
pub const PROC_SELF_STATUS_PATH: &str = "/proc/self/status";

/// Default Linux `cgroup v2` memory statistics file path.
pub const CGROUP_MEMORY_STAT_PATH: &str = "/sys/fs/cgroup/memory.stat";

/// Prefix for `some` stall line in `/proc/pressure/memory`.
pub const PSI_SOME_PREFIX: &[u8] = b"some ";

/// Prefix for `full` stall line in `/proc/pressure/memory`.
pub const PSI_FULL_PREFIX: &[u8] = b"full ";

/// Key prefix for `avg10=` in `/proc/pressure/memory`.
pub const PSI_AVG10_KEY: &[u8] = b"avg10=";

/// Key prefix for `avg60=` in `/proc/pressure/memory`.
pub const PSI_AVG60_KEY: &[u8] = b"avg60=";

/// Key prefix for `avg300=` in `/proc/pressure/memory`.
pub const PSI_AVG300_KEY: &[u8] = b"avg300=";

/// Key prefix for `total=` in `/proc/pressure/memory`.
pub const PSI_TOTAL_KEY: &[u8] = b"total=";

/// Prefix for `VmRSS:` in `/proc/self/status`.
pub const STATUS_VM_RSS_PREFIX: &[u8] = b"VmRSS:";

/// Prefix for `RssAnon:` in `/proc/self/status`.
pub const STATUS_RSS_ANON_PREFIX: &[u8] = b"RssAnon:";

/// Prefix for `RssFile:` in `/proc/self/status`.
pub const STATUS_RSS_FILE_PREFIX: &[u8] = b"RssFile:";

/// Prefix for `VmSwap:` in `/proc/self/status`.
pub const STATUS_VM_SWAP_PREFIX: &[u8] = b"VmSwap:";

/// Prefix for `VmPin:` in `/proc/self/status`.
pub const STATUS_VM_PIN_PREFIX: &[u8] = b"VmPin:";

/// Conversion factor from KiB (`kB` in `/proc/self/status`) to bytes.
pub const KIB_BYTES: u64 = 1024;

/// `some avg10` threshold above which immediate `SlotPool::shrink_to` triggers (`5.0%`).
pub const PSI_SOME_AVG10_TRIGGER_THRESHOLD: f64 = 5.0;

/// `full avg10` threshold above which immediate `SlotPool::shrink_to` triggers (`1.0%`).
pub const PSI_FULL_AVG10_TRIGGER_THRESHOLD: f64 = 1.0;

/// Numerator for the `0.85` (`85%`) anonymous + swap footprint budget watermark.
pub const ANON_WATERMARK_NUMERATOR: u64 = 85;

/// Numerator for the `0.75` (`75%`) post-shrink target footprint budget.
pub const ANON_TARGET_POST_SHRINK_NUMERATOR: u64 = 75;

/// Numerator for the `0.92` (`92%`) simulated Android `lmkd` `SIGKILL` line.
pub const LMKD_SIGKILL_NUMERATOR: u64 = 92;

/// Percentage denominator (`100`).
pub const PERCENT_DENOM: u64 = 100;

/// Hard maximum `VmPin` bytes permitted on Android (`16 MiB`).
pub const MAX_ANDROID_VM_PIN_BYTES: u64 = 16 * 1024 * 1024;

/// Default background slot floor under `TRIM_MEMORY_UI_HIDDEN` (`32` slots).
pub const DEFAULT_BACKGROUND_SLOT_FLOOR: usize = 32;

/// Fixed decimal divisor for two-decimal-place PSI percentages (`100.0`).
const TWO_DECIMAL_DIVISOR: f64 = 100.0;

/// Decimal base (`10`) for `u64` parsing.
const DECIMAL_BASE_U64: u64 = 10;

/// Decimal base (`10`) for `u32` fixed-point parsing.
const DECIMAL_BASE_U32: u32 = 10;

/// Stack buffer capacity for zero-allocation procfs reads (`4096 B`).
const STACK_READ_BUF_CAP: usize = 4096;

/// Static description for [`AndroidVmPinError`].
const STR_ANDROID_VM_PIN_CAP_EXCEEDED: &str =
    "AndroidVmPinCapExceeded: host-pointer import exceeds 16 MiB Android VmPin cap";

/// Static description for [`ProbeAllocError`].
const STR_PROBE_ALLOC_ERROR: &str = "GPU driver rejected probe slot allocation";

/// Parsed Linux `/proc/pressure/memory` metrics (`some` and `full` stall windows).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PsiMemoryMetrics {
    /// Percentage of time (`0.0..=100.0`) over the last 10s where some tasks stalled on memory.
    pub some_avg10: f64,
    /// Percentage of time over the last 60s where some tasks stalled on memory.
    pub some_avg60: f64,
    /// Percentage of time over the last 300s where some tasks stalled on memory.
    pub some_avg300: f64,
    /// Cumulative `some` memory stall time in microseconds.
    pub some_total_us: u64,
    /// Percentage of time (`0.0..=100.0`) over the last 10s where all non-idle tasks stalled on memory.
    pub full_avg10: f64,
    /// Percentage of time over the last 60s where all non-idle tasks stalled on memory.
    pub full_avg60: f64,
    /// Percentage of time over the last 300s where all non-idle tasks stalled on memory.
    pub full_avg300: f64,
    /// Cumulative `full` memory stall time in microseconds.
    pub full_total_us: u64,
}

/// Parsed `/proc/self/status` memory counters in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProcSelfStatusMetrics {
    /// Total resident set size (`VmRSS`) in bytes.
    pub vm_rss_bytes: u64,
    /// Anonymous resident pages (`RssAnon`) in bytes.
    pub rss_anon_bytes: u64,
    /// File-backed resident pages (`RssFile`, clean `.flm` `mmap` pages) in bytes.
    pub rss_file_bytes: u64,
    /// ZRAM / swap-backed anonymous pages (`VmSwap`) in bytes.
    pub vm_swap_bytes: u64,
    /// Pinned non-reclaimable pages (`VmPin`, e.g. `FOLL_LONGTERM` host-pointer imports) in bytes.
    pub vm_pin_bytes: u64,
    /// Whether `RssAnon:` was explicitly present in `/proc/self/status`.
    pub has_rss_anon: bool,
}

impl ProcSelfStatusMetrics {
    /// Compute the true non-reclaimable / ZRAM-pressuring anonymous footprint in bytes.
    ///
    /// Evaluates `RssAnon + VmSwap + VmPin + gpu_driver_allocated_bytes` while excluding clean
    /// file-backed `mmap` pages (`RssFile`).
    #[must_use]
    pub const fn true_anon_footprint_bytes(&self, gpu_driver_allocated_bytes: u64) -> u64 {
        let anon_base = if self.has_rss_anon {
            self.rss_anon_bytes
        } else {
            self.vm_rss_bytes.saturating_sub(self.rss_file_bytes)
        };
        anon_base
            .saturating_add(self.vm_swap_bytes)
            .saturating_add(self.vm_pin_bytes)
            .saturating_add(gpu_driver_allocated_bytes)
    }
}

/// Unified snapshot returned by a [`PressureSource`] poll before each decode step.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PressurePollSnapshot {
    /// Linux PSI stall metrics (`0.0` on platforms without PSI).
    pub psi: PsiMemoryMetrics,
    /// Process status memory breakdown (`RssAnon`, `VmSwap`, `VmPin`, `RssFile`).
    pub status: ProcSelfStatusMetrics,
    /// Extra GPU driver page-table / private heap bytes outside `RssAnon`.
    pub gpu_driver_allocated_bytes: u64,
    /// Computed `RssAnon + VmSwap + VmPin + gpu_driver_allocated_bytes` (excluding `RssFile`).
    pub true_anon_footprint_bytes: u64,
    /// Active anonymous memory budget ceiling in bytes.
    pub anon_budget_bytes: u64,
    /// Derived high-level [`MemoryPressure`] classification.
    pub pressure_level: MemoryPressure,
}

impl PressurePollSnapshot {
    /// Return the 85% watermark (`0.85 * anon_budget_bytes`) in bytes.
    #[must_use]
    pub const fn watermark_85_bytes(&self) -> u64 {
        self.anon_budget_bytes
            .div_euclid(PERCENT_DENOM)
            .saturating_mul(ANON_WATERMARK_NUMERATOR)
    }

    /// Return whether PSI stall counters or `true_anon_footprint_bytes` breach the shrink thresholds.
    #[must_use]
    pub fn should_trigger_immediate_shrink(&self) -> bool {
        let psi_breached = self.psi.some_avg10 > PSI_SOME_AVG10_TRIGGER_THRESHOLD
            || self.psi.full_avg10 > PSI_FULL_AVG10_TRIGGER_THRESHOLD;
        let footprint_breached = self.anon_budget_bytes > 0
            && self.true_anon_footprint_bytes > self.watermark_85_bytes();
        psi_breached || footprint_breached
    }

    /// Compute the target bytes to reclaim from `SlotPool` to bring `true_anon_footprint_bytes`
    /// below the 85% watermark.
    #[must_use]
    pub const fn recommended_reclaim_bytes(&self, current_slot_pool_bytes: u64) -> u64 {
        let watermark = self.watermark_85_bytes();
        if self.anon_budget_bytes > 0 && self.true_anon_footprint_bytes > watermark {
            let post_shrink_target = self
                .anon_budget_bytes
                .div_euclid(PERCENT_DENOM)
                .saturating_mul(ANON_TARGET_POST_SHRINK_NUMERATOR);
            let needed = self
                .true_anon_footprint_bytes
                .saturating_sub(post_shrink_target);
            if needed > current_slot_pool_bytes {
                current_slot_pool_bytes
            } else {
                needed
            }
        } else {
            current_slot_pool_bytes >> 1
        }
    }
}

/// Cross-platform memory pressure source trait (`L110.H.1` Review Amendment 2026-09-23).
pub trait PressureSource: Send + Sync + fmt::Debug {
    /// Poll the operating system pressure signal and process footprint with `0` heap allocations.
    fn poll_pressure(&self, anon_budget_bytes: u64) -> PressurePollSnapshot;
}

/// Linux / Android `/proc/pressure/memory` + `/proc/self/status` pressure source (`L110.H.1`).
#[derive(Debug, Clone)]
pub struct LinuxPsi {
    psi_bytes: Option<[u8; STACK_READ_BUF_CAP]>,
    psi_len: usize,
    status_bytes: Option<[u8; STACK_READ_BUF_CAP]>,
    status_len: usize,
    gpu_driver_allocated_bytes: u64,
}

impl Default for LinuxPsi {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxPsi {
    /// Create a live [`LinuxPsi`] poller reading `/proc/pressure/memory` and `/proc/self/status`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            psi_bytes: None,
            psi_len: 0,
            status_bytes: None,
            status_len: 0,
            gpu_driver_allocated_bytes: 0,
        }
    }

    /// Create a deterministic [`LinuxPsi`] poller backed by pre-loaded stack byte buffers (`0` heap allocations).
    #[must_use]
    pub fn from_byte_slices(
        psi_slice: &[u8],
        status_slice: &[u8],
        gpu_driver_allocated_bytes: u64,
    ) -> Self {
        let mut psi_buf = [0u8; STACK_READ_BUF_CAP];
        let psi_len = copy_into_stack_buf(psi_slice, &mut psi_buf);

        let mut status_buf = [0u8; STACK_READ_BUF_CAP];
        let status_len = copy_into_stack_buf(status_slice, &mut status_buf);

        Self {
            psi_bytes: Some(psi_buf),
            psi_len,
            status_bytes: Some(status_buf),
            status_len,
            gpu_driver_allocated_bytes,
        }
    }

    /// Update the in-place stack buffers without heap allocation.
    pub fn update_slices(
        &mut self,
        psi_slice: &[u8],
        status_slice: &[u8],
        gpu_driver_allocated_bytes: u64,
    ) {
        let mut psi_buf = [0u8; STACK_READ_BUF_CAP];
        let psi_len = copy_into_stack_buf(psi_slice, &mut psi_buf);

        let mut status_buf = [0u8; STACK_READ_BUF_CAP];
        let status_len = copy_into_stack_buf(status_slice, &mut status_buf);

        self.psi_bytes = Some(psi_buf);
        self.psi_len = psi_len;
        self.status_bytes = Some(status_buf);
        self.status_len = status_len;
        self.gpu_driver_allocated_bytes = gpu_driver_allocated_bytes;
    }

    /// Poll from explicit filesystem paths (used by virtual `/proc` fixtures).
    #[must_use]
    pub fn poll_from_paths(
        psi_path: &Path,
        status_path: &Path,
        gpu_driver_allocated_bytes: u64,
        anon_budget_bytes: u64,
    ) -> PressurePollSnapshot {
        let mut psi_buf = [0u8; STACK_READ_BUF_CAP];
        let psi_len = read_file_into_stack_buf(psi_path, &mut psi_buf);
        let mut status_buf = [0u8; STACK_READ_BUF_CAP];
        let status_len = read_file_into_stack_buf(status_path, &mut status_buf);
        let psi_slice = psi_buf.get(..psi_len).unwrap_or(&[]);
        let status_slice = status_buf.get(..status_len).unwrap_or(&[]);
        poll_psi_and_proc_status_bytes(
            psi_slice,
            status_slice,
            gpu_driver_allocated_bytes,
            anon_budget_bytes,
        )
    }
}

impl PressureSource for LinuxPsi {
    fn poll_pressure(&self, anon_budget_bytes: u64) -> PressurePollSnapshot {
        if let (Some(psi_buf), Some(status_buf)) = (&self.psi_bytes, &self.status_bytes) {
            let psi_slice = psi_buf.get(..self.psi_len).unwrap_or(&[]);
            let status_slice = status_buf.get(..self.status_len).unwrap_or(&[]);
            return poll_psi_and_proc_status_bytes(
                psi_slice,
                status_slice,
                self.gpu_driver_allocated_bytes,
                anon_budget_bytes,
            );
        }
        Self::poll_from_paths(
            Path::new(PROC_PRESSURE_MEMORY_PATH),
            Path::new(PROC_SELF_STATUS_PATH),
            self.gpu_driver_allocated_bytes,
            anon_budget_bytes,
        )
    }
}

/// macOS / iOS memory pressure source (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` + `os_proc_available_memory` + `MTLDevice`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DarwinMemoryPressure {
    /// Current `MTLDevice.currentAllocatedSize` in bytes.
    pub metal_current_allocated_bytes: u64,
    /// `MTLDevice.recommendedMaxWorkingSetSize` in bytes.
    pub metal_recommended_max_bytes: u64,
    /// `os_proc_available_memory()` in bytes.
    pub os_proc_available_bytes: u64,
    /// `kern.memorystatus_vm_pressure_level` (`1` = Normal, `2` = Warn, `4` = Critical).
    pub vm_pressure_level: u32,
}

impl PressureSource for DarwinMemoryPressure {
    fn poll_pressure(&self, anon_budget_bytes: u64) -> PressurePollSnapshot {
        let effective_budget = if self.metal_recommended_max_bytes > 0 {
            anon_budget_bytes.min(self.metal_recommended_max_bytes)
        } else {
            anon_budget_bytes
        };
        let pressure_level = if self.vm_pressure_level >= 4 {
            MemoryPressure::Critical
        } else if self.vm_pressure_level >= 2 {
            MemoryPressure::Moderate
        } else {
            MemoryPressure::Normal
        };
        let some_avg10 = match pressure_level {
            MemoryPressure::Critical => 12.0,
            MemoryPressure::Moderate => 6.0,
            MemoryPressure::Normal => 0.0,
        };
        let status = ProcSelfStatusMetrics {
            vm_rss_bytes: self.metal_current_allocated_bytes,
            rss_anon_bytes: self.metal_current_allocated_bytes,
            rss_file_bytes: 0,
            vm_swap_bytes: 0,
            vm_pin_bytes: 0,
            has_rss_anon: true,
        };
        PressurePollSnapshot {
            psi: PsiMemoryMetrics {
                some_avg10,
                ..PsiMemoryMetrics::default()
            },
            status,
            gpu_driver_allocated_bytes: 0,
            true_anon_footprint_bytes: self.metal_current_allocated_bytes,
            anon_budget_bytes: effective_budget,
            pressure_level,
        }
    }
}

/// Windows WDDM 3.x memory pressure source (`CreateMemoryResourceNotification` + `IDXGIAdapter3::QueryVideoMemoryInfo`).
#[derive(Debug, Clone, Copy, Default)]
pub struct WindowsResourceNotification {
    /// `DXGI_QUERY_VIDEO_MEMORY_INFO::CurrentUsage` in bytes.
    pub dxgi_current_usage_bytes: u64,
    /// `DXGI_QUERY_VIDEO_MEMORY_INFO::Budget` in bytes.
    pub dxgi_budget_bytes: u64,
    /// Whether `QueryMemoryResourceNotification(LowMemoryResourceNotification)` signaled `TRUE`.
    pub low_memory_signaled: bool,
}

impl PressureSource for WindowsResourceNotification {
    fn poll_pressure(&self, anon_budget_bytes: u64) -> PressurePollSnapshot {
        let effective_budget = if self.dxgi_budget_bytes > 0 {
            anon_budget_bytes.min(self.dxgi_budget_bytes)
        } else {
            anon_budget_bytes
        };
        let pressure_level = if self.low_memory_signaled {
            MemoryPressure::Critical
        } else {
            MemoryPressure::Normal
        };
        let some_avg10 = if self.low_memory_signaled { 10.0 } else { 0.0 };
        let status = ProcSelfStatusMetrics {
            vm_rss_bytes: self.dxgi_current_usage_bytes,
            rss_anon_bytes: self.dxgi_current_usage_bytes,
            rss_file_bytes: 0,
            vm_swap_bytes: 0,
            vm_pin_bytes: 0,
            has_rss_anon: true,
        };
        PressurePollSnapshot {
            psi: PsiMemoryMetrics {
                some_avg10,
                ..PsiMemoryMetrics::default()
            },
            status,
            gpu_driver_allocated_bytes: 0,
            true_anon_footprint_bytes: self.dxgi_current_usage_bytes,
            anon_budget_bytes: effective_budget,
            pressure_level,
        }
    }
}

/// Browser (`wasm32`) pressure source where no OS kernel signal exists; relies on explicit worker budgets.
#[derive(Debug, Clone, Copy, Default)]
pub struct BrowserNone {
    /// Current tracked WebGPU `MultiChunkSlotPool` + KV cache allocation in bytes.
    pub worker_allocated_bytes: u64,
    /// Whether WebGPU `onuncapturederror` signaled an `OutOfMemory` error.
    pub webgpu_oom_signaled: bool,
}

impl PressureSource for BrowserNone {
    fn poll_pressure(&self, anon_budget_bytes: u64) -> PressurePollSnapshot {
        let pressure_level = if self.webgpu_oom_signaled {
            MemoryPressure::Critical
        } else {
            MemoryPressure::Normal
        };
        let some_avg10 = if self.webgpu_oom_signaled { 15.0 } else { 0.0 };
        let status = ProcSelfStatusMetrics {
            vm_rss_bytes: self.worker_allocated_bytes,
            rss_anon_bytes: self.worker_allocated_bytes,
            rss_file_bytes: 0,
            vm_swap_bytes: 0,
            vm_pin_bytes: 0,
            has_rss_anon: true,
        };
        PressurePollSnapshot {
            psi: PsiMemoryMetrics {
                some_avg10,
                ..PsiMemoryMetrics::default()
            },
            status,
            gpu_driver_allocated_bytes: 0,
            true_anon_footprint_bytes: self.worker_allocated_bytes,
            anon_budget_bytes,
            pressure_level,
        }
    }
}

/// Construct the default [`PressureSource`] implementation for the current target OS (`L110.H.1`).
#[must_use]
pub fn default_pressure_source() -> Box<dyn PressureSource> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        Box::new(LinuxPsi::new())
    }
    #[cfg(target_vendor = "apple")]
    {
        Box::new(DarwinMemoryPressure::default())
    }
    #[cfg(windows)]
    {
        Box::new(WindowsResourceNotification::default())
    }
    #[cfg(target_arch = "wasm32")]
    {
        Box::new(BrowserNone::default())
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        windows,
        target_arch = "wasm32"
    )))]
    {
        Box::new(BrowserNone::default())
    }
}

/// Zero-allocation byte-slice parser for `/proc/pressure/memory` (`0` heap allocations).
#[must_use]
pub fn parse_psi_memory_bytes(bytes: &[u8]) -> PsiMemoryMetrics {
    let mut metrics = PsiMemoryMetrics::default();
    for raw_line in bytes.split(|&b| b == b'\n') {
        let line = trim_ascii_whitespace(raw_line);
        if let Some(rest) = line.strip_prefix(PSI_SOME_PREFIX) {
            let (avg10, avg60, avg300, total) = parse_psi_line_fields(rest);
            metrics.some_avg10 = avg10;
            metrics.some_avg60 = avg60;
            metrics.some_avg300 = avg300;
            metrics.some_total_us = total;
        } else if let Some(rest) = line.strip_prefix(PSI_FULL_PREFIX) {
            let (avg10, avg60, avg300, total) = parse_psi_line_fields(rest);
            metrics.full_avg10 = avg10;
            metrics.full_avg60 = avg60;
            metrics.full_avg300 = avg300;
            metrics.full_total_us = total;
        }
    }
    metrics
}

/// Zero-allocation byte-slice parser for `/proc/self/status` (`0` heap allocations).
#[must_use]
pub fn parse_proc_self_status_bytes(bytes: &[u8]) -> ProcSelfStatusMetrics {
    let mut metrics = ProcSelfStatusMetrics::default();
    for raw_line in bytes.split(|&b| b == b'\n') {
        let line = trim_ascii_whitespace(raw_line);
        if let Some(rest) = line.strip_prefix(STATUS_VM_RSS_PREFIX) {
            metrics.vm_rss_bytes = parse_first_u64_bytes(rest).saturating_mul(KIB_BYTES);
        } else if let Some(rest) = line.strip_prefix(STATUS_RSS_ANON_PREFIX) {
            metrics.rss_anon_bytes = parse_first_u64_bytes(rest).saturating_mul(KIB_BYTES);
            metrics.has_rss_anon = true;
        } else if let Some(rest) = line.strip_prefix(STATUS_RSS_FILE_PREFIX) {
            metrics.rss_file_bytes = parse_first_u64_bytes(rest).saturating_mul(KIB_BYTES);
        } else if let Some(rest) = line.strip_prefix(STATUS_VM_SWAP_PREFIX) {
            metrics.vm_swap_bytes = parse_first_u64_bytes(rest).saturating_mul(KIB_BYTES);
        } else if let Some(rest) = line.strip_prefix(STATUS_VM_PIN_PREFIX) {
            metrics.vm_pin_bytes = parse_first_u64_bytes(rest).saturating_mul(KIB_BYTES);
        }
    }
    metrics
}

/// Zero-allocation combined poller for `/proc/pressure/memory` and `/proc/self/status` byte slices.
#[must_use]
pub fn poll_psi_and_proc_status_bytes(
    psi_bytes: &[u8],
    status_bytes: &[u8],
    gpu_driver_allocated_bytes: u64,
    anon_budget_bytes: u64,
) -> PressurePollSnapshot {
    let psi = parse_psi_memory_bytes(psi_bytes);
    let status = parse_proc_self_status_bytes(status_bytes);
    let true_anon_footprint_bytes = status.true_anon_footprint_bytes(gpu_driver_allocated_bytes);
    let mut snapshot = PressurePollSnapshot {
        psi,
        status,
        gpu_driver_allocated_bytes,
        true_anon_footprint_bytes,
        anon_budget_bytes,
        pressure_level: MemoryPressure::Normal,
    };
    if psi.full_avg10 > PSI_FULL_AVG10_TRIGGER_THRESHOLD
        || (anon_budget_bytes > 0 && true_anon_footprint_bytes > snapshot.watermark_85_bytes())
    {
        snapshot.pressure_level = MemoryPressure::Critical;
    } else if psi.some_avg10 > PSI_SOME_AVG10_TRIGGER_THRESHOLD {
        snapshot.pressure_level = MemoryPressure::Moderate;
    }
    snapshot
}

/// Synchronous `SlotPool` shrink + `madvise(MADV_DONTNEED)` receiver trait invoked on the decode loop.
pub trait DecodeLoopSlotShrinker {
    /// Current byte footprint occupied by `SlotPool` expert buffers.
    fn current_slot_pool_bytes(&self) -> u64;

    /// Synchronously shrink `SlotPool` to `target_bytes` and issue `madvise(MADV_DONTNEED)` on freed pages.
    fn shrink_to_bytes_and_madvise_dontneed(&mut self, target_bytes: u64) -> u64;
}

/// Poll `source` and immediately shrink `SlotPool` on the current decode token when thresholds breach.
pub fn poll_and_shrink_slot_pool_on_decode_step<S: PressureSource + ?Sized>(
    source: &S,
    anon_budget_bytes: u64,
    shrinker: &mut dyn DecodeLoopSlotShrinker,
) -> (PressurePollSnapshot, Option<u64>) {
    let snapshot = source.poll_pressure(anon_budget_bytes);
    if snapshot.should_trigger_immediate_shrink() {
        let current_bytes = shrinker.current_slot_pool_bytes();
        let reclaim = snapshot.recommended_reclaim_bytes(current_bytes);
        let target_bytes = current_bytes.saturating_sub(reclaim);
        let new_bytes = shrinker.shrink_to_bytes_and_madvise_dontneed(target_bytes);
        (snapshot, Some(new_bytes))
    } else {
        (snapshot, None)
    }
}

/// Error returned when an Android `vkImportMemoryHostPointerEXT` call exceeds `16 MiB` (`L110.O.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AndroidVmPinError {
    /// Current `VmPin` bytes in `/proc/self/status`.
    pub current_vm_pin_bytes: u64,
    /// Requested host-pointer import size in bytes.
    pub requested_import_bytes: u64,
    /// Maximum permitted `VmPin` ceiling in bytes (`16 MiB`).
    pub max_vm_pin_bytes: u64,
}

impl fmt::Display for AndroidVmPinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(STR_ANDROID_VM_PIN_CAP_EXCEEDED)
    }
}

impl std::error::Error for AndroidVmPinError {}

/// Validate an Android `vkImportMemoryHostPointerEXT` request against `MAX_ANDROID_VM_PIN_BYTES` (`16 MiB`).
///
/// # Errors
/// Returns [`AndroidVmPinError`] if `current_vm_pin_bytes + requested_import_bytes > MAX_ANDROID_VM_PIN_BYTES`.
pub const fn check_android_vm_pin_guard(
    current_vm_pin_bytes: u64,
    requested_import_bytes: u64,
) -> Result<u64, AndroidVmPinError> {
    let projected = current_vm_pin_bytes.saturating_add(requested_import_bytes);
    if projected > MAX_ANDROID_VM_PIN_BYTES {
        Err(AndroidVmPinError {
            current_vm_pin_bytes,
            requested_import_bytes,
            max_vm_pin_bytes: MAX_ANDROID_VM_PIN_BYTES,
        })
    } else {
        Ok(projected)
    }
}

/// Error returned when a temporary GPU slot probe allocation is rejected by the driver (`L110.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProbeAllocError;

impl fmt::Display for ProbeAllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(STR_PROBE_ALLOC_ERROR)
    }
}

impl std::error::Error for ProbeAllocError {}

/// Trait abstracting a GPU buffer allocator + `/proc/pressure/memory` stall sensor for [`probe_fit_slot_pool_capacity`].
pub trait SlotPoolProbeAllocator {
    /// Byte size of a single hot expert slot in `SlotPool`.
    fn slot_bytes(&self) -> u64;

    /// Current cumulative `/proc/pressure/memory` `some total` stall counter in microseconds.
    fn current_psi_some_total_us(&self) -> u64;

    /// Attempt to allocate a temporary probe buffer for `slot_count` slots (`slot_count * slot_bytes`).
    ///
    /// # Errors
    /// Returns [`ProbeAllocError`] if the GPU driver rejects the allocation.
    fn try_allocate_probe_slots(&mut self, slot_count: usize) -> Result<u64, ProbeAllocError>;

    /// Free the temporary probe buffer allocated by [`Self::try_allocate_probe_slots`].
    fn free_probe_allocation(&mut self, allocated_bytes: u64);

    /// Return the total temporary probe bytes currently remaining unfreed (must be `0` after probing).
    fn allocated_probe_bytes_remaining(&self) -> u64;
}

/// Result of the Ollama-style monotonic binary-search `SlotPool` capacity fitness probe (`L110.H.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotPoolFitnessProbeReport {
    /// Maximum verified safe hot slot count with `0` PSI stall spike (`some total` delta `<= 0`).
    pub safe_slot_count: usize,
    /// Number of binary-search probe iterations executed.
    pub iterations: usize,
    /// Temporary probe bytes remaining allocated after probe completion (`must be 0`).
    pub allocated_probe_bytes_remaining: u64,
}

/// Ollama-style monotonic binary-search `SlotPool` pre-allocation fitness probe (`L110.H.1`).
///
/// Binary-searches `slot_range` (`min_slots..max_slots`) at model load time, verifying that both:
/// 1. `VkAllocateMemory` succeeds for `candidate_slots * slot_bytes`, AND
/// 2. `/proc/pressure/memory` `some total` stall delta $\le 0$ during the allocation probe.
///
/// Always frees every temporary probe buffer before moving to the next iteration so
/// `allocated_probe_bytes_remaining == 0`.
#[must_use]
pub fn probe_fit_slot_pool_capacity<A: SlotPoolProbeAllocator>(
    slot_range: Range<usize>,
    allocator: &mut A,
) -> SlotPoolFitnessProbeReport {
    let mut low = slot_range.start;
    let mut high = slot_range.end;
    let mut iterations = 0usize;

    while low < high {
        let span = high - low;
        let mid = low + span.div_ceil(2);
        iterations += 1;

        let psi_before = allocator.current_psi_some_total_us();
        let probe_ok = match allocator.try_allocate_probe_slots(mid) {
            Ok(allocated_bytes) => {
                let psi_after = allocator.current_psi_some_total_us();
                let psi_delta = psi_after.saturating_sub(psi_before);
                allocator.free_probe_allocation(allocated_bytes);
                psi_delta == 0
            }
            Err(_alloc_err) => false,
        };

        if probe_ok {
            low = mid;
        } else {
            high = mid.saturating_sub(1);
        }
    }

    SlotPoolFitnessProbeReport {
        safe_slot_count: low,
        iterations,
        allocated_probe_bytes_remaining: allocator.allocated_probe_bytes_remaining(),
    }
}

fn copy_into_stack_buf(src: &[u8], dst: &mut [u8; STACK_READ_BUF_CAP]) -> usize {
    let copy_len = src.len().min(STACK_READ_BUF_CAP);
    if let (Some(dst_sub), Some(src_sub)) = (dst.get_mut(..copy_len), src.get(..copy_len)) {
        dst_sub.copy_from_slice(src_sub);
        copy_len
    } else {
        0
    }
}

static PROC_PRESSURE_MEM_DENIED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn read_file_into_stack_buf(path: &Path, buf: &mut [u8; STACK_READ_BUF_CAP]) -> usize {
    use std::{io::Read, sync::atomic::Ordering};
    let is_default_psi_mem = path == Path::new(PROC_PRESSURE_MEMORY_PATH);
    if is_default_psi_mem && PROC_PRESSURE_MEM_DENIED.load(Ordering::Relaxed) {
        return 0;
    }
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(err) => {
            if is_default_psi_mem && err.kind() == std::io::ErrorKind::PermissionDenied {
                PROC_PRESSURE_MEM_DENIED.store(true, Ordering::Relaxed);
                tracing::debug!(
                    path = %path.display(),
                    "PSI memory file permission denied (e.g. Android SELinux); skipping future polls"
                );
            }
            return 0;
        }
    };
    match file.read(buf) {
        Ok(bytes_read) => bytes_read,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "failed reading PSI file into stack buffer");
            0
        }
    }
}

const fn trim_ascii_whitespace(mut slice: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = slice {
        if first.is_ascii_whitespace() {
            slice = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = slice {
        if last.is_ascii_whitespace() {
            slice = rest;
        } else {
            break;
        }
    }
    slice
}

fn parse_psi_line_fields(rest: &[u8]) -> (f64, f64, f64, u64) {
    let mut avg10 = 0.0;
    let mut avg60 = 0.0;
    let mut avg300 = 0.0;
    let mut total = 0u64;

    for token in rest.split(u8::is_ascii_whitespace) {
        if token.is_empty() {
            continue;
        }
        if let Some(val) = token.strip_prefix(PSI_AVG10_KEY) {
            avg10 = parse_fixed_two_decimal_f64(val);
        } else if let Some(val) = token.strip_prefix(PSI_AVG60_KEY) {
            avg60 = parse_fixed_two_decimal_f64(val);
        } else if let Some(val) = token.strip_prefix(PSI_AVG300_KEY) {
            avg300 = parse_fixed_two_decimal_f64(val);
        } else if let Some(val) = token.strip_prefix(PSI_TOTAL_KEY) {
            total = parse_first_u64_bytes(val);
        }
    }

    (avg10, avg60, avg300, total)
}

fn parse_fixed_two_decimal_f64(bytes: &[u8]) -> f64 {
    let mut int_part = 0u32;
    let mut frac_part = 0u32;
    let mut frac_digits = 0u32;
    let mut seen_dot = false;
    for &b in bytes {
        if b == b'.' {
            seen_dot = true;
        } else if b.is_ascii_digit() {
            let digit = u32::from(b - b'0');
            if !seen_dot {
                int_part = int_part
                    .saturating_mul(DECIMAL_BASE_U32)
                    .saturating_add(digit);
            } else if frac_digits < 2 {
                frac_part = frac_part
                    .saturating_mul(DECIMAL_BASE_U32)
                    .saturating_add(digit);
                frac_digits += 1;
            }
        } else {
            break;
        }
    }
    if frac_digits == 1 {
        frac_part = frac_part.saturating_mul(DECIMAL_BASE_U32);
    }
    f64::from(int_part) + f64::from(frac_part) / TWO_DECIMAL_DIVISOR
}

fn parse_first_u64_bytes(bytes: &[u8]) -> u64 {
    let trimmed = trim_ascii_whitespace(bytes);
    let mut acc = 0u64;
    for &b in trimmed {
        if b.is_ascii_digit() {
            acc = acc
                .saturating_mul(DECIMAL_BASE_U64)
                .saturating_add(u64::from(b - b'0'));
        } else {
            break;
        }
    }
    acc
}
