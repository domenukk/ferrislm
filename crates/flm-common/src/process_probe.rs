//! In-process resource and memory probes used to qualify benchmark measurements.
//!
//! These probes answer "was this measurement clean?" and "what memory did it really use?":
//! page faults and context switches over a timed window (paging stalls and CPU contention),
//! host swap usage, and a memory snapshot that distinguishes anonymous, file-backed, and — on
//! Apple unified memory — the `phys_footprint` that also counts GPU (`IOAccelerator`) buffers,
//! which `RSS` does not.
//!
//! Every field is `Option`: a probe that is unavailable on a platform reports `None` rather
//! than a misleading zero.

/// Cumulative process counters from `getrusage(RUSAGE_SELF)`.
///
/// Take two snapshots around a timed window and use [`ProcessResourceCounters::delta_since`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProcessResourceCounters {
    /// Minor (soft) page faults: page mapped without disk I/O.
    pub minor_faults: u64,
    /// Major (hard) page faults: page had to be read from disk or swap.
    pub major_faults: u64,
    /// Voluntary context switches (the process blocked, e.g. waiting on the GPU).
    pub voluntary_ctx_switches: u64,
    /// Involuntary context switches (the scheduler preempted the process: CPU contention).
    pub involuntary_ctx_switches: u64,
    /// User CPU time in microseconds.
    pub user_cpu_us: u64,
    /// System (kernel) CPU time in microseconds.
    pub system_cpu_us: u64,
    /// Raw `ru_inblock`: block input operations. Units differ by OS — see
    /// [`ProcessResourceCounters::block_input_bytes`].
    #[serde(default)]
    pub block_input_ops: u64,
}

impl ProcessResourceCounters {
    /// Counter increments between `earlier` and `self` (saturating at zero).
    #[must_use]
    pub const fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            minor_faults: self.minor_faults.saturating_sub(earlier.minor_faults),
            major_faults: self.major_faults.saturating_sub(earlier.major_faults),
            voluntary_ctx_switches: self
                .voluntary_ctx_switches
                .saturating_sub(earlier.voluntary_ctx_switches),
            involuntary_ctx_switches: self
                .involuntary_ctx_switches
                .saturating_sub(earlier.involuntary_ctx_switches),
            user_cpu_us: self.user_cpu_us.saturating_sub(earlier.user_cpu_us),
            system_cpu_us: self.system_cpu_us.saturating_sub(earlier.system_cpu_us),
            block_input_ops: self.block_input_ops.saturating_sub(earlier.block_input_ops),
        }
    }

    /// `ru_inblock` converted to bytes where its unit is defined.
    ///
    /// Linux/Android count 512-byte filesystem blocks. XNU counts block input *operations* of
    /// varying size, so there is no byte conversion: use [`probe_process_disk_read_bytes`].
    #[must_use]
    pub const fn block_input_bytes(&self) -> Option<u64> {
        if cfg!(any(target_os = "linux", target_os = "android")) {
            Some(
                self.block_input_ops
                    .saturating_mul(LINUX_RU_INBLOCK_UNIT_BYTES),
            )
        } else {
            None
        }
    }
}

/// Unit of Linux `ru_inblock`: 512-byte blocks regardless of the filesystem block size.
const LINUX_RU_INBLOCK_UNIT_BYTES: u64 = 512;

/// Point-in-time process memory accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProcessMemorySnapshot {
    /// Current resident set size in bytes.
    pub rss_bytes: Option<u64>,
    /// Peak resident set size in bytes (`VmHWM` / `ru_maxrss`).
    pub peak_rss_bytes: Option<u64>,
    /// Anonymous resident bytes (`RssAnon`, Linux/Android). Billed by Android's `lmkd`.
    pub rss_anon_bytes: Option<u64>,
    /// File-backed resident bytes (`RssFile`, Linux/Android). Reclaimable clean pages.
    pub rss_file_bytes: Option<u64>,
    /// Apple `phys_footprint`: the memory the OS bills the process for, including GPU buffers.
    pub phys_footprint_bytes: Option<u64>,
    /// Apple lifetime peak `phys_footprint`.
    pub peak_phys_footprint_bytes: Option<u64>,
}

/// Host swap usage in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HostSwapBytes {
    /// Total configured swap.
    pub total_bytes: u64,
    /// Swap currently in use.
    pub used_bytes: u64,
}

/// Probe cumulative process counters via `getrusage(RUSAGE_SELF)` on Unix or
/// `GetProcessTimes` / `K32GetProcessMemoryInfo` on Windows.
#[must_use]
#[cfg_attr(
    not(any(unix, windows)),
    expect(
        clippy::missing_const_for_fn,
        reason = "Calls OS FFI on Unix and Windows targets"
    )
)]
pub fn probe_process_resource_counters() -> Option<ProcessResourceCounters> {
    #[cfg(unix)]
    {
        let usage = unix::getrusage_self()?;
        Some(ProcessResourceCounters {
            minor_faults: unix::non_negative_to_u64(usage.ru_minflt)?,
            major_faults: unix::non_negative_to_u64(usage.ru_majflt)?,
            voluntary_ctx_switches: unix::non_negative_to_u64(usage.ru_nvcsw)?,
            involuntary_ctx_switches: unix::non_negative_to_u64(usage.ru_nivcsw)?,
            user_cpu_us: unix::timeval_us(usage.ru_utime)?,
            system_cpu_us: unix::timeval_us(usage.ru_stime)?,
            block_input_ops: unix::non_negative_to_u64(usage.ru_inblock)?,
        })
    }
    #[cfg(windows)]
    {
        crate::host_os::windows_process_resource_counters()
    }
    #[cfg(not(any(unix, windows)))]
    {
        None
    }
}

/// Probe current process memory accounting.
#[must_use]
pub fn probe_process_memory_snapshot() -> ProcessMemorySnapshot {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut snap = ProcessMemorySnapshot::default();
        match std::fs::read_to_string(PROC_SELF_STATUS_PATH) {
            Ok(status) => {
                snap.rss_bytes = status_field_bytes(&status, "VmRSS:");
                snap.peak_rss_bytes = status_field_bytes(&status, "VmHWM:");
                snap.rss_anon_bytes = status_field_bytes(&status, "RssAnon:");
                snap.rss_file_bytes = status_field_bytes(&status, "RssFile:");
            }
            Err(err) => tracing::debug!(error = %err, "failed to read /proc/self/status"),
        }
        snap
    }
    #[cfg(target_vendor = "apple")]
    {
        let mut snap = ProcessMemorySnapshot {
            peak_rss_bytes: unix::getrusage_self()
                .and_then(|u| unix::non_negative_to_u64(u.ru_maxrss)),
            ..ProcessMemorySnapshot::default()
        };
        if let Some(info) = apple::rusage_info_v4_self() {
            snap.rss_bytes = Some(info.ri_resident_size);
            snap.phys_footprint_bytes = Some(info.ri_phys_footprint);
            snap.peak_phys_footprint_bytes = Some(info.ri_lifetime_max_phys_footprint);
        }
        snap
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        ProcessMemorySnapshot {
            peak_rss_bytes: crate::host_os::probe_in_process_peak_rss_bytes(),
            ..ProcessMemorySnapshot::default()
        }
    }
}

/// Probe host swap usage (`vm.swapusage` on Apple, `/proc/meminfo` on Linux/Android,
/// or `GlobalMemoryStatusEx` on Windows).
#[must_use]
#[cfg_attr(
    not(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        windows
    )),
    expect(
        clippy::missing_const_for_fn,
        reason = "Reads host files or calls OS FFI on supported targets"
    )
)]
pub fn probe_host_swap_bytes() -> Option<HostSwapBytes> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let meminfo = match std::fs::read_to_string(PROC_MEMINFO_PATH) {
            Ok(text) => text,
            Err(err) => {
                tracing::debug!(error = %err, "failed to read /proc/meminfo");
                return None;
            }
        };
        let total_bytes = status_field_bytes(&meminfo, "SwapTotal:")?;
        let free_bytes = status_field_bytes(&meminfo, "SwapFree:")?;
        Some(HostSwapBytes {
            total_bytes,
            used_bytes: total_bytes.saturating_sub(free_bytes),
        })
    }
    #[cfg(target_vendor = "apple")]
    {
        apple::swap_usage()
    }
    #[cfg(windows)]
    {
        crate::host_os::windows_host_swap_bytes()
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        windows
    )))]
    {
        None
    }
}

/// Cumulative bytes this process caused to be read from storage (cache misses only).
///
/// Linux/Android: `read_bytes` from `/proc/self/io`. Apple: `ri_diskio_bytesread` from
/// `proc_pid_rusage`. Page-cache hits are not counted, which is exactly what distinguishes a
/// cold load from a warm one.
#[must_use]
#[cfg_attr(
    not(any(target_os = "linux", target_os = "android", target_vendor = "apple")),
    expect(
        clippy::missing_const_for_fn,
        reason = "Reads procfs or calls OS FFI on supported targets"
    )
)]
pub fn probe_process_disk_read_bytes() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let io = match std::fs::read_to_string(PROC_SELF_IO_PATH) {
            Ok(text) => text,
            Err(err) => {
                tracing::debug!(error = %err, "failed to read /proc/self/io");
                return None;
            }
        };
        io.lines()
            .find_map(|line| line.strip_prefix("read_bytes:"))
            .and_then(|v| match v.trim().parse::<u64>() {
                Ok(bytes) => Some(bytes),
                Err(err) => {
                    tracing::debug!(error = %err, raw = v, "failed to parse read_bytes from /proc/self/io");
                    None
                }
            })
    }
    #[cfg(target_vendor = "apple")]
    {
        apple::rusage_info_v4_self().map(|info| info.ri_diskio_bytesread)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        None
    }
}

/// How much of a file is resident in the OS page cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FileCacheResidency {
    /// File size in bytes.
    pub file_bytes: u64,
    /// Bytes of the file currently resident in the page cache (page granular).
    pub resident_bytes: u64,
}

/// Page-cache state of a set of files, used to make load-time measurements comparable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PageCacheState {
    /// Under 5% resident: the load reads from storage.
    Cold,
    /// 5–95% resident.
    Partial,
    /// Over 95% resident: the load is served from RAM.
    Warm,
    /// Residency could not be probed on this platform.
    Unknown,
}

impl PageCacheState {
    /// Classify `resident_bytes` of `total_bytes`.
    #[must_use]
    pub const fn classify(resident_bytes: u64, total_bytes: u64) -> Self {
        if total_bytes == 0 {
            return Self::Unknown;
        }
        let permille = resident_bytes
            .saturating_mul(PERMILLE)
            .div_euclid(total_bytes);
        if permille < COLD_BELOW_PERMILLE {
            Self::Cold
        } else if permille > WARM_ABOVE_PERMILLE {
            Self::Warm
        } else {
            Self::Partial
        }
    }
}

const PERMILLE: u64 = 1_000;
const COLD_BELOW_PERMILLE: u64 = 50;
const WARM_ABOVE_PERMILLE: u64 = 950;

/// Probe how much of `path` is resident in the page cache (`mmap` + `mincore`, Unix only).
///
/// Maps the file in bounded windows so it also works for multi-GiB files on 32-bit targets.
///
/// # Errors
/// Returns an I/O error if the file cannot be opened, mapped or queried.
#[cfg(unix)]
pub fn probe_file_page_cache_residency(
    path: &std::path::Path,
) -> std::io::Result<FileCacheResidency> {
    use std::os::fd::AsRawFd;

    const WINDOW_BYTES: u64 = 1 << 30;
    let file = std::fs::File::open(path)?;
    let file_bytes = file.metadata()?.len();
    let page = unix::page_size();
    let mut resident_pages = 0usize;
    let mut offset = 0u64;
    let mut vec = Vec::new();
    while offset < file_bytes {
        let len = (file_bytes - offset).min(WINDOW_BYTES);
        let len_usize = usize::try_from(len).map_err(std::io::Error::other)?;
        let off = libc::off_t::try_from(offset).map_err(std::io::Error::other)?;
        // SAFETY: read-only shared mapping of `len` bytes of an open file at a page-aligned
        // offset (`WINDOW_BYTES` is a multiple of every supported page size).
        let addr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len_usize,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                off,
            )
        };
        if addr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        vec.clear();
        vec.resize(len_usize.div_ceil(page), 0u8);
        // SAFETY: `addr` is a live mapping of `len_usize` bytes and `vec` holds one byte per page.
        let rc = unsafe { libc::mincore(addr, len_usize, vec.as_mut_ptr().cast()) };
        let err = (rc != 0).then(std::io::Error::last_os_error);
        // SAFETY: unmapping exactly the mapping created above.
        let unmap_rc = unsafe { libc::munmap(addr, len_usize) };
        if let Some(err) = err {
            return Err(err);
        }
        if unmap_rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        resident_pages += vec.iter().filter(|b| **b & 1 == 1).count();
        offset += len;
    }
    let resident_bytes = u64::try_from(resident_pages.saturating_mul(page))
        .map_err(std::io::Error::other)?
        .min(file_bytes);
    Ok(FileCacheResidency {
        file_bytes,
        resident_bytes,
    })
}

/// Page-cache residency probing is unavailable on this platform.
///
/// # Errors
/// Always returns [`std::io::ErrorKind::Unsupported`].
#[cfg(not(unix))]
pub fn probe_file_page_cache_residency(
    _path: &std::path::Path,
) -> std::io::Result<FileCacheResidency> {
    Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
}

/// Ask the OS to drop `path`'s clean pages from the page cache, for cold-load measurements.
///
/// Returns `Ok(true)` when eviction was requested (Linux/Android `posix_fadvise(DONTNEED)`),
/// `Ok(false)` where unprivileged eviction does not exist (Apple, Windows): the caller must then
/// report the measured residency instead of assuming a cold cache.
///
/// # Errors
/// Returns an I/O error if the file cannot be opened or the advice is rejected.
pub fn evict_file_from_page_cache(path: &std::path::Path) -> std::io::Result<bool> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        use std::os::fd::AsRawFd;
        let file = std::fs::File::open(path)?;
        // SAFETY: valid open descriptor; offset 0 / len 0 advises the whole file.
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        if rc != 0 {
            return Err(std::io::Error::from_raw_os_error(rc));
        }
        Ok(true)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _metadata = std::fs::metadata(path)?;
        Ok(false)
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
const PROC_SELF_IO_PATH: &str = "/proc/self/io";
#[cfg(any(target_os = "linux", target_os = "android"))]
const PROC_SELF_STATUS_PATH: &str = "/proc/self/status";
#[cfg(any(target_os = "linux", target_os = "android"))]
const PROC_MEMINFO_PATH: &str = "/proc/meminfo";

/// Parse a `Key:   1234 kB` line from `/proc/self/status` or `/proc/meminfo` into bytes.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn status_field_bytes(text: &str, key: &str) -> Option<u64> {
    text.lines()
        .find_map(|line| line.strip_prefix(key))
        .and_then(crate::telemetry::parse_kb_line)
        .and_then(|kb| kb.checked_mul(crate::constants::KIB))
}

#[cfg(unix)]
mod unix {
    const MICROS_PER_SEC: u64 = 1_000_000;

    pub(super) fn getrusage_self() -> Option<libc::rusage> {
        let mut usage = core::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `usage` is a valid, writable `rusage` buffer for `RUSAGE_SELF`.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `getrusage` returned 0, so it fully initialised `usage` (it was also zeroed).
        Some(unsafe { usage.assume_init() })
    }

    /// System page size in bytes (`sysconf(_SC_PAGESIZE)`), used for `mincore` vectors.
    pub(super) fn page_size() -> usize {
        const FALLBACK_PAGE_BYTES: usize = 4_096;
        // SAFETY: `sysconf` has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(page).unwrap_or(FALLBACK_PAGE_BYTES).max(1)
    }

    /// Convert a non-negative `rusage`/`timeval` field to `u64`.
    ///
    /// Generic because the field widths differ per target (`suseconds_t` is `i32` on Apple and
    /// `i64` on 64-bit Linux; `c_long` is 32-bit on 32-bit Android).
    pub(super) fn non_negative_to_u64<T>(v: T) -> Option<u64>
    where
        T: Copy + core::fmt::Display,
        u64: TryFrom<T>,
        <u64 as TryFrom<T>>::Error: core::fmt::Display,
    {
        match u64::try_from(v) {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::debug!(error = %err, value = %v, "negative rusage counter from getrusage");
                None
            }
        }
    }

    pub(super) fn timeval_us(tv: libc::timeval) -> Option<u64> {
        let secs = non_negative_to_u64(tv.tv_sec)?;
        let micros = non_negative_to_u64(tv.tv_usec)?;
        Some(secs.saturating_mul(MICROS_PER_SEC).saturating_add(micros))
    }
}

#[cfg(target_vendor = "apple")]
mod apple {
    use super::HostSwapBytes;

    // `libc` (>= 0.2.191) only binds `proc_pid_rusage` for macOS, but libSystem exports it on
    // every Apple OS (iOS reads its Jetsam `phys_footprint` through it), so bind it here.
    unsafe extern "C" {
        fn proc_pid_rusage(
            pid: libc::c_int,
            flavor: libc::c_int,
            buffer: *mut libc::rusage_info_t,
        ) -> libc::c_int;
    }

    pub(super) fn rusage_info_v4_self() -> Option<libc::rusage_info_v4> {
        let pid = match libc::c_int::try_from(std::process::id()) {
            Ok(p) => p,
            Err(err) => {
                tracing::debug!(error = %err, "process id exceeds libc::c_int");
                return None;
            }
        };
        let mut info = core::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
        // SAFETY: `info` is a writable `rusage_info_v4`, which is what `RUSAGE_INFO_V4` fills.
        let rc = unsafe {
            proc_pid_rusage(
                pid,
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr().cast::<libc::rusage_info_t>(),
            )
        };
        if rc != 0 {
            return None;
        }
        // SAFETY: `proc_pid_rusage` returned 0 and initialised `info` (it was also zeroed).
        Some(unsafe { info.assume_init() })
    }

    pub(super) fn swap_usage() -> Option<HostSwapBytes> {
        let mut usage = core::mem::MaybeUninit::<libc::xsw_usage>::zeroed();
        let mut len = size_of::<libc::xsw_usage>();
        // SAFETY: `usage` is a writable `xsw_usage` of `len` bytes, the type `vm.swapusage`
        // returns; the name is a valid NUL-terminated C string and no new value is set.
        let rc = unsafe {
            libc::sysctlbyname(
                c"vm.swapusage".as_ptr(),
                usage.as_mut_ptr().cast::<libc::c_void>(),
                &raw mut len,
                core::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return None;
        }
        // SAFETY: `sysctlbyname` returned 0 and filled `usage` (it was also zeroed).
        let usage = unsafe { usage.assume_init() };
        Some(HostSwapBytes {
            total_bytes: usage.xsu_total,
            used_bytes: usage.xsu_used,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_counters_are_monotonic_and_delta_saturates() {
        let Some(before) = probe_process_resource_counters() else {
            return;
        };
        let mut sink = 0u64;
        for i in 0..100_000u64 {
            sink = sink.wrapping_add(i.rotate_left(7));
        }
        assert_ne!(sink, 1);
        let after = probe_process_resource_counters().unwrap_or(before);
        let delta = after.delta_since(&before);
        assert!(after.user_cpu_us >= before.user_cpu_us);
        assert_eq!(before.delta_since(&after).minor_faults, 0);
        assert!(delta.minor_faults <= after.minor_faults);
    }

    #[test]
    fn memory_snapshot_reports_resident_memory_where_supported() {
        let snap = probe_process_memory_snapshot();
        if cfg!(any(
            target_os = "linux",
            target_os = "android",
            target_vendor = "apple"
        )) {
            assert!(snap.rss_bytes.is_some_and(|b| b > 0));
            assert!(snap.peak_rss_bytes.is_some_and(|b| b > 0));
        }
        if cfg!(target_vendor = "apple") {
            assert!(snap.phys_footprint_bytes.is_some_and(|b| b > 0));
            // XNU refreshes `ri_lifetime_max_phys_footprint` lazily, so while other test threads
            // allocate it can briefly trail the live footprint read in the same call.
            assert!(snap.peak_phys_footprint_bytes.is_some_and(|b| b > 0));
        }
    }

    #[test]
    fn page_cache_residency_sees_a_freshly_written_file() {
        let dir = std::env::temp_dir().join(format!("flm_pcache_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("probe.bin");
        std::fs::write(&path, vec![7u8; 1 << 20]).expect("write probe file");
        let res = probe_file_page_cache_residency(&path);
        if cfg!(unix) {
            let res = res.expect("mincore residency");
            assert_eq!(res.file_bytes, 1 << 20);
            assert!(res.resident_bytes <= res.file_bytes);
            // A file we just wrote is (almost always) still cached.
            assert!(res.resident_bytes > 0);
        }
        let evicted = evict_file_from_page_cache(&path).expect("evict advice");
        assert_eq!(
            evicted,
            cfg!(any(target_os = "linux", target_os = "android"))
        );
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn page_cache_state_classification() {
        assert_eq!(PageCacheState::classify(0, 100), PageCacheState::Cold);
        assert_eq!(PageCacheState::classify(50, 100), PageCacheState::Partial);
        assert_eq!(PageCacheState::classify(100, 100), PageCacheState::Warm);
        assert_eq!(PageCacheState::classify(0, 0), PageCacheState::Unknown);
    }

    #[test]
    fn disk_read_bytes_is_monotonic_where_supported() {
        if let (Some(a), Some(b)) = (
            probe_process_disk_read_bytes(),
            probe_process_disk_read_bytes(),
        ) {
            assert!(b >= a);
        }
        if let Some(c) = probe_process_resource_counters() {
            assert_eq!(
                c.block_input_bytes().is_some(),
                cfg!(any(target_os = "linux", target_os = "android"))
            );
        }
    }

    #[test]
    fn swap_used_never_exceeds_total() {
        if let Some(swap) = probe_host_swap_bytes() {
            assert!(swap.used_bytes <= swap.total_bytes);
        }
    }
}
