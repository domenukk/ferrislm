//! Cross-platform in-process host operating system FFI probes for physical memory,
//! process resident working set (`RSS`), and filesystem capacity (`L106.F.1`).
//!
//! Uses direct OS calls (`sysctlbyname` + `host_statistics64` + `os_proc_available_memory` on Apple,
//! `GlobalMemoryStatusEx` / `K32GetProcessMemoryInfo` / `GetDiskFreeSpaceExW` on Windows, and
//! `sysconf` / `getrusage` / `statvfs` on POSIX) with zero subprocess forks.

#[cfg(target_vendor = "apple")]
const DARWIN_DEFAULT_PAGE_BYTES: u64 = 16_384;

#[cfg(unix)]
const DEFAULT_UNIX_PAGE_BYTES: u64 = 4_096;

/// Canonical POSIX `O_NOFOLLOW` open flag from `libc::O_NOFOLLOW` across all Unix targets (`Wave R3-B`).
#[cfg(unix)]
pub const UNIX_O_NOFOLLOW: i32 = libc::O_NOFOLLOW;

#[cfg(all(unix, not(target_vendor = "apple")))]
const BYTES_PER_KIB: u64 = 1_024;

/// Snapshot of in-process host physical memory counters in bytes (`L106.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InProcessMeminfoBytes {
    /// Total physical RAM (`MemTotal` / `hw.memsize` / `ullTotalPhys`) in bytes.
    pub total_bytes: u64,
    /// Reclaimable/available physical RAM in bytes.
    pub available_bytes: u64,
    /// Immediately free physical RAM in bytes.
    pub free_bytes: u64,
}

/// Snapshot of in-process filesystem capacity and available space in bytes (`L106.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InProcessDiskSpaceBytes {
    /// Available disk space for unprivileged callers in bytes.
    pub free_bytes: u64,
    /// Total volume capacity in bytes.
    pub total_bytes: u64,
}

/// Snapshot of Darwin `vm_statistics64` page counters (`L106.F.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DarwinHostVmPageCounts {
    /// Free physical pages (`vm_statistics64::free_count`).
    pub free_count: u32,
    /// Speculatively read-ahead pages (`vm_statistics64::speculative_count`).
    pub speculative_count: u32,
    /// Inactive pages eligible for reclamation (`vm_statistics64::inactive_count`).
    pub inactive_count: u32,
    /// Purgeable volatile pages (`vm_statistics64::purgeable_count`).
    pub purgeable_count: u32,
    /// Clean file-backed pages (`vm_statistics64::external_page_count`).
    pub external_page_count: u32,
}

/// Computes Darwin physical memory metrics from `hw.memsize`, `vm_statistics64` counters,
/// and optional `os_proc_available_memory()` Jetsam ceiling (`iOS`/`visionOS` `1.0–2.5 GB` cap).
#[must_use]
pub fn compute_darwin_host_vm_meminfo(
    total_bytes: u64,
    page_bytes: u64,
    counts: DarwinHostVmPageCounts,
    os_proc_avail_bytes: Option<u64>,
) -> InProcessMeminfoBytes {
    let free_count = u64::from(counts.free_count);
    let speculative_count = u64::from(counts.speculative_count);
    let inactive_count = u64::from(counts.inactive_count);
    let purgeable_count = u64::from(counts.purgeable_count);
    let external_page_count = u64::from(counts.external_page_count);

    let free_pages = free_count.saturating_add(speculative_count);
    let reclaimable_inactive = free_pages
        .saturating_add(inactive_count)
        .saturating_add(purgeable_count);
    let avail_pages = if external_page_count > 0 {
        free_count
            .saturating_add(external_page_count)
            .saturating_add(purgeable_count)
            .saturating_add(inactive_count >> 1)
            .max(reclaimable_inactive)
    } else {
        reclaimable_inactive
    };

    let raw_free_bytes = free_pages.saturating_mul(page_bytes).min(total_bytes);
    let base_available_bytes = avail_pages.saturating_mul(page_bytes).min(total_bytes);
    let available_bytes = match os_proc_avail_bytes {
        Some(jetsam_limit) if jetsam_limit > 0 => jetsam_limit.min(total_bytes),
        _ => base_available_bytes,
    };

    InProcessMeminfoBytes {
        total_bytes,
        available_bytes,
        free_bytes: raw_free_bytes.min(available_bytes),
    }
}

/// Computes the Apple Unified Buffer Cache (`UBC`) clean-page budget in bytes from
/// `hw.memsize` and `vm_statistics64` counters without clamping to `os_proc_available_memory()`.
///
/// Clean `UBC` pages (`external_page_count`) are excluded from the iOS Jetsam `phys_footprint`
/// dirty limit and are automatically reclaimed by XNU under memory pressure. Capping at
/// `min(base_available_bytes * 4 / 5, total_bytes * 9 / 16)` keeps dense checkpoints such as
/// `Meta-Llama-3.1-8B-Instruct-4bit` (`4.52 GB`) 100% cached in clean RAM on an 8 GiB iPhone while
/// preventing cyclic LRU self-eviction on larger checkpoints such as `Qwen3.5-9B-MLX-4bit` (`5.95 GB`).
#[must_use]
pub fn compute_darwin_ubc_cache_budget_bytes(
    total_bytes: u64,
    page_bytes: u64,
    counts: DarwinHostVmPageCounts,
) -> u64 {
    let host_mem = compute_darwin_host_vm_meminfo(total_bytes, page_bytes, counts, None);
    let avail_budget = host_mem.available_bytes.saturating_mul(4).div_euclid(5);
    let total_cap = total_bytes.saturating_mul(9).div_euclid(16);
    avail_budget.min(total_cap)
}

/// Probes the Apple Unified Buffer Cache (`UBC`) clean-page budget in bytes on Darwin/iOS targets.
#[must_use]
#[cfg_attr(
    not(target_vendor = "apple"),
    expect(
        clippy::missing_const_for_fn,
        reason = "Queries Mach host_statistics64 FFI on Apple targets"
    )
)]
pub fn probe_apple_ubc_cache_budget_bytes() -> Option<u64> {
    #[cfg(target_vendor = "apple")]
    {
        let (total_bytes, page_bytes, counts) = darwin_raw_vm_snapshot()?;
        Some(compute_darwin_ubc_cache_budget_bytes(
            total_bytes,
            page_bytes,
            counts,
        ))
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        None
    }
}

/// Probes total, reclaimable available, and free physical memory in bytes via in-process OS calls (`L106.F.1`).
///
/// Uses `sysctlbyname(c"hw.memsize")` + `mach_host_self()` / `host_statistics64(HOST_VM_INFO64)` +
/// `os_proc_available_memory()` on Darwin/iOS, `GlobalMemoryStatusEx` on Windows, and `sysconf` on Unix
/// with zero subprocess forks.
#[must_use]
#[cfg_attr(
    not(any(
        target_vendor = "apple",
        windows,
        all(
            unix,
            not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
        )
    )),
    expect(
        clippy::missing_const_for_fn,
        reason = "Calls OS FFI on Apple, Windows, and BSD targets"
    )
)]
pub fn probe_in_process_meminfo_bytes() -> Option<InProcessMeminfoBytes> {
    #[cfg(target_vendor = "apple")]
    {
        darwin_in_process_meminfo_bytes()
    }
    #[cfg(all(
        unix,
        not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
    ))]
    {
        unix_sysconf_in_process_meminfo_bytes()
    }
    #[cfg(windows)]
    {
        windows_in_process_meminfo_bytes()
    }
    #[cfg(not(any(
        target_vendor = "apple",
        windows,
        all(
            unix,
            not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
        )
    )))]
    {
        None
    }
}

#[cfg(target_vendor = "apple")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MachVmStatistics64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
}

#[cfg(target_vendor = "apple")]
fn darwin_raw_vm_snapshot() -> Option<(u64, u64, DarwinHostVmPageCounts)> {
    const HOST_VM_INFO64_FLAVOR: core::ffi::c_int = 4;
    /// Number of 32-bit integer words in Darwin XNU `vm_statistics64_data_t` (`HOST_VM_INFO64_COUNT`).
    const HOST_VM_INFO64_COUNT: u32 = 38;
    const KERN_SUCCESS_CODE: core::ffi::c_int = 0;

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const core::ffi::c_char,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut core::ffi::c_void,
            newlen: usize,
        ) -> core::ffi::c_int;
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> core::ffi::c_int;
        fn host_statistics64(
            host_priv: u32,
            flavor: core::ffi::c_int,
            host_info_out: *mut i32,
            host_info_out_cnt: *mut u32,
        ) -> core::ffi::c_int;
    }

    let mut total_bytes: u64 = 0;
    let mut size = size_of::<u64>();
    // SAFETY: `total_bytes` and `size` point to valid stack variables for `hw.memsize`.
    let rc = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut total_bytes).cast::<core::ffi::c_void>(),
            &raw mut size,
            core::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || total_bytes == 0 {
        return None;
    }

    // SAFETY: `mach_host_self` returns the host Mach port.
    let host_port = unsafe { mach_host_self() };
    let mut page_size: usize = 0;
    // SAFETY: `page_size` is a valid stack output pointer.
    let page_rc = unsafe { host_page_size(host_port, &raw mut page_size) };
    let page_bytes = if page_rc == KERN_SUCCESS_CODE && page_size > 0 {
        page_size as u64
    } else {
        DARWIN_DEFAULT_PAGE_BYTES
    };

    let mut vm_stat = MachVmStatistics64::default();
    let mut count = HOST_VM_INFO64_COUNT;
    // SAFETY: `vm_stat` has the exact layout of XNU `vm_statistics64_data_t`.
    let stat_rc = unsafe {
        host_statistics64(
            host_port,
            HOST_VM_INFO64_FLAVOR,
            (&raw mut vm_stat).cast::<i32>(),
            &raw mut count,
        )
    };
    if stat_rc != KERN_SUCCESS_CODE {
        return None;
    }

    let counts = DarwinHostVmPageCounts {
        free_count: vm_stat.free_count,
        speculative_count: vm_stat.speculative_count,
        inactive_count: vm_stat.inactive_count,
        purgeable_count: vm_stat.purgeable_count,
        external_page_count: vm_stat.external_page_count,
    };
    Some((total_bytes, page_bytes, counts))
}

#[cfg(target_vendor = "apple")]
fn darwin_in_process_meminfo_bytes() -> Option<InProcessMeminfoBytes> {
    #[cfg(not(target_os = "macos"))]
    unsafe extern "C" {
        fn os_proc_available_memory() -> usize;
    }

    let (total_bytes, page_bytes, counts) = darwin_raw_vm_snapshot()?;

    #[cfg(not(target_os = "macos"))]
    let os_proc_avail = {
        // SAFETY: `os_proc_available_memory` is a thread-safe libSystem query returning remaining Jetsam budget.
        let jetsam_avail = unsafe { os_proc_available_memory() } as u64;
        let footprint = crate::process_probe::probe_process_memory_snapshot().phys_footprint_bytes;
        Some(match footprint {
            Some(used) if jetsam_avail > 0 => {
                // `max(1)`: a zero reading means "no Jetsam limit" to the caller, not "nothing left".
                crate::memory_budget::ios_system_safe_available_bytes(
                    jetsam_avail,
                    total_bytes,
                    used,
                )
                .max(1)
            }
            _ => jetsam_avail,
        })
    };
    #[cfg(target_os = "macos")]
    let os_proc_avail = None;

    Some(compute_darwin_host_vm_meminfo(
        total_bytes,
        page_bytes,
        counts,
        os_proc_avail,
    ))
}

#[cfg(all(
    unix,
    not(any(target_os = "linux", target_os = "android", target_vendor = "apple"))
))]
fn unix_sysconf_in_process_meminfo_bytes() -> Option<InProcessMeminfoBytes> {
    const SC_PAGESIZE: core::ffi::c_int = 30;
    const SC_PHYS_PAGES: core::ffi::c_int = 85;
    const SC_AVPHYS_PAGES: core::ffi::c_int = 86;

    unsafe extern "C" {
        fn sysconf(name: core::ffi::c_int) -> core::ffi::c_long;
    }

    // SAFETY: `sysconf` is a standard POSIX query with no pointer arguments.
    let page_size_raw = unsafe { sysconf(SC_PAGESIZE) };
    // SAFETY: `sysconf` is a standard POSIX query with no pointer arguments.
    let phys_pages_raw = unsafe { sysconf(SC_PHYS_PAGES) };
    // SAFETY: `sysconf` is a standard POSIX query with no pointer arguments.
    let avphys_pages_raw = unsafe { sysconf(SC_AVPHYS_PAGES) };

    let page_size = match u64::try_from(page_size_raw) {
        Ok(v) if v > 0 => v,
        Ok(_) => DEFAULT_UNIX_PAGE_BYTES,
        Err(err) => {
            tracing::debug!(error = %err, "sysconf(_SC_PAGESIZE) returned negative value");
            DEFAULT_UNIX_PAGE_BYTES
        }
    };
    let phys_pages = match u64::try_from(phys_pages_raw) {
        Ok(v) if v > 0 => v,
        Ok(_) => return None,
        Err(err) => {
            tracing::debug!(error = %err, "sysconf(_SC_PHYS_PAGES) returned negative value");
            return None;
        }
    };
    let avphys_pages = match u64::try_from(avphys_pages_raw) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "sysconf(_SC_AVPHYS_PAGES) returned negative value");
            0
        }
    };

    let total_bytes = phys_pages.checked_mul(page_size)?;
    let avail_bytes = avphys_pages.saturating_mul(page_size).min(total_bytes);
    Some(InProcessMeminfoBytes {
        total_bytes,
        available_bytes: avail_bytes,
        free_bytes: avail_bytes,
    })
}

#[cfg(windows)]
fn windows_in_process_meminfo_bytes() -> Option<InProcessMeminfoBytes> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let Ok(dw_length) = u32::try_from(size_of::<MemoryStatusEx>()) else {
        return None;
    };
    let mut status = MemoryStatusEx {
        dw_length,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a valid stack-allocated `MemoryStatusEx` with `dw_length` initialized.
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    if ok == 0 || status.ull_total_phys == 0 {
        return None;
    }
    let total_bytes = status.ull_total_phys;
    let available_bytes = status.ull_avail_phys.min(total_bytes);
    Some(InProcessMeminfoBytes {
        total_bytes,
        available_bytes,
        free_bytes: available_bytes,
    })
}

/// Probes the current process peak resident set size (`RSS`) in bytes via in-process OS calls
/// (`/proc/self/statm`, `getrusage(RUSAGE_SELF)`, or `K32GetProcessMemoryInfo`) (`L106.F.1`).
#[must_use]
pub fn probe_in_process_peak_rss_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        match std::fs::read_to_string("/proc/self/statm") {
            Ok(statm) => {
                if let Some(second_field) = statm.split_whitespace().nth(1) {
                    match second_field.parse::<u64>() {
                        Ok(rss_pages) if rss_pages > 0 => {
                            return rss_pages.checked_mul(DEFAULT_UNIX_PAGE_BYTES);
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::debug!(error = %err, "Failed to parse /proc/self/statm RSS pages");
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "/proc/self/statm not available");
            }
        }
        unix_getrusage_maxrss_bytes()
    }
    #[cfg(windows)]
    {
        windows_in_process_peak_rss_bytes()
    }
    #[cfg(not(any(unix, windows)))]
    {
        tracing::trace!("in-process peak RSS probe unsupported on this target");
        None
    }
}

#[cfg(unix)]
fn unix_getrusage_maxrss_bytes() -> Option<u64> {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PosixTimeval {
        tv_sec: i64,
        tv_usec: i64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PosixRusage {
        utime: PosixTimeval,
        stime: PosixTimeval,
        maxrss: core::ffi::c_long,
        pad: [core::ffi::c_long; 14],
    }

    unsafe extern "C" {
        fn getrusage(who: core::ffi::c_int, usage: *mut PosixRusage) -> core::ffi::c_int;
    }

    let mut usage = PosixRusage::default();
    // SAFETY: `usage` is a valid stack-allocated `rusage` structure for `RUSAGE_SELF` (0).
    let rc = unsafe { getrusage(0, &raw mut usage) };
    if rc != 0 || usage.maxrss <= 0 {
        return None;
    }
    let maxrss = match u64::try_from(usage.maxrss) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, "ru_maxrss conversion to u64 failed");
            return None;
        }
    };
    #[cfg(target_vendor = "apple")]
    {
        Some(maxrss)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        maxrss.checked_mul(BYTES_PER_KIB)
    }
}

#[cfg(windows)]
fn windows_in_process_peak_rss_bytes() -> Option<u64> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let cb = match u32::try_from(size_of::<ProcessMemoryCounters>()) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, "ProcessMemoryCounters size overflowed u32");
            return None;
        }
    };
    let mut counters = ProcessMemoryCounters {
        cb,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    // SAFETY: `GetCurrentProcess` returns the pseudo-handle for the current process.
    let process_handle = unsafe { GetCurrentProcess() };
    // SAFETY: `process_handle` is the current process pseudo-handle and `counters` is sized by `cb`.
    let ok = unsafe { K32GetProcessMemoryInfo(process_handle, &raw mut counters, cb) };
    if ok == 0 || counters.peak_working_set_size == 0 {
        return None;
    }
    match u64::try_from(counters.peak_working_set_size) {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(error = %err, "peak_working_set_size conversion failed");
            None
        }
    }
}

#[cfg(windows)]
pub(crate) fn windows_host_swap_bytes() -> Option<crate::process_probe::HostSwapBytes> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let Ok(dw_length) = u32::try_from(size_of::<MemoryStatusEx>()) else {
        return None;
    };
    let mut status = MemoryStatusEx {
        dw_length,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a valid stack-allocated `MemoryStatusEx` with `dw_length` initialized.
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    if ok == 0 || status.ull_total_page_file == 0 {
        return None;
    }
    let total_bytes = status.ull_total_page_file;
    let free_bytes = status.ull_avail_page_file.min(total_bytes);
    let used_bytes = total_bytes.saturating_sub(free_bytes);
    Some(crate::process_probe::HostSwapBytes {
        total_bytes,
        used_bytes,
    })
}

#[cfg(windows)]
pub(crate) fn windows_process_resource_counters()
-> Option<crate::process_probe::ProcessResourceCounters> {
    const INTERVALS_PER_MICROSECOND: u64 = 10;

    #[repr(C)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn GetProcessTimes(
            hProcess: *mut core::ffi::c_void,
            lpCreationTime: *mut FileTime,
            lpExitTime: *mut FileTime,
            lpKernelTime: *mut FileTime,
            lpUserTime: *mut FileTime,
        ) -> i32;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    // SAFETY: GetCurrentProcess returns a valid pseudo-handle for the current process.
    let process = unsafe { GetCurrentProcess() };
    let mut creation = FileTime {
        dw_low_date_time: 0,
        dw_high_date_time: 0,
    };
    let mut exit = FileTime {
        dw_low_date_time: 0,
        dw_high_date_time: 0,
    };
    let mut kernel = FileTime {
        dw_low_date_time: 0,
        dw_high_date_time: 0,
    };
    let mut user = FileTime {
        dw_low_date_time: 0,
        dw_high_date_time: 0,
    };

    // SAFETY: All pointers refer to valid stack-allocated FileTime structures.
    let times_ok = unsafe {
        GetProcessTimes(
            process,
            &raw mut creation,
            &raw mut exit,
            &raw mut kernel,
            &raw mut user,
        )
    };
    if times_ok == 0 {
        return None;
    }

    let filetime_to_us = |ft: FileTime| -> u64 {
        let raw = (u64::from(ft.dw_high_date_time) << 32) | u64::from(ft.dw_low_date_time);
        raw.div_euclid(INTERVALS_PER_MICROSECOND)
    };

    let cb = match u32::try_from(size_of::<ProcessMemoryCounters>()) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, "ProcessMemoryCounters size overflowed u32");
            return None;
        }
    };
    let mut mem_counters = ProcessMemoryCounters {
        cb,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    // SAFETY: process is a valid pseudo-handle and mem_counters has cb initialized.
    let mem_ok = unsafe { K32GetProcessMemoryInfo(process, &raw mut mem_counters, cb) };
    let faults = if mem_ok != 0 {
        u64::from(mem_counters.page_fault_count)
    } else {
        0
    };

    Some(crate::process_probe::ProcessResourceCounters {
        minor_faults: faults,
        major_faults: 0,
        voluntary_ctx_switches: 0,
        involuntary_ctx_switches: 0,
        user_cpu_us: filetime_to_us(user),
        system_cpu_us: filetime_to_us(kernel),
        block_input_ops: 0,
    })
}

/// Probes volume free and total bytes via in-process OS calls (`statvfs` on Unix,
/// `GetDiskFreeSpaceExW` on Windows) with zero subprocess forks (`L106.F.1`).
#[must_use]
pub fn probe_in_process_disk_space_bytes(
    path: &std::path::Path,
) -> Option<InProcessDiskSpaceBytes> {
    #[cfg(unix)]
    {
        unix_statvfs_disk_space_bytes(path)
    }
    #[cfg(windows)]
    {
        windows_get_disk_free_space_bytes(path)
    }
    #[cfg(not(any(unix, windows)))]
    {
        tracing::trace!(
            ?path,
            "in-process disk space probe unsupported on this target"
        );
        None
    }
}

#[cfg(unix)]
fn unix_statvfs_disk_space_bytes(path: &std::path::Path) -> Option<InProcessDiskSpaceBytes> {
    use std::os::unix::ffi::OsStrExt;

    #[cfg(not(target_vendor = "apple"))]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PosixStatvfs {
        bsize: core::ffi::c_ulong,
        frsize: core::ffi::c_ulong,
        blocks: u64,
        bfree: u64,
        bavail: u64,
        files: u64,
        ffree: u64,
        favail: u64,
        fsid: core::ffi::c_ulong,
        flag: core::ffi::c_ulong,
        namemax: core::ffi::c_ulong,
        spare: [core::ffi::c_int; 6],
    }

    #[cfg(target_vendor = "apple")]
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PosixStatvfs {
        bsize: core::ffi::c_ulong,
        frsize: core::ffi::c_ulong,
        blocks: u32,
        bfree: u32,
        bavail: u32,
        files: u32,
        ffree: u32,
        favail: u32,
        fsid: core::ffi::c_ulong,
        flag: core::ffi::c_ulong,
        namemax: core::ffi::c_ulong,
    }

    unsafe extern "C" {
        fn statvfs(path: *const core::ffi::c_char, buf: *mut PosixStatvfs) -> core::ffi::c_int;
    }

    let c_path = match std::ffi::CString::new(path.as_os_str().as_bytes()) {
        Ok(cstr) => cstr,
        Err(err) => {
            tracing::debug!(error = %err, "Path contained interior NUL byte for statvfs");
            return None;
        }
    };
    let mut vfs = PosixStatvfs::default();
    // SAFETY: `c_path` is NUL-terminated and `vfs` is a stack-allocated `statvfs` buffer.
    let rc = unsafe { statvfs(c_path.as_ptr(), &raw mut vfs) };
    if rc != 0 {
        return None;
    }
    let frsize_raw = if vfs.frsize > 0 {
        vfs.frsize
    } else {
        vfs.bsize
    };
    #[cfg(not(target_vendor = "apple"))]
    let (frsize, blocks, bavail) = (frsize_raw, vfs.blocks, vfs.bavail);
    #[cfg(target_vendor = "apple")]
    let (frsize, blocks, bavail) = (frsize_raw, u64::from(vfs.blocks), u64::from(vfs.bavail));
    let total_bytes = blocks.checked_mul(frsize)?;
    if total_bytes == 0 {
        return None;
    }
    let free_bytes = bavail.checked_mul(frsize)?.min(total_bytes);
    Some(InProcessDiskSpaceBytes {
        free_bytes,
        total_bytes,
    })
}

#[cfg(windows)]
fn windows_get_disk_free_space_bytes(path: &std::path::Path) -> Option<InProcessDiskSpaceBytes> {
    use std::os::windows::ffi::OsStrExt;

    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    wide.push(0);
    let mut free_avail: u64 = 0;
    let mut total_bytes: u64 = 0;
    let mut total_free: u64 = 0;
    // SAFETY: `wide` is NUL-terminated UTF-16 and output pointers reference valid stack u64s.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &raw mut free_avail,
            &raw mut total_bytes,
            &raw mut total_free,
        )
    };
    if ok == 0 || total_bytes == 0 {
        return None;
    }
    Some(InProcessDiskSpaceBytes {
        free_bytes: free_avail.min(total_bytes),
        total_bytes,
    })
}

/// Probes 1-, 5-, and 15-minute system load averages via in-process POSIX `getloadavg`.
#[must_use]
#[cfg_attr(
    not(unix),
    expect(
        clippy::missing_const_for_fn,
        reason = "Calls getloadavg FFI on Unix targets"
    )
)]
pub fn probe_in_process_loadavg() -> Option<[f64; 3]> {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn getloadavg(loadavg: *mut f64, nelem: core::ffi::c_int) -> core::ffi::c_int;
        }
        let mut avg = [0.0f64; 3];
        // SAFETY: `avg` is a valid stack array of 3 `f64`s.
        let rc = unsafe { getloadavg(avg.as_mut_ptr(), 3) };
        if rc == 3 { Some(avg) } else { None }
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Win32 `GetStdHandle` selector for standard input (`STD_INPUT_HANDLE` = `-10`).
#[cfg(windows)]
const WIN32_STD_INPUT_HANDLE: u32 = 0xFFFF_FFF6;
/// Win32 `GetStdHandle` selector for standard output (`STD_OUTPUT_HANDLE` = `-11`).
#[cfg(windows)]
const WIN32_STD_OUTPUT_HANDLE: u32 = 0xFFFF_FFF5;
/// Win32 invalid handle sentinel returned by `GetStdHandle`.
#[cfg(windows)]
const WIN32_INVALID_HANDLE: isize = -1;
/// Win32 null handle sentinel.
#[cfg(windows)]
const WIN32_NULL_HANDLE: isize = 0;
/// Win32 console input flag: `ENABLE_PROCESSED_INPUT`.
const WIN32_ENABLE_PROCESSED_INPUT: u32 = 0x0001;
/// Win32 console input flag: `ENABLE_LINE_INPUT`.
const WIN32_ENABLE_LINE_INPUT: u32 = 0x0002;
/// Win32 console input flag: `ENABLE_ECHO_INPUT`.
const WIN32_ENABLE_ECHO_INPUT: u32 = 0x0004;
/// Win32 console input flag: `ENABLE_VIRTUAL_TERMINAL_INPUT`.
const WIN32_ENABLE_VIRTUAL_TERMINAL_INPUT: u32 = 0x0200;
/// Win32 console output flag: `ENABLE_PROCESSED_OUTPUT`.
const WIN32_ENABLE_PROCESSED_OUTPUT: u32 = 0x0001;
/// Win32 console output flag: `ENABLE_VIRTUAL_TERMINAL_PROCESSING`.
const WIN32_ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

/// Saved Win32 console input/output modes captured before entering raw terminal mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowsSavedConsoleMode {
    /// Original standard input console mode (`GetConsoleMode` on `STD_INPUT_HANDLE`).
    pub stdin_mode: u32,
    /// Original standard output console mode (`GetConsoleMode` on `STD_OUTPUT_HANDLE`).
    pub stdout_mode: u32,
}

/// Computes `(raw_stdin_with_vt, raw_stdin_basic, vt_stdout)` bitmasks for Win32 raw console mode.
#[must_use]
pub const fn compute_windows_raw_console_modes(
    stdin_mode: u32,
    stdout_mode: u32,
) -> (u32, u32, u32) {
    let basic_in = stdin_mode
        & !(WIN32_ENABLE_LINE_INPUT | WIN32_ENABLE_ECHO_INPUT | WIN32_ENABLE_PROCESSED_INPUT);
    let vt_in = basic_in | WIN32_ENABLE_VIRTUAL_TERMINAL_INPUT;
    let vt_out =
        stdout_mode | WIN32_ENABLE_PROCESSED_OUTPUT | WIN32_ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    (vt_in, basic_in, vt_out)
}

/// Enables raw console mode and virtual-terminal ANSI processing on Windows without shelling out to `stty`.
///
/// # Errors
/// Returns an [`std::io::Error`] if querying or updating the active Win32 console input handle fails.
#[cfg(windows)]
pub fn enable_windows_raw_console_mode() -> std::io::Result<WindowsSavedConsoleMode> {
    unsafe extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn GetConsoleMode(h_console_handle: isize, lp_mode: *mut u32) -> i32;
        fn SetConsoleMode(h_console_handle: isize, dw_mode: u32) -> i32;
    }

    // SAFETY: `GetStdHandle` is safe to invoke with standard selector constants.
    let stdin_handle = unsafe { GetStdHandle(WIN32_STD_INPUT_HANDLE) };
    if stdin_handle == WIN32_NULL_HANDLE || stdin_handle == WIN32_INVALID_HANDLE {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `GetStdHandle` is safe to invoke with standard selector constants.
    let stdout_handle = unsafe { GetStdHandle(WIN32_STD_OUTPUT_HANDLE) };
    if stdout_handle == WIN32_NULL_HANDLE || stdout_handle == WIN32_INVALID_HANDLE {
        return Err(std::io::Error::last_os_error());
    }

    let mut orig_in: u32 = 0;
    // SAFETY: `stdin_handle` is a validated standard input handle and `orig_in` is a valid stack pointer.
    if unsafe { GetConsoleMode(stdin_handle, &raw mut orig_in) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut orig_out: u32 = 0;
    // SAFETY: `stdout_handle` is a validated standard output handle and `orig_out` is a valid stack pointer.
    if unsafe { GetConsoleMode(stdout_handle, &raw mut orig_out) } == 0 {
        return Err(std::io::Error::last_os_error());
    }

    let (vt_in, basic_in, vt_out) = compute_windows_raw_console_modes(orig_in, orig_out);
    // SAFETY: `stdin_handle` is a validated console input handle.
    if unsafe { SetConsoleMode(stdin_handle, vt_in) } == 0 {
        let vt_err = std::io::Error::last_os_error();
        tracing::debug!(error = %vt_err, "Win32 ENABLE_VIRTUAL_TERMINAL_INPUT unavailable; falling back to basic raw input mode");
        // SAFETY: `stdin_handle` is a validated console input handle.
        if unsafe { SetConsoleMode(stdin_handle, basic_in) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    // SAFETY: `stdout_handle` is a validated console output handle.
    if unsafe { SetConsoleMode(stdout_handle, vt_out) } == 0 {
        let out_err = std::io::Error::last_os_error();
        tracing::debug!(error = %out_err, "Win32 ENABLE_VIRTUAL_TERMINAL_PROCESSING unavailable on console output");
    }

    Ok(WindowsSavedConsoleMode {
        stdin_mode: orig_in,
        stdout_mode: orig_out,
    })
}

/// Restores Win32 console modes captured by [`enable_windows_raw_console_mode`].
///
/// # Errors
/// Returns an [`std::io::Error`] if restoring either `stdin` or `stdout` console mode fails.
#[cfg(windows)]
pub fn restore_windows_console_mode(saved: WindowsSavedConsoleMode) -> std::io::Result<()> {
    unsafe extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn SetConsoleMode(h_console_handle: isize, dw_mode: u32) -> i32;
    }

    let mut first_err: Option<std::io::Error> = None;
    // SAFETY: `GetStdHandle` is safe to invoke with standard selector constants.
    let stdin_handle = unsafe { GetStdHandle(WIN32_STD_INPUT_HANDLE) };
    if stdin_handle == WIN32_NULL_HANDLE || stdin_handle == WIN32_INVALID_HANDLE {
        first_err = Some(std::io::Error::last_os_error());
    } else {
        // SAFETY: `stdin_handle` is a validated console input handle.
        if unsafe { SetConsoleMode(stdin_handle, saved.stdin_mode) } == 0 {
            first_err = Some(std::io::Error::last_os_error());
        }
    }
    // SAFETY: `GetStdHandle` is safe to invoke with standard selector constants.
    let stdout_handle = unsafe { GetStdHandle(WIN32_STD_OUTPUT_HANDLE) };
    if stdout_handle == WIN32_NULL_HANDLE || stdout_handle == WIN32_INVALID_HANDLE {
        if first_err.is_none() {
            first_err = Some(std::io::Error::last_os_error());
        }
    } else {
        // SAFETY: `stdout_handle` is a validated console output handle.
        if unsafe { SetConsoleMode(stdout_handle, saved.stdout_mode) } == 0 && first_err.is_none() {
            first_err = Some(std::io::Error::last_os_error());
        }
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Checks whether a non-TTY Windows `stdin` handle has piped or redirected file data ready
/// without blocking on an idle, unclosed parent pipe (`flm agent -p`).
#[cfg(windows)]
#[must_use]
pub fn stdin_has_piped_data_ready_windows(timeout_ms: u64) -> bool {
    const WIN32_FILE_TYPE_DISK: u32 = 0x0001;
    const WIN32_FILE_TYPE_PIPE: u32 = 0x0003;
    const WIN32_PIPE_POLL_STEP_MS: u64 = 10;

    unsafe extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn GetFileType(h_file: isize) -> u32;
        fn PeekNamedPipe(
            h_named_pipe: isize,
            lp_buffer: *mut std::ffi::c_void,
            n_buffer_size: u32,
            lp_bytes_read: *mut u32,
            lp_total_bytes_avail: *mut u32,
            lp_bytes_left_this_message: *mut u32,
        ) -> i32;
    }

    // SAFETY: `GetStdHandle` is safe to invoke with the standard input selector constant.
    let stdin_handle = unsafe { GetStdHandle(WIN32_STD_INPUT_HANDLE) };
    if stdin_handle == WIN32_NULL_HANDLE || stdin_handle == WIN32_INVALID_HANDLE {
        return false;
    }
    // SAFETY: `stdin_handle` is a validated standard input handle.
    let file_type = unsafe { GetFileType(stdin_handle) };
    if file_type == WIN32_FILE_TYPE_DISK {
        return true;
    }
    if file_type != WIN32_FILE_TYPE_PIPE {
        return false;
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms);
    loop {
        let mut bytes_avail: u32 = 0;
        // SAFETY: `stdin_handle` is a valid pipe handle; null output pointers are permitted by
        // `PeekNamedPipe` when only querying `lp_total_bytes_avail`.
        let ok = unsafe {
            PeekNamedPipe(
                stdin_handle,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                &raw mut bytes_avail,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return false;
        }
        if bytes_avail > 0 {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(WIN32_PIPE_POLL_STEP_MS));
    }
}

#[cfg(test)]
mod console_mode_tests {
    use super::{
        WIN32_ENABLE_ECHO_INPUT, WIN32_ENABLE_LINE_INPUT, WIN32_ENABLE_PROCESSED_INPUT,
        WIN32_ENABLE_PROCESSED_OUTPUT, WIN32_ENABLE_VIRTUAL_TERMINAL_INPUT,
        WIN32_ENABLE_VIRTUAL_TERMINAL_PROCESSING, compute_windows_raw_console_modes,
    };

    #[test]
    fn windows_raw_console_mode_clears_line_echo_processed_and_sets_vt() {
        let initial_in = WIN32_ENABLE_LINE_INPUT
            | WIN32_ENABLE_ECHO_INPUT
            | WIN32_ENABLE_PROCESSED_INPUT
            | 0x0040;
        let initial_out = 0x0002;
        let (vt_in, basic_in, vt_out) = compute_windows_raw_console_modes(initial_in, initial_out);
        assert_eq!(basic_in, 0x0040);
        assert_eq!(vt_in, 0x0040 | WIN32_ENABLE_VIRTUAL_TERMINAL_INPUT);
        assert_eq!(
            vt_out,
            0x0002 | WIN32_ENABLE_PROCESSED_OUTPUT | WIN32_ENABLE_VIRTUAL_TERMINAL_PROCESSING
        );
    }
}
