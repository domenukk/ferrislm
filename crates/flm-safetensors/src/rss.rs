//! Process RSS telemetry utilities.

/// Bytes per kibibyte constant.
#[cfg(all(unix, not(target_vendor = "apple")))]
const BYTES_PER_KIB: u64 = 1024;

/// Bytes per WebAssembly linear memory page (`64 KiB`).
#[cfg(target_arch = "wasm32")]
const WASM_PAGE_BYTES: u64 = 65_536;

/// Retrieve the peak resident set size (RSS) in bytes for the current process.
#[must_use]
pub fn current_peak_rss_bytes() -> u64 {
    #[cfg(target_vendor = "apple")]
    // NOLINT: libc::getrusage is the only standard Darwin syscall for peak RSS.
    #[expect(
        unsafe_code,
        reason = "libc::getrusage requires FFI call to query RUSAGE_SELF on Darwin"
    )]
    {
        use std::mem::MaybeUninit;
        let mut usage = MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `libc::getrusage` safely writes process statistics into valid stack memory.
        let ret = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if ret != 0 {
            return 0;
        }
        // SAFETY: `getrusage` returned 0 indicating success, so `usage` has been populated.
        let usage = unsafe { usage.assume_init() };
        usage.ru_maxrss.cast_unsigned()
    }
    #[cfg(all(unix, not(target_vendor = "apple")))]
    {
        const PROC_SELF_STATUS: &str = "/proc/self/status";
        const PREFIX_VM_HWM: &str = "VmHWM:";
        const PREFIX_VM_RSS: &str = "VmRSS:";
        let status = match std::fs::read_to_string(PROC_SELF_STATUS) {
            Ok(content) => content,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read /proc/self/status for peak RSS");
                return 0;
            }
        };
        for line in status.lines() {
            if let Some(rest) = line
                .strip_prefix(PREFIX_VM_HWM)
                .or_else(|| line.strip_prefix(PREFIX_VM_RSS))
                && let Some(kib_str) = rest.split_whitespace().next()
            {
                match kib_str.parse::<u64>() {
                    Ok(kib) => return kib.saturating_mul(BYTES_PER_KIB),
                    Err(err) => {
                        tracing::debug!(
                            kib_str,
                            error = %err,
                            "Failed to parse RSS KiB entry in /proc/self/status"
                        );
                    }
                }
            }
        }
        0
    }
    #[cfg(windows)]
    {
        windows_peak_rss_bytes()
    }
    #[cfg(target_arch = "wasm32")]
    {
        (core::arch::wasm32::memory_size(0) as u64).saturating_mul(WASM_PAGE_BYTES)
    }
    #[cfg(not(any(unix, windows, target_arch = "wasm32")))]
    {
        0
    }
}

#[cfg(windows)]
// NOLINT: Win32 kernel32 FFI is required to query process working set on Windows
#[expect(
    unsafe_code,
    reason = "Win32 kernel32 FFI is required to query process working set on Windows"
)]
fn windows_peak_rss_bytes() -> u64 {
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
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "ProcessMemoryCounters size overflowed u32");
            return 0;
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
    let proc_handle = unsafe { GetCurrentProcess() };
    // SAFETY: `counters` is a valid stack-allocated `ProcessMemoryCounters` with `cb` initialized to its size.
    let ok = unsafe { K32GetProcessMemoryInfo(proc_handle, &raw mut counters, cb) };
    if ok == 0 {
        return 0;
    }
    match u64::try_from(counters.peak_working_set_size) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "peak_working_set_size conversion failed");
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_current_peak_rss_bytes_returns_positive() {
        let rss = current_peak_rss_bytes();
        assert!(
            rss > 0,
            "current_peak_rss_bytes should be non-zero on supported unix"
        );
    }
}
