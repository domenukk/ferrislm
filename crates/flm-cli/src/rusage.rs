//! Process resource usage and peak memory (RSS) tracking.

/// Retrieve the peak resident set size (RSS) in bytes for the current process.
///
/// Delegates to [`flm_common::probe_process_peak_rss_bytes`] (Golden Rule 23).
#[must_use]
pub fn get_peak_rss_bytes() -> u64 {
    match flm_common::probe_process_peak_rss_bytes().as_ref() {
        Some(&val) => val,
        None => 0,
    }
}

/// Retrieve the total physical system RAM in bytes.
///
/// Delegates to [`flm_common::probe_os_meminfo_bytes`] (Golden Rule 23).
#[must_use]
pub fn get_total_system_memory_bytes() -> u64 {
    flm_common::probe_os_meminfo_bytes().map_or(0, |mem| mem.total_bytes)
}
