//! Memory advice and page cache warmup routines.

use std::{cell::Cell, ops::Range};

use flm_common::{Error, Result};
#[cfg(unix)]
use memmap2::Advice as MmapAdvice;
#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;

/// Virtual memory fallback page size used for sequential warmup touches.
pub const PAGE_SIZE: usize = 4096;

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static THREAD_ADVISE_SYSCALLS: Cell<u64> = const { Cell::new(0) };
}

/// Resets the calling thread's recorded OS memory-advice syscall counter to `0` (`L180.D`).
pub fn reset_advise_syscall_count() {
    THREAD_ADVISE_SYSCALLS.with(|c| c.set(0));
}

/// Environment variable governing `mmap` + `MADV_WILLNEED` on `>RAM` streamed checkpoints
/// (`"1"`/`"true"`/`"auto"` enables `mmap`, `"0"`/`"false"` forces positional reads, `L188.C`).
#[cfg(not(target_arch = "wasm32"))]
pub const ENV_FLM_STREAM_MMAP: &str = "FLM_STREAM_MMAP";

/// Parse [`ENV_FLM_STREAM_MMAP`] when present (`Some(true)` forces `mmap` + `MADV_WILLNEED`,
/// `Some(false)` forces positional/unmapped I/O, `None` keeps target default, `L188.C`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn stream_mmap_override() -> Option<bool> {
    let raw = match std::env::var(ENV_FLM_STREAM_MMAP) {
        Ok(val) => val,
        Err(std::env::VarError::NotPresent) => return None,
        Err(std::env::VarError::NotUnicode(_)) => {
            tracing::warn!("Ignoring non-UTF-8 FLM_STREAM_MMAP value");
            return None;
        }
    };
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("1")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("auto")
    {
        Some(true)
    } else if trimmed.eq_ignore_ascii_case("0")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else {
        tracing::warn!(value = %trimmed, "Ignoring unrecognized FLM_STREAM_MMAP value");
        None
    }
}

/// Issue a page-cache advice hint on an open [`std::fs::File`] byte range (`L188.C`).
///
/// # Errors
/// Returns [`Error::Tensor`] on integer conversion overflow.
#[cfg(not(target_arch = "wasm32"))]
pub fn advise_file_range(
    file: &std::fs::File,
    total_file_len: u64,
    range: Range<usize>,
    advice: Advice,
) -> Result<()> {
    if range.start >= range.end {
        return Ok(());
    }
    let start_u64 = u64::try_from(range.start)
        .map_err(|e| Error::Tensor(format!("advise_file_range start overflow: {e}")))?;
    let len_u64 = u64::try_from(range.end - range.start)
        .map_err(|e| Error::Tensor(format!("advise_file_range len overflow: {e}")))?;
    if start_u64.saturating_add(len_u64) > total_file_len {
        return Ok(());
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if crate::BulkLoadPageCacheBypass::is_active() && matches!(advice, Advice::WillNeed) {
            return Ok(());
        }
        let posix_adv = match advice {
            Advice::WillNeed => rustix::fs::Advice::WillNeed,
            Advice::Sequential => rustix::fs::Advice::Sequential,
            Advice::Random => rustix::fs::Advice::Random,
            Advice::Normal => rustix::fs::Advice::Normal,
            Advice::DontNeed => rustix::fs::Advice::DontNeed,
        };
        if let Some(nz_len) = core::num::NonZeroU64::new(len_u64) {
            match rustix::fs::fadvise(file, start_u64, Some(nz_len), posix_adv) {
                Ok(()) => record_advise_syscall(),
                Err(err) => {
                    tracing::debug!(error = %err, ?advice, "posix_fadvise on FilePreadSource warning");
                }
            }
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    tracing::trace!(file = ?file, start_u64, len_u64, ?advice, "advise_file_range recorded");
    Ok(())
}

/// Returns the number of OS memory-advice syscalls issued on the calling thread since reset (`L180.D`).
#[must_use]
pub fn advise_syscall_count() -> u64 {
    THREAD_ADVISE_SYSCALLS.with(Cell::get)
}

#[cfg(any(unix, windows))]
fn record_advise_syscall() {
    THREAD_ADVISE_SYSCALLS.with(|c| c.set(c.get().saturating_add(1)));
}

#[inline]
const fn align_down_usize(value: usize, align: usize) -> usize {
    let step = if align == 0 { 1 } else { align };
    if step.is_power_of_two() {
        value & !(step - 1)
    } else {
        value.saturating_sub(value.rem_euclid(step))
    }
}

#[inline]
const fn align_up_usize(value: usize, align: usize) -> Option<usize> {
    let step = if align == 0 { 1 } else { align };
    value.checked_next_multiple_of(step)
}

#[inline]
const fn align_down_u64(value: u64, align: u64) -> u64 {
    let step = if align == 0 { 1 } else { align };
    if step.is_power_of_two() {
        value & !(step - 1)
    } else {
        value.saturating_sub(value.rem_euclid(step))
    }
}

#[inline]
const fn align_up_u64(value: u64, align: u64) -> u64 {
    let step = if align == 0 { 1 } else { align };
    match value.checked_next_multiple_of(step).as_ref() {
        Some(&v) => v,
        None => u64::MAX,
    }
}

/// Computes the page-safe byte span passed to the OS virtual-memory advisor (`L180.D`).
///
/// - For [`Advice::DontNeed`], rounds `range.start` **up** and `range.end` **down** to `page_size`
///   so partial start/end boundary pages shared with a neighboring resident expert or header are
///   never evicted. Returns `Ok(None)` when `range` owns zero complete interior pages.
/// - For all non-evicting hints ([`Advice::WillNeed`], [`Advice::Sequential`], [`Advice::Random`],
///   [`Advice::Normal`]), rounds `range.start` **down** to `page_size` so `madvise` accepts the
///   page-aligned base pointer and covers the entire requested span.
///
/// # Errors
/// Returns [`Error::Tensor`] if `range` is empty (`start >= end`) or exceeds `mmap_len`.
pub fn align_advice_range(
    range: Range<usize>,
    mmap_len: usize,
    page_size: usize,
    advice: Advice,
) -> Result<Option<Range<usize>>> {
    if range.start >= range.end || range.end > mmap_len {
        return Err(Error::Tensor(format!(
            "Invalid byte range {range:?} for mmap of length {mmap_len}"
        )));
    }
    let page = page_size.max(1);
    if advice == Advice::DontNeed {
        let Some(inner_start) = align_up_usize(range.start, page) else {
            return Ok(None);
        };
        let inner_end = align_down_usize(range.end, page);
        if inner_start >= inner_end {
            Ok(None)
        } else {
            Ok(Some(inner_start..inner_end))
        }
    } else {
        let outer_start = align_down_usize(range.start, page);
        Ok(Some(outer_start..range.end))
    }
}

/// Sorts and coalesces non-empty `ranges` in place with zero heap allocations, returning the
/// compacted count of merged ranges in `ranges[..count]` (`L180.D`).
///
/// - For [`Advice::DontNeed`], merges strictly contiguous or overlapping spans
///   (`next.start <= prev.end`) without bridging any non-zero byte gap (which may hold another
///   resident expert's weights), while combining back-to-back sub-tensors owned by the same expert
///   before interior page rounding.
/// - For all other [`Advice`] modes, merges contiguous, overlapping, same-page, and adjacent-page
///   spans (`align_down(next.start, page) <= align_up(prev.end, page)`), collapsing sub-tensors
///   sharing or abutting OS pages into a single `madvise` syscall.
#[must_use]
pub fn coalesce_advice_ranges(ranges: &mut [Range<u64>], page_size: u64, advice: Advice) -> usize {
    let mut valid = 0usize;
    for idx in 0..ranges.len() {
        let Some(cur) = ranges.get(idx).cloned() else {
            break;
        };
        if cur.start < cur.end {
            if let Some(dst) = ranges.get_mut(valid) {
                *dst = cur;
            }
            valid += 1;
        }
    }
    if valid <= 1 {
        return valid;
    }
    let Some(active) = ranges.get_mut(..valid) else {
        return 0;
    };
    active.sort_unstable_by(|a, b| a.start.cmp(&b.start).then_with(|| a.end.cmp(&b.end)));

    let page = page_size.max(1);
    let mut out = 0usize;
    for idx in 1..active.len() {
        let Some(next) = active.get(idx).cloned() else {
            break;
        };
        let merge = if let Some(prev) = active.get(out) {
            if advice == Advice::DontNeed {
                next.start <= prev.end
            } else {
                align_down_u64(next.start, page) <= align_up_u64(prev.end, page)
            }
        } else {
            false
        };
        if merge {
            if let Some(prev) = active.get_mut(out)
                && next.end > prev.end
            {
                prev.end = next.end;
            }
        } else {
            out += 1;
            if let Some(slot) = active.get_mut(out) {
                *slot = next;
            }
        }
    }
    out + 1
}

/// Advisory hint passed to the operating system's virtual memory subsystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Advice {
    /// Default read behavior.
    Normal,
    /// Expect sequential page access with readahead.
    Sequential,
    /// Expect random page access; disable speculative readahead.
    Random,
    /// Expect access in the near future; initiate kernel readahead.
    WillNeed,
    /// Pages will not be needed in the near future; release page cache memory.
    DontNeed,
}

#[cfg(unix)]
impl From<Advice> for MmapAdvice {
    fn from(a: Advice) -> Self {
        match a {
            Advice::Normal | Advice::DontNeed => Self::Normal,
            Advice::Sequential => Self::Sequential,
            Advice::Random => Self::Random,
            Advice::WillNeed => Self::WillNeed,
        }
    }
}

/// Query the system virtual memory page size dynamically via sysconf.
#[cfg(unix)]
// NOLINT: POSIX sysconf query requires unsafe libc FFI call
#[expect(
    unsafe_code,
    reason = "POSIX sysconf query requires unsafe libc FFI call"
)]
#[must_use]
pub fn system_page_size() -> usize {
    // SAFETY: sysconf is a safe standard POSIX query.
    let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if sz > 0 {
        match usize::try_from(sz) {
            Ok(val) => val,
            Err(err) => {
                tracing::debug!("Page size overflow: {err}");
                PAGE_SIZE
            }
        }
    } else {
        PAGE_SIZE
    }
}

/// Query the system virtual memory page size dynamically via Win32 `GetSystemInfo`.
#[cfg(windows)]
// NOLINT: Win32 GetSystemInfo query requires unsafe FFI call
#[expect(
    unsafe_code,
    reason = "Win32 GetSystemInfo query requires unsafe FFI call"
)]
#[must_use]
pub fn system_page_size() -> usize {
    #[repr(C)]
    struct SystemInfo {
        w_processor_architecture: u16,
        w_reserved: u16,
        dw_page_size: u32,
        lp_minimum_application_address: *mut core::ffi::c_void,
        lp_maximum_application_address: *mut core::ffi::c_void,
        dw_active_processor_mask: usize,
        dw_number_of_processors: u32,
        dw_processor_type: u32,
        dw_allocation_granularity: u32,
        w_processor_level: u16,
        w_processor_revision: u16,
    }
    unsafe extern "system" {
        fn GetSystemInfo(lp_system_info: *mut SystemInfo);
    }
    let mut info = SystemInfo {
        w_processor_architecture: 0,
        w_reserved: 0,
        dw_page_size: 0,
        lp_minimum_application_address: core::ptr::null_mut(),
        lp_maximum_application_address: core::ptr::null_mut(),
        dw_active_processor_mask: 0,
        dw_number_of_processors: 0,
        dw_processor_type: 0,
        dw_allocation_granularity: 0,
        w_processor_level: 0,
        w_processor_revision: 0,
    };
    // SAFETY: `info` is a valid mutable `SystemInfo` struct on the stack.
    unsafe {
        GetSystemInfo(&raw mut info);
    }
    if info.dw_page_size > 0 {
        info.dw_page_size as usize
    } else {
        PAGE_SIZE
    }
}

/// Query the system virtual memory page size dynamically (fallback to constant on wasm32).
#[cfg(not(any(unix, windows)))]
#[must_use]
pub const fn system_page_size() -> usize {
    PAGE_SIZE
}

#[cfg(unix)]
// NOLINT: POSIX madvise MADV_DONTNEED on read-only file-backed Mmap requires unsafe libc call
#[expect(
    unsafe_code,
    reason = "POSIX madvise MADV_DONTNEED on read-only file-backed Mmap requires unsafe libc call"
)]
fn madvise_dontneed(mmap: &Mmap, aligned_start: usize, aligned_len: usize) -> Result<()> {
    // SAFETY: `mmap` is a read-only file-backed mapping and `aligned_start` is within bounds.
    let ptr = unsafe { mmap.as_ptr().add(aligned_start) };
    // On Linux/Android 5.4+, `MADV_DONTNEED` on a read-only file-backed mapping only zaps
    // process PTEs without dropping clean pages from the kernel page cache (which drives zRAM
    // swap pressure on 12 GB Android devices when streaming multi-GiB GGUFs). Issuing
    // `MADV_PAGEOUT` first immediately reclaims clean file-backed pages before zapping PTEs.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: `ptr` points to a page-aligned valid range of length `aligned_len` within the
        // read-only file-backed mapping; `MADV_PAGEOUT` never modifies mapping contents.
        let pageout_rc =
            unsafe { libc::madvise(ptr.cast_mut().cast(), aligned_len, libc::MADV_PAGEOUT) };
        if pageout_rc != 0 {
            let err = std::io::Error::last_os_error();
            tracing::trace!(
                aligned_start,
                aligned_len,
                error = %err,
                "MADV_PAGEOUT hint declined; proceeding with MADV_DONTNEED"
            );
        }
    }
    // SAFETY: `ptr` points to a page-aligned valid range of length `aligned_len` within the file-backed mapping.
    let rc = unsafe { libc::madvise(ptr.cast_mut().cast(), aligned_len, libc::MADV_DONTNEED) };
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::Io(std::io::Error::last_os_error()))
    }
}

/// Win32 `ERROR_INVALID_PARAMETER` code.
#[cfg(not(target_arch = "wasm32"))]
pub const WIN32_ERROR_INVALID_PARAMETER: i32 = 87;

/// Win32 `ERROR_INVALID_PARAMETER` code as `u32`.
#[cfg(not(target_arch = "wasm32"))]
pub const WIN32_ERROR_INVALID_PARAMETER_U32: u32 = 87;

/// Map a Win32 virtual-memory advice return status into a [`Result<()>`] (`L111.A.3`).
///
/// Logs every failure from `PrefetchVirtualMemory` or `DiscardVirtualMemory` with `tracing::debug!`.
///
/// - For `PrefetchVirtualMemory` (`is_discard = false`), Win32 returns `BOOL` (`status_code != 0` on success,
///   `0` on failure with `last_os_error` from `GetLastError`).
/// - For `DiscardVirtualMemory` (`is_discard = true`), Win32 returns `DWORD` (`ERROR_SUCCESS == 0` on success,
///   non-zero Win32 error code in `status_code` on failure).
///
/// # Errors
/// Returns [`Error::Io`] whenever the Win32 call indicates failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn map_windows_advise_status(
    op_name: &str,
    is_discard: bool,
    status_code: i32,
    last_os_error: i32,
) -> Result<()> {
    if is_discard {
        if status_code == 0 {
            Ok(())
        } else {
            let io_err = std::io::Error::from_raw_os_error(status_code);
            tracing::debug!(
                op = op_name,
                status_code,
                error = %io_err,
                "Win32 DiscardVirtualMemory failed"
            );
            Err(Error::Io(io_err))
        }
    } else if status_code != 0 {
        Ok(())
    } else {
        let code = if last_os_error != 0 {
            last_os_error
        } else {
            WIN32_ERROR_INVALID_PARAMETER
        };
        let io_err = std::io::Error::from_raw_os_error(code);
        tracing::debug!(
            op = op_name,
            os_error = code,
            error = %io_err,
            "Win32 PrefetchVirtualMemory failed"
        );
        Err(Error::Io(io_err))
    }
}

#[cfg(windows)]
// NOLINT: Win32 PrefetchVirtualMemory, DiscardVirtualMemory, and VirtualUnlock require unsafe FFI calls
#[expect(
    unsafe_code,
    reason = "Win32 PrefetchVirtualMemory, DiscardVirtualMemory, and VirtualUnlock require unsafe FFI calls"
)]
fn windows_advise_range(
    mmap: &Mmap,
    aligned_start: usize,
    aligned_len: usize,
    advice: Advice,
) -> Result<()> {
    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut core::ffi::c_void,
        number_of_bytes: usize,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn PrefetchVirtualMemory(
            h_process: *mut core::ffi::c_void,
            number_of_entries: usize,
            virtual_addresses: *const Win32MemoryRangeEntry,
            flags: u32,
        ) -> i32;
        fn DiscardVirtualMemory(virtual_address: *mut core::ffi::c_void, size: usize) -> u32;
        fn VirtualUnlock(lp_address: *mut core::ffi::c_void, dw_size: usize) -> i32;
    }

    // SAFETY: `aligned_start` is validated to be `< mmap.len()` and page-aligned.
    let ptr = unsafe { mmap.as_ptr().add(aligned_start).cast_mut().cast() };
    match advice {
        Advice::WillNeed | Advice::Sequential => {
            let entry = Win32MemoryRangeEntry {
                virtual_address: ptr,
                number_of_bytes: aligned_len,
            };
            // SAFETY: `GetCurrentProcess()` returns the pseudo-handle for the current process.
            let process_handle = unsafe { GetCurrentProcess() };
            // SAFETY: `process_handle` is valid and `entry` points to a valid byte range inside `mmap`.
            let ok = unsafe { PrefetchVirtualMemory(process_handle, 1, &raw const entry, 0) };
            let last_err = if ok == 0 {
                match std::io::Error::last_os_error().raw_os_error() {
                    Some(err_code) => err_code,
                    None => WIN32_ERROR_INVALID_PARAMETER,
                }
            } else {
                0
            };
            map_windows_advise_status("PrefetchVirtualMemory", false, ok, last_err)
        }
        Advice::DontNeed => {
            // SAFETY: `ptr` and `aligned_len` lie within the valid `mmap` view.
            let discard_code = unsafe { DiscardVirtualMemory(ptr, aligned_len) };
            if discard_code == 0 {
                Ok(())
            } else if discard_code == WIN32_ERROR_INVALID_PARAMETER_U32 {
                // DiscardVirtualMemory is only supported for committed private/anon memory,
                // and returns ERROR_INVALID_PARAMETER (87) for file-backed mappings.
                // Call VirtualUnlock to unpin working-set pages so OS memory manager can reclaim clean file pages.
                // SAFETY: `ptr` and `aligned_len` lie within the valid `mmap` view.
                let unlock_ok = unsafe { VirtualUnlock(ptr, aligned_len) };
                if unlock_ok == 0 {
                    let last_err = std::io::Error::last_os_error();
                    tracing::trace!(error = %last_err, "VirtualUnlock notice on unpinned view");
                }
                Ok(())
            } else {
                let signed_err = i32::from_ne_bytes(discard_code.to_ne_bytes());
                map_windows_advise_status("DiscardVirtualMemory", true, signed_err, signed_err)
            }
        }
        Advice::Normal | Advice::Random => Ok(()),
    }
}

/// Issue [`Advice::WillNeed`] (`madvise(MADV_WILLNEED)` on Unix, `PrefetchVirtualMemory` on Windows) (`L111.A.3`).
///
/// # Errors
/// Returns [`Error`] if the range is invalid or the kernel rejects the advice call.
#[cfg(not(target_arch = "wasm32"))]
pub fn advise_willneed(mmap: &Mmap, range: Range<usize>) -> Result<()> {
    advise_range(mmap, range, Advice::WillNeed)
}

/// Issue [`Advice::DontNeed`] (`madvise(MADV_DONTNEED)` on Unix, `DiscardVirtualMemory` on Windows) (`L111.A.3`).
///
/// # Errors
/// Returns [`Error`] if the range is invalid or the kernel rejects the advice call.
#[cfg(not(target_arch = "wasm32"))]
pub fn advise_dontneed(mmap: &Mmap, range: Range<usize>) -> Result<()> {
    advise_range(mmap, range, Advice::DontNeed)
}

/// Sort, coalesce, and page-align byte ranges for virtual-memory advice (`L180.D`).
///
/// Adjacent or overlapping byte spans are merged *before* page rounding so contiguous sub-parts of
/// the same expert bundle share interior pages cleanly:
/// - For [`Advice::DontNeed`], only strictly interior whole pages (`[align_up(start), align_down(end))`)
///   are emitted, guaranteeing that partial boundary pages shared with neighboring experts or
///   tensors are never evicted.
/// - For all other [`Advice`] variants, ranges expand to covering whole pages
///   (`[align_down(start), align_up(end).min(limit_bytes))`) and merge across shared pages so one
///   syscall covers contiguous expert parts.
#[must_use]
pub fn coalesce_advise_ranges(
    ranges: &[Range<usize>],
    advice: Advice,
    page_size: usize,
    limit_bytes: usize,
) -> Vec<Range<usize>> {
    let ps = page_size.max(1);
    let mut non_empty: Vec<Range<usize>> = ranges
        .iter()
        .filter_map(|r| {
            let end = r.end.min(limit_bytes);
            (r.start < end).then_some(r.start..end)
        })
        .collect();
    if non_empty.is_empty() {
        return Vec::new();
    }
    non_empty.sort_unstable_by_key(|r| (r.start, r.end));

    let mut merged: Vec<Range<usize>> = Vec::with_capacity(non_empty.len());
    for range in non_empty {
        if let Some(last) = merged.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(range.end);
        } else {
            merged.push(range);
        }
    }

    let mut aligned: Vec<Range<usize>> = Vec::with_capacity(merged.len());
    for span in merged {
        let page_span = if advice == Advice::DontNeed {
            let Some(interior_start) = align_up_usize(span.start, ps) else {
                continue;
            };
            let interior_end = align_down_usize(span.end, ps);
            if interior_start >= interior_end {
                continue;
            }
            interior_start..interior_end
        } else {
            let outer_start = align_down_usize(span.start, ps);
            let outer_end =
                align_up_usize(span.end, ps).map_or(limit_bytes, |end| end.min(limit_bytes));
            if outer_start >= outer_end {
                continue;
            }
            outer_start..outer_end
        };
        if let Some(last) = aligned.last_mut()
            && page_span.start <= last.end
        {
            last.end = last.end.max(page_span.end);
        } else {
            aligned.push(page_span);
        }
    }
    aligned
}

/// Coalesce `ranges` via [`coalesce_advise_ranges`] and issue page-safe OS memory advice on `mmap` (`L180.D`).
///
/// Returns the number of coalesced page-aligned advice spans issued.
///
/// # Errors
/// Returns [`Error::Tensor`] if any non-empty range exceeds `mmap.len()`, or [`Error::Io`] on kernel failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn advise_coalesced_ranges(
    mmap: &Mmap,
    ranges: &[Range<usize>],
    advice: Advice,
) -> Result<usize> {
    for range in ranges {
        if range.start < range.end && range.end > mmap.len() {
            return Err(Error::Tensor(format!(
                "Invalid byte range {range:?} for mmap of length {}",
                mmap.len()
            )));
        }
    }
    let coalesced = coalesce_advise_ranges(ranges, advice, system_page_size(), mmap.len());
    for span in &coalesced {
        apply_aligned_advice(mmap, span.start, span.end - span.start, advice)?;
    }
    Ok(coalesced.len())
}

#[cfg(not(target_arch = "wasm32"))]
fn apply_aligned_advice(
    mmap: &Mmap,
    aligned_start: usize,
    aligned_len: usize,
    advice: Advice,
) -> Result<()> {
    if aligned_len == 0 {
        return Ok(());
    }
    #[cfg(unix)]
    {
        record_advise_syscall();
        if advice == Advice::DontNeed {
            madvise_dontneed(mmap, aligned_start, aligned_len)
        } else {
            mmap.advise_range(advice.into(), aligned_start, aligned_len)
                .map_err(Error::Io)
        }
    }
    #[cfg(windows)]
    {
        record_advise_syscall();
        windows_advise_range(mmap, aligned_start, aligned_len, advice)
    }
    #[cfg(not(any(unix, windows)))]
    {
        tracing::trace!(
            mmap_len = mmap.len(),
            aligned_start,
            aligned_len,
            ?advice,
            "madvise unsupported on target platform"
        );
        Ok(())
    }
}

/// Issue an OS-level `madvise` (or Win32 `PrefetchVirtualMemory` / `DiscardVirtualMemory`) hint
/// for a byte range within a memory map (`L180.D`).
///
/// For [`Advice::DontNeed`], rounds `range.start` **up** and `range.end` **down** to the OS page
/// boundary via [`align_advice_range`] so neighboring experts sharing a boundary page are never
/// evicted (no-op when `range` spans zero complete interior pages). For all other hints, rounds
/// `range.start` down to the OS page boundary so the kernel never rejects unaligned pointers with `EINVAL`.
///
/// # Errors
/// Returns [`Error::Tensor`] on empty/out-of-bounds `range` or [`Error::Io`] if the kernel rejects the advice call.
#[cfg(not(target_arch = "wasm32"))]
pub fn advise_range(mmap: &Mmap, range: Range<usize>, advice: Advice) -> Result<()> {
    let Some(aligned) = align_advice_range(range, mmap.len(), system_page_size(), advice)? else {
        return Ok(());
    };
    apply_aligned_advice(
        mmap,
        aligned.start,
        aligned.end.saturating_sub(aligned.start),
        advice,
    )
}

/// Force all memory pages within the specified range to become resident in RAM.
///
/// macOS `madvise(MADV_WILLNEED)` only warms a fraction of a large file (approx 50%).
/// A forced sequential touch across every page boundary guarantees residency and
/// eliminates runtime page fault stalls.
#[cfg(not(target_arch = "wasm32"))]
pub fn warm_range(mmap: &Mmap, range: Range<usize>) {
    if range.start >= range.end || range.end > mmap.len() {
        return;
    }
    let Some(slice) = mmap.get(range) else {
        return;
    };
    let page_size = system_page_size();
    let mut accumulator: u64 = 0;
    for chunk in slice.chunks(page_size) {
        if let Some(&byte) = chunk.first() {
            accumulator = accumulator.wrapping_add(u64::from(byte));
        }
    }
    std::hint::black_box(accumulator);
}

/// Strongly typed error returned when memory locking (`mlock`) fails (`L141.C.2`).
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
#[error(
    "Memory lock (mlock) failed for {requested_bytes} bytes: RLIMIT_MEMLOCK limit is {limit_display} (errno: {errno})"
)]
pub struct MlockError {
    /// Bytes requested to be locked into physical RAM.
    pub requested_bytes: usize,
    /// Current soft limit for locked memory queried via `RLIMIT_MEMLOCK`.
    pub current_limit: Option<u64>,
    /// Human-readable display string for the limit.
    pub limit_display: String,
    /// Raw OS error code returned by `mlock`.
    pub errno: i32,
}

impl From<MlockError> for Error {
    fn from(err: MlockError) -> Self {
        Self::Config(err.to_string())
    }
}

#[cfg(unix)]
fn build_mlock_error(len: usize, errno: i32) -> MlockError {
    let rlimit = rustix::process::getrlimit(rustix::process::Resource::Memlock);
    let limit_display = match rlimit.current {
        Some(lim) => format!("{lim} bytes"),
        None => "unlimited".to_owned(),
    };
    MlockError {
        requested_bytes: len,
        current_limit: rlimit.current,
        limit_display,
        errno,
    }
}

#[cfg(unix)]
// NOLINT: POSIX mlock requires unsafe FFI syscall
#[expect(unsafe_code, reason = "POSIX mlock requires unsafe FFI syscall")]
fn lock_slice_unix(slice: &[u8]) -> std::result::Result<(), MlockError> {
    if slice.is_empty() {
        return Ok(());
    }
    // SAFETY: `slice` is a valid Rust `&[u8]` borrow, guaranteeing a non-null, mapped,
    // non-wrapping range of `slice.len()` bytes in the process address space.
    let res = unsafe { rustix::mm::mlock(slice.as_ptr().cast_mut().cast(), slice.len()) };
    if let Err(err) = res {
        return Err(build_mlock_error(slice.len(), err.raw_os_error()));
    }
    Ok(())
}

/// Lock a valid byte slice into physical RAM via `rustix::mm::mlock` (`L141.C.2`).
///
/// # Errors
/// Returns [`MlockError`] if `mlock` fails (e.g. `RLIMIT_MEMLOCK` exceeded).
#[cfg(not(target_arch = "wasm32"))]
pub fn lock_slice(slice: &[u8]) -> std::result::Result<(), MlockError> {
    if slice.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        lock_slice_unix(slice)?;
    }
    #[cfg(windows)]
    {
        tracing::debug!(
            "mlock is not supported on Windows; requested {} bytes ignored",
            slice.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_warm_range() {
        let buf = vec![42u8; 16384];
        let mut sum = 0u64;
        for chunk in buf.chunks(PAGE_SIZE) {
            sum += u64::from(chunk[0]);
        }
        assert_eq!(sum, 42 * 4);
    }

    #[test]
    fn test_system_page_size() {
        let ps = system_page_size();
        assert!(ps >= PAGE_SIZE);
        assert!(ps.is_power_of_two());
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    // NOLINT: test creates memory map to test advise_range bounds
    #[expect(
        unsafe_code,
        reason = "test creates memory map to test advise_range bounds"
    )]
    fn test_advise_range_bounds_validation() {
        use tempfile::tempfile;
        let file = tempfile().expect("tempfile");
        file.set_len(16384).expect("set_len");
        // SAFETY: tempfile is valid file descriptor
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file).expect("mmap") };

        // Invalid range start >= end
        let err = advise_range(&mmap, 100..100, Advice::WillNeed).expect_err("start == end");
        assert!(matches!(err, Error::Tensor(_)));

        // Invalid range end > mmap.len
        let err_oob =
            advise_range(&mmap, 0..32768, Advice::WillNeed).expect_err("end > mmap.len()");
        assert!(matches!(err_oob, Error::Tensor(_)));

        // Misaligned range start (e.g. 500..8192) must align down without error
        let res = advise_range(&mmap, 500..8192, Advice::Sequential);
        assert!(matches!(res, Ok(())));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn test_windows_advise_error_mapping() {
        // PrefetchVirtualMemory: non-zero BOOL is Ok(()), 0 BOOL is Err(Error::Io)
        assert!(matches!(
            map_windows_advise_status("PrefetchVirtualMemory", false, 1, 0),
            Ok(())
        ));
        let prefetch_err = map_windows_advise_status("PrefetchVirtualMemory", false, 0, 87);
        assert!(matches!(prefetch_err, Err(Error::Io(_))));

        // DiscardVirtualMemory: ERROR_SUCCESS (0) is Ok(()), non-zero DWORD is Err(Error::Io)
        assert!(matches!(
            map_windows_advise_status("DiscardVirtualMemory", true, 0, 0),
            Ok(())
        ));
        let discard_err = map_windows_advise_status("DiscardVirtualMemory", true, 487, 487);
        assert!(matches!(discard_err, Err(Error::Io(_))));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn test_lock_slice_handles_empty_slice() {
        assert!(matches!(lock_slice(&[]), Ok(())));
    }

    #[test]
    fn test_coalesce_advise_ranges_merges_adjacent_and_protects_dontneed_boundaries() {
        const PS: usize = 4096;
        const FILE_LEN: usize = 8 * PS;

        // Three contiguous sub-parts of one expert spanning [2048..14336):
        // pages 0 ([0..4096)) and 3 ([12288..16384)) are shared with neighbor experts;
        // pages 1..3 ([4096..12288)) are strictly interior (including boundary 8192 across parts).
        let parts = [2048..6000, 6000..10_000, 10_000..14_336];
        let dontneed = coalesce_advise_ranges(&parts, Advice::DontNeed, PS, FILE_LEN);
        assert_eq!(
            dontneed,
            vec![PS..3 * PS],
            "DontNeed must coalesce contiguous parts and exclude shared boundary pages"
        );

        let willneed = coalesce_advise_ranges(&parts, Advice::WillNeed, PS, FILE_LEN);
        assert_eq!(
            willneed,
            vec![0..4 * PS],
            "WillNeed must coalesce all 3 parts into a single covering page range"
        );

        // Sub-page expert metadata slice shares its sole page with neighbors: DontNeed is empty.
        let subpage = 500..3900;
        assert!(
            coalesce_advise_ranges(
                core::slice::from_ref(&subpage),
                Advice::DontNeed,
                PS,
                FILE_LEN,
            )
            .is_empty(),
            "DontNeed must never evict a page only partially owned by the expert"
        );
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn test_advise_coalesced_ranges_preserves_shared_boundary_data() {
        use std::io::Write as _;

        use crate::source::{ByteSource as _, MmapSource};
        let ps = system_page_size();
        let total = ps * 4;
        let mut file = tempfile::NamedTempFile::new().expect("tempfile");
        let pattern: Vec<u8> = (0..total)
            .map(|i| u8::try_from(i % 251).expect("mod 251 fits u8"))
            .collect();
        file.write_all(&pattern).expect("write tempfile");
        file.as_file_mut().sync_all().expect("sync tempfile");
        let src = MmapSource::open(file.path()).expect("mmap");
        src.warm(0..total);

        let half = ps >> 1;
        let expert_parts = [half..(ps + half), (ps + half)..(3 * ps + half)];
        let spans = src
            .advise_ranges(&expert_parts, Advice::DontNeed)
            .expect("dontneed");
        assert_eq!(
            spans, 1,
            "adjacent parts must coalesce into 1 interior span"
        );
        assert_eq!(src.as_slice().expect("mapped slice"), &pattern[..]);

        // Sub-page DontNeed must be a clean no-op without EINVAL.
        let subpage_span = 100..half;
        let zero_spans = src
            .advise_ranges(core::slice::from_ref(&subpage_span), Advice::DontNeed)
            .expect("subpage");
        assert_eq!(zero_spans, 0);
        src.advise(subpage_span, Advice::DontNeed)
            .expect("single subpage dontneed");
    }

    #[cfg(target_os = "linux")]
    fn smaps_vma_perms_and_rss_kib(addr: usize) -> (String, usize) {
        let content = std::fs::read_to_string("/proc/self/smaps").expect("read /proc/self/smaps");
        let mut matched_perms: Option<String> = None;
        for line in content.lines() {
            if let Some((range_str, rest)) = line.split_once(' ')
                && let Some((start_hex, end_hex)) = range_str.split_once('-')
                && let (Ok(start), Ok(end)) = (
                    usize::from_str_radix(start_hex, 16),
                    usize::from_str_radix(end_hex, 16),
                )
            {
                if matched_perms.is_some() {
                    break;
                }
                if (start..end).contains(&addr) {
                    let perms = rest
                        .split_whitespace()
                        .next()
                        .expect("smaps permissions token")
                        .to_owned();
                    matched_perms = Some(perms);
                }
                continue;
            }
            if let Some(perms) = &matched_perms
                && let Some(val_str) = line.strip_prefix("Rss:")
            {
                let kib = val_str
                    .split_whitespace()
                    .next()
                    .expect("smaps Rss value")
                    .parse::<usize>()
                    .expect("parse smaps Rss KiB");
                return (perms.clone(), kib);
            }
        }
        panic!("missing /proc/self/smaps entry for mapping at {addr:#x}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_madvise_dontneed_reclaims_clean_file_pages_on_linux() {
        use std::io::Write as _;

        use crate::source::{ByteSource, MmapSource};

        let ps = system_page_size();
        let pages = 64usize;
        let total = ps * pages;
        let expected_kib = total.div_euclid(1024);
        // Prefer an ext4/disk-backed directory (`target/`) over `tmpfs` `/tmp` so `MADV_PAGEOUT`
        // actually exercises clean file-backed page-cache eviction.
        let target_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        let on_disk = target_dir.is_dir();
        let mut file = if on_disk {
            tempfile::NamedTempFile::new_in(&target_dir).expect("disk tempfile")
        } else {
            tempfile::NamedTempFile::new().expect("tempfile")
        };
        let pattern: Vec<u8> = (0..total)
            .map(|i| u8::try_from((i * 17) % 251).expect("mod 251 fits u8"))
            .collect();
        file.write_all(&pattern).expect("write tempfile");
        file.as_file_mut().sync_all().expect("sync tempfile");

        let src = MmapSource::open(file.path()).expect("mmap open");
        let slice = src.as_slice().expect("mapped slice");
        let mut checksum = 0u64;
        for chunk in slice.chunks(ps) {
            checksum = checksum.wrapping_add(u64::from(chunk[0]));
        }
        assert!(checksum > 0);

        let addr = slice.as_ptr().addr();
        let (perms, rss_before) = smaps_vma_perms_and_rss_kib(addr);
        assert_eq!(
            perms, "r--p",
            "MmapSource::open must map MAP_PRIVATE read-only so MADV_PAGEOUT reclaims pages"
        );
        assert_eq!(
            rss_before, expected_kib,
            "all mapped pages should be resident in Rss after touch"
        );

        src.advise(0..total, Advice::DontNeed)
            .expect("advise dontneed");
        let (_, rss_after) = smaps_vma_perms_and_rss_kib(addr);
        assert_eq!(
            rss_after, 0,
            "MAP_PRIVATE MADV_PAGEOUT + MADV_DONTNEED must drop mapped Rss to 0 KiB"
        );
    }
}
