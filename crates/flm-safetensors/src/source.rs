//! Abstract byte source trait and implementations for zero-copy weight access.

use std::{
    borrow::Cow,
    fmt::Debug,
    mem::{align_of, size_of},
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
#[cfg(not(target_arch = "wasm32"))]
use std::{fs::File, path::Path};

use flm_common::{Error, Result};
#[cfg(not(target_arch = "wasm32"))]
use memmap2::Mmap;

use crate::advise::{Advice, PAGE_SIZE};
#[cfg(not(target_arch = "wasm32"))]
use crate::advise::{advise_range, warm_range};

/// Atomic telemetry counter recording zero-copy aligned borrow operations in [`cast_slice_aligned`].
pub static ALIGNED_ZERO_COPY_BORROWS: AtomicUsize = AtomicUsize::new(0);

/// Atomic telemetry counter recording unaligned heap copy fallbacks (`Cow::Owned`) in [`cast_slice_aligned`].
pub static UNALIGNED_HEAP_FALLBACKS: AtomicUsize = AtomicUsize::new(0);

/// Reset zero-copy vs unaligned fallback telemetry counters to zero.
pub fn reset_alignment_telemetry() {
    ALIGNED_ZERO_COPY_BORROWS.store(0, Ordering::Relaxed);
    UNALIGNED_HEAP_FALLBACKS.store(0, Ordering::Relaxed);
}

/// Return current alignment telemetry counts as `(aligned_zero_copy_borrows, unaligned_heap_fallbacks)`.
#[must_use]
pub fn alignment_telemetry() -> (usize, usize) {
    (
        ALIGNED_ZERO_COPY_BORROWS.load(Ordering::Relaxed),
        UNALIGNED_HEAP_FALLBACKS.load(Ordering::Relaxed),
    )
}

/// A 4096-byte page-aligned block for zero-copy in-memory safetensors storage.
#[repr(C, align(4096))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AlignedPage(pub [u8; PAGE_SIZE]);

fn range_usize_to_u64(range: Range<usize>) -> Result<Range<u64>> {
    if range.start > range.end {
        return Err(Error::Tensor(format!(
            "Range start {} exceeds end {}",
            range.start, range.end
        )));
    }
    let start_u64 = u64::try_from(range.start).map_err(|err| {
        Error::Tensor(format!(
            "Range start {} conversion failed: {err}",
            range.start
        ))
    })?;
    let end_u64 = u64::try_from(range.end).map_err(|err| {
        Error::Tensor(format!("Range end {} conversion failed: {err}", range.end))
    })?;
    Ok(start_u64..end_u64)
}

fn checked_read_end(offset: u64, buf_len: usize, total_len: u64, kind: &str) -> Result<(u64, u64)> {
    let buf_len_u64 = u64::try_from(buf_len)
        .map_err(|err| Error::Tensor(format!("Buffer length conversion error: {err}")))?;
    let end = offset
        .checked_add(buf_len_u64)
        .ok_or_else(|| Error::Tensor("Integer overflow in read_exact_at range".to_owned()))?;
    if end > total_len {
        return Err(Error::Tensor(format!(
            "Read range {offset}..{end} out of bounds for {kind} of length {total_len}"
        )));
    }
    Ok((buf_len_u64, end))
}

/// Abstract read-only byte source for model weight loading and streaming.
pub trait ByteSource: Send + Sync + Debug {
    /// Return the total length of the byte source in bytes.
    fn len(&self) -> u64;

    /// Return the total 64-bit byte length of the source without 32-bit `usize` truncation.
    fn len_u64(&self) -> u64 {
        self.len()
    }

    /// Return `true` if the source contains 0 bytes.
    fn is_empty(&self) -> bool {
        self.len_u64() == 0
    }

    /// Return the full byte slice if resident in host memory or mapped.
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }

    /// Read exact bytes at `offset` into `buf`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` or `Error::Io` on read failure or out-of-bounds offset.
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()>;

    /// Read exact bytes at 64-bit `offset` into `buf` without 32-bit offset truncation.
    ///
    /// # Errors
    /// Returns `Error::Tensor` or `Error::Io` on read failure or out-of-bounds offset.
    fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.read_exact_at(offset, buf)
    }

    /// Zero-copy slice view for a 64-bit byte range (`Range<u64>`).
    ///
    /// Checks `usize::try_from` on the individual slice byte length (`range.end - range.start`),
    /// allowing multi-shard sources to resolve 64-bit virtual offsets `>= 4 GiB` down to local
    /// shard slices without 32-bit overflow on `wasm32-unknown-unknown`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if out of bounds, if the slice length exceeds `usize`, or if
    /// zero-copy slicing is unsupported.
    fn slice_u64(&self, range: Range<u64>) -> Result<&[u8]> {
        let total_len = self.len_u64();
        if range.start > range.end {
            return Err(Error::Tensor(format!(
                "Range start {} exceeds end {}",
                range.start, range.end
            )));
        }
        if range.end > total_len {
            return Err(Error::Tensor(format!(
                "Range {range:?} out of bounds for source of length {total_len}"
            )));
        }
        let slice_len_u64 = range.end - range.start;
        let slice_len = usize::try_from(slice_len_u64).map_err(|err| {
            Error::Tensor(format!(
                "Slice length {slice_len_u64} exceeds host address space: {err}"
            ))
        })?;
        if let Some(s) = self.as_slice() {
            let start_usize = usize::try_from(range.start).map_err(|err| {
                Error::Tensor(format!(
                    "Range start {} exceeds host address space for single slice: {err}",
                    range.start
                ))
            })?;
            let end_usize = start_usize.checked_add(slice_len).ok_or_else(|| {
                Error::Tensor(format!(
                    "Range end {} exceeds host address space for single slice",
                    range.end
                ))
            })?;
            s.get(start_usize..end_usize)
                .ok_or_else(|| Error::Tensor(format!("Range {range:?} out of bounds for slice")))
        } else {
            Err(Error::Tensor(format!(
                "Zero-copy slice unavailable for non-mapped ByteSource (range: {range:?})"
            )))
        }
    }

    /// Zero-copy slice view for the requested byte range.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if out of bounds or if zero-copy slicing is unsupported.
    fn slice(&self, range: Range<usize>) -> Result<&[u8]> {
        self.slice_u64(range_usize_to_u64(range)?)
    }

    /// Issue an advisory hint to the virtual memory system for a byte range.
    ///
    /// # Errors
    /// Returns `Error::Io` or `Error::Tensor` on failure.
    fn advise(&self, range: Range<usize>, advice: Advice) -> Result<()>;

    /// Coalesce multiple byte ranges onto page boundaries and issue virtual-memory advice (`L180.D`).
    ///
    /// Returns the number of coalesced advice spans issued.
    ///
    /// # Errors
    /// Returns `Error::Io` or `Error::Tensor` on failure.
    fn advise_ranges(&self, ranges: &[Range<usize>], advice: Advice) -> Result<usize> {
        let len_u64 = self.len();
        let limit = match usize::try_from(len_u64) {
            Ok(bytes) => bytes,
            Err(err) => {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("ByteSource length {len_u64} exceeds addressable usize: {err}"),
                )));
            }
        };
        let coalesced = crate::advise::coalesce_advise_ranges(
            ranges,
            advice,
            crate::advise::system_page_size(),
            limit,
        );
        for span in &coalesced {
            self.advise(span.clone(), advice)?;
        }
        Ok(coalesced.len())
    }

    /// Force sequential touch of every page in the range to warm cache.
    fn warm(&self, range: Range<usize>);

    /// Monotonically tighten the trailing byte window kept in the OS page cache (Apple `F_NOCACHE`).
    fn tighten_page_cache_budget(&self, _max_cached_bytes: u64) {}
}

macro_rules! impl_byte_source_deref {
    ($wrapper:ident) => {
        impl<B: ByteSource + ?Sized> ByteSource for $wrapper<B> {
            fn len(&self) -> u64 {
                (**self).len()
            }
            fn len_u64(&self) -> u64 {
                (**self).len_u64()
            }
            fn is_empty(&self) -> bool {
                (**self).is_empty()
            }
            fn as_slice(&self) -> Option<&[u8]> {
                (**self).as_slice()
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
                (**self).read_exact_at(offset, buf)
            }
            fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
                (**self).read_exact_at_u64(offset, buf)
            }
            fn slice_u64(&self, range: Range<u64>) -> Result<&[u8]> {
                (**self).slice_u64(range)
            }
            fn slice(&self, range: Range<usize>) -> Result<&[u8]> {
                (**self).slice(range)
            }
            fn advise(&self, range: Range<usize>, advice: Advice) -> Result<()> {
                (**self).advise(range, advice)
            }
            fn advise_ranges(&self, ranges: &[Range<usize>], advice: Advice) -> Result<usize> {
                (**self).advise_ranges(ranges, advice)
            }
            fn warm(&self, range: Range<usize>) {
                (**self).warm(range);
            }
            fn tighten_page_cache_budget(&self, max_cached_bytes: u64) {
                (**self).tighten_page_cache_budget(max_cached_bytes);
            }
        }
    };
}

impl_byte_source_deref!(Arc);
impl_byte_source_deref!(Box);

/// Native memory-mapped byte source.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct MmapSource {
    mmap: Mmap,
    total_file_len: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl MmapSource {
    /// Open and memory-map a file from disk.
    ///
    /// # Errors
    /// Returns `Error::Io` or `Error::Header` if opening or mapping fails.
    // NOLINT: memory-mapping file requires unsafe mmap invocation
    #[expect(
        unsafe_code,
        reason = "Memory-mapping file requires unsafe mmap invocation"
    )]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let total_file_len = metadata.len();
        if usize::try_from(total_file_len).is_err() {
            return Err(Error::Header(format!(
                "File size {total_file_len} exceeds host address space"
            )));
        }

        // SAFETY: File is opened read-only and mapped `MAP_PRIVATE | PROT_READ` so `MADV_PAGEOUT`
        // reclaims clean file-backed pages from the Linux/Android kernel page cache instead of
        // acting as a silent no-op on `MAP_SHARED | PROT_READ`.
        let mmap = unsafe { memmap2::MmapOptions::new().map_copy_read_only(&file)? };
        #[cfg(unix)]
        match mmap.advise(memmap2::Advice::Normal) {
            Ok(()) => {}
            Err(e) => tracing::debug!(error = %e, "Initial madvise(Normal) returned error"),
        }

        Ok(Self {
            mmap,
            total_file_len,
        })
    }

    /// Construct from an existing `Mmap` instance.
    #[cfg_attr(
        not(unix),
        expect(
            clippy::missing_const_for_fn,
            reason = "Function cannot be const on Unix due to mmap.advise() method call"
        )
    )]
    #[must_use]
    pub fn from_mmap(mmap: Mmap, total_file_len: u64) -> Self {
        #[cfg(unix)]
        match mmap.advise(memmap2::Advice::Normal) {
            Ok(()) => {}
            Err(e) => tracing::debug!(error = %e, "Initial madvise(Normal) returned error"),
        }
        Self {
            mmap,
            total_file_len,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ByteSource for MmapSource {
    fn len(&self) -> u64 {
        self.total_file_len
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(&self.mmap)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let (_, end) = checked_read_end(offset, buf.len(), self.total_file_len, "MmapSource")?;
        let start_usize = usize::try_from(offset).map_err(|err| {
            Error::Tensor(format!(
                "Start offset {offset} exceeds address space: {err}"
            ))
        })?;
        let end_usize = usize::try_from(end).map_err(|err| {
            Error::Tensor(format!("End offset {end} exceeds address space: {err}"))
        })?;
        let src = self
            .mmap
            .get(start_usize..end_usize)
            .ok_or_else(|| Error::Tensor(format!("Failed to slice mmap range {offset}..{end}")))?;
        buf.copy_from_slice(src);
        Ok(())
    }

    fn slice(&self, range: Range<usize>) -> Result<&[u8]> {
        if range.start > range.end {
            return Err(Error::Tensor(format!(
                "Range start {} exceeds end {}",
                range.start, range.end
            )));
        }
        let range_end_u64 = u64::try_from(range.end).map_err(|err| {
            Error::Tensor(format!("Range end {} conversion failed: {err}", range.end))
        })?;
        if range_end_u64 > self.total_file_len {
            let total = self.total_file_len;
            return Err(Error::Tensor(format!(
                "Range {range:?} out of bounds for MmapSource of length {total}"
            )));
        }
        self.mmap
            .get(range.clone())
            .ok_or_else(|| Error::Tensor(format!("Range {range:?} out of bounds for mmap")))
    }

    fn advise(&self, range: Range<usize>, advice: Advice) -> Result<()> {
        advise_range(&self.mmap, range, advice)
    }

    fn advise_ranges(&self, ranges: &[Range<usize>], advice: Advice) -> Result<usize> {
        crate::advise::advise_coalesced_ranges(&self.mmap, ranges, advice)
    }

    fn warm(&self, range: Range<usize>) {
        warm_range(&self.mmap, range);
    }
}

/// Positional-read (`pread`) byte source used when memory-mapping fails (`L165.E.2`).
///
/// iOS processes without the `extended-virtual-addressing` entitlement cannot map
/// multi-GB checkpoints (`mmap` returns `ENOMEM`). This source never maps the file;
/// [`ByteSource::as_slice`] returns `None` so callers fall back to [`ByteSource::read_exact_at`].
/// Clean pages read via `pread` remain in the kernel Unified Buffer Cache (UBC) in system DRAM
/// without consuming user virtual address space (`vm_map`) or process `phys_footprint` (Jetsam).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct FilePreadSource {
    file: File,
    /// `F_NOCACHE` descriptor plus the leading byte window it serves outside bulk-load scopes.
    #[cfg(target_vendor = "apple")]
    nocache_file: (File, std::sync::atomic::AtomicU64),
    total_file_len: u64,
}

#[cfg(target_vendor = "apple")]
// NOLINT: fcntl(F_NOCACHE) requires libc FFI on the file descriptor
#[expect(
    unsafe_code,
    reason = "fcntl(F_NOCACHE) on the tail file descriptor prevents cyclic UBC eviction of cached prefix layers"
)]
fn configure_apple_no_page_cache(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: `file.as_raw_fd()` is a valid open file descriptor owned by `file`.
    let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    if rc == -1 {
        let err = std::io::Error::last_os_error();
        tracing::debug!(error = %err, "fcntl(F_NOCACHE) on FilePreadSource returned warning");
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use crate::page_cache_bypass::default_pread_cache_budget_bytes;

#[cfg(not(target_arch = "wasm32"))]
impl FilePreadSource {
    /// Open `path` for positional reads using [`default_pread_cache_budget_bytes`] as the
    /// clean page-cache cutoff.
    ///
    /// # Errors
    /// Returns `Error::Io` if the file cannot be opened or stat'ed.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_cache_budget(path, default_pread_cache_budget_bytes())
    }

    /// Open `path` for positional reads, keeping up to `cache_cutoff` trailing bytes in the OS
    /// page cache and routing bulk (`>= 64 KiB`) reads in the leading `len - cache_cutoff`
    /// overflow window through `F_NOCACHE` on Apple targets.
    ///
    /// While a [`crate::BulkLoadPageCacheBypass`] scope is active, every bulk read uses
    /// `F_NOCACHE` regardless of offset: load-time copies land in process-owned memory and must
    /// not leave duplicate clean pages in the Unified Buffer Cache.
    ///
    /// Placing the bypass window at the front preserves `safetensors`'s trailing `bf16`/`f16`
    /// quantization scales, biases, and norms in RAM while avoiding sub-page `F_NOCACHE` thrashing
    /// across adjacent expert or row-block slices.
    ///
    /// # Errors
    /// Returns `Error::Io` if the file cannot be opened or stat'ed.
    pub fn open_with_cache_budget(path: impl AsRef<Path>, cache_cutoff: u64) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)?;
        let total_file_len = file.metadata()?.len();
        #[cfg(not(target_vendor = "apple"))]
        tracing::trace!(
            cache_cutoff,
            total_file_len,
            "FilePreadSource opened without Apple F_NOCACHE split"
        );
        #[cfg(target_vendor = "apple")]
        let nocache_file = {
            let nocache_fd = File::open(path_ref)?;
            configure_apple_no_page_cache(&nocache_fd);
            (
                nocache_fd,
                std::sync::atomic::AtomicU64::new(total_file_len.saturating_sub(cache_cutoff)),
            )
        };
        Ok(Self {
            file,
            #[cfg(target_vendor = "apple")]
            nocache_file,
            total_file_len,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ByteSource for FilePreadSource {
    fn len(&self) -> u64 {
        self.total_file_len
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let (buf_len_u64, _end) =
            checked_read_end(offset, buf.len(), self.total_file_len, "FilePreadSource")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let started = std::time::Instant::now();
            #[cfg(target_vendor = "apple")]
            {
                const MIN_NOCACHE_READ_BYTES: usize = 64 * 1024;
                let (nocache_fd, nocache_limit) = &self.nocache_file;
                if buf.len() >= MIN_NOCACHE_READ_BYTES
                    && (offset < nocache_limit.load(Ordering::Relaxed)
                        || crate::BulkLoadPageCacheBypass::is_active())
                {
                    nocache_fd.read_exact_at(buf, offset)?;
                    crate::pread_stats::record(false, buf_len_u64, started.elapsed());
                    return Ok(());
                }
            }
            self.file.read_exact_at(buf, offset)?;
            crate::pread_stats::record(true, buf_len_u64, started.elapsed());
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let started = std::time::Instant::now();
            let mut done = 0usize;
            while done < buf.len() {
                let pos = offset.saturating_add(done as u64);
                let n = self
                    .file
                    .seek_read(buf.get_mut(done..).unwrap_or(&mut []), pos)?;
                if n == 0 {
                    return Err(Error::Tensor(format!(
                        "Unexpected EOF at {pos} in FilePreadSource"
                    )));
                }
                done = done.saturating_add(n);
            }
            crate::pread_stats::record(true, buf_len_u64, started.elapsed());
        }
        Ok(())
    }

    fn advise(&self, range: Range<usize>, advice: Advice) -> Result<()> {
        crate::advise::advise_file_range(&self.file, self.total_file_len, range, advice)
    }

    fn warm(&self, range: Range<usize>) {
        if let Err(err) = self.advise(range, Advice::WillNeed) {
            tracing::debug!(error = %err, "FilePreadSource warm advise warning");
        }
    }

    #[cfg(target_vendor = "apple")]
    fn tighten_page_cache_budget(&self, max_cached_bytes: u64) {
        let new_limit = self.total_file_len.saturating_sub(max_cached_bytes);
        self.nocache_file.1.fetch_max(new_limit, Ordering::Relaxed);
    }
}

/// Returns `true` when a checkpoint of `total_checkpoint_bytes` should use positional reads
/// (`FilePreadSource`) instead of `mmap` given an available virtual/physical ceiling of `ceiling_bytes`.
#[must_use]
pub const fn should_prefer_pread_given_ceiling(
    total_checkpoint_bytes: u64,
    ceiling_bytes: u64,
) -> bool {
    ceiling_bytes > 0 && total_checkpoint_bytes.saturating_mul(2) > ceiling_bytes
}

/// Whether this target reads checkpoints larger than half the available memory positionally
/// instead of mapping them (see [`should_prefer_pread_for_bytes`]).
pub const PREAD_ABOVE_HALF_AVAILABLE_MEMORY: bool = cfg!(any(
    all(target_vendor = "apple", not(target_os = "macos")),
    target_pointer_width = "32"
));

#[cfg(not(target_arch = "wasm32"))]
const ENV_FLM_FORCE_PREAD: &str = "FLM_FORCE_PREAD";

#[cfg(not(target_arch = "wasm32"))]
pub use crate::advise::{ENV_FLM_STREAM_MMAP, stream_mmap_override};

/// Returns `true` when opening a checkpoint of `total_checkpoint_bytes` on the current host
/// should bypass `mmap` and use [`FilePreadSource`] directly (`L170.B.1`, `L188.C`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn should_prefer_pread_for_bytes(total_checkpoint_bytes: u64) -> bool {
    if std::env::var_os(ENV_FLM_FORCE_PREAD).is_some() {
        return true;
    }
    if let Some(enable_mmap) = stream_mmap_override() {
        return !enable_mmap;
    }
    if cfg!(target_os = "macos")
        && crate::BulkLoadPageCacheBypass::is_active()
        && flm_common::simulated_mem_available().is_none()
        && let Some(mem) = flm_common::probe_os_meminfo_bytes()
    {
        return mem.total_bytes > 0 && total_checkpoint_bytes > mem.total_bytes;
    }
    if PREAD_ABOVE_HALF_AVAILABLE_MEMORY && let Some(mem) = flm_common::probe_os_meminfo_bytes() {
        let ceiling_bytes = if mem.available_bytes > 0 {
            mem.available_bytes.min(mem.total_bytes)
        } else {
            mem.total_bytes
        };
        return should_prefer_pread_given_ceiling(total_checkpoint_bytes, ceiling_bytes);
    }
    false
}

/// Open `path` as a memory-mapped source, falling back to [`FilePreadSource`].
///
/// Falls back when mapping fails or when the checkpoint size exceeds the safe virtual-address
/// or unified-memory ceiling (e.g. `ENOMEM` on iOS for multi-GB shards, `L165.E.2`, `L170.B.1`).
///
/// # Errors
/// Returns `Error::Io` if neither mapping nor opening for positional reads succeeds.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_file_source(path: impl AsRef<Path>) -> Result<Box<dyn ByteSource>> {
    let path = path.as_ref();
    let file_len = std::fs::metadata(path).map_or(0, |m| m.len());
    if should_prefer_pread_for_bytes(file_len) {
        tracing::info!(
            path = %path.display(),
            file_len,
            "selecting positional-read (pread) weight source for constrained memory/VA budget"
        );
        return Ok(Box::new(FilePreadSource::open(path)?));
    }
    match MmapSource::open(path) {
        Ok(src) => Ok(Box::new(src)),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "mmap failed; falling back to positional-read (pread) weight source"
            );
            Ok(Box::new(FilePreadSource::open(path)?))
        }
    }
}

/// In-memory buffer byte source alias for [`SliceSource`].
pub type BufferSource = SliceSource;

/// Minimum base alignment (`8` B, matching `u64` / `f64` Pod views) required for [`SliceSource::new`]
/// to adopt an owned `Vec<u8>` with zero host payload copy (`L180.B`).
const MIN_ZERO_COPY_VEC_ALIGN: usize = align_of::<u64>();

trait SharedByteOwner: AsRef<[u8]> + Debug + Send + Sync {}
impl<T: AsRef<[u8]> + Debug + Send + Sync> SharedByteOwner for T {}

/// Wrapper preserving a `Vec<AlignedPage>` buffer address without `Arc::<[AlignedPage]>::from`
/// copying all pages a second time into an `ArcInner` allocation (`L180.B`).
#[derive(Debug)]
struct AlignedOwnedPages(Vec<AlignedPage>);

/// Shared backing storage for [`SliceSource`], enabling $O(1)$ `Arc` clones and zero-copy
/// adoption of aligned `Vec<u8>`, shared `Arc<[u8]>`, or `AlignedPage` buffers (`L180.B`).
#[derive(Debug, Clone)]
enum SliceBacking {
    AlignedPages(Arc<AlignedOwnedPages>),
    SharedBytes(Arc<dyn SharedByteOwner>),
}

/// In-memory byte source for testing and embedded weights.
///
/// Adopts `8`-byte aligned `Vec<u8>`, shared `Arc<[u8]>`, or `AlignedPage` buffers without copying,
/// and realigns unaligned inputs into shared `AlignedPage` storage.
#[derive(Debug, Clone)]
pub struct SliceSource {
    backing: SliceBacking,
    byte_len: usize,
}

impl PartialEq for SliceSource {
    fn eq(&self, other: &Self) -> bool {
        self.raw_slice() == other.raw_slice()
    }
}

impl Eq for SliceSource {}

impl SliceSource {
    /// Create a new `SliceSource` from an owned byte vector, adopting it zero-copy when empty
    /// or `8`-byte (`align_of::<u64>()`) aligned and copying into 4096-byte aligned storage otherwise.
    #[must_use]
    pub fn new(bytes: Vec<u8>) -> Self {
        if bytes.is_empty()
            || bytes
                .as_ptr()
                .addr()
                .is_multiple_of(MIN_ZERO_COPY_VEC_ALIGN)
        {
            return Self::from_shared_bytes(bytes);
        }
        Self::from_slice(&bytes)
    }

    /// Adopt pre-allocated 4096-byte aligned pages without copying (`L180.B`).
    #[must_use]
    pub fn from_aligned_pages(pages: Vec<AlignedPage>, byte_len: usize) -> Self {
        let cap_bytes = pages.len().saturating_mul(PAGE_SIZE);
        Self {
            backing: SliceBacking::AlignedPages(Arc::new(AlignedOwnedPages(pages))),
            byte_len: byte_len.min(cap_bytes),
        }
    }

    /// Adopt a shared byte owner (such as `Arc<[u8]>` or aligned `Vec<u8>`) with zero payload copy (`L180.B`).
    #[must_use]
    pub fn from_shared_bytes<B>(bytes: B) -> Self
    where
        B: AsRef<[u8]> + Debug + Send + Sync + 'static,
    {
        let byte_len = bytes.as_ref().len();
        Self {
            backing: SliceBacking::SharedBytes(Arc::new(bytes)),
            byte_len,
        }
    }

    /// Returns `true` when this source adopted its input buffer without allocating `AlignedPage`s.
    #[must_use]
    pub const fn is_zero_copy_backed(&self) -> bool {
        matches!(self.backing, SliceBacking::SharedBytes(_))
    }

    /// Create a `SliceSource` by copying from a byte slice into 4096-byte aligned storage.
    #[must_use]
    pub fn from_slice(slice: &[u8]) -> Self {
        let byte_len = slice.len();
        let num_pages = byte_len.div_ceil(PAGE_SIZE);
        let mut pages = vec![AlignedPage([0u8; PAGE_SIZE]); num_pages];
        if byte_len > 0 {
            let raw = bytemuck::cast_slice_mut::<AlignedPage, u8>(&mut pages);
            if let Some(dst) = raw.get_mut(..byte_len) {
                dst.copy_from_slice(slice);
            }
        }
        Self::from_aligned_pages(pages, byte_len)
    }

    fn raw_slice(&self) -> &[u8] {
        let raw: &[u8] = match &self.backing {
            SliceBacking::AlignedPages(pages) => bytemuck::cast_slice(pages.0.as_slice()),
            SliceBacking::SharedBytes(bytes) => AsRef::<[u8]>::as_ref(&**bytes),
        };
        raw.get(..self.byte_len).unwrap_or(&[])
    }
}

impl ByteSource for SliceSource {
    fn len(&self) -> u64 {
        self.byte_len as u64
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(self.raw_slice())
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let (_, end) = checked_read_end(offset, buf.len(), self.len(), "SliceSource")?;
        let start_usize = usize::try_from(offset).map_err(|err| {
            Error::Tensor(format!(
                "Start offset {offset} exceeds address space: {err}"
            ))
        })?;
        let end_usize = usize::try_from(end).map_err(|err| {
            Error::Tensor(format!("End offset {end} exceeds address space: {err}"))
        })?;
        let src = self
            .raw_slice()
            .get(start_usize..end_usize)
            .ok_or_else(|| Error::Tensor(format!("Failed to slice range {offset}..{end}")))?;
        buf.copy_from_slice(src);
        Ok(())
    }

    fn slice(&self, range: Range<usize>) -> Result<&[u8]> {
        let total = self.byte_len;
        if range.start > range.end {
            return Err(Error::Tensor(format!(
                "Range start {} exceeds end {}",
                range.start, range.end
            )));
        }
        if range.end > total {
            return Err(Error::Tensor(format!(
                "Range {range:?} out of bounds for SliceSource of length {total}"
            )));
        }
        self.raw_slice()
            .get(range.clone())
            .ok_or_else(|| Error::Tensor(format!("Range {range:?} out of bounds for slice")))
    }

    fn advise(&self, _range: Range<usize>, _advice: Advice) -> Result<()> {
        Ok(())
    }

    fn warm(&self, range: Range<usize>) {
        if let Some(slice) = self.raw_slice().get(range) {
            let mut sum: u64 = 0;
            for chunk in slice.chunks(PAGE_SIZE) {
                if let Some(&b) = chunk.first() {
                    sum = sum.wrapping_add(u64::from(b));
                }
            }
            std::hint::black_box(sum);
        }
    }
}

/// Safely cast a byte slice to a typed slice of Pod elements, falling back to an aligned copy
/// if the source slice is unaligned in memory (e.g. when safetensors `header_len` is not 4-byte aligned).
///
/// # Errors
/// Returns `Error::Tensor` if `bytes.len` is not a multiple of `std::mem::size_of::<T>`.
pub fn cast_slice_aligned<T: bytemuck::Pod>(bytes: &[u8]) -> Result<Cow<'_, [T]>> {
    let elem_size = size_of::<T>();
    if elem_size > 0 && !bytes.len().is_multiple_of(elem_size) {
        return Err(Error::Tensor(format!(
            "Byte slice length {} is not a multiple of element size {elem_size}",
            bytes.len()
        )));
    }
    if bytes.is_empty() {
        ALIGNED_ZERO_COPY_BORROWS.fetch_add(1, Ordering::Relaxed);
        return Ok(Cow::Borrowed(&[]));
    }
    match bytemuck::try_cast_slice::<u8, T>(bytes) {
        Ok(borrowed) => {
            ALIGNED_ZERO_COPY_BORROWS.fetch_add(1, Ordering::Relaxed);
            Ok(Cow::Borrowed(borrowed))
        }
        Err(bytemuck::PodCastError::TargetAlignmentGreaterAndInputNotAligned) => {
            UNALIGNED_HEAP_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            let Some(num_elements) = bytes.len().checked_div(elem_size) else {
                return Err(Error::Tensor(
                    "Cannot cast to zero-sized type in cast_slice_aligned".to_owned(),
                ));
            };
            let mut vec = vec![T::zeroed(); num_elements];
            let dst_bytes = bytemuck::cast_slice_mut::<T, u8>(&mut vec);
            dst_bytes.copy_from_slice(bytes);
            Ok(Cow::Owned(vec))
        }
        Err(err) => Err(Error::Tensor(format!("Failed to cast slice: {err}"))),
    }
}

/// Multi-shard byte source presenting a unified 64-bit virtual address space.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct ShardedSource<S: ByteSource = MmapSource> {
    shards: Vec<(u64, S)>,
    total_len: u64,
}

/// Multi-shard byte source presenting a unified 64-bit virtual address space.
#[cfg(target_arch = "wasm32")]
#[derive(Debug)]
pub struct ShardedSource<S: ByteSource = SliceSource> {
    shards: Vec<(u64, S)>,
    total_len: u64,
}

impl<S: ByteSource> ShardedSource<S> {
    /// Construct a `ShardedSource` from an ordered list of shard sources.
    ///
    /// Returns the `ShardedSource` and the vector of virtual base offsets (`u64`) for each shard.
    #[must_use]
    pub fn new(sources: Vec<S>) -> (Self, Vec<u64>) {
        let mut shards = Vec::with_capacity(sources.len());
        let mut base_offsets = Vec::with_capacity(sources.len());
        let mut current_offset = 0u64;

        for src in sources {
            let len = src.len();
            base_offsets.push(current_offset);
            shards.push((current_offset, src));
            current_offset = current_offset.saturating_add(len);
        }

        (
            Self {
                shards,
                total_len: current_offset,
            },
            base_offsets,
        )
    }

    /// Construct a `ShardedSource` from explicit `(virtual_base_offset, shard)` pairs.
    ///
    /// Virtual offsets must be non-overlapping and ordered monotonically.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if `virtual_shards` is empty, unsorted, or overlapping,
    /// or if any shard virtual range overflows `u64`.
    pub fn from_virtual_shards(virtual_shards: Vec<(u64, S)>) -> Result<(Self, Vec<u64>)> {
        if virtual_shards.is_empty() {
            return Err(Error::Tensor(
                "Cannot construct ShardedSource from empty shard list".to_owned(),
            ));
        }

        let mut shards = Vec::with_capacity(virtual_shards.len());
        let mut base_offsets = Vec::with_capacity(virtual_shards.len());
        let mut prev_end = 0u64;

        for (idx, (virtual_offset, src)) in virtual_shards.into_iter().enumerate() {
            if idx > 0 && virtual_offset < prev_end {
                return Err(Error::Tensor(format!(
                    "ShardedSource virtual offset {virtual_offset} overlaps previous shard end {prev_end}"
                )));
            }
            let shard_len = src.len();
            let shard_end = virtual_offset.checked_add(shard_len).ok_or_else(|| {
                Error::Tensor(format!(
                    "Virtual offset {virtual_offset} plus length {shard_len} overflowed u64"
                ))
            })?;
            base_offsets.push(virtual_offset);
            shards.push((virtual_offset, src));
            prev_end = shard_end;
        }

        Ok((
            Self {
                shards,
                total_len: prev_end,
            },
            base_offsets,
        ))
    }

    fn find_shard(&self, virtual_offset: u64) -> Option<&(u64, S)> {
        if self.shards.is_empty() || virtual_offset >= self.total_len {
            return None;
        }
        let idx = self
            .shards
            .partition_point(|(base, _)| *base <= virtual_offset)
            .saturating_sub(1);
        self.shards.get(idx)
    }
}

impl<S: ByteSource> ByteSource for ShardedSource<S> {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let (_, _end) = checked_read_end(offset, buf.len(), self.total_len, "ShardedSource")?;

        let mut remaining = buf;
        let mut curr = offset;
        while !remaining.is_empty() {
            let (base, shard) = self.find_shard(curr).ok_or_else(|| {
                Error::Tensor(format!("No shard found for virtual offset {curr}"))
            })?;
            let local_offset = curr.saturating_sub(*base);
            let available = shard.len().saturating_sub(local_offset);
            if available == 0 {
                return Err(Error::Tensor(format!(
                    "Zero available bytes at virtual offset {curr}"
                )));
            }
            let remaining_u64 = u64::try_from(remaining.len()).map_err(|err| {
                Error::Tensor(format!("Remaining slice length exceeds u64: {err}"))
            })?;
            let to_read_u64 = remaining_u64.min(available);
            let to_read = usize::try_from(to_read_u64).map_err(|err| {
                Error::Tensor(format!("Chunk size {to_read_u64} exceeds usize: {err}"))
            })?;
            let (chunk, rest) = remaining.split_at_mut(to_read);
            shard.read_exact_at(local_offset, chunk)?;
            remaining = rest;
            curr = curr.saturating_add(to_read_u64);
        }
        Ok(())
    }

    fn slice_u64(&self, range: Range<u64>) -> Result<&[u8]> {
        if range.start > range.end {
            return Err(Error::Tensor(format!(
                "Range start {} exceeds end {}",
                range.start, range.end
            )));
        }
        if range.end > self.total_len {
            return Err(Error::Tensor(format!(
                "Range {range:?} out of bounds for ShardedSource of length {}",
                self.total_len
            )));
        }
        let slice_len_u64 = range.end - range.start;
        let slice_len = usize::try_from(slice_len_u64).map_err(|err| {
            Error::Tensor(format!(
                "Slice length {slice_len_u64} exceeds host usize: {err}"
            ))
        })?;
        if slice_len == 0 {
            return Ok(&[]);
        }
        let (base, shard) = self.find_shard(range.start).ok_or_else(|| {
            Error::Tensor(format!(
                "No shard found for virtual range start {}",
                range.start
            ))
        })?;
        let local_start_u64 = range.start.saturating_sub(*base);
        let local_end_u64 = range.end.saturating_sub(*base);
        if local_end_u64 > shard.len_u64() {
            return Err(Error::Tensor(format!(
                "Tensor slice {range:?} crosses shard boundary (shard base {base}, len {})",
                shard.len_u64()
            )));
        }
        shard.slice_u64(local_start_u64..local_end_u64)
    }

    fn slice(&self, range: Range<usize>) -> Result<&[u8]> {
        self.slice_u64(range_usize_to_u64(range)?)
    }

    fn advise(&self, range: Range<usize>, advice: Advice) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let Range {
            start: start_u64,
            end: end_u64,
        } = range_usize_to_u64(range)?;
        for (base, shard) in &self.shards {
            let shard_end = base.saturating_add(shard.len());
            if shard_end <= start_u64 || *base >= end_u64 {
                continue;
            }
            let local_start_u64 = start_u64.saturating_sub(*base);
            let local_end_u64 = end_u64.saturating_sub(*base).min(shard.len());
            let local_start = usize::try_from(local_start_u64)
                .map_err(|err| Error::Tensor(format!("Local start offset exceeds usize: {err}")))?;
            let local_end = usize::try_from(local_end_u64)
                .map_err(|err| Error::Tensor(format!("Local end offset exceeds usize: {err}")))?;
            if local_start < local_end {
                shard.advise(local_start..local_end, advice)?;
            }
        }
        Ok(())
    }

    fn warm(&self, range: Range<usize>) {
        if range.is_empty() {
            return;
        }
        let Ok(start_u64) = u64::try_from(range.start) else {
            return;
        };
        let Ok(end_u64) = u64::try_from(range.end) else {
            return;
        };
        for (base, shard) in &self.shards {
            let shard_end = base.saturating_add(shard.len());
            if shard_end <= start_u64 || *base >= end_u64 {
                continue;
            }
            let local_start_u64 = start_u64.saturating_sub(*base);
            let local_end_u64 = end_u64.saturating_sub(*base).min(shard.len());
            if let (Ok(local_start), Ok(local_end)) = (
                usize::try_from(local_start_u64),
                usize::try_from(local_end_u64),
            ) && local_start < local_end
            {
                shard.warm(local_start..local_end);
            }
        }
    }

    fn tighten_page_cache_budget(&self, max_cached_bytes: u64) {
        crate::page_cache_bypass::tighten_sharded_page_cache_budget(&self.shards, max_cached_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct VirtualLargeShard {
        shard_id: u8,
        virtual_len: u64,
    }

    impl ByteSource for VirtualLargeShard {
        fn len(&self) -> u64 {
            self.virtual_len
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
            let buf_len_u64 = u64::try_from(buf.len())
                .map_err(|err| Error::Tensor(format!("Buffer len conversion failed: {err}")))?;
            let end = offset
                .checked_add(buf_len_u64)
                .ok_or_else(|| Error::Tensor("Offset overflow".to_owned()))?;
            if end > self.virtual_len {
                return Err(Error::Tensor(format!(
                    "OOB: {offset}..{end} > {}",
                    self.virtual_len
                )));
            }
            for (idx, byte) in buf.iter_mut().enumerate() {
                let pos = offset.wrapping_add(u64::try_from(idx).expect("idx fits in u64"));
                let val = u8::try_from(pos % 251).expect("rem < 251 fits in u8");
                *byte = val ^ self.shard_id;
            }
            Ok(())
        }

        fn advise(&self, _range: Range<usize>, _advice: Advice) -> Result<()> {
            Ok(())
        }

        fn warm(&self, _range: Range<usize>) {}
    }

    #[test]
    fn test_sharded_source_addressing_above_4gib() {
        const SHARD_SIZE: u64 = 3_000_000_000; // 3 GB per shard
        let shard0 = VirtualLargeShard {
            shard_id: 0xAA,
            virtual_len: SHARD_SIZE,
        };
        let shard1 = VirtualLargeShard {
            shard_id: 0x55,
            virtual_len: SHARD_SIZE,
        };

        let (sharded, base_offsets) = ShardedSource::new(vec![shard0, shard1]);
        assert_eq!(base_offsets, vec![0, SHARD_SIZE]);
        assert_eq!(sharded.len(), 6_000_000_000);
        assert!(sharded.len() > u64::from(u32::MAX));

        // 1. Read at offset > u32::MAX (4.5 GB, inside shard 1)
        let high_offset: u64 = 4_500_000_000;
        assert!(high_offset > u64::from(u32::MAX));
        let mut high_buf = [0u8; 16];
        sharded
            .read_exact_at(high_offset, &mut high_buf)
            .expect("read above 4 GiB must succeed");

        let local_offset_in_shard1 = high_offset - SHARD_SIZE;
        for (idx, &actual) in high_buf.iter().enumerate() {
            let pos = local_offset_in_shard1 + u64::try_from(idx).expect("idx fits in u64");
            let expected = u8::try_from(pos % 251).expect("rem < 251 fits in u8") ^ 0x55;
            assert_eq!(actual, expected, "mismatch at index {idx}");
        }

        // 2. Read spanning boundary between shard 0 and shard 1 at 3 GB
        let boundary_offset = SHARD_SIZE - 4;
        let mut cross_buf = [0u8; 8];
        sharded
            .read_exact_at(boundary_offset, &mut cross_buf)
            .expect("cross-shard read must succeed");

        for (i, &byte) in cross_buf.iter().enumerate().take(4) {
            let pos = boundary_offset + u64::try_from(i).expect("i fits in u64");
            let expected = u8::try_from(pos % 251).expect("rem < 251 fits in u8") ^ 0xAA;
            assert_eq!(byte, expected);
        }
        for (i, &byte) in cross_buf.iter().enumerate().skip(4) {
            let pos = u64::try_from(i - 4).expect("i fits in u64");
            let expected = u8::try_from(pos % 251).expect("rem < 251 fits in u8") ^ 0x55;
            assert_eq!(byte, expected);
        }

        // 3. Out-of-bounds read above 6 GB must error cleanly
        let oob_res = sharded.read_exact_at(6_000_000_000 - 2, &mut [0u8; 4]);
        assert!(
            oob_res.is_err(),
            "reading past 6 GB total length must error"
        );
    }

    #[test]
    fn test_slice_source_zero_copy_adoption_and_arc_clone() {
        let shared: Arc<[u8]> = Arc::from([10u8, 20, 30, 40, 50, 60, 70, 80]);
        let ptr_before = shared.as_ptr();
        let src_shared = SliceSource::from_shared_bytes(Arc::clone(&shared));
        assert!(src_shared.is_zero_copy_backed());
        let borrowed = src_shared.as_slice().expect("slice present");
        assert_eq!(borrowed.as_ptr(), ptr_before);
        let cloned = src_shared.clone();
        assert_eq!(
            cloned.as_slice().expect("cloned slice").as_ptr(),
            ptr_before
        );

        let mut page = AlignedPage([0u8; PAGE_SIZE]);
        page.0[..4].copy_from_slice(&[7u8, 8, 9, 10]);
        let src_pages = SliceSource::from_aligned_pages(vec![page], 4);
        assert_eq!(src_pages.as_slice(), Some(&[7u8, 8, 9, 10][..]));
    }
}
