//! 4096-byte page-aligned Direct I/O buffers, sector-window math, and lock-free bounce page pool.

use crossbeam_queue::ArrayQueue;

use crate::{
    error::{Result, StreamError},
    io::DEFAULT_IO_THREADS,
};

/// Standard OS page alignment required for Direct I/O sectors (4096 bytes).
pub const PAGE_ALIGNMENT: usize = 4096;

const MIN_SECTOR_ALIGNMENT: usize = 512;
const ERR_ALIGNED_LAYOUT: &str = "Failed to construct 4096-byte aligned memory layout";
const ERR_ALIGNED_ALLOC: &str = "Aligned memory allocation failed (system out of memory)";

/// Pure-Rust sector-aligned read window computed by [`compute_sector_aligned_window`] (`L111.A.3`).
///
/// Expresses the rounded-down `aligned_offset`, rounded-up `aligned_len`, and byte `prefix_skip`
/// needed to satisfy `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` sector alignment invariants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectorAlignedWindow {
    /// Byte offset rounded down to the nearest multiple of `sector_size`.
    pub aligned_offset: u64,
    /// Total read length rounded up to the nearest multiple of `sector_size`.
    pub aligned_len: usize,
    /// Byte offset within the aligned read buffer where the caller's `offset` begins (`offset - aligned_offset`).
    pub prefix_skip: usize,
    /// Original unaligned payload length requested by the caller.
    pub payload_len: usize,
    /// Effective power-of-two sector alignment (`>= 512`).
    pub sector_size: usize,
}

impl SectorAlignedWindow {
    /// Returns `true` if `offset` and `len` were already exact multiples of `sector_size`.
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.prefix_skip == 0 && self.aligned_len == self.payload_len
    }
}

/// Compute the sector-aligned window (`aligned_offset`, `aligned_len`, `prefix_skip`) for an
/// arbitrary `(offset, len)` byte range and `sector_size` (`L111.A.3`).
///
/// This function is `cfg`-free pure Rust so the `FILE_FLAG_NO_BUFFERING` alignment arithmetic
/// is unit-tested on every host.
#[must_use]
pub fn compute_sector_aligned_window(
    offset: u64,
    len: usize,
    sector_size: usize,
) -> SectorAlignedWindow {
    let eff_sector = if sector_size >= MIN_SECTOR_ALIGNMENT && sector_size.is_power_of_two() {
        sector_size
    } else {
        PAGE_ALIGNMENT
    };
    if len == 0 {
        return SectorAlignedWindow {
            aligned_offset: offset & !((eff_sector as u64) - 1),
            aligned_len: 0,
            prefix_skip: 0,
            payload_len: 0,
            sector_size: eff_sector,
        };
    }
    let mask_u64 = (eff_sector as u64) - 1;
    let aligned_offset = offset & !mask_u64;
    let prefix_skip_u64 = offset - aligned_offset;
    // prefix_skip_u64 is strictly < eff_sector, which fits in usize
    let prefix_skip = match usize::try_from(prefix_skip_u64).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let total_unaligned = prefix_skip.saturating_add(len);
    let mask_usize = eff_sector - 1;
    let aligned_len = (total_unaligned.saturating_add(mask_usize)) & !mask_usize;
    SectorAlignedWindow {
        aligned_offset,
        aligned_len,
        prefix_skip,
        payload_len: len,
        sector_size: eff_sector,
    }
}

/// A 4096-byte page-aligned heap buffer for unbuffered Direct I/O transfers.
pub struct AlignedPageBuffer {
    ptr: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
    len: usize,
}

impl AlignedPageBuffer {
    /// Allocate a new zero-initialized 4096-byte page-aligned buffer of the specified length.
    ///
    /// The underlying allocation is rounded up to the nearest multiple of 4096 bytes and
    /// zero-initialized so `as_slice` / `as_mut_slice` never expose uninitialized memory.
    ///
    /// # Errors
    /// Returns [`StreamError`] if `size` overflows page alignment, layout creation fails,
    /// or memory allocation fails.
    pub fn new(size: usize) -> Result<Self> {
        Self::zeroed(size)
    }

    /// Allocate a new zero-initialized 4096-byte page-aligned buffer.
    ///
    /// # Errors
    /// Returns [`StreamError`] if `size` overflows page alignment, layout creation fails,
    /// or memory allocation fails.
    pub fn zeroed(size: usize) -> Result<Self> {
        let aligned = size
            .checked_next_multiple_of(PAGE_ALIGNMENT)
            .ok_or_else(|| {
                StreamError::Core(flm_common::Error::InvalidShape(format!(
                    "{ERR_ALIGNED_LAYOUT}: size {size} overflows {PAGE_ALIGNMENT}-byte alignment"
                )))
            })?;
        let alloc_size = aligned.max(PAGE_ALIGNMENT);
        let layout =
            std::alloc::Layout::from_size_align(alloc_size, PAGE_ALIGNMENT).map_err(|err| {
                StreamError::Core(flm_common::Error::InvalidShape(format!(
                    "{ERR_ALIGNED_LAYOUT}: {err}"
                )))
            })?;
        // SAFETY: `alloc_size` is non-zero because `aligned.max(PAGE_ALIGNMENT)` is at least
        // `PAGE_ALIGNMENT` (4096 bytes). `layout` alignment is `PAGE_ALIGNMENT` (4096), a valid power of two.
        // `alloc_zeroed` initializes all `alloc_size >= size` bytes to 0, upholding `u8` validity.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = std::ptr::NonNull::new(raw).ok_or_else(|| {
            StreamError::Core(flm_common::Error::Compute(ERR_ALIGNED_ALLOC.to_owned()))
        })?;
        Ok(Self {
            ptr,
            layout,
            len: size,
        })
    }

    /// Usable length of the buffer in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Total capacity in bytes of the page-aligned allocation.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.layout.size()
    }

    /// Returns `true` if the usable buffer length is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns a borrowed slice of the active buffer contents.
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is non-null, properly aligned to `PAGE_ALIGNMENT` (4096 bytes),
        // and points to an active heap allocation of `self.layout.size` bytes where `self.len <= self.layout.size`.
        // The slice lifetime is bound to `&self`, guaranteeing no concurrent mutable aliasing.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns a mutable slice of the active buffer contents.
    #[must_use]
    pub const fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is non-null, properly aligned to `PAGE_ALIGNMENT` (4096 bytes),
        // and points to an active heap allocation of `self.layout.size` bytes where `self.len <= self.layout.size`.
        // The slice lifetime is bound to `&mut self`, guaranteeing exclusive mutable access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Returns raw pointer to the buffer memory.
    #[must_use]
    pub const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Returns mutable raw pointer to the buffer memory.
    #[must_use]
    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Returns `true` if the pointer is aligned to 4096-byte page boundary.
    #[must_use]
    pub fn is_page_aligned(&self) -> bool {
        (self.ptr.as_ptr() as usize).is_multiple_of(PAGE_ALIGNMENT)
    }
}

// SAFETY: AlignedPageBuffer uniquely owns its allocated memory buffer, does not share
// aliased raw pointers across threads, and contains no thread-local state.
unsafe impl Send for AlignedPageBuffer {}

// SAFETY: Concurrent access to AlignedPageBuffer is mediated exclusively through immutable
// borrows (`&self`), which produce read-only byte slices (`&[u8]`).
unsafe impl Sync for AlignedPageBuffer {}

impl std::ops::Deref for AlignedPageBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for AlignedPageBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for AlignedPageBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by the global allocator with `self.layout`
        // in `Self::new` or `Self::zeroed`, and the memory is not accessed after deallocation.
        unsafe {
            std::alloc::dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

impl std::fmt::Debug for AlignedPageBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlignedPageBuffer")
            .field("ptr", &self.ptr)
            .field("layout", &self.layout)
            .field("len", &self.len)
            .field("capacity", &self.layout.size())
            .field("is_page_aligned", &self.is_page_aligned())
            .finish()
    }
}

/// Lock-free pool of `DEFAULT_IO_THREADS` (`4`) pre-allocated 4 KiB [`AlignedPageBuffer`] bounce pages.
pub struct BouncePagePool {
    queue: ArrayQueue<AlignedPageBuffer>,
}

impl BouncePagePool {
    /// Allocate and pre-populate `DEFAULT_IO_THREADS` (`4`) 4 KiB aligned bounce pages.
    ///
    /// # Errors
    /// Returns [`StreamError`] if aligned page allocation fails.
    pub fn new() -> Result<Self> {
        let queue = ArrayQueue::new(DEFAULT_IO_THREADS);
        for _ in 0..DEFAULT_IO_THREADS {
            let page = AlignedPageBuffer::new(PAGE_ALIGNMENT)?;
            if let Err(excess) = queue.push(page) {
                tracing::debug!(
                    capacity = excess.capacity(),
                    "BouncePagePool initial pre-population exceeded queue capacity"
                );
            }
        }
        Ok(Self { queue })
    }

    /// Borrow an aligned bounce page without blocking; allocates a temporary overflow page only if
    /// all `DEFAULT_IO_THREADS` (`4`) pages are simultaneously checked out.
    ///
    /// # Errors
    /// Returns [`StreamError`] if all pooled pages are checked out and overflow page allocation fails.
    pub fn checkout(&self) -> Result<BouncePageGuard<'_>> {
        let page = match self.queue.pop() {
            Some(reused) => reused,
            None => AlignedPageBuffer::new(PAGE_ALIGNMENT)?,
        };
        Ok(BouncePageGuard {
            pool: self,
            buf: Some(page),
        })
    }

    #[cfg(test)]
    #[must_use]
    fn available_pages(&self) -> usize {
        self.queue.len()
    }
}

impl std::fmt::Debug for BouncePagePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BouncePagePool")
            .field("available_pages", &self.queue.len())
            .field("capacity", &self.queue.capacity())
            .finish()
    }
}

/// RAII guard returning a borrowed [`AlignedPageBuffer`] back to [`BouncePagePool`] on drop.
pub struct BouncePageGuard<'a> {
    pool: &'a BouncePagePool,
    buf: Option<AlignedPageBuffer>,
}

impl BouncePageGuard<'_> {
    /// Borrow the 4096-byte page slice held by this guard.
    #[must_use]
    pub fn page_slice(&self) -> Option<&[u8]> {
        self.buf.as_ref().and_then(|b| b.get(..PAGE_ALIGNMENT))
    }

    /// Mutably borrow the 4096-byte page slice held by this guard.
    #[must_use]
    pub fn page_slice_mut(&mut self) -> Option<&mut [u8]> {
        self.buf.as_mut().and_then(|b| b.get_mut(..PAGE_ALIGNMENT))
    }
}

impl std::fmt::Debug for BouncePageGuard<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BouncePageGuard")
            .field("buf", &self.buf)
            .finish_non_exhaustive()
    }
}

impl Drop for BouncePageGuard<'_> {
    fn drop(&mut self) {
        if let Some(page) = self.buf.take()
            && let Err(overflow) = self.pool.queue.push(page)
        {
            tracing::trace!(
                capacity = overflow.capacity(),
                "BouncePagePool full; releasing temporary overflow bounce page"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BouncePagePool, PAGE_ALIGNMENT, compute_sector_aligned_window};
    use crate::io::DEFAULT_IO_THREADS;

    #[test]
    fn test_sector_alignment_table_helper() {
        let w_exact = compute_sector_aligned_window(8192, 4096, PAGE_ALIGNMENT);
        assert!(w_exact.is_exact());
        assert_eq!(w_exact.aligned_offset, 8192);
        assert_eq!(w_exact.aligned_len, 4096);
        assert_eq!(w_exact.prefix_skip, 0);
        assert_eq!(w_exact.payload_len, 4096);

        let w_single = compute_sector_aligned_window(500, 1000, PAGE_ALIGNMENT);
        assert!(!w_single.is_exact());
        assert_eq!(w_single.aligned_offset, 0);
        assert_eq!(w_single.aligned_len, 4096);
        assert_eq!(w_single.prefix_skip, 500);
        assert_eq!(w_single.payload_len, 1000);

        let w_straddle = compute_sector_aligned_window(4000, 200, PAGE_ALIGNMENT);
        assert!(!w_straddle.is_exact());
        assert_eq!(w_straddle.aligned_offset, 0);
        assert_eq!(w_straddle.aligned_len, 8192);
        assert_eq!(w_straddle.prefix_skip, 4000);
        assert_eq!(w_straddle.payload_len, 200);

        let w_512 = compute_sector_aligned_window(520, 600, 512);
        assert_eq!(w_512.sector_size, 512);
        assert_eq!(w_512.aligned_offset, 512);
        assert_eq!(w_512.prefix_skip, 8);
        assert_eq!(w_512.aligned_len, 1024);

        let w_fallback = compute_sector_aligned_window(4100, 128, 300);
        assert_eq!(w_fallback.sector_size, PAGE_ALIGNMENT);
        assert_eq!(w_fallback.aligned_offset, 4096);
        assert_eq!(w_fallback.prefix_skip, 4);
        assert_eq!(w_fallback.aligned_len, 4096);
    }

    #[test]
    fn test_bounce_page_pool_lock_free_checkout_and_overflow_return() -> crate::error::Result<()> {
        let pool = BouncePagePool::new()?;
        assert_eq!(pool.available_pages(), DEFAULT_IO_THREADS);

        let mut guards = Vec::with_capacity(DEFAULT_IO_THREADS + 1);
        for _ in 0..DEFAULT_IO_THREADS {
            guards.push(pool.checkout()?);
        }
        assert_eq!(pool.available_pages(), 0);

        // Fifth concurrent checkout allocates a temporary overflow page without blocking
        let mut overflow = pool.checkout()?;
        assert_eq!(
            overflow.page_slice_mut().as_deref().map(<[u8]>::len),
            Some(PAGE_ALIGNMENT)
        );
        assert_eq!(overflow.page_slice().map(<[u8]>::len), Some(PAGE_ALIGNMENT));
        assert!(format!("{pool:?}").contains("BouncePagePool"));
        assert!(format!("{overflow:?}").contains("BouncePageGuard"));

        drop(overflow);
        drop(guards);
        assert_eq!(pool.available_pages(), DEFAULT_IO_THREADS);
        Ok(())
    }
}
