//! Safe counting-allocator harness for zero-allocation hot-path acceptance tests (`L85.E.2`).

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

/// Global allocator wrapper that delegates to [`System`] while recording both
/// thread-local and atomic allocation counts for hot-path zero-alloc verification.
#[derive(Debug, Clone, Copy, Default)]
pub struct CountingAllocator;

static TRACKING_ENABLED: AtomicBool = AtomicBool::new(false);
static ATOMIC_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static THREAD_TRACKING_BASELINE: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Every allocation forwards directly to `System::alloc` / `System::dealloc`
// with unmodified layout and pointer after incrementing counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        THREAD_ALLOC_COUNT.with(|count| count.set(count.get().saturating_add(1)));
        if TRACKING_ENABLED.load(Ordering::Relaxed) {
            ATOMIC_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Delegating to `System::alloc` with unmodified `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Delegating to `System::dealloc` with unmodified `(ptr, layout)`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

impl CountingAllocator {
    /// Returns the cumulative number of allocations recorded on the current thread.
    #[must_use]
    pub fn thread_allocations() -> usize {
        THREAD_ALLOC_COUNT.with(Cell::get)
    }

    /// Resets the allocation counter to `0` and enables tracking on the current thread.
    pub fn reset_and_enable_tracking() {
        THREAD_TRACKING_BASELINE.with(|base| base.set(Self::thread_allocations()));
        ATOMIC_ALLOC_COUNT.store(0, Ordering::SeqCst);
        TRACKING_ENABLED.store(true, Ordering::SeqCst);
    }

    /// Disables tracking and returns the allocation count recorded on the current thread while enabled.
    #[must_use]
    pub fn disable_and_take_allocs() -> usize {
        TRACKING_ENABLED.store(false, Ordering::SeqCst);
        let _global_delta = ATOMIC_ALLOC_COUNT.swap(0, Ordering::SeqCst);
        let current = Self::thread_allocations();
        let baseline = THREAD_TRACKING_BASELINE.with(Cell::get);
        current.saturating_sub(baseline)
    }

    /// Disables tracking and returns the global atomic allocation count recorded across all threads while enabled.
    #[must_use]
    pub fn disable_and_take_global_allocs() -> usize {
        TRACKING_ENABLED.store(false, Ordering::SeqCst);
        ATOMIC_ALLOC_COUNT.swap(0, Ordering::SeqCst)
    }
}
