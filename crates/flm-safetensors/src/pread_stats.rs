//! Process-wide weight-read I/O telemetry for [`crate::FilePreadSource`] and, via
//! [`record_weight_read`], the streaming expert reader.
//!
//! Splits reads served through page-cached descriptors from reads that bypass the OS page cache
//! (Apple `F_NOCACHE`, Linux/Android `O_DIRECT`, or Windows `FILE_FLAG_NO_BUFFERING`), so runs can
//! tell whether streamed decode is bound by storage bandwidth or compute (`L170.B.1`). Durations
//! are summed per calling thread, so with `N` concurrent readers the per-thread throughput is
//! `bytes / nanos`.

use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};
#[cfg(any(unix, windows))]
use std::time::Duration;

static CACHED_BYTES: AtomicU64 = AtomicU64::new(0);
static CACHED_NANOS: AtomicU64 = AtomicU64::new(0);
static NOCACHE_BYTES: AtomicU64 = AtomicU64::new(0);
static NOCACHE_NANOS: AtomicU64 = AtomicU64::new(0);
static READ_CALLS: AtomicU64 = AtomicU64::new(0);
static LAST_TAKEN: Mutex<PreadIoStats> = Mutex::new(PreadIoStats::ZERO);

/// Cumulative (or delta) positional-read counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PreadIoStats {
    /// Bytes read through the page-cached descriptor.
    pub cached_bytes: u64,
    /// Thread-summed nanoseconds spent inside page-cached reads.
    pub cached_nanos: u64,
    /// Bytes read bypassing the OS page cache (`F_NOCACHE` / `O_DIRECT` / `FILE_FLAG_NO_BUFFERING`).
    pub nocache_bytes: u64,
    /// Thread-summed nanoseconds spent inside page-cache-bypass reads.
    pub nocache_nanos: u64,
    /// Number of `read_exact_at` calls.
    pub reads: u64,
}

impl PreadIoStats {
    /// All-zero counters.
    pub const ZERO: Self = Self {
        cached_bytes: 0,
        cached_nanos: 0,
        nocache_bytes: 0,
        nocache_nanos: 0,
        reads: 0,
    };

    /// Counter growth from `earlier` to `self` (saturating at zero).
    #[must_use]
    pub const fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            cached_bytes: self.cached_bytes.saturating_sub(earlier.cached_bytes),
            cached_nanos: self.cached_nanos.saturating_sub(earlier.cached_nanos),
            nocache_bytes: self.nocache_bytes.saturating_sub(earlier.nocache_bytes),
            nocache_nanos: self.nocache_nanos.saturating_sub(earlier.nocache_nanos),
            reads: self.reads.saturating_sub(earlier.reads),
        }
    }

    /// `true` when no read was recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.reads == 0
    }

    /// Per-thread throughput of page-cached reads in MiB/s (`0` when idle).
    #[must_use]
    pub fn cached_mib_per_s(&self) -> u64 {
        mib_per_s(self.cached_bytes, self.cached_nanos)
    }

    /// Per-thread throughput of `F_NOCACHE` reads in MiB/s (`0` when idle).
    #[must_use]
    pub fn nocache_mib_per_s(&self) -> u64 {
        mib_per_s(self.nocache_bytes, self.nocache_nanos)
    }
}

fn mib_per_s(bytes: u64, nanos: u64) -> u64 {
    const NANOS_PER_S: u128 = 1_000_000_000;
    const MAX_MIB_PER_S: u128 = 1_000_000_000;
    (u128::from(bytes) * NANOS_PER_S)
        .checked_div(u128::from(nanos))
        .map_or(0, |bytes_per_s| {
            match u64::try_from((bytes_per_s >> 20).min(MAX_MIB_PER_S)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }
        })
}

/// Record one completed read of `bytes` that took `elapsed` on the calling thread.
#[cfg(any(unix, windows))]
pub(crate) fn record(cached: bool, bytes: u64, elapsed: Duration) {
    const MAX_ELAPSED_NANOS: u128 = 1_000_000_000 * 86_400 * 365;
    let nanos = match u64::try_from(elapsed.as_nanos().min(MAX_ELAPSED_NANOS)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let (bytes_ctr, nanos_ctr) = if cached {
        (&CACHED_BYTES, &CACHED_NANOS)
    } else {
        (&NOCACHE_BYTES, &NOCACHE_NANOS)
    };
    bytes_ctr.fetch_add(bytes, Ordering::Relaxed);
    nanos_ctr.fetch_add(nanos, Ordering::Relaxed);
    READ_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// Record one completed weight read issued outside [`crate::FilePreadSource`] (e.g. the
/// streaming expert reader), so per-phase summaries cover every weight byte read from storage.
///
/// `page_cached` is `true` for reads through a page-cached descriptor and `false` for reads that
/// bypass the OS page cache (`O_DIRECT` / `F_NOCACHE`).
#[cfg(any(unix, windows))]
pub fn record_weight_read(page_cached: bool, bytes: u64, elapsed: Duration) {
    record(page_cached, bytes, elapsed);
}

/// Cumulative process-wide counters since start-up.
#[must_use]
pub fn pread_io_snapshot() -> PreadIoStats {
    PreadIoStats {
        cached_bytes: CACHED_BYTES.load(Ordering::Relaxed),
        cached_nanos: CACHED_NANOS.load(Ordering::Relaxed),
        nocache_bytes: NOCACHE_BYTES.load(Ordering::Relaxed),
        nocache_nanos: NOCACHE_NANOS.load(Ordering::Relaxed),
        reads: READ_CALLS.load(Ordering::Relaxed),
    }
}

/// Counter growth since the previous call (process-wide), for per-phase log summaries.
#[must_use]
pub fn take_pread_io_delta() -> PreadIoStats {
    let now = pread_io_snapshot();
    let mut last = LAST_TAKEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let delta = now.delta_since(&last);
    *last = now;
    delta
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_delta_and_throughput() {
        let earlier = PreadIoStats {
            cached_bytes: 1 << 20,
            cached_nanos: 1_000_000,
            nocache_bytes: 0,
            nocache_nanos: 0,
            reads: 1,
        };
        let later = PreadIoStats {
            cached_bytes: 3 << 20,
            cached_nanos: 1_000_000_000 + 1_000_000,
            nocache_bytes: 4 << 20,
            nocache_nanos: 2_000_000_000,
            reads: 4,
        };
        let delta = later.delta_since(&earlier);
        assert_eq!(delta.cached_bytes, 2 << 20);
        assert_eq!(delta.reads, 3);
        assert!(!delta.is_empty());
        assert_eq!(delta.cached_mib_per_s(), 2);
        assert_eq!(delta.nocache_mib_per_s(), 2);
        assert!(PreadIoStats::ZERO.is_empty());
        assert_eq!(PreadIoStats::ZERO.cached_mib_per_s(), 0);
    }

    #[test]
    #[cfg(any(unix, windows))]
    fn test_record_accumulates_into_snapshot() {
        let before = pread_io_snapshot();
        record(true, 4096, Duration::from_micros(10));
        record(false, 8192, Duration::from_micros(20));
        let delta = pread_io_snapshot().delta_since(&before);
        assert!(delta.cached_bytes >= 4096);
        assert!(delta.nocache_bytes >= 8192);
        assert!(delta.reads >= 2);
    }
}
