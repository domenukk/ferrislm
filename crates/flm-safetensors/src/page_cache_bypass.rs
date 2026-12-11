//! Scoped, process-wide request to keep bulk weight-load reads out of the OS page cache.
//!
//! Loading a model copies checkpoint bytes once into memory the process already owns (GPU expert
//! slots, device weight buffers, host-resident repacks). Serving those copies through the cached
//! [`crate::FilePreadSource`] descriptor parks a second copy of the same bytes in the Apple Unified
//! Buffer Cache: on an iPhone the `edge0-8b` slot-pool preload alone left ~2.3 GiB of duplicate
//! clean pages in system DRAM, read at roughly half the per-thread throughput of `F_NOCACHE`
//! reads (356–455 vs 777–1506 MiB/s on device), and the duplicates were never hit again because
//! later reads of those experts are served from the resident slots.
//!
//! While a [`BulkLoadPageCacheBypass`] guard is alive, [`crate::FilePreadSource`] routes every bulk
//! read (`>= 64 KiB`) through its `F_NOCACHE` descriptor on Apple targets. Small reads (scales,
//! biases, norms) and every read issued after loading keep the regular page-cache budget, so the
//! cache stays available for the non-resident experts that are actually re-read. Off Apple targets
//! the guard has no effect.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::source::ByteSource;

static ACTIVE_SCOPES: AtomicUsize = AtomicUsize::new(0);

/// Distribute a post-load page-cache budget across `shards` from the tail backwards so trailing
/// metadata/scale/layer ranges stay cached while leading overflow weight slabs use `F_NOCACHE`.
pub(crate) fn tighten_sharded_page_cache_budget<S: ByteSource>(
    shards: &[(u64, S)],
    max_cached_bytes: u64,
) {
    let mut remaining = max_cached_bytes;
    for (_base, shard) in shards.iter().rev() {
        let len = shard.len_u64();
        let allow = remaining.min(len);
        shard.tighten_page_cache_budget(allow);
        remaining = remaining.saturating_sub(allow);
    }
}

/// Compute the remaining clean page-cache budget for a streamed MoE checkpoint after its GPU
/// slot pool has been allocated on a memory-constrained device (`OS_MEMORY_KILLER_PLATFORM`).
///
/// Caps the trailing bulk (`>= 64 KiB`) cached window at `37.5%` (`3/8`) of live process-available
/// headroom (`os_proc_available_memory()`). The remaining `62.5%` reserves space for:
/// - unconditionally cached `< 64 KiB` scale/bias tensors (~235 MiB on an 8B 4-bit MoE, which fall
///   off a ~55× eviction cliff from `2,500–3,600 MiB/s` down to `65–90 MiB/s` if evicted),
/// - post-preload KV-cache & activation buffers (up to ~418 MiB when `FitPlan` selects `131K` ctx),
/// - system-wide XNU UBC pressure fluctuations (`±350 MiB` on iOS; `75%` still evicted scales/biases
///   to `65–92 MiB/s` on iPhone 16 Pro when `reprobed_ubc` dipped to `2.39–2.47 GB`).
#[must_use]
pub const fn post_pool_pread_cache_budget_bytes(
    reprobed_ubc_budget: Option<u64>,
    live_os_available_bytes: Option<u64>,
) -> Option<u64> {
    const LIVE_AVAIL_CACHE_NUMERATOR: u64 = 3;
    const LIVE_AVAIL_CACHE_DENOMINATOR: u64 = 8;
    let bounded_avail = match live_os_available_bytes {
        Some(avail) => Some(
            avail
                .saturating_mul(LIVE_AVAIL_CACHE_NUMERATOR)
                .div_euclid(LIVE_AVAIL_CACHE_DENOMINATOR),
        ),
        None => None,
    };
    match (reprobed_ubc_budget, bounded_avail) {
        (Some(ubc), Some(avail)) => {
            if ubc < avail {
                Some(ubc)
            } else {
                Some(avail)
            }
        }
        (Some(ubc), None) => Some(ubc),
        (None, Some(avail)) => Some(avail),
        (None, None) => None,
    }
}

/// Default byte budget kept in the clean OS page cache (`UBC` on Apple) across positional-read
/// (`FilePreadSource`) shards before switching tail reads to `F_NOCACHE` (`L170.B.1`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn default_pread_cache_budget_bytes() -> u64 {
    const UNBOUNDED_PREAD_CACHE_BUDGET_BYTES: u64 = 1 << 60;
    flm_common::sys_mem::probe_pread_page_cache_budget_bytes()
        .unwrap_or(UNBOUNDED_PREAD_CACHE_BUDGET_BYTES)
}

/// RAII scope during which bulk positional reads bypass the OS page cache (Apple `F_NOCACHE`).
///
/// Scopes nest and are process-wide: a load running on one thread also covers its parallel
/// preload workers.
#[derive(Debug)]
#[must_use = "the page-cache bypass ends as soon as the guard is dropped"]
pub struct BulkLoadPageCacheBypass {
    _private: (),
}

impl BulkLoadPageCacheBypass {
    /// Begin a bulk-load scope; bulk reads bypass the page cache until the guard is dropped.
    pub fn begin() -> Self {
        ACTIVE_SCOPES.fetch_add(1, Ordering::Relaxed);
        Self { _private: () }
    }

    /// Whether at least one bulk-load scope is currently active.
    #[must_use]
    pub fn is_active() -> bool {
        ACTIVE_SCOPES.load(Ordering::Relaxed) > 0
    }
}

impl Drop for BulkLoadPageCacheBypass {
    fn drop(&mut self) {
        ACTIVE_SCOPES.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_nest_and_end_on_drop() {
        let outer = BulkLoadPageCacheBypass::begin();
        assert!(BulkLoadPageCacheBypass::is_active());
        {
            let inner = BulkLoadPageCacheBypass::begin();
            assert!(BulkLoadPageCacheBypass::is_active());
            drop(inner);
        }
        assert!(BulkLoadPageCacheBypass::is_active());
        drop(outer);
    }

    #[test]
    fn post_pool_cache_budget_picks_tighter_of_ubc_and_live_avail() {
        // 37.5% (3/8) of 800 = 300 < 2_000
        assert_eq!(
            post_pool_pread_cache_budget_bytes(Some(2_000), Some(800)),
            Some(300)
        );
        // 37.5% (3/8) of 1_600 = 600 > 500
        assert_eq!(
            post_pool_pread_cache_budget_bytes(Some(500), Some(1_600)),
            Some(500)
        );
        assert_eq!(
            post_pool_pread_cache_budget_bytes(Some(500), None),
            Some(500)
        );
        assert_eq!(
            post_pool_pread_cache_budget_bytes(None, Some(800)),
            Some(300)
        );
        assert_eq!(post_pool_pread_cache_budget_bytes(None, None), None);
    }

    #[test]
    fn sharded_tighten_allocates_budget_to_trailing_shards_first() {
        use std::sync::atomic::AtomicU64;

        #[derive(Debug)]
        struct FakeShard {
            len: u64,
            seen_budget: AtomicU64,
        }

        impl ByteSource for FakeShard {
            fn len(&self) -> u64 {
                self.len
            }
            fn as_slice(&self) -> Option<&[u8]> {
                None
            }
            fn read_exact_at(&self, _offset: u64, _buf: &mut [u8]) -> flm_common::Result<()> {
                Ok(())
            }
            fn advise(
                &self,
                _range: std::ops::Range<usize>,
                _advice: crate::advise::Advice,
            ) -> flm_common::Result<()> {
                Ok(())
            }
            fn warm(&self, _range: std::ops::Range<usize>) {}
            fn tighten_page_cache_budget(&self, max_cached_bytes: u64) {
                self.seen_budget.store(max_cached_bytes, Ordering::Relaxed);
            }
        }

        let shards = [
            (
                0_u64,
                FakeShard {
                    len: 1000,
                    seen_budget: AtomicU64::new(u64::MAX),
                },
            ),
            (
                1000_u64,
                FakeShard {
                    len: 1000,
                    seen_budget: AtomicU64::new(u64::MAX),
                },
            ),
            (
                2000_u64,
                FakeShard {
                    len: 600,
                    seen_budget: AtomicU64::new(u64::MAX),
                },
            ),
        ];
        tighten_sharded_page_cache_budget(&shards, 1000);
        assert_eq!(shards[2].1.seen_budget.load(Ordering::Relaxed), 600);
        assert_eq!(shards[1].1.seen_budget.load(Ordering::Relaxed), 400);
        assert_eq!(shards[0].1.seen_budget.load(Ordering::Relaxed), 0);
    }
}
