//! TTFT and prefill host-synchronization counters (`L153.F.3`, `docs/design/time_to_first_token.md` §9.2).

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicU64, Ordering};

/// Total count of host-GPU synchronizations performed on the prefill path (`L153.F.3`).
///
/// Counted at every `submit_wait_reset`, fence wait and mapped readback during prefill execution.
pub static FLM_PREFILL_HOST_SYNCS_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Returns the total number of prefill host-GPU synchronizations performed (`L153.F.3`).
#[must_use]
pub fn prefill_host_syncs_total() -> u64 {
    FLM_PREFILL_HOST_SYNCS_TOTAL.load(Ordering::SeqCst)
}

/// Resets the prefill host synchronization counter to zero (`L153.F.3`).
pub fn reset_prefill_host_syncs_total() {
    FLM_PREFILL_HOST_SYNCS_TOTAL.store(0, Ordering::SeqCst);
}

/// Increments the prefill host synchronization counter by 1 (`L153.F.3`).
pub fn inc_prefill_host_syncs() {
    FLM_PREFILL_HOST_SYNCS_TOTAL.fetch_add(1, Ordering::SeqCst);
}
