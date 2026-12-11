//! Partitioned execution plan for Windowed LBA-Ordered CSR Expert Streaming (`Class S` §3.8).

use flm_common::{ExpertId, LayerIdx};

use super::PrefetchCoordinator;
use crate::{residency::Residency, residency_lut::DenseExpertSet};

/// Partitioned execution plan for Windowed LBA-Ordered CSR Expert Streaming (`Class S` §3.8).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowedCsrExpertPlan {
    /// Window 0: active experts already resident in `SlotPool`, dispatched immediately with zero I/O wait.
    pub resident_hits: Vec<ExpertId>,
    /// Windows 1..=W: remaining non-resident active experts sorted monotonically by shard byte offset
    /// (`bundle_offset_bytes` / `(layer_idx, expert_id)`) and chunked into double-buffered windows.
    pub miss_windows: Vec<Vec<ExpertId>>,
}

impl PrefetchCoordinator {
    /// Partition `active_experts` for `layer_idx` into Window 0 (`resident_hits`) and LBA-sorted
    /// double-buffered `miss_windows` of size `W_cap = max(1, unpinned_slots / 2)` (`Class S` §3.8).
    #[must_use]
    pub fn plan_windowed_csr_expert_loads(
        &self,
        layer_idx: LayerIdx,
        active_experts: &[ExpertId],
    ) -> WindowedCsrExpertPlan {
        let mut seen = DenseExpertSet::new();
        let mut resident_hits = Vec::with_capacity(active_experts.len());
        let mut misses = Vec::with_capacity(active_experts.len());
        for &expert in active_experts {
            if !seen.insert((layer_idx, expert)) {
                continue;
            }
            if matches!(
                self.residency.peek(layer_idx, expert),
                Residency::Resident(_)
            ) {
                resident_hits.push(expert);
            } else {
                misses.push(expert);
            }
        }
        misses.sort_unstable_by_key(|e| (layer_idx.get(), e.get()));
        let unpinned = if let Some(part) = self.residency.layer_partition(layer_idx) {
            part.len()
                .saturating_sub(self.residency.layer_pinned_count(layer_idx))
        } else {
            self.residency
                .num_slots()
                .saturating_sub(self.residency.num_pinned())
        };
        let window_cap = (unpinned >> 1).clamp(1, crate::MAX_STACK_LAYER_EXPERTS);
        let miss_windows = misses
            .chunks(window_cap)
            .map(<[ExpertId]>::to_vec)
            .collect();
        WindowedCsrExpertPlan {
            resident_hits,
            miss_windows,
        }
    }
}
