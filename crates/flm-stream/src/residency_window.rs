//! Segmented-LRU (`2Q`) eviction, windowed ephemeral slot budgeting (`L83.A.7`),
//! and cold-slot pressure telemetry (`L83.A.9`) for [`ResidencyManager`].

use flm_common::{ExpertId, LayerIdx, SlotId};

use crate::{
    error::{Result, StreamError},
    io::IoPool,
    residency::ResidencyManager,
    store::{ExpertBundleRef, ExpertStore},
};

/// Canonical alias for the asynchronous background I/O pool used by windowed streaming prefill (`L83.A.7`).
pub type AsyncIoPool = IoPool;

/// Maximum bounded window width (`W = min(free_ephemeral_slots, 16)`) for `Class S` CSR expert streaming (`L83.A.7`).
pub const MAX_EPHEMERAL_PREFETCH_WINDOW: usize = 16;

/// Cold-slot pressure threshold above which `locality_bias_delta` activates in `Class S` (`L83.A.9`).
pub const COLD_SLOT_PRESSURE_THRESHOLD: f32 = 0.85;

/// Stack fast-path bound for linear-time `select_nth_unstable` 2Q protection cutoff selection.
const MAX_STACK_2Q_CANDIDATES: usize = 512;
const MAX_P80_LAYER_CACHE: usize = 128;

fn bounded_slot_count_f32(val: usize) -> f32 {
    match u16::try_from(val) {
        Ok(v) => f32::from(v),
        Err(err) => {
            tracing::debug!(%err, val, "slot count exceeded u16::MAX; clamping");
            f32::from(u16::MAX)
        }
    }
}

impl ResidencyManager {
    /// Returns `true` if `(layer, expert)` is currently resident in a GPU/host slot (`L83.A.7`).
    #[must_use]
    #[inline]
    pub fn is_resident(&self, layer: LayerIdx, expert: ExpertId) -> bool {
        self.get_resident_slot(layer, expert).is_some()
    }

    /// Number of unpinned, non-loading slots currently available for ephemeral streaming windows (`L83.A.7`).
    #[must_use]
    pub fn free_ephemeral_slots(&self) -> usize {
        let mut count = 0usize;
        for idx in 0..self.num_slots {
            let slot = SlotId::new(idx);
            if !self.is_slot_loading(slot) && !self.is_slot_pinned(slot) {
                count += 1;
            }
        }
        count
    }

    /// Bounded window width `W = min(free_ephemeral_slots, 16)` for `Class S` windowed LBA streaming (`L83.A.7`).
    #[must_use]
    #[inline]
    pub fn ephemeral_window_size(&self) -> usize {
        self.free_ephemeral_slots()
            .min(MAX_EPHEMERAL_PREFETCH_WINDOW)
    }

    /// Fraction of the slot pool under cold eviction pressure in `[0.0, 1.0]` (`L83.A.9`).
    ///
    /// Returns `0.0` when the pool is empty or in `Class R` (`num_slots >= total_model_experts`).
    /// In `Class S`, reflects the maximum of active slot occupancy `(resident + loading + pinned) / num_slots`
    /// and topological deficit `1.0 - (num_slots / total_model_experts)` once resident experts are populated.
    #[must_use]
    pub fn cold_slot_pressure(&self) -> f32 {
        if self.num_slots == 0
            || self.is_fully_resident()
            || (self.total_model_experts > 0 && self.num_slots >= self.total_model_experts)
        {
            return 0.0;
        }
        let occupied = self
            .resident_keys
            .len()
            .saturating_add(self.loading_keys.len())
            .max(self.pinned_keys.len())
            .min(self.num_slots);
        let num_slots_f32 = bounded_slot_count_f32(self.num_slots);
        let occupancy_ratio = bounded_slot_count_f32(occupied) / num_slots_f32;
        if self.total_model_experts > self.num_slots && occupied > 0 {
            let topo_pressure =
                1.0 - (num_slots_f32 / bounded_slot_count_f32(self.total_model_experts));
            occupancy_ratio.max(topo_pressure).clamp(0.0, 1.0)
        } else {
            occupancy_ratio.clamp(0.0, 1.0)
        }
    }

    /// Partition `active_experts` for `layer` into `(resident_buckets, missing_buckets)` (`L83.A.7`).
    #[must_use]
    pub fn partition_active_experts(
        &self,
        layer: LayerIdx,
        active_experts: &[ExpertId],
    ) -> (Vec<ExpertId>, Vec<ExpertId>) {
        let mut resident = Vec::with_capacity(active_experts.len());
        let mut missing = Vec::with_capacity(active_experts.len());
        for &expert in active_experts {
            if self.is_resident(layer, expert) {
                resident.push(expert);
            } else {
                missing.push(expert);
            }
        }
        (resident, missing)
    }

    /// Admit `(layer, expert)` into an unpinned slot (evicting an unpinned LRU slot if full) and mark it resident (`L83.A.7`).
    ///
    /// # Errors
    /// Returns [`StreamError::AllSlotsPinned`] if no unpinned slot is available.
    pub fn load(&mut self, layer: LayerIdx, expert: ExpertId) -> Result<SlotId> {
        if let Some(slot) = self.get_resident_slot(layer, expert) {
            self.touch_slot_public(slot);
            return Ok(slot);
        }
        if let Some(ticket) = self.loading_keys.get(&(layer, expert)).copied() {
            let slot = ticket.slot;
            self.complete_ticket(ticket);
            return Ok(slot);
        }
        let ticket_opt = self.request_single(layer, expert, crate::residency::Priority::High)?;
        if let Some(ticket) = ticket_opt {
            let slot = ticket.slot;
            self.complete_ticket(ticket);
            Ok(slot)
        } else if let Some(slot) = self.get_resident_slot(layer, expert) {
            Ok(slot)
        } else {
            Err(StreamError::AllSlotsPinned {
                slots: self.num_slots(),
            })
        }
    }

    /// Admit `(layer, expert)` into an unpinned slot and pin it for the active window (`L83.A.7`).
    ///
    /// # Errors
    /// Returns [`StreamError::AllSlotsPinned`] if all slots are currently pinned.
    pub fn admit_and_pin_ephemeral(&mut self, layer: LayerIdx, expert: ExpertId) -> Result<SlotId> {
        let slot = self.load(layer, expert)?;
        self.pin_single(layer, expert);
        Ok(slot)
    }

    /// 80th-percentile cumulative hit threshold for `layer` (at least `1` so single-hit prefill
    /// loads remain in the Probationary Segment under Segmented-LRU / `2Q` policy).
    #[must_use]
    pub fn layer_p80_hit_threshold(&self, layer: LayerIdx) -> u32 {
        let mut buf = [0u32; crate::residency_lut::MAX_EXPERTS_PER_LAYER];
        let mut count = 0usize;
        if let Some(row) = self.layer_expert_hits.get(layer.get())
            && !row.is_empty()
        {
            count = row.len().min(buf.len());
            if let (Some(dst), Some(src)) = (buf.get_mut(..count), row.get(..count)) {
                dst.copy_from_slice(src);
            }
        } else {
            for ((l, _), &h) in self.expert_hit_counts.iter() {
                if l == layer
                    && let Some(dst) = buf.get_mut(count)
                {
                    *dst = h;
                    count += 1;
                }
            }
        }
        if count == 0 {
            return 1;
        }
        if let Some(slice) = buf.get_mut(..count) {
            let p80_idx = (count * 4).div_euclid(5);
            let (_, nth, _) = slice.select_nth_unstable(p80_idx);
            return (*nth).max(1);
        }
        1
    }

    /// Returns `true` if `slot_idx` belongs to the Protected Segment (`2Q` Pareto Super-Expert
    /// Shield: cumulative hits `> layer_p80_hit_threshold(layer)`, capped at `50%` of `[start, end)`).
    #[must_use]
    pub fn is_slot_protected_2q(&self, slot_idx: usize, start: usize, end: usize) -> bool {
        let p80_by_layer = [0u32; MAX_P80_LAYER_CACHE];
        self.is_slot_protected_2q_with_p80(slot_idx, start, end, &p80_by_layer)
    }

    #[inline]
    fn slot_2q_rank_key_if_eligible(
        &self,
        slot_idx: usize,
        p80_by_layer: &[u32; MAX_P80_LAYER_CACHE],
    ) -> Option<(u32, u64, usize)> {
        let (layer, expert) = self.slot_occupants.get(slot_idx).copied().flatten()?;
        let hist = self.historical_hits(layer, expert);
        let slot_hits = self
            .slot_hit_counts
            .get(slot_idx)
            .map_or(hist, |&c| c.max(hist));
        let layer_thresh = p80_by_layer
            .get(layer.get())
            .copied()
            .filter(|&t| t > 0)
            .unwrap_or_else(|| self.layer_p80_hit_threshold(layer));
        if slot_hits <= layer_thresh {
            return None;
        }
        let score = self.slot_eviction_score(slot_idx);
        Some((slot_hits, score, usize::MAX - slot_idx))
    }

    fn compute_2q_protected_cutoff(
        &self,
        start: usize,
        end: usize,
        p80_by_layer: &[u32; MAX_P80_LAYER_CACHE],
    ) -> Option<(u32, u64, usize)> {
        let max_protected = end.saturating_sub(start) >> 1;
        if max_protected == 0 {
            return None;
        }
        if end.saturating_sub(start) <= MAX_STACK_2Q_CANDIDATES {
            let mut stack_keys = [(0u32, 0u64, 0usize); MAX_STACK_2Q_CANDIDATES];
            let mut eligible_len = 0usize;
            for j in start..end {
                if let Some(key) = self.slot_2q_rank_key_if_eligible(j, p80_by_layer)
                    && let Some(dst) = stack_keys.get_mut(eligible_len)
                {
                    *dst = key;
                    eligible_len += 1;
                }
            }
            if eligible_len <= max_protected {
                return Some((0, 0, 0));
            }
            let pivot = eligible_len - max_protected;
            if let Some(slice) = stack_keys.get_mut(..eligible_len) {
                let (_, nth, _) = slice.select_nth_unstable(pivot);
                return Some(*nth);
            }
            return Some((0, 0, 0));
        }

        let mut heap_keys = Vec::with_capacity(end.saturating_sub(start));
        for j in start..end {
            if let Some(key) = self.slot_2q_rank_key_if_eligible(j, p80_by_layer) {
                heap_keys.push(key);
            }
        }
        if heap_keys.len() <= max_protected {
            return Some((0, 0, 0));
        }
        let pivot = heap_keys.len() - max_protected;
        let (_, nth, _) = heap_keys.select_nth_unstable(pivot);
        Some(*nth)
    }

    pub(crate) fn is_slot_protected_2q_with_p80(
        &self,
        slot_idx: usize,
        start: usize,
        end: usize,
        p80_by_layer: &[u32; MAX_P80_LAYER_CACHE],
    ) -> bool {
        let max_protected = end.saturating_sub(start) >> 1;
        if max_protected == 0 {
            return false;
        }
        let Some(my_key) = self.slot_2q_rank_key_if_eligible(slot_idx, p80_by_layer) else {
            return false;
        };
        let mut higher = 0usize;
        for j in start..end {
            if j == slot_idx {
                continue;
            }
            if let Some(other_key) = self.slot_2q_rank_key_if_eligible(j, p80_by_layer)
                && other_key > my_key
            {
                higher += 1;
                if higher >= max_protected {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn coldest_slot_in_range(
        &self,
        start: usize,
        end: usize,
        skip_pinned: bool,
        skip_protected: bool,
        exclude_pinned_layer: Option<LayerIdx>,
    ) -> Option<(SlotId, u64)> {
        let mut p80_by_layer = [0u32; MAX_P80_LAYER_CACHE];
        let protected_cutoff = if skip_protected {
            for k in start..end {
                if let Some((lk, _)) = self.slot_occupants.get(k).copied().flatten()
                    && let Some(slot_p80) = p80_by_layer.get_mut(lk.get())
                    && *slot_p80 == 0
                {
                    *slot_p80 = self.layer_p80_hit_threshold(lk);
                }
            }
            self.compute_2q_protected_cutoff(start, end, &p80_by_layer)
        } else {
            None
        };
        let mut best: Option<(SlotId, u64)> = None;
        for i in start..end {
            if self.slot_loading.get(i).copied().unwrap_or(false) {
                continue;
            }
            if let Some(key) = self.slot_occupants.get(i).copied().flatten() {
                if skip_pinned && self.is_key_pinned(key.0, key.1) {
                    continue;
                }
                if !skip_pinned {
                    if self.is_pinned_by_other_session(key.0, key.1) {
                        continue;
                    }
                    if exclude_pinned_layer == Some(key.0) && self.is_key_pinned(key.0, key.1) {
                        continue;
                    }
                }
            }
            if let Some(cutoff) = protected_cutoff
                && let Some(key_2q) = self.slot_2q_rank_key_if_eligible(i, &p80_by_layer)
                && key_2q >= cutoff
            {
                continue;
            }
            let score = self.slot_eviction_score(i);
            let slot = SlotId::new(i);
            match best {
                None => best = Some((slot, score)),
                Some((_, best_score)) if score < best_score => best = Some((slot, score)),
                Some(_) => {}
            }
        }
        best
    }

    pub(crate) fn evict_in_range(
        &mut self,
        start: usize,
        end: usize,
        allow_pin_override: bool,
        active_layer: Option<LayerIdx>,
    ) -> Result<SlotId> {
        let end = end.min(self.num_slots);
        if let Some((slot, _)) = self.coldest_slot_in_range(start, end, true, true, active_layer) {
            self.remove_slot_occupant(slot);
            self.metrics.evictions += 1;
            return Ok(slot);
        }
        if let Some((slot, _)) = self.coldest_slot_in_range(start, end, true, false, active_layer) {
            self.remove_slot_occupant(slot);
            self.metrics.evictions += 1;
            return Ok(slot);
        }
        if allow_pin_override
            && let Some((slot, _)) = self
                .coldest_slot_in_range(start, end, false, false, active_layer)
                .or_else(|| self.coldest_slot_in_range(start, end, false, false, None))
        {
            self.remove_slot_occupant(slot);
            self.metrics.evictions += 1;
            self.metrics.pin_overrides += 1;
            return Ok(slot);
        }
        Err(StreamError::AllSlotsPinned {
            slots: end.saturating_sub(start),
        })
    }

    /// Number of currently free (unoccupied) slots in the residency pool.
    #[must_use]
    pub const fn free_count(&self) -> usize {
        self.num_slots.saturating_sub(
            self.resident_keys
                .len()
                .saturating_add(self.loading_keys.len()),
        )
    }

    /// Smart unloading / demotion under memory pressure: evicts up to `max_to_evict` cold,
    /// unpinned, non-loading resident experts whose hit count is `<= max_hit_count_threshold`.
    pub fn evict_cold_experts(
        &mut self,
        max_to_evict: usize,
        max_hit_count_threshold: u32,
    ) -> usize {
        if max_to_evict == 0 {
            return 0;
        }
        self.scratch_cold_candidates.clear();
        for i in 0..self.num_slots {
            if self.slot_loading.get(i).copied().unwrap_or(false) {
                continue;
            }
            if let Some(key) = self.slot_occupants.get(i).copied().flatten() {
                if self.is_key_pinned(key.0, key.1) {
                    continue;
                }
                let hits = match self.slot_hit_counts.get(i) {
                    Some(&h) => h,
                    None => 0,
                };
                if hits <= max_hit_count_threshold {
                    let score = self.slot_eviction_score(i);
                    self.scratch_cold_candidates.push((SlotId::new(i), score));
                }
            }
        }

        self.scratch_cold_candidates
            .sort_unstable_by_key(|&(_, score)| score);

        let mut evicted_count = 0usize;
        for idx in 0..self.scratch_cold_candidates.len().min(max_to_evict) {
            if let Some(&(slot, _)) = self.scratch_cold_candidates.get(idx) {
                self.remove_slot_occupant(slot);
                self.push_free_slot(slot);
                self.metrics.evictions += 1;
                evicted_count += 1;
            }
        }
        evicted_count
    }
}

/// LBA-addressed [`ExpertBundleRef`] carrying its physical file byte `offset` (`L83.A.7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowedBundleRef<'a> {
    /// Layer index.
    pub layer: LayerIdx,
    /// Expert identifier.
    pub expert: ExpertId,
    /// Monotonic 64-bit file byte offset in the backing safetensors archive (`bundle_ref.offset`).
    pub offset: u64,
    /// Zero-copy 9-slice expert bundle view.
    pub bundle: ExpertBundleRef<'a>,
}

impl<'a> std::ops::Deref for WindowedBundleRef<'a> {
    type Target = ExpertBundleRef<'a>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.bundle
    }
}

impl ExpertStore {
    /// Extract an [`WindowedBundleRef`] with its physical file byte `offset` (`bundle_ref.offset`, `L83.A.7`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if any required expert tensor is missing.
    pub fn bundle_with_offset(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
    ) -> Result<WindowedBundleRef<'_>> {
        let offset = self.bundle_offset_bytes_u64(layer, expert)?;
        let bundle = self.bundle(layer, expert)?;
        Ok(WindowedBundleRef {
            layer,
            expert,
            offset,
            bundle,
        })
    }

    /// Prefetch a bounded LBA-ordered window of `(layer, expert)` bundles (`W <= 16`), issuing OS page-cache
    /// readahead (`Advice::WillNeed`) and returning [`WindowedBundleRef`] handles sorted by ascending `offset` (`L83.A.7`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if any requested expert bundle cannot be resolved.
    pub fn prefetch_window(
        &self,
        window: &[(LayerIdx, ExpertId)],
    ) -> Result<Vec<WindowedBundleRef<'_>>> {
        let mut entries = Vec::with_capacity(window.len());
        for &(layer, expert) in window {
            self.advise_expert(layer, expert, flm_safetensors::Advice::WillNeed);
            entries.push(self.bundle_with_offset(layer, expert)?);
        }
        entries.sort_by_key(|entry| (entry.offset, entry.layer.get(), entry.expert.get()));
        Ok(entries)
    }
}
