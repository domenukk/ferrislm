//! Cross-layer LRU cache and residency policy manager.
//!
//! Manages GPU slot assignments for `(LayerIdx, ExpertId)` pairs, tracks LRU eviction
//! order, honors prerouter prediction pinning, and measures cache hit metrics.

use flm_common::{ExpertId, LayerIdx, SlotId};

use crate::{
    error::{Result, StreamError},
    residency_lut::{
        DenseExpertMap, DenseExpertSet, DeviceResidencyLut, clone_nested_copy_vecs,
        clone_session_pins, clone_tier2_warm_experts, copy_or_extend_vec,
    },
};
pub use crate::{
    residency_partition::LayerSlotPartition,
    residency_tickets::{
        Priority, SessionPinScope, StreamingMetrics, SubmitKind, Ticket, TicketId,
        next_global_ticket_id,
    },
    residency_window::{self, *},
};

/// Residency state of an expert in the slot pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Residency {
    /// Expert is currently resident in the designated GPU slot.
    Resident(SlotId),
    /// Expert is currently being loaded asynchronously under this ticket.
    Loading(TicketId),
    /// Expert is not currently resident or loading.
    Absent,
}

mod hot_sticky;
mod shared_sync;

pub use hot_sticky::{
    AsmSlotTableCache, DEFAULT_HOT_DECAY, DEFAULT_HOT_PIN_BONUS, DEFAULT_HOT_PREFILL_WINDOW,
    HotExpertConfig, HotExpertTracker, MAX_STICKY_SET_EXPERTS, StickyStageOutcome,
    should_use_unpartitioned_shared_cache,
};

/// Tick bonus granted per historical access hit in Frequency-Weighted LRU (LFU-LRU hybrid) eviction.
const FREQUENCY_TICK_BONUS: u64 = 16;

/// Sentinel slot ID representing an absent expert in a layer slot lookup table.
const ABSENT_SLOT_ID: SlotId = SlotId::new(usize::MAX);

/// Cross-layer Frequency-Weighted LRU (LFU-LRU hybrid) cache and residency policy manager.
#[derive(Debug, Default)]
pub struct ResidencyManager {
    pub(crate) num_slots: usize,
    pub(crate) base_num_slots: usize,
    pub(crate) slot_occupants: Vec<Option<(LayerIdx, ExpertId)>>,
    pub(crate) resident_keys: DenseExpertMap<SlotId>,
    pub(crate) loading_keys: DenseExpertMap<Ticket>,
    pub(crate) pinned_keys: DenseExpertSet,
    session_pins: std::collections::HashMap<u64, DenseExpertSet>,
    active_session_pin_id: u64,
    pub(crate) slot_last_used: Vec<u64>,
    pub(crate) slot_hit_counts: Vec<u32>,
    pub(crate) slot_loading: Vec<bool>,
    pub(crate) expert_hit_counts: DenseExpertMap<u32>,
    layer_expert_counts: Vec<usize>,
    layer_resident_counts: Vec<usize>,
    layer_slot_luts: Vec<Vec<SlotId>>,
    pub(crate) layer_expert_hits: Vec<Vec<u32>>,
    layer_expert_pinned: Vec<Vec<bool>>,
    device_lut: DeviceResidencyLut,
    pub(crate) layer_partitions: Vec<LayerSlotPartition>,
    pub(crate) total_model_experts: usize,
    pub(crate) current_tick: u64,
    next_ticket_id: u64,
    pub(crate) free_slots: Vec<SlotId>,
    pub(crate) slot_free_pos: Vec<usize>,
    pub(crate) scratch_cold_candidates: Vec<(SlotId, u64)>,
    pub(crate) sync_generation: u64,
    pub(crate) metrics: StreamingMetrics,
    pub(crate) tier2_warm_experts: std::collections::HashSet<(usize, u32)>,
    pub(crate) tier2_rss_file_budget_bytes: u64,
    pub(crate) tier2_bundle_bytes: usize,
    pub(crate) hot_tracker: HotExpertTracker,
    pub(crate) asm_cache: AsmSlotTableCache,
}

impl Clone for ResidencyManager {
    fn clone(&self) -> Self {
        Self {
            num_slots: self.num_slots,
            base_num_slots: self.base_num_slots,
            slot_occupants: self.slot_occupants.clone(),
            resident_keys: self.resident_keys.clone(),
            loading_keys: self.loading_keys.clone(),
            pinned_keys: self.pinned_keys.clone(),
            session_pins: self.session_pins.clone(),
            active_session_pin_id: self.active_session_pin_id,
            slot_last_used: self.slot_last_used.clone(),
            slot_hit_counts: self.slot_hit_counts.clone(),
            slot_loading: self.slot_loading.clone(),
            expert_hit_counts: self.expert_hit_counts.clone(),
            layer_expert_counts: self.layer_expert_counts.clone(),
            layer_resident_counts: self.layer_resident_counts.clone(),
            layer_slot_luts: self.layer_slot_luts.clone(),
            layer_expert_hits: self.layer_expert_hits.clone(),
            layer_expert_pinned: self.layer_expert_pinned.clone(),
            device_lut: self.device_lut.clone(),
            layer_partitions: self.layer_partitions.clone(),
            total_model_experts: self.total_model_experts,
            current_tick: self.current_tick,
            next_ticket_id: self.next_ticket_id,
            free_slots: self.free_slots.clone(),
            slot_free_pos: self.slot_free_pos.clone(),
            scratch_cold_candidates: self.scratch_cold_candidates.clone(),
            sync_generation: self.sync_generation,
            metrics: self.metrics.clone(),
            tier2_warm_experts: self.tier2_warm_experts.clone(),
            tier2_rss_file_budget_bytes: self.tier2_rss_file_budget_bytes,
            tier2_bundle_bytes: self.tier2_bundle_bytes,
            hot_tracker: self.hot_tracker.clone(),
            asm_cache: self.asm_cache.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.num_slots = source.num_slots;
        self.base_num_slots = source.base_num_slots;
        copy_or_extend_vec(&mut self.slot_occupants, &source.slot_occupants);
        self.resident_keys.clone_from(&source.resident_keys);
        self.loading_keys.clone_from(&source.loading_keys);
        self.pinned_keys.clone_from(&source.pinned_keys);
        clone_session_pins(&mut self.session_pins, &source.session_pins);
        self.active_session_pin_id = source.active_session_pin_id;
        copy_or_extend_vec(&mut self.slot_last_used, &source.slot_last_used);
        copy_or_extend_vec(&mut self.slot_hit_counts, &source.slot_hit_counts);
        copy_or_extend_vec(&mut self.slot_loading, &source.slot_loading);
        self.expert_hit_counts.clone_from(&source.expert_hit_counts);
        copy_or_extend_vec(&mut self.layer_expert_counts, &source.layer_expert_counts);
        copy_or_extend_vec(
            &mut self.layer_resident_counts,
            &source.layer_resident_counts,
        );
        clone_nested_copy_vecs(&mut self.layer_slot_luts, &source.layer_slot_luts);
        clone_nested_copy_vecs(&mut self.layer_expert_hits, &source.layer_expert_hits);
        clone_nested_copy_vecs(&mut self.layer_expert_pinned, &source.layer_expert_pinned);
        self.device_lut.clone_from(&source.device_lut);
        copy_or_extend_vec(&mut self.layer_partitions, &source.layer_partitions);
        self.total_model_experts = source.total_model_experts;
        self.current_tick = source.current_tick;
        self.next_ticket_id = source.next_ticket_id;
        copy_or_extend_vec(&mut self.free_slots, &source.free_slots);
        copy_or_extend_vec(&mut self.slot_free_pos, &source.slot_free_pos);
        copy_or_extend_vec(
            &mut self.scratch_cold_candidates,
            &source.scratch_cold_candidates,
        );
        self.sync_generation = source.sync_generation;
        self.metrics.clone_from(&source.metrics);
        clone_tier2_warm_experts(&mut self.tier2_warm_experts, &source.tier2_warm_experts);
        self.tier2_rss_file_budget_bytes = source.tier2_rss_file_budget_bytes;
        self.tier2_bundle_bytes = source.tier2_bundle_bytes;
        self.hot_tracker.clone_from(&source.hot_tracker);
        self.asm_cache.clone_from(&source.asm_cache);
    }
}

impl ResidencyManager {
    #[must_use]
    /// Residency manager API.
    pub fn new(num_slots: usize) -> Self {
        Self {
            num_slots,
            base_num_slots: num_slots,
            slot_occupants: vec![None; num_slots],
            slot_last_used: vec![0; num_slots],
            slot_hit_counts: vec![0; num_slots],
            slot_loading: vec![false; num_slots],
            next_ticket_id: 1,
            free_slots: (0..num_slots).rev().map(SlotId::new).collect(),
            slot_free_pos: (0..num_slots).rev().collect(),
            scratch_cold_candidates: Vec::with_capacity(num_slots),
            tier2_rss_file_budget_bytes: u64::MAX,
            tier2_bundle_bytes: crate::store::BUNDLE_BYTES,
            asm_cache: AsmSlotTableCache::new(0, num_slots),
            ..Self::default()
        }
    }

    #[must_use]
    /// Residency manager API.
    pub fn new_with_topology(num_slots: usize, layer_expert_counts: &[usize]) -> Self {
        let mut mgr = Self::new(num_slots);
        mgr.set_layer_topology(layer_expert_counts);
        mgr
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub const fn has_topology(&self) -> bool {
        !self.layer_slot_luts.is_empty()
    }

    /// Residency manager API.
    pub fn set_layer_topology(&mut self, layer_expert_counts: &[usize]) {
        self.layer_partitions.clear();
        self.layer_expert_counts = layer_expert_counts.to_vec();
        self.total_model_experts = layer_expert_counts.iter().sum();
        self.layer_resident_counts = vec![0; layer_expert_counts.len()];
        self.layer_slot_luts = layer_expert_counts
            .iter()
            .map(|&count| vec![ABSENT_SLOT_ID; count])
            .collect();
        self.layer_expert_hits = layer_expert_counts
            .iter()
            .map(|&count| vec![0u32; count])
            .collect();
        self.layer_expert_pinned = layer_expert_counts
            .iter()
            .map(|&count| vec![false; count])
            .collect();

        let max_experts: usize = match layer_expert_counts.iter().copied().max().as_ref() {
            Some(&val) => val,
            None => 0,
        };
        self.asm_cache = AsmSlotTableCache::new(layer_expert_counts.len(), self.num_slots);
        if self.hot_tracker.config().hot_per_layer > 0 {
            let cfg = self.hot_tracker.config();
            self.hot_tracker = HotExpertTracker::new(layer_expert_counts, cfg);
        }
        self.device_lut = DeviceResidencyLut::new(layer_expert_counts.len(), max_experts);
        self.resident_keys.ensure_topology(layer_expert_counts);
        self.loading_keys.ensure_topology(layer_expert_counts);
        self.expert_hit_counts.ensure_topology(layer_expert_counts);
        self.pinned_keys.ensure_layers(layer_expert_counts.len());
        for set in self.session_pins.values_mut() {
            set.ensure_layers(layer_expert_counts.len());
        }

        for ((layer, expert), &slot) in self.resident_keys.iter() {
            let l_idx = layer.get();
            let e_idx = expert.get();
            if let Some(lut) = self.layer_slot_luts.get_mut(l_idx)
                && let Some(entry) = lut.get_mut(e_idx)
            {
                if *entry == ABSENT_SLOT_ID
                    && let Some(count) = self.layer_resident_counts.get_mut(l_idx)
                {
                    *count += 1;
                }
                *entry = slot;
            }
            self.device_lut.admit(layer, expert, slot);
        }
        for ((layer, expert), &hits) in self.expert_hit_counts.iter() {
            if let Some(row) = self.layer_expert_hits.get_mut(layer.get())
                && let Some(entry) = row.get_mut(expert.get())
            {
                *entry = hits;
            }
        }
        for (layer, expert) in self.pinned_keys.iter() {
            if let Some(row) = self.layer_expert_pinned.get_mut(layer.get())
                && let Some(entry) = row.get_mut(expert.get())
            {
                *entry = true;
            }
        }
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub const fn device_lut(&self) -> &DeviceResidencyLut {
        &self.device_lut
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub const fn device_lut_mut(&mut self) -> &mut DeviceResidencyLut {
        &mut self.device_lut
    }

    /// Residency manager API.
    pub fn evict_expert(&mut self, layer: LayerIdx, expert: ExpertId) -> bool {
        let key = (layer, expert);
        let Some(slot_id) = self.resident_keys.remove(&key) else {
            self.clear_layer_lut_entry(layer, expert);
            return false;
        };
        if let Some(occ) = self.slot_occupants.get_mut(slot_id.get()) {
            *occ = None;
        }
        self.asm_cache.bump_slot_epoch(slot_id);
        self.clear_layer_lut_entry(layer, expert);
        self.push_free_slot(slot_id);
        true
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub fn free_slots(&self) -> &[SlotId] {
        &self.free_slots
    }

    /// Residency manager API.
    ///
    /// # Errors
    /// Returns [`StreamError`] if partition planning fails.
    pub fn set_layer_partitions(&mut self, max_window_slots: usize) -> Result<()> {
        self.layer_partitions = crate::residency_partition::plan_layer_partitions(
            self.num_slots,
            &self.layer_expert_counts,
            max_window_slots,
        )?;
        Ok(())
    }

    #[inline]
    /// Residency manager API.
    pub fn clear_layer_partitions(&mut self) {
        self.layer_partitions.clear();
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub fn layer_partition(&self, layer: LayerIdx) -> Option<LayerSlotPartition> {
        self.layer_partitions
            .get(layer.get())
            .copied()
            .filter(|partition| !partition.is_empty())
    }

    #[must_use]
    /// Residency manager API.
    pub const fn num_slots(&self) -> usize {
        self.num_slots
    }

    #[must_use]
    /// Residency manager API.
    pub const fn num_resident(&self) -> usize {
        self.resident_keys.len()
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub fn layer_resident_count(&self, layer_idx: usize) -> usize {
        match self.layer_resident_counts.get(layer_idx) {
            Some(&val) => val,
            None => 0,
        }
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub fn is_layer_fully_resident(&self, layer_idx: usize) -> bool {
        self.device_lut.record_cpu_layer_residency_query();
        let Some(&expected) = self.layer_expert_counts.get(layer_idx) else {
            return false;
        };
        let resident = self.layer_resident_count(layer_idx);
        expected > 0 && resident >= expected
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub const fn is_fully_resident(&self) -> bool {
        self.total_model_experts > 0
            && self.resident_keys.len() >= self.total_model_experts
            && self.device_lut.resident_count() >= self.total_model_experts
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub fn layer_slot_lut(&self, layer_idx: usize) -> Option<&[SlotId]> {
        self.is_layer_fully_resident(layer_idx)
            .then(|| self.layer_slot_luts.get(layer_idx).map(Vec::as_slice))
            .flatten()
    }

    #[must_use]
    /// Residency manager API.
    pub const fn metrics(&self) -> &StreamingMetrics {
        &self.metrics
    }

    /// Residency manager API.
    pub const fn metrics_mut(&mut self) -> &mut StreamingMetrics {
        &mut self.metrics
    }

    /// Residency manager API.
    pub fn reset_metrics(&mut self) {
        self.metrics = StreamingMetrics::default();
    }

    #[inline]
    /// Residency manager API.
    pub fn lookup(&mut self, layer: LayerIdx, expert: ExpertId) -> Residency {
        if let Some(slot) = self.get_resident_slot(layer, expert) {
            self.touch_slot(slot);
            self.metrics.cache_hits += 1;
            Residency::Resident(slot)
        } else if !self.loading_keys.is_empty()
            && let Some(ticket) = self.loading_keys.get(&(layer, expert))
        {
            Residency::Loading(ticket.id)
        } else {
            self.metrics.cache_misses += 1;
            Residency::Absent
        }
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub fn peek(&self, layer: LayerIdx, expert: ExpertId) -> Residency {
        if let Some(slot) = self.get_resident_slot(layer, expert) {
            Residency::Resident(slot)
        } else if !self.loading_keys.is_empty()
            && let Some(ticket) = self.loading_keys.get(&(layer, expert))
        {
            Residency::Loading(ticket.id)
        } else {
            Residency::Absent
        }
    }

    /// Returns the in-flight loading [`Ticket`] for `(layer, expert)`, if currently [`Residency::Loading`].
    #[must_use]
    #[inline]
    pub fn loading_ticket(&self, layer: LayerIdx, expert: ExpertId) -> Option<Ticket> {
        if self.loading_keys.is_empty() {
            return None;
        }
        self.loading_keys.get(&(layer, expert)).copied()
    }

    #[inline]
    /// Residency manager API.
    pub const fn set_active_session_pin_id(&mut self, session_id: u64) {
        self.active_session_pin_id = session_id;
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub const fn active_session_pin_id(&self) -> u64 {
        self.active_session_pin_id
    }

    #[inline]
    fn is_pinned_by_any_session(&self, layer: LayerIdx, expert: ExpertId) -> bool {
        self.session_pins
            .values()
            .any(|set| set.contains(&(layer, expert)))
    }

    #[inline]
    pub(crate) fn is_pinned_by_other_session(&self, layer: LayerIdx, expert: ExpertId) -> bool {
        self.session_pins
            .iter()
            .any(|(&sid, set)| sid != self.active_session_pin_id && set.contains(&(layer, expert)))
    }

    #[inline]
    fn sync_global_pin(&mut self, layer: LayerIdx, expert: ExpertId, pinned: bool) {
        if let Some(row) = self.layer_expert_pinned.get_mut(layer.get())
            && let Some(entry) = row.get_mut(expert.get())
        {
            *entry = pinned;
        }
        if pinned {
            self.pinned_keys.insert((layer, expert));
        } else {
            self.pinned_keys.remove(&(layer, expert));
        }
    }

    #[inline]
    fn set_pinned_entry(&mut self, layer: LayerIdx, expert: ExpertId, pinned: bool) {
        if self.active_session_pin_id != 0 {
            if pinned {
                let num_layers = self.layer_expert_counts.len();
                let set = self
                    .session_pins
                    .entry(self.active_session_pin_id)
                    .or_default();
                set.ensure_layers(num_layers);
                set.insert((layer, expert));
                self.sync_global_pin(layer, expert, true);
            } else {
                if let Some(set) = self.session_pins.get_mut(&self.active_session_pin_id) {
                    set.remove(&(layer, expert));
                }
                let still_pinned = self.is_pinned_by_any_session(layer, expert);
                self.sync_global_pin(layer, expert, still_pinned);
            }
            return;
        }
        if !pinned && self.is_pinned_by_any_session(layer, expert) {
            return;
        }
        self.sync_global_pin(layer, expert, pinned);
    }

    #[inline]
    /// Residency manager API.
    pub fn pin_for_session(
        &mut self,
        session_id: impl SessionPinScope,
        layer: LayerIdx,
        expert: ExpertId,
    ) {
        let key = session_id.into_session_pin_key();
        let num_layers = self.layer_expert_counts.len();
        let set = self.session_pins.entry(key).or_default();
        set.ensure_layers(num_layers);
        set.insert((layer, expert));
        self.sync_global_pin(layer, expert, true);
    }

    #[inline]
    /// Residency manager API.
    pub fn unpin_for_session(
        &mut self,
        session_id: impl SessionPinScope,
        layer: LayerIdx,
        expert: ExpertId,
    ) {
        let key = session_id.into_session_pin_key();
        if let Some(set) = self.session_pins.get_mut(&key) {
            set.remove(&(layer, expert));
        }
        let still_pinned = self.is_pinned_by_any_session(layer, expert);
        self.sync_global_pin(layer, expert, still_pinned);
    }

    /// Residency manager API.
    pub fn clear_pins_for_session(&mut self, session_id: impl SessionPinScope) {
        let key = session_id.into_session_pin_key();
        let Some(removed) = self.session_pins.remove(&key) else {
            return;
        };
        for (layer, expert) in removed.iter() {
            if !self.is_pinned_by_any_session(layer, expert) {
                self.sync_global_pin(layer, expert, false);
            }
        }
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub fn is_pinned_by_session(
        &self,
        session_id: impl SessionPinScope,
        layer: LayerIdx,
        expert: ExpertId,
    ) -> bool {
        let key = session_id.into_session_pin_key();
        self.session_pins
            .get(&key)
            .is_some_and(|set| set.contains(&(layer, expert)))
    }

    #[inline]
    pub(crate) fn is_key_pinned(&self, layer: LayerIdx, expert: ExpertId) -> bool {
        if self.pinned_keys.is_empty() {
            return false;
        }
        if let Some(row) = self.layer_expert_pinned.get(layer.get())
            && let Some(&pinned) = row.get(expert.get())
        {
            return pinned;
        }
        self.pinned_keys.contains(&(layer, expert))
    }

    #[inline]
    /// Residency manager API.
    pub fn pin_single(&mut self, layer: LayerIdx, expert: ExpertId) {
        self.set_pinned_entry(layer, expert, true);
    }

    /// Residency manager API.
    pub fn pin(&mut self, keys: &[(LayerIdx, ExpertId)]) {
        for &(layer, expert) in keys {
            self.set_pinned_entry(layer, expert, true);
        }
    }

    #[inline]
    /// Residency manager API.
    pub fn pin_layer_experts(&mut self, layer: LayerIdx, experts: &[ExpertId]) {
        for &expert in experts {
            self.set_pinned_entry(layer, expert, true);
        }
    }

    #[inline]
    /// Residency manager API.
    pub fn unpin_single(&mut self, layer: LayerIdx, expert: ExpertId) {
        self.set_pinned_entry(layer, expert, false);
    }

    /// Residency manager API.
    pub fn unpin(&mut self, keys: &[(LayerIdx, ExpertId)]) {
        for &(layer, expert) in keys {
            self.set_pinned_entry(layer, expert, false);
        }
    }

    #[inline]
    /// Residency manager API.
    pub fn unpin_layer_experts(&mut self, layer: LayerIdx, experts: &[ExpertId]) {
        for &expert in experts {
            self.set_pinned_entry(layer, expert, false);
        }
    }

    /// Residency manager API.
    pub fn clear_pins(&mut self) {
        if self.active_session_pin_id != 0 {
            self.clear_pins_for_session(self.active_session_pin_id);
            return;
        }
        for (layer, expert) in self.pinned_keys.iter() {
            if !self.is_pinned_by_any_session(layer, expert)
                && let Some(row) = self.layer_expert_pinned.get_mut(layer.get())
                && let Some(entry) = row.get_mut(expert.get())
            {
                *entry = false;
            }
        }
        self.pinned_keys.clear();
        for set in self.session_pins.values() {
            for (layer, expert) in set.iter() {
                self.pinned_keys.insert((layer, expert));
            }
        }
    }

    #[must_use]
    /// Residency manager API.
    pub fn is_pinned(&self, layer: LayerIdx, expert: ExpertId) -> bool {
        self.is_key_pinned(layer, expert)
    }

    #[must_use]
    /// Residency manager API.
    pub const fn num_pinned(&self) -> usize {
        self.pinned_keys.len()
    }

    #[must_use]
    /// Count of pinned experts belonging to `layer`.
    pub fn layer_pinned_count(&self, layer: LayerIdx) -> usize {
        self.pinned_keys.iter().filter(|&(l, _)| l == layer).count()
    }

    #[inline]
    /// Residency manager API.
    pub fn touch_slot_public(&mut self, slot: SlotId) {
        self.touch_slot(slot);
    }

    #[inline]
    fn touch_slot(&mut self, slot: SlotId) {
        let idx = slot.get();
        if idx >= self.num_slots {
            return;
        }
        self.current_tick += 1;
        if let Some(tick) = self.slot_last_used.get_mut(idx) {
            *tick = self.current_tick;
        }
        if let Some(hits) = self.slot_hit_counts.get_mut(idx) {
            *hits = hits.saturating_add(1);
        }
        if let Some(Some((layer, expert))) = self.slot_occupants.get(idx).copied() {
            if let Some(row) = self.layer_expert_hits.get_mut(layer.get())
                && let Some(entry) = row.get_mut(expert.get())
            {
                *entry = entry.saturating_add(1);
            } else {
                let prev = match self.expert_hit_counts.get(&(layer, expert)) {
                    Some(&c) => c,
                    None => 0,
                };
                let next = prev.saturating_add(1);
                self.expert_hit_counts.insert((layer, expert), next);
            }
        }
    }

    #[inline]
    pub(crate) fn historical_hits(&self, layer: LayerIdx, expert: ExpertId) -> u32 {
        if let Some(row) = self.layer_expert_hits.get(layer.get())
            && let Some(&hits) = row.get(expert.get())
        {
            return hits;
        }
        match self.expert_hit_counts.get(&(layer, expert)) {
            Some(&val) => val,
            None => 0,
        }
    }

    #[inline]
    pub(crate) fn slot_eviction_score(&self, slot_idx: usize) -> u64 {
        let last_tick = match self.slot_last_used.get(slot_idx) {
            Some(&val) => val,
            None => 0,
        };
        let hits = match self.slot_hit_counts.get(slot_idx) {
            Some(&val) => val,
            None => 0,
        };
        let freq_bonus = u64::from(hits.saturating_sub(1)).saturating_mul(FREQUENCY_TICK_BONUS);
        let hot_bonus = self
            .slot_occupants
            .get(slot_idx)
            .copied()
            .flatten()
            .map_or(0u64, |(layer, expert)| {
                self.hot_tracker.bonus_ticks(layer, expert)
            });
        last_tick
            .saturating_add(freq_bonus)
            .saturating_add(hot_bonus)
    }

    #[inline]
    pub(crate) fn set_layer_lut_entry(&mut self, layer: LayerIdx, expert: ExpertId, slot: SlotId) {
        self.asm_cache.ensure_slots(self.num_slots);
        self.asm_cache.bump_slot_epoch(slot);
        let l_idx = layer.get();
        let e_idx = expert.get();
        if let Some(lut) = self.layer_slot_luts.get_mut(l_idx)
            && let Some(entry) = lut.get_mut(e_idx)
        {
            if *entry == ABSENT_SLOT_ID
                && let Some(count) = self.layer_resident_counts.get_mut(l_idx)
            {
                *count += 1;
            }
            *entry = slot;
        }
        self.device_lut.admit(layer, expert, slot);
    }

    #[inline]
    pub(crate) fn clear_layer_lut_entry(&mut self, layer: LayerIdx, expert: ExpertId) {
        let l_idx = layer.get();
        let e_idx = expert.get();
        if let Some(lut) = self.layer_slot_luts.get_mut(l_idx)
            && let Some(entry) = lut.get_mut(e_idx)
            && *entry != ABSENT_SLOT_ID
        {
            *entry = ABSENT_SLOT_ID;
            if let Some(count) = self.layer_resident_counts.get_mut(l_idx) {
                *count = count.saturating_sub(1);
            }
        }
        self.device_lut.evict(layer, expert);
    }

    /// Residency manager API.
    ///
    /// # Errors
    /// Returns [`StreamError`] if eviction fails or all slots are pinned.
    pub fn evict(&mut self) -> Result<SlotId> {
        self.evict_in_range(0, self.num_slots, true, None)
    }

    #[inline]
    pub(crate) fn ensure_free_slot_index(&mut self) {
        if self.slot_free_pos.len() != self.num_slots {
            self.slot_free_pos.clear();
            self.slot_free_pos.resize(self.num_slots, usize::MAX);
            for (pos, &s) in self.free_slots.iter().enumerate() {
                if let Some(entry) = self.slot_free_pos.get_mut(s.get()) {
                    *entry = pos;
                }
            }
        }
    }

    #[inline]
    pub(crate) fn rebuild_free_slot_index(&mut self) {
        self.slot_free_pos.clear();
        self.ensure_free_slot_index();
    }

    #[inline]
    pub(crate) fn push_free_slot(&mut self, slot: SlotId) {
        self.ensure_free_slot_index();
        let idx = slot.get();
        if idx >= self.num_slots {
            return;
        }
        if let Some(&pos) = self.slot_free_pos.get(idx)
            && self.free_slots.get(pos) == Some(&slot)
        {
            return;
        }
        let pos = self.free_slots.len();
        self.free_slots.push(slot);
        if let Some(entry) = self.slot_free_pos.get_mut(idx) {
            *entry = pos;
        }
    }

    #[inline]
    fn pop_free_slot(&mut self) -> Option<SlotId> {
        self.ensure_free_slot_index();
        let slot = self.free_slots.pop()?;
        if let Some(entry) = self.slot_free_pos.get_mut(slot.get()) {
            *entry = usize::MAX;
        }
        Some(slot)
    }

    #[inline]
    fn remove_free_slot(&mut self, slot: SlotId) -> bool {
        self.ensure_free_slot_index();
        let idx = slot.get();
        let Some(&pos) = self.slot_free_pos.get(idx) else {
            return false;
        };
        if self.free_slots.get(pos) != Some(&slot) {
            return false;
        }
        if let Some(entry) = self.slot_free_pos.get_mut(idx) {
            *entry = usize::MAX;
        }
        let swapped = self.free_slots.swap_remove(pos);
        if pos < self.free_slots.len()
            && let Some(swapped_entry) = self.slot_free_pos.get_mut(swapped.get())
        {
            *swapped_entry = pos;
        }
        true
    }

    pub(crate) fn remove_slot_occupant(&mut self, slot: SlotId) {
        let idx = slot.get();
        if idx >= self.slot_occupants.len() {
            return;
        }
        if let Some(slot_opt) = self.slot_occupants.get_mut(idx)
            && let Some(old_key) = slot_opt.take()
        {
            self.resident_keys.remove(&old_key);
            self.clear_layer_lut_entry(old_key.0, old_key.1);
            self.record_tier2_demotion(old_key.0, old_key.1);
        }
        if let Some(hits) = self.slot_hit_counts.get_mut(idx) {
            *hits = 0;
        }
        self.asm_cache.bump_slot_epoch(slot);
    }

    fn acquire_slot_for(&mut self, layer: LayerIdx, allow_pin_override: bool) -> Result<SlotId> {
        let Some(partition) = self.layer_partition(layer) else {
            return match self.pop_free_slot() {
                Some(free_slot) => Ok(free_slot),
                None => self.evict_in_range(0, self.num_slots, allow_pin_override, Some(layer)),
            };
        };

        let start = partition.base().get();
        let end = partition.end();
        if end > self.num_slots {
            return Err(StreamError::IoTask(format!(
                "layer {} partition [{start}, {end}) exceeds the {}-slot pool",
                layer.get(),
                self.num_slots
            )));
        }

        for idx in start..end {
            let (Some(occupant), Some(&loading)) =
                (self.slot_occupants.get(idx), self.slot_loading.get(idx))
            else {
                return Err(StreamError::InvalidSlot {
                    slot: SlotId::new(idx),
                    capacity: self.num_slots,
                });
            };
            if occupant.is_none() && !loading {
                return Ok(SlotId::new(idx));
            }
        }

        self.evict_in_range(start, end, allow_pin_override, Some(layer))
    }

    /// Residency manager API.
    ///
    /// # Errors
    /// Returns [`StreamError`] if slot allocation or ticket generation fails.
    pub fn request_single(
        &mut self,
        layer: LayerIdx,
        expert: ExpertId,
        priority: Priority,
    ) -> Result<Option<Ticket>> {
        if let Some(slot) = self.get_resident_slot(layer, expert) {
            self.touch_slot(slot);
            return Ok(None);
        }
        let key = (layer, expert);
        if !self.loading_keys.is_empty() && self.loading_keys.contains_key(&key) {
            return Ok(None);
        }
        let slot = self.acquire_slot_for(layer, priority == Priority::High)?;
        let ticket_id = next_global_ticket_id();
        self.next_ticket_id = ticket_id.saturating_add(1);
        match priority {
            Priority::High => {
                self.metrics.demand_tickets_submitted =
                    self.metrics.demand_tickets_submitted.saturating_add(1);
            }
            Priority::Normal => {
                self.metrics.prefetch_tickets_submitted =
                    self.metrics.prefetch_tickets_submitted.saturating_add(1);
            }
        }
        let ticket = Ticket {
            id: TicketId::new(ticket_id),
            layer,
            expert,
            slot,
            priority,
            timeline_signal: 0,
        };
        if let Some(loading_flag) = self.slot_loading.get_mut(slot.get()) {
            *loading_flag = true;
        }
        self.loading_keys.insert(key, ticket);
        Ok(Some(ticket))
    }

    /// Residency manager API.
    ///
    /// # Errors
    /// Returns [`StreamError`] if any single slot request fails.
    pub fn request_into(
        &mut self,
        keys: &[(LayerIdx, ExpertId)],
        priority: Priority,
        out_tickets: &mut Vec<Ticket>,
    ) -> Result<()> {
        let start_len = out_tickets.len();
        for &(layer, expert) in keys {
            match self.request_single(layer, expert, priority) {
                Ok(Some(ticket)) => out_tickets.push(ticket),
                Ok(None) => {}
                Err(err) => {
                    for idx in start_len..out_tickets.len() {
                        if let Some(&ticket) = out_tickets.get(idx) {
                            self.cancel_ticket(ticket);
                        }
                    }
                    out_tickets.truncate(start_len);
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// Residency manager API.
    ///
    /// # Errors
    /// Returns [`StreamError`] if slot allocation fails.
    pub fn request(
        &mut self,
        keys: &[(LayerIdx, ExpertId)],
        priority: Priority,
    ) -> Result<Vec<Ticket>> {
        let mut new_tickets = Vec::with_capacity(keys.len());
        self.request_into(keys, priority, &mut new_tickets)?;
        Ok(new_tickets)
    }

    /// Residency manager API.
    pub fn complete_ticket(&mut self, ticket: Ticket) {
        let key = (ticket.layer, ticket.expert);
        if self.loading_keys.remove(&key).is_some() {
            let idx = ticket.slot.get();
            if idx >= self.num_slots {
                tracing::error!(
                    slot = idx,
                    num_slots = self.num_slots,
                    "Out-of-bounds slot in complete_ticket"
                );
                return;
            }
            if let Some(loading_flag) = self.slot_loading.get_mut(idx) {
                *loading_flag = false;
            }
            self.mark_resident(ticket.layer, ticket.expert, ticket.slot);
        }
    }

    #[must_use]
    #[inline]
    /// Residency manager API.
    pub fn get_resident_slot(&self, layer: LayerIdx, expert: ExpertId) -> Option<SlotId> {
        if let Some(lut) = self.layer_slot_luts.get(layer.get())
            && let Some(&slot) = lut.get(expert.get())
        {
            return (slot != ABSENT_SLOT_ID).then_some(slot);
        }
        self.resident_keys.get(&(layer, expert)).copied()
    }

    /// Residency manager API.
    pub fn mark_resident(&mut self, layer: LayerIdx, expert: ExpertId, slot: SlotId) {
        let idx = slot.get();
        if idx >= self.num_slots {
            return;
        }
        let key = (layer, expert);
        if let Some(slot_opt) = self.slot_occupants.get_mut(idx)
            && let Some(old_key) = slot_opt.replace(key)
            && old_key != key
        {
            self.resident_keys.remove(&old_key);
            self.clear_layer_lut_entry(old_key.0, old_key.1);
            self.record_tier2_demotion(old_key.0, old_key.1);
        }
        match u32::try_from(expert.get()) {
            Ok(exp_u32) => {
                self.tier2_warm_experts.remove(&(layer.get(), exp_u32));
            }
            Err(err) => {
                tracing::debug!(error = %err, "expert index exceeded u32::MAX");
            }
        }
        let hist_hits = self.historical_hits(layer, expert);
        if let Some(hits) = self.slot_hit_counts.get_mut(idx) {
            *hits = hist_hits;
        }
        self.resident_keys.insert(key, slot);
        self.set_layer_lut_entry(layer, expert, slot);
        self.touch_slot(slot);
        self.remove_free_slot(slot);
        self.sync_generation = self.sync_generation.wrapping_add(1).max(1);
    }

    #[must_use]
    /// Monotonic cross-session synchronization generation counter.
    pub const fn sync_generation(&self) -> u64 {
        self.sync_generation
    }

    /// Advance this manager's cross-session synchronization generation past `prev`.
    pub fn advance_sync_generation_past(&mut self, prev: u64) {
        self.sync_generation = prev.wrapping_add(1).max(1);
    }

    #[must_use]
    /// Residency manager API.
    pub const fn submitted_tickets_count(&self, kind: SubmitKind) -> u64 {
        self.metrics.submitted_tickets(kind)
    }

    /// Residency manager API.
    ///
    /// # Errors
    /// Returns [`StreamError`] if batch reservation fails.
    pub fn submit_speculative_bundles<
        L: crate::types::IntoLayerIdx + Copy,
        E: crate::types::IntoExpertId + Copy,
        B: AsRef<[E]>,
    >(
        &mut self,
        bundles: &[(L, B)],
    ) -> Result<Vec<Ticket>> {
        let mut keys = Vec::new();
        for &(layer_item, ref experts) in bundles {
            let layer = layer_item.into_layer_idx();
            for &e in experts.as_ref() {
                keys.push((layer, e.into_expert_id()));
            }
        }
        self.request(&keys, Priority::Normal)
    }

    #[must_use]
    /// Residency manager API.
    pub const fn is_physically_contiguous(&self) -> bool {
        true
    }

    /// Residency manager API.
    ///
    /// # Errors
    /// Returns [`StreamError`] if slot reservation fails.
    pub fn request_coalesced_multi_session_experts(
        &mut self,
        session_requests: &[Vec<(LayerIdx, ExpertId)>],
        priority: Priority,
    ) -> Result<Vec<Ticket>> {
        let mut union_keys: Vec<(LayerIdx, ExpertId)> = Vec::new();
        for reqs in session_requests {
            for &key in reqs {
                if !union_keys.contains(&key) {
                    union_keys.push(key);
                }
            }
        }
        self.request(&union_keys, priority)
    }

    /// Dynamically resize admitted `SlotPool` capacity and Tier-2 `RssFile` budget to match `new_budget` without model reload (`L115.E.2`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if shrinking fails because all candidate slots are pinned.
    pub fn resize_pool_to_budget(
        &mut self,
        new_budget: &flm_common::policy::MemoryBudget,
    ) -> Result<usize> {
        let bundle_bytes = match u64::try_from(self.tier2_bundle_bytes.max(1)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        };
        let slots_u64 = new_budget.expert_cache.max_bytes().div_euclid(bundle_bytes);
        let raw_slots = match usize::try_from(slots_u64) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(error = %err, "slots_u64 exceeds usize; clamping to MAX_SLOTS");
                crate::MAX_SLOTS
            }
        };
        let target_slots = raw_slots.max(flm_common::policy::MIN_SLOTS);
        self.base_num_slots = target_slots;
        self.tier2_rss_file_budget_bytes = new_budget
            .usable_pool_bytes
            .saturating_sub(new_budget.expert_cache.max_bytes());
        self.resize_admitted_slots(target_slots)
    }
}
