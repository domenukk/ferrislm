//! Multi-session 3-way slot and pin reconciliation for engine-wide shared [`ResidencyManager`].

use flm_common::{ExpertId, LayerIdx, SlotId};

use super::{ABSENT_SLOT_ID, ResidencyManager};
use crate::residency_lut::{DenseExpertMap, DenseExpertSet, copy_or_extend_vec};

impl ResidencyManager {
    #[inline]
    pub(crate) fn is_pinned_by_other_session_id(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        session_pin_id: u64,
    ) -> bool {
        self.session_pins
            .iter()
            .any(|(&sid, set)| sid != session_pin_id && set.contains(&(layer, expert)))
    }

    /// Returns `true` when `self` holds slot, loading, or session-pin mutations that differ from
    /// `(base_occupants, base_loading)` and `shared`.
    #[must_use]
    pub fn has_unsynced_local_changes(
        &self,
        base_occupants: &[Option<(LayerIdx, ExpertId)>],
        base_loading: &[bool],
        shared: &Self,
        session_pin_id: u64,
    ) -> bool {
        if self.slot_occupants.as_slice() != base_occupants
            || self.slot_loading.as_slice() != base_loading
        {
            return true;
        }
        if session_pin_id != 0 {
            let local_pins = self.session_pins.get(&session_pin_id);
            let shared_pins = shared.session_pins.get(&session_pin_id);
            match (local_pins, shared_pins) {
                (None, None) => false,
                (Some(s), None) | (None, Some(s)) => !s.is_empty(),
                (Some(a), Some(b)) => a != b,
            }
        } else {
            false
        }
    }

    fn rebuild_derived_indexes_after_merge(
        &mut self,
        extra_unscoped_pins: Option<&DenseExpertSet>,
    ) {
        self.resident_keys.clear();
        self.layer_resident_counts.fill(0);
        for lut in &mut self.layer_slot_luts {
            lut.fill(ABSENT_SLOT_ID);
        }

        let mut seen_keys = DenseExpertSet::new();
        seen_keys.ensure_layers(self.layer_expert_counts.len());
        for idx in 0..self.num_slots {
            let is_loading = self.slot_loading.get(idx).is_some_and(|&flag| flag);
            if is_loading {
                if let Some(occ) = self.slot_occupants.get_mut(idx) {
                    *occ = None;
                }
                continue;
            }
            if let Some((layer, expert)) = self.slot_occupants.get(idx).copied().flatten() {
                let key = (layer, expert);
                if seen_keys.contains(&key) {
                    if let Some(occ) = self.slot_occupants.get_mut(idx) {
                        *occ = None;
                    }
                    continue;
                }
                seen_keys.insert(key);
                let slot = SlotId::new(idx);
                self.resident_keys.insert(key, slot);
                if let Some(lut) = self.layer_slot_luts.get_mut(layer.get())
                    && let Some(entry) = lut.get_mut(expert.get())
                {
                    *entry = slot;
                    if let Some(cnt) = self.layer_resident_counts.get_mut(layer.get()) {
                        *cnt += 1;
                    }
                }
            }
        }

        for (l_idx, lut) in self.layer_slot_luts.iter().enumerate() {
            let layer = LayerIdx::new(l_idx);
            for (e_idx, &slot) in lut.iter().enumerate() {
                let expert = ExpertId::new(e_idx);
                if slot == ABSENT_SLOT_ID {
                    if self.device_lut.get_slot(layer, expert).is_some() {
                        self.device_lut.evict(layer, expert);
                    }
                } else if self.device_lut.get_slot(layer, expert) != Some(slot) {
                    self.device_lut.admit(layer, expert, slot);
                }
            }
        }
        if self.layer_slot_luts.is_empty() {
            for ((layer, expert), &slot) in self.resident_keys.iter() {
                if self.device_lut.get_slot(layer, expert) != Some(slot) {
                    self.device_lut.admit(layer, expert, slot);
                }
            }
        }

        self.free_slots.clear();
        for idx in (0..self.num_slots).rev() {
            let occupied = self.slot_occupants.get(idx).copied().flatten().is_some();
            let loading = self.slot_loading.get(idx).is_some_and(|&flag| flag);
            if !occupied && !loading {
                self.free_slots.push(SlotId::new(idx));
            }
        }
        self.rebuild_free_slot_index();

        for row in &mut self.layer_expert_pinned {
            row.fill(false);
        }
        self.pinned_keys.clear();
        self.pinned_keys
            .ensure_layers(self.layer_expert_counts.len());
        for set in self.session_pins.values() {
            for (layer, expert) in set.iter() {
                self.pinned_keys.insert((layer, expert));
                if let Some(row) = self.layer_expert_pinned.get_mut(layer.get())
                    && let Some(entry) = row.get_mut(expert.get())
                {
                    *entry = true;
                }
            }
        }
        if let Some(extra) = extra_unscoped_pins {
            for (layer, expert) in extra.iter() {
                self.pinned_keys.insert((layer, expert));
                if let Some(row) = self.layer_expert_pinned.get_mut(layer.get())
                    && let Some(entry) = row.get_mut(expert.get())
                {
                    *entry = true;
                }
            }
        }
    }

    /// Reconcile local session mutations (`self`) with the engine-wide `shared` [`ResidencyManager`]
    /// using 3-way per-slot and per-session-pin merging so concurrent sessions never clobber one
    /// another's active pins or newly loaded resident slots.
    pub fn reconcile_with_shared(
        &mut self,
        shared: &mut Self,
        base_occupants: &mut Vec<Option<(LayerIdx, ExpertId)>>,
        base_loading: &mut Vec<bool>,
        last_synced_gen: &mut u64,
        session_pin_id: u64,
    ) {
        if !self.layer_expert_counts.is_empty()
            && shared.layer_expert_counts != self.layer_expert_counts
        {
            shared.set_layer_topology(&self.layer_expert_counts);
        } else if self.layer_expert_counts.is_empty() && !shared.layer_expert_counts.is_empty() {
            self.set_layer_topology(&shared.layer_expert_counts);
        }

        if self.num_slots != shared.num_slots {
            if *last_synced_gen != 0 && base_occupants.len() != self.num_slots {
                shared.num_slots = self.num_slots;
                shared.base_num_slots = self.base_num_slots;
                shared.slot_occupants.resize(self.num_slots, None);
                shared.slot_last_used.resize(self.num_slots, 0);
                shared.slot_hit_counts.resize(self.num_slots, 0);
                shared.slot_loading.resize(self.num_slots, false);
                copy_or_extend_vec(&mut shared.layer_partitions, &self.layer_partitions);
            } else {
                self.num_slots = shared.num_slots;
                self.base_num_slots = shared.base_num_slots;
                self.slot_occupants.resize(shared.num_slots, None);
                self.slot_last_used.resize(shared.num_slots, 0);
                self.slot_hit_counts.resize(shared.num_slots, 0);
                self.slot_loading.resize(shared.num_slots, false);
                copy_or_extend_vec(&mut self.layer_partitions, &shared.layer_partitions);
            }
        }
        if self
            .layer_partitions
            .iter()
            .any(|p| p.end() > self.num_slots)
        {
            self.layer_partitions.clear();
        }
        if shared
            .layer_partitions
            .iter()
            .any(|p| p.end() > shared.num_slots)
        {
            shared.layer_partitions.clear();
        }
        let shared_advanced = *last_synced_gen != 0 && shared.sync_generation != *last_synced_gen;
        if !self.layer_partitions.is_empty() && shared.layer_partitions != self.layer_partitions {
            if shared_advanced && shared.layer_partitions.is_empty() {
                self.layer_partitions.clear();
            } else {
                copy_or_extend_vec(&mut shared.layer_partitions, &self.layer_partitions);
            }
        }

        if session_pin_id != 0 {
            if let Some(local_set) = self.session_pins.get(&session_pin_id)
                && !local_set.is_empty()
            {
                shared
                    .session_pins
                    .insert(session_pin_id, local_set.clone());
            } else {
                shared.session_pins.remove(&session_pin_id);
            }
        }

        let n = shared.num_slots;
        for idx in 0..n {
            let local_occ = self.slot_occupants.get(idx).copied().flatten();
            let local_load = self.slot_loading.get(idx).is_some_and(|&flag| flag);
            let base_occ = base_occupants.get(idx).copied().flatten();
            let base_load = base_loading.get(idx).is_some_and(|&flag| flag);
            let local_changed = if *last_synced_gen == 0 {
                local_occ.is_some() || local_load
            } else {
                local_occ != base_occ || local_load != base_load
            };
            let shared_occ = shared.slot_occupants.get(idx).copied().flatten();
            let shared_load = shared.slot_loading.get(idx).is_some_and(|&flag| flag);
            let pinned_by_other = shared_occ
                .is_some_and(|(l, e)| shared.is_pinned_by_other_session_id(l, e, session_pin_id));

            let local_completed_shared_load = base_load
                && shared_load
                && !local_load
                && local_occ.is_some_and(|key| {
                    shared
                        .loading_keys
                        .get(&key)
                        .is_some_and(|t| t.slot.get() == idx)
                });
            let apply_local = if shared_advanced {
                local_changed && !pinned_by_other && (!shared_load || local_completed_shared_load)
            } else {
                (*last_synced_gen != 0 || local_changed) && !pinned_by_other
            };

            if apply_local {
                if let Some(dst) = shared.slot_occupants.get_mut(idx) {
                    *dst = local_occ;
                }
                if let Some(dst) = shared.slot_loading.get_mut(idx) {
                    *dst = local_load;
                }
                let lu = match self.slot_last_used.get(idx) {
                    Some(&v) => v,
                    None => 0,
                };
                if let Some(dst) = shared.slot_last_used.get_mut(idx) {
                    *dst = (*dst).max(lu);
                }
                let hc = match self.slot_hit_counts.get(idx) {
                    Some(&v) => v,
                    None => 0,
                };
                if let Some(dst) = shared.slot_hit_counts.get_mut(idx) {
                    *dst = if local_occ == shared_occ {
                        (*dst).max(hc)
                    } else {
                        hc
                    };
                }
            } else if local_occ.is_some() && local_occ == shared_occ {
                let lu = match self.slot_last_used.get(idx) {
                    Some(&v) => v,
                    None => 0,
                };
                if let Some(dst) = shared.slot_last_used.get_mut(idx) {
                    *dst = (*dst).max(lu);
                }
                let hc = match self.slot_hit_counts.get(idx) {
                    Some(&v) => v,
                    None => 0,
                };
                if let Some(dst) = shared.slot_hit_counts.get_mut(idx) {
                    *dst = (*dst).max(hc);
                }
            }
        }

        self.reconcile_loading_and_hit_counters(shared);

        shared.current_tick = shared.current_tick.max(self.current_tick);
        shared.next_ticket_id = shared.next_ticket_id.max(self.next_ticket_id);
        shared.tier2_rss_file_budget_bytes = self.tier2_rss_file_budget_bytes;
        shared.tier2_bundle_bytes = self.tier2_bundle_bytes;
        if !shared_advanced {
            shared.metrics.clone_from(&self.metrics);
        }

        let unscoped = (session_pin_id == 0).then_some(&self.pinned_keys);
        shared.rebuild_derived_indexes_after_merge(unscoped);
        shared.sync_generation = shared.sync_generation.wrapping_add(1).max(1);
        shared.set_active_session_pin_id(0);

        let local_metrics = self.metrics.clone();
        self.clone_from(shared);
        self.metrics = local_metrics;
        self.set_active_session_pin_id(session_pin_id);
        copy_or_extend_vec(base_occupants, &shared.slot_occupants);
        copy_or_extend_vec(base_loading, &shared.slot_loading);
        *last_synced_gen = shared.sync_generation;
    }

    fn reconcile_loading_and_hit_counters(&self, shared: &mut Self) {
        let mut resident_in_slots = DenseExpertSet::new();
        resident_in_slots.ensure_layers(shared.layer_expert_counts.len());
        for idx in 0..shared.num_slots {
            if !shared.slot_loading.get(idx).is_some_and(|&flag| flag)
                && let Some(key) = shared.slot_occupants.get(idx).copied().flatten()
            {
                resident_in_slots.insert(key);
            }
        }

        let mut merged_loading = DenseExpertMap::new();
        merged_loading.ensure_topology(&shared.layer_expert_counts);
        for (key, &ticket) in shared.loading_keys.iter() {
            if !resident_in_slots.contains(&key)
                && shared
                    .slot_loading
                    .get(ticket.slot.get())
                    .is_some_and(|&flag| flag)
            {
                merged_loading.insert(key, ticket);
            }
        }
        for (key, &ticket) in self.loading_keys.iter() {
            if !resident_in_slots.contains(&key)
                && shared
                    .slot_loading
                    .get(ticket.slot.get())
                    .is_some_and(|&flag| flag)
            {
                merged_loading.insert(key, ticket);
            }
        }
        for idx in 0..shared.num_slots {
            if shared.slot_loading.get(idx).is_some_and(|&flag| flag) {
                let has_ticket = merged_loading.iter().any(|(_, t)| t.slot.get() == idx);
                if !has_ticket && let Some(flag) = shared.slot_loading.get_mut(idx) {
                    *flag = false;
                }
            }
        }
        shared.loading_keys = merged_loading;

        for (l_idx, local_row) in self.layer_expert_hits.iter().enumerate() {
            if let Some(shared_row) = shared.layer_expert_hits.get_mut(l_idx) {
                for (dst, &src) in shared_row.iter_mut().zip(local_row.iter()) {
                    *dst = (*dst).max(src);
                }
            }
        }
        for (key, &hits) in self.expert_hit_counts.iter() {
            let prev = match shared.expert_hit_counts.get(&key) {
                Some(&v) => v,
                None => 0,
            };
            if hits > prev {
                shared.expert_hit_counts.insert(key, hits);
            }
        }
    }

    /// Merge a completed/yielded session's resident slots into `shared` without clobbering other
    /// sessions' pins or newly loaded resident slots.
    pub fn merge_session_into_shared(&self, shared: &mut Self) {
        let mut temp = self.clone();
        let mut empty_occ = Vec::new();
        let mut empty_load = Vec::new();
        let mut zero_gen = 0_u64;
        temp.reconcile_with_shared(
            shared,
            &mut empty_occ,
            &mut empty_load,
            &mut zero_gen,
            self.active_session_pin_id,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::residency::Priority;

    const INITIAL_SLOTS: usize = 32;
    const SHRUNK_SLOTS: usize = 16;
    const WINDOW_SLOTS: usize = 16;
    const EXPERTS_PER_LAYER: usize = 16;
    const SESSION_PIN_ID: u64 = 42;

    #[test]
    fn reconcile_after_shared_shrink_clears_stale_layer_partitions() {
        let topology = [0usize, EXPERTS_PER_LAYER, EXPERTS_PER_LAYER];
        let mut shared = ResidencyManager::new_with_topology(INITIAL_SLOTS, &topology);
        shared
            .set_layer_partitions(WINDOW_SLOTS)
            .expect("initial layer partitions");
        assert!(
            shared
                .layer_partition(LayerIdx::new(2))
                .is_some_and(|p| p.end() == INITIAL_SLOTS),
            "layer 2 partition should initially reach slot {INITIAL_SLOTS}"
        );

        let mut local = shared.clone();
        let mut base_occ = Vec::new();
        let mut base_load = Vec::new();
        let mut last_gen = 0_u64;
        local.reconcile_with_shared(
            &mut shared,
            &mut base_occ,
            &mut base_load,
            &mut last_gen,
            SESSION_PIN_ID,
        );
        assert_eq!(base_occ.len(), INITIAL_SLOTS);
        assert!(local.layer_partition(LayerIdx::new(2)).is_some());

        // Simulate `EnginePressureFastPath` shrinking `shared` via `shrink_to` while `local` still
        // carries its pre-shrink `num_slots` and `layer_partitions`.
        let admitted = shared.shrink_to(SHRUNK_SLOTS).expect("shrink shared");
        assert_eq!(admitted, SHRUNK_SLOTS);
        assert_eq!(shared.layer_partition(LayerIdx::new(2)), None);

        local.reconcile_with_shared(
            &mut shared,
            &mut base_occ,
            &mut base_load,
            &mut last_gen,
            SESSION_PIN_ID,
        );
        assert_eq!(local.num_slots(), SHRUNK_SLOTS);
        assert_eq!(shared.num_slots(), SHRUNK_SLOTS);
        assert_eq!(
            shared.layer_partition(LayerIdx::new(2)),
            None,
            "reconcile_with_shared must not copy stale out-of-bounds partitions onto shared"
        );
        assert_eq!(
            local.layer_partition(LayerIdx::new(2)),
            None,
            "local stale partitions must be cleared after shared shrink"
        );

        // Requesting an expert in layer 2 (previously partitioned into slots 16..32) must allocate
        // an in-bounds slot `< SHRUNK_SLOTS`.
        let ticket = local
            .request_single(LayerIdx::new(2), ExpertId::new(3), Priority::High)
            .expect("request_single after shrink")
            .expect("cold expert ticket");
        assert!(
            ticket.slot.get() < SHRUNK_SLOTS,
            "allocated slot {} must be < shrunk ceiling {SHRUNK_SLOTS}",
            ticket.slot.get()
        );
    }

    #[test]
    fn reconcile_after_local_shrink_propagates_cleared_partitions_to_shared() {
        let topology = [0usize, EXPERTS_PER_LAYER, EXPERTS_PER_LAYER];
        let mut shared = ResidencyManager::new_with_topology(INITIAL_SLOTS, &topology);
        shared
            .set_layer_partitions(WINDOW_SLOTS)
            .expect("initial layer partitions");

        let mut local = shared.clone();
        let mut base_occ = Vec::new();
        let mut base_load = Vec::new();
        let mut last_gen = 0_u64;
        local.reconcile_with_shared(
            &mut shared,
            &mut base_occ,
            &mut base_load,
            &mut last_gen,
            SESSION_PIN_ID,
        );

        local.shrink_to(SHRUNK_SLOTS).expect("shrink local");
        assert_eq!(local.layer_partition(LayerIdx::new(2)), None);

        local.reconcile_with_shared(
            &mut shared,
            &mut base_occ,
            &mut base_load,
            &mut last_gen,
            SESSION_PIN_ID,
        );
        assert_eq!(shared.num_slots(), SHRUNK_SLOTS);
        assert_eq!(shared.layer_partition(LayerIdx::new(2)), None);
        assert_eq!(local.layer_partition(LayerIdx::new(2)), None);
    }
}
