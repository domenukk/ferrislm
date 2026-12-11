//! Dynamic capacity resizing and OS page cache eviction for [`ResidencyManager`].

use flm_common::SlotId;

use crate::{error::Result, residency::ResidencyManager, tuning::MIN_SLOTS};

impl ResidencyManager {
    /// Dynamically expand admitted slot capacity up to `new_num_slots`.
    ///
    /// Newly added slots are immediately available on the free list.
    /// Does nothing if `new_num_slots <= self.num_slots`.
    pub fn expand_capacity(&mut self, new_num_slots: usize) {
        if new_num_slots <= self.num_slots {
            return;
        }
        self.slot_occupants.resize(new_num_slots, None);
        self.slot_last_used.resize(new_num_slots, 0);
        self.slot_hit_counts.resize(new_num_slots, 0);
        self.slot_loading.resize(new_num_slots, false);
        for slot_idx in (self.num_slots..new_num_slots).rev() {
            self.free_slots.push(SlotId::new(slot_idx));
        }
        self.num_slots = new_num_slots;
        self.rebuild_free_slot_index();
    }

    #[inline]
    pub(crate) fn is_slot_loading(&self, slot: SlotId) -> bool {
        if self
            .slot_loading
            .get(slot.get())
            .is_some_and(|&loading| loading)
        {
            return true;
        }
        !self.loading_keys.is_empty() && self.loading_keys.iter().any(|(_, t)| t.slot == slot)
    }

    #[inline]
    pub(crate) fn is_slot_pinned(&self, slot: SlotId) -> bool {
        if let Some(Some(key)) = self.slot_occupants.get(slot.get()) {
            self.is_key_pinned(key.0, key.1)
        } else {
            false
        }
    }

    pub(crate) fn migrate_slot(&mut self, from: SlotId, to: SlotId) {
        let from_idx = from.get();
        let to_idx = to.get();
        if self.is_slot_loading(from) {
            tracing::warn!(
                from = from_idx,
                to = to_idx,
                "Refusing to migrate actively loading slot; callers must drain in-flight tickets before shrinking"
            );
            return;
        }
        if let Some(Some(key)) = self.slot_occupants.get(from_idx).copied() {
            self.resident_keys.insert(key, to);
            self.set_layer_lut_entry(key.0, key.1, to);
            if let Some(t_slot) = self.slot_occupants.get_mut(to_idx) {
                *t_slot = Some(key);
            }
            if let Some(f_slot) = self.slot_occupants.get_mut(from_idx) {
                *f_slot = None;
            }
            if let (Some(f_tick), Some(t_tick)) = (
                self.slot_last_used.get(from_idx).copied(),
                self.slot_last_used.get_mut(to_idx),
            ) {
                *t_tick = f_tick;
            }
            if let (Some(f_hits), Some(t_hits)) = (
                self.slot_hit_counts.get(from_idx).copied(),
                self.slot_hit_counts.get_mut(to_idx),
            ) {
                *t_hits = f_hits;
            }
            if let Some(f_hits) = self.slot_hit_counts.get_mut(from_idx) {
                *f_hits = 0;
            }
        }
    }

    fn finalize_truncated_capacity(&mut self, old_num_slots: usize, new_num_slots: usize) {
        if new_num_slots >= old_num_slots {
            return;
        }
        self.free_slots.retain(|&s| s.get() < new_num_slots);
        self.slot_occupants.truncate(new_num_slots);
        self.slot_last_used.truncate(new_num_slots);
        self.slot_hit_counts.truncate(new_num_slots);
        self.slot_loading.truncate(new_num_slots);
        self.layer_partitions.clear();
        self.num_slots = new_num_slots;
        self.rebuild_free_slot_index();
        self.sync_generation = self.sync_generation.wrapping_add(1).max(1);
    }

    /// Dynamically shrink admitted slot capacity down to `target_slots` under live memory pressure (`L24.11`, `L75.G.2`).
    ///
    /// Never drops below `MIN_SLOTS`, never evicts pinned slots, and never migrates or truncates `Loading` slots.
    ///
    /// # Errors
    /// Returns `StreamError` if slot eviction or cache mutation fails.
    pub fn shrink_to(&mut self, target_slots: usize) -> Result<usize> {
        self.shrink_to_internal(target_slots, None)
    }

    /// Dynamically shrink admitted slot capacity down to `target_slots` while synchronizing migrated
    /// slots and the admitted slot ceiling on the backing [`crate::SlotPool`] (`L75.G.2`).
    ///
    /// # Errors
    /// Returns `StreamError` if slot migration or eviction fails.
    pub fn shrink_to_with_pool(
        &mut self,
        target_slots: usize,
        pool: &dyn crate::slots::SlotPool,
    ) -> Result<usize> {
        let cap = self.shrink_to_internal(target_slots, Some(pool))?;
        pool.set_admitted(cap);
        Ok(cap)
    }

    fn shrink_to_internal(
        &mut self,
        target_slots: usize,
        pool: Option<&dyn crate::slots::SlotPool>,
    ) -> Result<usize> {
        let effective_target = target_slots.max(MIN_SLOTS);
        if effective_target >= self.num_slots {
            return Ok(self.num_slots);
        }

        let old_num_slots = self.num_slots;
        let mut scratch_slot_bytes = Vec::new();
        let mut current_capacity = self.num_slots;
        let mut migration_err: Option<crate::StreamError> = None;

        while current_capacity > effective_target {
            let candidate_slot = SlotId::new(current_capacity - 1);

            if self.is_slot_loading(candidate_slot) {
                tracing::warn!(
                    slot = candidate_slot.get(),
                    current_capacity,
                    effective_target,
                    "Refusing to migrate or truncate actively loading slot during shrink_to; callers must drain in-flight tickets before shrinking"
                );
                break;
            }

            if self.is_slot_pinned(candidate_slot) {
                if let Some(free_pos) = self
                    .free_slots
                    .iter()
                    .position(|&s| s.get() < effective_target)
                {
                    let Some(&target_slot) = self.free_slots.get(free_pos) else {
                        break;
                    };
                    if let Some(p) = pool {
                        if scratch_slot_bytes.is_empty() {
                            scratch_slot_bytes.resize(p.slot_bytes(), 0u8);
                        }
                        if let Err(err) = p
                            .read_slot(candidate_slot, &mut scratch_slot_bytes)
                            .and_then(|()| p.write_slot(target_slot, &scratch_slot_bytes))
                        {
                            migration_err = Some(err);
                            break;
                        }
                    }
                    self.free_slots.swap_remove(free_pos);
                    self.migrate_slot(candidate_slot, target_slot);
                    current_capacity -= 1;
                } else if let Some(evict_slot) = (0..effective_target)
                    .map(SlotId::new)
                    .filter(|&s| !self.is_slot_loading(s) && !self.is_slot_pinned(s))
                    .min_by_key(|&s| self.slot_eviction_score(s.get()))
                {
                    if let Some(p) = pool {
                        if scratch_slot_bytes.is_empty() {
                            scratch_slot_bytes.resize(p.slot_bytes(), 0u8);
                        }
                        if let Err(err) = p.read_slot(candidate_slot, &mut scratch_slot_bytes) {
                            migration_err = Some(err);
                            break;
                        }
                    }
                    self.remove_slot_occupant(evict_slot);
                    self.metrics.evictions += 1;
                    if let Some(p) = pool
                        && let Err(err) = p.write_slot(evict_slot, &scratch_slot_bytes)
                    {
                        self.free_slots.push(evict_slot);
                        migration_err = Some(err);
                        break;
                    }
                    self.migrate_slot(candidate_slot, evict_slot);
                    current_capacity -= 1;
                } else {
                    break;
                }
            } else {
                if let Some(pos) = self.free_slots.iter().position(|&s| s == candidate_slot) {
                    self.free_slots.swap_remove(pos);
                } else {
                    self.remove_slot_occupant(candidate_slot);
                    self.metrics.evictions += 1;
                }
                current_capacity -= 1;
            }
        }

        self.finalize_truncated_capacity(old_num_slots, current_capacity);
        if let Some(err) = migration_err {
            return Err(err);
        }
        Ok(self.num_slots)
    }

    /// Baseline (unshrunk) slot capacity of the backing [`crate::SlotPool`] (`L75.G.2`).
    #[must_use]
    pub const fn base_num_slots(&self) -> usize {
        self.base_num_slots
    }

    /// Restore admitted slot capacity up to `target_slots` (clamped to [`Self::base_num_slots`]) after memory pressure subsides (`L75.G.2`).
    ///
    /// # Errors
    /// Returns `StreamError` if capacity restoration fails.
    pub fn restore_to(&mut self, target_slots: usize) -> Result<usize> {
        let capped_target = target_slots.min(self.base_num_slots).max(self.num_slots);
        if capped_target <= self.num_slots {
            return Ok(self.num_slots);
        }
        let old_num_slots = self.num_slots;
        self.slot_occupants.resize(capped_target, None);
        self.slot_last_used.resize(capped_target, 0);
        self.slot_hit_counts.resize(capped_target, 0);
        self.slot_loading.resize(capped_target, false);
        for slot_idx in (old_num_slots..capped_target).rev() {
            self.free_slots.push(SlotId::new(slot_idx));
        }
        self.num_slots = capped_target;
        self.rebuild_free_slot_index();
        self.sync_generation = self.sync_generation.wrapping_add(1).max(1);
        Ok(self.num_slots)
    }

    /// Restore admitted slot capacity back to [`Self::base_num_slots`] (`L75.G.2`).
    ///
    /// # Errors
    /// Returns `StreamError` if capacity restoration fails.
    pub fn restore_base_slot_pool_cap(&mut self) -> Result<usize> {
        self.restore_to(self.base_num_slots)
    }

    /// Resize admitted slot capacity to `target_slots` (`1..=self.base_num_slots`) for superpage donation/reclaim (`L103.H.1`).
    ///
    /// # Errors
    /// Returns [`crate::StreamError`] if eviction or migration fails.
    pub fn resize_admitted_slots(&mut self, target_slots: usize) -> Result<usize> {
        let clamped_target = target_slots.clamp(1, self.base_num_slots.max(1));
        if clamped_target > self.num_slots {
            return self.restore_to(clamped_target);
        }
        if clamped_target == self.num_slots {
            return Ok(self.num_slots);
        }
        let old_num_slots = self.num_slots;
        let mut current_capacity = self.num_slots;
        let mut pinned_err: Option<crate::StreamError> = None;
        while current_capacity > clamped_target {
            let tail_idx = current_capacity - 1;
            let tail_slot = SlotId::new(tail_idx);
            if self.is_slot_loading(tail_slot) {
                tracing::warn!(
                    slot = tail_idx,
                    current_capacity,
                    clamped_target,
                    "Refusing to migrate or truncate actively loading slot during resize_admitted_slots"
                );
                break;
            }
            if self.is_slot_pinned(tail_slot) {
                if let Some(free_pos) = self
                    .free_slots
                    .iter()
                    .position(|&s| s.get() < clamped_target)
                {
                    let dst_slot = self.free_slots.swap_remove(free_pos);
                    self.migrate_slot(tail_slot, dst_slot);
                } else if let Some(victim_slot) = (0..clamped_target)
                    .map(SlotId::new)
                    .filter(|&s| !self.is_slot_loading(s) && !self.is_slot_pinned(s))
                    .min_by_key(|&s| self.slot_eviction_score(s.get()))
                {
                    self.remove_slot_occupant(victim_slot);
                    self.metrics.evictions += 1;
                    self.migrate_slot(tail_slot, victim_slot);
                } else {
                    pinned_err = Some(crate::StreamError::AllSlotsPinned {
                        slots: current_capacity,
                    });
                    break;
                }
            } else if let Some(pos) = self.free_slots.iter().position(|&s| s == tail_slot) {
                self.free_slots.swap_remove(pos);
            } else {
                self.remove_slot_occupant(tail_slot);
                self.metrics.evictions += 1;
            }
            current_capacity -= 1;
        }
        self.finalize_truncated_capacity(old_num_slots, current_capacity);
        if let Some(err) = pinned_err {
            return Err(err);
        }
        Ok(self.num_slots)
    }

    /// Number of currently in-flight loading tickets tracked by this residency manager.
    #[must_use]
    pub const fn loading_count(&self) -> usize {
        self.loading_keys.len()
    }

    /// Synchronize the Tier-2 positional-read RAM bundle cache telemetry snapshot from `io_pool` (`L185.C`).
    pub fn sync_pread_cache_stats(&mut self, io_pool: Option<&crate::io::IoPool>) {
        self.metrics.pread_bundle_cache = io_pool.and_then(|pool| {
            let (hits, misses, resident_entries) = pool.pread_cache_stats()?;
            let max_entries = pool.pread_cache_max_entries()?;
            Some(crate::io::PreadBundleCacheStats {
                hits,
                misses,
                resident_entries,
                max_entries,
                slot_bytes: pool.slot_pool().slot_bytes(),
            })
        });
    }

    /// Return the latest Tier-2 positional-read RAM bundle cache telemetry snapshot, if active (`L185.C`).
    #[must_use]
    pub const fn pread_cache_stats(&self) -> Option<crate::io::PreadBundleCacheStats> {
        self.metrics.pread_bundle_cache
    }

    /// Wait on `io_pool` for a specific slice of in-flight loading `tickets` and mark each
    /// completed ticket resident (or cancel individual failed/evicted tickets, or all tickets
    /// when `io_pool` is `None`) so no slot remains stuck in `Residency::Loading`.
    pub fn finish_or_cancel_loading_subset(
        &mut self,
        tickets: &[crate::residency::Ticket],
        io_pool: Option<&crate::io::IoPool>,
    ) {
        if tickets.is_empty() {
            self.sync_pread_cache_stats(io_pool);
            return;
        }
        if let Some(pool) = io_pool {
            match pool.wait_tickets(tickets) {
                Ok((wait_nanos, bytes)) => {
                    self.metrics.io_wait_nanos =
                        self.metrics.io_wait_nanos.saturating_add(wait_nanos);
                    self.metrics.bytes_loaded = self.metrics.bytes_loaded.saturating_add(bytes);
                    for &ticket in tickets {
                        self.complete_ticket(ticket);
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        count = tickets.len(),
                        "Batch wait on in-flight loading tickets failed; resolving tickets individually"
                    );
                    for &ticket in tickets {
                        match pool.wait_tickets(core::slice::from_ref(&ticket)) {
                            Ok((wait_nanos, bytes)) => {
                                self.metrics.io_wait_nanos =
                                    self.metrics.io_wait_nanos.saturating_add(wait_nanos);
                                self.metrics.bytes_loaded =
                                    self.metrics.bytes_loaded.saturating_add(bytes);
                                self.complete_ticket(ticket);
                            }
                            Err(single_err) => {
                                tracing::warn!(
                                    ticket_id = ticket.id.get(),
                                    layer = ticket.layer.get(),
                                    expert = ticket.expert.get(),
                                    error = %single_err,
                                    "Cancelling failed or evicted in-flight loading ticket"
                                );
                                self.cancel_ticket(ticket);
                            }
                        }
                    }
                }
            }
            self.sync_pread_cache_stats(Some(pool));
        } else {
            for &ticket in tickets {
                self.cancel_ticket(ticket);
            }
            self.sync_pread_cache_stats(None);
        }
    }

    /// Wait on `io_pool` for any in-flight `loading_keys` tickets and mark them resident (or cancel
    /// them on error or if `io_pool` is `None`) so no slot remains orphaned in `Residency::Loading`
    /// across session drops or resets.
    pub fn finish_or_cancel_loading_tickets(&mut self, io_pool: Option<&crate::io::IoPool>) {
        if self.loading_keys.is_empty() {
            self.sync_pread_cache_stats(io_pool);
            return;
        }
        let mut tickets = Vec::with_capacity(self.loading_keys.len());
        for (_, &ticket) in self.loading_keys.iter() {
            tickets.push(ticket);
        }
        self.finish_or_cancel_loading_subset(&tickets, io_pool);
    }

    /// Cancel a pending loading ticket and return its slot to the free list.
    pub fn cancel_ticket(&mut self, ticket: crate::residency::Ticket) {
        let key = (ticket.layer, ticket.expert);
        self.resident_keys.remove(&key);
        self.clear_layer_lut_entry(ticket.layer, ticket.expert);
        let idx = ticket.slot.get();
        if let Some(loading_flag) = self.slot_loading.get_mut(idx) {
            *loading_flag = false;
        }
        if let Some(slot_opt) = self.slot_occupants.get_mut(idx)
            && *slot_opt == Some(key)
        {
            *slot_opt = None;
        }
        if self.loading_keys.remove(&key).is_some() && idx < self.num_slots {
            self.push_free_slot(ticket.slot);
        }
    }

    /// Invalidate slot residency and return slot to free pool upon I/O or worker failure.
    pub fn invalidate_slot(&mut self, slot: SlotId) {
        self.remove_slot_occupant(slot);
        if let Some(loading_flag) = self.slot_loading.get_mut(slot.get()) {
            *loading_flag = false;
        }
        if slot.get() < self.num_slots {
            self.push_free_slot(slot);
        }
    }

    /// Invalidate all resident slot mappings that are not pinned (`docs/design/gpu_and_streaming.md` §7.9 invariant 4).
    pub fn invalidate_non_pinned(&mut self) {
        for slot_idx in 0..self.num_slots {
            let is_unpinned_resident = self
                .slot_occupants
                .get(slot_idx)
                .and_then(|opt| opt.as_ref())
                .is_some_and(|(layer, expert)| !self.is_pinned(*layer, *expert));
            if is_unpinned_resident {
                self.invalidate_slot(SlotId::new(slot_idx));
            }
        }
        let pinned = &self.pinned_keys;
        self.loading_keys.retain(|key, _| pinned.contains(key));
    }
}

#[cfg(test)]
mod tests {
    use flm_common::{ExpertId, LayerIdx};

    use super::*;
    use crate::Priority;

    #[test]
    fn test_shrink_restore_allocate_does_not_hand_out_occupied_slots() {
        let mut mgr = ResidencyManager::new(24);
        let l0 = LayerIdx::new(0);

        // Pin experts in slots 22 and 23 so shrink_to(16) migrates them into slots < 16,
        // mutating `free_slots` via `swap_remove`.
        mgr.mark_resident(l0, ExpertId::new(100), SlotId::new(22));
        mgr.mark_resident(l0, ExpertId::new(101), SlotId::new(23));
        mgr.pin(&[(l0, ExpertId::new(100)), (l0, ExpertId::new(101))]);

        let shrunk = mgr.shrink_to(16).expect("shrink_to(16)");
        assert_eq!(shrunk, 16);

        let restored = mgr.restore_to(24).expect("restore_to(24)");
        assert_eq!(restored, 24);

        // Now mark one of the newly restored slots resident via `mark_resident`
        // (which calls `remove_free_slot` using `slot_free_pos`), and then allocate
        // all remaining slots via `request_single`.
        let slot_a = mgr
            .get_resident_slot(l0, ExpertId::new(100))
            .expect("e100 resident");
        let slot_b = mgr
            .get_resident_slot(l0, ExpertId::new(101))
            .expect("e101 resident");
        mgr.mark_resident(l0, ExpertId::new(102), SlotId::new(20));
        mgr.pin_single(l0, ExpertId::new(102));

        let mut allocated_slots = vec![slot_a, slot_b, SlotId::new(20)];
        for e in 0..21 {
            let ticket = mgr
                .request_single(l0, ExpertId::new(e), Priority::High)
                .expect("request_single")
                .expect("ticket");
            assert!(
                !allocated_slots.contains(&ticket.slot),
                "allocated slot {:?} collided with occupied slot in {:?}",
                ticket.slot,
                allocated_slots
            );
            allocated_slots.push(ticket.slot);
            mgr.complete_ticket(ticket);
            mgr.pin_single(l0, ExpertId::new(e));
        }
        assert_eq!(allocated_slots.len(), 24);
    }

    #[test]
    fn test_shrink_to_with_pool_refuses_to_migrate_actively_loading_high_slot() {
        const TOTAL_SLOTS: usize = 24;
        const TARGET_SLOTS: usize = 16;
        const SLOT_BYTES: usize = 64;
        const LOADING_SLOT_IDX: usize = 20;
        const PINNED_SLOT_IDX: usize = 23;
        const PINNED_PAYLOAD_BYTE: u8 = 0xA5;
        const STALE_PAYLOAD_BYTE: u8 = 0x11;
        const FINAL_UPLOAD_BYTE: u8 = 0x7C;

        let pool =
            crate::slots::VulkanSlotPool::new_host(TOTAL_SLOTS, SLOT_BYTES).expect("host pool");
        let mut mgr = ResidencyManager::new(TOTAL_SLOTS);
        let l0 = LayerIdx::new(0);

        // Occupy slots 0..LOADING_SLOT_IDX so the next allocation lands on LOADING_SLOT_IDX.
        for slot_idx in 0..LOADING_SLOT_IDX {
            mgr.mark_resident(l0, ExpertId::new(slot_idx), SlotId::new(slot_idx));
        }
        // Place a settled pinned expert at the very top slot (23) with a known byte pattern.
        let pinned_expert = ExpertId::new(100);
        pool.write_slot(
            SlotId::new(PINNED_SLOT_IDX),
            &[PINNED_PAYLOAD_BYTE; SLOT_BYTES],
        )
        .expect("write pinned slot");
        mgr.mark_resident(l0, pinned_expert, SlotId::new(PINNED_SLOT_IDX));
        mgr.pin_single(l0, pinned_expert);

        // Allocate a loading ticket that lands on a high slot in [LOADING_SLOT_IDX..PINNED_SLOT_IDX).
        let loading_expert = ExpertId::new(200);
        let loading_ticket = mgr
            .request_single(l0, loading_expert, Priority::Normal)
            .expect("request_single")
            .expect("loading ticket");
        let loading_slot = loading_ticket.slot;
        assert!(
            loading_slot.get() >= TARGET_SLOTS && loading_slot.get() < PINNED_SLOT_IDX,
            "loading ticket must land on a high slot in [{TARGET_SLOTS}..{PINNED_SLOT_IDX}), got {loading_slot:?}"
        );
        pool.write_slot(loading_slot, &[STALE_PAYLOAD_BYTE; SLOT_BYTES])
            .expect("write stale bytes");

        // Shrink must migrate settled pinned slot 23 (< TARGET_SLOTS) with byte-exact contents,
        // evict unpinned slots above loading_slot, and STOP above actively loading_slot.
        let cap = mgr
            .shrink_to_with_pool(TARGET_SLOTS, &pool)
            .expect("shrink_to_with_pool must succeed");
        assert_eq!(
            cap,
            loading_slot.get() + 1,
            "shrink_to must refuse to truncate or migrate actively loading slot {loading_slot:?}"
        );
        assert_eq!(pool.admitted(), loading_slot.get() + 1);

        let migrated_slot = mgr
            .get_resident_slot(l0, pinned_expert)
            .expect("pinned expert must remain resident");
        assert!(
            migrated_slot.get() < TARGET_SLOTS,
            "settled pinned slot 23 must migrate below target {TARGET_SLOTS}, got {migrated_slot:?}"
        );
        let mut readback = [0u8; SLOT_BYTES];
        pool.read_slot(migrated_slot, &mut readback)
            .expect("read migrated slot");
        assert_eq!(
            readback, [PINNED_PAYLOAD_BYTE; SLOT_BYTES],
            "migrated pinned slot must retain exact payload bytes"
        );

        // Simulate the background IoPool worker finishing its write to loading_slot
        // and completing the original ticket: slot is still in-bounds and becomes resident.
        pool.write_slot(loading_ticket.slot, &[FINAL_UPLOAD_BYTE; SLOT_BYTES])
            .expect("worker writes final bytes");
        mgr.complete_ticket(loading_ticket);
        assert_eq!(
            mgr.get_resident_slot(l0, loading_expert),
            Some(loading_slot)
        );
        pool.read_slot(loading_slot, &mut readback)
            .expect("read completed slot");
        assert_eq!(readback, [FINAL_UPLOAD_BYTE; SLOT_BYTES]);
    }
}
