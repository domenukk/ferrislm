//! Shared [`ResidencyManager`] synchronization and cross-session orphaned `Residency::Loading` settlement for [`PrefetchCoordinator`].

use std::sync::Arc;

use super::{LayerIdx, PrefetchCoordinator, ResidencyManager};
use crate::residency::Ticket;

impl PrefetchCoordinator {
    /// Attach an engine-wide shared [`ResidencyManager`] and per-session pin scope (`L83.F.1`).
    pub fn set_shared_residency(
        &mut self,
        shared: Arc<std::sync::RwLock<ResidencyManager>>,
        session_pin_id: impl crate::residency::SessionPinScope,
    ) {
        let key = session_pin_id.into_session_pin_key();
        self.session_pin_id = key;
        self.residency.set_active_session_pin_id(key);
        self.last_synced_shared_gen = 0;
        self.base_slot_occupants.clear();
        self.base_slot_loading.clear();
        {
            let mut guard = shared
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.sync_generation == 0 {
                guard.sync_generation = 1;
            }
        }
        self.shared_residency = Some(shared);
        self.sync_from_shared_residency();
    }

    /// Reference to the engine-wide shared [`ResidencyManager`] (`L83.F.1`).
    #[must_use]
    pub const fn shared_residency(&self) -> Option<&Arc<std::sync::RwLock<ResidencyManager>>> {
        self.shared_residency.as_ref()
    }

    #[inline]
    pub(super) fn owns_loading_ticket(&self, ticket: Ticket) -> bool {
        if self
            .active_prefetches
            .get(&(ticket.layer, ticket.expert))
            .is_some_and(|t| t.id == ticket.id)
        {
            return true;
        }
        if self
            .active_timeline_repairs
            .iter()
            .any(|t| t.id == ticket.id)
        {
            return true;
        }
        self.active_sync_repairs.contains(&ticket.id)
    }

    pub(super) fn record_active_sync_repairs(&mut self, tickets: &[Ticket]) {
        self.active_sync_repairs.clear();
        self.active_sync_repairs
            .extend(tickets.iter().map(|t| t.id));
    }

    pub(super) fn clear_active_sync_repairs(&mut self, tickets: &[Ticket]) {
        if self.active_sync_repairs.is_empty() || tickets.is_empty() {
            return;
        }
        self.active_sync_repairs
            .retain(|id| !tickets.iter().any(|t| t.id == *id));
    }

    /// Waits on and completes (or cancels if failed/evicted/no `IoPool`) every ticket in
    /// `self.residency.loading_keys` that is NOT owned by this coordinator's own
    /// `active_prefetches`, `active_timeline_repairs`, or `active_sync_repairs`.
    ///
    /// Returns `true` if at least one unowned ticket was settled.
    pub(super) fn settle_unowned_loading_tickets(&mut self) -> bool {
        self.settle_unowned_loading_tickets_filtered(None)
    }

    /// Like [`Self::settle_unowned_loading_tickets`], scoped to `layer` when `Some`.
    pub(super) fn settle_unowned_loading_tickets_filtered(
        &mut self,
        filter_layer: Option<LayerIdx>,
    ) -> bool {
        if self.residency.loading_keys.is_empty() {
            return false;
        }
        let mut unowned = Vec::new();
        for ((t_layer, _), &ticket) in self.residency.loading_keys.iter() {
            if filter_layer.is_some_and(|target| target != t_layer) {
                continue;
            }
            if !self.owns_loading_ticket(ticket) {
                unowned.push(ticket);
            }
        }
        if unowned.is_empty() {
            return false;
        }
        self.residency
            .finish_or_cancel_loading_subset(&unowned, self.io_pool.as_deref());
        true
    }

    /// Synchronize local residency view from the engine-wide shared [`ResidencyManager`].
    pub fn sync_from_shared_residency(&mut self) {
        let mut settled_unowned = false;
        let needs_merge_write = if let Some(shared) = &self.shared_residency {
            let sync_outcome = {
                let guard = shared
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if self.last_synced_shared_gen != 0
                    && guard.sync_generation == self.last_synced_shared_gen
                {
                    drop(guard);
                    self.residency
                        .set_active_session_pin_id(self.session_pin_id);
                    None
                } else if self.residency.has_unsynced_local_changes(
                    &self.base_slot_occupants,
                    &self.base_slot_loading,
                    &guard,
                    self.session_pin_id,
                ) {
                    drop(guard);
                    Some(true)
                } else {
                    let preserve_metrics = self.last_synced_shared_gen != 0;
                    let saved_metrics = preserve_metrics.then(|| self.residency.metrics.clone());
                    self.residency.clone_from(&guard);
                    if let Some(m) = saved_metrics {
                        self.residency.metrics = m;
                    }
                    self.residency
                        .set_active_session_pin_id(self.session_pin_id);
                    crate::residency_lut::copy_or_extend_vec(
                        &mut self.base_slot_occupants,
                        &guard.slot_occupants,
                    );
                    crate::residency_lut::copy_or_extend_vec(
                        &mut self.base_slot_loading,
                        &guard.slot_loading,
                    );
                    self.last_synced_shared_gen = guard.sync_generation;
                    drop(guard);
                    Some(false)
                }
            };
            match sync_outcome {
                Some(true) => true,
                Some(false) => {
                    settled_unowned = self.settle_unowned_loading_tickets();
                    false
                }
                None => false,
            }
        } else {
            false
        };
        if needs_merge_write {
            self.sync_to_shared_residency();
            if self.settle_unowned_loading_tickets() {
                self.sync_to_shared_residency();
            }
        } else if settled_unowned {
            self.sync_to_shared_residency();
        }
    }

    /// Commit local residency mutations back to the engine-wide shared [`ResidencyManager`].
    pub fn sync_to_shared_residency(&mut self) {
        if let Some(shared) = &self.shared_residency {
            let mut guard = shared
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.residency.reconcile_with_shared(
                &mut guard,
                &mut self.base_slot_occupants,
                &mut self.base_slot_loading,
                &mut self.last_synced_shared_gen,
                self.session_pin_id,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, RwLock};

    use flm_common::{ExpertId, LayerIdx};

    use super::*;
    use crate::{
        IoPool, Residency, StreamMode, StreamOptions, residency::Priority, slots::VulkanSlotPool,
        store::ExpertStore,
    };

    const TEST_NUM_SLOTS: usize = 32;
    const TEST_SLOT_BYTES: usize = 64;
    const TEST_EXPERTS_PER_LAYER: usize = 16;

    fn build_empty_io_pool(slot_pool: Arc<dyn crate::SlotPool>) -> Arc<IoPool> {
        const EMPTY_HEADER: &[u8; 8] = b"{}      ";
        let mut image = (EMPTY_HEADER.len() as u64).to_le_bytes().to_vec();
        image.extend_from_slice(EMPTY_HEADER);
        let safetensors =
            flm_safetensors::SafeTensors::from_bytes(&image).expect("empty safetensors parses");
        let store = Arc::new(ExpertStore::new(Arc::new(safetensors)));
        Arc::new(IoPool::new(store, slot_pool, 1))
    }

    #[test]
    fn second_coordinator_sharing_residency_with_unsettled_loading_keys_resolves_all_slots() {
        let topology = [0usize, TEST_EXPERTS_PER_LAYER, TEST_EXPERTS_PER_LAYER];
        let slot_pool: Arc<dyn crate::SlotPool> =
            Arc::new(VulkanSlotPool::new_host(TEST_NUM_SLOTS, TEST_SLOT_BYTES).expect("slot pool"));
        let io_pool = build_empty_io_pool(Arc::clone(&slot_pool));
        let shared = Arc::new(RwLock::new(ResidencyManager::new_with_topology(
            TEST_NUM_SLOTS,
            &topology,
        )));
        let options = StreamOptions {
            slots: TEST_NUM_SLOTS,
            mode: StreamMode::Verify,
            prefetch_depth: 2,
            ..StreamOptions::default()
        };

        // Session A issues speculative prefetches on layer 1 (leaving unsettled `loading_keys`
        // in `shared_residency` while its `active_prefetches` stays private to Session A).
        let mut coord_a = PrefetchCoordinator::new(
            ResidencyManager::new_with_topology(TEST_NUM_SLOTS, &topology),
            Arc::clone(&io_pool),
            Arc::clone(&slot_pool),
            &options,
        );
        coord_a.set_shared_residency(Arc::clone(&shared), 1u64);
        let layer1 = LayerIdx::new(1);
        let layer2 = LayerIdx::new(2);
        let a_predicted = [
            (layer1, ExpertId::new(0)),
            (layer1, ExpertId::new(1)),
            (layer1, ExpertId::new(2)),
            (layer1, ExpertId::new(3)),
        ];
        let issued_a = coord_a
            .issue_lookahead_prefetch(&a_predicted)
            .expect("Session A lookahead prefetch must succeed");
        assert_eq!(issued_a, a_predicted.len());
        assert_eq!(
            shared
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .loading_count(),
            a_predicted.len(),
            "shared residency must hold Session A's unsettled loading tickets"
        );

        // Session B attaches to the same shared residency (empty `active_prefetches`) while
        // Session A is still alive, and also issues its own prefetch on layer 2 so its
        // `active_prefetches` is non-empty when Session A submits yet another prefetch wave.
        let mut coord_b = PrefetchCoordinator::new(
            ResidencyManager::new_with_topology(TEST_NUM_SLOTS, &topology),
            Arc::clone(&io_pool),
            Arc::clone(&slot_pool),
            &options,
        );
        coord_b.set_shared_residency(Arc::clone(&shared), 2u64);

        let b_own_prefetch = [(layer2, ExpertId::new(10))];
        assert_eq!(
            coord_b
                .issue_lookahead_prefetch(&b_own_prefetch)
                .expect("Session B own prefetch"),
            1
        );

        // Session A now issues a second wave of unsettled prefetches on layer 1 (`experts 4, 5`)
        // while Session B has a non-empty `active_prefetches` on layer 2!
        let a_second_wave = [(layer1, ExpertId::new(4)), (layer1, ExpertId::new(5))];
        assert_eq!(
            coord_a
                .issue_lookahead_prefetch(&a_second_wave)
                .expect("Session A second prefetch wave"),
            2
        );

        // Session B resolves experts spanning:
        // - first-wave Session A prefetches (0, 1)
        // - second-wave Session A unsettled prefetches (4, 5)
        // - cold absent experts (6, 7)
        let requested = [
            ExpertId::new(0),
            ExpertId::new(1),
            ExpertId::new(4),
            ExpertId::new(5),
            ExpertId::new(6),
            ExpertId::new(7),
        ];
        let slots = coord_b
            .resolve_layer_experts(layer1, &requested)
            .expect("Session B resolve_layer_experts must succeed without dropping loading keys");
        assert_eq!(
            slots.len(),
            requested.len(),
            "every requested expert must resolve to a valid resident slot (zero missing/overflow slots)"
        );
        for (&exp, &slot) in requested.iter().zip(slots.iter()) {
            assert!(
                slot.get() < TEST_NUM_SLOTS,
                "slot {} for expert {} must be within pool capacity",
                slot.get(),
                exp.get()
            );
            assert_eq!(
                coord_b.residency().peek(layer1, exp),
                Residency::Resident(slot),
                "expert {} must be Residency::Resident({slot:?}), never stuck in Loading/Absent",
                exp.get()
            );
        }

        // Session B's own layer-2 prefetch ticket must remain cleanly tracked and completable.
        coord_b
            .complete_layer_prefetches(layer2)
            .expect("complete Session B layer 2 prefetch");
        assert!(
            matches!(
                coord_b.residency().peek(layer2, ExpertId::new(10)),
                Residency::Resident(_)
            ),
            "Session B's own prefetch on layer 2 must complete to Resident"
        );
    }

    #[test]
    fn orphaned_loading_key_without_active_prefetch_recovers_in_populate_and_submit() {
        let topology = [0usize, TEST_EXPERTS_PER_LAYER];
        let slot_pool: Arc<dyn crate::SlotPool> =
            Arc::new(VulkanSlotPool::new_host(TEST_NUM_SLOTS, TEST_SLOT_BYTES).expect("slot pool"));
        let options = StreamOptions {
            slots: TEST_NUM_SLOTS,
            mode: StreamMode::Verify,
            prefetch_depth: 1,
            ..StreamOptions::default()
        };
        let mut coord = PrefetchCoordinator::with_optional_io(
            ResidencyManager::new_with_topology(TEST_NUM_SLOTS, &topology),
            None,
            Arc::clone(&slot_pool),
            &options,
        );
        let layer = LayerIdx::new(1);
        let orphaned_expert = ExpertId::new(3);
        let cold_expert = ExpertId::new(4);

        // Inject an orphaned `Residency::Loading` ticket that is NOT in `active_prefetches`.
        let orphan_ticket = coord
            .residency_mut()
            .request_single(layer, orphaned_expert, Priority::Normal)
            .expect("request_single")
            .expect("orphan ticket allocated");
        assert_eq!(
            coord.residency().peek(layer, orphaned_expert),
            Residency::Loading(orphan_ticket.id)
        );

        let slots = coord
            .resolve_layer_experts(layer, &[orphaned_expert, cold_expert])
            .expect("resolve_layer_experts must recover orphaned Loading key");
        assert_eq!(slots.len(), 2);
        assert!(matches!(
            coord.residency().peek(layer, orphaned_expert),
            Residency::Resident(s) if s == slots[0]
        ));
        assert!(matches!(
            coord.residency().peek(layer, cold_expert),
            Residency::Resident(s) if s == slots[1]
        ));
    }
}
