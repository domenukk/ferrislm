//! Phase-2 layer residency repair completion, unpinning, depth adaptation, and speculative bundle submission for [`PrefetchCoordinator`].

use super::{
    ExpertId, LayerIdx, MAX_STACK_LAYER_EXPERTS, PendingLayerRepair, PrefetchCoordinator,
    Residency, Result, SlotId,
};
use crate::{
    prefetch_plan::DUMMY_TICKET,
    residency::{Priority, Ticket},
};

const CONSUMER_MASK_WORD_BITS: usize = u64::BITS as usize;

const fn layer_in_consumer_mask(mask: &[u64; 4], layer: LayerIdx) -> bool {
    let idx = layer.get();
    let word = idx.div_euclid(CONSUMER_MASK_WORD_BITS);
    let bit = idx.rem_euclid(CONSUMER_MASK_WORD_BITS);
    match word {
        0 => (mask[0] & (1u64 << bit)) != 0,
        1 => (mask[1] & (1u64 << bit)) != 0,
        2 => (mask[2] & (1u64 << bit)) != 0,
        3 => (mask[3] & (1u64 << bit)) != 0,
        _ => false,
    }
}

impl PrefetchCoordinator {
    /// Register consumer layer indices owned by real per-layer prerouter heads (`L188.B`).
    pub fn set_prerouter_consumer_layers(&mut self, layers: impl IntoIterator<Item = LayerIdx>) {
        self.prerouter_consumer_mask = [0u64; 4];
        for layer in layers {
            let idx = layer.get();
            let word = idx.div_euclid(CONSUMER_MASK_WORD_BITS);
            let bit = idx.rem_euclid(CONSUMER_MASK_WORD_BITS);
            if let Some(slot) = self.prerouter_consumer_mask.get_mut(word) {
                *slot |= 1u64 << bit;
            }
        }
    }

    /// Returns `true` when any prerouter-owned consumer layer was registered (`L188.B`).
    #[must_use]
    pub const fn has_prerouter_consumer_layers(&self) -> bool {
        (self.prerouter_consumer_mask[0]
            | self.prerouter_consumer_mask[1]
            | self.prerouter_consumer_mask[2]
            | self.prerouter_consumer_mask[3])
            != 0
    }

    /// Returns `true` if `layer` is covered by a per-layer prerouter head (`L188.B`).
    #[must_use]
    pub const fn is_prerouter_consumer_layer(&self, layer: LayerIdx) -> bool {
        layer_in_consumer_mask(&self.prerouter_consumer_mask, layer)
    }

    pub(crate) const fn record_prefetch_hit_for_layer(&mut self, layer: LayerIdx) {
        let is_consumer = self.is_prerouter_consumer_layer(layer);
        let m = self.residency.metrics_mut();
        m.prefetch_hits = m.prefetch_hits.saturating_add(1);
        if is_consumer {
            m.consumer_prefetch_hits = m.consumer_prefetch_hits.saturating_add(1);
        }
    }

    pub(crate) fn record_sync_repair_tickets(&mut self, tickets: &[Ticket]) {
        let mask = self.prerouter_consumer_mask;
        let consumer_count = tickets
            .iter()
            .filter(|t| layer_in_consumer_mask(&mask, t.layer))
            .count() as u64;
        let m = self.residency.metrics_mut();
        m.sync_repairs = m.sync_repairs.saturating_add(tickets.len() as u64);
        m.consumer_sync_repairs = m.consumer_sync_repairs.saturating_add(consumer_count);
    }

    fn wait_submitted_sync_repairs(&mut self, tickets: &[Ticket]) -> Result<()> {
        if tickets.is_empty() {
            return Ok(());
        }
        if let Some(pool) = &self.io_pool {
            // L165.E.2: always CPU-wait here, even with an upload timeline gate attached. Callers
            // of this path (prefill `complete_layer_repairs`, non-timeline decode, and
            // `AllSlotsPinned` slot reuse) do not make the GPU wait on the timeline semaphore;
            // the GPU-timeline path is `DecodeStateMachine::stage_timeline_repair`, which never
            // calls this. Completing tickets without waiting let the GPU read half-written slots
            // whenever reads were slower than a page-cache memcpy (pread on iOS).
            let wait_res = pool.wait_tickets(tickets);
            match wait_res {
                Ok((wait_nanos, bytes)) => {
                    self.residency.metrics_mut().io_wait_nanos += wait_nanos;
                    self.residency.metrics_mut().bytes_loaded += bytes;
                    for &ticket in tickets {
                        self.residency.complete_ticket(ticket);
                    }
                    if let Some(pool_ref) = &self.io_pool {
                        self.residency.sync_pread_cache_stats(Some(pool_ref));
                    }
                    self.record_sync_repair_tickets(tickets);
                }
                Err(err) => {
                    for &ticket in tickets {
                        self.residency.cancel_ticket(ticket);
                    }
                    return Err(err);
                }
            }
        } else {
            let slot_bytes = self.slot_pool.slot_bytes() as u64;
            self.record_sync_repair_tickets(tickets);
            for &ticket in tickets {
                self.residency.metrics_mut().bytes_loaded += slot_bytes;
                self.residency.complete_ticket(ticket);
            }
        }
        Ok(())
    }

    async fn wait_submitted_sync_repairs_async(&mut self, tickets: &[Ticket]) -> Result<()> {
        if tickets.is_empty() {
            return Ok(());
        }
        if let Some(pool) = self.io_pool.as_ref().map(std::sync::Arc::clone) {
            match pool.wait_tickets_async(tickets).await {
                Ok((wait_nanos, bytes)) => {
                    self.residency.metrics_mut().io_wait_nanos += wait_nanos;
                    self.residency.metrics_mut().bytes_loaded += bytes;
                    self.residency.metrics_mut().event_loop_yields += tickets.len() as u64;
                    self.record_sync_repair_tickets(tickets);
                    for &ticket in tickets {
                        self.residency.complete_ticket(ticket);
                    }
                    self.residency.sync_pread_cache_stats(Some(&pool));
                }
                Err(err) => {
                    for &ticket in tickets {
                        self.residency.cancel_ticket(ticket);
                    }
                    return Err(err);
                }
            }
        } else {
            let slot_bytes = self.slot_pool.slot_bytes() as u64;
            self.record_sync_repair_tickets(tickets);
            for &ticket in tickets {
                flm_common::yield_to_event_loop().await;
                self.residency.metrics_mut().bytes_loaded += slot_bytes;
                self.residency.metrics_mut().event_loop_yields += 1;
                self.residency.complete_ticket(ticket);
            }
        }
        Ok(())
    }

    /// Phase 1 of two-phase layer residency resolution: pins `actual_experts`, resolves resident
    /// slots in $O(1)$, allocates slots for any misses, and submits [`Priority::High`] repair tickets.
    /// # Errors
    /// Returns [`crate::error::StreamError`] if slot allocation, prefetch flushing, or batch submission fails.
    pub fn begin_layer_repairs(
        &mut self,
        layer: LayerIdx,
        actual_experts: &[ExpertId],
    ) -> Result<PendingLayerRepair> {
        self.begin_layer_repairs_with_mode(layer, actual_experts, true)
    }

    /// Phase 1 of windowed CSR residency resolution (`L100.D.1`): pins `window_experts` and submits
    /// [`Priority::High`] repair tickets without unpinning concurrently active windows in `grace_pins`.
    /// # Errors
    /// Returns [`crate::error::StreamError`] if slot allocation or batch submission fails.
    pub fn begin_window_repairs(
        &mut self,
        layer: LayerIdx,
        window_experts: &[ExpertId],
    ) -> Result<PendingLayerRepair> {
        self.begin_layer_repairs_with_mode(layer, window_experts, false)
    }

    /// Pin `window_experts` for `layer` after releasing any prior token grace pins and prefetch pins for `layer` (`L100.D.1`).
    pub fn pin_window_experts(&mut self, layer: LayerIdx, window_experts: &[ExpertId]) {
        self.sync_from_shared_residency();
        let prev = self.grace_pins.routed_experts_for_layer(layer).to_vec();
        if !prev.is_empty() {
            self.residency.unpin_layer_experts(layer, &prev);
        }
        let is_consumer = self.is_prerouter_consumer_layer(layer);
        let residency = &mut self.residency;
        self.prefetched_keys.retain(|&(k_layer, k_expert)| {
            if k_layer == layer {
                if window_experts.contains(&k_expert) {
                    let m = residency.metrics_mut();
                    m.prefetch_hits += 1;
                    if is_consumer {
                        m.consumer_prefetch_hits += 1;
                    }
                }
                residency.unpin_layer_experts(k_layer, &[k_expert]);
                false
            } else {
                true
            }
        });
        self.residency.pin_layer_experts(layer, window_experts);
        self.sync_to_shared_residency();
    }

    /// Unpin `window_experts` for `layer` after its GPU window finishes (`L100.D.1`).
    pub fn unpin_window_experts(&mut self, layer: LayerIdx, window_experts: &[ExpertId]) {
        self.sync_from_shared_residency();
        self.residency.unpin_layer_experts(layer, window_experts);
        self.sync_to_shared_residency();
    }

    /// Clear transient slot pins without calling `end_token` (`L100.D.1`).
    pub fn clear_transient_pins(&mut self) {
        self.sync_from_shared_residency();
        self.grace_pins.clear(&mut self.residency);
        self.residency.clear_pins();
        self.sync_to_shared_residency();
    }

    fn request_repair_ticket_for_missing_expert(
        &mut self,
        pending: &mut PendingLayerRepair,
        layer: LayerIdx,
        expert: ExpertId,
        actual_experts: &[ExpertId],
    ) -> Result<Option<Ticket>> {
        match self
            .residency
            .request_single(layer, expert, Priority::Normal)
        {
            Ok(opt) => Ok(opt.map(|mut t| {
                t.priority = Priority::High;
                t
            })),
            Err(crate::error::StreamError::AllSlotsPinned { .. }) => {
                self.flush_active_prefetches()?;
                if !self.prefetched_keys.is_empty() {
                    let residency = &mut self.residency;
                    self.prefetched_keys.retain(|&(k_layer, k_expert)| {
                        if k_layer != layer || !actual_experts.contains(&k_expert) {
                            residency.unpin_layer_experts(k_layer, &[k_expert]);
                            false
                        } else {
                            true
                        }
                    });
                    self.residency.pin_layer_experts(layer, actual_experts);
                }
                match self.residency.request_single(layer, expert, Priority::High) {
                    Ok(opt) => Ok(opt),
                    Err(crate::error::StreamError::AllSlotsPinned { .. })
                        if pending.repair_count > 0 =>
                    {
                        let count = pending.repair_count;
                        pending.repair_count = 0;
                        if let Some(slice) = pending.repair_tickets.get(..count) {
                            if let Some(pool) = &self.io_pool
                                && let Err(err) = pool.submit_batch(slice)
                            {
                                for t in slice {
                                    self.residency.cancel_ticket(*t);
                                }
                                return Err(err);
                            }
                            self.wait_submitted_sync_repairs(slice)?;
                        }
                        self.residency.request_single(layer, expert, Priority::High)
                    }
                    Err(err) => Err(err),
                }
            }
            Err(err) => Err(err),
        }
    }

    fn rollback_failed_layer_repairs(
        &mut self,
        pending: &mut PendingLayerRepair,
        layer: LayerIdx,
        actual_experts: &[ExpertId],
        consume_grace: bool,
    ) {
        let count = pending.repair_count;
        pending.repair_count = 0;
        if let Some(slice) = pending.repair_tickets.get(..count) {
            self.clear_active_sync_repairs(slice);
            for &ticket in slice {
                self.residency.cancel_ticket(ticket);
            }
        }
        if consume_grace {
            self.grace_pins.clear_layer_record(layer);
        }
        self.residency.unpin_layer_experts(layer, actual_experts);
        self.sync_to_shared_residency();
    }

    fn issue_missing_expert_repair_ticket(
        &mut self,
        pending: &mut PendingLayerRepair,
        layer: LayerIdx,
        expert: ExpertId,
        actual_experts: &[ExpertId],
    ) -> Result<()> {
        let maybe_ticket =
            self.request_repair_ticket_for_missing_expert(pending, layer, expert, actual_experts)?;
        if let Some(ticket) = maybe_ticket {
            let Some(dst_ticket) = pending.repair_tickets.get_mut(pending.repair_count) else {
                self.residency.cancel_ticket(ticket);
                return Err(crate::error::StreamError::RoutingTopKExceedsStackBound {
                    top_k: actual_experts
                        .len()
                        .max(pending.repair_count.saturating_add(1)),
                    max_stack: MAX_STACK_LAYER_EXPERTS,
                });
            };
            *dst_ticket = ticket;
            pending.repair_count += 1;
            if let Some(dst_slot) = pending.resolved_slots.get_mut(pending.slot_count) {
                *dst_slot = ticket.slot;
                pending.slot_count += 1;
            }
        } else if let Some(slot) = self.residency.get_resident_slot(layer, expert)
            && let Some(dst_slot) = pending.resolved_slots.get_mut(pending.slot_count)
        {
            *dst_slot = slot;
            pending.slot_count += 1;
        }
        Ok(())
    }

    fn populate_and_submit_layer_repairs(
        &mut self,
        pending: &mut PendingLayerRepair,
        layer: LayerIdx,
        actual_experts: &[ExpertId],
    ) -> Result<()> {
        let push_slot = |pending: &mut PendingLayerRepair, slot: SlotId| {
            if let Some(dst_slot) = pending.resolved_slots.get_mut(pending.slot_count) {
                *dst_slot = slot;
                pending.slot_count += 1;
            }
        };

        if self.residency.hot_tracker().is_enabled() {
            self.residency
                .hot_tracker_mut()
                .record_decode_routing(layer, actual_experts);
        }
        for &expert in actual_experts {
            let key = (layer, expert);
            if !self.prefetched_keys.is_empty() && self.prefetched_keys.remove(&key) {
                self.record_prefetch_hit_for_layer(layer);
            }
            if !self.active_prefetches.is_empty()
                && let Some(&prefetch_ticket) = self.active_prefetches.get(&key)
            {
                if let Some(dst) = pending
                    .deferred_prefetch_hits
                    .get_mut(pending.deferred_hit_count)
                {
                    *dst = expert;
                    pending.deferred_hit_count += 1;
                }
                let m = self.residency.metrics_mut();
                m.cache_hits = m.cache_hits.saturating_add(1);
                push_slot(pending, prefetch_ticket.slot);
                continue;
            }

            if let Some(existing) =
                pending
                    .repair_tickets
                    .get(..pending.repair_count)
                    .and_then(|slice| {
                        slice
                            .iter()
                            .find(|t| t.layer == layer && t.expert == expert)
                            .copied()
                    })
            {
                push_slot(pending, existing.slot);
                continue;
            }

            match self.residency.lookup(layer, expert) {
                Residency::Resident(slot) => push_slot(pending, slot),
                Residency::Loading(_) => {
                    if let Some(loading_ticket) = self.residency.loading_ticket(layer, expert) {
                        self.active_timeline_repairs
                            .retain(|t| t.id != loading_ticket.id);
                        self.residency.finish_or_cancel_loading_subset(
                            core::slice::from_ref(&loading_ticket),
                            self.io_pool.as_deref(),
                        );
                    }
                    if let Some(slot) = self.residency.get_resident_slot(layer, expert) {
                        self.residency.touch_slot_public(slot);
                        let m = self.residency.metrics_mut();
                        m.cache_hits = m.cache_hits.saturating_add(1);
                        push_slot(pending, slot);
                    } else {
                        self.issue_missing_expert_repair_ticket(
                            pending,
                            layer,
                            expert,
                            actual_experts,
                        )?;
                    }
                }
                Residency::Absent => {
                    self.issue_missing_expert_repair_ticket(
                        pending,
                        layer,
                        expert,
                        actual_experts,
                    )?;
                }
            }
        }

        if pending.repair_count > 0
            && let Some(slice) = pending.repair_tickets.get(..pending.repair_count)
        {
            if let Some(pool) = &self.io_pool {
                pool.submit_batch(slice)?;
            }
            self.record_active_sync_repairs(slice);
        }
        Ok(())
    }

    fn begin_layer_repairs_with_mode(
        &mut self,
        layer: LayerIdx,
        actual_experts: &[ExpertId],
        consume_grace: bool,
    ) -> Result<PendingLayerRepair> {
        if actual_experts.len() > MAX_STACK_LAYER_EXPERTS {
            return Err(crate::error::StreamError::RoutingTopKExceedsStackBound {
                top_k: actual_experts.len(),
                max_stack: MAX_STACK_LAYER_EXPERTS,
            });
        }
        let settled_timeline = self.poll_timeline_repairs()?;
        tracing::trace!(
            settled_timeline,
            "polled timeline repairs before layer repair"
        );
        self.sync_from_shared_residency();
        let mut pending = PendingLayerRepair {
            layer,
            slot_count: 0,
            resolved_slots: [SlotId::new(0); MAX_STACK_LAYER_EXPERTS],
            repair_count: 0,
            repair_tickets: [DUMMY_TICKET; MAX_STACK_LAYER_EXPERTS],
            deferred_hit_count: 0,
            deferred_prefetch_hits: [ExpertId::new(0); MAX_STACK_LAYER_EXPERTS],
            timeline_target_value: 0,
        };

        if consume_grace {
            self.grace_pins
                .consume_layer_routing(&mut self.residency, layer, actual_experts);
        } else {
            self.residency.pin_layer_experts(layer, actual_experts);
        }

        if let Err(err) =
            self.populate_and_submit_layer_repairs(&mut pending, layer, actual_experts)
        {
            self.rollback_failed_layer_repairs(&mut pending, layer, actual_experts, consume_grace);
            return Err(err);
        }
        self.sync_to_shared_residency();
        Ok(pending)
    }

    /// Phase 2 of two-phase layer residency resolution: flushes any in-flight lookahead prefetches
    /// for `pending.layer` and waits for all submitted [`crate::residency::Priority::High`] repair tickets to complete.
    /// # Errors
    /// Returns [`crate::error::StreamError`] if flushing prefetches or waiting for repair tickets fails.
    pub fn complete_layer_repairs(&mut self, pending: &PendingLayerRepair) -> Result<()> {
        self.sync_from_shared_residency();
        self.flush_layer_prefetches(pending.layer)?;
        if pending.repair_count > 0
            && let Some(slice) = pending.repair_tickets.get(..pending.repair_count)
        {
            self.clear_active_sync_repairs(slice);
            self.wait_submitted_sync_repairs(slice)?;
        }
        if pending.deferred_hit_count > 0
            && let Some(hits) = pending
                .deferred_prefetch_hits
                .get(..pending.deferred_hit_count)
        {
            for &hit_expert in hits {
                if matches!(
                    self.residency.lookup(pending.layer, hit_expert),
                    Residency::Absent | Residency::Loading(_)
                ) {
                    tracing::debug!(
                        layer = pending.layer.get(),
                        expert = hit_expert.get(),
                        "Deferred prefetch hit remained non-resident after flush"
                    );
                }
            }
        }
        self.sync_to_shared_residency();
        Ok(())
    }

    /// Asynchronous Phase 2 of two-phase layer residency resolution (`L67.1.4`).
    /// # Errors
    /// Returns [`crate::error::StreamError`] if flushing prefetches or awaiting repair tickets fails.
    pub async fn complete_layer_repairs_async(
        &mut self,
        pending: &PendingLayerRepair,
    ) -> Result<()> {
        self.sync_from_shared_residency();
        self.flush_layer_prefetches(pending.layer)?;
        if pending.repair_count > 0
            && let Some(slice) = pending.repair_tickets.get(..pending.repair_count)
        {
            self.clear_active_sync_repairs(slice);
            self.wait_submitted_sync_repairs_async(slice).await?;
        }
        if pending.deferred_hit_count > 0
            && let Some(hits) = pending
                .deferred_prefetch_hits
                .get(..pending.deferred_hit_count)
        {
            for &hit_expert in hits {
                if matches!(
                    self.residency.lookup(pending.layer, hit_expert),
                    Residency::Absent | Residency::Loading(_)
                ) {
                    tracing::debug!(
                        layer = pending.layer.get(),
                        expert = hit_expert.get(),
                        "Deferred prefetch hit remained non-resident after flush"
                    );
                }
            }
        }
        self.sync_to_shared_residency();
        Ok(())
    }

    /// Resolve and pin expert slots for `layer` into `out_slots` without any heap allocations.
    /// Returns the number of slots written to `out_slots`.
    /// # Errors
    /// Returns `StreamError` if loading fails.
    pub fn resolve_layer_experts_into(
        &mut self,
        layer: LayerIdx,
        actual_experts: &[ExpertId],
        out_slots: &mut [SlotId],
    ) -> Result<usize> {
        let pending = self.begin_layer_repairs(layer, actual_experts)?;
        self.complete_layer_repairs(&pending)?;
        let copy_len = pending.slot_count.min(out_slots.len());
        if let (Some(dst), Some(src)) = (
            out_slots.get_mut(..copy_len),
            pending.resolved_slots.get(..copy_len),
        ) {
            dst.copy_from_slice(src);
        }
        Ok(copy_len)
    }

    /// Resolve and pin expert slots for the current layer forward pass.
    /// # Errors
    /// Returns `StreamError` if loading fails.
    pub fn resolve_layer_experts(
        &mut self,
        layer: LayerIdx,
        actual_experts: &[ExpertId],
    ) -> Result<Vec<SlotId>> {
        let pending = self.begin_layer_repairs(layer, actual_experts)?;
        self.complete_layer_repairs(&pending)?;
        let slice = pending
            .resolved_slots
            .get(..pending.slot_count)
            .unwrap_or(&[]);
        Ok(slice.to_vec())
    }

    /// Asynchronously resolve and pin expert slots for the current layer forward pass (`L67.1.4`).
    /// # Errors
    /// Returns [`flm_common::Error`] if slot allocation or repair I/O fails.
    pub async fn resolve_layer_experts_async(
        &mut self,
        layer: LayerIdx,
        actual_experts: &[ExpertId],
    ) -> Result<Vec<SlotId>> {
        let pending = Box::new(self.begin_layer_repairs(layer, actual_experts)?);
        self.complete_layer_repairs_async(&pending).await?;
        Ok(pending
            .resolved_slots
            .get(..pending.slot_count)
            .unwrap_or(&[])
            .to_vec())
    }

    /// Unpin experts for a layer once its forward pass has completed.
    #[inline]
    pub fn unpin_layer(&mut self, layer: LayerIdx, experts: &[ExpertId]) {
        self.sync_from_shared_residency();
        let mut unpin_buf = [ExpertId::new(0); MAX_STACK_LAYER_EXPERTS];
        let mut unpin_count = 0;
        for &e in experts {
            if !self.grace_pins.is_grace_pinned(layer, e)
                && let Some(slot) = unpin_buf.get_mut(unpin_count)
            {
                *slot = e;
                unpin_count += 1;
            }
        }
        if unpin_count > 0
            && let Some(slice) = unpin_buf.get(..unpin_count)
        {
            self.residency.unpin_layer_experts(layer, slice);
        }
        if !self.prefetched_keys.is_empty() {
            let mut wasted = 0u64;
            let residency = &mut self.residency;
            self.prefetched_keys.retain(|&(k_layer, k_expert)| {
                if k_layer == layer {
                    residency.unpin_layer_experts(k_layer, &[k_expert]);
                    wasted += 1;
                    false
                } else {
                    true
                }
            });
            self.residency.metrics_mut().wasted_prefetch += wasted;
            if wasted > 0
                && let Ok(wasted_usize) = usize::try_from(wasted)
                && self.depth_controller.record_unused_evictions(wasted_usize)
            {
                self.prefetch_depth = self.depth_controller.current_depth();
            }
        }
        self.sync_to_shared_residency();
    }

    /// Effective asynchronous DMA lead window in layers (`min(lookahead_distance, prefetch_depth)`, `L97.C.1`).
    #[must_use]
    pub const fn effective_dma_lead_layers(&self, lookahead_distance: usize) -> usize {
        if lookahead_distance < self.prefetch_depth {
            lookahead_distance
        } else {
            self.prefetch_depth
        }
    }

    /// Submit speculative prefetch tickets for bundled layer/expert targets (`L83.A.8`).
    ///
    /// # Errors
    /// Returns an error if submitting speculative bundles to the residency manager or I/O pool fails.
    pub fn submit_speculative_bundles<
        L: crate::types::IntoLayerIdx + Copy,
        E: crate::types::IntoExpertId + Copy,
        B: AsRef<[E]>,
    >(
        &mut self,
        bundles: &[(L, B)],
    ) -> Result<usize> {
        self.sync_from_shared_residency();
        let tickets = self.residency.submit_speculative_bundles(bundles)?;
        let count = tickets.len();
        if !tickets.is_empty()
            && let Some(pool) = &self.io_pool
        {
            if let Err(err) = pool.submit_batch(&tickets) {
                for &t in &tickets {
                    self.residency.cancel_ticket(t);
                }
                self.sync_to_shared_residency();
                return Err(err);
            }
            for &t in &tickets {
                self.residency.pin_single(t.layer, t.expert);
                self.prefetched_keys.insert((t.layer, t.expert));
                self.active_prefetches.insert((t.layer, t.expert), t);
            }
        } else {
            for &t in &tickets {
                self.residency.complete_ticket(t);
            }
        }
        self.sync_to_shared_residency();
        Ok(count)
    }

    /// Return the number of submitted tickets for the given [`crate::SubmitKind`] (`L83.A.8`).
    #[must_use]
    pub const fn submitted_tickets_count(&self, kind: crate::SubmitKind) -> u64 {
        self.residency.submitted_tickets_count(kind)
    }

    /// Enqueue background `SoftMiss` repairs using this coordinator's own [`crate::ResidencyManager`]
    /// without cloning `ResidencyManager` (`L174.C.1`).
    pub fn enqueue_soft_miss_repairs_local(
        &mut self,
        summary: &crate::TokenRoutingSummary,
    ) -> usize {
        let mut enqueued = 0usize;
        for (moe_ord, layer_sum) in summary.layers.iter().enumerate() {
            if layer_sum.miss_mask == 0 {
                continue;
            }
            let layer = LayerIdx::new(moe_ord + 1);
            for (k, &exp_id) in layer_sum.top_k_ids.iter().enumerate() {
                if (layer_sum.miss_mask & (1u32 << k)) != 0 {
                    let expert = ExpertId::new(exp_id as usize);
                    if self.residency.get_resident_slot(layer, expert).is_none() {
                        self.prefetched_keys.insert((layer, expert));
                        enqueued = enqueued.saturating_add(1);
                    }
                }
            }
        }
        enqueued
    }

    fn poll_prefetches_matching(&mut self, filter_layer: Option<LayerIdx>) -> Result<usize> {
        self.sync_from_shared_residency();
        if self.active_prefetches.is_empty() {
            return Ok(0);
        }
        let slot_bytes = self.slot_pool.slot_bytes() as u64;
        let mut completed = 0usize;
        let mut first_err: Option<crate::error::StreamError> = None;
        if let Some(pool) = self.io_pool.clone() {
            let residency = &mut self.residency;
            self.active_prefetches.retain(|&(t_layer, _), &mut ticket| {
                if filter_layer.is_some_and(|target| target != t_layer) {
                    return true;
                }
                match pool.try_poll_ticket(ticket) {
                    None => true,
                    Some(Ok(())) => {
                        residency.metrics_mut().bytes_loaded += slot_bytes;
                        residency.complete_ticket(ticket);
                        completed = completed.saturating_add(1);
                        false
                    }
                    Some(Err(err)) => {
                        residency.cancel_ticket(ticket);
                        first_err.get_or_insert(err);
                        false
                    }
                }
            });
        } else {
            let residency = &mut self.residency;
            self.active_prefetches.retain(|&(t_layer, _), &mut ticket| {
                if filter_layer.is_some_and(|target| target != t_layer) {
                    return true;
                }
                residency.metrics_mut().bytes_loaded += slot_bytes;
                residency.complete_ticket(ticket);
                completed = completed.saturating_add(1);
                false
            });
        }
        if completed > 0 || first_err.is_some() {
            self.sync_to_shared_residency();
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(completed)
    }

    /// Complete any in-flight lookahead prefetches for `layer` so `residency.device_lut`
    /// reflects their resident slot IDs before the GPU router resolution kernel executes.
    /// # Errors
    /// Returns `StreamError` if any background prefetch ticket failed.
    pub fn complete_layer_prefetches(&mut self, layer: LayerIdx) -> Result<()> {
        self.sync_from_shared_residency();
        let settled_unowned = self.settle_unowned_loading_tickets_filtered(Some(layer));
        match self.flush_layer_prefetches(layer) {
            Ok(0) => {
                if settled_unowned {
                    self.sync_to_shared_residency();
                }
                Ok(())
            }
            Ok(_flushed) => {
                self.sync_to_shared_residency();
                Ok(())
            }
            Err(err) => {
                self.sync_to_shared_residency();
                Err(err)
            }
        }
    }

    /// Record MRU cache hits and prerouter prefetch hits when the GPU `DeviceResidencyLut`
    /// resolves all `topk_indices` for `layer` without a cold miss (`gpu_lut_all_hits`).
    pub fn record_device_lut_hits(&mut self, layer: LayerIdx, topk_indices: &[u32]) {
        if topk_indices.is_empty() {
            return;
        }
        self.sync_from_shared_residency();
        let mut mutated = false;
        if self.residency.hot_tracker().is_enabled() {
            let mut stack_exp = [ExpertId::new(0); MAX_STACK_LAYER_EXPERTS];
            let mut len = 0usize;
            for &id in topk_indices.iter().take(MAX_STACK_LAYER_EXPERTS) {
                if let (Ok(u), Some(dst)) = (usize::try_from(id), stack_exp.get_mut(len)) {
                    *dst = ExpertId::new(u);
                    len += 1;
                }
            }
            if let Some(slice) = stack_exp.get(..len) {
                self.residency
                    .hot_tracker_mut()
                    .record_decode_routing(layer, slice);
            }
        }
        for &exp_id in topk_indices {
            let Ok(exp_usize) = usize::try_from(exp_id) else {
                continue;
            };
            let expert = ExpertId::new(exp_usize);
            let key = (layer, expert);
            if !self.prefetched_keys.is_empty() && self.prefetched_keys.remove(&key) {
                self.record_prefetch_hit_for_layer(layer);
                mutated = true;
            }
            match self.residency.lookup(layer, expert) {
                Residency::Resident(_slot) => {
                    mutated = true;
                    tracing::trace!(
                        layer = layer.get(),
                        expert = expert.get(),
                        "Touched resident expert"
                    );
                }
                Residency::Absent => {
                    mutated = true;
                }
                Residency::Loading(_) => {}
            }
        }
        if mutated {
            self.sync_to_shared_residency();
        }
    }

    /// Non-blockingly poll and retire completed timeline-gated repair tickets without recording
    /// any `IoPoolCall::WaitTickets` entries (`L174.C.1`).
    ///
    /// Failed tickets are cancelled and unpinned so corrupt/unloaded slots are NEVER marked
    /// [`Residency::Resident`] in either local or shared residency.
    ///
    /// # Errors
    /// Returns [`crate::error::StreamError`] if any timeline repair transfer failed.
    pub fn poll_timeline_repairs(&mut self) -> Result<usize> {
        if self.active_timeline_repairs.is_empty() {
            return Ok(0);
        }
        let slot_bytes = self.slot_pool.slot_bytes() as u64;
        let mut completed = 0usize;
        let mut first_err: Option<crate::error::StreamError> = None;
        if let Some(pool) = self.io_pool.clone() {
            let residency = &mut self.residency;
            self.active_timeline_repairs
                .retain(|&ticket| match pool.try_poll_ticket(ticket) {
                    None => true,
                    Some(Ok(())) => {
                        residency.metrics_mut().bytes_loaded += slot_bytes;
                        residency.complete_ticket(ticket);
                        completed = completed.saturating_add(1);
                        false
                    }
                    Some(Err(err)) => {
                        residency.unpin_single(ticket.layer, ticket.expert);
                        residency.cancel_ticket(ticket);
                        first_err.get_or_insert(err);
                        false
                    }
                });
            residency.sync_pread_cache_stats(Some(&pool));
        } else {
            let residency = &mut self.residency;
            for ticket in self.active_timeline_repairs.drain(..) {
                residency.metrics_mut().bytes_loaded += slot_bytes;
                residency.complete_ticket(ticket);
                completed = completed.saturating_add(1);
            }
        }
        if completed > 0 || first_err.is_some() {
            self.sync_to_shared_residency();
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(completed)
    }

    /// Non-blockingly poll and retire completed in-flight lookahead prefetches for `layer`,
    /// leaving still-pending tickets in flight without calling `IoPool::wait_tickets` (`L174.C.1`).
    ///
    /// # Errors
    /// Returns [`crate::error::StreamError`] if a completed prefetch ticket reported an error.
    pub fn try_complete_layer_prefetches(&mut self, layer: LayerIdx) -> Result<usize> {
        let settled_tl = self.poll_timeline_repairs()?;
        Ok(settled_tl.saturating_add(self.poll_prefetches_matching(Some(layer))?))
    }

    /// Non-blockingly poll and retire completed in-flight lookahead prefetches across all layers (`L174.C.1`).
    ///
    /// # Errors
    /// Returns [`crate::error::StreamError`] if a completed prefetch ticket reported an error.
    pub fn try_complete_all_prefetches(&mut self) -> Result<usize> {
        let settled_tl = self.poll_timeline_repairs()?;
        Ok(settled_tl.saturating_add(self.poll_prefetches_matching(None)?))
    }

    /// Stage timeline-gated repairs for `pending` (including any in-flight `deferred_prefetch_hits`)
    /// into [`crate::ResidencyManager`] without blocking on `IoPool::wait_tickets` (`L174.C.1`).
    ///
    /// Returns the timeline semaphore target value that GPU MoE execution must wait on.
    ///
    /// # Errors
    /// Returns [`crate::error::StreamError`] if attaching a timeline target to deferred tickets fails.
    pub fn stage_timeline_pending_repairs(&mut self, pending: &PendingLayerRepair) -> Result<u64> {
        self.sync_from_shared_residency();
        let slot_bytes = self.slot_pool.slot_bytes() as u64;
        let existing_target = (pending.repair_count > 0)
            .then(|| {
                self.io_pool
                    .as_deref()
                    .map_or(0, super::IoPool::last_timeline_target)
            })
            .filter(|&target| target > 0);

        let mut deferred_tickets = [DUMMY_TICKET; MAX_STACK_LAYER_EXPERTS];
        let mut deferred_len = 0usize;
        if let Some(hits) = pending
            .deferred_prefetch_hits
            .get(..pending.deferred_hit_count)
        {
            for &hit_expert in hits {
                if let Some(ticket) = self.active_prefetches.remove(&(pending.layer, hit_expert))
                    && let Some(dst) = deferred_tickets.get_mut(deferred_len)
                {
                    *dst = ticket;
                    deferred_len += 1;
                }
            }
        }

        let target_val = if deferred_len > 0
            && let Some(pool) = &self.io_pool
            && let Some(slice) = deferred_tickets.get(..deferred_len)
        {
            pool.attach_timeline_to_deferred_tickets(slice, existing_target)?
        } else {
            existing_target.unwrap_or(0)
        };

        if let Some(tickets) = pending.repair_tickets.get(..pending.repair_count) {
            self.clear_active_sync_repairs(tickets);
        }
        if self.io_pool.is_some() {
            if let Some(slice) = deferred_tickets.get(..deferred_len) {
                self.active_timeline_repairs.extend_from_slice(slice);
            }
            if let Some(tickets) = pending.repair_tickets.get(..pending.repair_count) {
                self.record_sync_repair_tickets(tickets);
                self.active_timeline_repairs.extend_from_slice(tickets);
            }
            let settled = self.poll_timeline_repairs()?;
            tracing::trace!(
                settled,
                "polled timeline repairs after queuing repair batch"
            );
        } else {
            if let Some(slice) = deferred_tickets.get(..deferred_len) {
                for &ticket in slice {
                    self.residency.metrics_mut().bytes_loaded += slot_bytes;
                    self.residency.complete_ticket(ticket);
                }
            }
            if let Some(tickets) = pending.repair_tickets.get(..pending.repair_count) {
                self.record_sync_repair_tickets(tickets);
                self.residency.metrics_mut().bytes_loaded +=
                    (tickets.len() as u64).saturating_mul(slot_bytes);
                for &ticket in tickets {
                    self.residency.complete_ticket(ticket);
                }
            }
        }
        self.sync_to_shared_residency();
        Ok(target_val)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        StreamOptions, error::StreamError, residency::ResidencyManager, slots::VulkanSlotPool,
        store::ExpertStore,
    };

    #[test]
    fn test_begin_layer_repairs_rolls_back_pins_and_tickets_on_stack_bound_and_slot_exhaustion() {
        let num_slots = MAX_STACK_LAYER_EXPERTS + 4;
        let slot_pool: Arc<dyn crate::SlotPool> =
            Arc::new(VulkanSlotPool::new(num_slots, 256).expect("host slot pool"));
        let residency = ResidencyManager::new(num_slots);
        let options = StreamOptions {
            slots: num_slots,
            ..StreamOptions::default()
        };
        let mut coord = PrefetchCoordinator::with_optional_io(residency, None, slot_pool, &options);

        // Request MAX_STACK_LAYER_EXPERTS + 1 missing experts: must fail with
        // RoutingTopKExceedsStackBound, cancel all tickets, and leave 0 pinned or Loading slots.
        let too_many: Vec<ExpertId> = (0..=MAX_STACK_LAYER_EXPERTS).map(ExpertId::new).collect();
        let res = coord.begin_layer_repairs(LayerIdx::new(0), &too_many);
        assert!(
            matches!(res, Err(StreamError::RoutingTopKExceedsStackBound { .. })),
            "expected RoutingTopKExceedsStackBound, got {res:?}"
        );
        for &exp in &too_many {
            assert_eq!(
                coord.residency().peek(LayerIdx::new(0), exp),
                Residency::Absent,
                "cancelled repair ticket for expert {} must not remain in Residency::Loading",
                exp.get()
            );
        }

        // Subsequent valid 4-expert repair must succeed across all slots (proving 0 leaked pins).
        let small: Vec<ExpertId> = (0..4).map(ExpertId::new).collect();
        let pending = coord
            .begin_layer_repairs(LayerIdx::new(0), &small)
            .expect("valid repair after rollback must succeed");
        coord
            .complete_layer_repairs(&pending)
            .expect("complete valid repair");
    }

    #[test]
    fn test_io_pool_backpressure_fails_fast_when_shut_down() {
        let slot_pool: Arc<dyn crate::SlotPool> =
            Arc::new(VulkanSlotPool::new(4, 256).expect("host slot pool"));
        let empty_st = Arc::new(
            flm_safetensors::SafeTensors::from_bytes([2u8, 0, 0, 0, 0, 0, 0, 0, b'{', b'}'])
                .expect("minimal safetensors"),
        );
        let store = Arc::new(ExpertStore::new(empty_st));
        let pool = crate::IoPool::with_max_queue_size(store, slot_pool, 1, 1);
        pool.request_shutdown();
        let ticket = DUMMY_TICKET;
        let submit_res = pool.submit(ticket);
        assert!(
            matches!(submit_res, Err(StreamError::IoTask(_))),
            "submitting to shut-down IoPool must return Err(StreamError::IoTask), got {submit_res:?}"
        );
    }
}
