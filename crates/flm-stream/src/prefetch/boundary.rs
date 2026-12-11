//! Token-boundary lookahead prefetch across every staged consumer layer (`L100.A.1`).
//!
//! At the token boundary the prerouter stages one prediction per consumer layer. Instead of
//! ticketing only the nearest `prefetch_depth` layers,
//! [`PrefetchCoordinator::issue_boundary_prefetch`] walks the staged layers nearest-first and
//! issues [`Priority::Normal`] tickets for each layer's absent predicted experts while the layer's
//! slot region — its private partition, or the whole pool when the arena is unpartitioned — keeps a
//! reserve of slots that are neither loading nor pinned. That reserve is what lets
//! [`Priority::High`] demand repairs land without waiting behind a speculative load.

use flm_common::{ExpertId, LayerIdx};

use super::{DEFAULT_ROUTING_TOP_K, MoePrefetchStrategy, PrefetchCoordinator, StreamMode};
use crate::{
    error::Result,
    io::DEFAULT_QUEUE_CAPACITY,
    prefetch_plan::{DUMMY_TICKET, MAX_STACK_LAYER_EXPERTS},
    residency::{Priority, Residency, ResidencyManager, Ticket},
};

/// Minimum number of slots per slot region reserved for router demand repairs.
///
/// Token-boundary prefetch leaves these slots neither loading nor pinned, so one full router
/// `top_k` of demand repairs always finds room. The effective reserve is the larger of this floor
/// and the coordinator's `routing_top_k`.
pub const PREFETCH_SLOT_RESERVE: usize = DEFAULT_ROUTING_TOP_K;

/// Upper bound on the tickets one token-boundary batch submits.
///
/// Equals the default I/O queue capacity so `IoPool::submit_batch` never parks the decode thread
/// on queue backpressure; layers beyond the bound are left to the in-token lookahead.
pub const MAX_BOUNDARY_PREFETCH_TICKETS: usize = DEFAULT_QUEUE_CAPACITY;

/// Contiguous slot range `[start, end)` a layer's tickets are drawn from.
#[derive(Debug, Clone, Copy)]
struct SlotRegion {
    start: usize,
    end: usize,
}

impl SlotRegion {
    /// The layer's private partition, or the whole admitted pool when the arena is unpartitioned.
    fn for_layer(residency: &ResidencyManager, layer: LayerIdx) -> Self {
        let num_slots = residency.num_slots();
        match residency.layer_partition(layer) {
            Some(partition) => Self {
                start: partition.base().get().min(num_slots),
                end: partition.end().min(num_slots),
            },
            None => Self {
                start: 0,
                end: num_slots,
            },
        }
    }

    const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Slots this region holds back from speculative prefetch: `reserve`, capped at half the
    /// region so small partitions still prefetch something.
    const fn reserve(self, reserve: usize) -> usize {
        let half = self.len() >> 1;
        if reserve < half { reserve } else { half }
    }

    /// Slots in the region that a [`Priority::Normal`] request can take: neither loading nor
    /// occupied by a pinned expert.
    fn claimable_slots(self, residency: &ResidencyManager) -> usize {
        (self.start..self.end)
            .filter(|&idx| {
                let loading = residency
                    .slot_loading
                    .get(idx)
                    .is_none_or(|&loading| loading);
                let pinned = residency
                    .slot_occupants
                    .get(idx)
                    .and_then(|occupant| *occupant)
                    .is_some_and(|(layer, expert)| residency.is_key_pinned(layer, expert));
                !loading && !pinned
            })
            .count()
    }
}

impl PrefetchCoordinator {
    /// Issue token-boundary lookahead tickets for every staged consumer layer in `predicted`.
    ///
    /// `predicted` holds `(layer, expert)` pairs grouped by layer in ascending layer order, so the
    /// nearest consumer layer is served first. Each layer is ticketed for as many of its absent
    /// predicted experts as fit into its slot region above the region's reserve
    /// ([`PREFETCH_SLOT_RESERVE`] or the router `top_k`, whichever is larger, capped at half the
    /// region), and the batch as a whole stops at [`MAX_BOUNDARY_PREFETCH_TICKETS`]. Predicted
    /// experts that are already resident are pinned (`pin_predicted`) or held for the duration of
    /// the layer's requests so the batch never evicts its own predictions.
    ///
    /// Returns the number of tickets issued.
    ///
    /// # Errors
    /// Returns [`crate::error::StreamError`] when slot acquisition or ticket submission fails. The
    /// failing layer's tickets are cancelled; tickets of earlier layers stay in flight.
    pub fn issue_boundary_prefetch(&mut self, predicted: &[(LayerIdx, ExpertId)]) -> Result<usize> {
        self.sync_from_shared_residency();
        if matches!(self.mode, StreamMode::Resident | StreamMode::SoftMiss)
            || self.strategy == MoePrefetchStrategy::Disabled
            || self.prefetch_depth == 0
            || self.residency.is_fully_resident()
        {
            return Ok(0);
        }
        let outcome = self.walk_boundary_layers(predicted);
        self.sync_to_shared_residency();
        outcome
    }

    fn walk_boundary_layers(&mut self, predicted: &[(LayerIdx, ExpertId)]) -> Result<usize> {
        let reserve = PREFETCH_SLOT_RESERVE.max(self.routing_top_k);
        let batch_ceiling = self
            .io_pool
            .as_ref()
            .map_or(MAX_BOUNDARY_PREFETCH_TICKETS, |io| {
                io.queue_capacity().max(MAX_BOUNDARY_PREFETCH_TICKETS)
            });
        let mut issued_total = 0usize;
        for layer_group in predicted.chunk_by(|lhs, rhs| lhs.0 == rhs.0) {
            let ticket_cap = batch_ceiling.saturating_sub(issued_total);
            if ticket_cap == 0 {
                break;
            }
            let Some(&(layer, _)) = layer_group.first() else {
                continue;
            };
            if self.residency.is_layer_fully_resident(layer.get()) {
                continue;
            }
            issued_total += self.issue_boundary_layer(layer, layer_group, reserve, ticket_cap)?;
        }
        Ok(issued_total)
    }

    /// Pin the layer's resident predictions, then ticket its absent predictions within the
    /// region budget. Pins taken only for the duration of the requests are released afterwards.
    fn issue_boundary_layer(
        &mut self,
        layer: LayerIdx,
        layer_group: &[(LayerIdx, ExpertId)],
        reserve: usize,
        ticket_cap: usize,
    ) -> Result<usize> {
        let region = SlotRegion::for_layer(&self.residency, layer);
        let free_in_layer_region = region
            .len()
            .saturating_sub(self.residency.layer_resident_count(layer.get()));
        let limit = region
            .claimable_slots(&self.residency)
            .saturating_sub(region.reserve(reserve))
            .min(free_in_layer_region)
            .min(ticket_cap)
            .min(MAX_STACK_LAYER_EXPERTS);
        if limit == 0 {
            return Ok(0);
        }

        let mut held_pins = [ExpertId::new(0); MAX_STACK_LAYER_EXPERTS];
        let mut held_count = 0usize;
        for &(_, expert) in layer_group.iter().take(MAX_STACK_LAYER_EXPERTS) {
            if !self.residency.is_pinned(layer, expert)
                && !matches!(self.residency.peek(layer, expert), Residency::Absent)
            {
                self.residency.pin_single(layer, expert);
                if let Some(dst) = held_pins.get_mut(held_count) {
                    *dst = expert;
                    held_count += 1;
                }
            }
        }

        let outcome = self.request_boundary_tickets(layer, layer_group, limit);

        if let Some(held) = held_pins.get(..held_count) {
            self.residency.unpin_layer_experts(layer, held);
        }
        outcome
    }

    /// Request up to `limit` tickets for the layer's absent predicted experts and hand the batch
    /// to the I/O pool. On a slot-acquisition error every ticket of this batch is cancelled.
    fn request_boundary_tickets(
        &mut self,
        layer: LayerIdx,
        layer_group: &[(LayerIdx, ExpertId)],
        limit: usize,
    ) -> Result<usize> {
        let mut tickets = [DUMMY_TICKET; MAX_STACK_LAYER_EXPERTS];
        let mut ticket_count = 0usize;
        for &(_, expert) in layer_group {
            if ticket_count >= limit {
                break;
            }
            if !matches!(self.residency.peek(layer, expert), Residency::Absent) {
                continue;
            }
            match self
                .residency
                .request_single(layer, expert, Priority::Normal)
            {
                Ok(Some(ticket)) => {
                    let key = (layer, expert);
                    self.active_prefetches.insert(key, ticket);
                    self.prefetched_keys.insert(key);
                    if let Some(dst) = tickets.get_mut(ticket_count) {
                        *dst = ticket;
                        ticket_count += 1;
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    if let Some(issued) = tickets.get(..ticket_count) {
                        self.cancel_boundary_tickets(issued);
                    }
                    return Err(err);
                }
            }
        }
        if let Some(issued) = tickets.get(..ticket_count) {
            self.submit_boundary_tickets(issued)?;
        }
        Ok(ticket_count)
    }

    fn cancel_boundary_tickets(&mut self, tickets: &[Ticket]) {
        for &ticket in tickets {
            let key = (ticket.layer, ticket.expert);
            self.active_prefetches.remove(&key);
            self.prefetched_keys.remove(&key);
            self.residency.cancel_ticket(ticket);
        }
    }

    /// Submit the batch to the I/O pool, or complete it in place when no pool is attached.
    fn submit_boundary_tickets(&mut self, tickets: &[Ticket]) -> Result<()> {
        if tickets.is_empty() {
            return Ok(());
        }
        if let Some(pool) = &self.io_pool {
            return pool.submit_batch(tickets);
        }
        let slot_bytes = self.slot_pool.slot_bytes() as u64;
        for &ticket in tickets {
            self.residency.metrics_mut().bytes_loaded += slot_bytes;
            self.residency.complete_ticket(ticket);
        }
        Ok(())
    }

    /// `true` while at least one lookahead ticket for `layer` — token-boundary or in-token — is
    /// still in flight. The in-token lookahead in `advance_record` skips such layers so a layer is
    /// never ticketed twice within one token (`L100.A.2`).
    #[must_use]
    pub fn has_active_prefetch_for_layer(&self, layer: LayerIdx) -> bool {
        self.active_prefetches
            .keys()
            .any(|(ticket_layer, _)| ticket_layer == layer)
    }
}
