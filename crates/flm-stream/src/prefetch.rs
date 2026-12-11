//! Prerouter lookahead prefetch coordinator and execution mode dispatch.
//!
//! Implements `docs/design/gpu_and_streaming.md` §7.5 and §7.6: issuing token `t` expert requests asynchronously
//! during token `t-1` compute, with synchronous repair under misprediction.

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};

use crate::{
    error::Result,
    io::IoPool,
    options::StreamOptions,
    prefetch_depth::PrefetchDepthController,
    residency::{Priority, Residency, ResidencyManager, Ticket},
    residency_lut::{DenseExpertMap, DenseExpertSet},
    slots::SlotPool,
};

/// Default number of top predicted experts to speculatively prefetch per layer (`docs/design/web_engine.md` §9.1).
pub const DEFAULT_LOOKAHEAD_TOP_K: usize = 10;
/// Router `top_k` assumed by [`PrefetchCoordinator`] until `set_routing_top_k` supplies the model's value.
pub const DEFAULT_ROUTING_TOP_K: usize = 8;

pub use crate::prefetch_plan::{
    DUMMY_TICKET, MAX_STACK_LAYER_EXPERTS, PendingLayerRepair, predict_lookahead_gate_top_k,
};
/// Token-boundary budgeted prefetch across every staged consumer layer (`L100.A.1`).
pub mod boundary;
/// Cross-token grace pin tracker for MoE expert residency (`L100.A.4`).
pub mod grace_pin;
pub use grace_pin::GracePinTracker;
/// Partitioned execution plan for Windowed LBA-Ordered CSR Expert Streaming (`Class S` §3.8).
pub mod csr;
pub use csr::WindowedCsrExpertPlan;
/// Lookahead gate projection and speculative prefetch scheduling (`L48.1`).
pub mod gate;
/// Canonical CLI / config wire name for [`MoePrefetchStrategy::Disabled`].
pub const STRATEGY_NAME_DISABLED: &str = "disabled";

/// Canonical CLI / config wire name for [`MoePrefetchStrategy::LookaheadGate`].
pub const STRATEGY_NAME_LOOKAHEAD_GATE: &str = "lookahead-gate";

/// Canonical CLI / config wire name for [`MoePrefetchStrategy::AsyncEarlyGate`].
pub const STRATEGY_NAME_ASYNC_EARLY_GATE: &str = "early-async";

/// Alternate CLI / config wire name for [`MoePrefetchStrategy::Disabled`] (`L103.H.3`).
pub const STRATEGY_ALIAS_NONE: &str = "none";

/// Alternate CLI / config wire name for [`MoePrefetchStrategy::LookaheadGate`] (`L103.H.3`).
pub const STRATEGY_ALIAS_DEPTH_1: &str = "depth-1";

/// Alternate CLI / config wire name for [`MoePrefetchStrategy::AsyncEarlyGate`].
pub const STRATEGY_ALIAS_ASYNC_EARLY_GATE: &str = "async-early-gate";

/// Alternate CLI / config wire name for [`MoePrefetchStrategy::AsyncEarlyGate`] (`L103.H.3`).
pub const STRATEGY_ALIAS_ADAPTIVE: &str = "adaptive";

/// Cross-layer speculative MoE expert prefetching strategy (`docs/design/web_engine.md` §9.1, `L48.1`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "kebab-case")]
pub enum MoePrefetchStrategy {
    /// Baseline synchronous on-demand LRU slot population at layer `L` router evaluation.
    Disabled,
    /// Cross-layer speculative gate lookahead: projects pre-MLP hidden state `h_L` at layer `L`
    /// against layer `L+1`'s resident gate matrix `W_gate^(L+1)` to predict top-K experts for
    /// layer `L+1` before layer `L` MLPs execute, scheduling non-blocking transfers into free LRU slots.
    #[default]
    LookaheadGate,
    /// Intra-layer early asynchronous gate projection and non-blocking DMA slot warmup.
    AsyncEarlyGate,
}

impl MoePrefetchStrategy {
    /// Return the static wire string representation without formatting overhead.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => STRATEGY_NAME_DISABLED,
            Self::LookaheadGate => STRATEGY_NAME_LOOKAHEAD_GATE,
            Self::AsyncEarlyGate => STRATEGY_NAME_ASYNC_EARLY_GATE,
        }
    }

    /// Whether speculative lookahead prefetching is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

impl core::fmt::Display for MoePrefetchStrategy {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

fn config_err(msg: impl Into<String>) -> crate::error::StreamError {
    crate::error::StreamError::Core(flm_common::Error::Config(msg.into()))
}

impl core::str::FromStr for MoePrefetchStrategy {
    type Err = crate::error::StreamError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim() {
            STRATEGY_NAME_DISABLED | STRATEGY_ALIAS_NONE => Ok(Self::Disabled),
            STRATEGY_NAME_LOOKAHEAD_GATE | STRATEGY_ALIAS_DEPTH_1 => Ok(Self::LookaheadGate),
            STRATEGY_NAME_ASYNC_EARLY_GATE
            | STRATEGY_ALIAS_ASYNC_EARLY_GATE
            | STRATEGY_ALIAS_ADAPTIVE => Ok(Self::AsyncEarlyGate),
            other => Err(config_err(format!(
                "unknown MoePrefetchStrategy '{other}'; expected '{STRATEGY_NAME_DISABLED}' ('{STRATEGY_ALIAS_NONE}'), '{STRATEGY_NAME_LOOKAHEAD_GATE}' ('{STRATEGY_ALIAS_DEPTH_1}'), or '{STRATEGY_NAME_ASYNC_EARLY_GATE}' ('{STRATEGY_ALIAS_ADAPTIVE}')"
            ))),
        }
    }
}

pub use flm_common::policy::{
    LayerRoutingSummary, TOKEN_ROUTING_SUMMARY_BYTES, TOKEN_ROUTING_SUMMARY_MOE_LAYERS,
    TokenRoutingSummary,
};

/// Streaming execution mode controlling router prediction vs verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamMode {
    /// Verify mode (default): the actual router executes on GPU. Speculatively prefetched
    /// experts are used on hit; unpredicted misses trigger synchronous repair loads.
    /// Model output is mathematically identical to the fully resident path.
    #[default]
    Verify,
    /// Soft-miss mode (`L103.B.1`): single-submission GPU-autonomous decode loop. Uncached
    /// experts route to the zeroed overflow slot with energy-preserving hit-weight scaling
    /// (`beta_hit`) and shared-expert residual compensation while background prefetches
    /// populate `SlotPool` for token `t + 1`.
    SoftMiss,
    /// Replace mode: the prerouter's predicted expert set is executed directly.
    /// Eliminates all potential I/O stalls at the cost of slight prediction divergence.
    Replace,
    /// Resident mode: all experts are kept resident in memory (non-streaming baseline).
    Resident,
}

/// Coordinates prerouter lookahead prefetching, pinning, and synchronous repair.
#[derive(Debug, Clone)]
pub struct PrefetchCoordinator {
    residency: ResidencyManager,
    shared_residency: Option<Arc<std::sync::RwLock<ResidencyManager>>>,
    session_pin_id: u64,
    base_slot_occupants: Vec<Option<(LayerIdx, ExpertId)>>,
    base_slot_loading: Vec<bool>,
    last_synced_shared_gen: u64,
    io_pool: Option<Arc<IoPool>>,
    slot_pool: Arc<dyn SlotPool>,
    mode: StreamMode,
    strategy: MoePrefetchStrategy,
    pin_predicted: bool,
    soft_miss_async_slot_repair: bool,
    prefetch_depth: usize,
    routing_top_k: usize,
    active_prefetches: DenseExpertMap<Ticket>,
    active_timeline_repairs: Vec<Ticket>,
    active_sync_repairs: Vec<crate::residency::TicketId>,
    prefetched_keys: DenseExpertSet,
    grace_pins: GracePinTracker,
    depth_controller: PrefetchDepthController,
    prerouter_consumer_mask: [u64; 4],
}

/// Maximum number of MoE layers in the compact end-of-token routing summary (`40` layers on `edge0-35b`, `L115.A.4`).
pub const COMPACT_TOKEN_ROUTING_SUMMARY_LAYERS: usize = 40;
/// Number of selected `expert_ids` per layer in the compact routing summary (`8`, `L115.A.4`).
pub const COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K: usize = 8;
/// Exact byte size of the compact device-side `TokenRoutingSummary` piggybacked onto `await_token_readback` (`40 * 8 * 4 = 1,280` bytes, `L115.A.4`).
pub const COMPACT_TOKEN_ROUTING_SUMMARY_BYTES: usize =
    COMPACT_TOKEN_ROUTING_SUMMARY_LAYERS * COMPACT_TOKEN_ROUTING_SUMMARY_TOP_K * size_of::<u32>();
/// Maximum number of background `SoftMiss` slot promotions issued per token (`L115.A.4`).
pub const MAX_SOFT_MISS_PROMOTIONS_PER_TOKEN: usize = 8;

impl PrefetchCoordinator {
    /// Create a new `PrefetchCoordinator` with an active I/O pool.
    #[must_use]
    pub fn new(
        residency: ResidencyManager,
        io_pool: Arc<IoPool>,
        slot_pool: Arc<dyn SlotPool>,
        options: &StreamOptions,
    ) -> Self {
        Self::with_optional_io(residency, Some(io_pool), slot_pool, options)
    }

    /// Create a lightweight `PrefetchCoordinator` configured for `mode` (`StreamMode::SoftMiss` or `StreamMode::Verify`, `L103.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if slot pool initialization fails.
    pub fn with_stream_mode(prefetch_depth: usize, mode: StreamMode) -> Result<Self> {
        let residency = ResidencyManager::new(64);
        let slot_pool: Arc<dyn SlotPool> =
            Arc::new(crate::slots::VulkanSlotPool::new_host(64, 64)?);
        let options = StreamOptions {
            mode,
            prefetch_depth,
            pin_predicted: false,
            soft_miss_async_slot_repair: true,
            ..StreamOptions::default()
        };
        let mut coord = Self::with_optional_io(residency, None, slot_pool, &options);
        coord.mode = mode;
        Ok(coord)
    }

    /// Enable or disable background `IoPool` slot promotion on `SoftMiss` token-end routing summaries (`L115.A.4`).
    pub const fn set_soft_miss_async_slot_repair(&mut self, enabled: bool) {
        self.soft_miss_async_slot_repair = enabled;
    }

    /// Whether background `IoPool` slot promotion on `SoftMiss` token-end routing summaries is enabled (`L115.A.4`).
    #[must_use]
    pub const fn soft_miss_async_slot_repair(&self) -> bool {
        self.soft_miss_async_slot_repair
    }

    /// Retire all completed background `SoftMiss` slot promotions into `ResidencyManager` and `DeviceResidencyLut` (`L115.A.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if an `IoPool` transfer failed.
    pub fn complete_all_soft_miss_repairs(&mut self) -> Result<usize> {
        let count = self.active_prefetches.len();
        if count > 0 {
            self.flush_active_prefetches()?;
            self.sync_to_shared_residency();
        }
        Ok(count)
    }

    /// Submit a single prefetch or repair [`Ticket`] to the attached [`IoPool`] (`L168.A.9`).
    ///
    /// # Errors
    /// Returns [`crate::error::StreamError::InvalidArgument`] if no [`IoPool`] is attached,
    /// or propagates the [`IoPool::submit`] error after cancelling the ticket.
    pub fn submit_ticket(&mut self, ticket: Ticket) -> Result<()> {
        let Some(pool) = &self.io_pool else {
            self.residency.cancel_ticket(ticket);
            self.sync_to_shared_residency();
            return Err(crate::error::StreamError::InvalidArgument(
                "PrefetchCoordinator::submit_ticket requires an attached IoPool".to_owned(),
            ));
        };
        if let Err(err) = pool.submit(ticket) {
            self.residency.cancel_ticket(ticket);
            self.sync_to_shared_residency();
            return Err(err);
        }
        self.active_prefetches
            .insert((ticket.layer, ticket.expert), ticket);
        self.prefetched_keys.insert((ticket.layer, ticket.expert));
        Ok(())
    }

    /// Synchronize device-side `moe.device_topk_indices` for `layer` onto host residency and promote misses (`L168.A.9`).
    ///
    /// # Errors
    /// Returns [`crate::error::StreamError`] if completing in-flight prefetches or submitting repair tickets fails.
    pub fn sync_host_routing(
        &mut self,
        layer: LayerIdx,
        device_topk_indices: &[u32],
    ) -> Result<usize> {
        crate::eval::sync_host_routing(self, layer, device_topk_indices)
    }

    /// Feed piggybacked end-of-token `(layer_idx, expert_ids)` routing selections into `ResidencyManager`
    /// and non-blocking background `IoPool` slot promotion between tokens (`L115.A.4`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `IoPool` submission fails.
    pub fn record_and_promote_soft_miss_token_routing(
        &mut self,
        layer_routing: &[(LayerIdx, &[u32])],
    ) -> Result<usize> {
        self.complete_all_soft_miss_repairs()?;
        let mut promoted = 0usize;
        let max_k = layer_routing
            .iter()
            .fold(0usize, |acc, (_, ids)| acc.max(ids.len()));
        for k in 0..max_k {
            for &(layer, expert_ids) in layer_routing {
                let Some(&exp_u32) = expert_ids.get(k) else {
                    continue;
                };
                let expert = ExpertId::new(exp_u32 as usize);
                match self.residency.lookup(layer, expert) {
                    Residency::Resident(_) => {
                        let key = (layer, expert);
                        if !self.prefetched_keys.is_empty() && self.prefetched_keys.remove(&key) {
                            self.record_prefetch_hit_for_layer(layer);
                        }
                    }
                    Residency::Loading(_) => {}
                    Residency::Absent => {
                        if self.soft_miss_async_slot_repair
                            && promoted < MAX_SOFT_MISS_PROMOTIONS_PER_TOKEN
                            && let Ok(Some(ticket)) =
                                self.residency
                                    .request_single(layer, expert, Priority::Normal)
                        {
                            self.record_sync_repair_tickets(core::slice::from_ref(&ticket));
                            if self.io_pool.is_some() {
                                self.submit_ticket(ticket)?;
                            } else {
                                let slot_bytes = self.slot_pool.slot_bytes() as u64;
                                self.residency.metrics_mut().bytes_loaded += slot_bytes;
                                self.residency.complete_ticket(ticket);
                            }
                            promoted = promoted.saturating_add(1);
                        }
                    }
                }
            }
        }
        self.sync_to_shared_residency();
        Ok(promoted)
    }

    /// Enqueue background prefetch repairs for every missed `(layer, expert)` recorded in a `TokenRoutingSummary` (`L103.B.1`).
    pub fn enqueue_soft_miss_repairs(
        &mut self,
        summary: &TokenRoutingSummary,
        residency: &ResidencyManager,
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
                    if residency.get_resident_slot(layer, expert).is_none() {
                        self.prefetched_keys.insert((layer, expert));
                        enqueued = enqueued.saturating_add(1);
                    }
                }
            }
        }
        enqueued
    }

    /// Create a new `PrefetchCoordinator` with optional I/O pool.
    #[must_use]
    pub fn with_optional_io(
        mut residency: ResidencyManager,
        io_pool: Option<Arc<IoPool>>,
        slot_pool: Arc<dyn SlotPool>,
        options: &StreamOptions,
    ) -> Self {
        residency.sync_pread_cache_stats(io_pool.as_deref());
        let mode = if io_pool.is_none() && options.mode != StreamMode::SoftMiss {
            StreamMode::Resident
        } else {
            options.mode
        };
        Self {
            residency,
            shared_residency: None,
            session_pin_id: 0,
            base_slot_occupants: Vec::new(),
            base_slot_loading: Vec::new(),
            last_synced_shared_gen: 0,
            io_pool,
            slot_pool,
            mode,
            strategy: MoePrefetchStrategy::LookaheadGate,
            pin_predicted: options.pin_predicted,
            soft_miss_async_slot_repair: options.soft_miss_async_slot_repair,
            prefetch_depth: options.prefetch_depth,
            routing_top_k: DEFAULT_ROUTING_TOP_K,
            active_prefetches: DenseExpertMap::new(),
            active_timeline_repairs: Vec::with_capacity(MAX_STACK_LAYER_EXPERTS * 2),
            active_sync_repairs: Vec::new(),
            prefetched_keys: DenseExpertSet::new(),
            grace_pins: GracePinTracker::new(),
            depth_controller: PrefetchDepthController::with_initial_depth(options.prefetch_depth),
            prerouter_consumer_mask: [0u64; 4],
        }
    }

    /// Set execution mode (`Verify`, `SoftMiss`, `Replace`, or `Resident`).
    pub const fn set_mode(&mut self, mode: StreamMode) {
        self.mode = mode;
    }

    /// Current execution mode.
    #[must_use]
    pub const fn mode(&self) -> StreamMode {
        self.mode
    }

    /// Set cross-layer MoE prefetch strategy (`Disabled`, `LookaheadGate`, `AsyncEarlyGate`).
    pub const fn set_strategy(&mut self, strategy: MoePrefetchStrategy) {
        self.strategy = strategy;
    }

    /// Current cross-layer MoE prefetch strategy.
    #[must_use]
    pub const fn strategy(&self) -> MoePrefetchStrategy {
        self.strategy
    }

    /// Configure the router `top_k` (experts activated per token per layer) from the model's
    /// routing config so the in-flight lookahead budget becomes `prefetch_depth * top_k`
    /// instead of the [`DEFAULT_ROUTING_TOP_K`] assumption.
    /// # Errors
    /// Returns [`crate::StreamError::InvalidArgument`] for `top_k == 0` and
    /// [`crate::StreamError::RoutingTopKExceedsStackBound`] when `top_k` is larger than
    /// [`MAX_STACK_LAYER_EXPERTS`], the fixed-size stack ticket array every prefetch batch
    /// is staged in.
    pub fn set_routing_top_k(&mut self, top_k: usize) -> Result<()> {
        if top_k == 0 {
            return Err(crate::error::StreamError::InvalidArgument(
                "router top_k must be non-zero".to_owned(),
            ));
        }
        if top_k > MAX_STACK_LAYER_EXPERTS {
            return Err(crate::error::StreamError::RoutingTopKExceedsStackBound {
                top_k,
                max_stack: MAX_STACK_LAYER_EXPERTS,
            });
        }
        self.routing_top_k = top_k;
        Ok(())
    }

    /// Router `top_k` currently used to size the lookahead budget.
    #[must_use]
    pub const fn routing_top_k(&self) -> usize {
        self.routing_top_k
    }

    /// Reference to the underlying residency manager.
    #[must_use]
    pub const fn residency(&self) -> &ResidencyManager {
        &self.residency
    }

    /// Mutable reference to the residency manager.
    pub const fn residency_mut(&mut self) -> &mut ResidencyManager {
        &mut self.residency
    }

    fn drain_in_flight_tickets(&mut self) -> Result<()> {
        let mut first_err: Option<crate::error::StreamError> = None;
        if let Err(err) = self.poll_timeline_repairs() {
            first_err.get_or_insert(err);
        }
        if !self.active_timeline_repairs.is_empty() {
            let remaining = core::mem::take(&mut self.active_timeline_repairs);
            if let Some(pool) = &self.io_pool {
                match pool.wait_tickets(&remaining) {
                    Ok((wait_nanos, bytes)) => {
                        self.residency.metrics_mut().io_wait_nanos += wait_nanos;
                        self.residency.metrics_mut().bytes_loaded += bytes;
                        for ticket in remaining {
                            self.residency.complete_ticket(ticket);
                        }
                    }
                    Err(err) => {
                        for ticket in remaining {
                            self.residency.unpin_single(ticket.layer, ticket.expert);
                            self.residency.cancel_ticket(ticket);
                        }
                        first_err.get_or_insert(err);
                    }
                }
                self.residency.sync_pread_cache_stats(Some(pool));
            } else {
                for ticket in remaining {
                    self.residency.cancel_ticket(ticket);
                }
            }
        }
        if !self.active_prefetches.is_empty()
            && let Err(err) = self.flush_active_prefetches()
        {
            first_err.get_or_insert(err);
        }
        if !self.residency.loading_keys.is_empty() {
            self.residency
                .finish_or_cancel_loading_tickets(self.io_pool.as_deref());
        }
        first_err.map_or(Ok(()), Err)
    }

    fn prune_evicted_prefetched_keys(&mut self) {
        if self.prefetched_keys.is_empty() {
            return;
        }
        let residency = &mut self.residency;
        let pin_predicted = self.pin_predicted;
        self.prefetched_keys.retain(|&(layer, expert)| {
            if residency.get_resident_slot(layer, expert).is_some() {
                true
            } else {
                if pin_predicted {
                    residency.unpin_layer_experts(layer, &[expert]);
                }
                false
            }
        });
    }

    /// Retire all in-flight speculative prefetch, timeline-gated repair, and background `SoftMiss`
    /// promotion tickets held by this coordinator while merging cleanly with `shared_residency`.
    pub fn settle_in_flight_tickets(&mut self) {
        if let Err(err) = self.drain_in_flight_tickets() {
            tracing::warn!(%err, "In-flight ticket failed while settling PrefetchCoordinator");
        }
        self.prefetched_keys.clear();
        self.sync_to_shared_residency();
    }

    /// Pin `(layer, expert)` for `session_id` on both local and shared [`ResidencyManager`] (`L83.F.1`).
    pub fn pin_for_session(
        &mut self,
        session_id: impl crate::residency::SessionPinScope,
        layer: LayerIdx,
        expert: ExpertId,
    ) {
        self.sync_from_shared_residency();
        self.residency.pin_for_session(session_id, layer, expert);
        self.sync_to_shared_residency();
    }

    /// Unpin `(layer, expert)` for `session_id` on both local and shared [`ResidencyManager`] (`L83.F.1`).
    pub fn unpin_for_session(
        &mut self,
        session_id: impl crate::residency::SessionPinScope,
        layer: LayerIdx,
        expert: ExpertId,
    ) {
        self.sync_from_shared_residency();
        self.residency.unpin_for_session(session_id, layer, expert);
        self.sync_to_shared_residency();
    }

    /// Clear all pins held by `session_id` on both local and shared [`ResidencyManager`] (`L83.F.1`).
    pub fn clear_pins_for_session(&mut self, session_id: impl crate::residency::SessionPinScope) {
        self.sync_from_shared_residency();
        self.residency.clear_pins_for_session(session_id);
        self.sync_to_shared_residency();
    }

    /// Reference to the underlying slot pool.
    #[must_use]
    pub const fn slot_pool(&self) -> &Arc<dyn SlotPool> {
        &self.slot_pool
    }

    /// Reference to the underlying IO pool if attached.
    #[must_use]
    pub const fn io_pool(&self) -> Option<&Arc<IoPool>> {
        self.io_pool.as_ref()
    }

    /// Dynamically shrink admitted slot capacity down to `target_slots` on both [`ResidencyManager`]
    /// and [`SlotPool`] (`L75.G.2`).
    /// Drains all in-flight `IoPool` prefetches and repairs before shrinking so no worker writes
    /// to truncated or migrated slots, and transitions `Resident` to `Verify` when no longer full.
    /// # Errors
    /// Returns `StreamError` if draining in-flight tickets, slot migration, or eviction fails.
    pub fn shrink_to(&mut self, target_slots: usize) -> Result<usize> {
        self.sync_from_shared_residency();
        if target_slots.max(crate::tuning::MIN_SLOTS) >= self.residency.num_slots() {
            let cap = self.residency.num_slots();
            self.slot_pool.set_admitted(cap);
            return Ok(cap);
        }
        let result = self.drain_in_flight_tickets().and_then(|()| {
            self.residency
                .shrink_to_with_pool(target_slots, self.slot_pool.as_ref())
        });
        self.prune_evicted_prefetched_keys();
        if result.is_ok()
            && !self.residency.is_fully_resident()
            && self.mode == StreamMode::Resident
        {
            self.mode = StreamMode::Verify;
        }
        self.sync_to_shared_residency();
        result
    }

    /// Restore admitted slot capacity back to the baseline pool size (`L75.G.2`).
    /// # Errors
    /// Returns `StreamError` if capacity restoration fails.
    pub fn restore_base_slot_pool_cap(&mut self) -> Result<usize> {
        self.sync_from_shared_residency();
        let cap = self.residency.restore_base_slot_pool_cap()?;
        self.slot_pool.set_admitted(cap);
        self.sync_to_shared_residency();
        Ok(cap)
    }

    fn pin_existing_predicted_experts(
        &mut self,
        predicted: &[(LayerIdx, ExpertId)],
        max_pins: usize,
        temp_pinned: &mut [(LayerIdx, ExpertId); MAX_STACK_LAYER_EXPERTS],
    ) -> (usize, bool) {
        let mut temp_pinned_count = 0usize;
        let mut permanent_pins_changed = false;
        for &(layer, expert) in predicted.iter().take(max_pins.min(MAX_STACK_LAYER_EXPERTS)) {
            if self.residency.is_layer_fully_resident(layer.get()) {
                continue;
            }
            if !matches!(self.residency.peek(layer, expert), Residency::Absent) {
                if self.pin_predicted {
                    let was_pinned = if self.session_pin_id != 0 {
                        self.residency
                            .is_pinned_by_session(self.session_pin_id, layer, expert)
                    } else {
                        self.residency.is_pinned(layer, expert)
                    };
                    if !was_pinned {
                        self.residency.pin_single(layer, expert);
                        permanent_pins_changed = true;
                    }
                    self.prefetched_keys.insert((layer, expert));
                } else if !self.residency.is_pinned(layer, expert) {
                    self.residency.pin_single(layer, expert);
                    if let Some(dst) = temp_pinned.get_mut(temp_pinned_count) {
                        *dst = (layer, expert);
                        temp_pinned_count += 1;
                    }
                }
            }
        }
        (temp_pinned_count, permanent_pins_changed)
    }

    fn rollback_lookahead_prefetch(
        &mut self,
        temp_pinned: &[(LayerIdx, ExpertId)],
        issued_tickets: &[Ticket],
    ) {
        self.residency.unpin(temp_pinned);
        for &t in issued_tickets {
            let k = (t.layer, t.expert);
            self.active_prefetches.remove(&k);
            if self.prefetched_keys.remove(&k) && self.pin_predicted {
                self.residency.unpin_layer_experts(t.layer, &[t.expert]);
            }
            self.residency.cancel_ticket(t);
        }
        self.sync_to_shared_residency();
    }

    /// Issue lookahead prefetch for token `t` based on predictions from token `t-1`.
    /// # Errors
    /// Returns [`crate::error::StreamError`] if prefetch slot allocation or ticket submission fails.
    pub fn issue_lookahead_prefetch(
        &mut self,
        predicted: &[(LayerIdx, ExpertId)],
    ) -> Result<usize> {
        self.sync_from_shared_residency();
        if self.mode == StreamMode::Resident
            || self.strategy == MoePrefetchStrategy::Disabled
            || self.prefetch_depth == 0
            || self.residency.is_fully_resident()
        {
            return Ok(0);
        }
        if predicted.is_empty() {
            return Ok(0);
        }
        let pool_half = predicted
            .first()
            .and_then(|&(layer, _)| self.residency.layer_partition(layer))
            .map_or_else(|| self.residency.num_slots() >> 1, |p| p.len() >> 1);
        let max_in_flight = (self.prefetch_depth * self.routing_top_k).min(pool_half);
        let candidate_limit = max_in_flight
            .saturating_sub(self.active_prefetches.len())
            .min(MAX_STACK_LAYER_EXPERTS);
        if candidate_limit == 0 {
            return Ok(0);
        }

        let mut stack_tickets = [DUMMY_TICKET; MAX_STACK_LAYER_EXPERTS];
        let mut ticket_count = 0usize;
        let mut temp_pinned = [(LayerIdx::new(0), ExpertId::new(0)); MAX_STACK_LAYER_EXPERTS];
        let (temp_pinned_count, permanent_pins_changed) =
            self.pin_existing_predicted_experts(predicted, pool_half, &mut temp_pinned);

        for &(layer, expert) in predicted {
            if ticket_count >= candidate_limit {
                break;
            }
            if self.residency.is_layer_fully_resident(layer.get())
                || !matches!(self.residency.peek(layer, expert), Residency::Absent)
            {
                continue;
            }
            match self
                .residency
                .request_single(layer, expert, Priority::Normal)
            {
                Ok(Some(ticket)) => {
                    let key = (ticket.layer, ticket.expert);
                    if self.pin_predicted {
                        self.residency.pin_single(ticket.layer, ticket.expert);
                    }
                    self.active_prefetches.insert(key, ticket);
                    self.prefetched_keys.insert(key);
                    if let Some(dst) = stack_tickets.get_mut(ticket_count) {
                        *dst = ticket;
                        ticket_count += 1;
                    }
                }
                Ok(None) => {}
                Err(crate::error::StreamError::AllSlotsPinned { .. }) => {
                    break;
                }
                Err(err) => {
                    self.rollback_lookahead_prefetch(
                        temp_pinned.get(..temp_pinned_count).unwrap_or(&[]),
                        stack_tickets.get(..ticket_count).unwrap_or(&[]),
                    );
                    return Err(err);
                }
            }
        }

        if temp_pinned_count > 0
            && let Some(pins) = temp_pinned.get(..temp_pinned_count)
        {
            self.residency.unpin(pins);
        }

        if ticket_count == 0 {
            if permanent_pins_changed {
                self.sync_to_shared_residency();
            }
            return Ok(0);
        }

        if let Some(slice) = stack_tickets.get(..ticket_count) {
            if let Some(pool) = &self.io_pool {
                if let Err(err) = pool.submit_batch(slice) {
                    self.rollback_lookahead_prefetch(&[], slice);
                    return Err(err);
                }
            } else {
                let slot_bytes = self.slot_pool.slot_bytes() as u64;
                for &ticket in slice {
                    self.residency.metrics_mut().bytes_loaded += slot_bytes;
                    self.residency.complete_ticket(ticket);
                }
            }
        }
        self.sync_to_shared_residency();
        Ok(ticket_count)
    }

    /// Issue lookahead prefetch for a specific consumer layer without heap allocation.
    /// # Errors
    /// Returns `StreamError` if slot eviction or queue submission fails.
    pub fn issue_layer_prefetch(
        &mut self,
        layer: LayerIdx,
        predicted: &[ExpertId],
    ) -> Result<usize> {
        if self.mode == StreamMode::Resident
            || self.prefetch_depth == 0
            || self.residency.is_layer_fully_resident(layer.get())
        {
            return Ok(0);
        }
        let mut total_scheduled = 0usize;
        for chunk in predicted.chunks(MAX_STACK_LAYER_EXPERTS) {
            let mut stack_keys = [(layer, ExpertId::new(0)); MAX_STACK_LAYER_EXPERTS];
            for (dst, &e) in stack_keys.iter_mut().zip(chunk.iter()) {
                *dst = (layer, e);
            }
            if let Some(slice) = stack_keys.get(..chunk.len()) {
                total_scheduled += self.issue_lookahead_prefetch(slice)?;
            }
        }
        Ok(total_scheduled)
    }

    fn wait_and_complete_prefetch_slice(&mut self, prefetches: &[Ticket]) -> Result<()> {
        if prefetches.is_empty() {
            return Ok(());
        }
        if let Some(pool) = &self.io_pool {
            match pool.wait_tickets(prefetches) {
                Ok((wait_nanos, bytes)) => {
                    self.residency.metrics_mut().io_wait_nanos += wait_nanos;
                    self.residency.metrics_mut().bytes_loaded += bytes;
                    for &ticket in prefetches {
                        self.residency.complete_ticket(ticket);
                    }
                }
                Err(err) => {
                    for &ticket in prefetches {
                        self.residency.cancel_ticket(ticket);
                    }
                    return Err(err);
                }
            }
        } else {
            for &ticket in prefetches {
                self.residency.complete_ticket(ticket);
            }
        }
        Ok(())
    }

    fn flush_active_prefetches(&mut self) -> Result<()> {
        if self.active_prefetches.is_empty() {
            return Ok(());
        }
        if self.active_prefetches.len() <= MAX_STACK_LAYER_EXPERTS {
            let mut stack_prefetches = [DUMMY_TICKET; MAX_STACK_LAYER_EXPERTS];
            let mut len = 0usize;
            self.active_prefetches.retain(|_, &mut ticket| {
                if let Some(dst) = stack_prefetches.get_mut(len) {
                    *dst = ticket;
                    len += 1;
                }
                false
            });
            if let Some(slice) = stack_prefetches.get(..len) {
                return self.wait_and_complete_prefetch_slice(slice);
            }
        }
        let mut prefetches = Vec::with_capacity(self.active_prefetches.len());
        self.active_prefetches.retain(|_, &mut ticket| {
            prefetches.push(ticket);
            false
        });
        self.wait_and_complete_prefetch_slice(&prefetches)
    }

    fn flush_layer_prefetches(&mut self, layer: LayerIdx) -> Result<usize> {
        if self.active_prefetches.is_empty() {
            return Ok(0);
        }
        let mut stack_prefetches = [DUMMY_TICKET; MAX_STACK_LAYER_EXPERTS];
        let mut stack_len = 0usize;
        let mut heap_prefetches = Vec::new();
        self.active_prefetches.retain(|&(t_layer, _), &mut ticket| {
            if t_layer == layer {
                if let Some(dst) = stack_prefetches.get_mut(stack_len)
                    && heap_prefetches.is_empty()
                {
                    *dst = ticket;
                    stack_len += 1;
                } else {
                    if heap_prefetches.is_empty()
                        && let Some(slice) = stack_prefetches.get(..stack_len)
                    {
                        heap_prefetches.extend_from_slice(slice);
                    }
                    heap_prefetches.push(ticket);
                }
                false
            } else {
                true
            }
        });
        if !heap_prefetches.is_empty() {
            let count = heap_prefetches.len();
            self.wait_and_complete_prefetch_slice(&heap_prefetches)?;
            Ok(count)
        } else if stack_len > 0
            && let Some(slice) = stack_prefetches.get(..stack_len)
        {
            self.wait_and_complete_prefetch_slice(slice)?;
            Ok(stack_len)
        } else {
            Ok(0)
        }
    }

    /// Returns `true` if any of the requested `topk_indices` for `layer` is not currently
    /// [`Residency::Resident`] (or if there is an active in-flight prefetch for `layer`),
    /// meaning [`Self::resolve_layer_experts`] will wait on I/O completion.
    #[must_use]
    #[inline]
    pub fn has_missing_experts(&self, layer: LayerIdx, topk_indices: &[u32]) -> bool {
        if self.mode == StreamMode::Resident || self.residency.is_layer_fully_resident(layer.get())
        {
            return false;
        }
        for &idx in topk_indices {
            let expert_id = match usize::try_from(idx) {
                Ok(id) => ExpertId::new(id),
                Err(err) => {
                    tracing::warn!(error = %err, idx, "expert index overflow in has_missing_experts");
                    return true;
                }
            };
            if !matches!(
                self.residency.peek(layer, expert_id),
                Residency::Resident(_)
            ) {
                return true;
            }
        }
        !self.active_prefetches.is_empty()
            && self
                .active_prefetches
                .keys()
                .any(|(t_layer, _)| t_layer == layer)
    }

    /// End-of-token cleanup: record wasted prefetches and reset step state.
    pub fn end_token(&mut self) {
        self.sync_from_shared_residency();
        if let Err(err) = self.poll_timeline_repairs() {
            tracing::warn!(%err, "Failed to poll timeline repairs at end of token");
        }
        let has_timeline_gate = self
            .io_pool
            .as_ref()
            .and_then(|pool| pool.upload_gate())
            .is_some();
        if has_timeline_gate {
            if let Err(err) = self.try_complete_all_prefetches() {
                tracing::warn!(%err, "Failed to poll remaining prefetches at end of token");
            }
        } else if let Err(err) = self.flush_active_prefetches() {
            tracing::warn!(%err, "Failed to flush remaining prefetches at end of token");
        }
        let active = &self.active_prefetches;
        let residency = &mut self.residency;
        let pin_predicted = self.pin_predicted;
        let mut wasted = 0u64;
        self.prefetched_keys.retain(|&key| {
            if active.contains_key(&key) {
                true
            } else {
                if pin_predicted {
                    residency.unpin_layer_experts(key.0, &[key.1]);
                }
                wasted += 1;
                false
            }
        });
        self.residency.metrics_mut().wasted_prefetch += wasted;
        self.residency.metrics_mut().end_token_calls += 1;
        self.sync_to_shared_residency();
    }

    /// Return the routed experts currently held under grace pin for `layer` (`L100.A.4`).
    #[must_use]
    pub fn previous_routed_experts(&self, layer: LayerIdx) -> &[ExpertId] {
        self.grace_pins.routed_experts_for_layer(layer)
    }

    /// Combine head predictions for `layer` with its previous-token routed set (`L100.A.4`).
    #[must_use]
    pub fn predicted_experts_with_grace_pin(
        &self,
        layer: LayerIdx,
        head_predictions: &[ExpertId],
    ) -> Vec<ExpertId> {
        self.grace_pins
            .union_with_previous_routing(layer, head_predictions)
    }

    /// Return a reference to the adaptive prefetch depth controller (`L100.E.2`).
    #[must_use]
    pub const fn depth_controller(&self) -> &PrefetchDepthController {
        &self.depth_controller
    }

    /// Return a mutable reference to the adaptive prefetch depth controller (`L100.E.2`).
    pub const fn depth_controller_mut(&mut self) -> &mut PrefetchDepthController {
        &mut self.depth_controller
    }

    /// Current lookahead prefetch depth in layers/tokens (`L80.D.10`, `L97.C.1`).
    #[must_use]
    pub const fn prefetch_depth(&self) -> usize {
        self.prefetch_depth
    }

    /// Set prefetch depth and synchronize the controller (`L100.E.2`).
    pub fn set_prefetch_depth(&mut self, depth: usize) {
        self.prefetch_depth = depth;
        self.depth_controller.set_depth(depth);
    }

    /// Record observed demand misses for `layer` and adapt prefetch depth (`L100.E.2`).
    pub fn record_layer_demand_miss(&mut self, layer: LayerIdx, miss_count: usize) {
        let unpinned = self
            .residency
            .layer_partition(layer)
            .map_or_else(
                || self.residency.num_slots(),
                super::residency_partition::LayerSlotPartition::len,
            )
            .saturating_sub(self.residency.num_pinned());
        if self
            .depth_controller
            .record_demand_misses(miss_count, unpinned)
        {
            self.prefetch_depth = self.depth_controller.current_depth();
        }
    }
}

impl Drop for PrefetchCoordinator {
    /// Retire every in-flight prefetch ticket before the coordinator (and its `active_prefetches`
    /// bookkeeping) disappears, so the engine-wide shared residency never inherits slots stuck in
    /// [`Residency::Loading`] across session drops or resets, and so dropping a superseded
    /// coordinator never overwrites a newer shared residency.
    fn drop(&mut self) {
        self.settle_in_flight_tickets();
        if self.session_pin_id != 0 {
            self.clear_pins_for_session(self.session_pin_id);
        }
    }
}

mod repairs;
mod shared_sync;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_submit_ticket_requires_io_pool_and_sync_host_routing_promotes_misses() {
        let mut coord = PrefetchCoordinator::with_stream_mode(2, StreamMode::SoftMiss)
            .expect("with_stream_mode must succeed");
        let layer = LayerIdx::new(1);
        let expert = ExpertId::new(3);
        let ticket = coord
            .residency_mut()
            .request_single(layer, expert, Priority::Normal)
            .expect("request_single")
            .expect("ticket allocated");
        let err = coord
            .submit_ticket(ticket)
            .expect_err("submit_ticket without attached IoPool must return StreamError");
        assert!(matches!(err, crate::error::StreamError::InvalidArgument(_)));
        assert!(matches!(
            coord.residency().peek(layer, expert),
            Residency::Absent
        ));

        let promoted = coord
            .sync_host_routing(layer, &[3, 5])
            .expect("sync_host_routing must succeed");
        assert_eq!(promoted, 2);
        assert!(
            coord
                .residency()
                .get_resident_slot(layer, ExpertId::new(3))
                .is_some()
        );
        assert!(
            coord
                .residency()
                .get_resident_slot(layer, ExpertId::new(5))
                .is_some()
        );
    }

    #[test]
    fn test_soft_miss_token_routing_promotes_per_layer_without_starving_later_layers() {
        let mut coord = PrefetchCoordinator::with_stream_mode(2, StreamMode::SoftMiss)
            .expect("with_stream_mode must succeed");
        let l1 = LayerIdx::new(1);
        let l2 = LayerIdx::new(2);
        let l3 = LayerIdx::new(3);
        let e_l1 = [0u32, 1, 2, 3, 4, 5, 6, 7];
        let e_l2 = [8u32, 9, 10, 11, 12, 13, 14, 15];
        let e_l3 = [16u32, 17, 18, 19];
        let promoted = coord
            .record_and_promote_soft_miss_token_routing(&[(l1, &e_l1), (l2, &e_l2), (l3, &e_l3)])
            .expect("record_and_promote_soft_miss_token_routing must succeed");
        assert_eq!(promoted, MAX_SOFT_MISS_PROMOTIONS_PER_TOKEN);
        assert!(
            coord
                .residency()
                .get_resident_slot(l3, ExpertId::new(16))
                .is_some(),
            "Layer 3 top-ranked expert 16 must be promoted within MAX_SOFT_MISS_PROMOTIONS_PER_TOKEN"
        );
    }
}
