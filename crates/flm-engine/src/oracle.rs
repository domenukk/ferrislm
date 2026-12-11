//! Speculative prerouter prediction oracle coordinating coprocessor graph execution
//! across Tiers 1–4.
//!
//! Provides the [`PrerouterOracle`] type implementing speculative routing predictions
//! over `dyn PreparedGraph` without introducing alternative execution paths (AGENTS §3).
//! Fallback to on-demand paging for unpredicted layers 1..7 or missing predictions is
//! handled seamlessly and deterministically (`docs/design/gpu_and_streaming.md` §7.4, `docs/coprocessor.md` §4).

#![forbid(unsafe_code)]

use std::{collections::HashMap, sync::Arc};

use flm_model::{
    ModelConfig, MoeBlock,
    constants::{
        NUM_EXPERTS, NUM_EXPERTS_PER_TOK, PREROUTER_END_LAYER, PREROUTER_FEAT_DIM,
        PREROUTER_HIDDEN_DIM, PREROUTER_START_LAYER, ROUTED_SCALING_FACTOR, ROUTING_NUM_GROUPS,
        ROUTING_TOPK_GROUPS,
    },
    modules::moe::{RouterParams, RouterScratch},
};
use flm_ops::graph::{PrerouterWeights, create_graph_device};
use gpu_compute::ComputeDevice;
use graph_device::{
    Deadline, GraphDevice, GraphError, GraphSource, OracleTier, PreparedGraph, Ticket,
};

/// Execution lifecycle phase governing [`PrerouterOracle`] ticket submission and deadlines (`L76.E.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OraclePhase {
    /// Active token decoding step: coprocessor tickets are step-scoped (`deadline: None`) and
    /// bounded by [`PrerouterOracle::reset`] at step boundaries without wall-clock timeouts.
    #[default]
    DecodeStepScoped,
    /// Multi-second prompt prefill phase: speculative coprocessor submissions are paused/deferred
    /// until the decode transition so tickets never expire mid-prefill.
    PrefillPaused,
}

/// Default start layer for prerouter head ownership in the 8B topology ($7$).
pub const DEFAULT_PREROUTER_START_LAYER: usize = PREROUTER_START_LAYER;

/// Default end layer for prerouter head ownership in the 8B topology ($22$).
pub const DEFAULT_PREROUTER_END_LAYER: usize = PREROUTER_END_LAYER;

/// Default feature vector input dimension ($1792 = 1536 + 2 \times 128$).
pub const DEFAULT_PREROUTER_FEAT_DIM: usize = PREROUTER_FEAT_DIM;

/// Default intermediate hidden representation dimension ($512$).
pub const DEFAULT_PREROUTER_HIDDEN_DIM: usize = PREROUTER_HIDDEN_DIM;

/// Routing configuration hyperparameters for the prerouter oracle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrerouterRoutingConfig {
    /// Number of top experts to select ($K$).
    pub top_k: usize,
    /// Number of routing groups ($n\_group$).
    pub n_group: usize,
    /// Number of top groups to select ($topk\_group$).
    pub topk_group: usize,
    /// Routed scaling factor.
    pub routed_scaling: f32,
    /// Total number of routed experts.
    pub num_experts: usize,
    /// Whether routing uses softmax global top-k (`true`) or grouped sigmoid top-k (`false`).
    pub is_softmax_routing: bool,
}

impl Default for PrerouterRoutingConfig {
    fn default() -> Self {
        Self {
            top_k: NUM_EXPERTS_PER_TOK,
            n_group: ROUTING_NUM_GROUPS,
            topk_group: ROUTING_TOPK_GROUPS,
            routed_scaling: ROUTED_SCALING_FACTOR,
            num_experts: NUM_EXPERTS,
            is_softmax_routing: false,
        }
    }
}

impl PrerouterRoutingConfig {
    /// Create a routing configuration from a model configuration.
    #[must_use]
    pub fn from_config(config: &ModelConfig) -> Self {
        let routed_scaling = flm_common::sampling::f64_to_f32_lossy(
            config.routed_scaling_factor,
            ROUTED_SCALING_FACTOR,
        );
        Self {
            top_k: config.num_experts_per_tok,
            n_group: config.n_group,
            topk_group: config.topk_group,
            routed_scaling,
            num_experts: config.num_experts,
            is_softmax_routing: config.is_softmax_routing(),
        }
    }

    /// Number of experts one prediction selects: `top_k` clamped to the expert count.
    #[must_use]
    pub const fn selected_experts(&self) -> usize {
        if self.top_k < self.num_experts {
            self.top_k
        } else {
            self.num_experts
        }
    }

    /// Router hyper-parameters for [`MoeBlock::select_experts_with_scratch`].
    const fn router_params(&self) -> RouterParams {
        RouterParams {
            top_k: self.top_k,
            n_group: self.n_group,
            topk_group: self.topk_group,
            routed_scaling: self.routed_scaling,
        }
    }

    /// Selects top-$K$ experts from `logits` using either softmax global top-k or grouped sigmoid top-k.
    #[must_use]
    pub fn select_experts(&self, logits: &[f32], bias: Option<&[f32]>) -> (Vec<usize>, Vec<f32>) {
        if self.is_softmax_routing {
            MoeBlock::select_experts_softmax(logits, self.selected_experts())
        } else {
            MoeBlock::select_experts(
                logits,
                bias,
                self.top_k,
                self.n_group,
                self.topk_group,
                self.routed_scaling,
            )
        }
    }

    /// Selects top-$K$ experts into `out_indices` and `out_weights` using `scratch`.
    pub fn select_experts_with_scratch(
        &self,
        logits: &[f32],
        bias: Option<&[f32]>,
        out_indices: &mut [usize],
        out_weights: &mut [f32],
        scratch: &mut RouterScratch,
    ) {
        if self.is_softmax_routing {
            MoeBlock::select_experts_softmax_with_scratch(
                logits,
                self.selected_experts(),
                out_indices,
                out_weights,
                scratch,
            );
        } else {
            MoeBlock::select_experts_with_scratch(
                logits,
                bias,
                self.router_params(),
                out_indices,
                out_weights,
                scratch,
            );
        }
    }
}

/// Whether a [`LayerPrediction`]'s buffers describe the layer's current prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PredictionState {
    /// The buffers belong to a superseded submission and are retained only so the next
    /// resolution can reuse them without allocating.
    Superseded,
    /// The buffers hold the prediction for the layer's most recent submission.
    Resolved,
}

/// Per-consumer-layer prediction storage.
///
/// Entries are retained across submissions (marked [`PredictionState::Superseded`] rather than
/// removed) so the steady-state [`PrerouterOracle::take_prediction`] path reuses their capacity
/// instead of allocating a fresh `Vec` per poll (AGENTS §0 rule 16).
#[derive(Clone, Debug)]
struct LayerPrediction {
    /// Raw prerouter logits of the prediction.
    logits: Vec<f32>,
    /// Selected expert indices of the prediction.
    indices: Vec<usize>,
    /// Whether `logits` / `indices` are current.
    state: PredictionState,
}

impl Default for LayerPrediction {
    fn default() -> Self {
        Self {
            logits: Vec::new(),
            indices: Vec::new(),
            state: PredictionState::Superseded,
        }
    }
}

impl LayerPrediction {
    /// The entry if it holds the layer's current prediction.
    const fn resolved(&self) -> Option<&Self> {
        match self.state {
            PredictionState::Resolved => Some(self),
            PredictionState::Superseded => None,
        }
    }
}

/// Reusable buffers for resolving one prediction, sized once from a [`PrerouterRoutingConfig`].
///
/// `logits` is the destination of [`PreparedGraph::try_take_into`] and is always all-zero at the
/// start of a poll, so a graph that emits fewer than `num_experts` logits leaves a deterministic
/// zero tail rather than the previous poll's values.
#[derive(Clone, Debug)]
struct PredictionScratch {
    /// Raw logits polled from the graph (`num_experts` wide).
    logits: Vec<f32>,
    /// Selected expert indices (`selected_experts` wide).
    indices: Vec<usize>,
    /// Selected expert weights (same width as `indices`).
    weights: Vec<f32>,
    /// Router-internal arrays for shapes beyond the stack bounds.
    router: RouterScratch,
}

impl PredictionScratch {
    /// Allocates scratch for `config`'s expert count and selection width.
    fn for_config(config: &PrerouterRoutingConfig) -> Self {
        let selected = config.selected_experts();
        Self {
            logits: vec![0.0; config.num_experts],
            indices: vec![0; selected],
            weights: vec![0.0; selected],
            router: RouterScratch::for_dims(config.num_experts, config.n_group, selected),
        }
    }

    /// Runs expert selection over `logits`, publishes logits and indices into `target`, and
    /// re-zeroes `logits` for the next poll. Allocation-free once `target` has capacity.
    fn resolve_into(&mut self, config: &PrerouterRoutingConfig, target: &mut LayerPrediction) {
        config.select_experts_with_scratch(
            &self.logits,
            None,
            &mut self.indices,
            &mut self.weights,
            &mut self.router,
        );
        target.logits.clear();
        target.logits.extend_from_slice(&self.logits);
        target.indices.clear();
        target.indices.extend_from_slice(&self.indices);
        target.state = PredictionState::Resolved;
        self.logits.fill(0.0);
    }
}

/// How a [`PrerouterOracle`] was attached to an [`crate::Engine`] or [`crate::SessionState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleOrigin {
    /// Default host fallback oracle attached automatically by `build_default_oracle_for_model`;
    /// superseded by [`crate::prerouter_device::DevicePrerouterStage`] when in-stream GPU heads run.
    DefaultFallback,
    /// Explicit coprocessor `PreparedGraph` bound by the caller (`with_oracle`, `with_oracle_tier`),
    /// which must receive host-built feature submissions at every token boundary.
    ExplicitCoprocessor,
}

/// Speculative prerouter prediction oracle coordinating coprocessor graph execution.
///
/// Wraps an optional `Arc<dyn PreparedGraph>` from `graph-device`. When active,
/// receives input feature vectors asynchronously, polls non-blocking predictions
/// per consumer layer, and falls back cleanly to on-demand paging when predictions
/// are absent, pending, or fault-injected.
///
/// Polling reads `routing_config.num_experts` logits per prediction; configure the routing
/// width with [`PrerouterOracle::set_routing_config`] to match the graph's expert count.
pub struct PrerouterOracle {
    graph: Option<Arc<dyn PreparedGraph>>,
    layer_graphs: HashMap<usize, Arc<dyn PreparedGraph>>,
    tier: Option<OracleTier>,
    origin: OracleOrigin,
    routing_config: PrerouterRoutingConfig,
    tickets: HashMap<usize, Ticket>,
    predictions: HashMap<usize, LayerPrediction>,
    scratch: PredictionScratch,
    fault_injected: bool,
    phase: OraclePhase,
    readahead_store: Option<Arc<flm_stream::ExpertStore>>,
    readahead_advised_count: usize,
}

impl Clone for PrerouterOracle {
    fn clone(&self) -> Self {
        self.snapshot()
    }
}

impl core::fmt::Debug for PrerouterOracle {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PrerouterOracle")
            .field("tier", &self.tier)
            .field("origin", &self.origin)
            .field("has_graph", &self.has_graph())
            .field("layer_graphs", &self.layer_graphs.len())
            .field("routing_config", &self.routing_config)
            .field("active_tickets", &self.tickets.len())
            .field("staged_predictions", &self.resolved_count())
            .field("retained_layers", &self.predictions.len())
            .field("scratch_logits", &self.scratch.logits.len())
            .field("fault_injected", &self.fault_injected)
            .field("phase", &self.phase)
            .field("has_readahead_store", &self.readahead_store.is_some())
            .field("readahead_advised_count", &self.readahead_advised_count)
            .finish_non_exhaustive()
    }
}

impl Default for PrerouterOracle {
    fn default() -> Self {
        Self::empty()
    }
}

impl PrerouterOracle {
    /// Oracle over `graph` with the default routing configuration and no staged state.
    fn with_graph(graph: Option<Arc<dyn PreparedGraph>>, tier: Option<OracleTier>) -> Self {
        let routing_config = PrerouterRoutingConfig::default();
        let origin = if graph.is_some() {
            OracleOrigin::ExplicitCoprocessor
        } else {
            OracleOrigin::DefaultFallback
        };
        Self {
            graph,
            layer_graphs: HashMap::new(),
            tier,
            origin,
            routing_config,
            tickets: HashMap::new(),
            predictions: HashMap::new(),
            scratch: PredictionScratch::for_config(&routing_config),
            fault_injected: false,
            phase: OraclePhase::DecodeStepScoped,
            readahead_store: None,
            readahead_advised_count: 0,
        }
    }

    /// Mark this oracle as the automatic [`OracleOrigin::DefaultFallback`] constructed at engine init.
    #[must_use]
    pub const fn as_default_fallback(mut self) -> Self {
        self.origin = OracleOrigin::DefaultFallback;
        self
    }

    /// Returns `true` when an explicit non-in-stream coprocessor [`PreparedGraph`] requires host feature submissions.
    #[must_use]
    pub fn requires_host_feature_submission(&self) -> bool {
        self.origin == OracleOrigin::ExplicitCoprocessor
            && self.has_graph()
            && self.phase != OraclePhase::PrefillPaused
            && !self.tier.is_some_and(OracleTier::is_in_stream)
    }

    fn graph_for_layer(&self, consumer_layer: usize) -> Option<&Arc<dyn PreparedGraph>> {
        self.layer_graphs
            .get(&consumer_layer)
            .or(self.graph.as_ref())
    }

    /// Create an isolated snapshot of staged predictions and configuration, dropping transient in-flight tickets.
    #[must_use]
    pub fn snapshot(&self) -> Self {
        Self {
            graph: self.graph.as_ref().map(Arc::clone),
            layer_graphs: self.layer_graphs.clone(),
            tier: self.tier,
            origin: self.origin,
            routing_config: self.routing_config,
            tickets: HashMap::new(),
            predictions: self
                .predictions
                .iter()
                .filter_map(|(&layer, prediction)| {
                    prediction
                        .resolved()
                        .map(|resolved| (layer, resolved.clone()))
                })
                .collect(),
            scratch: PredictionScratch::for_config(&self.routing_config),
            fault_injected: self.fault_injected,
            phase: self.phase,
            readahead_store: self.readahead_store.as_ref().map(Arc::clone),
            readahead_advised_count: self.readahead_advised_count,
        }
    }

    /// Returns the current lifecycle phase (`DecodeStepScoped` or `PrefillPaused`, `L76.E.2`).
    #[must_use]
    pub const fn phase(&self) -> OraclePhase {
        self.phase
    }

    /// Pause coprocessor ticket submissions and abort any in-flight tickets during prompt prefill (`L76.E.2`).
    pub fn pause_for_prefill(&mut self) {
        self.abort_all();
        self.phase = OraclePhase::PrefillPaused;
    }

    /// Resume step-scoped (`deadline: None`) coprocessor submissions at the prefill-to-decode transition (`L76.E.2`).
    pub const fn resume_for_decode(&mut self) {
        self.phase = OraclePhase::DecodeStepScoped;
    }

    /// Attach an [`flm_stream::ExpertStore`] so harvested predictions immediately issue
    /// `store.advise_expert(layer, expert, Advice::WillNeed)` kernel readahead (`L76.E.2`).
    pub fn set_readahead_store(&mut self, store: Option<Arc<flm_stream::ExpertStore>>) {
        self.readahead_store = store;
    }

    /// Builder method attaching an [`flm_stream::ExpertStore`] for prediction harvest readahead (`L76.E.2`).
    #[must_use]
    pub fn with_readahead_store(mut self, store: Arc<flm_stream::ExpertStore>) -> Self {
        self.readahead_store = Some(store);
        self
    }

    /// Total number of `(layer, expert)` pairs advised with `Advice::WillNeed` at harvest time (`L76.E.2`).
    #[must_use]
    pub const fn readahead_advised_count(&self) -> usize {
        self.readahead_advised_count
    }

    fn advise_harvested_experts(&mut self, consumer_layer: usize, indices: &[usize]) {
        let Some(ref store) = self.readahead_store else {
            return;
        };
        let layer_idx = flm_common::LayerIdx::new(consumer_layer);
        for &exp in indices {
            store.advise_expert(
                layer_idx,
                flm_common::ExpertId::new(exp),
                flm_safetensors::Advice::WillNeed,
            );
        }
        self.readahead_advised_count = self.readahead_advised_count.saturating_add(indices.len());
    }

    /// Create an empty oracle with no underlying graph.
    #[must_use]
    pub fn empty() -> Self {
        Self::with_graph(None, None)
    }

    /// Create an oracle wrapping an executable prepared coprocessor graph.
    #[must_use]
    pub fn new(graph: Arc<dyn PreparedGraph>, tier: OracleTier) -> Self {
        Self::with_graph(Some(graph), Some(tier))
    }

    /// Create an oracle wrapping a prepared graph with optional tier descriptor.
    #[must_use]
    pub fn with_prepared_graph(graph: Arc<dyn PreparedGraph>, tier: Option<OracleTier>) -> Self {
        Self::with_graph(Some(graph), tier)
    }

    /// Create an oracle by preparing an executable graph from a [`GraphDevice`].
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if device preparation fails.
    pub fn from_device(device: &dyn GraphDevice) -> Result<Self, GraphError> {
        let graph = device.prepare(&GraphSource::Native)?;
        Ok(Self::new(graph, device.tier()))
    }

    /// Construct an oracle for the requested [`OracleTier`].
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if device construction or graph preparation fails.
    pub fn from_tier(
        tier: OracleTier,
        ctx: Option<Arc<dyn ComputeDevice>>,
        weights: Option<Arc<PrerouterWeights>>,
    ) -> Result<Self, GraphError> {
        let device = create_graph_device(tier, ctx, weights)?;
        Self::from_device(device.as_ref())
    }

    /// Construct an oracle for `tier` with distinct prepared graphs per consumer layer (`L176.C.1`).
    ///
    /// # Errors
    /// Returns [`GraphError`] if preparing any consumer-layer graph fails.
    pub fn from_tier_with_layer_weights(
        tier: OracleTier,
        ctx: Option<&Arc<dyn ComputeDevice>>,
        layer_weights: Vec<(usize, Arc<PrerouterWeights>)>,
    ) -> Result<Self, GraphError> {
        let mut layer_graphs = HashMap::with_capacity(layer_weights.len());
        let mut first_graph: Option<Arc<dyn PreparedGraph>> = None;
        for (consumer_layer, weights) in layer_weights {
            let device = create_graph_device(tier, ctx.cloned(), Some(weights))?;
            let prepared = device.prepare(&GraphSource::Native)?;
            if first_graph.is_none() {
                first_graph = Some(Arc::clone(&prepared));
            }
            layer_graphs.insert(consumer_layer, prepared);
        }
        let mut oracle = Self::with_graph(first_graph, Some(tier));
        oracle.layer_graphs = layer_graphs;
        Ok(oracle)
    }

    /// Construct a Tier 4 CPU scalar reference oracle.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if worker thread initialization fails.
    pub fn cpu_scalar(weights: Option<Arc<PrerouterWeights>>) -> Result<Self, GraphError> {
        Self::from_tier(OracleTier::Tier4CpuScalarReference, None, weights)
    }

    /// Construct a Tier 3 inline Vulkan compute shader oracle.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if Vulkan shader compilation or buffer allocation fails.
    pub fn inline_vulkan(
        ctx: Arc<dyn ComputeDevice>,
        weights: Option<Arc<PrerouterWeights>>,
    ) -> Result<Self, GraphError> {
        Self::from_tier(OracleTier::Tier3InlineVulkan, Some(ctx), weights)
    }

    /// Construct a Tier 2 asynchronous secondary Vulkan queue oracle.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if Vulkan queue initialization or timeline semaphore fails.
    pub fn async_vulkan(
        ctx: Arc<dyn ComputeDevice>,
        weights: Option<Arc<PrerouterWeights>>,
    ) -> Result<Self, GraphError> {
        Self::from_tier(OracleTier::Tier2AsyncVulkanQueue, Some(ctx), weights)
    }

    /// Submit input feature vector for asynchronous prediction of `consumer_layer`.
    ///
    /// When [`OraclePhase::PrefillPaused`] is active, defers submission (`Ok(None)`) so
    /// multi-second prompt prefills never expire in-flight tickets (`L76.E.2`).
    /// During [`OraclePhase::DecodeStepScoped`], tickets use step-scoped lifecycles (`deadline: None`)
    /// unless an explicit test deadline is supplied.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if input dimensions mismatch or dispatch fails.
    pub fn submit_features(
        &mut self,
        consumer_layer: usize,
        features: &[f32],
        deadline: Option<Deadline>,
    ) -> Result<Option<Ticket>, GraphError> {
        if self.phase == OraclePhase::PrefillPaused {
            return Ok(None);
        }
        let Some(graph) = self.graph_for_layer(consumer_layer).cloned() else {
            return Ok(None);
        };

        if let Some(old_ticket) = self.tickets.remove(&consumer_layer)
            && let Err(e) = graph.abort(old_ticket)
        {
            tracing::warn!("Failed to abort superseded prerouter graph ticket {old_ticket:?}: {e}");
        }

        let ticket = graph.submit(features, deadline)?;
        self.tickets.insert(consumer_layer, ticket);
        if let Some(prediction) = self.predictions.get_mut(&consumer_layer) {
            prediction.state = PredictionState::Superseded;
        }
        Ok(Some(ticket))
    }

    /// The layer's current prediction, if one has been resolved or staged.
    fn resolved(&self, consumer_layer: usize) -> Option<&LayerPrediction> {
        self.predictions
            .get(&consumer_layer)
            .and_then(LayerPrediction::resolved)
    }

    /// Number of layers holding a current prediction.
    fn resolved_count(&self) -> usize {
        self.predictions
            .values()
            .filter(|prediction| prediction.resolved().is_some())
            .count()
    }

    /// Non-blocking poll for predicted expert indices for `consumer_layer`.
    ///
    /// **Never blocks the calling thread.**
    ///
    /// Returns `Some(&[usize])` if predictions are available, or `None` if
    /// the graph is in-flight, no prediction was submitted, the oracle is disabled,
    /// or fault-injection is active.
    ///
    /// Polls through [`PreparedGraph::try_take_into`] into oracle-owned scratch, publishes
    /// into the layer's retained buffers, and immediately advises the [`flm_stream::ExpertStore`]
    /// with `Advice::WillNeed` (`L76.E.2`).
    pub fn take_prediction(&mut self, consumer_layer: usize) -> Option<&[usize]> {
        if self.fault_injected {
            return None;
        }
        if self.tickets.contains_key(&consumer_layer) {
            self.poll_graph(consumer_layer);
        }
        self.resolved(consumer_layer)
            .map(|prediction| prediction.indices.as_slice())
    }

    /// Polls the layer's in-flight ticket and, once complete, resolves it into the layer's slot
    /// and triggers `store.advise_expert(..., Advice::WillNeed)` readahead (`L76.E.2`).
    fn poll_graph(&mut self, consumer_layer: usize) {
        let Some(&ticket) = self.tickets.get(&consumer_layer) else {
            return;
        };
        let Some(graph) = self.graph_for_layer(consumer_layer).cloned() else {
            return;
        };
        match graph.try_take_into(ticket, &mut self.scratch.logits) {
            Ok(true) => {
                self.tickets.remove(&consumer_layer);
                let target = self.predictions.entry(consumer_layer).or_default();
                self.scratch.resolve_into(&self.routing_config, target);
                if let Some(ref store) = self.readahead_store {
                    let layer_idx = flm_common::LayerIdx::new(consumer_layer);
                    for &exp in &target.indices {
                        store.advise_expert(
                            layer_idx,
                            flm_common::ExpertId::new(exp),
                            flm_safetensors::Advice::WillNeed,
                        );
                    }
                    self.readahead_advised_count = self
                        .readahead_advised_count
                        .saturating_add(target.indices.len());
                }
            }
            Ok(false) => {}
            Err(err) => {
                tracing::warn!(
                    "Prerouter graph try_take_into failed for consumer layer {consumer_layer}: {err}"
                );
                self.tickets.remove(&consumer_layer);
            }
        }
    }

    /// Zero-allocation poll for raw prerouter logits for `consumer_layer`, writing directly into `out` (`L75.H.6`).
    ///
    /// # Errors
    /// Returns [`GraphError`] if the underlying prepared graph fails.
    pub fn try_take_into(
        &mut self,
        consumer_layer: usize,
        out: &mut [f32],
    ) -> Result<bool, GraphError> {
        if self.fault_injected {
            return Ok(false);
        }
        let Some(&ticket) = self.tickets.get(&consumer_layer) else {
            return Ok(false);
        };
        let Some(graph) = self.graph_for_layer(consumer_layer).cloned() else {
            return Ok(false);
        };
        let ready = graph.try_take_into(ticket, out)?;
        if ready {
            self.tickets.remove(&consumer_layer);
        }
        Ok(ready)
    }

    /// Returns `true` if this oracle has an attached coprocessor graph.
    #[must_use]
    pub fn has_graph(&self) -> bool {
        self.graph.is_some() || !self.layer_graphs.is_empty()
    }

    /// Returns the underlying prepared graph instance, if present.
    #[must_use]
    pub fn graph(&self) -> Option<&Arc<dyn PreparedGraph>> {
        self.graph.as_ref()
    }

    /// Returns the oracle tier classification.
    #[must_use]
    pub const fn tier(&self) -> Option<OracleTier> {
        self.tier
    }

    /// Returns the current routing configuration.
    #[must_use]
    pub const fn routing_config(&self) -> &PrerouterRoutingConfig {
        &self.routing_config
    }

    /// Set or update the routing configuration, re-sizing the poll scratch to its expert count.
    pub fn set_routing_config(&mut self, config: PrerouterRoutingConfig) {
        self.routing_config = config;
        self.scratch = PredictionScratch::for_config(&config);
    }

    /// Configure fault injection: when `true`, `take_prediction` always returns `None`.
    pub const fn set_fault_injection(&mut self, enabled: bool) {
        self.fault_injected = enabled;
    }

    /// Builder method to configure fault injection.
    #[must_use]
    pub const fn with_fault_injection(mut self, enabled: bool) -> Self {
        self.fault_injected = enabled;
        self
    }

    /// Returns `true` if fault injection is enabled.
    #[must_use]
    pub const fn is_fault_injected(&self) -> bool {
        self.fault_injected
    }

    /// Checks whether predictions for `consumer_layer` are ready without taking them.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the underlying graph query fails.
    pub fn is_ready(&self, consumer_layer: usize) -> Result<bool, GraphError> {
        if self.fault_injected {
            return Ok(false);
        }
        if self.resolved(consumer_layer).is_some() {
            return Ok(true);
        }
        if let Some(&ticket) = self.tickets.get(&consumer_layer)
            && let Some(graph) = self.graph_for_layer(consumer_layer)
        {
            return graph.is_ready(ticket);
        }
        Ok(false)
    }

    /// Returns the in-flight ticket for `consumer_layer`, if one is currently pending.
    #[must_use]
    pub fn pending_ticket_for_layer(&self, consumer_layer: usize) -> Option<Ticket> {
        self.tickets.get(&consumer_layer).copied()
    }

    /// Manually stage predictions and raw logits for a layer (e.g. from CPU evaluation).
    pub fn stage_prediction(
        &mut self,
        consumer_layer: usize,
        logits: Vec<f32>,
        indices: Vec<usize>,
    ) {
        if let Some(old_ticket) = self.tickets.remove(&consumer_layer)
            && let Some(graph) = self.graph_for_layer(consumer_layer)
            && let Err(e) = graph.abort(old_ticket)
        {
            tracing::warn!(
                "Failed to abort prerouter graph ticket {old_ticket:?} during stage_prediction: {e}"
            );
        }
        self.advise_harvested_experts(consumer_layer, &indices);
        let prediction = self.predictions.entry(consumer_layer).or_default();
        prediction.logits = logits;
        prediction.indices = indices;
        prediction.state = PredictionState::Resolved;
    }

    /// Submit `features` to the underlying coprocessor graph (if attached and not paused) while
    /// simultaneously staging the resolved fallback `logits` and `indices` (`L83.F.3`).
    pub fn submit_and_stage_prediction(
        &mut self,
        consumer_layer: usize,
        features: &[f32],
        logits: Vec<f32>,
        indices: Vec<usize>,
    ) {
        if let Some(old_ticket) = self.tickets.remove(&consumer_layer)
            && let Some(graph) = self.graph_for_layer(consumer_layer)
            && let Err(e) = graph.abort(old_ticket)
        {
            tracing::warn!("Failed to abort superseded prerouter graph ticket {old_ticket:?}: {e}");
        }
        if !features.is_empty()
            && self.phase != OraclePhase::PrefillPaused
            && !self.tier.is_some_and(OracleTier::is_in_stream)
            && let Some(graph) = self.graph_for_layer(consumer_layer).cloned()
        {
            match graph.submit(features, None) {
                Ok(ticket) => {
                    self.tickets.insert(consumer_layer, ticket);
                }
                Err(e) => {
                    tracing::warn!("Failed to submit prerouter graph ticket: {e}");
                }
            }
        }
        self.advise_harvested_experts(consumer_layer, &indices);
        let prediction = self.predictions.entry(consumer_layer).or_default();
        prediction.logits = logits;
        prediction.indices = indices;
        prediction.state = PredictionState::Resolved;
    }

    /// Read-only access to previously resolved prediction indices for `consumer_layer`.
    #[must_use]
    pub fn predicted_experts_for_layer(&self, consumer_layer: usize) -> Option<&[usize]> {
        if self.fault_injected {
            return None;
        }
        self.resolved(consumer_layer)
            .map(|prediction| prediction.indices.as_slice())
    }

    /// Read-only access to previously resolved raw logits for `consumer_layer`.
    #[must_use]
    pub fn raw_logits_for_layer(&self, consumer_layer: usize) -> Option<&[f32]> {
        if self.fault_injected {
            return None;
        }
        self.resolved(consumer_layer)
            .map(|prediction| prediction.logits.as_slice())
    }

    /// Returns `true` if there are no active tickets or staged predictions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tickets.is_empty() && self.resolved_count() == 0
    }

    /// Aborts all in-flight tickets.
    pub fn abort_all(&mut self) {
        for (&consumer_layer, &ticket) in &self.tickets {
            if let Some(graph) = self.graph_for_layer(consumer_layer)
                && let Err(e) = graph.abort(ticket)
            {
                tracing::warn!("Failed to abort prerouter graph ticket {ticket:?}: {e}");
            }
        }
        self.tickets.clear();
    }

    /// Clears all in-flight tickets, cached predictions, and raw logits.
    pub fn reset(&mut self) {
        self.abort_all();
        self.predictions.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prerouter_routing_config_default_and_from_model_config() {
        let def = PrerouterRoutingConfig::default();
        assert_eq!(def.top_k, 8);
        assert_eq!(def.n_group, 8);
        assert_eq!(def.topk_group, 4);
        let config_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/edge0-8b/config.json");
        let mut config = ModelConfig::from_file(&config_path).expect("Load test config");
        config.num_experts = 64;
        config.num_experts_per_tok = 4;
        config.n_group = 4;
        config.topk_group = 2;
        config.routed_scaling_factor = 3.0;

        let parsed = PrerouterRoutingConfig::from_config(&config);
        assert_eq!(parsed.top_k, 4);
        assert_eq!(parsed.num_experts, 64);
        assert_eq!(parsed.n_group, 4);
        assert_eq!(parsed.topk_group, 2);
        assert!((parsed.routed_scaling - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_empty_oracle_lifecycle() {
        let mut oracle = PrerouterOracle::empty();
        assert!(!oracle.has_graph());
        assert!(oracle.graph().is_none());
        assert_eq!(oracle.tier(), None);
        assert!(oracle.is_empty());
        assert!(!oracle.is_fault_injected());

        assert!(oracle.take_prediction(8).is_none());
        assert!(oracle.predicted_experts_for_layer(8).is_none());
        assert!(oracle.raw_logits_for_layer(8).is_none());

        oracle.stage_prediction(8, vec![1.0, 2.0, 3.0, 4.0], vec![1, 3]);
        assert!(!oracle.is_empty());
        assert_eq!(oracle.take_prediction(8), Some(&[1, 3][..]));
        assert_eq!(oracle.predicted_experts_for_layer(8), Some(&[1, 3][..]));
        assert_eq!(
            oracle.raw_logits_for_layer(8),
            Some(&[1.0, 2.0, 3.0, 4.0][..])
        );

        // Fault injection forces None
        oracle.set_fault_injection(true);
        assert!(oracle.is_fault_injected());
        assert!(oracle.take_prediction(8).is_none());
        assert!(oracle.predicted_experts_for_layer(8).is_none());

        oracle.set_fault_injection(false);
        assert_eq!(oracle.take_prediction(8), Some(&[1, 3][..]));

        oracle.reset();
        assert!(oracle.is_empty());
        assert!(oracle.take_prediction(8).is_none());
    }

    /// Routing configuration for the conformance head, whose expert count differs from the 8B default.
    fn conformance_routing_config(weights: &PrerouterWeights) -> PrerouterRoutingConfig {
        PrerouterRoutingConfig {
            num_experts: weights.num_experts,
            ..PrerouterRoutingConfig::default()
        }
    }

    #[test]
    fn test_oracle_cpu_scalar_construction_and_execution() -> Result<(), Box<dyn std::error::Error>>
    {
        let weights = Arc::new(PrerouterWeights::conformance());
        let routing_config = conformance_routing_config(&weights);
        let mut oracle = PrerouterOracle::cpu_scalar(Some(weights))?;
        oracle.set_routing_config(routing_config);
        assert!(oracle.has_graph());
        assert_eq!(oracle.tier(), Some(OracleTier::Tier4CpuScalarReference));

        let features = [1.5f32, -2.0, 0.75, 3.125];
        let ticket_opt = oracle.submit_features(8, &features, None)?;
        assert!(ticket_opt.is_some());

        // Poll non-blocking until completion
        let start = flm_common::Clock::now();
        let preds = loop {
            if let Some(p) = oracle.take_prediction(8) {
                break p.to_vec();
            }
            assert!(
                start.elapsed() < std::time::Duration::from_secs(2),
                "Prediction timed out"
            );
            std::thread::sleep(std::time::Duration::from_micros(50));
        };

        assert_ne!(preds.len(), 0);
        assert!(preds.len() <= routing_config.num_experts);
        assert_eq!(preds.len(), routing_config.selected_experts());
        assert_eq!(
            oracle.raw_logits_for_layer(8).map(<[f32]>::len),
            Some(routing_config.num_experts)
        );
        Ok(())
    }

    #[test]
    fn test_submit_and_stage_prediction_empty_features_stages_without_graph_ticket()
    -> Result<(), Box<dyn std::error::Error>> {
        let weights = Arc::new(PrerouterWeights::conformance());
        let routing_config = conformance_routing_config(&weights);
        let mut oracle = PrerouterOracle::cpu_scalar(Some(weights))?;
        oracle.set_routing_config(routing_config);
        oracle.resume_for_decode();

        // GPU in-stream prerouter callers pass `&[]` for features when staging already-resolved
        // indices; this must stage the prediction without enqueueing an invalid 0-element graph ticket.
        oracle.submit_and_stage_prediction(5, &[], Vec::new(), vec![1, 3]);
        assert!(oracle.pending_ticket_for_layer(5).is_none());
        assert_eq!(oracle.predicted_experts_for_layer(5), Some(&[1, 3][..]));
        assert_eq!(oracle.take_prediction(5), Some(&[1, 3][..]));
        Ok(())
    }
}
