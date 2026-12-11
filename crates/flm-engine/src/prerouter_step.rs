//! Prerouter staging step for lookahead MoE expert prediction during session forward passes.

use std::{cell::RefCell, collections::HashMap};

use flm_model::{
    MoeBlock,
    model::{DecoderLayer, MlpModule, Model},
    modules::prerouter::{PrerouterHead, PrerouterScratch},
};

use crate::oracle::PrerouterOracle;

/// Initial value for preallocated router and prerouter logit buffers.
const ZERO_LOGIT: f32 = 0.0;
/// Active indicator weight for one-hot expert routing history features.
const ONE_HOT_ACTIVE: f32 = 1.0;
/// Relative layer offset from the prerouter owner layer to its consumer layer.
const NEXT_LAYER_OFFSET: usize = 1;
/// Maximum consumer layers tracked for stack-allocated boundary prefetching (`128`).
const MAX_STACK_CONSUMER_LAYERS: usize = 128;

#[derive(Default)]
struct BatchedPrerouterWorkspace {
    zero_hidden: Vec<f32>,
    router_logits: Vec<f32>,
    stacked_feats: Vec<f32>,
    stacked_logits: Vec<f32>,
}

std::thread_local! {
    /// Per-thread prerouter head workspace: sized on first use, then reused by every head
    /// evaluation on this thread so the decode driver allocates nothing per head (`L100.A.6`).
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static PREROUTER_TLS_SCRATCH: RefCell<Option<PrerouterScratch>> =
        const { RefCell::new(None) };
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static BATCHED_PREROUTER_TLS_WS: RefCell<Option<BatchedPrerouterWorkspace>> =
        const { RefCell::new(None) };
}

fn append_prerouter_features(
    out_feats: &mut Vec<f32>,
    h: &[f32],
    num_experts: usize,
    topk_cur: Option<&[usize]>,
    topk_prev: Option<&[usize]>,
) {
    let oh_cur_start = out_feats.len() + h.len();
    out_feats.extend_from_slice(h);
    let oh_prev_start = oh_cur_start + num_experts;
    out_feats.resize(oh_prev_start + num_experts, ZERO_LOGIT);
    if let Some(cur) = topk_cur {
        for &idx in cur {
            if idx < num_experts
                && let Some(slot) = out_feats.get_mut(oh_cur_start + idx)
            {
                *slot = ONE_HOT_ACTIVE;
            }
        }
    }
    if let Some(prev) = topk_prev {
        for &idx in prev {
            if idx < num_experts
                && let Some(slot) = out_feats.get_mut(oh_prev_start + idx)
            {
                *slot = ONE_HOT_ACTIVE;
            }
        }
    }
}

/// Evaluates `head` on `feats` into `logits` through the thread-local workspace (`L100.A.6`).
fn forward_head(head: &PrerouterHead, feats: &[f32], logits: &mut [f32]) {
    PREROUTER_TLS_SCRATCH.with_borrow_mut(|slot| {
        let scratch = slot.get_or_insert_with(PrerouterScratch::default);
        scratch.fit(head);
        head.forward_into(feats, logits, scratch);
    });
}

/// Mutable staging context for prerouter feature extraction and lookahead expert prediction.
#[derive(Debug)]
pub struct PrerouterContext<'a> {
    /// Active model reference.
    pub model: &'a Model,
    /// Previous top-k expert selections per layer.
    pub prev_topk: &'a mut [Option<Vec<usize>>],
    /// Predicted top-k expert indices per consumer layer.
    pub predicted_experts: &'a mut HashMap<usize, Vec<usize>>,
    /// Predicted raw prerouter logits per consumer layer.
    pub predicted_logits: &'a mut HashMap<usize, Vec<f32>>,
    /// Optional prerouter oracle for asynchronous lookahead staging.
    pub oracle: Option<&'a mut PrerouterOracle>,
    /// Routed expert scaling factor.
    pub routed_scaling: f32,
}

/// Executes the prerouter head for `owner_idx` and stages predictions for the next layer.
pub fn stage_layer_prerouter(
    owner_idx: usize,
    layer: &DecoderLayer,
    h_slice: &[f32],
    ctx: &mut PrerouterContext<'_>,
) {
    let Some(prerouter) = &layer.prerouter else {
        return;
    };
    let consumer_layer = owner_idx + NEXT_LAYER_OFFSET;
    let prev_topk = ctx
        .prev_topk
        .get(owner_idx)
        .and_then(Option::as_deref)
        .filter(|s| !s.is_empty());
    let routing = crate::oracle::PrerouterRoutingConfig::from_config(&ctx.model.config);
    let cur_topk: Option<Vec<usize>> = match &layer.mlp {
        MlpModule::Moe(moe) => {
            if let Some(existing) = ctx
                .prev_topk
                .get(owner_idx)
                .and_then(Option::as_ref)
                .filter(|v| !v.is_empty())
            {
                Some(existing.clone())
            } else {
                let mut router_logits = vec![ZERO_LOGIT; moe.num_experts];
                moe.compute_router_logits(h_slice, &mut router_logits);
                let (cur_indices, _) = if moe.is_softmax_routing {
                    MoeBlock::select_experts_softmax(&router_logits, moe.top_k)
                } else {
                    MoeBlock::select_experts(
                        &router_logits,
                        Some(&moe.expert_bias),
                        moe.top_k,
                        ctx.model.config.n_group,
                        ctx.model.config.topk_group,
                        ctx.routed_scaling,
                    )
                };
                Some(cur_indices)
            }
        }
        MlpModule::Dense(_) => None,
    };
    let feats = prerouter.build_head_features(h_slice, cur_topk.as_deref(), prev_topk);
    if let (Some(topk), Some(entry)) = (cur_topk, ctx.prev_topk.get_mut(owner_idx)) {
        *entry = Some(topk);
    }
    let mut logits = vec![ZERO_LOGIT; prerouter.num_experts];
    forward_head(prerouter, &feats, &mut logits);
    let (predicted_indices, _) = routing.select_experts(&logits, None);
    ctx.predicted_experts
        .insert(consumer_layer, predicted_indices.clone());
    ctx.predicted_logits.insert(consumer_layer, logits.clone());
    if let Some(oracle) = &mut ctx.oracle {
        oracle.submit_and_stage_prediction(consumer_layer, &feats, logits, predicted_indices);
    }
}

impl crate::state::SessionState {
    /// Return the number of times prerouter host synchronization (`.tolist`) was executed.
    #[must_use]
    pub const fn prerouter_host_sync_count(&self) -> usize {
        self.prerouter_host_sync_count
    }

    /// Increment `prerouter_host_sync_count` when streaming is active and per-layer prerouter staging ran.
    pub const fn record_prerouter_sync_if_streaming(&mut self) {
        if self.is_streaming_active() {
            self.prerouter_host_sync_count += 1;
        }
    }

    /// Check if prerouter predictions are staged.
    #[must_use]
    pub fn is_prerouter_staged(&self) -> bool {
        if let Some(oracle) = &self.oracle {
            if oracle.is_fault_injected() {
                return false;
            }
            if !oracle.is_empty() {
                return true;
            }
        }
        if !self.predicted_experts.is_empty() {
            return true;
        }
        // `StreamMode::SoftMiss` without an oracle resolves misses on-device and promotes them
        // asynchronously, so `stage_prerouter` intentionally stages nothing on the host.
        self.step > 0
            && self.oracle.is_none()
            && self
                .coordinator
                .as_ref()
                .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss)
    }

    /// Retrieve staged expert predictions for a specific consumer layer.
    #[must_use]
    pub fn predicted_experts_for_layer(&self, consumer_layer: usize) -> Option<&[usize]> {
        if let Some(oracle) = &self.oracle {
            if oracle.is_fault_injected() {
                return None;
            }
            if let Some(preds) = oracle.predicted_experts_for_layer(consumer_layer) {
                return Some(preds);
            }
        }
        self.predicted_experts
            .get(&consumer_layer)
            .map(Vec::as_slice)
    }

    /// Gate for the in-token lookahead in `advance_record` (`L100.A.2`): `consumer_layer` has a
    /// staged prediction — token-boundary or fresh per-layer — no ticket for it is in flight, and
    /// its owner layer will not issue the same lookahead from the `AwaitRouting` path, so firing
    /// here neither duplicates the token-boundary batch nor starves a fresher prediction.
    #[must_use]
    pub fn in_token_lookahead_pending(&self, model: &Model, consumer_layer: usize) -> bool {
        let Some(owner_layer) = consumer_layer.checked_sub(NEXT_LAYER_OFFSET) else {
            return false;
        };
        self.predicted_experts_for_layer(consumer_layer).is_some()
            && !self.coordinator.as_ref().is_some_and(|coordinator| {
                coordinator.has_active_prefetch_for_layer(flm_common::LayerIdx::new(consumer_layer))
            })
            && !self.await_routing_issues_lookahead(model, owner_layer)
    }

    /// `true` when `owner_layer`'s `AwaitRouting` path stages a fresh prediction and issues the
    /// lookahead for its consumer itself: a `MoE` layer evaluated by a prerouter head (per-layer
    /// or batched) whose routing hit is not guaranteed. Dense, head-less and guaranteed-hit owners
    /// never reach that path, so their consumers depend on `advance_record`.
    fn await_routing_issues_lookahead(&self, model: &Model, owner_layer: usize) -> bool {
        let owner_is_moe = model
            .plans
            .get(owner_layer)
            .is_some_and(|plan| matches!(plan.mlp, flm_common::MlpKind::Moe));
        let owner_has_head = model.batched_prerouter.is_some()
            || model
                .layers
                .get(owner_layer)
                .is_some_and(|layer| layer.prerouter.is_some());
        owner_is_moe
            && owner_has_head
            && !self.is_layer_hit_guaranteed(model, flm_common::LayerIdx::new(owner_layer))
    }

    /// Guaranteed-hit predicate of `DecodeStateMachine::record_moe_router`: `layer`'s routing
    /// resolves on the device without a host readback when the session is in resident mode and
    /// the layer's slot window binds as one chunk, or when nothing streams at all.
    #[must_use]
    pub fn is_layer_hit_guaranteed(&self, model: &Model, layer: flm_common::LayerIdx) -> bool {
        let is_guaranteed_mode = self.is_fully_resident
            || self.coordinator().is_some_and(|coordinator| {
                coordinator.mode() == flm_stream::StreamMode::Resident
                    && coordinator.residency().is_fully_resident()
            })
            || self
                .residency()
                .is_some_and(flm_stream::ResidencyManager::is_fully_resident);
        (is_guaranteed_mode
            && crate::state_machine::slots::is_state_layer_window_bindable(self, layer))
            || (!self.is_streaming_active() && model.expert_store.is_none())
    }

    /// Retire the coordinator's in-flight tickets for `layer` so their slots are resident before
    /// the layer's routing is recorded and the in-flight budget is free for its consumers.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] when a background prefetch ticket failed.
    pub fn complete_layer_prefetches(
        &mut self,
        layer: flm_common::LayerIdx,
    ) -> flm_common::Result<()> {
        if let Some(coordinator) = self.coordinator.as_mut() {
            coordinator
                .complete_layer_prefetches(layer)
                .map_err(|err| {
                    flm_common::Error::Compute(format!("Layer prefetch completion failed: {err}"))
                })?;
        }
        Ok(())
    }

    /// Pause speculative coprocessor submissions during multi-second prompt prefill (`L76.E.2`).
    pub fn pause_oracle_for_prefill(&mut self) {
        if let Some(oracle) = &mut self.oracle {
            oracle.pause_for_prefill();
        }
    }

    /// Resume step-scoped (`deadline: None`) speculative coprocessor submissions at the decode transition (`L76.E.2`).
    pub const fn resume_oracle_for_decode(&mut self) {
        if let Some(oracle) = &mut self.oracle {
            oracle.resume_for_decode();
        }
    }

    /// Retrieve prediction for consumer layer, querying oracle if attached,
    /// or falling back to staged predictions in session state.
    ///
    /// Immediately issues `store.advise_expert(layer, expert, Advice::WillNeed)` kernel
    /// async readahead for all harvested expert IDs so OS page-in precedes GPU layer execution (`L76.E.2`).
    pub fn take_prediction(&mut self, consumer_layer: usize) -> Option<&[usize]> {
        let layer_idx = flm_common::LayerIdx::new(consumer_layer);
        if let Some(oracle) = &mut self.oracle {
            if oracle.is_fault_injected() {
                return None;
            }
            if self.coordinator.is_none()
                && let Some(io_pool) = &self.io_pool
                && let Some(store) = io_pool.store()
                && oracle.readahead_advised_count() == 0
            {
                oracle.set_readahead_store(Some(std::sync::Arc::clone(store)));
            }
            if let Some(preds) = oracle.take_prediction(consumer_layer) {
                if self.coordinator.is_none()
                    && let Some(io_pool) = &self.io_pool
                {
                    let advised_count = io_pool.advise_predicted_experts(layer_idx, preds);
                    tracing::trace!(
                        ?layer_idx,
                        advised_count,
                        "advised predicted experts from oracle"
                    );
                }
                return Some(preds);
            }
        }
        if let Some(preds) = self
            .predicted_experts
            .get(&consumer_layer)
            .map(Vec::as_slice)
        {
            if self.coordinator.is_none()
                && let Some(io_pool) = &self.io_pool
            {
                let advised_count = io_pool.advise_predicted_experts(layer_idx, preds);
                tracing::trace!(
                    ?layer_idx,
                    advised_count,
                    "advised predicted experts from cached map"
                );
            }
            return Some(preds);
        }
        None
    }

    /// Trap T9: Submits speculative prerouter features to the background graph coprocessor (`L83.F.2`, `L83.F.3`).
    ///
    /// Unified with `stage_layer_prerouter` on `layer.prerouter.is_some` and never early-returns
    /// when `self.predicted_experts` is already populated.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on fatal failure. Non-fatal graph submission issues are logged.
    pub fn submit_oracle_features(&mut self, model: &Model) -> flm_common::Result<()> {
        let Some(oracle) = &mut self.oracle else {
            return Ok(());
        };
        if !oracle.has_graph() || oracle.phase() == crate::oracle::OraclePhase::PrefillPaused {
            return Ok(());
        }
        if let Some(io_pool) = &self.io_pool
            && let Some(store) = io_pool.store()
        {
            oracle.set_readahead_store(Some(std::sync::Arc::clone(store)));
        }

        let hidden_size = model.config.hidden_size;
        let (raw_slice, prev_topk) = self.model_state.prerouter_views_mut(hidden_size);
        let h_slice = if raw_slice.is_empty() {
            crate::state::ZERO_HIDDEN_FALLBACK
                .get(..hidden_size)
                .unwrap_or(&[])
        } else {
            raw_slice
        };

        let routed_scaling = flm_common::sampling::f64_to_f32_lossy(
            model.config.routed_scaling_factor,
            flm_model::constants::ROUTED_SCALING_FACTOR,
        );

        let mut ctx = PrerouterContext {
            model,
            prev_topk,
            predicted_experts: &mut self.predicted_experts,
            predicted_logits: &mut self.predicted_logits,
            oracle: self.oracle.as_mut(),
            routed_scaling,
        };

        for (owner_idx, layer) in model.layers.iter().enumerate() {
            if layer.prerouter.is_some() {
                stage_layer_prerouter(owner_idx, layer, h_slice, &mut ctx);
            }
        }
        Ok(())
    }

    /// Trap T9: Stage the prerouter prediction at the end of prefill so that
    /// decode step 0 has pre-staged expert predictions.
    ///
    /// Evaluates the prerouter feature vector from the last prompt token (`prefill_len - 1`)
    /// across all owner layers owning prerouter heads to predict the
    /// initial expert sets for consumer layers.
    ///
    /// If no prerouter heads are present in the model, cleanly falls back to demand-paging (no-op).
    pub fn stage_prerouter(&mut self, model: &Model) {
        if self.is_resident_mode_fully_resident() {
            return;
        }
        if self
            .coordinator
            .as_ref()
            .is_some_and(|c| c.mode() == flm_stream::StreamMode::SoftMiss)
            && self.oracle.is_none()
        {
            self.predicted_experts.clear();
            self.predicted_logits.clear();
            return;
        }
        let has_prerouter = model.batched_prerouter.is_some()
            || model.layers.iter().any(|layer| layer.prerouter.is_some());
        let has_headless_predictions = self.coordinator.is_some()
            && model.layers.len() > flm_model::PREROUTER_START_LAYER
            && self
                .model_state
                .prev_topk
                .iter()
                .take(flm_model::PREROUTER_START_LAYER + 1)
                .any(|opt| opt.as_ref().is_some_and(|v| !v.is_empty()));
        if (!has_prerouter && !has_headless_predictions)
            || self.token_history.is_empty()
            || self.step == 0
        {
            return;
        }

        if let Some(ref batched) = model.batched_prerouter {
            self.stage_all_prerouter(model, batched);
            self.stage_headless_layer_predictions(model);
            return;
        }

        self.stage_prerouter_for_step(model);
        self.stage_headless_layer_predictions(model);
    }

    /// Stage previous-token routed sets from `prev_topk` as predictions for headless layers (`L100.A.5`).
    ///
    /// Disabled when `model` carries real per-layer prerouter heads (`L188.B`): previous-token
    /// routed experts are already warm in LRU, and queueing headless `L1..7` / `L0..6` speculative
    /// tickets wastes I/O bandwidth and starves real prerouter consumer layers (`L8..23` / `L7..39`).
    pub fn stage_headless_layer_predictions(&mut self, model: &Model) {
        if model.has_prerouter() || (self.coordinator.is_none() && self.oracle.is_none()) {
            return;
        }
        let first_owner = model
            .batched_prerouter
            .as_ref()
            .and_then(|b| b.owner_layers.first().copied())
            .or_else(|| model.layers.iter().position(|l| l.prerouter.is_some()));
        let max_headless_layer = first_owner
            .unwrap_or(flm_model::PREROUTER_START_LAYER)
            .min(model.layers.len().saturating_sub(1));
        if max_headless_layer == 0 {
            return;
        }
        for layer in 1..=max_headless_layer {
            if model
                .layers
                .get(layer - 1)
                .and_then(|l| l.prerouter.as_ref())
                .is_some()
            {
                continue;
            }
            if let Some(Some(prev_routed)) = self.model_state.prev_topk.get(layer)
                && !prev_routed.is_empty()
            {
                let entry = self.predicted_experts.entry(layer).or_default();
                if entry.is_empty() {
                    entry.extend_from_slice(prev_routed);
                }
                if let Some(oracle) = &mut self.oracle {
                    oracle.stage_prediction(layer, Vec::new(), prev_routed.clone());
                }
            }
        }
    }

    /// Stage prerouter predictions for an individual decode step.
    pub fn stage_prerouter_for_step(&mut self, model: &Model) {
        self.predicted_experts.clear();
        self.predicted_logits.clear();
        if let Some(o) = &mut self.oracle {
            o.resume_for_decode();
            o.reset();
            if let Some(io_pool) = &self.io_pool
                && let Some(store) = io_pool.store()
            {
                o.set_readahead_store(Some(std::sync::Arc::clone(store)));
            }
        }

        let streaming_active = self.is_streaming_active();
        if streaming_active {
            self.prerouter_host_sync_count += 1;
        }

        let hidden_size = model.config.hidden_size;

        let (raw_slice, prev_topk) = self.model_state.prerouter_views_mut(hidden_size);
        let h_slice = if raw_slice.is_empty() {
            crate::state::ZERO_HIDDEN_FALLBACK
                .get(..hidden_size)
                .unwrap_or(&[])
        } else {
            raw_slice
        };

        let routed_scaling = flm_common::sampling::f64_to_f32_lossy(
            model.config.routed_scaling_factor,
            flm_model::constants::ROUTED_SCALING_FACTOR,
        );

        let mut ctx = PrerouterContext {
            model,
            prev_topk,
            predicted_experts: &mut self.predicted_experts,
            predicted_logits: &mut self.predicted_logits,
            oracle: self.oracle.as_mut(),
            routed_scaling,
        };

        for (owner_idx, layer) in model.layers.iter().enumerate() {
            stage_layer_prerouter(owner_idx, layer, h_slice, &mut ctx);
        }
    }

    /// Evaluates `owner_idx`'s prerouter head immediately upon capturing the current token's
    /// `layer_m_in[owner_idx]` and `prev_topk[owner_idx]`, staging predictions for
    /// `consumer_layer = owner_idx + 1` on the current token so `trigger_lookahead_prefetch`
    /// prefetches the current token's consumer layer rather than the previous token's.
    pub fn stage_single_layer_prerouter(&mut self, model: &Model, owner_idx: usize) {
        if self.coordinator.as_ref().is_some_and(|c| {
            c.mode() == flm_stream::StreamMode::Resident && c.residency().is_fully_resident()
        }) {
            return;
        }
        let Some(prerouter) = model
            .layers
            .get(owner_idx)
            .and_then(|l| l.prerouter.as_ref())
        else {
            return;
        };
        let hidden_size = model.config.hidden_size;
        let Some(m_in_slice) = self
            .model_state
            .layer_m_in
            .get(owner_idx)
            .and_then(|v| v.get(..hidden_size))
            .filter(|s| !s.is_empty())
        else {
            return;
        };
        let cur_topk = self
            .model_state
            .prev_topk
            .get(owner_idx)
            .and_then(Option::as_deref)
            .filter(|s| !s.is_empty());
        let prev_topk = self
            .model_state
            .prev_prev_topk
            .get(owner_idx)
            .and_then(Option::as_deref)
            .filter(|s| !s.is_empty());

        let feats = prerouter.build_head_features(m_in_slice, cur_topk, prev_topk);
        let mut logits = vec![ZERO_LOGIT; prerouter.num_experts];
        forward_head(prerouter, &feats, &mut logits);

        let routing = crate::oracle::PrerouterRoutingConfig::from_config(&model.config);
        let consumer_layer = owner_idx + NEXT_LAYER_OFFSET;

        let (predicted_indices, _) = routing.select_experts(&logits, None);
        let streaming_active = self.is_streaming_active();
        if streaming_active {
            self.predicted_experts
                .insert(consumer_layer, predicted_indices.clone());
        }
        if let Some(oracle) = &mut self.oracle {
            oracle.submit_and_stage_prediction(
                consumer_layer,
                &feats,
                logits.clone(),
                predicted_indices,
            );
        }
        self.predicted_logits.insert(consumer_layer, logits);
    }

    fn build_batched_owner_features(
        model: &Model,
        batched: &flm_model::modules::BatchedPrerouter,
        routing: &crate::oracle::PrerouterRoutingConfig,
        model_state: &mut flm_model::model::ModelState,
        ws: &mut BatchedPrerouterWorkspace,
    ) {
        let hidden_size = model.config.hidden_size;
        let flm_model::model::ModelState {
            ref last_hidden,
            ref h,
            ref layer_m_in,
            ref mut prev_topk,
            ref prev_prev_topk,
            ..
        } = *model_state;
        if hidden_size > crate::state::ZERO_HIDDEN_FALLBACK.len()
            && ws.zero_hidden.len() < hidden_size
        {
            ws.zero_hidden.resize(hidden_size, ZERO_LOGIT);
        }
        let zero_fallback = crate::state::ZERO_HIDDEN_FALLBACK
            .get(..hidden_size)
            .unwrap_or_else(|| ws.zero_hidden.get(..hidden_size).unwrap_or(&[]));
        let fallback_h: &[f32] = last_hidden
            .get(..hidden_size)
            .filter(|s| s.iter().any(|&x| x != 0.0))
            .or_else(|| h.get(..hidden_size).filter(|s| s.iter().any(|&x| x != 0.0)))
            .or_else(|| last_hidden.get(..hidden_size))
            .unwrap_or(zero_fallback);

        ws.stacked_feats.clear();
        ws.stacked_feats
            .reserve(batched.num_heads() * batched.feat_dim);

        for &owner_idx in &batched.owner_layers {
            let m_in_slice = layer_m_in
                .get(owner_idx)
                .and_then(|v| v.get(..hidden_size))
                .filter(|s| s.iter().any(|&x| x != 0.0))
                .unwrap_or(fallback_h);
            let existing_cur_topk = prev_topk.get(owner_idx).and_then(Option::as_deref);
            let prev_layer_topk = prev_prev_topk.get(owner_idx).and_then(Option::as_deref);

            let computed_topk: Option<Vec<usize>> = if existing_cur_topk.is_none() {
                model.layers.get(owner_idx).and_then(|layer| {
                    let MlpModule::Moe(moe) = &layer.mlp else {
                        return None;
                    };
                    ws.router_logits.clear();
                    ws.router_logits.resize(moe.num_experts, ZERO_LOGIT);
                    moe.compute_router_logits(m_in_slice, &mut ws.router_logits);
                    Some(
                        if moe.is_softmax_routing {
                            MoeBlock::select_experts_softmax(&ws.router_logits, moe.top_k)
                        } else {
                            MoeBlock::select_experts(
                                &ws.router_logits,
                                Some(&moe.expert_bias),
                                moe.top_k,
                                model.config.n_group,
                                model.config.topk_group,
                                routing.routed_scaling,
                            )
                        }
                        .0,
                    )
                })
            } else {
                None
            };
            let cur_topk = existing_cur_topk.or(computed_topk.as_deref());
            append_prerouter_features(
                &mut ws.stacked_feats,
                m_in_slice,
                batched.num_experts,
                cur_topk,
                prev_layer_topk,
            );
            if let (Some(topk), Some(entry)) = (computed_topk, prev_topk.get_mut(owner_idx)) {
                *entry = Some(topk);
            }
        }
    }

    /// Evaluates stacked prerouter heads in a single batched pass across all owner layers.
    ///
    /// When streaming is disabled (`slot_pool` and `residency` are None), skips host-side `.tolist`
    /// synchronization and does not increment `prerouter_host_sync_count` (L13.13 / L13.26).
    pub fn stage_all_prerouter(
        &mut self,
        model: &Model,
        batched: &flm_model::modules::BatchedPrerouter,
    ) {
        if (self.oracle.is_none()
            && self.coordinator.as_ref().is_some_and(|c| {
                c.mode() == flm_stream::StreamMode::Resident && c.residency().is_fully_resident()
            }))
            || self.token_history.is_empty()
            || self.step == 0
        {
            return;
        }

        let streaming_active = self.is_streaming_active();
        if streaming_active {
            self.predicted_experts.retain(|&k, _| {
                batched
                    .owner_layers
                    .iter()
                    .any(|&o| o + NEXT_LAYER_OFFSET == k)
            });
            self.prerouter_host_sync_count += 1;
        } else {
            self.predicted_experts.clear();
        }
        self.predicted_logits.retain(|&k, _| {
            batched
                .owner_layers
                .iter()
                .any(|&o| o + NEXT_LAYER_OFFSET == k)
        });
        if let Some(o) = &mut self.oracle {
            o.resume_for_decode();
            o.reset();
            if self.coordinator.is_none()
                && let Some(io_pool) = &self.io_pool
                && let Some(store) = io_pool.store()
            {
                o.set_readahead_store(Some(std::sync::Arc::clone(store)));
            }
        }

        let routing = crate::oracle::PrerouterRoutingConfig::from_config(&model.config);
        let num_heads = batched.num_heads();
        let feat_dim = batched.feat_dim;

        BATCHED_PREROUTER_TLS_WS.with_borrow_mut(|slot| {
            let ws = slot.get_or_insert_with(BatchedPrerouterWorkspace::default);
            Self::build_batched_owner_features(model, batched, &routing, &mut self.model_state, ws);
            ws.stacked_logits.clear();
            ws.stacked_logits
                .resize(num_heads * batched.num_experts, ZERO_LOGIT);
            batched.forward(&ws.stacked_feats, &mut ws.stacked_logits);

            for (i, &owner_idx) in batched.owner_layers.iter().enumerate() {
                let consumer_layer = owner_idx + NEXT_LAYER_OFFSET;
                let start = i * batched.num_experts;
                let end = start + batched.num_experts;
                let Some(slice) = ws.stacked_logits.get(start..end) else {
                    continue;
                };
                if streaming_active || self.oracle.is_some() {
                    let (predicted_indices, _) = routing.select_experts(slice, None);
                    if let Some(oracle) = &mut self.oracle {
                        if streaming_active {
                            let dst_exp = self.predicted_experts.entry(consumer_layer).or_default();
                            dst_exp.clear();
                            dst_exp.extend_from_slice(&predicted_indices);
                        }
                        let feat_start = i * feat_dim;
                        let feat_end = feat_start + feat_dim;
                        let head_feats = ws.stacked_feats.get(feat_start..feat_end).unwrap_or(&[]);
                        oracle.submit_and_stage_prediction(
                            consumer_layer,
                            head_feats,
                            slice.to_vec(),
                            predicted_indices,
                        );
                    } else if streaming_active {
                        if let Some(dst_exp) = self.predicted_experts.get_mut(&consumer_layer) {
                            dst_exp.clear();
                            dst_exp.extend_from_slice(&predicted_indices);
                        } else {
                            self.predicted_experts
                                .insert(consumer_layer, predicted_indices);
                        }
                    }
                }
                let dst_logits = self.predicted_logits.entry(consumer_layer).or_default();
                dst_logits.clear();
                dst_logits.extend_from_slice(slice);
            }
        });
    }

    /// Trigger speculative lookahead prefetch for all staged predictions across consumer layers.
    ///
    /// With a coordinator every staged consumer layer is ticketed nearest-first under the slot
    /// budget of [`flm_stream::PrefetchCoordinator::issue_boundary_prefetch`] (`L100.A.1`);
    /// without one, each layer goes through the residency-only lookahead path.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if prefetch queueing fails.
    pub fn trigger_prerouter_prefetch_all(&mut self) -> flm_common::Result<usize> {
        self.trigger_prerouter_prefetch_all_for_model(None)
    }

    /// Issue lookahead prefetch across all staged consumer layers, uploading in-memory expert weights when no `IoPool` coordinator is attached.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if prefetch queueing or slot upload fails.
    pub fn trigger_prerouter_prefetch_all_with_model(
        &mut self,
        model: &Model,
    ) -> flm_common::Result<usize> {
        self.trigger_prerouter_prefetch_all_for_model(Some(model))
    }

    fn trigger_prerouter_prefetch_all_for_model(
        &mut self,
        model: Option<&Model>,
    ) -> flm_common::Result<usize> {
        const MAX_STACK_BOUNDARY_TARGETS: usize = 512;

        if !self.is_streaming_active()
            || self
                .residency()
                .is_some_and(flm_stream::ResidencyManager::is_fully_resident)
            || self.coordinator.as_ref().is_some_and(|c| {
                c.mode() == flm_stream::StreamMode::Resident && c.residency().is_fully_resident()
            })
        {
            return Ok(0);
        }
        let has_oracle = self
            .oracle
            .as_ref()
            .is_some_and(|o| !o.is_fault_injected() && !o.is_empty());
        if self.predicted_experts.is_empty() && !has_oracle {
            return Ok(0);
        }
        let mut stack_consumer_layers = [0usize; MAX_STACK_CONSUMER_LAYERS];
        let mut consumer_layer_count = 0usize;
        for &l in self.predicted_experts.keys() {
            if let Some(dst) = stack_consumer_layers.get_mut(consumer_layer_count) {
                *dst = l;
                consumer_layer_count += 1;
            }
        }
        let num_layers = self.model_state.prev_topk.len();
        if let Some(oracle) = &mut self.oracle
            && !oracle.is_fault_injected()
            && !oracle.is_empty()
        {
            for l in 0..num_layers {
                let already_present = stack_consumer_layers
                    .get(..consumer_layer_count)
                    .is_some_and(|s| s.contains(&l));
                if oracle.take_prediction(l).is_some()
                    && !already_present
                    && let Some(dst) = stack_consumer_layers.get_mut(consumer_layer_count)
                {
                    *dst = l;
                    consumer_layer_count += 1;
                }
            }
        }
        let Some(consumer_layers) = stack_consumer_layers.get_mut(..consumer_layer_count) else {
            return Ok(0);
        };
        consumer_layers.sort_unstable();

        let model_has_prerouter = model.is_some_and(Model::has_prerouter);
        let is_prerouter_consumer = |layer: usize| -> bool {
            match model {
                Some(m) if model_has_prerouter => {
                    if let Some(owner_layer) = layer.checked_sub(1) {
                        let has_per_layer = m
                            .layers
                            .get(owner_layer)
                            .is_some_and(|owner| owner.prerouter.is_some());
                        let has_batched = m
                            .batched_prerouter
                            .as_ref()
                            .is_some_and(|bp| bp.owner_layers.contains(&owner_layer));
                        has_per_layer || has_batched
                    } else {
                        false
                    }
                }
                _ => true,
            }
        };

        let mut stack_targets = [(flm_common::LayerIdx::new(0), flm_common::ExpertId::new(0));
            MAX_STACK_BOUNDARY_TARGETS];
        let mut target_count = 0usize;
        for &layer in &*consumer_layers {
            if !is_prerouter_consumer(layer) {
                continue;
            }
            if let Some(preds) = self.predicted_experts_for_layer(layer) {
                let layer_idx = flm_common::LayerIdx::new(layer);
                if let Some(io_pool) = &self.io_pool
                    && let Some(store) = io_pool.store()
                {
                    let res_ref = self
                        .coordinator
                        .as_ref()
                        .map(flm_stream::PrefetchCoordinator::residency)
                        .or(self.residency.as_ref());
                    for &exp in preds {
                        let exp_id = flm_common::ExpertId::new(exp);
                        let is_absent = res_ref.is_none_or(|r| {
                            matches!(r.peek(layer_idx, exp_id), flm_stream::Residency::Absent)
                        });
                        if is_absent {
                            store.advise_expert(
                                layer_idx,
                                exp_id,
                                flm_safetensors::Advice::WillNeed,
                            );
                        }
                    }
                }
                for &exp in preds {
                    if let Some(dst) = stack_targets.get_mut(target_count) {
                        *dst = (layer_idx, flm_common::ExpertId::new(exp));
                        target_count += 1;
                    }
                }
            }
        }
        let Some(targets) = stack_targets.get(..target_count) else {
            return Ok(0);
        };
        if targets.is_empty() {
            return Ok(0);
        }
        if let Some(coord) = &mut self.coordinator {
            let mut issued = coord.issue_boundary_prefetch(targets).map_err(|err| {
                flm_common::Error::Compute(format!("Prefetch request failed: {err}"))
            })?;
            if model.is_none_or(Model::has_prerouter) {
                issued = issued.saturating_add(Self::issue_full_partition_boundary_lookahead(
                    coord, targets, issued,
                )?);
            }
            if coord.io_pool().is_none()
                && let Some(m) = model
            {
                crate::decode::helpers::upload_in_memory_coord_prefetches(
                    m,
                    coord,
                    self.slot_pool.as_ref(),
                    targets,
                )?;
            }
            Ok(issued)
        } else {
            let mut count = 0;
            for &l in &*consumer_layers {
                crate::decode::helpers::trigger_lookahead_prefetch_with_model(model, self, l)?;
                count += 1;
            }
            Ok(count)
        }
    }

    /// Warm the residency cache for all staged consumer layer predictions after prefill completes.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if prefetch queueing encounters a fatal compute error.
    pub fn prefetch_from_prefill(&mut self, model: &Model) -> flm_common::Result<()> {
        if self.is_streaming_active() {
            self.trigger_prerouter_prefetch_all_with_model(model)?;
        }
        Ok(())
    }

    /// Intra-prefill cross-layer lookahead prefetching (`Layer l -> Layer l + 1`).
    ///
    /// Invoked immediately after Layer `owner_layer` completes self-attention + residual add
    /// (`x_mid_batch`, shape `[num_tokens, hidden_size]`) and before launching Layer `owner_layer`'s
    /// MoE expert evaluation (`docs/design/memory_budget_and_hot_path.md` §3.8 item 2).
    ///
    /// When `self.coordinator_mut` is active and Layer `owner_layer + 1` is an MoE layer
    /// (and not already `is_layer_fully_resident(owner_layer + 1)`), predicts Layer `owner_layer + 1`'s
    /// top experts from `x_mid_batch` (using Layer `owner_layer`'s `PrerouterHead` if present or
    /// Layer `owner_layer + 1`'s gate projection via `schedule_lookahead_gate_prefetch_into`) and
    /// submits `Priority::Normal` lookahead prefetch tickets to `PrefetchCoordinator` before
    /// Layer `owner_layer`'s MoE pass executes.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if gate projection or prefetch queue submission fails.
    pub fn schedule_prefill_cross_layer_lookahead(
        &mut self,
        model: &Model,
        owner_layer: usize,
        x_mid_batch: &[f32],
    ) -> flm_common::Result<usize> {
        if let Some(coord_mut) = self.coordinator_mut()
            && (coord_mut.mode() != flm_stream::StreamMode::Resident
                || !coord_mut.residency().is_fully_resident())
        {
            coord_mut
                .complete_layer_prefetches(flm_common::LayerIdx::new(owner_layer))
                .map_err(|err| {
                    flm_common::Error::Compute(format!(
                        "failed to complete layer {owner_layer} lookahead prefetches: {err}"
                    ))
                })?;
        }
        let next_layer_idx = owner_layer + NEXT_LAYER_OFFSET;
        let Some(next_layer) = model.layers.get(next_layer_idx) else {
            return Ok(0);
        };
        let MlpModule::Moe(next_moe) = &next_layer.mlp else {
            return Ok(0);
        };
        let hidden_size = model.config.hidden_size;
        if hidden_size == 0 || x_mid_batch.len() < hidden_size {
            return Ok(0);
        }
        let num_tokens = x_mid_batch.len().div_euclid(hidden_size);
        if num_tokens == 0 {
            return Ok(0);
        }
        let Some(coord) = self.coordinator.as_ref() else {
            return Ok(0);
        };
        if (coord.mode() == flm_stream::StreamMode::Resident
            && coord.residency().is_fully_resident())
            || coord.prefetch_depth() == 0
            || (coord.mode() != flm_stream::StreamMode::Replace
                && coord.strategy() == flm_stream::MoePrefetchStrategy::Disabled
                && self.oracle.is_none())
            || coord.residency().is_layer_fully_resident(next_layer_idx)
        {
            return Ok(0);
        }

        let next_layer_id = flm_common::LayerIdx::new(next_layer_idx);
        let next_layer_slots = coord
            .residency()
            .layer_partition(next_layer_id)
            .map_or_else(
                || coord.residency().num_slots(),
                flm_stream::LayerSlotPartition::len,
            );
        let max_budget =
            (coord.prefetch_depth() * coord.routing_top_k()).min(next_layer_slots >> 1);
        let top_k_prefetch = (coord.prefetch_depth() * next_moe.top_k.max(1))
            .min(max_budget)
            .min(next_moe.num_experts)
            .min(flm_stream::MAX_STACK_LAYER_EXPERTS);
        if top_k_prefetch == 0 {
            return Ok(0);
        }
        let maybe_store = self
            .io_pool
            .as_ref()
            .and_then(|p| p.store())
            .cloned()
            .or_else(|| {
                self.coordinator
                    .as_ref()
                    .and_then(flm_stream::PrefetchCoordinator::io_pool)
                    .and_then(|p| p.store())
                    .cloned()
            });

        let Some(boundary_h) = x_mid_batch.chunks_exact(hidden_size).next_back() else {
            return Ok(0);
        };

        if let Some(prerouter) = model
            .layers
            .get(owner_layer)
            .and_then(|l| l.prerouter.as_ref())
        {
            let num_exp = prerouter.num_experts.min(next_moe.num_experts);
            if num_exp == 0 {
                return Ok(0);
            }
            let boundary_logits = prerouter.predict_from_hidden(boundary_h);
            let mut scored: Vec<(usize, f32)> = boundary_logits
                .get(..num_exp)
                .unwrap_or(&boundary_logits)
                .iter()
                .copied()
                .enumerate()
                .collect();
            scored.sort_by(|&(idx_a, score_a), &(idx_b, score_b)| {
                score_b.total_cmp(&score_a).then_with(|| idx_a.cmp(&idx_b))
            });
            let k = top_k_prefetch.min(num_exp);
            let mut union_experts: Vec<flm_common::ExpertId> = scored
                .iter()
                .take(k)
                .map(|&(idx, _)| flm_common::ExpertId::new(idx))
                .collect();
            if union_experts.len() > max_budget {
                union_experts.truncate(max_budget);
            }

            if let Some(store) = &maybe_store {
                for &exp in &union_experts {
                    store.advise_expert(next_layer_id, exp, flm_safetensors::Advice::WillNeed);
                }
            }

            let predicted_usize: Vec<usize> = union_experts.iter().map(|e| e.get()).collect();
            self.predicted_experts
                .insert(next_layer_idx, predicted_usize);
            self.predicted_logits
                .insert(next_layer_idx, boundary_logits);

            let Some(coord_mut) = self.coordinator_mut() else {
                return Ok(0);
            };
            let scheduled = coord_mut
                .submit_speculative_bundles(&[(next_layer_idx, union_experts)])
                .map_err(|err| {
                    flm_common::Error::Compute(format!(
                        "intra-prefill prerouter prefetch failed for layer {next_layer_idx}: {err}"
                    ))
                })?;
            return Ok(scheduled);
        }

        let mut out_predicted = [flm_common::ExpertId::new(0); flm_stream::MAX_STACK_LAYER_EXPERTS];
        let Some(coord_mut) = self.coordinator_mut() else {
            return Ok(0);
        };
        let count = coord_mut
            .schedule_lookahead_gate_prefetch_into(
                next_layer_id,
                boundary_h,
                &next_moe.gate_weight,
                next_moe.num_experts,
                top_k_prefetch,
                &mut out_predicted,
            )
            .map_err(|err| {
                flm_common::Error::Compute(format!(
                    "intra-prefill gate lookahead prefetch failed for layer {next_layer_idx}: {err}"
                ))
            })?;
        let predicted_slice = out_predicted.get(..count).unwrap_or(&[]);
        if let Some(store) = &maybe_store {
            for &exp in predicted_slice {
                store.advise_expert(next_layer_id, exp, flm_safetensors::Advice::WillNeed);
            }
        }
        let predicted_usize: Vec<usize> = predicted_slice.iter().map(|exp| exp.get()).collect();
        self.predicted_experts
            .insert(next_layer_idx, predicted_usize);
        Ok(count)
    }

    /// Return the streaming coordinator as a `StreamManager` reference (`L83.A.8`).
    #[must_use]
    pub const fn stream_mgr(&self) -> Option<&flm_stream::PrefetchCoordinator> {
        self.coordinator.as_ref()
    }

    /// Return the streaming coordinator as a mutable `StreamManager` reference (`L83.A.8`).
    pub const fn stream_mgr_mut(&mut self) -> Option<&mut flm_stream::PrefetchCoordinator> {
        self.coordinator.as_mut()
    }

    /// Return the number of submitted tickets for the given `SubmitKind` (`L83.A.8`).
    #[must_use]
    pub fn submitted_tickets_count(&self, kind: flm_stream::SubmitKind) -> u64 {
        self.coordinator
            .as_ref()
            .map_or(0, |c| c.submitted_tickets_count(kind))
    }
}
