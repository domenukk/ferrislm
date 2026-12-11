//! Per-shard GPU `IoPool` on-demand expert demand-pager for partially resident `StreamedMoe`
//! layer-range workers (`Track L199.D`).
//!
//! When all active `StreamedMoe` layers in a worker's `LayerRange` are already `100%` resident in
//! [`super::ShardSlotPool`], [`super::GpuLayerRangeResources`] stays on the zero-overhead
//! single-`CommandStream` [`Model::record_layer_range`] fast path. When background memory pressure
//! leaves fewer slots than active routed experts (`unmapped > 0`) and both [`ResidencyManager`]
//! and [`IoPool`] are attached, [`ShardDemandPager`] splits each streamed MoE layer at the router,
//! resolves missing experts synchronously through [`PrefetchCoordinator::resolve_layer_experts_into`],
//! syncs the updated device indirection LUT (capturing both fills and cross-layer LRU evictions),
//! executes [`Model::record_layer_moe_finish`], and unpins the layer's slots once the GPU finishes.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{Error, ExpertId, LayerIdx, Result, SlotId};
use flm_model::model::{ForwardParams, Model, graph_weights::MlpWeights};
use flm_stream::{
    IoPool, MAX_STACK_LAYER_EXPERTS, PrefetchCoordinator, Residency, ResidencyManager, SlotPool,
    StreamMode, StreamOptions,
};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, TypedBuffer};

use super::{GpuLayerRangeResources, ShardSlotPool};

const ZERO_USIZE: usize = 0;
const ONE_USIZE: usize = 1;

/// Synchronous per-shard GPU expert demand-pager backed by [`PrefetchCoordinator`] and [`IoPool`].
#[derive(Debug)]
pub struct ShardDemandPager {
    coordinator: Mutex<PrefetchCoordinator>,
    router_indices: TypedBuffer<u32>,
    slot_indices: TypedBuffer<u32>,
    router_weights: TypedBuffer<f32>,
    top_k: usize,
    demand_misses_repaired: AtomicU64,
}

impl ShardDemandPager {
    /// Builds a [`ShardDemandPager`] around a cloned `residency` template, active `io_pool`,
    /// device `slot_pool`, and per-token routed expert count `top_k`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `top_k` is zero or exceeds [`MAX_STACK_LAYER_EXPERTS`], or
    /// [`Error::Compute`] if allocating device router readback buffers fails.
    pub fn new(
        ctx: &dyn ComputeDevice,
        residency: ResidencyManager,
        io_pool: Arc<IoPool>,
        slot_pool: Arc<dyn SlotPool>,
        top_k: usize,
    ) -> Result<Self> {
        if top_k == ZERO_USIZE || top_k > MAX_STACK_LAYER_EXPERTS {
            return Err(Error::Config(format!(
                "shard demand pager top_k={top_k} must be in 1..={MAX_STACK_LAYER_EXPERTS}"
            )));
        }
        let router_indices = ctx.storage::<u32>(top_k).map_err(|err| {
            Error::Compute(format!(
                "layer-range GPU demand pager router_indices alloc failed: {err}"
            ))
        })?;
        let slot_indices = ctx.storage::<u32>(top_k).map_err(|err| {
            Error::Compute(format!(
                "layer-range GPU demand pager slot_indices alloc failed: {err}"
            ))
        })?;
        let router_weights = ctx.storage::<f32>(top_k).map_err(|err| {
            Error::Compute(format!(
                "layer-range GPU demand pager router_weights alloc failed: {err}"
            ))
        })?;
        let opts = StreamOptions {
            mode: StreamMode::Verify,
            slots: slot_pool.num_slots(),
            prefetch_depth: ZERO_USIZE,
            pin_predicted: false,
            ..StreamOptions::default()
        };
        let coordinator =
            PrefetchCoordinator::with_optional_io(residency, Some(io_pool), slot_pool, &opts);
        Ok(Self {
            coordinator: Mutex::new(coordinator),
            router_indices,
            slot_indices,
            router_weights,
            top_k,
            demand_misses_repaired: AtomicU64::new(0),
        })
    }

    /// Cumulative count of missing routed experts loaded on demand into `ShardSlotPool`.
    #[must_use]
    pub fn demand_misses_repaired(&self) -> u64 {
        self.demand_misses_repaired.load(Ordering::Relaxed)
    }

    /// Executes `start_layer..end_layer` for one token, demand-paging missing experts on any
    /// `StreamedMoe` layer before dispatching `record_layer_moe_finish`.
    ///
    /// # Errors
    /// Returns [`Error`] on command recording, submission, router readback, I/O repair, or LUT
    /// synchronization failures.
    pub fn execute_token_layers(
        &self,
        model: &Model,
        params: &ForwardParams<'_>,
        shard_pool: &ShardSlotPool,
        start_layer: usize,
        end_layer: usize,
    ) -> Result<()> {
        if start_layer > end_layer || end_layer > model.layers.len() {
            return Err(Error::Config(format!(
                "invalid paged layer range [{start_layer}..{end_layer}) for model with {} layers",
                model.layers.len()
            )));
        }
        let range_scoped = params.state.layers.len() == end_layer.saturating_sub(start_layer);
        let mut pending_cmd: Option<CommandStream> = None;

        for idx in start_layer..end_layer {
            let layer_idx = LayerIdx::new(idx);
            let state_idx = if range_scoped {
                idx.saturating_sub(start_layer)
            } else {
                idx
            };
            let lw = params.weights.layer(layer_idx)?;
            let is_streaming_moe = matches!(&lw.mlp, MlpWeights::Moe(moe) if moe.is_streaming);

            let cmd = if let Some(existing) = pending_cmd.as_mut() {
                existing
            } else {
                let fresh =
                    CommandStream::recording(Arc::clone(&model.context)).map_err(|err| {
                        Error::Compute(format!(
                            "layer-range GPU demand pager CommandStream recording failed: {err}"
                        ))
                    })?;
                pending_cmd.insert(fresh)
            };

            if !is_streaming_moe {
                model.record_layer_with_state_offset(cmd, params, layer_idx, state_idx)?;
                continue;
            }

            model.record_layer_router_with_state_offset(
                cmd,
                params,
                layer_idx,
                state_idx,
                &self.router_indices,
                &self.router_weights,
            )?;
            let mut router_cmd = pending_cmd.take().ok_or_else(|| {
                Error::Compute("layer-range GPU demand pager missing router CommandStream".into())
            })?;
            router_cmd.submit_and_wait().map_err(|err| {
                Error::Compute(format!(
                    "layer-range GPU demand pager router submit_and_wait failed at layer {idx}: {err}"
                ))
            })?;

            self.repair_and_finish_moe_layer(model, params, shard_pool, layer_idx)?;
        }

        if let Some(mut tail_cmd) = pending_cmd {
            tail_cmd.submit_and_wait().map_err(|err| {
                Error::Compute(format!(
                    "layer-range GPU demand pager tail submit_and_wait failed: {err}"
                ))
            })?;
        }
        Ok(())
    }

    fn repair_and_finish_moe_layer(
        &self,
        model: &Model,
        params: &ForwardParams<'_>,
        shard_pool: &ShardSlotPool,
        layer_idx: LayerIdx,
    ) -> Result<()> {
        let idx = layer_idx.get();
        let mut raw_ids = [0_u32; MAX_STACK_LAYER_EXPERTS];
        let raw_slice = raw_ids.get_mut(..self.top_k).ok_or_else(|| {
            Error::InvalidShape("demand pager top_k exceeds stack capacity".to_owned())
        })?;
        self.router_indices.read_into(raw_slice).map_err(|err| {
            Error::Compute(format!(
                "layer-range GPU demand pager router_indices readback failed at layer {idx}: {err}"
            ))
        })?;

        let mut expert_buf = [ExpertId::new(ZERO_USIZE); MAX_STACK_LAYER_EXPERTS];
        for (dst, &raw_id) in expert_buf.iter_mut().zip(raw_slice.iter()) {
            let eid = usize::try_from(raw_id)
                .map_err(|err| Error::InvalidShape(format!("routed expert id overflow: {err}")))?;
            *dst = ExpertId::new(eid);
        }
        let active_experts = expert_buf.get(..self.top_k).ok_or_else(|| {
            Error::InvalidShape("demand pager active_experts slice out of bounds".to_owned())
        })?;

        let mut coord = self.coordinator.lock().map_err(|err| {
            Error::Compute(format!(
                "layer-range GPU demand pager mutex poisoned: {err}"
            ))
        })?;
        let mut layer_misses = ZERO_USIZE;
        for &eid in active_experts {
            if !matches!(
                coord.residency().peek(layer_idx, eid),
                Residency::Resident(_)
            ) {
                layer_misses = layer_misses.saturating_add(ONE_USIZE);
            }
        }
        let mut resolved_slots = [SlotId::new(ZERO_USIZE); MAX_STACK_LAYER_EXPERTS];
        let resolved_count = coord
            .resolve_layer_experts_into(layer_idx, active_experts, &mut resolved_slots)
            .map_err(|err| {
                Error::Compute(format!(
                    "layer-range GPU demand pager repair failed at layer {idx}: {err}"
                ))
            })?;
        if resolved_count < active_experts.len() {
            coord.unpin_layer(layer_idx, active_experts);
            return Err(Error::Compute(format!(
                "layer-range GPU demand pager resolved {resolved_count}/{} experts at layer {idx}",
                active_experts.len()
            )));
        }
        if layer_misses > ZERO_USIZE {
            self.demand_misses_repaired
                .fetch_add(layer_misses as u64, Ordering::Relaxed);
            shard_pool.sync_from_residency_lut(coord.residency().device_lut())?;
        }

        if let Err(err) = self.write_resolved_slot_indices(idx, &resolved_slots) {
            coord.unpin_layer(layer_idx, active_experts);
            return Err(err);
        }

        let mut finish_cmd =
            CommandStream::recording(Arc::clone(&model.context)).map_err(|err| {
                coord.unpin_layer(layer_idx, active_experts);
                Error::Compute(format!(
                    "layer-range GPU demand pager moe_finish CommandStream recording failed: {err}"
                ))
            })?;
        let rec_res = model.record_layer_moe_finish_with_expert_indices(
            &mut finish_cmd,
            params,
            layer_idx,
            (&self.slot_indices, &self.router_indices),
            &self.router_weights,
        );
        if let Err(err) = rec_res {
            coord.unpin_layer(layer_idx, active_experts);
            return Err(err);
        }
        let wait_res = finish_cmd.submit_and_wait();
        coord.unpin_layer(layer_idx, active_experts);
        drop(coord);
        wait_res.map_err(|err| {
            Error::Compute(format!(
                "layer-range GPU demand pager moe_finish submit_and_wait failed at layer {idx}: {err}"
            ))
        })
    }

    fn write_resolved_slot_indices(&self, idx: usize, resolved_slots: &[SlotId]) -> Result<()> {
        let mut slot_id_u32 = [0_u32; MAX_STACK_LAYER_EXPERTS];
        let slot_slice = slot_id_u32.get_mut(..self.top_k).ok_or_else(|| {
            Error::InvalidShape("demand pager slot_id_u32 slice out of bounds".to_owned())
        })?;
        let resolved_slice = resolved_slots.get(..self.top_k).ok_or_else(|| {
            Error::InvalidShape("demand pager resolved_slots slice out of bounds".to_owned())
        })?;
        for (dst, &slot_id) in slot_slice.iter_mut().zip(resolved_slice.iter()) {
            *dst = u32::try_from(slot_id.get())
                .map_err(|err| Error::InvalidShape(format!("resolved slot id overflow: {err}")))?;
        }
        self.slot_indices.write(slot_slice).map_err(|err| {
            Error::Compute(format!(
                "layer-range GPU demand pager slot_indices write failed at layer {idx}: {err}"
            ))
        })
    }
}

impl GpuLayerRangeResources {
    /// Attaches an on-demand `IoPool` [`ShardDemandPager`] for partially resident `StreamedMoe`
    /// worker shards (`Track L199.D`).
    pub fn set_demand_pager(&mut self, pager: ShardDemandPager) {
        self.demand_pager = Some(pager);
    }

    /// Borrows the attached [`ShardDemandPager`], or `None` on fully resident shards.
    #[must_use]
    pub const fn demand_pager(&self) -> Option<&ShardDemandPager> {
        self.demand_pager.as_ref()
    }

    pub(super) fn dispatch_token_layers(
        &self,
        model: &Model,
        params: &ForwardParams<'_>,
        start_layer: usize,
        end_layer: usize,
    ) -> Result<()> {
        if let (Some(pager), Some(shard_pool)) = (self.demand_pager.as_ref(), self.slot_pool()) {
            return pager.execute_token_layers(model, params, shard_pool, start_layer, end_layer);
        }
        let gtt_max_steps = crate::state::resolve_discrete_gtt_max_layer_steps_for_range(
            model,
            &self.weights,
            self.slot_pool.as_ref().map(ShardSlotPool::pool),
            start_layer..end_layer,
            1,
        );
        let mut cmd = CommandStream::recording(Arc::clone(&model.context)).map_err(|e| {
            Error::Compute(format!(
                "layer-range GPU CommandStream recording failed: {e}"
            ))
        })?;
        if let Some(max_steps) = gtt_max_steps {
            let range_len = end_layer.saturating_sub(start_layer);
            let range_scoped = params.state.layers.len() == range_len;
            let mut unflushed = 0usize;
            for idx in start_layer..end_layer {
                let state_idx = if range_scoped {
                    idx.saturating_sub(start_layer)
                } else {
                    idx
                };
                model.record_layer_with_state_offset(
                    &mut cmd,
                    params,
                    LayerIdx::new(idx),
                    state_idx,
                )?;
                unflushed = unflushed.saturating_add(1);
                if unflushed >= max_steps && idx.saturating_add(1) < end_layer {
                    cmd.submit_and_wait()
                        .and_then(|()| cmd.reset())
                        .map_err(|e| {
                            Error::Compute(format!("layer-range GPU GTT slice flush failed: {e}"))
                        })?;
                    unflushed = 0;
                }
            }
        } else {
            model.record_layer_range(&mut cmd, params, start_layer, end_layer)?;
        }
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(format!("layer-range GPU submit_and_wait failed: {e}")))
    }
}
