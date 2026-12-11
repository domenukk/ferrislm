//! Recording of the per-token GPU decode graph (`docs/design/numerics_and_quant.md` §6.7.3).
//!
//! This module owns everything that turns a [`Model`] plus its device-resident
//! [`GraphWeights`](crate::model::GraphWeights) into dispatches on a [`gpu_compute::CommandRecorder`]. It records only: every buffer it binds
//! is either a weight uploaded beforehand, a piece of caller-owned state, or a sub-region of the
//! caller's scratch arena. Nothing is allocated per token.
//!
//! The dispatch order, and the barrier between any write and the read that follows it, are the
//! sequence in `docs/design/numerics_and_quant.md` §6.7.3. `h` is *not* double-buffered yet: the residual add writes `h_buf`
//! in place, so each layer ends with a barrier before the next layer reads it.

pub mod arena;
mod attention;
mod dense;
mod gemma4_ple;
mod gqa;
mod kda;
mod layer_scratch;
mod mla;
mod moe;
mod moe_split;
pub mod params;
mod recorder;
mod routing_history;
mod sampling;
pub mod types;

pub use arena::{
    SNAN_POISON_PATTERN, ScratchAllocation, ScratchArena, ScratchRegionPool, is_poisoning_enabled,
};
use flm_common::LayerIdx;
use gpu_compute::{Binding, CommandStream};
pub use params::{ForwardParams, RoutingHistorySink, SlotChunkBinding, SlotPoolBinding};
use recorder::GraphRecorder;
pub use types::ScratchRegion;
use types::{HIDDEN_SIZE_DIMENSION, VOCAB_SIZE_DIMENSION, dimension_overflow};

use crate::model::{
    MlpModule, Model,
    graph_weights::MlpWeights,
    profile::{TS_DECODE_END, TS_DECODE_START},
};

/// Arguments for recording missing routed MoE experts (`L100.C.1`).
#[derive(Debug, Clone, Copy)]
pub struct MissingRoutedMoeArgs<'a> {
    /// Layer index.
    pub layer_idx: LayerIdx,
    /// Indices of missing experts.
    pub indices: &'a dyn Binding,
    /// Router weights for missing experts.
    pub router_weights: &'a dyn Binding,
    /// Number of resident experts already processed.
    pub resident_count: usize,
    /// Number of missing experts to process.
    pub missing_count: usize,
}

/// Arguments for Phase 2 of bit-exact ordered two-phase `MoE` (`L172.A.3`).
#[derive(Debug, Clone, Copy)]
pub struct OrderedMissingRoutedMoeArgs<'a> {
    /// Layer index.
    pub layer_idx: LayerIdx,
    /// Slot indices of missing routed experts.
    pub indices: &'a dyn Binding,
    /// Original router expert indices buffer (`0..num_experts`) in exact `0..top_k` router order.
    pub ordered_indices: &'a dyn Binding,
    /// Original router weights buffer in exact `0..top_k` router order.
    pub ordered_router_weights: &'a dyn Binding,
    /// Number of resident routed experts already written to `ExpertOut[0..resident_count]`.
    pub resident_count: usize,
    /// Number of missing routed experts to project into `ExpertOut[resident_count..]`.
    pub missing_count: usize,
    /// Nibble-packed permutation mapping each `k in 0..top_k` to its row in `ExpertOut`.
    pub row_perm_nibbles: u64,
}

impl Model {
    fn validate_record_forward_params(
        &self,
        params: &ForwardParams<'_>,
    ) -> flm_common::Result<u32> {
        self.ensure_no_cpu_only_runtime_extensions()?;
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        if self.config.vocab_size == 0 {
            return Err(flm_common::Error::Config(format!(
                "{VOCAB_SIZE_DIMENSION} is zero: the LM head would dispatch no rows"
            )));
        }
        if params.weights.layer_count() != self.layers.len() {
            return Err(flm_common::Error::Config(format!(
                "device weights cover {} layers but the model has {}",
                params.weights.layer_count(),
                self.layers.len()
            )));
        }
        if params.state.layers.len() != self.layers.len() {
            return Err(flm_common::Error::Config(format!(
                "execution state covers {} layers but the model has {}",
                params.state.layers.len(),
                self.layers.len()
            )));
        }
        Ok(hidden_dim)
    }

    /// Record one decode token of the GPU execution graph (`docs/design/numerics_and_quant.md` §6.7.3).
    ///
    /// Walks every [`flm_common::LayerPlan`] in order, recording attention, MLP, the residual
    /// adds and the Trap T1 clip guard, then the final `RMSNorm` and the LM head projection into
    /// `params.out_logits`. `params.h_buf` must already hold the token's embedding on entry, and
    /// carries the post-layer residual stream out.
    ///
    /// Nothing is submitted: the caller owns the command list and decides when to submit and
    /// whether to read back `topk_indices` for expert residency (`docs/design/numerics_and_quant.md` §6.7.7).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a layer plan has no matching layer, weights or state; if
    /// a state buffer is not resident on the device; if the scratch arena cannot satisfy an
    /// activation; or if any dispatch or barrier fails to record.
    pub fn record_forward(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
    ) -> flm_common::Result<()> {
        self.record_forward_into(cmd, params, None)
    }

    pub(super) fn record_forward_into(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        routing_history: Option<RoutingHistorySink<'_>>,
    ) -> flm_common::Result<()> {
        let hidden_dim = self.validate_record_forward_params(params)?;

        if let Some(profiler) = params.profiler {
            let t_start =
                crate::modules::ComputeResultExt::compute(cmd.timestamp(TS_DECODE_START))?;
            profiler.set_decode_start(t_start);
        }

        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history,
        };
        if is_poisoning_enabled() {
            recorder.scratch.poison()?;
        }

        let can_pipeline_residuals =
            self.gemma4_ext.is_none() && params.taps.is_none() && params.hidden_clip.is_none();
        let mut pending_residual: Option<gpu_compute::TypedBuffer<u32>> = None;

        for plan in &self.plans {
            let idx = plan.layer_idx;
            if let Some(ref ext) = self.gemma4_ext {
                recorder.record_gemma4_layer_ext_with_ple(self, ext, idx, idx.get() > 0)?;
                continue;
            }
            let layer = self.layers.get(idx.get()).ok_or_else(|| {
                flm_common::Error::Config(format!(
                    "layer plan references layer {} but the model holds {}",
                    idx.get(),
                    self.layers.len()
                ))
            })?;
            let weights = params.weights.layer(idx)?;
            let state = params.state.layers.get(idx.get()).ok_or_else(|| {
                flm_common::Error::Config(format!(
                    "layer plan references layer {} but the state holds {}",
                    idx.get(),
                    params.state.layers.len()
                ))
            })?;
            pending_residual = recorder.record_layer_pipelined(
                layer,
                weights,
                state,
                pending_residual.as_ref(),
                can_pipeline_residuals,
            )?;
        }

        recorder.record_head_with_pending_residual(self, pending_residual.as_ref())?;

        if let Some(profiler) = params.profiler {
            let t_end = crate::modules::ComputeResultExt::compute(cmd.timestamp(TS_DECODE_END))?;
            profiler.set_decode_end(t_end);
        }

        Ok(())
    }

    /// Record a single decoder layer (dense or `MoE`) onto the command list.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<()> {
        self.record_layer_into(cmd, params, layer_idx, None)
    }

    pub(super) fn record_layer_into(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        routing_history: Option<RoutingHistorySink<'_>>,
    ) -> flm_common::Result<()> {
        self.ensure_no_cpu_only_runtime_extensions()?;
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history,
        };
        if let Some(ref ext) = self.gemma4_ext {
            return recorder.record_gemma4_layer_ext(self, ext, layer_idx);
        }
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let state = params.state.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "state index {} out of bounds ({})",
                layer_idx.get(),
                params.state.layers.len()
            ))
        })?;
        recorder.record_layer(layer, weights, state)
    }

    /// Record a single dense layer onto the command list.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_dense(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<()> {
        self.record_layer(cmd, params, layer_idx)
    }

    /// Record all dense layers `0..self.layers.len()` (and optionally the final `RMSNorm` + LM head)
    /// in a single `GraphRecorder` pass, fusing cross-layer `MLP` residual adds into the subsequent
    /// `input_layernorm` (and `final_norm` when `include_head` is `true`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if validation or command recording fails.
    pub fn record_all_dense_layers(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        include_head: bool,
    ) -> flm_common::Result<()> {
        let hidden_dim = self.validate_record_forward_params(params)?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let can_pipeline =
            self.gemma4_ext.is_none() && params.taps.is_none() && params.hidden_clip.is_none();
        let num_layers = self.layers.len();
        let mut pending_residual: Option<gpu_compute::TypedBuffer<u32>> = None;
        for idx_raw in 0..num_layers {
            let idx = LayerIdx::new(idx_raw);
            if let Some(ref ext) = self.gemma4_ext {
                recorder.record_gemma4_layer_ext_with_ple(self, ext, idx, idx_raw > 0)?;
                continue;
            }
            let layer = self.layers.get(idx_raw).ok_or_else(|| {
                flm_common::Error::Config(format!(
                    "layer index {idx_raw} out of bounds ({num_layers})"
                ))
            })?;
            let weights = params.weights.layer(idx)?;
            let state = params.state.layers.get(idx_raw).ok_or_else(|| {
                flm_common::Error::Config(format!(
                    "state index {idx_raw} out of bounds ({})",
                    params.state.layers.len()
                ))
            })?;
            let defer_this = can_pipeline && (idx_raw + 1 < num_layers || include_head);
            pending_residual = recorder.record_layer_pipelined(
                layer,
                weights,
                state,
                pending_residual.as_ref(),
                defer_this,
            )?;
        }
        if include_head {
            recorder.record_head_with_pending_residual(self, pending_residual.as_ref())?;
        }
        Ok(())
    }

    /// Record pre-attention norm, attention, post-attention norm, and router dispatch of an `MoE` layer.
    ///
    /// The router writes top-k indices to `indices_out` and weights to `router_weights_out`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_router(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        indices_out: &dyn Binding,
        router_weights_out: &dyn Binding,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let state = params.state.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "state index {} out of bounds ({})",
                layer_idx.get(),
                params.state.layers.len()
            ))
        })?;
        recorder.record_layer_router(layer, weights, state, indices_out, router_weights_out)
    }

    /// Record the `MoE` shared expert, routed experts, combine, residual add, and clip guard.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_moe_finish(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        indices: &dyn Binding,
        router_weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        self.record_layer_moe_finish_with_input(
            cmd,
            params,
            layer_idx,
            None,
            (indices, indices, false),
            router_weights,
        )
    }

    /// Record the `MoE` shared expert, routed experts, combine, residual add, and clip guard
    /// using an explicit post-attention norm `m_in` buffer binding (`L83.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_moe_finish_from_m_in(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        m_in: &dyn Binding,
        indices: &dyn Binding,
        router_weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        self.record_layer_moe_finish_with_input(
            cmd,
            params,
            layer_idx,
            Some(m_in),
            (indices, indices, false),
            router_weights,
        )
    }

    /// Record the routed expert and combine phases with explicit `(slot_indices, canonical_expert_indices)`
    /// bindings so `SlotPool` paths preserve canonical `0..num_experts` indexing for expert biases and `LoRAs`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_moe_finish_from_m_in_with_expert_indices(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        m_in: &dyn Binding,
        (slot_indices, expert_indices): (&dyn Binding, &dyn Binding),
        router_weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        self.record_layer_moe_finish_with_input(
            cmd,
            params,
            layer_idx,
            Some(m_in),
            (slot_indices, expert_indices, true),
            router_weights,
        )
    }

    fn record_layer_moe_finish_with_input(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        m_in_override: Option<&dyn Binding>,
        (indices, expert_indices, has_canonical_expert_indices): (&dyn Binding, &dyn Binding, bool),
        router_weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                layer_idx.get()
            )));
        };

        let slot_base = if params.slot_pool.is_some() && !has_canonical_expert_indices {
            moe_weights.slot_base
        } else {
            0
        };
        recorder.record_layer_moe_finish_with_expert_indices(
            (layer, weights),
            (moe, moe_weights),
            m_in_override,
            (indices, expert_indices),
            (router_weights, slot_base),
        )
    }

    /// Read the post-attention `RMSNorm` activation (`m_in`, slot 3 of `LayerScratch`)
    /// written by [`Self::record_layer_router`] into `out_m_in` (`L76.E.6`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if scratch arena resolution or buffer readback fails.
    pub fn read_layer_m_in(
        &self,
        arena_buf: &gpu_compute::TypedBuffer<u32>,
        region_pool: Option<&ScratchRegionPool>,
        out_m_in: &mut [f32],
    ) -> flm_common::Result<()> {
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let mut scratch = ScratchArena::new(&self.context, arena_buf, region_pool, align)?;
        let layer_scratch =
            layer_scratch::LayerScratch::alloc(&mut scratch, self.config.hidden_size)?;
        layer_scratch
            .m_in
            .read_into(bytemuck::cast_slice_mut(out_m_in))
            .map_err(|e| flm_common::Error::Compute(format!("Failed to read layer m_in: {e}")))
    }

    /// Return the post-attention `RMSNorm` activation (`m_in`, slot 3 of `LayerScratch`)
    /// written by [`Self::record_layer_router`] (`L100.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if scratch arena resolution fails.
    pub fn layer_m_in_buffer(
        &self,
        arena_buf: &gpu_compute::TypedBuffer<u32>,
        region_pool: Option<&ScratchRegionPool>,
    ) -> flm_common::Result<gpu_compute::TypedBuffer<u32>> {
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let mut scratch = ScratchArena::new(&self.context, arena_buf, region_pool, align)?;
        let layer_scratch =
            layer_scratch::LayerScratch::alloc(&mut scratch, self.config.hidden_size)?;
        Ok(layer_scratch.m_in)
    }

    /// Record only the `MoE` shared expert projection (`m_in -> mlp_out`) so it can execute on the GPU
    /// concurrently while the host/IO pool resolves routed expert residency.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_shared_expert(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                layer_idx.get()
            )));
        };

        recorder.record_layer_shared_expert(moe, moe_weights)
    }

    /// Record the `MoE` routed experts, combine, residual add, and clip guard after
    /// [`Self::record_layer_shared_expert`] has already populated `mlp_out`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_routed_moe_finish(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        indices: &dyn Binding,
        router_weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                layer_idx.get()
            )));
        };

        recorder.record_layer_routed_moe_finish(
            (layer, weights),
            (moe, moe_weights),
            indices,
            router_weights,
        )
    }

    /// Record the MoE shared expert and resident routed experts before waiting for I/O repair tickets (`L100.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_resident_routed_and_shared_expert(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        indices: &dyn Binding,
        router_weights: &dyn Binding,
        resident_count: usize,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                layer_idx.get()
            )));
        };

        recorder.record_layer_resident_routed_and_shared_expert(
            moe,
            moe_weights,
            indices,
            router_weights,
            resident_count,
        )
    }

    /// Record the missing MoE routed experts, accumulate into `mlp_out`, residual add, and clip guard (`L100.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_missing_routed_moe_finish(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        args: &MissingRoutedMoeArgs<'_>,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(args.layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                args.layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(args.layer_idx)?;
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                args.layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                args.layer_idx.get()
            )));
        };

        recorder.record_layer_missing_routed_moe_finish((layer, weights), (moe, moe_weights), args)
    }

    /// Phase 1 of bit-exact overlapped `MoE` (`L172.A.3`): record the shared expert into `mlp_out`
    /// and resident routed expert projections into `ExpertOut[0..resident_count]` without combining.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_resident_routed_and_shared_uncombined(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        indices: &dyn Binding,
        resident_count: usize,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                layer_idx.get()
            )));
        };
        recorder.record_layer_resident_routed_and_shared_uncombined(
            moe,
            moe_weights,
            indices,
            resident_count,
        )
    }

    /// Phase 2 of bit-exact overlapped `MoE` (`L172.A.3`): record missing routed expert projections
    /// into `ExpertOut[resident_count..]` and execute a single ordered `moe_combine` + residual add.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if layer index is invalid or recording fails.
    pub fn record_layer_missing_routed_moe_finish_ordered(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        args: &OrderedMissingRoutedMoeArgs<'_>,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(args.layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                args.layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(args.layer_idx)?;
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                args.layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                args.layer_idx.get()
            )));
        };
        recorder.record_layer_missing_routed_moe_finish_ordered(
            (layer, weights),
            (moe, moe_weights),
            args,
        )
    }

    /// Test helper recording exclusively the routed expert dispatches for MoE layer benchmarking and verification.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the layer is invalid or recording fails.
    pub fn record_test_routed_experts(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        indices: &dyn Binding,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                layer_idx.get()
            )));
        };
        let hidden = usize::try_from(hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let layer_scratch::LayerScratch { m_in, .. } =
            layer_scratch::LayerScratch::alloc(&mut recorder.scratch, hidden)?;
        recorder.record_routed_experts(moe, moe_weights, &m_in, indices)?;
        Ok(())
    }

    /// Record the final `RMSNorm` and LM head projection onto `params.out_logits`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if recording fails.
    pub fn record_head(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        recorder.record_head(self)
    }
}

/// Buffer bindings and parameters for [`Model::record_sample_reduce`] (`L75.H.5`, `L80.D.5`).
pub struct SampleReduceBindings<'a> {
    /// Compiled `sample_reduce` kernel (`ID_SAMPLE_REDUCE`).
    pub kernel: &'a dyn gpu_compute::ComputeKernel,
    /// Candidate top-k logit buffer.
    pub candidate_logits: &'a dyn Binding,
    /// Candidate top-k token index buffer.
    pub candidate_indices: &'a dyn Binding,
    /// Destination `ReadbackRing` token buffer.
    pub readback_ring_tokens: &'a dyn Binding,
    /// Device-side token state buffer.
    pub device_token_state: &'a dyn Binding,
    /// Sampling parameters.
    pub sample_params: &'a flm_ops::kernels::sampling::SampleReduceParams,
}

impl std::fmt::Debug for SampleReduceBindings<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SampleReduceBindings")
            .field("sample_params", &self.sample_params)
            .finish_non_exhaustive()
    }
}

/// Precomputed shared and routed gate/up buffer bindings for [`Model::record_layer_moe_from_gate_up`] (`L83.A.1`).
pub struct MoeGateUpBindings<'a> {
    /// Post-attention normalized hidden state `m_in`.
    pub m_in: &'a dyn Binding,
    /// Shared expert gate projection output.
    pub shared_gate_in: &'a dyn Binding,
    /// Shared expert up projection output.
    pub shared_up_in: &'a dyn Binding,
    /// Routed experts gate projection output.
    pub routed_gate_in: &'a dyn Binding,
    /// Routed experts up projection output.
    pub routed_up_in: &'a dyn Binding,
    /// Selected top-k expert indices.
    pub indices: &'a dyn Binding,
    /// Selected top-k expert routing weights.
    pub router_weights: &'a dyn Binding,
}

impl std::fmt::Debug for MoeGateUpBindings<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoeGateUpBindings").finish_non_exhaustive()
    }
}

impl Model {
    /// Record the second-stage `sample_reduce` (`ID_SAMPLE_REDUCE`) kernel onto `cmd` (`L75.H.5`, `L80.D.5`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if recording fails.
    pub fn record_sample_reduce(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        bindings: &SampleReduceBindings<'_>,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        recorder.record_sample_reduce(
            bindings.kernel,
            bindings.candidate_logits,
            bindings.candidate_indices,
            bindings.readback_ring_tokens,
            bindings.device_token_state,
            bindings.sample_params,
        )
    }

    /// Record pre-attention `RMSNorm`, attention (`MLA`/`KDA`/`GQA`), residual add (`h += attn_out`),
    /// post-attention `RMSNorm` into `m_in_out`, and optional `MoE` router (`L83.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is out of bounds or recording fails.
    pub fn record_layer_attention_and_post_norm(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        m_in_out: &dyn Binding,
        router_out: Option<(&dyn Binding, &dyn Binding)>,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let state = params.state.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "state index {} out of bounds ({})",
                layer_idx.get(),
                params.state.layers.len()
            ))
        })?;
        recorder.record_layer_attention_and_post_norm(layer, weights, state, m_in_out, router_out)
    }

    /// Record only the `MoE` router (gate projection + top-k) of `layer_idx` for one token whose
    /// post-attention activations are in `m_in` (`L170.B.2`).
    ///
    /// Batched attention prefill normalises a whole token block at once and then routes each
    /// token with this, instead of re-recording the full attention phase per token.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is out of bounds, the layer is not `MoE`, or
    /// recording fails.
    pub fn record_token_router(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        m_in: &dyn Binding,
        router_out: (&dyn Binding, &dyn Binding),
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        recorder.record_token_router(layer, weights, m_in, router_out)
    }

    /// Record dense `SwiGLU` `down_proj`, residual add, and clip guard from `ID_QMM_SMALL_M`
    /// gate/up buffers (`L83.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is not a dense layer or recording fails.
    pub fn record_layer_dense_from_gate_up(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        gate_in: &dyn Binding,
        up_in: &dyn Binding,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let (MlpModule::Dense(dense), MlpWeights::Dense(dense_weights)) =
            (&layer.mlp, &weights.mlp)
        else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not a dense MLP layer",
                layer_idx.get()
            )));
        };
        recorder.record_layer_dense_from_gate_up(
            layer,
            weights,
            dense,
            dense_weights,
            gate_in,
            up_in,
        )
    }

    /// Record full dense MLP (including active `LoRA` deltas), residual add, and clip guard from `m_in`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is not a dense layer or recording fails.
    pub fn record_layer_dense_from_m_in(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        m_in: &dyn Binding,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let (MlpModule::Dense(dense), MlpWeights::Dense(dense_weights)) =
            (&layer.mlp, &weights.mlp)
        else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not a dense MLP layer",
                layer_idx.get()
            )));
        };
        recorder.record_layer_dense_from_m_in(layer, weights, dense, dense_weights, m_in)
    }

    /// Record `MoE` shared `down_proj`, routed `down_proj`, combine, residual add, and clip guard
    /// from `ID_QMM_SMALL_M` and `ID_GATHER_QMM_SMALL_M` gate/up buffers (`L83.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is not an `MoE` layer or recording fails.
    pub fn record_layer_moe_from_gate_up(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        bindings: &MoeGateUpBindings<'_>,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
        let mut recorder = GraphRecorder {
            cmd,
            params,
            scratch,
            hidden_dim,
            routing_history: None,
        };
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let weights = params.weights.layer(layer_idx)?;
        let (MlpModule::Moe(moe), MlpWeights::Moe(moe_weights)) = (&layer.mlp, &weights.mlp) else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        recorder.record_layer_moe_from_gate_up((layer, weights), (moe, moe_weights), bindings)
    }
}

mod layer_ops;
