//! Multi-pass and `SmallM` gate/up finish recording for [`MoeBlock`] (`L172.B.2`).

use flm_common::LayerIdx;
use gpu_compute::Binding;

use super::{
    super::{
        layer_scratch::LayerScratch,
        params::BlockIo,
        recorder::GraphRecorder,
        types::{
            EXPERT_INTERMEDIATE_DIMENSION, HIDDEN_SIZE_DIMENSION, NUM_EXPERTS_DIMENSION,
            SHARED_INTERMEDIATE_DIMENSION, ScratchRegion, SwigluDownProjParams, TOP_K_DIMENSION,
            dimension_overflow,
        },
    },
    RoutedDownProjDispatch,
};
use crate::{
    model::{
        DecoderLayer,
        graph_weights::{LayerWeights, MoeWeights},
    },
    modules::{QuantProjBindings, moe::MoeBlock},
};

impl GraphRecorder<'_, '_> {
    pub(super) fn dispatch_router_gemv_logits(
        &mut self,
        in_x: &dyn Binding,
        router_gate: &dyn Binding,
        router_logits: &dyn Binding,
        params: &super::super::types::FusedRouterParams,
    ) -> flm_common::Result<()> {
        let use_metal_router = self.params.kernels.dtype == flm_common::DType::F32
            && params.num_experts > 0
            && self
                .cmd
                .device()
                .as_any()
                .downcast_ref::<flm_ops::CpuDevice>()
                .is_none()
            && flm_ops::metal_decode::supports_metal_decode_msl(self.cmd.device().as_ref())
            && in_x.element_layout().size() == Some(4)
            && router_gate.element_layout().size() == Some(4)
            && router_logits.element_layout().size() == Some(4);
        if use_metal_router {
            let metal_router = flm_ops::metal_decode::get_or_compile_metal_f32_gemv_kernel(
                self.cmd.device(),
                flm_ops::metal_decode::MetalF32GemvKind::MoeRouterLogits,
            )?;
            return self
                .cmd
                .dispatch_with(
                    metal_router.as_ref(),
                    flm_ops::metal_decode::metal_f32_gemv_grid(params.num_experts),
                    &[in_x, router_gate, router_logits],
                    bytemuck::bytes_of(params),
                )
                .map_err(|e| {
                    flm_common::Error::Compute(format!(
                        "metal router_gemv_logits dispatch failed: {e}"
                    ))
                });
        }
        let gemv = self.params.kernels.router_gemv_logits.as_ref();
        self.cmd
            .dispatch_with(
                gemv,
                gpu_compute::Dispatch::linear(params.num_experts),
                &[in_x, router_gate, router_logits],
                bytemuck::bytes_of(params),
            )
            .map_err(|e| {
                flm_common::Error::Compute(format!("router_gemv_logits dispatch failed: {e}"))
            })
    }

    pub(in crate::model::record) fn record_layer_shared_expert(
        &mut self,
        moe: &MoeBlock,
        moe_weights: &MoeWeights,
    ) -> flm_common::Result<()> {
        self.barrier()?;
        self.scratch.reset();

        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let LayerScratch { m_in, mlp_out, .. } = LayerScratch::alloc(&mut self.scratch, hidden)?;
        let io = BlockIo {
            in_x: &m_in,
            out_y: &mlp_out,
        };
        self.record_shared_expert(moe, moe_weights, &io, true)
    }

    pub(in crate::model::record) fn record_layer_routed_moe_finish(
        &mut self,
        (layer, layer_weights): (&DecoderLayer, &LayerWeights),
        (moe, moe_weights): (&MoeBlock, &MoeWeights),
        indices: &dyn Binding,
        router_weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        let slot_base = if self.params.slot_pool.is_some() {
            moe_weights.slot_base
        } else {
            0
        };
        self.record_layer_routed_moe_finish_with_expert_indices(
            (layer, layer_weights),
            (moe, moe_weights),
            (indices, indices),
            router_weights,
            slot_base,
        )
    }

    pub(in crate::model::record) fn record_layer_routed_moe_finish_with_expert_indices(
        &mut self,
        (layer, layer_weights): (&DecoderLayer, &LayerWeights),
        (moe, moe_weights): (&MoeBlock, &MoeWeights),
        (indices, expert_indices): (&dyn Binding, &dyn Binding),
        router_weights: &dyn Binding,
        lora_slot_base: u32,
    ) -> flm_common::Result<()> {
        self.barrier()?;
        self.scratch.reset();

        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let LayerScratch {
            normed,
            m_in,
            mlp_out,
            ..
        } = LayerScratch::alloc(&mut self.scratch, hidden)?;
        let shared_inter = moe.shared_gate_proj.out_features;
        if shared_inter > 0 {
            let _shared_gate = self
                .scratch
                .alloc(ScratchRegion::SharedGate, shared_inter)?;
            let _shared_up = self.scratch.alloc(ScratchRegion::SharedUp, shared_inter)?;
        }
        let expert_out = self.record_routed_experts_with_slot_base(
            moe,
            moe_weights,
            &m_in,
            (indices, expert_indices),
            lora_slot_base,
        )?;
        let io = BlockIo {
            in_x: &m_in,
            out_y: &mlp_out,
        };
        self.record_combine_epilogue_or_fallback(
            (layer, layer_weights),
            (moe, moe_weights),
            &io,
            &normed,
            &expert_out,
            (expert_indices, router_weights),
        )
    }

    pub(in crate::model::record) fn record_layer_moe_finish_with_expert_indices(
        &mut self,
        (layer, layer_weights): (&DecoderLayer, &LayerWeights),
        (moe, moe_weights): (&MoeBlock, &MoeWeights),
        m_in_override: Option<&dyn Binding>,
        (indices, expert_indices): (&dyn Binding, &dyn Binding),
        (router_weights, lora_slot_base): (&dyn Binding, u32),
    ) -> flm_common::Result<()> {
        self.barrier()?;
        self.scratch.reset();

        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let LayerScratch {
            normed,
            m_in,
            mlp_out,
            ..
        } = LayerScratch::alloc(&mut self.scratch, hidden)?;
        let in_x: &dyn Binding = match m_in_override {
            Some(bound) => bound,
            None => &m_in,
        };
        let io = BlockIo {
            in_x,
            out_y: &mlp_out,
        };

        self.record_shared_expert(moe, moe_weights, &io, false)?;
        let expert_out = self.record_routed_experts_with_slot_base(
            moe,
            moe_weights,
            in_x,
            (indices, expert_indices),
            lora_slot_base,
        )?;
        self.record_combine_epilogue_or_fallback(
            (layer, layer_weights),
            (moe, moe_weights),
            &io,
            &normed,
            &expert_out,
            (expert_indices, router_weights),
        )
    }

    /// Records the `MoE` down-projection and routing phase from precomputed `SmallM` gate/up buffers.
    pub(in crate::model::record) fn record_layer_moe_from_gate_up(
        &mut self,
        (layer, layer_weights): (&DecoderLayer, &LayerWeights),
        (moe, moe_weights): (&MoeBlock, &MoeWeights),
        bindings: &crate::model::record::MoeGateUpBindings<'_>,
    ) -> flm_common::Result<()> {
        let layer_idx = layer.layer_idx;
        let m_in = bindings.m_in;
        let shared_gate_in = bindings.shared_gate_in;
        let shared_up_in = bindings.shared_up_in;
        let routed_gate_in = bindings.routed_gate_in;
        let routed_up_in = bindings.routed_up_in;
        let indices = bindings.indices;
        let router_weights = bindings.router_weights;
        self.barrier()?;
        self.scratch.reset();

        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let LayerScratch {
            normed, mlp_out, ..
        } = LayerScratch::alloc(&mut self.scratch, hidden)?;

        if moe.shared_gate_proj.out_features > 0 {
            let shared_inter = u32::try_from(moe.shared_gate_proj.out_features)
                .map_err(|e| dimension_overflow(SHARED_INTERMEDIATE_DIMENSION, e))?;
            let shared_down = QuantProjBindings::from(&moe_weights.shared_down);
            if moe.swiglu_limit > 0.0 {
                let mlp_plan = self.params.kernels.cached_or_resolve_plan(
                    Some(layer_idx.get()),
                    flm_ops::registry::MatmulProjectionKind::Mlp,
                    1,
                    flm_common::WeightScheme::Affine4 {
                        group: moe.shared_down_proj.group_size,
                    },
                );
                self.record_clamped_shared_down_proj(
                    moe,
                    moe_weights,
                    (shared_gate_in, shared_up_in, &mlp_out),
                    shared_inter,
                    mlp_plan,
                )?;
            } else if moe_weights.shared_down.kquant_scheme().is_some() {
                crate::modules::moe::record_swiglu_down_kquant(
                    self.cmd,
                    self.params.kernels.dtype,
                    &moe_weights.shared_down,
                    (
                        shared_gate_in,
                        shared_up_in,
                        self.params.weights.zero_index(),
                        &mlp_out,
                    ),
                    (hidden, moe.shared_gate_proj.out_features, 1, 1),
                )?;
            } else if !crate::modules::dense_down_fused::try_record_swiglu_down_packed(
                self.cmd,
                crate::modules::dense_down_fused::SwigluDownPackedDispatch {
                    dtype: self.params.kernels.dtype,
                    gate: shared_gate_in,
                    up: shared_up_in,
                    out_y: &mlp_out,
                    fire_counter: self.params.weights.dummy_clip_counter(),
                    down_quant: shared_down,
                    out_features: self.hidden_dim,
                    in_features: shared_inter,
                    accumulate: false,
                    clip_alpha: None,
                    emit_barrier: false,
                },
            )? {
                let mlp_plan = self.params.kernels.cached_or_resolve_plan(
                    Some(layer_idx.get()),
                    flm_ops::registry::MatmulProjectionKind::Mlp,
                    1,
                    flm_common::WeightScheme::Affine4 {
                        group: moe.shared_down_proj.group_size,
                    },
                );
                let down = flm_ops::registry::select_single_token_kernel_from_plan(
                    mlp_plan,
                    self.params.kernels.swiglu_down_proj.as_ref(),
                    flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
                    flm_ops::registry::MatmulProjectionKind::Mlp,
                )?;
                let down_params = SwigluDownProjParams {
                    out_features: self.hidden_dim,
                    in_features: shared_inter,
                    num_experts: flm_ops::kernels::qgemm::SINGLE_MATRIX_STACK_COUNT,
                    slot_stride_words: 0,
                    proj_w_offset_words: 0,
                    proj_s_offset_bytes: 0,
                    proj_b_offset_bytes: 0,
                    window_base_slot: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_BASE_SLOT,
                    window_slot_count: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_SLOT_COUNT,
                    overflow_slot_idx: flm_ops::kernels::qgemm::SINGLE_MATRIX_STACK_COUNT,
                    swiglu_limit: 0.0,
                    reserved_align: 0,
                };
                let is_cpu = self
                    .cmd
                    .device()
                    .as_any()
                    .downcast_ref::<flm_ops::CpuDevice>()
                    .is_some();
                let ops = shared_down.swiglu_down_proj_operands_for_device(
                    is_cpu,
                    shared_gate_in,
                    shared_up_in,
                    self.params.weights.zero_index(),
                    &mlp_out,
                );
                self.dispatch_rows(
                    down,
                    self.hidden_dim,
                    1,
                    ops.as_slice(),
                    bytemuck::bytes_of(&down_params),
                )?;
            }
            if moe.shared_down_lora.is_some() && moe.swiglu_limit <= 0.0 {
                self.barrier()?;
                self.record_moe_shared_down_lora(
                    moe,
                    shared_gate_in,
                    shared_up_in,
                    shared_inter,
                    &mlp_out,
                )?;
            }
        }

        let inter = moe.moe_intermediate_size;
        let top_k = moe.top_k;
        let slots = u32::try_from(top_k).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let inter_u32 = u32::try_from(inter)
            .map_err(|e| dimension_overflow(EXPERT_INTERMEDIATE_DIMENSION, e))?;
        let num_experts = u32::try_from(moe.num_experts)
            .map_err(|e| dimension_overflow(NUM_EXPERTS_DIMENSION, e))?;
        let expert_out = self
            .scratch
            .alloc(ScratchRegion::ExpertOut, top_k.saturating_mul(hidden))?;
        let expert_plan = self.params.kernels.cached_or_resolve_plan(
            Some(layer_idx.get()),
            flm_ops::registry::MatmulProjectionKind::Expert,
            1,
            flm_common::WeightScheme::Affine4 {
                group: crate::QUANT_GROUP_SIZE,
            },
        );
        let down_dispatch = RoutedDownProjDispatch {
            gate: routed_gate_in,
            up: routed_up_in,
            indices,
            expert_out: &expert_out,
            inter_u32,
            slots,
            num_experts,
            swiglu_limit: moe.swiglu_limit,
        };
        if moe.swiglu_limit > 0.0 {
            self.record_clamped_routed_down_proj(
                &down_dispatch,
                moe_weights,
                self.params.slot_pool,
                expert_plan,
            )?;
        } else if let Some(sp) = self.params.slot_pool.filter(|p| !p.chunks.is_empty()) {
            for chunk in sp.chunks {
                self.dispatch_routed_down_proj(
                    &down_dispatch,
                    moe_weights,
                    Some(sp.for_chunk(chunk)),
                    expert_plan,
                )?;
            }
        } else {
            self.dispatch_routed_down_proj(
                &down_dispatch,
                moe_weights,
                self.params.slot_pool,
                expert_plan,
            )?;
        }
        self.barrier()?;
        let slot_base = if self.params.slot_pool.is_some() {
            moe_weights.slot_base
        } else {
            0
        };
        self.record_moe_routed_expert_lora_gpu(moe, m_in, indices, &expert_out, slots, slot_base)?;

        let io = BlockIo {
            in_x: m_in,
            out_y: &mlp_out,
        };
        self.record_combine_epilogue_or_fallback(
            (layer, layer_weights),
            (moe, moe_weights),
            &io,
            &normed,
            &expert_out,
            (indices, router_weights),
        )
    }
}

impl crate::model::Model {
    /// Record `MoE` shared expert, routed experts, routed `LoRA` (indexed by canonical `expert_indices`
    /// in `0..num_experts` rather than `SlotPool` `SlotId`s), combine, residual add, and clip guard (`L173.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is out of bounds, not `MoE`, or recording fails.
    pub fn record_layer_moe_finish_with_expert_indices(
        &self,
        cmd: &mut gpu_compute::CommandStream,
        params: &crate::model::record::ForwardParams<'_>,
        layer_idx: LayerIdx,
        (indices, expert_indices): (&dyn Binding, &dyn Binding),
        router_weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = super::super::arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = super::super::ScratchArena::new(
            &self.context,
            params.arena,
            params.region_pool,
            align,
        )?;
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
        let crate::model::MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        let crate::model::graph_weights::MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                layer_idx.get()
            )));
        };
        recorder.record_layer_moe_finish_with_expert_indices(
            (layer, weights),
            (moe, moe_weights),
            None,
            (indices, expert_indices),
            (router_weights, 0),
        )
    }

    /// Record `MoE` routed experts + routed `LoRA` (indexed by canonical `expert_indices`), combine,
    /// residual add, and clip guard after [`Self::record_layer_shared_expert`] (`L173.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is out of bounds, not `MoE`, or recording fails.
    pub fn record_layer_routed_moe_finish_with_expert_indices(
        &self,
        cmd: &mut gpu_compute::CommandStream,
        params: &crate::model::record::ForwardParams<'_>,
        layer_idx: LayerIdx,
        (indices, expert_indices): (&dyn Binding, &dyn Binding),
        router_weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = super::super::arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch = super::super::ScratchArena::new(
            &self.context,
            params.arena,
            params.region_pool,
            align,
        )?;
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
        let crate::model::MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                layer_idx.get()
            )));
        };
        let crate::model::graph_weights::MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                layer_idx.get()
            )));
        };
        recorder.record_layer_routed_moe_finish_with_expert_indices(
            (layer, weights),
            (moe, moe_weights),
            (indices, expert_indices),
            router_weights,
            0,
        )
    }
}
