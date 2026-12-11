//! Two-phase resident + missing `MoE` recording for overlapped expert streaming (`L100.C.1`, `L172.A.3`).

use gpu_compute::Binding;

use super::{
    MissingRoutedMoeArgs, OrderedMissingRoutedMoeArgs,
    layer_scratch::LayerScratch,
    moe::{RoutedDownProjDispatch, RoutedScratch, SharedExpertScratch},
    params::BlockIo,
    recorder::GraphRecorder,
    types::{
        EXPERT_INTERMEDIATE_DIMENSION, ExpertGateUpDispatch, HIDDEN_SIZE_DIMENSION,
        NUM_EXPERTS_DIMENSION, ScratchRegion, TOP_K_DIMENSION, dimension_overflow,
    },
};
use crate::{
    model::{
        DecoderLayer,
        graph_weights::{LayerWeights, MoeWeights},
        profile::{
            DecodeKernelCategory, TS_COMBINE_END, TS_COMBINE_START, TS_EXPERT_GATHER_END,
            TS_EXPERT_GATHER_START,
        },
    },
    modules::{ComputeResultExt, moe::MoeBlock},
};

pub(super) struct RoutedExpertsSliceArgs<'a> {
    pub moe: &'a MoeBlock,
    pub weights: &'a MoeWeights,
    pub in_x: &'a dyn Binding,
    pub indices: &'a dyn Binding,
    pub expert_indices: Option<&'a dyn Binding>,
    pub router_weights: &'a dyn Binding,
    pub out_y: &'a dyn Binding,
    pub count: usize,
    pub add_to_output: bool,
    pub use_shared_gate: bool,
}

struct RoutedProjectionSliceArgs<'a> {
    moe: &'a MoeBlock,
    weights: &'a MoeWeights,
    in_x: &'a dyn Binding,
    indices: &'a dyn Binding,
    expert_indices: Option<&'a dyn Binding>,
    gate: &'a dyn Binding,
    up: &'a dyn Binding,
    expert_out: &'a dyn Binding,
    count: usize,
}

impl GraphRecorder<'_, '_> {
    fn record_routed_projections_into(
        &mut self,
        args: &RoutedProjectionSliceArgs<'_>,
    ) -> flm_common::Result<()> {
        let RoutedProjectionSliceArgs {
            moe,
            weights,
            in_x,
            indices,
            expert_indices,
            gate,
            up,
            expert_out,
            count,
        } = *args;
        if count == 0 {
            return Ok(());
        }
        let t0 = if self.params.profiler.is_some() {
            Some(self.cmd.timestamp(TS_EXPERT_GATHER_START).compute()?)
        } else {
            None
        };
        let inter_u32 = u32::try_from(moe.moe_intermediate_size)
            .map_err(|e| dimension_overflow(EXPERT_INTERMEDIATE_DIMENSION, e))?;
        let num_experts = u32::try_from(moe.num_experts)
            .map_err(|e| dimension_overflow(NUM_EXPERTS_DIMENSION, e))?;
        let slots = u32::try_from(count).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let expert_scheme =
            weights
                .experts_gate
                .kquant_scheme()
                .unwrap_or(flm_common::WeightScheme::Affine4 {
                    group: crate::QUANT_GROUP_SIZE,
                });
        let expert_plan = self.params.kernels.cached_or_resolve_plan(
            None,
            flm_ops::registry::MatmulProjectionKind::Expert,
            1,
            expert_scheme,
        );

        if let Some(sp) = self.params.slot_pool.filter(|p| !p.chunks.is_empty()) {
            for chunk in sp.chunks {
                let chunk_sp = sp.for_chunk(chunk);
                let (gate_proj, up_proj) = Self::resolve_gate_up_bindings(
                    Some(chunk_sp),
                    self.hidden_dim,
                    weights,
                    num_experts,
                    inter_u32,
                    slots,
                );
                let dispatch = ExpertGateUpDispatch {
                    in_x,
                    indices,
                    gate,
                    up,
                    inter_u32,
                    slots,
                    num_experts,
                };
                self.record_expert_gate_up(
                    dispatch,
                    &gate_proj,
                    &up_proj,
                    weights,
                    true,
                    expert_plan,
                )?;
            }
            self.barrier()?;
            let down_dispatch = RoutedDownProjDispatch {
                gate,
                up,
                indices,
                expert_out,
                inter_u32,
                slots,
                num_experts,
                swiglu_limit: moe.swiglu_limit,
            };
            if moe.swiglu_limit > 0.0 {
                self.record_clamped_routed_down_proj(
                    &down_dispatch,
                    weights,
                    Some(sp),
                    expert_plan,
                )?;
            } else {
                for chunk in sp.chunks {
                    self.dispatch_routed_down_proj(
                        &down_dispatch,
                        weights,
                        Some(sp.for_chunk(chunk)),
                        expert_plan,
                    )?;
                }
            }
        } else {
            let (gate_proj, up_proj) = Self::resolve_gate_up_bindings(
                self.params.slot_pool,
                self.hidden_dim,
                weights,
                num_experts,
                inter_u32,
                slots,
            );
            let dispatch = ExpertGateUpDispatch {
                in_x,
                indices,
                gate,
                up,
                inter_u32,
                slots,
                num_experts,
            };
            self.record_expert_gate_up(
                dispatch,
                &gate_proj,
                &up_proj,
                weights,
                self.params.slot_pool.is_some(),
                expert_plan,
            )?;
            self.barrier()?;
            let down_dispatch = RoutedDownProjDispatch {
                gate,
                up,
                indices,
                expert_out,
                inter_u32,
                slots,
                num_experts,
                swiglu_limit: moe.swiglu_limit,
            };
            if moe.swiglu_limit > 0.0 {
                self.record_clamped_routed_down_proj(
                    &down_dispatch,
                    weights,
                    self.params.slot_pool,
                    expert_plan,
                )?;
            } else {
                self.dispatch_routed_down_proj(
                    &down_dispatch,
                    weights,
                    self.params.slot_pool,
                    expert_plan,
                )?;
            }
        }
        self.barrier()?;
        if let Some(exp_indices) = expert_indices {
            self.record_moe_routed_expert_lora_gpu(moe, in_x, exp_indices, expert_out, slots, 0)?;
        } else if !(weights.is_streaming && self.params.slot_pool.is_some()) {
            let slot_base = if self.params.slot_pool.is_some() {
                weights.slot_base
            } else {
                0
            };
            self.record_moe_routed_expert_lora_gpu(
                moe, in_x, indices, expert_out, slots, slot_base,
            )?;
        }
        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self.cmd.timestamp(TS_EXPERT_GATHER_END).compute()?;
            profiler.record_span(DecodeKernelCategory::ExpertGather, start, t1);
        }
        Ok(())
    }

    pub(super) fn record_layer_resident_routed_and_shared_expert(
        &mut self,
        moe: &MoeBlock,
        moe_weights: &MoeWeights,
        indices: &dyn Binding,
        router_weights: &dyn Binding,
        resident_count: usize,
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
        self.record_shared_expert(moe, moe_weights, &io, true)?;

        if resident_count > 0 {
            let add_to_output = moe.shared_gate_proj.out_features > 0;
            let use_shared_gate = moe_weights.shared_expert_gate.is_some();
            self.record_routed_experts_slice(&RoutedExpertsSliceArgs {
                moe,
                weights: moe_weights,
                in_x: &m_in,
                indices,
                expert_indices: None,
                router_weights,
                out_y: &mlp_out,
                count: resident_count,
                add_to_output,
                use_shared_gate,
            })?;
        }
        Ok(())
    }

    /// Phase 1 of bit-exact overlapped `MoE`: runs the shared expert into `mlp_out` and writes
    /// `resident_count` routed expert outputs into `ExpertOut[0 .. resident_count * hidden]`
    /// without combining yet, so Phase 2 can combine all `top_k` experts in exact `0..top_k` order.
    pub(super) fn record_layer_resident_routed_and_shared_uncombined(
        &mut self,
        moe: &MoeBlock,
        moe_weights: &MoeWeights,
        indices: &dyn Binding,
        resident_count: usize,
    ) -> flm_common::Result<()> {
        self.barrier()?;
        self.scratch.reset();

        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let LayerScratch { m_in, mlp_out, .. } = LayerScratch::alloc(&mut self.scratch, hidden)?;
        let scratch = RoutedScratch::alloc(self, moe.top_k, moe.moe_intermediate_size, hidden)?;
        let io = BlockIo {
            in_x: &m_in,
            out_y: &mlp_out,
        };
        self.record_shared_expert(moe, moe_weights, &io, true)?;

        if resident_count > 0 {
            let res_inter = resident_count.saturating_mul(moe.moe_intermediate_size);
            let gate_res = scratch.gate.sub_view(0..res_inter).compute()?;
            let up_res = scratch.up.sub_view(0..res_inter).compute()?;
            let res_words = resident_count.saturating_mul(hidden);
            let expert_out_res = scratch.expert_out.sub_view(0..res_words).compute()?;
            self.record_routed_projections_into(&RoutedProjectionSliceArgs {
                moe,
                weights: moe_weights,
                in_x: &m_in,
                indices,
                expert_indices: None,
                gate: &gate_res,
                up: &up_res,
                expert_out: &expert_out_res,
                count: resident_count,
            })?;
        }
        Ok(())
    }

    /// Phase 2 of bit-exact overlapped `MoE`: writes `missing_count` routed expert outputs into
    /// `ExpertOut[resident_count * hidden .. (resident_count + missing_count) * hidden]`, then
    /// executes a single `moe_combine` over `0..(resident_count + missing_count)` in original
    /// router order (`row_perm_nibbles`), followed by residual add and clip guard.
    pub(super) fn record_layer_missing_routed_moe_finish_ordered(
        &mut self,
        (layer, layer_weights): (&DecoderLayer, &LayerWeights),
        (moe, moe_weights): (&MoeBlock, &MoeWeights),
        args: &OrderedMissingRoutedMoeArgs<'_>,
    ) -> flm_common::Result<()> {
        let OrderedMissingRoutedMoeArgs {
            layer_idx: _,
            indices,
            ordered_indices,
            ordered_router_weights,
            resident_count,
            missing_count,
            row_perm_nibbles,
        } = *args;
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
        let scratch = RoutedScratch::alloc(self, moe.top_k, moe.moe_intermediate_size, hidden)?;
        let shared_inter = moe.shared_gate_proj.out_features;

        if missing_count > 0 {
            let miss_inter = missing_count.saturating_mul(moe.moe_intermediate_size);
            let gate_miss = scratch.gate.sub_view(0..miss_inter).compute()?;
            let up_miss = scratch.up.sub_view(0..miss_inter).compute()?;
            let start = resident_count.saturating_mul(hidden);
            let end = start.saturating_add(missing_count.saturating_mul(hidden));
            let expert_out_miss = scratch.expert_out.sub_view(start..end).compute()?;
            self.record_routed_projections_into(&RoutedProjectionSliceArgs {
                moe,
                weights: moe_weights,
                in_x: &m_in,
                indices,
                expert_indices: None,
                gate: &gate_miss,
                up: &up_miss,
                expert_out: &expert_out_miss,
                count: missing_count,
            })?;
        }

        let total_routed = resident_count.saturating_add(missing_count);
        let total_u32 =
            u32::try_from(total_routed).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let t0 = if self.params.profiler.is_some() {
            Some(self.cmd.timestamp(TS_COMBINE_START).compute()?)
        } else {
            None
        };
        let shared_gate_binding: &dyn Binding = match moe_weights.shared_expert_gate.as_ref() {
            Some(b) => b,
            None => &moe_weights.router_gate,
        };
        let combine_params = crate::modules::moe::record::moe_combine_params_permuted(
            total_u32,
            self.hidden_dim,
            shared_inter > 0,
            moe_weights.shared_expert_gate.is_some(),
            row_perm_nibbles,
        );
        let combine = self.params.kernels.moe_combine.as_ref();
        let hidden_dim = self.hidden_dim;
        self.dispatch_linear(
            combine,
            hidden_dim,
            &[
                &scratch.expert_out,
                ordered_router_weights,
                &mlp_out,
                &m_in,
                shared_gate_binding,
            ],
            bytemuck::bytes_of(&combine_params),
        )?;
        self.barrier()?;
        self.record_streamed_split_routed_lora(
            moe,
            moe_weights,
            (&m_in, &mlp_out),
            (ordered_indices, ordered_router_weights),
            total_routed,
        )?;
        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self.cmd.timestamp(TS_COMBINE_END).compute()?;
            profiler.record_span(DecodeKernelCategory::Combine, start, t1);
        }

        self.record_post_mlp_norm_and_residual(layer, layer_weights, &mlp_out, &normed, hidden)
    }

    fn record_streamed_split_routed_lora(
        &mut self,
        moe: &MoeBlock,
        moe_weights: &MoeWeights,
        (in_x, out_y): (&dyn Binding, &dyn Binding),
        (expert_indices, ordered_router_weights): (&dyn Binding, &dyn Binding),
        total_routed: usize,
    ) -> flm_common::Result<()> {
        let total_u32 =
            u32::try_from(total_routed).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        if moe_weights.is_streaming && self.params.slot_pool.is_some() && total_routed > 0 {
            let lora_words = total_routed.saturating_mul(hidden);
            let lora_expert_out = self
                .scratch
                .alloc(ScratchRegion::LoraIntermediate, lora_words)?;
            if self.record_moe_routed_expert_lora_gpu_overwrite(
                moe,
                in_x,
                expert_indices,
                &lora_expert_out,
                total_u32,
                0,
            )? {
                let shared_gate_binding: &dyn Binding =
                    match moe_weights.shared_expert_gate.as_ref() {
                        Some(b) => b,
                        None => &moe_weights.router_gate,
                    };
                let combine = self.params.kernels.moe_combine.as_ref();
                let hidden_dim = self.hidden_dim;
                let lora_combine_params = crate::modules::moe::record::moe_combine_params(
                    total_u32, hidden_dim, true, false,
                );
                self.dispatch_linear(
                    combine,
                    hidden_dim,
                    &[
                        &lora_expert_out,
                        ordered_router_weights,
                        out_y,
                        in_x,
                        shared_gate_binding,
                    ],
                    bytemuck::bytes_of(&lora_combine_params),
                )?;
                self.barrier()?;
            }
        }
        self.record_moe_routed_expert_lora_cpu_fallback(
            moe,
            in_x,
            expert_indices,
            ordered_router_weights,
            out_y,
            total_u32,
        )
    }

    pub(super) fn record_layer_missing_routed_moe_finish(
        &mut self,
        (layer, layer_weights): (&DecoderLayer, &LayerWeights),
        (moe, moe_weights): (&MoeBlock, &MoeWeights),
        args: &MissingRoutedMoeArgs<'_>,
    ) -> flm_common::Result<()> {
        self.record_layer_missing_routed_moe_finish_with_lora(
            (layer, layer_weights),
            (moe, moe_weights),
            args,
            None,
        )
    }

    pub(super) fn record_layer_missing_routed_moe_finish_with_lora(
        &mut self,
        (layer, layer_weights): (&DecoderLayer, &LayerWeights),
        (moe, moe_weights): (&MoeBlock, &MoeWeights),
        args: &MissingRoutedMoeArgs<'_>,
        ordered_lora: Option<(&dyn Binding, &dyn Binding)>,
    ) -> flm_common::Result<()> {
        let MissingRoutedMoeArgs {
            layer_idx: _,
            indices,
            router_weights,
            resident_count,
            missing_count,
        } = *args;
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
            let _shared_scratch = SharedExpertScratch::alloc(self, moe, moe_weights)?;
        }

        if missing_count > 0 {
            let add_to_output = resident_count > 0 || shared_inter > 0;
            let use_shared_gate = resident_count == 0 && moe_weights.shared_expert_gate.is_some();
            self.record_routed_experts_slice(&RoutedExpertsSliceArgs {
                moe,
                weights: moe_weights,
                in_x: &m_in,
                indices,
                expert_indices: None,
                router_weights,
                out_y: &mlp_out,
                count: missing_count,
                add_to_output,
                use_shared_gate,
            })?;
        }
        if let Some((ordered_expert_indices, ordered_router_weights)) = ordered_lora {
            let total_routed = moe.top_k.max(resident_count.saturating_add(missing_count));
            self.record_streamed_split_routed_lora(
                moe,
                moe_weights,
                (&m_in, &mlp_out),
                (ordered_expert_indices, ordered_router_weights),
                total_routed,
            )?;
        }

        self.record_post_mlp_norm_and_residual(layer, layer_weights, &mlp_out, &normed, hidden)
    }

    pub(super) fn record_routed_experts_slice(
        &mut self,
        args: &RoutedExpertsSliceArgs<'_>,
    ) -> flm_common::Result<()> {
        let RoutedExpertsSliceArgs {
            moe,
            weights,
            in_x,
            indices,
            expert_indices,
            router_weights,
            out_y,
            count,
            add_to_output,
            use_shared_gate,
        } = *args;
        if count == 0 {
            return Ok(());
        }
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let slots = u32::try_from(count).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let scratch = RoutedScratch::alloc(self, count, moe.moe_intermediate_size, hidden)?;
        self.record_routed_projections_into(&RoutedProjectionSliceArgs {
            moe,
            weights,
            in_x,
            indices,
            expert_indices,
            gate: &scratch.gate,
            up: &scratch.up,
            expert_out: &scratch.expert_out,
            count,
        })?;

        let shared_gate_binding: &dyn Binding = match weights.shared_expert_gate.as_ref() {
            Some(b) => b,
            None => &weights.router_gate,
        };
        let params = crate::modules::moe::record::moe_combine_params(
            slots,
            self.hidden_dim,
            add_to_output,
            use_shared_gate,
        );
        let combine = self.params.kernels.moe_combine.as_ref();
        let hidden_dim = self.hidden_dim;
        self.dispatch_linear(
            combine,
            hidden_dim,
            &[
                &scratch.expert_out,
                router_weights,
                out_y,
                in_x,
                shared_gate_binding,
            ],
            bytemuck::bytes_of(&params),
        )?;
        self.barrier()?;
        if let Some(exp_indices) = expert_indices {
            self.record_moe_routed_expert_lora_cpu_fallback(
                moe,
                in_x,
                exp_indices,
                router_weights,
                out_y,
                slots,
            )?;
        } else if !(weights.is_streaming && self.params.slot_pool.is_some()) {
            self.record_moe_routed_expert_lora_cpu_fallback(
                moe,
                in_x,
                indices,
                router_weights,
                out_y,
                slots,
            )?;
        }
        Ok(())
    }
}

impl crate::model::Model {
    /// Record missing `MoE` routed experts on the non-ordered split path and apply routed-expert
    /// `LoRA` indexed by canonical `ordered_expert_indices` (`0..num_experts`, `L173.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `args.layer_idx` is invalid or recording fails.
    pub fn record_layer_missing_routed_moe_finish_with_expert_indices(
        &self,
        cmd: &mut gpu_compute::CommandStream,
        params: &super::ForwardParams<'_>,
        args: &MissingRoutedMoeArgs<'_>,
        (ordered_expert_indices, ordered_router_weights): (&dyn Binding, &dyn Binding),
    ) -> flm_common::Result<()> {
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let align = super::arena::device_storage_offset_alignment(self.context.as_ref());
        let scratch =
            super::ScratchArena::new(&self.context, params.arena, params.region_pool, align)?;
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
        let crate::model::MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not an MoE layer",
                args.layer_idx.get()
            )));
        };
        let crate::model::graph_weights::MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} are not MoE weights",
                args.layer_idx.get()
            )));
        };
        recorder.record_layer_missing_routed_moe_finish_with_lora(
            (layer, weights),
            (moe, moe_weights),
            args,
            Some((ordered_expert_indices, ordered_router_weights)),
        )
    }
}
