//! `MoE` recording implementation for GPU decode graph (`L172.B.2`).

mod clamped;
mod finish;
mod lora;
mod mxfp4_dispatch;

#[derive(Clone, Copy)]
pub(super) struct RouterBindings<'a> {
    pub in_x: &'a dyn Binding,
    pub indices: &'a dyn Binding,
    pub router_weights: &'a dyn Binding,
}

use flm_common::LayerIdx;
use gpu_compute::{Binding, Dispatch, TypedBuffer};

use super::{
    params::{BlockIo, SlotPoolBinding},
    recorder::GraphRecorder,
    types::{
        EXPERT_INTERMEDIATE_DIMENSION, ExpertGateUpDispatch, FusedRouterParams, GatherQmvParams,
        HIDDEN_SIZE_DIMENSION, NUM_EXPERTS_DIMENSION, ROUTING_GROUPS_DIMENSION,
        SHARED_INTERMEDIATE_DIMENSION, ScratchRegion, SwigluDownProjParams, TOP_K_DIMENSION,
        dimension_overflow,
    },
};
use crate::{
    constants::ROUTING_TOPK_GROUPS,
    model::{
        graph_weights::MoeWeights,
        profile::{
            DecodeKernelCategory, TS_EXPERT_GATHER_END, TS_EXPERT_GATHER_START, TS_ROUTER_END,
            TS_ROUTER_START, TS_SHARED_EXPERT_END, TS_SHARED_EXPERT_START,
        },
        tap::{STAGE_EXPERT_DOWN, STAGE_EXPERT_GATE, STAGE_EXPERT_UP, STAGE_ROUTER_TOPK},
    },
    modules::{ComputeResultExt, QuantProjBindings, moe::MoeBlock},
};

const DIM_NUM_EXPERTS: &str = "num_experts";
const DIM_TOP_K: &str = "top_k";
const ERR_UNEXPECTED_FUSED_EPILOGUE: &str =
    "record_moe fused residual epilogue despite fuse_residual_epilogue=false";

/// One stacked routed-expert projection with the gather parameters that address it.
#[derive(Clone, Copy)]
pub(super) struct RoutedProjBinding<'b> {
    pub(super) proj: QuantProjBindings<'b>,
    pub(super) params: GatherQmvParams,
}

pub(super) struct RoutedDownProjDispatch<'d> {
    pub(super) gate: &'d dyn Binding,
    pub(super) up: &'d dyn Binding,
    pub(super) indices: &'d dyn Binding,
    pub(super) expert_out: &'d dyn Binding,
    pub(super) inter_u32: u32,
    pub(super) slots: u32,
    /// Total routed experts in the stacked layout, bounding `expert_id` when no slot pool is bound.
    pub(super) num_experts: u32,
    /// Optional `SwiGLU` clamping limit (`0.0` = disabled).
    pub(super) swiglu_limit: f32,
}

/// Arena slices the shared expert writes: optional concatenated `[gate; up]` plus `gate`/`up` views.
pub(super) struct SharedExpertScratch {
    pub(super) gate_up: Option<TypedBuffer<u32>>,
    pub(super) gate: TypedBuffer<u32>,
    pub(super) up: TypedBuffer<u32>,
}

impl SharedExpertScratch {
    pub(super) fn alloc(
        recorder: &mut GraphRecorder<'_, '_>,
        moe: &MoeBlock,
        weights: &MoeWeights,
    ) -> flm_common::Result<Self> {
        let inter = moe.shared_gate_proj.out_features;
        let aliased =
            super::arena::device_supports_aliased_storage_bindings(recorder.scratch.device());
        let can_fuse = weights.shared_gate_up.is_some()
            && moe.shared_up_proj.out_features == inter
            && aliased
            && inter.is_multiple_of(recorder.scratch.align_words);
        if can_fuse {
            let concat = recorder
                .scratch
                .alloc(ScratchRegion::ConcatProjOut, inter.saturating_mul(2))?;
            let gate = concat.sub_view(0..inter).compute()?;
            let up = concat.sub_view(inter..inter.saturating_mul(2)).compute()?;
            Ok(Self {
                gate_up: Some(concat),
                gate,
                up,
            })
        } else {
            let gate = recorder.scratch.alloc(ScratchRegion::SharedGate, inter)?;
            let up = recorder
                .scratch
                .alloc(ScratchRegion::SharedUp, moe.shared_up_proj.out_features)?;
            Ok(Self {
                gate_up: None,
                gate,
                up,
            })
        }
    }
}

/// Arena slices the routed experts write: gathered gate/up activations and per-slot outputs.
pub(super) struct RoutedScratch {
    pub(super) gate: TypedBuffer<u32>,
    pub(super) up: TypedBuffer<u32>,
    pub(super) expert_out: TypedBuffer<u32>,
}

impl RoutedScratch {
    pub(super) fn alloc(
        recorder: &mut GraphRecorder<'_, '_>,
        top_k: usize,
        inter: usize,
        hidden: usize,
    ) -> flm_common::Result<Self> {
        Ok(Self {
            gate: recorder
                .scratch
                .alloc(ScratchRegion::ExpertGate, top_k.saturating_mul(inter))?,
            up: recorder
                .scratch
                .alloc(ScratchRegion::ExpertUp, top_k.saturating_mul(inter))?,
            expert_out: recorder
                .scratch
                .alloc(ScratchRegion::ExpertOut, top_k.saturating_mul(hidden))?,
        })
    }
}

/// The slot-pool view of a projection: weights and biases live in the arena, the per-slot
/// scale table in the indirection buffer.
pub(super) const fn slot_pool_proj<'b>(sp: &SlotPoolBinding<'b>) -> QuantProjBindings<'b> {
    QuantProjBindings::slot_pool(sp.arena, sp.indirection)
}

impl GraphRecorder<'_, '_> {
    pub(super) fn record_moe(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        io: &BlockIo<'_>,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<()> {
        let fused = self.record_moe_core(moe, weights, io, layer_idx, false)?;
        if fused {
            return Err(flm_common::Error::Compute(
                ERR_UNEXPECTED_FUSED_EPILOGUE.to_owned(),
            ));
        }
        Ok(())
    }

    pub(super) fn record_moe_with_epilogue(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        io: &BlockIo<'_>,
        layer_idx: LayerIdx,
    ) -> flm_common::Result<bool> {
        self.record_moe_core(moe, weights, io, layer_idx, true)
    }

    fn record_moe_core(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        io: &BlockIo<'_>,
        layer_idx: LayerIdx,
        fuse_residual_epilogue: bool,
    ) -> flm_common::Result<bool> {
        let indices = self
            .scratch
            .alloc(ScratchRegion::RouterIndices, moe.top_k)?;
        let router_weights = self
            .scratch
            .alloc(ScratchRegion::RouterWeights, moe.top_k)?;
        let resolve_mxfp4_slots = self.params.slot_pool.is_some() && moe.is_mxfp4_experts();
        let slot_base = if self.params.slot_pool.is_some() && !resolve_mxfp4_slots {
            weights.slot_base
        } else {
            0
        };
        let has_shared = moe.shared_gate_proj.out_features > 0;
        self.record_router(
            moe,
            weights,
            RouterBindings {
                in_x: io.in_x,
                indices: &indices,
                router_weights: &router_weights,
            },
            slot_base,
            !has_shared,
        )?;
        self.record_routing_history(moe, layer_idx, &indices)?;
        self.record_shared_expert(moe, weights, io, false)?;
        let resolved_slots = if resolve_mxfp4_slots && let Some(sp) = self.params.slot_pool {
            const RESOLVE_MASKS_WORDS: usize = 3;
            let slots_buf = self
                .scratch
                .alloc(ScratchRegion::RouterIndices, moe.top_k)?;
            let masks_buf = self
                .scratch
                .alloc(ScratchRegion::RouterIndices, RESOLVE_MASKS_WORDS)?;
            let top_k_u32 =
                u32::try_from(moe.top_k).map_err(|e| dimension_overflow("moe.top_k", e))?;
            let resolve_params = flm_ops::kernels::sampling::RouterResolveParams {
                layer_idx: u32::from(weights.slot_base > 0),
                top_k: top_k_u32,
                lut_stride: weights.slot_base,
                slots_per_chunk: 0,
            };
            self.barrier()?;
            self.cmd
                .dispatch_with(
                    self.params.kernels.router_resolve_slots.as_ref(),
                    Dispatch::linear(1),
                    &[
                        &indices,
                        sp.indirection,
                        &slots_buf,
                        &masks_buf,
                        &router_weights,
                    ],
                    bytemuck::bytes_of(&resolve_params),
                )
                .compute()?;
            self.barrier()?;
            Some(slots_buf)
        } else {
            None
        };
        let slot_indices_binding: &dyn Binding = match resolved_slots.as_ref() {
            Some(buf) => buf,
            None => &indices,
        };
        let expert_out = self.record_routed_experts_with_slot_base(
            moe,
            weights,
            io.in_x,
            (slot_indices_binding, &indices),
            slot_base,
        )?;
        if fuse_residual_epilogue && self.can_fuse_combine_residual(moe, weights) {
            self.record_combine_residual(moe, &expert_out, &router_weights, io.out_y)?;
            return Ok(true);
        }
        self.record_combine_with_lora(
            moe,
            weights,
            io.in_x,
            &expert_out,
            (&indices, &router_weights),
            io.out_y,
        )?;
        Ok(false)
    }

    fn dispatch_split_router_pass(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        bindings: &RouterBindings<'_>,
        params: &FusedRouterParams,
        (has_router_lora, use_explicit_softmax_topk, use_cpu_exact_unnorm): (bool, bool, bool),
    ) -> flm_common::Result<()> {
        let router_logits = self
            .scratch
            .alloc(ScratchRegion::RouterLogits, moe.num_experts)?;
        self.dispatch_router_gemv_logits(
            bindings.in_x,
            &weights.router_gate,
            &router_logits,
            params,
        )?;
        self.barrier()?;
        if has_router_lora {
            self.record_moe_router_lora(moe, bindings.in_x, &router_logits)?;
        }
        let router_bias_buf = weights.router_bias.as_ref().unwrap_or(&weights.expert_bias);
        if use_explicit_softmax_topk {
            let softmax_params = flm_ops::kernels::router::SoftmaxTopkParams {
                num_experts: params.num_experts,
                top_k: params.top_k,
                norm_topk: u32::from(moe.norm_topk),
                router_denom_eps: flm_common::constants::ROUTER_DENOM_EPS,
            };
            self.cmd
                .dispatch_with(
                    self.params.kernels.softmax_topk.as_ref(),
                    Dispatch::new(1, 1, 1),
                    &[&router_logits, bindings.indices, bindings.router_weights],
                    bytemuck::bytes_of(&softmax_params),
                )
                .map_err(|e| {
                    flm_common::Error::Compute(format!("softmax_topk dispatch failed: {e}"))
                })?;
        } else if use_cpu_exact_unnorm {
            moe.exec_cpu_binding_router(
                &router_logits,
                router_bias_buf,
                bindings.indices,
                bindings.router_weights,
                params.slot_base,
            )?;
        } else {
            let topk_select = self.params.kernels.router_topk_group_select.as_ref();
            self.cmd
                .dispatch_with(
                    topk_select,
                    Dispatch::new(1, 1, 1),
                    &[
                        &router_logits,
                        router_bias_buf,
                        bindings.indices,
                        bindings.router_weights,
                    ],
                    bytemuck::bytes_of(params),
                )
                .map_err(|e| {
                    flm_common::Error::Compute(format!(
                        "router_topk_group_select dispatch failed: {e}"
                    ))
                })?;
        }
        Ok(())
    }

    pub(super) fn record_router(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        bindings: RouterBindings<'_>,
        slot_base: u32,
        emit_barrier: bool,
    ) -> flm_common::Result<()> {
        const SPLIT_ROUTER_MAX_EXPERTS: usize = 512;
        const UNNORMALIZED_ROUTER_SCALE_FACTOR: f32 = 65_536.0_f32;
        let t0 = if self.params.profiler.is_some() {
            Some(self.cmd.timestamp(TS_ROUTER_START).compute()?)
        } else {
            None
        };
        let topk_group = if moe.n_group <= 1 || moe.topk_group >= moe.n_group {
            0
        } else if moe.topk_group > 0 {
            moe.topk_group
        } else {
            ROUTING_TOPK_GROUPS
        };
        let is_cpu_device = self
            .cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some();
        let (routed_scaling, router_denom_eps) = if moe.norm_topk || moe.is_softmax_routing {
            (moe.routed_scaling, flm_common::constants::ROUTER_DENOM_EPS)
        } else {
            (
                moe.routed_scaling * UNNORMALIZED_ROUTER_SCALE_FACTOR,
                UNNORMALIZED_ROUTER_SCALE_FACTOR,
            )
        };
        let router_flags = (if moe.is_softmax_routing {
            flm_ops::kernels::router::ROUTER_FLAG_SOFTMAX
        } else {
            0
        }) | (if weights.router_bias.is_some() {
            flm_ops::kernels::router::ROUTER_FLAG_LOGIT_BIAS
        } else {
            0
        });
        let params = FusedRouterParams {
            hidden_dim: u32::try_from(moe.hidden_size)
                .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?,
            routed_scaling,
            topk_group: u32::try_from(topk_group)
                .map_err(|e| dimension_overflow(ROUTING_GROUPS_DIMENSION, e))?,
            router_denom_eps,
            slot_base,
            num_experts: u32::try_from(moe.num_experts)
                .map_err(|e| dimension_overflow(DIM_NUM_EXPERTS, e))?,
            is_softmax: router_flags,
            top_k: u32::try_from(moe.top_k).map_err(|e| dimension_overflow(DIM_TOP_K, e))?,
        };
        let has_router_lora = moe
            .paged_lora_bank
            .as_ref()
            .is_some_and(|bank| bank.router_gate_lora.rank > 0);
        let use_explicit_softmax_topk = moe.is_softmax_routing
            && !moe.norm_topk
            && weights.router_bias.is_none()
            && slot_base == 0
            && (moe.routed_scaling - 1.0).abs() <= f32::EPSILON
            && moe.num_experts <= SPLIT_ROUTER_MAX_EXPERTS;
        let use_cpu_exact_unnorm = !moe.norm_topk && is_cpu_device && !use_explicit_softmax_topk;
        let use_split_router = use_explicit_softmax_topk
            || use_cpu_exact_unnorm
            || (has_router_lora && moe.num_experts <= SPLIT_ROUTER_MAX_EXPERTS)
            || (moe.num_experts >= flm_ops::kernels::router::SPLIT_ROUTER_MIN_EXPERTS
                && moe.num_experts <= SPLIT_ROUTER_MAX_EXPERTS
                && moe.hidden_size >= flm_ops::kernels::router::SPLIT_ROUTER_MIN_HIDDEN_SIZE);
        if use_split_router {
            self.dispatch_split_router_pass(
                moe,
                weights,
                &bindings,
                &params,
                (
                    has_router_lora,
                    use_explicit_softmax_topk,
                    use_cpu_exact_unnorm,
                ),
            )?;
        } else {
            let router = self.params.kernels.fused_moe_router.as_ref();
            let router_bias_buf = weights.router_bias.as_ref().unwrap_or(&weights.expert_bias);
            self.cmd
                .dispatch_with(
                    router,
                    Dispatch::new(1, 1, 1),
                    &[
                        bindings.in_x,
                        &weights.router_gate,
                        router_bias_buf,
                        bindings.indices,
                        bindings.router_weights,
                    ],
                    bytemuck::bytes_of(&params),
                )
                .map_err(|e| flm_common::Error::Compute(format!("router dispatch failed: {e}")))?;
        }
        self.tap(None, STAGE_ROUTER_TOPK, bindings.indices, moe.top_k)?;
        if emit_barrier || self.params.profiler.is_some() || self.params.taps.is_some() {
            self.barrier()?;
        }

        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self.cmd.timestamp(TS_ROUTER_END).compute()?;
            profiler.record_span(DecodeKernelCategory::Router, start, t1);
        }
        Ok(())
    }

    fn dispatch_shared_gate_up(
        &mut self,
        moe: &MoeBlock,
        in_x: &dyn Binding,
        weights: &MoeWeights,
        scratch: &SharedExpertScratch,
        inter_u32: u32,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let qmv = flm_ops::registry::select_single_token_kernel_from_plan(
            plan,
            self.params.kernels.qmv_4bit.as_ref(),
            flm_ops::kernels::qgemm::ID_QMV_4BIT,
            flm_ops::registry::MatmulProjectionKind::Mlp,
        )?;
        if let (Some(concat_weights), Some(concat_out)) =
            (&weights.shared_gate_up, scratch.gate_up.as_ref())
        {
            let concat_rows = inter_u32.saturating_mul(2);
            let proj = QuantProjBindings::from(concat_weights);
            let concat_params = flm_ops::kernels::qgemm::QmvParams {
                out_features: concat_rows,
                in_features: self.hidden_dim,
            };
            proj.dispatch_qmv_raw(self.cmd, qmv, (in_x, concat_out), &concat_params)?;
        } else {
            let qmv_params = flm_ops::kernels::qgemm::QmvParams {
                out_features: inter_u32,
                in_features: self.hidden_dim,
            };
            for (proj, out) in [
                (QuantProjBindings::from(&weights.shared_gate), &scratch.gate),
                (QuantProjBindings::from(&weights.shared_up), &scratch.up),
            ] {
                proj.dispatch_qmv_raw(self.cmd, qmv, (in_x, out), &qmv_params)?;
            }
        }
        self.barrier()?;
        self.record_moe_shared_gate_up_lora(moe, in_x, &scratch.gate, &scratch.up)
    }

    pub(super) fn record_shared_expert(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        io: &BlockIo<'_>,
        emit_barrier: bool,
    ) -> flm_common::Result<()> {
        if moe.shared_gate_proj.out_features == 0 {
            return Ok(());
        }
        let t0 = if self.params.profiler.is_some() {
            Some(self.cmd.timestamp(TS_SHARED_EXPERT_START).compute()?)
        } else {
            None
        };
        let mlp_plan = self.params.kernels.cached_or_resolve_plan(
            None,
            flm_ops::registry::MatmulProjectionKind::Mlp,
            1,
            flm_common::WeightScheme::Affine4 {
                group: moe.shared_gate_proj.group_size,
            },
        );
        let inter = moe.shared_gate_proj.out_features;
        let shared_scratch = SharedExpertScratch::alloc(self, moe, weights)?;
        let inter_u32 = u32::try_from(inter)
            .map_err(|e| dimension_overflow(SHARED_INTERMEDIATE_DIMENSION, e))?;
        let hidden = self.hidden_dim;
        self.dispatch_shared_gate_up(moe, io.in_x, weights, &shared_scratch, inter_u32, mlp_plan)?;
        let shared_down = QuantProjBindings::from(&weights.shared_down);
        if moe.swiglu_limit > 0.0 {
            self.record_clamped_shared_down_proj(
                moe,
                weights,
                (&shared_scratch.gate, &shared_scratch.up, io.out_y),
                inter_u32,
                mlp_plan,
            )?;
        } else if weights.shared_down.kquant_scheme().is_some() {
            let hidden_usize = usize::try_from(hidden)
                .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
            crate::modules::moe::record_swiglu_down_kquant(
                self.cmd,
                self.params.kernels.dtype,
                &weights.shared_down,
                (
                    &shared_scratch.gate,
                    &shared_scratch.up,
                    self.params.weights.zero_index(),
                    io.out_y,
                ),
                (hidden_usize, inter, 1, 1),
            )?;
        } else if !crate::modules::dense_down_fused::try_record_swiglu_down_packed(
            self.cmd,
            crate::modules::dense_down_fused::SwigluDownPackedDispatch {
                dtype: self.params.kernels.dtype,
                gate: &shared_scratch.gate,
                up: &shared_scratch.up,
                out_y: io.out_y,
                fire_counter: self.params.weights.dummy_clip_counter(),
                down_quant: shared_down,
                out_features: hidden,
                in_features: inter_u32,
                accumulate: false,
                clip_alpha: None,
                emit_barrier: false,
            },
        )? {
            let down = flm_ops::registry::select_single_token_kernel_from_plan(
                mlp_plan,
                self.params.kernels.swiglu_down_proj.as_ref(),
                flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
                flm_ops::registry::MatmulProjectionKind::Mlp,
            )?;
            let down_params =
                crate::modules::moe::record::shared_expert_down_proj_params(hidden, inter_u32);
            let is_cpu = self
                .cmd
                .device()
                .as_any()
                .downcast_ref::<flm_ops::CpuDevice>()
                .is_some();
            let ops = shared_down.swiglu_down_proj_operands_for_device(
                is_cpu,
                &shared_scratch.gate,
                &shared_scratch.up,
                self.params.weights.zero_index(),
                io.out_y,
            );
            self.dispatch_rows(
                down,
                hidden,
                1,
                ops.as_slice(),
                bytemuck::bytes_of(&down_params),
            )?;
        }
        if moe.shared_down_lora.is_some() && moe.swiglu_limit <= 0.0 {
            self.barrier()?;
            self.record_moe_shared_down_lora(
                moe,
                &shared_scratch.gate,
                &shared_scratch.up,
                inter_u32,
                io.out_y,
            )?;
        }
        if emit_barrier || self.params.profiler.is_some() || self.params.taps.is_some() {
            self.barrier()?;
        }

        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self.cmd.timestamp(TS_SHARED_EXPERT_END).compute()?;
            profiler.record_span(DecodeKernelCategory::SharedExpert, start, t1);
        }
        Ok(())
    }

    pub(super) fn resolve_gate_up_bindings<'b>(
        slot_pool: Option<SlotPoolBinding<'b>>,
        hidden_dim: u32,
        weights: &'b MoeWeights,
        num_experts: u32,
        inter_u32: u32,
        slots: u32,
    ) -> (RoutedProjBinding<'b>, RoutedProjBinding<'b>) {
        let (gate_params, up_params) = crate::modules::moe::record::gather_qmv_gate_up_params(
            slot_pool,
            hidden_dim,
            inter_u32,
            num_experts,
            slots,
        );
        let (gate_proj, up_proj) = match slot_pool {
            Some(sp) => {
                let p = slot_pool_proj(&sp);
                (p, p)
            }
            None => ((&weights.experts_gate).into(), (&weights.experts_up).into()),
        };
        (
            RoutedProjBinding {
                proj: gate_proj,
                params: gate_params,
            },
            RoutedProjBinding {
                proj: up_proj,
                params: up_params,
            },
        )
    }

    pub(super) fn resolve_down_proj_bindings<'b>(
        slot_pool: Option<SlotPoolBinding<'b>>,
        hidden_dim: u32,
        inter_u32: u32,
        num_experts: u32,
        weights: &'b MoeWeights,
    ) -> (QuantProjBindings<'b>, SwigluDownProjParams) {
        let p = crate::modules::moe::record::swiglu_down_proj_params(
            slot_pool,
            hidden_dim,
            inter_u32,
            num_experts,
        );
        let proj = match slot_pool {
            Some(sp) => slot_pool_proj(&sp),
            None => (&weights.experts_down).into(),
        };
        (proj, p)
    }

    pub(super) fn record_expert_gate_up(
        &mut self,
        dispatch: ExpertGateUpDispatch<'_>,
        gate_proj: &RoutedProjBinding<'_>,
        up_proj: &RoutedProjBinding<'_>,
        weights: &MoeWeights,
        slot_pool_active: bool,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let is_cpu = self
            .cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some();
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let slots =
            usize::try_from(dispatch.slots).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let inter = usize::try_from(dispatch.inter_u32)
            .map_err(|e| dimension_overflow(EXPERT_INTERMEDIATE_DIMENSION, e))?;
        let num_experts = usize::try_from(dispatch.num_experts)
            .map_err(|e| dimension_overflow(NUM_EXPERTS_DIMENSION, e))?;
        let ssbo_limits =
            crate::modules::moe::device_ssbo_range_and_alignment(self.cmd.device().as_ref());
        for (routed, dev_w, out) in [
            (gate_proj, &weights.experts_gate, dispatch.gate),
            (up_proj, &weights.experts_up, dispatch.up),
        ] {
            if slot_pool_active && dev_w.is_non_affine4() {
                return Err(flm_common::Error::Config(format!(
                    "Streamed SlotPool MoE routing requires Affine4 expert weights, found {:?}",
                    dev_w.scheme
                )));
            }
            if !slot_pool_active && dev_w.kquant_scheme().is_some() {
                crate::modules::moe::record_gather_qmv_kquant(
                    self.cmd,
                    self.params.kernels.dtype,
                    dev_w,
                    (dispatch.in_x, dispatch.indices, out),
                    (inter, hidden, slots, num_experts),
                )?;
                continue;
            }
            let gather = flm_ops::registry::select_single_token_kernel_from_plan(
                plan,
                self.params.kernels.gather_qmv_4bit.as_ref(),
                flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT,
                flm_ops::registry::MatmulProjectionKind::Expert,
            )?;
            if slot_pool_active || is_cpu {
                let ops = routed.proj.gather_qmv_operands_for_device(
                    is_cpu,
                    dispatch.in_x,
                    dispatch.indices,
                    out,
                );
                self.dispatch_rows(
                    gather,
                    dispatch.inter_u32,
                    dispatch.slots,
                    ops.as_slice(),
                    bytemuck::bytes_of(&routed.params),
                )?;
            } else {
                crate::modules::moe::for_each_device_weight_expert_window(
                    dev_w,
                    dispatch.num_experts,
                    ssbo_limits,
                    |bank_proj, bank_win| {
                        let params = match bank_win {
                            None => routed.params,
                            Some(w) => {
                                crate::modules::moe::gather_qmv_flat_bank_params(routed.params, w)
                            }
                        };
                        let ops = bank_proj.gather_qmv_operands_for_device(
                            is_cpu,
                            dispatch.in_x,
                            dispatch.indices,
                            out,
                        );
                        self.dispatch_rows(
                            gather,
                            dispatch.inter_u32,
                            dispatch.slots,
                            ops.as_slice(),
                            bytemuck::bytes_of(&params),
                        )
                    },
                )?;
            }
        }
        let gate_up_elems = slots.saturating_mul(inter);
        self.tap(None, STAGE_EXPERT_GATE, dispatch.gate, gate_up_elems)?;
        self.tap(None, STAGE_EXPERT_UP, dispatch.up, gate_up_elems)?;
        Ok(())
    }

    pub(super) fn dispatch_routed_down_proj(
        &mut self,
        dispatch: &RoutedDownProjDispatch<'_>,
        weights: &MoeWeights,
        slot_pool: Option<SlotPoolBinding<'_>>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        if slot_pool.is_some() && weights.experts_down.is_non_affine4() {
            return Err(flm_common::Error::Config(format!(
                "Streamed SlotPool MoE down_proj requires Affine4 expert weights, found {:?}",
                weights.experts_down.scheme
            )));
        }
        if slot_pool.is_none() && weights.experts_down.kquant_scheme().is_some() {
            let hidden = usize::try_from(self.hidden_dim)
                .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
            let inter = usize::try_from(dispatch.inter_u32)
                .map_err(|e| dimension_overflow(EXPERT_INTERMEDIATE_DIMENSION, e))?;
            let slots = usize::try_from(dispatch.slots)
                .map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
            let num_experts = usize::try_from(dispatch.num_experts)
                .map_err(|e| dimension_overflow(NUM_EXPERTS_DIMENSION, e))?;
            return crate::modules::moe::record_swiglu_down_kquant(
                self.cmd,
                self.params.kernels.dtype,
                &weights.experts_down,
                (
                    dispatch.gate,
                    dispatch.up,
                    dispatch.indices,
                    dispatch.expert_out,
                ),
                (hidden, inter, slots, num_experts),
            );
        }
        let down = flm_ops::registry::select_single_token_kernel_from_plan(
            plan,
            self.params.kernels.swiglu_down_proj.as_ref(),
            flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
            flm_ops::registry::MatmulProjectionKind::Expert,
        )?;
        let (down_proj, mut down_params) = Self::resolve_down_proj_bindings(
            slot_pool,
            self.hidden_dim,
            dispatch.inter_u32,
            dispatch.num_experts,
            weights,
        );
        down_params.swiglu_limit = dispatch.swiglu_limit;
        let is_cpu = self
            .cmd
            .device()
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some();
        if slot_pool.is_some() || is_cpu {
            let ops = down_proj.swiglu_down_proj_operands_for_device(
                is_cpu,
                dispatch.gate,
                dispatch.up,
                dispatch.indices,
                dispatch.expert_out,
            );
            return self.dispatch_rows(
                down,
                self.hidden_dim,
                dispatch.slots,
                ops.as_slice(),
                bytemuck::bytes_of(&down_params),
            );
        }
        let ssbo_limits =
            crate::modules::moe::device_ssbo_range_and_alignment(self.cmd.device().as_ref());
        let hidden_dim = self.hidden_dim;
        crate::modules::moe::for_each_device_weight_expert_window(
            &weights.experts_down,
            dispatch.num_experts,
            ssbo_limits,
            |bank_proj, bank_win| {
                let params = match bank_win {
                    None => down_params,
                    Some(w) => crate::modules::moe::swiglu_down_flat_bank_params(down_params, w),
                };
                let ops = bank_proj.swiglu_down_proj_operands_for_device(
                    is_cpu,
                    dispatch.gate,
                    dispatch.up,
                    dispatch.indices,
                    dispatch.expert_out,
                );
                self.dispatch_rows(
                    down,
                    hidden_dim,
                    dispatch.slots,
                    ops.as_slice(),
                    bytemuck::bytes_of(&params),
                )
            },
        )
    }

    pub(super) fn record_routed_experts(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        in_x: &dyn Binding,
        indices: &dyn Binding,
    ) -> flm_common::Result<TypedBuffer<u32>> {
        let slot_base = if self.params.slot_pool.is_some() {
            weights.slot_base
        } else {
            0
        };
        self.record_routed_experts_with_slot_base(moe, weights, in_x, (indices, indices), slot_base)
    }

    pub(super) fn record_routed_experts_with_slot_base(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        in_x: &dyn Binding,
        (indices, expert_indices): (&dyn Binding, &dyn Binding),
        lora_slot_base: u32,
    ) -> flm_common::Result<TypedBuffer<u32>> {
        let t0 = if self.params.profiler.is_some() {
            Some(self.cmd.timestamp(TS_EXPERT_GATHER_START).compute()?)
        } else {
            None
        };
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
        let inter = moe.moe_intermediate_size;
        let top_k = moe.top_k;
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let slots = u32::try_from(top_k).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;

        let scratch = RoutedScratch::alloc(self, top_k, inter, hidden)?;

        if matches!(
            weights.expert_quant_scheme,
            crate::model::graph_weights::QuantSchemeTag::Mxfp4
        ) {
            self.record_mxfp4_routed_experts(
                moe,
                weights,
                in_x,
                (indices, expert_indices),
                &scratch,
            )?;
        } else {
            self.record_non_mxfp4_routed_experts(
                moe,
                weights,
                in_x,
                (indices, expert_indices),
                &scratch,
                expert_plan,
            )?;
        }
        self.barrier()?;
        let has_routed_lora = moe
            .paged_lora_bank
            .as_ref()
            .is_some_and(|b| b.expert_adapters.iter().any(|a| a.rank > 0));
        self.record_moe_routed_expert_lora_gpu(
            moe,
            in_x,
            expert_indices,
            &scratch.expert_out,
            slots,
            lora_slot_base,
        )?;
        self.tap(
            None,
            STAGE_EXPERT_DOWN,
            &scratch.expert_out,
            top_k.saturating_mul(hidden),
        )?;
        if has_routed_lora || self.params.taps.is_some() {
            self.barrier()?;
        }

        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self.cmd.timestamp(TS_EXPERT_GATHER_END).compute()?;
            profiler.record_span(DecodeKernelCategory::ExpertGather, start, t1);
        }

        Ok(scratch.expert_out)
    }

    fn record_non_mxfp4_routed_experts(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        in_x: &dyn Binding,
        (indices, expert_indices): (&dyn Binding, &dyn Binding),
        scratch: &RoutedScratch,
        expert_plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        if matches!(
            moe.effective_swiglu_variant(),
            flm_common::spec::SwigluVariant::OaiSwiglu { .. }
        ) {
            return Err(flm_common::Error::Config(format!(
                "OaiSwiglu GPU MoE execution requires MXFP4 routed experts, found {:?}",
                weights.expert_quant_scheme
            )));
        }
        let inter = moe.moe_intermediate_size;
        let top_k = moe.top_k;
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let slots = u32::try_from(top_k).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let inter_u32 = u32::try_from(inter)
            .map_err(|e| dimension_overflow(EXPERT_INTERMEDIATE_DIMENSION, e))?;
        let num_experts = u32::try_from(moe.num_experts)
            .map_err(|e| dimension_overflow(NUM_EXPERTS_DIMENSION, e))?;
        let multi_chunk = self.params.slot_pool.filter(|p| !p.chunks.is_empty());
        if let Some(sp) = multi_chunk {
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
                    gate: &scratch.gate,
                    up: &scratch.up,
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
                gate: &scratch.gate,
                up: &scratch.up,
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
        }
        self.barrier()?;
        self.record_optional_routed_expert_bias(
            weights.experts_gate_bias.as_ref(),
            expert_indices,
            &scratch.gate,
            inter,
            top_k,
            moe.num_experts,
        )?;
        self.record_optional_routed_expert_bias(
            weights.experts_up_bias.as_ref(),
            expert_indices,
            &scratch.up,
            inter,
            top_k,
            moe.num_experts,
        )?;
        let down_dispatch = RoutedDownProjDispatch {
            gate: &scratch.gate,
            up: &scratch.up,
            indices,
            expert_out: &scratch.expert_out,
            inter_u32,
            slots,
            num_experts,
            swiglu_limit: moe.swiglu_limit,
        };
        if let Some(sp) = multi_chunk {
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
        } else if moe.swiglu_limit > 0.0 {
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
        if weights.experts_down_bias.is_some() {
            self.barrier()?;
            self.record_optional_routed_expert_bias(
                weights.experts_down_bias.as_ref(),
                expert_indices,
                &scratch.expert_out,
                hidden,
                top_k,
                moe.num_experts,
            )?;
        }
        Ok(())
    }

    pub(super) fn can_fuse_combine_residual(&self, moe: &MoeBlock, weights: &MoeWeights) -> bool {
        self.params.taps.is_none()
            && weights.shared_expert_gate.is_none()
            && moe
                .paged_lora_bank
                .as_ref()
                .is_none_or(|b| b.expert_adapters.iter().all(|a| a.rank == 0))
            && self
                .cmd
                .device()
                .as_any()
                .downcast_ref::<flm_ops::CpuDevice>()
                .is_none()
    }

    pub(super) fn record_combine_epilogue_or_fallback(
        &mut self,
        (layer, layer_weights): (
            &crate::model::DecoderLayer,
            &crate::model::graph_weights::LayerWeights,
        ),
        (moe, weights): (&MoeBlock, &MoeWeights),
        io: &BlockIo<'_>,
        norm_scratch: &dyn Binding,
        expert_out: &dyn Binding,
        (indices, router_weights): (&dyn Binding, &dyn Binding),
    ) -> flm_common::Result<()> {
        if layer.post_feedforward_layernorm.is_none()
            && self.can_fuse_combine_residual(moe, weights)
        {
            return self.record_combine_residual(moe, expert_out, router_weights, io.out_y);
        }
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        self.record_combine_with_lora(
            moe,
            weights,
            io.in_x,
            expert_out,
            (indices, router_weights),
            io.out_y,
        )?;
        self.record_post_mlp_norm_and_residual(layer, layer_weights, io.out_y, norm_scratch, hidden)
    }
}
