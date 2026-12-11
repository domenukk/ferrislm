//! Clamped `SwiGLU` (`GigaChat4`, `swiglu_limit > 0.0`) GPU recording helpers for shared and routed
//! `MoE` experts (`L201`).

use flm_ops::kernels::norm_lowrank_gated::{
    ClampGateUpBindings, ClampedSwigluBindings, record_clamp_gate_up, record_clamped_swiglu,
};
use gpu_compute::Binding;

use super::{
    super::{
        params::SlotPoolBinding,
        recorder::GraphRecorder,
        types::{
            EXPERT_INTERMEDIATE_DIMENSION, ScratchRegion, TOP_K_DIMENSION, dimension_overflow,
        },
    },
    RoutedDownProjDispatch,
};
use crate::{
    model::graph_weights::MoeWeights,
    modules::{
        ComputeResultExt, ProjDispatch,
        dense_mlp::DenseMlpKernels,
        moe::MoeBlock,
        norm::{get_or_compile_clamp_gate_up_kernel, get_or_compile_clamped_swiglu_kernel},
    },
};

impl GraphRecorder<'_, '_> {
    /// Records fused clamped-`SwiGLU` + shared-expert `down_proj` in a single pass across `Affine8`,
    /// `Affine4` (`swiglu_down_packed` / `mr16`), `AffineBits`, and `CpuDevice`, falling back to a
    /// two-pass `clamped_swiglu` + `qmv` only for `Kquant` weights (plus optional `LoRA` epilogue).
    pub(super) fn record_clamped_shared_down_proj(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        (gate_in, up_in, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
        inter_u32: u32,
        mlp_plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let inter = moe.shared_gate_proj.out_features;
        if weights.shared_down.kquant_scheme().is_none() {
            let shared_down: crate::modules::QuantProjBindings<'_> = (&weights.shared_down).into();
            let packed_ok =
                crate::modules::dense_down_fused::try_record_swiglu_down_packed_with_clamp(
                    self.cmd,
                    crate::modules::dense_down_fused::SwigluDownPackedDispatch {
                        dtype: self.params.kernels.dtype,
                        gate: gate_in,
                        up: up_in,
                        out_y,
                        fire_counter: self.params.weights.zero_index(),
                        down_quant: shared_down,
                        out_features: self.hidden_dim,
                        in_features: inter_u32,
                        accumulate: false,
                        clip_alpha: None,
                        emit_barrier: false,
                    },
                    false,
                    moe.swiglu_limit,
                )?;
            if !packed_ok {
                let down = flm_ops::registry::select_single_token_kernel_from_plan(
                    mlp_plan,
                    self.params.kernels.swiglu_down_proj.as_ref(),
                    flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
                    flm_ops::registry::MatmulProjectionKind::Mlp,
                )?;
                let mut down_params = crate::modules::moe::record::shared_expert_down_proj_params(
                    self.hidden_dim,
                    inter_u32,
                );
                down_params.swiglu_limit = moe.swiglu_limit;
                let is_cpu =
                    crate::modules::linear::is_cpu_reference_device(self.cmd.device().as_ref());
                let ops = shared_down.swiglu_down_proj_operands_for_device(
                    is_cpu,
                    gate_in,
                    up_in,
                    self.params.weights.zero_index(),
                    out_y,
                );
                self.dispatch_rows(
                    down,
                    self.hidden_dim,
                    1,
                    ops.as_slice(),
                    bytemuck::bytes_of(&down_params),
                )?;
            }
            if let Some(ref lora) = moe.shared_down_lora {
                self.barrier()?;
                let act_buf = self.scratch.alloc(ScratchRegion::DenseAct, inter)?;
                let clamp_k = get_or_compile_clamped_swiglu_kernel(self.cmd.device())?;
                record_clamped_swiglu(
                    self.cmd,
                    clamp_k.as_ref(),
                    &ClampedSwigluBindings {
                        in_gate: gate_in,
                        in_up: up_in,
                        out_y: &act_buf,
                    },
                    inter,
                    moe.swiglu_limit,
                )?;
                self.barrier()?;
                let lora_scratch = self.alloc_lora_scratch_with_rank(true, lora.rank)?;
                let lora_bind = lora_scratch.as_ref().map(|s| -> &dyn Binding { s });
                let fused = DenseMlpKernels::from(self.params.kernels).fused_lora_kernels();
                ProjDispatch {
                    proj: crate::modules::ProjBindings::base(shared_down),
                    lora: Some(lora),
                    input: &act_buf,
                    output: out_y,
                    in_features: inter_u32,
                    out_features: self.hidden_dim,
                }
                .record_lora(
                    self.cmd,
                    fused.gemv_lora_a,
                    fused.gemv_lora_b_add,
                    lora_bind,
                )?;
            }
            return Ok(());
        }

        let act_buf = self.scratch.alloc(ScratchRegion::DenseAct, inter)?;
        let clamp_k = get_or_compile_clamped_swiglu_kernel(self.cmd.device())?;
        record_clamped_swiglu(
            self.cmd,
            clamp_k.as_ref(),
            &ClampedSwigluBindings {
                in_gate: gate_in,
                in_up: up_in,
                out_y: &act_buf,
            },
            inter,
            moe.swiglu_limit,
        )?;
        self.barrier()?;
        let lora_rank = moe
            .shared_down_lora
            .as_ref()
            .map_or(crate::constants::LORA_RANK, |l| l.rank);
        let lora_scratch =
            self.alloc_lora_scratch_with_rank(moe.shared_down_lora.is_some(), lora_rank)?;
        let lora_bind = lora_scratch.as_ref().map(|s| -> &dyn Binding { s });
        let down_site = [ProjDispatch {
            proj: crate::modules::ProjBindings::base((&weights.shared_down).into()),
            lora: moe.shared_down_lora.as_ref(),
            input: &act_buf,
            output: out_y,
            in_features: inter_u32,
            out_features: self.hidden_dim,
        }];
        let fused = DenseMlpKernels::from(self.params.kernels).fused_lora_kernels();
        let cmd = &mut *self.cmd;
        flm_ops::registry::with_matmul_projection_scope(
            flm_ops::registry::MatmulProjectionKind::Mlp,
            mlp_plan,
            || {
                ProjDispatch::record_fused_lora_proj_group_with_plan(
                    cmd, &fused, lora_bind, &down_site, mlp_plan,
                )
            },
        )
    }

    /// Dispatches fused clamped-`SwiGLU` + routed multi-expert `down_proj` in a single compute pass
    /// across `Affine4` (`swiglu_down_proj_mr16` / `swiglu_down_proj`), `Affine8`, `AffineBits`, and
    /// `CpuDevice` with zero extra scratch or barrier, using `clamp_gate_up` only for `Kquant`.
    pub(in crate::model::record) fn record_clamped_routed_down_proj(
        &mut self,
        dispatch: &RoutedDownProjDispatch<'_>,
        weights: &MoeWeights,
        slot_pool: Option<SlotPoolBinding<'_>>,
        plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let slots =
            usize::try_from(dispatch.slots).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let inter = usize::try_from(dispatch.inter_u32)
            .map_err(|e| dimension_overflow(EXPERT_INTERMEDIATE_DIMENSION, e))?;
        if slots == 0 || inter == 0 {
            return Ok(());
        }
        if slot_pool.is_some() || weights.experts_down.kquant_scheme().is_none() {
            if let Some(sp) = slot_pool.filter(|p| !p.chunks.is_empty()) {
                for chunk in sp.chunks {
                    self.dispatch_routed_down_proj(
                        dispatch,
                        weights,
                        Some(sp.for_chunk(chunk)),
                        plan,
                    )?;
                }
                return Ok(());
            }
            return self.dispatch_routed_down_proj(dispatch, weights, slot_pool, plan);
        }

        let total_act = slots.saturating_mul(inter);
        let clamped_gate = self.scratch.alloc(ScratchRegion::DenseGate, total_act)?;
        let clamped_up = self.scratch.alloc(ScratchRegion::DenseUp, total_act)?;

        let clamp_k = get_or_compile_clamp_gate_up_kernel(self.cmd.device())?;
        record_clamp_gate_up(
            self.cmd,
            clamp_k.as_ref(),
            &ClampGateUpBindings {
                in_gate: dispatch.gate,
                in_up: dispatch.up,
                out_gate: &clamped_gate,
                out_up: &clamped_up,
            },
            total_act,
            dispatch.swiglu_limit,
        )?;
        self.barrier()?;

        let clamped_dispatch = RoutedDownProjDispatch {
            gate: &clamped_gate,
            up: &clamped_up,
            indices: dispatch.indices,
            expert_out: dispatch.expert_out,
            inter_u32: dispatch.inter_u32,
            slots: dispatch.slots,
            num_experts: dispatch.num_experts,
            swiglu_limit: 0.0,
        };
        self.dispatch_routed_down_proj(&clamped_dispatch, weights, None, plan)
    }

    pub(in crate::model::record) fn record_combine_residual(
        &mut self,
        moe: &MoeBlock,
        expert_out: &dyn Binding,
        router_weights: &dyn Binding,
        shared_out: &dyn Binding,
    ) -> flm_common::Result<()> {
        let t0 = if self.params.profiler.is_some() {
            Some(
                self.cmd
                    .timestamp(crate::model::profile::TS_COMBINE_START)
                    .compute()?,
            )
        } else {
            None
        };
        let top_k_u32 =
            u32::try_from(moe.top_k).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let params = flm_ops::kernels::MoeCombineResidualParams::decode(
            top_k_u32,
            self.hidden_dim,
            moe.shared_gate_proj.out_features > 0,
            self.params.hidden_clip,
        );
        let counter: &dyn Binding = match self.params.clip_counter_buf {
            Some(buf) => buf,
            None => self.params.weights.dummy_clip_counter(),
        };
        let combine_res =
            crate::modules::qmv_fast_sg16::get_or_compile_moe_combine_residual_kernel(
                self.cmd.device(),
                self.params.kernels.dtype,
            )?;
        let h_buf = self.params.h_buf;
        let hidden = self.hidden_dim;
        self.dispatch_linear(
            combine_res.as_ref(),
            hidden,
            &[expert_out, router_weights, shared_out, h_buf, counter],
            bytemuck::bytes_of(&params),
        )?;
        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            self.barrier()?;
            let t1 = self
                .cmd
                .timestamp(crate::model::profile::TS_COMBINE_END)
                .compute()?;
            profiler.record_span(
                crate::model::profile::DecodeKernelCategory::Combine,
                start,
                t1,
            );
        }
        Ok(())
    }

    pub(super) fn record_combine(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        in_x: &dyn Binding,
        expert_out: &dyn Binding,
        router_weights: &dyn Binding,
        out_y: &dyn Binding,
    ) -> flm_common::Result<()> {
        let t0 = if self.params.profiler.is_some() {
            Some(
                self.cmd
                    .timestamp(crate::model::profile::TS_COMBINE_START)
                    .compute()?,
            )
        } else {
            None
        };
        let combine_mode = if moe.shared_gate_proj.out_features == 0 {
            super::super::types::CombineMode::Overwrite
        } else {
            super::super::types::CombineMode::Accumulate
        };
        let shared_gate_binding: &dyn Binding = match weights.shared_expert_gate.as_ref() {
            Some(b) => b,
            None => &weights.router_gate,
        };
        let top_k_u32 =
            u32::try_from(moe.top_k).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let params = crate::modules::moe::record::moe_combine_params(
            top_k_u32,
            self.hidden_dim,
            combine_mode.as_u32() == 1,
            weights.shared_expert_gate.is_some(),
        );
        let combine = self.params.kernels.moe_combine.as_ref();
        let hidden = self.hidden_dim;
        self.dispatch_linear(
            combine,
            hidden,
            &[expert_out, router_weights, out_y, in_x, shared_gate_binding],
            bytemuck::bytes_of(&params),
        )?;
        self.barrier()?;

        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self
                .cmd
                .timestamp(crate::model::profile::TS_COMBINE_END)
                .compute()?;
            profiler.record_span(
                crate::model::profile::DecodeKernelCategory::Combine,
                start,
                t1,
            );
        }
        Ok(())
    }
}
