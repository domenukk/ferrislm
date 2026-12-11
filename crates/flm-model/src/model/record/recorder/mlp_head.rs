//! MLP, router, LM head, argmax, and sample-reduce recording helpers for [`super::GraphRecorder`].

use gpu_compute::{Binding, TypedBuffer};

use super::{ERR_NOT_MOE_LAYER, ERR_NOT_MOE_WEIGHTS, GraphRecorder};
use crate::{
    model::{
        DecoderLayer, MlpModule, Model,
        graph_weights::{DenseWeights, DeviceQuantWeights, LayerWeights, MlpWeights},
        profile::{DecodeKernelCategory, TS_DENSE_END, TS_DENSE_START, TS_HEAD_END, TS_HEAD_START},
        record::{
            params::BlockIo,
            types::{
                HIDDEN_SIZE_DIMENSION, ScratchRegion, SwigluDownProjParams, dimension_overflow,
            },
        },
        tap::{STAGE_FINAL_NORM, STAGE_LOGITS, STAGE_ROUTER_TOPK},
    },
    modules::{ComputeResultExt, ProjDispatch, dense_mlp::DenseMlp, linear::QmvRecordBindings},
};

const ERR_MLP_DISAGREE: &str = "MLP module and device weights disagree";
const ERR_VOCAB_OVERFLOW: &str = "vocab_size overflow";
const DIM_INTERMEDIATE_SIZE: &str = "intermediate_size";
const MAX_FUSED_HEAD_OUT_FEATURES: usize = 8_192;
const MAX_SIGNED_I32_U64: u64 = 0x7FFF_FFFF;

impl GraphRecorder<'_, '_> {
    fn record_dense_two_pass_down(
        &mut self,
        dense: &DenseMlp,
        weights: &DenseWeights,
        (gate_buf, up_buf, out_y): (&dyn Binding, &dyn Binding, &dyn Binding),
        lora_bind: Option<&dyn Binding>,
        (in_feat, inter_feat, inter): (u32, u32, usize),
        mlp_plan: flm_ops::registry::MatmulPlan,
    ) -> flm_common::Result<()> {
        let act_buf = self.scratch.alloc(ScratchRegion::DenseAct, inter)?;
        if dense.swiglu_limit > 0.0 {
            let clamp_k =
                crate::modules::norm::get_or_compile_clamped_swiglu_kernel(self.cmd.device())?;
            flm_ops::kernels::norm_lowrank_gated::record_clamped_swiglu(
                self.cmd,
                clamp_k.as_ref(),
                &flm_ops::kernels::norm_lowrank_gated::ClampedSwigluBindings {
                    in_gate: gate_buf,
                    in_up: up_buf,
                    out_y: &act_buf,
                },
                inter,
                dense.swiglu_limit,
            )?;
        } else {
            let geglu_params = flm_ops::kernels::elementwise::SwigluParams {
                num_elements: inter_feat,
                mode: flm_ops::kernels::elementwise::SWIGLU_MODE_GEGLU_MUL,
            };
            self.dispatch_linear(
                self.params.kernels.swiglu.as_ref(),
                inter_feat,
                &[gate_buf, up_buf, &act_buf],
                bytemuck::bytes_of(&geglu_params),
            )?;
        }
        self.barrier()?;
        let down_site = [ProjDispatch {
            proj: weights.down.with_lora(weights.down_lora.as_ref()),
            lora: dense.down_lora.as_ref(),
            input: &act_buf,
            output: out_y,
            in_features: inter_feat,
            out_features: in_feat,
        }];
        let fused = crate::modules::dense_mlp::DenseMlpKernels::from(self.params.kernels)
            .fused_lora_kernels();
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

    pub(super) fn record_dense_affine8_down(
        &mut self,
        dense: &DenseMlp,
        weights: &DenseWeights,
        io: &BlockIo<'_>,
    ) -> flm_common::Result<()> {
        let inter = dense.intermediate_size;
        let in_feat = u32::try_from(dense.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let inter_feat =
            u32::try_from(inter).map_err(|e| dimension_overflow(DIM_INTERMEDIATE_SIZE, e))?;
        let gate_buf = self.scratch.alloc(ScratchRegion::DenseGate, inter)?;
        let up_buf = self.scratch.alloc(ScratchRegion::DenseUp, inter)?;
        let max_rank = [
            dense.gate_lora.as_ref().map(|d| d.rank),
            dense.up_lora.as_ref().map(|d| d.rank),
            dense.down_lora.as_ref().map(|d| d.rank),
        ]
        .into_iter()
        .flatten()
        .fold(crate::constants::LORA_RANK, usize::max);
        let lora_scratch = self.alloc_lora_scratch_with_rank(dense.has_active_lora(), max_rank)?;
        let lora_bind = lora_scratch.as_ref().map(|s| -> &dyn Binding { s });
        let mlp_plan = self.params.kernels.cached_or_resolve_plan(
            None,
            flm_ops::registry::MatmulProjectionKind::Mlp,
            1,
            flm_common::WeightScheme::Affine8 {
                group: dense.gate_proj.group_size,
            },
        );
        let fused = crate::modules::dense_mlp::DenseMlpKernels::from(self.params.kernels)
            .fused_lora_kernels();
        let gu_sites = [
            ProjDispatch {
                proj: weights.gate.with_lora(weights.gate_lora.as_ref()),
                lora: dense.gate_lora.as_ref(),
                input: io.in_x,
                output: &gate_buf,
                in_features: in_feat,
                out_features: inter_feat,
            },
            ProjDispatch {
                proj: weights.up.with_lora(weights.up_lora.as_ref()),
                lora: dense.up_lora.as_ref(),
                input: io.in_x,
                output: &up_buf,
                in_features: in_feat,
                out_features: inter_feat,
            },
        ];
        {
            let cmd = &mut *self.cmd;
            flm_ops::registry::with_matmul_projection_scope(
                flm_ops::registry::MatmulProjectionKind::Mlp,
                mlp_plan,
                || {
                    ProjDispatch::record_fused_lora_proj_group_with_plan(
                        cmd, &fused, lora_bind, &gu_sites, mlp_plan,
                    )
                },
            )?;
        }
        let needs_two_pass =
            dense.use_geglu || (dense.swiglu_limit > 0.0 && weights.down.kquant_scheme().is_some());
        if needs_two_pass {
            return self.record_dense_two_pass_down(
                dense,
                weights,
                (&gate_buf, &up_buf, io.out_y),
                lora_bind,
                (in_feat, inter_feat, inter),
                mlp_plan,
            );
        }
        let down_proj = crate::modules::QuantProjBindings::from(&weights.down);
        let down_params = SwigluDownProjParams {
            out_features: in_feat,
            in_features: inter_feat,
            num_experts: flm_ops::kernels::qgemm::SINGLE_MATRIX_STACK_COUNT,
            slot_stride_words: 0,
            proj_w_offset_words: 0,
            proj_s_offset_bytes: 0,
            proj_b_offset_bytes: 0,
            window_base_slot: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_BASE_SLOT,
            window_slot_count: flm_ops::kernels::qgemm::FLAT_LAYOUT_WINDOW_SLOT_COUNT,
            overflow_slot_idx: flm_ops::kernels::qgemm::SINGLE_MATRIX_STACK_COUNT,
            swiglu_limit: dense.swiglu_limit,
            reserved_align: 0,
        };
        let packed_ok = !dense.use_geglu
            && crate::modules::dense_down_fused::try_record_swiglu_down_packed_with_clamp(
                self.cmd,
                crate::modules::dense_down_fused::SwigluDownPackedDispatch {
                    dtype: self.params.kernels.dtype,
                    gate: &gate_buf,
                    up: &up_buf,
                    out_y: io.out_y,
                    fire_counter: self.params.weights.zero_index(),
                    down_quant: down_proj,
                    out_features: in_feat,
                    in_features: inter_feat,
                    accumulate: false,
                    clip_alpha: None,
                    emit_barrier: true,
                },
                false,
                dense.swiglu_limit,
            )?;
        if !packed_ok {
            let is_cpu =
                crate::modules::linear::is_cpu_reference_device(self.cmd.device().as_ref());
            let ops = down_proj.swiglu_down_proj_operands_for_device(
                is_cpu,
                &gate_buf,
                &up_buf,
                self.params.weights.zero_index(),
                io.out_y,
            );
            self.dispatch_rows(
                self.params.kernels.swiglu_down_proj.as_ref(),
                in_feat,
                1,
                ops.as_slice(),
                bytemuck::bytes_of(&down_params),
            )?;
            self.barrier()?;
        }
        if dense.down_lora.is_some() {
            let act_buf = self.scratch.alloc(ScratchRegion::DenseAct, inter)?;
            if dense.swiglu_limit > 0.0 {
                let clamp_k =
                    crate::modules::norm::get_or_compile_clamped_swiglu_kernel(self.cmd.device())?;
                flm_ops::kernels::norm_lowrank_gated::record_clamped_swiglu(
                    self.cmd,
                    clamp_k.as_ref(),
                    &flm_ops::kernels::norm_lowrank_gated::ClampedSwigluBindings {
                        in_gate: &gate_buf,
                        in_up: &up_buf,
                        out_y: &act_buf,
                    },
                    inter,
                    dense.swiglu_limit,
                )?;
            } else {
                let silu_params = flm_ops::kernels::elementwise::SwigluParams {
                    num_elements: inter_feat,
                    mode: flm_ops::kernels::elementwise::SWIGLU_MODE_SILU_MUL,
                };
                self.dispatch_linear(
                    self.params.kernels.swiglu.as_ref(),
                    inter_feat,
                    &[&gate_buf, &up_buf, &act_buf],
                    bytemuck::bytes_of(&silu_params),
                )?;
            }
            self.barrier()?;
            let down_lora_dispatch = ProjDispatch {
                proj: weights.down.with_lora(weights.down_lora.as_ref()),
                lora: dense.down_lora.as_ref(),
                input: &act_buf,
                output: io.out_y,
                in_features: inter_feat,
                out_features: in_feat,
            };
            down_lora_dispatch.record_lora(
                self.cmd,
                fused.gemv_lora_a,
                fused.gemv_lora_b_add,
                lora_bind,
            )?;
            self.barrier()?;
        }
        Ok(())
    }

    pub(in crate::model::record) fn record_timed_mlp(
        &mut self,
        layer: &DecoderLayer,
        weights: &MlpWeights,
        io: &BlockIo<'_>,
    ) -> flm_common::Result<bool> {
        self.record_timed_mlp_with_norm(layer, weights, io, None, false)
    }

    pub(in crate::model::record) fn record_timed_mlp_with_norm(
        &mut self,
        layer: &DecoderLayer,
        weights: &MlpWeights,
        io: &BlockIo<'_>,
        norm_prologue: Option<(&dyn Binding, f32)>,
        accumulate_out: bool,
    ) -> flm_common::Result<bool> {
        match (&layer.mlp, weights) {
            (MlpModule::Dense(dense), MlpWeights::Dense(w)) => {
                let t0 = if self.params.profiler.is_some() {
                    Some(self.cmd.timestamp(TS_DENSE_START).compute()?)
                } else {
                    None
                };
                let fused_clip = if !dense.use_geglu
                    && norm_prologue.is_none()
                    && !accumulate_out
                    && w.down.is_affine8()
                {
                    self.record_dense_affine8_down(dense, w, io)?;
                    false
                } else {
                    self.record_dense_with_norm(dense, w, io, norm_prologue, accumulate_out)?
                };
                if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
                    let t1 = self.cmd.timestamp(TS_DENSE_END).compute()?;
                    profiler.record_span(DecodeKernelCategory::Dense, start, t1);
                }
                Ok(fused_clip)
            }
            (MlpModule::Moe(moe), MlpWeights::Moe(w)) => {
                if norm_prologue.is_none()
                    && !accumulate_out
                    && layer.post_feedforward_layernorm.is_none()
                    && self.params.weights.residual_multiplier().is_none()
                {
                    return self.record_moe_with_epilogue(moe, w, io, layer.layer_idx);
                }
                self.record_mlp(layer, weights, io)?;
                Ok(false)
            }
            _ => Err(flm_common::Error::Config(format!(
                "layer {}: {ERR_MLP_DISAGREE}",
                layer.layer_idx.get()
            ))),
        }
    }

    pub(in crate::model::record) fn record_mlp(
        &mut self,
        layer: &DecoderLayer,
        weights: &MlpWeights,
        io: &BlockIo<'_>,
    ) -> flm_common::Result<()> {
        match (&layer.mlp, weights) {
            (MlpModule::Dense(dense), MlpWeights::Dense(w)) => {
                if !dense.use_geglu && w.down.is_affine8() {
                    self.record_dense_affine8_down(dense, w, io)
                } else {
                    self.record_dense(dense, w, io)
                }
            }
            (MlpModule::Moe(moe), MlpWeights::Moe(w)) => {
                self.record_moe(moe, w, io, layer.layer_idx)
            }
            _ => Err(flm_common::Error::Config(format!(
                "layer {}: {ERR_MLP_DISAGREE}",
                layer.layer_idx.get()
            ))),
        }
    }

    /// Records the `MoE` router (gate projection + top-k) of `layer` for the token whose
    /// post-attention activations are in `m_in`, writing `(indices, weights)` to `router_out`.
    pub(in crate::model::record) fn record_token_router(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        m_in: &dyn Binding,
        (indices_out, router_weights_out): (&dyn Binding, &dyn Binding),
    ) -> flm_common::Result<()> {
        let MlpModule::Moe(moe) = &layer.mlp else {
            return Err(flm_common::Error::Config(format!(
                "layer {} {ERR_NOT_MOE_LAYER}",
                layer.layer_idx.get()
            )));
        };
        let MlpWeights::Moe(moe_weights) = &weights.mlp else {
            return Err(flm_common::Error::Config(format!(
                "weights for layer {} {ERR_NOT_MOE_WEIGHTS}",
                layer.layer_idx.get()
            )));
        };
        self.record_router(
            moe,
            moe_weights,
            crate::model::record::moe::RouterBindings {
                in_x: m_in,
                indices: indices_out,
                router_weights: router_weights_out,
            },
            0,
            true,
        )?;
        self.tap(
            Some(layer.layer_idx),
            STAGE_ROUTER_TOPK,
            indices_out,
            moe.top_k,
        )
    }

    /// Final `RMSNorm` followed by the LM head (Trap T11: the last position only).
    pub(in crate::model::record) fn record_head(
        &mut self,
        model: &Model,
    ) -> flm_common::Result<()> {
        self.record_head_with_pending_residual(model, None)
    }

    fn record_final_logit_softcap_if_enabled(&mut self, model: &Model) -> flm_common::Result<()> {
        if let Some(logit_scale) = model
            .logit_scale()
            .or_else(|| self.params.weights.logit_scale())
        {
            self.barrier()?;
            flm_ops::kernels::elementwise::record_scale_inplace_f32(
                self.cmd,
                self.params.out_logits,
                model.config.vocab_size,
                logit_scale,
            )?;
            self.barrier()?;
        }
        let valid_cap = |c: &f32| c.is_finite() && *c > 0.0;
        let softcap_opt = model
            .effective_final_logit_softcap()
            .or_else(|| {
                self.params
                    .weights
                    .final_logit_softcapping()
                    .filter(valid_cap)
            })
            .or_else(|| {
                self.params
                    .weights
                    .gemma4()
                    .and_then(|gw| gw.final_logit_softcap)
                    .filter(valid_cap)
            });
        if let Some(softcap) = softcap_opt {
            self.barrier()?;
            flm_ops::kernels::elementwise::record_tanh_softcap_inplace_f32(
                self.cmd,
                self.params.out_logits,
                model.config.vocab_size,
                softcap,
            )?;
            self.barrier()?;
        }
        Ok(())
    }

    fn record_fused_head_norm(
        &mut self,
        model: &Model,
        head: &DeviceQuantWeights,
    ) -> flm_common::Result<()> {
        let t0 = if self.params.profiler.is_some() {
            Some(self.cmd.timestamp(TS_HEAD_START).compute()?)
        } else {
            None
        };
        let head_plan = self.params.kernels.cached_or_resolve_plan(
            None,
            flm_ops::registry::MatmulProjectionKind::LmHead,
            1,
            flm_common::WeightScheme::Affine4 {
                group: model.lm_head.group_size,
            },
        );
        let out_feat = u32::try_from(model.lm_head.out_features)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_VOCAB_OVERFLOW}: {e}")))?;
        let in_feat = u32::try_from(model.lm_head.in_features)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let proj = ProjDispatch {
            proj: crate::modules::ProjBindings::base(head.into()),
            lora: None,
            input: self.params.h_buf,
            output: self.params.out_logits,
            in_features: in_feat,
            out_features: out_feat,
        };
        let rmsnorm_qmv = self.params.kernels.rmsnorm_qmv.as_ref();
        let norm_w = self.params.weights.final_norm();
        let eps = model.norm.eps;
        let cmd = &mut *self.cmd;
        flm_ops::registry::with_matmul_projection_scope(
            flm_ops::registry::MatmulProjectionKind::LmHead,
            head_plan,
            || proj.record_rmsnorm_qmv(cmd, rmsnorm_qmv, norm_w, eps),
        )?;
        self.record_final_logit_softcap_if_enabled(model)?;
        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self.cmd.timestamp(TS_HEAD_END).compute()?;
            profiler.record_span(DecodeKernelCategory::Head, start, t1);
        }
        if let Some(out_token) = self.params.out_token_id {
            self.record_argmax(model, out_token)?;
        }
        Ok(())
    }

    pub(in crate::model::record) fn record_head_with_pending_residual(
        &mut self,
        model: &Model,
        pending_residual: Option<&TypedBuffer<u32>>,
    ) -> flm_common::Result<()> {
        self.barrier()?;
        self.scratch.reset();
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let head: &DeviceQuantWeights = self.params.weights.lm_head();
        let head_device_lora = self.params.weights.lm_head_lora();
        if model.lm_head_lora.is_some() != head_device_lora.is_some() {
            return Err(flm_common::Error::Config(
                "lm_head LoRA mismatch between Model::lm_head_lora and GraphWeights::lm_head_lora"
                    .to_owned(),
            ));
        }
        let can_fuse_head_norm = pending_residual.is_none()
            && self.params.taps.is_none()
            && !model.norm.has_lowrank_gate()
            && self.params.weights.final_norm_gate().is_none()
            && model.lm_head_lora.is_none()
            && head_device_lora.is_none()
            && !head.is_non_affine4()
            && model.lm_head.out_features <= MAX_FUSED_HEAD_OUT_FEATURES
            && model.lm_head.group_size == flm_ops::kernels::qgemm::QUANT_GROUP_SIZE
            && model
                .lm_head
                .in_features
                .is_multiple_of(flm_ops::kernels::qgemm::QUANT_GROUP_SIZE)
            && u64::try_from(model.lm_head.out_features).is_ok_and(|r| r <= MAX_SIGNED_I32_U64)
            && head.w_q.size_bytes() <= self.cmd.device().caps().max_storage_buffer_range;

        if can_fuse_head_norm {
            return self.record_fused_head_norm(model, head);
        }

        let final_normed = self.scratch.alloc(ScratchRegion::FinalNormed, hidden)?;
        if let Some(prev_delta) = pending_residual {
            if model.norm.has_lowrank_gate()
                || self.params.weights.final_norm_gate().is_some()
                || self.params.taps.is_some()
            {
                self.record_residual_add(prev_delta)?;
                self.barrier()?;
                model.norm.record_maybe_gated(
                    self.cmd,
                    self.params.kernels.rmsnorm.as_ref(),
                    self.params.h_buf,
                    self.params.weights.final_norm(),
                    self.params.weights.final_norm_gate(),
                    &final_normed,
                )?;
            } else {
                model.norm.record_fused_add_rms_norm(
                    self.cmd,
                    self.params.kernels.fused_add_rms_norm.as_ref(),
                    self.params.h_buf,
                    prev_delta,
                    self.params.weights.final_norm(),
                    &final_normed,
                )?;
            }
        } else {
            model.norm.record_maybe_gated(
                self.cmd,
                self.params.kernels.rmsnorm.as_ref(),
                self.params.h_buf,
                self.params.weights.final_norm(),
                self.params.weights.final_norm_gate(),
                &final_normed,
            )?;
        }
        self.tap(None, STAGE_FINAL_NORM, &final_normed, hidden)?;
        self.barrier()?;

        let t0 = if self.params.profiler.is_some() {
            Some(self.cmd.timestamp(TS_HEAD_START).compute()?)
        } else {
            None
        };

        let bindings = QmvRecordBindings {
            in_x: &final_normed,
            proj: head.into(),
            out_y: self.params.out_logits,
        };
        let head_scheme = match head.affine8_group_size() {
            Some(gs) => flm_common::WeightScheme::Affine8 { group: gs },
            None => flm_common::WeightScheme::Affine4 {
                group: model.lm_head.group_size,
            },
        };
        let head_plan = self.params.kernels.cached_or_resolve_plan(
            None,
            flm_ops::registry::MatmulProjectionKind::LmHead,
            1,
            head_scheme,
        );
        model.lm_head.record_with_plan(
            self.cmd,
            self.params.kernels.qmv_4bit.as_ref(),
            &bindings,
            head_plan,
        )?;
        if let Some(ref head_lora) = model.lm_head_lora {
            self.barrier()?;
            let lora_scratch = self.alloc_lora_scratch_with_rank(true, head_lora.rank)?;
            let lora_bind = lora_scratch.as_ref().map(|s| -> &dyn Binding { s });
            let out_feat = u32::try_from(model.lm_head.out_features).map_err(|e| {
                flm_common::Error::InvalidShape(format!("{ERR_VOCAB_OVERFLOW}: {e}"))
            })?;
            let in_feat = u32::try_from(model.lm_head.in_features)
                .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
            let head_lora_dispatch = ProjDispatch {
                proj: head.with_lora(head_device_lora),
                lora: Some(head_lora),
                input: &final_normed,
                output: self.params.out_logits,
                in_features: in_feat,
                out_features: out_feat,
            };
            head_lora_dispatch.record_lora(
                self.cmd,
                self.params.kernels.gemv_lora_a.as_ref(),
                self.params.kernels.gemv_lora_b_add.as_ref(),
                lora_bind,
            )?;
        }
        self.record_final_logit_softcap_if_enabled(model)?;
        self.tap(
            None,
            STAGE_LOGITS,
            self.params.out_logits,
            model.config.vocab_size,
        )?;
        if model.effective_final_logit_softcap().is_none()
            && self.params.weights.final_logit_softcapping().is_none()
            && self
                .params
                .weights
                .gemma4()
                .and_then(|gw| gw.final_logit_softcap)
                .is_none()
        {
            self.barrier()?;
        }

        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self.cmd.timestamp(TS_HEAD_END).compute()?;
            profiler.record_span(DecodeKernelCategory::Head, start, t1);
        }

        if let Some(out_token) = self.params.out_token_id {
            self.record_argmax(model, out_token)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(feature = "vulkan")]
#[cfg(not(target_arch = "wasm32"))]
mod tests {
    use std::{
        any::Any,
        collections::HashMap,
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use gpu_compute::{
        BackendKind, BufferDesc, BufferRef, CommandRecorder, CommandStream, ComputeDevice,
        ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, Dispatch, KernelSpec, ReadbackTicket,
        Stage, Submission, TypedBuffer,
        vulkan::{Context, Error as VkError},
    };

    use crate::{
        model::{
            AttentionModule, ForwardParams, GraphWeights, MlpModule, Model, ScratchRegionPool,
        },
        modules::lora::LoraDelta,
    };

    const ENV_FLM_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
    const ENV_TRUTHY_ONE: &str = "1";
    const TINY_MODEL_SUBDIR: &str = "models/flm-tiny";
    const LORA_TARGET_Q: &str = "model.layers.0.self_attn.q_proj";
    const LORA_TARGET_GATE: &str = "model.layers.0.mlp.gate_proj";
    const LORA_TARGET_DOWN: &str = "model.layers.0.mlp.down_proj";
    const LORA_TARGET_HEAD: &str = "lm_head";
    const TEST_RANK: usize = 4;
    const TEST_TOKEN: u32 = 17;
    const TEST_MAX_SEQ_LEN: usize = 16;
    const MIN_PLACEHOLDER_ARENA_WORDS: usize = 64;
    const Q_SCALE: f32 = 1.5;
    const MLP_SCALE: f32 = 1.25;
    const HEAD_SCALE: f32 = 2.0;
    const MAX_LOGIT_DIFF: f32 = 5e-3;
    const MIN_LORA_DELTA: f32 = 1e-2;
    const GATE_R_ARENA_WORDS: usize = 65_536;

    /// Wraps a live Vulkan [`Context`] with `supports_aliased_storage_bindings = false` and
    /// rejects any dispatch that binds two distinct sub-ranges of the same [`BufferId`] (matching
    /// `MoltenVK` / Metal storage-buffer aliasing enforcement, `L184.C`).
    #[derive(Debug)]
    struct NonAliasingVulkanDevice {
        inner: Arc<dyn ComputeDevice>,
        caps: DeviceCaps,
        dispatches_verified: Arc<AtomicUsize>,
    }

    impl NonAliasingVulkanDevice {
        fn wrap(ctx: Context, supports_aliased: bool) -> Arc<Self> {
            let mut caps = ctx.caps().clone();
            caps.supports_aliased_storage_bindings = supports_aliased;
            Arc::new(Self {
                inner: Arc::new(ctx),
                caps,
                dispatches_verified: Arc::new(AtomicUsize::new(0)),
            })
        }
    }

    #[derive(Debug)]
    struct NonAliasingRecorder {
        inner: Box<dyn CommandRecorder>,
        dispatches_verified: Arc<AtomicUsize>,
    }

    impl CommandRecorder for NonAliasingRecorder {
        fn dispatch(
            &mut self,
            kernel: &dyn ComputeKernel,
            grid: Dispatch,
            bindings: &[BufferRef<'_>],
            params: &[u8],
        ) -> Result<(), DeviceError> {
            let reflected = kernel.bindings();
            let mut seen: HashMap<usize, (u64, u64, bool)> = HashMap::with_capacity(bindings.len());
            for (slot, binding) in bindings.iter().enumerate() {
                let addr = core::ptr::from_ref(binding.buffer).addr();
                let is_write = reflected.get(slot).is_none_or(|info| info.is_write);
                // Metal and WebGPU allow multiple read-only slices of one buffer, and reject any
                // dispatch where a buffer bound `read_write` aliases another slot on the same buffer.
                if let Some(&(prev_off, prev_len, prev_write)) = seen.get(&addr)
                    && (prev_write || is_write)
                {
                    return Err(DeviceError::Backend {
                        message: format!(
                            "slot {slot}: kernel {} bound read/write aliased buffer {addr:#x} (prev=({prev_off}, {prev_len}, write={prev_write}), cur=({}, {}, write={is_write})) on MoltenVK path",
                            kernel.id().as_str(),
                            binding.offset_bytes,
                            binding.len_bytes,
                        ),
                    });
                }
                if let Some(entry) = seen.get_mut(&addr) {
                    entry.2 |= is_write;
                } else {
                    seen.insert(addr, (binding.offset_bytes, binding.len_bytes, is_write));
                }
            }
            self.dispatches_verified.fetch_add(1, Ordering::Relaxed);
            self.inner.dispatch(kernel, grid, bindings, params)
        }

        fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
            self.inner.barrier(src, dst)
        }

        fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
            self.inner.copy(src, dst)
        }

        fn timestamp(&mut self, label: &str) -> Result<u32, DeviceError> {
            self.inner.timestamp(label)
        }

        fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
            self.inner.submit()
        }
    }

    impl ComputeDevice for NonAliasingVulkanDevice {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn backend_kind(&self) -> BackendKind {
            BackendKind::Vulkan
        }

        fn name(&self) -> &str {
            self.inner.name()
        }

        fn caps(&self) -> &DeviceCaps {
            &self.caps
        }

        fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
            self.inner.alloc(desc)
        }

        fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
            self.inner.compile(spec)
        }

        fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
            Ok(Box::new(NonAliasingRecorder {
                inner: self.inner.recorder()?,
                dispatches_verified: Arc::clone(&self.dispatches_verified),
            }))
        }

        fn enqueue_read(
            &self,
            buffer: &dyn DeviceBuffer,
            offset: usize,
            len: usize,
        ) -> Result<ReadbackTicket, DeviceError> {
            self.inner.enqueue_read(buffer, offset, len)
        }

        fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
            self.inner.poll_read(ticket)
        }

        fn wait_read(&self, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
            self.inner.wait_read(ticket)
        }
    }

    fn bind_test_loras(model: &mut Model) {
        let d = model.config.hidden_size;
        let v = model.config.vocab_size;
        let q_a: Vec<f32> = (0..(TEST_RANK * d))
            .map(|i| if i % 2 == 0 { 0.3 } else { -0.25 })
            .collect();
        if let AttentionModule::Gqa(ref mut gqa) = model.layers[0].attention {
            let q_out = gqa.q_proj.out_features;
            let q_b: Vec<f32> = (0..(q_out * TEST_RANK))
                .map(|i| if i % 3 == 0 { 0.4 } else { -0.2 })
                .collect();
            gqa.q_lora = Some(
                LoraDelta::new_with_scale(LORA_TARGET_Q, d, q_out, Q_SCALE, q_a, q_b)
                    .expect("construct q_lora"),
            );
        }
        if let MlpModule::Dense(ref mut dense) = model.layers[0].mlp {
            let inter = dense.intermediate_size;
            let gate_a: Vec<f32> = (0..(TEST_RANK * d))
                .map(|i| if i % 2 == 0 { 0.2 } else { -0.15 })
                .collect();
            let gate_b: Vec<f32> = (0..(inter * TEST_RANK))
                .map(|i| if i % 5 == 0 { 0.25 } else { -0.1 })
                .collect();
            dense.gate_lora = Some(
                LoraDelta::new_with_scale(LORA_TARGET_GATE, d, inter, MLP_SCALE, gate_a, gate_b)
                    .expect("construct gate_lora"),
            );
            let down_a: Vec<f32> = (0..(TEST_RANK * inter))
                .map(|i| if i % 3 == 0 { 0.15 } else { -0.1 })
                .collect();
            let down_b: Vec<f32> = (0..(d * TEST_RANK))
                .map(|i| if i % 2 == 0 { 0.3 } else { -0.2 })
                .collect();
            dense.down_lora = Some(
                LoraDelta::new_with_scale(LORA_TARGET_DOWN, inter, d, MLP_SCALE, down_a, down_b)
                    .expect("construct down_lora"),
            );
        }
        let h_a: Vec<f32> = (0..(TEST_RANK * d))
            .map(|i| if i % 2 == 0 { 0.35 } else { 0.25 })
            .collect();
        let mut h_b = vec![0.0_f32; v * TEST_RANK];
        for (slot, delta) in [(42_usize, 0.8_f32), (43, -0.8), (44, 0.5), (45, -0.5)] {
            if slot < v {
                h_b[slot * TEST_RANK] = delta;
            }
        }
        model.lm_head_lora = Some(
            LoraDelta::new_with_scale(LORA_TARGET_HEAD, d, v, HEAD_SCALE, h_a, h_b)
                .expect("construct lm_head_lora"),
        );
    }

    #[test]
    fn test_l184c_non_aliased_vulkan_lm_head_lora_and_pending_residual_parity() {
        let required = std::env::var(ENV_FLM_REQUIRE_GPU).is_ok_and(|v| v == ENV_TRUTHY_ONE);
        let vk_ctx = match Context::new() {
            Ok(ctx) => ctx,
            Err(VkError::LoaderUnavailable(_) | VkError::NoDevice) if !required => return,
            Err(err) => panic!("failed to open Vulkan Context (FLM_REQUIRE_GPU={required}): {err}"),
        };
        let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .join(TINY_MODEL_SUBDIR);

        let wrapped = NonAliasingVulkanDevice::wrap(vk_ctx.clone(), false);
        let wrapped_clone = Arc::clone(&wrapped);
        let gpu_dev: Arc<dyn ComputeDevice> = wrapped_clone;
        let bug_sim_dev: Arc<dyn ComputeDevice> = NonAliasingVulkanDevice::wrap(vk_ctx, true);
        let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());

        let gpu_base = Model::from_dir_base(Arc::clone(&gpu_dev), &model_dir)
            .expect("load non-aliasing GPU base model");
        let mut gpu_bound = gpu_base.rebind_context(Arc::clone(&gpu_dev));
        let cpu_base =
            Model::from_dir_base(Arc::clone(&cpu_dev), &model_dir).expect("load CPU base model");
        let mut cpu_bound = cpu_base.rebind_context(cpu_dev);
        bind_test_loras(&mut gpu_bound);
        bind_test_loras(&mut cpu_bound);

        let d = gpu_bound.config.hidden_size;
        let v = gpu_bound.config.vocab_size;

        let base_weights = GraphWeights::upload(&gpu_base).expect("upload base weights");
        let bound_weights = GraphWeights::upload_lora_overlay(&base_weights, &gpu_bound)
            .expect("upload LoRA overlay weights");
        assert!(
            Arc::ptr_eq(&base_weights.lm_head().w_q, &bound_weights.lm_head().w_q),
            "overlay must zero-copy share immutable base lm_head.w_q on non-aliasing device"
        );

        let kernels =
            flm_ops::registry::KernelRegistry::new(Arc::clone(&gpu_dev)).expect("kernel registry");
        let mut embedded = vec![0.0_f32; d];
        gpu_bound
            .word_embeddings
            .dequant_row(TEST_TOKEN as usize, &mut embedded);

        let h_buf =
            TypedBuffer::<f32>::storage_from(gpu_dev.as_ref(), &embedded).expect("allocate h_buf");
        let placeholder_arena =
            TypedBuffer::<u32>::storage(gpu_dev.as_ref(), MIN_PLACEHOLDER_ARENA_WORDS)
                .expect("allocate placeholder arena");
        let region_pool = ScratchRegionPool::new();
        let out_logits_buf =
            TypedBuffer::<f32>::storage(gpu_dev.as_ref(), v).expect("allocate out_logits");
        let mut gpu_state = gpu_bound.create_state();
        gpu_state
            .allocate_device(gpu_dev.as_ref(), TEST_MAX_SEQ_LEN)
            .expect("allocate GPU KV state");

        // 1. Full `record_forward` with `hidden_clip: None` drives `record_layer_pipelined` ->
        //    `record_head_with_pending_residual(Some(pending_residual))` + `lm_head_lora`.
        let params = ForwardParams {
            region_pool: Some(&region_pool),
            kernels: &kernels,
            weights: &bound_weights,
            state: &gpu_state,
            h_buf: &h_buf,
            arena: &placeholder_arena,
            out_logits: &out_logits_buf,
            hidden_clip: None,
            clip_counter_buf: None,
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd =
            CommandStream::recording(Arc::clone(&gpu_dev)).expect("create forward command stream");
        gpu_bound
            .record_forward(&mut cmd, &params)
            .expect("record non-aliased forward with pending residual and lm_head_lora");
        cmd.submit_and_wait().expect("submit non-aliased forward");
        let mut gpu_logits = vec![0.0_f32; v];
        out_logits_buf
            .read_into(&mut gpu_logits)
            .expect("read forward GPU logits");
        assert!(wrapped.dispatches_verified.load(Ordering::Relaxed) > 0);

        let mut cpu_base_logits = vec![0.0_f32; v];
        let mut cpu_bound_logits = vec![0.0_f32; v];
        flm_quant::q8_act::with_exact_f32_activations(|| {
            let mut base_st = cpu_base.create_state();
            cpu_base
                .forward_batch(&[TEST_TOKEN], &mut base_st, Some(&mut cpu_base_logits))
                .expect("CPU base forward");
            let mut bound_st = cpu_bound.create_state();
            cpu_bound
                .forward_batch(&[TEST_TOKEN], &mut bound_st, Some(&mut cpu_bound_logits))
                .expect("CPU bound forward");
        });

        let lora_shift = cpu_bound_logits
            .iter()
            .zip(&cpu_base_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            lora_shift > MIN_LORA_DELTA,
            "LoRA adapter must measurably shift logits (max_shift={lora_shift})"
        );
        let forward_diff = gpu_logits
            .iter()
            .zip(&cpu_bound_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            forward_diff < MAX_LOGIT_DIFF,
            "non-aliased Vulkan record_forward + lm_head_lora parity failed on {}: max_diff={forward_diff}",
            gpu_dev.name()
        );

        // 2. Standalone `record_head` (prefill tail path, `pending_residual: None`) with active
        //    `lm_head_lora` must also avoid aliasing and match `Model::project_final_head`.
        let head_out_buf =
            TypedBuffer::<f32>::storage(gpu_dev.as_ref(), v).expect("allocate head_out_buf");
        let head_params = ForwardParams {
            out_logits: &head_out_buf,
            ..params
        };
        let mut head_cmd =
            CommandStream::recording(Arc::clone(&gpu_dev)).expect("create head command stream");
        gpu_bound
            .record_head(&mut head_cmd, &head_params)
            .expect("record standalone head with lm_head_lora");
        head_cmd.submit_and_wait().expect("submit standalone head");
        let mut gpu_head_logits = vec![0.0_f32; v];
        head_out_buf
            .read_into(&mut gpu_head_logits)
            .expect("read standalone head logits");
        let head_diff = gpu_head_logits
            .iter()
            .zip(&cpu_bound_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            head_diff < MAX_LOGIT_DIFF,
            "non-aliased Vulkan record_head + lm_head_lora parity failed on {}: max_diff={head_diff}",
            gpu_dev.name()
        );

        // 3. Gate R: with `supports_aliased_storage_bindings == true` under the Metal rule,
        //    `record_head` sub-allocates `FinalNormed` (read) and `LoraIntermediate` (read_write)
        //    from one shared `arena` and is rejected by `NonAliasingRecorder`.
        let shared_arena = TypedBuffer::<u32>::storage(bug_sim_dev.as_ref(), GATE_R_ARENA_WORDS)
            .expect("allocate Gate R shared arena");
        let bug_model = gpu_bound.rebind_context(Arc::clone(&bug_sim_dev));
        let bug_params = ForwardParams {
            arena: &shared_arena,
            ..head_params
        };
        let mut bug_cmd =
            CommandStream::recording(bug_sim_dev).expect("create Gate R command stream");
        let bug_err = bug_model
            .record_head(&mut bug_cmd, &bug_params)
            .expect_err("aliased shared-arena lm_head_lora must fail Metal aliasing guard");
        assert!(
            bug_err.to_string().contains("gemv_lora_a"),
            "expected gemv_lora_a read/write aliasing failure, got: {bug_err}"
        );
    }
}
