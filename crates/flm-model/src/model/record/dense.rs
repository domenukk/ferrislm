//! Dense MLP recording: scratch layout, fused `[gate; up]` dispatch, and down projection.

use gpu_compute::{Binding, Dispatch, TypedBuffer};

use super::{
    layer_scratch::LayerScratch,
    params::BlockIo,
    recorder::GraphRecorder,
    types::{HIDDEN_SIZE_DIMENSION, ScratchRegion, SwigluDownProjParams, dimension_overflow},
};
use crate::{
    model::{
        DecoderLayer,
        graph_weights::{DenseWeights, LayerWeights},
    },
    modules::{
        ComputeResultExt, ProjBindings,
        dense_mlp::{
            DenseMlp, DenseMlpKernels, DenseMlpProjBindings, DenseMlpRecordBindings,
            DenseMlpScratchBindings,
        },
    },
};

/// Arena slices the dense MLP writes: gate, up, optional unfused activation, and `LoRA` scratch.
struct DenseScratch {
    gate_up: Option<TypedBuffer<u32>>,
    gate: TypedBuffer<u32>,
    up: TypedBuffer<u32>,
    act: Option<TypedBuffer<u32>>,
    lora: Option<TypedBuffer<u32>>,
}

impl DenseScratch {
    fn alloc(
        recorder: &mut GraphRecorder<'_, '_>,
        dense: &DenseMlp,
        weights: &DenseWeights,
    ) -> flm_common::Result<Self> {
        let aliased =
            super::arena::device_supports_aliased_storage_bindings(recorder.scratch.device());
        let needs_distinct_act = dense.swiglu_limit > 0.0
            || (!aliased
                && (dense.use_geglu
                    || dense.down_lora.is_some()
                    || weights.down_lora.is_some()
                    || weights.down.kquant_scheme().is_some()));
        let inter = dense.intermediate_size;
        let can_fuse_gate_up = weights.gate_up.is_some()
            && dense.gate_lora.is_none()
            && dense.up_lora.is_none()
            && weights.gate_lora.is_none()
            && weights.up_lora.is_none()
            && dense.gate_proj.out_features == inter
            && dense.up_proj.out_features == inter
            && inter.is_multiple_of(recorder.scratch.align_words);
        let (gate_up, gate, up) = if can_fuse_gate_up {
            let concat = recorder
                .scratch
                .alloc(ScratchRegion::ConcatProjOut, inter.saturating_mul(2))?;
            let gate = concat.sub_view(0..inter).compute()?;
            let up = concat.sub_view(inter..inter.saturating_mul(2)).compute()?;
            (Some(concat), gate, up)
        } else {
            (
                None,
                recorder
                    .scratch
                    .alloc(ScratchRegion::DenseGate, dense.gate_proj.out_features)?,
                recorder
                    .scratch
                    .alloc(ScratchRegion::DenseUp, dense.up_proj.out_features)?,
            )
        };
        let max_dense_lora_rank = [
            dense.gate_lora.as_ref().map(|d| d.rank),
            dense.up_lora.as_ref().map(|d| d.rank),
            dense.down_lora.as_ref().map(|d| d.rank),
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(crate::constants::LORA_RANK);
        Ok(Self {
            gate_up,
            gate,
            up,
            act: if needs_distinct_act {
                Some(recorder.scratch.alloc(ScratchRegion::DenseAct, inter)?)
            } else {
                None
            },
            lora: recorder
                .alloc_lora_scratch_with_rank(dense.has_active_lora(), max_dense_lora_rank)?,
        })
    }

    fn bindings(&self) -> DenseMlpScratchBindings<'_> {
        DenseMlpScratchBindings {
            gate_buf: &self.gate,
            up_buf: &self.up,
            act_buf: self.act.as_ref().map(|a| -> &dyn Binding { a }),
            lora_scratch: self.lora.as_ref().map(|s| -> &dyn Binding { s }),
        }
    }
}

impl GraphRecorder<'_, '_> {
    /// Records the dense SwiGLU and down-projection phase from precomputed `SmallM` gate/up buffers.
    pub(super) fn record_layer_dense_from_gate_up(
        &mut self,
        layer: &DecoderLayer,
        layer_weights: &LayerWeights,
        dense: &DenseMlp,
        weights: &DenseWeights,
        gate_in: &dyn Binding,
        up_in: &dyn Binding,
    ) -> flm_common::Result<()> {
        self.barrier()?;
        self.scratch.reset();
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let scratch = LayerScratch::alloc(&mut self.scratch, hidden)?;
        let in_feat = u32::try_from(dense.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let inter_feat = u32::try_from(dense.intermediate_size)
            .map_err(|e| dimension_overflow("intermediate_size", e))?;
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
        let down_proj: crate::modules::QuantProjBindings<'_> = (&weights.down).into();
        let mlp_plan = self.params.kernels.cached_or_resolve_plan(
            Some(layer.layer_idx.get()),
            flm_ops::registry::MatmulProjectionKind::Mlp,
            1,
            flm_common::WeightScheme::Affine4 {
                group: dense.down_proj.group_size,
            },
        );
        let needs_two_pass = dense.use_geglu
            || (dense.swiglu_limit > 0.0
                && (weights.down.kquant_scheme().is_some()
                    || dense.down_lora.is_some()
                    || weights.down_lora.is_some()));
        if needs_two_pass {
            let distinct_act = if dense.swiglu_limit > 0.0
                || !super::arena::device_supports_aliased_storage_bindings(self.scratch.device())
            {
                Some(
                    self.scratch
                        .alloc(ScratchRegion::DenseAct, dense.intermediate_size)?,
                )
            } else {
                None
            };
            let act_out: &dyn Binding = distinct_act.as_ref().map_or(gate_in, |a| a);
            if dense.swiglu_limit > 0.0 {
                let clamp_k =
                    crate::modules::norm::get_or_compile_clamped_swiglu_kernel(self.cmd.device())?;
                flm_ops::kernels::norm_lowrank_gated::record_clamped_swiglu(
                    self.cmd,
                    clamp_k.as_ref(),
                    &flm_ops::kernels::norm_lowrank_gated::ClampedSwigluBindings {
                        in_gate: gate_in,
                        in_up: up_in,
                        out_y: act_out,
                    },
                    dense.intermediate_size,
                    dense.swiglu_limit,
                )?;
            } else {
                let geglu_params = flm_ops::kernels::elementwise::SwigluParams {
                    num_elements: inter_feat,
                    mode: flm_ops::kernels::elementwise::SWIGLU_MODE_GEGLU_MUL,
                };
                let geglu_grid = inter_feat.div_ceil(flm_ops::kernels::SWIGLU_WORKGROUP_SIZE);
                self.cmd
                    .dispatch_with(
                        self.params.kernels.swiglu.as_ref(),
                        Dispatch::linear(geglu_grid),
                        &[gate_in, up_in, act_out],
                        bytemuck::bytes_of(&geglu_params),
                    )
                    .compute()?;
            }
            self.barrier()?;
            let down_site = [crate::modules::ProjDispatch {
                proj: weights.down.with_lora(weights.down_lora.as_ref()),
                lora: dense.down_lora.as_ref(),
                input: act_out,
                output: &scratch.mlp_out,
                in_features: inter_feat,
                out_features: in_feat,
            }];
            let fused_kernels = DenseMlpKernels::from(self.params.kernels).fused_lora_kernels();
            let cmd = &mut *self.cmd;
            flm_ops::registry::with_matmul_projection_scope(
                flm_ops::registry::MatmulProjectionKind::Mlp,
                mlp_plan,
                || {
                    crate::modules::ProjDispatch::record_fused_lora_proj_group_with_plan(
                        cmd,
                        &fused_kernels,
                        None,
                        &down_site,
                        mlp_plan,
                    )
                },
            )?;
        } else if weights.down.kquant_scheme().is_some() {
            crate::modules::moe::record_swiglu_down_kquant(
                self.cmd,
                self.params.kernels.dtype,
                &weights.down,
                (
                    gate_in,
                    up_in,
                    self.params.weights.zero_index(),
                    &scratch.mlp_out,
                ),
                (hidden, dense.intermediate_size, 1, 1),
            )?;
        } else if !crate::modules::dense_down_fused::try_record_swiglu_down_packed(
            self.cmd,
            crate::modules::dense_down_fused::SwigluDownPackedDispatch {
                dtype: self.params.kernels.dtype,
                gate: gate_in,
                up: up_in,
                out_y: &scratch.mlp_out,
                fire_counter: self.params.weights.dummy_clip_counter(),
                down_quant: down_proj,
                out_features: in_feat,
                in_features: inter_feat,
                accumulate: false,
                clip_alpha: None,
                emit_barrier: false,
            },
        )? {
            let down_kernel = flm_ops::registry::select_single_token_kernel_from_plan(
                mlp_plan,
                self.params.kernels.swiglu_down_proj.as_ref(),
                flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
                flm_ops::registry::MatmulProjectionKind::Mlp,
            )?;
            let is_cpu =
                crate::modules::linear::is_cpu_reference_device(self.cmd.device().as_ref());
            let ops = down_proj.swiglu_down_proj_operands_for_device(
                is_cpu,
                gate_in,
                up_in,
                self.params.weights.zero_index(),
                &scratch.mlp_out,
            );
            self.dispatch_rows(
                down_kernel,
                in_feat,
                1,
                ops.as_slice(),
                bytemuck::bytes_of(&down_params),
            )?;
        }
        self.barrier()?;
        self.record_post_mlp_norm_and_residual(
            layer,
            layer_weights,
            &scratch.mlp_out,
            &scratch.normed,
            hidden,
        )
    }

    /// Records the full dense MLP phase (including any active `LoRA` adapters), residual add, and clip guard from `m_in`.
    pub(super) fn record_layer_dense_from_m_in(
        &mut self,
        layer: &DecoderLayer,
        layer_weights: &LayerWeights,
        dense: &DenseMlp,
        weights: &DenseWeights,
        m_in: &dyn Binding,
    ) -> flm_common::Result<()> {
        self.barrier()?;
        self.scratch.reset();
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let scratch = LayerScratch::alloc(&mut self.scratch, hidden)?;
        let io = BlockIo {
            in_x: m_in,
            out_y: &scratch.mlp_out,
        };
        self.record_dense(dense, weights, &io)?;
        self.record_post_mlp_norm_and_residual(
            layer,
            layer_weights,
            &scratch.mlp_out,
            &scratch.normed,
            hidden,
        )
    }

    pub(super) fn record_dense(
        &mut self,
        dense: &DenseMlp,
        weights: &DenseWeights,
        io: &BlockIo<'_>,
    ) -> flm_common::Result<()> {
        let _fused = self.record_dense_with_norm(dense, weights, io, None, false)?;
        Ok(())
    }

    pub(super) fn record_dense_with_norm(
        &mut self,
        dense: &DenseMlp,
        weights: &DenseWeights,
        io: &BlockIo<'_>,
        norm_prologue: Option<(&dyn Binding, f32)>,
        accumulate_out: bool,
    ) -> flm_common::Result<bool> {
        let scratch = DenseScratch::alloc(self, dense, weights)?;
        let mlp_plan = self.params.kernels.cached_or_resolve_plan(
            None,
            flm_ops::registry::MatmulProjectionKind::Mlp,
            1,
            flm_common::WeightScheme::Affine4 {
                group: dense.gate_proj.group_size,
            },
        );
        let mut kernels = DenseMlpKernels::from(self.params.kernels);
        if !dense.use_geglu {
            kernels.swiglu_down_proj = flm_ops::registry::select_single_token_kernel_from_plan(
                mlp_plan,
                self.params.kernels.swiglu_down_proj.as_ref(),
                flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
                flm_ops::registry::MatmulProjectionKind::Mlp,
            )?;
        }
        let bindings = DenseMlpRecordBindings {
            in_x: io.in_x,
            expert_indices: self.params.weights.zero_index(),
            out_y: io.out_y,
            proj: DenseMlpProjBindings {
                gate: weights.gate.with_lora(weights.gate_lora.as_ref()),
                up: weights.up.with_lora(weights.up_lora.as_ref()),
                down: weights.down.with_lora(weights.down_lora.as_ref()),
            },
            scratch: scratch.bindings(),
        };
        let fused_gate_up = scratch.gate_up.as_ref().zip(weights.gate_up.as_ref()).map(
            |(out, w)| -> (ProjBindings<'_>, &dyn Binding) { (ProjBindings::base(w.into()), out) },
        );
        let fire_counter: &dyn Binding = self
            .params
            .clip_counter_buf
            .unwrap_or_else(|| self.params.weights.dummy_clip_counter());
        let inline_clip = accumulate_out.then_some((
            self.params.kernels.dtype,
            self.params.hidden_clip,
            fire_counter,
        ));
        let cmd = &mut *self.cmd;
        flm_ops::registry::with_matmul_projection_scope(
            flm_ops::registry::MatmulProjectionKind::Mlp,
            mlp_plan,
            || {
                dense.record_with_fused_gate_up_norm_and_clip(
                    cmd,
                    &kernels,
                    &bindings,
                    fused_gate_up,
                    (norm_prologue, accumulate_out, inline_clip),
                )
            },
        )
    }
}
