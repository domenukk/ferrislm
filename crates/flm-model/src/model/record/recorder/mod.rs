//! Low-level recording primitives for the GPU decode graph.

mod gemma4;
mod mlp_head;

use std::num::NonZeroU32;

use flm_common::LayerIdx;
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch, Stage, TypedBuffer};

use super::{
    arena::ScratchArena,
    layer_scratch::LayerScratch,
    params::{BlockIo, ForwardParams, RoutingHistorySink},
    types::{ElementwiseParams, HIDDEN_SIZE_DIMENSION, dimension_overflow},
};
use crate::{
    model::{
        AttentionModule, DecoderLayer, LayerState, MlpModule,
        graph_weights::{
            AttentionWeights, LayerWeights, MlpWeights, affine8_row_workgroups_x,
            get_or_compile_gather_qmv_affine8_kernel, get_or_compile_qmv_affine8_best,
            get_or_compile_swiglu_down_affine8_maybe_clamped, lookup_affine8_buffer_group_size,
        },
        profile::{DecodeKernelCategory, TS_ATTN_END, TS_ATTN_START, with_attention_subspan_scope},
        tap::{
            STAGE_ATTENTION, STAGE_INPUT_NORM, STAGE_MLP_OUT, STAGE_POST_ATTN_NORM, STAGE_RESIDUAL,
            STAGE_ROUTER_TOPK,
        },
    },
    modules::{ComputeResultExt, norm::RmsNorm},
};

const ERR_ZERO_WORKGROUP_SIZE: &str = "kernel declares a zero-sized workgroup";
const ERR_BARRIER_FAILED: &str = "compute barrier failed";
const ERR_DISPATCH_FAILED: &str = "dispatch failed";
const ERR_HIDDEN_NORM_COPY: &str = "residual stream norm copy failed";
pub(super) const ERR_NOT_MOE_LAYER: &str = "is not an MoE layer";
pub(super) const ERR_NOT_MOE_WEIGHTS: &str = "are not MoE weights";
pub(super) const MAX_GRID_DIM_X: u32 = 65_535;

struct AttentionPhaseBindings<'b> {
    normed: &'b dyn Binding,
    attn_out: &'b dyn Binding,
    post_norm_out: &'b dyn Binding,
}

/// Records the decode graph of one token onto a command list.
pub(in crate::model::record) struct GraphRecorder<'cmd, 'a> {
    pub(in crate::model::record) cmd: &'cmd mut CommandStream,
    pub(in crate::model::record) params: &'cmd ForwardParams<'a>,
    pub(in crate::model::record) scratch: ScratchArena<'a>,
    pub(in crate::model::record) hidden_dim: u32,
    /// Per-layer routing capture of single-submission forwards (`L164.D.3`).
    pub(in crate::model::record) routing_history: Option<RoutingHistorySink<'a>>,
}

impl GraphRecorder<'_, '_> {
    #[inline]
    pub(in crate::model::record) fn tap(
        &mut self,
        layer: Option<LayerIdx>,
        stage: &'static str,
        binding: &dyn Binding,
        num_elements: usize,
    ) -> flm_common::Result<()> {
        if let Some(taps) = self.params.taps {
            taps.record(self.cmd, layer, stage, binding, num_elements)?;
        }
        Ok(())
    }

    pub(in crate::model::record) fn barrier(&mut self) -> flm_common::Result<()> {
        self.cmd
            .barrier_compute()
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_BARRIER_FAILED}: {e}")))
    }

    /// Dispatch `kernel` over `elements` invocations of a linear (1-D) kernel.
    pub(in crate::model::record) fn dispatch_linear(
        &mut self,
        kernel: &dyn ComputeKernel,
        elements: u32,
        bindings: &[&dyn Binding],
        push: &[u8],
    ) -> flm_common::Result<()> {
        let [group, _, _] = kernel.workgroup_size();
        let group = NonZeroU32::new(group)
            .ok_or_else(|| flm_common::Error::Compute(ERR_ZERO_WORKGROUP_SIZE.to_owned()))?;
        self.cmd
            .dispatch_with(
                kernel,
                Dispatch::linear(elements.div_ceil(group.get())),
                bindings,
                push,
            )
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")))
    }

    fn try_dispatch_affine8_rows(
        &mut self,
        kernel: &dyn ComputeKernel,
        rows: u32,
        slots: u32,
        bindings: &[&dyn Binding],
        push: &[u8],
    ) -> flm_common::Result<bool> {
        let id = kernel.id();
        let dev = self.cmd.device().as_ref();
        if id == flm_ops::kernels::qgemm::ID_QMV_4BIT
            && slots == 1
            && let Some(&w_q) = bindings.get(1)
            && let Some(gs) = lookup_affine8_buffer_group_size(w_q)
        {
            if (rows & flm_ops::kernels::qgemm::QMV_ACCUMULATE_OUT_FLAG) != 0 {
                return Err(flm_common::Error::Config(
                    "Affine8 qmv dispatch_rows does not support QMV_ACCUMULATE_OUT_FLAG".to_owned(),
                ));
            }
            let in_feat = push
                .get(4..8)
                .and_then(|s| s.first_chunk::<4>().copied())
                .map_or(0, u32::from_le_bytes);
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                self.cmd.device(),
            );
            let (qmv, grid) =
                get_or_compile_qmv_affine8_best(dev, flm_common::DType::F32, gs, (rows, in_feat))?;
            self.cmd
                .dispatch_with(qmv.as_ref(), grid, bindings, push)
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")))?;
            return Ok(true);
        }
        if id == flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT
            && let Some(&w_q) = bindings.get(2)
            && let Some(gs) = lookup_affine8_buffer_group_size(w_q)
        {
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                self.cmd.device(),
            );
            let gather = get_or_compile_gather_qmv_affine8_kernel(dev, gs)?;
            let grid = Dispatch::new(affine8_row_workgroups_x(rows), slots, 1);
            self.cmd
                .dispatch_with(gather.as_ref(), grid, bindings, push)
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")))?;
            return Ok(true);
        }
        if id == flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ
            && let Some(&w_q) = bindings.get(3)
            && let Some(gs) = lookup_affine8_buffer_group_size(w_q)
        {
            let swiglu_limit = push
                .get(40..44)
                .and_then(|s| s.first_chunk::<4>().copied())
                .map_or(0.0_f32, f32::from_le_bytes);
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(
                self.cmd.device(),
            );
            let down =
                get_or_compile_swiglu_down_affine8_maybe_clamped(dev, gs, swiglu_limit > 0.0)?;
            let grid = Dispatch::new(affine8_row_workgroups_x(rows), slots, 1);
            self.cmd
                .dispatch_with(down.as_ref(), grid, bindings, push)
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")))?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Dispatch one workgroup per output row (or packed multi-row workgroup when eligible).
    pub(in crate::model::record) fn dispatch_rows(
        &mut self,
        kernel: &dyn ComputeKernel,
        rows: u32,
        slots: u32,
        bindings: &[&dyn Binding],
        push: &[u8],
    ) -> flm_common::Result<()> {
        if crate::model::graph_weights::affine_bits::try_record_affine_bits_rows(
            self.cmd, kernel, rows, slots, bindings, push,
        )? {
            return Ok(());
        }
        if self.try_dispatch_affine8_rows(kernel, rows, slots, bindings, push)? {
            return Ok(());
        }
        let id = kernel.id();
        let is_packed_gather =
            id == flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT && bindings.len() == 5;
        let is_packed_down =
            id == flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ && bindings.len() == 6;
        let inferred_moe_gs = if is_packed_gather || is_packed_down {
            let read_u32 = |off: usize| -> u32 {
                push.get(off..)
                    .and_then(|s| s.first_chunk::<4>().copied())
                    .map_or(0, u32::from_le_bytes)
            };
            let out_f = read_u32(0);
            let in_f = read_u32(4);
            let (stride_off, scales_off, biases_off, w_idx, sb_idx) = if is_packed_gather {
                (16, 24, 28, 2, 3)
            } else {
                (12, 20, 24, 3, 4)
            };
            if read_u32(stride_off) > 0 {
                crate::modules::bindings::infer_slot_pool_group_size_u32(
                    out_f,
                    in_f,
                    read_u32(scales_off),
                    read_u32(biases_off),
                )
            } else if let (Some(&w_q), Some(&sb)) = (bindings.get(w_idx), bindings.get(sb_idx)) {
                let words = w_q.size_bytes().div_euclid(4);
                let groups = sb.size_bytes().div_euclid(4);
                if words > 0 && groups > 0 {
                    u32::try_from(words.div_euclid(groups).saturating_mul(8))
                        .unwrap_or(crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE)
                } else {
                    crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE
                }
            } else {
                crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE
            }
        } else {
            crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE
        };
        if (is_packed_gather || is_packed_down)
            && inferred_moe_gs == crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE
            && let Some(metal_moe) = self.metal_moe_qmv_kernel(kernel, bindings, push)?
        {
            return self
                .cmd
                .dispatch_with(
                    metal_moe.as_ref(),
                    flm_ops::metal_decode::metal_moe_qmv_grid(rows, slots),
                    bindings,
                    push,
                )
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")));
        }
        if (is_packed_gather || is_packed_down)
            && inferred_moe_gs == crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE
            && let Some(mr16) = self.sg16_row_cluster_kernel(kernel, push)?
        {
            return self
                .cmd
                .dispatch_with(
                    mr16.as_ref(),
                    crate::modules::qmv_fast_sg16::gather_mr16_grid(rows, slots),
                    bindings,
                    push,
                )
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")));
        }
        if is_packed_gather {
            let dtype = crate::modules::bindings::kernel_activation_dtype(kernel);
            let fb = flm_ops::kernels::qgemm::get_or_compile_packed_qgemv_fallback(
                self.cmd.device(),
                dtype,
                inferred_moe_gs,
                flm_ops::kernels::qgemm::PackedFallbackKind::GatherQmv,
            )?;
            return self
                .cmd
                .dispatch_with(fb.as_ref(), Dispatch::new(rows, slots, 1), bindings, push)
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")));
        }
        let down_clamped = id == flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ
            && push
                .get(40..44)
                .and_then(|s| s.first_chunk::<4>().copied())
                .is_some_and(|b| f32::from_le_bytes(b) > 0.0);
        if is_packed_down {
            let dtype = crate::modules::bindings::kernel_activation_dtype(kernel);
            let kind = if down_clamped {
                flm_ops::kernels::qgemm::PackedFallbackKind::SwigluDownProjClamped
            } else {
                flm_ops::kernels::qgemm::PackedFallbackKind::SwigluDownProj
            };
            let fb = flm_ops::kernels::qgemm::get_or_compile_packed_qgemv_fallback(
                self.cmd.device(),
                dtype,
                inferred_moe_gs,
                kind,
            )?;
            let grid = if let Some(in_slice) = push.get(4..8) {
                let mut in_arr = [0u8; 4];
                in_arr.copy_from_slice(in_slice);
                let in_feat = u32::from_le_bytes(in_arr);
                let wgs_x = flm_ops::kernels::qgemm::swiglu_down_proj_workgroups_x(
                    fb.workgroup_size()[0],
                    rows,
                    in_feat,
                );
                Dispatch::new(wgs_x, slots, 1)
            } else {
                Dispatch::new(rows, slots, 1)
            };
            return self
                .cmd
                .dispatch_with(fb.as_ref(), grid, bindings, push)
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")));
        }
        if down_clamped
            && self
                .cmd
                .device()
                .as_any()
                .downcast_ref::<flm_ops::CpuDevice>()
                .is_none()
        {
            let dtype = crate::modules::bindings::kernel_activation_dtype(kernel);
            let fb = flm_ops::kernels::qgemm::get_or_compile_packed_qgemv_fallback(
                self.cmd.device(),
                dtype,
                crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE,
                flm_ops::kernels::qgemm::PackedFallbackKind::SwigluDownProjSeparateClamped,
            )?;
            return self
                .cmd
                .dispatch_with(fb.as_ref(), Dispatch::new(rows, slots, 1), bindings, push)
                .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")));
        }
        let grid = if id == flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ
            && let Some(in_slice) = push.get(4..8)
        {
            let mut in_arr = [0u8; 4];
            in_arr.copy_from_slice(in_slice);
            let in_feat = u32::from_le_bytes(in_arr);
            let wgs_x = flm_ops::kernels::qgemm::swiglu_down_proj_workgroups_x(
                kernel.workgroup_size()[0],
                rows,
                in_feat,
            );
            Dispatch::new(wgs_x, slots, 1)
        } else if id == flm_ops::kernels::qgemm::ID_QMV_4BIT && slots == 1 {
            flm_ops::kernels::qgemm::qmv_4bit_dispatch(kernel, rows)
        } else {
            Dispatch::new(rows, slots, 1)
        };
        self.cmd
            .dispatch_with(kernel, grid, bindings, push)
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_DISPATCH_FAILED}: {e}")))
    }

    /// Native Apple Metal MSL `uint2` MoE `gather_qmv` / `swiglu_down_proj` replacement on `wgpu`
    /// Metal for `f32` `gs=64` Affine4 expert projections (flat stacked and `SlotPool`).
    fn metal_moe_qmv_kernel(
        &self,
        kernel: &dyn ComputeKernel,
        bindings: &[&dyn Binding],
        push: &[u8],
    ) -> flm_common::Result<Option<std::sync::Arc<dyn ComputeKernel>>> {
        if crate::modules::qmv_fast_sg16::force_sg16_rows()
            || !flm_ops::metal_decode::supports_metal_decode_msl(self.cmd.device().as_ref())
            || crate::modules::bindings::kernel_activation_dtype(kernel) != flm_common::DType::F32
        {
            return Ok(None);
        }
        let id = kernel.id();
        let is_gather = id == flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT;
        let is_down = id == flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ;
        let expected_push = if is_gather { 44usize } else { 48usize };
        let w_idx = if is_gather { 2usize } else { 3usize };
        if (!is_gather && !is_down) || push.len() != expected_push {
            return Ok(None);
        }
        if let Some(&w_q) = bindings.get(w_idx)
            && crate::model::graph_weights::is_non_affine4_weight_buffer(w_q)
        {
            return Ok(None);
        }
        let Some(in_bytes) = push.get(4..8).and_then(|s| s.first_chunk::<4>().copied()) else {
            return Ok(None);
        };
        let in_feat = u32::from_le_bytes(in_bytes);
        if in_feat == 0
            || !in_feat.is_multiple_of(crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE)
        {
            return Ok(None);
        }
        let kind = if is_gather {
            flm_ops::metal_decode::MetalMoeQmvKind::GatherQmv
        } else {
            let clamp_swiglu = push
                .get(40..44)
                .and_then(|s| s.first_chunk::<4>().copied())
                .is_some_and(|b| f32::from_le_bytes(b) > 0.0);
            flm_ops::metal_decode::MetalMoeQmvKind::SwigluDown { clamp_swiglu }
        };
        flm_ops::metal_decode::get_or_compile_metal_moe_qmv_kernel(self.cmd.device(), kind)
            .map(Some)
    }

    /// Multi-row cluster (`16`-lane on `SG16`, `32`-lane on `SG32`) replacement for an expert
    /// `gather_qmv_4bit` or `swiglu_down_proj` dispatch (`L172.D.1`), or `None` to keep `kernel`.
    fn sg16_row_cluster_kernel(
        &self,
        kernel: &dyn ComputeKernel,
        push: &[u8],
    ) -> flm_common::Result<Option<std::sync::Arc<dyn ComputeKernel>>> {
        const IN_FEATURES_BYTES: std::ops::Range<usize> = 4..8;
        const GATHER_TOP_K_BYTES: std::ops::Range<usize> = 8..12;
        let id = kernel.id();
        let is_gather = id == flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT;
        if !is_gather && id != flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ {
            return Ok(None);
        }
        let Some(in_slice) = push.get(IN_FEATURES_BYTES) else {
            return Ok(None);
        };
        let Ok(in_arr) = <[u8; 4]>::try_from(in_slice) else {
            return Ok(None);
        };
        let in_feat = u32::from_le_bytes(in_arr);
        if in_feat == 0
            || !in_feat.is_multiple_of(crate::modules::qmv_fast_sg16::GATHER_QUANT_GROUP_SIZE)
        {
            return Ok(None);
        }
        if is_gather {
            let Some(raw_slice) = push.get(GATHER_TOP_K_BYTES) else {
                return Ok(None);
            };
            let Ok(arr) = <[u8; 4]>::try_from(raw_slice) else {
                return Ok(None);
            };
            let top_k = u32::from_le_bytes(arr);
            if !crate::modules::qmv_fast_sg16::gather_top_k_supported(top_k) {
                return Ok(None);
            }
        }
        if !crate::modules::qmv_fast_sg16::moe_row_cluster_replace(
            self.cmd.device().as_ref(),
            kernel,
        ) {
            return Ok(None);
        }
        if !is_gather
            && push
                .get(40..44)
                .and_then(|s| s.first_chunk::<4>().copied())
                .is_some_and(|b| f32::from_le_bytes(b) > 0.0)
        {
            return Ok(Some(
                crate::modules::qmv_fast_sg16::get_or_compile_clamped_swiglu_down_mr_kernel(
                    self.cmd.device(),
                )?,
            ));
        }
        let kernels = crate::modules::qmv_fast_sg16::get_or_compile_moe_row_cluster_kernels(
            self.cmd.device(),
        )?;
        Ok(Some(if is_gather {
            kernels.gather_qmv
        } else {
            kernels.swiglu_down_proj
        }))
    }

    /// `h += block_out` (or `h += residual_multiplier * block_out`), the residual add shared by both blocks of a layer.
    pub(in crate::model::record) fn record_residual_add(
        &mut self,
        block_out: &dyn Binding,
    ) -> flm_common::Result<()> {
        if let Some(res_mult) = self.params.weights.residual_multiplier() {
            let elems = usize::try_from(self.hidden_dim)
                .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
            flm_ops::kernels::elementwise::record_scale_inplace_f32(
                self.cmd, block_out, elems, res_mult,
            )?;
            self.barrier()?;
        }
        let params = ElementwiseParams {
            num_elements: self.hidden_dim,
            alpha: 0.0,
        };
        let add = self.params.kernels.add.as_ref();
        let h_buf = self.params.h_buf;
        let hidden = self.hidden_dim;
        self.dispatch_linear(
            add,
            hidden,
            &[block_out, h_buf],
            bytemuck::bytes_of(&params),
        )
    }

    /// Trap T1: NaN and clip guard on the residual stream after every layer.
    pub(in crate::model::record) fn record_clip_guard(&mut self) -> flm_common::Result<()> {
        let Some(alpha) = self.params.hidden_clip else {
            return Ok(());
        };
        let params = ElementwiseParams {
            num_elements: self.hidden_dim,
            alpha,
        };
        let guard = self.params.kernels.clip_nan_guard_inplace.as_ref();
        let h_buf = self.params.h_buf;
        let hidden = self.hidden_dim;
        self.barrier()?;
        let counter: &dyn Binding = match self.params.clip_counter_buf {
            Some(buf) => buf,
            None => self.params.weights.dummy_clip_counter(),
        };
        self.dispatch_linear(
            guard,
            hidden,
            &[h_buf, counter],
            bytemuck::bytes_of(&params),
        )
    }

    /// Apply optional `post_feedforward_layernorm` (`GigaChat4` sandwich norm), record the MLP
    /// residual add onto `h_buf`, and run the clip guard.
    pub(in crate::model::record) fn record_post_mlp_norm_and_residual(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        mlp_out: &dyn Binding,
        norm_scratch: &dyn Binding,
        hidden: usize,
    ) -> flm_common::Result<()> {
        let delta: &dyn Binding = if let (Some(post_ffn), Some(post_ffn_w)) = (
            layer.post_feedforward_layernorm.as_ref(),
            weights.post_feedforward_norm.as_ref(),
        ) {
            post_ffn.record_maybe_gated(
                self.cmd,
                self.params.kernels.rmsnorm.as_ref(),
                mlp_out,
                post_ffn_w,
                weights.post_feedforward_norm_gate.as_ref(),
                norm_scratch,
            )?;
            self.barrier()?;
            norm_scratch
        } else {
            mlp_out
        };
        self.tap(Some(layer.layer_idx), STAGE_MLP_OUT, delta, hidden)?;
        self.record_residual_add(delta)?;
        self.tap(
            Some(layer.layer_idx),
            STAGE_RESIDUAL,
            self.params.h_buf,
            hidden,
        )?;
        self.record_clip_guard()
    }

    pub(in crate::model::record) fn record_timed_attention(
        &mut self,
        layer: &DecoderLayer,
        weights: &AttentionWeights,
        state: &LayerState,
        io: &BlockIo<'_>,
    ) -> flm_common::Result<()> {
        self.record_timed_attention_with_norm(layer, weights, state, io, None, false)
    }

    pub(in crate::model::record) fn record_timed_attention_with_norm(
        &mut self,
        layer: &DecoderLayer,
        weights: &AttentionWeights,
        state: &LayerState,
        io: &BlockIo<'_>,
        norm_prologue: Option<(&dyn Binding, f32)>,
        accumulate_out: bool,
    ) -> flm_common::Result<()> {
        let has_profiler = self.params.profiler.is_some();
        let t0 = if has_profiler {
            Some(self.cmd.timestamp(TS_ATTN_START).compute()?)
        } else {
            None
        };

        let (res, subspans) = with_attention_subspan_scope(has_profiler, || {
            self.record_attention_with_norm(
                layer,
                weights,
                state,
                io,
                norm_prologue,
                accumulate_out,
            )
        });
        res?;

        if let (Some(profiler), Some(start)) = (self.params.profiler, t0) {
            let t1 = self.cmd.timestamp(TS_ATTN_END).compute()?;
            profiler.record_span(DecodeKernelCategory::Attention, start, t1);
            if let Some(q) = subspans {
                profiler.record_span(DecodeKernelCategory::AttnQkvProj, start, q.qkv_end);
                profiler.record_span(DecodeKernelCategory::AttnRopeKv, q.qkv_end, q.rope_kv_end);
                profiler.record_span(DecodeKernelCategory::AttnCore, q.rope_kv_end, q.core_end);
                profiler.record_span(DecodeKernelCategory::AttnOProj, q.core_end, t1);
            } else {
                profiler.record_span(DecodeKernelCategory::AttnCore, start, t1);
            }
        }
        Ok(())
    }

    fn record_attention_phase_with_pending_residual(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
        hidden: usize,
        bindings: &AttentionPhaseBindings<'_>,
        pending_residual: Option<&TypedBuffer<u32>>,
    ) -> flm_common::Result<()> {
        if self.can_fuse_attention_inplace(layer, weights, state, hidden, pending_residual) {
            let inplace_io = BlockIo {
                in_x: self.params.h_buf,
                out_y: self.params.h_buf,
            };
            self.record_timed_attention_with_norm(
                layer,
                &weights.attention,
                state,
                &inplace_io,
                Some((&weights.input_norm, layer.input_layernorm.eps)),
                true,
            )?;
            layer.post_attention_layernorm.record(
                self.cmd,
                self.params.kernels.rmsnorm.as_ref(),
                self.params.h_buf,
                &weights.post_attention_norm,
                bindings.post_norm_out,
            )?;
            return self.barrier();
        }
        if let Some(prev_delta) = pending_residual {
            if layer.input_layernorm.has_lowrank_gate() || weights.input_norm_gate.is_some() {
                self.record_residual_add(prev_delta)?;
                self.barrier()?;
                layer.input_layernorm.record_maybe_gated(
                    self.cmd,
                    self.params.kernels.rmsnorm.as_ref(),
                    self.params.h_buf,
                    &weights.input_norm,
                    weights.input_norm_gate.as_ref(),
                    bindings.normed,
                )?;
            } else {
                layer.input_layernorm.record_fused_add_rms_norm(
                    self.cmd,
                    self.params.kernels.fused_add_rms_norm.as_ref(),
                    self.params.h_buf,
                    prev_delta,
                    &weights.input_norm,
                    bindings.normed,
                )?;
            }
        } else {
            layer.input_layernorm.record_maybe_gated(
                self.cmd,
                self.params.kernels.rmsnorm.as_ref(),
                self.params.h_buf,
                &weights.input_norm,
                weights.input_norm_gate.as_ref(),
                bindings.normed,
            )?;
        }
        self.tap(
            Some(layer.layer_idx),
            STAGE_INPUT_NORM,
            bindings.normed,
            hidden,
        )?;
        self.barrier()?;

        let io = BlockIo {
            in_x: bindings.normed,
            out_y: bindings.attn_out,
        };
        self.record_timed_attention(layer, &weights.attention, state, &io)?;
        let attn_delta: &dyn Binding = if let (Some(post_sa), Some(post_sa_w)) = (
            layer.post_self_attn_layernorm.as_ref(),
            weights.post_self_attn_norm.as_ref(),
        ) {
            post_sa.record_maybe_gated(
                self.cmd,
                self.params.kernels.rmsnorm.as_ref(),
                bindings.attn_out,
                post_sa_w,
                weights.post_self_attn_norm_gate.as_ref(),
                bindings.normed,
            )?;
            self.barrier()?;
            bindings.normed
        } else {
            bindings.attn_out
        };
        self.tap(Some(layer.layer_idx), STAGE_ATTENTION, attn_delta, hidden)?;
        if self.params.taps.is_none()
            && self.params.weights.residual_multiplier().is_none()
            && !layer.post_attention_layernorm.has_lowrank_gate()
            && weights.post_attention_norm_gate.is_none()
        {
            layer.post_attention_layernorm.record_fused_add_rms_norm(
                self.cmd,
                self.params.kernels.fused_add_rms_norm.as_ref(),
                self.params.h_buf,
                attn_delta,
                &weights.post_attention_norm,
                bindings.post_norm_out,
            )?;
            return self.barrier();
        }

        self.record_residual_add(attn_delta)?;
        self.tap(
            Some(layer.layer_idx),
            STAGE_RESIDUAL,
            self.params.h_buf,
            hidden,
        )?;
        self.barrier()?;

        layer.post_attention_layernorm.record_maybe_gated(
            self.cmd,
            self.params.kernels.rmsnorm.as_ref(),
            self.params.h_buf,
            &weights.post_attention_norm,
            weights.post_attention_norm_gate.as_ref(),
            bindings.post_norm_out,
        )?;
        self.tap(
            Some(layer.layer_idx),
            STAGE_POST_ATTN_NORM,
            bindings.post_norm_out,
            hidden,
        )?;
        self.barrier()
    }

    fn record_attention_phase(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
        hidden: usize,
        bindings: &AttentionPhaseBindings<'_>,
    ) -> flm_common::Result<()> {
        self.record_attention_phase_with_pending_residual(
            layer, weights, state, hidden, bindings, None,
        )
    }

    fn can_fuse_attention_inplace(
        &self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
        hidden: usize,
        pending_residual: Option<&TypedBuffer<u32>>,
    ) -> bool {
        let gs = flm_ops::kernels::qgemm::QUANT_GROUP_SIZE;
        if pending_residual.is_some()
            || self.params.taps.is_some()
            || self.params.weights.residual_multiplier().is_some()
            || layer.has_sandwich_or_gated_norms()
            || weights.input_norm_gate.is_some()
            || weights.post_self_attn_norm.is_some()
            || weights.post_attention_norm_gate.is_some()
            || hidden > MAX_GRID_DIM_X as usize
            || !hidden.is_multiple_of(gs)
        {
            return false;
        }
        let align = self.scratch.align_words;
        match (&layer.attention, &weights.attention, state) {
            (AttentionModule::Gqa(gqa), AttentionWeights::Gqa(gw), LayerState::Gqa(_)) => {
                let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
                let q_out = gqa.q_proj.out_features;
                gw.qkv.is_some()
                    && !gw.q.is_non_affine4()
                    && !gw.o.is_non_affine4()
                    && !gqa.has_active_lora()
                    && gw.q_lora.is_none()
                    && gw.k_lora.is_none()
                    && gw.v_lora.is_none()
                    && gw.o_lora.is_none()
                    && gqa.q_proj.group_size == gs
                    && gqa.o_proj.group_size == gs
                    && gqa.k_proj.out_features == kv_dim
                    && gqa.v_proj.out_features == kv_dim
                    && q_out.is_multiple_of(align)
                    && kv_dim.is_multiple_of(align)
                    && q_out.saturating_add(kv_dim.saturating_mul(2)) <= MAX_GRID_DIM_X as usize
            }
            (AttentionModule::Kda(kda), AttentionWeights::Kda(kw), LayerState::Kda { .. }) => {
                let proj = kda.proj_dim;
                let heads = kda.num_heads;
                let total_in = if kw.in_proj_compact_f {
                    proj.saturating_mul(4)
                        .saturating_add(heads.saturating_mul(2))
                } else {
                    proj.saturating_mul(5).saturating_add(heads)
                };
                super::kda::kda_fusion_plan(self.scratch.device(), align, kda, kw).can_fuse_in_proj
                    && !kw.q.is_non_affine4()
                    && !kw.o.is_non_affine4()
                    && kw.o_lora.is_none()
                    && kda.q_proj.group_size == gs
                    && kda.o_proj.group_size == gs
                    && total_in <= MAX_GRID_DIM_X as usize
            }
            (AttentionModule::Mla(mla), AttentionWeights::Mla(mw), LayerState::Mla(_)) => {
                let q_rank = mla.q_a_proj.out_features;
                let latent = mla.kv_a_proj_with_mqa.out_features;
                let gate_dim = mla.g_proj.as_ref().map_or(0, |g| g.out_features);
                let total_down = q_rank.saturating_add(latent).saturating_add(gate_dim);
                mw.q_kv_a.is_some()
                    && !mw.q_a.is_non_affine4()
                    && !mw.kv_a.is_non_affine4()
                    && !mw.dense.is_non_affine4()
                    && mw.g.as_ref().is_none_or(|g| !g.is_non_affine4())
                    && !mla.uses_custom_rope_table()
                    && !mla.q_a_layernorm.has_lowrank_gate()
                    && !mla.kv_a_layernorm.has_lowrank_gate()
                    && mw.q_a_norm_gate.is_none()
                    && mw.kv_a_norm_gate.is_none()
                    && (mla.g_proj.is_none() || (mw.q_kv_includes_g && gate_dim == mla.num_heads))
                    && mla.dsa_indexer.is_none()
                    && !mla.has_active_lora()
                    && mw.q_b_lora.is_none()
                    && mw.g_lora.is_none()
                    && mw.dense_lora.is_none()
                    && mla.q_a_proj.group_size == gs
                    && mla.kv_a_proj_with_mqa.group_size == gs
                    && mla.dense.group_size == gs
                    && mla.dense.in_features.is_multiple_of(gs)
                    && mla.g_proj.as_ref().is_none_or(|g| g.group_size == gs)
                    && q_rank == mla.q_a_layernorm.dim
                    && latent == mla.kv_a_layernorm.dim.saturating_add(mla.qk_rope_head_dim)
                    && q_rank.is_multiple_of(align)
                    && (!mw.q_kv_includes_g || q_rank.saturating_add(latent).is_multiple_of(align))
                    && total_down <= MAX_GRID_DIM_X as usize
            }
            _ => false,
        }
    }

    fn can_fuse_layer_inplace(
        &self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
        hidden: usize,
        pending_residual: Option<&TypedBuffer<u32>>,
    ) -> bool {
        let gs = flm_ops::kernels::qgemm::QUANT_GROUP_SIZE;
        let align = self.scratch.align_words;
        let mlp_ok = match (&layer.mlp, &weights.mlp) {
            (MlpModule::Dense(dense), MlpWeights::Dense(dw)) => {
                let inter = dense.intermediate_size;
                dw.gate_up.is_some()
                    && !dw.gate.is_non_affine4()
                    && !dw.down.is_non_affine4()
                    && !dense.use_geglu
                    && dense.swiglu_limit <= 0.0
                    && !layer.has_sandwich_or_gated_norms()
                    && !dense.has_active_lora()
                    && dw.gate_lora.is_none()
                    && dw.up_lora.is_none()
                    && dw.down_lora.is_none()
                    && dense.gate_proj.group_size == gs
                    && dense.down_proj.group_size == gs
                    && dense.gate_proj.out_features == inter
                    && dense.up_proj.out_features == inter
                    && inter.is_multiple_of(align)
                    && inter.saturating_mul(2) <= MAX_GRID_DIM_X as usize
            }
            _ => false,
        };
        mlp_ok && self.can_fuse_attention_inplace(layer, weights, state, hidden, pending_residual)
    }

    pub(in crate::model::record) fn record_layer_pipelined(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
        pending_residual: Option<&TypedBuffer<u32>>,
        defer_mlp_residual: bool,
    ) -> flm_common::Result<Option<TypedBuffer<u32>>> {
        let boundary_norm = self.params.weights.norm_after(layer.layer_idx);
        let pending = self.record_layer_body(
            layer,
            weights,
            state,
            pending_residual,
            defer_mlp_residual && boundary_norm.is_none(),
        )?;
        if let Some(norm) = boundary_norm {
            self.record_hidden_norm(norm, self.params.weights.final_norm())?;
        }
        Ok(pending)
    }

    /// Before the first layer: apply the embedding multiplier and the weightless embedding norm to
    /// the freshly gathered embedding in `h`.
    fn record_embedding_epilogue(
        &mut self,
        layer: LayerIdx,
        hidden: usize,
    ) -> flm_common::Result<()> {
        if layer.get() != 0 {
            return Ok(());
        }
        if let Some(embed_mult) = self.params.weights.embedding_multiplier() {
            flm_ops::kernels::elementwise::record_scale_inplace_f32(
                self.cmd,
                self.params.h_buf,
                hidden,
                embed_mult,
            )?;
            self.barrier()?;
        }
        if let Some(embedding_norm) = self.params.weights.embedding_norm() {
            self.record_hidden_norm(&embedding_norm.norm, &embedding_norm.weights)?;
        }
        Ok(())
    }

    /// `h = norm(h)` through the scratch arena, whose contents are discarded.
    fn record_hidden_norm(
        &mut self,
        norm: &RmsNorm,
        weights: &TypedBuffer<f32>,
    ) -> flm_common::Result<()> {
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        self.barrier()?;
        self.scratch.reset();
        let normed = LayerScratch::alloc(&mut self.scratch, hidden)?.normed;
        self.scratch.reset();
        let h_buf = self.params.h_buf;
        norm.record(
            self.cmd,
            self.params.kernels.rmsnorm.as_ref(),
            h_buf,
            weights,
            &normed,
        )?;
        let copy_err = |e| flm_common::Error::Compute(format!("{ERR_HIDDEN_NORM_COPY}: {e}"));
        self.cmd
            .barrier(Stage::Compute, Stage::Transfer)
            .map_err(copy_err)?;
        self.cmd
            .copy_buffer(&normed, h_buf, normed.size_bytes())
            .map_err(copy_err)?;
        self.cmd
            .barrier(Stage::Transfer, Stage::Compute)
            .map_err(copy_err)
    }

    fn record_layer_body(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
        pending_residual: Option<&TypedBuffer<u32>>,
        defer_mlp_residual: bool,
    ) -> flm_common::Result<Option<TypedBuffer<u32>>> {
        self.barrier()?;
        self.scratch.reset();

        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        self.record_embedding_epilogue(layer.layer_idx, hidden)?;
        if self.can_fuse_layer_inplace(layer, weights, state, hidden, pending_residual) {
            let inplace_io = BlockIo {
                in_x: self.params.h_buf,
                out_y: self.params.h_buf,
            };
            self.record_timed_attention_with_norm(
                layer,
                &weights.attention,
                state,
                &inplace_io,
                Some((&weights.input_norm, layer.input_layernorm.eps)),
                true,
            )?;
            self.scratch.reset();
            let fused_clip = self.record_timed_mlp_with_norm(
                layer,
                &weights.mlp,
                &inplace_io,
                Some((
                    &weights.post_attention_norm,
                    layer.post_attention_layernorm.eps,
                )),
                true,
            )?;
            if !fused_clip {
                self.record_clip_guard()?;
            }
            return Ok(None);
        }

        let scratch = LayerScratch::alloc(&mut self.scratch, hidden)?;

        let phase_bindings = AttentionPhaseBindings {
            normed: &scratch.normed,
            attn_out: &scratch.attn_out,
            post_norm_out: &scratch.m_in,
        };
        self.record_attention_phase_with_pending_residual(
            layer,
            weights,
            state,
            hidden,
            &phase_bindings,
            pending_residual,
        )?;

        let io = BlockIo {
            in_x: &scratch.m_in,
            out_y: &scratch.mlp_out,
        };
        if self.record_timed_mlp(layer, &weights.mlp, &io)? {
            return Ok(None);
        }
        if defer_mlp_residual
            && layer.post_feedforward_layernorm.is_none()
            && weights.post_feedforward_norm.is_none()
            && self.params.taps.is_none()
            && self.params.hidden_clip.is_none()
            && self.params.weights.residual_multiplier().is_none()
        {
            return Ok(Some(scratch.mlp_out));
        }
        self.record_post_mlp_norm_and_residual(
            layer,
            weights,
            &scratch.mlp_out,
            &scratch.normed,
            hidden,
        )?;
        Ok(None)
    }

    pub(in crate::model::record) fn record_layer(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
    ) -> flm_common::Result<()> {
        if let Some(pending) = self.record_layer_pipelined(layer, weights, state, None, false)? {
            tracing::debug!(
                layer = layer.layer_idx.get(),
                ?pending,
                "unexpected pending MoeCombine in non-pipelined record_layer"
            );
        }
        Ok(())
    }

    pub(in crate::model::record) fn record_layer_router(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
        indices_out: &dyn Binding,
        router_weights_out: &dyn Binding,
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

        self.barrier()?;
        self.scratch.reset();

        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        self.record_embedding_epilogue(layer.layer_idx, hidden)?;
        let LayerScratch {
            normed,
            attn_out,
            m_in,
            ..
        } = LayerScratch::alloc(&mut self.scratch, hidden)?;

        let phase_bindings = AttentionPhaseBindings {
            normed: &normed,
            attn_out: &attn_out,
            post_norm_out: &m_in,
        };
        self.record_attention_phase(layer, weights, state, hidden, &phase_bindings)?;

        self.record_router(
            moe,
            moe_weights,
            crate::model::record::moe::RouterBindings {
                in_x: &m_in,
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
        )?;
        Ok(())
    }

    /// Records the attention phase, post-attention `RMSNorm`, and optional router top-k for a decoder layer.
    pub(in crate::model::record) fn record_layer_attention_and_post_norm(
        &mut self,
        layer: &DecoderLayer,
        weights: &LayerWeights,
        state: &LayerState,
        m_in_out: &dyn Binding,
        router_out: Option<(&dyn Binding, &dyn Binding)>,
    ) -> flm_common::Result<()> {
        self.barrier()?;
        self.scratch.reset();

        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let LayerScratch {
            normed, attn_out, ..
        } = LayerScratch::alloc(&mut self.scratch, hidden)?;

        let phase_bindings = AttentionPhaseBindings {
            normed: &normed,
            attn_out: &attn_out,
            post_norm_out: m_in_out,
        };
        self.record_attention_phase(layer, weights, state, hidden, &phase_bindings)?;

        if let Some(router_bindings) = router_out {
            self.record_token_router(layer, weights, m_in_out, router_bindings)?;
        }
        Ok(())
    }
}
