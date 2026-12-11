//! Layer-level recording and CPU/GPU evaluation helpers for [`Model`] (`CoopMat` prefill, fused `Add + RMSNorm`, `GLU`, MoE top-k, and layer ranges).

use flm_common::LayerIdx;
use gpu_compute::{Binding, CommandStream};

use super::{
    ForwardParams, GraphRecorder, HIDDEN_SIZE_DIMENSION, ScratchArena, arena, dimension_overflow,
};
use crate::model::{AttentionModule, Model};

impl Model {
    /// Record `CoopMat`-tiled (`Br = 16`, `Bc = 16`) `FlashAttention` prefill for a GQA layer when
    /// `seq_len >= COOPMAT_FA_MIN_SEQ_LEN` (`docs/design/llama_cpp_parity.md` §2.4).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is out of bounds, not a GQA layer, or recording fails.
    pub fn record_layer_gqa_coopmat_prefill(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        coopmat_kernel: &dyn gpu_compute::ComputeKernel,
        qkv_out: [&dyn Binding; 4],
        seq_len: usize,
    ) -> flm_common::Result<()> {
        if !GraphRecorder::should_use_coopmat_prefill(seq_len) {
            return Err(flm_common::Error::Config(format!(
                "record_layer_gqa_coopmat_prefill requires seq_len >= {}, got {seq_len}",
                flm_ops::kernels::attention_gqa::COOPMAT_FA_MIN_SEQ_LEN
            )));
        }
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
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not a GQA attention layer",
                layer_idx.get()
            )));
        };
        recorder.record_gqa_coopmat_prefill(gqa, coopmat_kernel, qkv_out, seq_len)
    }

    /// Evaluates `CoopMat`-tiled (`Br = 16`, `Bc = 16`) `FlashAttention` prefill on CPU for `layer_idx`
    /// (`docs/design/llama_cpp_parity.md` §2.4).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is out of bounds, not a GQA layer, or dimensions mismatch.
    pub fn evaluate_layer_gqa_coopmat_prefill_cpu(
        &self,
        layer_idx: LayerIdx,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_len: usize,
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not a GQA attention layer",
                layer_idx.get()
            )));
        };
        let params = GraphRecorder::build_coopmat_prefill_params(gqa, seq_len)?;
        flm_ops::kernels::attention_gqa_coopmat_cpu(q, k, v, &params, out)
    }

    /// Dispatches `CoopMat`-tiled (`Br = 16`, `Bc = 16`) `FlashAttention` prefill on GPU for `layer_idx`
    /// (`docs/design/llama_cpp_parity.md` §2.4).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` is out of bounds, not a GQA layer, or kernel dispatch fails.
    pub fn dispatch_layer_gqa_coopmat_prefill_gpu(
        &self,
        layer_idx: LayerIdx,
        coopmat_kernel: &dyn gpu_compute::ComputeKernel,
        qkv: [&flm_ops::GpuTensor; 3],
        out: &flm_ops::GpuTensor,
        seq_len: usize,
    ) -> flm_common::Result<()> {
        let [q, k, v] = qkv;
        let layer = self.layers.get(layer_idx.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer index {} out of bounds ({})",
                layer_idx.get(),
                self.layers.len()
            ))
        })?;
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            return Err(flm_common::Error::Config(format!(
                "layer {} is not a GQA attention layer",
                layer_idx.get()
            )));
        };
        let params = GraphRecorder::build_coopmat_prefill_params(gqa, seq_len)?;
        flm_ops::kernels::attention_gqa_coopmat_gpu(coopmat_kernel, q, k, v, out, params)
    }

    /// Record fused `Add + RMSNorm` (`residual_inout += delta; norm_out = rmsnorm(residual_inout, w)`)
    /// or Gemma `(1.0 + w)` unit-offset `RMSNorm` when `self.gemma4_ext.is_some()`.
    ///
    /// Implements `docs/design/llama_cpp_parity.md` §2.5.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if kernel lookup or dispatch recording fails.
    pub fn record_fused_add_rms_norm_or_unit_offset(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        fused_kernel: Option<&dyn gpu_compute::ComputeKernel>,
        bindings: [&dyn Binding; 4],
        eps: f32,
    ) -> flm_common::Result<()> {
        let [residual_inout, delta, weight, norm_out] = bindings;
        let hidden_dim = u32::try_from(self.config.hidden_size)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let elem_params = flm_ops::kernels::elementwise::ElementwiseParams {
            num_elements: hidden_dim,
            alpha: 1.0,
        };
        let grid_add = gpu_compute::Dispatch::x(
            hidden_dim.div_ceil(flm_ops::kernels::ELEMENTWISE_WORKGROUP_SIZE),
        );
        if self.gemma4_ext.is_some() {
            cmd.dispatch_with(
                params.kernels.add.as_ref(),
                grid_add,
                &[residual_inout, delta, residual_inout],
                bytemuck::bytes_of(&elem_params),
            )
            .map_err(|e| flm_common::Error::Compute(format!("add dispatch failed: {e}")))?;
            let norm_params = flm_ops::kernels::norm::NormParams { hidden_dim, eps };
            return cmd
                .dispatch_with(
                    params.kernels.rmsnorm_gemma.as_ref(),
                    gpu_compute::Dispatch::x(1),
                    &[residual_inout, weight, norm_out],
                    bytemuck::bytes_of(&norm_params),
                )
                .map_err(|e| {
                    flm_common::Error::Compute(format!("rmsnorm_gemma dispatch failed: {e}"))
                });
        }

        if let Some(kernel) = fused_kernel {
            let fused_params = flm_ops::kernels::norm::FusedAddRmsNormParams { hidden_dim, eps };
            return cmd
                .dispatch_with(
                    kernel,
                    gpu_compute::Dispatch::x(1),
                    &[residual_inout, delta, weight, norm_out],
                    bytemuck::bytes_of(&fused_params),
                )
                .map_err(|e| {
                    flm_common::Error::Compute(format!("fused_add_rms_norm dispatch failed: {e}"))
                });
        }

        cmd.dispatch_with(
            params.kernels.add.as_ref(),
            grid_add,
            &[residual_inout, delta, residual_inout],
            bytemuck::bytes_of(&elem_params),
        )
        .map_err(|e| flm_common::Error::Compute(format!("add dispatch failed: {e}")))?;
        let norm_params = flm_ops::kernels::norm::NormParams { hidden_dim, eps };
        cmd.dispatch_with(
            params.kernels.rmsnorm.as_ref(),
            gpu_compute::Dispatch::x(1),
            &[residual_inout, weight, norm_out],
            bytemuck::bytes_of(&norm_params),
        )
        .map_err(|e| flm_common::Error::Compute(format!("rmsnorm dispatch failed: {e}")))
    }

    /// Evaluates a dense MLP `GLU + down_proj` step on CPU using the specified [`flm_ops::kernels::GluKind`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if buffer dimensions do not match `hidden_size` and `inter_dim`.
    pub fn evaluate_layer_glu_down_proj_cpu(
        &self,
        kind: flm_ops::kernels::GluKind,
        gate: &[f32],
        up: &[f32],
        down_weight: &[f32],
        out: &mut [f32],
    ) -> flm_common::Result<()> {
        flm_ops::kernels::glu_down_proj_cpu(
            kind,
            gate,
            up,
            down_weight,
            self.config.hidden_size,
            gate.len(),
            out,
        )
    }

    /// Evaluates MoE router top-`k` selection on CPU (`docs/design/llama_cpp_parity.md` §2.5).
    pub fn evaluate_layer_moe_topk_cpu(
        &self,
        probs: &[f32],
        top_k: usize,
        out_indices: &mut [u32],
        out_weights: &mut [f32],
    ) {
        flm_ops::kernels::moe_topk_select_probs_cpu(probs, top_k, out_indices, out_weights);
    }

    /// Records a contiguous `[start_layer..end_layer)` slice of transformer layers onto `cmd` for
    /// layer-partitioned multi-device execution (`docs/design/llama_cpp_parity.md` §2.7).
    ///
    /// Supports both full-model `params.state.layers` (`len == self.layers.len()`) and range-scoped
    /// `params.state.layers` (`len == end_layer - start_layer`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `start_layer > end_layer`, `end_layer > self.layers.len()`,
    /// or recording any layer in the range fails.
    pub fn record_layer_range(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        start_layer: usize,
        end_layer: usize,
    ) -> flm_common::Result<()> {
        if start_layer > end_layer || end_layer > self.layers.len() {
            return Err(flm_common::Error::Config(format!(
                "invalid layer range [{start_layer}..{end_layer}) for model with {} layers",
                self.layers.len()
            )));
        }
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
        let range_scoped = params.state.layers.len() == end_layer.saturating_sub(start_layer);
        for idx in start_layer..end_layer {
            recorder.scratch.reset();
            let layer_idx = LayerIdx::from(idx);
            if let Some(ref ext) = self.gemma4_ext {
                recorder.record_gemma4_layer_ext_with_ple(
                    self,
                    ext,
                    layer_idx,
                    idx > start_layer,
                )?;
                continue;
            }
            let layer = self.layers.get(idx).ok_or_else(|| {
                flm_common::Error::Config(format!("layer index {idx} out of bounds"))
            })?;
            let lw = params.weights.layer(layer_idx)?;
            let state_idx = if range_scoped { idx - start_layer } else { idx };
            let ls = params.state.layers.get(state_idx).ok_or_else(|| {
                flm_common::Error::Config(format!("state index {state_idx} out of bounds"))
            })?;
            recorder.record_layer(layer, lw, ls)?;
        }
        Ok(())
    }

    /// Record a single decoder layer using an explicit index into `params.state.layers`
    /// (`state_idx = layer_idx - start_layer` for range-scoped shard states, `Track L199.D`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` or `state_idx` is out of bounds or recording fails.
    pub fn record_layer_with_state_offset(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        state_idx: usize,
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
        let state = params.state.layers.get(state_idx).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "state index {state_idx} out of bounds ({})",
                params.state.layers.len()
            ))
        })?;
        recorder.record_layer(layer, weights, state)
    }

    /// Record attention, post-attention norm, and MoE router using an explicit `state_idx` into
    /// `params.state.layers` so range-scoped GPU workers can demand-page missing experts before
    /// invoking [`Self::record_layer_moe_finish`] (`Track L199.D`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `layer_idx` or `state_idx` is out of bounds or recording fails.
    pub fn record_layer_router_with_state_offset(
        &self,
        cmd: &mut CommandStream,
        params: &ForwardParams<'_>,
        layer_idx: LayerIdx,
        state_idx: usize,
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
        let state = params.state.layers.get(state_idx).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "state index {state_idx} out of bounds ({})",
                params.state.layers.len()
            ))
        })?;
        recorder.record_layer_router(layer, weights, state, indices_out, router_weights_out)
    }
}
