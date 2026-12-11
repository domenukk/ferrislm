//! Native compact `4.25 bpw` OCP `MXFP4` (`moe_mxfp4.tmpl.wgsl`) and per-expert bias GPU
//! recording helpers for routed `MoE` experts (`gpt-oss` Static + `SlotPool` streaming parity).

use flm_common::{Error, LayerIdx, Result};
use flm_ops::kernels::{
    moe_mxfp4::{
        MoeMxfp4DownBindings, MoeMxfp4GatherBindings, MoeMxfp4Params,
        get_or_compile_moe_mxfp4_kernel, mxfp4_expert_scale_stride_words, record_gather_qmv_mxfp4,
        record_swiglu_down_mxfp4, swiglu_variant_to_mxfp4_params,
    },
    norm_lowrank_gated::{
        AddRoutedExpertBiasBindings, compile_add_routed_expert_bias_kernel,
        record_add_routed_expert_bias,
    },
};
use gpu_compute::{Binding, ComputeDevice, ComputeKernel, PerDevice, TypedBuffer};

use super::{
    super::{
        params::SlotPoolBinding,
        recorder::GraphRecorder,
        types::{
            EXPERT_INTERMEDIATE_DIMENSION, HIDDEN_SIZE_DIMENSION, NUM_EXPERTS_DIMENSION,
            TOP_K_DIMENSION, dimension_overflow,
        },
    },
    RoutedScratch,
};
use crate::{
    model::{
        graph_weights::{DeviceQuantWeights, MoeWeights},
        tap::{STAGE_EXPERT_GATE, STAGE_EXPERT_UP},
    },
    modules::{
        device_kernel_cache::{CachedKernel, get_or_compile_per_device},
        moe::MoeBlock,
    },
};

fn get_or_compile_add_expert_bias(
    device: &std::sync::Arc<dyn ComputeDevice>,
) -> Result<std::sync::Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        compile_add_routed_expert_bias_kernel(device.as_ref())
    })
}

const fn slot_pool_mxfp4_proj_offsets(
    sp: SlotPoolBinding<'_>,
    proj_kind: Mxfp4ProjKind,
) -> (u32, u32, u32) {
    let layout = sp.bundle;
    let (proj_w_offset_words, proj_s_offset_bytes) = match proj_kind {
        Mxfp4ProjKind::Up => (layout.up_w_offset_words, layout.up_s_offset_bytes),
        Mxfp4ProjKind::Gate => (layout.gate_w_offset_words, layout.gate_s_offset_bytes),
        Mxfp4ProjKind::Down => (layout.down_w_offset_words, layout.down_s_offset_bytes),
    };
    (
        sp.slot_stride_words,
        proj_w_offset_words,
        proj_s_offset_bytes,
    )
}

#[derive(Clone, Copy)]
enum Mxfp4ProjKind {
    Gate,
    Up,
    Down,
}

impl GraphRecorder<'_, '_> {
    /// Copy `layer_idx`'s router top-k ids into its row of the routing history sink, when one is
    /// attached (`L164.D.3`).
    pub(super) fn record_routing_history(
        &mut self,
        moe: &MoeBlock,
        layer_idx: LayerIdx,
        indices: &dyn Binding,
    ) -> Result<()> {
        let Some(sink) = self.routing_history else {
            return Ok(());
        };
        if moe.top_k > sink.row_stride {
            return Err(Error::InvalidShape(format!(
                "layer {} routes top_k {} but the routing history rows hold {}",
                layer_idx.get(),
                moe.top_k,
                sink.row_stride
            )));
        }
        let to_bytes = |elements: usize| {
            u64::try_from(elements.saturating_mul(size_of::<u32>()))
                .map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))
        };
        let dst_offset = to_bytes(layer_idx.get().saturating_mul(sink.row_stride))?;
        let row_bytes = to_bytes(moe.top_k)?;
        if dst_offset.saturating_add(row_bytes) > sink.buffer.size_bytes() {
            return Err(Error::InvalidShape(format!(
                "routing history row of layer {} exceeds the {}-byte sink",
                layer_idx.get(),
                sink.buffer.size_bytes()
            )));
        }
        self.cmd
            .barrier(gpu_compute::Stage::Compute, gpu_compute::Stage::Transfer)
            .map_err(|e| Error::Compute(format!("routing history barrier failed: {e}")))?;
        self.cmd
            .copy_buffer_offsets(indices, 0, sink.buffer, dst_offset, row_bytes)
            .map_err(|e| Error::Compute(format!("routing history copy failed: {e}")))?;
        self.cmd
            .barrier(gpu_compute::Stage::Transfer, gpu_compute::Stage::Compute)
            .map_err(|e| Error::Compute(format!("routing history barrier failed: {e}")))
    }

    /// Adds optional stacked per-expert bias rows into `[slots, out_features]` in place.
    pub(super) fn record_optional_routed_expert_bias(
        &mut self,
        bias_buf: Option<&TypedBuffer<f32>>,
        canonical_expert_indices: &dyn Binding,
        inout_y: &dyn Binding,
        out_features: usize,
        slots: usize,
        num_experts: usize,
    ) -> Result<()> {
        let Some(bias) = bias_buf else {
            return Ok(());
        };
        let kernel = get_or_compile_add_expert_bias(self.cmd.device())?;
        record_add_routed_expert_bias(
            self.cmd,
            kernel.as_ref(),
            &AddRoutedExpertBiasBindings {
                bias_rows: bias,
                expert_indices: canonical_expert_indices,
                inout_y,
            },
            out_features,
            slots,
            num_experts,
        )?;
        self.barrier()
    }

    fn dispatch_mxfp4_gather_proj(
        &mut self,
        (dev_w, proj_kind): (&DeviceQuantWeights, Mxfp4ProjKind),
        in_x: &dyn Binding,
        (indices, canonical_expert_indices): (&dyn Binding, &dyn Binding),
        bias_buf: Option<&TypedBuffer<f32>>,
        out_y: &dyn Binding,
        (inter, hidden, slots, num_experts): (usize, usize, u32, u32),
    ) -> Result<()> {
        let inter_u32 = u32::try_from(inter)
            .map_err(|e| dimension_overflow(EXPERT_INTERMEDIATE_DIMENSION, e))?;
        let hidden_u32 =
            u32::try_from(hidden).map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let expert_s_stride_words =
            u32::try_from(mxfp4_expert_scale_stride_words(inter, hidden))
                .map_err(|e| Error::Config(format!("MXFP4 scale stride overflow: {e}")))?;
        let kernel = get_or_compile_moe_mxfp4_kernel(self.cmd.device(), false, bias_buf.is_some())?;
        let bias_opt = bias_buf.map(|b| {
            let bind: &dyn Binding = b;
            (bind, canonical_expert_indices)
        });

        if let Some(sp) = self.params.slot_pool {
            let dispatch_chunk = |cmd: &mut gpu_compute::CommandStream,
                                  chunk_sp: SlotPoolBinding<'_>|
             -> Result<()> {
                let (slot_stride_words, proj_w_offset_words, proj_s_offset_bytes) =
                    slot_pool_mxfp4_proj_offsets(chunk_sp, proj_kind);
                let params = MoeMxfp4Params {
                    out_features: inter_u32,
                    in_features: hidden_u32,
                    top_k: slots,
                    num_experts,
                    swiglu_mode: 0,
                    swiglu_limit: 0.0,
                    swiglu_alpha: 1.0,
                    expert_s_stride_words,
                    slot_stride_words,
                    proj_w_offset_words,
                    proj_s_offset_bytes,
                    window_base_slot: chunk_sp.window_base_slot,
                    window_slot_count: chunk_sp.window_slot_count,
                    overflow_slot_idx: chunk_sp.total_slots.saturating_sub(1),
                    pad0: 0,
                    pad1: 0,
                };
                record_gather_qmv_mxfp4(
                    cmd,
                    kernel.as_ref(),
                    &MoeMxfp4GatherBindings {
                        in_x,
                        expert_indices: indices,
                        w_q: chunk_sp.arena,
                        scales_e8m0: chunk_sp.arena,
                        bias: bias_opt,
                        out_y,
                    },
                    slots,
                    params,
                )
            };
            if sp.chunks.is_empty() {
                dispatch_chunk(self.cmd, sp)?;
            } else {
                for chunk in sp.chunks {
                    dispatch_chunk(self.cmd, sp.for_chunk(chunk))?;
                }
            }
            return Ok(());
        }

        let ssbo_limits =
            crate::modules::moe::device_ssbo_range_and_alignment(self.cmd.device().as_ref());
        crate::modules::moe::for_each_device_weight_expert_window(
            dev_w,
            num_experts,
            ssbo_limits,
            |bank_proj, bank_win| {
                let scales_e8m0 = bank_proj.mxfp4_scales_e8m0().ok_or_else(|| {
                    Error::Config(
                        "MXFP4 gather_qmv requires QuantScaleBiasBindings::Mxfp4ScalesE8m0"
                            .to_owned(),
                    )
                })?;
                let (window_base_slot, window_slot_count) = match bank_win {
                    Some(w) => (w.start_expert, w.expert_count),
                    None => (0, 0),
                };
                let params = MoeMxfp4Params {
                    out_features: inter_u32,
                    in_features: hidden_u32,
                    top_k: slots,
                    num_experts,
                    swiglu_mode: 0,
                    swiglu_limit: 0.0,
                    swiglu_alpha: 1.0,
                    expert_s_stride_words,
                    slot_stride_words: 0,
                    proj_w_offset_words: 0,
                    proj_s_offset_bytes: 0,
                    window_base_slot,
                    window_slot_count,
                    overflow_slot_idx: num_experts,
                    pad0: 0,
                    pad1: 0,
                };
                record_gather_qmv_mxfp4(
                    self.cmd,
                    kernel.as_ref(),
                    &MoeMxfp4GatherBindings {
                        in_x,
                        expert_indices: indices,
                        w_q: bank_proj.w_q,
                        scales_e8m0,
                        bias: bias_opt,
                        out_y,
                    },
                    slots,
                    params,
                )
            },
        )
    }

    fn dispatch_mxfp4_down_proj(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        scratch: &RoutedScratch,
        (indices, canonical_expert_indices): (&dyn Binding, &dyn Binding),
        (hidden, inter, slots, num_experts): (usize, usize, u32, u32),
    ) -> Result<()> {
        let hidden_u32 =
            u32::try_from(hidden).map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let inter_u32 = u32::try_from(inter)
            .map_err(|e| dimension_overflow(EXPERT_INTERMEDIATE_DIMENSION, e))?;
        let expert_s_stride_words =
            u32::try_from(mxfp4_expert_scale_stride_words(hidden, inter))
                .map_err(|e| Error::Config(format!("MXFP4 down scale stride overflow: {e}")))?;
        let (swiglu_mode, swiglu_limit, swiglu_alpha) =
            swiglu_variant_to_mxfp4_params(moe.effective_swiglu_variant());
        let bias_buf = weights.experts_down_bias.as_ref();
        let kernel = get_or_compile_moe_mxfp4_kernel(self.cmd.device(), true, bias_buf.is_some())?;
        let bias_opt = bias_buf.map(|b| {
            let bind: &dyn Binding = b;
            (bind, canonical_expert_indices)
        });

        if let Some(sp) = self.params.slot_pool {
            let dispatch_chunk = |cmd: &mut gpu_compute::CommandStream,
                                  chunk_sp: SlotPoolBinding<'_>|
             -> Result<()> {
                let (slot_stride_words, proj_w_offset_words, proj_s_offset_bytes) =
                    slot_pool_mxfp4_proj_offsets(chunk_sp, Mxfp4ProjKind::Down);
                let params = MoeMxfp4Params {
                    out_features: hidden_u32,
                    in_features: inter_u32,
                    top_k: slots,
                    num_experts,
                    swiglu_mode,
                    swiglu_limit,
                    swiglu_alpha,
                    expert_s_stride_words,
                    slot_stride_words,
                    proj_w_offset_words,
                    proj_s_offset_bytes,
                    window_base_slot: chunk_sp.window_base_slot,
                    window_slot_count: chunk_sp.window_slot_count,
                    overflow_slot_idx: chunk_sp.total_slots.saturating_sub(1),
                    pad0: 0,
                    pad1: 0,
                };
                record_swiglu_down_mxfp4(
                    cmd,
                    kernel.as_ref(),
                    &MoeMxfp4DownBindings {
                        gate: &scratch.gate,
                        up: &scratch.up,
                        expert_indices: indices,
                        w_q: chunk_sp.arena,
                        scales_e8m0: chunk_sp.arena,
                        bias: bias_opt,
                        out_y: &scratch.expert_out,
                    },
                    slots,
                    params,
                )
            };
            if sp.chunks.is_empty() {
                dispatch_chunk(self.cmd, sp)?;
            } else {
                for chunk in sp.chunks {
                    dispatch_chunk(self.cmd, sp.for_chunk(chunk))?;
                }
            }
            return Ok(());
        }

        let ssbo_limits =
            crate::modules::moe::device_ssbo_range_and_alignment(self.cmd.device().as_ref());
        crate::modules::moe::for_each_device_weight_expert_window(
            &weights.experts_down,
            num_experts,
            ssbo_limits,
            |bank_proj, bank_win| {
                let scales_e8m0 = bank_proj.mxfp4_scales_e8m0().ok_or_else(|| {
                    Error::Config(
                        "MXFP4 swiglu_down_proj requires QuantScaleBiasBindings::Mxfp4ScalesE8m0"
                            .to_owned(),
                    )
                })?;
                let (window_base_slot, window_slot_count) = match bank_win {
                    Some(w) => (w.start_expert, w.expert_count),
                    None => (0, 0),
                };
                let params = MoeMxfp4Params {
                    out_features: hidden_u32,
                    in_features: inter_u32,
                    top_k: slots,
                    num_experts,
                    swiglu_mode,
                    swiglu_limit,
                    swiglu_alpha,
                    expert_s_stride_words,
                    slot_stride_words: 0,
                    proj_w_offset_words: 0,
                    proj_s_offset_bytes: 0,
                    window_base_slot,
                    window_slot_count,
                    overflow_slot_idx: num_experts,
                    pad0: 0,
                    pad1: 0,
                };
                record_swiglu_down_mxfp4(
                    self.cmd,
                    kernel.as_ref(),
                    &MoeMxfp4DownBindings {
                        gate: &scratch.gate,
                        up: &scratch.up,
                        expert_indices: indices,
                        w_q: bank_proj.w_q,
                        scales_e8m0,
                        bias: bias_opt,
                        out_y: &scratch.expert_out,
                    },
                    slots,
                    params,
                )
            },
        )
    }

    /// Records the full routed `MXFP4` `gate` + `up` + fused `SwiGLU` `down` sequence (Static &
    /// `SlotPool`, with optional per-expert biases and any `SwigluVariant`).
    pub(super) fn record_mxfp4_routed_experts(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        in_x: &dyn Binding,
        (indices, canonical_expert_indices): (&dyn Binding, &dyn Binding),
        scratch: &RoutedScratch,
    ) -> Result<()> {
        let inter = moe.moe_intermediate_size;
        let top_k = moe.top_k;
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let slots = u32::try_from(top_k).map_err(|e| dimension_overflow(TOP_K_DIMENSION, e))?;
        let num_experts = u32::try_from(moe.num_experts)
            .map_err(|e| dimension_overflow(NUM_EXPERTS_DIMENSION, e))?;

        self.dispatch_mxfp4_gather_proj(
            (&weights.experts_gate, Mxfp4ProjKind::Gate),
            in_x,
            (indices, canonical_expert_indices),
            weights.experts_gate_bias.as_ref(),
            &scratch.gate,
            (inter, hidden, slots, num_experts),
        )?;
        self.dispatch_mxfp4_gather_proj(
            (&weights.experts_up, Mxfp4ProjKind::Up),
            in_x,
            (indices, canonical_expert_indices),
            weights.experts_up_bias.as_ref(),
            &scratch.up,
            (inter, hidden, slots, num_experts),
        )?;
        let gate_up_elems = top_k.saturating_mul(inter);
        self.tap(None, STAGE_EXPERT_GATE, &scratch.gate, gate_up_elems)?;
        self.tap(None, STAGE_EXPERT_UP, &scratch.up, gate_up_elems)?;
        self.barrier()?;
        self.dispatch_mxfp4_down_proj(
            moe,
            weights,
            scratch,
            (indices, canonical_expert_indices),
            (hidden, inter, slots, num_experts),
        )
    }
}
