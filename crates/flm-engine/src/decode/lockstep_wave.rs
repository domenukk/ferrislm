//! Real `Model` MoE expert-union wave evaluation for `BatchCoalescingWindow` (`L172.C.2`).

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{LayerIdx, Result};
use flm_model::{
    MlpModule,
    model::{
        Model,
        graph_weights::{MlpWeights, MoeWeights},
    },
    modules::MoeBlock,
};
use flm_ops::kernels::{
    elementwise::{SWIGLU_MODE_SILU_MUL, SwigluParams},
    moe::MoeCombineParams,
    sampling::{GatherQmmSmallMParams, ID_GATHER_QMM_SMALL_M},
};
use gpu_compute::{Binding, CommandStream, ComputeKernel, Dispatch, Stage, TypedBuffer};

use super::helpers::map_compute_error;
use crate::{
    gpu_decode_state::GpuDecodeState,
    prefill::SMALL_M_MAX_BATCH,
    speculative::gpu_verify::{
        BatchedLinearBuffers, BatchedLinearCtx, dispatch_batched_linear_rows,
    },
};

const BYTES_PER_F32: u64 = 4;
const SINGLE_ROW_U32: u32 = 1;
const MODE_ACCUMULATE_SHARED: u32 = 1;
const MODE_OVERWRITE_NO_SHARED: u32 = 0;
const SWIGLU_LIMIT_DISABLED: f32 = 0.0;

const ERR_EMPTY_WAVE: &str = "Model subagent wave requires at least 1 row";
const ERR_HIDDEN_DIM_MISMATCH: &str =
    "Session hidden state length does not match model.config.hidden_size";
const ERR_DIM_OVERFLOW: &str = "Wave dimension overflowed u32";
const ERR_SLICE_OOB: &str = "Wave slice out of bounds";

fn dim_u32(val: usize) -> Result<u32> {
    u32::try_from(val)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_DIM_OVERFLOW}: {e}")))
}

fn dispatch_elem(
    cmd: &mut CommandStream,
    model: &Model,
    kernel: &dyn ComputeKernel,
    elements: usize,
    bindings: &[&dyn Binding],
    push: &[u8],
) -> Result<()> {
    let [wg_x, _, _] = kernel.workgroup_size();
    let elems = dim_u32(elements)?;
    cmd.dispatch_with(
        kernel,
        Dispatch::linear(elems.div_ceil(wg_x.max(1))),
        bindings,
        push,
    )
    .map_err(|e| map_compute_error(model, &e))
}

/// Execution backend that actually evaluated a coalesced decoder layer (`L173.D.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoalescedWaveBackend {
    /// GPU `gather_qmm_small_m.tmpl.wgsl` + `qmm_small_m.tmpl.wgsl` + `moe_combine.tmpl.wgsl` kernels dispatched.
    GpuGatherQmmSmallM,
    /// Host CPU `MoeBlock` / `DenseMlp` `QuantLinear` reference path evaluated.
    CpuMoeReference,
}

/// Evaluate one decoder layer's MLP across `batch_m` rows (`L172.C.2`, `L173.D.2`).
///
/// Dispatches `gather_qmm_small_m` + `qmm_small_m` + `moe_combine` on GPU or `QuantLinear` on CPU,
/// returning the [`CoalescedWaveBackend`] that actually executed.
///
/// # Errors
/// Returns [`flm_common::Error`] if row dimensions mismatch or GPU execution fails.
pub fn evaluate_coalesced_layer_mlp_on_model(
    model: &Model,
    layer_idx: usize,
    hidden_rows: &mut [Vec<f32>],
    routed_per_session: Option<&[Vec<(usize, f32)>]>,
) -> Result<CoalescedWaveBackend> {
    let batch_m = hidden_rows.len();
    if batch_m == 0 {
        return Err(flm_common::Error::InvalidShape(ERR_EMPTY_WAVE.to_owned()));
    }
    let hidden = model.config.hidden_size;
    for row in hidden_rows.iter() {
        if row.len() != hidden {
            return Err(flm_common::Error::InvalidShape(
                ERR_HIDDEN_DIM_MISMATCH.to_owned(),
            ));
        }
    }
    let Some(layer) = model.layers.get(layer_idx) else {
        return Ok(CoalescedWaveBackend::CpuMoeReference);
    };
    if !layer.is_active() {
        return Ok(CoalescedWaveBackend::CpuMoeReference);
    }

    let mut flat_h = Vec::with_capacity(batch_m * hidden);
    for row in hidden_rows.iter() {
        flat_h.extend_from_slice(row);
    }
    let mut m_in_flat = vec![0.0_f32; batch_m * hidden];
    layer
        .post_attention_layernorm
        .forward_batch(&flat_h, batch_m, &mut m_in_flat);

    let is_cpu = model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some();

    let (mut delta, backend) = match &layer.mlp {
        MlpModule::Dense(dense) => {
            let mut delta = vec![0.0_f32; batch_m * hidden];
            dense.forward_batch(&m_in_flat, batch_m, &mut delta);
            (delta, CoalescedWaveBackend::CpuMoeReference)
        }
        MlpModule::Moe(moe) => {
            let routed = routed_per_session
                .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
            if !is_cpu
                && batch_m <= SMALL_M_MAX_BATCH
                && !moe.has_active_lora()
                && moe.swiglu_limit <= SWIGLU_LIMIT_DISABLED
                && !moe.effective_swiglu_variant().is_custom()
                && moe.router_bias.is_none()
                && !moe.has_expert_biases()
                && !moe.is_mxfp4_experts()
                && !model.requires_per_token_gpu_prefill()
                && let Some(delta) = try_gpu_gather_qmm_moe_layer(
                    model, layer_idx, moe, &m_in_flat, batch_m, routed,
                )?
            {
                (delta, CoalescedWaveBackend::GpuGatherQmmSmallM)
            } else {
                let delta = evaluate_cpu_moe_with_routes(moe, &m_in_flat, batch_m, hidden, routed)?;
                (delta, CoalescedWaveBackend::CpuMoeReference)
            }
        }
    };
    if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
        let mut normed_delta = vec![0.0_f32; batch_m * hidden];
        post_ffn.forward_batch(&delta, batch_m, &mut normed_delta);
        delta = normed_delta;
    }
    apply_residual_and_clip(model, hidden_rows, &delta, hidden);
    Ok(backend)
}

fn apply_residual_and_clip(
    model: &Model,
    hidden_rows: &mut [Vec<f32>],
    delta_flat: &[f32],
    hidden: usize,
) {
    let res_mult = model.residual_multiplier();
    for (m, row) in hidden_rows.iter_mut().enumerate() {
        if let Some(d_row) = delta_flat.get(m * hidden..(m + 1) * hidden) {
            for (v, &d) in row.iter_mut().zip(d_row.iter()) {
                *v += match res_mult {
                    Some(mult) => d * mult,
                    None => d,
                };
                if let Some(clip) = model.hidden_clip {
                    *v = if v.is_nan() {
                        0.0
                    } else {
                        v.clamp(-clip, clip)
                    };
                }
            }
        }
    }
}

fn evaluate_cpu_moe_with_routes(
    moe: &MoeBlock,
    m_in_flat: &[f32],
    batch_m: usize,
    hidden: usize,
    routed: &[Vec<(usize, f32)>],
) -> Result<Vec<f32>> {
    let mut out_flat = vec![0.0_f32; batch_m * hidden];
    let mut exp_out = vec![0.0_f32; hidden];
    let inter = moe.moe_intermediate_size;
    let mut gate_buf = vec![0.0_f32; inter];
    let mut up_buf = vec![0.0_f32; inter];
    let mut inter_buf = vec![0.0_f32; inter];
    let variant = moe.effective_swiglu_variant();
    for m in 0..batch_m {
        let x_row = m_in_flat
            .get(m * hidden..(m + 1) * hidden)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let out_row = out_flat
            .get_mut(m * hidden..(m + 1) * hidden)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        if moe.shared_gate_proj.out_features > 0 {
            moe.forward_shared(x_row, out_row);
        }
        if let Some(routes) = routed.get(m) {
            for &(eid, weight) in routes {
                if let Some(expert) = moe.experts.get(eid) {
                    expert.forward_with_scratch_variant(
                        x_row,
                        variant,
                        &mut gate_buf,
                        &mut up_buf,
                        &mut inter_buf,
                        &mut exp_out,
                    );
                    for (dst, &val) in out_row.iter_mut().zip(exp_out.iter()) {
                        *dst += weight * val;
                    }
                }
            }
        }
    }
    Ok(out_flat)
}

type WaveUnionMap = BTreeMap<u32, (u32, Vec<(usize, usize)>)>;

struct WaveSlotBuffers {
    union_map: WaveUnionMap,
    m_in_buf: TypedBuffer<f32>,
    mlp_out_buf: TypedBuffer<f32>,
    slot_m_in: Vec<TypedBuffer<f32>>,
    slot_w_bufs: Vec<TypedBuffer<f32>>,
    slot_exp_out: Vec<TypedBuffer<f32>>,
    slot_mlp_out: Vec<TypedBuffer<f32>>,
}

fn build_wave_slot_buffers(
    model: &Model,
    moe: &MoeBlock,
    m_in_flat: &[f32],
    batch_m: usize,
    routed: &[Vec<(usize, f32)>],
) -> Result<WaveSlotBuffers> {
    let ctx = model.context.as_ref();
    let hidden = model.config.hidden_size.max(1);
    let top_k = moe.top_k.max(1);
    let alloc_floats = |n: usize| {
        TypedBuffer::<f32>::storage(ctx, n.max(1)).map_err(|e| map_compute_error(model, &e))
    };

    let m_in_buf = alloc_floats(batch_m * hidden)?;
    m_in_buf
        .write(m_in_flat)
        .map_err(|e| map_compute_error(model, &e))?;
    let mlp_out_buf = alloc_floats(batch_m * hidden)?;
    let mut union_map: WaveUnionMap = BTreeMap::new();
    let mut slot_m_in = Vec::with_capacity(batch_m);
    let mut slot_w_bufs = Vec::with_capacity(batch_m);
    let mut slot_exp_out = Vec::with_capacity(batch_m);
    let mut slot_mlp_out = Vec::with_capacity(batch_m);

    for (m, routes) in routed.iter().enumerate() {
        let sb = alloc_floats(hidden)?;
        let row = m_in_flat
            .get(m * hidden..(m + 1) * hidden)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        sb.write(row).map_err(|e| map_compute_error(model, &e))?;
        slot_m_in.push(sb);

        let mut weights = vec![0.0_f32; top_k];
        for (k_pos, &(eid, w)) in routes.iter().take(top_k).enumerate() {
            if let Some(ws) = weights.get_mut(k_pos) {
                *ws = w;
            }
            if eid < moe.num_experts {
                let eid_u32 = dim_u32(eid)?;
                let entry = union_map
                    .entry(eid_u32)
                    .or_insert_with(|| (0u32, Vec::new()));
                entry.0 |= 1u32 << m;
                entry.1.push((m, k_pos));
            }
        }
        let wb = alloc_floats(top_k)?;
        wb.write(&weights)
            .map_err(|e| map_compute_error(model, &e))?;
        slot_w_bufs.push(wb);
        let eb = alloc_floats(top_k * hidden)?;
        eb.write(&vec![0.0_f32; top_k * hidden])
            .map_err(|e| map_compute_error(model, &e))?;
        slot_exp_out.push(eb);
        let mb = alloc_floats(hidden)?;
        mb.write(&vec![0.0_f32; hidden])
            .map_err(|e| map_compute_error(model, &e))?;
        slot_mlp_out.push(mb);
    }

    Ok(WaveSlotBuffers {
        union_map,
        m_in_buf,
        mlp_out_buf,
        slot_m_in,
        slot_w_bufs,
        slot_exp_out,
        slot_mlp_out,
    })
}

fn record_wave_shared_expert(
    cmd: &mut CommandStream,
    lctx: &BatchedLinearCtx<'_>,
    (moe, mw): (&MoeBlock, &MoeWeights),
    wb: &WaveSlotBuffers,
    batch_m: usize,
) -> Result<()> {
    let shared_inter = moe.shared_gate_proj.out_features;
    if shared_inter == 0 {
        return Ok(());
    }
    let model = lctx.model;
    let ctx = model.context.as_ref();
    let hidden = model.config.hidden_size;
    let hidden_bytes = (hidden as u64) * BYTES_PER_F32;
    let alloc_floats = |n: usize| {
        TypedBuffer::<f32>::storage(ctx, n.max(1)).map_err(|e| map_compute_error(model, &e))
    };
    let tile_a = alloc_floats(batch_m * hidden.max(shared_inter))?;
    let tile_b = alloc_floats(batch_m * hidden.max(shared_inter))?;
    let shared_gate_buf = alloc_floats(batch_m * shared_inter)?;
    let shared_up_buf = alloc_floats(batch_m * shared_inter)?;
    let shared_act_buf = alloc_floats(batch_m * shared_inter)?;

    for (meta, w, dst) in [
        (&moe.shared_gate_proj, &mw.shared_gate, &shared_gate_buf),
        (&moe.shared_up_proj, &mw.shared_up, &shared_up_buf),
    ] {
        dispatch_batched_linear_rows(
            cmd,
            lctx,
            meta,
            w,
            &BatchedLinearBuffers {
                in_batch: &wb.m_in_buf,
                out_batch: dst,
                tile_in: &tile_a,
                tile_out: &tile_b,
            },
            batch_m,
        )?;
    }
    let act_p = SwigluParams {
        num_elements: dim_u32(batch_m * shared_inter)?,
        mode: SWIGLU_MODE_SILU_MUL,
    };
    dispatch_elem(
        cmd,
        model,
        lctx.gpu.kernels.swiglu.as_ref(),
        batch_m * shared_inter,
        &[&shared_gate_buf, &shared_up_buf, &shared_act_buf],
        bytemuck::bytes_of(&act_p),
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    dispatch_batched_linear_rows(
        cmd,
        lctx,
        &moe.shared_down_proj,
        &mw.shared_down,
        &BatchedLinearBuffers {
            in_batch: &shared_act_buf,
            out_batch: &wb.mlp_out_buf,
            tile_in: &tile_a,
            tile_out: &tile_b,
        },
        batch_m,
    )?;
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    for (m, s_out) in wb.slot_mlp_out.iter().enumerate() {
        cmd.copy_buffer_offsets(
            &wb.mlp_out_buf,
            (m as u64) * hidden_bytes,
            s_out,
            0,
            hidden_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .and_then(|()| cmd.submit_and_wait())
        .and_then(|()| cmd.reset())
        .map_err(|e| map_compute_error(model, &e))
}

fn dispatch_small_m_quant_gather(
    cmd: &mut CommandStream,
    model: &Model,
    gather_kernel: &dyn ComputeKernel,
    grid: Dispatch,
    (in_buf, slots_buf, masks_buf, dst_buf): (
        &TypedBuffer<f32>,
        &TypedBuffer<u32>,
        &TypedBuffer<u32>,
        &TypedBuffer<f32>,
    ),
    ew: &flm_model::model::graph_weights::DeviceQuantWeights,
    params: &GatherQmmSmallMParams,
) -> Result<()> {
    let recorded = match &ew.scale_bias {
        flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => cmd
            .dispatch_with(
                gather_kernel,
                grid,
                &[
                    in_buf,
                    slots_buf,
                    masks_buf,
                    ew.w_q.as_ref(),
                    packed_sb.as_ref(),
                    dst_buf,
                ],
                bytemuck::bytes_of(params),
            ),
        flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
            cmd.dispatch_with(
                gather_kernel,
                grid,
                &[
                    in_buf,
                    slots_buf,
                    masks_buf,
                    ew.w_q.as_ref(),
                    scales,
                    biases,
                    dst_buf,
                ],
                bytemuck::bytes_of(params),
            )
        }
        flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
            return Err(flm_common::Error::Config(
                "gather_qmm_small_m does not support MXFP4 scale buffers".to_owned(),
            ));
        }
    };
    recorded.map_err(|e| map_compute_error(model, &e))
}

fn dispatch_wave_routed_union(
    cmd: &mut CommandStream,
    (model, gpu, gather_kernel): (&Model, &GpuDecodeState, &dyn ComputeKernel),
    (moe, mw): (&MoeBlock, &MoeWeights),
    wb: &WaveSlotBuffers,
    batch_m: usize,
) -> Result<()> {
    if wb.union_map.is_empty() {
        return Ok(());
    }
    let ctx = model.context.as_ref();
    let hidden = model.config.hidden_size;
    let hidden_bytes = (hidden as u64) * BYTES_PER_F32;
    let moe_inter = moe.moe_intermediate_size.max(1);
    let alloc_floats = |n: usize| {
        TypedBuffer::<f32>::storage(ctx, n.max(1)).map_err(|e| map_compute_error(model, &e))
    };
    let alloc_words = |n: usize| {
        TypedBuffer::<u32>::storage(ctx, n.max(1)).map_err(|e| map_compute_error(model, &e))
    };

    let unique_ids: Vec<u32> = wb.union_map.keys().copied().collect();
    let masks: Vec<u32> = wb.union_map.values().map(|(mask, _)| *mask).collect();
    let num_unique = unique_ids.len();
    let u_slots_buf = alloc_words(num_unique)?;
    let u_masks_buf = alloc_words(num_unique)?;
    u_slots_buf
        .write(&unique_ids)
        .map_err(|e| map_compute_error(model, &e))?;
    u_masks_buf
        .write(&masks)
        .map_err(|e| map_compute_error(model, &e))?;

    let routed_gate_buf = alloc_floats(batch_m * num_unique * moe_inter)?;
    let routed_up_buf = alloc_floats(batch_m * num_unique * moe_inter)?;
    let routed_act_buf = alloc_floats(batch_m * num_unique * moe_inter)?;
    let gp = GatherQmmSmallMParams {
        m_tokens: dim_u32(batch_m)?,
        out_features: dim_u32(moe_inter)?,
        in_features: dim_u32(hidden)?,
        num_unique_experts: dim_u32(num_unique)?,
        overflow_slot_idx: dim_u32(moe.num_experts)?,
    };
    debug_assert_eq!(gather_kernel.id(), ID_GATHER_QMM_SMALL_M);
    for (ew, dst) in [
        (&mw.experts_gate, &routed_gate_buf),
        (&mw.experts_up, &routed_up_buf),
    ] {
        let grid = Dispatch::new(gp.out_features, gp.num_unique_experts, 1);
        dispatch_small_m_quant_gather(
            cmd,
            model,
            gather_kernel,
            grid,
            (&wb.m_in_buf, &u_slots_buf, &u_masks_buf, dst),
            ew,
            &gp,
        )?;
    }
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    let act_p = SwigluParams {
        num_elements: dim_u32(batch_m * num_unique * moe_inter)?,
        mode: SWIGLU_MODE_SILU_MUL,
    };
    dispatch_elem(
        cmd,
        model,
        gpu.kernels.swiglu.as_ref(),
        batch_m * num_unique * moe_inter,
        &[&routed_gate_buf, &routed_up_buf, &routed_act_buf],
        bytemuck::bytes_of(&act_p),
    )?;
    cmd.submit_and_wait()
        .and_then(|()| cmd.reset())
        .map_err(|e| map_compute_error(model, &e))?;

    let single_slot = alloc_words(1)?;
    let single_mask = alloc_words(1)?;
    let down_in = alloc_floats(batch_m * moe_inter)?;
    let down_out = alloc_floats(batch_m * hidden)?;
    let moe_inter_bytes = (moe_inter as u64) * BYTES_PER_F32;
    let out_stride_bytes = (num_unique as u64) * moe_inter_bytes;

    for (u_idx, (&eid, (_, slot_positions))) in wb.union_map.iter().enumerate() {
        let active_count = slot_positions.len();
        if active_count == 0 {
            continue;
        }
        single_slot
            .write(&[eid])
            .map_err(|e| map_compute_error(model, &e))?;
        let mask_val = if active_count >= 32 {
            u32::MAX
        } else {
            (1u32 << active_count) - 1
        };
        single_mask
            .write(&[mask_val])
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        for (local_r, &(m_idx, _)) in slot_positions.iter().enumerate() {
            let src_off = (m_idx as u64) * out_stride_bytes + (u_idx as u64) * moe_inter_bytes;
            cmd.copy_buffer_offsets(
                &routed_act_buf,
                src_off,
                &down_in,
                (local_r as u64) * moe_inter_bytes,
                moe_inter_bytes,
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;
        let dp = GatherQmmSmallMParams {
            m_tokens: dim_u32(active_count)?,
            out_features: dim_u32(hidden)?,
            in_features: dim_u32(moe_inter)?,
            num_unique_experts: SINGLE_ROW_U32,
            overflow_slot_idx: dim_u32(moe.num_experts)?,
        };
        let down_grid = Dispatch::new(dp.out_features, SINGLE_ROW_U32, 1);
        dispatch_small_m_quant_gather(
            cmd,
            model,
            gather_kernel,
            down_grid,
            (&down_in, &single_slot, &single_mask, &down_out),
            &mw.experts_down,
            &dp,
        )?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        for (local_r, &(m_idx, k_pos)) in slot_positions.iter().enumerate() {
            let s_exp = wb
                .slot_exp_out
                .get(m_idx)
                .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
            cmd.copy_buffer_offsets(
                &down_out,
                (local_r as u64) * hidden_bytes,
                s_exp,
                (k_pos as u64) * hidden_bytes,
                hidden_bytes,
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .and_then(|()| cmd.submit_and_wait())
            .and_then(|()| cmd.reset())
            .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}

fn try_gpu_gather_qmm_moe_layer(
    model: &Model,
    layer_idx: usize,
    moe: &MoeBlock,
    m_in_flat: &[f32],
    batch_m: usize,
    routed: &[Vec<(usize, f32)>],
) -> Result<Option<Vec<f32>>> {
    let gpu = GpuDecodeState::new(model)?;
    let lw = gpu.weights.layer(LayerIdx::new(layer_idx))?;
    let MlpWeights::Moe(ref mw) = lw.mlp else {
        return Ok(None);
    };
    if mw.is_streaming {
        return Ok(None);
    }
    let hidden = model.config.hidden_size;
    let hidden_bytes = (hidden as u64) * BYTES_PER_F32;
    let shared_inter = moe.shared_gate_proj.out_features;
    let expert_gs = match moe.experts.first() {
        Some(exp) if exp.gate_proj.group_size > 0 => exp.gate_proj.group_size,
        Some(_) | None => model.lm_head.group_size,
    };
    let quant_gs_u32 = dim_u32(expert_gs)?;
    let tile_m_u32 = dim_u32(SMALL_M_MAX_BATCH)?;
    let is_cpu = model.context.as_any().is::<flm_ops::CpuDevice>();
    let gather_kernel = if is_cpu {
        gpu.kernels
            .gather_qmm_small_m_variant(tile_m_u32, quant_gs_u32)?
    } else {
        gpu.kernels
            .gather_qmm_small_m_packed_variant(tile_m_u32, quant_gs_u32)?
    };
    let lctx = BatchedLinearCtx { model, gpu: &gpu };

    let wb = build_wave_slot_buffers(model, moe, m_in_flat, batch_m, routed)?;
    let mut cmd = CommandStream::new(Arc::clone(&model.context));
    cmd.reset().map_err(|e| map_compute_error(model, &e))?;

    record_wave_shared_expert(&mut cmd, &lctx, (moe, mw), &wb, batch_m)?;
    dispatch_wave_routed_union(
        &mut cmd,
        (model, &gpu, gather_kernel.as_ref()),
        (moe, mw),
        &wb,
        batch_m,
    )?;

    let shared_gate_bind: &dyn Binding = match mw.shared_expert_gate.as_ref() {
        Some(b) => b,
        None => &mw.router_gate,
    };
    let combine_params = MoeCombineParams {
        total_tokens: SINGLE_ROW_U32,
        top_k: dim_u32(moe.top_k.max(1))?,
        hidden_dim: dim_u32(hidden)?,
        add_to_output: if shared_inter > 0 {
            MODE_ACCUMULATE_SHARED
        } else {
            MODE_OVERWRITE_NO_SHARED
        },
        use_shared_gate: u32::from(mw.shared_expert_gate.is_some()),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    for m in 0..batch_m {
        let exp_b = wb
            .slot_exp_out
            .get(m)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let rw_b = wb
            .slot_w_bufs
            .get(m)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let mlp_out_slot = wb
            .slot_mlp_out
            .get(m)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let norm_in_slot = wb
            .slot_m_in
            .get(m)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        dispatch_elem(
            &mut cmd,
            model,
            gpu.kernels.moe_combine.as_ref(),
            hidden,
            &[exp_b, rw_b, mlp_out_slot, norm_in_slot, shared_gate_bind],
            bytemuck::bytes_of(&combine_params),
        )?;
    }
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    for (m, s_out) in wb.slot_mlp_out.iter().enumerate() {
        cmd.copy_buffer_offsets(
            s_out,
            0,
            &wb.mlp_out_buf,
            (m as u64) * hidden_bytes,
            hidden_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .and_then(|()| cmd.submit_and_wait())
        .map_err(|e| map_compute_error(model, &e))?;

    let out_vec = wb
        .mlp_out_buf
        .read()
        .map_err(|e| map_compute_error(model, &e))?;
    Ok(Some(out_vec))
}

/// Project `batch_m` post-layer hidden states through `model.norm` and `model.lm_head` (`L172.C.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if row dimensions mismatch or GPU execution fails.
pub fn project_coalesced_wave_lm_head(
    model: &Model,
    hidden_rows: &[Vec<f32>],
) -> Result<Vec<Vec<f32>>> {
    let batch_m = hidden_rows.len();
    if batch_m == 0 {
        return Err(flm_common::Error::InvalidShape(ERR_EMPTY_WAVE.to_owned()));
    }
    let hidden = model.config.hidden_size;
    let vocab = model.config.vocab_size;
    let mut flat_h = Vec::with_capacity(batch_m * hidden);
    for row in hidden_rows {
        if row.len() != hidden {
            return Err(flm_common::Error::InvalidShape(
                ERR_HIDDEN_DIM_MISMATCH.to_owned(),
            ));
        }
        flat_h.extend_from_slice(row);
    }

    let is_cpu = model
        .context
        .as_ref()
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_some();

    let mut flat_logits = if !is_cpu
        && batch_m <= SMALL_M_MAX_BATCH
        && model.lm_head_lora.is_none()
        && !model.norm.has_lowrank_gate()
        && !model.requires_per_token_gpu_prefill()
    {
        let gpu = GpuDecodeState::new(model)?;
        let ctx = model.context.as_ref();
        let alloc_floats = |n: usize| {
            TypedBuffer::<f32>::storage(ctx, n.max(1)).map_err(|e| map_compute_error(model, &e))
        };
        let h_buf = alloc_floats(batch_m * hidden)?;
        h_buf
            .write(&flat_h)
            .map_err(|e| map_compute_error(model, &e))?;
        let norm_buf = alloc_floats(batch_m * hidden)?;
        let logits_buf = alloc_floats(batch_m * vocab)?;
        let tile_a = alloc_floats(batch_m * vocab.max(hidden))?;
        let tile_b = alloc_floats(batch_m * vocab.max(hidden))?;
        let lctx = BatchedLinearCtx { model, gpu: &gpu };
        let mut cmd = CommandStream::new(Arc::clone(&model.context));
        cmd.reset().map_err(|e| map_compute_error(model, &e))?;
        model.norm.record_rows(
            &mut cmd,
            gpu.kernels.rmsnorm.as_ref(),
            &h_buf,
            gpu.weights.final_norm(),
            &norm_buf,
            batch_m,
        )?;
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        dispatch_batched_linear_rows(
            &mut cmd,
            &lctx,
            &model.lm_head,
            gpu.weights.lm_head(),
            &BatchedLinearBuffers {
                in_batch: &norm_buf,
                out_batch: &logits_buf,
                tile_in: &tile_a,
                tile_out: &tile_b,
            },
            batch_m,
        )?;
        cmd.submit_and_wait()
            .map_err(|e| map_compute_error(model, &e))?;
        logits_buf
            .read()
            .map_err(|e| map_compute_error(model, &e))?
    } else {
        let mut normed = vec![0.0_f32; batch_m * hidden];
        model.norm.forward_batch(&flat_h, batch_m, &mut normed);
        let mut logits = vec![0.0_f32; batch_m * vocab];
        model.lm_head.forward_batch(&normed, batch_m, &mut logits);
        if let Some(ref lora) = model.lm_head_lora {
            for (norm_row, logit_row) in normed
                .chunks_exact(hidden)
                .zip(logits.chunks_exact_mut(vocab))
            {
                lora.apply(norm_row, logit_row);
            }
        }
        logits
    };

    model.apply_final_logit_softcap(&mut flat_logits);

    Ok(flat_logits
        .chunks_exact(vocab)
        .map(<[f32]>::to_vec)
        .collect())
}
