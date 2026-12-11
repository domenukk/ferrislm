//! Batched GPU Dense and deduplicated `MoE` MLP across `M` lockstep slots (`L172.C.2`).

use flm_common::{LayerIdx, Result};
use flm_model::{
    model::graph_weights::{DenseWeights, MoeWeights},
    modules::{DenseMlp, MoeBlock},
};
use flm_ops::kernels::{
    elementwise::{ElementwiseParams, SWIGLU_MODE_GEGLU_MUL, SWIGLU_MODE_SILU_MUL, SwigluParams},
    moe::MoeCombineParams,
    sampling::{GatherQmmSmallMParams, ID_GATHER_QMM_SMALL_M},
};
use gpu_compute::{Binding, CommandStream, Dispatch, Stage};

use super::{
    BYTES_PER_F32, BYTES_PER_U32, ERR_SLICE_OOB, LockstepExecCtx, LockstepGpuScratch,
    SINGLE_ROW_U32, dim_u32, dispatch_elementwise,
};
use crate::{
    decode::{
        HeterogeneousBranchSlot,
        helpers::{forward_params, map_compute_error},
    },
    speculative::gpu_verify::{BatchedLinearBuffers, dispatch_batched_linear_rows},
};

const MODE_ACCUMULATE_SHARED: u32 = 1;
const MODE_OVERWRITE_NO_SHARED: u32 = 0;
const U32_BIT_WIDTH: usize = u32::BITS as usize;

pub(super) fn record_lockstep_dense_mlp(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &LockstepGpuScratch,
    (dense, dw): (&DenseMlp, &DenseWeights),
) -> Result<()> {
    let model = ctx.model;
    let m = ctx.active_m;
    let lctx = ctx.linear_ctx();
    let total_inter = m * dense.intermediate_size;
    let total_hidden = m * dense.hidden_size;

    for (meta, w, dst) in [
        (&dense.gate_proj, &dw.gate, &sc.dense_gate_batch),
        (&dense.up_proj, &dw.up, &sc.dense_up_batch),
    ] {
        dispatch_batched_linear_rows(
            cmd,
            &lctx,
            meta,
            w,
            &BatchedLinearBuffers {
                in_batch: &sc.m_in_batch_buf,
                out_batch: dst,
                tile_in: &sc.tile_a_buf,
                tile_out: &sc.tile_b_buf,
            },
            m,
        )?;
    }
    let act_params = SwigluParams {
        num_elements: dim_u32(total_inter)?,
        mode: if dense.use_geglu {
            SWIGLU_MODE_GEGLU_MUL
        } else {
            SWIGLU_MODE_SILU_MUL
        },
    };
    dispatch_elementwise(
        cmd,
        model,
        ctx.gpu.kernels.swiglu.as_ref(),
        total_inter,
        &[
            &sc.dense_gate_batch,
            &sc.dense_up_batch,
            &sc.dense_act_batch,
        ],
        bytemuck::bytes_of(&act_params),
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;

    dispatch_batched_linear_rows(
        cmd,
        &lctx,
        &dense.down_proj,
        &dw.down,
        &BatchedLinearBuffers {
            in_batch: &sc.dense_act_batch,
            out_batch: &sc.dense_out_batch,
            tile_in: &sc.tile_a_buf,
            tile_out: &sc.tile_b_buf,
        },
        m,
    )?;
    let add_params = ElementwiseParams {
        num_elements: dim_u32(total_hidden)?,
        alpha: 0.0,
    };
    dispatch_elementwise(
        cmd,
        model,
        ctx.gpu.kernels.add.as_ref(),
        total_hidden,
        &[&sc.dense_out_batch, &sc.h_batch_buf],
        bytemuck::bytes_of(&add_params),
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    if let Some(clip) = model.hidden_clip {
        let clip_params = ElementwiseParams {
            num_elements: dim_u32(total_hidden)?,
            alpha: clip,
        };
        dispatch_elementwise(
            cmd,
            model,
            ctx.gpu.kernels.clip_nan_guard_inplace.as_ref(),
            total_hidden,
            &[&sc.h_batch_buf, &ctx.gpu.clip_counter_buf],
            bytemuck::bytes_of(&clip_params),
        )?;
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}

fn collect_moe_expert_union(
    ctx: &LockstepExecCtx<'_>,
    sc: &mut LockstepGpuScratch,
    moe: &MoeBlock,
    layer_idx: usize,
    slots: &mut [HeterogeneousBranchSlot<'_>],
) -> Result<usize> {
    let model = ctx.model;
    let m = ctx.active_m;
    let top_k = moe.top_k.max(1);
    let num_experts_u32 = dim_u32(moe.num_experts)?;
    let total_router_ids = m * top_k;
    let flat_router_ids = sc
        .host_router_idx_batch
        .get_mut(..total_router_ids)
        .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
    sc.moe_router_idx_batch
        .read_into(flat_router_ids)
        .map_err(|e| map_compute_error(model, &e))?;

    sc.host_moe_pairs.clear();
    sc.host_moe_unique_ids.clear();
    sc.host_moe_masks.clear();
    sc.host_moe_group_ranges.clear();

    let num_layers = model.layers.len();
    for (slot_i, slot) in slots.iter_mut().enumerate() {
        let slot_ids = sc
            .host_router_idx_batch
            .get(slot_i * top_k..(slot_i + 1) * top_k)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        if slot.state.model_state.prev_topk.len() < num_layers {
            slot.state.model_state.prev_topk.resize(num_layers, None);
        }
        if slot.state.model_state.prev_prev_topk.len() < num_layers {
            slot.state
                .model_state
                .prev_prev_topk
                .resize(num_layers, None);
        }
        if let (Some(prev_slot), Some(prev_prev_slot)) = (
            slot.state.model_state.prev_topk.get_mut(layer_idx),
            slot.state.model_state.prev_prev_topk.get_mut(layer_idx),
        ) {
            std::mem::swap(prev_prev_slot, prev_slot);
            let recycled = prev_slot.get_or_insert_with(|| Vec::with_capacity(slot_ids.len()));
            recycled.clear();
            recycled.extend(slot_ids.iter().map(|&e| e as usize));
        }
        for (k_pos, &eid) in slot_ids.iter().enumerate() {
            if eid < num_experts_u32 {
                sc.host_moe_pairs.push((eid, slot_i, k_pos));
            }
        }
    }

    sc.host_moe_pairs.sort_unstable();
    let total_pairs = sc.host_moe_pairs.len();
    let mut run_start = 0usize;
    while run_start < total_pairs {
        let Some(&(eid, _, _)) = sc.host_moe_pairs.get(run_start) else {
            break;
        };
        let mut mask = 0u32;
        let mut run_end = run_start;
        while let Some(&(cur_eid, slot_i, _)) = sc.host_moe_pairs.get(run_end) {
            if cur_eid != eid {
                break;
            }
            mask |= 1u32 << slot_i;
            run_end += 1;
        }
        sc.host_moe_unique_ids.push(eid);
        sc.host_moe_masks.push(mask);
        sc.host_moe_group_ranges.push((run_start, run_end));
        run_start = run_end;
    }
    Ok(sc.host_moe_unique_ids.len())
}

fn upload_moe_expert_union_tables(
    model: &flm_model::model::Model,
    sc: &mut LockstepGpuScratch,
) -> Result<()> {
    sc.moe_unique_slots
        .write(&sc.host_moe_unique_ids)
        .map_err(|e| map_compute_error(model, &e))?;
    sc.moe_token_mask
        .write(&sc.host_moe_masks)
        .map_err(|e| map_compute_error(model, &e))?;

    sc.host_moe_down_masks.clear();
    for &(start, end) in &sc.host_moe_group_ranges {
        let active_count = end.saturating_sub(start);
        let full_mask = if active_count >= U32_BIT_WIDTH {
            u32::MAX
        } else {
            (1u32 << active_count) - 1
        };
        sc.host_moe_down_masks.push(full_mask);
    }
    sc.moe_down_masks
        .write(&sc.host_moe_down_masks)
        .map_err(|e| map_compute_error(model, &e))
}

fn record_moe_down_dispatch(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &LockstepGpuScratch,
    (moe, mw): (&MoeBlock, &MoeWeights),
    active_count: usize,
) -> Result<()> {
    let model = ctx.model;
    let hidden = model.config.hidden_size;
    let moe_inter = moe.moe_intermediate_size;
    let dp = GatherQmmSmallMParams {
        m_tokens: dim_u32(active_count)?,
        out_features: dim_u32(hidden)?,
        in_features: dim_u32(moe_inter)?,
        num_unique_experts: SINGLE_ROW_U32,
        overflow_slot_idx: dim_u32(moe.num_experts)?,
    };
    let down_grid = Dispatch::new(dp.out_features, SINGLE_ROW_U32, 1);
    let down_res = match &mw.experts_down.scale_bias {
        flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => cmd
            .dispatch_with(
                ctx.gather_qmm_kernel,
                down_grid,
                &[
                    &sc.moe_down_in,
                    &sc.moe_down_slot_buf,
                    &sc.moe_down_mask_buf,
                    mw.experts_down.w_q.as_ref(),
                    packed_sb.as_ref(),
                    &sc.moe_down_out,
                ],
                bytemuck::bytes_of(&dp),
            ),
        flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
            cmd.dispatch_with(
                ctx.gather_qmm_kernel,
                down_grid,
                &[
                    &sc.moe_down_in,
                    &sc.moe_down_slot_buf,
                    &sc.moe_down_mask_buf,
                    mw.experts_down.w_q.as_ref(),
                    scales,
                    biases,
                    &sc.moe_down_out,
                ],
                bytemuck::bytes_of(&dp),
            )
        }
        flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
            return Err(flm_common::Error::Config(
                "lockstep GPU MoE down_proj does not support MXFP4 scale buffers".to_owned(),
            ));
        }
    };
    down_res
        .and_then(|()| cmd.barrier(Stage::Compute, Stage::Transfer))
        .map_err(|e| map_compute_error(model, &e))
}

fn dispatch_moe_expert_union_projections(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &mut LockstepGpuScratch,
    (moe, mw): (&MoeBlock, &MoeWeights),
) -> Result<()> {
    let model = ctx.model;
    let m = ctx.active_m;
    let hidden = model.config.hidden_size;
    let hidden_bytes = (hidden as u64) * BYTES_PER_F32;
    let moe_inter = moe.moe_intermediate_size;
    let moe_inter_bytes = (moe_inter as u64) * BYTES_PER_F32;
    let num_unique = sc.host_moe_unique_ids.len();
    upload_moe_expert_union_tables(model, sc)?;

    let gp = GatherQmmSmallMParams {
        m_tokens: dim_u32(m)?,
        out_features: dim_u32(moe_inter)?,
        in_features: dim_u32(hidden)?,
        num_unique_experts: dim_u32(num_unique)?,
        overflow_slot_idx: dim_u32(moe.num_experts)?,
    };
    debug_assert_eq!(ctx.gather_qmm_kernel.id(), ID_GATHER_QMM_SMALL_M);
    for (ew, out_buf) in [
        (&mw.experts_gate, &sc.moe_routed_gate),
        (&mw.experts_up, &sc.moe_routed_up),
    ] {
        let grid = Dispatch::new(gp.out_features, gp.num_unique_experts, 1);
        let recorded = match &ew.scale_bias {
            flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => cmd
                .dispatch_with(
                    ctx.gather_qmm_kernel,
                    grid,
                    &[
                        &sc.m_in_batch_buf,
                        &sc.moe_unique_slots,
                        &sc.moe_token_mask,
                        ew.w_q.as_ref(),
                        packed_sb.as_ref(),
                        out_buf,
                    ],
                    bytemuck::bytes_of(&gp),
                ),
            flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 {
                scales,
                biases,
            } => cmd.dispatch_with(
                ctx.gather_qmm_kernel,
                grid,
                &[
                    &sc.m_in_batch_buf,
                    &sc.moe_unique_slots,
                    &sc.moe_token_mask,
                    ew.w_q.as_ref(),
                    scales,
                    biases,
                    out_buf,
                ],
                bytemuck::bytes_of(&gp),
            ),
            flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    "lockstep GPU MoE gate/up does not support MXFP4 scale buffers".to_owned(),
                ));
            }
        };
        recorded.map_err(|e| map_compute_error(model, &e))?;
    }
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    let total_routed_inter = m * num_unique * moe_inter;
    let act_params = SwigluParams {
        num_elements: dim_u32(total_routed_inter)?,
        mode: SWIGLU_MODE_SILU_MUL,
    };
    dispatch_elementwise(
        cmd,
        model,
        ctx.gpu.kernels.swiglu.as_ref(),
        total_routed_inter,
        &[&sc.moe_routed_gate, &sc.moe_routed_up, &sc.moe_routed_act],
        bytemuck::bytes_of(&act_params),
    )?;
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;

    let out_stride_bytes = (num_unique as u64) * moe_inter_bytes;
    let mut first_active_count = 0usize;
    for (u_idx, &(start, end)) in sc.host_moe_group_ranges.iter().enumerate() {
        let slot_positions = sc
            .host_moe_pairs
            .get(start..end)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let active_count = slot_positions.len();
        if active_count == 0 {
            continue;
        }
        if first_active_count == 0 {
            first_active_count = active_count;
        }
        let u_off = (u_idx as u64) * BYTES_PER_U32;
        cmd.copy_buffer_offsets(
            &sc.moe_unique_slots,
            u_off,
            &sc.moe_down_slot_buf,
            0,
            BYTES_PER_U32,
        )
        .and_then(|()| {
            cmd.copy_buffer_offsets(
                &sc.moe_down_masks,
                u_off,
                &sc.moe_down_mask_buf,
                0,
                BYTES_PER_U32,
            )
        })
        .map_err(|e| map_compute_error(model, &e))?;

        for (local_r, &(_, slot_i, _)) in slot_positions.iter().enumerate() {
            let src_off = (slot_i as u64) * out_stride_bytes + (u_idx as u64) * moe_inter_bytes;
            cmd.copy_buffer_offsets(
                &sc.moe_routed_act,
                src_off,
                &sc.moe_down_in,
                (local_r as u64) * moe_inter_bytes,
                moe_inter_bytes,
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;

        record_moe_down_dispatch(cmd, ctx, sc, (moe, mw), active_count)?;

        for (local_r, &(_, slot_i, k_pos)) in slot_positions.iter().enumerate() {
            let slot_exp_out = sc
                .slot_expert_out_bufs
                .get(slot_i)
                .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
            cmd.copy_buffer_offsets(
                &sc.moe_down_out,
                (local_r as u64) * hidden_bytes,
                slot_exp_out,
                (k_pos as u64) * hidden_bytes,
                hidden_bytes,
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier(Stage::Transfer, Stage::Transfer)
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .map_err(|e| map_compute_error(model, &e))?;
    }
    if !sc.moe_hazard_capacity_primed && first_active_count > 0 && num_unique < sc.max_union {
        for _ in num_unique..sc.max_union {
            cmd.copy_buffer_offsets(
                &sc.moe_unique_slots,
                0,
                &sc.moe_down_slot_buf,
                0,
                BYTES_PER_U32,
            )
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.moe_down_masks,
                    0,
                    &sc.moe_down_mask_buf,
                    0,
                    BYTES_PER_U32,
                )
            })
            .map_err(|e| map_compute_error(model, &e))?;
            for local_r in 0..m {
                cmd.copy_buffer_offsets(
                    &sc.moe_routed_act,
                    0,
                    &sc.moe_down_in,
                    (local_r as u64) * moe_inter_bytes,
                    moe_inter_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| map_compute_error(model, &e))?;
            record_moe_down_dispatch(cmd, ctx, sc, (moe, mw), first_active_count)?;
            for local_r in 0..m {
                cmd.copy_buffer_offsets(
                    &sc.moe_down_out,
                    (local_r as u64) * hidden_bytes,
                    &sc.tile_b_buf,
                    (local_r as u64) * hidden_bytes,
                    hidden_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            cmd.barrier(Stage::Transfer, Stage::Transfer)
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| map_compute_error(model, &e))?;
        }
    }
    Ok(())
}

fn record_moe_shared_expert_batch(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &LockstepGpuScratch,
    (moe, mw): (&MoeBlock, &MoeWeights),
) -> Result<()> {
    let shared_inter = moe.shared_gate_proj.out_features;
    if shared_inter == 0 {
        return Ok(());
    }
    let model = ctx.model;
    let m = ctx.active_m;
    let hidden_bytes = (model.config.hidden_size as u64) * BYTES_PER_F32;
    let lctx = ctx.linear_ctx();

    for (meta, w, dst) in [
        (&moe.shared_gate_proj, &mw.shared_gate, &sc.dense_gate_batch),
        (&moe.shared_up_proj, &mw.shared_up, &sc.dense_up_batch),
    ] {
        dispatch_batched_linear_rows(
            cmd,
            &lctx,
            meta,
            w,
            &BatchedLinearBuffers {
                in_batch: &sc.m_in_batch_buf,
                out_batch: dst,
                tile_in: &sc.tile_a_buf,
                tile_out: &sc.tile_b_buf,
            },
            m,
        )?;
    }
    let act_params = SwigluParams {
        num_elements: dim_u32(m * shared_inter)?,
        mode: SWIGLU_MODE_SILU_MUL,
    };
    dispatch_elementwise(
        cmd,
        model,
        ctx.gpu.kernels.swiglu.as_ref(),
        m * shared_inter,
        &[
            &sc.dense_gate_batch,
            &sc.dense_up_batch,
            &sc.dense_act_batch,
        ],
        bytemuck::bytes_of(&act_params),
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    dispatch_batched_linear_rows(
        cmd,
        &lctx,
        &moe.shared_down_proj,
        &mw.shared_down,
        &BatchedLinearBuffers {
            in_batch: &sc.dense_act_batch,
            out_batch: &sc.moe_mlp_out_batch,
            tile_in: &sc.tile_a_buf,
            tile_out: &sc.tile_b_buf,
        },
        m,
    )?;
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    for (slot_i, slot_mlp_out) in sc.slot_mlp_out_bufs.iter().take(m).enumerate() {
        cmd.copy_buffer_offsets(
            &sc.moe_mlp_out_batch,
            (slot_i as u64) * hidden_bytes,
            slot_mlp_out,
            0,
            hidden_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .map_err(|e| map_compute_error(model, &e))
}

pub(super) fn execute_lockstep_moe_mlp(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &mut LockstepGpuScratch,
    (moe, mw, layer_idx): (&MoeBlock, &MoeWeights, usize),
    slots: &mut [HeterogeneousBranchSlot<'_>],
) -> Result<()> {
    let model = ctx.model;
    let m = ctx.active_m;
    let hidden = model.config.hidden_size;
    let hidden_bytes = (hidden as u64) * BYTES_PER_F32;
    let top_k = moe.top_k.max(1);
    let top_k_bytes = (top_k as u64) * BYTES_PER_U32;
    let idx = LayerIdx::new(layer_idx);

    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    for (slot_i, slot_m_in) in sc.slot_m_in_bufs.iter().take(m).enumerate() {
        cmd.copy_buffer_offsets(
            &sc.m_in_batch_buf,
            (slot_i as u64) * hidden_bytes,
            slot_m_in,
            0,
            hidden_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .map_err(|e| map_compute_error(model, &e))?;

    for (slot_i, slot) in slots.iter().enumerate() {
        let m_in_buf = sc
            .slot_m_in_bufs
            .get(slot_i)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let idx_buf = sc
            .slot_idx_bufs
            .get(slot_i)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let w_buf = sc
            .slot_w_bufs
            .get(slot_i)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let params = forward_params(
            ctx.gpu,
            &slot.state.model_state,
            model.hidden_clip,
            None,
            None,
        );
        model.record_token_router(cmd, &params, idx, m_in_buf, (idx_buf, w_buf))?;
    }

    record_moe_shared_expert_batch(cmd, ctx, sc, (moe, mw))?;
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    for (slot_i, idx_buf) in sc.slot_idx_bufs.iter().take(m).enumerate() {
        cmd.copy_buffer_offsets(
            idx_buf,
            0,
            &sc.moe_router_idx_batch,
            (slot_i as u64) * top_k_bytes,
            top_k_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .and_then(|()| cmd.submit_and_wait())
        .and_then(|()| cmd.reset())
        .map_err(|e| map_compute_error(model, &e))?;

    let num_unique = collect_moe_expert_union(ctx, sc, moe, layer_idx, slots)?;
    if num_unique > 0 {
        dispatch_moe_expert_union_projections(cmd, ctx, sc, (moe, mw))?;
    }

    let shared_gate_bind: &dyn Binding = match mw.shared_expert_gate.as_ref() {
        Some(b) => b,
        None => &mw.router_gate,
    };
    let combine_params = MoeCombineParams {
        total_tokens: SINGLE_ROW_U32,
        top_k: dim_u32(moe.top_k.max(1))?,
        hidden_dim: dim_u32(hidden)?,
        add_to_output: if moe.shared_gate_proj.out_features > 0 {
            MODE_ACCUMULATE_SHARED
        } else {
            MODE_OVERWRITE_NO_SHARED
        },
        use_shared_gate: u32::from(mw.shared_expert_gate.is_some()),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    for slot_i in 0..m {
        let exp_out = sc
            .slot_expert_out_bufs
            .get(slot_i)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let r_w = sc
            .slot_w_bufs
            .get(slot_i)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let m_out = sc
            .slot_mlp_out_bufs
            .get(slot_i)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let m_in = sc
            .slot_m_in_bufs
            .get(slot_i)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        dispatch_elementwise(
            cmd,
            model,
            ctx.gpu.kernels.moe_combine.as_ref(),
            hidden,
            &[exp_out, r_w, m_out, m_in, shared_gate_bind],
            bytemuck::bytes_of(&combine_params),
        )?;
    }
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(model, &e))?;
    for (slot_i, slot_mlp_out) in sc.slot_mlp_out_bufs.iter().take(m).enumerate() {
        cmd.copy_buffer_offsets(
            slot_mlp_out,
            0,
            &sc.moe_mlp_out_batch,
            (slot_i as u64) * hidden_bytes,
            hidden_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .map_err(|e| map_compute_error(model, &e))?;

    let total_hidden = m * hidden;
    let add_params = ElementwiseParams {
        num_elements: dim_u32(total_hidden)?,
        alpha: 0.0,
    };
    dispatch_elementwise(
        cmd,
        model,
        ctx.gpu.kernels.add.as_ref(),
        total_hidden,
        &[&sc.moe_mlp_out_batch, &sc.h_batch_buf],
        bytemuck::bytes_of(&add_params),
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    if let Some(clip) = model.hidden_clip {
        let clip_params = ElementwiseParams {
            num_elements: dim_u32(total_hidden)?,
            alpha: clip,
        };
        dispatch_elementwise(
            cmd,
            model,
            ctx.gpu.kernels.clip_nan_guard_inplace.as_ref(),
            total_hidden,
            &[&sc.h_batch_buf, &ctx.gpu.clip_counter_buf],
            bytemuck::bytes_of(&clip_params),
        )?;
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}
