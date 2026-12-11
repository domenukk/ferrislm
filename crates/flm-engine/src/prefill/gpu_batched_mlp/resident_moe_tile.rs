//! Zero-blit batched small-M tile execution for fully-resident MoE prefill layers.

use flm_common::LayerIdx;
use flm_model::{model::graph_weights::MoeWeights, modules::MoeBlock};
use flm_ops::kernels::sampling::{ID_GATHER_QMM_SMALL_M, RouterResolveParams};
use gpu_compute::{CommandStream, Dispatch, Stage};

use super::{
    BYTES_PER_F32, GatherQmmSmallMSlotPoolParams, GpuChunkExecEnv, GpuPrefillScratch,
    MAX_UNFLUSHED_CHUNK_TOKENS, QmmSmallMDispatch, SMALL_M_MAX_BATCH, ScopedSlotWindowSlices,
    dispatch_qmm_small_m_cmd, flush_chunk_cmd_slice_and_poll_cancel, forward_params,
    map_compute_error, u32_or_zero_router_param,
};
use crate::state::SessionState;

pub(super) struct ResidentMoeTileSpec<'a> {
    pub(super) tile_start: usize,
    pub(super) tile_m: usize,
    pub(super) shared_inter: usize,
    pub(super) shared_inter_bytes: u64,
    pub(super) routed_tok_elems: usize,
    pub(super) routed_tok_bytes: u64,
    pub(super) in_x_binding: &'a dyn gpu_compute::Binding,
    pub(super) unique_slots_binding: &'a dyn gpu_compute::Binding,
    pub(super) router_tok_stride: u32,
    pub(super) can_slice_tile_outputs: bool,
    pub(super) slot_pool: Option<flm_model::model::SlotPoolBinding<'a>>,
    pub(super) moe_weights: Option<&'a MoeWeights>,
    pub(super) resolve_params: &'a RouterResolveParams,
}

pub(super) fn execute_fully_resident_moe_tiles(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    (idx, mlp_plan): (LayerIdx, flm_ops::registry::MatmulPlan),
    moe: &MoeBlock,
    resolve_params: &RouterResolveParams,
) -> flm_common::Result<usize> {
    if env.m_len < 2
        || moe.shared_gate_lora.is_some()
        || moe.shared_up_lora.is_some()
        || env.model.residual_multiplier().is_some()
    {
        return Ok(0);
    }
    if super::moe_csr::try_execute_csr_moe_chunk(
        cmd,
        env,
        state,
        scratch,
        (idx, moe, None),
        resolve_params,
    )? {
        return Ok(env.m_len);
    }
    let scoped_slices = ScopedSlotWindowSlices::new(state, idx);
    let mut chunk_bindings = ScopedSlotWindowSlices::empty_bindings(env.gpu);
    let sp = scoped_slices.resolve_binding(state, env.gpu, idx, &mut chunk_bindings);
    if sp.is_some_and(|pool| !pool.chunks.is_empty()) {
        return Ok(0);
    }
    let layer_moe_weights = match env.gpu.weights.layer(idx) {
        Ok(lw) => match &lw.mlp {
            flm_model::model::graph_weights::MlpWeights::Moe(mw) => Some(&**mw),
            flm_model::model::graph_weights::MlpWeights::Dense(_) => None,
        },
        Err(err) => {
            tracing::debug!("layer weights lookup fallback: {err}");
            None
        }
    };
    if sp.is_none() && layer_moe_weights.is_none() {
        return Ok(0);
    }
    if layer_moe_weights.is_some_and(|mw| {
        mw.experts_gate.is_non_affine4()
            || mw.experts_up.is_non_affine4()
            || mw.experts_down.is_non_affine4()
            || mw.shared_gate.is_non_affine4()
            || mw.shared_up.is_non_affine4()
            || mw.shared_down.is_non_affine4()
    }) {
        return Ok(0);
    }
    let shared_inter = moe.shared_gate_proj.out_features.max(1);
    let shared_inter_u32 = u32_or_zero_router_param(shared_inter);
    let shared_inter_bytes = (shared_inter * BYTES_PER_F32) as u64;
    let moe_inter = moe.moe_intermediate_size.max(1);
    let moe_inter_bytes = (moe_inter * BYTES_PER_F32) as u64;
    let routed_tok_elems = moe.top_k.saturating_mul(moe_inter);
    let routed_tok_bytes = (moe.top_k as u64) * moe_inter_bytes;
    let expert_plan = state
        .matmul_plan_for(
            Some(idx.get()),
            flm_ops::registry::MatmulProjectionKind::Expert,
            env.m_len,
        )
        .unwrap_or_else(|| {
            env.gpu.kernels.cached_or_resolve_plan(
                Some(idx.get()),
                flm_ops::registry::MatmulProjectionKind::Expert,
                env.m_len,
                flm_common::WeightScheme::Affine4 {
                    group: flm_model::constants::QUANT_GROUP_SIZE,
                },
            )
        });
    let min_align = env
        .model
        .context
        .caps()
        .min_storage_buffer_offset_alignment
        .max(16);
    let can_slice_tile_outputs = (moe.shared_gate_proj.out_features == 0
        || shared_inter_bytes.is_multiple_of(min_align))
        && routed_tok_bytes.is_multiple_of(min_align);
    let mut tile_start = 0usize;
    while tile_start + 1 < env.m_len {
        let tile_m = (env.m_len - tile_start).min(SMALL_M_MAX_BATCH);
        let tile_m_u32 = u32_or_zero_router_param(tile_m);
        let tile_off_bytes = (tile_start as u64) * env.hidden_bytes;
        let (m_in_slice, idx_slice);
        let (in_x_binding, unique_slots_binding, router_tok_stride): (
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            u32,
        ) = if scratch.m_in_tokens.len() <= 1
            && scratch.indices_tokens.len() <= 1
            && tile_off_bytes.is_multiple_of(min_align)
            && let Some(idx_arena) = scratch.indices_tokens.first()
        {
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(env.model, &e))?;
            let h_dim = env.hidden_u32 as usize;
            m_in_slice = gpu_compute::BindingSlice::elements(
                &scratch.m_in_batch_buf,
                tile_start * h_dim,
                tile_m * h_dim,
            )
            .map_err(|e| map_compute_error(env.model, &e))?;
            let r_stride = scratch.router_tok_stride_elements;
            idx_slice = gpu_compute::BindingSlice::elements(
                idx_arena,
                tile_start * r_stride,
                tile_m * r_stride,
            )
            .map_err(|e| map_compute_error(env.model, &e))?;
            (&m_in_slice, &idx_slice, u32_or_zero_router_param(r_stride))
        } else {
            copy_resident_moe_tile_inputs(cmd, env, scratch, tile_start, tile_m, moe.top_k)?;
            (&scratch.m_in_tile_buf, &scratch.unique_slots_buf, 0)
        };
        if moe.shared_gate_proj.out_features > 0
            && let Some(mw) = layer_moe_weights
        {
            for (weights, out_y) in [
                (&mw.shared_gate, &scratch.shared_gate_tile_buf),
                (&mw.shared_up, &scratch.shared_up_tile_buf),
            ] {
                dispatch_qmm_small_m_cmd(
                    cmd,
                    env.model,
                    mlp_plan,
                    flm_ops::registry::MatmulProjectionKind::Mlp,
                    env.qmm_small_m_kernel,
                    &QmmSmallMDispatch {
                        in_x: in_x_binding,
                        weights,
                        out_y,
                        m_tokens: tile_m_u32,
                        out_features: shared_inter_u32,
                        in_features: env.hidden_u32,
                    },
                )?;
            }
        }
        let slot_pool_kernel = flm_ops::registry::select_batched_kernel_from_plan(
            expert_plan,
            env.gather_qmm_small_m_slot_pool_kernel,
            ID_GATHER_QMM_SMALL_M,
            flm_ops::registry::MatmulProjectionKind::Expert,
            tile_m,
        )?;
        let tile_spec = ResidentMoeTileSpec {
            tile_start,
            tile_m,
            shared_inter,
            shared_inter_bytes,
            routed_tok_elems,
            routed_tok_bytes,
            in_x_binding,
            unique_slots_binding,
            router_tok_stride,
            can_slice_tile_outputs,
            slot_pool: sp,
            moe_weights: layer_moe_weights,
            resolve_params,
        };
        dispatch_resident_moe_tile_routed_gate_up(
            cmd,
            env,
            scratch,
            moe,
            slot_pool_kernel,
            &tile_spec,
        )?;
        record_resident_moe_tile_tokens(cmd, env, state, scratch, idx, moe, &tile_spec)?;
        tile_start += tile_m;
        if env.m_len > MAX_UNFLUSHED_CHUNK_TOKENS
            && tile_start.is_multiple_of(MAX_UNFLUSHED_CHUNK_TOKENS)
            && tile_start < env.m_len
        {
            flush_chunk_cmd_slice_and_poll_cancel(cmd, env.model)?;
        }
    }
    Ok(tile_start)
}

fn dispatch_resident_moe_tile_routed_gate_up(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    moe: &MoeBlock,
    slot_pool_kernel: &dyn gpu_compute::ComputeKernel,
    spec: &ResidentMoeTileSpec<'_>,
) -> flm_common::Result<()> {
    let moe_inter_u32 = u32_or_zero_router_param(moe.moe_intermediate_size.max(1));
    let top_k_u32 = u32_or_zero_router_param(moe.top_k);
    let tile_m_u32 = u32_or_zero_router_param(spec.tile_m);
    let num_unique_u32 = tile_m_u32.saturating_mul(top_k_u32);
    let (overflow_slot_idx, lut_stride, slots_per_chunk, slot_stride_words, win_base, win_count) =
        match spec.slot_pool {
            Some(p) => (
                p.total_slots.saturating_sub(1),
                spec.resolve_params.lut_stride,
                spec.resolve_params.slots_per_chunk,
                p.slot_stride_words,
                p.window_base_slot,
                p.window_slot_count,
            ),
            None => (
                u32_or_zero_router_param(moe.num_experts.saturating_sub(1)),
                0,
                0,
                0,
                0,
                0,
            ),
        };
    let is_cpu = cmd.device().as_any().is::<flm_ops::CpuDevice>();
    for (is_up, out_y) in [
        (false, &scratch.routed_gate_tile_buf),
        (true, &scratch.routed_up_tile_buf),
    ] {
        let (w_b, s_b, b_b_opt, w_off, s_off, b_off): (
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            Option<&dyn gpu_compute::Binding>,
            u32,
            u32,
            u32,
        ) = if let Some(p) = spec.slot_pool {
            let b = &p.bundle;
            let (wo, so, bo) = if is_up {
                (
                    b.up_w_offset_words,
                    b.up_s_offset_bytes,
                    b.up_b_offset_bytes,
                )
            } else {
                (
                    b.gate_w_offset_words,
                    b.gate_s_offset_bytes,
                    b.gate_b_offset_bytes,
                )
            };
            let b_opt = is_cpu.then_some(p.arena);
            let sb_first = if is_cpu { p.indirection } else { p.arena };
            (p.arena, sb_first, b_opt, wo, so, bo)
        } else if let Some(mw) = spec.moe_weights {
            let proj = if is_up {
                &mw.experts_up
            } else {
                &mw.experts_gate
            };
            match &proj.scale_bias {
                flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                    (proj.w_q.as_ref(), packed_sb.as_ref(), None, 0, 0, 0)
                }
                flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 {
                    scales,
                    biases,
                } => (proj.w_q.as_ref(), scales, Some(biases), 0, 0, 0),
                flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                    return Err(flm_common::Error::Config(
                        "resident MoE tile prefill does not support MXFP4 scale buffers".to_owned(),
                    ));
                }
            }
        } else {
            return Ok(());
        };
        let sp_params = GatherQmmSmallMSlotPoolParams {
            m_tokens: tile_m_u32,
            out_features: moe_inter_u32,
            in_features: env.hidden_u32,
            num_unique_experts: num_unique_u32,
            overflow_slot_idx,
            layer_idx: spec.resolve_params.layer_idx,
            lut_stride,
            slots_per_chunk,
            slot_stride_words,
            proj_w_offset_words: w_off,
            proj_s_offset_bytes: s_off,
            proj_b_offset_bytes: b_off,
            window_base_slot: win_base,
            window_slot_count: win_count,
            top_k: top_k_u32,
            router_tok_stride: spec.router_tok_stride,
        };
        let grid = Dispatch::new(moe_inter_u32, num_unique_u32, 1);
        let recorded = if let Some(b_b) = b_b_opt {
            cmd.dispatch_with(
                slot_pool_kernel,
                grid,
                &[
                    spec.in_x_binding,
                    spec.unique_slots_binding,
                    &scratch.token_mask_buf,
                    w_b,
                    s_b,
                    b_b,
                    out_y,
                    &env.gpu.expert_to_slot_buf,
                ],
                bytemuck::bytes_of(&sp_params),
            )
        } else {
            cmd.dispatch_with(
                slot_pool_kernel,
                grid,
                &[
                    spec.in_x_binding,
                    spec.unique_slots_binding,
                    &scratch.token_mask_buf,
                    w_b,
                    s_b,
                    out_y,
                    &env.gpu.expert_to_slot_buf,
                ],
                bytemuck::bytes_of(&sp_params),
            )
        };
        recorded.map_err(|e| map_compute_error(env.model, &e))?;
    }
    if spec.can_slice_tile_outputs {
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(env.model, &e))
    } else {
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(env.model, &e))
    }
}

fn record_resident_moe_tile_tokens(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    moe: &MoeBlock,
    spec: &ResidentMoeTileSpec<'_>,
) -> flm_common::Result<()> {
    let model = env.model;
    let has_shared = moe.shared_gate_proj.out_features > 0;
    for m in 0..spec.tile_m {
        let t = spec.tile_start + m;
        let (h_b, m_in_b, idx_b, w_b, slots_b);
        let (h_tok, m_in_tok, idx_tok, w_tok, slots_tok): (
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
        ) = if scratch.h_tokens.len() <= 1 {
            h_b = scratch
                .token_h_binding(t, env.hidden_u32 as usize)
                .map_err(|e| map_compute_error(model, &e))?;
            m_in_b = scratch
                .token_m_in_binding(t, env.hidden_u32 as usize)
                .map_err(|e| map_compute_error(model, &e))?;
            idx_b = scratch
                .token_indices_binding(t, moe.top_k)
                .map_err(|e| map_compute_error(model, &e))?;
            w_b = scratch
                .token_weights_binding(t, moe.top_k)
                .map_err(|e| map_compute_error(model, &e))?;
            slots_b = scratch
                .token_resolved_slots_binding(t, moe.top_k)
                .map_err(|e| map_compute_error(model, &e))?;
            (&h_b, &m_in_b, &idx_b, &w_b, &slots_b)
        } else {
            let (Some(h_tok), Some(m_in_tok), Some(idx_tok), Some(w_tok), Some(slots_tok)) = (
                scratch.h_tokens.get(t),
                scratch.m_in_tokens.get(t),
                scratch.indices_tokens.get(t),
                scratch.weights_tokens.get(t),
                scratch.resolved_slots_tokens.get(t),
            ) else {
                continue;
            };
            (h_tok, m_in_tok, idx_tok, w_tok, slots_tok)
        };
        let (shared_gate_view, shared_up_view, routed_gate_view, routed_up_view);
        let (shared_gate_in, shared_up_in, routed_gate_in, routed_up_in): (
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
        ) = if spec.can_slice_tile_outputs {
            routed_gate_view = gpu_compute::BindingSlice::elements(
                &scratch.routed_gate_tile_buf,
                m * spec.routed_tok_elems,
                spec.routed_tok_elems,
            )
            .map_err(|e| map_compute_error(model, &e))?;
            routed_up_view = gpu_compute::BindingSlice::elements(
                &scratch.routed_up_tile_buf,
                m * spec.routed_tok_elems,
                spec.routed_tok_elems,
            )
            .map_err(|e| map_compute_error(model, &e))?;
            if has_shared {
                shared_gate_view = gpu_compute::BindingSlice::elements(
                    &scratch.shared_gate_tile_buf,
                    m * spec.shared_inter,
                    spec.shared_inter,
                )
                .map_err(|e| map_compute_error(model, &e))?;
                shared_up_view = gpu_compute::BindingSlice::elements(
                    &scratch.shared_up_tile_buf,
                    m * spec.shared_inter,
                    spec.shared_inter,
                )
                .map_err(|e| map_compute_error(model, &e))?;
                (
                    &shared_gate_view,
                    &shared_up_view,
                    &routed_gate_view,
                    &routed_up_view,
                )
            } else {
                (
                    &scratch.shared_gate_tok_buf,
                    &scratch.shared_up_tok_buf,
                    &routed_gate_view,
                    &routed_up_view,
                )
            }
        } else {
            if has_shared {
                for (src, dst) in [
                    (&scratch.shared_gate_tile_buf, &scratch.shared_gate_tok_buf),
                    (&scratch.shared_up_tile_buf, &scratch.shared_up_tok_buf),
                ] {
                    let off = (m as u64) * spec.shared_inter_bytes;
                    cmd.copy_buffer_offsets(src, off, dst, 0, spec.shared_inter_bytes)
                        .map_err(|e| map_compute_error(model, &e))?;
                }
            }
            for (src, dst) in [
                (&scratch.routed_gate_tile_buf, &scratch.routed_gate_tok_buf),
                (&scratch.routed_up_tile_buf, &scratch.routed_up_tok_buf),
            ] {
                let off = (m as u64) * spec.routed_tok_bytes;
                cmd.copy_buffer_offsets(src, off, dst, 0, spec.routed_tok_bytes)
                    .map_err(|e| map_compute_error(model, &e))?;
            }
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| map_compute_error(model, &e))?;
            (
                &scratch.shared_gate_tok_buf,
                &scratch.shared_up_tok_buf,
                &scratch.routed_gate_tok_buf,
                &scratch.routed_up_tok_buf,
            )
        };
        let indices_binding: &dyn gpu_compute::Binding = if spec.slot_pool.is_some() {
            let resolve_bindings: [&dyn gpu_compute::Binding; 5] = [
                idx_tok,
                &env.gpu.expert_to_slot_buf,
                slots_tok,
                &scratch.router_masks_buf,
                w_tok,
            ];
            let rk = env.gpu.router_resolve_kernel.as_ref();
            let rp = bytemuck::bytes_of(spec.resolve_params);
            cmd.dispatch_with(rk, Dispatch::linear(1), &resolve_bindings, rp)
                .and_then(|()| cmd.barrier_compute())
                .map_err(|e| map_compute_error(model, &e))?;
            slots_tok
        } else {
            idx_tok
        };
        let mut params_t = forward_params(
            env.gpu,
            &state.model_state,
            model.hidden_clip,
            spec.slot_pool,
            None,
        );
        params_t.h_buf = h_tok;
        model.record_layer_moe_from_gate_up(
            cmd,
            &params_t,
            idx,
            &flm_model::model::record::MoeGateUpBindings {
                m_in: m_in_tok,
                shared_gate_in,
                shared_up_in,
                routed_gate_in,
                routed_up_in,
                indices: indices_binding,
                router_weights: w_tok,
            },
        )?;
        if spec.can_slice_tile_outputs {
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
        } else {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
        }
    }
    Ok(())
}

fn copy_resident_moe_tile_inputs(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    tile_start: usize,
    tile_m: usize,
    top_k: usize,
) -> flm_common::Result<()> {
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .map_err(|e| map_compute_error(env.model, &e))?;
    let (h_bytes, top_k_bytes) = (env.hidden_bytes, (top_k * size_of::<u32>()) as u64);
    if scratch.m_in_tokens.len() <= 1 && tile_m > 0 {
        let batch_off = (tile_start as u64) * h_bytes;
        cmd.copy_buffer_offsets(
            &scratch.m_in_batch_buf,
            batch_off,
            &scratch.m_in_tile_buf,
            0,
            (tile_m as u64) * h_bytes,
        )
        .map_err(|e| map_compute_error(env.model, &e))?;
        if let Some(idx_arena) = scratch.indices_tokens.first() {
            let stride = (scratch.router_tok_stride_elements * size_of::<u32>()) as u64;
            for m in 0..tile_m {
                let (src_off, dst_off) =
                    (((tile_start + m) as u64) * stride, (m as u64) * top_k_bytes);
                cmd.copy_buffer_offsets(
                    idx_arena,
                    src_off,
                    &scratch.unique_slots_buf,
                    dst_off,
                    top_k_bytes,
                )
                .map_err(|e| map_compute_error(env.model, &e))?;
            }
        }
    } else {
        for (m, (m_in_tok, idx_tok)) in scratch
            .m_in_tokens
            .iter()
            .zip(scratch.indices_tokens.iter())
            .skip(tile_start)
            .take(tile_m)
            .enumerate()
        {
            cmd.copy_buffer_offsets(
                m_in_tok,
                0,
                &scratch.m_in_tile_buf,
                (m as u64) * h_bytes,
                h_bytes,
            )
            .map_err(|e| map_compute_error(env.model, &e))?;
            cmd.copy_buffer_offsets(
                idx_tok,
                0,
                &scratch.unique_slots_buf,
                (m as u64) * top_k_bytes,
                top_k_bytes,
            )
            .map_err(|e| map_compute_error(env.model, &e))?;
        }
    }
    cmd.barrier(Stage::Transfer, Stage::Compute)
        .map_err(|e| map_compute_error(env.model, &e))
}
