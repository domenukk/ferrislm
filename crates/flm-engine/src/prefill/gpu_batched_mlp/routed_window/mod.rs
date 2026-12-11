//! Windowed routed expert dispatch and final residual combine for [`super`].

mod non_affine4;

use flm_common::LayerIdx;
use flm_model::{model::graph_weights::MoeWeights, modules::MoeBlock};
use gpu_compute::{BindingSlice, CommandStream, Dispatch, Stage};

use super::{
    GpuChunkExecEnv, GpuPrefillScratch, MAX_STACK_ROUTER_READBACK, RawElementwiseParams,
    ScopedSlotWindowSlices, SessionState, map_compute_error,
};
use crate::decode::helpers::map_resident_slots;

pub(super) fn active_slot_chunk_mask(
    slot_pool: Option<flm_model::model::SlotPoolBinding<'_>>,
    slot_slice: &[u32],
) -> u64 {
    let Some(sp) = slot_pool.filter(|p| !p.chunks.is_empty()) else {
        return 1;
    };
    if sp.chunks.len() > u64::BITS as usize {
        return u64::MAX;
    }
    let mut mask = 0u64;
    for (c, chunk) in sp.chunks.iter().enumerate() {
        let end = chunk
            .window_base_slot
            .saturating_add(chunk.window_slot_count);
        if slot_slice
            .iter()
            .any(|&s| s >= chunk.window_base_slot && s < end)
        {
            mask |= 1u64 << c;
        }
    }
    if mask == 0 { 1 } else { mask }
}

#[derive(Clone, Copy)]
pub(super) struct RoutedWindowMoeTarget<'a> {
    pub idx: LayerIdx,
    pub moe: &'a MoeBlock,
    pub moe_weights: &'a MoeWeights,
    pub window_experts: &'a [flm_common::ExpertId],
}

pub(super) fn record_window_routed_experts_for_tokens(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    target: RoutedWindowMoeTarget<'_>,
) -> flm_common::Result<()> {
    let RoutedWindowMoeTarget {
        idx,
        moe,
        moe_weights,
        window_experts,
    } = target;
    if window_experts.is_empty() {
        return Ok(());
    }
    if let Some(wave) = scratch.routed_wave_batch.as_ref()
        && scratch.m_in_tokens.len() <= 1
        && scratch.expert_out_tokens.len() <= 1
        && env.m_len >= 2
    {
        return super::routed_wave_batch::record_window_routed_experts_batched(
            cmd, env, state, scratch, wave, target,
        );
    }
    let model = env.model;
    let inter_u32 = u32::try_from(moe.moe_intermediate_size)
        .map_err(|e| flm_common::Error::InvalidShape(format!("moe_inter overflow: {e}")))?;
    let num_experts_u32 = u32::try_from(moe.num_experts)
        .map_err(|e| flm_common::Error::InvalidShape(format!("num_experts overflow: {e}")))?;

    let scoped_slices = ScopedSlotWindowSlices::new(state, idx);
    let mut chunk_bindings = ScopedSlotWindowSlices::empty_bindings(env.gpu);
    let slot_pool = scoped_slices.resolve_binding(state, env.gpu, idx, &mut chunk_bindings);

    let mut mapped_slots = [0u32; MAX_STACK_ROUTER_READBACK];
    let mut window_slot_ids = [0u32; MAX_STACK_ROUTER_READBACK];
    let mut orig_slot_positions = [0usize; MAX_STACK_ROUTER_READBACK];
    let expert_plan = state
        .matmul_plan_for(
            Some(idx.get()),
            flm_ops::registry::MatmulProjectionKind::Expert,
            1,
        )
        .unwrap_or_else(|| {
            env.gpu.kernels.cached_or_resolve_plan(
                Some(idx.get()),
                flm_ops::registry::MatmulProjectionKind::Expert,
                1,
                flm_common::WeightScheme::Affine4 {
                    group: flm_model::constants::QUANT_GROUP_SIZE,
                },
            )
        });

    for t in 0..env.m_len {
        let Some(tok_indices) = scratch
            .top_k_indices_flat
            .get(t * moe.top_k..(t + 1) * moe.top_k)
        else {
            continue;
        };
        let mut k_w = 0usize;
        for (s, &exp_u32) in tok_indices.iter().enumerate() {
            let exp_usize = match usize::try_from(exp_u32) {
                Ok(v) => v,
                Err(err) => {
                    tracing::warn!(
                        layer = idx.get(),
                        token = t,
                        slot = s,
                        expert = exp_u32,
                        error = %err,
                        "Routed window expert index overflows usize; skipping slot"
                    );
                    continue;
                }
            };
            let exp_id = flm_common::ExpertId::new(exp_usize);
            if window_experts.contains(&exp_id) {
                let mapped_count = map_resident_slots(state, idx, &[exp_u32], &mut mapped_slots);
                let resolved = if slot_pool.is_some() && mapped_count > 0 {
                    mapped_slots[0]
                } else {
                    exp_u32
                };
                if let (Some(dst_slot), Some(dst_pos)) = (
                    window_slot_ids.get_mut(k_w),
                    orig_slot_positions.get_mut(k_w),
                ) {
                    *dst_slot = resolved;
                    *dst_pos = s;
                    k_w += 1;
                }
            }
        }
        if k_w == 0 {
            continue;
        }
        let Some(slot_slice) = window_slot_ids.get(..k_w) else {
            continue;
        };
        let (m_in_tok_slice, slots_tok_slice);
        let (m_in_tok, slots_tok): (&dyn gpu_compute::Binding, &dyn gpu_compute::Binding) =
            if scratch.m_in_tokens.len() <= 1 {
                let res_slots_buf = scratch.resolved_slots_tokens.first().ok_or_else(|| {
                    flm_common::Error::Compute("missing resolved_slots buffer".to_owned())
                })?;
                res_slots_buf
                    .write_at(
                        t.saturating_mul(scratch.router_tok_stride_elements),
                        slot_slice,
                    )
                    .map_err(|e| map_compute_error(model, &e))?;
                m_in_tok_slice = scratch
                    .token_m_in_binding(t, env.hidden_u32 as usize)
                    .map_err(|e| map_compute_error(model, &e))?;
                slots_tok_slice = scratch
                    .token_resolved_slots_binding(t, moe.top_k)
                    .map_err(|e| map_compute_error(model, &e))?;
                (&m_in_tok_slice, &slots_tok_slice)
            } else {
                let (Some(m_in), Some(slots)) = (
                    scratch.m_in_tokens.get(t),
                    scratch.resolved_slots_tokens.get(t),
                ) else {
                    continue;
                };
                slots
                    .write(slot_slice)
                    .map_err(|e| map_compute_error(model, &e))?;
                (m_in, slots)
            };

        let slots_u32 = u32::try_from(k_w)
            .map_err(|e| flm_common::Error::InvalidShape(format!("k_w overflow: {e}")))?;
        let chunk_mask = active_slot_chunk_mask(slot_pool, slot_slice);
        dispatch_routed_gate_up_and_down(
            cmd,
            env,
            moe_weights,
            slot_pool,
            expert_plan,
            &RoutedWindowDispatch {
                m_in_tok,
                slots_tok,
                gate_buf: &scratch.routed_gate_tok_buf,
                up_buf: &scratch.routed_up_tok_buf,
                out_buf: &scratch.routed_out_tok_buf,
                inter_u32,
                num_experts_u32,
                slots_u32,
                chunk_mask,
            },
        )?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        if scratch.expert_out_tokens.len() <= 1 {
            let dst_buf = scratch.expert_out_tokens.first().ok_or_else(|| {
                flm_common::Error::Compute("missing expert_out buffer".to_owned())
            })?;
            let tok_base_slot = t.saturating_mul(moe.top_k);
            for (i, &orig_s) in orig_slot_positions.iter().take(k_w).enumerate() {
                cmd.copy_buffer_offsets(
                    &scratch.routed_out_tok_buf,
                    (i as u64) * env.hidden_bytes,
                    dst_buf,
                    ((tok_base_slot + orig_s) as u64) * env.hidden_bytes,
                    env.hidden_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
        } else {
            let Some(expert_out_tok) = scratch.expert_out_tokens.get(t) else {
                continue;
            };
            for (i, &orig_s) in orig_slot_positions.iter().take(k_w).enumerate() {
                cmd.copy_buffer_offsets(
                    &scratch.routed_out_tok_buf,
                    (i as u64) * env.hidden_bytes,
                    expert_out_tok,
                    (orig_s as u64) * env.hidden_bytes,
                    env.hidden_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}

pub(super) struct RoutedWindowDispatch<'a> {
    pub(super) m_in_tok: &'a dyn gpu_compute::Binding,
    pub(super) slots_tok: &'a dyn gpu_compute::Binding,
    pub(super) gate_buf: &'a dyn gpu_compute::Binding,
    pub(super) up_buf: &'a dyn gpu_compute::Binding,
    pub(super) out_buf: &'a dyn gpu_compute::Binding,
    pub(super) inter_u32: u32,
    pub(super) num_experts_u32: u32,
    pub(super) slots_u32: u32,
    pub(super) chunk_mask: u64,
}

pub(super) fn dispatch_routed_gate_up_step(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    moe_weights: &MoeWeights,
    slot_pool: Option<flm_model::model::SlotPoolBinding<'_>>,
    gather: &dyn gpu_compute::ComputeKernel,
    desc: &RoutedWindowDispatch<'_>,
) -> flm_common::Result<()> {
    let mut dispatch_one =
        |sp: Option<flm_model::model::SlotPoolBinding<'_>>| -> flm_common::Result<()> {
            let (gate_params, up_params) =
                flm_model::modules::moe::record::gather_qmv_gate_up_params(
                    sp,
                    env.hidden_u32,
                    desc.inter_u32,
                    desc.num_experts_u32,
                    desc.slots_u32,
                );
            if sp.is_none()
                && non_affine4::try_dispatch_non_affine4_gate_up(
                    cmd,
                    env,
                    moe_weights,
                    gather,
                    desc,
                    (&gate_params, &up_params),
                )?
            {
                return Ok(());
            }
            let (gate_proj, up_proj) = match sp {
                Some(s) => {
                    let pb =
                        flm_model::modules::QuantProjBindings::slot_pool(s.arena, s.indirection);
                    (pb, pb)
                }
                None => (
                    flm_model::modules::QuantProjBindings::from(&moe_weights.experts_gate),
                    flm_model::modules::QuantProjBindings::from(&moe_weights.experts_up),
                ),
            };
            gate_proj.dispatch_gather_qmv_raw(
                cmd,
                gather,
                (desc.m_in_tok, desc.slots_tok, desc.gate_buf),
                &gate_params,
            )?;
            up_proj.dispatch_gather_qmv_raw(
                cmd,
                gather,
                (desc.m_in_tok, desc.slots_tok, desc.up_buf),
                &up_params,
            )
        };
    if let Some(sp) = slot_pool.filter(|p| !p.chunks.is_empty()) {
        for (c, chunk) in sp.chunks.iter().enumerate() {
            if c >= u64::BITS as usize || (desc.chunk_mask & (1u64 << c)) != 0 {
                dispatch_one(Some(sp.for_chunk(chunk)))?;
            }
        }
    } else {
        dispatch_one(slot_pool)?;
    }
    Ok(())
}

pub(super) fn dispatch_routed_down_step(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    moe_weights: &MoeWeights,
    slot_pool: Option<flm_model::model::SlotPoolBinding<'_>>,
    down: &dyn gpu_compute::ComputeKernel,
    desc: &RoutedWindowDispatch<'_>,
) -> flm_common::Result<()> {
    let mut dispatch_down_one =
        |sp: Option<flm_model::model::SlotPoolBinding<'_>>| -> flm_common::Result<()> {
            let down_params = flm_model::modules::moe::record::swiglu_down_proj_params(
                sp,
                env.hidden_u32,
                desc.inter_u32,
                desc.num_experts_u32,
            );
            if sp.is_none()
                && non_affine4::try_dispatch_non_affine4_down(
                    cmd,
                    env,
                    moe_weights,
                    desc,
                    &down_params,
                )?
            {
                return Ok(());
            }
            let down_proj = match sp {
                Some(s) => flm_model::modules::QuantProjBindings::slot_pool(s.arena, s.indirection),
                None => flm_model::modules::QuantProjBindings::from(&moe_weights.experts_down),
            };
            down_proj.dispatch_swiglu_down_proj_raw(
                cmd,
                down,
                (desc.gate_buf, desc.up_buf, desc.slots_tok, desc.out_buf),
                desc.slots_u32,
                &down_params,
            )
        };
    if let Some(sp) = slot_pool.filter(|p| !p.chunks.is_empty()) {
        for (c, chunk) in sp.chunks.iter().enumerate() {
            if c >= u64::BITS as usize || (desc.chunk_mask & (1u64 << c)) != 0 {
                dispatch_down_one(Some(sp.for_chunk(chunk)))?;
            }
        }
    } else {
        dispatch_down_one(slot_pool)?;
    }
    Ok(())
}

fn dispatch_routed_gate_up_and_down(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    moe_weights: &MoeWeights,
    slot_pool: Option<flm_model::model::SlotPoolBinding<'_>>,
    expert_plan: flm_ops::registry::MatmulPlan,
    desc: &RoutedWindowDispatch<'_>,
) -> flm_common::Result<()> {
    let gather = flm_ops::registry::select_single_token_kernel_from_plan(
        expert_plan,
        env.gpu.kernels.gather_qmv_4bit.as_ref(),
        flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT,
        flm_ops::registry::MatmulProjectionKind::Expert,
    )?;
    let down = flm_ops::registry::select_single_token_kernel_from_plan(
        expert_plan,
        env.gpu.kernels.swiglu_down_proj.as_ref(),
        flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
        flm_ops::registry::MatmulProjectionKind::Expert,
    )?;
    dispatch_routed_gate_up_step(cmd, env, moe_weights, slot_pool, gather, desc)?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(env.model, &e))?;
    dispatch_routed_down_step(cmd, env, moe_weights, slot_pool, down, desc)
}

pub(super) fn record_final_combine_and_residual(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    moe: &MoeBlock,
    moe_weights: &MoeWeights,
) -> flm_common::Result<()> {
    if env.m_len == 0 {
        return Ok(());
    }
    if super::moe_csr::try_record_batched_combine_residual(cmd, env, scratch, moe, moe_weights)? {
        return Ok(());
    }
    let model = env.model;
    let top_k_u32 = u32::try_from(moe.top_k)
        .map_err(|e| flm_common::Error::InvalidShape(format!("top_k overflow: {e}")))?;
    let add_to_output = moe.shared_gate_proj.out_features > 0;
    let use_shared_gate = moe_weights.shared_expert_gate.is_some();
    let combine_params = flm_model::modules::moe::record::moe_combine_params(
        top_k_u32,
        env.hidden_u32,
        add_to_output,
        use_shared_gate,
    );
    let shared_gate_binding: &dyn gpu_compute::Binding =
        match moe_weights.shared_expert_gate.as_ref() {
            Some(b) => b,
            None => &moe_weights.router_gate,
        };
    let combine = env.gpu.kernels.moe_combine.as_ref();
    let combine_wg = combine.workgroup_size()[0].max(1);
    let add = env.gpu.kernels.add.as_ref();
    let add_wg = add.workgroup_size()[0].max(1);

    if scratch.h_tokens.len() <= 1
        && scratch.mlp_out_tokens.len() <= 1
        && let Some(mlp_out_buf) = scratch.mlp_out_tokens.first()
    {
        let hidden_dim = env.hidden_u32 as usize;
        for t in 0..env.m_len {
            let m_in_b = scratch
                .token_m_in_binding(t, hidden_dim)
                .map_err(|e| map_compute_error(model, &e))?;
            let w_b = scratch
                .token_weights_binding(t, moe.top_k)
                .map_err(|e| map_compute_error(model, &e))?;
            let mlp_out_b = scratch
                .token_mlp_out_binding(t, hidden_dim)
                .map_err(|e| map_compute_error(model, &e))?;
            let exp_out_b = scratch
                .token_expert_out_binding(t, moe.top_k, hidden_dim)
                .map_err(|e| map_compute_error(model, &e))?;
            cmd.dispatch_with(
                combine,
                Dispatch::linear(env.hidden_u32.div_ceil(combine_wg)),
                &[&exp_out_b, &w_b, &mlp_out_b, &m_in_b, shared_gate_binding],
                bytemuck::bytes_of(&combine_params),
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        let total_elems = env.m_len.saturating_mul(hidden_dim);
        let total_u32 = u32::try_from(total_elems)
            .map_err(|e| flm_common::Error::InvalidShape(format!("residual count: {e}")))?;
        let mlp_all = BindingSlice::elements(mlp_out_buf, 0, total_elems)
            .map_err(|e| map_compute_error(model, &e))?;
        let h_all = BindingSlice::elements(&scratch.h_batch_buf, 0, total_elems)
            .map_err(|e| map_compute_error(model, &e))?;
        let add_params = RawElementwiseParams {
            num_elements: total_u32,
            alpha: 0.0,
        };
        cmd.dispatch_with(
            add,
            Dispatch::linear(total_u32.div_ceil(add_wg)),
            &[&mlp_all, &h_all],
            bytemuck::bytes_of(&add_params),
        )
        .map_err(|e| map_compute_error(model, &e))?;
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        if let Some(alpha) = model.hidden_clip {
            let guard = env.gpu.kernels.clip_nan_guard_inplace.as_ref();
            let guard_wg = guard.workgroup_size()[0].max(1);
            let guard_params = RawElementwiseParams {
                num_elements: total_u32,
                alpha,
            };
            cmd.dispatch_with(
                guard,
                Dispatch::linear(total_u32.div_ceil(guard_wg)),
                &[&h_all, &env.gpu.clip_counter_buf],
                bytemuck::bytes_of(&guard_params),
            )
            .map_err(|e| map_compute_error(model, &e))?;
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
        }
        return Ok(());
    }

    let add_params = RawElementwiseParams {
        num_elements: env.hidden_u32,
        alpha: 0.0,
    };

    for t in 0..env.m_len {
        let (h_b, m_in_b, w_b, mlp_out_b, exp_out_b);
        let (h_tok, m_in_tok, w_tok, mlp_out_tok, expert_out_tok): (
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
            w_b = scratch
                .token_weights_binding(t, moe.top_k)
                .map_err(|e| map_compute_error(model, &e))?;
            mlp_out_b = scratch
                .token_mlp_out_binding(t, env.hidden_u32 as usize)
                .map_err(|e| map_compute_error(model, &e))?;
            exp_out_b = scratch
                .token_expert_out_binding(t, moe.top_k, env.hidden_u32 as usize)
                .map_err(|e| map_compute_error(model, &e))?;
            (&h_b, &m_in_b, &w_b, &mlp_out_b, &exp_out_b)
        } else {
            let (Some(h), Some(m), Some(w), Some(mlp), Some(exp)) = (
                scratch.h_tokens.get(t),
                scratch.m_in_tokens.get(t),
                scratch.weights_tokens.get(t),
                scratch.mlp_out_tokens.get(t),
                scratch.expert_out_tokens.get(t),
            ) else {
                continue;
            };
            (h, m, w, mlp, exp)
        };
        cmd.dispatch_with(
            combine,
            Dispatch::linear(env.hidden_u32.div_ceil(combine_wg)),
            &[
                expert_out_tok,
                w_tok,
                mlp_out_tok,
                m_in_tok,
                shared_gate_binding,
            ],
            bytemuck::bytes_of(&combine_params),
        )
        .map_err(|e| map_compute_error(model, &e))?;
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.dispatch_with(
            add,
            Dispatch::linear(env.hidden_u32.div_ceil(add_wg)),
            &[mlp_out_tok, h_tok],
            bytemuck::bytes_of(&add_params),
        )
        .map_err(|e| map_compute_error(model, &e))?;
        if let Some(alpha) = model.hidden_clip {
            let guard = env.gpu.kernels.clip_nan_guard_inplace.as_ref();
            let guard_wg = guard.workgroup_size()[0].max(1);
            let guard_params = RawElementwiseParams {
                num_elements: env.hidden_u32,
                alpha,
            };
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
            cmd.dispatch_with(
                guard,
                Dispatch::linear(env.hidden_u32.div_ceil(guard_wg)),
                &[h_tok, &env.gpu.clip_counter_buf],
                bytemuck::bytes_of(&guard_params),
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}

pub(super) fn record_token_shared_experts(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    idx: LayerIdx,
    scratch: &GpuPrefillScratch,
    moe: &MoeBlock,
    moe_weights: &MoeWeights,
) -> flm_common::Result<()> {
    if moe.shared_gate_proj.out_features == 0 {
        return Ok(());
    }
    if super::try_record_batched_shared_experts(cmd, env, scratch, (moe, moe_weights))? {
        return Ok(());
    }
    let model = env.model;
    let shared_inter = moe.shared_gate_proj.out_features;
    let inter_u32 = u32::try_from(shared_inter)
        .map_err(|e| flm_common::Error::InvalidShape(format!("shared_inter overflow: {e}")))?;
    let shared_inter_bytes = (shared_inter * super::BYTES_PER_F32) as u64;
    let mlp_tok_plan = state
        .matmul_plan_for(
            Some(idx.get()),
            flm_ops::registry::MatmulProjectionKind::Mlp,
            1,
        )
        .unwrap_or_else(|| moe.shared_gate_proj.matmul_plan(&env.gpu.kernels, 1));
    let qmv = flm_ops::registry::select_single_token_kernel_from_plan(
        mlp_tok_plan,
        env.gpu.kernels.qmv_4bit.as_ref(),
        flm_ops::kernels::qgemm::ID_QMV_4BIT,
        flm_ops::registry::MatmulProjectionKind::Mlp,
    )?;
    let down = flm_ops::registry::select_single_token_kernel_from_plan(
        mlp_tok_plan,
        env.gpu.kernels.swiglu_down_proj.as_ref(),
        flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
        flm_ops::registry::MatmulProjectionKind::Mlp,
    )?;
    let qmv_params = super::RawQmvParams {
        out_features: inter_u32,
        in_features: env.hidden_u32,
    };
    let down_params =
        flm_model::modules::moe::record::shared_expert_down_proj_params(env.hidden_u32, inter_u32);
    let shared_is_non_affine4 = moe_weights.shared_gate.is_non_affine4()
        || moe_weights.shared_up.is_non_affine4()
        || moe_weights.shared_down.is_non_affine4();
    let mut tile_start = 0usize;
    while tile_start < env.m_len {
        let tile_m = (env.m_len - tile_start).min(super::SMALL_M_MAX_BATCH);
        if tile_m >= 2 && !shared_is_non_affine4 {
            let tile_m_u32 = u32::try_from(tile_m)
                .map_err(|e| flm_common::Error::InvalidShape(format!("tile_m overflow: {e}")))?;
            let mlp_tile_plan = state
                .matmul_plan_for(
                    Some(idx.get()),
                    flm_ops::registry::MatmulProjectionKind::Mlp,
                    tile_m,
                )
                .unwrap_or_else(|| moe.shared_gate_proj.matmul_plan(&env.gpu.kernels, tile_m));
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
            if scratch.m_in_tokens.len() <= 1 {
                cmd.copy_buffer_offsets(
                    &scratch.m_in_batch_buf,
                    (tile_start as u64) * env.hidden_bytes,
                    &scratch.m_in_tile_buf,
                    0,
                    (tile_m as u64) * env.hidden_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            } else {
                for m in 0..tile_m {
                    let Some(m_in_tok) = scratch.m_in_tokens.get(tile_start + m) else {
                        continue;
                    };
                    cmd.copy_buffer_offsets(
                        m_in_tok,
                        0,
                        &scratch.m_in_tile_buf,
                        (m as u64) * env.hidden_bytes,
                        env.hidden_bytes,
                    )
                    .map_err(|e| map_compute_error(model, &e))?;
                }
            }
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| map_compute_error(model, &e))?;
            for (weights, out_y) in [
                (&moe_weights.shared_gate, &scratch.shared_gate_tile_buf),
                (&moe_weights.shared_up, &scratch.shared_up_tile_buf),
            ] {
                super::dispatch_qmm_small_m_cmd(
                    cmd,
                    model,
                    mlp_tile_plan,
                    flm_ops::registry::MatmulProjectionKind::Mlp,
                    env.qmm_small_m_kernel,
                    &super::QmmSmallMDispatch {
                        in_x: &scratch.m_in_tile_buf,
                        weights,
                        out_y,
                        m_tokens: tile_m_u32,
                        out_features: inter_u32,
                        in_features: env.hidden_u32,
                    },
                )?;
            }
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
            for m in 0..tile_m {
                let mlp_tok_slice;
                let mlp_out_tok: &dyn gpu_compute::Binding = if scratch.mlp_out_tokens.len() <= 1 {
                    mlp_tok_slice = scratch
                        .token_mlp_out_binding(tile_start + m, env.hidden_u32 as usize)
                        .map_err(|e| map_compute_error(model, &e))?;
                    &mlp_tok_slice
                } else {
                    let Some(mlp_out_tok) = scratch.mlp_out_tokens.get(tile_start + m) else {
                        continue;
                    };
                    mlp_out_tok
                };
                for (src, dst) in [
                    (&scratch.shared_gate_tile_buf, &scratch.shared_gate_tok_buf),
                    (&scratch.shared_up_tile_buf, &scratch.shared_up_tok_buf),
                ] {
                    cmd.copy_buffer_offsets(
                        src,
                        (m as u64) * shared_inter_bytes,
                        dst,
                        0,
                        shared_inter_bytes,
                    )
                    .map_err(|e| map_compute_error(model, &e))?;
                }
                cmd.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| map_compute_error(model, &e))?;
                let shared_down_proj =
                    flm_model::modules::QuantProjBindings::from(&moe_weights.shared_down);
                shared_down_proj.dispatch_swiglu_down_proj_raw(
                    cmd,
                    down,
                    (
                        &scratch.shared_gate_tok_buf,
                        &scratch.shared_up_tok_buf,
                        env.gpu.weights.zero_index(),
                        mlp_out_tok,
                    ),
                    1,
                    &down_params,
                )?;
                cmd.barrier(Stage::Compute, Stage::Transfer)
                    .map_err(|e| map_compute_error(model, &e))?;
            }
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
            tile_start += tile_m;
            continue;
        }
        let single_kernels = SingleSharedTokenKernels {
            qmv,
            down,
            qmv_params,
            down_params,
            inter_u32,
        };
        record_single_shared_token(cmd, env, scratch, moe_weights, tile_start, &single_kernels)?;
        tile_start += 1;
    }
    Ok(())
}

struct SingleSharedTokenKernels<'a> {
    qmv: &'a dyn gpu_compute::ComputeKernel,
    down: &'a dyn gpu_compute::ComputeKernel,
    qmv_params: super::RawQmvParams,
    down_params: flm_ops::kernels::qgemm::SwigluDownProjParams,
    inter_u32: u32,
}

fn record_single_shared_token(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    moe_weights: &MoeWeights,
    tile_start: usize,
    kernels: &SingleSharedTokenKernels<'_>,
) -> flm_common::Result<()> {
    let model = env.model;
    let (m_in_tok_slice, mlp_out_tok_slice);
    let (m_in_tok, mlp_out_tok): (&dyn gpu_compute::Binding, &dyn gpu_compute::Binding) =
        if scratch.m_in_tokens.len() <= 1 {
            m_in_tok_slice = scratch
                .token_m_in_binding(tile_start, env.hidden_u32 as usize)
                .map_err(|e| map_compute_error(model, &e))?;
            mlp_out_tok_slice = scratch
                .token_mlp_out_binding(tile_start, env.hidden_u32 as usize)
                .map_err(|e| map_compute_error(model, &e))?;
            (&m_in_tok_slice, &mlp_out_tok_slice)
        } else {
            let (Some(m_in_tok), Some(mlp_out_tok)) = (
                scratch.m_in_tokens.get(tile_start),
                scratch.mlp_out_tokens.get(tile_start),
            ) else {
                return Ok(());
            };
            (m_in_tok, mlp_out_tok)
        };
    for (proj, out_buf) in [
        (&moe_weights.shared_gate, &scratch.shared_gate_tok_buf),
        (&moe_weights.shared_up, &scratch.shared_up_tok_buf),
    ] {
        if !non_affine4::try_dispatch_non_affine4_shared_proj(
            cmd,
            env,
            proj,
            (m_in_tok, out_buf),
            kernels.inter_u32,
            kernels.qmv_params,
        )? {
            let raw_qmv = flm_ops::kernels::qgemm::QmvParams {
                out_features: kernels.qmv_params.out_features,
                in_features: kernels.qmv_params.in_features,
            };
            flm_model::modules::QuantProjBindings::from(proj).dispatch_qmv_raw(
                cmd,
                kernels.qmv,
                (m_in_tok, out_buf),
                &raw_qmv,
            )?;
        }
    }
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    if !non_affine4::try_dispatch_non_affine4_shared_down(
        cmd,
        env,
        moe_weights,
        (
            &scratch.shared_gate_tok_buf,
            &scratch.shared_up_tok_buf,
            mlp_out_tok,
        ),
        kernels.inter_u32,
        &kernels.down_params,
    )? {
        flm_model::modules::QuantProjBindings::from(&moe_weights.shared_down)
            .dispatch_swiglu_down_proj_raw(
                cmd,
                kernels.down,
                (
                    &scratch.shared_gate_tok_buf,
                    &scratch.shared_up_tok_buf,
                    env.gpu.weights.zero_index(),
                    mlp_out_tok,
                ),
                1,
                &kernels.down_params,
            )?;
    }
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    Ok(())
}

pub(super) struct MoeTileSliceSpec {
    pub(super) tile_start: usize,
    pub(super) tile_m: usize,
    pub(super) num_unique: usize,
    pub(super) shared_inter_bytes: u64,
    pub(super) moe_inter_bytes: u64,
}

pub(super) fn record_non_streaming_moe_tile_tokens(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    moe: &MoeBlock,
    spec: &MoeTileSliceSpec,
) -> flm_common::Result<()> {
    let model = env.model;
    for m in 0..spec.tile_m {
        let t = spec.tile_start + m;
        let (h_b, m_in_b, idx_b, w_b);
        let (h_tok, m_in_tok, idx_tok, w_tok): (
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
            (&h_b, &m_in_b, &idx_b, &w_b)
        } else {
            let (Some(h_tok), Some(m_in_tok), Some(idx_tok), Some(w_tok)) = (
                scratch.h_tokens.get(t),
                scratch.m_in_tokens.get(t),
                scratch.indices_tokens.get(t),
                scratch.weights_tokens.get(t),
            ) else {
                continue;
            };
            (h_tok, m_in_tok, idx_tok, w_tok)
        };
        if moe.shared_gate_proj.out_features > 0 {
            for (src, dst) in [
                (&scratch.shared_gate_tile_buf, &scratch.shared_gate_tok_buf),
                (&scratch.shared_up_tile_buf, &scratch.shared_up_tok_buf),
            ] {
                cmd.copy_buffer_offsets(
                    src,
                    (m as u64) * spec.shared_inter_bytes,
                    dst,
                    0,
                    spec.shared_inter_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
        }
        for s in 0..moe.top_k {
            let u_idx: usize = match scratch.union_ws.slot_to_unique_idx.get(m * moe.top_k + s) {
                Some(&val) => val,
                None => 0,
            };
            let src_off = ((m * spec.num_unique + u_idx) as u64) * spec.moe_inter_bytes;
            let dst_off = (s as u64) * spec.moe_inter_bytes;
            for (src, dst) in [
                (&scratch.routed_gate_tile_buf, &scratch.routed_gate_tok_buf),
                (&scratch.routed_up_tile_buf, &scratch.routed_up_tok_buf),
            ] {
                cmd.copy_buffer_offsets(src, src_off, dst, dst_off, spec.moe_inter_bytes)
                    .map_err(|e| map_compute_error(model, &e))?;
            }
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;
        let mut params_t =
            super::forward_params(env.gpu, &state.model_state, model.hidden_clip, None, None);
        params_t.h_buf = h_tok;
        model.record_layer_moe_from_gate_up(
            cmd,
            &params_t,
            idx,
            &flm_model::model::record::MoeGateUpBindings {
                m_in: m_in_tok,
                shared_gate_in: &scratch.shared_gate_tok_buf,
                shared_up_in: &scratch.shared_up_tok_buf,
                routed_gate_in: &scratch.routed_gate_tok_buf,
                routed_up_in: &scratch.routed_up_tok_buf,
                indices: idx_tok,
                router_weights: w_tok,
            },
        )?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}

pub(super) fn prepare_streaming_moe_plan(
    state: &mut SessionState,
    idx: LayerIdx,
    active_experts: &[flm_common::ExpertId],
) -> flm_common::Result<(flm_stream::WindowedCsrExpertPlan, usize)> {
    let layer_idx = idx.get();
    let coord = state.coordinator.as_mut().ok_or_else(|| {
        flm_common::Error::Compute(format!(
            "missing coordinator in prepare_streaming_moe_plan (layer {layer_idx})"
        ))
    })?;
    coord
        .complete_layer_prefetches(idx)
        .map_err(|e| flm_common::Error::Compute(format!("complete_layer_prefetches: {e}")))?;
    coord.pin_window_experts(idx, active_experts);
    coord.unpin_window_experts(idx, active_experts);
    let plan = coord.plan_windowed_csr_expert_loads(idx, active_experts);
    let hit_u32s: Vec<u32> = plan
        .resident_hits
        .iter()
        .map(|e| {
            u32::try_from(e.get()).map_err(|err| {
                flm_common::Error::InvalidShape(format!("expert id overflow: {err}"))
            })
        })
        .collect::<flm_common::Result<Vec<_>>>()?;
    coord.record_device_lut_hits(idx, &hit_u32s);
    let res = coord.residency();
    let avail_slots = res.layer_partition(idx).map_or_else(
        || res.num_slots().saturating_sub(res.num_pinned()).max(1),
        |part| {
            part.len()
                .saturating_sub(res.layer_pinned_count(idx))
                .max(1)
        },
    );
    state.residency = Some(res.clone());
    Ok((plan, avail_slots))
}

pub(super) fn readback_moe_router_indices(
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &mut GpuPrefillScratch,
    layer_idx: usize,
    top_k: usize,
) -> flm_common::Result<(Vec<flm_common::ExpertId>, Vec<u32>)> {
    let (model, m_len) = (env.model, env.m_len);
    let total_words = m_len.saturating_mul(top_k);
    if scratch.indices_tokens.len() <= 1 {
        if let Some(idx_buf) = scratch.indices_tokens.first()
            && m_len > 0
        {
            let stride = scratch.router_tok_stride_elements.max(top_k);
            let mut raw = vec![0u32; (m_len - 1) * stride + top_k];
            idx_buf
                .read_into(&mut raw)
                .map_err(|e| map_compute_error(model, &e))?;
            for t in 0..m_len {
                if let (Some(src), Some(tok_dst)) = (
                    raw.get(t * stride..t * stride + top_k),
                    scratch
                        .top_k_indices_flat
                        .get_mut(t * top_k..(t + 1) * top_k),
                ) {
                    tok_dst.copy_from_slice(src);
                    if t + 1 == m_len {
                        state.model_state.record_layer_topk(layer_idx, tok_dst);
                    }
                }
            }
        }
    } else {
        for (t, idx_buf) in scratch.indices_tokens.iter().take(m_len).enumerate() {
            if let Some(dst) = scratch
                .top_k_indices_flat
                .get_mut(t * top_k..(t + 1) * top_k)
            {
                idx_buf
                    .read_into(dst)
                    .map_err(|e| map_compute_error(model, &e))?;
                if t + 1 == m_len {
                    state.model_state.record_layer_topk(layer_idx, dst);
                }
            }
        }
    }
    let mut active_experts = Vec::with_capacity(total_words);
    let mut unique_u32 = Vec::with_capacity(total_words);
    for &exp_u32 in scratch
        .top_k_indices_flat
        .get(..total_words)
        .unwrap_or(&scratch.top_k_indices_flat)
    {
        if !unique_u32.contains(&exp_u32) {
            unique_u32.push(exp_u32);
        }
        active_experts.push(flm_common::ExpertId::new(exp_u32 as usize));
    }
    Ok((active_experts, unique_u32))
}

/// Read back strictly the final prompt token's (`m_len - 1`) routed `top_k` expert indices
/// into `state.model_state.prev_topk[layer_idx]` without transferring `0..m_len - 1` (`L192.C`).
pub(in crate::prefill) fn readback_boundary_token_router_topk(
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    layer_idx: usize,
    top_k: usize,
) -> flm_common::Result<()> {
    if env.m_len == 0 || top_k == 0 {
        return Ok(());
    }
    let last_t = env.m_len - 1;
    let mut stack_buf = [0_u32; MAX_STACK_ROUTER_READBACK];
    let mut heap_buf = Vec::new();
    let dst: &mut [u32] = if let Some(slice) = stack_buf.get_mut(..top_k) {
        slice
    } else {
        heap_buf.resize(top_k, 0_u32);
        heap_buf.as_mut_slice()
    };
    if scratch.indices_tokens.len() <= 1 {
        let Some(idx_buf) = scratch.indices_tokens.first() else {
            return Ok(());
        };
        let stride = scratch.router_tok_stride_elements.max(top_k);
        let elem_off = last_t.saturating_mul(stride);
        if elem_off.saturating_add(top_k) > idx_buf.len() {
            return Ok(());
        }
        idx_buf
            .read_into_at(elem_off, dst)
            .map_err(|e| map_compute_error(env.model, &e))?;
    } else {
        let Some(idx_buf) = scratch.indices_tokens.get(last_t) else {
            return Ok(());
        };
        if top_k > idx_buf.len() {
            return Ok(());
        }
        idx_buf
            .read_into(dst)
            .map_err(|e| map_compute_error(env.model, &e))?;
    }
    state.model_state.record_layer_topk(layer_idx, dst);
    Ok(())
}

#[cfg(test)]
mod l115_a2_tests;
