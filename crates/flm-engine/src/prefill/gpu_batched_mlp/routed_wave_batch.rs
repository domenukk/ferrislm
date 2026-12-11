//! Batched wave execution for streaming `MoE` routed experts (`L170.B.2`).
//!
//! Instead of issuing per-token `wgpu::Queue::write_buffer` uploads and per-token compute-to-blit
//! command encoder transitions inside each streaming window wave, [`record_window_routed_experts_batched`]
//! uploads all resolved slot IDs of the wave in one host-to-device write and groups up to
//! [`ROUTED_WAVE_BATCH_TOKENS`] active tokens per wave into three coarse phases:
//! 1. All `gate + up` projections into aligned slices of `RoutedWaveBatchScratch`,
//! 2. All `SwiGLU + down` projections in the same compute pass after one compute barrier,
//! 3. Coalesced `copy_buffer_offsets` scatter into `expert_out_tokens` inside one blit pass.

use flm_model::{MlpModule, model::Model};
use flm_ops::registry::MatmulProjectionKind;
use gpu_compute::{BindingSlice, CommandStream, Stage, TypedBuffer};

use super::{
    GpuChunkExecEnv, GpuPrefillScratch, MAX_STACK_ROUTER_READBACK, ScopedSlotWindowSlices,
    SessionState, map_compute_error,
    routed_window::{
        RoutedWindowDispatch, RoutedWindowMoeTarget, active_slot_chunk_mask,
        dispatch_routed_down_step, dispatch_routed_gate_up_step,
    },
};
use crate::decode::helpers::map_resident_slots;

/// Active tokens grouped per routed-expert wave before issuing a single compute->blit barrier (`L170.B.2`).
pub(crate) const ROUTED_WAVE_BATCH_TOKENS: usize = 64;

/// Device scratch for batching up to [`ROUTED_WAVE_BATCH_TOKENS`] active tokens per streaming `MoE` wave.
#[derive(Debug)]
pub(crate) struct RoutedWaveBatchScratch {
    rows: usize,
    gate_tok_stride: usize,
    out_tok_stride: usize,
    gate: TypedBuffer<f32>,
    up: TypedBuffer<f32>,
    out: TypedBuffer<f32>,
}

impl RoutedWaveBatchScratch {
    /// Allocate wave scratch for up to `rows` tokens (capped at [`ROUTED_WAVE_BATCH_TOKENS`]),
    /// or `None` when `model` has no `MoE` layers or `rows < 2`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device allocation fails.
    pub(crate) fn for_model(model: &Model, rows: usize) -> flm_common::Result<Option<Self>> {
        let rows = rows.min(ROUTED_WAVE_BATCH_TOKENS);
        if rows < 2 {
            return Ok(None);
        }
        let mut max_top_k = 0usize;
        let mut max_moe_inter = 0usize;
        for layer in &model.layers {
            if let MlpModule::Moe(m) = &layer.mlp {
                max_top_k = max_top_k.max(m.top_k);
                max_moe_inter = max_moe_inter.max(m.moe_intermediate_size);
            }
        }
        if max_top_k == 0 || max_moe_inter == 0 {
            return Ok(None);
        }
        let ctx = model.context.as_ref();
        let hidden_dim = model.config.hidden_size.max(1);
        let min_align = crate::prefill::batched_gemm::min_storage_offset_alignment_bytes(ctx);
        let align_f32 = min_align.div_ceil(size_of::<f32>()).max(1);
        let gate_tok_stride = (max_top_k * max_moe_inter)
            .max(1)
            .next_multiple_of(align_f32);
        let out_tok_stride = (max_top_k * hidden_dim).max(1).next_multiple_of(align_f32);
        let alloc = |elems: usize| {
            TypedBuffer::<f32>::storage(ctx, rows * elems.max(1))
                .map_err(|e| map_compute_error(model, &e))
        };
        Ok(Some(Self {
            rows,
            gate_tok_stride,
            out_tok_stride,
            gate: alloc(gate_tok_stride)?,
            up: alloc(gate_tok_stride)?,
            out: alloc(out_tok_stride)?,
        }))
    }
}

struct WaveActiveToken {
    t: usize,
    k_w: usize,
    orig_offset: usize,
    chunk_mask: u64,
}

pub(super) fn record_window_routed_experts_batched(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    wave: &RoutedWaveBatchScratch,
    target: RoutedWindowMoeTarget<'_>,
) -> flm_common::Result<()> {
    let RoutedWindowMoeTarget {
        idx,
        moe,
        moe_weights,
        window_experts,
    } = target;
    let model = env.model;
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let hidden_dim = env.hidden_u32 as usize;
    let inter_u32 = u32::try_from(moe.moe_intermediate_size)
        .map_err(|e| flm_common::Error::InvalidShape(format!("moe_inter overflow: {e}")))?;
    let num_experts_u32 = u32::try_from(moe.num_experts)
        .map_err(|e| flm_common::Error::InvalidShape(format!("num_experts overflow: {e}")))?;
    let res_slots_buf = scratch
        .resolved_slots_tokens
        .first()
        .ok_or_else(|| flm_common::Error::Compute("missing resolved_slots buffer".to_owned()))?;
    let dst_buf = scratch
        .expert_out_tokens
        .first()
        .ok_or_else(|| flm_common::Error::Compute("missing expert_out buffer".to_owned()))?;

    let scoped_slices = ScopedSlotWindowSlices::new(state, idx);
    let mut chunk_bindings = ScopedSlotWindowSlices::empty_bindings(env.gpu);
    let slot_pool = scoped_slices.resolve_binding(state, env.gpu, idx, &mut chunk_bindings);

    let stride = scratch.router_tok_stride_elements.max(moe.top_k);
    let mut staged_slots = vec![0u32; env.m_len.saturating_mul(stride)];
    let mut orig_slots_flat = Vec::with_capacity(env.m_len.saturating_mul(moe.top_k));
    let mut active_tokens = Vec::with_capacity(env.m_len);
    let mut mapped_slots = [0u32; MAX_STACK_ROUTER_READBACK];
    let mut first_active_t = None;
    let mut last_write_end = 0usize;

    for t in 0..env.m_len {
        let Some(tok_indices) = scratch
            .top_k_indices_flat
            .get(t * moe.top_k..(t + 1) * moe.top_k)
        else {
            continue;
        };
        let tok_slot_base = t.saturating_mul(stride);
        let orig_offset = orig_slots_flat.len();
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
                        "Routed wave expert index overflows usize; skipping slot"
                    );
                    continue;
                }
            };
            if window_experts.contains(&flm_common::ExpertId::new(exp_usize))
                && let Some(dst_slot) = staged_slots.get_mut(tok_slot_base + k_w)
            {
                let mapped_count = map_resident_slots(state, idx, &[exp_u32], &mut mapped_slots);
                *dst_slot = if slot_pool.is_some() && mapped_count > 0 {
                    mapped_slots[0]
                } else {
                    exp_u32
                };
                orig_slots_flat.push(s);
                k_w += 1;
            }
        }
        if k_w > 0
            && let Some(slot_slice) = staged_slots.get(tok_slot_base..tok_slot_base + k_w)
        {
            if first_active_t.is_none() {
                first_active_t = Some(t);
            }
            last_write_end = tok_slot_base + k_w;
            active_tokens.push(WaveActiveToken {
                t,
                k_w,
                orig_offset,
                chunk_mask: active_slot_chunk_mask(slot_pool, slot_slice),
            });
        }
    }
    let Some(first_t) = first_active_t else {
        return Ok(());
    };
    let write_start = first_t.saturating_mul(stride);
    if let Some(upload_slice) = staged_slots.get(write_start..last_write_end) {
        res_slots_buf
            .write_at(write_start, upload_slice)
            .map_err(map)?;
    }

    let expert_plan = state
        .matmul_plan_for(Some(idx.get()), MatmulProjectionKind::Expert, 1)
        .unwrap_or_else(|| {
            env.gpu.kernels.cached_or_resolve_plan(
                Some(idx.get()),
                MatmulProjectionKind::Expert,
                1,
                flm_common::WeightScheme::Affine4 {
                    group: flm_model::constants::QUANT_GROUP_SIZE,
                },
            )
        });
    let gather = flm_ops::registry::select_single_token_kernel_from_plan(
        expert_plan,
        env.gpu.kernels.gather_qmv_4bit.as_ref(),
        flm_ops::kernels::qgemm::ID_GATHER_QMV_4BIT,
        MatmulProjectionKind::Expert,
    )?;
    let down = flm_ops::registry::select_single_token_kernel_from_plan(
        expert_plan,
        env.gpu.kernels.swiglu_down_proj.as_ref(),
        flm_ops::kernels::qgemm::ID_SWIGLU_DOWN_PROJ,
        MatmulProjectionKind::Expert,
    )?;

    for batch in active_tokens.chunks(wave.rows) {
        for (b_idx, tok) in batch.iter().enumerate() {
            let slots_u32 = u32::try_from(tok.k_w)
                .map_err(|e| flm_common::Error::InvalidShape(format!("k_w overflow: {e}")))?;
            let m_in_tok = scratch.token_m_in_binding(tok.t, hidden_dim).map_err(map)?;
            let slots_tok = scratch
                .token_resolved_slots_binding(tok.t, moe.top_k)
                .map_err(map)?;
            let gate_elems = tok.k_w.saturating_mul(moe.moe_intermediate_size);
            let out_elems = tok.k_w.saturating_mul(hidden_dim);
            let gate_slice =
                BindingSlice::elements(&wave.gate, b_idx * wave.gate_tok_stride, gate_elems)
                    .map_err(map)?;
            let up_slice =
                BindingSlice::elements(&wave.up, b_idx * wave.gate_tok_stride, gate_elems)
                    .map_err(map)?;
            let out_slice =
                BindingSlice::elements(&wave.out, b_idx * wave.out_tok_stride, out_elems)
                    .map_err(map)?;
            let desc = RoutedWindowDispatch {
                m_in_tok: &m_in_tok,
                slots_tok: &slots_tok,
                gate_buf: &gate_slice,
                up_buf: &up_slice,
                out_buf: &out_slice,
                inter_u32,
                num_experts_u32,
                slots_u32,
                chunk_mask: tok.chunk_mask,
            };
            dispatch_routed_gate_up_step(cmd, env, moe_weights, slot_pool, gather, &desc)?;
        }
        cmd.barrier_compute().map_err(map)?;
        for (b_idx, tok) in batch.iter().enumerate() {
            let slots_u32 = u32::try_from(tok.k_w)
                .map_err(|e| flm_common::Error::InvalidShape(format!("k_w overflow: {e}")))?;
            let m_in_tok = scratch.token_m_in_binding(tok.t, hidden_dim).map_err(map)?;
            let slots_tok = scratch
                .token_resolved_slots_binding(tok.t, moe.top_k)
                .map_err(map)?;
            let gate_elems = tok.k_w.saturating_mul(moe.moe_intermediate_size);
            let out_elems = tok.k_w.saturating_mul(hidden_dim);
            let gate_slice =
                BindingSlice::elements(&wave.gate, b_idx * wave.gate_tok_stride, gate_elems)
                    .map_err(map)?;
            let up_slice =
                BindingSlice::elements(&wave.up, b_idx * wave.gate_tok_stride, gate_elems)
                    .map_err(map)?;
            let out_slice =
                BindingSlice::elements(&wave.out, b_idx * wave.out_tok_stride, out_elems)
                    .map_err(map)?;
            let desc = RoutedWindowDispatch {
                m_in_tok: &m_in_tok,
                slots_tok: &slots_tok,
                gate_buf: &gate_slice,
                up_buf: &up_slice,
                out_buf: &out_slice,
                inter_u32,
                num_experts_u32,
                slots_u32,
                chunk_mask: tok.chunk_mask,
            };
            dispatch_routed_down_step(cmd, env, moe_weights, slot_pool, down, &desc)?;
        }
        cmd.barrier(Stage::Compute, Stage::Transfer).map_err(map)?;
        record_wave_scatter_copies(
            cmd,
            env,
            wave,
            dst_buf,
            (batch, &orig_slots_flat, moe.top_k),
        )?;
        cmd.barrier(Stage::Transfer, Stage::Compute).map_err(map)?;
    }
    Ok(())
}

fn record_wave_scatter_copies(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    wave: &RoutedWaveBatchScratch,
    dst_buf: &TypedBuffer<f32>,
    (batch, orig_slots_flat, top_k): (&[WaveActiveToken], &[usize], usize),
) -> flm_common::Result<()> {
    let map = |e: gpu_compute::DeviceError| map_compute_error(env.model, &e);
    for (b_idx, tok) in batch.iter().enumerate() {
        let Some(orig_slots) = orig_slots_flat.get(tok.orig_offset..tok.orig_offset + tok.k_w)
        else {
            continue;
        };
        let tok_base_slot = tok.t.saturating_mul(top_k);
        let src_tok_byte_base = ((b_idx * wave.out_tok_stride) * super::BYTES_PER_F32) as u64;
        let mut i = 0usize;
        while let Some(&start_orig) = orig_slots.get(i) {
            let mut run_len = 1usize;
            while orig_slots
                .get(i + run_len)
                .is_some_and(|&slot| slot == start_orig + run_len)
            {
                run_len += 1;
            }
            cmd.copy_buffer_offsets(
                &wave.out,
                src_tok_byte_base + (i as u64) * env.hidden_bytes,
                dst_buf,
                ((tok_base_slot + start_orig) as u64) * env.hidden_bytes,
                (run_len as u64) * env.hidden_bytes,
            )
            .map_err(map)?;
            i += run_len;
        }
    }
    Ok(())
}
