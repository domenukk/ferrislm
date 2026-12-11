//! Batched GPU attention projections and per-slot attention/recurrence (`L172.C.2`).

use flm_common::Result;
use flm_model::{
    model::{
        LayerState,
        graph_weights::{GqaWeights, KdaWeights, MlaWeights},
    },
    modules::{
        gqa::{
            GqaAttention, GqaBatchBindings, GqaCacheBindings, GqaNormBindings,
            cache::GqaKvPrecision,
        },
        kda::{
            ConvChannelBindings, KdaAttention, KdaBatchBindings, KdaBatchKernels, KdaConvChannels,
            KdaGateBindings, KdaOutNormBindings, KdaRawBindings, KdaSsmBindings,
        },
        mla::MlaAttention,
    },
};
use flm_ops::kernels::{
    ELEMENTWISE_WORKGROUP_SIZE,
    elementwise::ElementwiseParams,
    mla::{
        MlaParams, MlaPrefillAbsorbedParams, device_supports_mla_q4, get_or_compile_mla_q4_kernels,
    },
    rope::RopeParams,
};
use gpu_compute::{Binding, BindingSlice, CommandStream, ComputeKernel, Dispatch, Stage};

use super::{
    ALIGNED_STEP_WORDS_STRIDE, BYTES_PER_F32, DEFAULT_ROPE_THETA_F32, ERR_MISSING_KV_BUF,
    ERR_SLICE_OOB, ERR_UNALIGNED_MLA_KV_A, FALLBACK_STORAGE_ALIGN_BYTES, LockstepExecCtx,
    LockstepGpuScratch, SINGLE_ROW, SINGLE_ROW_U32, dim_u32,
};
use crate::{
    decode::{HeterogeneousBranchSlot, helpers::map_compute_error},
    prefill::batched_gemm::WeightRows,
    speculative::gpu_verify::{BatchedLinearBuffers, dispatch_batched_linear_rows},
};

pub(super) fn record_lockstep_gqa_attention(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &LockstepGpuScratch,
    (gqa, gw): (&GqaAttention, &GqaWeights),
    slots: &mut [HeterogeneousBranchSlot<'_>],
    (layer_idx, pos_offsets): (usize, &[u32]),
) -> Result<()> {
    let model = ctx.model;
    let m = ctx.active_m;
    let lctx = ctx.linear_ctx();
    let q_dim = gqa.num_heads * gqa.head_dim;
    let kv_dim = gqa.num_kv_heads * gqa.head_dim;
    let q_bytes = (q_dim as u64) * BYTES_PER_F32;
    let kv_bytes = (kv_dim as u64) * BYTES_PER_F32;

    for (meta, w, dst) in [
        (&gqa.q_proj, &gw.q, &sc.gqa_q_batch),
        (&gqa.k_proj, &gw.k, &sc.gqa_k_batch),
        (&gqa.v_proj, &gw.v, &sc.gqa_v_batch),
    ] {
        dispatch_batched_linear_rows(
            cmd,
            &lctx,
            meta,
            w,
            &BatchedLinearBuffers {
                in_batch: &sc.attn_in_batch_buf,
                out_batch: dst,
                tile_in: &sc.tile_a_buf,
                tile_out: &sc.tile_b_buf,
            },
            m,
        )?;
    }

    for (slot_i, (slot, &pos_u32)) in slots.iter_mut().zip(pos_offsets.iter()).enumerate() {
        let m_u64 = slot_i as u64;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .and_then(|()| {
                cmd.copy_buffer_offsets(&sc.gqa_q_batch, m_u64 * q_bytes, &sc.gqa_q_row, 0, q_bytes)
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.gqa_k_batch,
                    m_u64 * kv_bytes,
                    &sc.gqa_k_row,
                    0,
                    kv_bytes,
                )
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.gqa_v_batch,
                    m_u64 * kv_bytes,
                    &sc.gqa_v_row,
                    0,
                    kv_bytes,
                )
            })
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .map_err(|e| map_compute_error(model, &e))?;

        let Some(LayerState::Gqa(cache)) = slot.state.model_state.layers.get_mut(layer_idx) else {
            return Err(flm_common::Error::InvalidShape(
                ERR_MISSING_KV_BUF.to_owned(),
            ));
        };
        let kv_buf = cache
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute(ERR_MISSING_KV_BUF.to_owned()))?;
        let words_per_half = kv_buf.len().div_euclid(2);
        let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
        let k_slice = BindingSlice::elements(kv_buf, 0, words_per_half).map_err(map)?;
        let v_slice =
            BindingSlice::elements(kv_buf, words_per_half, words_per_half).map_err(map)?;
        let q_view = BindingSlice::elements(&sc.gqa_q_row, 0, q_dim).map_err(map)?;
        let k_view = BindingSlice::elements(&sc.gqa_k_row, 0, kv_dim).map_err(map)?;
        let v_view = BindingSlice::elements(&sc.gqa_v_row, 0, kv_dim).map_err(map)?;
        let out_view = BindingSlice::elements(&sc.gqa_out_row, 0, q_dim).map_err(map)?;
        let precision: GqaKvPrecision = cache.gqa_precision();
        let core = GqaBatchBindings {
            q: &q_view,
            k: &k_view,
            v: &v_view,
            gate: None,
            norm: GqaNormBindings {
                q: gw.q_norm.as_ref().map(|b| -> &dyn Binding { b }),
                k: gw.k_norm.as_ref().map(|b| -> &dyn Binding { b }),
            },
            cache: GqaCacheBindings {
                kv_cache: kv_buf,
                k_slice: &k_slice,
                v_slice: &v_slice,
            },
            precision,
            value_offset: words_per_half,
            attn_out: &out_view,
        };
        gqa.record_batch(
            cmd,
            ctx.gpu.kernels.as_ref(),
            &core,
            (pos_u32 as usize, SINGLE_ROW),
        )?;
        cache.advance();

        cmd.barrier(Stage::Compute, Stage::Transfer)
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.gqa_out_row,
                    0,
                    &sc.gqa_mid_batch,
                    m_u64 * q_bytes,
                    q_bytes,
                )
            })
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .map_err(|e| map_compute_error(model, &e))?;
    }

    dispatch_batched_linear_rows(
        cmd,
        &lctx,
        &gqa.o_proj,
        &gw.o,
        &BatchedLinearBuffers {
            in_batch: &sc.gqa_mid_batch,
            out_batch: &sc.attn_out_batch_buf,
            tile_in: &sc.tile_a_buf,
            tile_out: &sc.tile_b_buf,
        },
        m,
    )
}

pub(super) fn record_lockstep_mla_attention(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &mut LockstepGpuScratch,
    (mla, mw): (&MlaAttention, &MlaWeights),
    slots: &mut [HeterogeneousBranchSlot<'_>],
    (layer_idx, pos_offsets): (usize, &[u32]),
) -> Result<()> {
    let model = ctx.model;
    let kernels = ctx.gpu.kernels.as_ref();
    let m = ctx.active_m;
    let lctx = ctx.linear_ctx();
    let hidden = mla.hidden_size;
    let kv_rank = mla.kv_a_layernorm.dim;
    let rope_dim = mla.qk_rope_head_dim;
    let align = match model.context.caps().min_storage_buffer_offset_alignment {
        0 => FALLBACK_STORAGE_ALIGN_BYTES,
        v => v,
    };
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let kv_lat_rows = WeightRows::new(&mw.kv_a, (0, kv_rank), hidden, align)
        .map_err(map)?
        .ok_or_else(|| flm_common::Error::Config(ERR_UNALIGNED_MLA_KV_A.to_owned()))?;
    let k_pe_rows = WeightRows::new(&mw.kv_a, (kv_rank, rope_dim), hidden, align)
        .map_err(map)?
        .ok_or_else(|| flm_common::Error::Config(ERR_UNALIGNED_MLA_KV_A.to_owned()))?;
    let in_view = BindingSlice::elements(&sc.attn_in_batch_buf, 0, m * hidden).map_err(map)?;
    let kv_lat_view = BindingSlice::elements(&sc.mla_kv_lat_batch, 0, m * kv_rank).map_err(map)?;
    let k_pe_view = BindingSlice::elements(&sc.mla_k_pe_batch, 0, m * rope_dim).map_err(map)?;

    dispatch_batched_linear_rows(
        cmd,
        &lctx,
        &mla.q_a_proj,
        &mw.q_a,
        &BatchedLinearBuffers {
            in_batch: &sc.attn_in_batch_buf,
            out_batch: &sc.mla_qa_batch,
            tile_in: &sc.tile_a_buf,
            tile_out: &sc.tile_b_buf,
        },
        m,
    )?;
    crate::prefill::batched_gemm::record_gemm_4bit(
        cmd,
        model,
        kernels,
        (&in_view, kv_lat_rows.gemm(), &kv_lat_view),
        (m, kv_rank, hidden),
    )?;
    crate::prefill::batched_gemm::record_gemm_4bit(
        cmd,
        model,
        kernels,
        (&in_view, k_pe_rows.gemm(), &k_pe_view),
        (m, rope_dim, hidden),
    )?;
    cmd.barrier_compute().map_err(map)?;
    if let (Some(g_meta), Some(g_w)) = (mla.g_proj.as_ref(), mw.g.as_ref()) {
        dispatch_batched_linear_rows(
            cmd,
            &lctx,
            g_meta,
            g_w,
            &BatchedLinearBuffers {
                in_batch: &sc.attn_in_batch_buf,
                out_batch: &sc.mla_gate_batch,
                tile_in: &sc.tile_a_buf,
                tile_out: &sc.tile_b_buf,
            },
            m,
        )?;
    }
    mla.q_a_layernorm.record_rows(
        cmd,
        kernels.rmsnorm.as_ref(),
        &sc.mla_qa_batch,
        &mw.q_a_norm,
        &sc.mla_qa_norm_batch,
        m,
    )?;
    mla.kv_a_layernorm.record_rows(
        cmd,
        kernels.rmsnorm.as_ref(),
        &sc.mla_kv_lat_batch,
        &mw.kv_a_norm,
        &sc.mla_kv_lat_norm_batch,
        m,
    )?;
    cmd.barrier_compute().map_err(map)?;
    dispatch_batched_linear_rows(
        cmd,
        &lctx,
        &mla.q_b_proj,
        &mw.q_b,
        &BatchedLinearBuffers {
            in_batch: &sc.mla_qa_norm_batch,
            out_batch: &sc.mla_q_full_batch,
            tile_in: &sc.tile_a_buf,
            tile_out: &sc.tile_b_buf,
        },
        m,
    )?;
    record_mla_slots_and_out_proj(cmd, ctx, sc, (mla, mw), slots, (layer_idx, pos_offsets))
}

fn prepare_mla_q4_decode_indirect(
    ctx: &LockstepExecCtx<'_>,
    sc: &mut LockstepGpuScratch,
    (mla, mw): (&MlaAttention, &MlaWeights),
    pos_offsets: &[u32],
) -> Result<Option<std::sync::Arc<dyn ComputeKernel>>> {
    let model = ctx.model;
    let m = ctx.active_m;
    if !(mla.is_standard_dims()
        && mw.custom_kernels.is_none()
        && mla.kv_b_lora.is_none()
        && mw.kv_b.is_some()
        && device_supports_mla_q4(model.context.caps()))
    {
        return Ok(None);
    }
    let words_len = m * ALIGNED_STEP_WORDS_STRIDE;
    let step_words = sc
        .host_mla_step_words
        .get_mut(..words_len)
        .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
    step_words.fill(0);
    for (slot_i, &pos_u32) in pos_offsets.iter().take(m).enumerate() {
        let base = slot_i * ALIGNED_STEP_WORDS_STRIDE;
        if let Some(w0) = step_words.get_mut(base) {
            *w0 = pos_u32;
        }
        if let Some(w1) = step_words.get_mut(base + 1) {
            *w1 = pos_u32.saturating_add(SINGLE_ROW_U32);
        }
    }
    sc.mla_step_words
        .write(step_words)
        .map_err(|e| map_compute_error(model, &e))?;
    Ok(Some(
        get_or_compile_mla_q4_kernels(&model.context)?.decode_indirect,
    ))
}

fn record_mla_slots_and_out_proj(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &mut LockstepGpuScratch,
    (mla, mw): (&MlaAttention, &MlaWeights),
    slots: &mut [HeterogeneousBranchSlot<'_>],
    (layer_idx, pos_offsets): (usize, &[u32]),
) -> Result<()> {
    let model = ctx.model;
    let kernels = ctx.gpu.kernels.as_ref();
    let m = ctx.active_m;
    let lctx = ctx.linear_ctx();
    let (q_full, kv_rank) = (mla.num_heads * mla.qk_head_dim, mla.kv_a_layernorm.dim);
    let (rope_dim, v_full) = (mla.qk_rope_head_dim, mla.num_heads * mla.v_head_dim);
    let q4_decode_indirect = prepare_mla_q4_decode_indirect(ctx, sc, (mla, mw), pos_offsets)?;
    let prefill_absorbed: Option<&dyn ComputeKernel> = if q4_decode_indirect.is_some() {
        None
    } else if let Some(ref ck) = mw.custom_kernels
        && let Some(ref k) = ck.prefill_absorbed
    {
        Some(k.as_ref())
    } else {
        let (k, _, _) = kernels.mla_prefill_absorbed_kernels()?;
        Some(k)
    };
    let theta_f32 =
        flm_common::sampling::f64_to_f32_lossy(mla.rope_theta.max(0.0), DEFAULT_ROPE_THETA_F32);
    let (q_bytes, lat_bytes) = (
        (q_full as u64) * BYTES_PER_F32,
        (kv_rank as u64) * BYTES_PER_F32,
    );
    let (rope_bytes, v_bytes) = (
        (rope_dim as u64) * BYTES_PER_F32,
        (v_full as u64) * BYTES_PER_F32,
    );
    let cache_row_bytes = lat_bytes + rope_bytes;
    let (heads_u32, rope_dim_u32, qk_head_u32) = (
        dim_u32(mla.num_heads)?,
        dim_u32(rope_dim)?,
        dim_u32(mla.qk_head_dim)?,
    );

    for (slot_i, (slot, &pos_u32)) in slots.iter_mut().zip(pos_offsets.iter()).enumerate() {
        let m_u64 = slot_i as u64;
        let Some(LayerState::Mla(cache)) = slot.state.model_state.layers.get_mut(layer_idx) else {
            return Err(flm_common::Error::InvalidShape(
                ERR_MISSING_KV_BUF.to_owned(),
            ));
        };
        let kv_buf = cache
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute(ERR_MISSING_KV_BUF.to_owned()))?;
        let mut k_rope = RopeParams::linear(
            SINGLE_ROW_U32,
            SINGLE_ROW_U32,
            rope_dim_u32,
            pos_u32,
            theta_f32,
        );
        k_rope.mrope_section_0 = rope_dim_u32;
        let mut q_rope =
            RopeParams::linear(SINGLE_ROW_U32, heads_u32, qk_head_u32, pos_u32, theta_f32);
        q_rope.mrope_section_0 = rope_dim_u32;

        cmd.barrier(Stage::Compute, Stage::Transfer)
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.mla_q_full_batch,
                    m_u64 * q_bytes,
                    &sc.mla_q_row,
                    0,
                    q_bytes,
                )
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.mla_k_pe_batch,
                    m_u64 * rope_bytes,
                    &sc.mla_k_pe_row,
                    0,
                    rope_bytes,
                )
            })
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .and_then(|()| {
                cmd.dispatch_with(
                    kernels.rope_interleaved.as_ref(),
                    Dispatch::new(SINGLE_ROW_U32, SINGLE_ROW_U32, SINGLE_ROW_U32),
                    &[&sc.mla_k_pe_row],
                    bytemuck::bytes_of(&k_rope),
                )
            })
            .and_then(|()| {
                cmd.dispatch_with(
                    kernels.rope_interleaved.as_ref(),
                    Dispatch::new(SINGLE_ROW_U32, heads_u32, SINGLE_ROW_U32),
                    &[&sc.mla_q_row],
                    bytemuck::bytes_of(&q_rope),
                )
            })
            .and_then(|()| cmd.barrier(Stage::Compute, Stage::Transfer))
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.mla_kv_lat_norm_batch,
                    m_u64 * lat_bytes,
                    kv_buf,
                    u64::from(pos_u32) * cache_row_bytes,
                    lat_bytes,
                )
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.mla_k_pe_row,
                    0,
                    kv_buf,
                    u64::from(pos_u32) * cache_row_bytes + lat_bytes,
                    rope_bytes,
                )
            })
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .map_err(|e| map_compute_error(model, &e))?;

        let total_seq = (pos_u32 as usize).saturating_add(SINGLE_ROW);
        let required_kv_elems = total_seq.saturating_mul(kv_rank.saturating_add(rope_dim));
        if required_kv_elems > kv_buf.len() {
            return Err(flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()));
        }
        if let (Some(q4_ind), Some(kv_b)) = (q4_decode_indirect.as_ref(), mw.kv_b.as_ref()) {
            let step_slice =
                BindingSlice::elements(&sc.mla_step_words, slot_i * ALIGNED_STEP_WORDS_STRIDE, 2)
                    .map_err(|e| map_compute_error(model, &e))?;
            let q4_params = MlaParams {
                seq_len: pos_u32.saturating_add(SINGLE_ROW_U32),
                num_heads: heads_u32,
                scale: mla.scale,
            };
            cmd.dispatch_with(
                q4_ind.as_ref(),
                Dispatch::new(heads_u32, SINGLE_ROW_U32, SINGLE_ROW_U32),
                &[
                    &sc.mla_q_row,
                    kv_buf,
                    kv_b.w_q.as_ref(),
                    kv_b.packed_sb.as_ref(),
                    &sc.mla_v_row,
                    &step_slice,
                ],
                bytemuck::bytes_of(&q4_params),
            )
            .map_err(|e| map_compute_error(model, &e))?;
        } else if let Some(absorbed) = prefill_absorbed {
            let kv_b_dense = mw.kv_b_dense.get_or_upload(model.context.as_ref(), mla)?;
            let absorbed_params = MlaPrefillAbsorbedParams {
                past_len: pos_u32,
                num_heads: heads_u32,
                num_tokens: SINGLE_ROW_U32,
                scale: mla.scale,
            };
            cmd.dispatch_with(
                absorbed,
                Dispatch::new(heads_u32, SINGLE_ROW_U32, SINGLE_ROW_U32),
                &[&sc.mla_q_row, kv_buf, kv_b_dense, &sc.mla_v_row],
                bytemuck::bytes_of(&absorbed_params),
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .and_then(|()| {
                cmd.copy_buffer_offsets(&sc.mla_v_row, 0, &sc.mla_v_batch, m_u64 * v_bytes, v_bytes)
            })
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .map_err(|e| map_compute_error(model, &e))?;
        cache.advance();
    }

    if mw.g.is_some() {
        let total_v_u32 = dim_u32(m * v_full)?;
        let v_head_f32 = f32::from(
            u16::try_from(mla.v_head_dim)
                .map_err(|e| flm_common::Error::InvalidShape(format!("v_head_dim: {e}")))?,
        );
        let gate_params = ElementwiseParams {
            num_elements: total_v_u32,
            alpha: v_head_f32,
        };
        cmd.dispatch_with(
            kernels.gate_head.as_ref(),
            Dispatch::linear(total_v_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
            &[&sc.mla_gate_batch, &sc.mla_v_batch],
            bytemuck::bytes_of(&gate_params),
        )
        .and_then(|()| cmd.barrier_compute())
        .map_err(|e| map_compute_error(model, &e))?;
    }

    dispatch_batched_linear_rows(
        cmd,
        &lctx,
        &mla.dense,
        &mw.dense,
        &BatchedLinearBuffers {
            in_batch: &sc.mla_v_batch,
            out_batch: &sc.attn_out_batch_buf,
            tile_in: &sc.tile_a_buf,
            tile_out: &sc.tile_b_buf,
        },
        m,
    )
}

pub(super) fn record_lockstep_kda_attention(
    cmd: &mut CommandStream,
    ctx: &LockstepExecCtx<'_>,
    sc: &LockstepGpuScratch,
    (kda, kw): (&KdaAttention, &KdaWeights),
    slots: &mut [HeterogeneousBranchSlot<'_>],
    layer_idx: usize,
) -> Result<()> {
    let model = ctx.model;
    let m = ctx.active_m;
    let lctx = ctx.linear_ctx();
    let proj_bytes = (kda.proj_dim as u64) * BYTES_PER_F32;
    let heads_bytes = (kda.num_heads as u64) * BYTES_PER_F32;

    for (meta, w, dst) in [
        (&kda.q_proj, &kw.q, &sc.kda_q_batch),
        (&kda.k_proj, &kw.k, &sc.kda_k_batch),
        (&kda.v_proj, &kw.v, &sc.kda_v_batch),
        (&kda.f_proj, &kw.f, &sc.kda_f_batch),
        (&kda.b_proj, &kw.b, &sc.kda_b_batch),
        (&kda.g_proj, &kw.g, &sc.kda_g_batch),
    ] {
        dispatch_batched_linear_rows(
            cmd,
            &lctx,
            meta,
            w,
            &BatchedLinearBuffers {
                in_batch: &sc.attn_in_batch_buf,
                out_batch: dst,
                tile_in: &sc.tile_a_buf,
                tile_out: &sc.tile_b_buf,
            },
            m,
        )?;
    }

    let kda_kernels = KdaBatchKernels::from(ctx.gpu.kernels.as_ref());
    for (slot_i, slot) in slots.iter_mut().enumerate() {
        let m_u64 = slot_i as u64;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.kda_q_batch,
                    m_u64 * proj_bytes,
                    &sc.kda_q_row,
                    0,
                    proj_bytes,
                )
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.kda_k_batch,
                    m_u64 * proj_bytes,
                    &sc.kda_k_row,
                    0,
                    proj_bytes,
                )
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.kda_v_batch,
                    m_u64 * proj_bytes,
                    &sc.kda_v_row,
                    0,
                    proj_bytes,
                )
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.kda_f_batch,
                    m_u64 * proj_bytes,
                    &sc.kda_f_row,
                    0,
                    proj_bytes,
                )
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.kda_b_batch,
                    m_u64 * heads_bytes,
                    &sc.kda_b_row,
                    0,
                    heads_bytes,
                )
            })
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.kda_g_batch,
                    m_u64 * proj_bytes,
                    &sc.kda_g_row,
                    0,
                    proj_bytes,
                )
            })
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .map_err(|e| map_compute_error(model, &e))?;

        let Some(LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        }) = slot.state.model_state.layers.get(layer_idx)
        else {
            return Err(flm_common::Error::InvalidShape(
                ERR_MISSING_KV_BUF.to_owned(),
            ));
        };
        let cq = conv_q
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute(ERR_MISSING_KV_BUF.to_owned()))?;
        let ck = conv_k
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute(ERR_MISSING_KV_BUF.to_owned()))?;
        let cv = conv_v
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute(ERR_MISSING_KV_BUF.to_owned()))?;
        let ssm_buf = ssm
            .device_state()
            .ok_or_else(|| flm_common::Error::Compute(ERR_MISSING_KV_BUF.to_owned()))?;
        let core = KdaBatchBindings {
            raw: KdaRawBindings {
                q: &sc.kda_q_row,
                k: &sc.kda_k_row,
                v: &sc.kda_v_row,
                f: &sc.kda_f_row,
                b: &sc.kda_b_row,
                g: &sc.kda_g_row,
            },
            conv: KdaConvChannels {
                q: ConvChannelBindings {
                    weight: &kw.q_conv,
                    state: cq,
                    out: &sc.kda_q_conv,
                },
                k: ConvChannelBindings {
                    weight: &kw.k_conv,
                    state: ck,
                    out: &sc.kda_k_conv,
                },
                v: ConvChannelBindings {
                    weight: &kw.v_conv,
                    state: cv,
                    out: &sc.kda_v_conv,
                },
            },
            gate: KdaGateBindings {
                decay: &sc.kda_decay,
                beta: &sc.kda_beta,
                dt_bias: &kw.dt_bias,
                a_log: &kw.a_log,
            },
            ssm: KdaSsmBindings {
                state: ssm_buf,
                out: &sc.kda_ssm_out,
            },
            out_norm: KdaOutNormBindings {
                weight: &kw.o_norm,
                out: &sc.kda_norm_out,
            },
        };
        kda.record_batch(cmd, &kda_kernels, &core, SINGLE_ROW)?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .and_then(|()| {
                cmd.copy_buffer_offsets(
                    &sc.kda_norm_out,
                    0,
                    &sc.kda_mid_batch,
                    m_u64 * proj_bytes,
                    proj_bytes,
                )
            })
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .map_err(|e| map_compute_error(model, &e))?;
    }

    dispatch_batched_linear_rows(
        cmd,
        &lctx,
        &kda.o_proj,
        &kw.o,
        &BatchedLinearBuffers {
            in_batch: &sc.kda_mid_batch,
            out_batch: &sc.attn_out_batch_buf,
            tile_in: &sc.tile_a_buf,
            tile_out: &sc.tile_b_buf,
        },
        m,
    )
}
