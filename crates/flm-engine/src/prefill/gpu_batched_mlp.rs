//! Dense and MoE MLP tile execution helpers for [`super::gpu_batched`].
use std::sync::Arc;

use flm_common::LayerIdx;
use flm_model::{
    model::{
        Model,
        graph_weights::{DenseWeights, DeviceQuantWeights, MoeWeights},
    },
    modules::{DenseMlp, MoeBlock},
};
use flm_ops::kernels::sampling::{
    GatherQmmSmallMParams, ID_GATHER_QMM_SMALL_M, ID_QMM_SMALL_M, QmmSmallMParams,
    RouterResolveParams,
};
use gpu_compute::{CommandStream, ComputeKernel, Dispatch, Stage, TypedBuffer};

use super::{
    ChunkedPrefill, PrefillRegime, SMALL_M_MAX_BATCH,
    gpu_batched::{
        BYTES_PER_F32, GpuPrefillScratch, MAX_UNFLUSHED_CHUNK_TOKENS,
        flush_chunk_cmd_slice_and_poll_cancel, poll_mid_chunk_cancel,
    },
    release_transient_slot_pins,
};
use crate::{
    decode::helpers::{
        MAX_STACK_ROUTER_READBACK, forward_params, map_compute_error, resolve_layer_residency,
    },
    state::{GpuDecodeState, SessionState},
    state_machine::record::ScopedSlotWindowSlices,
};

static FLM_PREFILL_MLP_DISPATCH_GROUPS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static LAST_RESOLVED_PREFILL_MLP_PLAN: std::cell::Cell<Option<flm_ops::registry::MatmulPlan>> =
        const { std::cell::Cell::new(None) };
}

/// Total number of prefill MLP dispatch groups recorded across layers (`L153.C.3`).
#[must_use]
pub fn prefill_mlp_dispatch_groups_total() -> u64 {
    FLM_PREFILL_MLP_DISPATCH_GROUPS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset the global counter of prefill MLP dispatch groups (`L153.C.3`).
pub fn reset_prefill_mlp_dispatch_groups_total() {
    FLM_PREFILL_MLP_DISPATCH_GROUPS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
    LAST_RESOLVED_PREFILL_MLP_PLAN.with(|cell| cell.set(None));
}

/// Return the most recently resolved prefill MLP [`flm_ops::registry::MatmulPlan`] (`L153.C.3`).
#[must_use]
pub fn last_resolved_prefill_mlp_plan() -> Option<flm_ops::registry::MatmulPlan> {
    LAST_RESOLVED_PREFILL_MLP_PLAN.with(std::cell::Cell::get)
}

/// Resolves the prefill MLP matmul plan for chunk token length `m_len` (`L153.C.3`).
#[must_use]
pub fn resolve_prefill_mlp_plan(
    state: &SessionState,
    layer_idx: Option<usize>,
    m_len: usize,
    scheme: flm_common::WeightScheme,
) -> flm_ops::registry::MatmulPlan {
    let plan = if m_len > SMALL_M_MAX_BATCH {
        if let Some(cached) = state.matmul_plan_for(
            layer_idx,
            flm_ops::registry::MatmulProjectionKind::Mlp,
            m_len,
        ) {
            cached
        } else {
            let mut fallback_caps = flm_ops::device::cpu::CPU_DEVICE_CAPS;
            fallback_caps.has_integer_dot_product = true;
            flm_ops::registry::MatmulPlan::resolve(m_len, scheme, &fallback_caps)
        }
    } else {
        flm_ops::registry::MatmulPlan::SmallMMmq
    };
    LAST_RESOLVED_PREFILL_MLP_PLAN.with(|cell| cell.set(Some(plan)));
    plan
}

pub(crate) fn record_layer_mlp_plan_and_dispatch_groups(
    state: &SessionState,
    idx: LayerIdx,
    m_len: usize,
    group_size: usize,
    cached_layer_plans: Option<&[flm_ops::registry::MatmulPlan]>,
) -> flm_ops::registry::MatmulPlan {
    let mlp_plan = if let Some(replayed) =
        cached_layer_plans.and_then(|plans| plans.get(idx.get()).copied())
    {
        LAST_RESOLVED_PREFILL_MLP_PLAN.with(|cell| cell.set(Some(replayed)));
        replayed
    } else {
        let scheme = flm_common::WeightScheme::Affine4 {
            group: group_size.max(flm_model::constants::QUANT_GROUP_SIZE),
        };
        resolve_prefill_mlp_plan(state, Some(idx.get()), m_len, scheme)
    };
    super::gpu_batched::record_gpu_prefill_trace_event(
        super::gpu_batched::GpuPrefillTraceEvent::MatmulPlanSelected {
            chunk_len: m_len,
            plan: mlp_plan,
        },
    );
    let groups_delta = if mlp_plan == flm_ops::registry::MatmulPlan::SmallMMmq {
        let raw_groups = m_len.div_ceil(SMALL_M_MAX_BATCH).max(1);
        match u64::try_from(raw_groups) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    raw_groups,
                    error = %err,
                    "Small-M dispatch group count overflows u64"
                );
                1
            }
        }
    } else {
        1
    };
    FLM_PREFILL_MLP_DISPATCH_GROUPS_TOTAL
        .fetch_add(groups_delta, std::sync::atomic::Ordering::Relaxed);
    mlp_plan
}

pub(super) struct QmmSmallMDispatch<'a> {
    pub in_x: &'a dyn gpu_compute::Binding,
    pub weights: &'a DeviceQuantWeights,
    pub out_y: &'a dyn gpu_compute::Binding,
    pub m_tokens: u32,
    pub out_features: u32,
    pub in_features: u32,
}
pub(super) fn dispatch_qmm_small_m_cmd(
    cmd: &mut CommandStream,
    model: &Model,
    plan: flm_ops::registry::MatmulPlan,
    kind: flm_ops::registry::MatmulProjectionKind,
    kernel: &dyn ComputeKernel,
    desc: &QmmSmallMDispatch<'_>,
) -> flm_common::Result<()> {
    let selected = flm_ops::registry::select_batched_kernel_from_plan(
        plan,
        kernel,
        ID_QMM_SMALL_M,
        kind,
        desc.m_tokens as usize,
    )?;
    debug_assert_eq!(selected.id(), ID_QMM_SMALL_M);
    let params = QmmSmallMParams {
        m_tokens: desc.m_tokens,
        out_features: desc.out_features,
        in_features: desc.in_features,
        pad: 0,
    };
    let grid = Dispatch::linear(desc.out_features);
    let recorded = match &desc.weights.scale_bias {
        flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => cmd
            .dispatch_with(
                selected,
                grid,
                &[
                    desc.in_x,
                    desc.weights.w_q.as_ref(),
                    packed_sb.as_ref(),
                    desc.out_y,
                ],
                bytemuck::bytes_of(&params),
            ),
        flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
            cmd.dispatch_with(
                selected,
                grid,
                &[
                    desc.in_x,
                    desc.weights.w_q.as_ref(),
                    scales,
                    biases,
                    desc.out_y,
                ],
                bytemuck::bytes_of(&params),
            )
        }
        flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
            return Err(flm_common::Error::Config(
                "qmm_small_m does not support MXFP4 scale buffers".to_owned(),
            ));
        }
    };
    recorded.map_err(|e| map_compute_error(model, &e))
}
pub(super) struct GatherQmmSmallMDispatch<'a> {
    pub in_x: &'a TypedBuffer<f32>,
    pub unique_slots_buf: &'a TypedBuffer<u32>,
    pub token_mask_buf: &'a TypedBuffer<u32>,
    pub weights: &'a DeviceQuantWeights,
    pub out_y: &'a TypedBuffer<f32>,
    pub m_tokens: u32,
    pub out_features: u32,
    pub in_features: u32,
    pub num_unique_experts: u32,
    pub num_experts: u32,
}
pub(super) fn dispatch_gather_qmm_small_m_cmd(
    cmd: &mut CommandStream,
    model: &Model,
    plan: flm_ops::registry::MatmulPlan,
    kind: flm_ops::registry::MatmulProjectionKind,
    kernel: &dyn ComputeKernel,
    desc: &GatherQmmSmallMDispatch<'_>,
) -> flm_common::Result<()> {
    let selected = flm_ops::registry::select_batched_kernel_from_plan(
        plan,
        kernel,
        ID_GATHER_QMM_SMALL_M,
        kind,
        desc.m_tokens as usize,
    )?;
    debug_assert_eq!(selected.id(), ID_GATHER_QMM_SMALL_M);
    let params = GatherQmmSmallMParams {
        m_tokens: desc.m_tokens,
        out_features: desc.out_features,
        in_features: desc.in_features,
        num_unique_experts: desc.num_unique_experts,
        overflow_slot_idx: desc.num_experts,
    };
    let grid = Dispatch::new(desc.out_features, desc.num_unique_experts, 1);
    let recorded = match &desc.weights.scale_bias {
        flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => cmd
            .dispatch_with(
                selected,
                grid,
                &[
                    desc.in_x,
                    desc.unique_slots_buf,
                    desc.token_mask_buf,
                    desc.weights.w_q.as_ref(),
                    packed_sb.as_ref(),
                    desc.out_y,
                ],
                bytemuck::bytes_of(&params),
            ),
        flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
            cmd.dispatch_with(
                selected,
                grid,
                &[
                    desc.in_x,
                    desc.unique_slots_buf,
                    desc.token_mask_buf,
                    desc.weights.w_q.as_ref(),
                    scales,
                    biases,
                    desc.out_y,
                ],
                bytemuck::bytes_of(&params),
            )
        }
        flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
            return Err(flm_common::Error::Config(
                "qmm_small_m does not support MXFP4 scale buffers".to_owned(),
            ));
        }
    };
    recorded.map_err(|e| map_compute_error(model, &e))
}
/// Per-chunk rotary position coordinate mode for GPU batched prefill (`L180.E`).
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::prefill) enum PrefillChunkPositions<'a> {
    /// Standard sequential 1D positions `past_len .. past_len + rows`.
    #[default]
    Linear,
    /// Pre-uploaded chunk-wide 3D `M-RoPE` coordinates `[t, h, w]` packed at storage-aligned
    /// sub-block element offsets (`sub_idx * sub_block_stride_u32`) with section widths `[s0, s1, s2]`.
    MRope {
        /// Pre-uploaded chunk-wide `u32` buffer holding all sub-blocks for the active chunk.
        coords_buf: &'a TypedBuffer<u32>,
        /// Maximum rows per batched sub-block (`block.rows`, e.g. `128`).
        sub_block_rows: usize,
        /// Aligned `u32` element stride between consecutive sub-blocks in `coords_buf`.
        sub_block_stride_u32: usize,
        /// 3D `M-RoPE` section pair counts `[s0, s1, s2]`.
        sections: [u32; 3],
    },
}

pub(super) struct GpuChunkExecEnv<'a> {
    pub model: &'a Model,
    pub gpu: &'a Arc<GpuDecodeState>,
    pub qmm_small_m_kernel: &'a dyn ComputeKernel,
    pub gather_qmm_small_m_kernel: &'a dyn ComputeKernel,
    pub gather_qmm_small_m_slot_pool_kernel: &'a dyn ComputeKernel,
    pub regime: PrefillRegime,
    pub m_len: usize,
    pub hidden_u32: u32,
    pub hidden_bytes: u64,
    pub cached_layer_plans: Option<&'a [flm_ops::registry::MatmulPlan]>,
    pub chunk_positions: PrefillChunkPositions<'a>,
}
fn execute_dense_mlp_lora_per_token(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
) -> flm_common::Result<()> {
    let model = env.model;
    for t in 0..env.m_len {
        let (h_tok_slice, m_in_tok_slice);
        let (h_tok, m_in_tok): (&dyn gpu_compute::Binding, &dyn gpu_compute::Binding) =
            if scratch.h_tokens.len() > 1 {
                let (Some(h), Some(m)) = (scratch.h_tokens.get(t), scratch.m_in_tokens.get(t))
                else {
                    continue;
                };
                (h, m)
            } else {
                h_tok_slice = scratch
                    .token_h_binding(t, model.config.hidden_size)
                    .map_err(|e| map_compute_error(model, &e))?;
                m_in_tok_slice = scratch
                    .token_m_in_binding(t, model.config.hidden_size)
                    .map_err(|e| map_compute_error(model, &e))?;
                (&h_tok_slice, &m_in_tok_slice)
            };
        let mut params_t =
            forward_params(env.gpu, &state.model_state, model.hidden_clip, None, None);
        params_t.h_buf = h_tok;
        model.record_layer_dense_from_m_in(cmd, &params_t, idx, m_in_tok)?;
        if env.m_len > MAX_UNFLUSHED_CHUNK_TOKENS
            && (t + 1).is_multiple_of(MAX_UNFLUSHED_CHUNK_TOKENS)
            && t + 1 < env.m_len
        {
            flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
        }
    }
    Ok(())
}

pub(super) fn execute_dense_mlp_tiles(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    dense: &DenseMlp,
    dense_weights: &DenseWeights,
) -> flm_common::Result<()> {
    let model = env.model;
    let mlp_plan = record_layer_mlp_plan_and_dispatch_groups(
        state,
        idx,
        env.m_len,
        dense.gate_proj.group_size,
        env.cached_layer_plans,
    );
    if dense_batched::try_record_batched_dense_mlp(cmd, env, scratch, (dense, dense_weights))? {
        return Ok(());
    }
    if dense.has_active_lora()
        || dense_weights.gate.is_non_affine4()
        || dense_weights.up.is_non_affine4()
        || dense_weights.down.is_non_affine4()
    {
        return execute_dense_mlp_lora_per_token(cmd, env, state, scratch, idx);
    }
    let inter_dim = dense.intermediate_size;
    let inter_u32 = u32::try_from(inter_dim)
        .map_err(|e| flm_common::Error::InvalidShape(format!("inter_dim overflow: {e}")))?;
    let inter_bytes = (inter_dim * BYTES_PER_F32) as u64;
    if mlp_plan != flm_ops::registry::MatmulPlan::SmallMMmq && env.m_len > SMALL_M_MAX_BATCH {
        return dispatch_dense_large_m(DenseLargeMArgs {
            cmd,
            env,
            state,
            scratch,
            idx,
            mlp_plan,
            dense_weights,
            inter_u32,
            inter_bytes,
        });
    }
    let min_align = model
        .context
        .caps()
        .min_storage_buffer_offset_alignment
        .max(16);
    let can_slice_inter = inter_bytes.is_multiple_of(min_align);
    let mut tile_start = 0usize;
    while tile_start < env.m_len {
        let tile_m = (env.m_len - tile_start).min(SMALL_M_MAX_BATCH);
        let tile_m_u32 = u32::try_from(tile_m)
            .map_err(|e| flm_common::Error::InvalidShape(format!("tile_m overflow: {e}")))?;
        let tile_off_bytes = (tile_start as u64) * env.hidden_bytes;
        let m_in_slice;
        let in_x_binding: &dyn gpu_compute::Binding =
            if scratch.m_in_tokens.len() <= 1 && tile_off_bytes.is_multiple_of(min_align) {
                cmd.barrier_compute()
                    .map_err(|e| map_compute_error(model, &e))?;
                m_in_slice = gpu_compute::BindingSlice::elements(
                    &scratch.m_in_batch_buf,
                    tile_start * (env.hidden_u32 as usize),
                    tile_m * (env.hidden_u32 as usize),
                )
                .map_err(|e| map_compute_error(model, &e))?;
                &m_in_slice
            } else {
                cmd.barrier(Stage::Compute, Stage::Transfer)
                    .map_err(|e| map_compute_error(model, &e))?;
                cmd.copy_buffer_offsets(
                    &scratch.m_in_batch_buf,
                    tile_off_bytes,
                    &scratch.m_in_tile_buf,
                    0,
                    (tile_m as u64) * env.hidden_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
                cmd.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| map_compute_error(model, &e))?;
                &scratch.m_in_tile_buf
            };
        dispatch_qmm_small_m_cmd(
            cmd,
            model,
            mlp_plan,
            flm_ops::registry::MatmulProjectionKind::Mlp,
            env.qmm_small_m_kernel,
            &QmmSmallMDispatch {
                in_x: in_x_binding,
                weights: &dense_weights.gate,
                out_y: &scratch.dense_gate_tile_buf,
                m_tokens: tile_m_u32,
                out_features: inter_u32,
                in_features: env.hidden_u32,
            },
        )?;
        dispatch_qmm_small_m_cmd(
            cmd,
            model,
            mlp_plan,
            flm_ops::registry::MatmulProjectionKind::Mlp,
            env.qmm_small_m_kernel,
            &QmmSmallMDispatch {
                in_x: in_x_binding,
                weights: &dense_weights.up,
                out_y: &scratch.dense_up_tile_buf,
                m_tokens: tile_m_u32,
                out_features: inter_u32,
                in_features: env.hidden_u32,
            },
        )?;
        if can_slice_inter {
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
        } else {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
        }
        for m in 0..tile_m {
            let t = tile_start + m;
            if t >= env.m_len {
                break;
            }
            let h_slice;
            let h_tok: &dyn gpu_compute::Binding = if scratch.h_tokens.len() <= 1 {
                h_slice = scratch
                    .token_h_binding(t, env.hidden_u32 as usize)
                    .map_err(|e| map_compute_error(model, &e))?;
                &h_slice
            } else if let Some(tok) = scratch.h_tokens.get(t) {
                tok
            } else {
                continue;
            };
            let (gate_slice, up_slice);
            let (gate_in, up_in): (&dyn gpu_compute::Binding, &dyn gpu_compute::Binding) =
                if can_slice_inter {
                    gate_slice = gpu_compute::BindingSlice::elements(
                        &scratch.dense_gate_tile_buf,
                        m * inter_dim,
                        inter_dim,
                    )
                    .map_err(|e| map_compute_error(model, &e))?;
                    up_slice = gpu_compute::BindingSlice::elements(
                        &scratch.dense_up_tile_buf,
                        m * inter_dim,
                        inter_dim,
                    )
                    .map_err(|e| map_compute_error(model, &e))?;
                    (&gate_slice, &up_slice)
                } else {
                    cmd.copy_buffer_offsets(
                        &scratch.dense_gate_tile_buf,
                        (m as u64) * inter_bytes,
                        &scratch.dense_gate_tok_buf,
                        0,
                        inter_bytes,
                    )
                    .map_err(|e| map_compute_error(model, &e))?;
                    cmd.copy_buffer_offsets(
                        &scratch.dense_up_tile_buf,
                        (m as u64) * inter_bytes,
                        &scratch.dense_up_tok_buf,
                        0,
                        inter_bytes,
                    )
                    .map_err(|e| map_compute_error(model, &e))?;
                    cmd.barrier(Stage::Transfer, Stage::Compute)
                        .map_err(|e| map_compute_error(model, &e))?;
                    (&scratch.dense_gate_tok_buf, &scratch.dense_up_tok_buf)
                };
            let mut params_t =
                forward_params(env.gpu, &state.model_state, model.hidden_clip, None, None);
            params_t.h_buf = h_tok;
            model.record_layer_dense_from_gate_up(cmd, &params_t, idx, gate_in, up_in)?;
            if can_slice_inter {
                cmd.barrier_compute()
                    .map_err(|e| map_compute_error(model, &e))?;
            } else {
                cmd.barrier(Stage::Compute, Stage::Transfer)
                    .map_err(|e| map_compute_error(model, &e))?;
            }
        }
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        tile_start += tile_m;
        if env.m_len > MAX_UNFLUSHED_CHUNK_TOKENS
            && tile_start.is_multiple_of(MAX_UNFLUSHED_CHUNK_TOKENS)
            && tile_start < env.m_len
        {
            flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
        }
    }
    Ok(())
}
fn read_non_streaming_router_indices(
    model: &Model,
    scratch: &mut GpuPrefillScratch,
    m_len: usize,
    top_k: usize,
) -> flm_common::Result<()> {
    if scratch.indices_tokens.len() <= 1 {
        if let Some(idx_buf) = scratch.indices_tokens.first()
            && m_len > 0
        {
            let stride = scratch.router_tok_stride_elements.max(top_k);
            let span_words = (m_len - 1) * stride + top_k;
            let mut raw = vec![0u32; span_words];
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
            }
        }
    }
    Ok(())
}

pub(super) fn execute_non_streaming_moe_tiles(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &mut GpuPrefillScratch,
    idx: LayerIdx,
    moe: &MoeBlock,
    moe_weights: &MoeWeights,
) -> flm_common::Result<()> {
    if moe_weights.experts_gate.is_non_affine4()
        || moe_weights.experts_up.is_non_affine4()
        || moe_weights.experts_down.is_non_affine4()
        || moe_weights.shared_gate.is_non_affine4()
        || moe_weights.shared_up.is_non_affine4()
        || moe_weights.shared_down.is_non_affine4()
        || moe.shared_gate_lora.is_some()
        || moe.shared_up_lora.is_some()
        || env.model.residual_multiplier().is_some()
    {
        return execute_fully_resident_moe_tokens(cmd, env, state, scratch, idx, moe);
    }
    let model = env.model;
    let m_len = env.m_len;
    let mlp_plan = record_layer_mlp_plan_and_dispatch_groups(
        state,
        idx,
        m_len,
        moe.shared_gate_proj.group_size,
        env.cached_layer_plans,
    );
    let resolve_params = RouterResolveParams {
        layer_idx: u32_or_zero_router_param(idx.get()),
        top_k: u32_or_zero_router_param(moe.top_k),
        lut_stride: 0,
        slots_per_chunk: 0,
    };
    if moe_csr::try_execute_csr_moe_chunk(
        cmd,
        env,
        state,
        scratch,
        (idx, moe, Some(moe_weights)),
        &resolve_params,
    )? {
        return Ok(());
    }
    let flat_len = m_len * moe.top_k;
    read_non_streaming_router_indices(model, scratch, m_len, moe.top_k)?;
    let top_k_slice = scratch.top_k_indices_flat.get(..flat_len).unwrap_or(&[]);
    let csr_buckets = matches!(env.regime, PrefillRegime::LargeChunk { .. }).then(|| {
        ChunkedPrefill::build_csr_expert_buckets(top_k_slice, m_len, moe.top_k, moe.num_experts)
    });
    let shared_inter = moe.shared_gate_proj.out_features.max(1);
    let shared_inter_u32 = u32::try_from(shared_inter)
        .map_err(|e| flm_common::Error::InvalidShape(format!("shared_inter overflow: {e}")))?;
    let shared_inter_bytes = (shared_inter * BYTES_PER_F32) as u64;
    let moe_inter = moe.moe_intermediate_size.max(1);
    let moe_inter_u32 = u32::try_from(moe_inter)
        .map_err(|e| flm_common::Error::InvalidShape(format!("moe_inter overflow: {e}")))?;
    let moe_inter_bytes = (moe_inter * BYTES_PER_F32) as u64;
    let num_experts_u32 = u32::try_from(moe.num_experts)
        .map_err(|e| flm_common::Error::InvalidShape(format!("num_experts overflow: {e}")))?;
    let mut tile_start = 0usize;
    while tile_start < m_len {
        poll_mid_chunk_cancel()?;
        let tile_m = (m_len - tile_start).min(SMALL_M_MAX_BATCH);
        let tile_m_u32 = u32::try_from(tile_m)
            .map_err(|e| flm_common::Error::InvalidShape(format!("tile_m overflow: {e}")))?;
        let expert_plan = state
            .matmul_plan_for(
                Some(idx.get()),
                flm_ops::registry::MatmulProjectionKind::Expert,
                m_len,
            )
            .unwrap_or_else(|| {
                env.gpu.kernels.cached_or_resolve_plan(
                    Some(idx.get()),
                    flm_ops::registry::MatmulProjectionKind::Expert,
                    m_len,
                    flm_common::WeightScheme::Affine4 {
                        group: flm_model::constants::QUANT_GROUP_SIZE,
                    },
                )
            });
        scratch.union_ws.populate_from_tile(
            top_k_slice,
            csr_buckets.as_ref(),
            tile_start,
            tile_m,
            moe.top_k,
            moe.num_experts,
        );
        let num_unique = scratch.union_ws.unique_expert_slots.len();
        let num_unique_u32 = u32::try_from(num_unique)
            .map_err(|e| flm_common::Error::InvalidShape(format!("num_unique overflow: {e}")))?;
        scratch
            .unique_slots_buf
            .write(&scratch.union_ws.unique_expert_slots)
            .map_err(|e| map_compute_error(model, &e))?;
        scratch
            .token_mask_buf
            .write(&scratch.union_ws.token_expert_mask)
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.copy_buffer_offsets(
            &scratch.m_in_batch_buf,
            (tile_start as u64) * env.hidden_bytes,
            &scratch.m_in_tile_buf,
            0,
            (tile_m as u64) * env.hidden_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;
        if moe.shared_gate_proj.out_features > 0 {
            for (weights, out_y) in [
                (&moe_weights.shared_gate, &scratch.shared_gate_tile_buf),
                (&moe_weights.shared_up, &scratch.shared_up_tile_buf),
            ] {
                dispatch_qmm_small_m_cmd(
                    cmd,
                    model,
                    mlp_plan,
                    flm_ops::registry::MatmulProjectionKind::Mlp,
                    env.qmm_small_m_kernel,
                    &QmmSmallMDispatch {
                        in_x: &scratch.m_in_tile_buf,
                        weights,
                        out_y,
                        m_tokens: tile_m_u32,
                        out_features: shared_inter_u32,
                        in_features: env.hidden_u32,
                    },
                )?;
            }
        }
        for (weights, out_y) in [
            (&moe_weights.experts_gate, &scratch.routed_gate_tile_buf),
            (&moe_weights.experts_up, &scratch.routed_up_tile_buf),
        ] {
            dispatch_gather_qmm_small_m_cmd(
                cmd,
                model,
                expert_plan,
                flm_ops::registry::MatmulProjectionKind::Expert,
                env.gather_qmm_small_m_kernel,
                &GatherQmmSmallMDispatch {
                    in_x: &scratch.m_in_tile_buf,
                    unique_slots_buf: &scratch.unique_slots_buf,
                    token_mask_buf: &scratch.token_mask_buf,
                    weights,
                    out_y,
                    m_tokens: tile_m_u32,
                    out_features: moe_inter_u32,
                    in_features: env.hidden_u32,
                    num_unique_experts: num_unique_u32,
                    num_experts: num_experts_u32,
                },
            )?;
        }
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        record_non_streaming_moe_tile_tokens(
            cmd,
            env,
            state,
            scratch,
            idx,
            moe,
            &MoeTileSliceSpec {
                tile_start,
                tile_m,
                num_unique,
                shared_inter_bytes,
                moe_inter_bytes,
            },
        )?;
        tile_start += tile_m;
        if tile_start < m_len {
            submit_wait_reset(cmd, model)?;
        }
    }
    Ok(())
}
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GatherQmmSmallMSlotPoolParams {
    pub m_tokens: u32,
    pub out_features: u32,
    pub in_features: u32,
    pub num_unique_experts: u32,
    pub overflow_slot_idx: u32,
    pub layer_idx: u32,
    pub lut_stride: u32,
    pub slots_per_chunk: u32,
    pub slot_stride_words: u32,
    pub proj_w_offset_words: u32,
    pub proj_s_offset_bytes: u32,
    pub proj_b_offset_bytes: u32,
    pub window_base_slot: u32,
    pub window_slot_count: u32,
    pub top_k: u32,
    pub router_tok_stride: u32,
}
struct CachedSlotPoolKernelEntry {
    device: std::sync::Weak<dyn gpu_compute::ComputeDevice>,
    tile_m: u32,
    group_size: u32,
    packed_sb: bool,
    kernel: std::sync::Weak<dyn ComputeKernel>,
}

static SLOT_POOL_KERNEL_CACHE: std::sync::OnceLock<
    std::sync::Mutex<Vec<CachedSlotPoolKernelEntry>>,
> = std::sync::OnceLock::new();

#[cfg(test)]
pub(crate) fn compile_gather_qmm_small_m_slot_pool_kernel(
    ctx: &Arc<dyn gpu_compute::ComputeDevice>,
    tile_m: u32,
    group_size: u32,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    compile_gather_qmm_small_m_slot_pool_kernel_inner(ctx, tile_m, group_size, false)
}

pub(crate) fn compile_gather_qmm_small_m_slot_pool_packed_kernel(
    ctx: &Arc<dyn gpu_compute::ComputeDevice>,
    tile_m: u32,
    group_size: u32,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let packed_sb = !ctx.as_any().is::<flm_ops::CpuDevice>();
    compile_gather_qmm_small_m_slot_pool_kernel_inner(ctx, tile_m, group_size, packed_sb)
}

fn compile_gather_qmm_small_m_slot_pool_kernel_inner(
    ctx: &Arc<dyn gpu_compute::ComputeDevice>,
    tile_m: u32,
    group_size: u32,
    packed_sb: bool,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let eff_group = if group_size == 0 { 32 } else { group_size };
    let eff_tile_m = if tile_m == 0 { 8 } else { tile_m };
    let cache = SLOT_POOL_KERNEL_CACHE.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|e| e.device.strong_count() > 0 && e.kernel.strong_count() > 0);
        for entry in guard.iter() {
            if entry.tile_m == eff_tile_m
                && entry.group_size == eff_group
                && entry.packed_sb == packed_sb
                && entry
                    .device
                    .upgrade()
                    .is_some_and(|strong| Arc::ptr_eq(&strong, ctx))
                && let Some(k) = entry.kernel.upgrade()
            {
                return Ok(k);
            }
        }
    }
    let tpl = flm_ops::shader::gather_qmm_small_m::Params::builder()
        .scalar(flm_ops::shader::gather_qmm_small_m::Scalar::F32)
        .workgroup_size(64)
        .quant_group_size(eff_group)
        .max_m(eff_tile_m)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(true)
        .packed_sb(packed_sb)
        .build()
        .template();
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
        ctx.as_ref(),
        ID_GATHER_QMM_SMALL_M,
        "gather_qmm_small_m_4bit_kernel",
        Some(&tpl),
        None,
    );
    let compiled = ctx.compile(&spec).map_err(|e| {
        flm_common::Error::Compute(format!("compile gather_qmm_small_m (slot_pool): {e}"))
    })?;
    {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|entry| entry.device.strong_count() > 0 && entry.kernel.strong_count() > 0);
        guard.push(CachedSlotPoolKernelEntry {
            device: Arc::downgrade(ctx),
            tile_m: eff_tile_m,
            group_size: eff_group,
            packed_sb,
            kernel: Arc::downgrade(&compiled),
        });
    }
    Ok(compiled)
}
fn u32_or_zero_router_param(v: usize) -> u32 {
    match u32::try_from(v) {
        Ok(x) => x,
        Err(e) => {
            tracing::debug!(v, error = %e, "usize exceeds u32::MAX in RouterResolveParams; defaulting to 0");
            0
        }
    }
}

pub(super) fn execute_fully_resident_moe_tokens(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    moe: &MoeBlock,
) -> flm_common::Result<()> {
    const MAX_UNFLUSHED_UNBATCHED_MOE_TOKENS: usize = 32;
    let model = env.model;
    let mlp_plan = record_layer_mlp_plan_and_dispatch_groups(
        state,
        idx,
        env.m_len,
        moe.shared_gate_proj.group_size,
        env.cached_layer_plans,
    );
    let resolve_params = RouterResolveParams {
        layer_idx: u32_or_zero_router_param(idx.get()),
        top_k: u32_or_zero_router_param(moe.top_k),
        lut_stride: state
            .residency()
            .map_or(0, |r| u32_or_zero_router_param(r.device_lut().stride())),
        slots_per_chunk: state
            .slot_pool()
            .map_or(0, |p| u32_or_zero_router_param(p.slots_per_chunk())),
    };
    let start_tok = execute_fully_resident_moe_tiles(
        cmd,
        env,
        state,
        scratch,
        (idx, mlp_plan),
        moe,
        &resolve_params,
    )?;
    let scoped_slices = ScopedSlotWindowSlices::new(state, idx);
    let mut chunk_bindings = ScopedSlotWindowSlices::empty_bindings(env.gpu);
    let slot_pool = scoped_slices.resolve_binding(state, env.gpu, idx, &mut chunk_bindings);
    for t in start_tok..env.m_len {
        let (h_slice, m_in_slice, idx_slice, w_slice, slots_slice);
        let (h_tok, m_in_tok, idx_tok, w_tok, slots_tok): (
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
            &dyn gpu_compute::Binding,
        ) = if scratch.h_tokens.len() <= 1 {
            let hidden_dim = env.hidden_u32 as usize;
            let top_k = moe.top_k;
            h_slice = scratch
                .token_h_binding(t, hidden_dim)
                .map_err(|e| map_compute_error(model, &e))?;
            m_in_slice = scratch
                .token_m_in_binding(t, hidden_dim)
                .map_err(|e| map_compute_error(model, &e))?;
            idx_slice = scratch
                .token_indices_binding(t, top_k)
                .map_err(|e| map_compute_error(model, &e))?;
            w_slice = scratch
                .token_weights_binding(t, top_k)
                .map_err(|e| map_compute_error(model, &e))?;
            slots_slice = scratch
                .token_resolved_slots_binding(t, top_k)
                .map_err(|e| map_compute_error(model, &e))?;
            (&h_slice, &m_in_slice, &idx_slice, &w_slice, &slots_slice)
        } else {
            let (Some(h_buf), Some(m_buf), Some(idx_buf), Some(w_buf), Some(slots_buf)) = (
                scratch.h_tokens.get(t),
                scratch.m_in_tokens.get(t),
                scratch.indices_tokens.get(t),
                scratch.weights_tokens.get(t),
                scratch.resolved_slots_tokens.get(t),
            ) else {
                continue;
            };
            (h_buf, m_buf, idx_buf, w_buf, slots_buf)
        };
        let indices_binding: &dyn gpu_compute::Binding = if slot_pool.is_some() {
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
            cmd.dispatch_with(
                env.gpu.router_resolve_kernel.as_ref(),
                Dispatch::linear(1),
                &[
                    idx_tok,
                    &env.gpu.expert_to_slot_buf,
                    slots_tok,
                    &scratch.router_masks_buf,
                    w_tok,
                ],
                bytemuck::bytes_of(&resolve_params),
            )
            .map_err(|e| map_compute_error(model, &e))?;
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
            slots_tok
        } else {
            idx_tok
        };
        let mut params_t = forward_params(
            env.gpu,
            &state.model_state,
            model.hidden_clip,
            slot_pool,
            None,
        );
        params_t.h_buf = h_tok;
        model.record_layer_moe_finish_from_m_in_with_expert_indices(
            cmd,
            &params_t,
            idx,
            m_in_tok,
            (indices_binding, idx_tok),
            w_tok,
        )?;
        let moe_flush_stride = if start_tok == 0 && env.m_len > 1 {
            MAX_UNFLUSHED_UNBATCHED_MOE_TOKENS
        } else {
            MAX_UNFLUSHED_CHUNK_TOKENS
        };
        if env.m_len > moe_flush_stride
            && (t + 1).is_multiple_of(moe_flush_stride)
            && t + 1 < env.m_len
        {
            flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
        }
    }
    Ok(())
}
pub(in crate::prefill) fn submit_wait_reset(
    cmd: &mut CommandStream,
    model: &Model,
) -> flm_common::Result<()> {
    crate::inc_prefill_host_syncs();
    cmd.submit_async()
        .map_err(|e| map_compute_error(model, &e))?;
    cmd.wait().map_err(|e| map_compute_error(model, &e))?;
    cmd.reset().map_err(|e| map_compute_error(model, &e))
}
fn execute_streaming_moe_without_coordinator(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    target: RoutedWindowMoeTarget<'_>,
    unique_u32: &[u32],
) -> flm_common::Result<()> {
    let RoutedWindowMoeTarget {
        idx,
        moe,
        moe_weights,
        ..
    } = target;
    let model = env.model;
    let cap = state
        .slot_pool()
        .map_or(MAX_STACK_ROUTER_READBACK, |p| p.num_slots().max(1));
    record_token_shared_experts(cmd, env, state, idx, scratch, moe, moe_weights)?;
    submit_wait_reset(cmd, model)?;
    for batch_u32 in unique_u32.chunks(cap) {
        resolve_layer_residency(model, state, idx, batch_u32)?;
        let batch_ids: Vec<flm_common::ExpertId> = batch_u32
            .iter()
            .map(|&e| flm_common::ExpertId::new(e as usize))
            .collect();
        record_window_routed_experts_for_tokens(
            cmd,
            env,
            state,
            scratch,
            RoutedWindowMoeTarget {
                idx,
                moe,
                moe_weights,
                window_experts: &batch_ids,
            },
        )?;
        submit_wait_reset(cmd, model)?;
        release_transient_slot_pins(state);
    }
    record_final_combine_and_residual(cmd, env, scratch, moe, moe_weights)?;
    submit_wait_reset(cmd, model)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RawQmvParams {
    out_features: u32,
    in_features: u32,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RawElementwiseParams {
    num_elements: u32,
    alpha: f32,
}
mod dense_batched;
mod dense_large_m;
mod moe_csr;
mod resident_moe_tile;
mod routed_wave_batch;
mod routed_window;
mod router_batch;
mod streaming_waves;
pub(crate) use dense_batched::DenseBatchScratch;
use dense_batched::try_record_batched_shared_experts;
pub use dense_batched::{
    DENSE_BATCH_TOKENS, batched_dense_blocks_total, reset_batched_dense_blocks_total,
};
use dense_large_m::{DenseLargeMArgs, dispatch_dense_large_m};
pub(crate) use moe_csr::MoeCsrBatchScratch;
pub(in crate::prefill) use moe_csr::prewarm_moe_csr_kernels;
pub use moe_csr::{moe_csr_blocks_total, reset_moe_csr_blocks_total};
use resident_moe_tile::execute_fully_resident_moe_tiles;
pub(crate) use routed_wave_batch::RoutedWaveBatchScratch;
pub(in crate::prefill) use routed_window::readback_boundary_token_router_topk;
use routed_window::{
    MoeTileSliceSpec, RoutedWindowMoeTarget, record_final_combine_and_residual,
    record_non_streaming_moe_tile_tokens, record_token_shared_experts,
    record_window_routed_experts_for_tokens,
};
pub(crate) use router_batch::RouterBatchScratch;
pub(in crate::prefill) use router_batch::record_batched_chunk_routers;
pub use router_batch::{batched_router_chunks_total, reset_batched_router_chunks_total};
pub(super) use streaming_waves::execute_streaming_moe_waves;
