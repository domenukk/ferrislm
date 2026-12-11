//! Batched GPU `MoE` router gate projections and concurrent top-$k$ selection across `M` prefill rows (`L180.E`).
//!
//! Replaces per-token `router_gemv_logits` + barrier loops (`2 * M` barriers and `M` full weight
//! matrix reads per layer) with a single batched `gemm_f32` (`[M, hidden_size] @ router_gate^T`)
//! followed by one concurrent wave of `M` `router_topk_group_select` / `softmax_topk` dispatches.

use flm_common::{DType, LayerIdx, Result};
use flm_model::{
    MlpModule,
    model::{
        Model,
        graph_weights::{MlpWeights, MoeWeights},
    },
    modules::MoeBlock,
};
use flm_ops::kernels::gemm_f32::{GEMM_F32_TILE_M, GEMM_F32_TILE_N, GemmF32Params, GemmLayout};
use gpu_compute::{BindingSlice, CommandStream, Dispatch, TypedBuffer};

use super::{
    GpuChunkExecEnv, GpuPrefillScratch,
    moe_csr::{
        MOE_ROUTER_MAX_GROUPS, MOE_ROUTER_MODE_NORM_TOPK, MOE_ROUTER_MODE_SOFTMAX,
        MoeBatchedRouterTopkParams, get_or_compile_batched_router_topk_kernel,
    },
};
use crate::{
    decode::helpers::{forward_params, map_compute_error},
    state::SessionState,
};

const SPLIT_ROUTER_MAX_EXPERTS: usize = 512;
const DEFAULT_ROUTING_NUM_GROUPS: usize = 8;
const DEFAULT_ROUTING_TOPK_GROUPS: usize = 4;
const MIN_BATCHED_ROUTER_TOKENS: usize = 2;
const MOE_ROUTER_MODE_LOGIT_BIAS: u32 = 4;

static BATCHED_ROUTER_CHUNKS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of `MoE` layer chunks routed through the batched GPU `gemm_f32` + concurrent top-$k$
/// path (`L180.E`).
#[must_use]
pub fn batched_router_chunks_total() -> u64 {
    BATCHED_ROUTER_CHUNKS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`batched_router_chunks_total`] to zero (`L180.E`).
pub fn reset_batched_router_chunks_total() {
    BATCHED_ROUTER_CHUNKS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Scratch buffers for batched `MoE` router gate logits across up to `max_rows` tokens (`L180.E`, `L188.D`).
#[derive(Debug)]
pub(crate) struct RouterBatchScratch {
    max_rows: usize,
    max_experts: usize,
    logits_packed: TypedBuffer<f32>,
}

impl RouterBatchScratch {
    /// Allocate router batch scratch for models with at least one `MoE` layer (`num_experts <= 512`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if device buffer allocation fails.
    pub(crate) fn for_model(model: &Model, max_rows: usize) -> Result<Option<Self>> {
        if max_rows < MIN_BATCHED_ROUTER_TOKENS {
            return Ok(None);
        }
        let max_experts = model
            .layers
            .iter()
            .filter_map(|layer| match &layer.mlp {
                MlpModule::Moe(moe) if moe.num_experts <= SPLIT_ROUTER_MAX_EXPERTS => {
                    Some(moe.num_experts)
                }
                MlpModule::Moe(_) | MlpModule::Dense(_) => None,
            })
            .max();
        let Some(max_num_experts) = max_experts else {
            return Ok(None);
        };
        if max_num_experts == 0 {
            return Ok(None);
        }
        let ctx = model.context.as_ref();
        let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
        let logits_packed =
            TypedBuffer::<f32>::storage(ctx, (max_rows * max_num_experts).max(1)).map_err(map)?;
        Ok(Some(Self {
            max_rows,
            max_experts: max_num_experts,
            logits_packed,
        }))
    }
}

fn resolve_router_groups(moe: &MoeBlock) -> (usize, usize) {
    let raw_n_group = if moe.n_group > 0 {
        moe.n_group
    } else {
        DEFAULT_ROUTING_NUM_GROUPS
    };
    let raw_topk_group = if moe.topk_group > 0 {
        moe.topk_group
    } else {
        DEFAULT_ROUTING_TOPK_GROUPS
    };
    let n_group = raw_n_group.min(moe.num_experts).max(1);
    let topk_group = raw_topk_group.min(n_group).max(1);
    if topk_group == n_group {
        // Keeping all groups is equivalent to ungrouped selection regardless of n_group.
        (1, 1)
    } else {
        (n_group, topk_group)
    }
}

fn validate_gpu_router_groups(moe: &MoeBlock) -> Result<()> {
    if moe.is_softmax_routing || moe.num_experts == 0 {
        return Ok(());
    }
    let (n_group, topk_group) = resolve_router_groups(moe);
    if topk_group < n_group
        && (n_group > MOE_ROUTER_MAX_GROUPS || !moe.num_experts.is_multiple_of(n_group))
    {
        return Err(flm_common::Error::Config(format!(
            "unsupported GPU MoE router group configuration: num_experts={}, n_group={}, topk_group={} (requires 1 <= n_group <= {MOE_ROUTER_MAX_GROUPS} and num_experts % n_group == 0 when topk_group < n_group)",
            moe.num_experts, n_group, topk_group
        )));
    }
    Ok(())
}

fn can_batch_moe_router(
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    moe: &MoeBlock,
    rb: &RouterBatchScratch,
) -> bool {
    let is_cpu = env
        .gpu
        .kernels
        .gemm_f32
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    let has_router_lora = moe
        .paged_lora_bank
        .as_ref()
        .is_some_and(|bank| bank.router_gate_lora.rank > 0);
    env.m_len >= MIN_BATCHED_ROUTER_TOKENS
        && env.m_len <= rb.max_rows
        && !is_cpu
        && env.gpu.kernels.dtype == DType::F32
        && !has_router_lora
        && moe.num_experts > 0
        && moe.num_experts <= SPLIT_ROUTER_MAX_EXPERTS
        && moe.num_experts <= rb.max_experts
        && scratch.m_in_tokens.len() <= 1
        && scratch.indices_tokens.len() == 1
        && scratch.weights_tokens.len() == 1
}

fn dispatch_batched_moe_router_impl(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    rb: &RouterBatchScratch,
    moe: &MoeBlock,
    mw: &MoeWeights,
) -> Result<()> {
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let m_len = env.m_len;
    let hidden = moe.hidden_size;
    let num_experts = moe.num_experts;
    let top_k = moe.top_k;
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let dim_u32 = |v: usize, label: &str| {
        u32::try_from(v)
            .map_err(|e| flm_common::Error::InvalidShape(format!("router {label} overflow: {e}")))
    };

    let m_u32 = dim_u32(m_len, "m_len")?;
    let n_u32 = dim_u32(num_experts, "num_experts")?;
    let k_u32 = dim_u32(hidden, "hidden_size")?;
    let top_k_u32 = dim_u32(top_k, "top_k")?;
    let stride_u32 = dim_u32(
        scratch.router_tok_stride_elements.max(top_k),
        "router_tok_stride",
    )?;

    let m_in_slice =
        BindingSlice::elements(&scratch.m_in_batch_buf, 0, m_len * hidden).map_err(map)?;
    let gemm_out =
        BindingSlice::elements(&rb.logits_packed, 0, m_len * num_experts).map_err(map)?;
    let idx_buf = scratch
        .indices_tokens
        .first()
        .ok_or_else(|| flm_common::Error::Compute("missing router indices buffer".to_owned()))?;
    let w_buf = scratch
        .weights_tokens
        .first()
        .ok_or_else(|| flm_common::Error::Compute("missing router weights buffer".to_owned()))?;

    let gemm_params = GemmF32Params {
        m: m_u32,
        n: n_u32,
        k: k_u32,
        layout_mode: GemmLayout::NT.as_u32(),
        alpha: 1.0,
        beta: 0.0,
    };
    cmd.dispatch_with(
        kernels.gemm_f32.as_ref(),
        Dispatch::xy(
            n_u32.div_ceil(GEMM_F32_TILE_N),
            m_u32.div_ceil(GEMM_F32_TILE_M),
        ),
        &[&m_in_slice, &mw.router_gate, &gemm_out],
        bytemuck::bytes_of(&gemm_params),
    )
    .map_err(map)?;
    cmd.barrier_compute().map_err(map)?;

    let (n_group, topk_group) = resolve_router_groups(moe);
    let mut mode_flags = 0u32;
    if moe.is_softmax_routing {
        mode_flags |= MOE_ROUTER_MODE_SOFTMAX;
    }
    if moe.norm_topk {
        mode_flags |= MOE_ROUTER_MODE_NORM_TOPK;
    }
    let bias_binding = if let Some(ref rb) = mw.router_bias {
        mode_flags |= MOE_ROUTER_MODE_LOGIT_BIAS;
        rb
    } else {
        &mw.expert_bias
    };
    let batched_params = MoeBatchedRouterTopkParams {
        m_tokens: m_u32,
        num_experts: n_u32,
        top_k: top_k_u32,
        n_group: dim_u32(n_group, "n_group")?,
        topk_group: dim_u32(topk_group, "topk_group")?,
        router_tok_stride: stride_u32,
        mode_flags,
        routed_scaling: moe.routed_scaling,
        router_denom_eps: flm_common::constants::ROUTER_DENOM_EPS,
    };
    let topk_kernel = get_or_compile_batched_router_topk_kernel(&model.context)?;
    cmd.dispatch_with(
        topk_kernel.as_ref(),
        Dispatch::new(m_u32, 1, 1),
        &[&gemm_out, bias_binding, idx_buf, w_buf],
        bytemuck::bytes_of(&batched_params),
    )
    .map_err(map)?;

    cmd.barrier_compute().map_err(map)?;
    BATCHED_ROUTER_CHUNKS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Record `MoE` router gate projections and top-$k$ selection across all `env.m_len` chunk rows (`L180.E`).
///
/// Executes a single batched `gemm_f32` + concurrent top-$k$ selection wave when eligible, falling
/// back to per-token `record_token_router` for `M == 1`, `CpuDevice`, non-`f32`, or router-`LoRA`.
pub(in crate::prefill) fn record_batched_chunk_routers(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
) -> Result<()> {
    let model = env.model;
    let Some(layer) = model.layers.get(idx.get()) else {
        return Ok(());
    };
    let MlpModule::Moe(ref moe) = layer.mlp else {
        return Ok(());
    };
    if let Some(ref rb) = scratch.router_batch
        && can_batch_moe_router(env, scratch, moe, rb)
    {
        validate_gpu_router_groups(moe)?;
        match env.gpu.weights.layer(idx) {
            Ok(lw) => {
                if let MlpWeights::Moe(ref mw) = lw.mlp {
                    return dispatch_batched_moe_router_impl(cmd, env, scratch, rb, moe, mw);
                }
            }
            Err(err) => {
                tracing::warn!(
                    layer = idx.get(),
                    error = %err,
                    "Batched MoE router layer weights lookup failed; falling back to per-token router"
                );
            }
        }
    }

    let params = forward_params(env.gpu, &state.model_state, model.hidden_clip, None, None);
    let top_k = model.config.num_experts_per_tok;
    let hidden = model.config.hidden_size;
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    for t in 0..env.m_len {
        if scratch.m_in_tokens.len() > 1 {
            let (Some(m_in), Some(indices), Some(weights)) = (
                scratch.m_in_tokens.get(t),
                scratch.indices_tokens.get(t),
                scratch.weights_tokens.get(t),
            ) else {
                continue;
            };
            model.record_token_router(cmd, &params, idx, m_in, (indices, weights))?;
        } else {
            let m_in = scratch.token_m_in_binding(t, hidden).map_err(map)?;
            let indices = scratch.token_indices_binding(t, top_k).map_err(map)?;
            let weights = scratch.token_weights_binding(t, top_k).map_err(map)?;
            model.record_token_router(cmd, &params, idx, &m_in, (&indices, &weights))?;
        }
    }
    Ok(())
}
