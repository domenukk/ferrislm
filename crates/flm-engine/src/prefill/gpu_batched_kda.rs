//! Batched KDA attention for GPU chunked prefill (`L170.B.2`).
//!
//! The generic prefill attention loop records the full attention block once per token: ~15
//! dispatches and barriers per token and layer, each moving a single row. For KDA layers this
//! module records the block once per run of up to [`KDA_BATCH_TOKENS`] tokens instead: the input
//! `RMSNorm` over all rows, the six input projections and the output projection as tiled GEMMs,
//! the KDA core via [`KdaAttention::record_batch`], and the fused residual add + post-attention
//! norm. `MoE` layers then route each token from its normalised row. The results feed the same
//! `h_batch_buf` / `m_in_batch_buf` rows the per-token loop writes, so the MLP stage is unchanged.

use flm_common::LayerIdx;
use flm_model::{
    AttentionModule,
    model::{
        LayerState, Model,
        graph_weights::{AttentionWeights, KdaWeights},
    },
    modules::{
        FusedAddRmsNormBindings,
        kda::{
            ConvChannelBindings, KdaAttention, KdaBatchBindings, KdaBatchKernels, KdaConvChannels,
            KdaGateBindings, KdaOutNormBindings, KdaRawBindings, KdaSsmBindings,
        },
    },
};
use flm_ops::kernels::kda::KDA_WORKGROUP_SIZE;
use gpu_compute::{Binding, BindingSlice, CommandStream, TypedBuffer};

use super::{
    batched_gemm::{
        aligned_lora_slot_stride, gemm_compatible, is_kquant_linear, max_lora_rank,
        record_batched_lora_delta, record_batched_lora_group, record_gemm_4bit,
        record_split_kda_in_proj,
    },
    gpu_batched::GpuPrefillScratch,
    gpu_batched_mlp::GpuChunkExecEnv,
};
use crate::{decode::helpers::map_compute_error, state::SessionState};

/// Tokens recorded per batched KDA block. Bounds the block scratch to this many rows while keeping
/// the per-token dispatch count negligible (the recurrence state carries across blocks).
pub const KDA_BATCH_TOKENS: usize = 128;

/// Maximum tokens dispatched per GPU command-buffer slice in [`try_execute_chunk_kda_batch_gpu`]
/// so long-context chunkwise-WY KDA prefills stay well below GPU ring TDR watchdogs (`L187.A`).
pub(crate) const MAX_KDA_GPU_BUF_SLICE_TOKENS: usize = 256;

static BATCHED_KDA_BLOCKS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of KDA token blocks recorded through the batched prefill path since start-up or the
/// last [`reset_batched_kda_blocks_total`].
#[must_use]
pub fn batched_kda_blocks_total() -> u64 {
    BATCHED_KDA_BLOCKS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`batched_kda_blocks_total`] to zero.
pub fn reset_batched_kda_blocks_total() {
    BATCHED_KDA_BLOCKS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

static KDA_BATCH_GPU_BUF_CALLS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of KDA chunk fallbacks executed on GPU via [`KdaAttention::forward_batch_gpu_buf`]
/// (`L172.B.2`).
#[must_use]
pub fn kda_batch_gpu_buf_calls_total() -> u64 {
    KDA_BATCH_GPU_BUF_CALLS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`kda_batch_gpu_buf_calls_total`] to zero.
pub fn reset_kda_batch_gpu_buf_calls_total() {
    KDA_BATCH_GPU_BUF_CALLS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

const KDA_INPUT_LORA_SLOTS: usize = 6;

/// Device scratch for one batched KDA block of up to `rows` tokens, sized for the largest KDA
/// layer of a model.
///
/// Buffers no longer needed when a later stage runs are reused for its output: `q_raw` holds the
/// recurrence output, `k_raw` the gated norm output and `normed` the output projection.
#[derive(Debug)]
pub(crate) struct KdaBatchScratch {
    rows: usize,
    lora_slot_stride: usize,
    normed: TypedBuffer<f32>,
    in_proj_cat: TypedBuffer<f32>,
    q_raw: TypedBuffer<f32>,
    k_raw: TypedBuffer<f32>,
    v_raw: TypedBuffer<f32>,
    f_raw: TypedBuffer<f32>,
    g_raw: TypedBuffer<f32>,
    b_raw: TypedBuffer<f32>,
    q_conv: TypedBuffer<f32>,
    k_conv: TypedBuffer<f32>,
    v_conv: TypedBuffer<f32>,
    decay: TypedBuffer<f32>,
    beta: TypedBuffer<f32>,
    lora_mid: Option<TypedBuffer<f32>>,
}

impl KdaBatchScratch {
    /// Allocate the scratch for blocks of up to `rows` tokens (capped at [`KDA_BATCH_TOKENS`]),
    /// or `None` when `model` has no KDA layer or `rows` is below two tokens.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a device allocation fails.
    pub(crate) fn for_model(model: &Model, rows: usize) -> flm_common::Result<Option<Self>> {
        let rows = rows.min(KDA_BATCH_TOKENS);
        if rows < 2 {
            return Ok(None);
        }
        let dims = model
            .layers
            .iter()
            .filter_map(|layer| match &layer.attention {
                AttentionModule::Kda(kda) => {
                    let lora = max_lora_rank([
                        &kda.q_lora,
                        &kda.k_lora,
                        &kda.v_lora,
                        &kda.f_lora,
                        &kda.b_lora,
                        &kda.g_lora,
                        &kda.o_lora,
                    ]);
                    Some((kda.hidden_size, kda.proj_dim, kda.num_heads, lora))
                }
                AttentionModule::Mla(_)
                | AttentionModule::Gqa(_)
                | AttentionModule::Mamba2(_)
                | AttentionModule::Rwkv7(_) => None,
            });
        let Some((hidden, proj, heads, lora_rank)) = dims
            .reduce(|(h, p, n, l), (h2, p2, n2, l2)| (h.max(h2), p.max(p2), n.max(n2), l.max(l2)))
        else {
            return Ok(None);
        };
        let ctx = model.context.as_ref();
        let alloc = |row_len: usize| {
            TypedBuffer::<f32>::storage(ctx, rows * row_len.max(1))
                .map_err(|e| map_compute_error(model, &e))
        };
        let lora_slot_stride = if lora_rank > 0 {
            aligned_lora_slot_stride(ctx, rows, lora_rank)
        } else {
            0
        };
        let lora_mid = (lora_rank > 0)
            .then(|| {
                TypedBuffer::<f32>::storage(
                    ctx,
                    lora_slot_stride.saturating_mul(KDA_INPUT_LORA_SLOTS).max(1),
                )
                .map_err(|e| map_compute_error(model, &e))
            })
            .transpose()?;
        Ok(Some(Self {
            rows,
            lora_slot_stride,
            normed: alloc(hidden)?,
            in_proj_cat: alloc(proj.saturating_mul(5).saturating_add(heads))?,
            q_raw: alloc(proj)?,
            k_raw: alloc(proj)?,
            v_raw: alloc(proj)?,
            f_raw: alloc(proj)?,
            g_raw: alloc(proj)?,
            b_raw: alloc(heads)?,
            q_conv: alloc(proj)?,
            k_conv: alloc(proj)?,
            v_conv: alloc(proj)?,
            decay: alloc(proj)?,
            beta: alloc(heads)?,
            lora_mid,
        }))
    }
}

/// Everything resolved for one KDA layer before recording.
struct KdaLayerRefs<'a> {
    kda: &'a KdaAttention,
    weights: &'a KdaWeights,
    input_norm: &'a TypedBuffer<f32>,
    post_attention_norm: &'a TypedBuffer<f32>,
    conv_state: [&'a dyn Binding; 3],
    ssm_state: &'a dyn Binding,
}

/// Resolve layer `idx` for batched recording, or `None` when it must take the per-token path:
/// not KDA, state not device-resident, or a shape the batched kernels do not cover (non-64
/// quantization groups, head dimension above one workgroup, or undersized `LoRA` scratch).
fn resolve_kda_layer<'a>(
    env: &GpuChunkExecEnv<'a>,
    state: &'a SessionState,
    block_scratch: &KdaBatchScratch,
    idx: LayerIdx,
) -> flm_common::Result<Option<KdaLayerRefs<'a>>> {
    let model = env.model;
    let Some(layer) = model.layers.get(idx.get()) else {
        return Ok(None);
    };
    let AttentionModule::Kda(kda) = &layer.attention else {
        return Ok(None);
    };
    let projections = [
        &kda.q_proj,
        &kda.k_proj,
        &kda.v_proj,
        &kda.f_proj,
        &kda.b_proj,
        &kda.g_proj,
        &kda.o_proj,
    ];
    let head_dim_fits = match u32::try_from(kda.head_dim) {
        Ok(d) => d <= KDA_WORKGROUP_SIZE,
        Err(err) => {
            tracing::warn!(
                head_dim = kda.head_dim,
                error = %err,
                "KDA head_dim overflows u32; skipping batched KDA path"
            );
            false
        }
    };
    let lora_dtype_ok = !kda.has_active_lora() || env.gpu.kernels.dtype == flm_common::DType::F32;
    let is_cpu = env
        .gpu
        .kernels
        .gemm_4bit
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    if !lora_dtype_ok
        || kda.f_proj.out_features != kda.proj_dim
        || !projections.into_iter().all(gemm_compatible)
        || (is_cpu && projections.into_iter().any(is_kquant_linear))
        || !head_dim_fits
    {
        return Ok(None);
    }
    let layer_weights = env.gpu.weights.layer(idx)?;
    let AttentionWeights::Kda(weights) = &layer_weights.attention else {
        return Ok(None);
    };
    let lora_pairs_match = kda.q_lora.is_some() == weights.q_lora.is_some()
        && kda.k_lora.is_some() == weights.k_lora.is_some()
        && kda.v_lora.is_some() == weights.v_lora.is_some()
        && kda.f_lora.is_some() == weights.f_lora.is_some()
        && kda.b_lora.is_some() == weights.b_lora.is_some()
        && kda.g_lora.is_some() == weights.g_lora.is_some()
        && kda.o_lora.is_some() == weights.o_lora.is_some();
    let lora_fits = [
        &weights.q_lora,
        &weights.k_lora,
        &weights.v_lora,
        &weights.f_lora,
        &weights.b_lora,
        &weights.g_lora,
        &weights.o_lora,
    ]
    .into_iter()
    .flatten()
    .all(|l| {
        block_scratch.lora_mid.as_ref().is_some_and(|buf| {
            let need_slot = block_scratch.rows.saturating_mul(l.rank as usize);
            block_scratch.lora_slot_stride >= need_slot
                && buf.len()
                    >= block_scratch
                        .lora_slot_stride
                        .saturating_mul(KDA_INPUT_LORA_SLOTS)
        })
    });
    if !lora_pairs_match || !lora_fits {
        return Ok(None);
    }
    let Some(LayerState::Kda {
        conv_q,
        conv_k,
        conv_v,
        ssm,
    }) = state.model_state.layers.get(idx.get())
    else {
        return Ok(None);
    };
    let (Some(q), Some(k), Some(v), Some(ssm_state)) = (
        conv_q.as_binding(),
        conv_k.as_binding(),
        conv_v.as_binding(),
        ssm.as_binding(),
    ) else {
        return Ok(None);
    };
    Ok(Some(KdaLayerRefs {
        kda,
        weights,
        input_norm: &layer_weights.input_norm,
        post_attention_norm: &layer_weights.post_attention_norm,
        conv_state: [q, k, v],
        ssm_state,
    }))
}

/// Exact-length views of the block scratch for `rows` tokens.
struct BlockViews<'a> {
    normed: BindingSlice<'a>,
    q_raw: BindingSlice<'a>,
    k_raw: BindingSlice<'a>,
    v_raw: BindingSlice<'a>,
    f_raw: BindingSlice<'a>,
    g_raw: BindingSlice<'a>,
    b_raw: BindingSlice<'a>,
    q_conv: BindingSlice<'a>,
    k_conv: BindingSlice<'a>,
    v_conv: BindingSlice<'a>,
    decay: BindingSlice<'a>,
    beta: BindingSlice<'a>,
}

impl<'a> BlockViews<'a> {
    fn new(
        s: &'a KdaBatchScratch,
        kda: &KdaAttention,
        rows: usize,
    ) -> Result<Self, gpu_compute::DeviceError> {
        let view = |buf: &'a TypedBuffer<f32>, row_len: usize| {
            BindingSlice::elements(buf, 0, rows * row_len)
        };
        let (hidden, proj, heads) = (kda.hidden_size, kda.proj_dim, kda.num_heads);
        Ok(Self {
            normed: view(&s.normed, hidden)?,
            q_raw: view(&s.q_raw, proj)?,
            k_raw: view(&s.k_raw, proj)?,
            v_raw: view(&s.v_raw, proj)?,
            f_raw: view(&s.f_raw, proj)?,
            g_raw: view(&s.g_raw, proj)?,
            b_raw: view(&s.b_raw, heads)?,
            q_conv: view(&s.q_conv, proj)?,
            k_conv: view(&s.k_conv, proj)?,
            v_conv: view(&s.v_conv, proj)?,
            decay: view(&s.decay, proj)?,
            beta: view(&s.beta, heads)?,
        })
    }
}

/// Record one block of `rows` tokens starting at chunk row `start`.
fn record_kda_block(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    block_scratch: &KdaBatchScratch,
    refs: &KdaLayerRefs<'_>,
    (layer_idx, start, rows): (usize, usize, usize),
) -> flm_common::Result<()> {
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let layer = model
        .layers
        .get(layer_idx)
        .ok_or_else(|| flm_common::Error::Config(format!("layer {layer_idx} out of bounds")))?;
    let KdaLayerRefs { kda, weights, .. } = refs;
    let (hidden, proj, heads) = (kda.hidden_size, kda.proj_dim, kda.num_heads);
    let h_rows =
        BindingSlice::elements(&scratch.h_batch_buf, start * hidden, rows * hidden).map_err(map)?;
    let m_in_rows = BindingSlice::elements(&scratch.m_in_batch_buf, start * hidden, rows * hidden)
        .map_err(map)?;
    let v = BlockViews::new(block_scratch, kda, rows).map_err(map)?;
    let barrier = |cmd: &mut CommandStream| cmd.barrier_compute().map_err(map);

    layer.input_layernorm.record_rows(
        cmd,
        kernels.rmsnorm.as_ref(),
        &h_rows,
        refs.input_norm,
        &v.normed,
        rows,
    )?;
    barrier(cmd)?;
    let is_cpu = kernels
        .gemm_4bit
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    let can_fuse_in_proj = !is_cpu
        && kernels.dtype == flm_common::DType::F32
        && kda.q_proj.out_features == proj
        && kda.k_proj.out_features == proj
        && kda.v_proj.out_features == proj
        && kda.f_proj.out_features == proj
        && kda.g_proj.out_features == proj
        && kda.b_proj.out_features == heads;
    if let Some(ref in_proj_w) = weights.in_proj
        && can_fuse_in_proj
    {
        let compact_f = weights.in_proj_compact_f;
        let total_in = if compact_f {
            proj.saturating_mul(4)
                .saturating_add(heads.saturating_mul(2))
        } else {
            proj.saturating_mul(5).saturating_add(heads)
        };
        let in_cat =
            BindingSlice::elements(&block_scratch.in_proj_cat, 0, rows * total_in).map_err(map)?;
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (&v.normed, in_proj_w.into(), &in_cat),
            (rows, total_in, hidden),
        )?;
        barrier(cmd)?;
        record_split_kda_in_proj(
            cmd,
            model,
            &in_cat,
            [&v.q_raw, &v.k_raw, &v.v_raw, &v.f_raw, &v.g_raw, &v.b_raw],
            (rows, proj, heads, compact_f),
        )?;
        barrier(cmd)?;
    } else {
        for (proj_weights, out, out_features) in [
            (&weights.q, &v.q_raw, proj),
            (&weights.k, &v.k_raw, proj),
            (&weights.v, &v.v_raw, proj),
            (&weights.f, &v.f_raw, proj),
            (&weights.b, &v.b_raw, heads),
            (&weights.g, &v.g_raw, proj),
        ] {
            record_gemm_4bit(
                cmd,
                model,
                kernels,
                (&v.normed, proj_weights.into(), out),
                (rows, out_features, hidden),
            )?;
        }
        barrier(cmd)?;
    }
    if let Some(ref lora_mid) = block_scratch.lora_mid {
        let input_loras: [(
            &Option<flm_model::model::graph_weights::DeviceLoraWeights>,
            &dyn Binding,
        ); KDA_INPUT_LORA_SLOTS] = [
            (&weights.q_lora, &v.q_raw),
            (&weights.k_lora, &v.k_raw),
            (&weights.v_lora, &v.v_raw),
            (&weights.f_lora, &v.f_raw),
            (&weights.b_lora, &v.b_raw),
            (&weights.g_lora, &v.g_raw),
        ];
        record_batched_lora_group(
            cmd,
            model,
            kernels,
            &v.normed,
            (lora_mid, block_scratch.lora_slot_stride),
            &input_loras,
            rows,
        )?;
    }

    let [conv_q, conv_k, conv_v] = refs.conv_state;
    let core = KdaBatchBindings {
        raw: KdaRawBindings {
            q: &v.q_raw,
            k: &v.k_raw,
            v: &v.v_raw,
            f: &v.f_raw,
            b: &v.b_raw,
            g: &v.g_raw,
        },
        conv: KdaConvChannels {
            q: ConvChannelBindings {
                weight: &weights.q_conv,
                state: conv_q,
                out: &v.q_conv,
            },
            k: ConvChannelBindings {
                weight: &weights.k_conv,
                state: conv_k,
                out: &v.k_conv,
            },
            v: ConvChannelBindings {
                weight: &weights.v_conv,
                state: conv_v,
                out: &v.v_conv,
            },
        },
        gate: KdaGateBindings {
            decay: &v.decay,
            beta: &v.beta,
            dt_bias: &weights.dt_bias,
            a_log: &weights.a_log,
        },
        ssm: KdaSsmBindings {
            state: refs.ssm_state,
            out: &v.q_raw,
        },
        out_norm: KdaOutNormBindings {
            weight: &weights.o_norm,
            out: &v.k_raw,
        },
    };
    kda.record_batch(cmd, &KdaBatchKernels::from(kernels), &core, rows)?;

    record_gemm_4bit(
        cmd,
        model,
        kernels,
        (&v.k_raw, (&weights.o).into(), &v.normed),
        (rows, hidden, proj),
    )?;
    barrier(cmd)?;
    if let (Some(o_lora), Some(lora_mid)) = (&weights.o_lora, &block_scratch.lora_mid) {
        record_batched_lora_delta(
            cmd,
            model,
            kernels,
            o_lora,
            (&v.k_raw, lora_mid, &v.normed),
            rows,
        )?;
    }
    layer
        .post_attention_layernorm
        .record_fused_add_rms_norm_rows(
            cmd,
            kernels.fused_add_rms_norm.as_ref(),
            &FusedAddRmsNormBindings {
                residual_inout: &h_rows,
                in_delta: &v.normed,
                weight: refs.post_attention_norm,
                norm_out: &m_in_rows,
            },
            rows,
        )?;
    barrier(cmd)
}

/// Record the attention of layer `idx` for all `env.m_len` chunk tokens in blocks of
/// [`KDA_BATCH_TOKENS`] when it is a KDA layer the batched kernels cover.
///
/// Returns `false` without recording anything when the caller must use the per-token loop.
///
/// # Errors
/// Returns [`flm_common::Error`] if recording fails.
pub(super) fn try_record_batched_kda_attention(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
) -> flm_common::Result<bool> {
    let Some(block_scratch) = scratch.kda_batch.as_ref() else {
        return Ok(false);
    };
    if scratch.h_tokens.len() > 1 || env.m_len < 2 {
        return Ok(false);
    }
    let Some(refs) = resolve_kda_layer(env, state, block_scratch, idx)? else {
        return Ok(false);
    };
    let layer_idx = idx.get();
    let mut unflushed_rows = 0usize;
    let mut start = 0;
    while start < env.m_len {
        let rows = (env.m_len - start).min(block_scratch.rows);
        record_kda_block(
            cmd,
            env,
            scratch,
            block_scratch,
            &refs,
            (layer_idx, start, rows),
        )?;
        BATCHED_KDA_BLOCKS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        start += rows;
        unflushed_rows = unflushed_rows.saturating_add(rows);
        if start < env.m_len && unflushed_rows >= super::gpu_batched::MAX_UNFLUSHED_CHUNK_TOKENS {
            super::gpu_batched::flush_chunk_cmd_slice_and_poll_cancel(cmd, env.model)?;
            unflushed_rows = 0;
        }
    }
    record_chunk_routers(cmd, env, state, scratch, idx)?;
    Ok(true)
}

/// For an `MoE` layer, record the router of every chunk token from its post-attention row in
/// `m_in_batch_buf`, as the per-token attention loop does after each token's attention.
///
/// # Errors
/// Returns [`flm_common::Error`] if a binding leaves its buffer or recording fails.
pub(super) fn record_chunk_routers(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
) -> flm_common::Result<()> {
    super::gpu_batched_mlp::record_batched_chunk_routers(cmd, env, state, scratch, idx)
}

/// Pure-GPU chunked KDA prefill fallback for KDA layers not covered by [`try_record_batched_kda_attention`]
/// (such as chunkwise WY `head_dim = 128` > `KDA_WORKGROUP_SIZE` or non-`gs=64` / block-quantized
/// projections), executing `input_layernorm`, [`KdaAttention::forward_batch_gpu_buf`], residual add,
/// `post_attention_layernorm`, and `MoE` routers directly on device buffers (`L172.B.2`).
pub(super) fn try_execute_chunk_kda_batch_gpu(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    attn_plan: flm_ops::registry::MatmulPlan,
) -> flm_common::Result<bool> {
    let (model, gpu, m_len, layer_idx) = (env.model, env.gpu, env.m_len, idx.get());
    if m_len < 2 || scratch.h_tokens.len() > 1 {
        return Ok(false);
    }
    let is_cpu = gpu
        .kernels
        .gemm_4bit
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    if is_cpu || gpu.kernels.dtype != flm_common::DType::F32 {
        return Ok(false);
    }
    let Some(layer) = model.layers.get(layer_idx) else {
        return Ok(false);
    };
    let AttentionModule::Kda(ref kda) = layer.attention else {
        return Ok(false);
    };
    let wy_eligible = kda.num_heads == flm_ops::kernels::kda::KDA_NUM_HEADS
        && kda.head_dim == flm_ops::kernels::kda::KDA_HEAD_DIM;
    let head_dim_fits = wy_eligible
        || match u32::try_from(kda.head_dim) {
            Ok(d) => d <= KDA_WORKGROUP_SIZE,
            Err(err) => {
                tracing::warn!(
                    head_dim = kda.head_dim,
                    error = %err,
                    "KDA head_dim overflows u32; skipping fast batched KDA path"
                );
                false
            }
        };
    if kda.f_proj.out_features != kda.proj_dim || !head_dim_fits {
        return Ok(false);
    }
    let layer_weights = gpu.weights.layer(idx)?;
    let Some(LayerState::Kda {
        conv_q,
        conv_k,
        conv_v,
        ssm,
    }) = state.model_state.layers.get(layer_idx)
    else {
        return Ok(false);
    };
    let (Some(q_bind), Some(k_bind), Some(v_bind), Some(ssm_bind)) = (
        conv_q.as_binding(),
        conv_k.as_binding(),
        conv_v.as_binding(),
        ssm.as_binding(),
    ) else {
        return Ok(false);
    };
    if !flm_model::modules::bindings::is_bypass_record_qmv_plan() {
        flm_ops::registry::record_gpu_matmul_plan_selected(
            flm_ops::registry::MatmulProjectionKind::Attention,
            m_len,
            attn_plan,
        );
    }
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let hidden_dim = model.config.hidden_size;
    let slice_cap = m_len.min(MAX_KDA_GPU_BUF_SLICE_TOKENS);
    let slice_elems_cap = slice_cap.saturating_mul(hidden_dim).max(1);
    let ctx = model.context.as_ref();
    let normed_buf = TypedBuffer::<f32>::storage(ctx, slice_elems_cap).map_err(map)?;
    let attn_out_buf = TypedBuffer::<f32>::storage(ctx, slice_elems_cap).map_err(map)?;

    let mut start = 0usize;
    while start < m_len {
        let rows = (m_len - start).min(MAX_KDA_GPU_BUF_SLICE_TOKENS);
        let row_elems = rows.saturating_mul(hidden_dim);
        let elem_offset = start.saturating_mul(hidden_dim);
        let h_rows =
            BindingSlice::elements(&scratch.h_batch_buf, elem_offset, row_elems).map_err(map)?;
        let m_in_rows =
            BindingSlice::elements(&scratch.m_in_batch_buf, elem_offset, row_elems).map_err(map)?;
        let normed_view = BindingSlice::elements(&normed_buf, 0, row_elems).map_err(map)?;
        let attn_out_view = BindingSlice::elements(&attn_out_buf, 0, row_elems).map_err(map)?;

        layer.input_layernorm.record_rows(
            cmd,
            gpu.kernels.rmsnorm.as_ref(),
            &h_rows,
            &layer_weights.input_norm,
            &normed_view,
            rows,
        )?;
        cmd.barrier_compute().map_err(map)?;

        let keep_alive = kda.forward_batch_gpu_buf(
            cmd,
            &gpu.kernels,
            (&normed_view, &attn_out_view),
            rows,
            (q_bind, k_bind, v_bind),
            ssm_bind,
        )?;

        layer
            .post_attention_layernorm
            .record_fused_add_rms_norm_rows(
                cmd,
                gpu.kernels.fused_add_rms_norm.as_ref(),
                &FusedAddRmsNormBindings {
                    residual_inout: &h_rows,
                    in_delta: &attn_out_view,
                    weight: &layer_weights.post_attention_norm,
                    norm_out: &m_in_rows,
                },
                rows,
            )?;
        cmd.barrier_compute().map_err(map)?;
        if start.saturating_add(rows) >= m_len {
            record_chunk_routers(cmd, env, state, scratch, idx)?;
        }

        cmd.submit_async()
            .and_then(|()| cmd.wait())
            .and_then(|()| cmd.reset())
            .map_err(map)?;
        drop(keep_alive);
        super::gpu_batched::poll_mid_chunk_cancel()?;
        KDA_BATCH_GPU_BUF_CALLS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        BATCHED_KDA_BLOCKS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        start = start.saturating_add(rows);
    }
    drop((normed_buf, attn_out_buf));
    Ok(true)
}
