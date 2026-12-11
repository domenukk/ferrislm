//! Pure-GPU batched prefill layer loop for Gemma-4 (`gemma4_ext`: `PLE`, `kv_shared_from`,
//! `pre/post_feedforward_layernorm`, `layer_scalar`, `L172.B.1`).

mod attention;

use std::sync::{Arc, Mutex, OnceLock, Weak};

pub(crate) use attention::{
    Gemma4AttnKvTarget, barrier, gemma4_supports_batched_kv_precision,
    record_gemma4_layer_attn_with_cache, resolve_gqa_cache_for_batch, view,
};
use attention::{record_linear_rows, record_rmsnorm_inplace_rows, resolve_cache_for_prefill};
use flm_common::LayerIdx;
use flm_model::{
    AttentionModule, MlpModule,
    model::{
        DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput, LayerState, Model,
        graph_weights::{Gemma4LayerWeights, Gemma4PleWeights, Gemma4Weights, MlpWeights},
    },
    modules::DenseMlp,
};
use flm_ops::{
    kernels::{
        ELEMENTWISE_WORKGROUP_SIZE, SWIGLU_WORKGROUP_SIZE,
        elementwise::{
            ElementwiseParams, SWIGLU_MODE_GEGLU_MUL, SWIGLU_MODE_SILU_MUL, SwigluParams,
            record_add_scale_inplace_f32, record_ple_geglu_strided_inplace_f32,
            record_scale_inplace_f32,
        },
        embed_gather::{EMBED_GATHER_WORKGROUP_SIZE, EmbedGatherParams},
    },
    registry::KernelRegistry,
};
use gpu_compute::{CommandStream, ComputeDevice, DeviceBuffer, Dispatch, Stage, TypedBuffer};

use super::{
    batched_gemm::{gemm_compatible, record_gemm_4bit},
    chunked::PrefillLayerStage,
    gpu_batched::{
        GpuPrefillScratch, GpuPrefillTraceEvent, flush_chunk_cmd_slice_and_poll_cancel,
        poll_mid_chunk_cancel, record_gpu_prefill_trace_event,
    },
    gpu_batched_gqa::GQA_BATCH_TOKENS,
    gpu_batched_mlp::{DENSE_BATCH_TOKENS, GpuChunkExecEnv},
};
use crate::{
    decode::helpers::{forward_params, map_compute_error},
    state::SessionState,
};

pub(super) const FALLBACK_STORAGE_OFFSET_ALIGNMENT: u64 = 256;
pub(crate) const ANDROID_SPIRV_MAX_UNFLUSHED_TOKEN_LAYERS: usize = 512;
pub(crate) const DEFAULT_MAX_UNFLUSHED_TOKEN_LAYERS: usize = 4096;
const MAX_CACHED_PREFILL_SCRATCHES: usize = 8;
const MAX_PACKED_INTER_BITS: u32 = 1u32 << 29;
const STRIDED_GEGLU_MODE_LOW_BITS: u32 = 7;
const STRIDED_SILU_MODE_LOW_BITS: u32 = 3;
const ERR_MISSING_GEMMA4_WEIGHTS: &str =
    "Model has gemma4_ext but GraphWeights::gemma4() was not uploaded";

/// Shared GPU batch execution context reused by both full-model prefill and sharded `layer_range`
/// Gemma-4 execution (`L172.B.1`, `L203.G`).
pub(crate) struct Gemma4BatchContext<'a> {
    pub(crate) model: &'a Model,
    pub(crate) kernels: &'a KernelRegistry,
    pub(crate) clip_counter_buf: &'a TypedBuffer<u32>,
    pub(crate) h_batch_buf: &'a TypedBuffer<f32>,
    pub(crate) m_in_batch_buf: &'a TypedBuffer<f32>,
    pub(crate) m_len: usize,
}

impl<'a> Gemma4BatchContext<'a> {
    fn from_prefill(env: &'a GpuChunkExecEnv<'a>, scratch: &'a GpuPrefillScratch) -> Self {
        Self {
            model: env.model,
            kernels: env.gpu.kernels.as_ref(),
            clip_counter_buf: &env.gpu.clip_counter_buf,
            h_batch_buf: &scratch.h_batch_buf,
            m_in_batch_buf: &scratch.m_in_batch_buf,
            m_len: env.m_len,
        }
    }
}

/// Geometry of the device-resident `ple_proj_batch` slice consumed by [`record_gemma4_ple_epilogue_rows`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gemma4PleLayout {
    pub(crate) ple_dim: usize,
    pub(crate) num_layers: usize,
    pub(crate) start_layer: usize,
}

static GEMMA4_PREFILL_POOL: OnceLock<Mutex<Vec<Arc<Gemma4PrefillBatchBuffers>>>> = OnceLock::new();

/// Evicts all cached `Gemma4PrefillBatchBuffers` allocations across model switches and memory trims (`L187.A`).
pub fn clear_gemma4_prefill_batch_pool() {
    let Some(pool_mutex) = GEMMA4_PREFILL_POOL.get() else {
        return;
    };
    let evicted = match pool_mutex.lock() {
        Ok(mut guard) => std::mem::take(&mut *guard),
        Err(poisoned) => {
            tracing::warn!("Gemma4 prefill pool lock poisoned during clear; recovering");
            std::mem::take(&mut *poisoned.into_inner())
        }
    };
    drop(evicted);
}

/// Arguments for [`execute_gemma4_ple_layer_loop_gpu`] (`L172.B.1`).
pub(super) struct Gemma4PleLayerLoopArgs<'a, 'b, F> {
    pub(super) cmd: &'a mut CommandStream,
    pub(super) env: &'a GpuChunkExecEnv<'b>,
    pub(super) gemma4_ext: &'b Gemma4ModelExt,
    pub(super) chunk: &'b [u32],
    pub(super) scale_embeddings: bool,
    pub(super) state: &'a mut SessionState,
    pub(super) scratch: &'a GpuPrefillScratch,
    pub(super) on_layer_stage: &'a mut F,
}

pub(crate) struct Gemma4PrefillBatchBuffers {
    device: Weak<dyn ComputeDevice>,
    h_batch_buf: Weak<dyn DeviceBuffer>,
    max_m: usize,
    hidden_dim: usize,
    total_ple_dim: usize,
    ple_dim: usize,
    ple_tok_allocated: bool,
    pub(crate) block_rows: usize,
    q_dim_max: usize,
    kv_dim_max: usize,
    pub(super) gate_offset: usize,
    inter_max: usize,
    pub(super) attn_out_batch: TypedBuffer<f32>,
    pub(crate) mlp_out_batch: TypedBuffer<f32>,
    pub(super) ple_tok_batch: TypedBuffer<f32>,
    pub(crate) ple_proj_batch: TypedBuffer<f32>,
    pub(super) ple_gate_batch: TypedBuffer<f32>,
    pub(super) qg_block: TypedBuffer<f32>,
    pub(super) k_block: TypedBuffer<f32>,
    pub(super) v_block: TypedBuffer<f32>,
    pub(super) attn_heads_block: TypedBuffer<f32>,
    pub(super) dense_gate_up_block: Option<TypedBuffer<f32>>,
    pub(super) dense_gate_block: TypedBuffer<f32>,
    pub(super) dense_up_block: TypedBuffer<f32>,
    pub(super) dense_act_block: TypedBuffer<f32>,
    pub(super) host_ple_tok_scratch: Mutex<Vec<f32>>,
}

impl Gemma4PrefillBatchBuffers {
    fn get_or_alloc(
        model: &Model,
        ext: &Gemma4ModelExt,
        h_batch_buf: &Arc<dyn DeviceBuffer>,
        m_len: usize,
    ) -> flm_common::Result<Arc<Self>> {
        Self::get_or_alloc_with_ple(model, ext, h_batch_buf, m_len, None)
    }

    pub(crate) fn get_or_alloc_with_ple(
        model: &Model,
        ext: &Gemma4ModelExt,
        h_batch_buf: &Arc<dyn DeviceBuffer>,
        m_len: usize,
        ple_override: Option<(usize, usize)>,
    ) -> flm_common::Result<Arc<Self>> {
        let hidden_dim = model.config.hidden_size.max(1);
        let need_ple_tok = ext.per_layer_embed.is_some();
        let (ple_dim, total_ple_dim) = match (ple_override, &ext.per_layer_embed) {
            (Some((d, n)), _) => (d.max(1), n.saturating_mul(d).max(1)),
            (None, Some(p)) => (
                p.ple_dim.max(1),
                p.num_layers.saturating_mul(p.ple_dim).max(1),
            ),
            (None, None) => {
                let inferred_dim = match ext
                    .layers
                    .iter()
                    .find_map(|le| le.per_layer_input_gate.as_ref().map(|g| g.out_features))
                {
                    Some(d) => d.max(1),
                    None => 1,
                };
                let inferred_total = if inferred_dim > 1 {
                    model.layers.len().saturating_mul(inferred_dim).max(1)
                } else {
                    1
                };
                (inferred_dim, inferred_total)
            }
        };
        let mut q_dim_max = 1usize;
        let mut kv_dim_max = 1usize;
        let mut inter_max = 1usize;
        for layer in &model.layers {
            if let AttentionModule::Gqa(gqa) = &layer.attention {
                q_dim_max = q_dim_max.max(gqa.num_heads.saturating_mul(gqa.head_dim));
                kv_dim_max = kv_dim_max.max(gqa.num_kv_heads.saturating_mul(gqa.head_dim));
            }
            if let MlpModule::Dense(dense) = &layer.mlp {
                inter_max = inter_max.max(dense.intermediate_size);
            }
        }
        let mut guard = GEMMA4_PREFILL_POOL
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("Gemma4 prefill pool lock: {e}")))?;
        guard.retain(|b| b.device.strong_count() > 0 && b.h_batch_buf.strong_count() > 0);
        let dev_weak = Arc::downgrade(&model.context);
        let buf_weak = Arc::downgrade(h_batch_buf);
        if let Some(pos) = guard.iter().position(|b| {
            Weak::ptr_eq(&b.device, &dev_weak)
                && Weak::ptr_eq(&b.h_batch_buf, &buf_weak)
                && b.max_m >= m_len
                && b.hidden_dim == hidden_dim
                && b.total_ple_dim >= total_ple_dim
                && b.ple_dim == ple_dim
                && (!need_ple_tok || b.ple_tok_allocated)
                && b.q_dim_max == q_dim_max
                && b.kv_dim_max == kv_dim_max
                && b.inter_max == inter_max
        }) {
            let hit = guard.remove(pos);
            let cloned = Arc::clone(&hit);
            guard.push(hit);
            return Ok(cloned);
        }
        guard.retain(|b| {
            !(Weak::ptr_eq(&b.device, &dev_weak) && Weak::ptr_eq(&b.h_batch_buf, &buf_weak))
        });
        let ctx = model.context.as_ref();
        let alloc = |elems: usize| {
            TypedBuffer::<f32>::storage(ctx, elems.max(1)).map_err(|e| map_compute_error(model, &e))
        };
        let max_m = m_len.max(1);
        let block_rows = max_m.clamp(1, GQA_BATCH_TOKENS);
        let dense_rows = max_m.clamp(1, DENSE_BATCH_TOKENS);
        let align_bytes = match model.context.caps().min_storage_buffer_offset_alignment {
            0 => FALLBACK_STORAGE_OFFSET_ALIGNMENT,
            a => a,
        };
        let align_usize = usize::try_from(align_bytes).map_err(|e| {
            flm_common::Error::Config(format!(
                "min_storage_buffer_offset_alignment ({align_bytes}) overflows usize: {e}"
            ))
        })?;
        let align_elems = align_usize.div_ceil(size_of::<f32>()).max(1);
        let gate_offset = block_rows
            .saturating_mul(q_dim_max)
            .next_multiple_of(align_elems);
        let half_dense_elems = dense_rows.saturating_mul(inter_max.max(1));
        let half_dense_bytes = (half_dense_elems as u64).saturating_mul(size_of::<f32>() as u64);
        let (dense_gate_up_block, dense_gate_block, dense_up_block) =
            if ctx.caps().supports_aliased_storage_bindings
                && half_dense_bytes.is_multiple_of(align_bytes.max(16))
            {
                let combined = alloc(half_dense_elems.saturating_mul(2))?;
                let gate = combined
                    .sub_view(0..half_dense_elems)
                    .map_err(|e| map_compute_error(model, &e))?;
                let up = combined
                    .sub_view(half_dense_elems..half_dense_elems.saturating_mul(2))
                    .map_err(|e| map_compute_error(model, &e))?;
                (Some(combined), gate, up)
            } else {
                (None, alloc(half_dense_elems)?, alloc(half_dense_elems)?)
            };
        let ple_tok_elems = if need_ple_tok {
            max_m.saturating_mul(total_ple_dim)
        } else {
            1
        };
        let created = Arc::new(Self {
            device: dev_weak,
            h_batch_buf: buf_weak,
            max_m,
            hidden_dim,
            total_ple_dim,
            ple_dim,
            ple_tok_allocated: need_ple_tok,
            block_rows,
            q_dim_max,
            kv_dim_max,
            gate_offset,
            inter_max,
            attn_out_batch: alloc(max_m.saturating_mul(hidden_dim))?,
            mlp_out_batch: alloc(max_m.saturating_mul(hidden_dim))?,
            ple_tok_batch: alloc(ple_tok_elems)?,
            ple_proj_batch: alloc(max_m.saturating_mul(total_ple_dim))?,
            ple_gate_batch: alloc(max_m.saturating_mul(ple_dim))?,
            qg_block: alloc(gate_offset.saturating_add(block_rows.saturating_mul(q_dim_max)))?,
            k_block: alloc(block_rows.saturating_mul(kv_dim_max))?,
            v_block: alloc(block_rows.saturating_mul(kv_dim_max))?,
            attn_heads_block: alloc(block_rows.saturating_mul(q_dim_max))?,
            dense_gate_up_block,
            dense_gate_block,
            dense_up_block,
            dense_act_block: alloc(half_dense_elems)?,
            host_ple_tok_scratch: Mutex::new(Vec::new()),
        });
        if guard.len() >= MAX_CACHED_PREFILL_SCRATCHES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&created));
        drop(guard);
        Ok(created)
    }
}

const GEMMA4_IMAGE_TOKEN_ID: u32 = 258_880;
const GEMMA4_AUDIO_TOKEN_ID: u32 = 258_881;
const GEMMA4_VIDEO_TOKEN_ID: u32 = 258_884;
const GEMMA4_PAD_TOKEN_ID: u32 = 0;

/// Mask Gemma-4 multimodal placeholder IDs (`<|image|>`, `<|audio|>`, `<|video|>`) and any
/// out-of-vocab IDs to `pad_token_id` (`0`) before `embed_tokens_per_layer` lookup, matching
/// CPU `prepare_gemma4_ple_batch` (`modeling_gemma4.py` lines 2382-2390, `P0-3`).
#[inline]
fn mask_gemma4_ple_token_id(tok: u32, ple_vocab: usize) -> u32 {
    if matches!(
        tok,
        GEMMA4_IMAGE_TOKEN_ID | GEMMA4_AUDIO_TOKEN_ID | GEMMA4_VIDEO_TOKEN_ID
    ) {
        return GEMMA4_PAD_TOKEN_ID;
    }
    usize::try_from(tok).map_or(GEMMA4_PAD_TOKEN_ID, |idx| {
        if idx < ple_vocab {
            tok
        } else {
            GEMMA4_PAD_TOKEN_ID
        }
    })
}

pub(crate) fn record_prepare_gemma4_ple_rows(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    chunk_tokens_buf: &TypedBuffer<u32>,
    chunk: &[u32],
    ple: &Gemma4PerLayerInput,
    ple_w: &Gemma4PleWeights,
    bufs: &Gemma4PrefillBatchBuffers,
) -> flm_common::Result<()> {
    let (model, kernels, m_len) = (ctx.model, ctx.kernels, ctx.m_len);
    let hidden = model.config.hidden_size;
    let total_ple_dim = ple.num_layers.saturating_mul(ple.ple_dim);
    let total_ple_elems = m_len.saturating_mul(total_ple_dim);
    let ple_tok_view = view(model, &bufs.ple_tok_batch, 0, total_ple_elems)?;
    let ple_proj_view = view(model, &bufs.ple_proj_batch, 0, total_ple_elems)?;
    let h_view = view(model, ctx.h_batch_buf, 0, m_len.saturating_mul(hidden))?;
    let ple_vocab = ple.embed_tokens_per_layer.out_features;
    let masked_chunk: Vec<u32> = chunk
        .iter()
        .map(|&tok| mask_gemma4_ple_token_id(tok, ple_vocab))
        .collect();

    if let Some(ref embed_w) = ple_w.embed_tokens_per_layer {
        chunk_tokens_buf
            .write_at(0, &masked_chunk)
            .map_err(|e| map_compute_error(model, &e))?;
        let m_u32 = u32::try_from(m_len)
            .map_err(|e| flm_common::Error::InvalidShape(format!("chunk len overflow: {e}")))?;
        let total_ple_u32 = u32::try_from(total_ple_dim)
            .map_err(|e| flm_common::Error::InvalidShape(format!("total_ple_dim overflow: {e}")))?;
        let vocab_u32 = u32::try_from(ple.embed_tokens_per_layer.out_features)
            .map_err(|e| flm_common::Error::InvalidShape(format!("PLE vocab overflow: {e}")))?;
        let params = EmbedGatherParams {
            num_tokens: m_u32,
            hidden_dim: total_ple_u32,
            has_positions: 0,
            vocab_size: vocab_u32,
        };
        let grid_x = total_ple_u32.div_ceil(EMBED_GATHER_WORKGROUP_SIZE);
        match &embed_w.scale_bias {
            flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                let kernel = kernels.embed_gather_4bit_packed_kernel()?;
                cmd.dispatch_with(
                    kernel,
                    Dispatch::xy(grid_x, m_u32),
                    &[
                        chunk_tokens_buf,
                        chunk_tokens_buf,
                        embed_w.w_q.as_ref(),
                        packed_sb.as_ref(),
                        &ple_tok_view,
                    ],
                    bytemuck::bytes_of(&params),
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 {
                scales,
                biases,
            } => {
                cmd.dispatch_with(
                    kernels.embed_gather_4bit.as_ref(),
                    Dispatch::xy(grid_x, m_u32),
                    &[
                        chunk_tokens_buf,
                        chunk_tokens_buf,
                        embed_w.w_q.as_ref(),
                        scales,
                        biases,
                        &ple_tok_view,
                    ],
                    bytemuck::bytes_of(&params),
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    "Gemma4 PLE embed_gather does not support MXFP4 scale buffers".to_owned(),
                ));
            }
        }
        barrier(cmd, model)?;
    } else {
        let mut host_tok = bufs
            .host_ple_tok_scratch
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("PLE host scratch lock: {e}")))?;
        if host_tok.len() < total_ple_elems {
            host_tok.resize(total_ple_elems, 0.0_f32);
        }
        let host_len = host_tok.len();
        let host_slice = host_tok.get_mut(..total_ple_elems).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!(
                "PLE host scratch len {host_len} < required {total_ple_elems}"
            ))
        })?;
        ple.embed_tokens_per_layer
            .embed_gather(&masked_chunk, None, host_slice)?;
        bufs.ple_tok_batch
            .write_at(0, host_slice)
            .map_err(|e| map_compute_error(model, &e))?;
        drop(host_tok);
    }

    let ple_dim_u16 = u16::try_from(ple.ple_dim).map_err(|e| {
        flm_common::Error::Config(format!(
            "Gemma-4 ple_dim {} exceeds u16::MAX: {e}",
            ple.ple_dim
        ))
    })?;
    record_scale_inplace_f32(
        cmd,
        &ple_tok_view,
        total_ple_elems,
        f32::from(ple_dim_u16).sqrt(),
    )?;

    record_linear_rows(
        cmd,
        model,
        kernels,
        &ple.per_layer_model_projection,
        &ple_w.per_layer_model_projection,
        (&h_view, &ple_proj_view),
        m_len,
    )?;
    barrier(cmd, model)?;

    let hidden_u16 = u16::try_from(hidden).map_err(|e| {
        flm_common::Error::Config(format!(
            "Gemma-4 hidden_size {hidden} exceeds u16::MAX: {e}"
        ))
    })?;
    record_scale_inplace_f32(
        cmd,
        &ple_proj_view,
        total_ple_elems,
        1.0 / f32::from(hidden_u16).sqrt(),
    )?;
    barrier(cmd, model)?;

    record_rmsnorm_inplace_rows(
        cmd,
        model,
        kernels,
        &ple_proj_view,
        &ple_w.per_layer_projection_norm,
        (
            ple.ple_dim,
            ple.per_layer_projection_norm.eps,
            m_len.saturating_mul(ple.num_layers),
        ),
    )?;
    barrier(cmd, model)?;

    record_add_scale_inplace_f32(
        cmd,
        &ple_proj_view,
        &ple_tok_view,
        total_ple_elems,
        std::f32::consts::FRAC_1_SQRT_2,
    )?;
    barrier(cmd, model)
}

pub(crate) fn record_gemma4_dense_mlp_rows(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    dense: &DenseMlp,
    dense_w: &flm_model::model::graph_weights::DenseWeights,
    bufs: &Gemma4PrefillBatchBuffers,
) -> flm_common::Result<()> {
    let (model, kernels, m_len) = (ctx.model, ctx.kernels, ctx.m_len);
    let m_in_batch = ctx.m_in_batch_buf;
    let hidden = dense.hidden_size;
    let inter = dense.intermediate_size;
    let tile_cap = m_len.clamp(1, DENSE_BATCH_TOKENS);
    let mode = if dense.use_geglu {
        SWIGLU_MODE_GEGLU_MUL
    } else {
        SWIGLU_MODE_SILU_MUL
    };
    let is_cpu = kernels
        .swiglu
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    let inter_u32_packed = match u32::try_from(inter) {
        Ok(v) if v > 0 && v < MAX_PACKED_INTER_BITS => Some(v),
        _ => None,
    };
    let mut start = 0usize;
    while start < m_len {
        let rows = (m_len - start).min(tile_cap);
        let in_view = view(
            model,
            m_in_batch,
            start.saturating_mul(hidden),
            rows.saturating_mul(hidden),
        )?;
        let out_view = view(
            model,
            &bufs.mlp_out_batch,
            start.saturating_mul(hidden),
            rows.saturating_mul(hidden),
        )?;
        let inter_elems = rows.saturating_mul(inter);
        let act_view = view(model, &bufs.dense_act_block, 0, inter_elems)?;
        let inter_u32 = u32::try_from(inter_elems)
            .map_err(|e| flm_common::Error::InvalidShape(format!("MLP inter overflow: {e}")))?;

        if rows >= 2
            && !is_cpu
            && !dense.has_active_lora()
            && dense_w.gate_lora.is_none()
            && dense_w.up_lora.is_none()
            && gemm_compatible(&dense.gate_proj)
            && gemm_compatible(&dense.up_proj)
            && let (Some(gate_up_w), Some(gate_up_buf), Some(inter_bits)) = (
                dense_w.gate_up.as_ref(),
                bufs.dense_gate_up_block.as_ref(),
                inter_u32_packed,
            )
        {
            let gate_up_view = view(model, gate_up_buf, 0, inter_elems.saturating_mul(2))?;
            record_gemm_4bit(
                cmd,
                model,
                kernels,
                (&in_view, gate_up_w.into(), &gate_up_view),
                (rows, inter.saturating_mul(2), hidden),
            )?;
            barrier(cmd, model)?;
            let strided_mode = (inter_bits << 3)
                | if dense.use_geglu {
                    STRIDED_GEGLU_MODE_LOW_BITS
                } else {
                    STRIDED_SILU_MODE_LOW_BITS
                };
            let glu_p = SwigluParams {
                num_elements: inter_u32,
                mode: strided_mode,
            };
            cmd.dispatch_with(
                kernels.swiglu.as_ref(),
                Dispatch::x(inter_u32.div_ceil(SWIGLU_WORKGROUP_SIZE)),
                &[&gate_up_view, &gate_up_view, &act_view],
                bytemuck::bytes_of(&glu_p),
            )
            .map_err(|e| map_compute_error(model, &e))?;
            barrier(cmd, model)?;
        } else {
            let gate_view = view(model, &bufs.dense_gate_block, 0, inter_elems)?;
            let up_view = view(model, &bufs.dense_up_block, 0, inter_elems)?;
            record_linear_rows(
                cmd,
                model,
                kernels,
                &dense.gate_proj,
                &dense_w.gate,
                (&in_view, &gate_view),
                rows,
            )?;
            record_linear_rows(
                cmd,
                model,
                kernels,
                &dense.up_proj,
                &dense_w.up,
                (&in_view, &up_view),
                rows,
            )?;
            barrier(cmd, model)?;
            let glu_p = SwigluParams {
                num_elements: inter_u32,
                mode,
            };
            cmd.dispatch_with(
                kernels.swiglu.as_ref(),
                Dispatch::x(inter_u32.div_ceil(SWIGLU_WORKGROUP_SIZE)),
                &[&gate_view, &up_view, &act_view],
                bytemuck::bytes_of(&glu_p),
            )
            .map_err(|e| map_compute_error(model, &e))?;
            barrier(cmd, model)?;
        }

        record_linear_rows(
            cmd,
            model,
            kernels,
            &dense.down_proj,
            &dense_w.down,
            (&act_view, &out_view),
            rows,
        )?;
        barrier(cmd, model)?;
        start += rows;
    }
    Ok(())
}

fn record_gemma4_moe_mlp_rows(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &SessionState,
    idx: LayerIdx,
    m_in_batch: &TypedBuffer<f32>,
    bufs: &Gemma4PrefillBatchBuffers,
) -> flm_common::Result<()> {
    let (model, gpu, m_len) = (env.model, env.gpu, env.m_len);
    let hidden = model.config.hidden_size;
    let hidden_bytes = env.hidden_bytes;
    for t in 0..m_len {
        let byte_off = (t as u64).saturating_mul(hidden_bytes);
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.copy_buffer_offsets(m_in_batch, byte_off, &gpu.h_buf, 0, hidden_bytes)
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;
        record_scale_inplace_f32(cmd, &gpu.h_buf, hidden, 0.0)?;
        barrier(cmd, model)?;
        let m_in_tok = view(model, m_in_batch, t.saturating_mul(hidden), hidden)?;
        let params = forward_params(gpu, &state.model_state, None, None, None);
        model.record_token_router(
            cmd,
            &params,
            idx,
            &m_in_tok,
            (&gpu.router.indices, &gpu.router.weights),
        )?;
        model.record_layer_moe_finish_from_m_in(
            cmd,
            &params,
            idx,
            &m_in_tok,
            &gpu.router.indices,
            &gpu.router.weights,
        )?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.copy_buffer_offsets(&gpu.h_buf, 0, &bufs.mlp_out_batch, byte_off, hidden_bytes)
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}

pub(crate) fn record_gemma4_ple_epilogue_rows(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    ple_layout: Option<Gemma4PleLayout>,
    (le, gle): (&Gemma4LayerExt, &Gemma4LayerWeights),
    layer_idx: usize,
    bufs: &Gemma4PrefillBatchBuffers,
) -> flm_common::Result<()> {
    let (model, kernels, m_len) = (ctx.model, ctx.kernels, ctx.m_len);
    let hidden = model.config.hidden_size;
    let total_elems = m_len.saturating_mul(hidden);
    let h_view = view(model, ctx.h_batch_buf, 0, total_elems)?;

    if let (
        Some(gate_lin),
        Some(gate_w),
        Some(proj_lin),
        Some(proj_w),
        Some(post_norm),
        Some(post_norm_w),
    ) = (
        &le.per_layer_input_gate,
        &gle.per_layer_input_gate,
        &le.per_layer_projection,
        &gle.per_layer_projection,
        &le.post_per_layer_input_norm,
        &gle.post_per_layer_input_norm,
    ) {
        let layout = ple_layout.ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer {layer_idx}: PLE-gated Gemma-4 GPU layer has no prepared PLE inputs"
            ))
        })?;
        let local_layer = layer_idx.checked_sub(layout.start_layer).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!(
                "layer {layer_idx}: PLE slice starts at layer {}",
                layout.start_layer
            ))
        })?;
        if local_layer >= layout.num_layers {
            return Err(flm_common::Error::InvalidShape(format!(
                "layer {layer_idx}: PLE local layer {local_layer} >= slice layers {}",
                layout.num_layers
            )));
        }
        let gate_elems = m_len.saturating_mul(layout.ple_dim);
        let gate_view = view(model, &bufs.ple_gate_batch, 0, gate_elems)?;
        let ple_proj_view = view(
            model,
            &bufs.ple_proj_batch,
            0,
            m_len
                .saturating_mul(layout.num_layers)
                .saturating_mul(layout.ple_dim),
        )?;
        let ple_out_view = view(model, &bufs.mlp_out_batch, 0, total_elems)?;

        record_linear_rows(
            cmd,
            model,
            kernels,
            gate_lin,
            gate_w,
            (&h_view, &gate_view),
            m_len,
        )?;
        barrier(cmd, model)?;
        record_ple_geglu_strided_inplace_f32(
            cmd,
            &gate_view,
            &ple_proj_view,
            (m_len, layout.ple_dim, layout.num_layers, local_layer),
        )?;
        barrier(cmd, model)?;
        record_linear_rows(
            cmd,
            model,
            kernels,
            proj_lin,
            proj_w,
            (&gate_view, &ple_out_view),
            m_len,
        )?;
        barrier(cmd, model)?;
        record_rmsnorm_inplace_rows(
            cmd,
            model,
            kernels,
            &ple_out_view,
            post_norm_w,
            (hidden, post_norm.eps, m_len),
        )?;
        barrier(cmd, model)?;

        let elems_u32 = u32::try_from(total_elems)
            .map_err(|e| flm_common::Error::InvalidShape(format!("PLE add overflow: {e}")))?;
        let add_p = ElementwiseParams {
            num_elements: elems_u32,
            alpha: 0.0,
        };
        cmd.dispatch_with(
            kernels.add.as_ref(),
            Dispatch::x(elems_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
            &[&ple_out_view, &h_view],
            bytemuck::bytes_of(&add_p),
        )
        .map_err(|e| map_compute_error(model, &e))?;
        barrier(cmd, model)?;
    }

    if let Some(scalar) = le.layer_scalar {
        record_scale_inplace_f32(cmd, &h_view, total_elems, scalar)?;
        barrier(cmd, model)?;
    }
    if let Some(alpha) = model.hidden_clip {
        let elems_u32 = u32::try_from(total_elems)
            .map_err(|e| flm_common::Error::InvalidShape(format!("clip guard overflow: {e}")))?;
        let clip_p = ElementwiseParams {
            num_elements: elems_u32,
            alpha,
        };
        cmd.dispatch_with(
            kernels.clip_nan_guard_inplace.as_ref(),
            Dispatch::x(elems_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
            &[&h_view, ctx.clip_counter_buf],
            bytemuck::bytes_of(&clip_p),
        )
        .map_err(|e| map_compute_error(model, &e))?;
        barrier(cmd, model)?;
    }
    Ok(())
}

pub(crate) fn record_gemma4_post_mlp_and_epilogue(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    ple_layout: Option<Gemma4PleLayout>,
    (le, gle): (&Gemma4LayerExt, &Gemma4LayerWeights),
    layer_idx: usize,
    bufs: &Gemma4PrefillBatchBuffers,
) -> flm_common::Result<()> {
    let (model, kernels, m_len) = (ctx.model, ctx.kernels, ctx.m_len);
    let hidden = model.config.hidden_size;
    let total_elems = m_len.saturating_mul(hidden);
    let h_view = view(model, ctx.h_batch_buf, 0, total_elems)?;
    let mlp_out_view = view(model, &bufs.mlp_out_batch, 0, total_elems)?;
    record_rmsnorm_inplace_rows(
        cmd,
        model,
        kernels,
        &mlp_out_view,
        &gle.post_feedforward_norm,
        (hidden, le.post_feedforward_layernorm.eps, m_len),
    )?;
    barrier(cmd, model)?;

    let elems_u32 = u32::try_from(total_elems)
        .map_err(|e| flm_common::Error::InvalidShape(format!("MLP add overflow: {e}")))?;
    let add_p = ElementwiseParams {
        num_elements: elems_u32,
        alpha: 0.0,
    };
    cmd.dispatch_with(
        kernels.add.as_ref(),
        Dispatch::x(elems_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
        &[&mlp_out_view, &h_view],
        bytemuck::bytes_of(&add_p),
    )
    .map_err(|e| map_compute_error(model, &e))?;
    barrier(cmd, model)?;

    record_gemma4_ple_epilogue_rows(cmd, ctx, ple_layout, (le, gle), layer_idx, bufs)
}

fn record_one_gemma4_layer_attn_phase(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    (layer, le, lw, gw, gle): (
        &DecoderLayer,
        &Gemma4LayerExt,
        &flm_model::model::graph_weights::LayerWeights,
        &Gemma4Weights,
        &Gemma4LayerWeights,
    ),
    state: &mut SessionState,
    bufs: &Gemma4PrefillBatchBuffers,
    layer_idx: usize,
) -> flm_common::Result<()> {
    let m_len = ctx.m_len;
    let AttentionModule::Gqa(gqa) = &layer.attention else {
        return Err(flm_common::Error::Config(format!(
            "Gemma-4 prefill layer {layer_idx} requires GQA attention"
        )));
    };
    let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
    let (cache_idx, write_kv) = match gle.kv_shared_from {
        Some(src_idx) => (src_idx, false),
        None => (layer_idx, true),
    };
    let (base_pos, kv_buf, precision, value_offset) = {
        let cached_len = match state.model_state.layers.get(cache_idx) {
            Some(LayerState::Gqa(c)) => c.len(),
            _ => {
                return Err(flm_common::Error::Config(format!(
                    "Gemma-4 prefill layer {cache_idx} missing GQA state"
                )));
            }
        };
        let b_pos = if write_kv {
            cached_len
        } else {
            cached_len.saturating_sub(m_len)
        };
        let (_c, buf, prec, v_off) =
            resolve_cache_for_prefill(state, cache_idx, kv_dim, b_pos.saturating_add(m_len))?;
        (b_pos, buf.clone(), prec, v_off)
    };
    let kv_target = Gemma4AttnKvTarget {
        kv_buf: &kv_buf,
        precision,
        value_offset,
        base_pos,
        write_kv,
    };
    record_gemma4_layer_attn_with_cache(
        cmd,
        ctx,
        (layer, le, lw, gw, gle),
        &kv_target,
        bufs,
        layer_idx,
    )?;
    if write_kv && let Some(LayerState::Gqa(cache)) = state.model_state.layers.get_mut(layer_idx) {
        for _ in 0..m_len {
            cache.advance();
        }
    }
    Ok(())
}

fn execute_one_gemma4_prefill_layer<F>(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    (ext, gw): (&Gemma4ModelExt, &Gemma4Weights),
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    bufs: &Gemma4PrefillBatchBuffers,
    (layer_idx, on_layer_stage): (usize, &mut F),
) -> flm_common::Result<()>
where
    F: FnMut(PrefillLayerStage, &SessionState),
{
    let ctx = Gemma4BatchContext::from_prefill(env, scratch);
    let idx = LayerIdx::new(layer_idx);
    let layer: &DecoderLayer = env
        .model
        .layers
        .get(layer_idx)
        .ok_or_else(|| flm_common::Error::Config(format!("layer {layer_idx} out of bounds")))?;
    let le: &Gemma4LayerExt = ext.layers.get(layer_idx).ok_or_else(|| {
        flm_common::Error::Config(format!("gemma4_ext layer {layer_idx} missing"))
    })?;
    let lw = env.gpu.weights.layer(idx)?;
    let gle = gw.layer(idx)?;

    record_one_gemma4_layer_attn_phase(
        cmd,
        &ctx,
        (layer, le, lw, gw, gle),
        state,
        bufs,
        layer_idx,
    )?;

    on_layer_stage(
        PrefillLayerStage::BeforeMlp {
            layer_idx,
            lookahead_scheduled: 0,
        },
        state,
    );

    match (&layer.mlp, &lw.mlp) {
        (MlpModule::Dense(dense), MlpWeights::Dense(dense_w)) => {
            record_gemma4_dense_mlp_rows(cmd, &ctx, dense, dense_w, bufs)?;
        }
        (MlpModule::Moe(_), MlpWeights::Moe(_)) => {
            record_gemma4_moe_mlp_rows(cmd, env, state, idx, &scratch.m_in_batch_buf, bufs)?;
        }
        _ => {
            return Err(flm_common::Error::Config(format!(
                "Gemma-4 prefill layer {layer_idx} MLP module and weights disagree"
            )));
        }
    }

    let ple_layout = ext.per_layer_embed.as_ref().map(|p| Gemma4PleLayout {
        ple_dim: p.ple_dim,
        num_layers: p.num_layers,
        start_layer: 0,
    });
    record_gemma4_post_mlp_and_epilogue(cmd, &ctx, ple_layout, (le, gle), layer_idx, bufs)?;
    record_gpu_prefill_trace_event(GpuPrefillTraceEvent::LayerFinishDispatchRecorded { layer_idx });
    on_layer_stage(PrefillLayerStage::AfterMlp { layer_idx }, state);
    Ok(())
}

/// Returns `true` when a Gemma-4 session has any GQA layer whose KV cache precision or row
/// alignment is not supported by batched Gemma-4 prefill (`Track L197.D`, `Track L207.A`).
pub(super) fn gemma4_requires_per_token_gpu_prefill(model: &Model, state: &SessionState) -> bool {
    let Some(ext) = model.gemma4_ext.as_deref() else {
        return false;
    };
    let min_align =
        crate::prefill::batched_gemm::min_storage_offset_alignment_bytes(model.context.as_ref());
    model
        .layers
        .iter()
        .zip(&state.model_state.layers)
        .enumerate()
        .any(|(layer_idx, (layer, ls))| {
            let AttentionModule::Gqa(gqa) = &layer.attention else {
                return false;
            };
            let cache_idx = ext
                .layers
                .get(layer_idx)
                .and_then(|le| le.kv_shared_from)
                .unwrap_or(layer_idx);
            let target_state = state.model_state.layers.get(cache_idx).unwrap_or(ls);
            matches!(
                target_state,
                LayerState::Gqa(cache)
                    if !gemma4_supports_batched_kv_precision(gqa, cache.gqa_precision(), min_align)
            )
        })
}

/// Executes a prompt slice via per-token GPU `DecodeStateMachine` steps so single-token chunks
/// and Gemma-4 sessions with unbatched KV cache precisions (such as `WhtKv4`) reuse the decode path.
pub(super) fn run_per_token_gpu_prefill(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    mut out_logits: Option<&mut [f32]>,
) -> flm_common::Result<()> {
    let last_idx = tokens.len().saturating_sub(1);
    for (idx, &tok) in tokens.iter().enumerate() {
        poll_mid_chunk_cancel()?;
        if idx == last_idx
            && let Some(logits) = out_logits.as_deref_mut()
        {
            state.set_cpu_logits_required(true);
            crate::state_machine::drivers::decode_step_native(model, tok, state, logits)?;
            state.last_sampled_token = None;
            crate::sampling::invalidate_fast_gpu_argmax_for_ptr(logits.as_ptr() as usize);
        } else {
            crate::state_machine::drivers::prefill_intermediate_step_native(model, tok, state)?;
        }
    }
    Ok(())
}

/// Execute all Gemma-4 decoder layers (`PLE`, `kv_shared_from`, `pre/post_feedforward_layernorm`,
/// `layer_scalar`) across `env.m_len` tokens purely on GPU (`L172.B.1`).
pub(super) fn execute_gemma4_ple_layer_loop_gpu<F>(
    args: Gemma4PleLayerLoopArgs<'_, '_, F>,
) -> flm_common::Result<()>
where
    F: FnMut(PrefillLayerStage, &SessionState),
{
    let Gemma4PleLayerLoopArgs {
        cmd,
        env,
        gemma4_ext,
        chunk,
        scale_embeddings,
        state,
        scratch,
        on_layer_stage,
    } = args;
    let (model, m_len) = (env.model, env.m_len);
    let hidden_dim = model.config.hidden_size;
    let gw = env
        .gpu
        .weights
        .gemma4()
        .ok_or_else(|| flm_common::Error::Config(ERR_MISSING_GEMMA4_WEIGHTS.to_owned()))?;

    state.model_state.release_shared_kv_follower_buffers(model);

    let bufs = Gemma4PrefillBatchBuffers::get_or_alloc(
        model,
        gemma4_ext,
        scratch.h_batch_buf.device_buffer(),
        m_len,
    )?;
    if scale_embeddings {
        let total_elems = m_len.saturating_mul(hidden_dim);
        let h_view = view(model, &scratch.h_batch_buf, 0, total_elems)?;
        record_scale_inplace_f32(cmd, &h_view, total_elems, gemma4_ext.embed_scale)?;
        barrier(cmd, model)?;
    }

    let gtt_max_layers = crate::state::resolve_discrete_gtt_max_layers_per_submit(
        model,
        &env.gpu.weights,
        state.slot_pool(),
        m_len,
    );
    if let (Some(ple), Some(ple_w)) = (&gemma4_ext.per_layer_embed, &gw.ple) {
        let ctx = Gemma4BatchContext::from_prefill(env, scratch);
        record_prepare_gemma4_ple_rows(
            cmd,
            &ctx,
            &scratch.chunk_tokens_buf,
            chunk,
            ple,
            ple_w,
            &bufs,
        )?;
        if gtt_max_layers.is_some() {
            flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
        }
    }

    let max_unflushed = if cfg!(target_os = "android") && model.context.supports_spirv() {
        ANDROID_SPIRV_MAX_UNFLUSHED_TOKEN_LAYERS
    } else {
        DEFAULT_MAX_UNFLUSHED_TOKEN_LAYERS
    };
    let mut unflushed_token_layers = 0usize;
    let mut unflushed_gtt_layers = 0usize;
    let num_layers = model.layers.len();
    for layer_idx in 0..num_layers {
        poll_mid_chunk_cancel()?;
        execute_one_gemma4_prefill_layer(
            cmd,
            env,
            (gemma4_ext, gw),
            state,
            scratch,
            &bufs,
            (layer_idx, on_layer_stage),
        )?;
        unflushed_token_layers = unflushed_token_layers.saturating_add(m_len);
        unflushed_gtt_layers = unflushed_gtt_layers.saturating_add(1);
        let hit_gtt_cap = gtt_max_layers.is_some_and(|cap| unflushed_gtt_layers >= cap);
        if (unflushed_token_layers >= max_unflushed || hit_gtt_cap) && layer_idx + 1 < num_layers {
            flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
            unflushed_token_layers = 0;
            unflushed_gtt_layers = 0;
        }
    }

    if scratch.h_tokens.len() > 1 {
        let last_idx = m_len.saturating_sub(1);
        if let Some(last_h) = scratch.h_tokens.get(last_idx) {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
            cmd.copy_buffer_offsets(
                &scratch.h_batch_buf,
                (last_idx as u64).saturating_mul(env.hidden_bytes),
                last_h,
                0,
                env.hidden_bytes,
            )
            .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
            .map_err(|e| map_compute_error(model, &e))?;
        }
    }
    Ok(())
}
