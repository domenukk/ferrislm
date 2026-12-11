//! Batched GQA attention for GPU chunked prefill (`L170.B.2`).
//!
//! The generic prefill attention loop records a GQA layer token by token: four GEMV projections,
//! head norms, `RoPE`, a cache write, and a decode-attention dispatch whose few workgroups walk the
//! whole cached history serially, then the output projection. Its cost grows with the square of
//! the prompt length. This module records the layer once per block of up to [`GQA_BATCH_TOKENS`]
//! tokens instead: the input `RMSNorm` over all rows, the query (and output-gate), key, value and
//! output projections as tiled GEMMs, the core via [`GqaAttention::record_batch`] (one attention
//! dispatch over every `(head, row)` pair), and the fused residual add + post-attention norm. The
//! results feed the same `h_batch_buf` / `m_in_batch_buf` rows the per-token loop writes, so the
//! MLP stage is unchanged.

use flm_common::LayerIdx;
use flm_model::{
    AttentionModule,
    model::{
        LayerState, Model,
        graph_weights::{AttentionWeights, GqaWeights},
    },
    modules::{
        FusedAddRmsNormBindings,
        gqa::{
            GqaAttention, GqaBatchBindings, GqaBatchGate, GqaCacheBindings, GqaNormBindings,
            cache::GqaKvPrecision,
        },
    },
};
use gpu_compute::{Binding, BindingSlice, CommandStream, TypedBuffer};

use super::{
    batched_gemm::{
        GemmWeights, WeightRows, gemm_compatible, record_gemm_4bit, record_split_gqa_qkv,
    },
    gpu_batched::GpuPrefillScratch,
    gpu_batched_kda::record_chunk_routers,
    gpu_batched_mla::get_or_compile_mrope_rotary_kernel,
    gpu_batched_mlp::{GpuChunkExecEnv, PrefillChunkPositions},
};
use crate::{decode::helpers::map_compute_error, state::SessionState};

/// Tokens recorded per batched GQA block; bounds the block scratch to this many rows.
pub const GQA_BATCH_TOKENS: usize = 128;

/// Per-submission quadratic attention element-operation budget (`rows * history * heads * head_dim`)
/// keeping single Vulkan/WDDM command buffers well below GPU TDR timeouts during long-context
/// prefill (`L182.D`).
///
/// Sized for ~150-250 ms per submission on mid-range discrete GPUs (>8x safety margin below 2.0 s
/// Linux `amdgpu` / Windows WDDM TDR) with zero extra host syncs on short prompts.
pub(crate) const MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP: u64 = 1_200_000_000;

/// Tighter per-submission quadratic attention budget on mobile Android SPIR-V drivers (`L182.D`).
pub(crate) const MAX_UNFLUSHED_ATTN_ELEM_OPS_MOBILE: u64 = 500_000_000;

/// Storage-buffer offset alignment assumed when a device reports none (the WebGPU default).
const FALLBACK_STORAGE_OFFSET_ALIGNMENT: u64 = 256;
const FALLBACK_STORAGE_OFFSET_ALIGNMENT_USIZE: usize = 256;
const _: () =
    assert!(FALLBACK_STORAGE_OFFSET_ALIGNMENT_USIZE as u64 == FALLBACK_STORAGE_OFFSET_ALIGNMENT);

/// Returns the active per-submission quadratic attention element-operation ceiling for this target.
#[must_use]
pub(crate) const fn max_unflushed_attn_elem_ops() -> u64 {
    if cfg!(target_os = "android") {
        MAX_UNFLUSHED_ATTN_ELEM_OPS_MOBILE
    } else {
        MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP
    }
}

/// Estimates causal attention element-operations (`rows * avg_history * num_heads * head_dim`) for
/// a block starting at `start_pos` with optional `sliding_window` (`0` = full causal).
#[must_use]
pub(crate) const fn estimate_attention_block_elem_ops(
    start_pos: usize,
    rows: usize,
    sliding_window: usize,
    num_heads: usize,
    head_dim: usize,
) -> u64 {
    if rows == 0 || num_heads == 0 || head_dim == 0 {
        return 0;
    }
    let avg_hist_raw = start_pos.saturating_add(rows.div_ceil(2));
    let avg_hist = if avg_hist_raw == 0 { 1 } else { avg_hist_raw };
    let eff_hist = if sliding_window > 0 && avg_hist > sliding_window {
        sliding_window
    } else {
        avg_hist
    };
    (rows as u64)
        .saturating_mul(eff_hist as u64)
        .saturating_mul(num_heads as u64)
        .saturating_mul(head_dim as u64)
}

#[must_use]
const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let rem = a % b;
        a = b;
        b = rem;
    }
    a
}

/// Computes the largest storage-offset-aligned row step `<= max_rows` whose single-block attention
/// work stays within `max_attn_ops` so no single GPU dispatch can trigger driver TDR.
#[must_use]
pub(crate) fn compute_tdr_safe_attention_block_rows(
    max_rows: usize,
    (cached_tokens, total_chunk_rows, sliding_window): (usize, usize, usize),
    (num_heads, head_dim): (usize, usize),
    (hidden_size, min_storage_align_bytes): (usize, u64),
    max_attn_ops: u64,
) -> usize {
    let capped_max = max_rows.max(1);
    let end_hist_raw = cached_tokens.saturating_add(total_chunk_rows).max(1);
    let eff_end_hist = if sliding_window > 0 && end_hist_raw > sliding_window {
        sliding_window
    } else {
        end_hist_raw
    };
    let per_row_ops = (eff_end_hist as u64)
        .saturating_mul(num_heads as u64)
        .saturating_mul(head_dim as u64);
    if per_row_ops == 0 {
        return capped_max;
    }
    let raw_row_cap = match usize::try_from(max_attn_ops.div_euclid(per_row_ops)) {
        Ok(v) => v.max(1),
        Err(_overflow) => usize::MAX,
    };
    if raw_row_cap >= capped_max {
        return capped_max;
    }
    let align_bytes = match usize::try_from(min_storage_align_bytes) {
        Ok(v) if v > 0 => v,
        _ => FALLBACK_STORAGE_OFFSET_ALIGNMENT_USIZE,
    };
    let row_bytes = hidden_size.saturating_mul(size_of::<f32>()).max(1);
    let g = gcd_usize(align_bytes, row_bytes).max(1);
    let row_align = align_bytes.div_euclid(g).max(1);
    let aligned_cap = raw_row_cap
        .div_euclid(row_align)
        .saturating_mul(row_align)
        .max(row_align);
    aligned_cap.min(capped_max)
}

/// Estimates quadratic attention element-operations for `layer_idx` over `m_len` tokens starting at
/// `start_step` (`0` for linear-time recurrent layers such as KDA / Mamba2 / RWKV7).
#[must_use]
pub(crate) fn estimate_layer_attention_elem_ops(
    model: &Model,
    layer_idx: usize,
    start_step: usize,
    m_len: usize,
) -> u64 {
    let Some(layer) = model.layers.get(layer_idx) else {
        return 0;
    };
    match &layer.attention {
        AttentionModule::Gqa(gqa) => estimate_attention_block_elem_ops(
            start_step,
            m_len,
            gqa.sliding_window,
            gqa.num_heads,
            gqa.head_dim,
        ),
        AttentionModule::Mla(mla) => {
            let eff_window = mla
                .dsa_indexer
                .as_ref()
                .map_or(0, |idx| idx.spec.index_topk as usize);
            let mla_dim = mla
                .kv_a_layernorm
                .dim
                .saturating_add(mla.qk_rope_head_dim)
                .max(mla.v_head_dim);
            estimate_attention_block_elem_ops(start_step, m_len, eff_window, mla.num_heads, mla_dim)
        }
        AttentionModule::Kda(kda) => (m_len as u64)
            .saturating_mul(kda.num_heads as u64)
            .saturating_mul(kda.head_dim as u64)
            .saturating_mul(kda.head_dim as u64),
        AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => 0,
    }
}

static BATCHED_GQA_BLOCKS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of GQA token blocks recorded through the batched prefill path since start-up or the
/// last [`reset_batched_gqa_blocks_total`].
#[must_use]
pub fn batched_gqa_blocks_total() -> u64 {
    BATCHED_GQA_BLOCKS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`batched_gqa_blocks_total`] to zero.
pub fn reset_batched_gqa_blocks_total() {
    BATCHED_GQA_BLOCKS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Device scratch for one batched GQA block of up to `rows` tokens, sized for the largest GQA
/// layer of a model.
///
/// `qg` holds the queries at its start and the output-gate logits from element `gate_offset`
/// (past `rows` rows of the widest layer, rounded up to the storage-offset alignment), so the
/// gate of attention output element `i` sits `gate_offset` elements after it. `normed` holds the
/// input norm and later the output projection.
#[derive(Debug)]
pub(crate) struct GqaBatchScratch {
    pub(crate) rows: usize,
    gate_offset: usize,
    normed: TypedBuffer<f32>,
    qkv_cat: TypedBuffer<f32>,
    qg: TypedBuffer<f32>,
    k: TypedBuffer<f32>,
    v: TypedBuffer<f32>,
    attn_out: TypedBuffer<f32>,
}

impl GqaBatchScratch {
    /// Allocate the scratch for blocks of up to `rows` tokens (capped at [`GQA_BATCH_TOKENS`]),
    /// or `None` when `model` has no GQA layer or `rows` is zero.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a device allocation fails.
    pub(crate) fn for_model(model: &Model, rows: usize) -> flm_common::Result<Option<Self>> {
        let rows = rows.min(GQA_BATCH_TOKENS);
        if rows == 0 {
            return Ok(None);
        }
        let dims = model
            .layers
            .iter()
            .filter_map(|layer| match &layer.attention {
                AttentionModule::Gqa(gqa) => Some((
                    gqa.hidden_size,
                    gqa.num_heads * gqa.head_dim,
                    gqa.num_kv_heads * gqa.head_dim,
                )),
                AttentionModule::Kda(_)
                | AttentionModule::Mla(_)
                | AttentionModule::Mamba2(_)
                | AttentionModule::Rwkv7(_) => None,
            });
        let Some((hidden, q_dim, kv_dim)) =
            dims.reduce(|(h, q, kv), (h2, q2, kv2)| (h.max(h2), q.max(q2), kv.max(kv2)))
        else {
            return Ok(None);
        };
        let ctx = model.context.as_ref();
        let alloc = |elements: usize| {
            TypedBuffer::<f32>::storage(ctx, elements.max(1))
                .map_err(|e| map_compute_error(model, &e))
        };
        let alignment_elements = usize::try_from(storage_offset_alignment(model))
            .map_or(1, |bytes| bytes.div_ceil(size_of::<f32>()).max(1));
        let gate_offset = (rows * q_dim).next_multiple_of(alignment_elements);
        Ok(Some(Self {
            rows,
            gate_offset,
            normed: alloc(rows * hidden)?,
            qkv_cat: alloc(rows * (2 * q_dim + 2 * kv_dim))?,
            qg: alloc(gate_offset + rows * q_dim)?,
            k: alloc(rows * kv_dim)?,
            v: alloc(rows * kv_dim)?,
            attn_out: alloc(rows * q_dim)?,
        }))
    }
}

/// Byte alignment the device requires for storage-buffer binding offsets.
fn storage_offset_alignment(model: &Model) -> u64 {
    match model.context.caps().min_storage_buffer_offset_alignment {
        0 => FALLBACK_STORAGE_OFFSET_ALIGNMENT,
        device_alignment => device_alignment,
    }
}

/// Everything resolved for one GQA layer before recording.
struct GqaLayerRefs<'a> {
    gqa: &'a GqaAttention,
    weights: &'a GqaWeights,
    input_norm: &'a TypedBuffer<f32>,
    post_attention_norm: &'a TypedBuffer<f32>,
    kv_cache: &'a TypedBuffer<f32>,
    /// Storage format of `kv_cache`.
    precision: GqaKvPrecision,
    /// Word offset of the value half of `kv_cache`.
    value_offset: usize,
    /// Tokens already cached: the position of the chunk's first token.
    cached_tokens: usize,
    /// Query rows and output-gate rows of `q_proj` when the layer gates its output.
    gated_rows: Option<(WeightRows<'a>, WeightRows<'a>)>,
}

/// Physical token capacity of a GQA cache buffer of `cache_words` words for keys and values,
/// `words_per_token` words per cached token, matching the decode recorder; `None` unless both
/// halves are exactly that many whole tokens (so the value half starts where decode writes it).
fn linear_cache_capacity(
    cache_words: usize,
    words_per_token: usize,
    declared_max_seq_len: usize,
) -> Option<usize> {
    let half = cache_words.div_euclid(2);
    let tokens = half.checked_div(words_per_token)?;
    let capacity = if declared_max_seq_len > 0 {
        declared_max_seq_len.min(tokens)
    } else {
        tokens
    };
    (capacity > 0 && capacity * words_per_token == half).then_some(capacity)
}

/// Resolve layer `idx` for batched recording of `m_len` tokens, or `None` when it must take the
/// per-token path: not GQA, a feature the batched recorder does not cover (see
/// [`GqaAttention::supports_batched_prefill`]), projections the tiled GEMM does not cover, the CPU
/// device, a cache that is not device-resident, in a format the batched recorder does not write
/// (see [`GqaAttention::supports_batched_cache`]) or would wrap, or gate rows the device cannot
/// bind in place.
fn resolve_gqa_layer<'a>(
    env: &GpuChunkExecEnv<'a>,
    state: &'a SessionState,
    idx: LayerIdx,
) -> flm_common::Result<Option<GqaLayerRefs<'a>>> {
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let Some(layer) = model.layers.get(idx.get()) else {
        return Ok(None);
    };
    let AttentionModule::Gqa(gqa) = &layer.attention else {
        return Ok(None);
    };
    let is_cpu = kernels
        .gqa_decode
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    let q_dim = gqa.num_heads * gqa.head_dim;
    let kv_dim = gqa.num_kv_heads * gqa.head_dim;
    let gated = gqa.attn_output_gate;
    let projections = [&gqa.q_proj, &gqa.k_proj, &gqa.v_proj, &gqa.o_proj];
    if is_cpu
        || !gqa.supports_batched_prefill(kernels.dtype)
        || !projections.into_iter().all(gemm_compatible)
        || gqa.q_proj.out_features != q_dim * if gated { 2 } else { 1 }
    {
        return Ok(None);
    }
    let layer_weights = env.gpu.weights.layer(idx)?;
    let AttentionWeights::Gqa(weights) = &layer_weights.attention else {
        return Ok(None);
    };
    if gqa.q_norm.is_some() != weights.q_norm.is_some()
        || gqa.k_norm.is_some() != weights.k_norm.is_some()
    {
        return Ok(None);
    }
    let Some(LayerState::Gqa(cache)) = state.model_state.layers.get(idx.get()) else {
        return Ok(None);
    };
    let Some(kv_cache) = cache.device_buffer() else {
        return Ok(None);
    };
    let precision = cache.gqa_precision();
    let words_per_token = cache.words_for_tokens(1);
    let Some(capacity) = linear_cache_capacity(kv_cache.len(), words_per_token, cache.max_seq_len)
    else {
        return Ok(None);
    };
    let cached_tokens = cache.len();
    if !gqa.supports_batched_cache(precision)
        || words_per_token != precision.words_for_elements(kv_dim)
        || cached_tokens + env.m_len > capacity
    {
        return Ok(None);
    }
    let gated_rows = if gated {
        let alignment = storage_offset_alignment(model);
        let hidden = gqa.hidden_size;
        let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
        let rows = |start| WeightRows::new(&weights.q, (start, q_dim), hidden, alignment);
        let (Some(query), Some(gate)) = (rows(0).map_err(map)?, rows(q_dim).map_err(map)?) else {
            return Ok(None);
        };
        Some((query, gate))
    } else {
        None
    };
    Ok(Some(GqaLayerRefs {
        gqa,
        weights,
        input_norm: &layer_weights.input_norm,
        post_attention_norm: &layer_weights.post_attention_norm,
        kv_cache,
        precision,
        value_offset: kv_cache.len().div_euclid(2),
        cached_tokens,
        gated_rows,
    }))
}

/// Bind `len` elements of `buf` starting at element `offset`.
fn view<'b>(
    model: &Model,
    buf: &'b TypedBuffer<f32>,
    offset: usize,
    len: usize,
) -> flm_common::Result<BindingSlice<'b>> {
    BindingSlice::elements(buf, offset, len).map_err(|e| map_compute_error(model, &e))
}

/// Record one block of `rows` tokens starting at chunk row `start`.
fn record_gqa_block(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    (block, refs): (&GqaBatchScratch, &GqaLayerRefs<'_>),
    (layer_idx, start, rows): (usize, usize, usize),
) -> flm_common::Result<()> {
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let layer = model
        .layers
        .get(layer_idx)
        .ok_or_else(|| flm_common::Error::Config(format!("layer {layer_idx} out of bounds")))?;
    let GqaLayerRefs { gqa, weights, .. } = refs;
    let hidden = gqa.hidden_size;
    let q_dim = gqa.num_heads * gqa.head_dim;
    let kv_dim = gqa.num_kv_heads * gqa.head_dim;
    let gate_offset = block.gate_offset;
    let h_rows = view(model, &scratch.h_batch_buf, start * hidden, rows * hidden)?;
    let m_in_rows = view(
        model,
        &scratch.m_in_batch_buf,
        start * hidden,
        rows * hidden,
    )?;
    let normed = view(model, &block.normed, 0, rows * hidden)?;
    let q = view(model, &block.qg, 0, rows * q_dim)?;
    let gate = view(model, &block.qg, gate_offset, rows * q_dim)?;
    let k = view(model, &block.k, 0, rows * kv_dim)?;
    let v = view(model, &block.v, 0, rows * kv_dim)?;
    let attn_out = view(model, &block.attn_out, 0, rows * q_dim)?;
    let barrier = |cmd: &mut CommandStream| {
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))
    };

    layer.input_layernorm.record_rows(
        cmd,
        kernels.rmsnorm.as_ref(),
        &h_rows,
        refs.input_norm,
        &normed,
        rows,
    )?;
    barrier(cmd)?;
    let words_per_half = refs.value_offset;
    let k_slice = view(model, refs.kv_cache, 0, words_per_half)?;
    let v_slice = view(model, refs.kv_cache, words_per_half, words_per_half)?;
    let core = GqaBatchBindings {
        q: &q,
        k: &k,
        v: &v,
        gate: if refs.gated_rows.is_some() {
            Some(GqaBatchGate {
                logits: &block.qg,
                offset: gate_offset,
            })
        } else {
            None
        },
        norm: GqaNormBindings {
            q: weights.q_norm.as_ref().map(|b| -> &dyn Binding { b }),
            k: weights.k_norm.as_ref().map(|b| -> &dyn Binding { b }),
        },
        cache: GqaCacheBindings {
            kv_cache: refs.kv_cache,
            k_slice: &k_slice,
            v_slice: &v_slice,
        },
        precision: refs.precision,
        value_offset: refs.value_offset,
        attn_out: &attn_out,
    };

    let gated = refs.gated_rows.is_some();
    let q_out_cols = if gated { 2 * q_dim } else { q_dim };
    let is_mrope_chunk = matches!(env.chunk_positions, PrefillChunkPositions::MRope { .. });
    let mut fused_prep_done = false;
    if !is_mrope_chunk
        && let Some(ref qkv_w) = weights.qkv
        && kernels.dtype == flm_common::DType::F32
        && gqa.k_proj.out_features == kv_dim
        && gqa.v_proj.out_features == kv_dim
    {
        let total_qkv = q_out_cols + 2 * kv_dim;
        let qkv_cat = view(model, &block.qkv_cat, 0, rows * total_qkv)?;
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (&normed, qkv_w.into(), &qkv_cat),
            (rows, total_qkv, hidden),
        )?;
        barrier(cmd)?;
        if gqa.try_record_qkv_prep_batch_f32(
            cmd,
            kernels,
            (&qkv_cat, &block.qg),
            &core,
            (refs.cached_tokens + start, rows, gate_offset),
        )? {
            fused_prep_done = true;
        } else {
            record_split_gqa_qkv(
                cmd,
                model,
                &qkv_cat,
                (&block.qg, &k, &v),
                (rows, q_dim, kv_dim, gate_offset, gated),
            )?;
            barrier(cmd)?;
        }
    } else {
        let (q_out, k_out, v_out, gate_out): (
            &dyn Binding,
            &dyn Binding,
            &dyn Binding,
            &dyn Binding,
        ) = (&q, &k, &v, &gate);
        let query_weights = refs
            .gated_rows
            .as_ref()
            .map_or_else(|| GemmWeights::from(&weights.q), |(query, _)| query.gemm());
        let gate_projection = refs
            .gated_rows
            .as_ref()
            .map(|(_, gate_rows)| (gate_rows.gemm(), gate_out, q_dim));
        for (proj_weights, out, out_features) in [
            Some((query_weights, q_out, q_dim)),
            Some(((&weights.k).into(), k_out, kv_dim)),
            Some(((&weights.v).into(), v_out, kv_dim)),
            gate_projection,
        ]
        .into_iter()
        .flatten()
        {
            record_gemm_4bit(
                cmd,
                model,
                kernels,
                (&normed, proj_weights, out),
                (rows, out_features, hidden),
            )?;
        }
        barrier(cmd)?;
    }

    if let PrefillChunkPositions::MRope {
        coords_buf,
        sub_block_rows,
        sub_block_stride_u32,
        sections,
    } = env.chunk_positions
    {
        record_gqa_mrope_core(
            cmd,
            model,
            kernels,
            refs,
            &core,
            (
                (start, rows),
                (coords_buf, sub_block_rows, sub_block_stride_u32, sections),
            ),
        )?;
    } else if fused_prep_done {
        gqa.record_batch_attention_and_gate(
            cmd,
            kernels,
            &core,
            (refs.cached_tokens + start, rows),
        )?;
    } else {
        gqa.record_batch(cmd, kernels, &core, (refs.cached_tokens + start, rows))?;
    }

    record_gemm_4bit(
        cmd,
        model,
        kernels,
        (&attn_out, (&weights.o).into(), &normed),
        (rows, hidden, q_dim),
    )?;
    barrier(cmd)?;
    if let Some(res_mult) = model.residual_multiplier() {
        flm_ops::kernels::elementwise::record_scale_inplace_f32(
            cmd,
            &normed,
            rows * hidden,
            res_mult,
        )?;
        barrier(cmd)?;
    }
    layer
        .post_attention_layernorm
        .record_fused_add_rms_norm_rows(
            cmd,
            kernels.fused_add_rms_norm.as_ref(),
            &FusedAddRmsNormBindings {
                residual_inout: &h_rows,
                in_delta: &normed,
                weight: refs.post_attention_norm,
                norm_out: &m_in_rows,
            },
            rows,
        )?;
    barrier(cmd)
}

/// Record the attention of layer `idx` for all `env.m_len` chunk tokens in blocks of
/// [`GQA_BATCH_TOKENS`] when it is a GQA layer the batched recorder covers, then advance the
/// layer's KV cache past the chunk.
///
/// Returns `false` without recording anything when the caller must use the per-token loop.
///
/// # Errors
/// Returns [`flm_common::Error`] if recording fails.
pub(super) fn try_record_batched_gqa_attention(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
) -> flm_common::Result<bool> {
    let Some(block) = scratch.gqa_batch.as_ref() else {
        return Ok(false);
    };
    let min_batch_m = match env.chunk_positions {
        PrefillChunkPositions::MRope { .. } => 1,
        PrefillChunkPositions::Linear => 2,
    };
    if scratch.h_tokens.len() > 1 || env.m_len < min_batch_m {
        return Ok(false);
    }
    let Some(refs) = resolve_gqa_layer(env, state, idx)? else {
        return Ok(false);
    };
    let max_attn_ops = max_unflushed_attn_elem_ops();
    let is_mrope_chunk = matches!(env.chunk_positions, PrefillChunkPositions::MRope { .. });
    let block_step = if is_mrope_chunk {
        block.rows.max(1)
    } else {
        compute_tdr_safe_attention_block_rows(
            block.rows,
            (refs.cached_tokens, env.m_len, refs.gqa.sliding_window),
            (refs.gqa.num_heads, refs.gqa.head_dim),
            (refs.gqa.hidden_size, storage_offset_alignment(env.model)),
            max_attn_ops,
        )
    };
    let mut unflushed_ops = 0u64;
    let mut unflushed_rows = 0usize;
    let mut start = 0usize;
    while start < env.m_len {
        let rows = (env.m_len - start).min(block_step);
        let block_ops = estimate_attention_block_elem_ops(
            refs.cached_tokens.saturating_add(start),
            rows,
            refs.gqa.sliding_window,
            refs.gqa.num_heads,
            refs.gqa.head_dim,
        );
        if unflushed_ops > 0 && unflushed_ops.saturating_add(block_ops) > max_attn_ops {
            super::gpu_batched::flush_chunk_cmd_slice_and_poll_cancel(cmd, env.model)?;
            unflushed_ops = 0;
            unflushed_rows = 0;
        }
        record_gqa_block(cmd, env, scratch, (block, &refs), (idx.get(), start, rows))?;
        BATCHED_GQA_BLOCKS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        start += rows;
        unflushed_ops = unflushed_ops.saturating_add(block_ops);
        unflushed_rows = unflushed_rows.saturating_add(rows);
        let hit_slice_boundary = env.m_len > super::gpu_batched::MAX_UNFLUSHED_CHUNK_TOKENS
            && unflushed_rows >= super::gpu_batched::MAX_UNFLUSHED_CHUNK_TOKENS;
        if start < env.m_len && (hit_slice_boundary || unflushed_ops >= max_attn_ops) {
            super::gpu_batched::flush_chunk_cmd_slice_and_poll_cancel(cmd, env.model)?;
            unflushed_ops = 0;
            unflushed_rows = 0;
        }
    }
    if let Some(LayerState::Gqa(cache)) = state.model_state.layers.get_mut(idx.get()) {
        for _ in 0..env.m_len {
            cache.advance();
        }
    }
    record_chunk_routers(cmd, env, state, scratch, idx)?;
    if env.m_len > super::gpu_batched::MAX_UNFLUSHED_CHUNK_TOKENS || unflushed_ops >= max_attn_ops {
        super::gpu_batched::flush_chunk_cmd_slice_and_poll_cancel(cmd, env.model)?;
    }
    Ok(true)
}

const COORDS_PER_MROPE_ROW: usize = 3;

type GqaMRopeBlockSpec<'a> = (
    (usize, usize),
    (&'a TypedBuffer<u32>, usize, usize, [u32; 3]),
);

fn record_gqa_mrope_core(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &flm_ops::KernelRegistry,
    refs: &GqaLayerRefs<'_>,
    core: &GqaBatchBindings<'_>,
    ((start, rows), (coords_buf, sub_block_rows, sub_block_stride_u32, sections)): GqaMRopeBlockSpec<'_>,
) -> flm_common::Result<()> {
    const DEFAULT_GQA_ROPE_THETA_F32: f32 = 10_000.0;
    let gqa = refs.gqa;
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let dim_u32 = |v: usize, label: &str| {
        u32::try_from(v).map_err(|e| flm_common::Error::InvalidShape(format!("GQA {label}: {e}")))
    };
    let rows_u32 = dim_u32(rows, "rows")?;
    let head_dim_u32 = dim_u32(gqa.head_dim, "head_dim")?;

    if gqa.q_norm.is_some() || gqa.k_norm.is_some() {
        for (norm_meta, norm_w_opt, buf, num_h) in [
            (gqa.q_norm.as_ref(), core.norm.q, core.q, gqa.num_heads),
            (gqa.k_norm.as_ref(), core.norm.k, core.k, gqa.num_kv_heads),
        ] {
            if let (Some(nm), Some(nw)) = (norm_meta, norm_w_opt) {
                let norm_params = flm_ops::kernels::elementwise::ElementwiseParams {
                    num_elements: head_dim_u32,
                    alpha: nm.eps,
                };
                cmd.dispatch_with(
                    kernels.rmsnorm_inplace.as_ref(),
                    gpu_compute::Dispatch::x(dim_u32(rows.saturating_mul(num_h), "head_rows")?),
                    &[buf, nw],
                    bytemuck::bytes_of(&norm_params),
                )
                .map_err(map)?;
            }
        }
        cmd.barrier_compute().map_err(map)?;
    }

    let rotary_dim = gqa.rotary_dim();
    if rotary_dim > 0 {
        let sub_idx = start.checked_div(sub_block_rows.max(1)).ok_or_else(|| {
            flm_common::Error::InvalidShape("GQA M-RoPE invalid sub_block_rows".to_owned())
        })?;
        let elem_offset = sub_idx.saturating_mul(sub_block_stride_u32);
        let coords_len = rows.saturating_mul(COORDS_PER_MROPE_ROW);
        let coords_view =
            BindingSlice::elements(coords_buf, elem_offset, coords_len).map_err(map)?;
        let is_neox = matches!(gqa.rope_style, flm_common::RopeStyle::Neox);
        let rotary_u32 = dim_u32(rotary_dim, "rotary_dim")?;
        let mrope_k = get_or_compile_mrope_rotary_kernel(&model.context, is_neox, rotary_u32)?;
        let theta_f32 = flm_common::sampling::f64_to_f32_lossy(
            gqa.rope_theta.max(0.0),
            DEFAULT_GQA_ROPE_THETA_F32,
        );
        for (buf, num_h) in [
            (core.q, dim_u32(gqa.num_heads, "num_heads")?),
            (core.k, dim_u32(gqa.num_kv_heads, "num_kv_heads")?),
        ] {
            let params = flm_ops::kernels::rope::RopeParams::mrope(
                rows_u32,
                num_h,
                head_dim_u32,
                0,
                theta_f32,
                sections,
            );
            cmd.dispatch_with(
                mrope_k.as_ref(),
                gpu_compute::Dispatch::new(rows_u32, num_h, 1),
                &[buf, &coords_view],
                bytemuck::bytes_of(&params),
            )
            .map_err(map)?;
        }
        cmd.barrier_compute().map_err(map)?;
    }

    gqa.record_batch_cache_write(cmd, core, (refs.cached_tokens + start, rows))?;
    gqa.record_batch_attention_and_gate(cmd, kernels, core, (refs.cached_tokens + start, rows))
}

#[cfg(test)]
mod tdr_budget_tests {
    use super::{
        GQA_BATCH_TOKENS, MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP,
        compute_tdr_safe_attention_block_rows, estimate_attention_block_elem_ops,
    };

    #[test]
    fn short_context_keeps_full_gqa_block_without_shrinking() {
        let step = compute_tdr_safe_attention_block_rows(
            GQA_BATCH_TOKENS,
            (0, 256, 0),
            (8, 256),
            (1024, 256),
            MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP,
        );
        assert_eq!(step, GQA_BATCH_TOKENS);
        let ops = estimate_attention_block_elem_ops(0, 256, 0, 8, 256);
        assert!(ops < MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP);
    }

    #[test]
    fn long_context_bounds_single_block_and_respects_storage_alignment() {
        // At 64k history with 8 heads x 256 head_dim, 128 rows exceeds 4e9 elem-ops;
        // block step shrinks to keep every single GPU submission below the TDR budget.
        let step_64k = compute_tdr_safe_attention_block_rows(
            GQA_BATCH_TOKENS,
            (65_536, 2048, 0),
            (8, 256),
            (1024, 256),
            MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP,
        );
        assert!((1..GQA_BATCH_TOKENS).contains(&step_64k));
        let ops_64k = estimate_attention_block_elem_ops(65_536, step_64k, 0, 8, 256);
        assert!(ops_64k <= MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP);

        // Narrow hidden_size=32 (128 bytes/row) under 256-byte offset alignment requires even row steps.
        let step_aligned = compute_tdr_safe_attention_block_rows(
            GQA_BATCH_TOKENS,
            (65_536, 2048, 0),
            (8, 256),
            (32, 256),
            MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP,
        );
        assert_eq!((step_aligned * 32 * size_of::<f32>()) % 256, 0);
        assert!((2..GQA_BATCH_TOKENS).contains(&step_aligned));
    }

    #[test]
    fn sliding_window_caps_effective_history_for_tdr_budget() {
        let step_windowed = compute_tdr_safe_attention_block_rows(
            GQA_BATCH_TOKENS,
            (131_072, 2048, 4096),
            (8, 256),
            (1024, 256),
            MAX_UNFLUSHED_ATTN_ELEM_OPS_DESKTOP,
        );
        assert_eq!(step_windowed, GQA_BATCH_TOKENS);
        let ops_windowed = estimate_attention_block_elem_ops(131_072, 128, 4096, 8, 256);
        assert_eq!(ops_windowed, 128_u64 * 4096 * 8 * 256);
    }
}
