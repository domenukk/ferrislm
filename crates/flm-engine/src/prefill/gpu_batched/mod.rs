//! Layer-looped multi-token GPU prefill executor (`L83.A.1`, `L180.E`).
//!
//! Executes multi-token (`M >= 1`) chunks on [`gpu_compute::ComputeDevice`] across an outer
//! `0..model.layers.len` layer loop with `0` `sync_from_device` host CPU fallbacks, supporting
//! both token-ID `embed_gather` and pre-assembled GPU multimodal embeddings (`out_h_gpu`).

mod prewarm;
mod scratch;

use std::cell::RefCell;

use flm_common::LayerIdx;
use flm_model::{
    MlpModule,
    model::{Model, graph_weights::MlpWeights},
};
pub use flm_ops::registry::{
    CachedMatmulPlanTable, GpuMatmulTraceEvent, MatmulMBucket, MatmulPlan, MatmulPlanCacheKey,
    MatmulProjectionKind, clear_gpu_matmul_trace, gpu_matmul_trace, gpu_weight_upload_bytes,
};
use gpu_compute::{CommandStream, Dispatch, Stage};
pub(crate) use prewarm::{
    prewarm_batched_prefill_pipelines_and_scratch, prewarm_metal_simdgroup_tiled_kernels,
};
pub use scratch::{
    GpuPrefillScratch, PREFILL_SCRATCH_DYNAMIC_ROLE_COUNT, PREFILL_SCRATCH_FIXED_ROLE_COUNT,
    PREFILL_SCRATCH_ROLE_COUNT,
};

use super::gpu_batched_mlp::{
    GpuChunkExecEnv, execute_dense_mlp_tiles, execute_fully_resident_moe_tokens,
    execute_non_streaming_moe_tiles, execute_streaming_moe_waves,
};
use crate::{
    decode::helpers::{
        DECODE_NEEDS_HOST_EMBEDDING_ROW, can_use_gpu_embed_gather, forward_params,
        map_compute_error,
    },
    state::SessionState,
};

pub(super) const BYTES_PER_F32: usize = 4;

/// Source of initial layer-0 activations for a GPU prefill chunk (`L180.E`).
#[derive(Debug, Clone, Copy)]
pub(in crate::prefill) enum ChunkEmbeddingSource<'a> {
    /// Gather token IDs from `model.word_embeddings`.
    GatherTokens,
    /// Copy pre-assembled multimodal hidden states directly from a device-resident [`flm_ops::tensor::GpuTensor`].
    DeviceTensor {
        /// Device-resident `[total_tokens, hidden_size]` `f32` embedding buffer.
        embeddings: &'a flm_ops::tensor::GpuTensor,
        /// Starting row offset in `embeddings` for the active chunk.
        row_offset: usize,
    },
}

static FLM_PREFILL_ATTENTION_DISPATCH_GROUPS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Total number of prefill attention dispatch groups recorded across layers (`L153.C.1`).
#[must_use]
pub fn prefill_attention_dispatch_groups_total() -> u64 {
    FLM_PREFILL_ATTENTION_DISPATCH_GROUPS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset the global counter of prefill attention dispatch groups (`L153.C.1`).
pub fn reset_prefill_attention_dispatch_groups_total() {
    FLM_PREFILL_ATTENTION_DISPATCH_GROUPS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Increment the counter of prefill attention dispatch groups (`L153.C.1`).
#[inline]
pub fn increment_prefill_attention_dispatch_groups(delta: u64) {
    FLM_PREFILL_ATTENTION_DISPATCH_GROUPS_TOTAL
        .fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
}

/// Execution mode for prefill attention: batched per chunk vs per-token reference (`L153.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum PrefillAttentionMode {
    /// Production default: records one attention dispatch group per layer per chunk.
    #[default]
    BatchedAttention = 0,
    /// Reference mode: per-token loop reachable from tests only.
    PerTokenReference = 1,
}

static PREFILL_ATTENTION_MODE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(PrefillAttentionMode::BatchedAttention as u8);

/// Sets the active prefill attention mode (`L153.C.1`).
pub fn set_prefill_attention_mode(mode: PrefillAttentionMode) {
    PREFILL_ATTENTION_MODE.store(mode as u8, std::sync::atomic::Ordering::Relaxed);
}

/// Returns the current active prefill attention mode (`L153.C.1`).
#[must_use]
pub fn get_prefill_attention_mode() -> PrefillAttentionMode {
    match PREFILL_ATTENTION_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => PrefillAttentionMode::PerTokenReference,
        _ => PrefillAttentionMode::BatchedAttention,
    }
}

/// Chronological trace event recorded during GPU batched prefill (`L100.D.1`, `L100.D.2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuPrefillTraceEvent {
    /// Lookahead prefetch tickets for `target_layer` (`l + 1`) were submitted after `owner_layer` (`l`) router readback.
    CrossLayerLookaheadTicketsSubmitted {
        /// Layer `l` whose router readback just completed.
        owner_layer: usize,
        /// Consumer layer `l + 1` for which lookahead tickets were submitted.
        target_layer: usize,
        /// Number of lookahead tickets submitted.
        tickets_submitted: usize,
        /// Whether predictions were produced by the device batched prerouter stage (`L100.B.1`).
        used_device_prerouter: bool,
    },
    /// Window `window_idx` (`1..=W` for miss windows) repair tickets submitted via `submit_batch`.
    WindowTicketsSubmitted {
        /// MoE layer index.
        layer_idx: usize,
        /// Window index (`1..=W` for miss windows).
        window_idx: usize,
        /// Number of repair tickets submitted in this batch.
        tickets_submitted: usize,
    },
    /// Window `window_idx` (`1..=W`) repair tickets waited via `complete_layer_repairs`.
    WindowTicketsWaited {
        /// MoE layer index.
        layer_idx: usize,
        /// Window index (`1..=W`).
        window_idx: usize,
    },
    /// Window `window_idx` (`0` = resident hits, `1..=W` = miss windows) MoE finish dispatch recorded onto `CommandStream`.
    WindowFinishDispatchRecorded {
        /// MoE layer index.
        layer_idx: usize,
        /// Window index (`0` = resident hits, `1..=W` = miss windows).
        window_idx: usize,
        /// Number of unique experts evaluated in this window.
        num_experts: usize,
    },
    /// Layer `layer_idx`'s MLP/MoE finish dispatch completed recording.
    LayerFinishDispatchRecorded {
        /// Layer index `l`.
        layer_idx: usize,
    },
    /// `PrefetchCoordinator::end_token` was invoked at the end of prefill.
    PrefillEndTokenCalled {
        /// Total `end_token_calls` count on the coordinator after this call.
        total_end_token_calls: u64,
    },
    /// Deterministic [`flm_ops::registry::MatmulPlan`] selected for a prefill chunk (`L137.A.1`).
    MatmulPlanSelected {
        /// Number of tokens `M` in the prefill chunk.
        chunk_len: usize,
        /// Selected hardware/software [`flm_ops::registry::MatmulPlan`].
        plan: MatmulPlan,
    },
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static LAST_GPU_PREFILL_TRACE: RefCell<Vec<GpuPrefillTraceEvent>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn record_gpu_prefill_trace_event(event: GpuPrefillTraceEvent) {
    LAST_GPU_PREFILL_TRACE.with(|slot| slot.borrow_mut().push(event));
}

/// Clear the thread-local GPU prefill trace log.
pub fn clear_last_gpu_prefill_trace() {
    LAST_GPU_PREFILL_TRACE.with(|slot| slot.borrow_mut().clear());
}

/// Return a snapshot of the thread-local GPU prefill trace log from the most recent `run_gpu_batched` invocation (`L100.D.1`, `L100.D.2`).
#[must_use]
pub fn last_gpu_prefill_trace() -> Vec<GpuPrefillTraceEvent> {
    LAST_GPU_PREFILL_TRACE.with(|slot| slot.borrow().clone())
}

fn advance_layer_cache(state: &mut SessionState, layer_idx: usize) {
    if let Some(layer_state) = state.model_state.layers.get_mut(layer_idx) {
        match layer_state {
            flm_model::model::LayerState::Mla(cache) => cache.advance(),
            flm_model::model::LayerState::Gqa(cache) => cache.advance(),
            flm_model::model::LayerState::Kda { .. }
            | flm_model::model::LayerState::Mamba2(_)
            | flm_model::model::LayerState::Rwkv7(_) => {}
        }
    }
}

pub(super) fn record_chunk_embed_or_copy(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &mut GpuPrefillScratch,
    chunk: &[u32],
    embed_src: ChunkEmbeddingSource<'_>,
) -> flm_common::Result<()> {
    match embed_src {
        ChunkEmbeddingSource::GatherTokens => record_chunk_embed_gather(cmd, env, scratch, chunk),
        ChunkEmbeddingSource::DeviceTensor {
            embeddings,
            row_offset,
        } => record_chunk_device_embeddings(cmd, env, scratch, embeddings, row_offset),
    }
}

fn record_chunk_device_embeddings(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    embeddings: &flm_ops::tensor::GpuTensor,
    row_offset: usize,
) -> flm_common::Result<()> {
    let model = env.model;
    let m_len = env.m_len;
    let src_off_bytes = embeddings
        .offset
        .saturating_add((row_offset as u64).saturating_mul(env.hidden_bytes));
    let copy_bytes = (m_len as u64).saturating_mul(env.hidden_bytes);
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);

    cmd.barrier(Stage::Compute, Stage::Transfer).map_err(map)?;
    cmd.copy_buffer_offsets(
        embeddings,
        src_off_bytes,
        &scratch.h_batch_buf,
        0,
        copy_bytes,
    )
    .map_err(map)?;
    cmd.barrier(Stage::Transfer, Stage::Compute).map_err(map)?;

    if scratch.h_tokens.len() > 1 {
        cmd.barrier(Stage::Compute, Stage::Transfer).map_err(map)?;
        for (t, h_tok) in scratch.h_tokens.iter().take(m_len).enumerate() {
            cmd.copy_buffer_offsets(
                &scratch.h_batch_buf,
                (t as u64) * env.hidden_bytes,
                h_tok,
                0,
                env.hidden_bytes,
            )
            .map_err(map)?;
        }
        cmd.barrier(Stage::Transfer, Stage::Compute).map_err(map)?;
    }
    Ok(())
}

pub(super) fn record_chunk_embed_gather(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &mut GpuPrefillScratch,
    chunk: &[u32],
) -> flm_common::Result<()> {
    let model = env.model;
    let m_len = env.m_len;
    let hidden_dim = model.config.hidden_size;
    if can_use_gpu_embed_gather(model, env.gpu, DECODE_NEEDS_HOST_EMBEDDING_ROW)
        && let Some(embed_weights) = env.gpu.weights.word_embeddings()
    {
        scratch
            .chunk_tokens_buf
            .write(chunk)
            .map_err(|e| map_compute_error(model, &e))?;
        let m_u32 = u32::try_from(m_len)
            .map_err(|e| flm_common::Error::InvalidShape(format!("chunk len overflow: {e}")))?;
        let vocab_size = u32::try_from(model.config.vocab_size)
            .map_err(|e| flm_common::Error::InvalidShape(format!("vocab_size overflow: {e}")))?;
        let params = flm_ops::kernels::embed_gather::EmbedGatherParams {
            num_tokens: m_u32,
            hidden_dim: env.hidden_u32,
            has_positions: 0,
            vocab_size,
        };
        let grid_x = env
            .hidden_u32
            .div_ceil(flm_ops::kernels::embed_gather::EMBED_GATHER_WORKGROUP_SIZE);
        match &embed_weights.scale_bias {
            flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                let kernel = env.gpu.kernels.embed_gather_4bit_packed_kernel()?;
                cmd.dispatch_with(
                    kernel,
                    Dispatch::xy(grid_x, m_u32),
                    &[
                        &scratch.chunk_tokens_buf,
                        &scratch.chunk_tokens_buf,
                        embed_weights.w_q.as_ref(),
                        packed_sb.as_ref(),
                        &scratch.h_batch_buf,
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
                    env.gpu.kernels.embed_gather_4bit.as_ref(),
                    Dispatch::xy(grid_x, m_u32),
                    &[
                        &scratch.chunk_tokens_buf,
                        &scratch.chunk_tokens_buf,
                        embed_weights.w_q.as_ref(),
                        scales,
                        biases,
                        &scratch.h_batch_buf,
                    ],
                    bytemuck::bytes_of(&params),
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    "batched GPU prefill embed_gather does not support MXFP4 scale buffers"
                        .to_owned(),
                ));
            }
        }
        if let Some(embed_mult) = model.embedding_multiplier() {
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
            flm_ops::kernels::elementwise::record_scale_inplace_f32(
                cmd,
                &scratch.h_batch_buf,
                m_len * hidden_dim,
                embed_mult,
            )?;
        }
        if scratch.h_tokens.len() > 1 {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
            for (t, h_tok) in scratch.h_tokens.iter().take(m_len).enumerate() {
                cmd.copy_buffer_offsets(
                    &scratch.h_batch_buf,
                    (t as u64) * env.hidden_bytes,
                    h_tok,
                    0,
                    env.hidden_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| map_compute_error(model, &e))?;
        } else {
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
        }
    } else {
        let host_slice = scratch
            .host_h
            .get_mut(..m_len * hidden_dim)
            .ok_or_else(|| {
                flm_common::Error::InvalidShape("scratch host_h capacity too small".to_owned())
            })?;
        model
            .word_embeddings
            .embed_gather(chunk, None, host_slice)?;
        if let Some(embed_mult) = model.embedding_multiplier() {
            for val in host_slice.iter_mut() {
                *val *= embed_mult;
            }
        }
        scratch
            .h_batch_buf
            .write(host_slice)
            .map_err(|e| map_compute_error(model, &e))?;
        if scratch.h_tokens.len() > 1 {
            for (t, h_tok) in scratch.h_tokens.iter().take(m_len).enumerate() {
                if let Some(slice) = host_slice.get(t * hidden_dim..(t + 1) * hidden_dim) {
                    h_tok
                        .write(slice)
                        .map_err(|e| map_compute_error(model, &e))?;
                }
            }
        }
    }
    Ok(())
}

type RouterBindings<'a> = Option<(&'a dyn gpu_compute::Binding, &'a dyn gpu_compute::Binding)>;
type TokenBindings<'a> = (
    &'a dyn gpu_compute::Binding,
    &'a dyn gpu_compute::Binding,
    RouterBindings<'a>,
);

fn record_single_token_attention_step(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    (idx, t): (LayerIdx, usize),
    (is_moe_layer, is_streaming_moe): (bool, bool),
) -> flm_common::Result<()> {
    let model = env.model;
    let gpu = env.gpu;
    let hidden_bytes = env.hidden_bytes;
    let layer_idx = idx.get();
    let (h_tok_slice, m_in_tok_slice, idx_tok_slice, w_tok_slice);
    let (h_tok, m_in_tok, router_out): TokenBindings<'_> = if scratch.h_tokens.len() > 1 {
        let (Some(h), Some(m), idx_opt, w_opt) = (
            scratch.h_tokens.get(t),
            scratch.m_in_tokens.get(t),
            scratch.indices_tokens.get(t),
            scratch.weights_tokens.get(t),
        ) else {
            return Ok(());
        };
        let router = if is_moe_layer && let (Some(i), Some(w)) = (idx_opt, w_opt) {
            let i_bind: &dyn gpu_compute::Binding = i;
            let w_bind: &dyn gpu_compute::Binding = w;
            Some((i_bind, w_bind))
        } else {
            None
        };
        (h, m, router)
    } else {
        h_tok_slice = scratch
            .token_h_binding(t, model.config.hidden_size)
            .map_err(|e| map_compute_error(model, &e))?;
        m_in_tok_slice = scratch
            .token_m_in_binding(t, model.config.hidden_size)
            .map_err(|e| map_compute_error(model, &e))?;
        let router = if is_moe_layer {
            idx_tok_slice = scratch
                .token_indices_binding(t, model.config.num_experts_per_tok)
                .map_err(|e| map_compute_error(model, &e))?;
            w_tok_slice = scratch
                .token_weights_binding(t, model.config.num_experts_per_tok)
                .map_err(|e| map_compute_error(model, &e))?;
            let i_bind: &dyn gpu_compute::Binding = &idx_tok_slice;
            let w_bind: &dyn gpu_compute::Binding = &w_tok_slice;
            Some((i_bind, w_bind))
        } else {
            None
        };
        (&h_tok_slice, &m_in_tok_slice, router)
    };
    let mut params_t = forward_params(gpu, &state.model_state, model.hidden_clip, None, None);
    params_t.h_buf = h_tok;
    model.record_layer_attention_and_post_norm(cmd, &params_t, idx, m_in_tok, router_out)?;
    if scratch.m_in_tokens.len() > 1 && !is_streaming_moe {
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.copy_buffer_offsets(
            m_in_tok,
            0,
            &scratch.m_in_batch_buf,
            (t as u64) * hidden_bytes,
            hidden_bytes,
        )
        .map_err(|e| map_compute_error(model, &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;
    }
    advance_layer_cache(state, layer_idx);
    Ok(())
}

fn record_batched_chunk_attention_group(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    is_moe_layer: bool,
    is_streaming_moe: bool,
) -> flm_common::Result<()> {
    let model = env.model;
    let gpu = env.gpu;
    let hidden_bytes = env.hidden_bytes;
    let m_len = env.m_len;
    let layer_idx = idx.get();
    let attn_plan = model.resolve_layer_attention_plan(&gpu.kernels, idx, m_len)?;
    record_gpu_prefill_trace_event(GpuPrefillTraceEvent::MatmulPlanSelected {
        chunk_len: m_len,
        plan: attn_plan,
    });
    increment_prefill_attention_dispatch_groups(1);
    if super::gpu_batched_kda::try_record_batched_kda_attention(cmd, env, state, scratch, idx)?
        || super::gpu_batched_gqa::try_record_batched_gqa_attention(cmd, env, state, scratch, idx)?
        || super::gpu_batched_mla::try_record_batched_mla_attention(cmd, env, state, scratch, idx)?
    {
        return Ok(());
    }
    if super::gpu_batched_kda::try_execute_chunk_kda_batch_gpu(
        cmd, env, state, scratch, idx, attn_plan,
    )? {
        return Ok(());
    }
    Model::with_attention_batch_m(m_len, || -> flm_common::Result<()> {
        for t in 0..m_len {
            let (h_tok_slice, m_in_tok_slice, idx_tok_slice, w_tok_slice);
            let (h_tok, m_in_tok, router_out): TokenBindings<'_> = if scratch.h_tokens.len() > 1 {
                let (Some(h), Some(m), idx_opt, w_opt) = (
                    scratch.h_tokens.get(t),
                    scratch.m_in_tokens.get(t),
                    scratch.indices_tokens.get(t),
                    scratch.weights_tokens.get(t),
                ) else {
                    continue;
                };
                let router = if is_moe_layer && let (Some(i), Some(w)) = (idx_opt, w_opt) {
                    let i_bind: &dyn gpu_compute::Binding = i;
                    let w_bind: &dyn gpu_compute::Binding = w;
                    Some((i_bind, w_bind))
                } else {
                    None
                };
                (h, m, router)
            } else {
                h_tok_slice = scratch
                    .token_h_binding(t, model.config.hidden_size)
                    .map_err(|e| map_compute_error(model, &e))?;
                m_in_tok_slice = scratch
                    .token_m_in_binding(t, model.config.hidden_size)
                    .map_err(|e| map_compute_error(model, &e))?;
                let router = if is_moe_layer {
                    idx_tok_slice = scratch
                        .token_indices_binding(t, model.config.num_experts_per_tok)
                        .map_err(|e| map_compute_error(model, &e))?;
                    w_tok_slice = scratch
                        .token_weights_binding(t, model.config.num_experts_per_tok)
                        .map_err(|e| map_compute_error(model, &e))?;
                    let i_bind: &dyn gpu_compute::Binding = &idx_tok_slice;
                    let w_bind: &dyn gpu_compute::Binding = &w_tok_slice;
                    Some((i_bind, w_bind))
                } else {
                    None
                };
                (&h_tok_slice, &m_in_tok_slice, router)
            };
            let mut params_t =
                forward_params(gpu, &state.model_state, model.hidden_clip, None, None);
            params_t.h_buf = h_tok;
            model
                .record_layer_attention_and_post_norm(cmd, &params_t, idx, m_in_tok, router_out)?;
            advance_layer_cache(state, layer_idx);
            if m_len > MAX_UNFLUSHED_CHUNK_TOKENS
                && (t + 1).is_multiple_of(MAX_UNFLUSHED_CHUNK_TOKENS)
                && t + 1 < m_len
            {
                flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
            }
        }
        if scratch.m_in_tokens.len() > 1 && !is_streaming_moe {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
            for (t, m_in_tok) in scratch.m_in_tokens.iter().take(m_len).enumerate() {
                cmd.copy_buffer_offsets(
                    m_in_tok,
                    0,
                    &scratch.m_in_batch_buf,
                    (t as u64) * hidden_bytes,
                    hidden_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| map_compute_error(model, &e))?;
        }
        Ok(())
    })
}

pub(super) fn record_chunk_layer_attention(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
    is_moe_layer: bool,
    is_streaming_moe: bool,
) -> flm_common::Result<()> {
    let model = env.model;
    let m_len = env.m_len;
    match get_prefill_attention_mode() {
        PrefillAttentionMode::BatchedAttention => record_batched_chunk_attention_group(
            cmd,
            env,
            state,
            scratch,
            idx,
            is_moe_layer,
            is_streaming_moe,
        ),
        PrefillAttentionMode::PerTokenReference => {
            Model::with_attention_batch_m(1, || -> flm_common::Result<()> {
                for t in 0..m_len {
                    let attn_plan = model.resolve_layer_attention_plan(&env.gpu.kernels, idx, 1)?;
                    record_gpu_prefill_trace_event(GpuPrefillTraceEvent::MatmulPlanSelected {
                        chunk_len: 1,
                        plan: attn_plan,
                    });
                    increment_prefill_attention_dispatch_groups(1);
                    record_single_token_attention_step(
                        cmd,
                        env,
                        state,
                        scratch,
                        (idx, t),
                        (is_moe_layer, is_streaming_moe),
                    )?;
                    flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
                }
                Ok(())
            })
        }
    }
}

/// Maximum number of tokens recorded into an un-flushed GPU command buffer slice (`L153.C.4`).
pub const MAX_UNFLUSHED_CHUNK_TOKENS: usize = 256;

/// Poll mid-chunk cancellation guard (`L153.C.4`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if cancellation was requested while mid-chunk polling is active.
pub fn poll_mid_chunk_cancel() -> flm_common::Result<()> {
    if super::chunked::ActivePrefillCancelGuard::is_cancelled() {
        return Err(flm_common::Error::Compute(
            "chunked prefill cancelled mid-chunk between layer groups".to_owned(),
        ));
    }
    Ok(())
}

/// Flush recorded command buffer slice and poll for cancellation (`L153.C.4`).
///
/// # Errors
/// Returns [`flm_common::Error`] if command stream submission, wait, reset, or cancellation fails.
pub fn flush_chunk_cmd_slice_and_poll_cancel(
    cmd: &mut CommandStream,
    model: &Model,
) -> flm_common::Result<()> {
    crate::inc_prefill_host_syncs();
    cmd.submit_async()
        .map_err(|e| map_compute_error(model, &e))?;
    cmd.wait().map_err(|e| map_compute_error(model, &e))?;
    cmd.reset().map_err(|e| map_compute_error(model, &e))?;
    poll_mid_chunk_cancel()?;
    Ok(())
}

pub(super) fn record_chunk_layer_mlp(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &mut GpuPrefillScratch,
    idx: LayerIdx,
    is_layer_fully_resident: bool,
    is_streaming_moe: bool,
) -> flm_common::Result<()> {
    let model = env.model;
    let gpu = env.gpu;
    let layer_idx = idx.get();
    let layer = model
        .layers
        .get(layer_idx)
        .ok_or_else(|| flm_common::Error::Config(format!("layer {layer_idx} out of bounds")))?;
    let layer_weights = gpu.weights.layer(idx)?;
    match (&layer.mlp, &layer_weights.mlp) {
        (MlpModule::Dense(dense), MlpWeights::Dense(dense_weights)) => {
            execute_dense_mlp_tiles(cmd, env, state, scratch, idx, dense, dense_weights)?;
        }
        (MlpModule::Moe(moe), MlpWeights::Moe(moe_weights)) => {
            if is_layer_fully_resident {
                execute_fully_resident_moe_tokens(cmd, env, state, scratch, idx, moe)?;
            } else if !is_streaming_moe {
                execute_non_streaming_moe_tiles(cmd, env, state, scratch, idx, moe, moe_weights)?;
            } else {
                execute_streaming_moe_waves(cmd, env, state, scratch, idx, moe, moe_weights)?;
            }
        }
        _ => {
            return Err(flm_common::Error::Config(format!(
                "layer {layer_idx}: MLP module and device weights disagree"
            )));
        }
    }
    Ok(())
}

fn resolve_range_quant_group_size(
    model: &Model,
    layer_range: &std::ops::Range<usize>,
) -> flm_common::Result<u32> {
    let raw_gs = if model.lm_head.group_size > 0 {
        model.lm_head.group_size
    } else {
        match model
            .layers
            .get(layer_range.clone())
            .into_iter()
            .flatten()
            .find_map(|layer| {
                let gs = match &layer.mlp {
                    MlpModule::Dense(d) => d.gate_proj.group_size,
                    MlpModule::Moe(m) => m.shared_gate_proj.group_size,
                };
                (gs > 0).then_some(gs)
            }) {
            Some(gs) => gs,
            None => flm_model::constants::QUANT_GROUP_SIZE,
        }
    };
    u32::try_from(raw_gs).map_err(|err| {
        flm_common::Error::Config(format!(
            "batched layer-range quant group_size ({raw_gs}) overflows u32: {err}"
        ))
    })
}

/// Executes `[layer_range.start, layer_range.end)` over `batch_tokens` hidden rows using the
/// existing batched GPU attention (`KDA` / `GQA` / `MLA`) and MLP (`Dense` / resident `MoE`)
/// recorders (`mmq_kquant` / `mmq_4bit_packed` / `gemm_4bit_tiled`, `L206`).
///
/// `state.model_state.layers[layer_range]` must hold the device-resident `LayerState`s for the
/// requested range. Returns `Ok(false)` without mutating `hidden_inout` or `state` when
/// storage-offset alignment forces per-token scratch buffers (`scratch.h_tokens.len() > 1`).
///
/// # Errors
/// Returns [`flm_common::Error`] on shape mismatch, kernel compilation failure, or GPU command
/// recording / submission / readback failure.
pub(crate) fn execute_batched_layer_range_gpu(
    model: &Model,
    gpu: &std::sync::Arc<crate::GpuDecodeState>,
    state: &mut SessionState,
    scratch: &mut GpuPrefillScratch,
    layer_range: std::ops::Range<usize>,
    hidden_inout: &mut [f32],
    batch_tokens: usize,
) -> flm_common::Result<bool> {
    if layer_range.is_empty() || batch_tokens == 0 {
        return Ok(true);
    }
    if scratch.h_tokens.len() > 1 || scratch.max_chunk_m == 0 {
        return Ok(false);
    }
    let hidden_dim = model.config.hidden_size;
    let expected_elems = batch_tokens.saturating_mul(hidden_dim);
    if hidden_inout.len() != expected_elems {
        return Err(flm_common::Error::InvalidShape(format!(
            "execute_batched_layer_range_gpu hidden len {} != batch_tokens ({batch_tokens}) * hidden_size ({hidden_dim})",
            hidden_inout.len()
        )));
    }
    let hidden_u32 = u32::try_from(hidden_dim)
        .map_err(|e| flm_common::Error::InvalidShape(format!("hidden_size overflow: {e}")))?;
    let hidden_bytes = (hidden_dim.saturating_mul(BYTES_PER_F32)) as u64;
    let quant_group_size_u32 = resolve_range_quant_group_size(model, &layer_range)?;
    let tile_m_u32 = u32::try_from(super::SMALL_M_MAX_BATCH).map_err(|e| {
        flm_common::Error::Config(format!(
            "SMALL_M_MAX_BATCH ({}) overflows u32: {e}",
            super::SMALL_M_MAX_BATCH
        ))
    })?;
    let qmm_small_m_kernel = gpu
        .kernels
        .qmm_small_m_packed_variant(tile_m_u32, quant_group_size_u32)?;
    let gather_qmm_small_m_kernel = gpu
        .kernels
        .gather_qmm_small_m_packed_variant(tile_m_u32, quant_group_size_u32)?;
    let gather_qmm_small_m_slot_pool_kernel = if let Some(cached) =
        scratch.gather_qmm_small_m_slot_pool_kernel.as_ref()
    {
        std::sync::Arc::clone(cached)
    } else {
        let compiled = super::gpu_batched_mlp::compile_gather_qmm_small_m_slot_pool_packed_kernel(
            &model.context,
            tile_m_u32,
            quant_group_size_u32,
        )?;
        scratch.gather_qmm_small_m_slot_pool_kernel = Some(std::sync::Arc::clone(&compiled));
        compiled
    };

    let max_unflushed_attn_ops = super::gpu_batched_gqa::max_unflushed_attn_elem_ops();
    let mut cmd = CommandStream::new(std::sync::Arc::clone(&model.context));
    let mut offset = 0usize;
    while offset < batch_tokens {
        let chunk_m = (batch_tokens - offset).min(scratch.max_chunk_m);
        let elem_start = offset.saturating_mul(hidden_dim);
        let elem_end = elem_start.saturating_add(chunk_m.saturating_mul(hidden_dim));
        let chunk_hidden = hidden_inout.get_mut(elem_start..elem_end).ok_or_else(|| {
            flm_common::Error::InvalidShape(format!(
                "batched layer-range slice {elem_start}..{elem_end} out of bounds for len {expected_elems}"
            ))
        })?;
        scratch
            .h_batch_buf
            .write_at(0, chunk_hidden)
            .map_err(|e| map_compute_error(model, &e))?;
        cmd.reset().map_err(|e| map_compute_error(model, &e))?;
        let gtt_max_layers = crate::state::resolve_discrete_gtt_max_layers_per_submit(
            model,
            &gpu.weights,
            state.slot_pool(),
            chunk_m,
        );
        let env = GpuChunkExecEnv {
            model,
            gpu,
            qmm_small_m_kernel: qmm_small_m_kernel.as_ref(),
            gather_qmm_small_m_kernel: gather_qmm_small_m_kernel.as_ref(),
            gather_qmm_small_m_slot_pool_kernel: gather_qmm_small_m_slot_pool_kernel.as_ref(),
            regime: super::ChunkedPrefill::classify_regime(chunk_m),
            m_len: chunk_m,
            hidden_u32,
            hidden_bytes,
            cached_layer_plans: None,
            chunk_positions: super::gpu_batched_mlp::PrefillChunkPositions::Linear,
        };
        let mut unflushed_attn_ops = 0u64;
        let mut unflushed_gtt_layers = 0usize;
        for layer_idx in layer_range.clone() {
            poll_mid_chunk_cancel()?;
            let idx = LayerIdx::new(layer_idx);
            let layer_attn_ops = super::gpu_batched_gqa::estimate_layer_attention_elem_ops(
                model, layer_idx, state.step, chunk_m,
            );
            if unflushed_attn_ops > 0
                && unflushed_attn_ops.saturating_add(layer_attn_ops.min(max_unflushed_attn_ops))
                    > max_unflushed_attn_ops
            {
                flush_chunk_cmd_slice_and_poll_cancel(&mut cmd, model)?;
                unflushed_attn_ops = 0;
                unflushed_gtt_layers = 0;
            }
            let is_moe_layer = model
                .layers
                .get(layer_idx)
                .is_some_and(|l| matches!(l.mlp, MlpModule::Moe(_)));
            record_chunk_layer_attention(&mut cmd, &env, state, scratch, idx, is_moe_layer, false)?;
            record_chunk_layer_mlp(&mut cmd, &env, state, scratch, idx, is_moe_layer, false)?;
            unflushed_gtt_layers = unflushed_gtt_layers.saturating_add(1);
            unflushed_attn_ops = unflushed_attn_ops.saturating_add(layer_attn_ops);
            let hit_gtt_cap = gtt_max_layers.is_some_and(|cap| unflushed_gtt_layers >= cap);
            if (unflushed_attn_ops >= max_unflushed_attn_ops || hit_gtt_cap)
                && layer_idx.saturating_add(1) < layer_range.end
            {
                flush_chunk_cmd_slice_and_poll_cancel(&mut cmd, model)?;
                unflushed_attn_ops = 0;
                unflushed_gtt_layers = 0;
            }
        }
        cmd.submit_and_wait()
            .map_err(|e| map_compute_error(model, &e))?;
        if let Some(ref mla_batch) = scratch.mla_batch {
            mla_batch.clear_retired_expanded_kv();
        }
        if model.hidden_clip.is_some() {
            gpu.clip_counter_buf
                .write(&[0u32])
                .map_err(|e| map_compute_error(model, &e))?;
        }
        scratch
            .h_batch_buf
            .read_into(chunk_hidden)
            .map_err(|e| map_compute_error(model, &e))?;
        state.step = state.step.saturating_add(chunk_m);
        offset = offset.saturating_add(chunk_m);
    }
    Ok(true)
}

pub use super::gpu_batched_tail::*;
