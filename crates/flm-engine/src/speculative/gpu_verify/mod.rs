//! Single-submission batched GPU speculative verification (`M = k + 1`) with persistent
//! per-session `GpuBatchVerifyBuffers` (`L172.C.2`, `L180.E`).

mod linear;
mod snapshots;

use std::sync::Arc;

use flm_common::{LayerIdx, Result};
use flm_model::{
    MlpModule,
    model::{
        LayerState, Model,
        graph_weights::{DenseWeights, MlpWeights},
    },
    modules::DenseMlp,
};
use flm_ops::kernels::{
    elementwise::{ElementwiseParams, SWIGLU_MODE_GEGLU_MUL, SWIGLU_MODE_SILU_MUL, SwigluParams},
    embed_gather::{EMBED_GATHER_WORKGROUP_SIZE, EmbedGatherParams},
};
use gpu_compute::{CommandStream, ComputeKernel, Dispatch, Stage, TypedBuffer};
pub(crate) use linear::{BatchedLinearBuffers, BatchedLinearCtx, dispatch_batched_linear_rows};
pub use linear::{affine4_qmm_small_m_group_size, can_single_submit_linear};
use linear::{can_batch_dense_mlp_rows, usize_to_u32};
pub use snapshots::{ActiveGpuSpecSnapshotGuard, GpuSpeculativeRoundSnapshots};
use snapshots::{
    BYTES_PER_F32, KdaLayerDeviceSnapshot, allocate_kda_snapshot_set,
    record_kda_layer_snapshot_copy,
};

use crate::{
    control_vector::active_control_vectors,
    decode::{
        ContextShiftTrigger,
        helpers::{
            decode_uses_gpu_embed_gather, forward_params, map_compute_error,
            try_ensure_streaming_resources,
        },
        replay::record_submissions_for_step,
        shift_context_at_position_limit,
    },
    gpu_decode_state::GpuDecodeState,
    prefill::SMALL_M_MAX_BATCH,
    state::SessionState,
};

const CLIP_COUNTER_ZERO: u32 = 0;
const SINGLE_SUBMISSION_COUNT: usize = 1;
const MIN_SMALL_M_ROWS: usize = 2;
const NO_POSITIONS_FLAG: u32 = 0;
const SOFTCAP_MIN_POSITIVE: f32 = 0.0;

const ERR_START_POS_MISMATCH: &str =
    "forward_batch_all_logits_gpu start_pos does not match state.step";
const ERR_EMPTY_VERIFY_TOKENS: &str =
    "forward_batch_all_logits_gpu requires at least one draft token";
const ERR_LOGITS_LEN_MISMATCH: &str =
    "forward_batch_all_logits_gpu output slice length does not match tokens * vocab_size";
const ERR_TOKEN_OOB: &str = "Speculative draft token ID exceeds embedding table bounds";
const ERR_U32_OVERFLOW: &str = "Speculative batch dimension overflowed u32";
const ERR_SLICE_OOB: &str = "Speculative batch slice out of bounds";

static GPU_SPECULATIVE_VERIFY_SCRATCH_ALLOCATIONS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Total number of `GpuBatchVerifyBuffers` arena allocations executed (`L180.E`).
#[must_use]
pub fn gpu_speculative_verify_scratch_allocations_total() -> u64 {
    GPU_SPECULATIVE_VERIFY_SCRATCH_ALLOCATIONS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`gpu_speculative_verify_scratch_allocations_total`] to zero (`L180.E`).
pub fn reset_gpu_speculative_verify_scratch_allocations_total() {
    GPU_SPECULATIVE_VERIFY_SCRATCH_ALLOCATIONS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Extension trait on [`Model`] for single-submission GPU speculative verification (`L172.C.2`).
pub trait ModelGpuSpeculativeExt {
    /// Evaluate `verify_tokens` at `start_pos` in one GPU submission and return all logit rows.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if dimensions are invalid or GPU execution fails.
    fn forward_batch_all_logits_gpu(
        &self,
        verify_tokens: &[u32],
        start_pos: usize,
        state: &mut SessionState,
    ) -> Result<(Vec<f32>, ActiveGpuSpecSnapshotGuard)>;
}

impl ModelGpuSpeculativeExt for Model {
    fn forward_batch_all_logits_gpu(
        &self,
        verify_tokens: &[u32],
        start_pos: usize,
        state: &mut SessionState,
    ) -> Result<(Vec<f32>, ActiveGpuSpecSnapshotGuard)> {
        if verify_tokens.is_empty() {
            return Err(flm_common::Error::InvalidShape(
                ERR_EMPTY_VERIFY_TOKENS.to_owned(),
            ));
        }
        let vocab_size = self.config.vocab_size;
        let mut batch_logits = vec![0.0_f32; verify_tokens.len().saturating_mul(vocab_size)];
        let snapshots = forward_batch_all_logits_gpu_into(
            self,
            verify_tokens,
            start_pos,
            state,
            &mut batch_logits,
        )?;
        let guard = ActiveGpuSpecSnapshotGuard::install(snapshots);
        Ok((batch_logits, guard))
    }
}

struct RoundSnapshotState {
    base_pos: usize,
    base_h: Option<Arc<TypedBuffer<f32>>>,
    step_h: Vec<Arc<TypedBuffer<f32>>>,
    base_last_hidden: Vec<f32>,
    base_kda: Arc<[KdaLayerDeviceSnapshot]>,
    step_kda: Vec<Arc<[KdaLayerDeviceSnapshot]>>,
    base_prev_topk: Vec<Option<Vec<usize>>>,
    base_prev_prev_topk: Vec<Option<Vec<usize>>>,
}

#[derive(Debug)]
pub(crate) struct GpuBatchVerifyBuffers {
    cap_m: usize,
    hidden_dim: usize,
    vocab_size: usize,
    num_layers: usize,
    base_h_buf: Arc<TypedBuffer<f32>>,
    base_kda_pool: Arc<[KdaLayerDeviceSnapshot]>,
    step_kda_pool: Vec<Arc<[KdaLayerDeviceSnapshot]>>,
    tokens_buf: TypedBuffer<u32>,
    h_batch_buf: TypedBuffer<f32>,
    m_in_batch_buf: TypedBuffer<f32>,
    normed_batch_buf: TypedBuffer<f32>,
    batch_logits_buf: TypedBuffer<f32>,
    h_tok_bufs: Vec<Arc<TypedBuffer<f32>>>,
    m_in_tok_bufs: Vec<TypedBuffer<f32>>,
    idx_tok_bufs: Vec<Vec<TypedBuffer<u32>>>,
    w_tok_bufs: Vec<Vec<TypedBuffer<f32>>>,
    dense_gate_buf: TypedBuffer<f32>,
    dense_up_buf: TypedBuffer<f32>,
    dense_act_buf: TypedBuffer<f32>,
    dense_out_buf: TypedBuffer<f32>,
    tile_in_buf: TypedBuffer<f32>,
    tile_logits_buf: TypedBuffer<f32>,
    head_lora_mid_buf: Option<TypedBuffer<f32>>,
}

impl GpuBatchVerifyBuffers {
    fn allocate(model: &Model, state: &SessionState, cap_m: usize) -> Result<Self> {
        let ctx = model.context.as_ref();
        let hidden = model.config.hidden_size.max(1);
        let vocab = model.config.vocab_size.max(1);
        let top_k = model.config.num_experts_per_tok.max(1);
        let max_dense_inter = model
            .layers
            .iter()
            .filter_map(|l| match &l.mlp {
                MlpModule::Dense(d) => Some(d.intermediate_size),
                MlpModule::Moe(_) => None,
            })
            .fold(1usize, usize::max);

        let alloc_floats = |len: usize| {
            TypedBuffer::<f32>::storage(ctx, len.max(1)).map_err(|e| map_compute_error(model, &e))
        };
        let alloc_words = |len: usize| {
            TypedBuffer::<u32>::storage(ctx, len.max(1)).map_err(|e| map_compute_error(model, &e))
        };

        let base_h_buf = Arc::new(alloc_floats(hidden)?);
        let base_kda_pool: Arc<[KdaLayerDeviceSnapshot]> =
            Arc::from(allocate_kda_snapshot_set(model, state)?);
        let mut step_kda_pool = Vec::with_capacity(cap_m);
        let mut h_tok_bufs = Vec::with_capacity(cap_m);
        let mut m_in_tok_bufs = Vec::with_capacity(cap_m);
        for _ in 0..cap_m {
            let step_snaps: Arc<[KdaLayerDeviceSnapshot]> =
                Arc::from(allocate_kda_snapshot_set(model, state)?);
            step_kda_pool.push(step_snaps);
            h_tok_bufs.push(Arc::new(alloc_floats(hidden)?));
            m_in_tok_bufs.push(alloc_floats(hidden)?);
        }
        let mut idx_tok_bufs = Vec::with_capacity(model.layers.len());
        let mut w_tok_bufs = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            if matches!(layer.mlp, MlpModule::Moe(_)) {
                let mut l_idx = Vec::with_capacity(cap_m);
                let mut l_w = Vec::with_capacity(cap_m);
                for _ in 0..cap_m {
                    l_idx.push(alloc_words(top_k)?);
                    l_w.push(alloc_floats(top_k)?);
                }
                idx_tok_bufs.push(l_idx);
                w_tok_bufs.push(l_w);
            } else {
                idx_tok_bufs.push(Vec::new());
                w_tok_bufs.push(Vec::new());
            }
        }

        let tile_cap = cap_m.clamp(1, SMALL_M_MAX_BATCH);
        let head_lora_mid_buf = model
            .lm_head_lora
            .as_ref()
            .map(|lora| alloc_floats(cap_m.saturating_mul(lora.rank.max(1))))
            .transpose()?;
        GPU_SPECULATIVE_VERIFY_SCRATCH_ALLOCATIONS_TOTAL
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            cap_m,
            hidden_dim: hidden,
            vocab_size: vocab,
            num_layers: model.layers.len(),
            base_h_buf,
            base_kda_pool,
            step_kda_pool,
            tokens_buf: alloc_words(cap_m)?,
            h_batch_buf: alloc_floats(cap_m * hidden)?,
            m_in_batch_buf: alloc_floats(cap_m * hidden)?,
            normed_batch_buf: alloc_floats(cap_m * hidden)?,
            batch_logits_buf: alloc_floats(cap_m * vocab)?,
            h_tok_bufs,
            m_in_tok_bufs,
            idx_tok_bufs,
            w_tok_bufs,
            dense_gate_buf: alloc_floats(cap_m * max_dense_inter)?,
            dense_up_buf: alloc_floats(cap_m * max_dense_inter)?,
            dense_act_buf: alloc_floats(cap_m * max_dense_inter)?,
            dense_out_buf: alloc_floats(cap_m * hidden)?,
            tile_in_buf: alloc_floats(tile_cap * hidden)?,
            tile_logits_buf: alloc_floats(tile_cap * vocab)?,
            head_lora_mid_buf,
        })
    }
}

fn dispatch_linear_elementwise(
    cmd: &mut CommandStream,
    model: &Model,
    kernel: &dyn ComputeKernel,
    elements: usize,
    bindings: &[&dyn gpu_compute::Binding],
    push: &[u8],
) -> Result<()> {
    let [wg_x, _, _] = kernel.workgroup_size();
    let elems_u32 = usize_to_u32(elements)?;
    cmd.dispatch_with(
        kernel,
        Dispatch::linear(elems_u32.div_ceil(wg_x.max(1))),
        bindings,
        push,
    )
    .map_err(|e| map_compute_error(model, &e))
}

fn record_batched_dense_layer_mlp(
    cmd: &mut CommandStream,
    lctx: &BatchedLinearCtx<'_>,
    (dense, dw): (&DenseMlp, &DenseWeights),
    bufs: &GpuBatchVerifyBuffers,
    m_len: usize,
) -> Result<()> {
    let (model, gpu) = (lctx.model, lctx.gpu);
    let total_inter = m_len * dense.intermediate_size;
    let total_hidden = m_len * dense.hidden_size;
    for (meta, w, dst) in [
        (&dense.gate_proj, &dw.gate, &bufs.dense_gate_buf),
        (&dense.up_proj, &dw.up, &bufs.dense_up_buf),
    ] {
        dispatch_batched_linear_rows(
            cmd,
            lctx,
            meta,
            w,
            &BatchedLinearBuffers {
                in_batch: &bufs.m_in_batch_buf,
                out_batch: dst,
                tile_in: &bufs.tile_in_buf,
                tile_out: &bufs.dense_act_buf,
            },
            m_len,
        )?;
    }
    let act_params = SwigluParams {
        num_elements: usize_to_u32(total_inter)?,
        mode: if dense.use_geglu {
            SWIGLU_MODE_GEGLU_MUL
        } else {
            SWIGLU_MODE_SILU_MUL
        },
    };
    dispatch_linear_elementwise(
        cmd,
        model,
        gpu.kernels.swiglu.as_ref(),
        total_inter,
        &[
            &bufs.dense_gate_buf,
            &bufs.dense_up_buf,
            &bufs.dense_act_buf,
        ],
        bytemuck::bytes_of(&act_params),
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    dispatch_batched_linear_rows(
        cmd,
        lctx,
        &dense.down_proj,
        &dw.down,
        &BatchedLinearBuffers {
            in_batch: &bufs.dense_act_buf,
            out_batch: &bufs.dense_out_buf,
            tile_in: &bufs.dense_gate_buf,
            tile_out: &bufs.tile_in_buf,
        },
        m_len,
    )?;
    if let Some(res_mult) = model.residual_multiplier() {
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        flm_ops::kernels::elementwise::record_scale_inplace_f32(
            cmd,
            &bufs.dense_out_buf,
            total_hidden,
            res_mult,
        )?;
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
    }
    let add_params = ElementwiseParams {
        num_elements: usize_to_u32(total_hidden)?,
        alpha: 0.0,
    };
    dispatch_linear_elementwise(
        cmd,
        model,
        gpu.kernels.add.as_ref(),
        total_hidden,
        &[&bufs.dense_out_buf, &bufs.h_batch_buf],
        bytemuck::bytes_of(&add_params),
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    if let Some(clip) = model.hidden_clip {
        let clip_params = ElementwiseParams {
            num_elements: usize_to_u32(total_hidden)?,
            alpha: clip,
        };
        dispatch_linear_elementwise(
            cmd,
            model,
            gpu.kernels.clip_nan_guard_inplace.as_ref(),
            total_hidden,
            &[&bufs.h_batch_buf, &gpu.clip_counter_buf],
            bytemuck::bytes_of(&clip_params),
        )?;
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}

fn record_verify_embed_gather(
    cmd: &mut CommandStream,
    model: &Model,
    gpu: &GpuDecodeState,
    bufs: &GpuBatchVerifyBuffers,
    verify_tokens: &[u32],
) -> Result<()> {
    let m_len = verify_tokens.len();
    let hidden_dim = model.config.hidden_size;
    let hidden_bytes = (hidden_dim as u64) * BYTES_PER_F32;
    if decode_uses_gpu_embed_gather(model, gpu)
        && let Some(embed_weights) = gpu.weights.word_embeddings()
    {
        bufs.tokens_buf
            .write(verify_tokens)
            .map_err(|e| map_compute_error(model, &e))?;
        let m_u32 = usize_to_u32(m_len)?;
        let hidden_u32 = usize_to_u32(hidden_dim)?;
        let embed_params = EmbedGatherParams {
            num_tokens: m_u32,
            hidden_dim: hidden_u32,
            has_positions: NO_POSITIONS_FLAG,
            vocab_size: usize_to_u32(model.config.vocab_size)?,
        };
        let grid = Dispatch::xy(hidden_u32.div_ceil(EMBED_GATHER_WORKGROUP_SIZE), m_u32);
        match &embed_weights.scale_bias {
            flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                let kernel = gpu.kernels.embed_gather_4bit_packed_kernel()?;
                cmd.dispatch_with(
                    kernel,
                    grid,
                    &[
                        &bufs.tokens_buf,
                        &bufs.tokens_buf,
                        embed_weights.w_q.as_ref(),
                        packed_sb.as_ref(),
                        &bufs.h_batch_buf,
                    ],
                    bytemuck::bytes_of(&embed_params),
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 {
                scales,
                biases,
            } => {
                cmd.dispatch_with(
                    gpu.kernels.embed_gather_4bit.as_ref(),
                    grid,
                    &[
                        &bufs.tokens_buf,
                        &bufs.tokens_buf,
                        embed_weights.w_q.as_ref(),
                        scales,
                        biases,
                        &bufs.h_batch_buf,
                    ],
                    bytemuck::bytes_of(&embed_params),
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                return Err(flm_common::Error::Config(
                    "speculative GPU verify embed_gather does not support MXFP4 scale buffers"
                        .to_owned(),
                ));
            }
        }
        if let Some(embed_mult) = model.embedding_multiplier() {
            cmd.barrier_compute()
                .map_err(|e| map_compute_error(model, &e))?;
            flm_ops::kernels::elementwise::record_scale_inplace_f32(
                cmd,
                &bufs.h_batch_buf,
                m_len * hidden_dim,
                embed_mult,
            )?;
        }
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        for (t, h_tok) in bufs.h_tok_bufs.iter().take(m_len).enumerate() {
            cmd.copy_buffer_offsets(
                &bufs.h_batch_buf,
                (t as u64) * hidden_bytes,
                h_tok.as_ref(),
                0,
                hidden_bytes,
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))
    } else {
        let mut host_embed = vec![0.0_f32; m_len * hidden_dim];
        model
            .word_embeddings
            .embed_gather(verify_tokens, None, &mut host_embed)?;
        if let Some(embed_mult) = model.embedding_multiplier() {
            for val in &mut host_embed {
                *val *= embed_mult;
            }
        }
        bufs.h_batch_buf
            .write(&host_embed)
            .map_err(|e| map_compute_error(model, &e))?;
        for (t, h_tok) in bufs.h_tok_bufs.iter().take(m_len).enumerate() {
            let row = host_embed
                .get(t * hidden_dim..(t + 1) * hidden_dim)
                .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
            h_tok.write(row).map_err(|e| map_compute_error(model, &e))?;
        }
        Ok(())
    }
}

fn record_verify_layer_step(
    cmd: &mut CommandStream,
    lctx: &BatchedLinearCtx<'_>,
    state: &mut SessionState,
    bufs: &GpuBatchVerifyBuffers,
    (layer_idx, m_len): (usize, usize),
    step_kda: &[Arc<[KdaLayerDeviceSnapshot]>],
) -> Result<()> {
    let (model, gpu) = (lctx.model, lctx.gpu);
    let Some(layer) = model.layers.get(layer_idx) else {
        return Ok(());
    };
    if !layer.is_active() {
        return Ok(());
    }
    let idx = LayerIdx::new(layer_idx);
    let is_moe = matches!(layer.mlp, MlpModule::Moe(_));
    let hidden_bytes = (model.config.hidden_size as u64) * BYTES_PER_F32;

    for t in 0..m_len {
        let h_tok = bufs
            .h_tok_bufs
            .get(t)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let m_in_tok = bufs
            .m_in_tok_bufs
            .get(t)
            .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
        let router_out = if is_moe {
            let i_buf = bufs
                .idx_tok_bufs
                .get(layer_idx)
                .and_then(|v| v.get(t))
                .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
            let w_buf = bufs
                .w_tok_bufs
                .get(layer_idx)
                .and_then(|v| v.get(t))
                .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
            let i_bind: &dyn gpu_compute::Binding = i_buf;
            let w_bind: &dyn gpu_compute::Binding = w_buf;
            Some((i_bind, w_bind))
        } else {
            None
        };
        let mut params_t = forward_params(gpu, &state.model_state, model.hidden_clip, None, None);
        params_t.h_buf = h_tok.as_ref();
        model.record_layer_attention_and_post_norm(cmd, &params_t, idx, m_in_tok, router_out)?;
        if let Some(ls) = state.model_state.layers.get_mut(layer_idx) {
            match ls {
                LayerState::Mla(cache) => cache.advance(),
                LayerState::Gqa(cache) => cache.advance(),
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
            }
        }
        if let Some(snaps) = step_kda.get(t) {
            for snap in snaps.iter() {
                if snap.layer_idx == layer_idx {
                    record_kda_layer_snapshot_copy(cmd, model, state, snap)?;
                }
            }
        }
    }

    let layer_weights = gpu.weights.layer(idx)?;
    match (&layer.mlp, &layer_weights.mlp) {
        (MlpModule::Dense(dense), MlpWeights::Dense(dw))
            if !dense.has_active_lora()
                && m_len >= MIN_SMALL_M_ROWS
                && can_batch_dense_mlp_rows(dense, dw, gpu.kernels.as_ref(), m_len) =>
        {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
            for (t, (h_tok, m_in_tok)) in bufs
                .h_tok_bufs
                .iter()
                .zip(&bufs.m_in_tok_bufs)
                .take(m_len)
                .enumerate()
            {
                let off = (t as u64) * hidden_bytes;
                cmd.copy_buffer_offsets(h_tok.as_ref(), 0, &bufs.h_batch_buf, off, hidden_bytes)
                    .and_then(|()| {
                        cmd.copy_buffer_offsets(
                            m_in_tok,
                            0,
                            &bufs.m_in_batch_buf,
                            off,
                            hidden_bytes,
                        )
                    })
                    .map_err(|e| map_compute_error(model, &e))?;
            }
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| map_compute_error(model, &e))?;
            record_batched_dense_layer_mlp(cmd, lctx, (dense, dw), bufs, m_len)?;
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .map_err(|e| map_compute_error(model, &e))?;
            for (t, h_tok) in bufs.h_tok_bufs.iter().take(m_len).enumerate() {
                cmd.copy_buffer_offsets(
                    &bufs.h_batch_buf,
                    (t as u64) * hidden_bytes,
                    h_tok.as_ref(),
                    0,
                    hidden_bytes,
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
            cmd.barrier(Stage::Transfer, Stage::Compute)
                .map_err(|e| map_compute_error(model, &e))
        }
        (MlpModule::Dense(_), _) => {
            for t in 0..m_len {
                let h_tok = bufs
                    .h_tok_bufs
                    .get(t)
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
                let m_in_tok = bufs
                    .m_in_tok_bufs
                    .get(t)
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
                let mut params_t =
                    forward_params(gpu, &state.model_state, model.hidden_clip, None, None);
                params_t.h_buf = h_tok.as_ref();
                model.record_layer_dense_from_m_in(cmd, &params_t, idx, m_in_tok)?;
            }
            Ok(())
        }
        (MlpModule::Moe(_), MlpWeights::Moe(_)) => {
            for t in 0..m_len {
                let h_tok = bufs
                    .h_tok_bufs
                    .get(t)
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
                let m_in_tok = bufs
                    .m_in_tok_bufs
                    .get(t)
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
                let i_buf = bufs
                    .idx_tok_bufs
                    .get(layer_idx)
                    .and_then(|v| v.get(t))
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
                let w_buf = bufs
                    .w_tok_bufs
                    .get(layer_idx)
                    .and_then(|v| v.get(t))
                    .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
                let mut params_t =
                    forward_params(gpu, &state.model_state, model.hidden_clip, None, None);
                params_t.h_buf = h_tok.as_ref();
                model.record_layer_moe_finish_from_m_in(
                    cmd, &params_t, idx, m_in_tok, i_buf, w_buf,
                )?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

const DEFAULT_MIN_SPEC_VERIFY_CAP: usize = 8;

fn validate_and_prepare_gpu_verify(
    model: &Model,
    verify_tokens: &[u32],
    start_pos: usize,
    state: &mut SessionState,
    out_batch_logits_len: usize,
) -> Result<(usize, Arc<GpuDecodeState>)> {
    if state.step != start_pos {
        return Err(flm_common::Error::InvalidShape(format!(
            "{ERR_START_POS_MISMATCH}: start_pos={start_pos}, state.step={}",
            state.step
        )));
    }
    let m_len = verify_tokens.len();
    if m_len == 0 {
        return Err(flm_common::Error::InvalidShape(
            ERR_EMPTY_VERIFY_TOKENS.to_owned(),
        ));
    }
    if out_batch_logits_len != m_len.saturating_mul(model.config.vocab_size) {
        return Err(flm_common::Error::InvalidShape(
            ERR_LOGITS_LEN_MISMATCH.to_owned(),
        ));
    }
    for &tok in verify_tokens {
        if (tok as usize) >= model.word_embeddings.out_features {
            return Err(flm_common::Error::Tensor(format!(
                "{ERR_TOKEN_OOB}: token={tok}, vocab={}",
                model.word_embeddings.out_features
            )));
        }
    }
    shift_context_at_position_limit(model, state, ContextShiftTrigger::Prefill, m_len)?;
    let effective_base_pos = state.step;
    try_ensure_streaming_resources(model, state)?;
    state.step_memory_pressure(model)?;
    let max_pos = model.config.max_position_embeddings.max(1);
    state.model_state.ensure_device_capacity(
        model.context.as_ref(),
        effective_base_pos.saturating_add(m_len).max(1),
        effective_base_pos,
        max_pos,
    )?;
    let gpu = Arc::clone(state.ensure_gpu_capacity(model, m_len.saturating_add(1))?);
    Ok((effective_base_pos, gpu))
}

/// Evaluate `verify_tokens` (`M = verify_tokens.len()`) in a single GPU command submission.
///
/// Writes `[M, vocab_size]` logits into `out_batch_logits` and returns [`GpuSpeculativeRoundSnapshots`] (`L172.C.2`, `L180.E`).
///
/// # Errors
/// Returns [`flm_common::Error`] if shapes are invalid or GPU execution fails.
pub fn forward_batch_all_logits_gpu_into(
    model: &Model,
    verify_tokens: &[u32],
    start_pos: usize,
    state: &mut SessionState,
    out_batch_logits: &mut [f32],
) -> Result<GpuSpeculativeRoundSnapshots> {
    let m_len = verify_tokens.len();
    let vocab_size = model.config.vocab_size;
    let (effective_base_pos, gpu) = validate_and_prepare_gpu_verify(
        model,
        verify_tokens,
        start_pos,
        state,
        out_batch_logits.len(),
    )?;

    let head_lora_ready_for_single_submit = match &model.lm_head_lora {
        None => gpu.weights.lm_head_lora().is_none(),
        Some(_) => {
            gpu.weights.lm_head_lora().is_some() && gpu.kernels.dtype == flm_common::DType::F32
        }
    };
    let can_single_submit = !state.is_streaming_active()
        && model.gemma4_ext.is_none()
        && !model.requires_per_token_gpu_prefill()
        && active_control_vectors(model, state).is_none()
        && head_lora_ready_for_single_submit
        && can_single_submit_linear(
            &model.lm_head,
            gpu.weights.lm_head(),
            gpu.kernels.as_ref(),
            m_len,
        );
    if !can_single_submit {
        let mut step_kda = Vec::with_capacity(m_len);
        for _ in 0..m_len {
            let s: Arc<[KdaLayerDeviceSnapshot]> =
                Arc::from(allocate_kda_snapshot_set(model, state)?);
            step_kda.push(s);
        }
        let base_kda: Arc<[KdaLayerDeviceSnapshot]> =
            Arc::from(allocate_kda_snapshot_set(model, state)?);
        let base_last_hidden = state.model_state.last_hidden.clone();
        let snap_state = RoundSnapshotState {
            base_pos: effective_base_pos,
            base_h: None,
            step_h: Vec::new(),
            base_last_hidden,
            base_kda,
            step_kda,
            base_prev_topk: state.model_state.prev_topk.clone(),
            base_prev_prev_topk: state.model_state.prev_prev_topk.clone(),
        };
        return run_streaming_or_ple_verify_fallback(
            model,
            &gpu,
            verify_tokens,
            state,
            out_batch_logits,
            snap_state,
        );
    }

    let bufs = match gpu.take_spec_verify_scratch() {
        Some(existing)
            if existing.cap_m >= m_len
                && existing.hidden_dim == model.config.hidden_size.max(1)
                && existing.vocab_size == vocab_size.max(1)
                && existing.num_layers == model.layers.len()
                && model.lm_head_lora.as_ref().is_none_or(|lora| {
                    existing
                        .head_lora_mid_buf
                        .as_ref()
                        .is_some_and(|b| b.len() >= m_len.saturating_mul(lora.rank.max(1)))
                }) =>
        {
            existing
        }
        _ => GpuBatchVerifyBuffers::allocate(model, state, m_len.max(DEFAULT_MIN_SPEC_VERIFY_CAP))?,
    };

    let snap_state = RoundSnapshotState {
        base_pos: effective_base_pos,
        base_h: Some(Arc::clone(&bufs.base_h_buf)),
        step_h: bufs.h_tok_bufs.iter().take(m_len).cloned().collect(),
        base_last_hidden: state.model_state.last_hidden.clone(),
        base_kda: Arc::clone(&bufs.base_kda_pool),
        step_kda: bufs.step_kda_pool.iter().take(m_len).cloned().collect(),
        base_prev_topk: state.model_state.prev_topk.clone(),
        base_prev_prev_topk: state.model_state.prev_prev_topk.clone(),
    };

    let hidden_bytes = (model.config.hidden_size as u64) * BYTES_PER_F32;
    let vocab_bytes = (vocab_size as u64) * BYTES_PER_F32;
    let lctx = BatchedLinearCtx { model, gpu: &gpu };

    let mut cmd = if let Some(s) = state.cmd_primary_owned.take() {
        s
    } else {
        match gpu.cmd_primary.take_stream() {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(error = %err, "creating CommandStream for GPU speculative verify");
                CommandStream::new(Arc::clone(&model.context))
            }
        }
    };

    let exec_res = (|| -> Result<()> {
        cmd.reset().map_err(|e| map_compute_error(model, &e))?;
        if hidden_bytes > 0 {
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| cmd.copy_buffer(&gpu.h_buf, bufs.base_h_buf.as_ref(), hidden_bytes))
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| map_compute_error(model, &e))?;
        }
        for snap in snap_state.base_kda.iter() {
            record_kda_layer_snapshot_copy(&mut cmd, model, state, snap)?;
        }
        record_verify_embed_gather(&mut cmd, model, &gpu, &bufs, verify_tokens)?;
        for layer_idx in 0..model.layers.len() {
            record_verify_layer_step(
                &mut cmd,
                &lctx,
                state,
                &bufs,
                (layer_idx, m_len),
                &snap_state.step_kda,
            )?;
        }
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| map_compute_error(model, &e))?;
        for (t, h_tok) in bufs.h_tok_bufs.iter().take(m_len).enumerate() {
            cmd.copy_buffer_offsets(
                h_tok.as_ref(),
                0,
                &bufs.h_batch_buf,
                (t as u64) * hidden_bytes,
                hidden_bytes,
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        if let Some(last_h) = bufs.h_tok_bufs.get(m_len - 1) {
            cmd.copy_buffer(last_h.as_ref(), &gpu.h_buf, hidden_bytes)
                .map_err(|e| map_compute_error(model, &e))?;
        }
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| map_compute_error(model, &e))?;

        record_speculative_final_head_gpu(&mut cmd, &lctx, &bufs, m_len, vocab_bytes)?;
        record_submissions_for_step(SINGLE_SUBMISSION_COUNT);
        Ok(())
    })();

    state.cmd_primary_owned = Some(cmd);
    if let Err(err) = exec_res {
        gpu.restore_spec_verify_scratch(bufs);
        return Err(err);
    }
    let readback_res = finalize_gpu_verify_readback(
        model,
        Arc::clone(&gpu),
        verify_tokens,
        state,
        out_batch_logits,
        &bufs,
        snap_state,
    );
    gpu.restore_spec_verify_scratch(bufs);
    readback_res
}

fn record_speculative_final_head_gpu(
    cmd: &mut CommandStream,
    lctx: &BatchedLinearCtx<'_>,
    bufs: &GpuBatchVerifyBuffers,
    m_len: usize,
    vocab_bytes: u64,
) -> Result<()> {
    let model = lctx.model;
    let gpu = lctx.gpu;
    model.norm.record_rows(
        cmd,
        gpu.kernels.rmsnorm.as_ref(),
        &bufs.h_batch_buf,
        gpu.weights.final_norm(),
        &bufs.normed_batch_buf,
        m_len,
    )?;
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))?;
    dispatch_batched_linear_rows(
        cmd,
        lctx,
        &model.lm_head,
        gpu.weights.lm_head(),
        &BatchedLinearBuffers {
            in_batch: &bufs.normed_batch_buf,
            out_batch: &bufs.batch_logits_buf,
            tile_in: &bufs.tile_in_buf,
            tile_out: &bufs.tile_logits_buf,
        },
        m_len,
    )?;
    if let (Some(head_lora), Some(lora_mid)) =
        (gpu.weights.lm_head_lora(), bufs.head_lora_mid_buf.as_ref())
    {
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        crate::prefill::batched_gemm::record_batched_lora_delta(
            cmd,
            model,
            &gpu.kernels,
            head_lora,
            (&bufs.normed_batch_buf, lora_mid, &bufs.batch_logits_buf),
            m_len,
        )?;
    }
    if let Some(lscale) = model.logit_scale() {
        cmd.barrier_compute()
            .map_err(|e| map_compute_error(model, &e))?;
        flm_ops::kernels::elementwise::record_scale_inplace_f32(
            cmd,
            &bufs.batch_logits_buf,
            m_len * model.config.vocab_size,
            lscale,
        )?;
    }
    cmd.barrier(Stage::Compute, Stage::Transfer)
        .and_then(|()| {
            cmd.copy_buffer_offsets(
                &bufs.batch_logits_buf,
                ((m_len - 1) as u64) * vocab_bytes,
                &gpu.out_logits_buf,
                0,
                vocab_bytes,
            )
        })
        .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
        .and_then(|()| cmd.submit_and_wait())
        .map_err(|e| map_compute_error(model, &e))
}

fn finalize_gpu_verify_readback(
    model: &Model,
    gpu: Arc<GpuDecodeState>,
    verify_tokens: &[u32],
    state: &mut SessionState,
    out_batch_logits: &mut [f32],
    bufs: &GpuBatchVerifyBuffers,
    snap_state: RoundSnapshotState,
) -> Result<GpuSpeculativeRoundSnapshots> {
    let m_len = verify_tokens.len();
    let hidden_dim = model.config.hidden_size;
    if model.hidden_clip.is_some() {
        gpu.clip_counter_buf
            .write(&[CLIP_COUNTER_ZERO])
            .map_err(|e| map_compute_error(model, &e))?;
    }
    bufs.batch_logits_buf
        .read_into(out_batch_logits)
        .map_err(|e| map_compute_error(model, &e))?;
    if hidden_dim > 0 {
        if state.model_state.last_hidden.len() != hidden_dim {
            state.model_state.last_hidden.resize(hidden_dim, 0.0);
        }
        if let Err(err) = gpu.h_buf.read_into(&mut state.model_state.last_hidden) {
            tracing::debug!(error = %err, "finalize_gpu_verify_readback last_hidden readback skipped");
        }
    }
    if let Some(softcap) = model
        .final_logit_softcapping
        .filter(|&c| c.is_finite() && c > SOFTCAP_MIN_POSITIVE)
        .or_else(|| {
            model
                .gemma4_ext
                .as_deref()
                .and_then(|ext| ext.final_logit_softcap)
                .filter(|&c| c.is_finite() && c > SOFTCAP_MIN_POSITIVE)
        })
    {
        let inv_cap = 1.0 / softcap;
        for v in out_batch_logits.iter_mut() {
            *v = (*v * inv_cap).tanh() * softcap;
        }
    }
    let mut step_routed_topk = Vec::with_capacity(m_len);
    for t in 0..m_len {
        let mut per_layer = Vec::with_capacity(model.layers.len());
        for layer_idx in 0..model.layers.len() {
            if let Some(i_buf) = bufs.idx_tok_bufs.get(layer_idx).and_then(|v| v.get(t)) {
                let raw = i_buf.read().map_err(|e| map_compute_error(model, &e))?;
                per_layer.push(Some(raw.into_iter().map(|id| id as usize).collect()));
            } else {
                per_layer.push(None);
            }
        }
        step_routed_topk.push(per_layer);
    }
    if let Some(last_routed) = step_routed_topk.last() {
        if m_len == 1 {
            state
                .model_state
                .prev_prev_topk
                .clone_from(&snap_state.base_prev_topk);
        } else if let Some(prev_routed) = step_routed_topk.get(m_len - 2) {
            state.model_state.prev_prev_topk.clone_from(prev_routed);
        }
        state.model_state.prev_topk.clone_from(last_routed);
    }
    state.step = snap_state.base_pos.saturating_add(m_len);
    state.token_history.extend_from_slice(verify_tokens);
    state.last_sampled_token = None;
    state.mark_device_state_dirty();

    Ok(GpuSpeculativeRoundSnapshots {
        model_ctx: Arc::clone(&model.context),
        gpu,
        base_pos: snap_state.base_pos,
        hidden_dim,
        base_h: snap_state.base_h,
        step_h: snap_state.step_h,
        base_last_hidden: snap_state.base_last_hidden,
        step_last_hidden: Vec::new(),
        base_kda: snap_state.base_kda,
        step_kda: snap_state.step_kda,
        base_prev_topk: snap_state.base_prev_topk,
        base_prev_prev_topk: snap_state.base_prev_prev_topk,
        step_routed_topk,
    })
}

fn run_streaming_or_ple_verify_fallback(
    model: &Model,
    gpu: &Arc<GpuDecodeState>,
    verify_tokens: &[u32],
    state: &mut SessionState,
    out_batch_logits: &mut [f32],
    snap_state: RoundSnapshotState,
) -> Result<GpuSpeculativeRoundSnapshots> {
    if !snap_state.base_kda.is_empty() {
        let mut cmd = gpu.cmd_primary.acquire_mut()?;
        cmd.reset().map_err(|e| map_compute_error(model, &e))?;
        for snap in snap_state.base_kda.iter() {
            record_kda_layer_snapshot_copy(&mut cmd, model, state, snap)?;
        }
        cmd.submit_and_wait()
            .map_err(|e| map_compute_error(model, &e))?;
    }
    let vocab_size = model.config.vocab_size;
    let hidden_dim = model.config.hidden_size;
    let prev_req = state.is_cpu_logits_required();
    state.set_cpu_logits_required(true);
    let mut step_routed_topk = Vec::with_capacity(verify_tokens.len());
    let mut step_last_hidden = Vec::with_capacity(verify_tokens.len());
    let loop_res = (|| -> Result<()> {
        for (t, &tok) in verify_tokens.iter().enumerate() {
            let row = out_batch_logits
                .get_mut(t * vocab_size..(t + 1) * vocab_size)
                .ok_or_else(|| flm_common::Error::InvalidShape(ERR_SLICE_OOB.to_owned()))?;
            crate::decode::decode_step(model, tok, state, row)?;
            if state.model_state.last_hidden.len() != hidden_dim && hidden_dim > 0 {
                state.model_state.last_hidden.resize(hidden_dim, 0.0);
            }
            if hidden_dim > 0
                && let Err(err) = gpu.h_buf.read_into(&mut state.model_state.last_hidden)
            {
                tracing::debug!(error = %err, step = t, "fallback verify step last_hidden readback skipped");
            }
            step_last_hidden.push(state.model_state.last_hidden.clone());
            step_routed_topk.push(state.model_state.prev_topk.clone());
            if let Some(snaps) = snap_state.step_kda.get(t)
                && !snaps.is_empty()
            {
                let mut cmd = gpu.cmd_primary.acquire_mut()?;
                cmd.reset().map_err(|e| map_compute_error(model, &e))?;
                for snap in snaps.iter() {
                    record_kda_layer_snapshot_copy(&mut cmd, model, state, snap)?;
                }
                cmd.submit_and_wait()
                    .map_err(|e| map_compute_error(model, &e))?;
            }
        }
        Ok(())
    })();
    state.set_cpu_logits_required(prev_req);
    if let Err(err) = loop_res {
        state.model_state.last_hidden = snap_state.base_last_hidden;
        return Err(err);
    }
    Ok(GpuSpeculativeRoundSnapshots {
        model_ctx: Arc::clone(&model.context),
        gpu: Arc::clone(gpu),
        base_pos: snap_state.base_pos,
        hidden_dim,
        base_h: snap_state.base_h,
        step_h: snap_state.step_h,
        base_last_hidden: snap_state.base_last_hidden,
        step_last_hidden,
        base_kda: snap_state.base_kda,
        step_kda: snap_state.step_kda,
        base_prev_topk: snap_state.base_prev_topk,
        base_prev_prev_topk: snap_state.base_prev_prev_topk,
        step_routed_topk,
    })
}

#[cfg(test)]
mod tests;
