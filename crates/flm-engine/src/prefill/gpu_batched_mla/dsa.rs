//! Wave-batched Dynamic Sparse Attention (`DSA`) prefill execution for `MLA` (`L180.E`).
//!
//! Eliminates per-row 4-barrier + 4-copy staging by binding aligned row slices directly via
//! [`BindingSlice::elements`] when dimensions satisfy storage-buffer offset alignment and executing
//! `dsa_index_score`, `dsa_topk_select`, and `mla_decode_dsa` in concurrent waves of up to
//! [`DSA_SPARSE_WAVE_ROWS`] tokens (`3` compute barriers per 16-row wave instead of `96`).

use std::sync::Arc;

use flm_model::{
    model::Model,
    modules::mla::{DsaIndexScoreParams, DsaSpec, DsaTopkSelectParams},
};
use flm_ops::kernels::mla::MlaParams;
use gpu_compute::{BindingSlice, CommandStream, ComputeKernel, Dispatch, Stage, TypedBuffer};

use super::{
    MlaBatchAttnPlan, MlaBatchScratch, MlaLayerRefs, MlaMaxDims, dim_u32, dispatch_mla_plan_slice,
    storage_offset_alignment, view,
};
use crate::decode::helpers::map_compute_error;

const MIN_DSA_SCORE_SCRATCH_LEN: usize = 1024;
const MAX_DSA_SCORE_SCRATCH_LEN: usize = 32_768;
const DSA_SPARSE_WAVE_ROWS: usize = 16;
const MAX_UNFLUSHED_SPARSE_DSA_ROWS: usize = 32;
const DSA_WORKGROUP_SIZE: u32 = 64;

static BATCHED_DSA_SPARSE_WAVES_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of wave-batched sparse DSA attention groups recorded (`L180.E`).
#[must_use]
pub fn batched_dsa_sparse_waves_total() -> u64 {
    BATCHED_DSA_SPARSE_WAVES_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`batched_dsa_sparse_waves_total`] to zero (`L180.E`).
pub fn reset_batched_dsa_sparse_waves_total() {
    BATCHED_DSA_SPARSE_WAVES_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

#[derive(Debug)]
pub(super) struct MlaDsaBatchScratch {
    pub(super) score_cap: usize,
    score_stride: usize,
    topk_stride: usize,
    q_idx_stride: usize,
    w_head_stride: usize,
    q_full_stride: usize,
    v_full_stride: usize,
    k_batch: TypedBuffer<f32>,
    q_idx_batch: TypedBuffer<f32>,
    w_head_batch: TypedBuffer<f32>,
    q_idx_wave: TypedBuffer<f32>,
    w_head_wave: TypedBuffer<f32>,
    q_full_wave: TypedBuffer<f32>,
    attn_out_wave: TypedBuffer<f32>,
    dummy_fp8: TypedBuffer<u32>,
    dummy_scales: TypedBuffer<f32>,
    scores_wave: TypedBuffer<f32>,
    out_pos_wave: TypedBuffer<u32>,
}

impl MlaDsaBatchScratch {
    pub(super) fn allocate(
        model: &Model,
        rows: usize,
        dims: &MlaMaxDims,
    ) -> flm_common::Result<Self> {
        let ctx = model.context.as_ref();
        let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
        let align_bytes = storage_offset_alignment(model);
        let align_elems =
            usize::try_from(align_bytes).map_or(64, |b| b.div_ceil(size_of::<f32>()).max(1));

        let score_cap = model
            .config
            .max_position_embeddings
            .clamp(MIN_DSA_SCORE_SCRATCH_LEN, MAX_DSA_SCORE_SCRATCH_LEN)
            .max(rows);
        let score_stride = score_cap.next_multiple_of(align_elems);
        let topk_stride = dims.dsa_topk.max(1).next_multiple_of(align_elems);
        let q_idx_stride = dims.dsa_q_idx_dim.max(1).next_multiple_of(align_elems);
        let w_head_stride = dims.dsa_heads.max(1).next_multiple_of(align_elems);
        let q_full_stride = dims.q_full.max(1).next_multiple_of(align_elems);
        let v_full_stride = dims.v_full.max(1).next_multiple_of(align_elems);
        let wave_rows = rows.clamp(1, DSA_SPARSE_WAVE_ROWS);

        let alloc_floats = |len: usize| TypedBuffer::<f32>::storage(ctx, len.max(1)).map_err(map);
        let alloc_words = |len: usize| TypedBuffer::<u32>::storage(ctx, len.max(1)).map_err(map);

        Ok(Self {
            score_cap,
            score_stride,
            topk_stride,
            q_idx_stride,
            w_head_stride,
            q_full_stride,
            v_full_stride,
            k_batch: alloc_floats(rows * dims.dsa_key_dim)?,
            q_idx_batch: alloc_floats(rows * dims.dsa_q_idx_dim)?,
            w_head_batch: alloc_floats(rows * dims.dsa_heads)?,
            q_idx_wave: alloc_floats(wave_rows * q_idx_stride)?,
            w_head_wave: alloc_floats(wave_rows * w_head_stride)?,
            q_full_wave: alloc_floats(wave_rows * q_full_stride)?,
            attn_out_wave: alloc_floats(wave_rows * v_full_stride)?,
            dummy_fp8: alloc_words(1)?,
            dummy_scales: alloc_floats(1)?,
            scores_wave: alloc_floats(wave_rows * score_stride)?,
            out_pos_wave: alloc_words(wave_rows * topk_stride)?,
        })
    }
}

pub(super) enum MlaSparseDecodeKernel<'a> {
    Dense(&'a dyn ComputeKernel),
    Q4(Arc<dyn ComputeKernel>),
}

impl MlaSparseDecodeKernel<'_> {
    fn as_kernel(&self) -> &dyn ComputeKernel {
        match self {
            Self::Dense(k) => *k,
            Self::Q4(k) => k.as_ref(),
        }
    }
}

pub(super) struct MlaDsaSparseKernels<'a> {
    pub(super) score: Arc<dyn ComputeKernel>,
    pub(super) topk: Arc<dyn ComputeKernel>,
    pub(super) decode_dsa: MlaSparseDecodeKernel<'a>,
}

pub(super) struct MlaDsaLayerRefs<'a> {
    pub(super) spec: DsaSpec,
    pub(super) k_cache: Arc<TypedBuffer<f32>>,
    pub(super) sparse: Option<MlaDsaSparseKernels<'a>>,
}

pub(super) fn record_mla_block_dsa_prefill(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &flm_ops::KernelRegistry,
    (block, refs): (&MlaBatchScratch, &MlaLayerRefs<'_>),
    (normed, q_normed): (&BindingSlice<'_>, &BindingSlice<'_>),
    (past_len, rows): (usize, usize),
) -> flm_common::Result<()> {
    let (Some(dsa_refs), Some(dsa_scratch)) = (&refs.dsa, &block.dsa) else {
        return Ok(());
    };
    let k_batch = view(
        model,
        &dsa_scratch.k_batch,
        0,
        rows * dsa_refs.spec.key_dim(),
    )?;
    refs.mla.prefill_dsa_indexer_keys_gpu(
        cmd,
        kernels,
        (normed, &k_batch, dsa_refs.k_cache.as_ref()),
        (past_len, rows),
    )?;
    if dsa_refs.sparse.is_some() {
        let q_idx_batch = view(
            model,
            &dsa_scratch.q_idx_batch,
            0,
            rows * dsa_refs.spec.query_total_dim(),
        )?;
        let w_head_batch = view(
            model,
            &dsa_scratch.w_head_batch,
            0,
            rows * (dsa_refs.spec.index_n_heads as usize),
        )?;
        refs.mla.prefill_dsa_queries_and_weights_gpu(
            cmd,
            kernels,
            (q_normed, normed),
            (&q_idx_batch, &w_head_batch),
            (past_len, rows),
        )?;
    }
    Ok(())
}

pub(super) fn record_mla_block_attention(
    cmd: &mut CommandStream,
    model: &Model,
    (block, refs): (&MlaBatchScratch, &MlaLayerRefs<'_>),
    (q_full, attn_out): (&BindingSlice<'_>, &BindingSlice<'_>),
    (past_len, rows): (usize, usize),
    expanded_up_to: &mut usize,
) -> flm_common::Result<()> {
    let mla = refs.mla;
    let heads_u32 = dim_u32(mla.num_heads, "num_heads")?;
    let kv_rank = mla.kv_a_layernorm.dim;
    let rope_dim = mla.qk_rope_head_dim;
    let q_full_dim = mla.num_heads * mla.qk_head_dim;
    let v_full_dim = mla.num_heads * mla.v_head_dim;
    let total_seq = past_len + rows;

    let Some((dsa_refs, sparse)) = refs
        .dsa
        .as_ref()
        .and_then(|d| d.sparse.as_ref().map(|s| (d, s)))
    else {
        let kv_slice = view(model, refs.kv_cache, 0, total_seq * (kv_rank + rope_dim))?;
        return dispatch_mla_plan_slice(
            cmd,
            model,
            refs,
            (q_full, &kv_slice, attn_out),
            (past_len, rows),
            expanded_up_to,
        );
    };

    let Some(ref dsa_scratch) = block.dsa else {
        return Err(flm_common::Error::Compute(
            "MLA DSA batch scratch missing".to_owned(),
        ));
    };
    let dense_rows = (dsa_refs.spec.index_topk as usize)
        .saturating_sub(past_len)
        .min(rows);
    if dense_rows > 0 {
        let q_dense = view(model, &block.q_full, 0, dense_rows * q_full_dim)?;
        let attn_dense = view(model, &block.attn_out, 0, dense_rows * v_full_dim)?;
        let kv_dense = view(
            model,
            refs.kv_cache,
            0,
            (past_len + dense_rows) * (kv_rank + rope_dim),
        )?;
        dispatch_mla_plan_slice(
            cmd,
            model,
            refs,
            (&q_dense, &kv_dense, &attn_dense),
            (past_len, dense_rows),
            expanded_up_to,
        )?;
    }

    if dense_rows >= rows {
        return Ok(());
    }

    record_mla_sparse_dsa_waves(
        cmd,
        model,
        (block, refs, dsa_refs, sparse, dsa_scratch),
        (past_len, dense_rows, rows, heads_u32),
    )
}

fn record_mla_sparse_dsa_waves(
    cmd: &mut CommandStream,
    model: &Model,
    (block, refs, dsa_refs, sparse, dsa_scratch): (
        &MlaBatchScratch,
        &MlaLayerRefs<'_>,
        &MlaDsaLayerRefs<'_>,
        &MlaDsaSparseKernels<'_>,
        &MlaDsaBatchScratch,
    ),
    (past_len, dense_rows, rows, heads_u32): (usize, usize, usize, u32),
) -> flm_common::Result<()> {
    let mla = refs.mla;
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let q_full_dim = mla.num_heads * mla.qk_head_dim;
    let v_full_dim = mla.num_heads * mla.v_head_dim;
    let align = storage_offset_alignment(model);
    let q_idx_dim = dsa_refs.spec.query_total_dim();
    let dsa_heads = dsa_refs.spec.index_n_heads as usize;
    let q_idx_bytes = (q_idx_dim * size_of::<f32>()) as u64;
    let w_head_bytes = (dsa_heads * size_of::<f32>()) as u64;
    let q_full_bytes = (q_full_dim * size_of::<f32>()) as u64;
    let v_full_bytes = (v_full_dim * size_of::<f32>()) as u64;

    let q_idx_aligned = q_idx_bytes.is_multiple_of(align);
    let w_head_aligned = w_head_bytes.is_multiple_of(align);
    let q_full_aligned = q_full_bytes.is_multiple_of(align);
    let v_full_aligned = v_full_bytes.is_multiple_of(align);

    let dense_kv_b_opt = match (&sparse.decode_dsa, &refs.attn_plan) {
        (MlaSparseDecodeKernel::Q4(_), MlaBatchAttnPlan::AbsorbedQ4 { .. }) => None,
        (
            _,
            MlaBatchAttnPlan::AbsorbedDense { kv_b_dense, .. }
            | MlaBatchAttnPlan::ExpandedDense { kv_b_dense, .. },
        ) => Some(*kv_b_dense),
        (_, MlaBatchAttnPlan::AbsorbedQ4 { .. }) => Some(
            refs.weights
                .kv_b_dense
                .get_or_upload(model.context.as_ref(), mla)?,
        ),
    };

    let mut wave_start = dense_rows;
    let mut processed_sparse = 0usize;
    while wave_start < rows {
        let wave_len = (rows - wave_start).min(DSA_SPARSE_WAVE_ROWS);
        stage_dsa_wave_inputs_if_unaligned(
            cmd,
            model,
            (block, dsa_scratch),
            (wave_start, wave_len),
            (q_idx_aligned, w_head_aligned, q_full_aligned),
            (q_idx_bytes, w_head_bytes, q_full_bytes),
        )?;

        dispatch_dsa_score_and_topk_wave(
            cmd,
            model,
            (dsa_refs, sparse, dsa_scratch),
            (past_len, wave_start, wave_len),
            (q_idx_aligned, w_head_aligned),
        )?;

        // Wave Pass 3: concurrent sparse `decode_dsa` across all `wave_len` rows.
        for local_i in 0..wave_len {
            let r = wave_start + local_i;
            let seq_len = past_len + r + 1;
            let selected_count = dim_u32(dsa_refs.spec.effective_topk(seq_len), "dsa selected")?;
            let q_full_slice = if q_full_aligned {
                BindingSlice::elements(&block.q_full, r * q_full_dim, q_full_dim).map_err(map)?
            } else {
                BindingSlice::elements(
                    &dsa_scratch.q_full_wave,
                    local_i * dsa_scratch.q_full_stride,
                    q_full_dim,
                )
                .map_err(map)?
            };
            let attn_out_slice = if v_full_aligned {
                BindingSlice::elements(&block.attn_out, r * v_full_dim, v_full_dim).map_err(map)?
            } else {
                BindingSlice::elements(
                    &dsa_scratch.attn_out_wave,
                    local_i * dsa_scratch.v_full_stride,
                    v_full_dim,
                )
                .map_err(map)?
            };
            let out_pos_slice = BindingSlice::elements(
                &dsa_scratch.out_pos_wave,
                local_i * dsa_scratch.topk_stride,
                (selected_count as usize).max(1),
            )
            .map_err(map)?;
            let mla_params = MlaParams {
                seq_len: selected_count,
                num_heads: heads_u32,
                scale: mla.scale,
            };
            if let (
                MlaSparseDecodeKernel::Q4(k),
                MlaBatchAttnPlan::AbsorbedQ4 { w_q, packed_sb, .. },
            ) = (&sparse.decode_dsa, &refs.attn_plan)
            {
                cmd.dispatch_with(
                    k.as_ref(),
                    Dispatch::linear(heads_u32),
                    &[
                        &q_full_slice,
                        refs.kv_cache,
                        *w_q,
                        *packed_sb,
                        &attn_out_slice,
                        &out_pos_slice,
                    ],
                    bytemuck::bytes_of(&mla_params),
                )
                .map_err(map)?;
            } else if let Some(kv_b_dense) = dense_kv_b_opt {
                cmd.dispatch_with(
                    sparse.decode_dsa.as_kernel(),
                    Dispatch::linear(heads_u32),
                    &[
                        &q_full_slice,
                        refs.kv_cache,
                        kv_b_dense,
                        &attn_out_slice,
                        &out_pos_slice,
                    ],
                    bytemuck::bytes_of(&mla_params),
                )
                .map_err(map)?;
            }
        }
        cmd.barrier_compute().map_err(map)?;

        if !v_full_aligned {
            cmd.barrier(Stage::Compute, Stage::Transfer).map_err(map)?;
            for local_i in 0..wave_len {
                let r = wave_start + local_i;
                cmd.copy_buffer_offsets(
                    &dsa_scratch.attn_out_wave,
                    (local_i as u64) * (dsa_scratch.v_full_stride as u64) * 4,
                    &block.attn_out,
                    (r as u64) * v_full_bytes,
                    v_full_bytes,
                )
                .map_err(map)?;
            }
            cmd.barrier(Stage::Transfer, Stage::Compute).map_err(map)?;
        }

        BATCHED_DSA_SPARSE_WAVES_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        wave_start += wave_len;
        processed_sparse += wave_len;
        if processed_sparse.is_multiple_of(MAX_UNFLUSHED_SPARSE_DSA_ROWS) && wave_start < rows {
            super::super::gpu_batched::flush_chunk_cmd_slice_and_poll_cancel(cmd, model)?;
        }
    }
    Ok(())
}

fn stage_dsa_wave_inputs_if_unaligned(
    cmd: &mut CommandStream,
    model: &Model,
    (block, dsa_scratch): (&MlaBatchScratch, &MlaDsaBatchScratch),
    (wave_start, wave_len): (usize, usize),
    (q_idx_aligned, w_head_aligned, q_full_aligned): (bool, bool, bool),
    (q_idx_bytes, w_head_bytes, q_full_bytes): (u64, u64, u64),
) -> flm_common::Result<()> {
    if q_idx_aligned && w_head_aligned && q_full_aligned {
        return Ok(());
    }
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    cmd.barrier(Stage::Compute, Stage::Transfer).map_err(map)?;
    for local_i in 0..wave_len {
        let r_u64 = (wave_start + local_i) as u64;
        let li_u64 = local_i as u64;
        if !q_idx_aligned {
            cmd.copy_buffer_offsets(
                &dsa_scratch.q_idx_batch,
                r_u64 * q_idx_bytes,
                &dsa_scratch.q_idx_wave,
                li_u64 * (dsa_scratch.q_idx_stride as u64) * 4,
                q_idx_bytes,
            )
            .map_err(map)?;
        }
        if !w_head_aligned {
            cmd.copy_buffer_offsets(
                &dsa_scratch.w_head_batch,
                r_u64 * w_head_bytes,
                &dsa_scratch.w_head_wave,
                li_u64 * (dsa_scratch.w_head_stride as u64) * 4,
                w_head_bytes,
            )
            .map_err(map)?;
        }
        if !q_full_aligned {
            cmd.copy_buffer_offsets(
                &block.q_full,
                r_u64 * q_full_bytes,
                &dsa_scratch.q_full_wave,
                li_u64 * (dsa_scratch.q_full_stride as u64) * 4,
                q_full_bytes,
            )
            .map_err(map)?;
        }
    }
    cmd.barrier(Stage::Transfer, Stage::Compute).map_err(map)
}

fn dispatch_dsa_score_and_topk_wave(
    cmd: &mut CommandStream,
    model: &Model,
    (dsa_refs, sparse, dsa_scratch): (
        &MlaDsaLayerRefs<'_>,
        &MlaDsaSparseKernels<'_>,
        &MlaDsaBatchScratch,
    ),
    (past_len, wave_start, wave_len): (usize, usize, usize),
    (q_idx_aligned, w_head_aligned): (bool, bool),
) -> flm_common::Result<()> {
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let q_idx_dim = dsa_refs.spec.query_total_dim();
    let dsa_heads = dsa_refs.spec.index_n_heads as usize;
    for local_i in 0..wave_len {
        let r = wave_start + local_i;
        let seq_len = past_len + r + 1;
        let seq_u32 = dim_u32(seq_len, "dsa seq_len")?;
        let q_idx_slice = if q_idx_aligned {
            BindingSlice::elements(&dsa_scratch.q_idx_batch, r * q_idx_dim, q_idx_dim)
                .map_err(map)?
        } else {
            BindingSlice::elements(
                &dsa_scratch.q_idx_wave,
                local_i * dsa_scratch.q_idx_stride,
                q_idx_dim,
            )
            .map_err(map)?
        };
        let w_head_slice = if w_head_aligned {
            BindingSlice::elements(&dsa_scratch.w_head_batch, r * dsa_heads, dsa_heads)
                .map_err(map)?
        } else {
            BindingSlice::elements(
                &dsa_scratch.w_head_wave,
                local_i * dsa_scratch.w_head_stride,
                dsa_heads,
            )
            .map_err(map)?
        };
        let scores_slice = BindingSlice::elements(
            &dsa_scratch.scores_wave,
            local_i * dsa_scratch.score_stride,
            seq_len,
        )
        .map_err(map)?;
        let score_params = DsaIndexScoreParams {
            seq_len: seq_u32,
            index_n_heads: dsa_refs.spec.index_n_heads,
            index_head_dim: dsa_refs.spec.index_head_dim,
            use_fp8_cache: 0,
        };
        cmd.dispatch_with(
            sparse.score.as_ref(),
            Dispatch::x(seq_u32.max(1).div_ceil(DSA_WORKGROUP_SIZE)),
            &[
                &q_idx_slice,
                &w_head_slice,
                dsa_refs.k_cache.as_ref(),
                &dsa_scratch.dummy_fp8,
                &dsa_scratch.dummy_scales,
                &scores_slice,
            ],
            bytemuck::bytes_of(&score_params),
        )
        .map_err(map)?;
    }
    cmd.barrier_compute().map_err(map)?;

    for local_i in 0..wave_len {
        let r = wave_start + local_i;
        let seq_len = past_len + r + 1;
        let seq_u32 = dim_u32(seq_len, "dsa seq_len")?;
        let eff_topk = dsa_refs.spec.effective_topk(seq_len).max(1);
        let scores_slice = BindingSlice::elements(
            &dsa_scratch.scores_wave,
            local_i * dsa_scratch.score_stride,
            seq_len,
        )
        .map_err(map)?;
        let out_pos_slice = BindingSlice::elements(
            &dsa_scratch.out_pos_wave,
            local_i * dsa_scratch.topk_stride,
            eff_topk,
        )
        .map_err(map)?;
        let topk_params = DsaTopkSelectParams {
            seq_len: seq_u32,
            index_topk: dsa_refs.spec.index_topk,
            block_granularity: 1,
            pad0: 0,
        };
        cmd.dispatch_with(
            sparse.topk.as_ref(),
            Dispatch::x(1),
            &[&scores_slice, &out_pos_slice],
            bytemuck::bytes_of(&topk_params),
        )
        .map_err(map)?;
    }
    cmd.barrier_compute().map_err(map)
}
