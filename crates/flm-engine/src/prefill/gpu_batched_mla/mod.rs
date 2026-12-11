//! Batched Multi-Head Latent Attention (`MLA`) for GPU chunked prefill (`L170.B.2`, `L180.A`, `L180.E`).
//!
//! Records MLA prefill in blocks of up to [`MLA_BATCH_TOKENS`] tokens via tiled 4-bit GEMMs,
//! compact Q4 absorbed attention (`dense_chunk_tokens < 170`), or lazy-materialized expanded
//! attention (`dense_chunk_tokens >= 170`, including dense prefix rows when `DSA` is attached).

mod dsa;
mod mrope;
mod tiled_kernels;

use std::sync::{Arc, Mutex};

use dsa::{
    MlaDsaBatchScratch, MlaDsaLayerRefs, MlaDsaSparseKernels, MlaSparseDecodeKernel,
    record_mla_block_attention, record_mla_block_dsa_prefill,
};
pub use dsa::{batched_dsa_sparse_waves_total, reset_batched_dsa_sparse_waves_total};
use flm_common::LayerIdx;
use flm_model::{
    AttentionModule,
    model::{
        LayerState, Model,
        graph_weights::{AttentionWeights, MlaWeights},
    },
    modules::{FusedAddRmsNormBindings, mla::MlaAttention},
};
use flm_ops::kernels::{
    ELEMENTWISE_WORKGROUP_SIZE, elementwise::ElementwiseParams, mla::MlaPrefillAbsorbedParams,
};
use gpu_compute::{
    BindingSlice, CommandStream, ComputeDevice, ComputeKernel, Dispatch, TypedBuffer,
};
pub(crate) use mrope::get_or_compile_mrope_rotary_kernel;
use mrope::record_mla_rope_and_cache_append;
pub(crate) use tiled_kernels::prewarm_mla_tiled_kernels;
use tiled_kernels::{
    MLA_PREFILL_TILE_Q, get_or_compile_mla_tiled_dense_kernels, get_or_compile_mla_tiled_q4_kernel,
};

use super::{
    batched_gemm::{
        WeightRows, gemm_compatible, max_lora_rank, record_batched_lora_delta, record_gemm_4bit,
    },
    gpu_batched::GpuPrefillScratch,
    gpu_batched_kda::record_chunk_routers,
    gpu_batched_mlp::GpuChunkExecEnv,
};
use crate::{decode::helpers::map_compute_error, state::SessionState};

/// Tokens recorded per batched MLA block.
pub const MLA_BATCH_TOKENS: usize = 128;

/// Storage-buffer offset alignment assumed when a device reports none (the WebGPU default).
pub(super) const FALLBACK_STORAGE_OFFSET_ALIGNMENT: u64 = 256;
const ERR_EXPANDED_KV_MUTEX_POISONED: &str = "MLA expanded_kv scratch mutex poisoned";
const ERR_RETIRED_EXPANDED_KV_MUTEX_POISONED: &str =
    "MLA retired expanded_kv scratch mutex poisoned";

static BATCHED_MLA_BLOCKS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static BATCHED_MLA_EXPANDED_BLOCKS_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of MLA token blocks recorded through the batched prefill path since start-up or the
/// last [`reset_batched_mla_blocks_total`].
#[must_use]
pub fn batched_mla_blocks_total() -> u64 {
    BATCHED_MLA_BLOCKS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`batched_mla_blocks_total`] to zero.
pub fn reset_batched_mla_blocks_total() {
    BATCHED_MLA_BLOCKS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Number of MLA blocks recorded through `MlaBatchAttnPlan::ExpandedDense` (`T >= 170`) (`L180.E`).
#[must_use]
pub fn batched_mla_expanded_blocks_total() -> u64 {
    BATCHED_MLA_EXPANDED_BLOCKS_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Reset [`batched_mla_expanded_blocks_total`] to zero (`L180.E`).
pub fn reset_batched_mla_expanded_blocks_total() {
    BATCHED_MLA_EXPANDED_BLOCKS_TOTAL.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Maximum per-row dimensions across all MLA layers of a model.
#[derive(Debug, Clone, Copy)]
pub(super) struct MlaMaxDims {
    pub(super) hidden: usize,
    pub(super) q_rank: usize,
    pub(super) q_full: usize,
    pub(super) kv_rank: usize,
    pub(super) rope: usize,
    pub(super) v_full: usize,
    pub(super) expanded_dim: usize,
    pub(super) heads: usize,
    pub(super) lora_rank: usize,
    pub(super) dsa_key_dim: usize,
    pub(super) dsa_q_idx_dim: usize,
    pub(super) dsa_heads: usize,
    pub(super) dsa_topk: usize,
}

impl MlaMaxDims {
    fn from_mla(mla: &MlaAttention) -> Self {
        let (dsa_key_dim, dsa_q_idx_dim, dsa_heads, dsa_topk) = match mla.dsa_indexer.as_ref() {
            Some(indexer) => (
                indexer.spec.key_dim(),
                indexer.spec.query_total_dim(),
                indexer.spec.index_n_heads as usize,
                indexer.spec.index_topk as usize,
            ),
            None => (0, 0, 0, 0),
        };
        Self {
            hidden: mla.hidden_size,
            q_rank: mla.q_a_layernorm.dim,
            q_full: mla.num_heads * mla.qk_head_dim,
            kv_rank: mla.kv_a_layernorm.dim,
            rope: mla.qk_rope_head_dim,
            v_full: mla.num_heads * mla.v_head_dim,
            expanded_dim: mla.num_heads * (mla.qk_nope_head_dim + mla.v_head_dim),
            heads: mla.num_heads,
            lora_rank: max_lora_rank([&mla.q_b_lora, &mla.g_lora, &mla.dense_lora]),
            dsa_key_dim,
            dsa_q_idx_dim,
            dsa_heads,
            dsa_topk,
        }
    }

    fn max(self, other: Self) -> Self {
        Self {
            hidden: self.hidden.max(other.hidden),
            q_rank: self.q_rank.max(other.q_rank),
            q_full: self.q_full.max(other.q_full),
            kv_rank: self.kv_rank.max(other.kv_rank),
            rope: self.rope.max(other.rope),
            v_full: self.v_full.max(other.v_full),
            expanded_dim: self.expanded_dim.max(other.expanded_dim),
            heads: self.heads.max(other.heads),
            lora_rank: self.lora_rank.max(other.lora_rank),
            dsa_key_dim: self.dsa_key_dim.max(other.dsa_key_dim),
            dsa_q_idx_dim: self.dsa_q_idx_dim.max(other.dsa_q_idx_dim),
            dsa_heads: self.dsa_heads.max(other.dsa_heads),
            dsa_topk: self.dsa_topk.max(other.dsa_topk),
        }
    }
}

/// Device scratch for one batched MLA block of up to `rows` tokens, sized for the largest MLA
/// layer of a model.
#[derive(Debug)]
pub(crate) struct MlaBatchScratch {
    pub(crate) rows: usize,
    pub(super) max_expanded_dim: usize,
    pub(super) normed: TypedBuffer<f32>,
    pub(super) q_a: TypedBuffer<f32>,
    pub(super) q_normed: TypedBuffer<f32>,
    pub(super) q_full: TypedBuffer<f32>,
    pub(super) kv_latent: TypedBuffer<f32>,
    pub(super) kv_latent_normed: TypedBuffer<f32>,
    pub(super) k_pe: TypedBuffer<f32>,
    pub(super) attn_out: TypedBuffer<f32>,
    pub(super) head_gate: TypedBuffer<f32>,
    pub(super) lora_mid: Option<TypedBuffer<f32>>,
    dsa: Option<MlaDsaBatchScratch>,
    /// Per-session lazily grown expanded K/V scratch buffer (`MlaBatchAttnPlan::ExpandedDense`),
    /// kept alive across command recording and execution rather than shared across sessions.
    expanded_kv: Mutex<Option<Arc<TypedBuffer<f32>>>>,
    /// Previously allocated `expanded_kv` buffers retained until the owning command stream finishes
    /// waiting on the GPU, preventing use-after-free if capacity grows mid-chunk.
    retired_expanded_kv: Mutex<Vec<Arc<TypedBuffer<f32>>>>,
}

impl MlaBatchScratch {
    /// Allocate the scratch for blocks of up to `rows` tokens (capped at [`MLA_BATCH_TOKENS`]),
    /// or `None` when `model` has no MLA layer or `rows` is zero.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a device allocation fails.
    pub(crate) fn for_model(model: &Model, rows: usize) -> flm_common::Result<Option<Self>> {
        let rows = rows.min(MLA_BATCH_TOKENS);
        if rows == 0 {
            return Ok(None);
        }
        let dims = model
            .layers
            .iter()
            .filter_map(|layer| match &layer.attention {
                AttentionModule::Mla(mla) => Some(MlaMaxDims::from_mla(mla)),
                AttentionModule::Kda(_)
                | AttentionModule::Gqa(_)
                | AttentionModule::Mamba2(_)
                | AttentionModule::Rwkv7(_) => None,
            })
            .reduce(MlaMaxDims::max);
        let Some(dims) = dims else {
            return Ok(None);
        };
        let ctx = model.context.as_ref();
        let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
        let alloc =
            |row_len: usize| TypedBuffer::<f32>::storage(ctx, (rows * row_len).max(1)).map_err(map);
        let lora_mid = (dims.lora_rank > 0)
            .then(|| alloc(dims.lora_rank))
            .transpose()?;
        let dsa = if dims.dsa_key_dim > 0 {
            Some(MlaDsaBatchScratch::allocate(model, rows, &dims)?)
        } else {
            None
        };
        Ok(Some(Self {
            rows,
            max_expanded_dim: dims.expanded_dim,
            normed: alloc(dims.hidden)?,
            q_a: alloc(dims.q_rank)?,
            q_normed: alloc(dims.q_rank)?,
            q_full: alloc(dims.q_full)?,
            kv_latent: alloc(dims.kv_rank)?,
            kv_latent_normed: alloc(dims.kv_rank)?,
            k_pe: alloc(dims.rope)?,
            attn_out: alloc(dims.v_full)?,
            head_gate: alloc(dims.heads)?,
            lora_mid,
            dsa,
            expanded_kv: Mutex::new(None),
            retired_expanded_kv: Mutex::new(Vec::new()),
        }))
    }

    pub(super) fn acquire_expanded_kv(
        &self,
        device: &Arc<dyn ComputeDevice>,
        model: &Model,
        needed_elems: usize,
    ) -> flm_common::Result<Arc<TypedBuffer<f32>>> {
        let mut guard = self.expanded_kv.lock().map_err(|err| {
            flm_common::Error::Compute(format!("{ERR_EXPANDED_KV_MUTEX_POISONED}: {err}"))
        })?;
        if let Some(ref existing) = *guard
            && existing.len() >= needed_elems
        {
            return Ok(Arc::clone(existing));
        }
        let allocated = Arc::new(
            TypedBuffer::<f32>::storage(device.as_ref(), needed_elems.max(1))
                .map_err(|e| map_compute_error(model, &e))?,
        );
        if let Some(previous) = guard.replace(Arc::clone(&allocated)) {
            let mut retired = self.retired_expanded_kv.lock().map_err(|err| {
                flm_common::Error::Compute(format!(
                    "{ERR_RETIRED_EXPANDED_KV_MUTEX_POISONED}: {err}"
                ))
            })?;
            retired.push(previous);
        }
        drop(guard);
        Ok(allocated)
    }

    /// Releases any replaced `expanded_kv` scratch buffers once the owning GPU command stream
    /// has completed execution (`cmd.wait()`).
    pub(crate) fn clear_retired_expanded_kv(&self) {
        match self.retired_expanded_kv.lock() {
            Ok(mut retired) => retired.clear(),
            Err(poisoned) => {
                tracing::warn!("{ERR_RETIRED_EXPANDED_KV_MUTEX_POISONED}: {poisoned}");
                poisoned.into_inner().clear();
            }
        }
    }

    /// Returns the byte footprint of any cached `expanded_kv` prefill scratch buffer held on `self` (`L195.B`).
    #[must_use]
    pub(crate) fn cached_expanded_kv_bytes(&self) -> usize {
        let guard = match self.expanded_kv.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        match guard.as_ref() {
            Some(buf) => match usize::try_from(buf.size_bytes()) {
                Ok(bytes) => bytes,
                Err(err) => {
                    tracing::debug!(error = %err, "expanded_kv scratch size_bytes overflowed usize");
                    usize::MAX
                }
            },
            None => 0,
        }
    }
}

/// Returns the byte footprint of any cached MLA `expanded_kv` buffer inside `scratch` (`L195.B`).
#[must_use]
pub(crate) fn prefill_scratch_expanded_kv_bytes(scratch: &GpuPrefillScratch) -> usize {
    scratch
        .mla_batch
        .as_ref()
        .map_or(0, MlaBatchScratch::cached_expanded_kv_bytes)
}

/// Byte alignment the device requires for storage-buffer binding offsets.
pub(super) fn storage_offset_alignment(model: &Model) -> u64 {
    match model.context.caps().min_storage_buffer_offset_alignment {
        0 => FALLBACK_STORAGE_OFFSET_ALIGNMENT,
        device_alignment => device_alignment,
    }
}

pub(super) enum MlaKernelHandle<'a> {
    Borrowed(&'a dyn ComputeKernel),
    Owned(Arc<dyn ComputeKernel>),
}

impl MlaKernelHandle<'_> {
    fn as_kernel(&self) -> &dyn ComputeKernel {
        match self {
            Self::Borrowed(k) => *k,
            Self::Owned(k) => k.as_ref(),
        }
    }
}

pub(super) enum MlaBatchAttnPlan<'a> {
    AbsorbedQ4 {
        kernel: MlaKernelHandle<'a>,
        w_q: &'a dyn gpu_compute::Binding,
        packed_sb: &'a dyn gpu_compute::Binding,
        tile_q: u32,
    },
    AbsorbedDense {
        kernel: MlaKernelHandle<'a>,
        kv_b_dense: &'a TypedBuffer<f32>,
        tile_q: u32,
    },
    ExpandedDense {
        kv_b_proj: MlaKernelHandle<'a>,
        prefill_expanded: MlaKernelHandle<'a>,
        kv_b_dense: &'a TypedBuffer<f32>,
        expanded_kv: Arc<TypedBuffer<f32>>,
        tile_q: u32,
    },
}

/// Everything resolved for one MLA layer before recording.
pub(super) struct MlaLayerRefs<'a> {
    pub(super) mla: &'a MlaAttention,
    pub(super) weights: &'a MlaWeights,
    pub(super) input_norm: &'a TypedBuffer<f32>,
    pub(super) post_attention_norm: &'a TypedBuffer<f32>,
    pub(super) kv_cache: &'a TypedBuffer<f32>,
    pub(super) cached_tokens: usize,
    pub(super) kv_latent_rows: WeightRows<'a>,
    pub(super) k_pe_rows: WeightRows<'a>,
    pub(super) attn_plan: MlaBatchAttnPlan<'a>,
    dsa: Option<MlaDsaLayerRefs<'a>>,
}

fn mla_optional_weights_match(mla: &MlaAttention, weights: &MlaWeights) -> bool {
    let model_flags = (
        mla.g_proj.is_some(),
        mla.q_b_lora.is_some(),
        mla.g_lora.is_some(),
        mla.dense_lora.is_some(),
    );
    let gpu_flags = (
        weights.g.is_some(),
        weights.q_b_lora.is_some(),
        weights.g_lora.is_some(),
        weights.dense_lora.is_some(),
    );
    model_flags == gpu_flags && !(weights.g_lora.is_some() && weights.g.is_none())
}

fn resolve_mla_attn_plan<'a>(
    model: &Model,
    block: &MlaBatchScratch,
    mla: &MlaAttention,
    weights: &'a MlaWeights,
    (use_q4_absorbed, use_expanded_dense, total_after): (bool, bool, usize),
) -> flm_common::Result<Option<MlaBatchAttnPlan<'a>>> {
    if let (true, Some(kv_b)) = (use_q4_absorbed, weights.kv_b.as_ref()) {
        let tiled_q4 = get_or_compile_mla_tiled_q4_kernel(&model.context)?;
        return Ok(Some(MlaBatchAttnPlan::AbsorbedQ4 {
            kernel: MlaKernelHandle::Owned(tiled_q4),
            w_q: kv_b.w_q.as_ref(),
            packed_sb: kv_b.packed_sb.as_ref(),
            tile_q: MLA_PREFILL_TILE_Q,
        }));
    }
    if use_expanded_dense {
        let tiled = get_or_compile_mla_tiled_dense_kernels(&model.context)?;
        let kv_b_dense = weights
            .kv_b_dense
            .get_or_upload(model.context.as_ref(), mla)?;
        let layer_exp_dim = mla.num_heads * (mla.qk_nope_head_dim + mla.v_head_dim);
        let expanded_elems = total_after.saturating_mul(block.max_expanded_dim.max(layer_exp_dim));
        let expanded_kv = block.acquire_expanded_kv(&model.context, model, expanded_elems)?;
        return Ok(Some(MlaBatchAttnPlan::ExpandedDense {
            kv_b_proj: MlaKernelHandle::Owned(tiled.kv_b_proj),
            prefill_expanded: MlaKernelHandle::Owned(tiled.prefill_expanded),
            kv_b_dense,
            expanded_kv,
            tile_q: MLA_PREFILL_TILE_Q,
        }));
    }
    let (kernel, tile_q): (MlaKernelHandle<'_>, u32) =
        if let Some(ref custom) = weights.custom_kernels {
            let Some(ref k) = custom.prefill_absorbed else {
                return Ok(None);
            };
            (MlaKernelHandle::Borrowed(k.as_ref()), 1)
        } else if mla.is_standard_dims() {
            let tiled = get_or_compile_mla_tiled_dense_kernels(&model.context)?;
            (
                MlaKernelHandle::Owned(tiled.prefill_absorbed),
                MLA_PREFILL_TILE_Q,
            )
        } else {
            return Ok(None);
        };
    let kv_b_dense = weights
        .kv_b_dense
        .get_or_upload(model.context.as_ref(), mla)?;
    Ok(Some(MlaBatchAttnPlan::AbsorbedDense {
        kernel,
        kv_b_dense,
        tile_q,
    }))
}

fn resolve_mla_layer<'a>(
    env: &GpuChunkExecEnv<'a>,
    state: &'a SessionState,
    block: &MlaBatchScratch,
    idx: LayerIdx,
) -> flm_common::Result<Option<MlaLayerRefs<'a>>> {
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let Some(layer) = model.layers.get(idx.get()) else {
        return Ok(None);
    };
    let AttentionModule::Mla(mla) = &layer.attention else {
        return Ok(None);
    };
    let is_cpu = kernels
        .mla_decode
        .as_any()
        .is::<flm_ops::device::cpu::CpuKernel>();
    if is_cpu || kernels.dtype != flm_common::DType::F32 {
        return Ok(None);
    }
    let q_rank = mla.q_a_layernorm.dim;
    let kv_rank = mla.kv_a_layernorm.dim;
    let rope_dim = mla.qk_rope_head_dim;
    let latent_dim = kv_rank + rope_dim;
    let q_full_dim = mla.num_heads * mla.qk_head_dim;
    let v_full_dim = mla.num_heads * mla.v_head_dim;
    let shapes_valid = mla.q_a_proj.in_features == mla.hidden_size
        && mla.q_a_proj.out_features == q_rank
        && mla.q_b_proj.in_features == q_rank
        && mla.q_b_proj.out_features == q_full_dim
        && mla.kv_a_proj_with_mqa.in_features == mla.hidden_size
        && mla.kv_a_proj_with_mqa.out_features == latent_dim
        && mla.dense.in_features == v_full_dim
        && mla.dense.out_features == mla.hidden_size
        && mla.g_proj.as_ref().is_none_or(|g| {
            gemm_compatible(g)
                && g.in_features == mla.hidden_size
                && g.out_features == mla.num_heads
        });
    let projections = [
        &mla.q_a_proj,
        &mla.q_b_proj,
        &mla.kv_a_proj_with_mqa,
        &mla.dense,
    ];
    if !shapes_valid || !projections.into_iter().all(gemm_compatible) {
        return Ok(None);
    }
    let layer_weights = env.gpu.weights.layer(idx)?;
    let AttentionWeights::Mla(weights) = &layer_weights.attention else {
        return Ok(None);
    };
    let lora_fits = [&weights.q_b_lora, &weights.g_lora, &weights.dense_lora]
        .into_iter()
        .flatten()
        .all(|l| {
            block
                .lora_mid
                .as_ref()
                .is_some_and(|buf| buf.len() >= block.rows.saturating_mul(l.rank as usize))
        });
    if !mla_optional_weights_match(mla, weights) || !lora_fits {
        return Ok(None);
    }
    let Some(LayerState::Mla(cache)) = state.model_state.layers.get(idx.get()) else {
        return Ok(None);
    };
    if cache.precision == flm_common::KvPrecision::WhtKv4
        || (cache.indexer_cache.is_some() && mla.dsa_indexer.is_none())
        || cache.token_dims() != mla.token_dims()
    {
        return Ok(None);
    }
    let Some(kv_cache) = cache.device_buffer() else {
        return Ok(None);
    };
    let cached_tokens = cache.len();
    let total_after = cached_tokens.saturating_add(env.m_len);
    if total_after > cache.max_seq_len || total_after.saturating_mul(latent_dim) > kv_cache.len() {
        return Ok(None);
    }

    let dense_chunk_tokens = match mla.dsa_indexer.as_ref() {
        Some(indexer) if !indexer.spec.is_dense_at(total_after) => (indexer.spec.index_topk
            as usize)
            .saturating_sub(cached_tokens)
            .min(env.m_len),
        Some(_) | None => env.m_len,
    };
    let can_standard_plan =
        mla.kv_b_lora.is_none() && weights.custom_kernels.is_none() && mla.is_standard_dims();
    let use_expanded_dense =
        can_standard_plan && dense_chunk_tokens >= flm_common::MLA_CROSSOVER_QUERY_COUNT;
    let use_q4_absorbed = !use_expanded_dense && can_standard_plan && weights.kv_b.is_some();

    let dsa = if let Some(ref indexer) = mla.dsa_indexer {
        if mla.kv_b_lora.is_some() {
            return Ok(None);
        }
        let Some(ref dsa_scratch) = block.dsa else {
            return Ok(None);
        };
        let key_dim = indexer.spec.key_dim();
        let indexer_k_buf =
            cache.ensure_device_indexer_k_buffer(model.context.as_ref(), key_dim)?;
        if total_after.saturating_mul(key_dim) > indexer_k_buf.len() {
            return Ok(None);
        }
        let sparse = if indexer.spec.is_dense_at(total_after) {
            None
        } else {
            if total_after > dsa_scratch.score_cap {
                return Ok(None);
            }
            let (score, topk) = indexer.get_or_compile_kernels(model.context.as_ref())?;
            let decode_dsa = if use_q4_absorbed {
                let q4 = flm_ops::kernels::mla::get_or_compile_mla_q4_kernels(&model.context)?;
                MlaSparseDecodeKernel::Q4(q4.decode_dsa)
            } else {
                match weights.custom_kernels.as_ref() {
                    Some(custom) => MlaSparseDecodeKernel::Dense(custom.decode_dsa.as_ref()),
                    None => MlaSparseDecodeKernel::Dense(kernels.mla_decode_dsa.as_ref()),
                }
            };
            Some(MlaDsaSparseKernels {
                score,
                topk,
                decode_dsa,
            })
        };
        Some(MlaDsaLayerRefs {
            spec: indexer.spec,
            k_cache: indexer_k_buf,
            sparse,
        })
    } else {
        None
    };

    let Some(attn_plan) = resolve_mla_attn_plan(
        model,
        block,
        mla,
        weights,
        (use_q4_absorbed, use_expanded_dense, total_after),
    )?
    else {
        return Ok(None);
    };

    let alignment = storage_offset_alignment(model);
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let (Some(kv_latent_rows), Some(k_pe_rows)) = (
        WeightRows::new(&weights.kv_a, (0, kv_rank), mla.hidden_size, alignment).map_err(map)?,
        WeightRows::new(
            &weights.kv_a,
            (kv_rank, rope_dim),
            mla.hidden_size,
            alignment,
        )
        .map_err(map)?,
    ) else {
        return Ok(None);
    };
    Ok(Some(MlaLayerRefs {
        mla,
        weights,
        input_norm: &layer_weights.input_norm,
        post_attention_norm: &layer_weights.post_attention_norm,
        kv_cache,
        cached_tokens,
        kv_latent_rows,
        k_pe_rows,
        attn_plan,
        dsa,
    }))
}

pub(super) fn view<'b>(
    model: &Model,
    buf: &'b TypedBuffer<f32>,
    offset: usize,
    len: usize,
) -> flm_common::Result<BindingSlice<'b>> {
    BindingSlice::elements(buf, offset, len).map_err(|e| map_compute_error(model, &e))
}

pub(super) fn dim_u32(val: usize, name: &str) -> flm_common::Result<u32> {
    u32::try_from(val).map_err(|e| flm_common::Error::InvalidShape(format!("MLA {name}: {e}")))
}

pub(super) fn dispatch_mla_plan_slice(
    cmd: &mut CommandStream,
    model: &Model,
    refs: &MlaLayerRefs<'_>,
    (q_slice, kv_slice, attn_slice): (&BindingSlice<'_>, &BindingSlice<'_>, &BindingSlice<'_>),
    (past_len, rows): (usize, usize),
    expanded_up_to: &mut usize,
) -> flm_common::Result<()> {
    let mla = refs.mla;
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let heads_u32 = dim_u32(mla.num_heads, "num_heads")?;
    let rows_u32 = dim_u32(rows, "rows")?;
    let absorbed_params = MlaPrefillAbsorbedParams {
        past_len: dim_u32(past_len, "past_len")?,
        num_tokens: rows_u32,
        num_heads: heads_u32,
        scale: mla.scale,
    };
    match &refs.attn_plan {
        MlaBatchAttnPlan::AbsorbedQ4 {
            kernel,
            w_q,
            packed_sb,
            tile_q,
        } => {
            cmd.dispatch_with(
                kernel.as_kernel(),
                Dispatch::new(heads_u32, rows_u32.div_ceil((*tile_q).max(1)), 1),
                &[q_slice, kv_slice, *w_q, *packed_sb, attn_slice],
                bytemuck::bytes_of(&absorbed_params),
            )
            .map_err(map)?;
        }
        MlaBatchAttnPlan::AbsorbedDense {
            kernel,
            kv_b_dense,
            tile_q,
        } => {
            cmd.dispatch_with(
                kernel.as_kernel(),
                Dispatch::new(heads_u32, rows_u32.div_ceil((*tile_q).max(1)), 1),
                &[q_slice, kv_slice, *kv_b_dense, attn_slice],
                bytemuck::bytes_of(&absorbed_params),
            )
            .map_err(map)?;
        }
        MlaBatchAttnPlan::ExpandedDense {
            kv_b_proj,
            prefill_expanded,
            kv_b_dense,
            expanded_kv,
            tile_q,
        } => {
            let eff_tile_q = (*tile_q).max(1);
            let total_seq = past_len + rows;
            let latent_dim = mla.kv_a_layernorm.dim + mla.qk_rope_head_dim;
            let exp_dim = mla.num_heads * (mla.qk_nope_head_dim + mla.v_head_dim);
            let exp_dim_u32 = dim_u32(exp_dim, "total_expanded_dim")?;
            let col_blocks = exp_dim_u32.div_ceil(flm_ops::kernels::mla::MLA_WORKGROUP_SIZE);
            let align = storage_offset_alignment(model);
            let prev = (*expanded_up_to).min(total_seq);
            let kv_off_bytes = (prev * latent_dim * size_of::<f32>()) as u64;
            let exp_off_bytes = (prev * exp_dim * size_of::<f32>()) as u64;
            let (proj_base, proj_rows) = if prev > 0
                && kv_off_bytes.is_multiple_of(align)
                && exp_off_bytes.is_multiple_of(align)
            {
                (prev, total_seq - prev)
            } else {
                (0, total_seq)
            };
            if proj_rows > 0 {
                let proj_rows_u32 = dim_u32(proj_rows, "proj_rows")?;
                let kv_new = view(
                    model,
                    refs.kv_cache,
                    proj_base * latent_dim,
                    proj_rows * latent_dim,
                )?;
                let exp_new = view(
                    model,
                    expanded_kv.as_ref(),
                    proj_base * exp_dim,
                    proj_rows * exp_dim,
                )?;
                let proj_params = MlaPrefillAbsorbedParams {
                    past_len: 0,
                    num_tokens: proj_rows_u32,
                    num_heads: heads_u32,
                    scale: mla.scale,
                };
                cmd.dispatch_with(
                    kv_b_proj.as_kernel(),
                    Dispatch::new(col_blocks, proj_rows_u32.div_ceil(eff_tile_q), 1),
                    &[q_slice, &kv_new, *kv_b_dense, &exp_new],
                    bytemuck::bytes_of(&proj_params),
                )
                .map_err(map)?;
                cmd.barrier_compute().map_err(map)?;
                *expanded_up_to = total_seq;
            }
            let exp_slice = view(model, expanded_kv.as_ref(), 0, total_seq * exp_dim)?;
            cmd.dispatch_with(
                prefill_expanded.as_kernel(),
                Dispatch::new(heads_u32, rows_u32.div_ceil(eff_tile_q), 1),
                &[q_slice, kv_slice, &exp_slice, attn_slice],
                bytemuck::bytes_of(&absorbed_params),
            )
            .map_err(map)?;
            BATCHED_MLA_EXPANDED_BLOCKS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    cmd.barrier_compute().map_err(map)
}

fn record_mla_block(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    scratch: &GpuPrefillScratch,
    (block, refs): (&MlaBatchScratch, &MlaLayerRefs<'_>),
    (layer_idx, start, rows): (usize, usize, usize),
    expanded_up_to: &mut usize,
) -> flm_common::Result<()> {
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let layer = model
        .layers
        .get(layer_idx)
        .ok_or_else(|| flm_common::Error::Config(format!("layer {layer_idx} out of bounds")))?;
    let MlaLayerRefs { mla, weights, .. } = refs;
    let hidden = mla.hidden_size;
    let q_rank = mla.q_a_layernorm.dim;
    let kv_rank = mla.kv_a_layernorm.dim;
    let rope_dim = mla.qk_rope_head_dim;
    let q_full_dim = mla.num_heads * mla.qk_head_dim;
    let v_full_dim = mla.num_heads * mla.v_head_dim;

    let h_rows = view(model, &scratch.h_batch_buf, start * hidden, rows * hidden)?;
    let m_in_rows = view(
        model,
        &scratch.m_in_batch_buf,
        start * hidden,
        rows * hidden,
    )?;
    let normed = view(model, &block.normed, 0, rows * hidden)?;
    let q_a = view(model, &block.q_a, 0, rows * q_rank)?;
    let q_normed = view(model, &block.q_normed, 0, rows * q_rank)?;
    let q_full = view(model, &block.q_full, 0, rows * q_full_dim)?;
    let kv_latent = view(model, &block.kv_latent, 0, rows * kv_rank)?;
    let kv_latent_normed = view(model, &block.kv_latent_normed, 0, rows * kv_rank)?;
    let k_pe = view(model, &block.k_pe, 0, rows * rope_dim)?;
    let attn_out = view(model, &block.attn_out, 0, rows * v_full_dim)?;
    let head_gate = view(model, &block.head_gate, 0, rows * mla.num_heads)?;
    let barrier = |cmd: &mut CommandStream| cmd.barrier_compute().map_err(map);

    layer.input_layernorm.record_rows(
        cmd,
        kernels.rmsnorm.as_ref(),
        &h_rows,
        refs.input_norm,
        &normed,
        rows,
    )?;
    barrier(cmd)?;

    for (gemm_w, dst, out_dim) in [
        ((&weights.q_a).into(), &q_a, q_rank),
        (refs.kv_latent_rows.gemm(), &kv_latent, kv_rank),
        (refs.k_pe_rows.gemm(), &k_pe, rope_dim),
    ] {
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (&normed, gemm_w, dst),
            (rows, out_dim, hidden),
        )?;
    }
    if let Some(ref g_weights) = weights.g {
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (&normed, g_weights.into(), &head_gate),
            (rows, mla.num_heads, hidden),
        )?;
    }
    barrier(cmd)?;
    if let (Some(g_lora), Some(lora_mid)) = (&weights.g_lora, &block.lora_mid) {
        record_batched_lora_delta(
            cmd,
            model,
            kernels,
            g_lora,
            (&normed, lora_mid, &head_gate),
            rows,
        )?;
    }

    mla.q_a_layernorm.record_rows(
        cmd,
        kernels.rmsnorm.as_ref(),
        &q_a,
        &weights.q_a_norm,
        &q_normed,
        rows,
    )?;
    mla.kv_a_layernorm.record_rows(
        cmd,
        kernels.rmsnorm.as_ref(),
        &kv_latent,
        &weights.kv_a_norm,
        &kv_latent_normed,
        rows,
    )?;
    barrier(cmd)?;

    let past_len = refs.cached_tokens + start;
    record_mla_block_dsa_prefill(
        cmd,
        model,
        kernels,
        (block, refs),
        (&normed, &q_normed),
        (past_len, rows),
    )?;

    record_gemm_4bit(
        cmd,
        model,
        kernels,
        (&q_normed, (&weights.q_b).into(), &q_full),
        (rows, q_full_dim, q_rank),
    )?;
    barrier(cmd)?;
    if let (Some(q_b_lora), Some(lora_mid)) = (&weights.q_b_lora, &block.lora_mid) {
        record_batched_lora_delta(
            cmd,
            model,
            kernels,
            q_b_lora,
            (&q_normed, lora_mid, &q_full),
            rows,
        )?;
    }

    record_mla_rope_and_cache_append(
        cmd,
        env,
        block,
        refs,
        (&q_full, &k_pe),
        (start, past_len, rows),
    )?;

    record_mla_block_attention(
        cmd,
        model,
        (block, refs),
        (&q_full, &attn_out),
        (past_len, rows),
        expanded_up_to,
    )?;

    if weights.g.is_some() {
        let total_v_u32 = dim_u32(rows * v_full_dim, "v_elements")?;
        let v_head_f32 = f32::from(
            u16::try_from(mla.v_head_dim)
                .map_err(|e| flm_common::Error::Config(format!("MLA v_head_dim overflow: {e}")))?,
        );
        let gate_params = ElementwiseParams {
            num_elements: total_v_u32,
            alpha: v_head_f32,
        };
        cmd.dispatch_with(
            kernels.gate_head.as_ref(),
            Dispatch::linear(total_v_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
            &[&head_gate, &attn_out],
            bytemuck::bytes_of(&gate_params),
        )
        .map_err(map)?;
        barrier(cmd)?;
    }

    record_gemm_4bit(
        cmd,
        model,
        kernels,
        (&attn_out, (&weights.dense).into(), &normed),
        (rows, hidden, v_full_dim),
    )?;
    barrier(cmd)?;
    if let (Some(dense_lora), Some(lora_mid)) = (&weights.dense_lora, &block.lora_mid) {
        record_batched_lora_delta(
            cmd,
            model,
            kernels,
            dense_lora,
            (&attn_out, lora_mid, &normed),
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
                in_delta: &normed,
                weight: refs.post_attention_norm,
                norm_out: &m_in_rows,
            },
            rows,
        )?;
    barrier(cmd)
}

/// Record the attention of layer `idx` for all `env.m_len` chunk tokens in blocks of
/// [`MLA_BATCH_TOKENS`] when it is an MLA layer the batched recorder covers, then advance the
/// layer's KV cache past the chunk and record `MoE` routers if applicable.
pub(super) fn try_record_batched_mla_attention(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    state: &mut SessionState,
    scratch: &GpuPrefillScratch,
    idx: LayerIdx,
) -> flm_common::Result<bool> {
    let Some(block) = scratch.mla_batch.as_ref() else {
        return Ok(false);
    };
    let min_batch_m = match env.chunk_positions {
        super::gpu_batched_mlp::PrefillChunkPositions::MRope { .. } => 1,
        super::gpu_batched_mlp::PrefillChunkPositions::Linear => 2,
    };
    if scratch.h_tokens.len() > 1 || env.m_len < min_batch_m {
        return Ok(false);
    }
    let Some(refs) = resolve_mla_layer(env, state, block, idx)? else {
        return Ok(false);
    };
    let max_attn_ops = super::gpu_batched_gqa::max_unflushed_attn_elem_ops();
    let eff_window = refs.dsa.as_ref().map_or(0, |d| d.spec.index_topk as usize);
    let mla_dim = refs
        .mla
        .kv_a_layernorm
        .dim
        .saturating_add(refs.mla.qk_rope_head_dim)
        .max(refs.mla.v_head_dim);
    let is_mrope_chunk = matches!(
        env.chunk_positions,
        super::gpu_batched_mlp::PrefillChunkPositions::MRope { .. }
    );
    let block_step = if is_mrope_chunk {
        block.rows.max(1)
    } else {
        super::gpu_batched_gqa::compute_tdr_safe_attention_block_rows(
            block.rows,
            (refs.cached_tokens, env.m_len, eff_window),
            (refs.mla.num_heads, mla_dim),
            (refs.mla.hidden_size, storage_offset_alignment(env.model)),
            max_attn_ops,
        )
    };
    let mut expanded_up_to = 0usize;
    let mut unflushed_ops = 0u64;
    let mut unflushed_rows = 0usize;
    let mut start = 0usize;
    while start < env.m_len {
        let rows = (env.m_len - start).min(block_step);
        let block_ops = super::gpu_batched_gqa::estimate_attention_block_elem_ops(
            refs.cached_tokens.saturating_add(start),
            rows,
            eff_window,
            refs.mla.num_heads,
            mla_dim,
        );
        if unflushed_ops > 0 && unflushed_ops.saturating_add(block_ops) > max_attn_ops {
            super::gpu_batched::flush_chunk_cmd_slice_and_poll_cancel(cmd, env.model)?;
            unflushed_ops = 0;
            unflushed_rows = 0;
        }
        record_mla_block(
            cmd,
            env,
            scratch,
            (block, &refs),
            (idx.get(), start, rows),
            &mut expanded_up_to,
        )?;
        BATCHED_MLA_BLOCKS_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        start += rows;
        unflushed_ops = unflushed_ops.saturating_add(block_ops);
        unflushed_rows = unflushed_rows.saturating_add(rows);
        let hit_slice_boundary = env.m_len > super::gpu_batched::MAX_UNFLUSHED_CHUNK_TOKENS
            && unflushed_rows >= super::gpu_batched::MAX_UNFLUSHED_CHUNK_TOKENS;
        if start < env.m_len
            && (hit_slice_boundary
                || unflushed_ops >= max_attn_ops
                || refs.dsa.as_ref().is_some_and(|d| d.sparse.is_some()))
        {
            super::gpu_batched::flush_chunk_cmd_slice_and_poll_cancel(cmd, env.model)?;
            unflushed_ops = 0;
            unflushed_rows = 0;
        }
    }
    if let Some(LayerState::Mla(cache)) = state.model_state.layers.get_mut(idx.get()) {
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
