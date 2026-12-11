//! GPU / Vulkan execution and peer-to-peer ring forwarding for [`super::layer_range::LocalLayerRangeExecutor`]
//! (`L148.B.2`, `L162.F.1`, `L199.B`).

pub mod demand_pager;
mod gemma4;
mod head_and_prefill;
mod range_state;
pub mod slot_pool;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub use demand_pager::ShardDemandPager;
use flm_common::{Error, LayerIdx, Result};
use flm_model::model::{
    AttentionModule, ForwardParams, GraphWeights, LayerState, MlpModule, Model, ModelState,
    ScratchRegionPool, graph_weights::MlpWeights,
};
use flm_ops::{kernels::norm::NormParams, registry::KernelRegistry};
use flm_stream::SlotPool;
use gpu_compute::{CommandStream, DeviceAlloc, Dispatch, TypedBuffer};
pub use range_state::CheckpointStateSignature;
pub(super) use range_state::SessionCheckpointStore;
pub use slot_pool::{
    MAX_SHARD_SLOT_CHUNKS, ShardSlotPool, ShardSlotSlices, round_clamped_f32_to_i8,
};
pub(super) use slot_pool::{SessionLruMap, evict_all_resident_shard_mmap_pages};
use slot_pool::{capture_kda_snapshots_for_layers, sync_and_clone_kda_snapshot};

use super::{
    LayerRange, RemoteLayerRangeRequest, RemoteLayerRangeResponse,
    layer_range::{ActivationDType, Q8_0_WIRE_BLOCK_ELEMS, RangeModelState},
};

/// Default bounded GPU pre-wake duration budget in milliseconds when explicitly enabled.
pub const DEFAULT_GPU_PREWAKE_BUDGET_MS: u16 = 8;
/// Minimum bounded GPU pre-wake duration budget in milliseconds.
pub const MIN_GPU_PREWAKE_BUDGET_MS: u16 = 1;
/// Maximum bounded GPU pre-wake duration budget in milliseconds.
pub const MAX_GPU_PREWAKE_BUDGET_MS: u16 = 35;
/// Lazily allocated scratch footprint (`4 MiB`) touched by an opt-in GPU pre-wake dispatch.
pub const GPU_PREWAKE_SCRATCH_BYTES: usize = 4 * 1024 * 1024;
const GPU_PREWAKE_NORM_DIM: u32 = 4096;
const GPU_PREWAKE_MAX_ROWS: u32 = 256;
const GPU_PREWAKE_SCRATCH_ELEMS: usize =
    (GPU_PREWAKE_NORM_DIM as usize) * (GPU_PREWAKE_MAX_ROWS as usize);
const GPU_PREWAKE_INIT_VAL: f32 = 0.125;
const GPU_PREWAKE_NORM_EPS: f32 = 1.0e-6;
const GPU_PREWAKE_SWEEP_ITERS: u32 = 4;
pub(super) const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub(super) const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Request header carrying JSON-encoded downstream [`RingHopSpec`]s for daisy-chained peer-to-peer
/// ring forwarding (`Node 0 -> Node 1 -> Node 2 -> ... -> Node N`, `L162.F.1`).
pub const HEADER_FLM_RING_HOPS: &str = "x-flm-ring-hops";

/// Maximum micro-batch size (`batch_tokens = K + 1`) for which GPU workers capture per-token KDA
/// speculative rollback snapshots (`L162.F.4`).
pub const MAX_SPECULATIVE_KDA_SNAPSHOT_BATCH: usize = 16;

/// Alignment headroom in 32-bit words added to per-layer scratch peaks (`64 KiB`).
const RANGE_ARENA_ALIGNMENT_SLACK_WORDS: usize = 16 * 1024;
/// Four `hidden_size` slots reserved at the head of every recorded layer.
const LAYER_HEAD_SCRATCH_SLOTS: usize = 4;
/// Worst-case dense MLP intermediate slot multiplier (`gate` + `up` + optional distinct `act`).
const DENSE_MLP_SCRATCH_SLOTS: usize = 3;
/// Conservative hidden-size multiplier bounding single-token KDA / Mamba-2 / RWKV-7 scratch words.
const RECURRENT_ATTN_SCRATCH_HIDDEN_MULT: usize = 12;
/// SwiGLU clamp threshold below which clamping is disabled (`0.0`).
const SWIGLU_LIMIT_DISABLED: f32 = 0.0;

/// Specification of a downstream remote shard hop in a daisy-chained ring forward (`L162.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RingHopSpec {
    /// Full forward endpoint URL of the downstream peer (`http://host:port/v1/flm/layer-range/forward`).
    pub endpoint: String,
    /// Inclusive starting layer index on that peer.
    pub start_layer: usize,
    /// Exclusive ending layer index on that peer.
    pub end_layer: usize,
    /// Wire activation dtype for that hop.
    pub dtype: ActivationDType,
    /// Optional bearer token for authenticating to the downstream peer.
    pub bearer_token: Option<String>,
}

/// Maximum number of sequence positions retained in [`RangeModelState::kda_snapshots`] per session (`L162.F.4`).
pub(super) const MAX_KDA_SNAPSHOT_POSITIONS: usize = 128;

/// Mutex-guarded mutable GPU scratch buffers for [`GpuLayerRangeResources`] so concurrent sessions
/// (`x-flm-session`) never race on `h_buf` or `arena` (`L162.F.2`).
#[derive(Debug)]
pub(super) struct GpuRangeWorkspace {
    pub(super) h_buf: TypedBuffer<f32>,
    pub(super) arena: TypedBuffer<u32>,
    pub(super) region_pool: ScratchRegionPool,
    pub(super) dummy_logits: TypedBuffer<f32>,
    pub(super) clip_counter_buf: TypedBuffer<u32>,
    pub(super) prewake_scratch: Option<(TypedBuffer<f32>, TypedBuffer<f32>)>,
    pub(super) h_batch_buf: Option<TypedBuffer<f32>>,
    pub(super) head_logits_buf: Option<TypedBuffer<f32>>,
    pub(super) head_logits_batch_buf: Option<TypedBuffer<f32>>,
}

/// Device-resident buffers and compiled kernels for running a [`LayerRange`] on a GPU (`Vulkan` / `WebGPU`).
#[derive(Debug)]
pub struct GpuLayerRangeResources {
    pub(super) kernels: Arc<KernelRegistry>,
    pub(super) weights: Arc<GraphWeights>,
    pub(super) workspace: std::sync::Mutex<GpuRangeWorkspace>,
    pub(super) slot_pool: Option<ShardSlotPool>,
    pub(super) demand_pager: Option<ShardDemandPager>,
    pub(super) arena_words: usize,
    pub(super) gpu_forwards: AtomicU64,
    pub(super) gpu_single_submit_batches: AtomicU64,
    pub(super) prewake_dispatches: AtomicU64,
}

/// Borrowed context for [`GpuLayerRangeResources::execute_gpu_token_steps`].
pub(super) struct GpuTokenStepContext<'a> {
    pub(super) model: &'a Model,
    pub(super) req: &'a RemoteLayerRangeRequest,
    pub(super) ws: &'a mut GpuRangeWorkspace,
    pub(super) local_start: usize,
    pub(super) hidden_size: usize,
}

fn resolve_sub_range_bounds(
    req: &RemoteLayerRangeRequest,
    range_state: &RangeModelState,
) -> Result<(usize, usize)> {
    let local_start = req
        .start_layer
        .checked_sub(range_state.range.start)
        .ok_or_else(|| {
            Error::InvalidArgument(format!(
                "req.start_layer ({}) < served range start ({})",
                req.start_layer, range_state.range.start
            ))
        })?;
    let local_end = req
        .end_layer
        .checked_sub(range_state.range.start)
        .ok_or_else(|| {
            Error::InvalidArgument(format!(
                "req.end_layer ({}) < served range start ({})",
                req.end_layer, range_state.range.start
            ))
        })?;
    if local_start > local_end || local_end > range_state.layers.len() {
        return Err(Error::InvalidArgument(format!(
            "sub-range [{}, {}) out of bounds for served range {:?}",
            req.start_layer, req.end_layer, range_state.range
        )));
    }
    Ok((local_start, local_end))
}

const fn empty_range_model_state(
    sub_layers: Vec<LayerState>,
    kv_precision: flm_common::KvPrecision,
) -> ModelState {
    ModelState {
        layers: sub_layers,
        kv_precision,
        prev_topk: Vec::new(),
        prev_prev_topk: Vec::new(),
        topk_recycle_pool: Vec::new(),
        layer_m_in: Vec::new(),
        h: Vec::new(),
        h_norm: Vec::new(),
        h_attn: Vec::new(),
        m_in: Vec::new(),
        h_mlp: Vec::new(),
        last_hidden: Vec::new(),
        final_normed: Vec::new(),
        ple_tok: Vec::new(),
        ple_proj: Vec::new(),
        ple_gate: Vec::new(),
        qwen4_ple_conv_histories: std::collections::BTreeMap::new(),
        decode_input_token: None,
    }
}

impl GpuLayerRangeResources {
    /// Computes the scratch arena capacity (in 32-bit words) required to execute `range` of `model`
    /// on GPU, incorporating [`crate::gpu_decode_state::GpuDecodeState::required_arena_words_for_model`]
    /// (128-head Split-K MLA partials, fixed `mla.dsa_indexer` scratch) and per-layer peak headroom.
    #[must_use]
    pub fn required_arena_words(model: &Model, range: LayerRange) -> usize {
        let model_base =
            crate::gpu_decode_state::GpuDecodeState::required_arena_words_for_model(model);
        let hidden = model.config.hidden_size;
        let head_words = LAYER_HEAD_SCRATCH_SLOTS.saturating_mul(hidden);
        let mut max_layer_peak = 0usize;
        for layer in model.layers.iter().take(range.end).skip(range.start) {
            if !layer.is_active() {
                continue;
            }
            let attn_words = match &layer.attention {
                AttentionModule::Mla(mla) => {
                    let h = mla.num_heads;
                    let splitk_words = flm_ops::kernels::mla::MLA_SPLITK_MAX_SPLITS
                        .saturating_mul(h)
                        .saturating_mul(flm_ops::kernels::mla::MLA_KV_LORA_RANK.saturating_add(2))
                        .saturating_add(
                            h.saturating_mul(flm_ops::kernels::mla::MLA_LATENT_CACHE_DIM),
                        );
                    let per_head = mla
                        .qk_head_dim
                        .saturating_add(mla.v_head_dim)
                        .saturating_add(1);
                    let gate_w = mla.g_proj.as_ref().map_or(0, |g| g.out_features);
                    let kv_norm_w = if mla.kv_a_layernorm.has_lowrank_gate() {
                        mla.kv_a_layernorm.dim
                    } else {
                        0
                    };
                    let dsa_w = mla.dsa_indexer.as_ref().map_or(0, |idx| {
                        idx.spec
                            .query_total_dim()
                            .saturating_add(idx.spec.index_n_heads as usize)
                            .saturating_add(idx.spec.key_dim().saturating_mul(2))
                    });
                    mla.q_a_proj
                        .out_features
                        .saturating_add(mla.kv_a_proj_with_mqa.out_features)
                        .saturating_add(mla.q_a_layernorm.dim)
                        .saturating_add(gate_w)
                        .saturating_add(kv_norm_w)
                        .saturating_add(dsa_w)
                        .saturating_add(h.saturating_mul(per_head))
                        .saturating_add(splitk_words)
                }
                AttentionModule::Gqa(gqa) => gqa
                    .q_proj
                    .out_features
                    .saturating_add(gqa.k_proj.out_features)
                    .saturating_add(gqa.v_proj.out_features)
                    .saturating_add(gqa.o_proj.in_features)
                    .saturating_add(gqa.num_heads.saturating_mul(2)),
                AttentionModule::Kda(_)
                | AttentionModule::Mamba2(_)
                | AttentionModule::Rwkv7(_) => {
                    hidden.saturating_mul(RECURRENT_ATTN_SCRATCH_HIDDEN_MULT)
                }
            };
            let mlp_words = match &layer.mlp {
                MlpModule::Dense(dense) => {
                    DENSE_MLP_SCRATCH_SLOTS.saturating_mul(dense.intermediate_size)
                }
                MlpModule::Moe(moe) => {
                    let per_slot = moe
                        .moe_intermediate_size
                        .saturating_mul(
                            if moe.swiglu_limit > SWIGLU_LIMIT_DISABLED
                                || moe.effective_swiglu_variant().is_custom()
                                || moe.has_expert_biases()
                            {
                                4
                            } else {
                                2
                            },
                        )
                        .saturating_add(moe.hidden_size);
                    moe.num_experts
                        .saturating_add(moe.top_k.saturating_mul(2))
                        .saturating_add(moe.shared_gate_proj.out_features.saturating_mul(3))
                        .saturating_add(moe.top_k.saturating_mul(per_slot))
                        .saturating_add(moe.moe_intermediate_size.saturating_add(moe.hidden_size))
                }
            };
            let peak = head_words
                .saturating_add(attn_words)
                .saturating_add(mlp_words)
                .saturating_add(RANGE_ARENA_ALIGNMENT_SLACK_WORDS);
            max_layer_peak = max_layer_peak.max(peak);
        }
        model_base.max(max_layer_peak)
    }

    /// Initializes GPU kernels, sparse layer weights, and activation scratch buffers when `model.context`
    /// is a non-CPU [`gpu_compute::ComputeDevice`] (`Vulkan` or `WebGPU`).
    ///
    /// Returns `Ok(None)` when `model.context` is a CPU device.
    ///
    /// # Errors
    /// Returns [`Error`] if kernel compilation, sparse graph weight upload, or scratch allocation fails.
    pub fn try_new(model: &Model, range: LayerRange) -> Result<Option<Self>> {
        Self::try_new_with_slot_pool(model, range, None)
    }

    /// Initializes GPU kernels, sparse layer weights, activation scratch buffers, and an optional
    /// per-shard `StreamedExperts` [`SlotPool`] (`L199.B`, `L203.G`).
    ///
    /// Prewarms active-layer dynamic kernels (`norm_lowrank_gated`, `mul_sigmoid`,
    /// `clamped_swiglu`, `qmv_affine8`) to avoid cold shader compile stalls on first request.
    ///
    /// # Errors
    /// Returns [`Error`] if kernel compilation, weight upload, scratch allocation, or slot pool
    /// validation fails.
    pub fn try_new_with_slot_pool(
        model: &Model,
        range: LayerRange,
        slot_pool: Option<Arc<dyn SlotPool>>,
    ) -> Result<Option<Self>> {
        if model.context.as_any().is::<flm_ops::CpuDevice>() {
            return Ok(None);
        }
        for idx in range.start..range.end {
            let Some(layer) = model.layers.get(idx) else {
                return Err(Error::Config(format!("layer {idx} out of bounds")));
            };
            if !layer.is_active() {
                return Err(Error::Config(format!(
                    "layer {idx} is inactive on this node (loaded with sparse ActiveLayerMask)"
                )));
            }
        }
        let shard_slot_pool = slot_pool
            .map(|pool| ShardSlotPool::new(model, pool))
            .transpose()?;
        let kernels = model.ensure_kernels()?;
        let weights = model.ensure_graph_weights()?;
        if model.gemma4_ext.is_some() && weights.gemma4().is_none() {
            tracing::warn!(
                start = range.start,
                end = range.end,
                "Model carries gemma4_ext on a GPU device but GraphWeights::gemma4() was not uploaded"
            );
            return Err(Error::Config(
                "Gemma-4 GPU layer-range init requires uploaded GraphWeights::gemma4()".to_owned(),
            ));
        }
        if shard_slot_pool.is_none() {
            for idx in range.start..range.end {
                let lw = weights.layer(LayerIdx::new(idx))?;
                if matches!(&lw.mlp, MlpWeights::Moe(moe) if moe.is_streaming) {
                    return Err(Error::Config(format!(
                        "layer {idx} uses streamed MoE experts with dummy static buffers; attach a ShardSlotPool via try_new_with_slot_pool or increase per-shard residency budget so all experts are resident"
                    )));
                }
            }
        }
        head_and_prefill::prewarm_active_layer_dynamic_kernels(model, range, kernels.as_ref());
        gemma4::prewarm_gemma4_range_kernels(model, range, kernels.as_ref());
        let ctx = model.context.as_ref();
        let hidden_size = model.config.hidden_size.max(1);
        let arena_words = Self::required_arena_words(model, range);
        let h_buf = ctx
            .storage::<f32>(hidden_size)
            .map_err(|e| Error::Compute(format!("layer-range GPU h_buf alloc failed: {e}")))?;
        let arena = ctx
            .storage::<u32>(arena_words)
            .map_err(|e| Error::Compute(format!("layer-range GPU arena alloc failed: {e}")))?;
        let dummy_logits = ctx.storage::<f32>(1).map_err(|e| {
            Error::Compute(format!("layer-range GPU dummy_logits alloc failed: {e}"))
        })?;
        let clip_counter_buf = ctx.storage_from(&[0u32]).map_err(|e| {
            Error::Compute(format!("layer-range GPU clip_counter alloc failed: {e}"))
        })?;
        Ok(Some(Self {
            kernels,
            weights,
            workspace: std::sync::Mutex::new(GpuRangeWorkspace {
                h_buf,
                arena,
                region_pool: ScratchRegionPool::new(),
                dummy_logits,
                clip_counter_buf,
                prewake_scratch: None,
                h_batch_buf: None,
                head_logits_buf: None,
                head_logits_batch_buf: None,
            }),
            slot_pool: shard_slot_pool,
            demand_pager: None,
            arena_words,
            gpu_forwards: AtomicU64::new(0),
            gpu_single_submit_batches: AtomicU64::new(0),
            prewake_dispatches: AtomicU64::new(0),
        }))
    }

    /// Attaches a validated per-shard `StreamedExperts` [`SlotPool`] to this GPU resource bundle
    /// (`L199.B`).
    ///
    /// # Errors
    /// Returns [`Error`] if `model` has no [`flm_common::ExpertBundleLayout`], `pool` geometry is
    /// incompatible, or allocating the device `expert_to_slot_buf` LUT fails.
    pub fn with_slot_pool(mut self, model: &Model, pool: Arc<dyn SlotPool>) -> Result<Self> {
        self.slot_pool = Some(ShardSlotPool::new(model, pool)?);
        Ok(self)
    }

    /// Borrows the configured per-shard [`ShardSlotPool`], or `None` when weights are fully resident.
    #[must_use]
    pub const fn slot_pool(&self) -> Option<&ShardSlotPool> {
        self.slot_pool.as_ref()
    }

    /// Assignable expert slot capacity of the attached shard [`ShardSlotPool`], or `None` when
    /// running fully resident (`L199.B`).
    #[must_use]
    pub fn slot_pool_capacity(&self) -> Option<usize> {
        self.slot_pool.as_ref().map(ShardSlotPool::num_slots)
    }

    /// Number of opt-in GPU pre-wake dispatches submitted on this worker.
    #[must_use]
    pub fn prewake_dispatches_total(&self) -> u64 {
        self.prewake_dispatches.load(Ordering::Relaxed)
    }

    /// Returns `true` when the lazy `4 MiB` GPU pre-wake scratch buffer has been allocated.
    #[must_use]
    pub fn has_prewake_scratch(&self) -> bool {
        match self.workspace.lock() {
            Ok(ws) => ws.prewake_scratch.is_some(),
            Err(err) => {
                tracing::warn!(error = %err, "layer-range GPU workspace poisoned in has_prewake_scratch");
                false
            }
        }
    }

    /// Submits one bounded `rmsnorm_inplace` sweep over a lazily cached `4 MiB` device scratch
    /// buffer (`budget_ms` clamped to `1..=35` ms) to lift GPU/memory DVFS clocks without touching
    /// model weights or KV/recurrent state.
    #[must_use]
    pub fn prewake_gpu(
        &self,
        device: &Arc<dyn gpu_compute::ComputeDevice>,
        budget_ms: u16,
    ) -> bool {
        let clamped_ms = budget_ms.clamp(MIN_GPU_PREWAKE_BUDGET_MS, MAX_GPU_PREWAKE_BUDGET_MS);
        let scaled_rows = (u32::from(clamped_ms)
            .saturating_mul(GPU_PREWAKE_MAX_ROWS)
            .div_ceil(u32::from(MAX_GPU_PREWAKE_BUDGET_MS)))
        .clamp(1, GPU_PREWAKE_MAX_ROWS);
        let mut ws = match self.workspace.lock() {
            Ok(guard) => guard,
            Err(err) => {
                tracing::warn!(error = %err, "layer-range GPU workspace poisoned in prewake_gpu");
                return false;
            }
        };
        if ws.prewake_scratch.is_none() {
            let init_x = vec![GPU_PREWAKE_INIT_VAL; GPU_PREWAKE_SCRATCH_ELEMS];
            let init_w = vec![1.0_f32; GPU_PREWAKE_NORM_DIM as usize];
            let pair = device
                .storage_from(&init_x)
                .and_then(|sx| device.storage_from(&init_w).map(|sw| (sx, sw)));
            match pair {
                Ok(bufs) => ws.prewake_scratch = Some(bufs),
                Err(err) => {
                    tracing::warn!(error = %err, "layer-range GPU prewake scratch alloc failed");
                    return false;
                }
            }
        }
        let Some((ref scratch_x, ref scratch_w)) = ws.prewake_scratch else {
            return false;
        };
        let mut cmd = match CommandStream::recording(Arc::clone(device)) {
            Ok(stream) => stream,
            Err(err) => {
                tracing::warn!(error = %err, "layer-range GPU prewake CommandStream failed");
                return false;
            }
        };
        let params = NormParams {
            hidden_dim: GPU_PREWAKE_NORM_DIM,
            eps: GPU_PREWAKE_NORM_EPS,
        };
        let sweep_iters = if clamped_ms >= DEFAULT_GPU_PREWAKE_BUDGET_MS {
            GPU_PREWAKE_SWEEP_ITERS
        } else {
            1
        };
        for _ in 0..sweep_iters {
            if let Err(err) = cmd.dispatch_with(
                self.kernels.rmsnorm_inplace.as_ref(),
                Dispatch::new(scaled_rows, 1, 1),
                &[scratch_x, scratch_w],
                bytemuck::bytes_of(&params),
            ) {
                tracing::warn!(error = %err, "layer-range GPU prewake dispatch failed");
                return false;
            }
        }
        if let Err(err) = cmd.submit_and_wait() {
            tracing::warn!(error = %err, "layer-range GPU prewake submit failed");
            return false;
        }
        drop(ws);
        self.prewake_dispatches.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Allocated GPU scratch arena size in 32-bit words.
    #[must_use]
    pub const fn arena_words(&self) -> usize {
        self.arena_words
    }

    /// Number of layer-range forward requests executed on the GPU.
    #[must_use]
    pub fn gpu_forwards_total(&self) -> u64 {
        self.gpu_forwards.load(Ordering::Relaxed)
    }

    /// Number of multi-token layer-range batches executed via the single-submit GPU path.
    #[must_use]
    pub fn gpu_single_submit_batches_total(&self) -> u64 {
        self.gpu_single_submit_batches.load(Ordering::Relaxed)
    }

    /// Device weight footprint in bytes of the active layers uploaded to the GPU.
    #[must_use]
    pub fn active_layer_device_bytes(&self) -> u64 {
        self.weights.active_layer_device_bytes()
    }

    /// Executes `[req.start_layer, req.end_layer)` on the GPU over `req.hidden_state` (`[batch_tokens, hidden_size]`).
    ///
    /// Fails loudly with [`Error::InvalidShape`] when `req.seq_pos + req.batch_tokens` exceeds the
    /// fitted context cap (`min(model.max_position_embeddings, policy.kv_pages)`).
    ///
    /// # Errors
    /// Returns [`Error`] if context bounds are exceeded, device KV allocation fails, or recording/readback fails.
    pub fn forward_range_gpu(
        &self,
        model: &Model,
        req: &RemoteLayerRangeRequest,
        device_id: usize,
        range_state: &mut RangeModelState,
    ) -> Result<RemoteLayerRangeResponse> {
        let hidden_size = model.config.hidden_size;
        let batch_tokens = req.batch_tokens;
        let max_context = range_state.effective_max_context(model);
        let required_seq_len = req.seq_pos.saturating_add(batch_tokens.max(1));
        if required_seq_len > max_context {
            return Err(Error::InvalidShape(format!(
                "layer-range request seq_pos ({}) + batch_tokens ({batch_tokens}) = {required_seq_len} exceeds fitted max_context ({max_context})",
                req.seq_pos
            )));
        }

        for layer_state in &mut range_state.layers {
            layer_state.ensure_device_capacity(
                model.context.as_ref(),
                required_seq_len,
                req.seq_pos,
                max_context,
            )?;
            layer_state.release_host_shadow();
        }

        let (local_start, local_end) = resolve_sub_range_bounds(req, range_state)?;
        let mut ws_guard = self.workspace.lock().map_err(|e| {
            Error::Compute(format!("layer-range GPU workspace mutex poisoned: {e}"))
        })?;

        let sub_layers: Vec<LayerState> =
            range_state.layers.drain(local_start..local_end).collect();
        let mut temp_state = empty_range_model_state(sub_layers, range_state.kv_precision);

        let mut out_hidden = req.hidden_state.clone();
        let mut captured_kda_snaps = Vec::new();
        let has_kda = temp_state
            .layers
            .iter()
            .any(|l| matches!(l, LayerState::Kda { .. }));
        let spec_snapshot_active = has_kda && req.capture_speculative_snapshots;
        let need_pre_batch_kda_snapshot = spec_snapshot_active
            && req.seq_pos > 0
            && !range_state.kda_snapshots.contains_key(&req.seq_pos);
        if need_pre_batch_kda_snapshot {
            capture_kda_snapshots_for_layers(
                &mut temp_state.layers,
                local_start,
                req.seq_pos,
                0,
                &mut captured_kda_snaps,
            )?;
        }
        let need_per_step_kda_snaps = spec_snapshot_active
            && req.batch_tokens > 1
            && req.batch_tokens <= MAX_SPECULATIVE_KDA_SNAPSHOT_BATCH;
        let mut step_ctx = GpuTokenStepContext {
            model,
            req,
            ws: &mut ws_guard,
            local_start,
            hidden_size,
        };
        let step_res =
            if req.batch_tokens > 1 && self.demand_pager.is_none() && !need_per_step_kda_snaps {
                self.execute_gpu_batch_single_submit(
                    &mut step_ctx,
                    &mut temp_state,
                    &mut out_hidden,
                    &mut captured_kda_snaps,
                )
            } else {
                self.execute_gpu_token_steps(
                    &step_ctx,
                    &mut temp_state,
                    &mut out_hidden,
                    &mut captured_kda_snaps,
                )
            };
        drop(
            range_state
                .layers
                .splice(local_start..local_start, temp_state.layers),
        );
        drop(ws_guard);
        step_res?;

        for (local_idx, pos_after, snap) in captured_kda_snaps {
            range_state.record_kda_step_snapshot(local_idx, pos_after, snap);
        }
        self.gpu_forwards.fetch_add(1, Ordering::Relaxed);

        Ok(RemoteLayerRangeResponse {
            start_layer: req.start_layer,
            end_layer: req.end_layer,
            device: device_id,
            hidden_state: out_hidden,
        })
    }

    fn execute_gpu_token_steps(
        &self,
        ctx: &GpuTokenStepContext<'_>,
        temp_state: &mut ModelState,
        out_hidden: &mut [f32],
        captured_kda_snaps: &mut Vec<(
            usize,
            usize,
            flm_model::modules::kda::KdaSpeculativeStepSnapshot,
        )>,
    ) -> Result<()> {
        let model = ctx.model;
        let req = ctx.req;
        let ws = &*ctx.ws;
        let local_start = ctx.local_start;
        let hidden_size = ctx.hidden_size;
        let out_hidden_len = out_hidden.len();
        let shard_slices = self
            .slot_pool
            .as_ref()
            .map(ShardSlotPool::prepare_slices)
            .transpose()?;
        for tok_idx in 0..req.batch_tokens {
            let start = tok_idx.saturating_mul(hidden_size);
            let end = start.saturating_add(hidden_size);
            let tok_slice = out_hidden.get_mut(start..end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "activation slice {start}..{end} out of bounds for len {out_hidden_len}"
                ))
            })?;
            ws.h_buf
                .write(tok_slice)
                .map_err(|e| Error::Compute(format!("layer-range GPU h_buf write failed: {e}")))?;
            let mut chunk_bindings = self
                .slot_pool
                .as_ref()
                .map(ShardSlotPool::empty_chunk_bindings);
            let resolved_slot_pool = match (
                self.slot_pool.as_ref(),
                shard_slices.as_ref(),
                chunk_bindings.as_mut(),
            ) {
                (Some(owner), Some(slices), Some(storage)) => {
                    Some(slices.resolve_binding(owner, storage)?)
                }
                _ => None,
            };
            let params = ForwardParams {
                kernels: &self.kernels,
                weights: &self.weights,
                state: temp_state,
                h_buf: &ws.h_buf,
                arena: &ws.arena,
                region_pool: Some(&ws.region_pool),
                out_logits: &ws.dummy_logits,
                hidden_clip: model.hidden_clip,
                clip_counter_buf: Some(&ws.clip_counter_buf),
                out_token_id: None,
                slot_pool: resolved_slot_pool,
                profiler: None,
                taps: None,
            };
            self.dispatch_token_layers(model, &params, req.start_layer, req.end_layer)?;
            ws.h_buf.read_into(tok_slice).map_err(|e| {
                Error::Compute(format!("layer-range GPU h_buf readback failed: {e}"))
            })?;
            let pos_after = req.seq_pos.saturating_add(tok_idx).saturating_add(1);
            let is_batch_end = tok_idx.saturating_add(1) == req.batch_tokens;
            let capture_kda_snapshot = req.capture_speculative_snapshots
                && (req.batch_tokens <= MAX_SPECULATIVE_KDA_SNAPSHOT_BATCH || is_batch_end);
            for (sub_offset, layer_state) in temp_state.layers.iter_mut().enumerate() {
                match layer_state {
                    LayerState::Gqa(cache) => cache.advance(),
                    LayerState::Mla(cache) => cache.advance(),
                    LayerState::Kda { .. } => {
                        if capture_kda_snapshot
                            && let Some(snap) = sync_and_clone_kda_snapshot(layer_state, tok_idx)?
                        {
                            captured_kda_snaps.push((
                                local_start.saturating_add(sub_offset),
                                pos_after,
                                snap,
                            ));
                        }
                    }
                    LayerState::Mamba2(m2) => {
                        if is_batch_end && m2.has_device_allocation() {
                            m2.sync_from_device()?;
                        }
                    }
                    LayerState::Rwkv7(r7) => {
                        if is_batch_end && r7.has_device_allocation() {
                            r7.sync_from_device()?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) fn encode_q8_0_blocks(values: &[f32], out: &mut Vec<u8>) {
    slot_pool::encode_q8_0_blocks(values, Q8_0_WIRE_BLOCK_ELEMS, out);
}

pub(super) fn decode_q8_0_blocks(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    slot_pool::decode_q8_0_blocks(bytes, Q8_0_WIRE_BLOCK_ELEMS, out)
}

/// Validates that `req` is well-formed and lies within `served` for a model of `hidden_size`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on dimension/body mismatch and [`Error::InvalidArgument`] when
/// `[req.start_layer, req.end_layer)` lies outside `served`.
pub fn validate_layer_range_request(
    req: &RemoteLayerRangeRequest,
    served: LayerRange,
    hidden_size: usize,
) -> Result<()> {
    if req.hidden_size != hidden_size {
        return Err(Error::InvalidShape(format!(
            "hidden_size {} does not match the served model hidden_size {hidden_size}",
            req.hidden_size
        )));
    }
    if req.batch_tokens == 0 {
        return Err(Error::InvalidShape(
            "batch_tokens must be at least 1".to_owned(),
        ));
    }
    let expected_len = req.batch_tokens.saturating_mul(req.hidden_size);
    if req.hidden_state.len() != expected_len {
        return Err(Error::InvalidShape(format!(
            "hidden_state holds {} elements but batch_tokens ({}) * hidden_size ({}) = {expected_len}",
            req.hidden_state.len(),
            req.batch_tokens,
            req.hidden_size
        )));
    }
    if req.start_layer > req.end_layer {
        return Err(Error::InvalidArgument(format!(
            "start_layer ({}) > end_layer ({})",
            req.start_layer, req.end_layer
        )));
    }
    if req.start_layer < served.start || req.end_layer > served.end {
        return Err(Error::InvalidArgument(format!(
            "layer range [{}, {}) is outside the served range [{}, {})",
            req.start_layer, req.end_layer, served.start, served.end
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
