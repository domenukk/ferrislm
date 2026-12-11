//! GPU head evaluation (`final_norm` + `lm_head` + `softcap`), active-layer dynamic shader
//! prewarming, and single-submit multi-token prefill execution for [`super::GpuLayerRangeResources`].

use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{Error, LayerIdx, Result};
use flm_model::model::{
    AttentionModule, ForwardParams, GraphWeights, LayerState, MlpModule, Model, ModelState,
    ScratchRegionPool, graph_weights::MlpWeights,
};
use flm_ops::kernels::wht_kv::{
    GqaWhtKv4Spec, WhtKvPackSpec, get_or_compile_gqa_wht_kv4_kernel,
    get_or_compile_wht_kv_pack_kernel, select_gpu_wht_block,
};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, Stage};

use super::{
    GpuLayerRangeResources, GpuRangeWorkspace, GpuTokenStepContext,
    MAX_SPECULATIVE_KDA_SNAPSHOT_BATCH, RemoteLayerRangeRequest, ShardSlotPool,
    sync_and_clone_kda_snapshot,
};
use crate::{
    device::LayerRange,
    gpu_decode_state::GpuDecodeState,
    prefill::{
        batched_gemm::min_storage_offset_alignment_bytes,
        gpu_batched::{GpuPrefillScratch, execute_batched_layer_range_gpu},
    },
    state::SessionState,
};

const SWIGLU_LIMIT_DISABLED: f32 = 0.0;
const F32_BYTES_U64: u64 = size_of::<f32>() as u64;
const HEAD_SCRATCH_MIN_WORDS: usize = 64 * 1024;
const HEAD_SCRATCH_HIDDEN_MULT: usize = 8;
/// Minimum multi-token batch size routed to the true batched GPU GEMM (`mmq_kquant` / `gpu_batched`)
/// path inside [`GpuLayerRangeResources::execute_gpu_batch_single_submit`] (`L206`).
const MIN_LAYER_RANGE_BATCH_GEMM_TOKENS: usize = 2;
/// Maximum tokens processed per batched layer-range chunk, capping device scratch VRAM on mobile
/// shard workers while keeping `MMQ_KQUANT_TILE_M = 32` tiles saturated.
const LAYER_RANGE_BATCH_CHUNK_TOKENS: usize = 64;
/// Minimum scratch row capacity allocated on first batched layer-range execution so small batches
/// (`M = 4`, `16`, `25`, `32`) reuse one persistent allocation without reallocating.
const LAYER_RANGE_BATCH_MIN_SCRATCH_ROWS: usize = 32;
/// Upper bound on cached `(GpuDecodeState, GpuPrefillScratch)` slots pooled for concurrent shard
/// workers.
const MAX_CACHED_RANGE_BATCH_STATES: usize = 4;

static LAYER_RANGE_GPU_BATCHED_GEMM_BATCHES: AtomicU64 = AtomicU64::new(0);

struct CachedRangeBatchedExec {
    device: Weak<dyn ComputeDevice>,
    gpu_state: Arc<GpuDecodeState>,
    scratch: GpuPrefillScratch,
}

fn range_batch_cache() -> &'static Mutex<Vec<CachedRangeBatchedExec>> {
    static CACHE: OnceLock<Mutex<Vec<CachedRangeBatchedExec>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn prune_orphaned_range_batch_entries(entries: &mut Vec<CachedRangeBatchedExec>) {
    entries.retain(|entry| entry.device.strong_count() > 0);
    let mut keep = Vec::with_capacity(entries.len());
    for entry in entries.iter() {
        let same_weights_cached = entries
            .iter()
            .filter(|other| Arc::ptr_eq(&other.gpu_state.weights, &entry.gpu_state.weights))
            .count();
        keep.push(Arc::strong_count(&entry.gpu_state.weights) > same_weights_cached);
    }
    let mut idx = 0usize;
    entries.retain(|_entry| {
        let retain_entry = match keep.get(idx) {
            Some(&flag) => flag,
            None => false,
        };
        idx = idx.saturating_add(1);
        retain_entry
    });
}

fn checkout_range_batch_exec(
    model: &Model,
    kernels: &Arc<flm_ops::registry::KernelRegistry>,
    weights: &Arc<GraphWeights>,
    needed_rows: usize,
) -> Result<(Arc<GpuDecodeState>, GpuPrefillScratch)> {
    let cached = {
        let mut guard = range_batch_cache().lock().map_err(|err| {
            Error::Compute(format!("layer-range GPU batch cache mutex poisoned: {err}"))
        })?;
        prune_orphaned_range_batch_entries(&mut guard);
        guard
            .iter()
            .position(|entry| {
                Arc::ptr_eq(&entry.gpu_state.weights, weights)
                    && Arc::ptr_eq(&entry.gpu_state.kernels, kernels)
                    && entry
                        .device
                        .upgrade()
                        .is_some_and(|dev| Arc::ptr_eq(&dev, &model.context))
            })
            .map(|pos| guard.swap_remove(pos))
    };
    if let Some(entry) = cached {
        if entry.scratch.max_chunk_m >= needed_rows {
            return Ok((entry.gpu_state, entry.scratch));
        }
        drop(entry.scratch);
        let grown = GpuPrefillScratch::new_with_capacity(model, needed_rows)?;
        return Ok((entry.gpu_state, grown));
    }
    let gpu_state = Arc::new(GpuDecodeState::with_shared_resources_inner(
        Arc::clone(kernels),
        Arc::clone(weights),
        model,
        false,
    )?);
    let scratch = GpuPrefillScratch::new_with_capacity(model, needed_rows)?;
    Ok((gpu_state, scratch))
}

fn return_range_batch_exec(
    device: &Arc<dyn ComputeDevice>,
    gpu_state: Arc<GpuDecodeState>,
    scratch: GpuPrefillScratch,
) {
    match range_batch_cache().lock() {
        Ok(mut guard) => {
            prune_orphaned_range_batch_entries(&mut guard);
            if guard.len() >= MAX_CACHED_RANGE_BATCH_STATES {
                drop(guard.remove(0));
            }
            guard.push(CachedRangeBatchedExec {
                device: Arc::downgrade(device),
                gpu_state,
                scratch,
            });
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "layer-range GPU batch cache mutex poisoned while returning scratch"
            );
        }
    }
}

fn range_supports_batched_gpu_gemm(
    model: &Model,
    weights: &GraphWeights,
    start_layer: usize,
    end_layer: usize,
) -> bool {
    if start_layer >= end_layer
        || model.gemma4_ext.is_some()
        || model.context.as_any().is::<flm_ops::CpuDevice>()
        || flm_model::model::graph_weights::affine_bits::model_has_affine_bits_weights(model)
    {
        return false;
    }
    let min_align = min_storage_offset_alignment_bytes(model.context.as_ref());
    let hidden_bytes = model.config.hidden_size.saturating_mul(size_of::<f32>());
    if hidden_bytes == 0 || !hidden_bytes.is_multiple_of(min_align) {
        return false;
    }
    for layer_idx in start_layer..end_layer {
        let Some(layer) = model.layers.get(layer_idx) else {
            return false;
        };
        if !layer.is_active() || layer.has_sandwich_or_gated_norms() {
            return false;
        }
        let attn_supported = match &layer.attention {
            AttentionModule::Kda(kda) => !kda.use_sigmoid_gate,
            AttentionModule::Mla(mla) => {
                !mla.q_a_layernorm.has_lowrank_gate()
                    && !mla.kv_a_layernorm.has_lowrank_gate()
                    && !mla.uses_custom_rope_table()
                    && mla
                        .g_proj
                        .as_ref()
                        .is_none_or(|g| g.out_features == mla.num_heads)
            }
            AttentionModule::Gqa(gqa) => gqa.o_bias.is_none() && gqa.attn_sinks.is_none(),
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => true,
        };
        if !attn_supported {
            return false;
        }
        let mlp_supported = match &layer.mlp {
            MlpModule::Dense(dense) => dense.swiglu_limit <= SWIGLU_LIMIT_DISABLED,
            MlpModule::Moe(moe) => {
                moe.swiglu_limit <= SWIGLU_LIMIT_DISABLED
                    && !moe.effective_swiglu_variant().is_custom()
                    && moe.router_bias.is_none()
                    && !moe.has_expert_biases()
                    && !moe.is_mxfp4_experts()
            }
        };
        if !mlp_supported {
            return false;
        }
        match weights.layer(LayerIdx::new(layer_idx)) {
            Ok(lw) => {
                if matches!(&lw.mlp, MlpWeights::Moe(moe_w) if moe_w.is_streaming) {
                    return false;
                }
            }
            Err(err) => {
                tracing::debug!(
                    layer_idx,
                    error = %err,
                    "layer-range GPU batch GEMM check skipped missing device layer weights"
                );
                return false;
            }
        }
    }
    true
}

#[derive(Default)]
struct PrewarmRequirements {
    needs_gated_norm: bool,
    needs_mul_sigmoid: bool,
    needs_clamped_swiglu: bool,
    needs_mxfp4_moe: bool,
    needs_mxfp4_moe_bias: bool,
    needs_kda_chunk_rows: bool,
    affine8_groups: Vec<usize>,
    gqa_wht_blocks: Vec<u32>,
}

impl PrewarmRequirements {
    fn record_affine8(&mut self, lin: &flm_model::modules::QuantLinear) {
        let is_a8 = matches!(
            lin.repacked_tile_4x8(),
            Some(flm_model::modules::RepackedTiles::Affine8(_))
        );
        if is_a8 && lin.group_size > 0 && !self.affine8_groups.contains(&lin.group_size) {
            self.affine8_groups.push(lin.group_size);
        }
    }

    fn scan_layer(&mut self, layer: &flm_model::model::DecoderLayer) {
        self.needs_gated_norm |= layer.input_layernorm.has_lowrank_gate()
            || layer.post_attention_layernorm.has_lowrank_gate()
            || layer
                .post_self_attn_layernorm
                .as_ref()
                .is_some_and(flm_model::modules::RmsNorm::has_lowrank_gate)
            || layer
                .post_feedforward_layernorm
                .as_ref()
                .is_some_and(flm_model::modules::RmsNorm::has_lowrank_gate);
        match &layer.attention {
            AttentionModule::Mla(mla) => {
                self.needs_gated_norm |=
                    mla.q_a_layernorm.has_lowrank_gate() || mla.kv_a_layernorm.has_lowrank_gate();
                if let Some(ref g) = mla.g_proj {
                    self.needs_mul_sigmoid |= g.out_features != mla.num_heads;
                    self.record_affine8(g);
                }
                for proj in [
                    &mla.q_a_proj,
                    &mla.q_b_proj,
                    &mla.kv_a_proj_with_mqa,
                    &mla.dense,
                ] {
                    self.record_affine8(proj);
                }
                if let Some(ref idx) = mla.dsa_indexer {
                    for proj in [&idx.wq_b, &idx.wk, &idx.weights_proj] {
                        self.record_affine8(proj);
                    }
                }
            }
            AttentionModule::Gqa(gqa) => {
                match select_gpu_wht_block(gqa.head_dim) {
                    Ok(wht_block) => {
                        if !self.gqa_wht_blocks.contains(&wht_block) {
                            self.gqa_wht_blocks.push(wht_block);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(
                            head_dim = gqa.head_dim,
                            error = %err,
                            "GQA head_dim ineligible for WHT-KV4 prewarm"
                        );
                    }
                }
                for proj in [&gqa.q_proj, &gqa.k_proj, &gqa.v_proj, &gqa.o_proj] {
                    self.record_affine8(proj);
                }
            }
            AttentionModule::Kda(kda) => {
                self.needs_mul_sigmoid |= kda.use_sigmoid_gate;
                self.needs_kda_chunk_rows |=
                    flm_ops::kernels::kda::kda_chunk_rows_supports(kda.head_dim);
                for proj in [
                    &kda.q_proj,
                    &kda.k_proj,
                    &kda.v_proj,
                    &kda.g_proj,
                    &kda.o_proj,
                ] {
                    self.record_affine8(proj);
                }
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
        match &layer.mlp {
            MlpModule::Dense(dense) => {
                self.needs_clamped_swiglu |= dense.swiglu_limit > SWIGLU_LIMIT_DISABLED;
                for proj in [&dense.gate_proj, &dense.up_proj, &dense.down_proj] {
                    self.record_affine8(proj);
                }
            }
            MlpModule::Moe(moe) => {
                self.needs_clamped_swiglu |= moe.swiglu_limit > SWIGLU_LIMIT_DISABLED
                    || moe.effective_swiglu_variant().is_custom();
                if moe.is_mxfp4_experts() {
                    if moe.has_expert_biases() {
                        self.needs_mxfp4_moe_bias = true;
                    } else {
                        self.needs_mxfp4_moe = true;
                    }
                }
                for proj in [
                    &moe.shared_gate_proj,
                    &moe.shared_up_proj,
                    &moe.shared_down_proj,
                ] {
                    self.record_affine8(proj);
                }
                if let Some(first_exp) = moe.experts.first() {
                    for proj in [
                        &first_exp.gate_proj,
                        &first_exp.up_proj,
                        &first_exp.down_proj,
                    ] {
                        self.record_affine8(proj);
                    }
                }
            }
        }
    }
}

/// Prewarms dynamic GPU shaders used by active layers in `range` (and the output head when
/// resident) so the first request pays zero cold pipeline compilation stalls.
pub(super) fn prewarm_active_layer_dynamic_kernels(
    model: &Model,
    range: LayerRange,
    kernels: &flm_ops::registry::KernelRegistry,
) {
    let mut reqs = PrewarmRequirements {
        needs_gated_norm: model.norm.has_lowrank_gate(),
        ..PrewarmRequirements::default()
    };
    if model.lm_head.out_features > 0 && model.lm_head.in_features > 0 {
        reqs.record_affine8(&model.lm_head);
    }
    for layer in model.layers.iter().take(range.end).skip(range.start) {
        if layer.is_active() {
            reqs.scan_layer(layer);
        }
    }
    let dev = &model.context;
    if reqs.needs_gated_norm
        && let Err(err) = flm_model::modules::norm::get_or_compile_norm_lowrank_gated_kernel(dev)
    {
        tracing::debug!(error = %err, "prewarm norm_lowrank_gated skipped");
    }
    if reqs.needs_mul_sigmoid
        && let Err(err) = flm_model::modules::norm::get_or_compile_mul_sigmoid_kernel(dev)
    {
        tracing::debug!(error = %err, "prewarm mul_sigmoid skipped");
    }
    if reqs.needs_clamped_swiglu {
        if let Err(err) = flm_model::modules::norm::get_or_compile_clamped_swiglu_kernel(dev) {
            tracing::debug!(error = %err, "prewarm clamped_swiglu skipped");
        }
        if let Err(err) = flm_model::modules::norm::get_or_compile_clamp_gate_up_kernel(dev) {
            tracing::debug!(error = %err, "prewarm clamp_gate_up skipped");
        }
    }
    if reqs.needs_mxfp4_moe || reqs.needs_mxfp4_moe_bias {
        for (need, has_bias) in [
            (reqs.needs_mxfp4_moe, false),
            (reqs.needs_mxfp4_moe_bias, true),
        ] {
            if !need {
                continue;
            }
            for is_down in [false, true] {
                if let Err(err) = flm_ops::kernels::moe_mxfp4::get_or_compile_moe_mxfp4_kernel(
                    dev, is_down, has_bias,
                ) {
                    tracing::debug!(
                        is_down,
                        has_bias,
                        error = %err,
                        "prewarm moe_mxfp4 skipped"
                    );
                }
            }
        }
    }
    for gs in reqs.affine8_groups {
        if let Err(err) = flm_model::model::graph_weights::get_or_compile_qmv_affine8_best(
            dev.as_ref(),
            kernels.dtype,
            gs,
            (16, u32::try_from(gs).unwrap_or(64)),
        ) {
            tracing::debug!(group_size = gs, error = %err, "prewarm qmv_affine8_best skipped");
        }
        if let Err(err) =
            flm_model::model::graph_weights::get_or_compile_swiglu_down_affine8_maybe_clamped(
                dev.as_ref(),
                gs,
                reqs.needs_clamped_swiglu,
            )
        {
            tracing::debug!(group_size = gs, error = %err, "prewarm swiglu_down_affine8 skipped");
        }
    }
    if !dev.as_any().is::<flm_ops::CpuDevice>() {
        for wht_block in reqs.gqa_wht_blocks {
            let decode_spec = GqaWhtKv4Spec {
                wht_block,
                sparse_paged: false,
                use_centroids: false,
                indirect_pos: false,
            };
            if let Err(err) = get_or_compile_gqa_wht_kv4_kernel(dev, decode_spec) {
                tracing::debug!(
                    wht_block,
                    error = %err,
                    "prewarm gqa_decode_wht_kv4 skipped"
                );
            }
            let pack_spec = WhtKvPackSpec {
                wht_block,
                use_dc_mean: false,
                emit_sketch: false,
                indirect_pos: false,
            };
            if let Err(err) = get_or_compile_wht_kv_pack_kernel(dev, pack_spec) {
                tracing::debug!(wht_block, error = %err, "prewarm wht_kv_pack skipped");
            }
        }
        if reqs.needs_kda_chunk_rows
            && let Err(err) =
                flm_ops::kernels::kda::get_or_compile_kda_chunk_rows_kernel(dev, kernels.dtype)
        {
            tracing::debug!(error = %err, "prewarm kda_chunk_rows skipped");
        }
        for layer in model.layers.iter().take(range.end).skip(range.start) {
            if layer.is_active()
                && let AttentionModule::Gqa(gqa) = &layer.attention
            {
                if let Err(err) = gqa.prewarm_batch(dev, kernels) {
                    tracing::debug!(error = %err, "prewarm gqa_batch skipped");
                }
                break;
            }
        }
    }
}

const fn empty_head_model_state() -> ModelState {
    ModelState {
        layers: Vec::new(),
        kv_precision: flm_common::KvPrecision::F32,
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

fn ensure_head_batch_buffers(
    ctx: &dyn ComputeDevice,
    ws: &mut GpuRangeWorkspace,
    vocab_size: usize,
    expected_h: usize,
    expected_l: usize,
) -> Result<()> {
    if ws
        .head_logits_buf
        .as_ref()
        .is_none_or(|b| b.len() != vocab_size)
    {
        ws.head_logits_buf = Some(ctx.storage::<f32>(vocab_size).map_err(|e| {
            Error::Compute(format!("layer-range GPU head_logits_buf alloc failed: {e}"))
        })?);
    }
    if ws.h_batch_buf.as_ref().is_none_or(|b| b.len() < expected_h) {
        ws.h_batch_buf = Some(ctx.storage::<f32>(expected_h).map_err(|e| {
            Error::Compute(format!("layer-range GPU h_batch_buf alloc failed: {e}"))
        })?);
    }
    if ws
        .head_logits_batch_buf
        .as_ref()
        .is_none_or(|b| b.len() < expected_l)
    {
        ws.head_logits_batch_buf = Some(ctx.storage::<f32>(expected_l).map_err(|e| {
            Error::Compute(format!(
                "layer-range GPU head_logits_batch_buf alloc failed: {e}"
            ))
        })?);
    }
    Ok(())
}

fn sync_batch_end_recurrent_states(
    temp_state: &mut ModelState,
    local_start: usize,
    req: &RemoteLayerRangeRequest,
    captured_kda_snaps: &mut Vec<(
        usize,
        usize,
        flm_model::modules::kda::KdaSpeculativeStepSnapshot,
    )>,
) -> Result<()> {
    let last_tok_idx = req.batch_tokens.saturating_sub(1);
    let pos_after = req.seq_pos.saturating_add(req.batch_tokens);
    let capture_kda_at_end =
        req.capture_speculative_snapshots && req.batch_tokens > MAX_SPECULATIVE_KDA_SNAPSHOT_BATCH;
    for (sub_offset, layer_state) in temp_state.layers.iter_mut().enumerate() {
        match layer_state {
            LayerState::Gqa(_) | LayerState::Mla(_) => {}
            LayerState::Kda { .. } => {
                if capture_kda_at_end
                    && let Some(snap) = sync_and_clone_kda_snapshot(layer_state, last_tok_idx)?
                {
                    captured_kda_snaps.push((
                        local_start.saturating_add(sub_offset),
                        pos_after,
                        snap,
                    ));
                }
            }
            LayerState::Mamba2(m2) => {
                if m2.has_device_allocation() {
                    m2.sync_from_device()?;
                }
            }
            LayerState::Rwkv7(r7) => {
                if r7.has_device_allocation() {
                    r7.sync_from_device()?;
                }
            }
        }
    }
    Ok(())
}

/// Subgroup width bounds identifying narrow-subgroup mobile GPUs (`Mali-G710` `sg_size = 16`).
const NARROW_SUBGROUP_MIN_WIDTH: u32 = 2;
const NARROW_SUBGROUP_MAX_WIDTH: u32 = 16;
/// Minimum batch size on narrow-subgroup GPUs before dispatching `32x32` tiled `mmq_kquant`:
/// below `8` tokens (`M = 4` is 87.5% empty tile padding), single-submit `qmv_kquant` is faster.
const MIN_LAYER_RANGE_KQUANT_NARROW_SUBGROUP_BATCH_TOKENS: usize = 8;

fn range_has_kquant_weights(weights: &GraphWeights, start_layer: usize, end_layer: usize) -> bool {
    (start_layer..end_layer).any(|idx| match weights.layer(LayerIdx::new(idx)) {
        Ok(lw) => match &lw.mlp {
            MlpWeights::Dense(d) => d.gate.kquant_scheme().is_some(),
            MlpWeights::Moe(m) => {
                m.shared_gate.kquant_scheme().is_some() || m.experts_gate.kquant_scheme().is_some()
            }
        },
        Err(err) => {
            tracing::trace!(layer = idx, error = %err, "kquant weight check skipped");
            false
        }
    })
}

fn lm_head_fits_single_storage_binding(model: &Model, weights: &GraphWeights) -> bool {
    let lm_head = weights.lm_head();
    if lm_head.kquant_scheme().is_some() {
        let max_range = model.context.caps().max_storage_buffer_range;
        if max_range > 0 && lm_head.w_q.size_bytes() > max_range {
            tracing::debug!(
                w_q_bytes = lm_head.w_q.size_bytes(),
                max_storage_buffer_range = max_range,
                "Disabling GPU head for oversized K-quant lm_head lacking row-tiling; using CPU fallback"
            );
            return false;
        }
    }
    true
}

impl GpuLayerRangeResources {
    /// Initializes head-only GPU resources (`final_norm` + `lm_head` + reusable scratch buffers)
    /// for coordinator-only head nodes that host zero local decoder layers.
    ///
    /// # Errors
    /// Returns [`Error`] if kernel compilation, weight upload, or scratch allocation fails.
    pub fn try_new_head_only(model: &Model) -> Result<Option<Self>> {
        if model.context.as_any().is::<flm_ops::CpuDevice>()
            || model.lm_head.in_features == 0
            || model.lm_head.out_features == 0
        {
            return Ok(None);
        }
        let kernels = model.ensure_kernels()?;
        let weights = model.ensure_graph_weights()?;
        if weights.final_norm().len() != model.config.hidden_size
            || weights.lm_head().w_q.is_empty()
            || !lm_head_fits_single_storage_binding(model, &weights)
        {
            return Ok(None);
        }
        let ctx = model.context.as_ref();
        let hidden_size = model.config.hidden_size.max(1);
        let arena_words = hidden_size
            .saturating_mul(HEAD_SCRATCH_HIDDEN_MULT)
            .max(HEAD_SCRATCH_MIN_WORDS);
        let h_buf = ctx
            .storage::<f32>(hidden_size)
            .map_err(|e| Error::Compute(format!("head-only GPU h_buf alloc failed: {e}")))?;
        let arena = ctx
            .storage::<u32>(arena_words)
            .map_err(|e| Error::Compute(format!("head-only GPU arena alloc failed: {e}")))?;
        let dummy_logits = ctx
            .storage::<f32>(1)
            .map_err(|e| Error::Compute(format!("head-only GPU dummy_logits alloc failed: {e}")))?;
        let clip_counter_buf = ctx
            .storage_from(&[0u32])
            .map_err(|e| Error::Compute(format!("head-only GPU clip_counter alloc failed: {e}")))?;
        prewarm_active_layer_dynamic_kernels(
            model,
            LayerRange {
                start: 0,
                end: 0,
                device: 0,
            },
            kernels.as_ref(),
        );
        Ok(Some(Self {
            kernels,
            weights,
            workspace: Mutex::new(GpuRangeWorkspace {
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
            slot_pool: None,
            demand_pager: None,
            arena_words,
            gpu_forwards: AtomicU64::new(0),
            gpu_single_submit_batches: AtomicU64::new(0),
            prewake_dispatches: AtomicU64::new(0),
        }))
    }

    fn can_run_gpu_head(&self, model: &Model) -> bool {
        model.norm.dim == model.config.hidden_size
            && !model.norm.weight.is_empty()
            && model.lm_head.in_features == model.config.hidden_size
            && model.lm_head.out_features == model.config.vocab_size
            && model.lm_head.in_features > 0
            && model.lm_head.out_features > 0
            && self.weights.final_norm().len() == model.config.hidden_size
            && !self.weights.lm_head().w_q.is_empty()
            && lm_head_fits_single_storage_binding(model, &self.weights)
    }

    /// Evaluates final `RMSNorm` / `GatedNorm`, `lm_head` (`Affine4`/`Affine8`/`LoRA`),
    /// `logit_scale`, and `final_logit_softcapping` on the GPU for one `last_hidden` row, reusing
    /// persistent `h_buf` and `head_logits_buf` with zero per-token GPU allocations.
    ///
    /// Returns `Ok(false)` when `lm_head` is not uploaded on GPU so the caller may run CPU head.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch, mutex poisoning, or GPU dispatch/readback failure.
    pub fn evaluate_head_gpu(
        &self,
        model: &Model,
        last_hidden: &[f32],
        out_logits: &mut [f32],
    ) -> Result<bool> {
        if !self.can_run_gpu_head(model) {
            return Ok(false);
        }
        let hidden_size = model.config.hidden_size;
        let vocab_size = model.config.vocab_size;
        if last_hidden.len() != hidden_size || out_logits.len() != vocab_size {
            return Err(Error::InvalidShape(format!(
                "evaluate_head_gpu shape mismatch: hidden={} (want {hidden_size}), logits={} (want {vocab_size})",
                last_hidden.len(),
                out_logits.len()
            )));
        }
        let mut ws = self.workspace.lock().map_err(|e| {
            Error::Compute(format!("layer-range GPU workspace mutex poisoned: {e}"))
        })?;
        let ctx = model.context.as_ref();
        if ws
            .head_logits_buf
            .as_ref()
            .is_none_or(|b| b.len() != vocab_size)
        {
            ws.head_logits_buf = Some(ctx.storage::<f32>(vocab_size).map_err(|e| {
                Error::Compute(format!("layer-range GPU head_logits_buf alloc failed: {e}"))
            })?);
        }
        let Some(ref head_logits_buf) = ws.head_logits_buf else {
            return Ok(false);
        };
        ws.h_buf
            .write(last_hidden)
            .map_err(|e| Error::Compute(format!("layer-range GPU head h_buf write failed: {e}")))?;
        let empty_state = empty_head_model_state();
        let params = ForwardParams {
            kernels: &self.kernels,
            weights: &self.weights,
            state: &empty_state,
            h_buf: &ws.h_buf,
            arena: &ws.arena,
            region_pool: Some(&ws.region_pool),
            out_logits: head_logits_buf,
            hidden_clip: model.hidden_clip,
            clip_counter_buf: Some(&ws.clip_counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd = CommandStream::recording(Arc::clone(&model.context)).map_err(|e| {
            Error::Compute(format!(
                "layer-range GPU head CommandStream recording failed: {e}"
            ))
        })?;
        model.record_head(&mut cmd, &params)?;
        cmd.submit_and_wait().map_err(|e| {
            Error::Compute(format!("layer-range GPU head submit_and_wait failed: {e}"))
        })?;
        head_logits_buf.read_into(out_logits).map_err(|e| {
            Error::Compute(format!(
                "layer-range GPU head_logits_buf readback failed: {e}"
            ))
        })?;
        drop(ws);
        Ok(true)
    }

    /// Evaluates final `RMSNorm` / `GatedNorm` + `lm_head` + `softcap` on the GPU across all
    /// `batch_tokens` rows of `hidden` in a single GPU submission, reusing persistent buffers.
    ///
    /// Returns `Ok(false)` when `lm_head` is not uploaded on GPU.
    ///
    /// # Errors
    /// Returns [`Error`] on shape mismatch, mutex poisoning, or GPU dispatch/readback failure.
    pub fn evaluate_head_batch_gpu(
        &self,
        model: &Model,
        hidden: &[f32],
        batch_tokens: usize,
        all_step_logits_out: &mut [f32],
    ) -> Result<bool> {
        if batch_tokens == 0 {
            return Ok(true);
        }
        if batch_tokens == 1 {
            return self.evaluate_head_gpu(model, hidden, all_step_logits_out);
        }
        if !self.can_run_gpu_head(model) {
            return Ok(false);
        }
        let hidden_size = model.config.hidden_size;
        let vocab_size = model.config.vocab_size;
        let expected_h = batch_tokens.saturating_mul(hidden_size);
        let expected_l = batch_tokens.saturating_mul(vocab_size);
        if hidden.len() != expected_h || all_step_logits_out.len() != expected_l {
            return Err(Error::InvalidShape(format!(
                "evaluate_head_batch_gpu shape mismatch: hidden={} (want {expected_h}), logits={} (want {expected_l})",
                hidden.len(),
                all_step_logits_out.len()
            )));
        }
        let mut ws = self.workspace.lock().map_err(|e| {
            Error::Compute(format!("layer-range GPU workspace mutex poisoned: {e}"))
        })?;
        ensure_head_batch_buffers(
            model.context.as_ref(),
            &mut ws,
            vocab_size,
            expected_h,
            expected_l,
        )?;
        let (Some(head_logits_buf), Some(h_batch_buf), Some(logits_batch_buf)) = (
            &ws.head_logits_buf,
            &ws.h_batch_buf,
            &ws.head_logits_batch_buf,
        ) else {
            return Ok(false);
        };
        h_batch_buf.write_at(0, hidden).map_err(|e| {
            Error::Compute(format!(
                "layer-range GPU head h_batch_buf write failed: {e}"
            ))
        })?;
        let hidden_bytes = (hidden_size as u64).saturating_mul(F32_BYTES_U64);
        let vocab_bytes = (vocab_size as u64).saturating_mul(F32_BYTES_U64);
        let empty_state = empty_head_model_state();
        let params = ForwardParams {
            kernels: &self.kernels,
            weights: &self.weights,
            state: &empty_state,
            h_buf: &ws.h_buf,
            arena: &ws.arena,
            region_pool: Some(&ws.region_pool),
            out_logits: head_logits_buf,
            hidden_clip: model.hidden_clip,
            clip_counter_buf: Some(&ws.clip_counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        let mut cmd = CommandStream::recording(Arc::clone(&model.context)).map_err(|e| {
            Error::Compute(format!(
                "layer-range GPU head batch CommandStream recording failed: {e}"
            ))
        })?;
        for step_idx in 0..batch_tokens {
            let h_off = (step_idx as u64).saturating_mul(hidden_bytes);
            let l_off = (step_idx as u64).saturating_mul(vocab_bytes);
            cmd.copy_buffer_offsets(h_batch_buf, h_off, &ws.h_buf, 0, hidden_bytes)
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| {
                    Error::Compute(format!("layer-range GPU head batch copy-in failed: {e}"))
                })?;
            model.record_head(&mut cmd, &params)?;
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| {
                    cmd.copy_buffer_offsets(
                        head_logits_buf,
                        0,
                        logits_batch_buf,
                        l_off,
                        vocab_bytes,
                    )
                })
                .map_err(|e| {
                    Error::Compute(format!("layer-range GPU head batch copy-out failed: {e}"))
                })?;
            if step_idx.saturating_add(1) < batch_tokens {
                cmd.barrier(Stage::Transfer, Stage::Transfer).map_err(|e| {
                    Error::Compute(format!(
                        "layer-range GPU head batch inter-step barrier failed: {e}"
                    ))
                })?;
            }
        }
        cmd.submit_and_wait().map_err(|e| {
            Error::Compute(format!(
                "layer-range GPU head batch submit_and_wait failed: {e}"
            ))
        })?;
        logits_batch_buf
            .read_into(all_step_logits_out)
            .map_err(|e| {
                Error::Compute(format!(
                    "layer-range GPU head_logits_batch_buf readback failed: {e}"
                ))
            })?;
        drop(ws);
        Ok(true)
    }

    /// Total number of multi-token layer-range batches executed through the true batched GPU GEMM
    /// path (`mmq_kquant` / `mmq_4bit_packed` / `gpu_batched`, `L206`).
    #[must_use]
    pub fn batched_gemm_batches_total() -> u64 {
        LAYER_RANGE_GPU_BATCHED_GEMM_BATCHES.load(Ordering::Relaxed)
    }

    /// Resets [`Self::batched_gemm_batches_total`] to zero (`L206`).
    pub fn reset_batched_gemm_batches_total() {
        LAYER_RANGE_GPU_BATCHED_GEMM_BATCHES.store(0, Ordering::Relaxed);
    }

    /// Attempts to execute `[req.start_layer, req.end_layer)` over `req.batch_tokens` rows using
    /// the true batched GPU GEMM (`mmq_kquant` / `mmq_4bit_packed` / `gemm_4bit_tiled`) prefill
    /// path, reusing pooled `(GpuDecodeState, GpuPrefillScratch)` buffers across calls (`L206`).
    ///
    /// Returns `Ok(true)` when executed end-to-end (including recurrent state sync and counter
    /// updates) or `Ok(false)` without mutating `temp_state` or `out_hidden` when the request must
    /// fall back to the single-submit per-token loop.
    fn try_execute_gpu_batch_gemm(
        &self,
        ctx: &GpuTokenStepContext<'_>,
        temp_state: &mut ModelState,
        out_hidden: &mut [f32],
        captured_kda_snaps: &mut Vec<(
            usize,
            usize,
            flm_model::modules::kda::KdaSpeculativeStepSnapshot,
        )>,
    ) -> Result<bool> {
        let model = ctx.model;
        let req = ctx.req;
        if req.batch_tokens < MIN_LAYER_RANGE_BATCH_GEMM_TOKENS
            || self.demand_pager.is_some()
            || self.slot_pool.is_some()
            || model.gemma4_ext.is_some()
        {
            return Ok(false);
        }
        let sg = model.context.caps().effective_subgroup_size();
        if (NARROW_SUBGROUP_MIN_WIDTH..=NARROW_SUBGROUP_MAX_WIDTH).contains(&sg)
            && req.batch_tokens < MIN_LAYER_RANGE_KQUANT_NARROW_SUBGROUP_BATCH_TOKENS
            && range_has_kquant_weights(&self.weights, req.start_layer, req.end_layer)
        {
            return Ok(false);
        }
        if req.start_layer == req.end_layer {
            self.gpu_single_submit_batches
                .fetch_add(1, Ordering::Relaxed);
            LAYER_RANGE_GPU_BATCHED_GEMM_BATCHES.fetch_add(1, Ordering::Relaxed);
            return Ok(true);
        }
        let range_len = req.end_layer.saturating_sub(req.start_layer);
        if temp_state.layers.len() != range_len
            || !range_supports_batched_gpu_gemm(
                model,
                &self.weights,
                req.start_layer,
                req.end_layer,
            )
        {
            return Ok(false);
        }
        let needed_rows = req.batch_tokens.clamp(
            LAYER_RANGE_BATCH_MIN_SCRATCH_ROWS,
            LAYER_RANGE_BATCH_CHUNK_TOKENS,
        );
        let (gpu_state, mut scratch) =
            checkout_range_batch_exec(model, &self.kernels, &self.weights, needed_rows)?;

        let mut padded_layers = Vec::with_capacity(req.end_layer);
        for _ in 0..req.start_layer {
            padded_layers.push(LayerState::Gqa(flm_model::modules::gqa::GqaKvCache::new(
                0, 0,
            )));
        }
        padded_layers.append(&mut temp_state.layers);

        let mut temp_model_state = empty_head_model_state();
        temp_model_state.layers = padded_layers;
        temp_model_state.kv_precision = temp_state.kv_precision;
        let mut session = SessionState::from_model_state(temp_model_state);
        session.step = req.seq_pos;
        session.is_fully_resident = true;

        let exec_res = execute_batched_layer_range_gpu(
            model,
            &gpu_state,
            &mut session,
            &mut scratch,
            req.start_layer..req.end_layer,
            out_hidden,
            req.batch_tokens,
        );

        temp_state.layers = session
            .model_state
            .layers
            .drain(req.start_layer..req.end_layer)
            .collect();
        return_range_batch_exec(&model.context, gpu_state, scratch);

        if !exec_res? {
            return Ok(false);
        }
        self.gpu_single_submit_batches
            .fetch_add(1, Ordering::Relaxed);
        LAYER_RANGE_GPU_BATCHED_GEMM_BATCHES.fetch_add(1, Ordering::Relaxed);
        sync_batch_end_recurrent_states(temp_state, ctx.local_start, req, captured_kda_snaps)?;
        Ok(true)
    }

    /// Executes `req.batch_tokens` (> 1) tokens in a single `CommandStream` + single
    /// `submit_and_wait()` using true batched GPU GEMM (`mmq_kquant` / `gpu_batched`) when
    /// eligible, falling back to a reusable `ws.h_batch_buf` per-token loop otherwise.
    pub(super) fn execute_gpu_batch_single_submit(
        &self,
        ctx: &mut GpuTokenStepContext<'_>,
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
        let hidden_size = ctx.hidden_size;
        let local_start = ctx.local_start;
        let total_elems = out_hidden.len();
        if total_elems == 0 {
            return Ok(());
        }
        if self.try_execute_gpu_batch_gemm(ctx, temp_state, out_hidden, captured_kda_snaps)? {
            return Ok(());
        }
        let dev = model.context.as_ref();
        if ctx
            .ws
            .h_batch_buf
            .as_ref()
            .is_none_or(|b| b.len() < total_elems)
        {
            ctx.ws.h_batch_buf = Some(dev.storage::<f32>(total_elems).map_err(|e| {
                Error::Compute(format!("layer-range GPU h_batch_buf alloc failed: {e}"))
            })?);
        }
        let Some(ref h_batch_buf) = ctx.ws.h_batch_buf else {
            return Err(Error::Compute(
                "layer-range GPU h_batch_buf missing after allocation".to_owned(),
            ));
        };
        h_batch_buf.write_at(0, out_hidden).map_err(|e| {
            Error::Compute(format!("layer-range GPU h_batch_buf write failed: {e}"))
        })?;
        let shard_slices = self
            .slot_pool
            .as_ref()
            .map(ShardSlotPool::prepare_slices)
            .transpose()?;
        let hidden_bytes = (hidden_size as u64).saturating_mul(F32_BYTES_U64);
        let gtt_max_steps = crate::state::resolve_discrete_gtt_max_layer_steps_for_range(
            model,
            &self.weights,
            self.slot_pool.as_ref().map(ShardSlotPool::pool),
            req.start_layer..req.end_layer,
            req.batch_tokens,
        );
        let mut unflushed_gtt_steps = 0usize;
        let mut cmd = CommandStream::recording(Arc::clone(&model.context)).map_err(|e| {
            Error::Compute(format!(
                "layer-range GPU batch CommandStream recording failed: {e}"
            ))
        })?;
        for tok_idx in 0..req.batch_tokens {
            let tok_byte_off = (tok_idx as u64).saturating_mul(hidden_bytes);
            cmd.copy_buffer_offsets(h_batch_buf, tok_byte_off, &ctx.ws.h_buf, 0, hidden_bytes)
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| {
                    Error::Compute(format!("layer-range GPU batch copy-in failed: {e}"))
                })?;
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
                h_buf: &ctx.ws.h_buf,
                arena: &ctx.ws.arena,
                region_pool: Some(&ctx.ws.region_pool),
                out_logits: &ctx.ws.dummy_logits,
                hidden_clip: model.hidden_clip,
                clip_counter_buf: Some(&ctx.ws.clip_counter_buf),
                out_token_id: None,
                slot_pool: resolved_slot_pool,
                profiler: None,
                taps: None,
            };
            if let Some(max_steps) = gtt_max_steps {
                let range_len = req.end_layer.saturating_sub(req.start_layer);
                let range_scoped = params.state.layers.len() == range_len;
                for idx in req.start_layer..req.end_layer {
                    let state_idx = if range_scoped {
                        idx.saturating_sub(req.start_layer)
                    } else {
                        idx
                    };
                    model.record_layer_with_state_offset(
                        &mut cmd,
                        &params,
                        LayerIdx::new(idx),
                        state_idx,
                    )?;
                    unflushed_gtt_steps = unflushed_gtt_steps.saturating_add(1);
                    if unflushed_gtt_steps >= max_steps && idx.saturating_add(1) < req.end_layer {
                        cmd.submit_and_wait()
                            .and_then(|()| cmd.reset())
                            .map_err(|e| {
                                Error::Compute(format!(
                                    "layer-range GPU batch GTT slice flush failed: {e}"
                                ))
                            })?;
                        unflushed_gtt_steps = 0;
                    }
                }
            } else {
                model.record_layer_range(&mut cmd, &params, req.start_layer, req.end_layer)?;
            }
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| {
                    cmd.copy_buffer_offsets(
                        &ctx.ws.h_buf,
                        0,
                        h_batch_buf,
                        tok_byte_off,
                        hidden_bytes,
                    )
                })
                .map_err(|e| {
                    Error::Compute(format!("layer-range GPU batch copy-out failed: {e}"))
                })?;
            if tok_idx.saturating_add(1) < req.batch_tokens {
                if gtt_max_steps.is_some_and(|cap| unflushed_gtt_steps >= cap) {
                    cmd.submit_and_wait()
                        .and_then(|()| cmd.reset())
                        .map_err(|e| {
                            Error::Compute(format!(
                                "layer-range GPU batch inter-token GTT slice flush failed: {e}"
                            ))
                        })?;
                    unflushed_gtt_steps = 0;
                } else {
                    cmd.barrier(Stage::Transfer, Stage::Transfer).map_err(|e| {
                        Error::Compute(format!(
                            "layer-range GPU batch inter-token barrier failed: {e}"
                        ))
                    })?;
                }
            }
            for layer_state in &mut temp_state.layers {
                match layer_state {
                    LayerState::Gqa(cache) => cache.advance(),
                    LayerState::Mla(cache) => cache.advance(),
                    LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {}
                }
            }
        }
        cmd.submit_and_wait().map_err(|e| {
            Error::Compute(format!("layer-range GPU batch submit_and_wait failed: {e}"))
        })?;
        self.gpu_single_submit_batches
            .fetch_add(1, Ordering::Relaxed);
        h_batch_buf.read_into(out_hidden).map_err(|e| {
            Error::Compute(format!("layer-range GPU h_batch_buf readback failed: {e}"))
        })?;
        sync_batch_end_recurrent_states(temp_state, local_start, req, captured_kda_snaps)
    }
}
