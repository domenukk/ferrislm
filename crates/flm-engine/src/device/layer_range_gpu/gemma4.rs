//! Native Vulkan/`wgpu` GPU execution for sharded Gemma-4 `layer_range` stages (`Track L203.G`).
//!
//! Reuses [`crate::prefill::gpu_batched_gemma4`] (donor/shared-KV GQA attention with `v_norm_eps`
//! and proportional RoPE tables, `Affine4`/`Affine8`/`Kquant`/`AffineBits` projections, `GeGLU`
//! dense MLP, `PLE` `GeGLU` epilogue, and `layer_scalar`) while managing cross-shard
//! `SharedKvDonorSlice` GPU upload/readback and precomputed `Gemma4PleSlice` inputs.

use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{Error, LayerIdx, Result};
use flm_model::{
    model::{
        AttentionModule, ForwardParams, Gemma4ModelExt, LayerState, MlpModule, Model,
        graph_weights::{Gemma4Weights, MlpWeights},
    },
    modules::{QuantLinear, RepackedTiles, gqa::cache::GqaKvPrecision},
};
use flm_ops::registry::KernelRegistry;
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, DeviceBuffer, Stage, TypedBuffer};

use super::{
    GpuLayerRangeResources, GpuRangeWorkspace, LayerRange, RemoteLayerRangeRequest,
    RemoteLayerRangeResponse, ShardSlotPool, empty_range_model_state, resolve_sub_range_bounds,
};
use crate::{
    device::layer_range::{Gemma4PleSlice, LayerRangeAuxiliaryState, RangeModelState},
    prefill::{
        batched_gemm::{gemm_compatible, min_storage_offset_alignment_bytes},
        gpu_batched_gemma4::{
            ANDROID_SPIRV_MAX_UNFLUSHED_TOKEN_LAYERS, DEFAULT_MAX_UNFLUSHED_TOKEN_LAYERS,
            Gemma4AttnKvTarget, Gemma4BatchContext, Gemma4PleLayout, Gemma4PrefillBatchBuffers,
            gemma4_supports_batched_kv_precision, record_gemma4_dense_mlp_rows,
            record_gemma4_layer_attn_with_cache, record_gemma4_post_mlp_and_epilogue,
            record_prepare_gemma4_ple_rows, resolve_gqa_cache_for_batch, view,
        },
    },
};

const F32_BYTES_U64: u64 = size_of::<f32>() as u64;
const PREWARM_AFFINE8_MIN_OUT_U32: u32 = 16;
const PREWARM_AFFINE8_DEFAULT_GROUP_U32: u32 = 64;
const MAX_CACHED_RANGE_SCRATCHES: usize = 16;
/// Maximum `M == 1` decode layer span guaranteed to stay in one single `submit_and_wait()` when
/// discrete GTT slicing is inactive (`Gemma-4-E4B` has 42 layers; fits Mali watchdog budget).
const GEMMA4_DECODE_SINGLE_SUBMIT_MAX_LAYERS: usize = 42;
const ERR_MISSING_GEMMA4_EXT: &str = "Gemma-4 GPU layer-range forward requires model.gemma4_ext";
const ERR_MISSING_GEMMA4_WEIGHTS: &str =
    "Gemma-4 GPU layer-range forward requires uploaded GraphWeights::gemma4()";

static GEMMA4_GPU_SUBMITS_TOTAL: AtomicU64 = AtomicU64::new(0);
static GEMMA4_RANGE_SCRATCH_ALLOCS_TOTAL: AtomicU64 = AtomicU64::new(0);

fn compute_err(context: &str, err: impl std::fmt::Display) -> Error {
    Error::Compute(format!("Gemma-4 GPU {context}: {err}"))
}

#[derive(Debug)]
struct Gemma4RangeScratch {
    device: Weak<dyn ComputeDevice>,
    h_batch_buf: Weak<dyn DeviceBuffer>,
    max_elems: usize,
    max_tokens: usize,
    max_top_k: usize,
    max_hidden: usize,
    m_in_batch_buf: TypedBuffer<f32>,
    tokens_buf: TypedBuffer<u32>,
    router_indices_buf: Option<TypedBuffer<u32>>,
    router_weights_buf: Option<TypedBuffer<f32>>,
    zero_hidden_buf: Option<TypedBuffer<f32>>,
}

static GEMMA4_RANGE_SCRATCH_POOL: OnceLock<Mutex<Vec<Arc<Gemma4RangeScratch>>>> = OnceLock::new();

impl Gemma4RangeScratch {
    fn get_or_alloc(
        model: &Model,
        h_batch_buf: &Arc<dyn DeviceBuffer>,
        total_elems: usize,
        m_len: usize,
        moe_top_k: Option<usize>,
    ) -> Result<Arc<Self>> {
        let (req_elems, req_tokens) = (total_elems.max(1), m_len.max(1));
        let req_top_k = moe_top_k.map_or(0, |k| k.max(1));
        let req_hidden = if req_top_k > 0 {
            model.config.hidden_size.max(1)
        } else {
            0
        };
        let mut guard = GEMMA4_RANGE_SCRATCH_POOL
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .map_err(|e| compute_err("range scratch pool lock", e))?;
        guard.retain(|s| s.device.strong_count() > 0 && s.h_batch_buf.strong_count() > 0);
        let (dev_weak, buf_weak) = (Arc::downgrade(&model.context), Arc::downgrade(h_batch_buf));
        if let Some(pos) = guard.iter().position(|s| {
            Weak::ptr_eq(&s.device, &dev_weak)
                && Weak::ptr_eq(&s.h_batch_buf, &buf_weak)
                && s.max_elems >= req_elems
                && s.max_tokens >= req_tokens
                && s.max_top_k >= req_top_k
                && s.max_hidden >= req_hidden
        }) {
            let hit = guard.remove(pos);
            let cloned = Arc::clone(&hit);
            guard.push(hit);
            return Ok(cloned);
        }
        guard.retain(|s| {
            !(Weak::ptr_eq(&s.device, &dev_weak) && Weak::ptr_eq(&s.h_batch_buf, &buf_weak))
        });
        let dev = model.context.as_ref();
        let m_in_batch_buf = dev
            .storage::<f32>(req_elems)
            .map_err(|e| compute_err("m_in_batch_buf alloc", e))?;
        let tokens_buf = dev
            .storage::<u32>(req_tokens)
            .map_err(|e| compute_err("tokens_buf alloc", e))?;
        let (router_indices_buf, router_weights_buf, zero_hidden_buf) = if req_top_k > 0 {
            let idx_b = dev
                .storage::<u32>(req_top_k)
                .map_err(|e| compute_err("router_indices_buf alloc", e))?;
            let w_b = dev
                .storage::<f32>(req_top_k)
                .map_err(|e| compute_err("router_weights_buf alloc", e))?;
            let zero_b = dev
                .storage::<f32>(req_hidden)
                .map_err(|e| compute_err("zero_hidden_buf alloc", e))?;
            zero_b
                .write(&vec![0.0_f32; req_hidden])
                .map_err(|e| compute_err("zero_hidden_buf init", e))?;
            (Some(idx_b), Some(w_b), Some(zero_b))
        } else {
            (None, None, None)
        };
        let created = Arc::new(Self {
            device: dev_weak,
            h_batch_buf: buf_weak,
            max_elems: req_elems,
            max_tokens: req_tokens,
            max_top_k: req_top_k,
            max_hidden: req_hidden,
            m_in_batch_buf,
            tokens_buf,
            router_indices_buf,
            router_weights_buf,
            zero_hidden_buf,
        });
        GEMMA4_RANGE_SCRATCH_ALLOCS_TOTAL.fetch_add(1, Ordering::Relaxed);
        if guard.len() >= MAX_CACHED_RANGE_SCRATCHES {
            guard.remove(0);
        }
        guard.push(Arc::clone(&created));
        drop(guard);
        Ok(created)
    }
}

struct Gemma4WindowInput<'a> {
    start_layer: usize,
    end_layer: usize,
    step_pos: usize,
    step_m: usize,
    hidden_in: &'a [f32],
    tokens: Option<&'a [u32]>,
    ple_data_override: Option<(&'a [f32], Gemma4PleLayout)>,
    ple_override: Option<(usize, usize)>,
    moe_top_k: Option<usize>,
}

struct Gemma4WindowRuntime<'a> {
    model: &'a Model,
    ext: &'a Gemma4ModelExt,
    gw: &'a Gemma4Weights,
    ws: &'a GpuRangeWorkspace,
}

/// Prewarms dynamic `Affine8` GPU pipelines for Gemma-4 PLE projections across `range`.
pub(super) fn prewarm_gemma4_range_kernels(
    model: &Model,
    range: LayerRange,
    kernels: &KernelRegistry,
) {
    let Some(ext) = model.gemma4_ext.as_deref() else {
        return;
    };
    let mut affine8_groups = Vec::new();
    let mut record_a8 = |lin: &QuantLinear| {
        if matches!(lin.repacked_tile_4x8(), Some(RepackedTiles::Affine8(_)))
            && lin.group_size > 0
            && !affine8_groups.contains(&lin.group_size)
        {
            affine8_groups.push(lin.group_size);
        }
    };
    if range.start == 0
        && let Some(ref ple) = ext.per_layer_embed
    {
        record_a8(&ple.per_layer_model_projection);
    }
    for le in ext.layers.iter().take(range.end).skip(range.start) {
        if let Some(ref gate) = le.per_layer_input_gate {
            record_a8(gate);
        }
        if let Some(ref proj) = le.per_layer_projection {
            record_a8(proj);
        }
    }
    let dev = model.context.as_ref();
    for gs in affine8_groups {
        let gs_u32 = match u32::try_from(gs) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(group_size = gs, error = %err, "Affine8 group_size overflows u32");
                PREWARM_AFFINE8_DEFAULT_GROUP_U32
            }
        };
        if let Err(err) = flm_model::model::graph_weights::get_or_compile_qmv_affine8_best(
            dev,
            kernels.dtype,
            gs,
            (PREWARM_AFFINE8_MIN_OUT_U32, gs_u32),
        ) {
            tracing::debug!(group_size = gs, error = %err, "prewarm Gemma-4 qmv_affine8_best skipped");
        }
        if let Err(err) = flm_model::model::graph_weights::get_or_compile_dequant_affine8_kernel(
            dev,
            kernels.dtype,
            gs,
        ) {
            tracing::debug!(group_size = gs, error = %err, "prewarm Gemma-4 dequant_affine8 skipped");
        }
    }
    // Prewarm batched Affine4 GEMM tiles + WHT-KV4 pack/decode pipelines for Gemma-4 head dims
    // so M=2..4 speculative verify and M>1 prefill never stall on cold Mali SPIR-V compilation.
    if let Err(err) = kernels.gemm_4bit_tiled_m16_pinned(&model.context) {
        tracing::debug!(error = %err, "prewarm Gemma-4 gemm_4bit_tiled_m16 skipped");
    }
    if let Err(err) = kernels.gemm_4bit_tiled_m24_pinned(&model.context) {
        tracing::debug!(error = %err, "prewarm Gemma-4 gemm_4bit_tiled_m24 skipped");
    }
    if model.context.caps().has_integer_dot_product
        && let Err(err) = kernels.mmq_4bit_packed_kernel()
    {
        tracing::debug!(error = %err, "prewarm Gemma-4 mmq_4bit_packed skipped");
    }
    let mut head_dims = Vec::new();
    for layer in model.layers.iter().take(range.end).skip(range.start) {
        if let AttentionModule::Gqa(gqa) = &layer.attention
            && gqa.head_dim > 0
            && !head_dims.contains(&gqa.head_dim)
        {
            head_dims.push(gqa.head_dim);
        }
    }
    for hd in head_dims {
        match flm_ops::kernels::wht_kv::select_gpu_wht_block(hd) {
            Ok(wht_block) => {
                if let Err(err) = flm_ops::kernels::wht_kv::get_or_compile_wht_kv_pack_kernel(
                    &model.context,
                    flm_ops::kernels::wht_kv::WhtKvPackSpec {
                        wht_block,
                        use_dc_mean: false,
                        emit_sketch: false,
                        indirect_pos: false,
                    },
                ) {
                    tracing::debug!(head_dim = hd, error = %err, "prewarm Gemma-4 wht_kv_pack skipped");
                }
                if let Err(err) = flm_ops::kernels::wht_kv::get_or_compile_gqa_wht_kv4_kernel(
                    &model.context,
                    flm_ops::kernels::wht_kv::GqaWhtKv4Spec {
                        wht_block,
                        sparse_paged: false,
                        use_centroids: false,
                        indirect_pos: false,
                    },
                ) {
                    tracing::debug!(head_dim = hd, error = %err, "prewarm Gemma-4 gqa_wht_kv4 skipped");
                }
            }
            Err(err) => {
                tracing::debug!(head_dim = hd, error = %err, "prewarm Gemma-4 WHT block unsupported");
            }
        }
    }
}

fn ensure_h_batch_buf(
    dev: &dyn ComputeDevice,
    ws: &mut GpuRangeWorkspace,
    total_elems: usize,
) -> Result<()> {
    let req_elems = total_elems.max(1);
    if ws.h_batch_buf.as_ref().is_none_or(|b| b.len() < req_elems) {
        ws.h_batch_buf = Some(
            dev.storage::<f32>(req_elems)
                .map_err(|e| compute_err("h_batch_buf alloc", e))?,
        );
    }
    Ok(())
}

fn max_moe_top_k_in_range(model: &Model, start_layer: usize, end_layer: usize) -> Option<usize> {
    model
        .layers
        .iter()
        .take(end_layer)
        .skip(start_layer)
        .filter_map(|layer| match &layer.mlp {
            MlpModule::Moe(moe) => Some(moe.top_k),
            MlpModule::Dense(_) => None,
        })
        .max()
}

fn validate_incoming_ple_and_tokens(
    req: &RemoteLayerRangeRequest,
    in_aux: &LayerRangeAuxiliaryState,
) -> Result<Option<(usize, usize)>> {
    if let Some(ref toks) = req.tokens
        && toks.len() != req.batch_tokens
    {
        return Err(Error::InvalidShape(format!(
            "Gemma-4 request carries {} token_ids for batch_tokens={}",
            toks.len(),
            req.batch_tokens
        )));
    }
    let Some(ref ple) = in_aux.ple_slice else {
        return Ok(None);
    };
    ple.validate()?;
    if ple.batch_tokens != req.batch_tokens {
        return Err(Error::InvalidShape(format!(
            "Gemma-4 PLE slice batch_tokens ({}) != request batch_tokens ({})",
            ple.batch_tokens, req.batch_tokens
        )));
    }
    if ple.start_layer > req.start_layer || ple.end_layer < req.end_layer {
        return Err(Error::InvalidShape(format!(
            "Gemma-4 PLE slice layers {}..{} do not cover requested range {}..{}",
            ple.start_layer, ple.end_layer, req.start_layer, req.end_layer
        )));
    }
    Ok(Some((ple.ple_dim, ple.num_layers())))
}

fn range_supports_batched_gemma4(
    model: &Model,
    ext: &Gemma4ModelExt,
    range_state: &RangeModelState,
    start_layer: usize,
    end_layer: usize,
) -> bool {
    let min_align = min_storage_offset_alignment_bytes(model.context.as_ref());
    let f32_bytes = size_of::<f32>();
    let hidden_bytes = model.config.hidden_size.saturating_mul(f32_bytes);
    if hidden_bytes == 0 || !hidden_bytes.is_multiple_of(min_align) {
        return false;
    }
    for layer_idx in start_layer..end_layer {
        let (Some(layer), Some(le)) = (model.layers.get(layer_idx), ext.layers.get(layer_idx))
        else {
            return false;
        };
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            return false;
        };
        if !gemm_compatible(&gqa.q_proj) || !gemm_compatible(&gqa.o_proj) {
            return false;
        }
        let q_dim_bytes = gqa
            .num_heads
            .saturating_mul(gqa.head_dim)
            .saturating_mul(f32_bytes);
        if !gqa.attn_output_gate && gqa.q_bias.is_some() && !q_dim_bytes.is_multiple_of(min_align) {
            return false;
        }
        let kv_dim_bytes = gqa
            .num_kv_heads
            .saturating_mul(gqa.head_dim)
            .saturating_mul(f32_bytes);
        let target_cache = if let Some(src_idx) = le.kv_shared_from {
            match src_idx.checked_sub(range_state.range.start) {
                Some(src_local) => range_state.layers.get(src_local),
                None => range_state.donor_layers.get(&src_idx),
            }
        } else {
            if !gemm_compatible(&gqa.k_proj)
                || !gemm_compatible(&gqa.v_proj)
                || ((gqa.k_bias.is_some() || gqa.v_bias.is_some())
                    && !kv_dim_bytes.is_multiple_of(min_align))
            {
                return false;
            }
            layer_idx
                .checked_sub(range_state.range.start)
                .and_then(|local| range_state.layers.get(local))
        };
        if !matches!(
            target_cache,
            Some(LayerState::Gqa(c))
                if gemma4_supports_batched_kv_precision(gqa, c.gqa_precision(), min_align)
        ) {
            return false;
        }
        if let MlpModule::Dense(dense) = &layer.mlp
            && (!gemm_compatible(&dense.gate_proj)
                || !gemm_compatible(&dense.up_proj)
                || !gemm_compatible(&dense.down_proj))
        {
            return false;
        }
        if le
            .per_layer_input_gate
            .as_ref()
            .is_some_and(|g| !gemm_compatible(g))
            || le
                .per_layer_projection
                .as_ref()
                .is_some_and(|p| !gemm_compatible(p))
        {
            return false;
        }
    }
    true
}

fn prepare_gemma4_window_ple_gpu(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    (ext, gw): (&Gemma4ModelExt, &Gemma4Weights),
    tokens_buf: &TypedBuffer<u32>,
    bufs: &Gemma4PrefillBatchBuffers,
    win: &Gemma4WindowInput<'_>,
) -> Result<Option<Gemma4PleLayout>> {
    if let Some((ple_data, layout)) = win.ple_data_override {
        bufs.ple_proj_batch
            .write_at(0, ple_data)
            .map_err(|e| compute_err("ple_proj_batch upload", e))?;
        return Ok(Some(layout));
    }
    let range_requires_ple = (win.start_layer..win.end_layer).any(|l_idx| {
        ext.layers
            .get(l_idx)
            .is_some_and(|le| le.per_layer_input_gate.is_some())
    });
    if !range_requires_ple {
        return Ok(None);
    }
    let Some(ref ple) = ext.per_layer_embed else {
        return Err(Error::Config(format!(
            "Gemma-4 range {}..{} has PLE-gated layers but neither head ple_slice nor local per_layer_embed is available",
            win.start_layer, win.end_layer
        )));
    };
    let Some(tokens) = win.tokens else {
        return Err(Error::InvalidArgument(format!(
            "Gemma-4 range {}..{} requires token_ids (x-flm-tokens) or head ple_slice for PLE computation",
            win.start_layer, win.end_layer
        )));
    };
    let layout = Gemma4PleLayout {
        ple_dim: ple.ple_dim,
        num_layers: ple.num_layers,
        start_layer: 0,
    };
    if win.start_layer == 0
        && let Some(ref ple_w) = gw.ple
        && (win.step_m == 1 || gemm_compatible(&ple.per_layer_model_projection))
    {
        record_prepare_gemma4_ple_rows(cmd, ctx, tokens_buf, tokens, ple, ple_w, bufs)?;
        return Ok(Some(layout));
    }
    let (mut ple_tok, mut ple_proj) = (Vec::new(), Vec::new());
    let computed_dim = if win.start_layer == 0 {
        ctx.model.prepare_gemma4_ple_batch(
            tokens,
            win.step_m,
            win.hidden_in,
            &mut ple_tok,
            &mut ple_proj,
        )?
    } else {
        if ctx.model.word_embeddings.out_features == 0 {
            return Err(Error::Config(format!(
                "Gemma-4 range {}..{} requires head ple_slice or resident word_embeddings to compute PLE locally",
                win.start_layer, win.end_layer
            )));
        }
        let mut embed_h = vec![0.0_f32; win.hidden_in.len()];
        ctx.model
            .word_embeddings
            .embed_gather(tokens, None, &mut embed_h)?;
        for val in &mut embed_h {
            *val *= ext.embed_scale;
        }
        ctx.model.prepare_gemma4_ple_batch(
            tokens,
            win.step_m,
            &embed_h,
            &mut ple_tok,
            &mut ple_proj,
        )?
    };
    let Some(ple_dim) = computed_dim else {
        return Err(Error::Config(format!(
            "Gemma-4 range {}..{} failed to initialize PLE scratch for PLE-gated layers",
            win.start_layer, win.end_layer
        )));
    };
    ple_proj.truncate(
        win.step_m
            .saturating_mul(ple.num_layers)
            .saturating_mul(ple_dim),
    );
    bufs.ple_proj_batch
        .write_at(0, &ple_proj)
        .map_err(|e| compute_err("local ple_proj_batch upload", e))?;
    Ok(Some(layout))
}

fn resolve_gemma4_range_kv_target(
    range_state: &RangeModelState,
    layer_idx: usize,
    kv_shared_from: Option<usize>,
    kv_dim: usize,
    step_pos: usize,
    step_m: usize,
) -> Result<(TypedBuffer<f32>, GqaKvPrecision, usize, bool)> {
    let write_kv = kv_shared_from.is_none();
    let (cache_idx, cache) = if let Some(src_idx) = kv_shared_from {
        let state_ref = match src_idx.checked_sub(range_state.range.start) {
            Some(src_local) => range_state.layers.get(src_local),
            None => range_state.donor_layers.get(&src_idx),
        };
        let Some(LayerState::Gqa(c)) = state_ref else {
            return Err(Error::Config(format!(
                "layer {layer_idx}: shared KV donor layer {src_idx} is not a GQA state"
            )));
        };
        let min_required = step_pos.saturating_add(step_m);
        if c.len() < min_required {
            return Err(Error::InvalidArgument(format!(
                "layer {layer_idx}: shared KV donor layer {src_idx} len ({}) < required {min_required}",
                c.len()
            )));
        }
        (src_idx, c)
    } else {
        let local_idx = layer_idx
            .checked_sub(range_state.range.start)
            .ok_or_else(|| {
                Error::Config(format!(
                    "layer {layer_idx} < range start {}",
                    range_state.range.start
                ))
            })?;
        let Some(LayerState::Gqa(c)) = range_state.layers.get(local_idx) else {
            return Err(Error::Config(format!(
                "layer {layer_idx}: Gemma-4 GPU range layer is not a GQA state"
            )));
        };
        if c.len() != step_pos {
            return Err(Error::InvalidArgument(format!(
                "layer {layer_idx}: GQA KV cache len ({}) != expected seq_pos ({step_pos})",
                c.len()
            )));
        }
        (layer_idx, c)
    };
    let (kv_buf, precision, value_offset) =
        resolve_gqa_cache_for_batch(cache, cache_idx, kv_dim, step_pos.saturating_add(step_m))?;
    Ok((kv_buf.clone(), precision, value_offset, write_kv))
}

fn slice_ple_for_token(ple: &Gemma4PleSlice, tok_idx: usize) -> Result<(&[f32], Gemma4PleLayout)> {
    let layers = ple.num_layers();
    let tok_stride = layers.saturating_mul(ple.ple_dim);
    let start = tok_idx.saturating_mul(tok_stride);
    let end = start.saturating_add(tok_stride);
    let data = ple.data.get(start..end).ok_or_else(|| {
        Error::InvalidShape(format!(
            "PLE token slice {start}..{end} out of bounds for len {}",
            ple.data.len()
        ))
    })?;
    Ok((
        data,
        Gemma4PleLayout {
            ple_dim: ple.ple_dim,
            num_layers: layers,
            start_layer: ple.start_layer,
        },
    ))
}

impl GpuLayerRangeResources {
    /// Total number of GPU `CommandStream::submit_and_wait()` submissions issued by Gemma-4
    /// `layer_range` execution (`Track L207.A`).
    #[must_use]
    pub fn gemma4_gpu_submits_total() -> u64 {
        GEMMA4_GPU_SUBMITS_TOTAL.load(Ordering::Relaxed)
    }

    /// Resets [`Self::gemma4_gpu_submits_total`] to zero (`Track L207.A`).
    pub fn reset_gemma4_gpu_submits_total() {
        GEMMA4_GPU_SUBMITS_TOTAL.store(0, Ordering::Relaxed);
    }

    /// Total number of `Gemma4RangeScratch` device-buffer allocations performed (`Track L207.A`).
    #[must_use]
    pub fn gemma4_range_scratch_allocs_total() -> u64 {
        GEMMA4_RANGE_SCRATCH_ALLOCS_TOTAL.load(Ordering::Relaxed)
    }

    /// Resets [`Self::gemma4_range_scratch_allocs_total`] to zero (`Track L207.A`).
    pub fn reset_gemma4_range_scratch_allocs_total() {
        GEMMA4_RANGE_SCRATCH_ALLOCS_TOTAL.store(0, Ordering::Relaxed);
    }

    /// Executes a Gemma-4 layer range `[req.start_layer, req.end_layer)` natively on GPU
    /// (`Vulkan` / `wgpu`), including `PLE` inputs and intra-shard or cross-shard `kv_shared_from`
    /// donor KV propagation (`Track L203.G`).
    ///
    /// # Errors
    /// Returns [`Error`] on missing `gemma4_ext`/weights, context overflow, missing PLE/donor aux
    /// inputs, or GPU allocation/dispatch/readback failure.
    pub fn forward_gemma4_range_gpu_with_aux(
        &self,
        model: &Model,
        req: &RemoteLayerRangeRequest,
        in_aux: &LayerRangeAuxiliaryState,
        device_id: usize,
        range_state: &mut RangeModelState,
    ) -> Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
        let hidden_size = model.config.hidden_size;
        let total_elems = req.batch_tokens.saturating_mul(hidden_size);
        if req.hidden_state.len() != total_elems {
            return Err(Error::InvalidShape(format!(
                "RemoteLayerRangeRequest hidden_state length {} != batch_tokens ({}) * hidden_size ({hidden_size})",
                req.hidden_state.len(),
                req.batch_tokens
            )));
        }
        let ext = model
            .gemma4_ext
            .as_deref()
            .ok_or_else(|| Error::Config(ERR_MISSING_GEMMA4_EXT.to_owned()))?;
        let gw = self
            .weights
            .gemma4()
            .ok_or_else(|| Error::Config(ERR_MISSING_GEMMA4_WEIGHTS.to_owned()))?;
        let max_context = range_state.effective_max_context(model);
        let required_seq_len = req.seq_pos.saturating_add(req.batch_tokens.max(1));
        if required_seq_len > max_context {
            return Err(Error::InvalidShape(format!(
                "layer-range request seq_pos ({}) + batch_tokens ({}) = {required_seq_len} exceeds fitted max_context ({max_context})",
                req.seq_pos, req.batch_tokens
            )));
        }
        let (local_start, local_end) = resolve_sub_range_bounds(req, range_state)?;
        let ple_override = validate_incoming_ple_and_tokens(req, in_aux)?;
        if local_start == local_end {
            let out_aux = range_state.build_downstream_gemma4_aux_gpu(
                ext,
                req,
                in_aux,
                model.layers.len(),
            )?;
            return Ok((
                RemoteLayerRangeResponse {
                    start_layer: req.start_layer,
                    end_layer: req.end_layer,
                    device: device_id,
                    hidden_state: req.hidden_state.clone(),
                },
                out_aux,
            ));
        }

        self.validate_gemma4_moe_residency(model, req.start_layer, req.end_layer)?;
        range_state.ensure_gemma4_device_kv_capacity(model, ext, req, max_context)?;
        let kv_len_snapshot = range_state.snapshot_gemma4_kv_lens();
        let (out_hidden, out_aux) = match self.execute_gemma4_range_body(
            (model, ext, gw),
            req,
            in_aux,
            (ple_override, total_elems),
            range_state,
        ) {
            Ok(outputs) => outputs,
            Err(err) => {
                range_state.rollback_gemma4_kv_lens(&kv_len_snapshot);
                return Err(err);
            }
        };
        self.gpu_forwards.fetch_add(1, Ordering::Relaxed);
        Ok((
            RemoteLayerRangeResponse {
                start_layer: req.start_layer,
                end_layer: req.end_layer,
                device: device_id,
                hidden_state: out_hidden,
            },
            out_aux,
        ))
    }

    fn validate_gemma4_moe_residency(
        &self,
        model: &Model,
        start_layer: usize,
        end_layer: usize,
    ) -> Result<()> {
        let has_moe = model
            .layers
            .iter()
            .take(end_layer)
            .skip(start_layer)
            .any(|layer| matches!(layer.mlp, MlpModule::Moe(_)));
        if !has_moe {
            return Ok(());
        }
        if self.demand_pager.is_some() || self.slot_pool.is_some() {
            return Err(Error::Config(format!(
                "Gemma-4 GPU layer-range {start_layer}..{end_layer} MoE execution does not support demand_pager or ShardSlotPool (requires fully device-resident MoE weights without router_resolve)"
            )));
        }
        for layer_idx in start_layer..end_layer {
            let lw = self.weights.layer(LayerIdx::new(layer_idx))?;
            if matches!(&lw.mlp, MlpWeights::Moe(mw) if mw.is_streaming) {
                return Err(Error::Config(format!(
                    "Gemma-4 GPU layer-range layer {layer_idx} uses streaming MoE weights, which require router_resolve"
                )));
            }
        }
        Ok(())
    }

    fn execute_gemma4_range_body(
        &self,
        (model, ext, gw): (&Model, &Gemma4ModelExt, &Gemma4Weights),
        req: &RemoteLayerRangeRequest,
        in_aux: &LayerRangeAuxiliaryState,
        (ple_override, total_elems): (Option<(usize, usize)>, usize),
        range_state: &mut RangeModelState,
    ) -> Result<(Vec<f32>, LayerRangeAuxiliaryState)> {
        let hidden_size = model.config.hidden_size;
        range_state.ingest_cross_shard_donors_gpu(ext, req, in_aux)?;

        let can_batch = req.batch_tokens == 1
            || range_supports_batched_gemma4(
                model,
                ext,
                range_state,
                req.start_layer,
                req.end_layer,
            );
        let window_m = if can_batch { req.batch_tokens } else { 1 };
        let moe_top_k = max_moe_top_k_in_range(model, req.start_layer, req.end_layer);

        let mut ws_guard = self
            .workspace
            .lock()
            .map_err(|e| compute_err("workspace mutex poisoned", e))?;
        ensure_h_batch_buf(
            model.context.as_ref(),
            &mut ws_guard,
            window_m.saturating_mul(hidden_size),
        )?;
        let rt = Gemma4WindowRuntime {
            model,
            ext,
            gw,
            ws: &ws_guard,
        };
        let mut out_hidden = vec![0.0_f32; total_elems];
        self.dispatch_gemma4_range_windows(
            &rt,
            req,
            in_aux,
            (can_batch, ple_override, moe_top_k),
            range_state,
            &mut out_hidden,
        )?;
        drop(ws_guard);

        let out_aux =
            range_state.build_downstream_gemma4_aux_gpu(ext, req, in_aux, model.layers.len())?;
        Ok((out_hidden, out_aux))
    }

    fn dispatch_gemma4_range_windows(
        &self,
        rt: &Gemma4WindowRuntime<'_>,
        req: &RemoteLayerRangeRequest,
        in_aux: &LayerRangeAuxiliaryState,
        (can_batch, ple_override, moe_top_k): (bool, Option<(usize, usize)>, Option<usize>),
        range_state: &mut RangeModelState,
        out_hidden: &mut [f32],
    ) -> Result<()> {
        if can_batch {
            let ple_data_override = in_aux.ple_slice.as_ref().map(|p| {
                (
                    p.data.as_slice(),
                    Gemma4PleLayout {
                        ple_dim: p.ple_dim,
                        num_layers: p.num_layers(),
                        start_layer: p.start_layer,
                    },
                )
            });
            let win = Gemma4WindowInput {
                start_layer: req.start_layer,
                end_layer: req.end_layer,
                step_pos: req.seq_pos,
                step_m: req.batch_tokens,
                hidden_in: &req.hidden_state,
                tokens: req.tokens.as_deref(),
                ple_data_override,
                ple_override,
                moe_top_k,
            };
            self.execute_gemma4_gpu_window(rt, range_state, &win, out_hidden)?;
            if req.batch_tokens > 1 {
                self.gpu_single_submit_batches
                    .fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }
        let hidden_size = rt.model.config.hidden_size;
        for tok_idx in 0..req.batch_tokens {
            let h_start = tok_idx.saturating_mul(hidden_size);
            let h_end = h_start.saturating_add(hidden_size);
            let hidden_in = req.hidden_state.get(h_start..h_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "input hidden slice {h_start}..{h_end} out of bounds"
                ))
            })?;
            let hidden_out = out_hidden.get_mut(h_start..h_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "output hidden slice {h_start}..{h_end} out of bounds"
                ))
            })?;
            let tok_slice = req
                .tokens
                .as_deref()
                .and_then(|ts| ts.get(tok_idx..tok_idx.saturating_add(1)));
            let ple_data_override = in_aux
                .ple_slice
                .as_ref()
                .map(|p| slice_ple_for_token(p, tok_idx))
                .transpose()?;
            let win = Gemma4WindowInput {
                start_layer: req.start_layer,
                end_layer: req.end_layer,
                step_pos: req.seq_pos.saturating_add(tok_idx),
                step_m: 1,
                hidden_in,
                tokens: tok_slice,
                ple_data_override,
                ple_override,
                moe_top_k,
            };
            self.execute_gemma4_gpu_window(rt, range_state, &win, hidden_out)?;
        }
        Ok(())
    }

    fn execute_gemma4_gpu_window(
        &self,
        rt: &Gemma4WindowRuntime<'_>,
        range_state: &mut RangeModelState,
        win: &Gemma4WindowInput<'_>,
        out_hidden: &mut [f32],
    ) -> Result<()> {
        let Some(ref h_batch_buf) = rt.ws.h_batch_buf else {
            return Err(Error::Compute(
                "Gemma-4 GPU layer-range h_batch_buf missing after allocation".to_owned(),
            ));
        };
        h_batch_buf
            .write_at(0, win.hidden_in)
            .map_err(|e| compute_err("h_batch_buf write", e))?;
        let required_tokens_slots = if win.ple_data_override.is_some() || win.tokens.is_none() {
            1
        } else {
            win.step_m
        };
        let g4_ws = Gemma4RangeScratch::get_or_alloc(
            rt.model,
            h_batch_buf.device_buffer(),
            win.step_m.saturating_mul(rt.model.config.hidden_size),
            required_tokens_slots,
            win.moe_top_k,
        )?;
        let bufs = Gemma4PrefillBatchBuffers::get_or_alloc_with_ple(
            rt.model,
            rt.ext,
            h_batch_buf.device_buffer(),
            win.step_m,
            win.ple_override,
        )?;
        let ctx = Gemma4BatchContext {
            model: rt.model,
            kernels: self.kernels.as_ref(),
            clip_counter_buf: &rt.ws.clip_counter_buf,
            h_batch_buf,
            m_in_batch_buf: &g4_ws.m_in_batch_buf,
            m_len: win.step_m,
        };
        let mut cmd = CommandStream::recording(Arc::clone(&rt.model.context))
            .map_err(|e| compute_err("CommandStream recording", e))?;
        let ple_layout = prepare_gemma4_window_ple_gpu(
            &mut cmd,
            &ctx,
            (rt.ext, rt.gw),
            &g4_ws.tokens_buf,
            &bufs,
            win,
        )?;
        let base_max_unflushed = if cfg!(target_os = "android") && rt.model.context.supports_spirv()
        {
            ANDROID_SPIRV_MAX_UNFLUSHED_TOKEN_LAYERS
        } else {
            DEFAULT_MAX_UNFLUSHED_TOKEN_LAYERS
        };
        let max_unflushed = if win.step_m == 1 {
            base_max_unflushed.max(GEMMA4_DECODE_SINGLE_SUBMIT_MAX_LAYERS)
        } else {
            base_max_unflushed
        };
        let gtt_weight_passes = crate::state::prefill_weight_passes_for_chunk(win.step_m);
        let gtt_max_steps = crate::state::resolve_discrete_gtt_max_layer_steps_for_range(
            rt.model,
            &self.weights,
            self.slot_pool.as_ref().map(ShardSlotPool::pool),
            win.start_layer..win.end_layer,
            gtt_weight_passes,
        );
        let (mut unflushed_tok_layers, mut unflushed_gtt) = (0usize, 0usize);
        for layer_idx in win.start_layer..win.end_layer {
            self.record_gemma4_range_layer(
                &mut cmd,
                &ctx,
                (rt, &g4_ws, &bufs),
                range_state,
                (layer_idx, win.step_pos, win.step_m, ple_layout),
            )?;
            unflushed_tok_layers = unflushed_tok_layers.saturating_add(win.step_m);
            unflushed_gtt = unflushed_gtt.saturating_add(1);
            let hit_gtt = gtt_max_steps.is_some_and(|cap| unflushed_gtt >= cap);
            if (unflushed_tok_layers >= max_unflushed || hit_gtt)
                && layer_idx.saturating_add(1) < win.end_layer
            {
                cmd.submit_and_wait()
                    .and_then(|()| cmd.reset())
                    .map_err(|e| compute_err("slice flush", e))?;
                GEMMA4_GPU_SUBMITS_TOTAL.fetch_add(1, Ordering::Relaxed);
                unflushed_tok_layers = 0;
                unflushed_gtt = 0;
            }
        }
        cmd.submit_and_wait()
            .map_err(|e| compute_err("submit_and_wait", e))?;
        GEMMA4_GPU_SUBMITS_TOTAL.fetch_add(1, Ordering::Relaxed);
        h_batch_buf
            .read_into(out_hidden)
            .map_err(|e| compute_err("h_batch_buf readback", e))
    }

    fn record_gemma4_range_layer(
        &self,
        cmd: &mut CommandStream,
        ctx: &Gemma4BatchContext<'_>,
        (rt, g4_ws, bufs): (
            &Gemma4WindowRuntime<'_>,
            &Gemma4RangeScratch,
            &Gemma4PrefillBatchBuffers,
        ),
        range_state: &mut RangeModelState,
        (layer_idx, step_pos, step_m, ple_layout): (usize, usize, usize, Option<Gemma4PleLayout>),
    ) -> Result<()> {
        let idx = LayerIdx::new(layer_idx);
        let layer = rt
            .model
            .layers
            .get(layer_idx)
            .ok_or_else(|| Error::Config(format!("layer {layer_idx} out of bounds")))?;
        if !layer.is_active() {
            return Err(Error::Config(format!(
                "layer {layer_idx} is inactive on this node (loaded with sparse ActiveLayerMask)"
            )));
        }
        let le = rt
            .ext
            .layers
            .get(layer_idx)
            .ok_or_else(|| Error::Config(format!("gemma4_ext layer {layer_idx} missing")))?;
        let lw = self.weights.layer(idx)?;
        let gle = rt.gw.layer(idx)?;
        let AttentionModule::Gqa(gqa) = &layer.attention else {
            return Err(Error::Config(format!(
                "Gemma-4 GPU layer {layer_idx} requires GQA attention"
            )));
        };
        let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
        let (kv_buf, precision, value_offset, write_kv) = resolve_gemma4_range_kv_target(
            range_state,
            layer_idx,
            gle.kv_shared_from,
            kv_dim,
            step_pos,
            step_m,
        )?;
        let kv_target = Gemma4AttnKvTarget {
            kv_buf: &kv_buf,
            precision,
            value_offset,
            base_pos: step_pos,
            write_kv,
        };
        record_gemma4_layer_attn_with_cache(
            cmd,
            ctx,
            (layer, le, lw, rt.gw, gle),
            &kv_target,
            bufs,
            layer_idx,
        )?;
        if write_kv && let Some(LayerState::Gqa(cache)) = range_state.get_layer_mut(layer_idx) {
            for _ in 0..step_m {
                cache.advance();
            }
        }
        match (&layer.mlp, &lw.mlp) {
            (MlpModule::Dense(dense), MlpWeights::Dense(dense_w)) => {
                record_gemma4_dense_mlp_rows(cmd, ctx, dense, dense_w, bufs)?;
            }
            (MlpModule::Moe(_), MlpWeights::Moe(_)) => {
                self.record_gemma4_range_moe_mlp(cmd, rt, (g4_ws, bufs), (idx, step_m))?;
            }
            _ => {
                return Err(Error::Config(format!(
                    "Gemma-4 GPU layer {layer_idx} MLP module and weights disagree"
                )));
            }
        }
        record_gemma4_post_mlp_and_epilogue(cmd, ctx, ple_layout, (le, gle), layer_idx, bufs)
    }

    fn record_gemma4_range_moe_mlp(
        &self,
        cmd: &mut CommandStream,
        rt: &Gemma4WindowRuntime<'_>,
        (g4_ws, bufs): (&Gemma4RangeScratch, &Gemma4PrefillBatchBuffers),
        (idx, m_len): (LayerIdx, usize),
    ) -> Result<()> {
        let (Some(r_idx), Some(r_w), Some(zero_buf)) = (
            g4_ws.router_indices_buf.as_ref(),
            g4_ws.router_weights_buf.as_ref(),
            g4_ws.zero_hidden_buf.as_ref(),
        ) else {
            return Err(Error::Compute(
                "Gemma-4 GPU MoE range layer missing router or zero-fill scratch buffers"
                    .to_owned(),
            ));
        };
        let hidden = rt.model.config.hidden_size;
        let hidden_bytes = (hidden as u64).saturating_mul(F32_BYTES_U64);
        let empty_state = empty_range_model_state(Vec::new(), flm_common::KvPrecision::F32);
        let params = ForwardParams {
            kernels: &self.kernels,
            weights: &self.weights,
            state: &empty_state,
            h_buf: &rt.ws.h_buf,
            arena: &rt.ws.arena,
            region_pool: Some(&rt.ws.region_pool),
            out_logits: &rt.ws.dummy_logits,
            hidden_clip: rt.model.hidden_clip,
            clip_counter_buf: Some(&rt.ws.clip_counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };
        for t in 0..m_len {
            let off = (t as u64).saturating_mul(hidden_bytes);
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| cmd.copy_buffer_offsets(zero_buf, 0, &rt.ws.h_buf, 0, hidden_bytes))
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| compute_err("MoE zero-fill h_buf", e))?;
            let m_in_tok = view(
                rt.model,
                &g4_ws.m_in_batch_buf,
                t.saturating_mul(hidden),
                hidden,
            )?;
            rt.model
                .record_token_router(cmd, &params, idx, &m_in_tok, (r_idx, r_w))?;
            rt.model
                .record_layer_moe_finish_from_m_in(cmd, &params, idx, &m_in_tok, r_idx, r_w)?;
            cmd.barrier(Stage::Compute, Stage::Transfer)
                .and_then(|()| {
                    cmd.copy_buffer_offsets(&rt.ws.h_buf, 0, &bufs.mlp_out_batch, off, hidden_bytes)
                })
                .and_then(|()| cmd.barrier(Stage::Transfer, Stage::Compute))
                .map_err(|e| compute_err("MoE copy-out", e))?;
        }
        Ok(())
    }
}
