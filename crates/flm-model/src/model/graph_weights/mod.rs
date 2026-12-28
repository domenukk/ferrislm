//! Device-resident weight cache for the GPU decode graph (`docs/design/numerics_and_quant.md` §6.7).
//!
//! [`Model::record_forward`](crate::model::Model::record_forward) records dispatches only; it
//! never allocates. Every weight a dispatch reads therefore has to be resident on the device
//! *before* recording starts, which is what this module builds: one [`GraphWeights`] per model,
//! uploaded once, borrowed by every recorded token.

pub mod affine_bits;
pub mod attention;
pub mod gemma4;
mod lora_overlay;
pub mod moe;
pub mod quant;
pub mod types;

pub use affine_bits::{
    AffineBitsBufferMeta, get_or_compile_gather_qmv_affine_bits_kernel,
    get_or_compile_qmv_affine_bits_kernel, get_or_compile_swiglu_down_affine_bits_kernel,
    is_non_affine4_weight_buffer, lookup_affine_bits_buffer, register_affine_bits_buffer,
};
pub use attention::{
    AttentionWeights, GqaWeights, KdaWeights, LazyMlaKvBDense, MlaWeights, UploadedDsaProj,
};
use flm_common::LayerIdx;
pub use gemma4::{
    Gemma4DecodePleSessionScratch, Gemma4LayerWeights, Gemma4PleWeights, Gemma4Weights,
};
use gpu_compute::{ComputeDevice, TypedBuffer};
pub use moe::{DenseWeights, ExpertResidency, MlpWeights, MoeWeights};
use quant::upload_norm;
pub use quant::{
    DeviceLoraWeights, DevicePackedQ4Weights, DeviceQuantWeights, HostPagesReleaseDisposition,
    QuantScaleBiasBuffers, StackedQuantizedWeights, affine8_qmv_dispatch_for_kernel,
    affine8_row_workgroups_x, get_or_compile_dequant_affine8_kernel,
    get_or_compile_gather_qmv_affine8_kernel, get_or_compile_gather_qmv_kquant_kernel,
    get_or_compile_gemm_affine8_tiled_kernel, get_or_compile_qmv_affine8_best,
    get_or_compile_qmv_affine8_kernel, get_or_compile_qmv_kquant_kernel,
    get_or_compile_swiglu_down_affine8_kernel, get_or_compile_swiglu_down_affine8_maybe_clamped,
    get_or_compile_swiglu_down_kquant_kernel, lookup_affine8_buffer_group_size,
    lookup_kquant_buffer_scheme, parallel_static_upload_cpu_scale_conversion_call_count,
    reset_parallel_static_upload_cpu_scale_conversion_call_count, try_import_or_stage_weight_bytes,
    upload_stacked_experts_parallel, upload_stacked_experts_serial_reference,
    widen_bf16_scales_gpu_or_simd,
};
use types::TensorRole as TRole;
pub use types::{QuantSchemeTag, TensorRole, WeightRef};

use crate::{
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::norm::{GpuLowRankNormGate, RmsNorm},
};

/// Device-resident weights of one decoder layer.
#[derive(Debug)]
pub struct LayerWeights {
    /// Pre-attention norm scale.
    pub input_norm: TypedBuffer<f32>,
    /// Optional low-rank `GatedNorm` weights attached to `input_norm`.
    pub input_norm_gate: Option<GpuLowRankNormGate>,
    /// Optional post-self-attention norm scale (`GigaChat4` sandwich norm).
    pub post_self_attn_norm: Option<TypedBuffer<f32>>,
    /// Optional low-rank `GatedNorm` weights attached to `post_self_attn_norm`.
    pub post_self_attn_norm_gate: Option<GpuLowRankNormGate>,
    /// Post-attention norm scale.
    pub post_attention_norm: TypedBuffer<f32>,
    /// Optional low-rank `GatedNorm` weights attached to `post_attention_norm`.
    pub post_attention_norm_gate: Option<GpuLowRankNormGate>,
    /// Optional post-feedforward norm scale (`GigaChat4` sandwich norm).
    pub post_feedforward_norm: Option<TypedBuffer<f32>>,
    /// Optional low-rank `GatedNorm` weights attached to `post_feedforward_norm`.
    pub post_feedforward_norm_gate: Option<GpuLowRankNormGate>,
    /// Attention weights.
    pub attention: AttentionWeights,
    /// MLP weights.
    pub mlp: MlpWeights,
}

impl LayerWeights {
    /// Total device memory held by this layer's weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let gate_bytes = [
            &self.input_norm_gate,
            &self.post_self_attn_norm_gate,
            &self.post_attention_norm_gate,
            &self.post_feedforward_norm_gate,
        ]
        .into_iter()
        .flatten()
        .map(GpuLowRankNormGate::device_bytes)
        .fold(0, u64::saturating_add);
        let sandwich_bytes = self
            .post_self_attn_norm
            .as_ref()
            .map_or(0, TypedBuffer::size_bytes)
            .saturating_add(
                self.post_feedforward_norm
                    .as_ref()
                    .map_or(0, TypedBuffer::size_bytes),
            );
        self.input_norm
            .size_bytes()
            .saturating_add(self.post_attention_norm.size_bytes())
            .saturating_add(sandwich_bytes)
            .saturating_add(gate_bytes)
            .saturating_add(self.attention.device_bytes())
            .saturating_add(self.mlp.device_bytes())
    }
}

/// A looped layer stack: how executed layers map to uploaded ones, and the norm between passes.
#[derive(Debug, Clone)]
struct LoopedStack {
    spec: flm_common::spec::StackLoopSpec,
    final_norm: RmsNorm,
}

/// Weightless token-embedding norm with its unit weights on the device.
#[derive(Debug, Clone)]
pub struct EmbeddingNorm {
    /// Host description (dimension and epsilon).
    pub norm: RmsNorm,
    /// Unit norm weights.
    pub weights: TypedBuffer<f32>,
}

impl EmbeddingNorm {
    fn upload(ctx: &dyn ComputeDevice, model: &Model) -> flm_common::Result<Option<Self>> {
        model
            .embedding_norm()
            .map(|norm| {
                Ok(Self {
                    norm: norm.clone(),
                    weights: upload_norm(ctx, norm, WeightRef::model(TRole::WordEmbeddings))?,
                })
            })
            .transpose()
    }
}

/// Every weight the decode graph dispatches against, resident on the device.
#[derive(Debug)]
pub struct GraphWeights {
    /// Per-layer weights, indexed by [`flm_common::LayerIdx`] (`None` when masked out by [`crate::loader::ActiveLayerMask`]).
    layers: Vec<Option<LayerWeights>>,
    /// Looped layer stack whose repeated passes alias the first pass's weights.
    stack_loop: Option<LoopedStack>,
    /// Final `RMSNorm` scale.
    final_norm: TypedBuffer<f32>,
    /// Optional low-rank `GatedNorm` weights attached to `final_norm`.
    final_norm_gate: Option<GpuLowRankNormGate>,
    /// Language-model head.
    lm_head: DeviceQuantWeights,
    /// Optional device-resident `LoRA` delta attached to the language-model head (`L179.A`).
    lm_head_lora: Option<DeviceLoraWeights>,
    /// Optional device-resident token embedding table (`Some` when tied with `lm_head` or pre-uploaded).
    word_embeddings: Option<DeviceQuantWeights>,
    /// Single zero-index buffer `[0u32]` for dense MLP and shared expert down projection.
    zero_index: TypedBuffer<u32>,
    /// Dedicated dummy fire counter buffer `[0u32]` for Trap T1 clip guard fallback.
    dummy_clip_counter: TypedBuffer<u32>,
    /// Optional device-resident Gemma-4 model and per-layer extension weights (`L172.B.1`).
    gemma4: Option<std::sync::Arc<Gemma4Weights>>,
    /// Optional token-embedding multiplier (`Granite` / `MiniCPM`, `L179.C`).
    embedding_multiplier: Option<f32>,
    /// Optional residual sub-layer multiplier (`Granite` / `MiniCPM`, `L179.C`).
    residual_multiplier: Option<f32>,
    /// Weightless token-embedding norm with its unit weights on the device (`Muse-Glimmer`).
    embedding_norm: Option<EmbeddingNorm>,
    /// Optional final `lm_head` logit scale (`Granite` / `Cohere-2` / `MiniCPM`, `L179.C`).
    logit_scale: Option<f32>,
    /// Optional final logit softcapping threshold (`tanh(logits / cap) * cap`, `GigaChat4` / `Gemma`).
    final_logit_softcapping: Option<f32>,
}

/// Pure `DEVICE_LOCAL` VRAM headroom (`128 MiB`) reserved during Phase-2 static routed-expert
/// uploads so active `KV` caches, `KDA` recurrent state (`18 MiB`), and decode scratch arenas
/// always land in on-card VRAM before cold expert tables spill into host-visible `GTT`.
const DISCRETE_RUNTIME_STATE_VRAM_RESERVE_BYTES: u64 = 128 * 1024 * 1024;

struct PureVramReserveGuard<'a> {
    ctx: &'a dyn ComputeDevice,
}

impl<'a> PureVramReserveGuard<'a> {
    fn acquire(ctx: &'a dyn ComputeDevice, reserve_bytes: u64) -> Self {
        ctx.set_pure_vram_reserve_bytes(reserve_bytes);
        Self { ctx }
    }
}

impl Drop for PureVramReserveGuard<'_> {
    fn drop(&mut self) {
        self.ctx.set_pure_vram_reserve_bytes(0);
    }
}

impl GraphWeights {
    fn upload_all_layers(
        ctx: &dyn ComputeDevice,
        model: &Model,
        residency: ExpertResidency,
    ) -> flm_common::Result<Vec<Option<LayerWeights>>> {
        let mut slot_bases = Vec::with_capacity(model.layers.len());
        let mut current_slot_base = 0u32;
        for (idx, layer) in model.layers.iter().enumerate() {
            if layer.is_active() && model.weight_layer(idx) == idx {
                let base = current_slot_base;
                if let MlpModule::Moe(moe_block) = &layer.mlp {
                    let layer_experts = u32::try_from(moe_block.experts.len()).map_err(|e| {
                        flm_common::Error::Config(format!("layer expert count overflow: {e}"))
                    })?;
                    current_slot_base = current_slot_base.saturating_add(layer_experts);
                }
                slot_bases.push(Some(base));
            } else {
                slot_bases.push(None);
            }
        }
        let active_tasks: Vec<(usize, &DecoderLayer, u32)> = model
            .layers
            .iter()
            .zip(slot_bases.iter().copied())
            .enumerate()
            .filter_map(|(idx, (layer, slot_base))| slot_base.map(|base| (idx, layer, base)))
            .collect();
        if cfg!(target_arch = "wasm32") || active_tasks.len() <= 1 {
            let mut out: Vec<Option<LayerWeights>> = std::iter::repeat_with(|| None)
                .take(model.layers.len())
                .collect();
            for (idx, layer, base) in active_tasks {
                let slot = out.get_mut(idx).ok_or_else(|| {
                    flm_common::Error::InvalidShape(format!(
                        "layer index {idx} out of bounds for layer count {}",
                        model.layers.len()
                    ))
                })?;
                *slot = Some(Self::upload_layer(ctx, layer, residency, base)?);
            }
            return Ok(out);
        }
        let max_workers = match residency {
            ExpertResidency::Streaming => 4,
            ExpertResidency::Static => 2,
        };
        let worker_count = active_tasks.len().min(max_workers).max(1);
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let task_ref = &active_tasks;
        let cursor_ref = &next_task;
        let worker_results = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(worker_count);
            for _ in 0..worker_count {
                handles.push(s.spawn(move || {
                    let mut uploaded = Vec::new();
                    loop {
                        let task_idx =
                            cursor_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&(layer_idx, layer, base)) = task_ref.get(task_idx) else {
                            break;
                        };
                        uploaded
                            .push((layer_idx, Self::upload_layer(ctx, layer, residency, base)?));
                    }
                    Ok::<_, flm_common::Error>(uploaded)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().map_err(|_panic| {
                        flm_common::Error::Compute("layer upload worker panicked".to_owned())
                    })?
                })
                .collect::<flm_common::Result<Vec<Vec<(usize, LayerWeights)>>>>()
        })?;
        let mut out: Vec<Option<LayerWeights>> = std::iter::repeat_with(|| None)
            .take(model.layers.len())
            .collect();
        for (layer_idx, weights) in worker_results.into_iter().flatten() {
            let slot = out.get_mut(layer_idx).ok_or_else(|| {
                flm_common::Error::InvalidShape(format!(
                    "layer index {layer_idx} out of bounds for layer count {}",
                    model.layers.len()
                ))
            })?;
            *slot = Some(weights);
        }
        Ok(out)
    }

    /// Upload every weight `model` needs to record a decode token with specified expert residency.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any tensor is empty, mis-shaped, uses a quantisation
    /// group size the kernels were not compiled for, or cannot be uploaded to the device. The
    /// message names the offending tensor and its layer.
    pub fn upload_with_residency(
        model: &Model,
        residency: ExpertResidency,
    ) -> flm_common::Result<Self> {
        quant::affine8::register_affine8_compute_device(&model.context);
        let ctx = model.context.as_ref();
        // Phase 1: Upload all 100%-active spine weights (layer norms, attention, routers, shared
        // experts, final_norm, lm_head, embeddings, and Gemma-4 PLE spine) first with zero VRAM
        // reserve so on-card `DEVICE_LOCAL` VRAM (`Heap 0`) is claimed by every-token weights
        // before cold routed-expert tables touch VRAM.
        let mut layers = Self::upload_all_layers(ctx, model, ExpertResidency::Streaming)?;
        let (final_norm, final_norm_gate) = if model.norm.dim > 0 && !model.norm.weight.is_empty() {
            let norm_buf = upload_norm(ctx, &model.norm, WeightRef::model(TRole::FinalNorm))?;
            let gate_buf = model
                .norm
                .lowrank_gate
                .as_ref()
                .map(|g| GpuLowRankNormGate::upload(ctx, g))
                .transpose()?;
            (norm_buf, gate_buf)
        } else {
            let norm_buf = TypedBuffer::<f32>::storage_from(ctx, &[0.0f32]).map_err(|e| {
                flm_common::Error::Compute(format!("placeholder final_norm creation failed: {e}"))
            })?;
            (norm_buf, None)
        };
        let lm_head = if model.lm_head.in_features > 0 && model.lm_head.out_features > 0 {
            DeviceQuantWeights::upload(ctx, &model.lm_head, WeightRef::model(TRole::LmHead))?
        } else {
            let dummy = crate::modules::linear::QuantLinear::zeros_with_group_size(
                crate::constants::QUANT_GROUP_SIZE,
                1,
                crate::constants::QUANT_GROUP_SIZE,
            );
            DeviceQuantWeights::upload(ctx, &dummy, WeightRef::model(TRole::LmHead))?
        };
        let lm_head_lora = model
            .lm_head_lora
            .as_ref()
            .map(|lora| DeviceLoraWeights::upload(ctx, lora, WeightRef::model(TRole::LmHead)))
            .transpose()?;
        let zero_index = TypedBuffer::<u32>::storage_from(ctx, &[0u32]).map_err(|e| {
            flm_common::Error::Compute(format!("zero_index buffer creation failed: {e}"))
        })?;
        let dummy_clip_counter = TypedBuffer::<u32>::storage_from(ctx, &[0u32]).map_err(|e| {
            flm_common::Error::Compute(format!("dummy_clip_counter buffer creation failed: {e}"))
        })?;
        let word_embeddings = if model.config.tie_word_embeddings
            && model.lm_head.in_features > 0
            && model.lm_head.out_features > 0
            && !lm_head.is_non_affine4()
        {
            model.word_embeddings.advise_archive_dontneed();
            Some(lm_head.clone())
        } else if model.word_embeddings.device_weights.is_some()
            && model.word_embeddings.in_features > 0
            && model.word_embeddings.out_features > 0
            && !model.word_embeddings.is_non_affine4()
        {
            let uploaded = DeviceQuantWeights::upload(
                ctx,
                &model.word_embeddings,
                WeightRef::model(TRole::WordEmbeddings),
            )?;
            model.word_embeddings.advise_archive_dontneed();
            Some(uploaded)
        } else {
            None
        };
        let gemma4 = match model.gemma4_ext.as_deref() {
            Some(ext) => Some(std::sync::Arc::new(Gemma4Weights::upload(ctx, model, ext)?)),
            None => None,
        };

        // Phase 2: When static residency is selected, reserve `DISCRETE_RUNTIME_STATE_VRAM_RESERVE_BYTES`
        // of pure `DEVICE_LOCAL` VRAM for runtime KV/KDA state, fill remaining on-card VRAM with
        // early MoE layers, and spill trailing MoE expert tables cleanly into host-visible `GTT`.
        if matches!(residency, ExpertResidency::Static) {
            let _vram_guard =
                PureVramReserveGuard::acquire(ctx, DISCRETE_RUNTIME_STATE_VRAM_RESERVE_BYTES);
            for (layer, slot_opt) in model.layers.iter().zip(layers.iter_mut()) {
                if !layer.is_active() {
                    continue;
                }
                if let (MlpModule::Moe(moe_block), Some(layer_weights)) =
                    (&layer.mlp, slot_opt.as_mut())
                    && let MlpWeights::Moe(moe_weights) = &mut layer_weights.mlp
                {
                    let (experts_gate, experts_up, experts_down) =
                        moe::upload_moe_routed_experts(ctx, moe_block, layer.layer_idx)?;
                    moe_weights.experts_gate = experts_gate;
                    moe_weights.experts_up = experts_up;
                    moe_weights.experts_down = experts_down;
                    moe_weights.is_streaming = false;
                }
            }
        }

        Ok(Self {
            layers,
            stack_loop: model.unrolled_stack_loop().map(|spec| LoopedStack {
                spec: *spec,
                final_norm: model.norm.clone(),
            }),
            final_norm,
            final_norm_gate,
            lm_head,
            lm_head_lora,
            word_embeddings,
            zero_index,
            dummy_clip_counter,
            gemma4,
            embedding_multiplier: model.embedding_multiplier(),
            embedding_norm: EmbeddingNorm::upload(ctx, model)?,
            residual_multiplier: model.residual_multiplier(),
            logit_scale: model.logit_scale(),
            final_logit_softcapping: model.final_logit_softcapping,
        })
    }

    /// Upload every weight `model` needs to record a decode token using static residency.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if upload fails.
    pub fn upload(model: &Model) -> flm_common::Result<Self> {
        Self::upload_with_residency(model, ExpertResidency::Static)
    }

    const fn weight_layer(&self, logical: usize) -> usize {
        match &self.stack_loop {
            Some(stack) => stack.spec.physical_layer(logical),
            None => logical,
        }
    }

    /// The norm applied to the residual stream after `layer`, if `layer` ends a non-final pass of
    /// a looped layer stack. Its device weights are [`Self::final_norm`].
    #[must_use]
    pub fn norm_after(&self, layer: LayerIdx) -> Option<&RmsNorm> {
        self.stack_loop
            .as_ref()
            .filter(|s| s.spec.normalizes_after(layer.get()))
            .map(|s| &s.final_norm)
    }

    /// Weights of `layer`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the cache was built for a different layer count or `layer` is inactive.
    pub fn layer(&self, layer: LayerIdx) -> flm_common::Result<&LayerWeights> {
        let slot = self
            .layers
            .get(self.weight_layer(layer.get()))
            .ok_or_else(|| {
                flm_common::Error::Config(format!(
                    "layer {} has no device weights: the cache holds {} layers",
                    layer.get(),
                    self.layers.len()
                ))
            })?;
        slot.as_ref().ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer {} is inactive on this node (loaded with sparse ActiveLayerMask)",
                layer.get()
            ))
        })
    }

    /// Final `RMSNorm` scale.
    #[must_use]
    pub const fn final_norm(&self) -> &TypedBuffer<f32> {
        &self.final_norm
    }

    /// Optional device-resident low-rank `GatedNorm` weights for `final_norm`.
    #[must_use]
    pub const fn final_norm_gate(&self) -> Option<&GpuLowRankNormGate> {
        self.final_norm_gate.as_ref()
    }

    /// Language-model head weights.
    #[must_use]
    pub const fn lm_head(&self) -> &DeviceQuantWeights {
        &self.lm_head
    }

    /// Optional device-resident `LoRA` delta bound to the language-model head (`L179.A`).
    #[must_use]
    pub const fn lm_head_lora(&self) -> Option<&DeviceLoraWeights> {
        self.lm_head_lora.as_ref()
    }

    /// Optional device-resident token embedding weights (`embed_gather_4bit`).
    #[must_use]
    pub const fn word_embeddings(&self) -> Option<&DeviceQuantWeights> {
        self.word_embeddings.as_ref()
    }

    /// Single zero-index buffer `[0u32]` for dense MLP and shared expert down projection.
    #[must_use]
    pub const fn zero_index(&self) -> &TypedBuffer<u32> {
        &self.zero_index
    }

    /// Optional token-embedding multiplier (`Granite` / `MiniCPM`, `L179.C`).
    #[must_use]
    pub const fn embedding_multiplier(&self) -> Option<f32> {
        self.embedding_multiplier
    }

    /// Optional residual sub-layer multiplier (`Granite` / `MiniCPM`, `L179.C`).
    #[must_use]
    pub const fn residual_multiplier(&self) -> Option<f32> {
        self.residual_multiplier
    }

    /// Optional final `lm_head` logit scale (`Granite` / `Cohere-2` / `MiniCPM`, `L179.C`).
    #[must_use]
    pub const fn logit_scale(&self) -> Option<f32> {
        self.logit_scale
    }

    /// Optional final logit softcapping threshold (`tanh(logits / cap) * cap`).
    #[must_use]
    pub const fn final_logit_softcapping(&self) -> Option<f32> {
        self.final_logit_softcapping
    }

    /// Optional weightless token-embedding norm (`Muse-Glimmer`).
    #[must_use]
    pub const fn embedding_norm(&self) -> Option<&EmbeddingNorm> {
        self.embedding_norm.as_ref()
    }

    /// Dedicated dummy fire counter buffer `[0u32]` for Trap T1 clip guard fallback.
    #[must_use]
    pub const fn dummy_clip_counter(&self) -> &TypedBuffer<u32> {
        &self.dummy_clip_counter
    }

    /// Optional device-resident Gemma-4 model and per-layer extension weights (`L172.B.1`).
    #[must_use]
    pub fn gemma4(&self) -> Option<&Gemma4Weights> {
        self.gemma4.as_deref()
    }

    /// Number of layers this cache covers.
    #[must_use]
    pub const fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Total device memory held by the cache, for budget accounting (`docs/design/target_model.md` §2.7, `L180.A`).
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let layers: u64 = self
            .layers
            .iter()
            .flatten()
            .map(LayerWeights::device_bytes)
            .fold(0, u64::saturating_add);
        let head_lora_bytes = self
            .lm_head_lora
            .as_ref()
            .map_or(0, DeviceLoraWeights::device_bytes);
        let untied_embed_bytes = match &self.word_embeddings {
            Some(we) if !std::sync::Arc::ptr_eq(&we.w_q, &self.lm_head.w_q) => we.device_bytes(),
            Some(_) | None => 0,
        };
        let gemma4_bytes = self
            .gemma4
            .as_deref()
            .map_or(0, Gemma4Weights::device_bytes);
        let final_norm_gate_bytes = self
            .final_norm_gate
            .as_ref()
            .map_or(0, GpuLowRankNormGate::device_bytes);
        layers
            .saturating_add(self.final_norm.size_bytes())
            .saturating_add(final_norm_gate_bytes)
            .saturating_add(self.lm_head.device_bytes())
            .saturating_add(head_lora_bytes)
            .saturating_add(untied_embed_bytes)
            .saturating_add(self.zero_index.size_bytes())
            .saturating_add(self.dummy_clip_counter.size_bytes())
            .saturating_add(gemma4_bytes)
    }

    /// Device weight bytes scanned densely per forward step (excludes sparse token-ID-indexed
    /// embedding lookup tables such as untied `word_embeddings` and Gemma-4 `embed_tokens_per_layer`
    /// so discrete-GPU `GTT` TDR slicing does not overestimate per-submit `PCIe` traffic).
    #[must_use]
    pub fn streamed_device_bytes(&self) -> u64 {
        let layers: u64 = (0..self.layers.len())
            .filter_map(|l| self.layers.get(self.weight_layer(l)))
            .flatten()
            .map(LayerWeights::device_bytes)
            .fold(0, u64::saturating_add);
        let head_lora_bytes = self
            .lm_head_lora
            .as_ref()
            .map_or(0, DeviceLoraWeights::device_bytes);
        let gemma4_bytes = self
            .gemma4
            .as_deref()
            .map_or(0, Gemma4Weights::streamed_device_bytes);
        let final_norm_gate_bytes = self
            .final_norm_gate
            .as_ref()
            .map_or(0, GpuLowRankNormGate::device_bytes);
        layers
            .saturating_add(self.final_norm.size_bytes())
            .saturating_add(final_norm_gate_bytes)
            .saturating_add(self.lm_head.device_bytes())
            .saturating_add(head_lora_bytes)
            .saturating_add(self.zero_index.size_bytes())
            .saturating_add(self.dummy_clip_counter.size_bytes())
            .saturating_add(gemma4_bytes)
    }

    /// Device memory held strictly by active decoder layers (`0` for inactive layers on sparse worker shards).
    #[must_use]
    pub fn active_layer_device_bytes(&self) -> u64 {
        self.layers
            .iter()
            .flatten()
            .map(LayerWeights::device_bytes)
            .fold(0, u64::saturating_add)
    }

    fn upload_layer(
        ctx: &dyn ComputeDevice,
        layer: &DecoderLayer,
        residency: ExpertResidency,
        slot_base: u32,
    ) -> flm_common::Result<LayerWeights> {
        let idx = layer.layer_idx;
        let input_norm = upload_norm(
            ctx,
            &layer.input_layernorm,
            WeightRef::layer(idx, TRole::InputLayernorm),
        )?;
        let input_norm_gate = layer
            .input_layernorm
            .lowrank_gate
            .as_ref()
            .map(|g| GpuLowRankNormGate::upload(ctx, g))
            .transpose()?;
        let (post_self_attn_norm, post_self_attn_norm_gate) =
            if let Some(ref norm) = layer.post_self_attn_layernorm {
                let w = upload_norm(
                    ctx,
                    norm,
                    WeightRef::layer(idx, TRole::PostSelfAttnLayernorm),
                )?;
                let g = norm
                    .lowrank_gate
                    .as_ref()
                    .map(|gate| GpuLowRankNormGate::upload(ctx, gate))
                    .transpose()?;
                (Some(w), g)
            } else {
                (None, None)
            };
        let post_attention_norm = upload_norm(
            ctx,
            &layer.post_attention_layernorm,
            WeightRef::layer(idx, TRole::PostAttentionLayernorm),
        )?;
        let post_attention_norm_gate = layer
            .post_attention_layernorm
            .lowrank_gate
            .as_ref()
            .map(|g| GpuLowRankNormGate::upload(ctx, g))
            .transpose()?;
        let (post_feedforward_norm, post_feedforward_norm_gate) =
            if let Some(ref norm) = layer.post_feedforward_layernorm {
                let w = upload_norm(
                    ctx,
                    norm,
                    WeightRef::layer(idx, TRole::PostFeedforwardLayernorm),
                )?;
                let g = norm
                    .lowrank_gate
                    .as_ref()
                    .map(|gate| GpuLowRankNormGate::upload(ctx, gate))
                    .transpose()?;
                (Some(w), g)
            } else {
                (None, None)
            };
        let attention = match &layer.attention {
            AttentionModule::Mla(mla) => {
                AttentionWeights::Mla(Box::new(attention::upload_mla(ctx, mla, idx)?))
            }
            AttentionModule::Kda(kda) => {
                AttentionWeights::Kda(Box::new(attention::upload_kda(ctx, kda, idx)?))
            }
            AttentionModule::Gqa(gqa) => {
                AttentionWeights::Gqa(Box::new(attention::upload_gqa(ctx, gqa, idx)?))
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {
                return Err(types::unsupported(
                    WeightRef::layer(idx, TRole::InputLayernorm),
                    "Mamba2 and Rwkv7 recurrent layers execute via step_token_gpu / step_chunk_gpu rather than static GraphWeights command recording",
                ));
            }
        };
        let mlp = match &layer.mlp {
            MlpModule::Dense(dense) => {
                MlpWeights::Dense(Box::new(moe::upload_dense(ctx, dense, idx)?))
            }
            MlpModule::Moe(moe_block) => MlpWeights::Moe(Box::new(moe::upload_moe(
                ctx, moe_block, idx, residency, slot_base,
            )?)),
        };
        Ok(LayerWeights {
            input_norm,
            input_norm_gate,
            post_self_attn_norm,
            post_self_attn_norm_gate,
            post_attention_norm,
            post_attention_norm_gate,
            post_feedforward_norm,
            post_feedforward_norm_gate,
            attention,
            mlp,
        })
    }
}
