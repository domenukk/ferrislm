//! Per-layer and `lm_head` `LoRA` shape validation, multi-adapter fusion, and zero-copy GPU
//! `GraphWeights` overlay model binding (`L179.A`).

use std::sync::Arc;

use flm_common::{Error, Result};
use flm_model::{
    Model,
    modules::lora::{
        ScaledLoraSlice, attach_scaled_lora_to_layer, fuse_or_set_lora_delta,
        validate_layer_lora_proj_dims,
    },
};

use super::{AdapterInfo, low_rank::LoraProjectionKind};

/// Validate that every active pair in `resolved` matches `model`'s exact projection dimensions
/// (including grouped-key `Qwen3.5` `KDA` `in_proj_qkv` and head-broadcast `in_proj_a`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any targeted layer, module, `in_features`, or `out_features`
/// is incompatible with `model`, or [`Error::Config`] if any scale is non-finite.
pub fn validate_resolved_for_model(model: &Model, resolved: &[(AdapterInfo, f32)]) -> Result<()> {
    for (adapter, scale) in resolved {
        if !scale.is_finite() {
            return Err(Error::Config(format!(
                "LoRA adapter '{}' has non-finite scale {scale}",
                adapter.name
            )));
        }
        if !adapter.is_active {
            continue;
        }
        for pair in adapter.pairs() {
            match &pair.kind {
                LoraProjectionKind::LmHead => {
                    pair.validate_io_dims(model.lm_head.in_features, model.lm_head.out_features)?;
                }
                LoraProjectionKind::LayerProjection {
                    layer_idx, module, ..
                } => {
                    if !adapter.applies_to_layer(*layer_idx) {
                        continue;
                    }
                    let layer = model
                        .layers
                        .iter()
                        .find(|l| l.is_active() && l.layer_idx.get() == *layer_idx)
                        .ok_or_else(|| {
                            Error::InvalidShape(format!(
                                "LoRA adapter '{}' targets layer {layer_idx} ('{}'), but model has {} layers",
                                adapter.name,
                                pair.target,
                                model.layers.len()
                            ))
                        })?;
                    validate_layer_lora_proj_dims(
                        layer,
                        &pair.target,
                        module,
                        pair.in_features,
                        pair.out_features,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Build a shallow-cloned [`Model`] with all active layer and `lm_head` low-rank deltas fused and
/// linked to `base`'s [`flm_model::model::GraphWeights`] via a zero-copy GPU `LoRA` overlay (`L179.A`).
pub(super) fn build_model_with_bound_lora(
    base: &Model,
    active_adapters: &[(&AdapterInfo, f32)],
    digest: crate::prefix_cache::AdapterSetDigest,
) -> Result<Model> {
    let mut layers = base.layers.clone();
    let mut lm_head_lora = base.lm_head_lora.clone();

    for &(adapter, request_scale) in active_adapters {
        for pair in adapter.pairs() {
            let effective_scale = request_scale * pair.base_scale();
            if !effective_scale.is_finite() {
                return Err(Error::Config(format!(
                    "Non-finite effective LoRA scale for '{}'",
                    pair.target
                )));
            }
            if effective_scale == 0.0 {
                continue;
            }
            let slice = ScaledLoraSlice {
                target: &pair.target,
                in_features: pair.in_features,
                out_features: pair.out_features,
                rank: pair.rank,
                lora_a: &pair.lora_a,
                lora_b: &pair.lora_b,
                effective_scale,
            };
            match &pair.kind {
                LoraProjectionKind::LmHead => {
                    pair.validate_io_dims(base.lm_head.in_features, base.lm_head.out_features)?;
                    fuse_or_set_lora_delta(&mut lm_head_lora, slice)?;
                }
                LoraProjectionKind::LayerProjection {
                    layer_idx, module, ..
                } => {
                    if !adapter.applies_to_layer(*layer_idx) {
                        continue;
                    }
                    let layer = layers
                        .iter_mut()
                        .find(|l| l.is_active() && l.layer_idx.get() == *layer_idx)
                        .ok_or_else(|| {
                            Error::InvalidShape(format!(
                                "LoRA target '{}' layer {layer_idx} not found on model",
                                pair.target
                            ))
                        })?;
                    attach_scaled_lora_to_layer(layer, module, slice)?;
                }
            }
        }
    }

    let mut bound = Model::new(
        Arc::clone(&base.context),
        base.config.clone(),
        base.plans.clone(),
        base.word_embeddings.clone(),
        layers,
        base.norm.clone(),
        base.lm_head.clone(),
    )
    .with_spec(base.spec().clone());
    bound.lm_head_lora = lm_head_lora;
    bound.lora_adapter_digest = digest.into_raw();
    bound.cached_kernels = Arc::clone(&base.cached_kernels);
    bound.cached_gpu_decode_state = Arc::clone(&base.cached_gpu_decode_state);
    if !base.has_active_lora() || base.cached_graph_weights.get().is_some() {
        bound.lora_base_graph_weights = Some(Arc::downgrade(&base.cached_graph_weights));
    }
    bound.expert_store.clone_from(&base.expert_store);
    bound.batched_prerouter.clone_from(&base.batched_prerouter);
    bound.model_dir.clone_from(&base.model_dir);
    bound.gemma4_ext.clone_from(&base.gemma4_ext);
    bound.vision_projector.clone_from(&base.vision_projector);
    bound.audio_encoder.clone_from(&base.audio_encoder);
    bound
        .deferred_checkpoint_towers
        .clone_from(&base.deferred_checkpoint_towers);
    bound.deferred_mmproj.clone_from(&base.deferred_mmproj);
    bound.speech_vocoder.clone_from(&base.speech_vocoder);
    bound
        .embedded_tokenizer_tokens
        .clone_from(&base.embedded_tokenizer_tokens);
    bound.chat_template.clone_from(&base.chat_template);
    bound.cached_vision_projector = Arc::clone(&base.cached_vision_projector);
    bound.cached_audio_encoder = Arc::clone(&base.cached_audio_encoder);
    bound.cached_audio_mel_frontend = Arc::clone(&base.cached_audio_mel_frontend);
    Ok(bound)
}
