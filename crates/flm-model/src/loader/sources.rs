//! Path-free and directory-based model loading sources for safe tensors and adapters.

use std::{path::Path, sync::Arc};

use flm_common::{ArchId, ExpertCount, MlpSpec, Result};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;
use serde::Deserialize;

use super::{
    ActiveLayerMask,
    constants::{
        CONFIG_JSON_FILE, ENV_FLM_PREROUTER_FEATURE_TOPK, ENV_PREROUTER_FEATURE_TOPK,
        FEATURE_TOPK_EXECUTED, FEATURE_TOPK_TEACHER, METADATA_KEY_ADAPTER_K,
        METADATA_KEY_BASE_DIGEST, METADATA_KEY_FEATURE_TOPK, METADATA_KEY_FLM_BASE_DIGEST,
        METADATA_KEY_PREROUTER_STALE, METADATA_VAL_ONE, METADATA_VAL_TRUE, MODEL_SAFETENSORS_FILE,
        TENSOR_MULTIMODAL_EMBED_TOKENS,
    },
    gguf::load_model_from_gguf_file_with_mask,
    load_model_with_spec_and_mask, lora,
};
use crate::{
    ModelConfig, WeightMap,
    arch::ArchRegistry,
    model::{MlpModule, Model},
    modules::prerouter::{FeatureTopKMode, PrerouterHead},
};

/// Options for loading model adapters (`Prerouter`, `LoRA`) and sparse layer masks from open [`SafeTensors`] sources without `std::fs` (`L67.3.2`, `L162.C.1`).
#[derive(Debug, Clone, Default)]
pub struct LoadOptions<'a> {
    /// Optional prerouter weights for expert routing in speculative architectures.
    pub prerouter_weights: Option<&'a SafeTensors>,
    /// Optional `LoRA` weights for parameter-efficient finetuning.
    pub lora_weights: Option<&'a SafeTensors>,
    /// Sparse layer mask selecting which decoder layers and embed/head stages are loaded (`L162.C.1`).
    pub layer_mask: ActiveLayerMask,
}

fn is_prerouter_stale_against_base(
    base_weights: Option<&SafeTensors>,
    prerouter_st: &SafeTensors,
) -> bool {
    if prerouter_st
        .metadata()
        .get(METADATA_KEY_PREROUTER_STALE)
        .is_some_and(|v| v.eq_ignore_ascii_case(METADATA_VAL_TRUE) || v == METADATA_VAL_ONE)
    {
        return true;
    }
    if let Some(base_st) = base_weights {
        if base_st
            .metadata()
            .get(METADATA_KEY_PREROUTER_STALE)
            .is_some_and(|v| v.eq_ignore_ascii_case(METADATA_VAL_TRUE) || v == METADATA_VAL_ONE)
        {
            return true;
        }
        let base_digest = base_st.metadata().get(METADATA_KEY_FLM_BASE_DIGEST);
        let prerouter_digest = prerouter_st
            .metadata()
            .get(METADATA_KEY_BASE_DIGEST)
            .or_else(|| prerouter_st.metadata().get(METADATA_KEY_FLM_BASE_DIGEST));
        if let (Some(bd), Some(pd)) = (base_digest, prerouter_digest)
            && bd != pd
        {
            return true;
        }
    }
    false
}

fn apply_adapter_top_k(model: &mut Model, adapter_k: usize) {
    if adapter_k == 0 {
        return;
    }
    model.config.num_experts_per_tok = adapter_k;
    let top_k = ExpertCount::new(adapter_k);
    for mlp in &mut model.spec.mlp_cfgs {
        if let MlpSpec::Moe(m) = mlp {
            m.top_k = top_k;
        }
    }
    if let Some(ref mut spec) = model.config.cached_spec {
        for mlp in &mut spec.mlp_cfgs {
            if let MlpSpec::Moe(m) = mlp {
                m.top_k = top_k;
            }
        }
    }
    for layer in &mut model.layers {
        if let MlpModule::Moe(moe) = &mut layer.mlp {
            moe.top_k = adapter_k;
        }
    }
}

fn attach_source_adapters(
    model: &mut Model,
    base_weights: Option<&SafeTensors>,
    options: &LoadOptions<'_>,
) -> Result<()> {
    let adapter_k = options
        .prerouter_weights
        .and_then(|st| st.metadata().get(METADATA_KEY_ADAPTER_K))
        .or_else(|| {
            options
                .lora_weights
                .and_then(|st| st.metadata().get(METADATA_KEY_ADAPTER_K))
        })
        .and_then(|s| match s.parse::<usize>() {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::warn!(value = %s, error = %err, "Failed to parse adapter K metadata as usize");
                None
            }
        });
    if let Some(k) = adapter_k {
        apply_adapter_top_k(model, k);
    }

    let skip_cpu_prerouter = matches!(
        model.context.caps().kind_hint,
        gpu_compute::DeviceKindHint::Cpu
    ) && base_weights.is_some_and(|w| w.len() > 1024 * 1024 * 1024);
    if let Some(prerouter_st) = options.prerouter_weights
        && !skip_cpu_prerouter
    {
        if is_prerouter_stale_against_base(base_weights, prerouter_st) {
            tracing::warn!(
                "Prerouter head is marked stale against quantized base checkpoint (`L74.I.2`); disabling speculative prerouting until `flm train-head` refits head"
            );
        } else {
            let spec_feature_topk = prerouter_st
                .metadata()
                .get(METADATA_KEY_FEATURE_TOPK)
                .cloned()
                .unwrap_or_else(|| FEATURE_TOPK_EXECUTED.to_owned());

            let env_feature_topk = match std::env::var(ENV_FLM_PREROUTER_FEATURE_TOPK) {
                Ok(v) => Some(v),
                Err(primary_err) => match std::env::var(ENV_PREROUTER_FEATURE_TOPK) {
                    Ok(v) => Some(v),
                    Err(fallback_err) => {
                        tracing::debug!(
                            ?primary_err,
                            ?fallback_err,
                            "neither FLM_PREROUTER_FEATURE_TOPK nor PREROUTER_FEATURE_TOPK set"
                        );
                        None
                    }
                },
            };

            if let Some(env_val) = &env_feature_topk
                && env_val != &spec_feature_topk
            {
                return Err(crate::error::ModelError::PrerouterTopkMismatch {
                    spec: spec_feature_topk,
                    env: env_val.clone(),
                }
                .into());
            }

            let mode = match spec_feature_topk.as_str() {
                FEATURE_TOPK_TEACHER => FeatureTopKMode::Teacher,
                _ => FeatureTopKMode::Executed,
            };

            let mut heads = PrerouterHead::load_all_from_adapter(prerouter_st, mode)?;
            heads.retain(|&l, _| {
                model
                    .layers
                    .get(l)
                    .is_some_and(crate::model::DecoderLayer::is_active)
            });
            let skip_host_batched_prerouter = !matches!(
                model.context.caps().kind_hint,
                gpu_compute::DeviceKindHint::Cpu
            ) && flm_common::simulated_mem_available().is_none()
                && base_weights.is_some_and(|w| {
                    flm_common::probe_os_meminfo_bytes()
                        .is_some_and(|m| m.total_bytes > 0 && w.source().len() > m.total_bytes)
                });
            if !heads.is_empty() && !skip_host_batched_prerouter {
                model.batched_prerouter =
                    Some(crate::modules::BatchedPrerouter::from_heads_map(&heads));
            }
            for layer in &mut model.layers {
                if layer.is_active() {
                    layer.prerouter = heads.remove(&layer.layer_idx.get());
                }
            }
        }
    }

    if let Some(lora_st) = options.lora_weights {
        let attached = lora::attach_lora_adapters(model, lora_st)?;
        tracing::debug!("Attached {attached} LoRA delta projections from SafeTensors source");
    }
    Ok(())
}

/// Path-free model loader taking an open [`SafeTensors`] source and [`LoadOptions`] without `std::fs` (`L67.3.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if weight validation, layer loading, or adapter attachment fails.
pub fn load_model_from_sources(
    device: Arc<dyn ComputeDevice>,
    config: &ModelConfig,
    weights: &Arc<SafeTensors>,
    options: &LoadOptions<'_>,
) -> Result<Model> {
    config
        .validate_supported()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let spec = config.to_spec();
    let mut model =
        load_model_with_spec_and_mask(device, config, &spec, weights, options.layer_mask)?;
    attach_source_adapters(&mut model, Some(weights), options)?;
    Ok(model)
}

/// Path-free model loader taking raw `config.json` bytes, an open [`SafeTensors`] source, optional architecture override, and [`LoadOptions`] (`L67.3.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if configuration parsing, architecture resolution, weight validation, or adapter attachment fails.
pub fn load_model_from_sources_with_arch(
    config_json_bytes: &[u8],
    weights: &Arc<SafeTensors>,
    device: Arc<dyn ComputeDevice>,
    explicit_arch: Option<&str>,
    options: &LoadOptions<'_>,
) -> Result<Model> {
    let config_json: serde_json::Value = serde_json::from_slice(config_json_bytes)?;

    let arch = ArchRegistry::resolve(explicit_arch, &config_json)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let spec = arch
        .spec(&config_json)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    spec.validate_streaming()?;

    let config = if arch.id() == ArchId::BAILING {
        let bailing_config = ModelConfig::deserialize(&config_json)?;
        bailing_config
            .validate_supported()
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
        bailing_config
    } else {
        ModelConfig::from_spec(&spec)
    };

    if matches!(options.layer_mask, ActiveLayerMask::All)
        && weights.desc(TENSOR_MULTIMODAL_EMBED_TOKENS).is_none()
    {
        if super::layers::ext_dispatch::uses_custom_extended_validation(&spec) {
            super::layers::ext_dispatch::validate_extended_checkpoint(weights, &spec)?;
        } else {
            let weight_map = WeightMap::validate_spec(weights, &spec)
                .map_err(|e| flm_common::Error::Tensor(e.to_string()))?;
            tracing::debug!(
                "Loaded model with architecture {} ({} expected weights)",
                arch.id(),
                weight_map.canonical_keys.len()
            );
        }
    }
    let mut model = super::load_model_with_spec_and_mask_and_raw_config(
        device,
        &config,
        &spec,
        weights,
        options.layer_mask,
        Some(&config_json),
    )?;
    attach_source_adapters(&mut model, Some(weights), options)?;
    Ok(model)
}

/// Load a `Model` directly from a directory with optional explicit architecture selection, prerouter option, `LoRA` option, and sparse [`ActiveLayerMask`] (`L162.C.1`, `L162.E.1`).
///
/// # Errors
/// Returns an error if configuration, architecture resolution, weights fail, or if a present prerouter adapter is corrupt.
pub fn load_model_from_dir_with_layer_mask(
    context: Arc<dyn ComputeDevice>,
    dir: impl AsRef<Path>,
    explicit_arch: Option<&str>,
    enable_prerouter: bool,
    enable_lora: bool,
    layer_mask: ActiveLayerMask,
) -> Result<Model> {
    let dir = dir.as_ref();
    if dir.is_file()
        && dir
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return load_model_from_gguf_file_with_mask(context, dir, explicit_arch, layer_mask);
    }
    let config_path = dir.join(CONFIG_JSON_FILE);
    let weights_path = dir.join(MODEL_SAFETENSORS_FILE);
    if !config_path.exists() && dir.is_dir() {
        match std::fs::read_dir(dir) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file()
                        && path
                            .extension()
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    {
                        return load_model_from_gguf_file_with_mask(
                            context,
                            path,
                            explicit_arch,
                            layer_mask,
                        );
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "reading directory for gguf candidate failed");
            }
        }
    }

    let config_bytes = std::fs::read(&config_path)?;
    #[cfg(not(target_arch = "wasm32"))]
    let safetensors = if matches!(layer_mask, ActiveLayerMask::All) {
        Arc::new(SafeTensors::open(&weights_path)?)
    } else {
        Arc::new(SafeTensors::open_filtered(dir, |name| {
            super::layers::is_shard_tensor_required_under_mask(name, layer_mask)
        })?)
    };
    #[cfg(target_arch = "wasm32")]
    let safetensors = Arc::new(SafeTensors::open(&weights_path)?);
    let prerouter_st = if enable_prerouter {
        lora::find_prerouter_path(dir)
            .map(|p| SafeTensors::open(&p))
            .transpose()?
    } else {
        None
    };
    let lora_st = if enable_lora {
        lora::find_lora_path(dir)
            .map(|p| SafeTensors::open(&p))
            .transpose()?
    } else {
        None
    };
    let options = LoadOptions {
        prerouter_weights: prerouter_st.as_ref(),
        lora_weights: lora_st.as_ref(),
        layer_mask,
    };
    let mut model = load_model_from_sources_with_arch(
        &config_bytes,
        &safetensors,
        context,
        explicit_arch,
        &options,
    )?;
    model.model_dir = Some(dir.to_path_buf());
    Ok(model)
}

/// Load a full `Model` directly from a directory with optional explicit architecture selection, prerouter option, and `LoRA` option.
///
/// Thin filesystem wrapper over [`load_model_from_sources_with_arch`] (`L67.3.2`).
///
/// # Errors
/// Returns an error if configuration, architecture resolution, weights fail, or if a present prerouter adapter is corrupt.
pub fn load_model_from_dir_with_adapters(
    context: Arc<dyn ComputeDevice>,
    dir: impl AsRef<Path>,
    explicit_arch: Option<&str>,
    enable_prerouter: bool,
    enable_lora: bool,
) -> Result<Model> {
    load_model_from_dir_with_layer_mask(
        context,
        dir,
        explicit_arch,
        enable_prerouter,
        enable_lora,
        ActiveLayerMask::All,
    )
}

/// Load a full `Model` directly from a directory with optional explicit architecture selection and prerouter option.
///
/// # Errors
/// Returns an error if configuration, architecture resolution, weights fail, or if a present prerouter adapter is corrupt.
pub fn load_model_from_dir_with_options(
    context: Arc<dyn ComputeDevice>,
    dir: impl AsRef<Path>,
    explicit_arch: Option<&str>,
    enable_prerouter: bool,
) -> Result<Model> {
    load_model_from_dir_with_adapters(context, dir, explicit_arch, enable_prerouter, true)
}

/// Load a base `Model` directly from a directory without attaching prerouter or `LoRA` adapters.
///
/// # Errors
/// Returns an error if configuration or weights cannot be opened or parsed.
pub fn load_model_from_dir_base(
    context: Arc<dyn ComputeDevice>,
    dir: impl AsRef<Path>,
) -> Result<Model> {
    load_model_from_dir_with_adapters(context, dir, None, false, false)
}

/// Load a `Model` directly from a directory with optional explicit architecture selection and
/// sparse [`ActiveLayerMask`], opening only required `.safetensors` shards on multi-shard models.
///
/// # Errors
/// Returns an error if configuration, architecture resolution, or required shard weights fail.
pub fn load_model_from_dir_with_arch_and_layer_mask(
    context: Arc<dyn ComputeDevice>,
    dir: impl AsRef<Path>,
    explicit_arch: Option<&str>,
    layer_mask: ActiveLayerMask,
) -> Result<Model> {
    load_model_from_dir_with_layer_mask(context, dir, explicit_arch, true, true, layer_mask)
}

/// Load a full `Model` directly from a directory with optional explicit architecture selection.
///
/// # Errors
/// Returns an error if configuration, architecture resolution, or weights fail.
pub fn load_model_from_dir_with_arch(
    context: Arc<dyn ComputeDevice>,
    dir: impl AsRef<Path>,
    explicit_arch: Option<&str>,
) -> Result<Model> {
    load_model_from_dir_with_options(context, dir, explicit_arch, true)
}

/// Load a full `Model` directly from a directory containing `config.json` and `model.safetensors`.
///
/// # Errors
/// Returns an error if configuration or weights cannot be opened or parsed.
pub fn load_model_from_dir(
    context: Arc<dyn ComputeDevice>,
    dir: impl AsRef<Path>,
) -> Result<Model> {
    load_model_from_dir_with_options(context, dir, None, true)
}
