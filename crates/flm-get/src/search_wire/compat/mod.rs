//! Compatibility verdict classification, PEFT/LoRA and diffusion exclusion, and GGUF/SafeTensors
//! quantization checks for Hugging Face Hub `/api/models` discovery (`L98.A.1`, `L190.A`, `L202`).
#![forbid(unsafe_code)]

mod arch;
mod quant;

use std::path::Path;

pub use arch::normalize_arch_token;
pub(crate) use arch::{contains_bounded_token, contains_left_bounded_prefix};
pub(crate) use quant::{
    is_mxfp4_hint, is_mxfp4_quant_wire, is_unquantized_hint, is_valid_mlx_affine_params,
    quant_bits_from_hint,
};

use super::{HubModelConfigWire, HubModelSafetensorsWire, HubSiblingWire};
use crate::{
    model_meta::TAG_PREFIX_SHARD_COUNT,
    search::FlmCompatibilityVerdict,
    strata_pack::{STRATA_FILE_EXPERTS_BIN, STRATA_FILE_SKELETON_GGUF},
};

/// Non-generative Hugging Face pipeline tags that must never be classified as compatible LLMs/VLMs.
pub(crate) const NON_GENERATIVE_PIPELINE_TAGS: &[&str] = &[
    "text-classification",
    "token-classification",
    "question-answering",
    "fill-mask",
    "sentence-similarity",
    "feature-extraction",
    "image-feature-extraction",
    "text-to-image",
    "image-to-image",
    "image-classification",
    "object-detection",
    "image-segmentation",
    "depth-estimation",
    "zero-shot-image-classification",
    "zero-shot-classification",
    "mask-generation",
    "video-classification",
    "audio-classification",
    "audio-to-audio",
    "text-to-speech",
    "text-to-video",
    "image-to-video",
    "image-text-to-video",
    "video-to-video",
    "text-to-audio",
    "voice-activity-detection",
    "tabular-classification",
    "tabular-regression",
    "reinforcement-learning",
    "time-series-forecasting",
    "unconditional-image-generation",
];

/// Non-generative architecture class substrings (`BERT` classifiers, diffusion pipelines).
const NON_GENERATIVE_ARCH_SUBSTRINGS: &[&str] = &[
    "forsequenceclassification",
    "fortokenclassification",
    "forquestionanswering",
    "formaskedlm",
    "forpretraining",
    "forimageclassification",
    "forobjectdetection",
    "diffusionpipeline",
    "stablediffusion",
    "fluxpipeline",
    "wanpipeline",
    "cogvideopipeline",
    "ltxpipeline",
    "hunyuanvideopipeline",
];

const ADAPTER_CONFIG_FILENAME: &str = "adapter_config.json";
const PREFIX_ADAPTER_MODEL: &str = "adapter_model";
const PREFIX_LORA: &str = "lora";
const SUBSTR_LORA_ADAPTER: &str = "lora_adapter";
const SUBSTR_HYPHEN_LORA: &str = "-lora";
const SUBSTR_UNDERSCORE_LORA: &str = "_lora";
const TAG_PEFT: &str = "peft";
const TAG_LORA: &str = "lora";
const TAG_BASE_MODEL_ADAPTER_PREFIX: &str = "base_model:adapter:";
const TAG_DIFFUSERS: &str = "diffusers";
const TAG_DIFFUSERS_PREFIX: &str = "diffusers:";
const TAG_SAFETENSORS: &str = "safetensors";
const TAG_GGUF: &str = "gguf";
const TAG_PREROUTER: &str = "prerouter";
const TAG_EDGE0: &str = "edge0";
const TAG_LATENT_MOE: &str = "latent-moe";
const EXT_SAFETENSORS: &str = "safetensors";
const EXT_STRATA: &str = "strata";
/// Left-bounded prefixes identifying speculative draft-only sidecar repositories.
const SPECULATIVE_DRAFT_PREFIXES: &[&str] = &["dflash", "dspark"];
/// Bounded tokens identifying speculative draft-only sidecar repositories.
const SPECULATIVE_DRAFT_EXACT_TOKENS: &[&str] = &[
    "eagle3",
    "eagle-3",
    "eagle_3",
    "speculative-draft",
    "draft-model",
];
const REASON_SPECULATIVE_DRAFT_ONLY: &str = "Speculative draft sidecar repository (DFlash/DSpark/EAGLE-3); standalone base model weights required";
/// Minimum `safetensors` parameter count indicating standalone base weights rather than a small
/// PEFT/LoRA adapter when `siblings` is omitted by Hugging Face list endpoints (`L202`).
const MIN_STANDALONE_BASE_SAFETENSORS_PARAMS: u64 = 500_000_000;

/// Strongly-typed input bundle for [`infer_compatibility_verdict`].
pub(crate) struct CompatEvalInput<'a> {
    pub(crate) repo_id: &'a str,
    pub(crate) tags: &'a [String],
    pub(crate) siblings: &'a [HubSiblingWire],
    pub(crate) safetensors: Option<&'a HubModelSafetensorsWire>,
    pub(crate) config: Option<&'a HubModelConfigWire>,
    pub(crate) pipeline_tag: Option<&'a str>,
    pub(crate) quantization_hint: Option<&'a str>,
}

pub(super) fn sibling_basename_lower(rfilename: &str) -> String {
    rfilename
        .rsplit('/')
        .next()
        .unwrap_or(rfilename)
        .to_ascii_lowercase()
}

fn is_adapter_sibling(rfilename: &str) -> bool {
    let base = sibling_basename_lower(rfilename);
    if base == ADAPTER_CONFIG_FILENAME || base.starts_with(PREFIX_ADAPTER_MODEL) {
        return true;
    }
    base.starts_with(PREFIX_LORA)
        && (Path::new(&base)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_SAFETENSORS))
            || crate::hub::is_gguf_file(&base))
}

pub(crate) fn has_base_safetensors_sibling(siblings: &[HubSiblingWire]) -> bool {
    siblings.iter().any(|s| {
        let base = sibling_basename_lower(&s.rfilename);
        Path::new(&base)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_SAFETENSORS))
            && !base.starts_with(PREFIX_ADAPTER_MODEL)
            && !base.starts_with(PREFIX_LORA)
            && !base.contains(SUBSTR_LORA_ADAPTER)
    })
}

pub(super) fn is_base_gguf_path(path: &str) -> bool {
    if !crate::hub::is_gguf_file(path)
        || crate::hub::is_mmproj_file(path)
        || crate::hub::is_auxiliary_gguf_sidecar(path)
    {
        return false;
    }
    let base = sibling_basename_lower(path);
    !base.starts_with(PREFIX_ADAPTER_MODEL)
        && !base.starts_with(PREFIX_LORA)
        && !base.contains(SUBSTR_HYPHEN_LORA)
        && !base.contains(SUBSTR_UNDERSCORE_LORA)
}

pub(super) fn is_base_gguf_sibling(sibling: &HubSiblingWire) -> bool {
    is_base_gguf_path(&sibling.rfilename)
}

pub(crate) fn has_base_gguf_sibling(siblings: &[HubSiblingWire]) -> bool {
    siblings.iter().any(is_base_gguf_sibling)
}

fn has_primary_shard_tag(lower_tags: &[String]) -> bool {
    lower_tags.iter().any(|tag| {
        tag.strip_prefix(TAG_PREFIX_SHARD_COUNT)
            .and_then(|raw| match raw.trim().parse::<u32>() {
                Ok(n) => Some(n),
                Err(err) => {
                    tracing::debug!(tag_value = raw, %err, "ignoring non-numeric shards tag");
                    None
                }
            })
            .is_some_and(|count| count >= 1)
    })
}

fn safetensors_total_params(safetensors: Option<&HubModelSafetensorsWire>) -> Option<u64> {
    let st = safetensors?;
    st.total.filter(|&t| t > 0).or_else(|| {
        let sum: u64 = st.parameters.values().copied().sum();
        (sum > 0).then_some(sum)
    })
}

fn has_standalone_base_weight_signals(
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
    safetensors: Option<&HubModelSafetensorsWire>,
) -> bool {
    if has_primary_shard_tag(lower_tags) {
        return true;
    }
    if lower_tags
        .iter()
        .any(|tag| matches!(tag.as_str(), TAG_PREROUTER | TAG_EDGE0 | TAG_LATENT_MOE))
    {
        return true;
    }
    if config
        .and_then(HubModelConfigWire::active_quantization)
        .is_some()
    {
        return true;
    }
    safetensors_total_params(safetensors)
        .is_some_and(|total| total >= MIN_STANDALONE_BASE_SAFETENSORS_PARAMS)
}

/// Returns `true` if the repository is a PEFT / `LoRA` adapter without standalone base weights.
pub(crate) fn is_peft_lora_adapter_repo(
    lower_tags: &[String],
    siblings: &[HubSiblingWire],
    config: Option<&HubModelConfigWire>,
    safetensors: Option<&HubModelSafetensorsWire>,
) -> bool {
    let has_base_weights =
        has_base_safetensors_sibling(siblings) || has_base_gguf_sibling(siblings);
    if has_base_weights {
        return false;
    }
    if siblings.is_empty() && has_standalone_base_weight_signals(lower_tags, config, safetensors) {
        return false;
    }
    let has_adapter_file = siblings.iter().any(|s| is_adapter_sibling(&s.rfilename));
    let has_adapter_tag = lower_tags.iter().any(|tag| {
        tag == TAG_PEFT || tag == TAG_LORA || tag.starts_with(TAG_BASE_MODEL_ADAPTER_PREFIX)
    });
    has_adapter_file || has_adapter_tag
}

pub(crate) fn has_single_file_strata_sibling(siblings: &[HubSiblingWire]) -> bool {
    siblings.iter().any(|s| {
        let base = sibling_basename_lower(&s.rfilename);
        Path::new(&base)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_STRATA))
    })
}

pub(crate) fn is_strata_pack_repo(
    lower_repo: &str,
    lower_tags: &[String],
    siblings: &[HubSiblingWire],
) -> bool {
    let has_experts_bin = siblings
        .iter()
        .any(|s| sibling_basename_lower(&s.rfilename) == STRATA_FILE_EXPERTS_BIN);
    let has_skeleton_gguf = siblings
        .iter()
        .any(|s| sibling_basename_lower(&s.rfilename) == STRATA_FILE_SKELETON_GGUF);
    if has_experts_bin && has_skeleton_gguf {
        return true;
    }
    crate::modality::is_strata_pack_metadata(lower_repo, lower_tags)
}

fn has_speculative_draft_marker(lower: &str) -> bool {
    SPECULATIVE_DRAFT_PREFIXES
        .iter()
        .any(|prefix| contains_left_bounded_prefix(lower, prefix))
        || SPECULATIVE_DRAFT_EXACT_TOKENS
            .iter()
            .any(|tok| contains_bounded_token(lower, tok))
}

fn is_speculative_draft_sidecar_repo(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> bool {
    if has_speculative_draft_marker(lower_repo)
        || lower_tags.iter().any(|t| has_speculative_draft_marker(t))
    {
        return true;
    }
    let Some(cfg) = config else {
        return false;
    };
    if cfg
        .model_type
        .as_deref()
        .is_some_and(|mt| has_speculative_draft_marker(&mt.to_ascii_lowercase()))
    {
        return true;
    }
    cfg.architectures.as_ref().is_some_and(|archs| {
        archs
            .iter()
            .any(|arch| has_speculative_draft_marker(&arch.to_ascii_lowercase()))
    })
}

fn reject_non_generative_repo(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
    pipeline_tag: Option<&str>,
) -> Option<String> {
    if lower_tags
        .iter()
        .any(|t| t == TAG_DIFFUSERS || t.starts_with(TAG_DIFFUSERS_PREFIX))
    {
        return Some("Diffusion pipeline repository; generative LLM/VLM required".to_owned());
    }
    if let Some(cfg) = config
        && let Some(archs) = &cfg.architectures
    {
        for arch in archs {
            let lower_arch = arch.to_ascii_lowercase();
            if NON_GENERATIVE_ARCH_SUBSTRINGS
                .iter()
                .any(|sub| lower_arch.contains(sub))
            {
                return Some(format!("Non-generative architecture '{arch}'"));
            }
        }
    }
    if let Some(pipe) = pipeline_tag {
        let lower_pipe = pipe.trim().to_ascii_lowercase();
        let allow_audio_out = matches!(lower_pipe.as_str(), "text-to-speech" | "text-to-audio")
            && arch::is_supported_audio_out_repo(lower_repo, lower_tags, config);
        let allow_image_out = matches!(lower_pipe.as_str(), "text-to-image" | "image-to-image")
            && arch::is_supported_image_out_repo(lower_repo, lower_tags, config);
        if !allow_audio_out
            && !allow_image_out
            && NON_GENERATIVE_PIPELINE_TAGS.contains(&lower_pipe.as_str())
        {
            return Some(format!("Non-generative pipeline '{pipe}'"));
        }
    }
    None
}

pub(crate) fn infer_compatibility_verdict(input: &CompatEvalInput<'_>) -> FlmCompatibilityVerdict {
    let lower_repo = input.repo_id.to_ascii_lowercase();
    let lower_tags: Vec<String> = input.tags.iter().map(|t| t.to_ascii_lowercase()).collect();

    // 1. Reject PEFT/LoRA adapter repositories BEFORE architecture matching so adapters like
    // `harness-hub/Qwen3.8-27B-pi-adapted` are never misclassified as runnable base models, while
    // preserving full base models that bundle optional per-token LoRA sidecars (e.g. `Edge0`).
    if is_peft_lora_adapter_repo(&lower_tags, input.siblings, input.config, input.safetensors) {
        return FlmCompatibilityVerdict::Unsupported {
            reason: "PEFT/LoRA adapter repository; base model weights required".to_owned(),
        };
    }

    if is_speculative_draft_sidecar_repo(&lower_repo, &lower_tags, input.config) {
        return FlmCompatibilityVerdict::Unsupported {
            reason: REASON_SPECULATIVE_DRAFT_ONLY.to_owned(),
        };
    }

    // 1b. Explicitly reject dedicated multimodal/speech architectures not yet registered in
    // `flm-model`'s `ArchRegistry` for standalone `flm run` (`neo_chat`, `qwen3_tts`) with a
    // specific reason naming the dedicated pipeline / `ArchRegistry` requirement.
    if let Some(reason) =
        arch::detect_dedicated_pipeline_only_arch_reason(&lower_repo, &lower_tags, input.config)
    {
        return FlmCompatibilityVerdict::Unsupported { reason };
    }

    // 2. Reject non-generative pipelines, diffusion repos, and non-generative architecture classes.
    if let Some(reason) =
        reject_non_generative_repo(&lower_repo, &lower_tags, input.config, input.pipeline_tag)
    {
        return FlmCompatibilityVerdict::Unsupported { reason };
    }

    // 3. Reject remaining unimplemented architectures (`deepseek_v41*`), unknown looped
    // transformers, non-`gigachat4` `GatedNorm`, invalid `gigachat4` flags, and unsupported quants.
    let has_safetensors_weights = has_base_safetensors_sibling(input.siblings)
        || (input.siblings.is_empty() && lower_tags.iter().any(|t| t == TAG_SAFETENSORS));
    let has_gguf_weights = has_base_gguf_sibling(input.siblings)
        || (input.siblings.is_empty() && lower_tags.iter().any(|t| t == TAG_GGUF));
    let is_gguf_only = has_gguf_weights && !has_safetensors_weights;
    let is_strata_pack = is_strata_pack_repo(&lower_repo, &lower_tags, input.siblings);
    let is_inkling2 = arch::is_inkling2_loop_repo(&lower_repo, &lower_tags, input.config);
    let is_inkling2_family = arch::is_inkling2_family_repo(&lower_repo, &lower_tags, input.config);

    let quant_ctx = quant::QuantValidationContext {
        lower_repo: &lower_repo,
        lower_tags: &lower_tags,
        siblings: input.siblings,
        config: input.config,
        quantization_hint: input.quantization_hint,
        is_gguf_only,
        is_strata_pack,
        is_inkling2,
        is_inkling2_family,
    };
    if let Some(reason) = arch::detect_unsupported_late_2026_arch_reason(
        &lower_repo,
        &lower_tags,
        input.config,
        is_strata_pack,
    )
    .or_else(|| arch::detect_looped_architecture_reason(&lower_repo, &lower_tags, input.config))
    .or_else(|| arch::detect_unsupported_norm_type_reason(input.config))
    .or_else(|| arch::detect_unsupported_gigachat4_config_reason(input.config))
    .or_else(|| quant::detect_unsupported_quantization_reason(&quant_ctx))
    {
        return FlmCompatibilityVerdict::Unsupported { reason };
    }

    // 4. Reject single-file `.strata` archive repositories (distinct from multi-file `StrataPack`
    // containing `model-skeleton.gguf` + `experts.bin`) and trees without supported weights.
    let has_weight_tag = lower_tags
        .iter()
        .any(|t| t == TAG_SAFETENSORS || t == TAG_GGUF);
    let has_weight_sibling =
        has_base_safetensors_sibling(input.siblings) || has_base_gguf_sibling(input.siblings);
    if has_single_file_strata_sibling(input.siblings) && !has_weight_sibling {
        return FlmCompatibilityVerdict::Unsupported {
            reason: "Single-file .strata archive format is not yet supported; SafeTensors, GGUF, or multi-file StrataPack required".to_owned(),
        };
    }
    if !input.siblings.is_empty() && !has_weight_tag && !has_weight_sibling {
        return FlmCompatibilityVerdict::Unsupported {
            reason: "No supported SafeTensors or GGUF weights found in repository".to_owned(),
        };
    }

    // 5. Classify SafeTensors/MLX, GGUF, and multi-file StrataPack repositories by architecture.
    if let Some(detected_arch) = arch::detect_supported_arch(&lower_repo, &lower_tags, input.config)
    {
        if detected_arch == arch::ARCH_CANONICAL_GIGACHAT4 && is_gguf_only {
            return FlmCompatibilityVerdict::Unsupported {
                reason: format!(
                    "GGUF checkpoints for '{}' are not yet supported; SafeTensors/MLX weights required",
                    arch::ARCH_CANONICAL_GIGACHAT4
                ),
            };
        }
        match quant::resolve_effective_quant_bits(
            input.quantization_hint,
            &lower_tags,
            input.siblings,
            input.config,
        ) {
            Some(bits) => FlmCompatibilityVerdict::SupportedQuantized {
                arch: detected_arch,
                bits,
            },
            None => FlmCompatibilityVerdict::Supported {
                arch: detected_arch,
            },
        }
    } else {
        FlmCompatibilityVerdict::InspectRequired
    }
}
