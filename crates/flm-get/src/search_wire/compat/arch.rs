//! Architecture-family normalization, unsupported late-2026 architecture rejection, and
//! architecture-specific config flag validation (`L198`, `L200`, `L201`, `L202`).
#![forbid(unsafe_code)]

use super::{
    super::{BASE_MODEL_TAG_PREFIX, GGUF_ARCH_TAG_PREFIX, HubModelConfigWire},
    families::{arch_family_for_class, arch_family_for_gguf, arch_family_for_model_type},
};

const TAG_MODEL_TYPE_PREFIX: &str = "model_type:";
const TAG_LOOPED_TRANSFORMER_DASH: &str = "looped-transformer";
const TAG_LOOPED_TRANSFORMER_UNDER: &str = "looped_transformer";
const ARCH_SUBSTR_LOOP_FOR: &str = "loopfor";
const SUFFIX_LOOP_UNDER: &str = "_loop";
const SUFFIX_LOOP_DASH: &str = "-loop";
const INFIX_LOOP_UNDER: &str = "_loop_";
const INFIX_LOOP_DASH: &str = "-loop-";

pub(super) const ARCH_CANONICAL_INKLING2_LOOP: &str = "inkling2_loop";
pub(super) const ARCH_CANONICAL_SENSENOVA_LOOP: &str = "sensenova_loop";
pub(super) const ARCH_CANONICAL_GIGACHAT4: &str = "gigachat4";
pub(super) const ARCH_CANONICAL_LFM3_OMNI: &str = "lfm3_omni";
pub(super) const ARCH_CANONICAL_LFM3_AUDIO: &str = "lfm3_audio";
pub(super) const ARCH_CANONICAL_QWEN3_TTS: &str = "qwen3_tts";
pub(super) const ARCH_CANONICAL_NEO_CHAT: &str = "neo_chat";
pub(super) const ARCH_CANONICAL_VARLOOP: &str = "varloop";

const MODEL_TYPE_INKLING2_LOOP_DASH: &str = "inkling2-loop";
const ARCH_TOKEN_INKLING2_LOOP: &str = "inkling2loop";
const MODEL_TYPE_SENSENOVA_LOOP_DASH: &str = "sensenova-loop";
const ARCH_TOKEN_SENSENOVA_LOOP: &str = "sensenovaloop";
const MODEL_TYPE_GIGACHAT4_DASH: &str = "gigachat-4";
const MODEL_TYPE_GIGACHAT4_UNDER: &str = "gigachat_4";
const ARCH_TOKEN_GIGACHAT4: &str = "gigachat4forcausallm";

const NORM_TYPE_GATED: &str = "gatednorm";
const EXPECTED_GIGACHAT4_NORM_TYPE: &str = "GatedNorm";
const EXPECTED_GIGACHAT4_LAYERNORM_TYPE: &str = "pre_post";
const EXPECTED_GIGACHAT4_LINEAR_ATTN_TYPE: &str = "GigaChat4GatedDeltaNet";
const EXPECTED_GIGACHAT4_N_GROUP: u32 = 1;
const EXPECTED_GIGACHAT4_TOPK_GROUP: u32 = 1;

const MODEL_TYPE_NEMOTRON_H_OMNI: &str = "nemotron_h_omni";
const MODEL_TYPE_NEMOTRON_H_OMNI_DASH: &str = "nemotron-h-omni";
const ARCH_TOKEN_NEMOTRON_H_OMNI: &str = "nemotronhomni";

const UNSUPPORTED_DEEPSEEK_V41_TOKENS: &[&str] = &[
    "deepseek_v41",
    "deepseek-v4.1",
    "deepseek_v4.1",
    "deepseekv41",
    "deepseek-v41",
    "deepseek41",
];
const INKLING2_FAMILY_REPO_TOKENS: &[&str] = &["inkling-2", "inkling_2"];

pub(crate) fn contains_bounded_token(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    haystack.match_indices(needle).any(|(idx, _)| {
        let left_ok = idx == 0
            || bytes
                .get(idx - 1)
                .is_some_and(|&byte| !byte.is_ascii_alphanumeric());
        let end = idx + needle.len();
        let right_ok = end == bytes.len()
            || bytes
                .get(end)
                .is_some_and(|&byte| !byte.is_ascii_alphanumeric());
        left_ok && right_ok
    })
}

pub(crate) fn contains_left_bounded_prefix(haystack: &str, prefix: &str) -> bool {
    if prefix.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    haystack.match_indices(prefix).any(|(idx, _)| {
        idx == 0
            || bytes
                .get(idx - 1)
                .is_some_and(|&byte| !byte.is_ascii_alphanumeric())
    })
}

fn is_looped_model_type(lower_mt: &str) -> bool {
    lower_mt.ends_with(SUFFIX_LOOP_UNDER)
        || lower_mt.ends_with(SUFFIX_LOOP_DASH)
        || lower_mt.contains(INFIX_LOOP_UNDER)
        || lower_mt.contains(INFIX_LOOP_DASH)
}

pub(super) fn is_inkling2_loop_token(lower: &str) -> bool {
    lower.contains(ARCH_CANONICAL_INKLING2_LOOP)
        || lower.contains(MODEL_TYPE_INKLING2_LOOP_DASH)
        || lower.contains(ARCH_TOKEN_INKLING2_LOOP)
}

pub(super) fn is_sensenova_loop_token(lower: &str) -> bool {
    lower.contains(ARCH_CANONICAL_SENSENOVA_LOOP)
        || lower.contains(MODEL_TYPE_SENSENOVA_LOOP_DASH)
        || lower.contains(ARCH_TOKEN_SENSENOVA_LOOP)
}

fn is_supported_loop_token(lower: &str) -> bool {
    is_inkling2_loop_token(lower)
        || is_sensenova_loop_token(lower)
        || contains_bounded_token(lower, "ouro")
        || contains_bounded_token(lower, "huginn")
        || lower.contains("huginn_raven")
        || lower.contains("huginn-raven")
        || lower.contains("ouroforcausallm")
        || lower.contains("ravenforcausallm")
        || lower.contains("varloop")
}

fn is_supported_loop_repo(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> bool {
    if is_supported_loop_token(lower_repo) {
        return true;
    }
    if let Some(cfg) = config {
        if let Some(mt) = &cfg.model_type
            && is_supported_loop_token(&mt.trim().to_ascii_lowercase())
        {
            return true;
        }
        if let Some(archs) = &cfg.architectures
            && archs
                .iter()
                .any(|arch| is_supported_loop_token(&arch.trim().to_ascii_lowercase()))
        {
            return true;
        }
    }
    lower_tags.iter().any(|tag| {
        let stripped = tag.strip_prefix(TAG_MODEL_TYPE_PREFIX).unwrap_or(tag);
        is_supported_loop_token(stripped.trim())
    })
}

/// `true` for families that generate speech, whose pipeline tag is otherwise non-generative.
pub(super) fn is_audio_out_family(family: &str) -> bool {
    matches!(
        family,
        ARCH_CANONICAL_LFM3_OMNI | ARCH_CANONICAL_LFM3_AUDIO | ARCH_CANONICAL_QWEN3_TTS
    )
}

/// `true` for families that generate images, whose pipeline tag is otherwise non-generative.
pub(super) fn is_image_out_family(family: &str) -> bool {
    family == ARCH_CANONICAL_NEO_CHAT
}

pub(super) fn is_inkling2_loop_repo(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> bool {
    if is_inkling2_loop_token(lower_repo) {
        return true;
    }
    if let Some(cfg) = config {
        if let Some(mt) = &cfg.model_type
            && is_inkling2_loop_token(&mt.trim().to_ascii_lowercase())
        {
            return true;
        }
        if let Some(archs) = &cfg.architectures
            && archs
                .iter()
                .any(|arch| is_inkling2_loop_token(&arch.trim().to_ascii_lowercase()))
        {
            return true;
        }
    }
    lower_tags.iter().any(|tag| {
        let stripped = tag.strip_prefix(TAG_MODEL_TYPE_PREFIX).unwrap_or(tag);
        is_inkling2_loop_token(stripped.trim())
    })
}

pub(super) fn is_inkling2_family_repo(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> bool {
    is_inkling2_loop_repo(lower_repo, lower_tags, config)
        || INKLING2_FAMILY_REPO_TOKENS
            .iter()
            .any(|needle| lower_repo.contains(needle))
        || lower_tags.iter().any(|tag| {
            INKLING2_FAMILY_REPO_TOKENS
                .iter()
                .any(|needle| tag.contains(needle))
        })
}

fn is_unsupported_deepseek_v41_token(token: &str) -> bool {
    UNSUPPORTED_DEEPSEEK_V41_TOKENS
        .iter()
        .any(|needle| token.contains(needle))
}

fn is_unsupported_nemotron_h_omni_token(token: &str) -> bool {
    token.contains(MODEL_TYPE_NEMOTRON_H_OMNI)
        || token.contains(MODEL_TYPE_NEMOTRON_H_OMNI_DASH)
        || token.contains(ARCH_TOKEN_NEMOTRON_H_OMNI)
}

fn detect_named_unsupported_family(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
    predicate: fn(&str) -> bool,
    family_label: &str,
) -> Option<String> {
    if let Some(cfg) = config {
        if let Some(mt) = &cfg.model_type
            && predicate(&mt.trim().to_ascii_lowercase())
        {
            return Some(format!(
                "{family_label} architecture '{mt}' is not yet supported"
            ));
        }
        if let Some(archs) = &cfg.architectures {
            for arch in archs {
                if predicate(&arch.trim().to_ascii_lowercase()) {
                    return Some(format!(
                        "{family_label} architecture '{arch}' is not yet supported"
                    ));
                }
            }
        }
    }
    if predicate(lower_repo) {
        return Some(format!(
            "{family_label} architecture in '{lower_repo}' is not yet supported"
        ));
    }
    for tag in lower_tags {
        if tag.starts_with(BASE_MODEL_TAG_PREFIX) {
            continue;
        }
        let candidate = tag
            .strip_prefix(TAG_MODEL_TYPE_PREFIX)
            .or_else(|| tag.strip_prefix(GGUF_ARCH_TAG_PREFIX))
            .unwrap_or(tag)
            .trim();
        if predicate(candidate) {
            return Some(format!(
                "{family_label} architecture '{candidate}' is not yet supported"
            ));
        }
    }
    None
}

/// Explicitly rejects remaining unimplemented late-2026 architectures (`deepseek_v41*`,
/// `nemotron_h_omni*`) before broader substring matching.
pub(super) fn detect_unsupported_late_2026_arch_reason(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> Option<String> {
    detect_named_unsupported_family(
        lower_repo,
        lower_tags,
        config,
        is_unsupported_deepseek_v41_token,
        "DeepSeek-V4.1",
    )
    .or_else(|| {
        detect_named_unsupported_family(
            lower_repo,
            lower_tags,
            config,
            is_unsupported_nemotron_h_omni_token,
            "Nemotron-H-Omni",
        )
    })
}

/// Rejects unimplemented looped-transformer architectures while allowing `inkling2_loop` and
/// `sensenova_loop` checkpoints (`L200`, `L202`, `L207`).
pub(super) fn detect_looped_architecture_reason(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> Option<String> {
    let is_supported_loop = is_supported_loop_repo(lower_repo, lower_tags, config);
    if let Some(cfg) = config {
        if let Some(mt) = &cfg.model_type {
            let lower_mt = mt.trim().to_ascii_lowercase();
            if is_looped_model_type(&lower_mt) && !is_supported_loop_token(&lower_mt) {
                return Some(format!(
                    "Looped transformer architecture '{mt}' (multi-pass recurrent core / d_rel bias) is not yet supported"
                ));
            }
        }
        if let Some(archs) = &cfg.architectures {
            for arch in archs {
                let lower_arch = arch.to_ascii_lowercase();
                if lower_arch.contains(ARCH_SUBSTR_LOOP_FOR)
                    && !is_supported_loop_token(&lower_arch)
                {
                    return Some(format!(
                        "Looped transformer architecture '{arch}' (multi-pass recurrent core) is not yet supported"
                    ));
                }
            }
        }
    }
    for tag in lower_tags {
        if tag == TAG_LOOPED_TRANSFORMER_DASH || tag == TAG_LOOPED_TRANSFORMER_UNDER {
            if is_supported_loop {
                continue;
            }
            return Some(
                "Looped transformer architecture (multi-pass recurrent core) is not yet supported"
                    .to_owned(),
            );
        }
        let declared = tag
            .strip_prefix(TAG_MODEL_TYPE_PREFIX)
            .or_else(|| tag.strip_prefix(GGUF_ARCH_TAG_PREFIX));
        let candidate = if let Some(mt) = declared {
            Some(mt.trim())
        } else if !tag.contains(':') {
            Some(tag.trim())
        } else {
            None
        };
        if let Some(mt) = candidate
            && is_looped_model_type(mt)
            && !is_supported_loop_token(mt)
        {
            return Some(format!(
                "Looped transformer architecture '{mt}' (multi-pass recurrent core / d_rel bias) is not yet supported"
            ));
        }
    }
    None
}

fn is_gigachat4_config(config: &HubModelConfigWire) -> bool {
    let model_match = config
        .model_type
        .as_deref()
        .map(str::trim)
        .is_some_and(|mt| {
            mt.eq_ignore_ascii_case(ARCH_CANONICAL_GIGACHAT4)
                || mt.eq_ignore_ascii_case(MODEL_TYPE_GIGACHAT4_DASH)
                || mt.eq_ignore_ascii_case(MODEL_TYPE_GIGACHAT4_UNDER)
        });
    let arch_match = config.architectures.as_deref().is_some_and(|archs| {
        archs
            .iter()
            .any(|arch| arch.trim().eq_ignore_ascii_case(ARCH_TOKEN_GIGACHAT4))
    });
    model_match || arch_match
}

pub(super) fn detect_unsupported_norm_type_reason(
    config: Option<&HubModelConfigWire>,
) -> Option<String> {
    let cfg = config?;
    let norm = cfg.norm_type.as_deref()?.trim();
    if !norm.eq_ignore_ascii_case(NORM_TYPE_GATED) {
        return None;
    }
    if is_gigachat4_config(cfg) && norm == EXPECTED_GIGACHAT4_NORM_TYPE {
        return None;
    }
    Some(format!(
        "Normalization type '{norm}' is only supported for '{ARCH_CANONICAL_GIGACHAT4}' checkpoints"
    ))
}

pub(super) fn detect_unsupported_gigachat4_config_reason(
    config: Option<&HubModelConfigWire>,
) -> Option<String> {
    let cfg = config?;
    if !is_gigachat4_config(cfg) {
        return None;
    }
    if let Some(norm) = cfg.norm_type.as_deref().map(str::trim)
        && norm != EXPECTED_GIGACHAT4_NORM_TYPE
    {
        return Some(format!(
            "Unsupported gigachat4 norm_type '{norm}' (expected '{EXPECTED_GIGACHAT4_NORM_TYPE}')"
        ));
    }
    if let Some(ln) = cfg.layernorm_type.as_deref().map(str::trim)
        && ln != EXPECTED_GIGACHAT4_LAYERNORM_TYPE
    {
        return Some(format!(
            "Unsupported gigachat4 layernorm_type '{ln}' (expected '{EXPECTED_GIGACHAT4_LAYERNORM_TYPE}')"
        ));
    }
    if let Some(lin_attn) = cfg.linear_attention_type.as_deref().map(str::trim)
        && lin_attn != EXPECTED_GIGACHAT4_LINEAR_ATTN_TYPE
    {
        return Some(format!(
            "Unsupported gigachat4 linear_attention_type '{lin_attn}' (expected '{EXPECTED_GIGACHAT4_LINEAR_ATTN_TYPE}')"
        ));
    }
    if cfg.use_shared_expert_sigmoid == Some(true) {
        return Some("Unsupported gigachat4 use_shared_expert_sigmoid=true".to_owned());
    }
    if cfg.tie_word_embeddings == Some(true) {
        return Some("Unsupported gigachat4 tie_word_embeddings=true".to_owned());
    }
    if cfg.linear_use_short_conv == Some(false) {
        return Some("Unsupported gigachat4 linear_use_short_conv=false".to_owned());
    }
    if let Some(ng) = cfg.n_group
        && ng != EXPECTED_GIGACHAT4_N_GROUP
    {
        return Some(format!(
            "Unsupported gigachat4 n_group={ng} (expected {EXPECTED_GIGACHAT4_N_GROUP})"
        ));
    }
    if let Some(tkg) = cfg.topk_group
        && tkg != EXPECTED_GIGACHAT4_TOPK_GROUP
    {
        return Some(format!(
            "Unsupported gigachat4 topk_group={tkg} (expected {EXPECTED_GIGACHAT4_TOPK_GROUP})"
        ));
    }
    None
}

/// Rejects `Bailing` / generic checkpoints that require an unimplemented compressed sparse indexer
/// (`index_compress_ratio > 1` or `bailing_moe_v3_3` `auto_map`).
pub(super) fn detect_unsupported_bailing_config_reason(
    config: Option<&HubModelConfigWire>,
) -> Option<String> {
    const BAILING_V3_3_MARKER: &str = "bailing_moe_v3_3";
    const BAILING_V3_VL_TYPE: &str = "bailing_moe_v3_vl";
    let cfg = config?;
    let ratio = cfg.index_compress_ratio.or_else(|| {
        cfg.text_config
            .as_ref()
            .and_then(|t| t.index_compress_ratio)
    });
    if let Some(r) = ratio
        && r > 1
    {
        return Some(format!(
            "Unsupported compressed sparse indexer (index_compress_ratio={r})"
        ));
    }
    if cfg
        .model_type
        .as_deref()
        .map(str::trim)
        .is_some_and(|mt| mt.eq_ignore_ascii_case(BAILING_V3_VL_TYPE))
        && cfg
            .auto_map
            .as_ref()
            .and_then(|am| am.auto_config.as_deref())
            .is_some_and(|ac| ac.to_ascii_lowercase().contains(BAILING_V3_3_MARKER))
    {
        return Some("Bailing MoE v3.3 compressed sparse indexer is not yet supported".to_owned());
    }
    None
}

/// Class or `model_type` prefixes that extend a supported family's name but have no adapter.
pub(super) fn is_unimplemented_variant_token(lower_token: &str) -> bool {
    is_unsupported_nemotron_h_omni_token(lower_token)
        || is_unsupported_deepseek_v41_token(lower_token)
}

/// Maps a declared `model_type`, `architectures` class name, or GGUF `general.architecture` to its
/// canonical `flm` architecture family identifier. Repository names are not architecture names and
/// never match.
#[must_use]
pub fn normalize_arch_token(token: &str) -> Option<&'static str> {
    let lower = token.trim().to_ascii_lowercase();
    let declared = lower.strip_prefix(TAG_MODEL_TYPE_PREFIX).unwrap_or(&lower);
    if is_unimplemented_variant_token(declared) {
        return None;
    }
    arch_family_for_model_type(declared)
        .or_else(|| arch_family_for_class(declared))
        .or_else(|| arch_family_for_gguf(declared))
}
