//! Architecture-family normalization, unsupported late-2026 architecture rejection, and
//! architecture-specific config flag validation (`L198`, `L200`, `L201`, `L202`).
#![forbid(unsafe_code)]

use super::super::{BASE_MODEL_TAG_PREFIX, HubModelConfigWire};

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
const ARCH_CANONICAL_DEEPSEEK: &str = "deepseek";
const ARCH_CANONICAL_BAILING: &str = "bailing";
const ARCH_CANONICAL_QWEN4_MOE: &str = "qwen4_moe";
const ARCH_CANONICAL_QWEN4_EXP: &str = "qwen4_exp";
const ARCH_CANONICAL_MINICPM5_MOE: &str = "minicpm5_moe";
const ARCH_CANONICAL_ERGO: &str = "ergo";
const ARCH_CANONICAL_GEMMA4_UNIFIED: &str = "gemma4_unified";
const ARCH_CANONICAL_GLM5_NEXT: &str = "glm5_next";
const ARCH_CANONICAL_LFM3_OMNI: &str = "lfm3_omni";
const ARCH_CANONICAL_LFM3_AUDIO: &str = "lfm3_audio";
const ARCH_CANONICAL_LFM3: &str = "lfm3";
const ARCH_CANONICAL_PRISM_HADAMARD_QWEN: &str = "prism_hadamard_qwen";
const ARCH_CANONICAL_QWEN3_TTS: &str = "qwen3_tts";
const ARCH_CANONICAL_NEO_CHAT: &str = "neo_chat";
const ARCH_CANONICAL_FLUNG: &str = "flung";
const ARCH_CANONICAL_ULTRAVOX: &str = "ultravox";
const ARCH_CANONICAL_AION: &str = "aion";
const ARCH_CANONICAL_INFIX: &str = "infix";
const ARCH_CANONICAL_KOLIBRI: &str = "kolibri";
const ARCH_CANONICAL_OLMICRO: &str = "olmicro";
const ARCH_CANONICAL_VARLOOP: &str = "varloop";

const MODEL_TYPE_GLM_MOE_DSA: &str = "glm_moe_dsa";
const ARCH_TOKEN_GLM_MOE_DSA: &str = "glmmoedsa";
const MODEL_TYPE_GLM4_MOE_LITE: &str = "glm4_moe_lite";
const MODEL_TYPE_GLM4_MOE_LITE_DASH: &str = "glm4-moe-lite";
const ARCH_TOKEN_GLM4_MOE_LITE: &str = "glm4moelite";
const MODEL_TYPE_GLM5_NEXT: &str = "glm5_next";
const MODEL_TYPE_GLM5_NEXT_TEXT: &str = "glm5_next_text";
const MODEL_TYPE_GLM5_NEXT_DASH: &str = "glm5-next";
const ARCH_TOKEN_GLM5_NEXT: &str = "glm5next";
const MODEL_TYPE_GLM5_3_DASH: &str = "glm-5.3";
const MODEL_TYPE_GLM5_3_UNDER: &str = "glm5_3";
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
const MODEL_TYPE_BAILING_MOE_V3_VL: &str = "bailing_moe_v3_vl";
const MODEL_TYPE_BAILING_HYBRID: &str = "bailing_hybrid";

const UNSUPPORTED_DEEPSEEK_V41_TOKENS: &[&str] = &[
    "deepseek_v41",
    "deepseek-v4.1",
    "deepseek_v4.1",
    "deepseekv41",
    "deepseek-v41",
];
const INKLING2_FAMILY_REPO_TOKENS: &[&str] = &["inkling-2", "inkling_2"];

/// Ordered substring rules `(canonical_arch, needles)` matching unambiguous lowercase tokens.
/// More specific variants MUST precede broader prefixes (e.g., `granite_hybrid` before `granite`).
const ARCH_SUBSTR_RULES: &[(&str, &[&str])] = &[
    (
        ARCH_CANONICAL_INKLING2_LOOP,
        &[
            ARCH_CANONICAL_INKLING2_LOOP,
            MODEL_TYPE_INKLING2_LOOP_DASH,
            ARCH_TOKEN_INKLING2_LOOP,
        ],
    ),
    (
        ARCH_CANONICAL_SENSENOVA_LOOP,
        &[
            ARCH_CANONICAL_SENSENOVA_LOOP,
            MODEL_TYPE_SENSENOVA_LOOP_DASH,
            ARCH_TOKEN_SENSENOVA_LOOP,
        ],
    ),
    (
        ARCH_CANONICAL_PRISM_HADAMARD_QWEN,
        &[
            "prism_hadamard_qwen",
            "prism-hadamard-qwen",
            "prismhadamardqwen",
            "ternary-bonsai",
            "ternary_bonsai",
        ],
    ),
    (
        ARCH_CANONICAL_QWEN4_EXP,
        &["qwen4_exp", "qwen4-exp", "qwen4exp"],
    ),
    (
        ARCH_CANONICAL_QWEN4_MOE,
        &[
            "qwen4_moe",
            "qwen4-moe",
            "qwen4moe",
            "qwen4",
            "qwen-4",
            "qwen_4",
        ],
    ),
    (
        ARCH_CANONICAL_QWEN3_TTS,
        &[
            "qwen3_tts",
            "qwen3-tts",
            "qwen3tts",
            "qwen3ttsforconditionalgeneration",
        ],
    ),
    (
        ARCH_CANONICAL_NEO_CHAT,
        &[
            "neo_chat",
            "neo-chat",
            "neochat",
            "neochatmodel",
            "sensenova-u1.6",
            "sensenova_u1_6",
            "sensenova-u1-6",
            "sensenovau16",
        ],
    ),
    (
        ARCH_CANONICAL_ULTRAVOX,
        &["ultravox", "ultravoxmodel", "sov-omni", "sov_omni"],
    ),
    (
        ARCH_CANONICAL_KOLIBRI,
        &[
            "kolibri1_1",
            "kolibri-1.1",
            "kolibri1_1forcausallm",
            "kolibri",
        ],
    ),
    (ARCH_CANONICAL_OLMICRO, &["olmicro", "olmicroforcausallm"]),
    ("qwen3_next", &["qwen3_next", "qwen3-next", "qwen3next"]),
    ("qwen3_moe", &["edge0", "mimo_v2", "mimov2"]),
    ("qwen3", &["qwen3"]),
    ("qwen2", &["qwen2"]),
    (
        ARCH_CANONICAL_MINICPM5_MOE,
        &[
            "minicpm5_moe",
            "minicpm5-moe",
            "minicpm5moe",
            "minicpm5",
            "minicpm-5",
            "minicpm_5",
        ],
    ),
    (
        ARCH_CANONICAL_GEMMA4_UNIFIED,
        &["gemma4_unified", "gemma4-unified", "gemma4unified"],
    ),
    ("gemma4", &["gemma4", "gemma-4", "gemma_4"]),
    ("gemma3n", &["gemma3n", "gemma-3n", "gemma_3n"]),
    ("gemma3", &["gemma3", "gemma-3", "gemma_3"]),
    ("gemma2", &["gemma2", "gemma-2", "gemma_2"]),
    (
        ARCH_CANONICAL_GLM5_NEXT,
        &[
            MODEL_TYPE_GLM5_NEXT,
            MODEL_TYPE_GLM5_NEXT_TEXT,
            MODEL_TYPE_GLM5_NEXT_DASH,
            ARCH_TOKEN_GLM5_NEXT,
            MODEL_TYPE_GLM5_3_DASH,
            MODEL_TYPE_GLM5_3_UNDER,
        ],
    ),
    (
        ARCH_CANONICAL_DEEPSEEK,
        &[
            ARCH_CANONICAL_DEEPSEEK,
            "deepseek_vl_v2",
            "unlimitedsvg",
            "unlimited-svg",
            "unlimited_svg",
            MODEL_TYPE_GLM_MOE_DSA,
            ARCH_TOKEN_GLM_MOE_DSA,
            MODEL_TYPE_GLM4_MOE_LITE,
            MODEL_TYPE_GLM4_MOE_LITE_DASH,
            ARCH_TOKEN_GLM4_MOE_LITE,
        ],
    ),
    (
        "glm4_moe",
        &["glm4_moe", "glm4moe", "glm4-moe", "glm-4", "glm-5"],
    ),
    ("glm4", &["glm4", "chatglm"]),
    (
        ARCH_CANONICAL_LFM3_OMNI,
        &[
            "lfm3_omni",
            "lfm3-omni",
            "lfm3omni",
            "d1-omni",
            "d1_omni",
            "d1model",
        ],
    ),
    (
        ARCH_CANONICAL_LFM3_AUDIO,
        &["lfm3_audio", "lfm3-audio", "lfm3audio"],
    ),
    (ARCH_CANONICAL_LFM3, &["lfm3", "lfm-3"]),
    ("lfm2_moe", &["lfm2_moe", "lfm2moe", "lfm2-moe"]),
    ("lfm2", &["lfm2", "lfm-2"]),
    ("nemotron_h", &["nemotron_h", "nemotronh", "nemotron-h"]),
    ("llama4", &["llama4", "llama-4", "llama_4"]),
    ("smollm3", &["smollm3", "smollm-3", "smollm_3"]),
    ("smolvlm", &["smolvlm", "idefics3"]),
    ("llama", &["llama", "smollm"]),
    ("minicpm", &["minicpm"]),
    ("mistral", &["mistral", "mixtral", "pixtral", "ministral"]),
    ("whisper", &["whisper"]),
    ("phimoe", &["phimoe", "phi_moe", "phi-moe"]),
    ("phi3", &["phi3", "phi-3", "phi4", "phi-4"]),
    (
        ARCH_CANONICAL_BAILING,
        &[
            ARCH_CANONICAL_BAILING,
            MODEL_TYPE_BAILING_MOE_V3_VL,
            MODEL_TYPE_BAILING_HYBRID,
        ],
    ),
    (
        "ernie4_5_moe",
        &[
            "ernie4_5_moe",
            "ernie4-5-moe",
            "ernie-4.5-moe",
            "ernie45moe",
            "ernie4_5moe",
        ],
    ),
    (
        "ernie4_5",
        &["ernie4_5", "ernie4-5", "ernie-4.5", "ernie45"],
    ),
    ("olmoe", &["olmoe", "olmo-moe", "olmo_moe"]),
    ("olmo2", &["olmo2", "olmo-2", "olmo_2"]),
    (
        "granite_hybrid",
        &[
            "granitemoehybrid",
            "granite_hybrid",
            "granite-hybrid",
            "granitehybrid",
        ],
    ),
    ("granite_moe", &["granitemoe", "granite_moe", "granite-moe"]),
    ("granite", &["granite"]),
    (
        "cohere2_moe",
        &[
            "cohere2moe",
            "cohere2_moe",
            "cohere2-moe",
            "cohere_moe",
            "cohere-moe",
        ],
    ),
    (
        "cohere2",
        &[
            "cohere2",
            "cohere-2",
            "cohere_2",
            "cohereforcausallm",
            "cohere2forcausallm",
        ],
    ),
    ("exaone_moe", &["exaone_moe", "exaone-moe", "exaonemoe"]),
    (
        "exaone4",
        &["exaone4", "exaone-4", "exaone_4", "exaoneforcausallm"],
    ),
    (
        "minimax_m2",
        &[
            "minimax_m2",
            "minimax-m2",
            "minimaxm2",
            "minimax_text_01",
            "minimaxtext01",
        ],
    ),
    ("kimi_linear", &["kimi_linear", "kimi-linear", "kimilinear"]),
    (
        "kimi_k3",
        &[
            "kimi_k3", "kimi-k3", "kimik3", "kimi_k2", "kimi-k2", "kimik2",
        ],
    ),
    (
        "hunyuan_moe",
        &["hunyuan_moe", "hunyuan-moe", "hunyuanmoe", "hunyuan_v1_moe"],
    ),
    ("jamba", &["jamba"]),
    (
        "falcon_h1",
        &[
            "falcon_h1",
            "falcon-h1",
            "falconh1",
            "falcon_mamba",
            "falcon-mamba",
            "falconmamba",
        ],
    ),
    ("mamba2", &["mamba2forcausallm", "mambaforcausallm"]),
    ("rwkv7", &["rwkv7", "rwkv-7", "rwkv_7", "arwkv7"]),
    ("rwkv6", &["rwkv6", "rwkv-6", "rwkv_6"]),
    ("dots1", &["dots1forcausallm"]),
    ("seed_oss", &["seed_oss", "seed-oss", "seedoss"]),
    ("plamo2", &["plamo2forcausallm", "plamo3forcausallm"]),
    ("gpt_oss", &["gpt_oss", "gpt-oss", "gptoss"]),
    ("bitnet", &["bitnet"]),
    (
        ARCH_CANONICAL_GIGACHAT4,
        &[
            ARCH_CANONICAL_GIGACHAT4,
            MODEL_TYPE_GIGACHAT4_DASH,
            MODEL_TYPE_GIGACHAT4_UNDER,
        ],
    ),
];

/// Word-bounded rules for short/collision-prone tokens (e.g. `command-a` vs `command-agent`).
const ARCH_BOUNDED_RULES: &[(&str, &[&str])] = &[
    (
        ARCH_CANONICAL_ERGO,
        &["ergo", "ergo_moe", "ergo-moe", "ergoforcausallm"],
    ),
    (ARCH_CANONICAL_FLUNG, &["flung", "flungmodel", "flung-8b"]),
    (
        ARCH_CANONICAL_AION,
        &[
            "aion_instruct",
            "aion-instruct",
            "aioninstructforcausallm",
            "aion-1.0",
            "aion_1_0",
            "aion",
        ],
    ),
    (
        ARCH_CANONICAL_INFIX,
        &["infix_v1", "infix-v1", "infixv1forcausallm", "infix"],
    ),
    (
        ARCH_CANONICAL_VARLOOP,
        &[
            "ouro",
            "ouroforcausallm",
            "huginn_raven",
            "huginn-raven",
            "huginn",
            "ravenforcausallm",
            "varloop",
        ],
    ),
    (
        "cohere2",
        &["command-r", "command_r", "command-a", "command_a"],
    ),
    ("mamba2", &["mamba2", "mamba-2", "mamba_2"]),
    ("dots1", &["dots1", "dots-1", "dots_1"]),
    (
        "plamo2",
        &[
            "plamo2", "plamo-2", "plamo_2", "plamo3", "plamo-3", "plamo_3",
        ],
    ),
];

/// Exact `model_type` / class-tag rules that must never substring-match HF org names.
const ARCH_EXACT_RULES: &[(&str, &[&str])] = &[
    ("cohere2", &["cohere"]),
    ("exaone4", &["exaone"]),
    ("mamba2", &["mamba"]),
    ("rwkv6", &["finch", "finchforcausallm"]),
    ("rwkv7", &["goose", "gooseforcausallm"]),
];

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

fn is_exact_model_type_token(token: &str, target: &str) -> bool {
    token == target || token.strip_prefix(TAG_MODEL_TYPE_PREFIX) == Some(target)
}

fn is_runtime_framework_tag(lower_tag: &str) -> bool {
    matches!(
        lower_tag,
        "llama.cpp" | "llama-cpp" | "llamacpp" | "ollama" | "gguf" | "safetensors"
    )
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

pub(super) fn is_supported_audio_out_repo(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> bool {
    detect_supported_arch(lower_repo, lower_tags, config).is_some_and(|arch| {
        matches!(
            arch.as_str(),
            ARCH_CANONICAL_LFM3_OMNI | ARCH_CANONICAL_LFM3_AUDIO | ARCH_CANONICAL_QWEN3_TTS
        )
    })
}

pub(super) fn is_supported_image_out_repo(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> bool {
    detect_supported_arch(lower_repo, lower_tags, config)
        .is_some_and(|arch| arch == ARCH_CANONICAL_NEO_CHAT)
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

/// Hook reserved for dedicated-pipeline-only architectures not yet registered in `ArchRegistry`.
/// `neo_chat` and `qwen3_tts` are now registered in `flm-model`'s `ArchRegistry` (`L208.C`).
pub(super) const fn detect_dedicated_pipeline_only_arch_reason(
    _lower_repo: &str,
    _lower_tags: &[String],
    _config: Option<&HubModelConfigWire>,
) -> Option<String> {
    None
}

/// Explicitly rejects remaining unimplemented late-2026 architectures (`deepseek_v41*`,
/// `nemotron_h_omni*`) before broader substring matching.
pub(super) fn detect_unsupported_late_2026_arch_reason(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
    _is_strata_pack: bool,
) -> Option<String> {
    detect_dedicated_pipeline_only_arch_reason(lower_repo, lower_tags, config)
        .or_else(|| {
            detect_named_unsupported_family(
                lower_repo,
                lower_tags,
                config,
                is_unsupported_deepseek_v41_token,
                "DeepSeek-V4.1",
            )
        })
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
        let candidate = if let Some(mt) = tag.strip_prefix(TAG_MODEL_TYPE_PREFIX) {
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

pub(super) fn detect_supported_arch(
    lower_repo: &str,
    lower_tags: &[String],
    config: Option<&HubModelConfigWire>,
) -> Option<String> {
    if let Some(cfg) = config {
        if let Some(model_type) = &cfg.model_type
            && let Some(canonical) = normalize_arch_token(&model_type.to_ascii_lowercase())
        {
            return Some(canonical.to_owned());
        }
        if let Some(archs) = &cfg.architectures {
            for arch in archs {
                if let Some(canonical) = normalize_arch_token(&arch.to_ascii_lowercase()) {
                    return Some(canonical.to_owned());
                }
            }
            // When `config.architectures` explicitly names class(es) and neither `model_type` nor
            // `architectures` matched a supported adapter, do not guess from repo IDs or tags.
            if archs.iter().any(|arch| !arch.trim().is_empty()) {
                return None;
            }
        }
    }
    if let Some(canonical) = normalize_arch_token(lower_repo) {
        return Some(canonical.to_owned());
    }
    for tag in lower_tags {
        if is_runtime_framework_tag(tag) {
            continue;
        }
        if let Some(canonical) = normalize_arch_token(tag) {
            return Some(canonical.to_owned());
        }
    }
    None
}

/// Maps a lowercase `model_type`, `architectures` class name, tag, or repository ID substring
/// to its canonical `flm` architecture family identifier.
#[must_use]
pub fn normalize_arch_token(token: &str) -> Option<&'static str> {
    if is_runtime_framework_tag(token)
        || is_unsupported_nemotron_h_omni_token(token)
        || is_unsupported_deepseek_v41_token(token)
    {
        return None;
    }
    if token.contains("qwen3") && token.contains("moe") {
        return Some("qwen3_moe");
    }
    for &(canonical, needles) in ARCH_SUBSTR_RULES {
        if needles.iter().any(|needle| token.contains(needle)) {
            return Some(canonical);
        }
    }
    for &(canonical, needles) in ARCH_BOUNDED_RULES {
        if needles
            .iter()
            .any(|needle| contains_bounded_token(token, needle))
        {
            return Some(canonical);
        }
    }
    for &(canonical, exacts) in ARCH_EXACT_RULES {
        if exacts
            .iter()
            .any(|exact| is_exact_model_type_token(token, exact))
        {
            return Some(canonical);
        }
    }
    None
}
