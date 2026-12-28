//! Model-type lookup tables for [`super::ChatTemplateStyle`], reasoning capability, and [`super::ToolCallFormat`].

use super::{ChatTemplateStyle, ToolCallFormat};

pub(crate) mod model_types {
    pub(crate) const BAILING_MOE_V3: &str = "bailing_moe_v3";
    pub(crate) const BAILING_MOE: &str = "bailing_moe";
    pub(crate) const BAILING: &str = "bailing";
    pub(crate) const QWEN2: &str = "qwen2";
    pub(crate) const QWEN2_5: &str = "qwen2_5";
    pub(crate) const QWEN2_5_VL: &str = "qwen2_5_vl";
    pub(crate) const QWEN3: &str = "qwen3";
    pub(crate) const QWEN3_MOE: &str = "qwen3_moe";
    pub(crate) const QWEN3_5: &str = "qwen3_5";
    pub(crate) const QWEN3_5_TEXT: &str = "qwen3_5_text";
    pub(crate) const QWEN3_5_MOE: &str = "qwen3_5_moe";
    pub(crate) const QWEN3_5_MOE_TEXT: &str = "qwen3_5_moe_text";
    pub(crate) const QWEN3_6_35B: &str = "qwen3_6_35b";
    pub(crate) const QWEN3_CODER: &str = "qwen3_coder";
    pub(crate) const QWEN3_CODER_HYPHEN: &str = "qwen3-coder";
    pub(crate) const LLAMA: &str = "llama";
    pub(crate) const PHI: &str = "phi";
    pub(crate) const PHI3: &str = "phi3";
    pub(crate) const PHI3_HYPHEN: &str = "phi-3";
    pub(crate) const PHI3_V: &str = "phi3_v";
    pub(crate) const PHIMOE: &str = "phimoe";
    pub(crate) const PHI_MOE: &str = "phi_moe";
    pub(crate) const PHI_MOE_HYPHEN: &str = "phi-moe";
    pub(crate) const PHI4: &str = "phi4";
    pub(crate) const PHI4_HYPHEN: &str = "phi-4";
    pub(crate) const PHI4MM: &str = "phi4mm";
    pub(crate) const PHI4_MULTIMODAL: &str = "phi4_multimodal";
    pub(crate) const GLM4: &str = "glm4";
    pub(crate) const GLM4_HYPHEN: &str = "glm-4";
    pub(crate) const GLM4_MOE: &str = "glm4_moe";
    pub(crate) const GLM4_MOE_HYPHEN: &str = "glm4-moe";
    pub(crate) const GLM4_5: &str = "glm4_5";
    pub(crate) const GLM4_5_HYPHEN: &str = "glm-4.5";
    pub(crate) const GLM5: &str = "glm5";
    pub(crate) const GLM5_HYPHEN: &str = "glm-5";
    pub(crate) const CHATGLM: &str = "chatglm";
    pub(crate) const KIMI: &str = "kimi";
    pub(crate) const KIMI_K2: &str = "kimi_k2";
    pub(crate) const KIMI_K2_HYPHEN: &str = "kimi-k2";
    pub(crate) const KIMI_K3: &str = "kimi_k3";
    pub(crate) const KIMI_K3_HYPHEN: &str = "kimi-k3";
    pub(crate) const KIMI_LINEAR: &str = "kimi_linear";
    pub(crate) const KIMI_LINEAR_HYPHEN: &str = "kimi-linear";
    pub(crate) const KIMI_VL: &str = "kimi_vl";
    pub(crate) const MOONSHOT: &str = "moonshot";
    pub(crate) const DEEPSEEK_V3: &str = "deepseek_v3";
    pub(crate) const DEEPSEEK_V2: &str = "deepseek_v2";
    pub(crate) const DEEPSEEK: &str = "deepseek";
    pub(crate) const MINISTRAL: &str = "ministral";
    pub(crate) const MISTRAL: &str = "mistral";
    pub(crate) const MIXTRAL: &str = "mixtral";
    pub(crate) const MINICPM: &str = "minicpm";
    pub(crate) const MINICPM3: &str = "minicpm3";
    pub(crate) const MINICPM5: &str = "minicpm5";
    pub(crate) const HARMONY: &str = "harmony";
    pub(crate) const GPT_OSS_HYPHEN: &str = "gpt-oss";
    pub(crate) const GPT_OSS_UNDERSCORE: &str = "gpt_oss";
    pub(crate) const GEMMA: &str = "gemma";
    pub(crate) const GEMMA2: &str = "gemma2";
    pub(crate) const GEMMA3: &str = "gemma3";
    pub(crate) const GEMMA3_TEXT: &str = "gemma3_text";
    pub(crate) const GEMMA3N: &str = "gemma3n";
    pub(crate) const GEMMA3N_TEXT: &str = "gemma3n_text";
    pub(crate) const GEMMA4: &str = "gemma4";
    pub(crate) const GEMMA4_TEXT: &str = "gemma4_text";
    pub(crate) const GEMMA4_UNIFIED: &str = "gemma4_unified";
    pub(crate) const GIGACHAT4: &str = "gigachat4";
    pub(crate) const GIGACHAT4_HYPHEN: &str = "gigachat-4";
    pub(crate) const GIGACHAT4_UNDERSCORE: &str = "gigachat_4";
    pub(crate) const INKLING2: &str = "inkling2";
    pub(crate) const INKLING2_TEXT: &str = "inkling2_text";
    pub(crate) const INKLING2_LOOP: &str = "inkling2_loop";
    pub(crate) const INKLING2_LOOP_TEXT: &str = "inkling2_loop_text";
    pub(crate) const FLM: &str = "flm";
    pub(crate) const GRANITE: &str = "granite";
    pub(crate) const GRANITE_MOE: &str = "granitemoe";
    pub(crate) const GRANITE_MOE_SHARED: &str = "granitemoeshared";
    pub(crate) const GRANITE_MOE_HYBRID: &str = "granitemoehybrid";
    pub(crate) const GRANITE_DOCLING: &str = "granite_docling";
    pub(crate) const GRANITE_DOCLING_TEXT: &str = "granite_docling_text";
}

pub(crate) const MODEL_TYPE_STYLE_TABLE: &[(&str, ChatTemplateStyle)] = &[
    (model_types::BAILING_MOE_V3, ChatTemplateStyle::Bailing),
    (model_types::BAILING_MOE, ChatTemplateStyle::Bailing),
    (model_types::BAILING, ChatTemplateStyle::Bailing),
    (model_types::FLM, ChatTemplateStyle::ChatMl),
    (model_types::QWEN2, ChatTemplateStyle::ChatMl),
    (model_types::QWEN2_5, ChatTemplateStyle::ChatMl),
    (model_types::QWEN2_5_VL, ChatTemplateStyle::ChatMl),
    (model_types::QWEN3, ChatTemplateStyle::ChatMl),
    (model_types::QWEN3_MOE, ChatTemplateStyle::ChatMl),
    (model_types::QWEN3_5, ChatTemplateStyle::ChatMl),
    (model_types::QWEN3_5_TEXT, ChatTemplateStyle::ChatMl),
    (model_types::QWEN3_5_MOE, ChatTemplateStyle::ChatMl),
    (model_types::QWEN3_5_MOE_TEXT, ChatTemplateStyle::ChatMl),
    (model_types::QWEN3_6_35B, ChatTemplateStyle::ChatMl),
    (model_types::LLAMA, ChatTemplateStyle::ChatMl),
    (model_types::PHI, ChatTemplateStyle::ChatMl),
    (model_types::PHI3, ChatTemplateStyle::Phi3),
    (model_types::PHI3_HYPHEN, ChatTemplateStyle::Phi3),
    (model_types::PHI3_V, ChatTemplateStyle::Phi3),
    (model_types::PHIMOE, ChatTemplateStyle::Phi3),
    (model_types::PHI_MOE, ChatTemplateStyle::Phi3),
    (model_types::PHI_MOE_HYPHEN, ChatTemplateStyle::Phi3),
    (model_types::PHI4, ChatTemplateStyle::Phi4),
    (model_types::PHI4_HYPHEN, ChatTemplateStyle::Phi4),
    (model_types::PHI4MM, ChatTemplateStyle::Phi4),
    (model_types::PHI4_MULTIMODAL, ChatTemplateStyle::Phi4),
    (model_types::GLM4, ChatTemplateStyle::Glm4),
    (model_types::GLM4_HYPHEN, ChatTemplateStyle::Glm4),
    (model_types::GLM4_MOE, ChatTemplateStyle::Glm4),
    (model_types::GLM4_MOE_HYPHEN, ChatTemplateStyle::Glm4),
    (model_types::GLM4_5, ChatTemplateStyle::Glm4),
    (model_types::GLM4_5_HYPHEN, ChatTemplateStyle::Glm4),
    (model_types::GLM5, ChatTemplateStyle::Glm4),
    (model_types::GLM5_HYPHEN, ChatTemplateStyle::Glm4),
    (model_types::CHATGLM, ChatTemplateStyle::Glm4),
    (model_types::KIMI, ChatTemplateStyle::Kimi),
    (model_types::KIMI_K2, ChatTemplateStyle::Kimi),
    (model_types::KIMI_K2_HYPHEN, ChatTemplateStyle::Kimi),
    (model_types::KIMI_K3, ChatTemplateStyle::Kimi),
    (model_types::KIMI_K3_HYPHEN, ChatTemplateStyle::Kimi),
    (model_types::KIMI_LINEAR, ChatTemplateStyle::Kimi),
    (model_types::KIMI_LINEAR_HYPHEN, ChatTemplateStyle::Kimi),
    (model_types::KIMI_VL, ChatTemplateStyle::Kimi),
    (model_types::MOONSHOT, ChatTemplateStyle::Kimi),
    (model_types::MINICPM, ChatTemplateStyle::ChatMl),
    (model_types::MINICPM3, ChatTemplateStyle::ChatMl),
    (model_types::MINICPM5, ChatTemplateStyle::ChatMl),
    (model_types::QWEN3_CODER, ChatTemplateStyle::Qwen3Coder),
    (
        model_types::QWEN3_CODER_HYPHEN,
        ChatTemplateStyle::Qwen3Coder,
    ),
    (model_types::DEEPSEEK_V3, ChatTemplateStyle::DeepSeek3),
    (model_types::DEEPSEEK_V2, ChatTemplateStyle::DeepSeek3),
    (model_types::DEEPSEEK, ChatTemplateStyle::DeepSeek3),
    (model_types::MINISTRAL, ChatTemplateStyle::Ministral),
    (model_types::MISTRAL, ChatTemplateStyle::Ministral),
    (model_types::MIXTRAL, ChatTemplateStyle::Ministral),
    (model_types::HARMONY, ChatTemplateStyle::Harmony),
    (model_types::GPT_OSS_HYPHEN, ChatTemplateStyle::Harmony),
    (model_types::GPT_OSS_UNDERSCORE, ChatTemplateStyle::Harmony),
    (model_types::GEMMA, ChatTemplateStyle::Gemma2),
    (model_types::GEMMA2, ChatTemplateStyle::Gemma2),
    (model_types::GEMMA3, ChatTemplateStyle::Gemma2),
    (model_types::GEMMA3_TEXT, ChatTemplateStyle::Gemma2),
    (model_types::GEMMA3N, ChatTemplateStyle::Gemma2),
    (model_types::GEMMA3N_TEXT, ChatTemplateStyle::Gemma2),
    (model_types::GEMMA4, ChatTemplateStyle::Gemma4),
    (model_types::GEMMA4_TEXT, ChatTemplateStyle::Gemma4),
    (model_types::GEMMA4_UNIFIED, ChatTemplateStyle::Gemma4),
    (model_types::GIGACHAT4, ChatTemplateStyle::GigaChat4),
    (model_types::GIGACHAT4_HYPHEN, ChatTemplateStyle::GigaChat4),
    (
        model_types::GIGACHAT4_UNDERSCORE,
        ChatTemplateStyle::GigaChat4,
    ),
    (model_types::INKLING2, ChatTemplateStyle::Inkling2),
    (model_types::INKLING2_TEXT, ChatTemplateStyle::Inkling2),
    (model_types::INKLING2_LOOP, ChatTemplateStyle::Inkling2),
    (model_types::INKLING2_LOOP_TEXT, ChatTemplateStyle::Inkling2),
    (model_types::GRANITE, ChatTemplateStyle::Granite),
    (model_types::GRANITE_MOE, ChatTemplateStyle::Granite),
    (model_types::GRANITE_MOE_SHARED, ChatTemplateStyle::Granite),
    (model_types::GRANITE_MOE_HYBRID, ChatTemplateStyle::Granite),
    (model_types::GRANITE_DOCLING, ChatTemplateStyle::Granite),
    (
        model_types::GRANITE_DOCLING_TEXT,
        ChatTemplateStyle::Granite,
    ),
];

/// Returns `true` if `normalized_model_type` supports `<think>` / reasoning blocks by default (`L165.A.2`).
#[must_use]
pub(crate) fn model_type_supports_thinking(normalized_model_type: &str) -> bool {
    !matches!(
        normalized_model_type,
        model_types::QWEN2
            | model_types::QWEN2_5
            | model_types::QWEN2_5_VL
            | model_types::QWEN3_CODER
            | model_types::QWEN3_CODER_HYPHEN
            | model_types::LLAMA
            | model_types::PHI
            | model_types::PHI3
            | model_types::PHI3_HYPHEN
            | model_types::PHI3_V
            | model_types::PHIMOE
            | model_types::PHI_MOE
            | model_types::PHI_MOE_HYPHEN
            | model_types::PHI4
            | model_types::PHI4_HYPHEN
            | model_types::PHI4MM
            | model_types::PHI4_MULTIMODAL
            | model_types::GLM4
            | model_types::GLM4_HYPHEN
            | model_types::GLM4_MOE
            | model_types::GLM4_MOE_HYPHEN
            | model_types::GLM4_5
            | model_types::GLM4_5_HYPHEN
            | model_types::GLM5
            | model_types::GLM5_HYPHEN
            | model_types::CHATGLM
            | model_types::KIMI
            | model_types::KIMI_K2
            | model_types::KIMI_K2_HYPHEN
            | model_types::KIMI_K3
            | model_types::KIMI_K3_HYPHEN
            | model_types::KIMI_LINEAR
            | model_types::KIMI_LINEAR_HYPHEN
            | model_types::KIMI_VL
            | model_types::MOONSHOT
            | model_types::MISTRAL
            | model_types::MIXTRAL
            | model_types::GEMMA
            | model_types::GEMMA2
            | model_types::GEMMA3
            | model_types::GEMMA3_TEXT
            | model_types::GEMMA3N
            | model_types::GEMMA3N_TEXT
            | model_types::GRANITE
            | model_types::GRANITE_MOE
            | model_types::GRANITE_MOE_SHARED
            | model_types::GRANITE_MOE_HYBRID
            | model_types::GRANITE_DOCLING
            | model_types::GRANITE_DOCLING_TEXT
    )
}

pub(crate) const MODEL_TYPE_TOOL_CALL_FORMAT_TABLE: &[(&str, ToolCallFormat)] = &[
    (model_types::BAILING_MOE_V3, ToolCallFormat::BailingXml),
    (model_types::BAILING_MOE, ToolCallFormat::BailingXml),
    (model_types::BAILING, ToolCallFormat::BailingXml),
    (model_types::FLM, ToolCallFormat::ChatMlJson),
    (model_types::GRANITE, ToolCallFormat::ChatMlJson),
    (model_types::GRANITE_MOE, ToolCallFormat::ChatMlJson),
    (model_types::GRANITE_MOE_SHARED, ToolCallFormat::ChatMlJson),
    (model_types::GRANITE_MOE_HYBRID, ToolCallFormat::ChatMlJson),
    (model_types::GRANITE_DOCLING, ToolCallFormat::ChatMlJson),
    (
        model_types::GRANITE_DOCLING_TEXT,
        ToolCallFormat::ChatMlJson,
    ),
    (model_types::QWEN2, ToolCallFormat::ChatMlJson),
    (model_types::QWEN2_5, ToolCallFormat::ChatMlJson),
    (model_types::QWEN2_5_VL, ToolCallFormat::ChatMlJson),
    (model_types::QWEN3, ToolCallFormat::ChatMlJson),
    (model_types::QWEN3_MOE, ToolCallFormat::ChatMlJson),
    (model_types::QWEN3_5, ToolCallFormat::QwenXml),
    (model_types::QWEN3_5_TEXT, ToolCallFormat::QwenXml),
    (model_types::QWEN3_5_MOE, ToolCallFormat::QwenXml),
    (model_types::QWEN3_5_MOE_TEXT, ToolCallFormat::QwenXml),
    (model_types::QWEN3_6_35B, ToolCallFormat::QwenXml),
    (model_types::QWEN3_CODER, ToolCallFormat::QwenXml),
    (model_types::QWEN3_CODER_HYPHEN, ToolCallFormat::QwenXml),
    (model_types::MINICPM, ToolCallFormat::MiniCpmXml),
    (model_types::MINICPM3, ToolCallFormat::MiniCpmXml),
    (model_types::MINICPM5, ToolCallFormat::MiniCpmXml),
    (model_types::LLAMA, ToolCallFormat::ChatMlJson),
    (model_types::PHI, ToolCallFormat::ChatMlJson),
    (model_types::PHI3, ToolCallFormat::ChatMlJson),
    (model_types::PHI3_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::PHI3_V, ToolCallFormat::ChatMlJson),
    (model_types::PHIMOE, ToolCallFormat::ChatMlJson),
    (model_types::PHI_MOE, ToolCallFormat::ChatMlJson),
    (model_types::PHI_MOE_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::PHI4, ToolCallFormat::ChatMlJson),
    (model_types::PHI4_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::PHI4MM, ToolCallFormat::ChatMlJson),
    (model_types::PHI4_MULTIMODAL, ToolCallFormat::ChatMlJson),
    (model_types::GLM4, ToolCallFormat::ChatMlJson),
    (model_types::GLM4_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::GLM4_MOE, ToolCallFormat::ChatMlJson),
    (model_types::GLM4_MOE_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::GLM4_5, ToolCallFormat::ChatMlJson),
    (model_types::GLM4_5_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::GLM5, ToolCallFormat::ChatMlJson),
    (model_types::GLM5_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::CHATGLM, ToolCallFormat::ChatMlJson),
    (model_types::KIMI, ToolCallFormat::ChatMlJson),
    (model_types::KIMI_K2, ToolCallFormat::ChatMlJson),
    (model_types::KIMI_K2_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::KIMI_K3, ToolCallFormat::ChatMlJson),
    (model_types::KIMI_K3_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::KIMI_LINEAR, ToolCallFormat::ChatMlJson),
    (model_types::KIMI_LINEAR_HYPHEN, ToolCallFormat::ChatMlJson),
    (model_types::KIMI_VL, ToolCallFormat::ChatMlJson),
    (model_types::MOONSHOT, ToolCallFormat::ChatMlJson),
    (model_types::DEEPSEEK_V3, ToolCallFormat::DeepSeek3),
    (model_types::DEEPSEEK_V2, ToolCallFormat::DeepSeek3),
    (model_types::DEEPSEEK, ToolCallFormat::DeepSeek3),
    (model_types::MINISTRAL, ToolCallFormat::Ministral),
    (model_types::MISTRAL, ToolCallFormat::Ministral),
    (model_types::MIXTRAL, ToolCallFormat::Ministral),
    (model_types::HARMONY, ToolCallFormat::Harmony),
    (model_types::GPT_OSS_HYPHEN, ToolCallFormat::Harmony),
    (model_types::GPT_OSS_UNDERSCORE, ToolCallFormat::Harmony),
    (model_types::GEMMA, ToolCallFormat::ChatMlJson),
    (model_types::GEMMA2, ToolCallFormat::ChatMlJson),
    (model_types::GEMMA3, ToolCallFormat::ChatMlJson),
    (model_types::GEMMA3_TEXT, ToolCallFormat::ChatMlJson),
    (model_types::GEMMA3N, ToolCallFormat::ChatMlJson),
    (model_types::GEMMA3N_TEXT, ToolCallFormat::ChatMlJson),
    (model_types::GEMMA4, ToolCallFormat::Gemma4),
    (model_types::GEMMA4_TEXT, ToolCallFormat::Gemma4),
    (model_types::GEMMA4_UNIFIED, ToolCallFormat::Gemma4),
    (model_types::GIGACHAT4, ToolCallFormat::GigaChat4Gcml),
    (model_types::GIGACHAT4_HYPHEN, ToolCallFormat::GigaChat4Gcml),
    (
        model_types::GIGACHAT4_UNDERSCORE,
        ToolCallFormat::GigaChat4Gcml,
    ),
    (model_types::INKLING2, ToolCallFormat::Inkling2Json),
    (model_types::INKLING2_TEXT, ToolCallFormat::Inkling2Json),
    (model_types::INKLING2_LOOP, ToolCallFormat::Inkling2Json),
    (
        model_types::INKLING2_LOOP_TEXT,
        ToolCallFormat::Inkling2Json,
    ),
];

/// Resolves the [`ToolCallFormat`] for a normalized `model_type` string if present in [`MODEL_TYPE_TOOL_CALL_FORMAT_TABLE`].
#[must_use]
pub(crate) fn model_type_tool_call_format(normalized_model_type: &str) -> Option<ToolCallFormat> {
    for &(known_type, fmt) in MODEL_TYPE_TOOL_CALL_FORMAT_TABLE {
        if normalized_model_type == known_type {
            return Some(fmt);
        }
    }
    None
}
