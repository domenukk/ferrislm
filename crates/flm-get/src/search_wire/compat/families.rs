//! Architecture identities that `flm` has an adapter for, keyed by what a checkpoint declares about
//! itself: `config.json` `architectures` classes, `model_type`, and GGUF `general.architecture`.
//!
//! `flm-get` is GPU-free and must not link `flm-model`, so this is a mirror of its `ArchRegistry`.
//! `tests/test_search_arch_registry_parity.rs` resolves every entry against the real registry, and
//! every registry adapter and GGUF name against this table, so the two cannot drift apart.
#![forbid(unsafe_code)]

/// How a declared `architectures` class is compared with a family's class names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClassRule {
    /// The whole class name, ignoring ASCII case.
    Exact(&'static str),
    /// Any class whose name contains this fragment, for adapters that claim a class prefix.
    Contains(&'static str),
}

impl ClassRule {
    fn matches(self, class: &str) -> bool {
        match self {
            Self::Exact(name) => class.eq_ignore_ascii_case(name),
            Self::Contains(fragment) => class
                .to_ascii_lowercase()
                .contains(&fragment.to_ascii_lowercase()),
        }
    }
}

/// One architecture family, with every name a checkpoint may declare for it. `gguf` names
/// are spelled as [`normalized_gguf`] returns them.
#[derive(Debug)]
struct ArchFamily {
    canonical: &'static str,
    classes: &'static [ClassRule],
    model_types: &'static [&'static str],
    gguf: &'static [&'static str],
}

use ClassRule::{Contains, Exact};

/// Supported families. A class prefix claimed by two rows belongs to the first.
const ARCH_FAMILIES: &[ArchFamily] = &[
    ArchFamily {
        canonical: super::arch::ARCH_CANONICAL_INKLING2_LOOP,
        classes: &[
            Exact("Inkling2LoopForConditionalGeneration"),
            Exact("Inkling2LoopForCausalLM"),
        ],
        model_types: &["inkling2_loop", "inkling2_loop_text"],
        gguf: &["inkling2_loop", "inkling2_loop_text"],
    },
    ArchFamily {
        canonical: super::arch::ARCH_CANONICAL_SENSENOVA_LOOP,
        classes: &[
            Exact("SenseNovaLoopForConditionalGeneration"),
            Exact("SenseNovaLoopForCausalLM"),
        ],
        model_types: &["sensenova_loop"],
        gguf: &["sensenova_loop"],
    },
    ArchFamily {
        canonical: "qwen4_exp",
        classes: &[Contains("Qwen4ExpFor")],
        model_types: &["qwen4_exp"],
        gguf: &[],
    },
    ArchFamily {
        canonical: "qwen4_moe",
        classes: &[
            Exact("Qwen4MoeForConditionalGeneration"),
            Exact("Qwen4MoeForCausalLM"),
            Exact("Qwen4_MoeForConditionalGeneration"),
            Exact("Qwen4_MoeForCausalLM"),
        ],
        model_types: &["qwen4_moe", "qwen4_moe_text"],
        gguf: &["qwen4_moe", "qwen4_moe_text", "qwen4moe"],
    },
    ArchFamily {
        canonical: super::arch::ARCH_CANONICAL_QWEN3_TTS,
        classes: &[Exact("Qwen3TTSForConditionalGeneration")],
        model_types: &["qwen3_tts"],
        gguf: &["qwen3_tts"],
    },
    ArchFamily {
        canonical: super::arch::ARCH_CANONICAL_NEO_CHAT,
        classes: &[
            Exact("NEOChatModel"),
            Exact("NeoChatForConditionalGeneration"),
            Exact("SenseNovaU16MotForConditionalGeneration"),
        ],
        model_types: &["neo_chat"],
        gguf: &["neo_chat"],
    },
    ArchFamily {
        canonical: "ultravox",
        classes: &[Exact("UltravoxModel")],
        model_types: &["ultravox"],
        gguf: &["ultravox"],
    },
    ArchFamily {
        canonical: "kolibri",
        classes: &[Exact("Kolibri1_1ForCausalLM"), Exact("KolibriForCausalLM")],
        model_types: &["kolibri1_1", "kolibri"],
        gguf: &["kolibri", "kolibri1_1"],
    },
    ArchFamily {
        canonical: "olmicro",
        classes: &[Exact("OlmicroForCausalLM")],
        model_types: &["olmicro"],
        gguf: &["olmicro"],
    },
    ArchFamily {
        canonical: "qwen3_next",
        classes: &[Exact("Qwen3NextForCausalLM")],
        model_types: &["qwen3_next"],
        gguf: &["qwen3next"],
    },
    ArchFamily {
        canonical: "qwen3_moe",
        classes: &[
            Contains("Qwen3Moe"),
            Contains("Qwen3_5_Moe"),
            Contains("Qwen3_5Moe"),
            Contains("Qwen3_6_35B"),
            Contains("MiMoV2ForCausalLM"),
        ],
        model_types: &["qwen3_moe", "mimo_v2"],
        gguf: &[
            "qwen3_moe",
            "qwen3moe",
            "qwen2moe",
            "qwen35_moe",
            "qwen35moe",
            "qwen3_5_moe",
            "qwen36_35b",
            "qwen3_6_35b",
        ],
    },
    ArchFamily {
        canonical: "prism_hadamard_qwen",
        classes: &[],
        model_types: &["prism_hadamard_qwen35"],
        gguf: &[],
    },
    ArchFamily {
        canonical: "qwen3",
        classes: &[Contains("Qwen3For"), Contains("Qwen3_5For")],
        model_types: &["qwen3", "qwen3_5"],
        gguf: &["qwen3", "qwen35", "qwen3.5", "qwen3_5"],
    },
    ArchFamily {
        canonical: "qwen2",
        classes: &[Contains("Qwen2")],
        model_types: &["qwen2", "qwen2_5_vl"],
        gguf: &["qwen2", "qwen2.5", "qwen2_5"],
    },
    ArchFamily {
        canonical: "minicpm5_moe",
        classes: &[
            Exact("MiniCPM5MoeForCausalLM"),
            Exact("MiniCPM5ForCausalLM"),
        ],
        model_types: &["minicpm5_moe"],
        gguf: &["minicpm5_moe", "minicpm_moe"],
    },
    ArchFamily {
        canonical: "minicpm",
        classes: &[Contains("MiniCPM")],
        model_types: &["minicpm", "minicpm3", "minicpm5"],
        gguf: &[],
    },
    ArchFamily {
        canonical: "gemma4_unified",
        classes: &[
            Exact("Gemma4UnifiedForConditionalGeneration"),
            Exact("Gemma4UnifiedForCausalLM"),
        ],
        model_types: &["gemma4_unified", "gemma4_unified_text"],
        gguf: &["gemma4_unified", "gemma4_unified_text"],
    },
    ArchFamily {
        canonical: "gemma4",
        classes: &[
            Exact("Gemma4ForConditionalGeneration"),
            Exact("Gemma4ForCausalLM"),
        ],
        model_types: &["gemma4", "gemma4_text"],
        gguf: &["gemma4"],
    },
    ArchFamily {
        canonical: "gemma3n",
        classes: &[
            Exact("Gemma3nForConditionalGeneration"),
            Exact("Gemma3nForCausalLM"),
        ],
        model_types: &["gemma3n", "gemma3n_text"],
        gguf: &["gemma3n"],
    },
    ArchFamily {
        canonical: "gemma3",
        classes: &[
            Exact("Gemma3ForConditionalGeneration"),
            Exact("Gemma3ForCausalLM"),
        ],
        model_types: &["gemma3", "gemma3_text"],
        gguf: &["gemma3"],
    },
    ArchFamily {
        canonical: "gemma2",
        classes: &[Exact("Gemma2ForCausalLM")],
        model_types: &["gemma2"],
        gguf: &["gemma2"],
    },
    ArchFamily {
        canonical: "gemma",
        classes: &[Exact("GemmaForCausalLM")],
        model_types: &["gemma"],
        gguf: &["gemma"],
    },
    ArchFamily {
        canonical: "glm5_next",
        classes: &[Contains("Glm5NextForConditionalGeneration")],
        model_types: &["glm5_next", "glm5_next_text"],
        gguf: &[],
    },
    ArchFamily {
        canonical: "deepseek",
        classes: &[
            Contains("DeepseekV2ForCausalLM"),
            Contains("DeepseekV3ForCausalLM"),
            Contains("DeepseekV32ForCausalLM"),
            Contains("DeepseekV4ForCausalLM"),
            Contains("DeepseekOCRForCausalLM"),
            Contains("DeepSeekForCausalLM"),
            Contains("UnlimitedSVGForCausalLM"),
            Contains("GlmMoeDsaForCausalLM"),
            Contains("Glm4MoeLiteForCausalLM"),
        ],
        model_types: &[
            "deepseek",
            "deepseek_v2",
            "deepseek_v3",
            "deepseek_v32",
            "deepseek_v4",
            "deepseek_vl_v2",
            "glm_moe_dsa",
            "glm4_moe_lite",
        ],
        gguf: &[
            "deepseek2",
            "deepseek",
            "deepseek3",
            "deepseek_v3",
            "glm4_moe_lite",
            "glm_moe_dsa",
        ],
    },
    ArchFamily {
        canonical: "glm4_moe",
        classes: &[Contains("Glm4Moe")],
        model_types: &["glm4_moe"],
        gguf: &["glm4_moe", "glm_4.5_moe"],
    },
    ArchFamily {
        canonical: "glm4",
        classes: &[
            Exact("Glm4ForCausalLM"),
            Exact("ChatGLMModel"),
            Exact("ChatGLMForConditionalGeneration"),
        ],
        model_types: &["glm4", "glm-4", "chatglm"],
        gguf: &["glm4", "glm_4"],
    },
    ArchFamily {
        canonical: super::arch::ARCH_CANONICAL_LFM3_OMNI,
        classes: &[Exact("Lfm3OmniForConditionalGeneration")],
        model_types: &["lfm3_omni"],
        gguf: &["lfm3_omni"],
    },
    ArchFamily {
        canonical: super::arch::ARCH_CANONICAL_LFM3_AUDIO,
        classes: &[
            Exact("Lfm3AudioForConditionalGeneration"),
            Exact("Lfm3AudioForCausalLM"),
        ],
        model_types: &["lfm3_audio"],
        gguf: &["lfm3_audio"],
    },
    ArchFamily {
        canonical: "lfm3",
        classes: &[
            Exact("Lfm3ForCausalLM"),
            Exact("Lfm3ForConditionalGeneration"),
        ],
        model_types: &["lfm3", "lfm3_text"],
        gguf: &["lfm3", "lfm3_text", "lfm_3"],
    },
    ArchFamily {
        canonical: "lfm2_moe",
        classes: &[Contains("Lfm2Moe")],
        model_types: &["lfm2_moe"],
        gguf: &["lfm2_moe"],
    },
    ArchFamily {
        canonical: "lfm2",
        classes: &[
            Exact("Lfm2ForCausalLM"),
            Exact("Lfm2VlForConditionalGeneration"),
            Exact("Lfm2_5ForCausalLM"),
        ],
        model_types: &["lfm2", "lfm-2", "lfm2_vl", "lfm2vl", "lfm2.5", "lfm2_5"],
        gguf: &["lfm2", "lfm2_vl", "lfm2vl", "lfm2.5", "lfm2_5"],
    },
    ArchFamily {
        canonical: "nemotron_h",
        classes: &[Exact("NemotronHForCausalLM")],
        model_types: &["nemotron_h"],
        gguf: &["nemotron_h", "nemotron", "nemotron_h_moe"],
    },
    ArchFamily {
        canonical: "llama4",
        classes: &[Contains("Llama4")],
        model_types: &["llama4"],
        gguf: &["llama4", "llama_4"],
    },
    ArchFamily {
        canonical: "smollm3",
        classes: &[Exact("SmolLM3ForCausalLM")],
        model_types: &["smollm3", "smollm-3"],
        gguf: &["smollm3"],
    },
    ArchFamily {
        canonical: "smolvlm",
        classes: &[
            Contains("Idefics3ForConditionalGeneration"),
            Contains("SmolVLMForConditionalGeneration"),
            Contains("SmolVLM2ForConditionalGeneration"),
        ],
        model_types: &["idefics3", "smolvlm", "smolvlm2"],
        gguf: &["idefics3", "smolvlm", "smolvlm2"],
    },
    ArchFamily {
        canonical: "llama",
        classes: &[Contains("LlamaForCausalLM")],
        model_types: &["llama"],
        gguf: &["llama", "llama3", "llama_3"],
    },
    ArchFamily {
        canonical: "mistral",
        classes: &[
            Contains("MistralForCausalLM"),
            Contains("MixtralForCausalLM"),
            Exact("Mistral3ForConditionalGeneration"),
            Exact("Mistral3ForCausalLM"),
            Exact("PixtralForConditionalGeneration"),
            Exact("Mistral4ForConditionalGeneration"),
            Exact("Mistral4ForCausalLM"),
        ],
        model_types: &[
            "mistral",
            "mixtral",
            "mistral3",
            "mistral-3",
            "pixtral",
            "mistral4",
            "mistral-4",
        ],
        gguf: &["mistral", "mixtral", "mistral3", "mistral4"],
    },
    ArchFamily {
        canonical: "phimoe",
        classes: &[Exact("PhiMoEForCausalLM")],
        model_types: &["phimoe", "phi_moe"],
        gguf: &["phimoe", "phi_moe"],
    },
    ArchFamily {
        canonical: "phi3",
        classes: &[
            Exact("Phi3ForCausalLM"),
            Exact("Phi3SmallForCausalLM"),
            Exact("Phi4ForCausalLM"),
            Exact("PhiForCausalLM"),
        ],
        model_types: &["phi3", "phi3small", "phi4", "phi"],
        gguf: &["phi3", "phi_3", "phi4"],
    },
    ArchFamily {
        canonical: "bailing",
        classes: &[Contains("Bailing"), Contains("FlmForCausalLM")],
        model_types: &["bailing_moe_v3_vl", "bailing_hybrid"],
        gguf: &["bailing", "bailing_hybrid", "bailing_moe_v3_vl"],
    },
    ArchFamily {
        canonical: "ernie4_5_moe",
        classes: &[
            Exact("Ernie4_5_MoeForCausalLM"),
            Exact("Ernie4_5MoeForCausalLM"),
        ],
        model_types: &["ernie4_5_moe"],
        gguf: &["ernie45moe", "ernie4_5_moe"],
    },
    ArchFamily {
        canonical: "ernie4_5",
        classes: &[Exact("Ernie4_5ForCausalLM"), Exact("Ernie4_5_ForCausalLM")],
        model_types: &["ernie4_5"],
        gguf: &["ernie45", "ernie4_5"],
    },
    ArchFamily {
        canonical: "olmoe",
        classes: &[Exact("OlmoeForCausalLM")],
        model_types: &["olmoe", "olmo-moe"],
        gguf: &["olmoe"],
    },
    ArchFamily {
        canonical: "olmo2",
        classes: &[Exact("Olmo2ForCausalLM"), Exact("OlmoForCausalLM")],
        model_types: &["olmo2", "olmo-2", "olmo"],
        gguf: &["olmo2"],
    },
    ArchFamily {
        canonical: "granite_hybrid",
        classes: &[
            Exact("GraniteMoeHybridForCausalLM"),
            Exact("GraniteHybridForCausalLM"),
        ],
        model_types: &["granitemoehybrid", "granite_hybrid"],
        gguf: &["granite_hybrid"],
    },
    ArchFamily {
        canonical: "granite_moe",
        classes: &[
            Exact("GraniteMoeForCausalLM"),
            Exact("GraniteMoeSharedForCausalLM"),
        ],
        model_types: &["granitemoe", "granite_moe", "granitemoeshared"],
        gguf: &["granitemoe", "granite_moe"],
    },
    ArchFamily {
        canonical: "granite",
        classes: &[
            Exact("GraniteForCausalLM"),
            Exact("GraniteDoclingForConditionalGeneration"),
        ],
        model_types: &["granite", "granite_docling", "granite_docling_text"],
        gguf: &["granite", "granite_docling", "granite_docling_text"],
    },
    ArchFamily {
        canonical: "cohere2_moe",
        classes: &[Exact("Cohere2MoeForCausalLM")],
        model_types: &["cohere2moe", "cohere2_moe"],
        gguf: &["cohere2moe"],
    },
    ArchFamily {
        canonical: "cohere2",
        classes: &[Exact("Cohere2ForCausalLM"), Exact("CohereForCausalLM")],
        model_types: &["cohere2", "cohere-2", "cohere", "command-r"],
        gguf: &["cohere2", "command_r"],
    },
    ArchFamily {
        canonical: "exaone_moe",
        classes: &[Exact("ExaoneMoeForCausalLM")],
        model_types: &["exaone_moe"],
        gguf: &["exaonemoe", "exaone_moe"],
    },
    ArchFamily {
        canonical: "exaone4",
        classes: &[Exact("Exaone4ForCausalLM"), Exact("ExaoneForCausalLM")],
        model_types: &["exaone4", "exaone-4", "exaone"],
        gguf: &["exaone", "exaone4"],
    },
    ArchFamily {
        canonical: "minimax_m2",
        classes: &[
            Exact("MiniMaxM2ForCausalLM"),
            Exact("MiniMaxText01ForCausalLM"),
            Exact("MiniMaxForCausalLM"),
        ],
        model_types: &["minimax_m2", "minimax_text_01", "minimax"],
        gguf: &["minimax_m2", "minimax"],
    },
    ArchFamily {
        canonical: "kimi_linear",
        classes: &[
            Exact("KimiLinearForCausalLM"),
            Exact("MoonshotLinearForCausalLM"),
        ],
        model_types: &["kimi_linear"],
        gguf: &["kimi_linear", "kimilinear"],
    },
    ArchFamily {
        canonical: "kimi_k3",
        classes: &[
            Exact("KimiK3ForCausalLM"),
            Exact("KimiK2ForCausalLM"),
            Exact("MoonshotKimik3ForCausalLM"),
        ],
        model_types: &["kimi_k3", "kimi_k2"],
        gguf: &["kimi_k3", "kimi_k2"],
    },
    ArchFamily {
        canonical: "hunyuan_moe",
        classes: &[
            Exact("HunYuanMoEV1ForCausalLM"),
            Exact("HunyuanMoeForCausalLM"),
        ],
        model_types: &["hunyuan_moe", "hunyuan_v1_moe"],
        gguf: &["hunyuan_moe", "hunyuan"],
    },
    ArchFamily {
        canonical: "jamba",
        classes: &[Exact("JambaForCausalLM")],
        model_types: &["jamba"],
        gguf: &["jamba"],
    },
    ArchFamily {
        canonical: "falcon_h1",
        classes: &[
            Exact("FalconH1ForCausalLM"),
            Exact("FalconMambaForCausalLM"),
        ],
        model_types: &["falcon_h1", "falcon_mamba"],
        gguf: &["falcon_h1", "falconh1"],
    },
    ArchFamily {
        canonical: "mamba2",
        classes: &[Exact("Mamba2ForCausalLM"), Exact("MambaForCausalLM")],
        model_types: &["mamba2", "mamba", "mamba-2"],
        gguf: &["mamba2"],
    },
    ArchFamily {
        canonical: "rwkv7",
        classes: &[
            Exact("Rwkv7ForCausalLM"),
            Exact("ARWKV7ForCausalLM"),
            Exact("GooseForCausalLM"),
        ],
        model_types: &["rwkv7", "rwkv-7", "arwkv7", "goose"],
        gguf: &["rwkv7"],
    },
    ArchFamily {
        canonical: "rwkv6",
        classes: &[Exact("Rwkv6ForCausalLM"), Exact("FinchForCausalLM")],
        model_types: &["rwkv6", "rwkv-6", "finch"],
        gguf: &["rwkv6"],
    },
    ArchFamily {
        canonical: "dots1",
        classes: &[Exact("Dots1ForCausalLM")],
        model_types: &["dots1", "dots-1"],
        gguf: &["dots1"],
    },
    ArchFamily {
        canonical: "seed_oss",
        classes: &[Exact("SeedOssForCausalLM")],
        model_types: &["seed_oss"],
        gguf: &["seed_oss"],
    },
    ArchFamily {
        canonical: "plamo2",
        classes: &[Exact("Plamo2ForCausalLM"), Exact("Plamo3ForCausalLM")],
        model_types: &["plamo2", "plamo3", "plamo-2", "plamo-3"],
        gguf: &["plamo2"],
    },
    ArchFamily {
        canonical: "gpt_oss",
        classes: &[Exact("GptOssForCausalLM")],
        model_types: &["gpt_oss", "gptoss"],
        gguf: &["gpt_oss", "gptoss"],
    },
    ArchFamily {
        canonical: "bitnet",
        classes: &[Exact("BitNetForCausalLM"), Exact("BitNetb158ForCausalLM")],
        model_types: &["bitnet"],
        gguf: &["bitnet", "bitnet_b1.58"],
    },
    ArchFamily {
        canonical: super::arch::ARCH_CANONICAL_GIGACHAT4,
        classes: &[Exact("GigaChat4ForCausalLM")],
        model_types: &["gigachat4"],
        gguf: &["gigachat4"],
    },
    ArchFamily {
        canonical: "ergo",
        classes: &[Exact("ErgoForCausalLM")],
        model_types: &["ergo"],
        gguf: &["ergo"],
    },
    ArchFamily {
        canonical: "flung",
        classes: &[Exact("FlungModel")],
        model_types: &["flung"],
        gguf: &["flung"],
    },
    ArchFamily {
        canonical: "aion",
        classes: &[Exact("AionInstructForCausalLM"), Exact("AionForCausalLM")],
        model_types: &["aion_instruct", "aion"],
        gguf: &["aion", "aion_instruct"],
    },
    ArchFamily {
        canonical: "infix",
        classes: &[Exact("InfixV1ForCausalLM"), Exact("InfixForCausalLM")],
        model_types: &["infix_v1", "infix"],
        gguf: &["infix", "infix_v1"],
    },
    ArchFamily {
        canonical: "dory2",
        classes: &[Exact("Dory2ForCausalLM")],
        model_types: &["dory2"],
        gguf: &["dory2"],
    },
    ArchFamily {
        canonical: "nanbeige",
        classes: &[Exact("NanbeigeForCausalLM")],
        model_types: &["nanbeige"],
        gguf: &["nanbeige"],
    },
    ArchFamily {
        canonical: "muse_glimmer",
        classes: &[Exact("MuseGlimmerForConditionalGeneration")],
        model_types: &["muse_glimmer"],
        gguf: &["muse_glimmer"],
    },
    ArchFamily {
        canonical: super::arch::ARCH_CANONICAL_VARLOOP,
        classes: &[
            Exact("OuroForCausalLM"),
            Exact("RavenForCausalLM"),
            Exact("VarloopForCausalLM"),
        ],
        model_types: &["ouro", "huginn_raven", "varloop"],
        gguf: &["varloop", "ouro", "huginn_raven"],
    },
];

/// Folds case and the `-`/`_` spelling difference, as the registry does for GGUF names.
fn normalized_gguf(token: &str) -> String {
    token.trim().to_ascii_lowercase().replace('-', "_")
}

/// Returns the family an `architectures` class belongs to.
#[must_use]
pub(super) fn arch_family_for_class(class: &str) -> Option<&'static str> {
    let class = class.trim();
    ARCH_FAMILIES
        .iter()
        .find(|family| family.classes.iter().any(|rule| rule.matches(class)))
        .map(|family| family.canonical)
}

/// Returns the family a `config.json` `model_type` belongs to.
#[must_use]
pub(super) fn arch_family_for_model_type(model_type: &str) -> Option<&'static str> {
    let model_type = model_type.trim();
    ARCH_FAMILIES
        .iter()
        .find(|family| {
            family
                .model_types
                .iter()
                .any(|known| known.eq_ignore_ascii_case(model_type))
        })
        .map(|family| family.canonical)
}

/// Returns the family a GGUF `general.architecture` belongs to.
#[must_use]
pub(super) fn arch_family_for_gguf(general_architecture: &str) -> Option<&'static str> {
    let wanted = normalized_gguf(general_architecture);
    ARCH_FAMILIES
        .iter()
        .find(|family| family.gguf.contains(&wanted.as_str()))
        .map(|family| family.canonical)
}

/// Every declared name in the table, for checking it against the real adapter registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredArchNames {
    /// Family identifier reported in compatibility verdicts.
    pub canonical: &'static str,
    /// Class names, or the class fragment for families that claim a prefix.
    pub classes: Vec<&'static str>,
    /// `config.json` `model_type` values.
    pub model_types: &'static [&'static str],
    /// GGUF `general.architecture` values.
    pub gguf: &'static [&'static str],
}

/// Lists every architecture name search reports as supported.
#[must_use]
pub fn declared_arch_names() -> Vec<DeclaredArchNames> {
    ARCH_FAMILIES
        .iter()
        .map(|family| DeclaredArchNames {
            canonical: family.canonical,
            classes: family
                .classes
                .iter()
                .map(|rule| match *rule {
                    Exact(name) | Contains(name) => name,
                })
                .collect(),
            model_types: family.model_types,
            gguf: family.gguf,
        })
        .collect()
}
