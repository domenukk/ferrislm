//! Concrete dense, MoE, and recurrent/hybrid [`Architecture`](crate::arch::registry::Architecture)
//! adapter definitions backing [`super::families`].

use flm_common::{ActKind, ArchId, ModelSpec};
use serde_json::Value;

use super::{
    families::{
        ARCH_ID_COHERE2, ARCH_ID_COHERE2_MOE, ARCH_ID_DOTS1, ARCH_ID_ERNIE4_5,
        ARCH_ID_ERNIE4_5_MOE, ARCH_ID_EXAONE_MOE, ARCH_ID_EXAONE4, ARCH_ID_FALCON_H1, ARCH_ID_GLM4,
        ARCH_ID_GRANITE, ARCH_ID_GRANITE_HYBRID, ARCH_ID_GRANITE_MOE, ARCH_ID_HUNYUAN_MOE,
        ARCH_ID_JAMBA, ARCH_ID_KIMI_K3, ARCH_ID_KIMI_LINEAR, ARCH_ID_LFM2, ARCH_ID_MAMBA2,
        ARCH_ID_MINIMAX_M2, ARCH_ID_MISTRAL3, ARCH_ID_MISTRAL4, ARCH_ID_OLMO2, ARCH_ID_OLMOE,
        ARCH_ID_PHI3, ARCH_ID_PHIMOE, ARCH_ID_PLAMO2, ARCH_ID_QWEN3_NEXT, ARCH_ID_RWKV6,
        ARCH_ID_RWKV7, ARCH_ID_SEED_OSS, ARCH_ID_SMOLLM3, FamilyLayoutKind, FamilyProfile,
        MISTRAL3_NAMER, PHI3_NAMER, detect_family_by_tags, parse_family_spec,
    },
    llama::namer::LLAMA_NAMER,
    mixtral::namer::MIXTRAL_NAMER,
    namer::TensorNamer,
    qwen::namer::QWEN_NAMER,
    registry::{ArchError, Architecture, Detection},
};

macro_rules! define_family_adapter {
    (
        $struct_name:ident,
        $doc:expr,
        $arch_id:expr,
        $arch_tags:expr,
        $model_types:expr,
        $namer:expr,
        $profile:expr
    ) => {
        #[doc = $doc]
        #[derive(Debug)]
        pub struct $struct_name;

        impl Architecture for $struct_name {
            fn id(&self) -> ArchId {
                $arch_id
            }

            fn detect(&self, config_json: &Value) -> Detection {
                let profile: FamilyProfile = $profile;
                detect_family_by_tags(
                    self.id(),
                    profile.layout,
                    config_json,
                    $arch_tags,
                    $model_types,
                )
            }

            fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
                parse_family_spec(self.id(), config_json, $profile)
            }

            fn namer(&self) -> &dyn TensorNamer {
                $namer
            }
        }
    };
}

define_family_adapter!(
    Phi3Arch,
    "`Phi-3` / `Phi-4` dense architecture adapter (`L137.G.1`).",
    ARCH_ID_PHI3,
    &[
        "Phi3ForCausalLM",
        "Phi3SmallForCausalLM",
        "Phi4ForCausalLM",
        "PhiForCausalLM"
    ],
    &["phi3", "phi3small", "phi4", "phi"],
    &PHI3_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    PhiMoeArch,
    "`Phi-MoE` (`PhiMoEForCausalLM`) sparse Mixture-of-Experts architecture adapter (`L137.G.1`).",
    ARCH_ID_PHIMOE,
    &["PhiMoEForCausalLM"],
    &["phimoe", "phi_moe", "phi-moe"],
    &MIXTRAL_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoePerExpert,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    GraniteArch,
    "IBM `Granite` (`GraniteForCausalLM` / `GraniteDoclingForConditionalGeneration`) dense architecture adapter with scaling multipliers (`L137.G.1`, `L198`).",
    ARCH_ID_GRANITE,
    &[
        "GraniteForCausalLM",
        "GraniteDoclingForConditionalGeneration"
    ],
    &["granite", "granite_docling", "granite_docling_text"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    GraniteMoeArch,
    "IBM `Granite-MoE` (`GraniteMoeForCausalLM` / `GraniteMoeSharedForCausalLM`) adapter (`L137.G.1`).",
    ARCH_ID_GRANITE_MOE,
    &["GraniteMoeForCausalLM", "GraniteMoeSharedForCausalLM"],
    &[
        "granitemoe",
        "granite_moe",
        "granite-moe",
        "granitemoeshared"
    ],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoeStacked,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    GraniteHybridArch,
    "IBM `Granite-Hybrid` (`GraniteMoeHybridForCausalLM`) Mamba-2 + GQA hybrid adapter (`L137.G.1`).",
    ARCH_ID_GRANITE_HYBRID,
    &["GraniteMoeHybridForCausalLM", "GraniteHybridForCausalLM"],
    &["granitemoehybrid", "granite_hybrid", "granite-hybrid"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Olmo2Arch,
    "AI2 `OLMo-2` (`Olmo2ForCausalLM`) dense architecture adapter with QK-norm (`L137.G.1`).",
    ARCH_ID_OLMO2,
    &["Olmo2ForCausalLM", "OlmoForCausalLM"],
    &["olmo2", "olmo-2", "olmo"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: true,
        default_theta: 500_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    OlmoeArch,
    "AI2 `OLMoE` (`OlmoeForCausalLM`) sparse `MoE` architecture adapter (`L137.G.1`).",
    ARCH_ID_OLMOE,
    &["OlmoeForCausalLM", "OLMoEForCausalLM"],
    &["olmoe", "olmo-moe"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoeStacked,
        qk_norm: true,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    SmolLm3Arch,
    "`SmolLM3` (`SmolLM3ForCausalLM`) dense architecture adapter with periodic `NoPE` layers (`L137.G.1`).",
    ARCH_ID_SMOLLM3,
    &["SmolLM3ForCausalLM"],
    &["smollm3", "smollm-3"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: false,
        default_theta: 5_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Exaone4Arch,
    "LG `EXAONE-4` (`Exaone4ForCausalLM` / `ExaoneForCausalLM`) dense architecture adapter (`L137.G.1`).",
    ARCH_ID_EXAONE4,
    &["Exaone4ForCausalLM", "ExaoneForCausalLM"],
    &["exaone4", "exaone-4", "exaone"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    ExaoneMoeArch,
    "LG `EXAONE-MoE` (`ExaoneMoeForCausalLM`) sparse MoE architecture adapter (`L137.G.1`).",
    ARCH_ID_EXAONE_MOE,
    &["ExaoneMoeForCausalLM"],
    &["exaone_moe", "exaone-moe"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoeStacked,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Glm4Arch,
    "`GLM-4` / `ChatGLM` (`Glm4ForCausalLM` / `ChatGLMForConditionalGeneration`) dense adapter (`L137.G.1`).",
    ARCH_ID_GLM4,
    &[
        "Glm4ForCausalLM",
        "ChatGLMModel",
        "ChatGLMForConditionalGeneration"
    ],
    &["glm4", "glm-4", "chatglm"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Cohere2Arch,
    "`Cohere-2` / `Command-R` (`Cohere2ForCausalLM` / `CohereForCausalLM`) dense adapter (`L137.G.1`).",
    ARCH_ID_COHERE2,
    &["Cohere2ForCausalLM", "CohereForCausalLM"],
    &["cohere2", "cohere-2", "cohere", "command-r"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: true,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Cohere2MoeArch,
    "`Cohere-2-MoE` (`Cohere2MoeForCausalLM`) sparse MoE adapter (`L137.G.1`).",
    ARCH_ID_COHERE2_MOE,
    &["Cohere2MoeForCausalLM"],
    &["cohere2moe", "cohere2_moe", "cohere2-moe"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoeStacked,
        qk_norm: true,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Ernie45Arch,
    "Baidu `ERNIE-4.5` (`Ernie4_5ForCausalLM`) dense architecture adapter (`L137.G.1`).",
    ARCH_ID_ERNIE4_5,
    &["Ernie4_5ForCausalLM", "Ernie4_5_ForCausalLM"],
    &["ernie4_5", "ernie4-5", "ernie-4.5"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: false,
        default_theta: 500_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Ernie45MoeArch,
    "Baidu `ERNIE-4.5-MoE` (`Ernie4_5_MoeForCausalLM`) sparse MoE architecture adapter (`L137.G.1`).",
    ARCH_ID_ERNIE4_5_MOE,
    &["Ernie4_5_MoeForCausalLM", "Ernie4_5MoeForCausalLM"],
    &["ernie4_5_moe", "ernie4-5-moe"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoeStacked,
        qk_norm: false,
        default_theta: 500_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    MiniMaxM2Arch,
    "`MiniMax-M2` (`MiniMaxM2ForCausalLM` / `MiniMaxText01ForCausalLM`) MoE adapter (`L137.G.1`).",
    ARCH_ID_MINIMAX_M2,
    &[
        "MiniMaxM2ForCausalLM",
        "MiniMaxText01ForCausalLM",
        "MiniMaxForCausalLM"
    ],
    &["minimax_m2", "minimax-m2", "minimax_text_01", "minimax"],
    &MIXTRAL_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoePerExpert,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    KimiK3Arch,
    "Moonshot `Kimi-K3` / `Kimi-K2` (`KimiK3ForCausalLM` / `KimiK2ForCausalLM`) MoE adapter (`L137.G.1`).",
    ARCH_ID_KIMI_K3,
    &[
        "KimiK3ForCausalLM",
        "KimiK2ForCausalLM",
        "MoonshotKimik3ForCausalLM"
    ],
    &["kimi_k3", "kimi-k3", "kimi_k2", "kimi-k2"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoeStacked,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    HunyuanMoeArch,
    "Tencent `Hunyuan-MoE` (`HunYuanMoEV1ForCausalLM`) sparse MoE adapter (`L137.G.1`).",
    ARCH_ID_HUNYUAN_MOE,
    &["HunYuanMoEV1ForCausalLM", "HunyuanMoeForCausalLM"],
    &["hunyuan_moe", "hunyuan-moe", "hunyuan_v1_moe"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoeStacked,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Mistral3Arch,
    "`Mistral-3` / `Mistral-Small-4` (`Mistral3ForConditionalGeneration` / `Mistral3ForCausalLM`) adapter supporting both dense GQA and MLA + MoE (`L137.G.1`, `L190.C`).",
    ARCH_ID_MISTRAL3,
    &[
        "Mistral3ForConditionalGeneration",
        "Mistral3ForCausalLM",
        "PixtralForConditionalGeneration"
    ],
    &["mistral3", "mistral-3", "pixtral"],
    &MISTRAL3_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: false,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Mistral4Arch,
    "`Mistral-4` (`Mistral4ForCausalLM` / `Mistral4ForConditionalGeneration`) adapter supporting MLA + MoE (`L137.G.1`, `L190.C`).",
    ARCH_ID_MISTRAL4,
    &["Mistral4ForCausalLM", "Mistral4ForConditionalGeneration"],
    &["mistral4", "mistral-4"],
    &MISTRAL3_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Mamba2Arch,
    "`Mamba-2` (`Mamba2ForCausalLM` / `MambaForCausalLM`) State Space Duality (`SSD`) adapter (`L137.G.1`).",
    ARCH_ID_MAMBA2,
    &["Mamba2ForCausalLM", "MambaForCausalLM"],
    &["mamba2", "mamba", "mamba-2"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    JambaArch,
    "AI21 `Jamba` (`JambaForCausalLM`) Mamba-2 + GQA + MoE hybrid architecture adapter (`L137.G.1`).",
    ARCH_ID_JAMBA,
    &["JambaForCausalLM"],
    &["jamba"],
    &MIXTRAL_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    FalconH1Arch,
    "TII `Falcon-H1` (`FalconH1ForCausalLM` / `FalconMambaForCausalLM`) hybrid Mamba-2 + GQA adapter (`L137.G.1`).",
    ARCH_ID_FALCON_H1,
    &["FalconH1ForCausalLM", "FalconMambaForCausalLM"],
    &["falcon_h1", "falcon-h1", "falcon_mamba"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: false,
        default_theta: 100_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Rwkv6Arch,
    "`RWKV-6` (`Rwkv6ForCausalLM` / `FinchForCausalLM`) recurrent linear-attention adapter (`L137.G.1`).",
    ARCH_ID_RWKV6,
    &["Rwkv6ForCausalLM", "FinchForCausalLM"],
    &["rwkv6", "rwkv-6", "finch"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Rwkv7Arch,
    "`RWKV-7` / `ARWKV-7` (`Rwkv7ForCausalLM` / `ARWKV7ForCausalLM` / `GooseForCausalLM`) adapter (`L137.G.1`).",
    ARCH_ID_RWKV7,
    &["Rwkv7ForCausalLM", "ARWKV7ForCausalLM", "GooseForCausalLM"],
    &["rwkv7", "rwkv-7", "arwkv7", "goose"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: false,
        default_theta: 10_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Qwen3NextArch,
    "`Qwen3-Next` (`Qwen3NextForCausalLM`) hybrid `KdaRecurrentState` + GQA adapter (`L137.G.1`).",
    ARCH_ID_QWEN3_NEXT,
    &["Qwen3NextForCausalLM"],
    &["qwen3next", "qwen3_next", "qwen3-next"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    KimiLinearArch,
    "Moonshot `Kimi-Linear` (`KimiLinearForCausalLM`) hybrid KDA + MLA/GQA adapter (`L137.G.1`).",
    ARCH_ID_KIMI_LINEAR,
    &["KimiLinearForCausalLM", "MoonshotLinearForCausalLM"],
    &["kimi-linear", "kimi_linear"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Lfm2Arch,
    "Liquid AI `LFM2` / `LFM2.5` (`Lfm2ForCausalLM` / `Lfm2VlForConditionalGeneration`) hybrid short-conv + GQA adapter (`L137.G.1`, `L190.C`).",
    ARCH_ID_LFM2,
    &[
        "Lfm2ForCausalLM",
        "Lfm2VlForConditionalGeneration",
        "Lfm2_5ForCausalLM"
    ],
    &["lfm2", "lfm-2", "lfm2_vl", "lfm2vl", "lfm2.5", "lfm2_5"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Dots1Arch,
    "`dots1` (`Dots1ForCausalLM`) MoE architecture adapter (`L137.G.1`).",
    ARCH_ID_DOTS1,
    &["Dots1ForCausalLM"],
    &["dots1", "dots-1"],
    &QWEN_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::MoeStacked,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    SeedOssArch,
    "`Seed-OSS` (`SeedOssForCausalLM`) architecture adapter (`L137.G.1`).",
    ARCH_ID_SEED_OSS,
    &["SeedOssForCausalLM"],
    &["seed-oss", "seed_oss"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::Dense,
        qk_norm: true,
        default_theta: 1_000_000.0,
        act_kind: ActKind::Silu,
    }
);

define_family_adapter!(
    Plamo2Arch,
    "Preferred Networks `PLaMo-2` / `PLaMo-3` (`Plamo2ForCausalLM` / `Plamo3ForCausalLM`) hybrid adapter (`L137.G.1`).",
    ARCH_ID_PLAMO2,
    &["Plamo2ForCausalLM", "Plamo3ForCausalLM"],
    &["plamo2", "plamo3", "plamo-2", "plamo-3"],
    &LLAMA_NAMER,
    FamilyProfile {
        layout: FamilyLayoutKind::RecurrentHybrid,
        qk_norm: true,
        default_theta: 100_000.0,
        act_kind: ActKind::Silu,
    }
);
