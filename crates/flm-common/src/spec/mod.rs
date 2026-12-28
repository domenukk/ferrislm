//! Canonical model specification and architecture-neutral execution parameters.

pub mod bundle;
mod expert_bundle;
pub mod extensions;
mod mixer_stack;
mod raw;
mod rope;
mod sizing;
mod stack_loop;

use std::fmt;

pub use bundle::{
    BiasSlice, BundleView, LayerBlockRef, Projection, ProjectionBundleRef, ScaleSlice, WeightSlice,
};
pub use expert_bundle::ExpertBundleLayout;
pub use extensions::{
    ArchExtensions, DeepSeekV4AttnSpec, ErgoExtensionSpec, FlungExtensionSpec, FlungInputNorm,
    FlungMlpType, Gemma4UnifiedSpec, HyperConnectionKind, HyperConnectionSpec,
    IndexedAttentionSpec, Lfm3ConvSpec, Lfm3Modality, LoopedModelSpec,
    MIN_HYPER_CONNECTION_STREAMS, MuseGlimmerSpec, PerLayerRopeEntry, Qwen3TtsExtensionSpec,
    Qwen4IndexerSpec, Qwen4PleSpec, UltravoxExtensionSpec, ZeroTailRopeSpec,
};
pub use mixer_stack::{
    DeltaProductSpec, MixerCfgIndices, MixerKind, MixerStackSpec, StateLoopSpec,
};
pub use raw::{
    FIELD_ARCHITECTURES, FIELD_HEAD_DIM, FIELD_HIDDEN_ACT, FIELD_HIDDEN_SIZE,
    FIELD_INTERMEDIATE_SIZE, FIELD_MAX_POSITION_EMBEDDINGS, FIELD_MODEL_TYPE,
    FIELD_NUM_ATTENTION_HEADS, FIELD_NUM_HIDDEN_LAYERS, FIELD_NUM_KEY_VALUE_HEADS,
    FIELD_RMS_NORM_EPS, FIELD_TIE_WORD_EMBEDDINGS, FIELD_VOCAB_SIZE, RawConfig,
};
pub use rope::{
    FIELD_PARTIAL_ROTARY_FACTOR, FIELD_ROPE_PARAMETERS, FIELD_ROPE_SCALING, FIELD_ROPE_THETA,
    FULL_ROTARY_FACTOR, PerLayerRopeConfig, RopeScaling, RopeSpec, RopeStyle,
    YARN_DEFAULT_BETA_FAST, YARN_DEFAULT_BETA_SLOW, YARN_DEFAULT_TRUNCATE,
    YARN_GPT_OSS_DEFAULT_TRUNCATE, compute_zero_tail_partial_rope_inv_freq,
    parse_hf_per_layer_rope, parse_hf_rope, parse_hf_rope_section,
};
use serde::{Deserialize, Serialize};
pub use stack_loop::{LoopBoundary, StackLoopSpec};

use crate::{
    config::QuantConfig,
    dtype::DType,
    plan::LayerPlan,
    types::{ExpertCount, HeadCount, WindowSize},
};

/// Architecture name constants.
/// Architecture constant string for Bailing `MoE` v3 (`"bailing_moe_v3"`).
pub const ARCH_BAILING: &str = "bailing_moe_v3";
/// Architecture constant string for Llama (`"llama"`).
pub const ARCH_LLAMA: &str = "llama";
/// Architecture constant string for Mistral (`"mistral"`).
pub const ARCH_MISTRAL: &str = "mistral";
/// Architecture constant string for Qwen2 / Qwen2.5 (`"qwen2"`).
pub const ARCH_QWEN2: &str = "qwen2";
/// Architecture constant string for Qwen3 (`"qwen3"`).
pub const ARCH_QWEN3: &str = "qwen3";
/// Architecture constant string for Qwen3.5 `MoE` (`"qwen3_5_moe"`).
pub const ARCH_QWEN35_MOE: &str = "qwen3_5_moe";
/// Architecture constant string for Qwen3.6 35B (`"qwen3_6_35b"`).
pub const ARCH_QWEN36_35B: &str = "qwen3_6_35b";
/// Architecture constant string for `Qwen4` `MoE` (`"qwen4_moe"`).
pub const ARCH_QWEN4_MOE: &str = "qwen4_moe";
/// Architecture constant string for `MiniCPM5` `MoE` (`"minicpm5_moe"`).
pub const ARCH_MINICPM5_MOE: &str = "minicpm5_moe";
/// Architecture constant string for `Amazon-FMR/Ergo` (`"ergo"`).
pub const ARCH_ERGO: &str = "ergo";
/// Architecture constant string for `LiquidAI/LFM3` (`"lfm3"`).
pub const ARCH_LFM3: &str = "lfm3";
/// Architecture constant string for `black-forest-labs/flung-8b` (`"flung"`).
pub const ARCH_FLUNG: &str = "flung";
/// Architecture constant string for `sensenova/SenseNova-U1.6-8B-MoT` (`"neo_chat"`).
pub const ARCH_NEO_CHAT: &str = "neo_chat";
/// Architecture constant string for `Qwen/Qwen3-TTS-12Hz` (`"qwen3_tts"`).
pub const ARCH_QWEN3_TTS: &str = "qwen3_tts";
/// Architecture constant string for `UltravoxModel` (`"ultravox"`).
pub const ARCH_ULTRAVOX: &str = "ultravox";
/// Architecture constant string for `microsoft/Aion-1.0` (`"aion"`).
pub const ARCH_AION: &str = "aion";
/// Architecture constant string for `InfiX-ai/InfiX-V1` (`"infix"`).
pub const ARCH_INFIX: &str = "infix";
/// Architecture constant string for `Aleph-Alpha/Kolibri-1.1` (`"kolibri"`).
pub const ARCH_KOLIBRI: &str = "kolibri";
/// Architecture constant string for `allenai/OLMicro` (`"olmicro"`).
pub const ARCH_OLMICRO: &str = "olmicro";
/// Architecture constant string for variable-depth looped transformers (`"varloop"` / `Ouro` / `Huginn`).
pub const ARCH_VARLOOP: &str = "varloop";
/// Architecture constant string for Qwen3 `MoE` (`"qwen3_moe"`).
pub const ARCH_QWEN3_MOE: &str = "qwen3_moe";
/// Architecture constant string for Mixtral (`"mixtral"`).
pub const ARCH_MIXTRAL: &str = "mixtral";
/// Architecture constant string for DeepSeek-V3 (`"deepseek_v3"`).
pub const ARCH_DEEPSEEK_V3: &str = "deepseek_v3";
/// Architecture constant string for Gemma (`"gemma"`).
pub const ARCH_GEMMA: &str = "gemma";
/// Architecture constant string for Gemma2 (`"gemma2"`).
pub const ARCH_GEMMA2: &str = "gemma2";
/// Architecture constant string for Phi (`"phi"`).
pub const ARCH_PHI: &str = "phi";
/// Architecture constant string for `Nanbeige4.3` looped dense GQA (`"nanbeige"`).
pub const ARCH_NANBEIGE: &str = "nanbeige";
/// Architecture constant string for `Muse-Glimmer` (`"muse_glimmer"`).
pub const ARCH_MUSE_GLIMMER: &str = "muse_glimmer";
/// Architecture constant string for Llama-4 (`"llama4"`).
pub const ARCH_LLAMA4: &str = "llama4";
/// Architecture constant string for Nemotron-H (`"nemotron_h"`).
pub const ARCH_NEMOTRON_H: &str = "nemotron_h";
/// Architecture constant string for `Dory 2.0` (`"dory2"`).
pub const ARCH_DORY2: &str = "dory2";
/// Architecture constant string for LFM2-MoE (`"lfm2_moe"`).
pub const ARCH_LFM2_MOE: &str = "lfm2_moe";
/// Architecture constant string for GLM-4.5-MoE (`"glm4_moe"`).
pub const ARCH_GLM4_MOE: &str = "glm4_moe";

/// Strongly-typed architecture identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArchId(pub &'static str);

impl ArchId {
    /// Bailing `MoE` architecture identifier (`"bailing_moe_v3"`).
    pub const BAILING: Self = Self(ARCH_BAILING);
    /// Llama architecture identifier (`"llama"`).
    pub const LLAMA: Self = Self(ARCH_LLAMA);
    /// Llama-4 architecture identifier (`"llama4"`).
    pub const LLAMA4: Self = Self(ARCH_LLAMA4);
    /// Nemotron-H architecture identifier (`"nemotron_h"`).
    pub const NEMOTRON_H: Self = Self(ARCH_NEMOTRON_H);
    /// `Dory 2.0` architecture identifier (`"dory2"`).
    pub const DORY2: Self = Self(ARCH_DORY2);
    /// LFM2-MoE architecture identifier (`"lfm2_moe"`).
    pub const LFM2_MOE: Self = Self(ARCH_LFM2_MOE);
    /// GLM-4.5-MoE architecture identifier (`"glm4_moe"`).
    pub const GLM4_MOE: Self = Self(ARCH_GLM4_MOE);
    /// Mistral architecture identifier (`"mistral"`).
    pub const MISTRAL: Self = Self(ARCH_MISTRAL);
    /// Qwen2 / Qwen2.5 architecture identifier (`"qwen2"`).
    pub const QWEN2: Self = Self(ARCH_QWEN2);
    /// Qwen3 architecture identifier (`"qwen3"`).
    pub const QWEN3: Self = Self(ARCH_QWEN3);
    /// Qwen3.5 `MoE` architecture identifier (`"qwen3_5_moe"`).
    pub const QWEN35_MOE: Self = Self(ARCH_QWEN35_MOE);
    /// Qwen3.6 35B architecture identifier (`"qwen3_6_35b"`).
    pub const QWEN36_35B: Self = Self(ARCH_QWEN36_35B);
    /// `Qwen4` `MoE` architecture identifier (`"qwen4_moe"`).
    pub const QWEN4_MOE: Self = Self(ARCH_QWEN4_MOE);
    /// `MiniCPM5` `MoE` architecture identifier (`"minicpm5_moe"`).
    pub const MINICPM5_MOE: Self = Self(ARCH_MINICPM5_MOE);
    /// `Amazon-FMR/Ergo` architecture identifier (`"ergo"`).
    pub const ERGO: Self = Self(ARCH_ERGO);
    /// `LiquidAI/LFM3` architecture identifier (`"lfm3"`).
    pub const LFM3: Self = Self(ARCH_LFM3);
    /// `black-forest-labs/flung-8b` architecture identifier (`"flung"`).
    pub const FLUNG: Self = Self(ARCH_FLUNG);
    /// `sensenova/SenseNova-U1.6-8B-MoT` architecture identifier (`"neo_chat"`).
    pub const NEO_CHAT: Self = Self(ARCH_NEO_CHAT);
    /// `Qwen/Qwen3-TTS-12Hz` architecture identifier (`"qwen3_tts"`).
    pub const QWEN3_TTS: Self = Self(ARCH_QWEN3_TTS);
    /// `UltravoxModel` architecture identifier (`"ultravox"`).
    pub const ULTRAVOX: Self = Self(ARCH_ULTRAVOX);
    /// `microsoft/Aion-1.0` architecture identifier (`"aion"`).
    pub const AION: Self = Self(ARCH_AION);
    /// `InfiX-ai/InfiX-V1` architecture identifier (`"infix"`).
    pub const INFIX: Self = Self(ARCH_INFIX);
    /// `Aleph-Alpha/Kolibri-1.1` architecture identifier (`"kolibri"`).
    pub const KOLIBRI: Self = Self(ARCH_KOLIBRI);
    /// `allenai/OLMicro` architecture identifier (`"olmicro"`).
    pub const OLMICRO: Self = Self(ARCH_OLMICRO);
    /// Variable-depth looped transformer identifier (`"varloop"`, `Ouro` / `Huginn`).
    pub const VARLOOP: Self = Self(ARCH_VARLOOP);
    /// Qwen3 `MoE` architecture identifier (`"qwen3_moe"`).
    pub const QWEN3_MOE: Self = Self(ARCH_QWEN3_MOE);
    /// Mixtral architecture identifier (`"mixtral"`).
    pub const MIXTRAL: Self = Self(ARCH_MIXTRAL);
    /// DeepSeek-V3 / DeepSeek-V2 architecture identifier (`"deepseek_v3"`).
    pub const DEEPSEEK_V3: Self = Self(ARCH_DEEPSEEK_V3);
    /// Gemma architecture identifier (`"gemma"`).
    pub const GEMMA: Self = Self(ARCH_GEMMA);
    /// Gemma2 architecture identifier (`"gemma2"`).
    pub const GEMMA2: Self = Self(ARCH_GEMMA2);
    /// `Nanbeige4.3` looped dense GQA architecture identifier (`"nanbeige"`).
    pub const NANBEIGE: Self = Self(ARCH_NANBEIGE);
    /// `Muse-Glimmer` architecture identifier (`"muse_glimmer"`).
    pub const MUSE_GLIMMER: Self = Self(ARCH_MUSE_GLIMMER);
    /// Phi-2 / Phi-3 architecture identifier (`"phi"`).
    pub const PHI: Self = Self(ARCH_PHI);

    /// Create a new `ArchId` with a static string slice.
    #[must_use]
    pub const fn new(id: &'static str) -> Self {
        Self(id)
    }

    /// Retrieve the underlying static string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }

    /// Resolve an architecture identifier from a string slice against known canonical architectures.
    #[must_use]
    pub fn from_known_str(s: &str) -> Option<Self> {
        match s {
            ARCH_BAILING => Some(Self::BAILING),
            ARCH_LLAMA => Some(Self::LLAMA),
            ARCH_LLAMA4 => Some(Self::LLAMA4),
            ARCH_NEMOTRON_H => Some(Self::NEMOTRON_H),
            ARCH_DORY2 => Some(Self::DORY2),
            ARCH_LFM2_MOE => Some(Self::LFM2_MOE),
            ARCH_GLM4_MOE => Some(Self::GLM4_MOE),
            ARCH_MISTRAL => Some(Self::MISTRAL),
            ARCH_QWEN2 => Some(Self::QWEN2),
            ARCH_QWEN3 => Some(Self::QWEN3),
            ARCH_QWEN35_MOE => Some(Self::QWEN35_MOE),
            ARCH_QWEN36_35B => Some(Self::QWEN36_35B),
            ARCH_QWEN4_MOE => Some(Self::QWEN4_MOE),
            ARCH_MINICPM5_MOE => Some(Self::MINICPM5_MOE),
            ARCH_ERGO => Some(Self::ERGO),
            ARCH_LFM3 => Some(Self::LFM3),
            ARCH_FLUNG => Some(Self::FLUNG),
            ARCH_NEO_CHAT => Some(Self::NEO_CHAT),
            ARCH_QWEN3_TTS => Some(Self::QWEN3_TTS),
            ARCH_ULTRAVOX => Some(Self::ULTRAVOX),
            ARCH_AION => Some(Self::AION),
            ARCH_INFIX => Some(Self::INFIX),
            ARCH_KOLIBRI => Some(Self::KOLIBRI),
            ARCH_OLMICRO => Some(Self::OLMICRO),
            ARCH_VARLOOP => Some(Self::VARLOOP),
            ARCH_QWEN3_MOE => Some(Self::QWEN3_MOE),
            ARCH_MIXTRAL => Some(Self::MIXTRAL),
            ARCH_DEEPSEEK_V3 => Some(Self::DEEPSEEK_V3),
            ARCH_GEMMA => Some(Self::GEMMA),
            ARCH_GEMMA2 => Some(Self::GEMMA2),
            ARCH_PHI => Some(Self::PHI),
            ARCH_NANBEIGE => Some(Self::NANBEIGE),
            ARCH_MUSE_GLIMMER => Some(Self::MUSE_GLIMMER),
            _ => None,
        }
    }
}

impl Serialize for ArchId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.0)
    }
}

/// Maximum allowable length for an architecture identifier string to prevent allocation DOS.
pub const MAX_ARCH_ID_LEN: usize = 64;

struct ArchIdVisitor;

impl serde::de::Visitor<'_> for ArchIdVisitor {
    type Value = ArchId;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a valid architecture identifier string")
    }

    fn visit_str<E>(self, s: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if s.len() > MAX_ARCH_ID_LEN {
            return Err(E::custom(format!(
                "Architecture identifier length {} exceeds maximum allowed {}",
                s.len(),
                MAX_ARCH_ID_LEN
            )));
        }
        ArchId::from_known_str(s)
            .ok_or_else(|| E::custom(format!("Unknown or unsupported architecture: '{s}'")))
    }
}

impl<'de> Deserialize<'de> for ArchId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_str(ArchIdVisitor)
    }
}

impl fmt::Display for ArchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Global dimensions and embedding invariants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Dims {
    /// Hidden dimension size ($`d_{\text{model}}`$).
    pub hidden_size: usize,
    /// Vocabulary size ($V$).
    pub vocab_size: usize,
    /// Total number of hidden transformer layers ($N$).
    pub num_hidden_layers: usize,
    /// Maximum context length (`max_position_embeddings` from Hugging Face `config.json`).
    pub max_position_embeddings: usize,
    /// Whether input embeddings and output projection (`lm_head`) are tied.
    pub tie_word_embeddings: bool,
}

/// Index into deduplicated specification tables (`attn_cfgs`, `mlp_cfgs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(transparent)]
pub struct CfgIdx(pub u16);

impl CfgIdx {
    /// Create a new `CfgIdx`.
    #[must_use]
    pub const fn new(idx: u16) -> Self {
        Self(idx)
    }

    /// Inner numeric index as `usize`.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0 as usize
    }
}

impl From<u16> for CfgIdx {
    fn from(v: u16) -> Self {
        Self(v)
    }
}

impl From<CfgIdx> for u16 {
    fn from(v: CfgIdx) -> Self {
        v.0
    }
}

impl From<CfgIdx> for usize {
    fn from(v: CfgIdx) -> Self {
        v.get()
    }
}

impl fmt::Display for CfgIdx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Everything the runtime needs to execute a checkpoint, with every trace of
/// vendor identity already resolved. Produced once by an `Architecture`
/// adapter at load time; immutable thereafter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// Target model architecture identifier.
    pub arch: ArchId,
    /// Canonical global dimensions.
    pub dims: Dims,
    /// Execution plans for all layers in sequential order.
    pub layers: Vec<LayerPlan>,
    /// Deduplicated attention configurations referenced by `LayerPlan`.
    pub attn_cfgs: Vec<AttentionSpec>,
    /// Deduplicated MLP configurations referenced by `LayerPlan`.
    pub mlp_cfgs: Vec<MlpSpec>,
    /// Rotary positional embedding parameters.
    pub rope: RopeSpec,
    /// Layer normalization parameters.
    pub norm: NormSpec,
    /// Quantization configuration scheme.
    pub quant: QuantScheme,
    /// Weight residency policy.
    pub residency: ResidencyPolicy,
    /// Architecture quirks and non-universal operational traps.
    pub quirks: ArchQuirks,
}

/// Positional encoding mode for a [`GqaSpec`] layer (`L179.C`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GqaRopeMode {
    /// Apply rotary positional embeddings (`RoPE`) to query and key heads.
    #[default]
    Rotary,
    /// Skip rotary positional embeddings (`NoPE`, e.g. periodic full-context layers in `SmolLM3`).
    NoPositionalEncoding,
}

/// Attention configuration specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AttentionSpec {
    /// Grouped-query attention. MHA (`kv_heads == q_heads`) and MQA (`kv_heads == 1`)
    /// are degenerate cases, not separate variants.
    Gqa(GqaSpec),
    /// Multi-head Latent Attention with compressed KV cache.
    Mla(MlaSpec),
    /// Kimi Delta Attention linear recurrent attention.
    Kda(KdaSpec),
    /// `Mamba-2` State Space Duality (`SSD`) recurrent layer (`L179.C`).
    Mamba2(Mamba2Spec),
    /// `RWKV-7` generalized delta-rule WKV + token-shift recurrent layer (`L179.C`).
    Rwkv7(Rwkv7Spec),
}

/// Grouped-query attention specification (covers MHA, GQA, MQA).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GqaSpec {
    /// Number of query heads.
    pub q_heads: HeadCount,
    /// Number of key/value heads.
    pub kv_heads: HeadCount,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Whether Q, K, V projections include additive bias (e.g. Qwen2/2.5).
    pub qkv_bias: bool,
    /// Optional per-head query and key normalization (e.g. Qwen3, Gemma3).
    pub qk_norm: Option<NormKind>,
    /// Optional sliding window context size (e.g. Mistral, Gemma2/3).
    pub sliding_window: Option<WindowSize>,
    /// Optional attention score soft-capping factor (e.g. Gemma2: `30.0` or `50.0`).
    pub logit_softcap: Option<f32>,
    /// Whether query projection includes output gate (e.g. Qwen3.5-MoE).
    #[serde(default)]
    pub attn_output_gate: bool,
    /// Positional encoding mode (`Rotary` vs `NoPositionalEncoding` for `SmolLM3` `NoPE` layers).
    #[serde(default)]
    pub rope_mode: GqaRopeMode,
}

/// Multi-head Latent Attention specification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MlaSpec {
    /// Query `LoRA` down-projection rank ($`d_{c,q}`$).
    pub q_lora_rank: usize,
    /// Key/Value `LoRA` down-projection rank ($`d_{c,kv}`$).
    pub kv_lora_rank: usize,
    /// Non-rotary query/key head dimension ($`d_{h,nope}`$).
    pub qk_nope_head_dim: usize,
    /// Rotary query/key head dimension ($`d_{h,rope}`$).
    pub qk_rope_head_dim: usize,
    /// Value head dimension ($`d_{h,v}`$).
    pub v_head_dim: usize,
    /// Number of attention heads ($`n_h`$).
    pub num_heads: HeadCount,
}

/// Kimi Delta Attention linear recurrent attention specification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KdaSpec {
    /// Number of attention heads ($`n_h`$).
    pub num_heads: HeadCount,
    /// Head dimension ($`d_h`$).
    pub head_dim: usize,
    /// Depthwise causal short convolution kernel size.
    pub conv_kernel_size: usize,
    /// Total convolution / projection dimension ($`n_h \times d_h`$).
    pub conv_dim: usize,
}

/// `Mamba-2` State Space Duality (`SSD`) recurrent layer specification (`L179.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Mamba2Spec {
    /// Number of SSM heads ($H$).
    pub num_heads: HeadCount,
    /// Per-head channel dimension ($P$).
    pub head_dim: usize,
    /// SSM state expansion dimension ($N$).
    pub d_state: usize,
    /// Causal 1D depthwise convolution kernel width ($K_{\text{conv}}$).
    pub conv_kernel_size: usize,
}

/// `RWKV-7` generalized delta-rule WKV + token-shift recurrent layer specification (`L179.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rwkv7Spec {
    /// Number of WKV heads ($H$).
    pub num_heads: HeadCount,
    /// Per-head channel dimension ($D$).
    pub head_dim: usize,
}

/// MLP module specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MlpSpec {
    /// Dense MLP.
    Dense(DenseMlpSpec),
    /// Mixture of Experts MLP.
    Moe(MoeSpec),
}

/// Dense MLP specification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DenseMlpSpec {
    /// Intermediate hidden dimension.
    pub intermediate: usize,
    /// Activation function kind.
    pub act: ActKind,
}

/// Mixture of Experts MLP specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeSpec {
    /// Total number of routed experts ($`N_e`$).
    pub n_routed: ExpertCount,
    /// Number of routed experts activated per token ($K$).
    pub top_k: ExpertCount,
    /// Optional shared expert specification (e.g. Bailing, Qwen, `DeepSeek`).
    pub shared: Option<SharedExpertSpec>,
    /// Intermediate hidden dimension per routed expert.
    pub intermediate: usize,
    /// Activation function kind.
    pub act: ActKind,
    /// Expert selection and scoring routing specification.
    pub routing: RoutingSpec,
    /// Physical layout of expert weights in storage.
    pub layout: ExpertLayout,
}

/// Shared expert specification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SharedExpertSpec {
    /// Intermediate hidden dimension of the shared expert.
    pub intermediate: usize,
    /// Whether the shared expert output is gated (Trap T3: `false` for Bailing, `true` for Qwen).
    pub gated: bool,
}

/// Sigmoid group top-k routing parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SigmoidGroupTopKSpec {
    /// Number of expert groups.
    pub n_group: usize,
    /// Number of top groups selected.
    pub topk_group: usize,
    /// Whether expert bias is added to selection scores.
    pub expert_bias: bool,
    /// Scaling factor applied to normalized probabilities.
    pub scaling: f32,
    /// Whether top-k probabilities are normalized to sum to 1.
    pub norm_topk: bool,
}

/// Softmax top-k routing parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SoftmaxTopKSpec {
    /// Whether top-k probabilities are normalized.
    pub norm_topk: bool,
}

/// Flat sigmoid top-k routing parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SigmoidTopKSpec {
    /// Whether top-k probabilities are normalized.
    pub norm_topk: bool,
}

/// Expert routing and scoring specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RoutingSpec {
    /// DeepSeek-V3 / Bailing sigmoid group top-k routing (§2.4).
    SigmoidGroupTopK(Box<SigmoidGroupTopKSpec>),
    /// Softmax top-k routing (Mixtral, Qwen3-MoE).
    SoftmaxTopK(Box<SoftmaxTopKSpec>),
    /// Flat sigmoid top-k routing.
    SigmoidTopK(Box<SigmoidTopKSpec>),
}

/// Physical layout of expert weight bundles in storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertLayout {
    /// One tensor per (layer, projection), stacked along the expert axis: `[n_experts, out, in]`.
    Stacked,
    /// One tensor per (layer, expert, projection) separately.
    PerExpert,
    /// Repackaged contiguous layout: all projections for an expert stored sequentially.
    ContiguousBundle,
}

/// Normalization specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormSpec {
    /// Epsilon added for numerical stability.
    pub eps: f64,
    /// Kind of normalization applied.
    pub kind: NormKind,
}

/// Normalization variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormKind {
    /// Root Mean Square normalization (`RMSNorm`).
    RmsNorm,
    /// Layer normalization with mean centering and variance scaling.
    LayerNorm,
    /// Gemma variant of `RMSNorm` using `(1 + w)` scaling.
    GemmaRmsNorm,
}

/// Default `OpenAI` `gpt-oss` `OAI-SwiGLU` sigmoid slope (`alpha = 1.702`).
pub const GPT_OSS_SWIGLU_ALPHA: f32 = 1.702;
/// Default `OpenAI` `gpt-oss` `OAI-SwiGLU` activation clamp limit (`limit = 7.0`).
pub const GPT_OSS_SWIGLU_LIMIT: f32 = 7.0;

/// Strongly-typed gated `SwiGLU` activation variant evaluated inside MLP / `MoE` layers.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum SwigluVariant {
    /// Standard `SwiGLU`: `gate * sigmoid(gate) * up`.
    #[default]
    Standard,
    /// `GigaChat-4` clamped `SwiGLU`: `g = min(gate, limit)`, `u = clamp(up, -limit, limit)`,
    /// `out = (g * sigmoid(g)) * u` (NaN-preserving).
    Clamped {
        /// Positive upper/symmetric clamp bound (`> 0.0`).
        limit: f32,
    },
    /// `OpenAI` `gpt-oss` `OAI-SwiGLU`: `g = min(gate, limit)` (no lower clamp on `gate`),
    /// `u = clamp(up, -limit, limit)`, `out = (g * sigmoid(alpha * g)) * (u + 1.0)` (NaN-preserving).
    OaiSwiglu {
        /// Sigmoid slope multiplier (default [`GPT_OSS_SWIGLU_ALPHA`] = `1.702`).
        alpha: f32,
        /// Positive clamp bound (default [`GPT_OSS_SWIGLU_LIMIT`] = `7.0`).
        limit: f32,
    },
}

impl SwigluVariant {
    /// Default `OpenAI` `gpt-oss` `OAI-SwiGLU` activation (`alpha = 1.702, limit = 7.0`).
    #[must_use]
    pub const fn gpt_oss_default() -> Self {
        Self::OaiSwiglu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: GPT_OSS_SWIGLU_LIMIT,
        }
    }

    /// Returns `true` when this variant modifies standard `SwiGLU` (`Clamped` or `OaiSwiglu`).
    #[must_use]
    pub const fn is_custom(self) -> bool {
        !matches!(self, Self::Standard)
    }

    /// Returns the positive clamp limit when active, or `0.0` for [`Self::Standard`].
    #[must_use]
    pub const fn limit(self) -> f32 {
        match self {
            Self::Standard => 0.0,
            Self::Clamped { limit } | Self::OaiSwiglu { limit, .. } => limit,
        }
    }

    /// Returns the sigmoid slope multiplier (`1.0` for `Standard`/`Clamped`, `alpha` for `OaiSwiglu`).
    #[must_use]
    pub const fn alpha(self) -> f32 {
        match self {
            Self::Standard | Self::Clamped { .. } => 1.0,
            Self::OaiSwiglu { alpha, .. } => alpha,
        }
    }
}

/// Activation function family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActKind {
    /// Sigmoid Linear Unit ($\text{SiLU}(x) = x \cdot \sigma(x)$).
    Silu,
    /// Gaussian Error Linear Unit ($\text{GELU}$).
    Gelu,
    /// `SwiGLU` gated activation ($\text{SwiGLU}(x, g) = \text{SiLU}(g) \cdot x$).
    Swiglu,
    /// GELU with tanh approximation.
    GeluTanh,
    /// Ungated $\text{ReLU}(x)^2$ feed-forward with an up and a down projection only.
    SquaredRelu,
}

impl ActKind {
    /// Projections from the hidden to the intermediate width: gate and up, or up alone.
    #[must_use]
    pub const fn num_up_projections(self) -> usize {
        match self {
            Self::SquaredRelu => 1,
            Self::Silu | Self::Gelu | Self::Swiglu | Self::GeluTanh => 2,
        }
    }
}

/// Part of a quantised or unquantised tensor weight bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightPart {
    /// Primary weight tensor (e.g. `.weight`).
    Weight,
    /// Quantisation affine scales (e.g. `.scales`).
    Scales,
    /// Quantisation affine biases (e.g. `.biases`).
    Biases,
    /// GPTQ activation order permutation indices (e.g. `.g_idx`).
    GIdx,
}

impl WeightPart {
    /// Canonical safetensors name segment for this component.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Scales => "scales",
            Self::Biases => "biases",
            Self::GIdx => "g_idx",
        }
    }
}

/// Quantization format scheme for weights (`docs/design/llama_cpp_parity.md` §3.4, `L144.A.3`).
///
/// `QuantScheme` defines checkpoint-level quantization format metadata recorded in [`ModelSpec::quant`].
/// It unifies 1-to-1 with the canonical [`WeightScheme`](crate::policy::WeightScheme) via lossless bidirectional
/// conversions ([`From`]/[`Into`] and [`Self::to_weight_scheme`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantScheme {
    /// 4-bit affine quantization with scales and biases per group (MLX format).
    Affine4Bit {
        /// Number of weights per group.
        group_size: usize,
    },
    /// 8-bit affine quantization with scales and biases per group.
    Affine8Bit {
        /// Number of weights per group.
        group_size: usize,
    },
    /// Microscaling FP4 (`MXFP4`): 4-bit `E2M1` floats with shared 8-bit `E8M0` scale per 32 elements.
    Mxfp4,
    /// Block FP8 (`E4M3`): 8-bit `E4M3` signed floats with per-block scale.
    Fp8E4m3 {
        /// Number of weights per block.
        block_size: usize,
    },
    /// Unquantized plain tensor passthrough (bf16, f16, f32).
    Plain {
        /// Numeric data type of unquantized tensor elements.
        dtype: DType,
    },
    /// GPTQ 4-bit quantization with optional activation ordering permutation.
    Gptq4 {
        /// Group size for affine quantization.
        group_size: usize,
        /// Whether activation order permutation is enabled.
        act_order: bool,
    },
    /// AWQ 4-bit quantization.
    Awq4 {
        /// Group size for affine quantization.
        group_size: usize,
    },
    /// Hierarchical 256-weight super-block quantization (`Q4_K`, `4.50 bpw`, `144` bytes / `256` weights).
    Q4K,
    /// Non-linear 4-bit Gaussian-quantile codebook quantization (`IQ4_NL`, `4.50 bpw`, `18` bytes / `32` weights).
    Iq4Nl,
    /// Hierarchical 256-weight 6-bit super-block (`Q6_K`, `6.5625 bpw`, `210` bytes / `256` weights, `L148.A.1`).
    Q6K,
    /// Hierarchical 256-weight 5-bit super-block (`Q5_K`, `5.50 bpw`, `176` bytes / `256` weights, `L148.A.1`).
    Q5K,
    /// Hierarchical 256-weight 3-bit super-block (`Q3_K`, `3.4375 bpw`, `110` bytes / `256` weights, `L148.A.1`).
    Q3K,
    /// Hierarchical 256-weight 2-bit super-block (`Q2_K`, `2.625 bpw`, `84` bytes / `256` weights, `L148.A.1`).
    Q2K,
    /// Non-linear 4-bit codebook 256-weight super-block with 6-bit sub-scales (`IQ4_XS`, `4.25 bpw`, `136` bytes / `256` weights, `L148.A.1`).
    Iq4Xs,
}

impl From<QuantConfig> for QuantScheme {
    fn from(c: QuantConfig) -> Self {
        if c.bits == 8 {
            Self::Affine8Bit {
                group_size: c.group_size,
            }
        } else {
            Self::Affine4Bit {
                group_size: c.group_size,
            }
        }
    }
}

impl QuantScheme {
    /// Convert this `QuantScheme` to the canonical runtime [`WeightScheme`](crate::policy::WeightScheme) (`L144.A.3`).
    #[must_use]
    pub const fn to_weight_scheme(self) -> crate::policy::WeightScheme {
        crate::policy::WeightScheme::from_quant_scheme(self)
    }

    /// Slices of `WeightPart` present in each expert bundle according to scheme (`docs/design/multi_arch.md` §14.9).
    #[must_use]
    pub const fn parts(&self) -> &'static [WeightPart] {
        match self {
            Self::Affine4Bit { .. } | Self::Affine8Bit { .. } | Self::Awq4 { .. } => {
                &[WeightPart::Weight, WeightPart::Scales, WeightPart::Biases]
            }
            Self::Mxfp4 | Self::Fp8E4m3 { .. } => &[WeightPart::Weight, WeightPart::Scales],
            Self::Plain { .. }
            | Self::Q4K
            | Self::Iq4Nl
            | Self::Q6K
            | Self::Q5K
            | Self::Q3K
            | Self::Q2K
            | Self::Iq4Xs => &[WeightPart::Weight],
            Self::Gptq4 { .. } => &[
                WeightPart::Weight,
                WeightPart::Scales,
                WeightPart::Biases,
                WeightPart::GIdx,
            ],
        }
    }

    /// Exact bytes per row for bundle sizing given `in_features` (`docs/design/multi_arch.md` §14.9).
    #[must_use]
    pub const fn row_bytes(&self, in_features: usize) -> usize {
        match self {
            Self::Plain { dtype } => in_features.saturating_mul(dtype.size_bytes()),
            Self::Affine4Bit { group_size } | Self::Awq4 { group_size } => {
                let gs = if *group_size == 0 { 1 } else { *group_size };
                let groups = in_features.div_ceil(gs);
                in_features
                    .div_ceil(2)
                    .saturating_add(groups.saturating_mul(4))
            }
            Self::Affine8Bit { group_size } => {
                let gs = if *group_size == 0 { 1 } else { *group_size };
                let groups = in_features.div_ceil(gs);
                in_features
                    .div_ceil(4)
                    .saturating_mul(4)
                    .saturating_add(groups.saturating_mul(4))
            }
            Self::Mxfp4 => in_features
                .div_ceil(2)
                .saturating_add(in_features.div_ceil(32)),
            Self::Fp8E4m3 { block_size } => {
                let bs = if *block_size == 0 { 1 } else { *block_size };
                in_features
                    .div_ceil(4)
                    .saturating_mul(4)
                    .saturating_add(in_features.div_ceil(bs).saturating_mul(4))
            }
            Self::Gptq4 {
                group_size,
                act_order,
            } => {
                let gs = if *group_size == 0 { 1 } else { *group_size };
                let weights = in_features.div_ceil(2);
                let groups = in_features.div_ceil(gs);
                let scales = groups.saturating_mul(2);
                let biases = groups.saturating_mul(2);
                let g_idx = if *act_order {
                    in_features.saturating_mul(4)
                } else {
                    0
                };
                weights
                    .saturating_add(scales)
                    .saturating_add(biases)
                    .saturating_add(g_idx)
            }
            Self::Q4K => in_features.div_ceil(256).saturating_mul(144),
            Self::Iq4Nl => in_features.div_ceil(32).saturating_mul(18),
            Self::Q6K => in_features.div_ceil(256).saturating_mul(210),
            Self::Q5K => in_features.div_ceil(256).saturating_mul(176),
            Self::Q3K => in_features.div_ceil(256).saturating_mul(110),
            Self::Q2K => in_features.div_ceil(256).saturating_mul(84),
            Self::Iq4Xs => in_features.div_ceil(256).saturating_mul(136),
        }
    }

    /// Maximum bytes per row required by any single GPU buffer tensor (`w_q`, `scales`, or `biases`).
    #[must_use]
    pub const fn max_single_tensor_row_bytes(&self, in_features: usize) -> usize {
        match self {
            Self::Plain { dtype } => in_features.saturating_mul(dtype.size_bytes()),
            Self::Affine4Bit { group_size }
            | Self::Awq4 { group_size }
            | Self::Gptq4 { group_size, .. } => {
                let gs = if *group_size == 0 { 1 } else { *group_size };
                let weights = in_features.div_ceil(2);
                let scales = in_features.div_ceil(gs).saturating_mul(2);
                if weights > scales { weights } else { scales }
            }
            Self::Affine8Bit { group_size } => {
                let gs = if *group_size == 0 { 1 } else { *group_size };
                let weights = in_features.div_ceil(4).saturating_mul(4);
                let scales = in_features.div_ceil(gs).saturating_mul(2);
                if weights > scales { weights } else { scales }
            }
            Self::Mxfp4 => {
                let weights = in_features.div_ceil(2);
                let scales = in_features.div_ceil(32);
                if weights > scales { weights } else { scales }
            }
            Self::Fp8E4m3 { block_size } => {
                let bs = if *block_size == 0 { 1 } else { *block_size };
                let weights = in_features.div_ceil(4).saturating_mul(4);
                let scales = in_features.div_ceil(bs).saturating_mul(4);
                if weights > scales { weights } else { scales }
            }
            Self::Q4K
            | Self::Iq4Nl
            | Self::Q6K
            | Self::Q5K
            | Self::Q3K
            | Self::Q2K
            | Self::Iq4Xs => self.row_bytes(in_features),
        }
    }
}

/// Options configuring the expert streaming and LRU cache engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamOptions /* options */ {
    /// Number of expert bundle slots in the GPU LRU pool (default: 64).
    pub slots: usize,
    /// Number of worker threads for background IO and memcpy (default: 4).
    pub io_threads: usize,
    /// Number of tokens of lookahead prefetch (default: 1).
    pub prefetch_depth: usize,
    /// Whether to load the entire layer during prefill (default: true).
    pub prefill_whole_layer: bool,
    /// Optional limit on how many layers use whole-layer prefill.
    pub prefill_layers: Option<u32>,
    /// Sequential read touch on startup to populate OS page cache (default: true).
    pub warm_on_start: bool,
    /// Pin predicted experts in the LRU pool so they cannot be evicted (default: true).
    pub pin_predicted: bool,
    /// Opt-in flag to enable legacy history slot staging on non-consumer layers (default: false).
    pub history_slots: bool,
}

impl Default for StreamOptions /* default */ {
    fn default() -> Self {
        Self::baseline()
    }
}

impl StreamOptions /* methods */ {
    /// Baseline initial [`StreamOptions`] placeholder before [`crate::policy::plan_with_config`] sizes the pool.
    #[must_use]
    pub const fn baseline() -> Self {
        Self {
            slots: 64,
            io_threads: 4,
            prefetch_depth: 1,
            prefill_whole_layer: true,
            prefill_layers: None,
            warm_on_start: true,
            pin_predicted: true,
            history_slots: false,
        }
    }

    /// Construct [`StreamOptions`] with an explicit slot count and baseline defaults.
    #[must_use]
    pub const fn with_slots(slots: usize) -> Self {
        Self {
            slots,
            io_threads: 4,
            prefetch_depth: 1,
            prefill_whole_layer: true,
            prefill_layers: None,
            warm_on_start: true,
            pin_predicted: true,
            history_slots: false,
        }
    }

    /// Clamp slot capacity to valid bounds `[min, max]`.
    pub fn clamp_slots(&mut self, min: usize, max: usize) {
        self.slots = self.slots.clamp(min, max);
    }
}

/// Memory residency policy for model weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResidencyPolicy {
    /// All model weights remain pinned in GPU memory at load time.
    Resident,
    /// Routed experts stream on-demand through an LRU slot cache pool.
    StreamedExperts(StreamOptions),
}

mod quirks;
pub use quirks::{ArchQuirks, DEFAULT_HIDDEN_CLIP, ScalingMultipliers};
