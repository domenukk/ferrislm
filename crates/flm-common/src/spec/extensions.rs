//! Typed architecture extension specifications for late-2026 trending models (`Track L207.B`).
//!
//! Covers:
//! - Multi-stream Hyper-Connections (`Sinkhorn` `mHC` on `GLM-5.3-Flash`/`DeepSeek-V4` and
//!   low-rank 4-stream `HC` on `Qwen4-35B-A3B`)
//! - `Qwen4` per-layer n-gram embeddings (`PLE`) and sparse indexer metadata
//! - `Gemma-4-12B-it` (`gemma4_unified`) KV value sharing (`attention_k_eq_v`) and zero-`PLE` config
//! - `Amazon-FMR/Ergo` learnable post-residual scales, `moe_expert_output_rms_norm`, and fused layouts
//! - `DeepSeek-V4` grouped low-rank output projection (`o_lora_rank`) and `MQA-512` `wkv` path
//! - `LiquidAI/LFM3` causal short-conv (`conv_L_cache = 7`), sandwich norms, and zero-tail partial `RoPE`

use serde::{Deserialize, Serialize};

use super::{RopeScaling, RopeSpec};

/// Minimum stream multiplicity for active multi-stream Hyper-Connections (`>= 2`).
pub const MIN_HYPER_CONNECTION_STREAMS: usize = 2;

/// Hyper-Connection mixing family distinguishing Birkhoff-polytope Sinkhorn `mHC` from low-rank `HC`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HyperConnectionKind {
    /// Manifold-Constrained Hyper-Connections (`mHC`) using Sinkhorn-Knopp doubly-stochastic projection.
    SinkhornMhc {
        /// Number of alternating row/column Sinkhorn iterations (e.g. `20`).
        sinkhorn_iters: usize,
        /// Positive stabilizer epsilon (e.g. `1e-6`).
        eps: f64,
    },
    /// Low-rank Hyper-Connections (`Qwen4-35B-A3B`: `hc_count` streams, `hc_lowrank` bottleneck).
    LowRankHc {
        /// Bottleneck projection rank (e.g. `256`).
        lowrank: usize,
    },
}

/// Canonical multi-stream Hyper-Connection specification attached to [`super::ArchQuirks`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HyperConnectionSpec {
    /// Number of parallel residual streams (`>= 2`, e.g. `4`).
    pub num_streams: usize,
    /// Mixing projection algorithm (`SinkhornMhc` vs `LowRankHc`).
    pub kind: HyperConnectionKind,
}

impl HyperConnectionSpec {
    /// Construct a Sinkhorn `mHC` specification (`GLM-5.3-Flash`, `DeepSeek-V4`).
    #[must_use]
    pub const fn sinkhorn_mhc(num_streams: usize, sinkhorn_iters: usize, eps: f64) -> Self {
        Self {
            num_streams,
            kind: HyperConnectionKind::SinkhornMhc {
                sinkhorn_iters,
                eps,
            },
        }
    }

    /// Construct a low-rank Hyper-Connection specification (`Qwen4-35B-A3B`).
    #[must_use]
    pub const fn low_rank_hc(num_streams: usize, lowrank: usize) -> Self {
        Self {
            num_streams,
            kind: HyperConnectionKind::LowRankHc { lowrank },
        }
    }
}

/// `Qwen4` per-layer n-gram embedding (`PLE`) specification (`ple_layer_ids`, `ngram_size`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4PleSpec {
    /// Decoder layer indices receiving n-gram per-layer embeddings (e.g. `[2]`).
    pub ple_layer_ids: Vec<usize>,
    /// Maximum token n-gram length (e.g. `3`).
    pub ngram_size: usize,
    /// Number of hash heads per n-gram order (e.g. `8`).
    pub heads_per_ngram: usize,
    /// Per-layer embedding width (e.g. `2048`).
    pub ple_embed_dim: usize,
    /// Depthwise causal convolution kernel width for `PLE` mixing (e.g. `4`).
    pub ple_conv_kernel_size: usize,
}

/// `Qwen4` full-attention sparse KV indexer metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4IndexerSpec {
    /// Selected token budget per query (`indexer_budget`, e.g. `2048`).
    pub budget: usize,
    /// Key compression ratio (`indexer_compress_ratio`, e.g. `4`).
    pub compress_ratio: usize,
    /// Indexer per-head dimension (`indexer_head_dim`, e.g. `128`).
    pub head_dim: usize,
    /// Indexer KV head count (`indexer_kv_heads`, e.g. `1`).
    pub kv_heads: usize,
    /// Indexer query head count (`indexer_n_heads`, e.g. `4`).
    pub n_heads: usize,
}

/// `Gemma-4-12B-it` (`gemma4_unified` / `gemma4_unified_text`) architectural extension fields.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gemma4UnifiedSpec {
    /// When `true`, value projection reuses key projection (`V == K`) when `v_proj` is absent.
    pub attention_k_eq_v: bool,
    /// Head dimension of global full-attention layers (e.g. `512`).
    pub global_head_dim: usize,
    /// Per-layer input width (`0` when `PLE` is disabled on `gemma-4-12B-it`).
    pub hidden_size_per_layer_input: usize,
    /// Number of trailing KV-shared layers (`0` on `gemma-4-12B-it`).
    pub num_kv_shared_layers: usize,
    /// Optional final logit `tanh` soft-capping bound (e.g. `Some(30.0)`).
    pub final_logit_softcapping: Option<f32>,
}

/// `Amazon-FMR/Ergo` (`model_type: "ergo"`) architectural extension parameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ErgoExtensionSpec {
    /// Apply `RMSNorm` (`expert_output_norm.scale` / `shared_expert_output_norm.scale`) to routed & shared expert outputs.
    pub moe_expert_output_rms_norm: bool,
    /// Post-top-k routed scaling multiplier (`moe_routed_scaling_factor`, e.g. `sqrt(8)`).
    pub moe_routed_scaling_factor: f32,
    /// Whether layers carry learnable `post_attention_residual.scale` and `post_ffn_residual.scale`.
    pub post_residual_scales: bool,
    /// Whether attention stores fused `wqkv` instead of separate `q/k/v` projections.
    pub fused_qkv: bool,
    /// Whether feed-forward / MoE stores fused `up` / `up_proj` (`[2 * inter, hidden]`).
    pub fused_gate_up: bool,
}

/// `DeepSeek-V4` low-rank output projection (`o_lora_rank`) and compressed `MQA-512` `wkv` metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSeekV4AttnSpec {
    /// Low-rank output projection bottleneck width (`o_a_proj -> o_a_layernorm -> o_b_proj`).
    pub o_lora_rank: usize,
    /// Number of groups in grouped low-rank output projection (`o_groups`, e.g. `8`).
    pub o_groups: usize,
    /// When `Some(head_dim)`, the checkpoint uses compressed `MQA-512` `wkv` without `kv_lora_rank`.
    pub mqa_wkv_head_dim: Option<usize>,
}

/// Per-layer `RoPE` configuration supporting heterogeneous `full_attention` vs `sliding_attention`
/// frequencies, scaling strategies, and zero-tail partial `RoPE`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerLayerRopeEntry {
    /// Base frequency $\theta$ for this layer.
    pub theta: f64,
    /// Fraction of head dimensions rotated (`(0.0, 1.0]`).
    pub partial_rotary_factor: f64,
    /// When `true`, `inv_freq` uses full `head_dim` denominator and zeroes pairs beyond `floor(factor * head_dim) / 2`.
    pub zero_tail: bool,
    /// Context-extension scaling algorithm for this layer (`None`, `Linear`, `Yarn`, `Llama3`).
    pub scaling: RopeScaling,
}

/// Zero-tail partial `RoPE` and per-layer `rope_parameters` schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZeroTailRopeSpec {
    /// Whether rotary layers default to zero-tail partial `RoPE`.
    pub zero_tail_partial_rope: bool,
    /// Per-layer `RoPE` entries indexed by `layer_idx` (`None` entries correspond to non-rotary/conv layers).
    pub per_layer: Vec<Option<PerLayerRopeEntry>>,
}

/// Modality variant of a `LiquidAI/LFM3` checkpoint (`lfm3` / `lfm3_omni` / `lfm3_audio`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Lfm3Modality {
    /// Text-only `LFM3` causal language model (`model_type: "lfm3"`).
    #[default]
    Text,
    /// Multimodal omni `LFM3` checkpoint (`model_type: "lfm3_omni"`).
    Omni,
    /// Audio-enabled `LFM3` checkpoint (`model_type: "lfm3_audio"`).
    Audio,
}

/// `LiquidAI/LFM3` short-conv and sandwich-norm specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lfm3ConvSpec {
    /// Depthwise causal short-convolution kernel width (`conv_L_cache`, e.g. `7`, `4`, or `3`).
    pub conv_l_cache: usize,
    /// Whether decoder layers wrap attention/conv and MLP outputs with post-sublayer sandwich `RMSNorm`.
    pub use_sandwich_norm: bool,
    /// Checkpoint modality variant (`Text`, `Omni`, or `Audio`).
    pub modality: Lfm3Modality,
}

/// Sparse `indexed_attention` configuration (`Aleph-Alpha/Kolibri-1.1` / `kolibri1_1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexedAttentionSpec {
    /// Layer indices using `indexed_attention` (`index_q_proj`/`index_k_proj` top-budget key selection).
    pub indexed_layers: Vec<usize>,
    /// Maximum causal KV positions retained by sparse top-budget selection (`index_budget`).
    pub index_budget: usize,
    /// Per-head indexer projection width (`index_head_dim`).
    pub index_head_dim: usize,
    /// Number of indexer query heads (`index_n_heads`).
    pub index_n_heads: usize,
    /// Number of indexer key heads (`index_kv_heads`).
    pub index_kv_heads: usize,
    /// Cell compression ratio (`1` for token-level selection, `> 1` for compressed cells).
    pub compress_ratio: usize,
}

/// MLP activation family for `black-forest-labs/flung-8b` (`FlungModel`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FlungMlpType {
    /// Gated `SwiGLU` MLP (`mlp.0: d_model -> 2*h`, `mlp.2: h -> d_model`).
    #[default]
    Swiglu,
    /// Standard `GELU` MLP (`mlp.0: d_model -> h`, `mlp.2: h -> d_model`).
    Gelu,
}

/// Input normalization variant for `black-forest-labs/flung-8b` (`FlungModel`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FlungInputNorm {
    /// No input normalization (`"none"`).
    #[default]
    None,
    /// Parameterless `LayerNorm` (`"layernorm"`).
    LayerNorm,
    /// Learned-scale `RMSNorm` (`"rmsnorm"`).
    RmsNorm,
}

/// `black-forest-labs/flung-8b` (`model_type: "flung"`, `FlungModel`) architecture specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlungExtensionSpec {
    /// Transformer hidden dimension (`d_model`, e.g. `3584`).
    pub d_model: usize,
    /// Number of `FlungBlock` layers (`depth`, e.g. `34`).
    pub depth: usize,
    /// Attention head count (`n_heads`, e.g. `56`).
    pub n_heads: usize,
    /// Block feed-forward MLP variant (`Swiglu` vs `Gelu`).
    pub mlp_type: FlungMlpType,
    /// `SwiGLU` hidden width multiplier aligned up to a multiple of 64 (`swiglu_mult`, e.g. `8/3`).
    pub swiglu_mult: f64,
    /// `GELU` hidden width multiplier (`mlp_ratio`, e.g. `4`).
    pub mlp_ratio: usize,
    /// Continuous representation embedding width (`embed_rep_dim`, e.g. `3584`).
    pub embed_rep_dim: usize,
    /// Sphere-normalized token embedding scale (`embed_scale`, e.g. `1.2`).
    pub embed_scale: f32,
    /// Sinusoidal flow-time frequency embedding dimension (`time_embed_dim`, e.g. `256`).
    pub time_embed_dim: usize,
    /// Whether the flow-map reference time embedder & velocity head are enabled (`flow_map: true`).
    pub flow_map: bool,
    /// Whether self-conditioning projection `self_cond_proj` is enabled (`self_conditioning: true`).
    pub self_conditioning: bool,
    /// Input normalization mode applied after `self_cond_proj` (`"none"` | `"layernorm"` | `"rmsnorm"`).
    pub input_norm: FlungInputNorm,
    /// Whether block attention/MLP projections carry additive biases (`linear_bias`).
    pub linear_bias: bool,
}

/// `Qwen/Qwen3-TTS-12Hz` (`model_type: "qwen3_tts"`) talker & 15-codebook `code_predictor` metadata.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Qwen3TtsExtensionSpec {
    /// Total RVQ codebook groups (`num_code_groups`, e.g. `16`: 1 semantic + 15 acoustic).
    pub num_code_groups: usize,
    /// Talker codec vocabulary size (`talker_config.vocab_size`, e.g. `3072`).
    pub codec_vocab_size: usize,
    /// Companion text vocabulary size (`talker_config.text_vocab_size`, e.g. `151936`).
    pub text_vocab_size: usize,
    /// Companion text embedding width (`talker_config.text_hidden_size`, e.g. `2048`).
    pub text_hidden_size: usize,
    /// Number of transformer layers in `talker.code_predictor` (`code_predictor_config.num_hidden_layers`, e.g. `5`).
    pub code_predictor_layers: usize,
    /// Hidden size of `talker.code_predictor` (`1024`).
    pub code_predictor_hidden_size: usize,
    /// Feed-forward intermediate size of `talker.code_predictor` (`3072`).
    pub code_predictor_intermediate_size: usize,
    /// Query head count of `talker.code_predictor` (`16`).
    pub code_predictor_num_heads: usize,
    /// KV head count of `talker.code_predictor` (`8`).
    pub code_predictor_num_kv_heads: usize,
    /// Head dimension of `talker.code_predictor` (`128`).
    pub code_predictor_head_dim: usize,
    /// Acoustic codebook vocabulary size per head (`code_predictor_config.vocab_size`, e.g. `2048`).
    pub code_predictor_vocab_size: usize,
    /// `RoPE` base frequency of `talker.code_predictor`.
    pub code_predictor_rope_theta: f64,
    /// `RMSNorm` epsilon of `talker.code_predictor`.
    pub code_predictor_rms_norm_eps: f64,
}

/// `UltravoxModel` (`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`) audio-stacking metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UltravoxExtensionSpec {
    /// Special placeholder token ID replaced by projected audio frames (`audio_token_index`).
    pub audio_token_index: Option<u32>,
    /// Temporal audio frame stacking factor (`stack_factor`, e.g. `8`).
    pub stack_factor: usize,
}

/// Multi-pass / variable-depth looped transformer schedule metadata wired into `Model` execution
/// (`SenseNova-Loop-9B`, `Ouro`, `Huginn`, generic `varloop`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoopedModelSpec {
    /// Number of unique physical transformer layers stored in checkpoint weights.
    pub num_physical_layers: usize,
    /// Leading single-pass prelude layer count (`0..core_start`).
    pub prelude_layers: usize,
    /// Inclusive starting physical layer index of the looped recurrent core.
    pub core_start: usize,
    /// Exclusive ending physical layer index of the looped recurrent core.
    pub core_end: usize,
    /// Trailing single-pass coda layer count (`core_end..num_physical_layers`).
    pub coda_layers: usize,
    /// Default / active pass count executed through `core_start..core_end` (`T >= 1`).
    pub num_loop_steps: usize,
    /// Minimum pass budget for variable-depth early exit (`1..=max_loop_steps`).
    pub min_loop_steps: usize,
    /// Maximum pass budget for variable-depth early exit (`>= num_loop_steps`).
    pub max_loop_steps: usize,
    /// Whether early-exit gating (`varloop` / `Ouro` / `Huginn`) is enabled.
    pub is_varloop: bool,
    /// Early-exit halt epsilon (`halt when cum_halt >= 1.0 - halt_epsilon`).
    pub halt_epsilon: f32,
    /// Whether variable-depth exit accumulates halt-probability-weighted hidden states (`ACT`).
    pub accumulate_weighted_hidden: bool,
    /// Optional `mHC` Sinkhorn stream multiplicity (`streams >= 2`, e.g. `4`).
    pub mhc_streams: Option<usize>,
    /// Optional `mHC` Sinkhorn projection iterations (`iterations >= 1`).
    pub mhc_sinkhorn_iters: Option<usize>,
    /// Optional `mHC` residual pre-scale (`pre_scale`).
    pub mhc_pre_scale: Option<f32>,
}

/// `Muse-Glimmer` text-path constants without a counterpart in the generic spec.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerSpec {
    /// Epsilon of the weightless `RMSNorm` applied to every token embedding.
    pub embedding_norm_eps: f64,
    /// Epsilon of the norms applied to sub-layer outputs before the residual add.
    pub post_norm_eps: f64,
    /// Constant gain of the otherwise scaleless query norm.
    pub query_gain: f32,
    /// Bound of the final `tanh` logit cap, applied after `logit_scale`.
    pub final_logit_softcapping: f32,
}

/// Optional late-2026 architecture extensions carried inside [`super::ArchQuirks`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ArchExtensions {
    /// Multi-stream Hyper-Connection (`mHC` / low-rank `HC`) configuration.
    #[serde(default)]
    pub hyper_connection: Option<HyperConnectionSpec>,
    /// `Qwen4` per-layer n-gram embedding (`PLE`) metadata.
    #[serde(default)]
    pub qwen4_ple: Option<Qwen4PleSpec>,
    /// `Qwen4` full-attention sparse indexer metadata.
    #[serde(default)]
    pub qwen4_indexer: Option<Qwen4IndexerSpec>,
    /// `Gemma-4-12B-it` (`gemma4_unified`) extension metadata.
    #[serde(default)]
    pub gemma4_unified: Option<Gemma4UnifiedSpec>,
    /// `Amazon-FMR/Ergo` extension metadata.
    #[serde(default)]
    pub ergo: Option<ErgoExtensionSpec>,
    /// `DeepSeek-V4` low-rank output projection (`o_lora_rank`) & `wkv` metadata.
    #[serde(default)]
    pub deepseek_v4_attn: Option<DeepSeekV4AttnSpec>,
    /// Zero-tail partial `RoPE` and per-layer `rope_parameters` schedule.
    #[serde(default)]
    pub zero_tail_rope: Option<ZeroTailRopeSpec>,
    /// `LiquidAI/LFM3` short-conv (`conv_L_cache = 7`) and sandwich-norm metadata.
    #[serde(default)]
    pub lfm3: Option<Lfm3ConvSpec>,
    /// General per-layer `RopeSpec` overrides (`Aion-1.0` / heterogeneous `rope_parameters` array or map).
    #[serde(default)]
    pub layer_rope: Vec<Option<RopeSpec>>,
    /// Enables negative-eigenvalue DeltaNet-2 (`beta = 2 * sigmoid(beta_raw)`, `OLMicro`).
    #[serde(default)]
    pub linear_allow_neg_eigval: bool,
    /// Sparse `indexed_attention` configuration (`Kolibri-1.1`).
    #[serde(default)]
    pub indexed_attention: Option<IndexedAttentionSpec>,
    /// `black-forest-labs/flung-8b` `TextDiT` flow-map specification.
    #[serde(default)]
    pub flung: Option<FlungExtensionSpec>,
    /// `Qwen3-TTS-12Hz` talker + 15-codebook acoustic `code_predictor` metadata.
    #[serde(default)]
    pub qwen3_tts: Option<Qwen3TtsExtensionSpec>,
    /// `UltravoxModel` (`SOV-Omni-1-Mini`) audio-stacking metadata.
    #[serde(default)]
    pub ultravox: Option<UltravoxExtensionSpec>,
    /// End-to-end multi-pass / variable-depth `GenericLoopedSchedule` specification (`SenseNova-Loop`, `Ouro`, `Huginn`).
    #[serde(default)]
    pub looped_model: Option<LoopedModelSpec>,
    /// Weight-shared layer block executed a fixed number of times per token (`Nanbeige4.3`).
    #[serde(default)]
    pub stack_loop: Option<super::StackLoopSpec>,
    /// `Muse-Glimmer` embedding norm, sandwich-norm epsilon, query gain, and logit cap.
    #[serde(default)]
    pub muse_glimmer: Option<MuseGlimmerSpec>,
    /// Single-mixer block pattern (`Nemotron-H`, `Dory 2.0`).
    #[serde(default)]
    pub mixer_stack: Option<super::MixerStackSpec>,
}
