//! Bailing architecture configuration parsed from `config.json`.

mod spec_conv;

use std::{collections::HashMap, path::Path};

use flm_common::{
    ArchId, AttentionKind, CfgIdx, Error, LayerIdx, LayerPlan, MlpKind, ModelSpec, QuantConfig,
    Result, TokenId,
};
use serde::{Deserialize, Serialize};

use crate::arch::registry::ArchError;

/// Architecture identifier for Bailing models.
pub const ARCH_ID_BAILING: ArchId = ArchId::BAILING;

/// `HuggingFace` architecture class for `BailingMoeV3` text checkpoints.
pub const ARCH_TAG_BAILING_MOE_V3: &str = "BailingMoeV3ForCausalLM";
/// `HuggingFace` architecture class for `BailingMoeV3VL` multimodal checkpoints (`inclusionAI/Ling-3.2-air`, `L198.C`).
pub const ARCH_TAG_BAILING_MOE_V3_VL: &str = "BailingMoeV3VLForConditionalGeneration";
/// Legacy `ferrisLM` architecture class alias mapped to `BailingArch`.
pub const ARCH_TAG_FLM_FOR_CAUSAL_LM: &str = "FlmForCausalLM";
/// Top-level `model_type` for `BailingMoeV3VL` multimodal checkpoints (`L198.C`).
pub const MODEL_TYPE_BAILING_MOE_V3_VL: &str = "bailing_moe_v3_vl";
/// `model_type` for hybrid `KDA` + `MLA` Bailing text backbones (`L198.C`).
pub const MODEL_TYPE_BAILING_HYBRID: &str = "bailing_hybrid";

/// Field name for nested multimodal text backbone configuration (`text_config`).
pub const FIELD_TEXT_CONFIG: &str = "text_config";
/// Field name for nested multimodal vision tower configuration (`vision_config`).
pub const FIELD_VISION_CONFIG: &str = "vision_config";
/// Field name for legacy `RoPE` scaling configuration (`rope_scaling`).
pub const FIELD_ROPE_SCALING: &str = flm_common::spec::FIELD_ROPE_SCALING;
/// Field name for multimodal `MRoPE` rotary section splits (`mrope_section`).
pub const FIELD_MROPE_SECTION: &str = "mrope_section";
/// Switch for residual attention over blocks of earlier layers.
pub const FIELD_USE_ATTENTION_RESIDUAL: &str = "use_attention_residual";
/// Switch for expert layers in a reduced latent space.
pub const FIELD_USE_LATENT_MOE: &str = "use_latent_moe";
/// Switch for the power-adaptive MLP activation.
pub const FIELD_USE_POWER_ADAPTIVE_ACTIVATION: &str = "use_power_adaptive_activation";
/// Field name for `norm_query_embeds` in multimodal VL wrappers.
pub const FIELD_NORM_QUERY_EMBEDS: &str = "norm_query_embeds";
/// Field name for `hidden_act` in configuration.
pub const FIELD_HIDDEN_ACT: &str = flm_common::FIELD_HIDDEN_ACT;
/// Field name for `gated_attention_proj_granularity_type` in configuration.
pub const FIELD_GATED_ATTN_GRANULARITY: &str = "gated_attention_proj_granularity_type";
/// Field name for `expert_swiglu_limit_list` in configuration.
pub const FIELD_EXPERT_SWIGLU_LIMIT_LIST: &str = "expert_swiglu_limit_list";
/// Field name for `share_expert_swiglu_limit_list` in configuration.
pub const FIELD_SHARE_EXPERT_SWIGLU_LIMIT_LIST: &str = "share_expert_swiglu_limit_list";
/// Field name for `kda_lower_bound` in configuration.
pub const FIELD_KDA_LOWER_BOUND: &str = "kda_lower_bound";
/// Field name for `kda_safe_gate` in configuration.
pub const FIELD_KDA_SAFE_GATE: &str = "kda_safe_gate";
/// Field name for `no_kda_lora` in configuration.
pub const FIELD_NO_KDA_LORA: &str = "no_kda_lora";
/// Field name for `linear_silu` in configuration.
pub const FIELD_LINEAR_SILU: &str = "linear_silu";
/// Field name for `image_token_id` in multimodal VL wrappers.
pub const FIELD_IMAGE_TOKEN_ID: &str = "image_token_id";
/// Field name for `video_token_id` in multimodal VL wrappers.
pub const FIELD_VIDEO_TOKEN_ID: &str = "video_token_id";
/// Field name for `vision_start_token_id` in multimodal VL wrappers.
pub const FIELD_VISION_START_TOKEN_ID: &str = "vision_start_token_id";
/// Field name for `vision_end_token_id` in multimodal VL wrappers.
pub const FIELD_VISION_END_TOKEN_ID: &str = "vision_end_token_id";
/// Field name for `video_start_token_id` in multimodal VL wrappers.
pub const FIELD_VIDEO_START_TOKEN_ID: &str = "video_start_token_id";
/// Field name for `video_end_token_id` in multimodal VL wrappers.
pub const FIELD_VIDEO_END_TOKEN_ID: &str = "video_end_token_id";
/// Field name for `quantization` in configuration.
pub const FIELD_QUANTIZATION: &str = "quantization";
/// Field name for `quantization_config` in configuration.
pub const FIELD_QUANTIZATION_CONFIG: &str = "quantization_config";
/// Field name for `dtype` in configuration.
pub const FIELD_DTYPE: &str = "dtype";
/// Field name for `torch_dtype` in configuration.
pub const FIELD_TORCH_DTYPE: &str = "torch_dtype";
/// Field name for `tie_word_embeddings` in configuration.
pub const FIELD_TIE_WORD_EMBEDDINGS: &str = flm_common::FIELD_TIE_WORD_EMBEDDINGS;
/// Field name for `transformers_version` in configuration.
pub const FIELD_TRANSFORMERS_VERSION: &str = "transformers_version";
/// Field name for `auto_map` in configuration.
pub const FIELD_AUTO_MAP: &str = "auto_map";
/// Field name for `eos_token_id` in configuration.
pub const FIELD_EOS_TOKEN_ID: &str = "eos_token_id";
/// Field name for `pad_token_id` in configuration.
pub const FIELD_PAD_TOKEN_ID: &str = "pad_token_id";
/// Field name for `bos_token_id` in configuration.
pub const FIELD_BOS_TOKEN_ID: &str = "bos_token_id";
/// Supported `gated_attention_proj_granularity_type` value (`"head_wise"`).
pub const GATED_ATTN_GRANULARITY_HEAD_WISE: &str = "head_wise";
/// Supported `hidden_act` value (`"silu"`).
pub const DEFAULT_BAILING_HIDDEN_ACT: &str = "silu";
/// Default `topk_method` when omitted by newer Bailing checkpoints.
pub const DEFAULT_BAILING_TOPK_METHOD: &str = "greedy";
/// `HuggingFace` block-`FP8` quantization method string (`"fp8"`).
pub const QUANT_METHOD_FP8: &str = "fp8";
/// Alternate block-`FP8` quantization method string (`"fp8_e4m3"`).
pub const QUANT_METHOD_FP8_E4M3: &str = "fp8_e4m3";
/// Supported `FP8` tensor format string (`"e4m3"`).
pub const QUANT_FMT_E4M3: &str = "e4m3";
/// Default block size for `HuggingFace` block-`FP8` `quantization_config` (`128`).
pub const DEFAULT_FP8_BLOCK_SIZE: usize = 128;
/// Bit width for `FP8` / 8-bit quantization entries (`8`).
pub const QUANT_BITS_8: usize = 8;
/// Expected number of `MRoPE` section entries (`[temporal, height, width]`).
pub const MROPE_SECTION_LEN: usize = 3;
/// Multiplier converting rotary frequency pairs to rotary head dimensions (`2`).
pub const MROPE_PAIR_FACTOR: usize = 2;

/// Field name for `use_nGPT` in configuration.
pub const FIELD_USE_NGPT: &str = "use_nGPT";
/// Field name for `num_nextn_predict_layers` in configuration.
pub const FIELD_NUM_NEXTN_PREDICT_LAYERS: &str = "num_nextn_predict_layers";
/// Field name for `use_qkv_bias` in configuration.
pub const FIELD_USE_QKV_BIAS: &str = "use_qkv_bias";
/// Field name for `use_kda_lora` in configuration.
pub const FIELD_USE_KDA_LORA: &str = "use_kda_lora";
/// Field name for `use_mla_nope` in configuration.
pub const FIELD_USE_MLA_NOPE: &str = "use_mla_nope";
/// Field name for `mtp_use_kda` in configuration.
pub const FIELD_MTP_USE_KDA: &str = "mtp_use_kda";
/// Field name for `value_norm` in configuration.
pub const FIELD_VALUE_NORM: &str = "value_norm";
/// Field name for `num_kv_heads_for_linear_attn` in configuration.
pub const FIELD_NUM_KV_HEADS_FOR_LINEAR_ATTN: &str = "num_kv_heads_for_linear_attn";
/// Field name for `scale_router_input` in configuration.
pub const FIELD_SCALE_ROUTER_INPUT: &str = "scale_router_input";
/// String constant representation for boolean `true`.
pub const VALUE_TRUE: &str = "true";

/// Recognized top-level wrapper keys for multimodal `BailingMoeV3VLForConditionalGeneration` configs.
pub const KNOWN_VL_TOP_LEVEL_FIELDS: &[&str] = &[
    flm_common::FIELD_ARCHITECTURES,
    FIELD_AUTO_MAP,
    FIELD_BOS_TOKEN_ID,
    FIELD_DTYPE,
    FIELD_EOS_TOKEN_ID,
    FIELD_IMAGE_TOKEN_ID,
    flm_common::FIELD_MODEL_TYPE,
    FIELD_MROPE_SECTION,
    FIELD_NORM_QUERY_EMBEDS,
    FIELD_PAD_TOKEN_ID,
    FIELD_QUANTIZATION,
    FIELD_QUANTIZATION_CONFIG,
    FIELD_TEXT_CONFIG,
    FIELD_TIE_WORD_EMBEDDINGS,
    FIELD_TORCH_DTYPE,
    FIELD_TRANSFORMERS_VERSION,
    FIELD_VIDEO_END_TOKEN_ID,
    FIELD_VIDEO_START_TOKEN_ID,
    FIELD_VIDEO_TOKEN_ID,
    FIELD_VISION_CONFIG,
    FIELD_VISION_END_TOKEN_ID,
    FIELD_VISION_START_TOKEN_ID,
];

/// Returns `true` if `field_name` is recognized on a multimodal `BailingMoeV3VL` wrapper root.
#[must_use]
pub fn is_known_bailing_vl_top_level_field(field_name: &str) -> bool {
    KNOWN_VL_TOP_LEVEL_FIELDS.contains(&field_name)
}

/// Complete list of recognized `config.json` field names for Bailing models.
pub const KNOWN_FIELDS: &[&str] = &[
    "architectures",
    "attention_dropout",
    "attention_residual_block_size",
    "attn_res_split_attn_mlp",
    "auto_map",
    "dtype",
    "embedding_dropout",
    "eos_token_id",
    "expert_swiglu_limit_list",
    "first_k_dense_replace",
    "gated_attention_proj_granularity_type",
    "group_norm_size",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "kda_lower_bound",
    "kda_safe_gate",
    "kv_lora_rank",
    "latent_moe_route_on_latent",
    "latent_moe_scale_factor",
    "layer_group_size",
    "linear_silu",
    "max_position_embeddings",
    "max_window_layers",
    "model_type",
    "moe_intermediate_size",
    "moe_router_enable_expert_bias",
    "moe_shared_expert_intermediate_size",
    FIELD_MROPE_SECTION,
    "mtp_loss_scaling_factor",
    "mtp_use_kda",
    "n_group",
    "no_kda_lora",
    FIELD_NORM_QUERY_EMBEDS,
    "norm_topk_prob",
    "num_attention_heads",
    "num_experts",
    "num_experts_per_tok",
    "num_hidden_layers",
    "num_key_value_heads",
    "num_kv_heads_for_linear_attn",
    "num_nextn_predict_layers",
    "num_shared_experts",
    "output_dropout",
    "output_router_logits",
    "pad_token_id",
    "partial_rotary_factor",
    "pregate_cross_token",
    "pregate_enabled",
    "pregate_hidden",
    "pregate_inference",
    "pregate_init_router",
    "pregate_opd_ce_weight",
    "pregate_opd_strategy",
    "pregate_opd_temperature",
    "pregate_opd_topk",
    "pregate_opd_weight",
    "pregate_opd_weight_mode",
    "pregate_shallow_hidden",
    "pregate_shallow_layers",
    "pregate_shallow_loss_weight",
    "pregate_start_layer",
    "pregate_use_prev_token",
    "pregate_use_prev_topk",
    "q_lora_rank",
    "qk_head_dim",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "rms_norm_eps",
    "rope_interleave",
    "rope_parameters",
    FIELD_ROPE_SCALING,
    "rope_theta",
    "rotary_dim",
    "routed_scaling_factor",
    "router_dtype",
    "scale_router_input",
    "score_function",
    "scoring_func",
    "seq_aux",
    "share_expert_swiglu_limit_list",
    "short_conv_kernel_size",
    "tie_word_embeddings",
    "topk_group",
    "topk_method",
    "torch_dtype",
    "transformers_version",
    "up_proj_norm",
    "use_bias",
    "use_cache",
    "use_kda_lora",
    "use_mla_nope",
    "use_nGPT",
    "use_qk_norm",
    "use_qkv_bias",
    "v_head_dim",
    "value_norm",
    "vocab_size",
    "quantization",
    "quantization_config",
    "power_adaptive_m",
    FIELD_USE_ATTENTION_RESIDUAL,
    FIELD_USE_LATENT_MOE,
    FIELD_USE_POWER_ADAPTIVE_ACTIVATION,
];

/// String constant for softmax score function in configuration.
pub const SCORE_FUNCTION_SOFTMAX: &str = "softmax";

/// Returns `true` if `field_name` is recognized by the Bailing configuration parser.
#[must_use]
pub fn is_known_bailing_field(field_name: &str) -> bool {
    KNOWN_FIELDS.contains(&field_name)
}

impl BailingConfig {
    /// Returns `true` when the configuration specifies softmax global top-k routing.
    #[must_use]
    pub fn is_softmax_routing(&self) -> bool {
        self.score_function
            .eq_ignore_ascii_case(SCORE_FUNCTION_SOFTMAX)
            || self
                .scoring_func
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case(SCORE_FUNCTION_SOFTMAX))
    }
}

/// Rotary positional embedding parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeParameters {
    /// Partial rotary factor applied to head dimensions.
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    /// Base frequency theta.
    #[serde(default)]
    pub rope_theta: Option<f64>,
    /// Type of rotary embeddings.
    #[serde(default)]
    pub rope_type: Option<String>,
}

/// Strongly-typed configuration parsed directly from `config.json` for Bailing models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BailingConfig {
    /// Architecture identifier list.
    #[serde(default)]
    pub architectures: Vec<String>,
    /// Attention dropout rate.
    #[serde(default)]
    pub attention_dropout: f64,
    /// `HuggingFace` auto map mappings.
    #[serde(default)]
    pub auto_map: Option<HashMap<String, String>>,
    /// Declared data type string.
    #[serde(default)]
    pub dtype: Option<String>,
    /// Embedding dropout rate.
    #[serde(default)]
    pub embedding_dropout: f64,
    /// End of sequence token ID.
    pub eos_token_id: TokenId,
    /// `SwiGLU` activation limit list per expert, if enabled.
    #[serde(default)]
    pub expert_swiglu_limit_list: Option<Vec<f64>>,
    /// First K layers that use dense MLP instead of `MoE`.
    pub first_k_dense_replace: usize,
    /// Granularity type for gated attention projections.
    #[serde(default)]
    pub gated_attention_proj_granularity_type: Option<String>,
    /// Group normalization size.
    #[serde(default = "default_one")]
    pub group_norm_size: usize,
    /// Dimension of each attention head.
    pub head_dim: usize,
    /// Hidden layer activation function.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Weight initializer standard deviation.
    #[serde(default)]
    pub initializer_range: f64,
    /// Intermediate size of dense MLP.
    pub intermediate_size: usize,
    /// Lower bound clamp for KDA gate.
    #[serde(default = "default_kda_lower_bound")]
    pub kda_lower_bound: f64,
    /// Whether KDA uses safe gating.
    #[serde(default)]
    pub kda_safe_gate: bool,
    /// `LoRA` rank for KV projection.
    #[serde(default)]
    pub kv_lora_rank: usize,
    /// Group size for alternating MLA vs KDA layers.
    pub layer_group_size: usize,
    /// Whether linear attention uses `SiLU`.
    #[serde(default)]
    pub linear_silu: bool,
    /// Maximum context window position embeddings.
    pub max_position_embeddings: usize,
    /// Maximum window layers.
    #[serde(default)]
    pub max_window_layers: usize,
    /// Model architecture family tag (e.g. `"bailing_moe_v3"`).
    #[serde(default)]
    pub model_type: Option<String>,
    /// Intermediate size for routed experts.
    pub moe_intermediate_size: usize,
    /// Whether `MoE` router adds expert bias to selection scores.
    #[serde(default)]
    pub moe_router_enable_expert_bias: bool,
    /// Intermediate size for shared expert.
    pub moe_shared_expert_intermediate_size: usize,
    /// Multimodal rotary embedding section splits (`[temporal, height, width]`, `L198.C`).
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    /// Multi-token prediction loss scaling factor.
    #[serde(default)]
    pub mtp_loss_scaling_factor: Option<f64>,
    /// Whether multi-token prediction uses KDA attention.
    #[serde(default)]
    pub mtp_use_kda: Option<bool>,
    /// Number of routing groups.
    pub n_group: usize,
    /// Disable `LoRA` on KDA layers.
    #[serde(default)]
    pub no_kda_lora: bool,
    /// Whether multimodal query embeddings are normalized (`BailingMoeV3VL`, `L198.C`).
    #[serde(default)]
    pub norm_query_embeds: Option<bool>,
    /// Normalize top-k probabilities in routing.
    #[serde(default)]
    pub norm_topk_prob: bool,
    /// Number of attention query heads.
    pub num_attention_heads: usize,
    /// Total number of routed experts.
    pub num_experts: usize,
    /// Number of experts activated per token.
    pub num_experts_per_tok: usize,
    /// Total number of transformer hidden layers.
    pub num_hidden_layers: usize,
    /// Number of key/value heads.
    pub num_key_value_heads: usize,
    /// Number of KV heads used for linear attention.
    #[serde(default)]
    pub num_kv_heads_for_linear_attn: Option<usize>,
    /// Number of next-n prediction (MTP) layers.
    #[serde(default)]
    pub num_nextn_predict_layers: Option<usize>,
    /// Number of shared experts.
    #[serde(default = "default_one")]
    pub num_shared_experts: usize,
    /// Output dropout rate.
    #[serde(default)]
    pub output_dropout: f64,
    /// Whether router logits should be returned.
    #[serde(default)]
    pub output_router_logits: Option<bool>,
    /// Padding token ID.
    #[serde(default)]
    pub pad_token_id: Option<TokenId>,
    /// Partial rotary factor (typically 0.5).
    #[serde(default)]
    pub partial_rotary_factor: f64,
    /// Whether pregate operates across token boundaries.
    #[serde(default)]
    pub pregate_cross_token: Option<bool>,
    /// Whether routing prediction (prerouter) is enabled.
    #[serde(default)]
    pub pregate_enabled: Option<bool>,
    /// Hidden dimension for the pregate routing predictor.
    #[serde(default)]
    pub pregate_hidden: Option<usize>,
    /// Whether pregate is active during inference.
    #[serde(default)]
    pub pregate_inference: Option<bool>,
    /// Whether pregate initializes from the main router weights.
    #[serde(default)]
    pub pregate_init_router: Option<bool>,
    /// Cross-entropy loss weight for online policy distillation.
    #[serde(default)]
    pub pregate_opd_ce_weight: Option<f64>,
    /// Distillation strategy for the pregate predictor.
    #[serde(default)]
    pub pregate_opd_strategy: Option<String>,
    /// Temperature for pregate policy distillation.
    #[serde(default)]
    pub pregate_opd_temperature: Option<f64>,
    /// Top-k experts considered in pregate distillation.
    #[serde(default)]
    pub pregate_opd_topk: Option<usize>,
    /// Overall weight for pregate policy distillation loss.
    #[serde(default)]
    pub pregate_opd_weight: Option<f64>,
    /// Weighting mode for pregate distillation loss.
    #[serde(default)]
    pub pregate_opd_weight_mode: Option<String>,
    /// Hidden dimension for shallow pregate layers.
    #[serde(default)]
    pub pregate_shallow_hidden: Option<usize>,
    /// Number of shallow pregate layers.
    #[serde(default)]
    pub pregate_shallow_layers: Option<usize>,
    /// Loss weight for shallow pregate predictor.
    #[serde(default)]
    pub pregate_shallow_loss_weight: Option<f64>,
    /// Starting layer index for pregate routing.
    #[serde(default)]
    pub pregate_start_layer: Option<usize>,
    /// Whether pregate uses features from previous tokens.
    #[serde(default)]
    pub pregate_use_prev_token: Option<bool>,
    /// Whether pregate conditions on previous top-k decisions.
    #[serde(default)]
    pub pregate_use_prev_topk: Option<bool>,
    /// `LoRA` rank for query projection (`null` or omitted maps to `0`).
    #[serde(default, deserialize_with = "deserialize_null_default_usize")]
    pub q_lora_rank: usize,
    /// Query/key head dimension (derived from `qk_nope_head_dim + qk_rope_head_dim` when omitted).
    #[serde(default)]
    pub qk_head_dim: usize,
    /// Non-rotary head dimension for QK.
    #[serde(default)]
    pub qk_nope_head_dim: usize,
    /// Rotary head dimension for QK.
    #[serde(default)]
    pub qk_rope_head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f64,
    /// Whether `RoPE` frequencies are interleaved.
    #[serde(default)]
    pub rope_interleave: bool,
    /// Nested `RoPE` parameters.
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    /// Optional legacy `RoPE` scaling object (`null` is accepted as `None`, `L198.C`).
    #[serde(default, deserialize_with = "deserialize_opt_rope_scaling")]
    pub rope_scaling: Option<serde_json::Map<String, serde_json::Value>>,
    /// `RoPE` base theta.
    pub rope_theta: f64,
    /// Rotary dimension.
    pub rotary_dim: usize,
    /// Scaling factor applied to routed expert outputs.
    pub routed_scaling_factor: f64,
    /// Router calculation dtype.
    #[serde(default)]
    pub router_dtype: Option<String>,
    /// Whether router input embeddings are scaled before routing.
    #[serde(default)]
    pub scale_router_input: Option<bool>,
    /// `MoE` score function name.
    pub score_function: String,
    /// Alternate field name for score function in some checkpoints.
    #[serde(default)]
    pub scoring_func: Option<String>,
    /// Whether sequence-level auxiliary routing loss is computed.
    #[serde(default)]
    pub seq_aux: Option<bool>,
    /// `SwiGLU` activation limit for shared experts.
    #[serde(default)]
    pub share_expert_swiglu_limit_list: Option<Vec<f64>>,
    /// Short convolution kernel size for KDA.
    #[serde(default)]
    pub short_conv_kernel_size: usize,
    /// Whether input and output embeddings are tied.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Top groups selected during routing.
    pub topk_group: usize,
    /// Top-K routing method identifier.
    #[serde(default = "default_topk_method")]
    pub topk_method: String,
    /// `PyTorch` weight precision string from configuration export.
    #[serde(default)]
    pub torch_dtype: Option<String>,
    /// `HuggingFace` transformers version used during export.
    #[serde(default)]
    pub transformers_version: Option<String>,
    /// Whether to apply normalization before up projection.
    #[serde(default)]
    pub up_proj_norm: bool,
    /// Whether projections use bias.
    #[serde(default)]
    pub use_bias: bool,
    /// Whether KV cache is enabled.
    #[serde(default)]
    pub use_cache: bool,
    /// Whether `LoRA` adapter layers are enabled for KDA attention.
    #[serde(default)]
    pub use_kda_lora: Option<bool>,
    /// Whether `NoPE` (no positional encoding) projection is used in MLA.
    #[serde(default)]
    pub use_mla_nope: Option<bool>,
    /// Whether normalized GPT (nGPT) architecture features are enabled.
    #[serde(rename = "use_nGPT", default)]
    pub use_ngpt: Option<bool>,
    /// Whether query and key normalization is enabled.
    #[serde(default)]
    pub use_qk_norm: bool,
    /// Whether QKV projections include additive bias vectors.
    #[serde(default)]
    pub use_qkv_bias: Option<bool>,
    /// Value head dimension.
    pub v_head_dim: usize,
    /// Residual attention over blocks of earlier layers; only `false` is supported.
    #[serde(default)]
    pub use_attention_residual: Option<bool>,
    /// Block size of residual attention, read only if it is enabled.
    #[serde(default)]
    pub attention_residual_block_size: Option<usize>,
    /// Separate residual attention for MLPs, read only if it is enabled.
    #[serde(default)]
    pub attn_res_split_attn_mlp: Option<bool>,
    /// Expert layers in a reduced latent space; only `false` is supported.
    #[serde(default)]
    pub use_latent_moe: Option<bool>,
    /// Latent expert width divisor, read only if latent experts are enabled.
    #[serde(default)]
    pub latent_moe_scale_factor: Option<f64>,
    /// Latent expert routing, read only if latent experts are enabled.
    #[serde(default)]
    pub latent_moe_route_on_latent: Option<bool>,
    /// Power-adaptive MLP activation; only `false` is supported.
    #[serde(default)]
    pub use_power_adaptive_activation: Option<bool>,
    /// Exponent of the power-adaptive activation, read only if it is enabled.
    #[serde(default)]
    pub power_adaptive_m: Option<f64>,
    /// Whether value normalization is applied in linear attention.
    #[serde(default)]
    pub value_norm: Option<bool>,
    /// Model vocabulary size.
    pub vocab_size: usize,
    /// Quantization configuration (if present).
    #[serde(default, deserialize_with = "deserialize_opt_quant_config")]
    pub quantization: Option<QuantConfig>,
    /// Duplicate field name used in some config versions.
    #[serde(default, deserialize_with = "deserialize_opt_quant_config")]
    pub quantization_config: Option<QuantConfig>,
    /// Cached canonical `ModelSpec` when constructed from a general specification via `from_spec`.
    #[serde(skip)]
    pub cached_spec: Option<ModelSpec>,
}

const fn default_one() -> usize {
    1
}

fn default_hidden_act() -> String {
    DEFAULT_BAILING_HIDDEN_ACT.to_owned()
}

fn default_topk_method() -> String {
    DEFAULT_BAILING_TOPK_METHOD.to_owned()
}

fn deserialize_null_default_usize<'de, D>(deserializer: D) -> std::result::Result<usize, D::Error>
where
    D: serde::Deserializer<'de>,
{
    if let Some(value) = Option::<usize>::deserialize(deserializer)? {
        Ok(value)
    } else {
        Ok(0)
    }
}

fn deserialize_opt_rope_scaling<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<serde_json::Map<String, serde_json::Value>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Option::<serde_json::Value>::deserialize(deserializer)? {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Object(map)) => Ok(Some(map)),
        Some(other) => Err(serde::de::Error::custom(format!(
            "'{FIELD_ROPE_SCALING}' must be an object or null, got {other}"
        ))),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HfFp8QuantConfigWire {
    quant_method: String,
    #[serde(default)]
    fmt: Option<String>,
    #[serde(default)]
    activation_scheme: Option<String>,
    #[serde(default)]
    weight_block_size: Option<[usize; 2]>,
    #[serde(default)]
    scale_fmt: Option<String>,
    #[serde(default)]
    modules_to_not_convert: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawQuantConfigWire {
    Native(QuantConfig),
    HfBlockFp8(HfFp8QuantConfigWire),
}

fn deserialize_opt_quant_config<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<QuantConfig>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let Some(raw) = Option::<RawQuantConfigWire>::deserialize(deserializer)? else {
        return Ok(None);
    };
    match raw {
        RawQuantConfigWire::Native(q) => Ok(Some(q)),
        RawQuantConfigWire::HfBlockFp8(fp8) => {
            if !fp8.quant_method.eq_ignore_ascii_case(QUANT_METHOD_FP8)
                && !fp8.quant_method.eq_ignore_ascii_case(QUANT_METHOD_FP8_E4M3)
            {
                return Err(serde::de::Error::custom(format!(
                    "Unsupported Bailing quant_method '{}'",
                    fp8.quant_method
                )));
            }
            if let Some(ref fmt) = fp8.fmt
                && !fmt.eq_ignore_ascii_case(QUANT_FMT_E4M3)
            {
                return Err(serde::de::Error::custom(format!(
                    "Unsupported Bailing FP8 format '{fmt}' (expected '{QUANT_FMT_E4M3}')"
                )));
            }
            let block_size = match fp8.weight_block_size {
                Some([rows, cols]) if rows > 0 && rows == cols => rows,
                Some([rows, cols]) => {
                    return Err(serde::de::Error::custom(format!(
                        "Unsupported non-square or zero weight_block_size [{rows}, {cols}]"
                    )));
                }
                None => DEFAULT_FP8_BLOCK_SIZE,
            };
            tracing::trace!(
                activation_scheme = fp8.activation_scheme.as_deref(),
                scale_fmt = fp8.scale_fmt.as_deref(),
                unconverted_modules = fp8.modules_to_not_convert.as_ref().map_or(0, Vec::len),
                block_size,
                "parsed HuggingFace block-FP8 quantization_config"
            );
            Ok(Some(QuantConfig {
                group_size: block_size,
                bits: QUANT_BITS_8,
                mode: fp8.quant_method,
            }))
        }
    }
}

pub(super) const fn default_kda_lower_bound() -> f64 {
    -5.0
}

pub(super) const DEFAULT_CONV_KERNEL_SIZE: usize = 4;
pub(super) const DEFAULT_RESIDENCY_SLOTS: usize = 64;
pub(super) const DEFAULT_HIDDEN_CLIP: f32 = 1000.0;
pub(super) const DEFAULT_QUANT_GROUP_SIZE: usize = 64;

type BoolFeatureCheck = (&'static str, fn(&BailingConfig) -> Option<bool>);
type UsizeFeatureCheck = (&'static str, fn(&BailingConfig) -> Option<usize>);

const BOOL_FEATURE_CHECKS: &[BoolFeatureCheck] = &[
    (FIELD_USE_NGPT, |c| c.use_ngpt),
    (FIELD_USE_QKV_BIAS, |c| c.use_qkv_bias),
    (FIELD_USE_KDA_LORA, |c| c.use_kda_lora),
    (FIELD_USE_MLA_NOPE, |c| c.use_mla_nope),
    (FIELD_MTP_USE_KDA, |c| c.mtp_use_kda),
    (FIELD_VALUE_NORM, |c| c.value_norm),
    (FIELD_SCALE_ROUTER_INPUT, |c| c.scale_router_input),
    (FIELD_NORM_QUERY_EMBEDS, |c| c.norm_query_embeds),
    (FIELD_USE_ATTENTION_RESIDUAL, |c| c.use_attention_residual),
    (FIELD_USE_LATENT_MOE, |c| c.use_latent_moe),
    (FIELD_USE_POWER_ADAPTIVE_ACTIVATION, |c| {
        c.use_power_adaptive_activation
    }),
];

const USIZE_FEATURE_CHECKS: &[UsizeFeatureCheck] = &[
    (FIELD_NUM_NEXTN_PREDICT_LAYERS, |c| {
        c.num_nextn_predict_layers.filter(|&n| n > 1)
    }),
    (FIELD_NUM_KV_HEADS_FOR_LINEAR_ATTN, |c| {
        c.num_kv_heads_for_linear_attn
    }),
];

fn validate_swiglu_limit_list(
    field: &str,
    limits: Option<&[f64]>,
    num_hidden_layers: usize,
) -> std::result::Result<(), ArchError> {
    let Some(list) = limits else {
        return Ok(());
    };
    if list.len() != num_hidden_layers {
        return Err(ArchError::ParseError {
            arch: ARCH_ID_BAILING,
            err: format!(
                "Field '{field}' length ({}) must equal num_hidden_layers ({num_hidden_layers})",
                list.len()
            ),
        });
    }
    if let Some(&bad) = list.iter().find(|v| !v.is_finite() || **v < 0.0) {
        return Err(ArchError::ParseError {
            arch: ARCH_ID_BAILING,
            err: format!("Field '{field}' entries must be finite and >= 0.0, got {bad}"),
        });
    }
    Ok(())
}

impl BailingConfig {
    /// Validates that this configuration contains only supported architectural features.
    ///
    /// # Errors
    /// Returns `ArchError::UnsupportedFeature` or `ArchError::ParseError` if any unsupported or
    /// malformed feature is requested.
    pub fn validate_supported(&self) -> std::result::Result<(), ArchError> {
        for &(feature, check) in BOOL_FEATURE_CHECKS {
            if check(self) == Some(true) {
                return Err(ArchError::UnsupportedFeature {
                    arch: ARCH_ID_BAILING,
                    feature: (*feature).to_owned(),
                    value: VALUE_TRUE.to_owned(),
                });
            }
        }
        for &(feature, check) in USIZE_FEATURE_CHECKS {
            if let Some(n) = check(self).filter(|&n| n > 0) {
                return Err(ArchError::UnsupportedFeature {
                    arch: ARCH_ID_BAILING,
                    feature: (*feature).to_owned(),
                    value: n.to_string(),
                });
            }
        }
        if !self
            .hidden_act
            .eq_ignore_ascii_case(DEFAULT_BAILING_HIDDEN_ACT)
        {
            return Err(ArchError::UnsupportedFeature {
                arch: ARCH_ID_BAILING,
                feature: FIELD_HIDDEN_ACT.to_owned(),
                value: self.hidden_act.clone(),
            });
        }
        if !self.kda_lower_bound.is_finite() {
            return Err(ArchError::ParseError {
                arch: ARCH_ID_BAILING,
                err: format!(
                    "Field '{FIELD_KDA_LOWER_BOUND}' must be finite, got {}",
                    self.kda_lower_bound
                ),
            });
        }
        if let Some(ref granularity) = self.gated_attention_proj_granularity_type
            && !granularity.eq_ignore_ascii_case(GATED_ATTN_GRANULARITY_HEAD_WISE)
        {
            return Err(ArchError::UnsupportedFeature {
                arch: ARCH_ID_BAILING,
                feature: FIELD_GATED_ATTN_GRANULARITY.to_owned(),
                value: granularity.clone(),
            });
        }
        validate_swiglu_limit_list(
            FIELD_EXPERT_SWIGLU_LIMIT_LIST,
            self.expert_swiglu_limit_list.as_deref(),
            self.num_hidden_layers,
        )?;
        validate_swiglu_limit_list(
            FIELD_SHARE_EXPERT_SWIGLU_LIMIT_LIST,
            self.share_expert_swiglu_limit_list.as_deref(),
            self.num_hidden_layers,
        )?;
        if let Some(ref sections) = self.mrope_section {
            if sections.len() != MROPE_SECTION_LEN || sections.contains(&0) {
                return Err(ArchError::ParseError {
                    arch: ARCH_ID_BAILING,
                    err: format!(
                        "Field '{FIELD_MROPE_SECTION}' must contain {MROPE_SECTION_LEN} positive integers, got {sections:?}"
                    ),
                });
            }
            let pair_sum = sections
                .iter()
                .copied()
                .try_fold(0usize, usize::checked_add)
                .and_then(|sum| sum.checked_mul(MROPE_PAIR_FACTOR))
                .ok_or_else(|| ArchError::ParseError {
                    arch: ARCH_ID_BAILING,
                    err: format!("Field '{FIELD_MROPE_SECTION}' sum overflows usize"),
                })?;
            if self.rotary_dim > 0 && pair_sum != self.rotary_dim {
                return Err(ArchError::ParseError {
                    arch: ARCH_ID_BAILING,
                    err: format!(
                        "Field '{FIELD_MROPE_SECTION}' rotary span ({pair_sum}) must equal rotary_dim ({})",
                        self.rotary_dim
                    ),
                });
            }
        }
        let summed_qk = self.qk_nope_head_dim.saturating_add(self.qk_rope_head_dim);
        if self.qk_head_dim == 0 && summed_qk == 0 {
            return Err(ArchError::ParseError {
                arch: ARCH_ID_BAILING,
                err: "Field 'qk_head_dim' (or 'qk_nope_head_dim' + 'qk_rope_head_dim') must be > 0"
                    .to_owned(),
            });
        }
        if self.qk_head_dim > 0 && self.qk_nope_head_dim > 0 && self.qk_head_dim != summed_qk {
            return Err(ArchError::ParseError {
                arch: ARCH_ID_BAILING,
                err: format!(
                    "Field 'qk_head_dim' ({}) must equal qk_nope_head_dim + qk_rope_head_dim ({summed_qk})",
                    self.qk_head_dim
                ),
            });
        }
        if let Some(ref scaling_map) = self.rope_scaling {
            if self.rope_parameters.is_some() {
                return Err(ArchError::ParseError {
                    arch: ARCH_ID_BAILING,
                    err: format!(
                        "Config defines both '{}' and '{FIELD_ROPE_SCALING}'",
                        flm_common::spec::FIELD_ROPE_PARAMETERS
                    ),
                });
            }
            if let Err(err) = flm_common::RopeScaling::from_hf_parameters(
                scaling_map,
                self.max_position_embeddings,
            ) {
                return Err(ArchError::UnsupportedFeature {
                    arch: ARCH_ID_BAILING,
                    feature: FIELD_ROPE_SCALING.to_owned(),
                    value: err.to_string(),
                });
            }
        }
        if self.max_position_embeddings == 0 {
            return Err(ArchError::ParseError {
                arch: ARCH_ID_BAILING,
                err: "Field 'max_position_embeddings' must be > 0".to_owned(),
            });
        }
        Ok(())
    }

    /// Load model config from a JSON string.
    ///
    /// Resolves Bailing configs directly and dynamically resolves any other supported
    /// Hugging Face architecture (`Qwen2`, `Qwen3`, `Qwen3.5-MoE`, `Llama`, `Mistral`,
    /// `Gemma`, `DeepSeek`, `Mixtral`) via [`crate::arch::ArchRegistry::resolve`].
    ///
    /// # Errors
    /// Returns `Error::Json` or `Error::Config` if parsing or validation fails.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_str(json).map_err(Error::Json)?;
        match serde_json::from_value::<Self>(value.clone()) {
            Ok(cfg) => {
                cfg.validate_supported()
                    .map_err(|e| Error::Config(e.to_string()))?;
                return Ok(cfg);
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "config is not a direct BailingConfig; resolving via ArchRegistry"
                );
            }
        }
        let arch = crate::arch::ArchRegistry::resolve(None, &value)
            .map_err(|e| Error::Config(e.to_string()))?;
        let spec = arch
            .spec(&value)
            .map_err(|e| Error::Config(e.to_string()))?;
        Ok(Self::from_spec(&spec))
    }

    /// Load model config from a byte slice.
    ///
    /// # Errors
    /// Returns `Error::Json` or `Error::Config` if parsing or validation fails.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let json = std::str::from_utf8(bytes)
            .map_err(|e| Error::Config(format!("Invalid UTF-8 in config.json: {e}")))?;
        Self::from_json_str(json)
    }

    /// Load model config from a JSON file.
    ///
    /// # Errors
    /// Returns `Error::Io` on read failure or `Error::Json`/`Error::Config` on parse failure.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_json_str(&content)
    }

    /// Returns `true` if the layer at `layer_idx` uses MLA (Multi-head Latent Attention).
    ///
    /// By contract: `(layer_idx + 1).is_multiple_of(layer_group_size)`.
    #[must_use]
    pub const fn is_mla_layer(&self, layer_idx: usize) -> bool {
        if self.layer_group_size == 0 {
            false
        } else {
            (layer_idx + 1).is_multiple_of(self.layer_group_size)
        }
    }

    /// Returns `true` if the layer at `layer_idx` uses `MoE` (Mixture of Experts).
    ///
    /// By contract: `layer_idx >= first_k_dense_replace`.
    #[must_use]
    pub const fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.num_experts > 0 && layer_idx >= self.first_k_dense_replace
    }

    /// Derives the execution plan for a specific layer.
    #[must_use]
    pub fn layer_plan(&self, layer_idx: impl Into<LayerIdx>) -> LayerPlan {
        let idx = layer_idx.into();
        if let Some(spec) = &self.cached_spec
            && let Some(plan) = spec.layers.get(idx.0)
        {
            return *plan;
        }
        let (attention, attn_cfg) = if self.is_mla_layer(idx.0) {
            let cfg = u16::from(!self.is_mla_layer(0));
            (AttentionKind::Mla, CfgIdx::new(cfg))
        } else {
            let cfg = u16::from(self.is_mla_layer(0));
            (AttentionKind::Kda, CfgIdx::new(cfg))
        };
        let (mlp, mlp_cfg) = if self.is_moe_layer(idx.0) {
            let cfg = u16::from(!self.is_moe_layer(0));
            (MlpKind::Moe, CfgIdx::new(cfg))
        } else {
            let cfg = u16::from(self.is_moe_layer(0));
            (MlpKind::Dense, CfgIdx::new(cfg))
        };
        LayerPlan {
            layer_idx: idx,
            attention,
            attn_cfg,
            mlp,
            mlp_cfg,
        }
    }

    /// Derives the execution plans for all `num_hidden_layers` in the model.
    #[must_use]
    pub fn layer_plans(&self) -> Vec<LayerPlan> {
        if let Some(spec) = &self.cached_spec
            && spec.layers.len() == self.num_hidden_layers
        {
            return spec.layers.clone();
        }
        (0..self.num_hidden_layers)
            .map(|i| self.layer_plan(LayerIdx::new(i)))
            .collect()
    }

    /// Returns the active quantization configuration.
    #[must_use]
    pub fn quant_config(&self) -> Option<&QuantConfig> {
        self.quantization
            .as_ref()
            .or(self.quantization_config.as_ref())
    }
}
