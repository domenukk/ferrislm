//! Named constants and key allowlists for looped transformer adapters (`Track L198.B`).
//!
//! Covers `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) and `sensenova/SenseNova-Loop-9B`
//! (`sensenova_loop`) across Hugging Face JSON and `GGUF` metadata.

use flm_common::ArchId;

/// Canonical architecture identifier for `thinkingmachines/Inkling-2-Mini` (`"inkling2_loop"`).
pub const ARCH_ID_INKLING2_LOOP: ArchId = ArchId("inkling2_loop");
/// Canonical architecture identifier for `sensenova/SenseNova-Loop-9B` (`"sensenova_loop"`).
pub const ARCH_ID_SENSENOVA_LOOP: ArchId = ArchId("sensenova_loop");

/// Canonical GGUF `general.architecture` string for `Inkling-2-Mini`.
pub const GGUF_ARCH_INKLING2_LOOP: &str = "inkling2_loop";
/// Canonical GGUF `general.architecture` string for `SenseNova-Loop-9B`.
pub const GGUF_ARCH_SENSENOVA_LOOP: &str = "sensenova_loop";

/// Primary Hugging Face `model_type` for `Inkling-2-Mini`.
pub const MODEL_TYPE_INKLING2_LOOP: &str = "inkling2_loop";
/// Nested Hugging Face text `model_type` for `Inkling-2-Mini`.
pub const MODEL_TYPE_INKLING2_LOOP_TEXT: &str = "inkling2_loop_text";
/// Nested Hugging Face vision `model_type` for `Inkling-2-Mini`.
pub const MODEL_TYPE_INKLING2_VISION: &str = "inkling2_vision";
/// Primary Hugging Face `model_type` for `SenseNova-Loop-9B`.
pub const MODEL_TYPE_SENSENOVA_LOOP: &str = "sensenova_loop";
/// Nested Hugging Face text `model_type` for `SenseNova-Loop-9B`.
pub const MODEL_TYPE_QWEN3_5_TEXT: &str = "qwen3_5_text";
/// Nested Hugging Face vision `model_type` for `SenseNova-Loop-9B`.
pub const MODEL_TYPE_QWEN3_5_VISION: &str = "qwen3_5_vision";

/// Hugging Face `architectures` entry for multimodal `Inkling-2-Mini`.
pub const ARCH_TAG_INKLING2_LOOP: &str = "Inkling2LoopForConditionalGeneration";
/// Hugging Face `architectures` entry for text-only `Inkling-2-Mini`.
pub const ARCH_TAG_INKLING2_LOOP_CAUSAL: &str = "Inkling2LoopForCausalLM";
/// Hugging Face `architectures` entry for multimodal `SenseNova-Loop-9B`.
pub const ARCH_TAG_SENSENOVA_LOOP: &str = "SenseNovaLoopForConditionalGeneration";
/// Hugging Face `architectures` entry for text-only `SenseNova-Loop-9B`.
pub const ARCH_TAG_SENSENOVA_LOOP_CAUSAL: &str = "SenseNovaLoopForCausalLM";

/// Exact `GGUF` metadata key for `general.architecture`.
pub const GGUF_KEY_GENERAL_ARCHITECTURE: &str = "general.architecture";
/// Exact `GGUF` metadata key for `general.vocab_size`.
pub const GGUF_KEY_GENERAL_VOCAB_SIZE: &str = "general.vocab_size";
/// Exact `GGUF` metadata key for tokenizer token list length fallback.
pub const GGUF_KEY_TOKENIZER_TOKENS: &str = "tokenizer.ggml.tokens";
/// Exact `GGUF` metadata key for `inkling2_loop.block_count`.
pub const GGUF_KEY_BLOCK_COUNT: &str = "inkling2_loop.block_count";
/// Exact `GGUF` metadata key for `inkling2_loop.context_length`.
pub const GGUF_KEY_CONTEXT_LENGTH: &str = "inkling2_loop.context_length";
/// Exact `GGUF` metadata key for `inkling2_loop.embedding_length`.
pub const GGUF_KEY_EMBEDDING_LENGTH: &str = "inkling2_loop.embedding_length";
/// Exact `GGUF` metadata key for `inkling2_loop.vocab_size`.
pub const GGUF_KEY_VOCAB_SIZE: &str = "inkling2_loop.vocab_size";
/// Exact `GGUF` metadata key for `inkling2_loop.feed_forward_length`.
pub const GGUF_KEY_FEED_FORWARD_LENGTH: &str = "inkling2_loop.feed_forward_length";
/// Exact `GGUF` metadata key for `inkling2_loop.expert_feed_forward_length`.
pub const GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH: &str = "inkling2_loop.expert_feed_forward_length";
/// Exact `GGUF` metadata key for `inkling2_loop.expert_count`.
pub const GGUF_KEY_EXPERT_COUNT: &str = "inkling2_loop.expert_count";
/// Exact `GGUF` metadata key for `inkling2_loop.expert_used_count`.
pub const GGUF_KEY_EXPERT_USED_COUNT: &str = "inkling2_loop.expert_used_count";
/// Exact `GGUF` metadata key for `inkling2_loop.expert_weights_scale`.
pub const GGUF_KEY_EXPERT_WEIGHTS_SCALE: &str = "inkling2_loop.expert_weights_scale";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.head_count`.
pub const GGUF_KEY_HEAD_COUNT: &str = "inkling2_loop.attention.head_count";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.head_count_kv`.
pub const GGUF_KEY_HEAD_COUNT_KV: &str = "inkling2_loop.attention.head_count_kv";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.key_length`.
pub const GGUF_KEY_KEY_LENGTH: &str = "inkling2_loop.attention.key_length";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.layer_norm_rms_epsilon`.
pub const GGUF_KEY_RMS_EPSILON: &str = "inkling2_loop.attention.layer_norm_rms_epsilon";
/// Exact `GGUF` metadata key for `inkling2_loop.loop.count`.
pub const GGUF_KEY_LOOP_COUNT: &str = "inkling2_loop.loop.count";
/// Exact `GGUF` metadata key for `inkling2_loop.loop.start`.
pub const GGUF_KEY_LOOP_START: &str = "inkling2_loop.loop.start";
/// Exact `GGUF` metadata key for `inkling2_loop.loop.end`.
pub const GGUF_KEY_LOOP_END: &str = "inkling2_loop.loop.end";
/// Exact `GGUF` metadata key for `inkling2_loop.loop.gate_rank`.
pub const GGUF_KEY_LOOP_GATE_RANK: &str = "inkling2_loop.loop.gate_rank";
/// Exact `GGUF` metadata key for `inkling2_loop.loop.varying`.
pub const GGUF_KEY_LOOP_VARYING: &str = "inkling2_loop.loop.varying";
/// Exact `GGUF` metadata key for `inkling2_loop.rope.dimension_count` (`0` = `NoPE`).
pub const GGUF_KEY_ROPE_DIMENSION_COUNT: &str = "inkling2_loop.rope.dimension_count";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.sliding_window`.
pub const GGUF_KEY_SLIDING_WINDOW: &str = "inkling2_loop.attention.sliding_window";
/// Exact `GGUF` metadata key for `inkling2_loop.shortconv.l_cache`.
pub const GGUF_KEY_SHORTCONV_L_CACHE: &str = "inkling2_loop.shortconv.l_cache";
/// Exact `GGUF` metadata key for `inkling2_loop.activation.situ_beta` (`mlp_gate_softcap`).
pub const GGUF_KEY_SITU_BETA: &str = "inkling2_loop.activation.situ_beta";
/// Exact `GGUF` metadata key for `inkling2_loop.activation.situ_linear_beta` (`mlp_up_softcap`).
pub const GGUF_KEY_SITU_LINEAR_BETA: &str = "inkling2_loop.activation.situ_linear_beta";
/// Exact `GGUF` metadata key for `inkling2_loop.attn_res.block_size`.
pub const GGUF_KEY_ATTN_RES_BLOCK_SIZE: &str = "inkling2_loop.attn_res.block_size";
/// Exact `GGUF` metadata key for `inkling2_loop.final_logit_softcapping`.
pub const GGUF_KEY_FINAL_LOGIT_SOFTCAPPING: &str = "inkling2_loop.final_logit_softcapping";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.relative_length` (`d_rel`).
pub const GGUF_KEY_RELATIVE_LENGTH: &str = "inkling2_loop.attention.relative_length";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.relative_extent` (`rel_extent`).
pub const GGUF_KEY_RELATIVE_EXTENT: &str = "inkling2_loop.attention.relative_extent";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.qk_clip`.
pub const GGUF_KEY_QK_CLIP: &str = "inkling2_loop.attention.qk_clip";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.relative_clip`.
pub const GGUF_KEY_RELATIVE_CLIP: &str = "inkling2_loop.attention.relative_clip";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.log_scale_floor`.
pub const GGUF_KEY_LOG_SCALE_FLOOR: &str = "inkling2_loop.attention.log_scale_floor";
/// Exact `GGUF` metadata key for `inkling2_loop.attention.log_scale_alpha`.
pub const GGUF_KEY_LOG_SCALE_ALPHA: &str = "inkling2_loop.attention.log_scale_alpha";

/// JSON key for nested `text_config`.
pub const KEY_TEXT_CONFIG: &str = "text_config";
/// JSON key for nested `vision_config`.
pub const KEY_VISION_CONFIG: &str = "vision_config";
/// JSON key for nested `mtp_config`.
pub const KEY_MTP_CONFIG: &str = "mtp_config";
/// JSON key for nested `quantization_config`.
pub const KEY_QUANTIZATION_CONFIG: &str = "quantization_config";
/// JSON key for nested `quantization`.
pub const KEY_QUANTIZATION: &str = "quantization";
/// JSON key for nested `loop_config` (`Inkling-2-Mini`).
pub const KEY_LOOP_CONFIG: &str = "loop_config";
/// JSON key for nested `loop_settings` (`SenseNova-Loop-9B`).
pub const KEY_LOOP_SETTINGS: &str = "loop_settings";
/// JSON key for nested `mhc` manifold hyper-connection block (`SenseNova-Loop-9B`).
pub const KEY_MHC: &str = "mhc";
/// JSON key for `model_type`.
pub const KEY_MODEL_TYPE: &str = "model_type";
/// JSON key for `architectures`.
pub const KEY_ARCHITECTURES: &str = "architectures";
/// JSON key for `dtype`.
pub const KEY_DTYPE: &str = "dtype";
/// JSON key for `torch_dtype`.
pub const KEY_TORCH_DTYPE: &str = "torch_dtype";
/// JSON key for `eos_token_id`.
pub const KEY_EOS_TOKEN_ID: &str = "eos_token_id";
/// JSON key for `bos_token_id`.
pub const KEY_BOS_TOKEN_ID: &str = "bos_token_id";
/// JSON key for `pad_token_id`.
pub const KEY_PAD_TOKEN_ID: &str = "pad_token_id";
/// JSON key for `model_max_length`.
pub const KEY_MODEL_MAX_LENGTH: &str = "model_max_length";
/// JSON key for `max_position_embeddings`.
pub const KEY_MAX_POSITION_EMBEDDINGS: &str = "max_position_embeddings";
/// JSON key for `hidden_size`.
pub const KEY_HIDDEN_SIZE: &str = "hidden_size";
/// JSON key for `num_hidden_layers`.
pub const KEY_NUM_HIDDEN_LAYERS: &str = "num_hidden_layers";
/// JSON key for `vocab_size`.
pub const KEY_VOCAB_SIZE: &str = "vocab_size";
/// JSON key for `unpadded_vocab_size`.
pub const KEY_UNPADDED_VOCAB_SIZE: &str = "unpadded_vocab_size";
/// JSON key for `tie_word_embeddings`.
pub const KEY_TIE_WORD_EMBEDDINGS: &str = "tie_word_embeddings";
/// JSON key for `num_attention_heads`.
pub const KEY_NUM_ATTENTION_HEADS: &str = "num_attention_heads";
/// JSON key for `num_key_value_heads`.
pub const KEY_NUM_KEY_VALUE_HEADS: &str = "num_key_value_heads";
/// JSON key for `head_dim`.
pub const KEY_HEAD_DIM: &str = "head_dim";
/// JSON key for `swa_head_dim`.
pub const KEY_SWA_HEAD_DIM: &str = "swa_head_dim";
/// JSON key for `swa_num_attention_heads`.
pub const KEY_SWA_NUM_ATTENTION_HEADS: &str = "swa_num_attention_heads";
/// JSON key for `swa_num_key_value_heads`.
pub const KEY_SWA_NUM_KEY_VALUE_HEADS: &str = "swa_num_key_value_heads";
/// JSON key for `sliding_window_size`.
pub const KEY_SLIDING_WINDOW_SIZE: &str = "sliding_window_size";
/// JSON key for `local_layer_ids`.
pub const KEY_LOCAL_LAYER_IDS: &str = "local_layer_ids";
/// JSON key for `d_rel`.
pub const KEY_D_REL: &str = "d_rel";
/// JSON key for `rel_extent`.
pub const KEY_REL_EXTENT: &str = "rel_extent";
/// JSON key for `q_bias`.
pub const KEY_Q_BIAS: &str = "q_bias";
/// JSON key for `o_bias`.
pub const KEY_O_BIAS: &str = "o_bias";
/// JSON key for `log_scaling_n_floor`.
pub const KEY_LOG_SCALING_N_FLOOR: &str = "log_scaling_n_floor";
/// JSON key for `log_scaling_alpha`.
pub const KEY_LOG_SCALING_ALPHA: &str = "log_scaling_alpha";
/// JSON key for `rms_norm_eps`.
pub const KEY_RMS_NORM_EPS: &str = "rms_norm_eps";
/// JSON key for `use_value_norm_no_gamma`.
pub const KEY_USE_VALUE_NORM_NO_GAMMA: &str = "use_value_norm_no_gamma";
/// JSON key for `qk_l2_clip_threshold`.
pub const KEY_QK_L2_CLIP_THRESHOLD: &str = "qk_l2_clip_threshold";
/// JSON key for `rel_l2_clip_threshold`.
pub const KEY_REL_L2_CLIP_THRESHOLD: &str = "rel_l2_clip_threshold";
/// JSON key for `final_logit_softcapping`.
pub const KEY_FINAL_LOGIT_SOFTCAPPING: &str = "final_logit_softcapping";
/// JSON key for `sconv_kernel_size`.
pub const KEY_SCONV_KERNEL_SIZE: &str = "sconv_kernel_size";
/// JSON key for `n_layers_per_attn_res_block`.
pub const KEY_N_LAYERS_PER_ATTN_RES_BLOCK: &str = "n_layers_per_attn_res_block";
/// JSON key for `attn_res_normalize_values`.
pub const KEY_ATTN_RES_NORMALIZE_VALUES: &str = "attn_res_normalize_values";
/// JSON key for optional boolean `attn_res` toggle.
pub const KEY_ATTN_RES: &str = "attn_res";
/// JSON key for `n_routed_experts`.
pub const KEY_N_ROUTED_EXPERTS: &str = "n_routed_experts";
/// JSON key for `num_experts_per_tok`.
pub const KEY_NUM_EXPERTS_PER_TOK: &str = "num_experts_per_tok";
/// JSON key for `n_shared_experts`.
pub const KEY_N_SHARED_EXPERTS: &str = "n_shared_experts";
/// JSON key for `intermediate_size`.
pub const KEY_INTERMEDIATE_SIZE: &str = "intermediate_size";
/// JSON key for `mlp_gate_softcap`.
pub const KEY_MLP_GATE_SOFTCAP: &str = "mlp_gate_softcap";
/// JSON key for `mlp_up_softcap`.
pub const KEY_MLP_UP_SOFTCAP: &str = "mlp_up_softcap";
/// JSON key for `route_scale`.
pub const KEY_ROUTE_SCALE: &str = "route_scale";
/// JSON key for `use_gate_bias`.
pub const KEY_USE_GATE_BIAS: &str = "use_gate_bias";
/// JSON key for `core_start`.
pub const KEY_CORE_START: &str = "core_start";
/// JSON key for `core_end`.
pub const KEY_CORE_END: &str = "core_end";
/// JSON key for `num_passes`.
pub const KEY_NUM_PASSES: &str = "num_passes";
/// JSON key for `gate_rank`.
pub const KEY_GATE_RANK: &str = "gate_rank";
/// JSON key for `is_varloop`.
pub const KEY_IS_VARLOOP: &str = "is_varloop";
/// JSON key for `start` in `loop_settings` / `mhc`.
pub const KEY_START: &str = "start";
/// JSON key for `end` in `loop_settings` / `mhc`.
pub const KEY_END: &str = "end";
/// JSON key for `eval_count` in `loop_settings`.
pub const KEY_EVAL_COUNT: &str = "eval_count";
/// JSON key for `counts` in `loop_settings`.
pub const KEY_COUNTS: &str = "counts";
/// JSON key for `streams` in `mhc`.
pub const KEY_STREAMS: &str = "streams";
/// JSON key for `iterations` in `mhc`.
pub const KEY_ITERATIONS: &str = "iterations";
/// JSON key for `pre_scale` in `mhc`.
pub const KEY_PRE_SCALE: &str = "pre_scale";
/// JSON key for `fixed_identity` in `mhc`.
pub const KEY_FIXED_IDENTITY: &str = "fixed_identity";
/// JSON key for `layer_types`.
pub const KEY_LAYER_TYPES: &str = "layer_types";
/// JSON key for `linear_attention` entry in `layer_types`.
pub const LAYER_TYPE_LINEAR_ATTENTION: &str = "linear_attention";
/// JSON key for `full_attention` entry in `layer_types`.
pub const LAYER_TYPE_FULL_ATTENTION: &str = "full_attention";
/// JSON key for `linear_conv_kernel_dim`.
pub const KEY_LINEAR_CONV_KERNEL_DIM: &str = "linear_conv_kernel_dim";
/// JSON key for `linear_num_key_heads`.
pub const KEY_LINEAR_NUM_KEY_HEADS: &str = "linear_num_key_heads";
/// JSON key for `linear_num_value_heads`.
pub const KEY_LINEAR_NUM_VALUE_HEADS: &str = "linear_num_value_heads";
/// JSON key for `linear_key_head_dim`.
pub const KEY_LINEAR_KEY_HEAD_DIM: &str = "linear_key_head_dim";
/// JSON key for `linear_value_head_dim`.
pub const KEY_LINEAR_VALUE_HEAD_DIM: &str = "linear_value_head_dim";
/// JSON key for `attn_output_gate`.
pub const KEY_ATTN_OUTPUT_GATE: &str = "attn_output_gate";
/// JSON key for `attention_bias`.
pub const KEY_ATTENTION_BIAS: &str = "attention_bias";
/// JSON key for `full_attention_interval`.
pub const KEY_FULL_ATTENTION_INTERVAL: &str = "full_attention_interval";

/// Minimum supported recurrent core pass count (`1`).
pub const MIN_LOOP_PASSES: usize = 1;
/// Maximum supported recurrent core pass count (`64`).
pub const MAX_LOOP_PASSES: usize = 64;
/// Minimum inter-pass gate rank (`1`).
pub const MIN_GATE_RANK: usize = 1;
/// Scalar gate rank used by `SenseNova-Loop-9B` (`loop_gate.logits`).
pub const SENSENOVA_SCALAR_GATE_RANK: usize = 1;
/// Default `RMSNorm` epsilon for `Inkling-2-Mini` and `SenseNova-Loop-9B`.
pub const DEFAULT_LOOP_RMS_NORM_EPS: f64 = 1e-6;
/// Default `log(pos)` temperature scaling floor (`8,192`).
pub const DEFAULT_LOG_SCALING_N_FLOOR: usize = 8_192;
/// Default `log(pos)` temperature scaling slope (`0.1`).
pub const DEFAULT_LOG_SCALING_ALPHA: f32 = 0.1;
/// Default causal depthwise short convolution kernel size (`4`).
pub const DEFAULT_SCONV_KERNEL_SIZE: usize = 4;
/// Default `MoE` routing score scaling multiplier (`8.0`).
pub const DEFAULT_INKLING_ROUTE_SCALE: f32 = 8.0;
/// Placeholder finite `RoPE` base frequency recorded in `ModelSpec::rope` for pure-`NoPE` specs.
pub const DEFAULT_NOPE_PLACEHOLDER_ROPE_THETA: f64 = 1.0;
/// Default `RoPE` base frequency for `SenseNova-Loop-9B`.
pub const DEFAULT_SENSENOVA_ROPE_THETA: f64 = 10_000_000.0;
/// Default `SenseNova-Loop-9B` full-attention period (`4`).
pub const DEFAULT_SENSENOVA_FULL_ATTN_INTERVAL: usize = 4;

pub(super) const FLAT_SIGMOID_N_GROUP: usize = 1;
pub(super) const FLAT_SIGMOID_TOPK_GROUP: usize = 1;
pub(super) const ATTN_CFG_LOCAL_SWA: u16 = 0;
pub(super) const ATTN_CFG_GLOBAL_NOPE: u16 = 1;
pub(super) const ATTN_CFG_ONLY_GLOBAL: u16 = 0;
pub(super) const SENSENOVA_ATTN_CFG_LINEAR: u16 = 0;
pub(super) const SENSENOVA_ATTN_CFG_FULL: u16 = 1;
pub(super) const MLP_CFG_PRIMARY: u16 = 0;
pub(super) const DEFAULT_INKLING_GGUF_HEAD_DIM: usize = 128;
pub(super) const DEFAULT_INKLING_GGUF_HEAD_COUNT: usize = 24;
pub(super) const DEFAULT_INKLING_GGUF_HEAD_COUNT_KV: usize = 8;
pub(super) const ZERO_USIZE: usize = 0;
pub(super) const ZERO_F64: f64 = 0.0;
pub(super) const ZERO_F32: f32 = 0.0;
pub(super) const UNIT_F64: f64 = 1.0;
pub(super) const UNIT_F32: f32 = 1.0;

pub(super) const ALLOWED_INKLING_TOP_KEYS: &[&str] = &[
    KEY_DTYPE,
    KEY_TORCH_DTYPE,
    KEY_ARCHITECTURES,
    KEY_MODEL_TYPE,
    KEY_EOS_TOKEN_ID,
    KEY_BOS_TOKEN_ID,
    KEY_PAD_TOKEN_ID,
    KEY_TIE_WORD_EMBEDDINGS,
    KEY_TEXT_CONFIG,
    KEY_VISION_CONFIG,
    KEY_MTP_CONFIG,
    KEY_QUANTIZATION_CONFIG,
    KEY_QUANTIZATION,
    KEY_VOCAB_SIZE,
    KEY_MAX_POSITION_EMBEDDINGS,
    KEY_MODEL_MAX_LENGTH,
];

pub(super) const ALLOWED_INKLING_TEXT_KEYS: &[&str] = &[
    KEY_ARCHITECTURES,
    KEY_MODEL_TYPE,
    KEY_MODEL_MAX_LENGTH,
    KEY_MAX_POSITION_EMBEDDINGS,
    KEY_TORCH_DTYPE,
    KEY_DTYPE,
    KEY_HIDDEN_SIZE,
    KEY_NUM_HIDDEN_LAYERS,
    KEY_VOCAB_SIZE,
    KEY_UNPADDED_VOCAB_SIZE,
    KEY_TIE_WORD_EMBEDDINGS,
    KEY_EOS_TOKEN_ID,
    KEY_BOS_TOKEN_ID,
    KEY_PAD_TOKEN_ID,
    KEY_NUM_ATTENTION_HEADS,
    KEY_NUM_KEY_VALUE_HEADS,
    KEY_HEAD_DIM,
    KEY_SWA_HEAD_DIM,
    KEY_SWA_NUM_ATTENTION_HEADS,
    KEY_SWA_NUM_KEY_VALUE_HEADS,
    KEY_SLIDING_WINDOW_SIZE,
    KEY_LOCAL_LAYER_IDS,
    KEY_D_REL,
    KEY_REL_EXTENT,
    KEY_Q_BIAS,
    KEY_O_BIAS,
    KEY_LOG_SCALING_N_FLOOR,
    KEY_LOG_SCALING_ALPHA,
    KEY_RMS_NORM_EPS,
    KEY_USE_VALUE_NORM_NO_GAMMA,
    KEY_QK_L2_CLIP_THRESHOLD,
    KEY_REL_L2_CLIP_THRESHOLD,
    KEY_FINAL_LOGIT_SOFTCAPPING,
    KEY_SCONV_KERNEL_SIZE,
    KEY_N_LAYERS_PER_ATTN_RES_BLOCK,
    KEY_ATTN_RES_NORMALIZE_VALUES,
    KEY_ATTN_RES,
    KEY_N_ROUTED_EXPERTS,
    KEY_NUM_EXPERTS_PER_TOK,
    KEY_N_SHARED_EXPERTS,
    KEY_INTERMEDIATE_SIZE,
    KEY_MLP_GATE_SOFTCAP,
    KEY_MLP_UP_SOFTCAP,
    KEY_ROUTE_SCALE,
    KEY_USE_GATE_BIAS,
    KEY_LOOP_CONFIG,
    KEY_QUANTIZATION_CONFIG,
    KEY_QUANTIZATION,
];

pub(super) const ALLOWED_INKLING_LOOP_KEYS: &[&str] = &[
    KEY_CORE_START,
    KEY_CORE_END,
    KEY_NUM_PASSES,
    KEY_GATE_RANK,
    KEY_IS_VARLOOP,
];

pub(super) const ALLOWED_INKLING_VISION_KEYS: &[&str] = &[
    KEY_MODEL_TYPE,
    "text_hidden_size",
    "temporal_patch_size",
    "native_patch_size",
    "adapter_merge_size",
    "projection_hidden_dim",
    "projector_bias",
    KEY_HIDDEN_SIZE,
    KEY_NUM_HIDDEN_LAYERS,
    KEY_NUM_ATTENTION_HEADS,
    "mlp_ratio",
    "posemb_grid_size",
    "layer_norm_eps",
];

pub(super) const ALLOWED_INKLING_MTP_KEYS: &[&str] = &[
    KEY_HIDDEN_SIZE,
    KEY_NUM_HIDDEN_LAYERS,
    KEY_NUM_ATTENTION_HEADS,
    KEY_NUM_KEY_VALUE_HEADS,
    KEY_HEAD_DIM,
    KEY_INTERMEDIATE_SIZE,
    KEY_MAX_POSITION_EMBEDDINGS,
    KEY_TORCH_DTYPE,
    KEY_DTYPE,
    KEY_Q_BIAS,
    KEY_O_BIAS,
    KEY_RMS_NORM_EPS,
    "rope_theta",
    KEY_LOCAL_LAYER_IDS,
    KEY_SLIDING_WINDOW_SIZE,
    "block_size",
    "markov_rank",
    "markov_head_type",
    "target_layer_ids",
];

pub(super) const ALLOWED_QUANT_KEYS: &[&str] =
    &["quant_method", "quant_algo", "bits", "group_size", "mode"];

pub(super) const ALLOWED_SENSENOVA_TOP_KEYS: &[&str] = &[
    KEY_ARCHITECTURES,
    "attn_implementation",
    KEY_BOS_TOKEN_ID,
    KEY_DTYPE,
    KEY_TORCH_DTYPE,
    KEY_EOS_TOKEN_ID,
    KEY_HIDDEN_SIZE,
    "image_token_id",
    KEY_LOOP_SETTINGS,
    KEY_MODEL_TYPE,
    KEY_PAD_TOKEN_ID,
    "patch_conv3d",
    KEY_TEXT_CONFIG,
    KEY_TIE_WORD_EMBEDDINGS,
    "use_cache",
    "video_token_id",
    KEY_VISION_CONFIG,
    "vision_end_token_id",
    "vision_start_token_id",
    KEY_MHC,
    "model_name",
    "auto_map",
    KEY_QUANTIZATION_CONFIG,
    KEY_QUANTIZATION,
];

pub(super) const ALLOWED_SENSENOVA_LOOP_KEYS: &[&str] =
    &[KEY_COUNTS, KEY_END, KEY_EVAL_COUNT, KEY_START];

pub(super) const ALLOWED_SENSENOVA_MHC_KEYS: &[&str] = &[
    KEY_END,
    KEY_FIXED_IDENTITY,
    KEY_ITERATIONS,
    KEY_PRE_SCALE,
    KEY_START,
    KEY_STREAMS,
];

pub(super) const ALLOWED_SENSENOVA_TEXT_KEYS: &[&str] = &[
    KEY_ATTENTION_BIAS,
    "attention_dropout",
    KEY_ATTN_OUTPUT_GATE,
    KEY_BOS_TOKEN_ID,
    KEY_DTYPE,
    KEY_TORCH_DTYPE,
    KEY_EOS_TOKEN_ID,
    KEY_FULL_ATTENTION_INTERVAL,
    KEY_HEAD_DIM,
    "hidden_act",
    KEY_HIDDEN_SIZE,
    "initializer_range",
    KEY_INTERMEDIATE_SIZE,
    KEY_LAYER_TYPES,
    KEY_LINEAR_CONV_KERNEL_DIM,
    KEY_LINEAR_KEY_HEAD_DIM,
    KEY_LINEAR_NUM_KEY_HEADS,
    KEY_LINEAR_NUM_VALUE_HEADS,
    KEY_LINEAR_VALUE_HEAD_DIM,
    "mamba_ssm_dtype",
    KEY_MAX_POSITION_EMBEDDINGS,
    "mlp_only_layers",
    KEY_MODEL_TYPE,
    "mtp_num_hidden_layers",
    "mtp_use_dedicated_embeddings",
    KEY_NUM_ATTENTION_HEADS,
    KEY_NUM_HIDDEN_LAYERS,
    KEY_NUM_KEY_VALUE_HEADS,
    KEY_PAD_TOKEN_ID,
    "partial_rotary_factor",
    KEY_RMS_NORM_EPS,
    "rope_parameters",
    KEY_TIE_WORD_EMBEDDINGS,
    "use_cache",
    KEY_VOCAB_SIZE,
];

pub(super) const ALLOWED_SENSENOVA_VISION_KEYS: &[&str] = &[
    "deepstack_visual_indexes",
    "depth",
    KEY_DTYPE,
    "hidden_act",
    KEY_HIDDEN_SIZE,
    "in_channels",
    "initializer_range",
    KEY_INTERMEDIATE_SIZE,
    KEY_MODEL_TYPE,
    "num_heads",
    "num_position_embeddings",
    "out_hidden_size",
    "patch_size",
    "spatial_merge_size",
    "temporal_patch_size",
];
