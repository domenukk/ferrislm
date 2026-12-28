//! Tensor name constants and prefixes used by model loaders.

pub(crate) const SUFFIX_WEIGHT: &str = ".weight";
pub(crate) const SUFFIX_SCALES: &str = ".scales";
pub(crate) const SUFFIX_BIASES: &str = ".biases";
pub(crate) const SUFFIX_WEIGHT_SCALE_INV: &str = ".weight_scale_inv";
pub(crate) const SUFFIX_WEIGHT_SCALE: &str = ".weight_scale";
pub(crate) const DEFAULT_FP8_BLOCK_SIZE_2D: usize = 128;
pub(crate) const SUFFIX_INPUT_LAYERNORM: &str = ".input_layernorm.weight";
pub(crate) const SUFFIX_POST_ATTENTION_LAYERNORM: &str = ".post_attention_layernorm.weight";
pub(crate) const SUFFIX_Q_CONV: &str = "q_conv1d.weight";
pub(crate) const SUFFIX_K_CONV: &str = "k_conv1d.weight";
pub(crate) const SUFFIX_V_CONV: &str = "v_conv1d.weight";
pub(crate) const SUFFIX_A_LOG: &str = "A_log";
pub(crate) const SUFFIX_DT_BIAS: &str = "dt_bias";
pub(crate) const SUFFIX_O_NORM: &str = "o_norm.weight";
pub(crate) const SUFFIX_QA_NORM: &str = "q_a_layernorm.weight";
pub(crate) const SUFFIX_KVA_NORM: &str = "kv_a_layernorm.weight";
pub(crate) const SUFFIX_GATE_WEIGHT: &str = "gate.weight";
pub(crate) const SUFFIX_MLP_GATE_WEIGHT: &str = "mlp.gate.weight";
pub(crate) const SUFFIX_EXPERT_BIAS: &str = "gate.expert_bias";

pub(crate) const TENSOR_WORD_EMBEDDINGS: &str = "model.word_embeddings";
pub(crate) const TENSOR_EMBED_TOKENS: &str = "model.embed_tokens";
pub(crate) const TENSOR_EMBED_TOKENS_WEIGHT: &str = "model.embed_tokens.weight";
pub(crate) const TENSOR_BARE_EMBED_TOKENS: &str = "embed_tokens";
pub(crate) const TENSOR_BARE_EMBED_TOKENS_WEIGHT: &str = "embed_tokens.weight";
pub(crate) const TENSOR_LANGUAGE_MODEL_EMBED_TOKENS: &str = "language_model.model.embed_tokens";
pub(crate) const TENSOR_MODEL_LANGUAGE_MODEL_EMBED_TOKENS: &str =
    "model.language_model.embed_tokens";
pub(crate) const TENSOR_MODEL_LANGUAGE_MODEL_EMBED_TOKENS_WEIGHT: &str =
    "model.language_model.embed_tokens.weight";
pub(crate) const TENSOR_NORM_WEIGHT: &str = "model.norm.weight";
pub(crate) const TENSOR_BARE_NORM_WEIGHT: &str = "norm.weight";
pub(crate) const TENSOR_LANGUAGE_MODEL_NORM_WEIGHT: &str = "language_model.model.norm.weight";
pub(crate) const TENSOR_MODEL_LANGUAGE_MODEL_NORM_WEIGHT: &str = "model.language_model.norm.weight";
pub(crate) const TENSOR_LM_HEAD: &str = "lm_head";
pub(crate) const TENSOR_LM_HEAD_WEIGHT: &str = "lm_head.weight";
pub(crate) const TENSOR_LANGUAGE_MODEL_LM_HEAD: &str = "language_model.lm_head";
pub(crate) const TENSOR_LANGUAGE_MODEL_LM_HEAD_WEIGHT: &str = "language_model.lm_head.weight";
pub(crate) const PREFIX_LANGUAGE_MODEL: &str = "language_model.";
pub(crate) const TENSOR_LM_HEAD_PREFIX: &str = "lm_head.";
pub(crate) const TENSOR_EMBED_TOKENS_PREFIX: &str = "model.embed_tokens.";
pub(crate) const TENSOR_LM_EMBED_TOKENS_PREFIX: &str = "language_model.model.embed_tokens.";

pub(crate) const CONFIG_JSON_FILE: &str = "config.json";
pub(crate) const MODEL_SAFETENSORS_FILE: &str = "model.safetensors";

pub(crate) const PREFIX_LAYERS: &str = "model.layers.";
pub(crate) const PREFIX_LANGUAGE_MODEL_LAYERS: &str = "language_model.model.layers.";
pub(crate) const PREFIX_MODEL_LANGUAGE_MODEL_LAYERS: &str = "model.language_model.layers.";
pub(crate) const PREFIX_BARE_LAYERS: &str = "layers.";
pub(crate) const PREFIX_ATTN: &str = ".attention.";
pub(crate) const PREFIX_SELF_ATTN: &str = ".self_attn.";
pub(crate) const PREFIX_MLP: &str = ".mlp.";
pub(crate) const PREFIX_SHARED_EXPERTS: &str = ".mlp.shared_experts.";
pub(crate) const PREFIX_SHARED_EXPERT: &str = ".mlp.shared_expert.";
pub(crate) const SUFFIX_BLOCK_SPARSE_MOE_GATE_WEIGHT: &str = ".block_sparse_moe.gate.weight";
pub(crate) const SUFFIX_BLOCK_SPARSE_MOE_GATE: &str = ".block_sparse_moe.gate";
pub(crate) const TENSOR_SHARED_EXPERT_GATE: &str = "shared_expert_gate";

pub(crate) const MAX_EXPANDED_HOST_COPY_WORDS: usize = 512 * 1024;
pub(crate) const ROUTER_8BIT_GROUP_SIZE: usize = 64;
pub(crate) const U32_BYTES: usize = 4;

pub(crate) const PROJ_Q: &str = "q_proj";
pub(crate) const PROJ_K: &str = "k_proj";
pub(crate) const PROJ_V: &str = "v_proj";
pub(crate) const PROJ_F: &str = "f_proj";
pub(crate) const PROJ_B: &str = "b_proj";
pub(crate) const PROJ_G: &str = "g_proj";
pub(crate) const PROJ_O: &str = "o_proj";

pub(crate) const PROJ_Q_A: &str = "q_a_proj";
pub(crate) const PROJ_Q_B: &str = "q_b_proj";
pub(crate) const PROJ_KV_A: &str = "kv_a_proj_with_mqa";
pub(crate) const PROJ_KV_B: &str = "kv_b_proj";
pub(crate) const PROJ_DENSE: &str = "dense";

pub(crate) const PROJ_GATE: &str = "gate_proj";
pub(crate) const PROJ_ROUTER_GATE: &str = "gate";
pub(crate) const PROJ_UP: &str = "up_proj";
pub(crate) const PROJ_DOWN: &str = "down_proj";

pub(crate) const PREFIX_QWEN_LINEAR_ATTN: &str = ".linear_attn.";
pub(crate) const PROJ_IN_QKV: &str = "in_proj_qkv";
pub(crate) const PROJ_IN_Z: &str = "in_proj_z";
pub(crate) const PROJ_IN_A: &str = "in_proj_a";
pub(crate) const PROJ_IN_B: &str = "in_proj_b";
pub(crate) const PROJ_OUT: &str = "out_proj";
pub(crate) const SUFFIX_CONV1D_WEIGHT: &str = "conv1d.weight";
pub(crate) const SUFFIX_LINEAR_NORM_WEIGHT: &str = "norm.weight";

pub(crate) const SUBSTR_ROUTED_EXPERTS: &str = flm_safetensors::CANONICAL_EXPERTS_SUBSTR;
pub(crate) const SUBSTR_SWITCH_MLP: &str = flm_safetensors::MLX_SWITCH_MLP_SUBSTR;
pub(crate) const TENSOR_GEMMA4_PRE_FFN_NORM: &str =
    "language_model.model.layers.0.pre_feedforward_layernorm.weight";
pub(crate) const TENSOR_GEMMA4_MODEL_PRE_FFN_NORM: &str =
    "model.layers.0.pre_feedforward_layernorm.weight";
/// Attention output gate of `Muse-Glimmer`, which shares the sandwich norm names of `Gemma-4`.
pub(crate) const TENSOR_MUSE_GLIMMER_ATTN_GATE: &str = "model.layers.0.self_attn.gate_proj.weight";
pub(crate) const TENSOR_MULTIMODAL_EMBED_TOKENS: &str = "language_model.model.embed_tokens.weight";

pub(crate) const METADATA_KEY_ADAPTER_K: &str = "K";
pub(crate) const METADATA_KEY_PREROUTER_STALE: &str = "flm.prerouter_stale";
pub(crate) const METADATA_KEY_FLM_BASE_DIGEST: &str = "flm.base_digest_sha256";
pub(crate) const METADATA_KEY_BASE_DIGEST: &str = "base_digest_sha256";
pub(crate) const METADATA_KEY_FEATURE_TOPK: &str = "feature_topk";
pub(crate) const METADATA_VAL_TRUE: &str = "true";
pub(crate) const METADATA_VAL_ONE: &str = "1";
pub(crate) const FEATURE_TOPK_EXECUTED: &str = "executed";
pub(crate) const FEATURE_TOPK_TEACHER: &str = "teacher";
pub(crate) const ENV_FLM_PREROUTER_FEATURE_TOPK: &str = "FLM_PREROUTER_FEATURE_TOPK";
pub(crate) const ENV_PREROUTER_FEATURE_TOPK: &str = "PREROUTER_FEATURE_TOPK";
