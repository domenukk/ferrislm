//! `DeepSeek-V2` / `DeepSeek-V3` architecture adapter (MLA + Sigmoid Group Top-K).

use flm_common::{
    ActKind, ArchId, ArchQuirks, Dims, ExpertCount, ExpertLayout, HeadCount, MlaSpec, MlpKind,
    MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeStyle, SharedExpertSpec,
    SigmoidGroupTopKSpec, StreamOptions,
    spec::{DeepSeekV4AttnSpec, HyperConnectionSpec, parse_hf_rope},
};
use serde_json::Value;

use crate::{
    arch::{
        deepseek::{
            hybrid::{
                ARCH_TAG_DEEPSEEK_LEGACY, ARCH_TAG_DEEPSEEK_OCR, ARCH_TAG_DEEPSEEK_V2,
                ARCH_TAG_DEEPSEEK_V3, ARCH_TAG_DEEPSEEK_V4, ARCH_TAG_DEEPSEEK_V32,
                ARCH_TAG_DEEPSEEK_V41, ARCH_TAG_GLM_MOE_DSA, ARCH_TAG_GLM4_MOE_LITE,
                ARCH_TAG_GLM5_NEXT, ARCH_TAG_UNLIMITED_SVG, DeepSeekParsedPlan,
                FIELD_INDEX_HEAD_DIM, FIELD_INDEX_N_HEADS, FIELD_INDEX_TOPK, FIELD_KV_LORA_RANK,
                FIELD_LANGUAGE_CONFIG, FIELD_MLA_USE_NOPE, FIELD_O_GROUPS, FIELD_O_LORA_RANK,
                FIELD_PARTIAL_ROTARY_FACTOR, FIELD_Q_LORA_RANK, FIELD_QK_NOPE_HEAD_DIM,
                FIELD_QK_ROPE_HEAD_DIM, FIELD_SCORING_FUNC, FIELD_TEXT_CONFIG, FIELD_USE_MLA,
                FIELD_V_HEAD_DIM, Glm5NextHybridMetadata, MODEL_TYPE_DEEPSEEK_PREFIX,
                MODEL_TYPE_DEEPSEEK_V4, MODEL_TYPE_DEEPSEEK_V32, MODEL_TYPE_GLM_MOE_DSA,
                MODEL_TYPE_GLM4_MOE_LITE, MODEL_TYPE_GLM5_NEXT, MODEL_TYPE_GLM5_NEXT_TEXT,
                SCORING_FUNC_SIGMOID, SCORING_FUNC_SOFTMAX, SCORING_FUNC_SQRTSOFTPLUS,
                build_deepseek_attention_and_layers, extract_index_kpool_spec,
                extract_linear_attn_config, extract_sinkhorn_mhc_spec, optional_bool_strict,
                optional_usize_strict, validate_optional_swiglu_limit,
                validate_partial_rotary_factor,
            },
            namer::DEEPSEEK_NAMER,
        },
        helpers::{
            extract_max_position_embeddings, extract_quant_scheme, get_bool_opt, get_f32_opt,
            get_f64_opt, get_usize_opt, require_positive_usize as get_positive_usize,
            require_positive_usize_any as get_positive_usize_any,
        },
        namer::TensorNamer,
        registry::{
            ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
            detect_active_loop_feature, detect_unsupported_activation,
        },
    },
    modules::mla::{
        DEFAULT_DSA_INDEX_HEAD_DIM, DEFAULT_DSA_INDEX_N_HEADS, DEFAULT_DSA_INDEX_TOPK, DsaSpec,
    },
};

/// `rope_theta` of `DeepSeek` configs that omit it (HF `DeepseekV3Config` default).
const DEEPSEEK_DEFAULT_ROPE_THETA: f64 = 10_000.0;
/// Default `rms_norm_eps` in HF `DeepseekV2Config` / `DeepseekV3Config`.
const DEEPSEEK_DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
/// Default `n_group` in HF `DeepseekV2Config` when omitted.
const DEEPSEEK_DEFAULT_N_GROUP: usize = 1;
/// Default `topk_group` in HF `DeepseekV2Config` when omitted.
const DEEPSEEK_DEFAULT_TOPK_GROUP: usize = 1;
/// Default `routed_scaling_factor` in HF `DeepseekV2Config` / `DeepseekV3Config`.
const DEEPSEEK_DEFAULT_ROUTED_SCALING: f32 = 1.0;
/// Default `n_shared_experts` in HF `DeepseekV3Config` when omitted.
const DEEPSEEK_DEFAULT_N_SHARED_EXPERTS: usize = 1;
/// Default `first_k_dense_replace` in HF `DeepseekV2Config` when omitted.
const DEEPSEEK_DEFAULT_FIRST_K_DENSE: usize = 0;
/// Default `moe_layer_freq` in HF `DeepseekV2Config` / `DeepseekV3Config` when omitted.
const DEEPSEEK_DEFAULT_MOE_LAYER_FREQ: usize = 1;

const DEEPSEEK_EXACT_ARCH_TAGS: &[&str] = &[
    ARCH_TAG_DEEPSEEK_V2,
    ARCH_TAG_DEEPSEEK_V3,
    ARCH_TAG_DEEPSEEK_V32,
    ARCH_TAG_DEEPSEEK_V4,
    ARCH_TAG_DEEPSEEK_V41,
    ARCH_TAG_DEEPSEEK_OCR,
    ARCH_TAG_UNLIMITED_SVG,
    ARCH_TAG_DEEPSEEK_LEGACY,
    ARCH_TAG_GLM_MOE_DSA,
    ARCH_TAG_GLM4_MOE_LITE,
    ARCH_TAG_GLM5_NEXT,
];

const DSA_DEFAULT_ARCH_TAGS: &[&str] = &[
    ARCH_TAG_DEEPSEEK_V32,
    ARCH_TAG_DEEPSEEK_V4,
    ARCH_TAG_DEEPSEEK_V41,
    ARCH_TAG_GLM_MOE_DSA,
    ARCH_TAG_GLM5_NEXT,
];

const DEEPSEEK_EXACT_MODEL_TYPES: &[&str] = &[
    MODEL_TYPE_GLM_MOE_DSA,
    MODEL_TYPE_GLM4_MOE_LITE,
    MODEL_TYPE_GLM5_NEXT,
    MODEL_TYPE_GLM5_NEXT_TEXT,
];

/// GGUF metadata key for `DeepSeek-V3.2` / `V4` `DSA` Lightning Indexer head count (`64`, `L137.C.2`).
pub const GGUF_KEY_DEEPSEEK_INDEX_N_HEADS: &str = "deepseek.index_n_heads";
/// GGUF metadata key for `DeepSeek-V3.2` / `V4` `DSA` Lightning Indexer head dimension (`128`, `L137.C.2`).
pub const GGUF_KEY_DEEPSEEK_INDEX_HEAD_DIM: &str = "deepseek.index_head_dim";
/// GGUF metadata key for `DeepSeek-V3.2` / `V4` `DSA` Top-K budget (`2048`, `L137.C.2`).
pub const GGUF_KEY_DEEPSEEK_INDEX_TOPK: &str = "deepseek.index_topk";

const KNOWN_DEEPSEEK_FIELDS: &[&str] = &[
    "architectures",
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "intermediate_size",
    "moe_intermediate_size",
    "n_routed_experts",
    "num_experts",
    "num_experts_per_tok",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "rms_norm_eps",
    "rope_theta",
    "max_position_embeddings",
    "tie_word_embeddings",
    "hidden_act",
    "quantization",
    "dtype",
    "torch_dtype",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_head_dim",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "n_group",
    "topk_group",
    "routed_scaling_factor",
    "first_k_dense_replace",
    "n_shared_experts",
    "norm_topk_prob",
    "scoring_func",
    "topk_method",
    "moe_layer_freq",
    "attention_bias",
    "attention_dropout",
    "embedding_dropout",
    "output_dropout",
    "initializer_range",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "use_cache",
    "rope_scaling",
    "rope_parameters",
    "rope_interleave",
    FIELD_PARTIAL_ROTARY_FACTOR,
    "quantization_config",
    "transformers_version",
    "auto_map",
    "_name_or_path",
    "text_config",
    "language_config",
    "projector_config",
    "vision_config",
    "candidate_resolutions",
    "global_view_pos",
    "tile_tag",
    "use_mla",
    "lm_head",
    "rm_head",
    "image_token_id",
    "image_start_token_id",
    "image_end_token_id",
    "video_token_id",
    "video_start_token_id",
    "video_end_token_id",
    "compress_ratios",
    "compress_rope_theta",
    "expert_dtype",
    "hc_eps",
    "hc_mult",
    "hc_sinkhorn_iters",
    "index_head_dim",
    "index_n_heads",
    "index_topk",
    "deepseek.index_head_dim",
    "deepseek.index_n_heads",
    "deepseek.index_topk",
    "index_source_layer_ids",
    "index_kpool",
    "index_kpool_always_select_tail",
    "index_kpool_compress",
    "index_share_for_mtp_iteration",
    "index_skip_topk_offset",
    "index_topk_freq",
    "index_topk_pattern",
    "indexer_rope_interleave",
    "indexer_types",
    "kv_source_layer_ids",
    "num_hash_layers",
    "num_nextn_predict_layers",
    "o_groups",
    "o_lora_rank",
    "sliding_window",
    "swiglu_limit",
    "ep_size",
    "candidate_block_size",
    "candidate_source_layer_id",
    "candidate_topk_blocks",
    "dspark_block_size",
    "dspark_markov_rank",
    "dspark_n_routed_experts",
    "dspark_noise_token_id",
    "dspark_num_experts_per_tok",
    "dspark_target_layer_ids",
    "engram_compressed_vocab_size",
    "engram_head_dim",
    "engram_layer_ids",
    "engram_max_ngram_size",
    "engram_n_heads",
    "engram_num_embeddings",
    "engram_pad_token_id",
    "engram_vocab_size",
    "layer_types",
    "linear_attn_config",
    "mhc",
    "mla_use_nope",
    "mlp_layer_types",
    "moe_router_dtype",
    "output_router_logits",
    "pretraining_tp",
    "router_aux_loss_coef",
];

fn is_known_deepseek_field(field: &str) -> bool {
    KNOWN_DEEPSEEK_FIELDS.contains(&field)
}

fn read_u32_opt(map: &serde_json::Map<String, Value>, key: &str) -> Option<u32> {
    map.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| match u32::try_from(v) {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(key, v, error = %err, "DSA config integer exceeds u32::MAX");
                None
            }
        })
}

/// Extract an optional [`DsaSpec`] from a `DeepSeek-V3.2` / `V4` JSON or GGUF metadata map (`L137.C.2`).
#[must_use]
pub fn extract_deepseek_dsa_spec_from_map(map: &serde_json::Map<String, Value>) -> Option<DsaSpec> {
    let n_heads = read_u32_opt(map, FIELD_INDEX_N_HEADS)
        .or_else(|| read_u32_opt(map, GGUF_KEY_DEEPSEEK_INDEX_N_HEADS));
    let head_dim = read_u32_opt(map, FIELD_INDEX_HEAD_DIM)
        .or_else(|| read_u32_opt(map, GGUF_KEY_DEEPSEEK_INDEX_HEAD_DIM));
    let topk = read_u32_opt(map, FIELD_INDEX_TOPK)
        .or_else(|| read_u32_opt(map, GGUF_KEY_DEEPSEEK_INDEX_TOPK));

    if n_heads.is_none() && head_dim.is_none() && topk.is_none() {
        let is_v32_or_v4 = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .any(|s| DSA_DEFAULT_ARCH_TAGS.iter().any(|tag| s.contains(tag)))
            })
            || map
                .get(flm_common::FIELD_MODEL_TYPE)
                .and_then(Value::as_str)
                .is_some_and(|mt| {
                    mt.contains(MODEL_TYPE_DEEPSEEK_V32)
                        || mt.contains(MODEL_TYPE_DEEPSEEK_V4)
                        || mt == MODEL_TYPE_GLM_MOE_DSA
                        || mt == MODEL_TYPE_GLM5_NEXT
                        || mt == MODEL_TYPE_GLM5_NEXT_TEXT
                });
        if !is_v32_or_v4 {
            return None;
        }
    }

    let spec = DsaSpec::new(
        n_heads.unwrap_or(DEFAULT_DSA_INDEX_N_HEADS),
        head_dim.unwrap_or(DEFAULT_DSA_INDEX_HEAD_DIM),
        topk.unwrap_or(DEFAULT_DSA_INDEX_TOPK),
    );
    (spec.index_n_heads > 0 && spec.index_head_dim > 0 && spec.index_topk > 0).then_some(spec)
}

/// Extract an optional [`DsaSpec`] from a `DeepSeek-V3.2` / `V4` `config.json` or GGUF metadata value (`L137.C.2`).
#[must_use]
pub fn extract_deepseek_dsa_spec(config_json: &Value) -> Option<DsaSpec> {
    let top_map = config_json.as_object()?;
    if let Some(text_cfg) = top_map.get(FIELD_TEXT_CONFIG).and_then(Value::as_object)
        && let Some(spec) = extract_deepseek_dsa_spec_from_map(text_cfg)
    {
        return Some(spec);
    }
    extract_deepseek_dsa_spec_from_map(top_map)
}

fn extract_deepseek_dims(
    map: &serde_json::Map<String, Value>,
    top_map: Option<&serde_json::Map<String, Value>>,
    arch: ArchId,
) -> Result<Dims, ArchError> {
    let hidden_size = get_positive_usize(map, "hidden_size", arch)?;
    let num_hidden_layers = get_positive_usize(map, "num_hidden_layers", arch)?;
    let vocab_size = get_positive_usize(map, "vocab_size", arch)?;
    let max_position_embeddings = extract_max_position_embeddings(map, top_map, arch)?;
    let tie_word_embeddings = get_bool_opt(map, "tie_word_embeddings", false);

    Ok(Dims {
        hidden_size,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings,
        tie_word_embeddings,
    })
}

const DEFAULT_O_GROUPS: usize = 1;

fn extract_deepseek_mla_spec(
    map: &serde_json::Map<String, Value>,
    mla_use_nope: bool,
    arch: ArchId,
) -> Result<(MlaSpec, Option<DeepSeekV4AttnSpec>), ArchError> {
    let num_attention_heads = get_positive_usize(map, flm_common::FIELD_NUM_ATTENTION_HEADS, arch)?;
    let q_lora_rank = get_positive_usize(map, FIELD_Q_LORA_RANK, arch)?;
    let o_lora_opt = optional_usize_strict(map, FIELD_O_LORA_RANK, arch)?;
    if o_lora_opt == Some(0) {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'{FIELD_O_LORA_RANK}' must be > 0, got 0"),
        });
    }
    let o_groups = optional_usize_strict(map, FIELD_O_GROUPS, arch)?.unwrap_or(DEFAULT_O_GROUPS);
    if o_groups == 0 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'{FIELD_O_GROUPS}' must be > 0, got 0"),
        });
    }
    if let Some(o_rank) = o_lora_opt
        && (!o_rank.is_multiple_of(o_groups) || !num_attention_heads.is_multiple_of(o_groups))
    {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{FIELD_O_GROUPS}' ({o_groups}) must divide '{FIELD_O_LORA_RANK}' ({o_rank}) and num_attention_heads ({num_attention_heads})"
            ),
        });
    }

    let rope_head_dim = if mla_use_nope {
        let dim = optional_usize_strict(map, FIELD_QK_ROPE_HEAD_DIM, arch)?.unwrap_or(0);
        if dim != 0 {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_MLA_USE_NOPE}' is true so '{FIELD_QK_ROPE_HEAD_DIM}' must be 0, got {dim}"
                ),
            });
        }
        dim
    } else {
        get_positive_usize(map, FIELD_QK_ROPE_HEAD_DIM, arch)?
    };

    let kv_lora_opt = optional_usize_strict(map, FIELD_KV_LORA_RANK, arch)?;
    let (kv_lora_rank, nope_head_dim, v_head_dim, mqa_wkv_head_dim) = match kv_lora_opt {
        Some(0) => {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{FIELD_KV_LORA_RANK}' must be > 0, got 0"),
            });
        }
        Some(kv_rank) => {
            let nope = get_positive_usize(map, FIELD_QK_NOPE_HEAD_DIM, arch)?;
            let v_dim = get_positive_usize(map, FIELD_V_HEAD_DIM, arch)?;
            (kv_rank, nope, v_dim, None)
        }
        None if o_lora_opt.is_some() => {
            let head_dim = get_positive_usize(map, flm_common::FIELD_HEAD_DIM, arch)?;
            let nope = optional_usize_strict(map, FIELD_QK_NOPE_HEAD_DIM, arch)?
                .filter(|&d| d > 0)
                .unwrap_or(head_dim);
            let v_dim = optional_usize_strict(map, FIELD_V_HEAD_DIM, arch)?
                .filter(|&d| d > 0)
                .unwrap_or(head_dim);
            (head_dim, nope, v_dim, Some(head_dim))
        }
        None => {
            return Err(ArchError::ParseError {
                arch,
                err: format!("Missing required '{FIELD_KV_LORA_RANK}'"),
            });
        }
    };

    let dsv4_attn = o_lora_opt.map(|o_lora_rank| DeepSeekV4AttnSpec {
        o_lora_rank,
        o_groups,
        mqa_wkv_head_dim,
    });

    Ok((
        MlaSpec {
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim: nope_head_dim,
            qk_rope_head_dim: rope_head_dim,
            v_head_dim,
            num_heads: HeadCount::new(num_attention_heads),
        },
        dsv4_attn,
    ))
}

fn extract_deepseek_mlp(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<MlpSpec, ArchError> {
    let intermediate =
        get_positive_usize_any(map, &["moe_intermediate_size", "intermediate_size"], arch)?;
    let num_experts = get_positive_usize_any(map, &["n_routed_experts", "num_experts"], arch)?;
    let top_k = get_positive_usize(map, "num_experts_per_tok", arch)?;
    if top_k > num_experts {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'num_experts_per_tok' ({top_k}) cannot exceed routed expert count ({num_experts})"
            ),
        });
    }

    let n_group = get_usize_opt(map, "n_group", DEEPSEEK_DEFAULT_N_GROUP);
    let topk_group = get_usize_opt(map, "topk_group", DEEPSEEK_DEFAULT_TOPK_GROUP);
    if n_group == 0 || topk_group == 0 || topk_group > n_group {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "Invalid DeepSeek group routing: n_group={n_group}, topk_group={topk_group}"
            ),
        });
    }
    let routed_scaling = get_f32_opt(
        map,
        "routed_scaling_factor",
        DEEPSEEK_DEFAULT_ROUTED_SCALING,
    );
    let norm_topk = get_bool_opt(map, "norm_topk_prob", false);
    let n_shared = get_usize_opt(map, "n_shared_experts", DEEPSEEK_DEFAULT_N_SHARED_EXPERTS);
    let default_scoring = if map
        .get(flm_common::FIELD_MODEL_TYPE)
        .and_then(Value::as_str)
        .is_some_and(|mt| {
            mt.eq_ignore_ascii_case("deepseek_v2") || mt.eq_ignore_ascii_case("deepseek_vl_v2")
        })
        || map.get("use_mla").and_then(Value::as_bool) == Some(false)
    {
        SCORING_FUNC_SOFTMAX
    } else {
        SCORING_FUNC_SIGMOID
    };
    let scoring_func = map
        .get(FIELD_SCORING_FUNC)
        .and_then(Value::as_str)
        .unwrap_or(default_scoring);
    let routing = if scoring_func.eq_ignore_ascii_case(SCORING_FUNC_SOFTMAX) {
        flm_common::RoutingSpec::SoftmaxTopK(Box::new(flm_common::SoftmaxTopKSpec { norm_topk }))
    } else {
        flm_common::RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
            n_group,
            topk_group,
            expert_bias: true,
            scaling: routed_scaling,
            norm_topk,
        }))
    };

    Ok(MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(num_experts),
        top_k: ExpertCount::new(top_k),
        shared: (n_shared > 0).then_some(SharedExpertSpec {
            intermediate: intermediate * n_shared,
            gated: false,
        }),
        intermediate,
        act: ActKind::Silu,
        routing,
        layout: ExpertLayout::Stacked,
    }))
}

/// `DeepSeek` architecture adapter.
#[derive(Debug)]
pub struct DeepSeekArch;

fn build_deepseek_gqa_layers(
    effective_map: &serde_json::Map<String, Value>,
    hidden_size: usize,
    num_hidden_layers: usize,
    first_k_dense_replace: usize,
    moe_layer_freq: usize,
    arch: ArchId,
) -> Result<(flm_common::AttentionSpec, Vec<flm_common::LayerPlan>), ArchError> {
    let (q_heads, kv_heads, head_dim) =
        crate::arch::helpers::extract_strict_gqa_heads(effective_map, hidden_size, arch)?;
    let gqa_cfg = flm_common::AttentionSpec::Gqa(flm_common::GqaSpec {
        q_heads: HeadCount::new(q_heads),
        kv_heads: HeadCount::new(kv_heads),
        head_dim,
        qkv_bias: get_bool_opt(effective_map, "attention_bias", false),
        qk_norm: None,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    });
    let gqa_layers = (0..num_hidden_layers)
        .map(|idx| {
            let is_dense =
                idx < first_k_dense_replace || (moe_layer_freq > 1 && idx % moe_layer_freq != 0);
            let (mlp, mlp_cfg) = if is_dense {
                (MlpKind::Dense, flm_common::CfgIdx::new(1))
            } else {
                (MlpKind::Moe, flm_common::CfgIdx::new(0))
            };
            flm_common::LayerPlan::new(
                flm_common::LayerIdx::new(idx),
                flm_common::AttentionKind::Gqa,
                flm_common::CfgIdx::new(0),
                mlp,
                mlp_cfg,
            )
        })
        .collect();
    Ok((gqa_cfg, gqa_layers))
}

type JsonObj = serde_json::Map<String, Value>;

fn resolve_and_validate_deepseek_maps(
    top_map: &JsonObj,
    arch: ArchId,
) -> Result<(&JsonObj, Option<&JsonObj>), ArchError> {
    for (key, val) in top_map {
        if !is_known_deepseek_field(key) {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: key.clone(),
                value: val.to_string(),
            });
        }
    }
    let (effective_map, top_fallback) = if let Some(text_cfg) = top_map
        .get(FIELD_TEXT_CONFIG)
        .and_then(Value::as_object)
        .or_else(|| {
            top_map
                .get(FIELD_LANGUAGE_CONFIG)
                .and_then(Value::as_object)
        }) {
        for (key, val) in text_cfg {
            if !is_known_deepseek_field(key) {
                return Err(ArchError::UnsupportedFeature {
                    arch,
                    feature: key.clone(),
                    value: val.to_string(),
                });
            }
        }
        (text_cfg, Some(top_map))
    } else {
        (top_map, None)
    };
    if let Some(raw_scoring) = effective_map.get(FIELD_SCORING_FUNC)
        && !raw_scoring.is_null()
    {
        let Some(scoring) = raw_scoring.as_str() else {
            return Err(ArchError::ParseError {
                arch,
                err: format!("Field '{FIELD_SCORING_FUNC}' must be a string, got {raw_scoring}"),
            });
        };
        if scoring.eq_ignore_ascii_case(SCORING_FUNC_SQRTSOFTPLUS)
            || (!scoring.eq_ignore_ascii_case(SCORING_FUNC_SIGMOID)
                && !scoring.eq_ignore_ascii_case(SCORING_FUNC_SOFTMAX))
        {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: FIELD_SCORING_FUNC.to_owned(),
                value: scoring.to_owned(),
            });
        }
    }
    Ok((effective_map, top_fallback))
}

impl DeepSeekArch {
    /// Extract the optional `DSA` Lightning Indexer specification (`DsaSpec`) from `config_json` (`L137.C.2`).
    #[must_use]
    pub fn dsa_spec(&self, config_json: &Value) -> Option<DsaSpec> {
        extract_deepseek_dsa_spec(config_json)
    }

    /// Return the three `DSA` Lightning Indexer weight tensor names `(wq_b, wk, weights_proj)` for `layer` (`L137.C.2`).
    #[must_use]
    pub fn dsa_indexer_tensor_names(
        &self,
        layer: usize,
        part: crate::arch::namer::WeightPart,
    ) -> [crate::arch::namer::TensorName; 3] {
        [
            DEEPSEEK_NAMER.dsa_indexer_q_proj_name(layer, part),
            DEEPSEEK_NAMER.dsa_indexer_k_proj_name(layer, part),
            DEEPSEEK_NAMER.dsa_indexer_weights_proj_name(layer, part),
        ]
    }

    /// Parse and validate a `DeepSeek` / `GLM-4.7-Flash` / `GLM-5.3-Flash` configuration into its
    /// heterogeneous [`ModelSpec`] and [`Glm5NextHybridMetadata`] prior to the `mHC` runtime gate
    /// enforced by [`Architecture::spec`] (`L198.D`).
    ///
    /// # Errors
    /// Returns [`ArchError`] on unknown fields, invalid dimensions, inconsistent hybrid schedules,
    /// invalid `partial_rotary_factor`, unsupported `scoring_func`, or unimplemented `o_lora_rank`.
    pub fn parse_plan(&self, config_json: &Value) -> Result<DeepSeekParsedPlan, ArchError> {
        let top_map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch: self.id(),
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;

        if let Some((feature, value)) = detect_active_loop_feature(config_json)
            .or_else(|| detect_unsupported_activation(config_json))
        {
            return Err(ArchError::UnsupportedFeature {
                arch: self.id(),
                feature: feature.to_owned(),
                value,
            });
        }

        let (effective_map, top_fallback) = resolve_and_validate_deepseek_maps(top_map, self.id())?;

        let dims = extract_deepseek_dims(effective_map, top_fallback, self.id())?;
        let explicit_use_mla = match optional_bool_strict(effective_map, FIELD_USE_MLA, self.id())?
        {
            Some(flag) => Some(flag),
            None => optional_bool_strict(top_map, FIELD_USE_MLA, self.id())?,
        };
        let is_legacy_deepseek_v1 = effective_map
            .get(flm_common::FIELD_MODEL_TYPE)
            .or_else(|| top_map.get(flm_common::FIELD_MODEL_TYPE))
            .and_then(Value::as_str)
            .is_some_and(|mt| mt.eq_ignore_ascii_case(MODEL_TYPE_DEEPSEEK_PREFIX))
            || top_map
                .get(flm_common::FIELD_ARCHITECTURES)
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|s| s == ARCH_TAG_DEEPSEEK_LEGACY)
                });
        let has_mla_rank = effective_map
            .get(FIELD_KV_LORA_RANK)
            .is_some_and(|v| !v.is_null())
            || effective_map
                .get(FIELD_Q_LORA_RANK)
                .is_some_and(|v| !v.is_null())
            || effective_map
                .get(FIELD_O_LORA_RANK)
                .is_some_and(|v| !v.is_null());
        let use_mla = explicit_use_mla.unwrap_or(has_mla_rank || !is_legacy_deepseek_v1);
        let mla_use_nope =
            optional_bool_strict(effective_map, FIELD_MLA_USE_NOPE, self.id())? == Some(true);
        let linear_attn =
            extract_linear_attn_config(effective_map, dims.num_hidden_layers, self.id())?;
        let mhc = extract_sinkhorn_mhc_spec(effective_map, self.id())?;
        let swiglu_limit = validate_optional_swiglu_limit(effective_map, self.id())?;
        let index_kpool = extract_index_kpool_spec(effective_map, self.id())?;
        let explicit_partial_rotary = validate_partial_rotary_factor(effective_map, self.id())?;

        let mut moe_mlp_cfg = extract_deepseek_mlp(effective_map, self.id())?;
        if !use_mla && let MlpSpec::Moe(ref mut moe) = moe_mlp_cfg {
            moe.layout = ExpertLayout::PerExpert;
        }
        let first_k_dense_replace = get_usize_opt(
            effective_map,
            "first_k_dense_replace",
            DEEPSEEK_DEFAULT_FIRST_K_DENSE,
        );
        let moe_layer_freq = get_usize_opt(
            effective_map,
            "moe_layer_freq",
            DEEPSEEK_DEFAULT_MOE_LAYER_FREQ,
        );

        let (attn_cfgs, layers, kda_lower_bound, dsv4_attn) = if use_mla {
            let (mla_spec, v4_attn) =
                extract_deepseek_mla_spec(effective_map, mla_use_nope, self.id())?;
            if let Some(dsa_spec) = extract_deepseek_dsa_spec_from_map(effective_map) {
                let [query_name, key_name, w_proj_name] =
                    self.dsa_indexer_tensor_names(0, crate::arch::namer::WeightPart::Weight);
                tracing::debug!(
                    index_n_heads = dsa_spec.index_n_heads,
                    index_head_dim = dsa_spec.index_head_dim,
                    index_topk = dsa_spec.index_topk,
                    wq_b = query_name.as_str(),
                    wk = key_name.as_str(),
                    weights_proj = w_proj_name.as_str(),
                    "Configured DeepSeek DSA Lightning Indexer spec"
                );
            }
            let built = build_deepseek_attention_and_layers(
                effective_map,
                mla_spec,
                linear_attn.as_ref(),
                dims.num_hidden_layers,
                first_k_dense_replace,
                moe_layer_freq,
                self.id(),
            )?;
            (
                built.attn_cfgs,
                built.layers,
                built.kda_lower_bound,
                v4_attn,
            )
        } else {
            let (gqa_cfg, gqa_layers) = build_deepseek_gqa_layers(
                effective_map,
                dims.hidden_size,
                dims.num_hidden_layers,
                first_k_dense_replace,
                moe_layer_freq,
                self.id(),
            )?;
            (vec![gqa_cfg], gqa_layers, None, None)
        };
        let has_dense_layer = layers.iter().any(|l| l.mlp == MlpKind::Dense);
        let mlp_cfgs = if has_dense_layer {
            let dense_inter = get_positive_usize(
                effective_map,
                flm_common::FIELD_INTERMEDIATE_SIZE,
                self.id(),
            )?;
            vec![
                moe_mlp_cfg,
                MlpSpec::Dense(flm_common::spec::DenseMlpSpec {
                    intermediate: dense_inter,
                    act: ActKind::Silu,
                }),
            ]
        } else {
            vec![moe_mlp_cfg]
        };

        let rms_norm_eps = get_f64_opt(
            effective_map,
            flm_common::FIELD_RMS_NORM_EPS,
            DEEPSEEK_DEFAULT_RMS_NORM_EPS,
        );
        let mut rope = parse_hf_rope(
            effective_map,
            RopeStyle::Neox,
            dims.max_position_embeddings,
            Some(DEEPSEEK_DEFAULT_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch: self.id(),
            err: err.to_string(),
        })?;
        if let Some(factor) = explicit_partial_rotary {
            rope.partial_rotary_factor = factor;
        }

        let mut quirks = ArchQuirks::for_arch(self.id());
        quirks.kda_lower_bound = kda_lower_bound;
        if let Some(mhc_spec) = mhc {
            quirks.extensions_mut().hyper_connection = Some(HyperConnectionSpec::sinkhorn_mhc(
                mhc_spec.hc_mult,
                mhc_spec.sinkhorn_iters,
                mhc_spec.eps,
            ));
        }
        if let Some(v4_attn) = dsv4_attn {
            quirks.extensions_mut().deepseek_v4_attn = Some(v4_attn);
        }

        Ok(DeepSeekParsedPlan {
            spec: ModelSpec {
                arch: self.id(),
                dims,
                layers,
                attn_cfgs,
                mlp_cfgs,
                rope,
                norm: NormSpec {
                    eps: rms_norm_eps,
                    kind: NormKind::RmsNorm,
                },
                quant: extract_quant_scheme(config_json),
                residency: ResidencyPolicy::StreamedExperts(StreamOptions::baseline()),
                quirks,
            },
            hybrid: Glm5NextHybridMetadata {
                mla_use_nope,
                linear_attn,
                mhc,
                swiglu_limit,
                index_kpool,
            },
        })
    }
}

impl Architecture for DeepSeekArch {
    fn id(&self) -> ArchId {
        ArchId::DEEPSEEK_V3
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };

        if let Some((field, value)) = detect_active_loop_feature(config_json)
            .or_else(|| detect_unsupported_activation(config_json))
        {
            return Detection::Reject(RejectReason::UnsupportedField {
                field: field.to_owned(),
                value,
            });
        }

        let archs = config_json
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array);

        if let Some(a) = archs.filter(|a| !a.is_empty()) {
            let has_match = a
                .iter()
                .filter_map(Value::as_str)
                .any(|s| DEEPSEEK_EXACT_ARCH_TAGS.iter().any(|tag| s.contains(tag)));
            if has_match {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'Deepseek' in architectures array".to_owned(),
            ));
        }

        for (key, val) in map {
            if !is_known_deepseek_field(key) {
                return Detection::Reject(RejectReason::UnsupportedField {
                    field: key.clone(),
                    value: val.to_string(),
                });
            }
        }

        if let Some(model_type) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            && (model_type.contains(MODEL_TYPE_DEEPSEEK_PREFIX)
                || DEEPSEEK_EXACT_MODEL_TYPES.contains(&model_type))
        {
            return Detection::Claim(Confidence::Heuristic);
        }

        Detection::Reject(RejectReason::Custom(
            "No architecture tag matched".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let plan = self.parse_plan(config_json)?;
        Ok(plan.spec)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &DEEPSEEK_NAMER
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_deepseek_detect_and_mla_moe_spec() {
        let cfg = json!({
            "architectures": ["DeepseekV3ForCausalLM"],
            "model_type": "deepseek_v3",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "vocab_size": 1024,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "num_attention_heads": 4,
            "q_lora_rank": 32,
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 16,
            "v_head_dim": 32,
            "max_position_embeddings": 4096
        });
        assert_eq!(
            DeepSeekArch.detect(&cfg),
            Detection::Claim(Confidence::Exact)
        );
        let spec = DeepSeekArch
            .spec(&cfg)
            .expect("DeepSeekArch::spec should succeed");
        assert_eq!(spec.arch, ArchId::DEEPSEEK_V3);
        assert_eq!(spec.dims.hidden_size, 128);
        assert_eq!(spec.layers.len(), 4);
        assert_eq!(spec.layers[0].mlp, MlpKind::Dense);
        assert_eq!(spec.layers[1].mlp, MlpKind::Moe);
        assert!(matches!(
            spec.attn_cfgs[0],
            flm_common::AttentionSpec::Mla(_)
        ));
        assert_eq!(
            DeepSeekArch
                .namer()
                .name(
                    crate::arch::namer::TensorRole::MlaQaProj(0),
                    crate::arch::namer::WeightPart::Weight,
                )
                .as_ref()
                .map(crate::arch::namer::TensorName::as_str),
            Some("model.layers.0.self_attn.q_a_proj.weight")
        );
    }
}
