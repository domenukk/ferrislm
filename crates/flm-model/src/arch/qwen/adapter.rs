//! Qwen architecture family adapters (`Qwen2`, `Qwen3`, `Qwen3-MoE`, `Qwen3.5-MoE`, `Qwen3.6-35B`).

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec,
    ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeStyle, SharedExpertSpec,
    SoftmaxTopKSpec, StreamOptions,
    spec::{HyperConnectionSpec, Qwen4IndexerSpec, Qwen4PleSpec, parse_hf_rope},
};
use serde_json::Value;

use crate::arch::{
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, get_f32_opt, get_f64_opt, parse_positive_usize_any, parse_usize_opt,
        require_positive_usize, require_positive_usize_any,
    },
    namer::{TensorName, TensorNamer, TensorRole, WeightPart},
    qwen::namer::QWEN_NAMER,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
        detect_active_loop_feature, detect_unsupported_activation,
    },
};

const KNOWN_QWEN_FIELDS: &[&str] = &[
    "architectures",
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "rms_norm_eps",
    "rope_theta",
    "max_position_embeddings",
    "tie_word_embeddings",
    "hidden_act",
    "quantization",
    "quantization_config",
    "dtype",
    "torch_dtype",
    "use_qkv_bias",
    "bias",
    "use_bias",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "moe_shared_expert_intermediate_size",
    "num_experts",
    "n_routed_experts",
    "num_routed_experts",
    "num_experts_per_tok",
    "num_shared_experts",
    "norm_topk_prob",
    "routed_scaling_factor",
    "rotary_dim",
    "partial_rotary_factor",
    "attention_dropout",
    "embedding_dropout",
    "output_dropout",
    "initializer_range",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "use_cache",
    "use_qk_norm",
    "qk_norm",
    "text_config",
    "vision_config",
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
    "transformers_version",
    "attention_bias",
    "attn_output_gate",
    "full_attention_interval",
    "layer_types",
    "linear_conv_kernel_dim",
    "linear_key_head_dim",
    "linear_num_key_heads",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "mamba_ssm_dtype",
    "mlp_only_layers",
    "mtp_num_hidden_layers",
    "mtp_use_dedicated_embeddings",
    "output_router_logits",
    "rope_parameters",
    "router_aux_loss_coef",
    "_name_or_path",
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
    "rope_scaling",
    "mlp_bias",
    "pretraining_tp",
    "decoder_sparse_step",
    "qkv_bias",
    "do_sample",
    "generation_config",
    "language_model_only",
    "temperature",
    "top_k",
    "top_p",
    "output_gate_type",
    "mtp",
    "hc_count",
    "hc_lowrank",
    "heads_per_ngram",
    "indexer_budget",
    "indexer_compress_ratio",
    "indexer_head_dim",
    "indexer_kv_heads",
    "indexer_n_heads",
    "make_ngram_vocab_size_divisible_by",
    "ngram_size",
    "ngram_vocab_size_base",
    "ple_conv_kernel_size",
    "ple_embed_dim",
    "ple_layer_ids",
    "split_ngram_parts",
    "add_full_attention_sink_bias",
    "add_swa_attention_sink_bias",
    "attention_chunk_size",
    "attention_projection_layout",
    "attention_value_scale",
    "audio_config",
    "audio_end_token_id",
    "audio_start_token_id",
    "audio_token_id",
    "auto_map",
    "hybrid_block_size",
    "hybrid_layer_pattern",
    "layernorm_epsilon",
    "moe_layer_freq",
    "moe_router_dtype",
    "n_group",
    "n_shared_experts",
    "num_nextn_predict_layers",
    "processor_config",
    "scoring_func",
    "sliding_window_size",
    "swa_head_dim",
    "swa_num_attention_heads",
    "swa_num_key_value_heads",
    "swa_qk_nope_head_dim",
    "swa_qk_rope_head_dim",
    "swa_rope_theta",
    "swa_v_head_dim",
    "topk_group",
    "topk_method",
    "v_head_dim",
    "vision_model_type",
    super::deepstack::FIELD_DEEPSTACK_VISUAL_INDEXES,
    // Output widths an embedding model was trained to be truncated to by the caller; the full
    // embedding does not depend on it.
    "matryoshka_dimensions",
];

const FIELD_TEXT_CONFIG: &str = "text_config";

fn is_known_qwen_field(field: &str) -> bool {
    KNOWN_QWEN_FIELDS.contains(&field)
}

/// Construct a validated [`crate::modules::mtp::MtpModule`] for a Qwen3-Next config when
/// `mtp_num_hidden_layers >= 1` (`L110.J.1`, `L179.C`).
///
/// Returns `Ok(None)` when `mtp_num_hidden_layers` is absent or `0`.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `hidden_size` or `vocab_size` is missing or `0`, or
/// [`flm_common::Error::MissingTensor`] / [`flm_common::Error::InvalidShape`] if any required `mtp.*`
/// tensor is absent or mis-sized (never synthesizing PRNG or constant-filled fallback weights).
pub fn extract_qwen_mtp_module<S: std::hash::BuildHasher>(
    map: &serde_json::Map<String, Value>,
    tensors: &std::collections::HashMap<String, Vec<f32>, S>,
) -> flm_common::Result<Option<crate::modules::mtp::MtpModule>> {
    let effective = map
        .get(FIELD_TEXT_CONFIG)
        .and_then(Value::as_object)
        .unwrap_or(map);
    let mtp_layers = match parse_usize_opt(effective, "mtp_num_hidden_layers")
        .or_else(|| parse_usize_opt(map, "mtp_num_hidden_layers"))
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    if mtp_layers == 0 {
        return Ok(None);
    }
    let d_model = parse_usize_opt(effective, "hidden_size")
        .or_else(|| parse_usize_opt(map, "hidden_size"))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            flm_common::Error::Config("Qwen MTP config requires non-zero 'hidden_size'".to_owned())
        })?;
    let vocab_size = parse_usize_opt(effective, "vocab_size")
        .or_else(|| parse_usize_opt(map, "vocab_size"))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            flm_common::Error::Config("Qwen MTP config requires non-zero 'vocab_size'".to_owned())
        })?;
    let rope_theta = get_f32_opt(
        effective,
        "rope_theta",
        get_f32_opt(
            map,
            "rope_theta",
            crate::modules::mtp::DEFAULT_MTP_ROPE_THETA,
        ),
    );
    let rms_norm_eps = get_f32_opt(
        effective,
        "rms_norm_eps",
        get_f32_opt(map, "rms_norm_eps", DEFAULT_QWEN_RMS_EPS_F32),
    );
    let names = crate::modules::mtp::MtpTensorNames::for_qwen_mtp();
    let mut cfg =
        crate::modules::mtp::MtpConfig::new(d_model, vocab_size).with_rope_theta(rope_theta);
    if let Some(num_heads) = parse_usize_opt(effective, "num_attention_heads")
        .or_else(|| parse_usize_opt(map, "num_attention_heads"))
        .filter(|&nh| nh > 0 && d_model.is_multiple_of(nh))
    {
        cfg.num_heads = num_heads;
    }
    if let Some(inter) = parse_usize_opt(effective, "intermediate_size")
        .or_else(|| parse_usize_opt(effective, "moe_intermediate_size"))
        .or_else(|| parse_usize_opt(map, "intermediate_size"))
        .or_else(|| parse_usize_opt(map, "moe_intermediate_size"))
        .filter(|&v| v > 0)
    {
        cfg.intermediate_size = inter;
    }
    if rms_norm_eps.is_finite() && rms_norm_eps > 0.0 {
        cfg.rms_norm_eps = rms_norm_eps;
    }
    crate::modules::mtp::MtpModule::try_from_checkpoint_tensors(cfg, &names, tensors).map(Some)
}

const DEFAULT_QWEN_RMS_EPS_F32: f32 = 1e-6;
const DEFAULT_QWEN_RMS_EPS_F64: f64 = 1e-6;
const DEFAULT_QWEN_LINEAR_CONV_KERNEL: usize = 4;

fn extract_qwen_dims(
    map: &serde_json::Map<String, Value>,
    top_map: Option<&serde_json::Map<String, Value>>,
    arch: ArchId,
) -> Result<Dims, ArchError> {
    let hidden_size = require_positive_usize(map, "hidden_size", arch)?;
    let num_hidden_layers = require_positive_usize(map, "num_hidden_layers", arch)?;
    let vocab_size = require_positive_usize(map, "vocab_size", arch)?;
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

fn extract_qwen_attention(
    map: &serde_json::Map<String, Value>,
    hidden_size: usize,
    qkv_bias: bool,
    qk_norm: Option<NormKind>,
    arch: ArchId,
) -> Result<AttentionSpec, ArchError> {
    let (num_attention_heads, num_key_value_heads, head_dim) =
        extract_strict_gqa_heads(map, hidden_size, arch)?;
    let explicit_gate = map.get("attn_output_gate").and_then(Value::as_bool);
    let has_output_gate_type = map
        .get("output_gate_type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("sigmoid") || t.eq_ignore_ascii_case("swish"));
    let attn_output_gate = explicit_gate.unwrap_or(has_output_gate_type);

    Ok(AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(num_attention_heads),
        kv_heads: HeadCount::new(num_key_value_heads),
        head_dim,
        qkv_bias,
        qk_norm,
        sliding_window: None,
        logit_softcap: None,
        attn_output_gate,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    }))
}

fn extract_qwen_linear_attention(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<AttentionSpec, ArchError> {
    let key_head_dim = require_positive_usize(map, "linear_key_head_dim", arch)?;
    let num_key_heads = require_positive_usize(map, "linear_num_key_heads", arch)?;
    let num_value_heads = require_positive_usize(map, "linear_num_value_heads", arch)?;
    let value_head_dim = require_positive_usize(map, "linear_value_head_dim", arch)?;
    let conv_kernel_size = match parse_positive_usize_any(map, &["linear_conv_kernel_dim"], arch)? {
        Some(k) => k,
        None => DEFAULT_QWEN_LINEAR_CONV_KERNEL,
    };
    let conv_dim = key_head_dim * num_key_heads * 2 + value_head_dim * num_value_heads;

    Ok(AttentionSpec::Kda(flm_common::KdaSpec {
        num_heads: HeadCount::new(num_value_heads),
        head_dim: value_head_dim,
        conv_kernel_size,
        conv_dim,
    }))
}

fn extract_qwen_mlp(
    map: &serde_json::Map<String, Value>,
    is_moe: bool,
    arch: ArchId,
) -> Result<MlpSpec, ArchError> {
    let explicit_inter = parse_positive_usize_any(map, &["intermediate_size"], arch)?;
    if !is_moe {
        let intermediate = match explicit_inter {
            Some(inter) => inter,
            None => require_positive_usize_any(
                map,
                &["intermediate_size", "moe_intermediate_size"],
                arch,
            )?,
        };
        return Ok(MlpSpec::Dense(DenseMlpSpec {
            intermediate,
            act: ActKind::Silu,
        }));
    }

    let num_experts = require_positive_usize_any(
        map,
        &["num_experts", "n_routed_experts", "num_routed_experts"],
        arch,
    )?;
    let top_k = require_positive_usize(map, "num_experts_per_tok", arch)?;
    if top_k > num_experts {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'num_experts_per_tok' ({top_k}) cannot exceed routed experts ({num_experts})"
            ),
        });
    }
    let Some(moe_inter) =
        parse_positive_usize_any(map, &["moe_intermediate_size"], arch)?.or(explicit_inter)
    else {
        return Err(ArchError::ParseError {
            arch,
            err: "Missing required 'moe_intermediate_size' or 'intermediate_size'".to_owned(),
        });
    };
    let shared_inter = match parse_positive_usize_any(
        map,
        &[
            "shared_expert_intermediate_size",
            "moe_shared_expert_intermediate_size",
        ],
        arch,
    )? {
        Some(v) => v,
        None => moe_inter,
    };

    Ok(MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(num_experts),
        top_k: ExpertCount::new(top_k),
        shared: Some(SharedExpertSpec {
            intermediate: shared_inter,
            gated: true,
        }),
        intermediate: moe_inter,
        act: ActKind::Silu,
        routing: flm_common::RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec {
            norm_topk: true,
        })),
        layout: ExpertLayout::Stacked,
    }))
}

fn build_qwen_layers(
    num_hidden_layers: usize,
    is_moe: bool,
    full_attn_interval: Option<usize>,
    layer_types: Option<&[Value]>,
) -> Vec<LayerPlan> {
    let mlp_kind = if is_moe { MlpKind::Moe } else { MlpKind::Dense };

    (0..num_hidden_layers)
        .map(|idx| {
            let (attention, attn_cfg) = if let Some(types) = layer_types {
                if types.get(idx).and_then(Value::as_str) == Some("full_attention") {
                    (AttentionKind::Gqa, 0)
                } else {
                    (AttentionKind::Kda, 1)
                }
            } else if let Some(interval) = full_attn_interval {
                if (idx + 1) % interval == 0 {
                    (AttentionKind::Gqa, 0)
                } else {
                    (AttentionKind::Kda, 1)
                }
            } else {
                (AttentionKind::Gqa, 0)
            };

            LayerPlan {
                layer_idx: LayerIdx::new(idx),
                attention,
                attn_cfg: CfgIdx::new(attn_cfg),
                mlp: mlp_kind,
                mlp_cfg: CfgIdx::new(0),
            }
        })
        .collect()
}

fn parse_qwen_spec(
    arch_id: ArchId,
    config_json: &Value,
    is_moe: bool,
    qkv_bias: bool,
    qk_norm: Option<NormKind>,
) -> Result<ModelSpec, ArchError> {
    let top_map = config_json
        .as_object()
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
        })?;

    if let Some((feature, value)) = detect_active_loop_feature(config_json)
        .or_else(|| detect_unsupported_activation(config_json))
    {
        return Err(ArchError::UnsupportedFeature {
            arch: arch_id,
            feature: feature.to_owned(),
            value,
        });
    }

    for (key, val) in top_map {
        if !is_known_qwen_field(key) {
            return Err(ArchError::UnsupportedFeature {
                arch: arch_id,
                feature: key.clone(),
                value: val.to_string(),
            });
        }
    }

    let effective_map =
        if let Some(text_cfg) = top_map.get(FIELD_TEXT_CONFIG).and_then(Value::as_object) {
            for (key, val) in text_cfg {
                if !is_known_qwen_field(key) {
                    return Err(ArchError::UnsupportedFeature {
                        arch: arch_id,
                        feature: key.clone(),
                        value: val.to_string(),
                    });
                }
            }
            text_cfg
        } else {
            top_map
        };

    let dims = extract_qwen_dims(effective_map, Some(top_map), arch_id)?;
    let full_attn_interval = parse_usize_opt(effective_map, "full_attention_interval");
    let layer_types = effective_map.get("layer_types").and_then(Value::as_array);

    let has_linear_layers = full_attn_interval.is_some()
        || layer_types.is_some_and(|types| {
            types
                .iter()
                .take(dims.num_hidden_layers)
                .any(|v| v.as_str() != Some("full_attention"))
        });

    let attn_cfgs = if has_linear_layers {
        let gqa_cfg =
            extract_qwen_attention(effective_map, dims.hidden_size, qkv_bias, qk_norm, arch_id)?;
        let kda_cfg = extract_qwen_linear_attention(effective_map, arch_id)?;
        vec![gqa_cfg, kda_cfg]
    } else {
        vec![extract_qwen_attention(
            effective_map,
            dims.hidden_size,
            qkv_bias,
            qk_norm,
            arch_id,
        )?]
    };

    let mlp_cfg = extract_qwen_mlp(effective_map, is_moe, arch_id)?;
    let layers = build_qwen_layers(
        dims.num_hidden_layers,
        is_moe,
        full_attn_interval,
        layer_types.map(Vec::as_slice),
    );

    let rms_norm_eps = get_f64_opt(
        effective_map,
        "rms_norm_eps",
        get_f64_opt(effective_map, "layernorm_epsilon", DEFAULT_QWEN_RMS_EPS_F64),
    );
    let swa_rope_theta = effective_map.get("swa_rope_theta").and_then(Value::as_f64);
    let mut rope = parse_hf_rope(
        effective_map,
        RopeStyle::Neox,
        dims.max_position_embeddings,
        swa_rope_theta,
    )
    .map_err(|err| ArchError::ParseError {
        arch: arch_id,
        err: err.to_string(),
    })?;

    let residency = if is_moe {
        ResidencyPolicy::StreamedExperts(StreamOptions::baseline())
    } else {
        ResidencyPolicy::Resident
    };

    let mut quirks = ArchQuirks::for_arch(arch_id);
    if get_bool_opt(effective_map, "linear_allow_neg_eigval", false) {
        quirks.extensions_mut().linear_allow_neg_eigval = true;
    }
    if let Some(per_layer) = flm_common::spec::parse_hf_per_layer_rope(
        effective_map,
        dims.num_hidden_layers,
        RopeStyle::Neox,
        dims.max_position_embeddings,
        Some(rope.theta),
    )
    .map_err(|err| ArchError::ParseError {
        arch: arch_id,
        err: err.to_string(),
    })? {
        rope = per_layer.base;
        quirks.extensions_mut().layer_rope = per_layer.layers;
    }
    let quant_obj = top_map
        .get("quantization")
        .or_else(|| top_map.get("quantization_config"))
        .and_then(Value::as_object);
    if let Some(q) = quant_obj
        && q.iter().any(|(k, v)| {
            k.contains("mlp.gate") && v.get("bits").and_then(Value::as_u64) == Some(8)
        })
    {
        quirks.router_dtype = flm_common::DType::U32;
    }

    Ok(ModelSpec {
        arch: arch_id,
        dims,
        layers,
        attn_cfgs,
        mlp_cfgs: vec![mlp_cfg],
        rope,
        norm: NormSpec {
            eps: rms_norm_eps,
            kind: NormKind::RmsNorm,
        },
        quant: extract_quant_scheme(config_json),
        residency,
        quirks,
    })
}

macro_rules! define_qwen_adapter {
    (
        $struct_name:ident,
        $doc:expr,
        $arch_id:expr,
        $tag_matches:expr,
        $is_moe:expr,
        $qkv_bias:expr,
        $qk_norm:expr
    ) => {
        #[doc = $doc]
        #[derive(Debug)]
        pub struct $struct_name;

        impl Architecture for $struct_name {
            fn id(&self) -> ArchId {
                $arch_id
            }

            fn detect(&self, config_json: &Value) -> Detection {
                let Some(map) = config_json.as_object() else {
                    return Detection::Reject(RejectReason::Custom(
                        ERR_EXPECTED_JSON_OBJECT.to_owned(),
                    ));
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

                let tags: &[&str] = $tag_matches;
                if let Some(a) = archs.filter(|a| !a.is_empty()) {
                    let has_match = a
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|s| tags.iter().any(|tag| s.contains(tag)));
                    if has_match {
                        return Detection::Claim(Confidence::Exact);
                    }
                    return Detection::Reject(RejectReason::MismatchedArchitecture(format!(
                        "Missing '{}' in architectures array",
                        tags.join(" / ")
                    )));
                }

                for (key, val) in map {
                    if !is_known_qwen_field(key) {
                        return Detection::Reject(RejectReason::UnsupportedField {
                            field: key.clone(),
                            value: val.to_string(),
                        });
                    }
                }

                if let Some(model_type) = map
                    .get(flm_common::FIELD_MODEL_TYPE)
                    .and_then(Value::as_str)
                    && (tags.iter().any(|tag| model_type.contains(tag))
                        || model_type == $arch_id.as_str())
                {
                    return Detection::Claim(Confidence::Heuristic);
                }

                Detection::Reject(RejectReason::Custom(
                    "No architecture tag matched".to_owned(),
                ))
            }

            fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
                parse_qwen_spec(self.id(), config_json, $is_moe, $qkv_bias, $qk_norm)
            }

            fn namer(&self) -> &dyn TensorNamer {
                &QWEN_NAMER
            }
        }
    };
}

define_qwen_adapter!(
    Qwen2Arch,
    "`Qwen2` / `Qwen2.5` / `Qwen2.5-VL` dense architecture adapter.",
    ArchId::QWEN2,
    &["Qwen2", "qwen2_5_vl"],
    false,
    true,
    None
);
define_qwen_adapter!(
    Qwen3Arch,
    "`Qwen3` / `Qwen3.5` / `Qwen3.8` dense architecture adapter with per-head QK-norm.",
    ArchId::QWEN3,
    &[
        "Qwen3For",
        "Qwen3_5For",
        "Qwen4ExpFor",
        "qwen3_5",
        "qwen4_exp",
        "prism_hadamard_qwen35"
    ],
    false,
    false,
    Some(NormKind::RmsNorm)
);
define_qwen_adapter!(
    Qwen3MoeArch,
    "`Qwen3-MoE` sparse routed architecture adapter.",
    ArchId::QWEN3_MOE,
    &["Qwen3Moe"],
    true,
    false,
    None
);
define_qwen_adapter!(
    Qwen35MoeArch,
    "`Qwen3.5-MoE` / `MiMo-V2.6` sparse routed architecture adapter.",
    ArchId::QWEN35_MOE,
    &["Qwen3_5_Moe", "Qwen3_5Moe", "MiMoV2ForCausalLM", "mimo_v2"],
    true,
    false,
    Some(NormKind::RmsNorm)
);
define_qwen_adapter!(
    Qwen36_35BArch,
    "`Qwen3.6-35B` architecture adapter.",
    ArchId::QWEN36_35B,
    &["Qwen3_6_35B"],
    true,
    false,
    Some(NormKind::RmsNorm)
);

/// Canonical `HuggingFace` `model_type` for `Qwen/Qwen4-35B-A3B`.
pub const MODEL_TYPE_QWEN4_MOE: &str = "qwen4_moe";
/// Nested text backbone `model_type` for `Qwen/Qwen4-35B-A3B`.
pub const MODEL_TYPE_QWEN4_MOE_TEXT: &str = "qwen4_moe_text";
const PREFIX_QWEN4_LM: &str = "model.language_model";
const DEFAULT_QWEN4_HC_LOWRANK: usize = 256;
const DEFAULT_QWEN4_NGRAM_SIZE: usize = 3;
const DEFAULT_QWEN4_HEADS_PER_NGRAM: usize = 8;
const DEFAULT_QWEN4_PLE_CONV_KERNEL: usize = 4;
const QWEN4_EXACT_ARCH_TAGS: &[&str] = &[
    "Qwen4MoeForConditionalGeneration",
    "Qwen4MoeForCausalLM",
    "Qwen4_MoeForConditionalGeneration",
    "Qwen4_MoeForCausalLM",
];

/// Global static instance of [`Qwen4Namer`].
pub static QWEN4_NAMER: Qwen4Namer = Qwen4Namer;

/// Tensor namer for `Qwen/Qwen4-35B-A3B` (`model.language_model.*` backbone + 4-stream HC weights).
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4Namer;

impl Qwen4Namer {
    /// Global hyper-connection mixer weight tensor names `(hc_norm, input_mix_weight_down, input_mix_weight_up)`.
    #[must_use]
    pub fn hc_mixer_names(&self) -> [TensorName; 3] {
        [
            TensorName::new(format!(
                "{PREFIX_QWEN4_LM}.hyper_connection_mixer.hc_norm.weight"
            )),
            TensorName::new(format!(
                "{PREFIX_QWEN4_LM}.hyper_connection_mixer.input_mix_weight_down.weight"
            )),
            TensorName::new(format!(
                "{PREFIX_QWEN4_LM}.hyper_connection_mixer.input_mix_weight_up.weight"
            )),
        ]
    }

    /// Per-layer hyper-connection site tensor names `(block_inject_weight, hc_norm, input_mix_weight_down, input_mix_weight_up)`.
    #[must_use]
    pub fn layer_hc_site_names(&self, layer: usize, site: &str) -> [TensorName; 4] {
        [
            TensorName::new(format!(
                "{PREFIX_QWEN4_LM}.layers.{layer}.{site}.block_inject_weight.weight"
            )),
            TensorName::new(format!(
                "{PREFIX_QWEN4_LM}.layers.{layer}.{site}.hc_norm.weight"
            )),
            TensorName::new(format!(
                "{PREFIX_QWEN4_LM}.layers.{layer}.{site}.input_mix_weight_down.weight"
            )),
            TensorName::new(format!(
                "{PREFIX_QWEN4_LM}.layers.{layer}.{site}.input_mix_weight_up.weight"
            )),
        ]
    }
}

impl TensorNamer for Qwen4Namer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName> {
        let base = QWEN_NAMER.name(role, part)?;
        if let Some(rest) = base.as_str().strip_prefix("model.") {
            Some(TensorName::new(format!("{PREFIX_QWEN4_LM}.{rest}")))
        } else {
            Some(base)
        }
    }
}

fn attach_qwen4_extensions(
    effective_map: &serde_json::Map<String, Value>,
    spec: &mut ModelSpec,
    arch: ArchId,
) -> Result<(), ArchError> {
    if let Some(hc_count) = parse_positive_usize_any(effective_map, &["hc_count"], arch)?
        && hc_count >= flm_common::spec::MIN_HYPER_CONNECTION_STREAMS
    {
        let hc_lowrank = parse_positive_usize_any(effective_map, &["hc_lowrank"], arch)?
            .unwrap_or(DEFAULT_QWEN4_HC_LOWRANK);
        spec.quirks.extensions_mut().hyper_connection =
            Some(HyperConnectionSpec::low_rank_hc(hc_count, hc_lowrank));
    }
    if let Some(budget) = parse_positive_usize_any(effective_map, &["indexer_budget"], arch)? {
        let compress_ratio =
            parse_positive_usize_any(effective_map, &["indexer_compress_ratio"], arch)?
                .unwrap_or(1);
        let head_dim =
            parse_positive_usize_any(effective_map, &["indexer_head_dim"], arch)?.unwrap_or(128);
        let kv_heads =
            parse_positive_usize_any(effective_map, &["indexer_kv_heads"], arch)?.unwrap_or(1);
        let n_heads =
            parse_positive_usize_any(effective_map, &["indexer_n_heads"], arch)?.unwrap_or(4);
        spec.quirks.extensions_mut().qwen4_indexer = Some(Qwen4IndexerSpec {
            budget,
            compress_ratio,
            head_dim,
            kv_heads,
            n_heads,
        });
    }
    if let Some(arr) = effective_map
        .get("ple_layer_ids")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        let mut ple_layer_ids = Vec::with_capacity(arr.len());
        for entry in arr {
            let u = entry.as_u64().ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!("'ple_layer_ids' entry must be a non-negative integer, got {entry}"),
            })?;
            let idx = usize::try_from(u).map_err(|err| ArchError::ParseError {
                arch,
                err: format!("'ple_layer_ids' index overflow: {err}"),
            })?;
            if idx >= spec.dims.num_hidden_layers {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!(
                        "'ple_layer_ids' index {idx} out of range for num_hidden_layers={}",
                        spec.dims.num_hidden_layers
                    ),
                });
            }
            ple_layer_ids.push(idx);
        }
        let ngram_size = parse_positive_usize_any(effective_map, &["ngram_size"], arch)?
            .unwrap_or(DEFAULT_QWEN4_NGRAM_SIZE);
        let heads_per_ngram = parse_positive_usize_any(effective_map, &["heads_per_ngram"], arch)?
            .unwrap_or(DEFAULT_QWEN4_HEADS_PER_NGRAM);
        let ple_embed_dim = parse_positive_usize_any(effective_map, &["ple_embed_dim"], arch)?
            .unwrap_or(spec.dims.hidden_size);
        let ple_conv_kernel_size =
            parse_positive_usize_any(effective_map, &["ple_conv_kernel_size"], arch)?
                .unwrap_or(DEFAULT_QWEN4_PLE_CONV_KERNEL);
        spec.quirks.extensions_mut().qwen4_ple = Some(Qwen4PleSpec {
            ple_layer_ids,
            ngram_size,
            heads_per_ngram,
            ple_embed_dim,
            ple_conv_kernel_size,
        });
    }
    Ok(())
}

/// `Qwen/Qwen4-35B-A3B` (`model_type: "qwen4_moe"` / `"qwen4_moe_text"`) hybrid 3:1 `KDA`/`GQA` +
/// 4-stream low-rank Hyper-Connections + `256x8` `MoE` + `PLE` architecture adapter (`Track L207.B`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4MoeArch;

impl Architecture for Qwen4MoeArch {
    fn id(&self) -> ArchId {
        ArchId::QWEN4_MOE
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(top_map) = config_json.as_object() else {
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
        if let Some(archs) = top_map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        {
            let matched = archs.iter().filter_map(Value::as_str).any(|s| {
                QWEN4_EXACT_ARCH_TAGS
                    .iter()
                    .any(|tag| s.eq_ignore_ascii_case(tag))
            });
            if matched {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'Qwen4Moe*' in architectures array".to_owned(),
            ));
        }
        let mt_match = |m: &serde_json::Map<String, Value>| {
            m.get(flm_common::FIELD_MODEL_TYPE)
                .and_then(Value::as_str)
                .is_some_and(|mt| mt == MODEL_TYPE_QWEN4_MOE || mt == MODEL_TYPE_QWEN4_MOE_TEXT)
        };
        if mt_match(top_map)
            || top_map
                .get(FIELD_TEXT_CONFIG)
                .and_then(Value::as_object)
                .is_some_and(mt_match)
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Missing 'qwen4_moe' model_type or 'Qwen4Moe*' architecture".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let mut spec =
            parse_qwen_spec(self.id(), config_json, true, false, Some(NormKind::RmsNorm))?;
        let top_map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch: self.id(),
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let effective_map = top_map
            .get(FIELD_TEXT_CONFIG)
            .and_then(Value::as_object)
            .unwrap_or(top_map);
        attach_qwen4_extensions(effective_map, &mut spec, self.id())?;
        Ok(spec)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &QWEN4_NAMER
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::registry::ArchRegistry;

    const QWEN3_5_9B_CONFIG: &str = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "vocab_size": 248320,
            "max_position_embeddings": 131072,
            "intermediate_size": 12288,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "full_attention_interval": 4,
            "mlp_only_layers": [],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        }
    }"#;
    const QWEN3_5_9B_THETA: f64 = 10_000_000.0;
    const QWEN3_5_9B_PARTIAL_ROTARY_FACTOR: f64 = 0.25;

    #[test]
    fn test_qwen3_5_9b_dense_detection_and_spec() -> Result<(), Box<dyn std::error::Error>> {
        let cfg: Value = serde_json::from_str(QWEN3_5_9B_CONFIG)?;
        let adapter = ArchRegistry::resolve(None, &cfg)?;
        assert_eq!(adapter.id(), ArchId::QWEN3);
        let spec = adapter.spec(&cfg)?;
        assert_eq!(spec.dims.hidden_size, 4096);
        assert_eq!(spec.dims.num_hidden_layers, 32);
        assert_eq!(spec.dims.max_position_embeddings, 131_072);
        assert_eq!(spec.attn_cfgs.len(), 2);
        assert!((spec.rope.theta - QWEN3_5_9B_THETA).abs() < f64::EPSILON);
        assert!(
            (spec.rope.partial_rotary_factor - QWEN3_5_9B_PARTIAL_ROTARY_FACTOR).abs()
                < f64::EPSILON
        );
        Ok(())
    }

    #[test]
    fn test_qwen_spec_without_rope_theta_is_an_error() -> Result<(), Box<dyn std::error::Error>> {
        let mut cfg: Value = serde_json::from_str(QWEN3_5_9B_CONFIG)?;
        let text = cfg
            .get_mut("text_config")
            .and_then(Value::as_object_mut)
            .ok_or("text_config")?;
        let removed = text.remove("rope_parameters");
        assert!(removed.is_some());
        let adapter = ArchRegistry::resolve(None, &cfg)?;
        let err = adapter
            .spec(&cfg)
            .err()
            .ok_or("spec must fail without rope_theta")?;
        assert!(err.to_string().contains("rope_theta"), "{err}");
        Ok(())
    }

    #[test]
    fn test_2026_hf_checkpoints_qwen3_8_gemma4_and_smollm3_resolve()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration / qwen4_exp)
        let qwen38_flash_cfg: Value = serde_json::from_str(
            r#"{
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "model_type": "qwen4_exp",
                "text_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 48,
                    "vocab_size": 248320,
                    "max_position_embeddings": 262144,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "num_experts": 512,
                    "num_experts_per_tok": 10,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "full_attention_interval": 4,
                    "linear_conv_kernel_dim": 4,
                    "linear_key_head_dim": 128,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_value_head_dim": 128,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000000,
                        "partial_rotary_factor": 0.25
                    }
                }
            }"#,
        )?;
        let flash_adapter = ArchRegistry::resolve(None, &qwen38_flash_cfg)?;
        assert_eq!(flash_adapter.id(), ArchId::QWEN3);
        let flash_spec = flash_adapter.spec(&qwen38_flash_cfg)?;
        assert_eq!(flash_spec.dims.hidden_size, 2048);
        assert_eq!(flash_spec.dims.num_hidden_layers, 48);

        // 2. Gemma 4 12B Unified (Gemma4UnifiedForConditionalGeneration / gemma4_unified)
        let gemma4_cfg: Value = serde_json::from_str(
            r#"{
                "architectures": ["Gemma4UnifiedForConditionalGeneration"],
                "model_type": "gemma4_unified",
                "text_config": {
                    "hidden_size": 3840,
                    "num_hidden_layers": 48,
                    "vocab_size": 262144,
                    "max_position_embeddings": 131072,
                    "intermediate_size": 15360,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 256,
                    "rope_theta": 1000000.0
                }
            }"#,
        )?;
        let gemma_adapter = ArchRegistry::resolve(None, &gemma4_cfg)?;
        assert_eq!(gemma_adapter.id(), ArchId::GEMMA2);

        // 3. SmolLM3-3B (SmolLM3ForCausalLM / smollm3 with no_rope_layers)
        let smollm3_cfg: Value = serde_json::from_str(
            r#"{
                "architectures": ["SmolLM3ForCausalLM"],
                "model_type": "smollm3",
                "hidden_size": 2048,
                "num_hidden_layers": 36,
                "vocab_size": 128256,
                "max_position_embeddings": 65536,
                "intermediate_size": 11008,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "rope_theta": 5000000.0,
                "no_rope_layer_interval": 4
            }"#,
        )?;
        let smollm_adapter = ArchRegistry::resolve(None, &smollm3_cfg)?;
        assert_eq!(smollm_adapter.id(), crate::arch::families::ARCH_ID_SMOLLM3);
        let smollm_spec = smollm_adapter.spec(&smollm3_cfg)?;
        assert_eq!(smollm_spec.dims.hidden_size, 2048);
        assert_eq!(smollm_spec.dims.num_hidden_layers, 36);
        Ok(())
    }
}
