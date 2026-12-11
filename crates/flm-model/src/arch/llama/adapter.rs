//! Llama and Mistral architecture adapters.

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind,
    MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeStyle, RoutingSpec,
    Rwkv7Spec, SharedExpertSpec, SoftmaxTopKSpec, StreamOptions, WindowSize, spec::parse_hf_rope,
};
use serde_json::Value;

use crate::arch::{
    helpers::{
        explicit_hybrid_layer_is_full_attention, extract_max_position_embeddings,
        extract_quant_scheme, extract_strict_gqa_heads, get_bool_opt, get_f64_opt, get_usize_opt,
        parse_positive_usize_any, parse_usize_opt, require_positive_usize,
        require_positive_usize_any,
    },
    llama::namer::LLAMA_NAMER,
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
    },
};

/// `rope_theta` of Llama configs that omit it (the loader's historical default).
const LLAMA_DEFAULT_ROPE_THETA: f64 = 500_000.0;
/// `rope_theta` of Mistral configs that omit it (HF `MistralConfig` default).
const MISTRAL_DEFAULT_ROPE_THETA: f64 = 10_000.0;
/// Default `Llama-4` `iRoPE` interval (`no_rope_layer_interval = 4` in HF `Llama4TextConfig`).
const DEFAULT_LLAMA4_NO_ROPE_INTERVAL: usize = 4;
const DEFAULT_LLAMA_RMS_NORM_EPS: f64 = 1e-5;

const KNOWN_LLAMA_FIELDS: &[&str] = &[
    "_name_or_path",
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
    "sliding_window",
    "use_sliding_window",
    "max_window_layers",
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
    "transformers_version",
    "transformers.js_config",
    "is_llama_config",
    "rope_interleaved",
    "mlp_bias",
    "attention_bias",
    "pretraining_tp",
    "layer_types",
    "no_rope_layer_interval",
    "nope_layer_interval",
    "no_rope_layers",
    "text_config",
    "scale_emb",
    "scale_depth",
    "dim_model_base",
    "use_register_tokens",
    "num_register_tokens",
];

const KNOWN_LLAMA_VLM_WRAPPER_FIELDS: &[&str] = &[
    "vision_config",
    "image_token_id",
    "video_token_id",
    "scale_factor",
    "pixel_shuffle_factor",
    "image_seq_len",
    "use_resampler",
    "perception_config",
    "connector_config",
    "is_encoder_decoder",
    "id2label",
    "label2id",
    "return_dict",
    "output_attentions",
    "output_hidden_states",
    "problem_type",
];

const KNOWN_MOE_HYBRID_EXTRA_FIELDS: &[&str] = &[
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "n_shared_experts",
    "shared_intermediate_size",
    "shared_expert_intermediate_size",
    "routed_scaling_factor",
    "norm_topk_prob",
    "first_k_dense_replace",
    "num_dense_layers",
    "mamba_d_state",
    "mamba_d_conv",
    "mamba_expand",
    "n_heads_in_mamba",
    "hybrid_override_pattern",
    "conv_L_cache",
    "conv_bias",
    "full_attn_idxs",
    "norm_eps",
    "block_dim",
    "block_ff_dim",
    "block_multiple_of",
    "block_auto_adjust_ff_dim",
    "block_ffn_dim_multiplier",
    "use_expert_bias",
    "router_aux_loss_coef",
];

const KEY_TEXT_CONFIG: &str = "text_config";
const DEFAULT_LFM2_HYBRID_ATTN_PERIOD: usize = 4;

fn is_known_llama_field(field: &str) -> bool {
    KNOWN_LLAMA_FIELDS.contains(&field)
}

fn is_known_llama_top_field(field: &str, has_text_config: bool) -> bool {
    KNOWN_LLAMA_FIELDS.contains(&field)
        || (has_text_config && KNOWN_LLAMA_VLM_WRAPPER_FIELDS.contains(&field))
}

fn is_known_moe_hybrid_field(field: &str) -> bool {
    KNOWN_LLAMA_FIELDS.contains(&field)
        || KNOWN_LLAMA_VLM_WRAPPER_FIELDS.contains(&field)
        || KNOWN_MOE_HYBRID_EXTRA_FIELDS.contains(&field)
}

fn extract_llama_dims(
    map: &serde_json::Map<String, Value>,
    top_map: Option<&serde_json::Map<String, Value>>,
    arch: ArchId,
) -> Result<Dims, ArchError> {
    let hidden_size = require_positive_usize_any(map, &["hidden_size", "block_dim"], arch)?;
    let num_hidden_layers = require_positive_usize(map, "num_hidden_layers", arch)?;
    let vocab_size = match parse_positive_usize_any(map, &["vocab_size"], arch)? {
        Some(v) => v,
        None => match top_map {
            Some(t) => require_positive_usize(t, "vocab_size", arch)?,
            None => require_positive_usize(map, "vocab_size", arch)?,
        },
    };
    let max_position_embeddings = extract_max_position_embeddings(map, top_map, arch)?;
    let tie_word_embeddings = get_bool_opt(
        map,
        "tie_word_embeddings",
        top_map.is_some_and(|t| get_bool_opt(t, "tie_word_embeddings", false)),
    );

    Ok(Dims {
        hidden_size,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings,
        tie_word_embeddings,
    })
}

fn extract_llama_attention(
    map: &serde_json::Map<String, Value>,
    hidden_size: usize,
    arch: ArchId,
) -> Result<AttentionSpec, ArchError> {
    let (num_attention_heads, num_key_value_heads, head_dim) =
        extract_strict_gqa_heads(map, hidden_size, arch)?;
    let sliding_window =
        parse_positive_usize_any(map, &["sliding_window"], arch)?.map(WindowSize::new);
    let qkv_bias = get_bool_opt(map, "attention_bias", false);

    Ok(AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(num_attention_heads),
        kv_heads: HeadCount::new(num_key_value_heads),
        head_dim,
        qkv_bias,
        qk_norm: None,
        sliding_window,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: GqaRopeMode::Rotary,
    }))
}

const UNIT_SCALE_F32: f32 = 1.0;

fn extract_minicpm_quirks(
    map: &serde_json::Map<String, Value>,
    dims: &Dims,
    arch_id: ArchId,
    quirks: &mut ArchQuirks,
) -> Result<(), ArchError> {
    if let Some(raw_emb) = map.get("scale_emb").and_then(Value::as_f64) {
        let scale_emb = flm_common::sampling::f64_to_f32_lossy(raw_emb, UNIT_SCALE_F32);
        if !scale_emb.is_finite() || scale_emb <= 0.0 {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: format!("MiniCPM 'scale_emb' must be finite and > 0, got {raw_emb}"),
            });
        }
        if (scale_emb - UNIT_SCALE_F32).abs() > f32::EPSILON {
            quirks.scaling_mut().embedding_multiplier = Some(scale_emb);
        }
    }
    if let Some(raw_depth) = map.get("scale_depth").and_then(Value::as_f64) {
        let scale_depth = flm_common::sampling::f64_to_f32_lossy(raw_depth, UNIT_SCALE_F32);
        if !scale_depth.is_finite() || scale_depth <= 0.0 {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: format!("MiniCPM 'scale_depth' must be finite and > 0, got {raw_depth}"),
            });
        }
        let layers_sqrt = crate::modules::dim_to_f32_checked(dims.num_hidden_layers.max(1)).sqrt();
        let res_mult = scale_depth / layers_sqrt;
        if (res_mult - UNIT_SCALE_F32).abs() > f32::EPSILON {
            quirks.scaling_mut().residual_multiplier = Some(res_mult);
        }
    }
    if let Some(dim_base) = parse_usize_opt(map, "dim_model_base") {
        if dim_base == 0 {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: "MiniCPM 'dim_model_base' must be > 0, got 0".to_owned(),
            });
        }
        let logit_scale = crate::modules::dim_to_f32_checked(dim_base)
            / crate::modules::dim_to_f32_checked(dims.hidden_size.max(1));
        if (logit_scale - UNIT_SCALE_F32).abs() > f32::EPSILON {
            quirks.scaling_mut().logit_scale = Some(logit_scale);
        }
    }
    Ok(())
}

fn build_llama_layers(num_hidden_layers: usize, mlp_kind: MlpKind) -> Vec<LayerPlan> {
    (0..num_hidden_layers)
        .map(|idx| LayerPlan {
            layer_idx: LayerIdx::new(idx),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: mlp_kind,
            mlp_cfg: CfgIdx::new(0),
        })
        .collect()
}

fn extract_llama_mlps(
    map: &serde_json::Map<String, Value>,
    dims: &Dims,
    arch_id: ArchId,
    allow_moe_hybrid_fields: bool,
) -> Result<(Vec<MlpSpec>, bool, usize, u16), ArchError> {
    let explicit_inter =
        parse_positive_usize_any(map, &["intermediate_size", "block_ff_dim"], arch_id)?;
    let num_experts = match parse_positive_usize_any(
        map,
        &["num_experts", "num_local_experts", "n_routed_experts"],
        arch_id,
    )?
    .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    let first_k_dense = parse_usize_opt(map, "first_k_dense_replace")
        .or_else(|| parse_usize_opt(map, "num_dense_layers"))
        .unwrap_or(0);
    let is_moe = allow_moe_hybrid_fields && num_experts > 1;
    let (mlp_cfgs, moe_cfg_idx) = if is_moe {
        let top_k = require_positive_usize(map, "num_experts_per_tok", arch_id)?;
        if top_k > num_experts {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: format!(
                    "'num_experts_per_tok' ({top_k}) cannot exceed routed experts ({num_experts})"
                ),
            });
        }
        let Some(moe_inter) =
            parse_positive_usize_any(map, &["moe_intermediate_size"], arch_id)?.or(explicit_inter)
        else {
            return Err(ArchError::ParseError {
                arch: arch_id,
                err: "Missing required 'moe_intermediate_size' or 'intermediate_size'".to_owned(),
            });
        };
        let shared_count = get_usize_opt(map, "n_shared_experts", 0);
        let shared_explicit = parse_positive_usize_any(
            map,
            &[
                "shared_intermediate_size",
                "shared_expert_intermediate_size",
            ],
            arch_id,
        )?;
        let shared = if shared_count > 0 {
            Some(SharedExpertSpec {
                intermediate: match shared_explicit {
                    Some(v) => v,
                    None => moe_inter * shared_count,
                },
                gated: false,
            })
        } else {
            shared_explicit.map(|inter| SharedExpertSpec {
                intermediate: inter,
                gated: false,
            })
        };
        let renorm = get_bool_opt(map, "norm_topk_prob", true);
        let moe_spec = MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(num_experts),
            top_k: ExpertCount::new(top_k),
            shared,
            intermediate: moe_inter,
            act: ActKind::Silu,
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: renorm })),
            layout: ExpertLayout::Stacked,
        });
        if first_k_dense > 0
            && first_k_dense < dims.num_hidden_layers
            && let Some(dense_inter) = explicit_inter
        {
            (
                vec![
                    MlpSpec::Dense(DenseMlpSpec {
                        intermediate: dense_inter,
                        act: ActKind::Silu,
                    }),
                    moe_spec,
                ],
                1u16,
            )
        } else {
            (vec![moe_spec], 0u16)
        }
    } else {
        let intermediate = match explicit_inter {
            Some(v) => v,
            None => {
                require_positive_usize_any(map, &["intermediate_size", "block_ff_dim"], arch_id)?
            }
        };
        (
            vec![MlpSpec::Dense(DenseMlpSpec {
                intermediate,
                act: ActKind::Silu,
            })],
            0u16,
        )
    };
    Ok((mlp_cfgs, is_moe, first_k_dense, moe_cfg_idx))
}

fn build_llama_attn_and_plans(
    map: &serde_json::Map<String, Value>,
    dims: &Dims,
    arch_id: ArchId,
    attn_cfg: AttentionSpec,
    (is_moe, first_k_dense, moe_cfg_idx): (bool, usize, u16),
) -> (Vec<AttentionSpec>, Vec<LayerPlan>) {
    let is_lfm2_hybrid = arch_id == ARCH_ID_LFM2_MOE
        && (map.contains_key("conv_L_cache")
            || map.contains_key("layer_types")
            || map.contains_key("full_attn_idxs"));
    if is_lfm2_hybrid {
        let (num_heads, head_dim) = match &attn_cfg {
            AttentionSpec::Gqa(gqa) => (gqa.q_heads, gqa.head_dim),
            _ => (HeadCount::new(1), dims.hidden_size),
        };
        let rec_spec = AttentionSpec::Rwkv7(Rwkv7Spec {
            num_heads,
            head_dim,
        });
        let attn_period = parse_usize_opt(map, "full_attention_interval")
            .or_else(|| parse_usize_opt(map, "attn_layer_period"))
            .filter(|&p| p > 0)
            .unwrap_or(DEFAULT_LFM2_HYBRID_ATTN_PERIOD);
        let plans = (0..dims.num_hidden_layers)
            .map(|idx| {
                let is_full = explicit_hybrid_layer_is_full_attention(map, idx)
                    .unwrap_or_else(|| (idx + 1).is_multiple_of(attn_period));
                let (attention, attn_idx) = if is_full {
                    (AttentionKind::Gqa, CfgIdx::new(0))
                } else {
                    (AttentionKind::Rwkv7, CfgIdx::new(1))
                };
                let (mlp, mlp_idx) = if is_moe && idx >= first_k_dense {
                    (MlpKind::Moe, CfgIdx::new(moe_cfg_idx))
                } else if is_moe && moe_cfg_idx == 1 {
                    (MlpKind::Dense, CfgIdx::new(0))
                } else if is_moe {
                    (MlpKind::Moe, CfgIdx::new(0))
                } else {
                    (MlpKind::Dense, CfgIdx::new(0))
                };
                LayerPlan {
                    layer_idx: LayerIdx::new(idx),
                    attention,
                    attn_cfg: attn_idx,
                    mlp,
                    mlp_cfg: mlp_idx,
                }
            })
            .collect();
        return (vec![attn_cfg, rec_spec], plans);
    }
    if is_moe && moe_cfg_idx == 1 {
        let plans = (0..dims.num_hidden_layers)
            .map(|idx| {
                let (mlp, mlp_idx) = if idx < first_k_dense {
                    (MlpKind::Dense, CfgIdx::new(0))
                } else {
                    (MlpKind::Moe, CfgIdx::new(1))
                };
                LayerPlan {
                    layer_idx: LayerIdx::new(idx),
                    attention: AttentionKind::Gqa,
                    attn_cfg: CfgIdx::new(0),
                    mlp,
                    mlp_cfg: mlp_idx,
                }
            })
            .collect();
        return (vec![attn_cfg], plans);
    }
    let mlp_kind = if is_moe { MlpKind::Moe } else { MlpKind::Dense };
    (
        vec![attn_cfg],
        build_llama_layers(dims.num_hidden_layers, mlp_kind),
    )
}

fn parse_llama_or_moe_spec(
    arch_id: ArchId,
    config_json: &Value,
    is_mistral: bool,
    allow_moe_hybrid_fields: bool,
) -> Result<ModelSpec, ArchError> {
    let top_map = config_json
        .as_object()
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
        })?;
    let nested_text_cfg = top_map.get(KEY_TEXT_CONFIG).and_then(Value::as_object);
    let has_text_config = nested_text_cfg.is_some();

    for (key, val) in top_map {
        let known = if allow_moe_hybrid_fields {
            is_known_moe_hybrid_field(key)
        } else {
            is_known_llama_top_field(key, has_text_config)
        };
        if !known {
            return Err(ArchError::UnsupportedFeature {
                arch: arch_id,
                feature: key.clone(),
                value: val.to_string(),
            });
        }
    }

    let map = if let Some(text_cfg) = nested_text_cfg {
        for (key, val) in text_cfg {
            let known = if allow_moe_hybrid_fields {
                is_known_moe_hybrid_field(key)
            } else {
                is_known_llama_field(key)
            };
            if !known {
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

    let dims = extract_llama_dims(map, has_text_config.then_some(top_map), arch_id)?;
    let attn_cfg = extract_llama_attention(map, dims.hidden_size, arch_id)?;
    let (mlp_cfgs, is_moe, first_k_dense, moe_cfg_idx) =
        extract_llama_mlps(map, &dims, arch_id, allow_moe_hybrid_fields)?;
    let (attn_cfgs, layers) = build_llama_attn_and_plans(
        map,
        &dims,
        arch_id,
        attn_cfg,
        (is_moe, first_k_dense, moe_cfg_idx),
    );

    let rms_norm_eps = get_f64_opt(
        map,
        "rms_norm_eps",
        get_f64_opt(map, "norm_eps", DEFAULT_LLAMA_RMS_NORM_EPS),
    );
    let default_theta = if is_mistral {
        MISTRAL_DEFAULT_ROPE_THETA
    } else {
        LLAMA_DEFAULT_ROPE_THETA
    };
    let mut rope = parse_hf_rope(
        map,
        RopeStyle::Neox,
        dims.max_position_embeddings,
        Some(default_theta),
    )
    .map_err(|err| ArchError::ParseError {
        arch: arch_id,
        err: err.to_string(),
    })?;

    let mut quirks = ArchQuirks::for_arch(arch_id);
    extract_minicpm_quirks(map, &dims, arch_id, &mut quirks)?;
    if let Some(per_layer) = flm_common::spec::parse_hf_per_layer_rope(
        map,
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

    let residency = if is_moe {
        ResidencyPolicy::StreamedExperts(StreamOptions::baseline())
    } else {
        ResidencyPolicy::Resident
    };

    Ok(ModelSpec {
        arch: arch_id,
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
        residency,
        quirks,
    })
}

fn parse_llama_spec(
    arch_id: ArchId,
    config_json: &Value,
    is_mistral: bool,
) -> Result<ModelSpec, ArchError> {
    parse_llama_or_moe_spec(arch_id, config_json, is_mistral, false)
}

/// Llama architecture adapter.
#[derive(Debug)]
pub struct LlamaArch;

impl Architecture for LlamaArch {
    fn id(&self) -> ArchId {
        ArchId::LLAMA
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };

        let archs = config_json
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array);

        if let Some(a) = archs.filter(|a| !a.is_empty()) {
            let has_match = a.iter().filter_map(Value::as_str).any(|s| {
                s.contains("LlamaForCausalLM")
                    || s.contains("LLaMAForCausalLM")
                    || s.contains("Idefics3ForConditionalGeneration")
                    || s.contains("SmolVLMForConditionalGeneration")
                    || s.contains("SmolVLM2ForConditionalGeneration")
                    || s.contains("MiniCPM")
            });
            if has_match {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'LlamaForCausalLM' in architectures array".to_owned(),
            ));
        }

        let has_text_config = map
            .get(KEY_TEXT_CONFIG)
            .and_then(Value::as_object)
            .is_some();
        for (key, val) in map {
            if !is_known_llama_top_field(key, has_text_config) {
                return Detection::Reject(RejectReason::UnsupportedField {
                    field: key.clone(),
                    value: val.to_string(),
                });
            }
        }

        if let Some(model_type) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            && matches!(
                model_type,
                "llama" | "idefics3" | "smolvlm" | "smolvlm2" | "minicpm" | "minicpm3" | "minicpm5"
            )
        {
            return Detection::Claim(Confidence::Heuristic);
        }

        Detection::Reject(RejectReason::Custom(
            "No architecture tag matched".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        parse_llama_spec(self.id(), config_json, false)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// Mistral architecture adapter.
#[derive(Debug)]
pub struct MistralArch;

impl Architecture for MistralArch {
    fn id(&self) -> ArchId {
        ArchId::MISTRAL
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };

        let archs = config_json
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array);

        if let Some(a) = archs.filter(|a| !a.is_empty()) {
            let has_match = a
                .iter()
                .filter_map(Value::as_str)
                .any(|s| s.contains("MistralForCausalLM"));
            if has_match {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'MistralForCausalLM' in architectures array".to_owned(),
            ));
        }

        for (key, val) in map {
            if !is_known_llama_field(key) {
                return Detection::Reject(RejectReason::UnsupportedField {
                    field: key.clone(),
                    value: val.to_string(),
                });
            }
        }

        if let Some(model_type) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            && model_type == "mistral"
        {
            return Detection::Claim(Confidence::Heuristic);
        }

        Detection::Reject(RejectReason::Custom(
            "No architecture tag matched".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        parse_llama_spec(self.id(), config_json, true)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// Architecture ID for `Llama-4` (`"llama4"`, `L115.C.1`).
pub const ARCH_ID_LLAMA4: ArchId = ArchId("llama4");
/// Architecture ID for `Nemotron-H` (`"nemotron_h"`, `L115.C.1`).
pub const ARCH_ID_NEMOTRON_H: ArchId = ArchId("nemotron_h");
/// Architecture ID for `LFM2-MoE` (`"lfm2_moe"`, `L115.C.1`).
pub const ARCH_ID_LFM2_MOE: ArchId = ArchId("lfm2_moe");
/// Architecture ID for `GLM-4.5-MoE` (`"glm4_moe"`, `L115.C.1`).
pub const ARCH_ID_GLM4_MOE: ArchId = ArchId("glm4_moe");

/// Computes the `Llama-4` long-context temperature-tuned attention scale factor
/// $1 + \alpha \cdot \ln(1 + \lfloor\text{pos} / \text{floor\_scale}\rfloor)$ (`L115.C.1`).
#[must_use]
pub fn llama4_attn_temperature_scale(pos: usize, floor_scale: f32, attn_scale: f32) -> f32 {
    if floor_scale <= 0.0 || attn_scale <= 0.0 {
        return 1.0;
    }
    let pos_f32 = u32::try_from(pos).map_or_else(
        |_err| f32::from(u16::MAX),
        |v| {
            let [b0, b1, b2, b3] = v.to_le_bytes();
            f32::from(u16::from_le_bytes([b2, b3])) * 65_536.0_f32
                + f32::from(u16::from_le_bytes([b0, b1]))
        },
    );
    let bucket = (pos_f32 / floor_scale).floor();
    1.0 + bucket.ln_1p() * attn_scale
}

/// Whether layer `layer_idx` in `Llama-4` (`iRoPE`) is a `NoPE` (non-rotary) full-context attention layer (`L115.C.1`).
#[must_use]
pub const fn llama4_is_nope_layer(layer_idx: usize, no_rope_layer_interval: usize) -> bool {
    no_rope_layer_interval > 0 && (layer_idx + 1).is_multiple_of(no_rope_layer_interval)
}

fn detect_by_tags(
    config_json: &Value,
    arch_substr: &str,
    model_type_tag: &str,
    confidence: Confidence,
) -> Detection {
    let Some(map) = config_json.as_object() else {
        return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
    };
    if let Some(archs) = config_json
        .get(flm_common::FIELD_ARCHITECTURES)
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        && archs
            .iter()
            .filter_map(Value::as_str)
            .any(|s| s.contains(arch_substr))
    {
        return Detection::Claim(confidence);
    }
    if let Some(mt) = map
        .get(flm_common::FIELD_MODEL_TYPE)
        .and_then(Value::as_str)
        && mt.eq_ignore_ascii_case(model_type_tag)
    {
        return Detection::Claim(confidence);
    }
    Detection::Reject(RejectReason::MismatchedArchitecture(format!(
        "Missing '{arch_substr}' or model_type='{model_type_tag}'"
    )))
}

fn llama4_config_is_nope_layer(map: &serde_json::Map<String, Value>, layer_idx: usize) -> bool {
    if let Some(arr) = map.get("no_rope_layers").and_then(Value::as_array)
        && let Some(flag) = arr.get(layer_idx)
    {
        return flag.as_u64() == Some(0) || flag.as_bool() == Some(true);
    }
    let interval = parse_usize_opt(map, "no_rope_layer_interval")
        .or_else(|| parse_usize_opt(map, "nope_layer_interval"))
        .unwrap_or(DEFAULT_LLAMA4_NO_ROPE_INTERVAL);
    llama4_is_nope_layer(layer_idx, interval)
}

/// `Llama-4` architecture adapter (`iRoPE` interleaved `NoPE` layers + temperature-tuned attention, `L115.C.1`).
#[derive(Debug)]
pub struct Llama4Arch;

impl Architecture for Llama4Arch {
    fn id(&self) -> ArchId {
        ARCH_ID_LLAMA4
    }
    fn detect(&self, config_json: &Value) -> Detection {
        detect_by_tags(config_json, "Llama4", "llama4", Confidence::Heuristic)
    }
    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let effective_value = config_json
            .as_object()
            .and_then(|m| m.get("text_config"))
            .filter(|v| v.is_object())
            .unwrap_or(config_json);
        let mut spec = parse_llama_or_moe_spec(self.id(), effective_value, false, true)?;
        let Some(eff_map) = effective_value.as_object() else {
            return Ok(spec);
        };
        if let Some(AttentionSpec::Gqa(base_gqa)) = spec.attn_cfgs.first().cloned()
            && (0..spec.dims.num_hidden_layers).any(|idx| llama4_config_is_nope_layer(eff_map, idx))
        {
            let mut nope_gqa = base_gqa;
            nope_gqa.sliding_window = None;
            nope_gqa.rope_mode = GqaRopeMode::NoPositionalEncoding;
            spec.attn_cfgs.push(AttentionSpec::Gqa(nope_gqa));
            for plan in &mut spec.layers {
                if llama4_config_is_nope_layer(eff_map, plan.layer_idx.get()) {
                    plan.attn_cfg = CfgIdx::new(1);
                }
            }
        }
        Ok(spec)
    }
    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// `Nemotron-H` hybrid Mamba2 + GQA + MoE architecture adapter (`L115.C.1`).
#[derive(Debug)]
pub struct NemotronHArch;

impl Architecture for NemotronHArch {
    fn id(&self) -> ArchId {
        ARCH_ID_NEMOTRON_H
    }
    fn detect(&self, config_json: &Value) -> Detection {
        detect_by_tags(
            config_json,
            "NemotronH",
            "nemotron_h",
            Confidence::Heuristic,
        )
    }
    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        parse_llama_or_moe_spec(self.id(), config_json, false, true)
    }
    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// `LFM2-MoE` hybrid architecture adapter (`L115.C.1`).
#[derive(Debug)]
pub struct Lfm2MoeArch;

impl Architecture for Lfm2MoeArch {
    fn id(&self) -> ArchId {
        ARCH_ID_LFM2_MOE
    }
    fn detect(&self, config_json: &Value) -> Detection {
        detect_by_tags(config_json, "Lfm2Moe", "lfm2_moe", Confidence::Heuristic)
    }
    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        parse_llama_or_moe_spec(self.id(), config_json, false, true)
    }
    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// `GLM-4.5-MoE` architecture adapter (`L115.C.1`).
#[derive(Debug)]
pub struct Glm4MoeArch;

impl Architecture for Glm4MoeArch {
    fn id(&self) -> ArchId {
        ARCH_ID_GLM4_MOE
    }
    fn detect(&self, config_json: &Value) -> Detection {
        if let Some(map) = config_json.as_object() {
            if let Some(mt) = map
                .get(flm_common::FIELD_MODEL_TYPE)
                .and_then(Value::as_str)
            {
                if mt.eq_ignore_ascii_case(crate::arch::deepseek::MODEL_TYPE_GLM4_MOE_LITE) {
                    return Detection::Reject(RejectReason::MismatchedArchitecture(format!(
                        "'{}' uses MLA and is handled by DeepSeekArch",
                        crate::arch::deepseek::MODEL_TYPE_GLM4_MOE_LITE
                    )));
                }
                if mt.eq_ignore_ascii_case("glm4_moe") || mt.eq_ignore_ascii_case("glm4-moe") {
                    return Detection::Claim(Confidence::Exact);
                }
            }
            if map
                .get(flm_common::FIELD_ARCHITECTURES)
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter().filter_map(Value::as_str).any(|s| {
                        s.eq_ignore_ascii_case(crate::arch::deepseek::ARCH_TAG_GLM4_MOE_LITE)
                    })
                })
            {
                return Detection::Reject(RejectReason::MismatchedArchitecture(format!(
                    "'{}' uses MLA and is handled by DeepSeekArch",
                    crate::arch::deepseek::ARCH_TAG_GLM4_MOE_LITE
                )));
            }
        }
        detect_by_tags(config_json, "Glm4Moe", "glm4_moe", Confidence::Exact)
    }
    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        parse_llama_or_moe_spec(self.id(), config_json, false, true)
    }
    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}
