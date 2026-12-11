//! Gemma and `Gemma2` architecture adapters (Gemma `RMSNorm`, tied embeddings, logit softcapping).

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec,
    ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    RoutingSpec, SharedExpertSpec, SoftmaxTopKSpec, StreamOptions, WindowSize,
};
use serde_json::Value;

use crate::arch::{
    gemma::namer::GEMMA_NAMER,
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, get_f32_opt, get_f64_opt, get_usize_opt, parse_positive_usize_any,
        parse_usize_opt, require_positive_usize, require_positive_usize_any,
    },
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
    },
};

const KNOWN_GEMMA_FIELDS: &[&str] = &[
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
    "rope_local_base_freq",
    "max_position_embeddings",
    "tie_word_embeddings",
    "hidden_act",
    "hidden_activation",
    "quantization",
    "dtype",
    "torch_dtype",
    "sliding_window",
    "sliding_window_size",
    "sliding_window_pattern",
    "attn_logit_softcapping",
    "final_logit_softcapping",
    "query_pre_attn_scalar",
    "attention_dropout",
    "embedding_dropout",
    "output_dropout",
    "initializer_range",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "use_cache",
    "cache_implementation",
    "rope_scaling",
    "quantization_config",
    "transformers_version",
    "text_config",
    "vision_config",
    "audio_config",
    "mm_tokens_per_image",
    "boi_token_index",
    "eoi_token_index",
    "image_token_index",
    "attention_bias",
    "layer_types",
    "per_layer_input_dim",
    "ple_dim",
    "vocab_size_per_layer_input",
    "hidden_size_per_layer_input",
    "num_global_key_value_heads",
    "global_head_dim",
    "enable_moe_block",
    "num_experts",
    "num_local_experts",
    "top_k_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "expert_intermediate_size",
    "shared_expert_intermediate_size",
    "norm_topk_prob",
    "routed_scaling_factor",
    "router_jitter_noise",
    "router_aux_loss_coef",
    "use_shared_expert",
    "attention_k_eq_v",
    "num_kv_shared_layers",
    "rope_parameters",
    "use_bidirectional_attention",
    "use_double_wide_mlp",
    "audio_token_id",
    "boa_token_id",
    "boi_token_id",
    "do_sample",
    "eoa_token_id",
    "eoa_token_index",
    "eoi_token_id",
    "generation_config",
    "id2label",
    "image_token_id",
    "is_encoder_decoder",
    "label2id",
    "output_attentions",
    "output_hidden_states",
    "problem_type",
    "return_dict",
    "temperature",
    "top_k",
    "top_p",
    "video_token_id",
    "vision_soft_tokens_per_image",
    "qk_norm",
];

const DEFAULT_GEMMA3_SLIDING_WINDOW_PATTERN: usize = 6;
const DEFAULT_GEMMA_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_PROPORTIONAL_ROTARY_FACTOR: f64 = 0.25;
const DEFAULT_GEMMA4_TOP_K_EXPERTS: usize = 8;
const KEY_FULL_ATTENTION: &str = "full_attention";
const KEY_ROPE_THETA: &str = "rope_theta";
const ROPE_TYPE_PROPORTIONAL: &str = "proportional";
const KEY_USE_DOUBLE_WIDE_MLP: &str = "use_double_wide_mlp";
const KEY_NUM_KV_SHARED_LAYERS: &str = "num_kv_shared_layers";
const KEY_ENABLE_MOE_BLOCK: &str = "enable_moe_block";
const KEY_NORM_TOPK_PROB: &str = "norm_topk_prob";

#[derive(Debug, Default, Clone, serde::Deserialize)]
struct GemmaRopeSectionConfig {
    rope_theta: Option<f64>,
    rope_type: Option<String>,
    partial_rotary_factor: Option<f64>,
}

#[derive(Debug, Default, Clone, serde::Deserialize)]
struct GemmaRopeParametersConfig {
    full_attention: Option<GemmaRopeSectionConfig>,
    sliding_attention: Option<GemmaRopeSectionConfig>,
}

#[derive(Debug, Default, Clone, serde::Deserialize)]
struct GemmaTextConfigSubset {
    rope_theta: Option<f64>,
    rope_local_base_freq: Option<f64>,
    sliding_window_pattern: Option<usize>,
    layer_types: Option<Vec<String>>,
    rope_parameters: Option<GemmaRopeParametersConfig>,
}

#[derive(Debug, Default, Clone, serde::Deserialize)]
struct GemmaConfigEnvelope {
    text_config: Option<GemmaTextConfigSubset>,
    #[serde(flatten)]
    top: GemmaTextConfigSubset,
}

impl GemmaConfigEnvelope {
    fn effective(&self) -> &GemmaTextConfigSubset {
        self.text_config.as_ref().unwrap_or(&self.top)
    }
}

fn parse_gemma_config_subset(config_json: &Value) -> Option<GemmaConfigEnvelope> {
    match serde_json::from_value::<GemmaConfigEnvelope>(config_json.clone()) {
        Ok(parsed) => Some(parsed),
        Err(err) => {
            tracing::debug!(error = %err, "Failed to deserialize typed Gemma RoPE subset");
            None
        }
    }
}

fn is_gemma_subset_layer_full_attention(cfg: &GemmaTextConfigSubset, layer_idx: usize) -> bool {
    let pattern = cfg
        .sliding_window_pattern
        .unwrap_or(DEFAULT_GEMMA3_SLIDING_WINDOW_PATTERN)
        .max(1);
    cfg.layer_types
        .as_ref()
        .and_then(|arr| arr.get(layer_idx))
        .map_or_else(
            || (layer_idx + 1).is_multiple_of(pattern),
            |s| s == KEY_FULL_ATTENTION,
        )
}

/// Resolve the per-layer `RoPE` base frequency for `Gemma-3` / `Gemma-3n` / `Gemma-4`.
#[must_use]
pub fn gemma_layer_rope_theta(config_json: &Value, layer_idx: usize) -> f64 {
    let Some(env) = parse_gemma_config_subset(config_json) else {
        return DEFAULT_GEMMA_ROPE_THETA;
    };
    let cfg = env.effective();
    let fallback_global = cfg.rope_theta.unwrap_or(DEFAULT_GEMMA_ROPE_THETA);
    let global_theta = cfg
        .rope_parameters
        .as_ref()
        .and_then(|rp| rp.full_attention.as_ref())
        .and_then(|sec| sec.rope_theta)
        .unwrap_or(fallback_global);
    let fallback_local = cfg.rope_local_base_freq.unwrap_or(global_theta);
    let local_theta = cfg
        .rope_parameters
        .as_ref()
        .and_then(|rp| rp.sliding_attention.as_ref())
        .and_then(|sec| sec.rope_theta)
        .unwrap_or(fallback_local);
    if is_gemma_subset_layer_full_attention(cfg, layer_idx) {
        global_theta
    } else {
        local_theta
    }
}

/// Resolve the per-layer proportional `RoPE` rotary factor for `Gemma-4` layers.
#[must_use]
pub fn gemma_layer_proportional_rope_factor(config_json: &Value, layer_idx: usize) -> Option<f64> {
    let env = parse_gemma_config_subset(config_json)?;
    let cfg = env.effective();
    let is_full = is_gemma_subset_layer_full_attention(cfg, layer_idx);
    let section = cfg.rope_parameters.as_ref().and_then(|rp| {
        if is_full {
            rp.full_attention.as_ref()
        } else {
            rp.sliding_attention.as_ref()
        }
    });
    if let Some(sec) = section {
        if sec.rope_type.as_deref() == Some(ROPE_TYPE_PROPORTIONAL) {
            return Some(
                sec.partial_rotary_factor
                    .unwrap_or(DEFAULT_PROPORTIONAL_ROTARY_FACTOR),
            );
        }
        return None;
    }
    is_full.then_some(DEFAULT_PROPORTIONAL_ROTARY_FACTOR)
}

fn is_known_gemma_field(field: &str) -> bool {
    KNOWN_GEMMA_FIELDS.contains(&field)
}

fn extract_gemma_dims(
    map: &serde_json::Map<String, Value>,
    top_map: Option<&serde_json::Map<String, Value>>,
    arch: ArchId,
) -> Result<Dims, ArchError> {
    let hidden_size = require_positive_usize(map, "hidden_size", arch)?;
    let vocab_size = match parse_positive_usize_any(map, &["vocab_size"], arch)? {
        Some(v) => v,
        None => match top_map {
            Some(t) => require_positive_usize(t, "vocab_size", arch)?,
            None => require_positive_usize(map, "vocab_size", arch)?,
        },
    };
    let num_hidden_layers = require_positive_usize(map, "num_hidden_layers", arch)?;
    let max_position_embeddings = extract_max_position_embeddings(map, top_map, arch)?;
    let tie_word_embeddings = get_bool_opt(map, "tie_word_embeddings", true);

    Ok(Dims {
        hidden_size,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings,
        tie_word_embeddings,
    })
}

fn extract_gemma_attentions(
    map: &serde_json::Map<String, Value>,
    hidden_size: usize,
    qk_norm: Option<NormKind>,
    arch: ArchId,
) -> Result<Vec<AttentionSpec>, ArchError> {
    let (num_attention_heads, num_key_value_heads, head_dim) =
        extract_strict_gqa_heads(map, hidden_size, arch)?;
    let sliding_window =
        parse_positive_usize_any(map, &["sliding_window"], arch)?.map(WindowSize::new);

    let logit_softcap = if map.get("attn_logit_softcapping").is_some() {
        Some(get_f32_opt(map, "attn_logit_softcapping", 0.0))
    } else {
        None
    };

    let sliding_spec = AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(num_attention_heads),
        kv_heads: HeadCount::new(num_key_value_heads),
        head_dim,
        qkv_bias: false,
        qk_norm,
        sliding_window,
        logit_softcap,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    });

    let explicit_global_hd = parse_positive_usize_any(map, &["global_head_dim"], arch)?;
    let has_dual_local_global = explicit_global_hd.is_some()
        || (sliding_window.is_some()
            && (map.get("sliding_window_pattern").is_some()
                || map.get("rope_local_base_freq").is_some()
                || map.get("layer_types").is_some()));

    if has_dual_local_global {
        let global_head_dim = match explicit_global_hd {
            Some(hd) => hd,
            None => head_dim,
        };
        let global_kv_heads = match parse_positive_usize_any(
            map,
            &["num_global_key_value_heads"],
            arch,
        )? {
            Some(kv) => {
                if !num_attention_heads.is_multiple_of(kv) {
                    return Err(ArchError::ParseError {
                        arch,
                        err: format!(
                            "'num_attention_heads' ({num_attention_heads}) must be divisible by 'num_global_key_value_heads' ({kv})"
                        ),
                    });
                }
                kv
            }
            None => num_key_value_heads,
        };
        let full_spec = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(num_attention_heads),
            kv_heads: HeadCount::new(global_kv_heads),
            head_dim: global_head_dim,
            qkv_bias: false,
            qk_norm,
            sliding_window: None,
            logit_softcap,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        });
        Ok(vec![sliding_spec, full_spec])
    } else {
        Ok(vec![sliding_spec])
    }
}

fn extract_gemma_mlps(
    map: &serde_json::Map<String, Value>,
    is_gemma2: bool,
    arch: ArchId,
) -> Result<(Vec<MlpSpec>, bool), ArchError> {
    let intermediate = require_positive_usize(map, "intermediate_size", arch)?;
    let act = if is_gemma2 {
        ActKind::GeluTanh
    } else {
        ActKind::Gelu
    };

    if get_bool_opt(map, KEY_ENABLE_MOE_BLOCK, false) {
        let n_routed =
            require_positive_usize_any(map, &["num_experts", "num_local_experts"], arch)?;
        let top_k =
            match parse_positive_usize_any(map, &["top_k_experts", "num_experts_per_tok"], arch)? {
                Some(k) => k,
                None => DEFAULT_GEMMA4_TOP_K_EXPERTS.min(n_routed),
            };
        if top_k > n_routed {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'top_k_experts' ({top_k}) cannot exceed 'num_experts' ({n_routed})"),
            });
        }
        let moe_intermediate = parse_positive_usize_any(
            map,
            &["moe_intermediate_size", "expert_intermediate_size"],
            arch,
        )?
        .unwrap_or(intermediate);
        let shared_intermediate =
            parse_positive_usize_any(map, &["shared_expert_intermediate_size"], arch)?
                .unwrap_or(intermediate);
        let norm_topk = get_bool_opt(map, KEY_NORM_TOPK_PROB, true);
        let moe_spec = MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(n_routed),
            top_k: ExpertCount::new(top_k),
            shared: Some(SharedExpertSpec {
                intermediate: shared_intermediate,
                gated: false,
            }),
            intermediate: moe_intermediate,
            act,
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk })),
            layout: ExpertLayout::Stacked,
        });
        return Ok((vec![moe_spec], true));
    }

    let base = MlpSpec::Dense(DenseMlpSpec { intermediate, act });
    let has_double_wide = get_bool_opt(map, KEY_USE_DOUBLE_WIDE_MLP, false)
        && parse_usize_opt(map, KEY_NUM_KV_SHARED_LAYERS).is_some_and(|n| n > 0);
    if has_double_wide {
        Ok((
            vec![
                base,
                MlpSpec::Dense(DenseMlpSpec {
                    intermediate: intermediate.saturating_mul(2),
                    act,
                }),
            ],
            false,
        ))
    } else {
        Ok((vec![base], false))
    }
}

fn build_gemma_layers(
    map: &serde_json::Map<String, Value>,
    num_hidden_layers: usize,
    has_full_attn_cfg: bool,
    has_double_wide_mlp: bool,
    is_moe_block: bool,
) -> Vec<LayerPlan> {
    let layer_types = map.get("layer_types").and_then(Value::as_array);
    let pattern = parse_usize_opt(map, "sliding_window_pattern")
        .unwrap_or(DEFAULT_GEMMA3_SLIDING_WINDOW_PATTERN)
        .max(1);
    let num_kv_shared = get_usize_opt(map, KEY_NUM_KV_SHARED_LAYERS, 0);
    let kv_shared_start = num_hidden_layers.saturating_sub(num_kv_shared);
    (0..num_hidden_layers)
        .map(|idx| {
            let is_full = has_full_attn_cfg
                && layer_types
                    .and_then(|arr| arr.get(idx))
                    .and_then(Value::as_str)
                    .map_or_else(
                        || (idx + 1).is_multiple_of(pattern),
                        |s| s == KEY_FULL_ATTENTION,
                    );
            let (mlp, mlp_cfg) = if is_moe_block {
                (MlpKind::Moe, CfgIdx::new(0))
            } else {
                let is_double_wide = has_double_wide_mlp && idx >= kv_shared_start;
                (MlpKind::Dense, CfgIdx::new(u16::from(is_double_wide)))
            };
            LayerPlan {
                layer_idx: LayerIdx::new(idx),
                attention: AttentionKind::Gqa,
                attn_cfg: CfgIdx::new(u16::from(is_full)),
                mlp,
                mlp_cfg,
            }
        })
        .collect()
}

fn parse_gemma_spec(
    arch_id: ArchId,
    config_json: &Value,
    is_gemma2: bool,
) -> Result<ModelSpec, ArchError> {
    let top_map = config_json
        .as_object()
        .ok_or_else(|| ArchError::ParseError {
            arch: arch_id,
            err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
        })?;

    for (key, val) in top_map {
        if !is_known_gemma_field(key) {
            return Err(ArchError::UnsupportedFeature {
                arch: arch_id,
                feature: key.clone(),
                value: val.to_string(),
            });
        }
    }

    let map = if let Some(text_cfg) = top_map.get("text_config").and_then(Value::as_object) {
        for (key, val) in text_cfg {
            if !is_known_gemma_field(key) {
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

    let is_gemma4 = top_map
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|s| s.starts_with("gemma4"))
        || map
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("gemma4"));
    let is_gemma3_or_4 = is_gemma4
        || top_map
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("gemma3"))
        || map
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("gemma3"))
        || map.get("rope_local_base_freq").is_some();
    let norm_kind = if is_gemma4 {
        NormKind::RmsNorm
    } else {
        NormKind::GemmaRmsNorm
    };
    let qk_norm = if get_bool_opt(map, "qk_norm", is_gemma3_or_4) {
        Some(norm_kind)
    } else {
        None
    };

    let dims = extract_gemma_dims(map, Some(top_map), arch_id)?;
    let attn_cfgs = extract_gemma_attentions(map, dims.hidden_size, qk_norm, arch_id)?;
    let (mlp_cfgs, is_moe_block) = extract_gemma_mlps(map, is_gemma2, arch_id)?;
    let layers = build_gemma_layers(
        map,
        dims.num_hidden_layers,
        attn_cfgs.len() > 1,
        !is_moe_block && mlp_cfgs.len() > 1,
        is_moe_block,
    );

    let rms_norm_eps = get_f64_opt(map, "rms_norm_eps", 1e-6);
    let rope_theta = parse_gemma_config_subset(config_json)
        .and_then(|env| {
            env.effective()
                .rope_parameters
                .as_ref()
                .and_then(|rp| rp.full_attention.as_ref())
                .and_then(|sec| sec.rope_theta)
        })
        .unwrap_or_else(|| get_f64_opt(map, KEY_ROPE_THETA, DEFAULT_GEMMA_ROPE_THETA));

    let residency = if is_moe_block {
        ResidencyPolicy::StreamedExperts(StreamOptions::baseline())
    } else {
        ResidencyPolicy::Resident
    };

    let mut quirks = ArchQuirks::for_arch(arch_id);
    if is_gemma4 {
        let attention_k_eq_v = get_bool_opt(map, "attention_k_eq_v", false);
        let global_head_dim = parse_positive_usize_any(map, &["global_head_dim"], arch_id)?
            .unwrap_or_else(|| {
                attn_cfgs
                    .last()
                    .and_then(|a| match a {
                        AttentionSpec::Gqa(g) => Some(g.head_dim),
                        _ => None,
                    })
                    .unwrap_or(dims.hidden_size)
            });
        let hidden_size_per_layer_input = get_usize_opt(map, "hidden_size_per_layer_input", 0);
        let num_kv_shared_layers = get_usize_opt(map, KEY_NUM_KV_SHARED_LAYERS, 0);
        let final_logit_softcapping = map
            .get("final_logit_softcapping")
            .and_then(Value::as_f64)
            .filter(|&v| v.is_finite() && v > 0.0)
            .map(|v| flm_common::sampling::f64_to_f32_lossy(v, 0.0));
        quirks.extensions_mut().gemma4_unified = Some(flm_common::spec::Gemma4UnifiedSpec {
            attention_k_eq_v,
            global_head_dim,
            hidden_size_per_layer_input,
            num_kv_shared_layers,
            final_logit_softcapping,
        });
    }

    Ok(ModelSpec {
        arch: arch_id,
        dims,
        layers,
        attn_cfgs,
        mlp_cfgs,
        rope: RopeSpec {
            theta: rope_theta,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: rms_norm_eps,
            kind: norm_kind,
        },
        quant: extract_quant_scheme(config_json),
        residency,
        quirks,
    })
}

/// Gemma architecture adapter.
#[derive(Debug)]
pub struct GemmaArch;

impl Architecture for GemmaArch {
    fn id(&self) -> ArchId {
        ArchId::GEMMA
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
                .any(|s| s == "GemmaForCausalLM");
            if has_match {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'GemmaForCausalLM' in architectures array".to_owned(),
            ));
        }

        for (key, val) in map {
            if !is_known_gemma_field(key) {
                return Detection::Reject(RejectReason::UnsupportedField {
                    field: key.clone(),
                    value: val.to_string(),
                });
            }
        }

        if let Some(model_type) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            && model_type == "gemma"
        {
            return Detection::Claim(Confidence::Heuristic);
        }

        Detection::Reject(RejectReason::Custom(
            "No architecture tag matched".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        parse_gemma_spec(self.id(), config_json, false)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &GEMMA_NAMER
    }
}

/// `Gemma2` / `Gemma3` architecture adapter.
#[derive(Debug)]
pub struct Gemma2Arch;

impl Architecture for Gemma2Arch {
    fn id(&self) -> ArchId {
        ArchId::GEMMA2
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
                s == "Gemma2ForCausalLM"
                    || s == "Gemma3ForCausalLM"
                    || s == "Gemma3ForConditionalGeneration"
                    || s == "Gemma3nForCausalLM"
                    || s == "Gemma3nForConditionalGeneration"
                    || s == "Gemma4ForCausalLM"
                    || s == "Gemma4ForConditionalGeneration"
                    || s == "Gemma4UnifiedForCausalLM"
                    || s == "Gemma4UnifiedForConditionalGeneration"
            });
            if has_match {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'Gemma2ForCausalLM' / 'Gemma3ForCausalLM' in architectures array"
                    .to_owned(),
            ));
        }

        for (key, val) in map {
            if !is_known_gemma_field(key) {
                return Detection::Reject(RejectReason::UnsupportedField {
                    field: key.clone(),
                    value: val.to_string(),
                });
            }
        }

        if let Some(model_type) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            && (model_type == "gemma2"
                || model_type == "gemma3"
                || model_type == "gemma3_text"
                || model_type == "gemma3n"
                || model_type == "gemma3n_text"
                || model_type == "gemma4"
                || model_type == "gemma4_text"
                || model_type == "gemma4_unified"
                || model_type == "gemma4_unified_text")
        {
            return Detection::Claim(Confidence::Heuristic);
        }

        Detection::Reject(RejectReason::Custom(
            "No architecture tag matched".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        parse_gemma_spec(self.id(), config_json, true)
    }

    fn namer(&self) -> &dyn TensorNamer {
        &GEMMA_NAMER
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_gemma_and_gemma2_detect_spec_and_rope_theta() {
        let cfg = json!({
            "architectures": ["Gemma3ForCausalLM"],
            "model_type": "gemma3_text",
            "hidden_size": 128,
            "num_hidden_layers": 6,
            "vocab_size": 262_144,
            "intermediate_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "sliding_window": 512,
            "sliding_window_pattern": 6,
            "rope_theta": 1_000_000.0,
            "rope_local_base_freq": 10000.0,
            "max_position_embeddings": 8192
        });
        assert_eq!(Gemma2Arch.detect(&cfg), Detection::Claim(Confidence::Exact));
        let spec = Gemma2Arch
            .spec(&cfg)
            .expect("Gemma2Arch::spec should succeed");
        assert_eq!(spec.arch, ArchId::GEMMA2);
        assert_eq!(spec.attn_cfgs.len(), 2);
        assert_eq!(spec.layers.len(), 6);
        assert!((gemma_layer_rope_theta(&cfg, 0) - 10_000.0).abs() < f64::EPSILON);
        assert!((gemma_layer_rope_theta(&cfg, 5) - 1_000_000.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_gemma4_e2b_rope_parameters_and_double_wide_mlp() {
        let cfg = json!({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 1536,
                "num_hidden_layers": 35,
                "vocab_size": 262_144,
                "intermediate_size": 6144,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "global_head_dim": 512,
                "num_global_key_value_heads": 2,
                "sliding_window": 512,
                "max_position_embeddings": 131_072,
                "hidden_size_per_layer_input": 256,
                "vocab_size_per_layer_input": 262_144,
                "use_double_wide_mlp": true,
                "num_kv_shared_layers": 20,
                "layer_types": [
                    "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                    "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                    "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                    "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                    "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                    "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                    "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
                ],
                "rope_parameters": {
                    "full_attention": {
                        "rope_theta": 1_000_000.0,
                        "rope_type": "proportional",
                        "partial_rotary_factor": 0.25
                    },
                    "sliding_attention": {
                        "rope_theta": 10_000.0,
                        "rope_type": "default"
                    }
                }
            }
        });
        assert_eq!(Gemma2Arch.detect(&cfg), Detection::Claim(Confidence::Exact));
        let spec = Gemma2Arch
            .spec(&cfg)
            .expect("Gemma2Arch::spec should succeed for Gemma-4-E2B");
        assert_eq!(spec.mlp_cfgs.len(), 2);
        assert_eq!(spec.layers.len(), 35);
        assert_eq!(spec.layers[14].mlp_cfg.get(), 0);
        assert_eq!(spec.layers[15].mlp_cfg.get(), 1);
        assert_eq!(spec.layers[34].mlp_cfg.get(), 1);
        assert!((gemma_layer_rope_theta(&cfg, 0) - 10_000.0).abs() < f64::EPSILON);
        assert!((gemma_layer_rope_theta(&cfg, 4) - 1_000_000.0).abs() < f64::EPSILON);
        assert_eq!(gemma_layer_proportional_rope_factor(&cfg, 0), None);
        assert_eq!(gemma_layer_proportional_rope_factor(&cfg, 4), Some(0.25));
    }
}
