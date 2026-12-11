//! `openbmb/MiniCPM5-15B-A2.5B` (`model_type: "minicpm5_moe"`) architecture adapter (`Track L207.B`).
//!
//! Supports:
//! - Leading dense MLP layer(s) (`first_k_dense_replace`, e.g. `1`) followed by fine-grained
//!   per-expert `MoE` (`n_routed_experts: 160`, `num_experts_per_tok: 16`, `n_shared_experts: 1`,
//!   `routed_scaling_factor: 3.66`, `gate.e_score_correction_bias`).
//! - Gated attention (`use_gated_attention: true` -> `attn_output_gate = true` with 2x `q_proj`).
//! - Optional `MiniCPM` `muP` scaling multipliers (`scale_emb`, `scale_depth`, `dim_model_base`).

pub mod namer;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind,
    MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeStyle, RoutingSpec,
    SharedExpertSpec, SigmoidGroupTopKSpec, SoftmaxTopKSpec, StreamOptions, spec::parse_hf_rope,
};
pub use namer::{MINICPM5_MOE_NAMER, MiniCpm5MoeNamer, SUFFIX_MINICPM5_EXPERT_BIAS};
use serde_json::Value;

use crate::arch::{
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, get_f32_opt, get_f64_opt, get_usize_opt, parse_positive_usize_any,
        parse_usize_opt, require_positive_usize, require_positive_usize_any,
    },
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
        detect_active_loop_feature, detect_active_mhc_feature, detect_unsupported_activation,
    },
};

/// Canonical architecture identifier for `MiniCPM5-MoE` (`"minicpm5_moe"`).
pub const ARCH_ID_MINICPM5_MOE: ArchId = ArchId::MINICPM5_MOE;
/// Canonical `HuggingFace` `model_type` for `MiniCPM5-MoE`.
pub const MODEL_TYPE_MINICPM5_MOE: &str = "minicpm5_moe";
/// Canonical `HuggingFace` architecture class for `MiniCPM5-MoE`.
pub const ARCH_TAG_MINICPM5_MOE: &str = "MiniCPM5MoeForCausalLM";
/// Alternate `HuggingFace` architecture class tag used by some `MiniCPM5-MoE` exports.
pub const ARCH_TAG_MINICPM5_CAUSAL: &str = "MiniCPM5ForCausalLM";

const DEFAULT_MINICPM5_ROPE_THETA: f64 = 5_000_000.0;
const DEFAULT_MINICPM5_RMS_NORM_EPS: f64 = 1e-6;
const DEFAULT_MINICPM5_ROUTED_SCALING: f32 = 1.0;
const DEFAULT_MINICPM5_N_GROUP: usize = 1;
const DEFAULT_MINICPM5_TOPK_GROUP: usize = 1;
const DEFAULT_MINICPM5_FIRST_K_DENSE: usize = 0;
const DEFAULT_MINICPM5_N_SHARED: usize = 1;
const UNIT_SCALE_F32: f32 = 1.0;

const FIELD_TEXT_CONFIG: &str = "text_config";
const FIELD_USE_GATED_ATTENTION: &str = "use_gated_attention";
const FIELD_ATTN_OUTPUT_GATE: &str = "attn_output_gate";
const FIELD_FIRST_K_DENSE_REPLACE: &str = "first_k_dense_replace";
const FIELD_N_ROUTED_EXPERTS: &str = "n_routed_experts";
const FIELD_NUM_EXPERTS: &str = "num_experts";
const FIELD_N_SHARED_EXPERTS: &str = "n_shared_experts";
const FIELD_NUM_EXPERTS_PER_TOK: &str = "num_experts_per_tok";
const FIELD_MOE_INTERMEDIATE_SIZE: &str = "moe_intermediate_size";
const FIELD_ROUTED_SCALING_FACTOR: &str = "routed_scaling_factor";
const FIELD_NORM_TOPK_PROB: &str = "norm_topk_prob";
const FIELD_N_GROUP: &str = "n_group";
const FIELD_TOPK_GROUP: &str = "topk_group";
const FIELD_SCALE_EMB: &str = "scale_emb";
const FIELD_SCALE_DEPTH: &str = "scale_depth";
const FIELD_DIM_MODEL_BASE: &str = "dim_model_base";
const FIELD_USE_QK_NORM: &str = "use_qk_norm";
const FIELD_QK_NORM: &str = "qk_norm";
const FIELD_ATTENTION_BIAS: &str = "attention_bias";
const FIELD_SCORING_FUNC: &str = "scoring_func";

const KNOWN_MINICPM5_MOE_FIELDS: &[&str] = &[
    "_name_or_path",
    "architectures",
    "auto_map",
    "model_type",
    "text_config",
    "hidden_size",
    "intermediate_size",
    "moe_intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "rope_scaling",
    "rope_parameters",
    "partial_rotary_factor",
    "hidden_act",
    "tie_word_embeddings",
    "n_routed_experts",
    "num_experts",
    "n_shared_experts",
    "num_shared_experts",
    "num_experts_per_tok",
    "first_k_dense_replace",
    "moe_layer_freq",
    "routed_scaling_factor",
    "norm_topk_prob",
    "n_group",
    "topk_group",
    "scoring_func",
    "topk_method",
    "router_aux_loss_coef",
    "output_router_logits",
    "use_gated_attention",
    "attn_output_gate",
    "attention_bias",
    "attention_dropout",
    "use_qk_norm",
    "qk_norm",
    "scale_emb",
    "scale_depth",
    "dim_model_base",
    "initializer_range",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "use_cache",
    "pretraining_tp",
    "dtype",
    "torch_dtype",
    "quantization",
    "quantization_config",
    "transformers_version",
];

fn is_known_field(key: &str) -> bool {
    KNOWN_MINICPM5_MOE_FIELDS.contains(&key)
}

fn is_minicpm5_moe_map(map: &serde_json::Map<String, Value>) -> bool {
    let mt_match = map
        .get(flm_common::FIELD_MODEL_TYPE)
        .and_then(Value::as_str)
        .is_some_and(|mt| mt.eq_ignore_ascii_case(MODEL_TYPE_MINICPM5_MOE));
    if mt_match {
        return true;
    }
    let has_moe_arch = map
        .get(flm_common::FIELD_ARCHITECTURES)
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|s| s.eq_ignore_ascii_case(ARCH_TAG_MINICPM5_MOE))
        });
    if has_moe_arch {
        return true;
    }
    let has_causal_arch = map
        .get(flm_common::FIELD_ARCHITECTURES)
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|s| s.eq_ignore_ascii_case(ARCH_TAG_MINICPM5_CAUSAL))
        });
    let has_routed = map
        .get(FIELD_N_ROUTED_EXPERTS)
        .or_else(|| map.get(FIELD_NUM_EXPERTS))
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 1);
    has_causal_arch && has_routed
}

fn extract_minicpm5_scaling(
    map: &serde_json::Map<String, Value>,
    dims: &Dims,
    arch: ArchId,
    quirks: &mut ArchQuirks,
) -> Result<(), ArchError> {
    if let Some(raw_emb) = map.get(FIELD_SCALE_EMB).and_then(Value::as_f64) {
        let scale_emb = flm_common::sampling::f64_to_f32_lossy(raw_emb, UNIT_SCALE_F32);
        if !scale_emb.is_finite() || scale_emb <= 0.0 {
            return Err(ArchError::ParseError {
                arch,
                err: format!("MiniCPM5 '{FIELD_SCALE_EMB}' must be finite and > 0, got {raw_emb}"),
            });
        }
        if (scale_emb - UNIT_SCALE_F32).abs() > f32::EPSILON {
            quirks.scaling_mut().embedding_multiplier = Some(scale_emb);
        }
    }
    if let Some(raw_depth) = map.get(FIELD_SCALE_DEPTH).and_then(Value::as_f64) {
        let scale_depth = flm_common::sampling::f64_to_f32_lossy(raw_depth, UNIT_SCALE_F32);
        if !scale_depth.is_finite() || scale_depth <= 0.0 {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "MiniCPM5 '{FIELD_SCALE_DEPTH}' must be finite and > 0, got {raw_depth}"
                ),
            });
        }
        let layers_sqrt = crate::modules::dim_to_f32_checked(dims.num_hidden_layers.max(1)).sqrt();
        let res_mult = scale_depth / layers_sqrt;
        if (res_mult - UNIT_SCALE_F32).abs() > f32::EPSILON {
            quirks.scaling_mut().residual_multiplier = Some(res_mult);
        }
    }
    if let Some(dim_base) = parse_usize_opt(map, FIELD_DIM_MODEL_BASE) {
        if dim_base == 0 {
            return Err(ArchError::ParseError {
                arch,
                err: format!("MiniCPM5 '{FIELD_DIM_MODEL_BASE}' must be > 0, got 0"),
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

/// Architecture adapter for `openbmb/MiniCPM5-15B-A2.5B` (`model_type: "minicpm5_moe"`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MiniCpm5MoeArch;

fn parse_minicpm5_mlp_cfgs(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
    num_hidden_layers: usize,
) -> Result<(Vec<MlpSpec>, usize, Option<u16>), ArchError> {
    let n_routed = require_positive_usize_any(map, &[FIELD_N_ROUTED_EXPERTS, "num_experts"], arch)?;
    let top_k = require_positive_usize_any(map, &[FIELD_NUM_EXPERTS_PER_TOK, "top_k"], arch)?;
    if top_k > n_routed {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{FIELD_NUM_EXPERTS_PER_TOK}' ({top_k}) cannot exceed '{FIELD_N_ROUTED_EXPERTS}' ({n_routed})"
            ),
        });
    }
    let moe_inter = require_positive_usize_any(
        map,
        &[
            FIELD_MOE_INTERMEDIATE_SIZE,
            flm_common::FIELD_INTERMEDIATE_SIZE,
        ],
        arch,
    )?;
    let n_shared = get_usize_opt(map, FIELD_N_SHARED_EXPERTS, DEFAULT_MINICPM5_N_SHARED);
    let shared = (n_shared > 0).then_some(SharedExpertSpec {
        intermediate: moe_inter.saturating_mul(n_shared),
        gated: false,
    });
    let n_group = get_usize_opt(map, FIELD_N_GROUP, DEFAULT_MINICPM5_N_GROUP);
    let topk_group = get_usize_opt(map, FIELD_TOPK_GROUP, DEFAULT_MINICPM5_TOPK_GROUP);
    if n_group == 0 || topk_group == 0 || topk_group > n_group {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "Invalid MiniCPM5-MoE group routing: n_group={n_group}, topk_group={topk_group}"
            ),
        });
    }
    let routed_scaling = get_f32_opt(
        map,
        FIELD_ROUTED_SCALING_FACTOR,
        DEFAULT_MINICPM5_ROUTED_SCALING,
    );
    if !routed_scaling.is_finite() || routed_scaling <= 0.0 {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{FIELD_ROUTED_SCALING_FACTOR}' must be finite and > 0, got {routed_scaling}"
            ),
        });
    }
    let norm_topk = get_bool_opt(map, FIELD_NORM_TOPK_PROB, true);
    let scoring_func = map
        .get(FIELD_SCORING_FUNC)
        .and_then(Value::as_str)
        .unwrap_or("sigmoid");
    let routing = if scoring_func.eq_ignore_ascii_case("softmax") {
        RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk }))
    } else if scoring_func.eq_ignore_ascii_case("sigmoid") {
        RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
            n_group,
            topk_group,
            expert_bias: true,
            scaling: routed_scaling,
            norm_topk,
        }))
    } else {
        return Err(ArchError::UnsupportedFeature {
            arch,
            feature: FIELD_SCORING_FUNC.to_owned(),
            value: scoring_func.to_owned(),
        });
    };
    let moe_spec = MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(n_routed),
        top_k: ExpertCount::new(top_k),
        shared,
        intermediate: moe_inter,
        act: ActKind::Silu,
        routing,
        layout: ExpertLayout::PerExpert,
    });

    let first_k_dense = get_usize_opt(
        map,
        FIELD_FIRST_K_DENSE_REPLACE,
        DEFAULT_MINICPM5_FIRST_K_DENSE,
    );
    if first_k_dense > num_hidden_layers {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{FIELD_FIRST_K_DENSE_REPLACE}' ({first_k_dense}) exceeds num_hidden_layers ({num_hidden_layers})"
            ),
        });
    }
    if first_k_dense > 0 {
        let dense_inter =
            parse_positive_usize_any(map, &[flm_common::FIELD_INTERMEDIATE_SIZE], arch)?
                .unwrap_or(moe_inter);
        Ok((
            vec![
                moe_spec,
                MlpSpec::Dense(DenseMlpSpec {
                    intermediate: dense_inter,
                    act: ActKind::Silu,
                }),
            ],
            first_k_dense,
            Some(1u16),
        ))
    } else {
        Ok((vec![moe_spec], first_k_dense, None))
    }
}

impl Architecture for MiniCpm5MoeArch {
    fn id(&self) -> ArchId {
        ARCH_ID_MINICPM5_MOE
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(top_map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        if let Some((field, value)) = detect_active_loop_feature(config_json)
            .or_else(|| detect_active_mhc_feature(config_json))
            .or_else(|| detect_unsupported_activation(config_json))
        {
            return Detection::Reject(RejectReason::UnsupportedField {
                field: field.to_owned(),
                value,
            });
        }
        let text_map = top_map.get(FIELD_TEXT_CONFIG).and_then(Value::as_object);
        if is_minicpm5_moe_map(top_map) || text_map.is_some_and(is_minicpm5_moe_map) {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Missing 'minicpm5_moe' model_type or 'MiniCPM5MoeForCausalLM' architecture".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let top_map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        for (key, val) in top_map {
            if !is_known_field(key) {
                return Err(ArchError::UnsupportedFeature {
                    arch,
                    feature: key.clone(),
                    value: val.to_string(),
                });
            }
        }
        let (map, top_fallback) =
            if let Some(tc) = top_map.get(FIELD_TEXT_CONFIG).and_then(Value::as_object) {
                for (key, val) in tc {
                    if !is_known_field(key) {
                        return Err(ArchError::UnsupportedFeature {
                            arch,
                            feature: key.clone(),
                            value: val.to_string(),
                        });
                    }
                }
                (tc, Some(top_map))
            } else {
                (top_map, None)
            };

        if let Some(scoring) = map.get(FIELD_SCORING_FUNC).and_then(Value::as_str)
            && !scoring.eq_ignore_ascii_case("sigmoid")
            && !scoring.eq_ignore_ascii_case("softmax")
        {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: FIELD_SCORING_FUNC.to_owned(),
                value: scoring.to_owned(),
            });
        }

        let hidden_size = require_positive_usize(map, flm_common::FIELD_HIDDEN_SIZE, arch)?;
        let num_hidden_layers =
            require_positive_usize(map, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize(map, flm_common::FIELD_VOCAB_SIZE, arch)?;
        let max_position_embeddings = extract_max_position_embeddings(map, top_fallback, arch)?;
        let tie_word_embeddings = get_bool_opt(map, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false);
        let dims = Dims {
            hidden_size,
            vocab_size,
            num_hidden_layers,
            max_position_embeddings,
            tie_word_embeddings,
        };

        let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(map, hidden_size, arch)?;
        let attn_output_gate = get_bool_opt(
            map,
            FIELD_USE_GATED_ATTENTION,
            get_bool_opt(map, FIELD_ATTN_OUTPUT_GATE, false),
        );
        let qk_norm = if get_bool_opt(
            map,
            FIELD_USE_QK_NORM,
            get_bool_opt(map, FIELD_QK_NORM, false),
        ) {
            Some(NormKind::RmsNorm)
        } else {
            None
        };
        let qkv_bias = get_bool_opt(map, FIELD_ATTENTION_BIAS, false);
        let attn_spec = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(q_heads),
            kv_heads: HeadCount::new(kv_heads),
            head_dim,
            qkv_bias,
            qk_norm,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate,
            rope_mode: GqaRopeMode::Rotary,
        });

        let (mlp_cfgs, first_k_dense, dense_cfg_idx) =
            parse_minicpm5_mlp_cfgs(map, arch, num_hidden_layers)?;

        let layers = (0..num_hidden_layers)
            .map(|idx| {
                let (mlp, mlp_cfg) = match dense_cfg_idx {
                    Some(di) if idx < first_k_dense => (MlpKind::Dense, CfgIdx::new(di)),
                    _ => (MlpKind::Moe, CfgIdx::new(0)),
                };
                LayerPlan {
                    layer_idx: LayerIdx::new(idx),
                    attention: AttentionKind::Gqa,
                    attn_cfg: CfgIdx::new(0),
                    mlp,
                    mlp_cfg,
                }
            })
            .collect();

        let rms_norm_eps = get_f64_opt(
            map,
            flm_common::FIELD_RMS_NORM_EPS,
            DEFAULT_MINICPM5_RMS_NORM_EPS,
        );
        let rope = parse_hf_rope(
            map,
            RopeStyle::Neox,
            dims.max_position_embeddings,
            Some(DEFAULT_MINICPM5_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;

        let mut quirks = ArchQuirks::for_arch(arch);
        extract_minicpm5_scaling(map, &dims, arch, &mut quirks)?;

        Ok(ModelSpec {
            arch,
            dims,
            layers,
            attn_cfgs: vec![attn_spec],
            mlp_cfgs,
            rope,
            norm: NormSpec {
                eps: rms_norm_eps,
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::StreamedExperts(StreamOptions::baseline()),
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &MINICPM5_MOE_NAMER
    }
}
