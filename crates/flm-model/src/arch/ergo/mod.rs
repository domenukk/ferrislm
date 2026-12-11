//! `Amazon-FMR/Ergo` (`model_type: "ergo"`) architecture adapter (`Track L207.B`).
//!
//! Supports:
//! - Hybrid local sliding-window (`local_attention_window: 512`) and periodic global attention
//!   (`global_attention_every_n_layers: 4`) with per-head `q_norm` / `k_norm` and fused `wqkv`.
//! - Leading dense block(s) (`num_dense_blocks`, `first_dense_intermediate_size`) with fused `up`
//!   projection followed by `256x8` `sigmoid_topk` `MoE` (`moe_routed_scaling_factor`,
//!   `moe_expert_output_rms_norm: true`, shared expert, native `MXFP4` `up_proj` + `up_proj_scale`).
//! - Pre/post sandwich norms plus learnable `post_attention_residual.scale` and
//!   `post_ffn_residual.scale` residual multipliers.

pub mod namer;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind,
    MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeStyle, RoutingSpec,
    SharedExpertSpec, SigmoidGroupTopKSpec, SoftmaxTopKSpec, StreamOptions, WindowSize,
    spec::{ErgoExtensionSpec, parse_hf_rope},
};
pub use namer::{
    ERGO_NAMER, ErgoNamer, PATTERN_ERGO_EMBED_TOKENS, PATTERN_ERGO_FINAL_NORM,
    PATTERN_ERGO_LM_HEAD, PREFIX_ERGO_LAYERS,
};
use serde_json::Value;

use crate::arch::{
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, get_f32_opt, get_f64_opt, get_usize_opt, parse_positive_usize_any,
        require_positive_usize, require_positive_usize_any,
    },
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
        detect_active_loop_feature, detect_active_mhc_feature, detect_unsupported_activation,
    },
};

/// Canonical architecture identifier for `Amazon-FMR/Ergo` (`"ergo"`).
pub const ARCH_ID_ERGO: ArchId = ArchId::ERGO;
/// Canonical `HuggingFace` `model_type` for `Ergo`.
pub const MODEL_TYPE_ERGO: &str = "ergo";
/// Canonical `HuggingFace` architecture class tag for `Ergo`.
pub const ARCH_TAG_ERGO: &str = "ErgoForCausalLM";

const DEFAULT_ERGO_ROPE_THETA: f64 = 1_000_000.0;
const DEFAULT_ERGO_RMS_NORM_EPS: f64 = 1e-12;
const DEFAULT_ERGO_NUM_DENSE_BLOCKS: usize = 1;
const DEFAULT_ERGO_GLOBAL_ATTN_PERIOD: usize = 4;
const DEFAULT_ERGO_ROUTED_SCALING: f32 = 1.0;
const ROUTING_METHOD_SIGMOID_TOPK: &str = "sigmoid_topk";
const ROUTING_METHOD_SOFTMAX_TOPK: &str = "softmax_topk";

const FIELD_FIRST_DENSE_INTER: &str = "first_dense_intermediate_size";
const FIELD_MOE_INTER: &str = "moe_intermediate_size";
const FIELD_SHARED_INTER: &str = "shared_intermediate_size";
const FIELD_NUM_DENSE_BLOCKS: &str = "num_dense_blocks";
const FIELD_NUM_EXPERTS: &str = "num_experts";
const FIELD_NUM_EXPERTS_PER_TOK: &str = "num_experts_per_tok";
const FIELD_MOE_ROUTING_METHOD: &str = "moe_routing_method";
const FIELD_MOE_ROUTED_SCALING: &str = "moe_routed_scaling_factor";
const FIELD_MOE_EXPERT_OUTPUT_RMS_NORM: &str = "moe_expert_output_rms_norm";
const FIELD_GLOBAL_ATTN_EVERY_N: &str = "global_attention_every_n_layers";
const FIELD_LOCAL_ATTN_WINDOW: &str = "local_attention_window";
const FIELD_SLIDING_WINDOW: &str = "sliding_window";
const FIELD_TEXT_CONFIG: &str = "text_config";

const KNOWN_ERGO_FIELDS: &[&str] = &[
    "_name_or_path",
    "architectures",
    "auto_map",
    "model_type",
    "text_config",
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "max_position_embeddings",
    "intermediate_size",
    "first_dense_intermediate_size",
    "moe_intermediate_size",
    "shared_intermediate_size",
    "num_dense_blocks",
    "num_experts",
    "num_experts_per_tok",
    "moe_routing_method",
    "moe_routed_scaling_factor",
    "moe_expert_output_rms_norm",
    "norm_topk_prob",
    "global_attention_every_n_layers",
    "local_attention_window",
    "sliding_window",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "rms_norm_eps",
    "rope_theta",
    "rope_scaling",
    "rope_parameters",
    "partial_rotary_factor",
    "hidden_act",
    "tie_word_embeddings",
    "attention_bias",
    "attention_dropout",
    "initializer_range",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "use_cache",
    "dtype",
    "torch_dtype",
    "quantization",
    "quantization_config",
    "transformers_version",
    "router_aux_loss_coef",
    "output_router_logits",
];

fn is_known_ergo_field(key: &str) -> bool {
    KNOWN_ERGO_FIELDS.contains(&key)
}

/// Architecture adapter for `Amazon-FMR/Ergo` (`model_type: "ergo"`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ErgoArch;

fn parse_ergo_mlp_cfgs(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
    num_dense_blocks: usize,
) -> Result<(Vec<MlpSpec>, Option<u16>, f32), ArchError> {
    let n_routed = require_positive_usize_any(map, &[FIELD_NUM_EXPERTS, "n_routed_experts"], arch)?;
    let top_k = require_positive_usize_any(map, &[FIELD_NUM_EXPERTS_PER_TOK, "top_k"], arch)?;
    if top_k > n_routed {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{FIELD_NUM_EXPERTS_PER_TOK}' ({top_k}) cannot exceed '{FIELD_NUM_EXPERTS}' ({n_routed})"
            ),
        });
    }
    let moe_inter = require_positive_usize_any(
        map,
        &[FIELD_MOE_INTER, flm_common::FIELD_INTERMEDIATE_SIZE],
        arch,
    )?;
    let shared_inter = parse_positive_usize_any(map, &[FIELD_SHARED_INTER], arch)?;
    let routing_method = map
        .get(FIELD_MOE_ROUTING_METHOD)
        .and_then(Value::as_str)
        .unwrap_or(ROUTING_METHOD_SIGMOID_TOPK);
    let routed_scaling = get_f32_opt(map, FIELD_MOE_ROUTED_SCALING, DEFAULT_ERGO_ROUTED_SCALING);
    if !routed_scaling.is_finite() || routed_scaling <= 0.0 {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{FIELD_MOE_ROUTED_SCALING}' must be finite and > 0, got {routed_scaling}"
            ),
        });
    }
    let norm_topk = get_bool_opt(map, "norm_topk_prob", true);
    let routing = if routing_method.eq_ignore_ascii_case(ROUTING_METHOD_SIGMOID_TOPK) {
        RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
            n_group: 1,
            topk_group: 1,
            expert_bias: true,
            scaling: routed_scaling,
            norm_topk,
        }))
    } else if routing_method.eq_ignore_ascii_case(ROUTING_METHOD_SOFTMAX_TOPK) {
        RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk }))
    } else {
        return Err(ArchError::UnsupportedFeature {
            arch,
            feature: FIELD_MOE_ROUTING_METHOD.to_owned(),
            value: routing_method.to_owned(),
        });
    };
    let moe_spec = MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(n_routed),
        top_k: ExpertCount::new(top_k),
        shared: shared_inter.map(|inter| SharedExpertSpec {
            intermediate: inter,
            gated: false,
        }),
        intermediate: moe_inter,
        act: ActKind::Silu,
        routing,
        layout: ExpertLayout::Stacked,
    });
    if num_dense_blocks > 0 {
        let dense_inter = require_positive_usize_any(
            map,
            &[FIELD_FIRST_DENSE_INTER, flm_common::FIELD_INTERMEDIATE_SIZE],
            arch,
        )?;
        Ok((
            vec![
                moe_spec,
                MlpSpec::Dense(DenseMlpSpec {
                    intermediate: dense_inter,
                    act: ActKind::Silu,
                }),
            ],
            Some(1u16),
            routed_scaling,
        ))
    } else {
        Ok((vec![moe_spec], None, routed_scaling))
    }
}

impl Architecture for ErgoArch {
    fn id(&self) -> ArchId {
        ARCH_ID_ERGO
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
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
        if let Some(archs) = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        {
            let matched = archs
                .iter()
                .filter_map(Value::as_str)
                .any(|s| s.eq_ignore_ascii_case(ARCH_TAG_ERGO));
            if matched {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(format!(
                "Missing '{ARCH_TAG_ERGO}' in architectures array"
            )));
        }
        if map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            .is_some_and(|mt| mt.eq_ignore_ascii_case(MODEL_TYPE_ERGO))
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Missing 'ergo' model_type or 'ErgoForCausalLM' architecture".to_owned(),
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
            if !is_known_ergo_field(key) {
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
                    if !is_known_ergo_field(key) {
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
        let local_window =
            parse_positive_usize_any(map, &[FIELD_LOCAL_ATTN_WINDOW, FIELD_SLIDING_WINDOW], arch)?;
        let global_every_n = parse_positive_usize_any(map, &[FIELD_GLOBAL_ATTN_EVERY_N], arch)?
            .unwrap_or(DEFAULT_ERGO_GLOBAL_ATTN_PERIOD);

        let full_attn = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(q_heads),
            kv_heads: HeadCount::new(kv_heads),
            head_dim,
            qkv_bias: false,
            qk_norm: Some(NormKind::RmsNorm),
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: GqaRopeMode::Rotary,
        });
        let (attn_cfgs, has_local_window) = if let Some(win) = local_window {
            let local_attn = AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_heads),
                kv_heads: HeadCount::new(kv_heads),
                head_dim,
                qkv_bias: false,
                qk_norm: Some(NormKind::RmsNorm),
                sliding_window: Some(WindowSize::new(win)),
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            });
            (vec![local_attn, full_attn], true)
        } else {
            (vec![full_attn], false)
        };

        let num_dense_blocks =
            get_usize_opt(map, FIELD_NUM_DENSE_BLOCKS, DEFAULT_ERGO_NUM_DENSE_BLOCKS);
        if num_dense_blocks > num_hidden_layers {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_NUM_DENSE_BLOCKS}' ({num_dense_blocks}) exceeds num_hidden_layers ({num_hidden_layers})"
                ),
            });
        }
        let (mlp_cfgs, dense_cfg_idx, routed_scaling) =
            parse_ergo_mlp_cfgs(map, arch, num_dense_blocks)?;

        let layers = (0..num_hidden_layers)
            .map(|idx| {
                let is_global = !has_local_window || (idx + 1).is_multiple_of(global_every_n);
                let attn_cfg = if has_local_window {
                    CfgIdx::new(u16::from(is_global))
                } else {
                    CfgIdx::new(0)
                };
                let (mlp, mlp_cfg) = match dense_cfg_idx {
                    Some(di) if idx < num_dense_blocks => (MlpKind::Dense, CfgIdx::new(di)),
                    _ => (MlpKind::Moe, CfgIdx::new(0)),
                };
                LayerPlan {
                    layer_idx: LayerIdx::new(idx),
                    attention: AttentionKind::Gqa,
                    attn_cfg,
                    mlp,
                    mlp_cfg,
                }
            })
            .collect();

        let rms_norm_eps = get_f64_opt(
            map,
            flm_common::FIELD_RMS_NORM_EPS,
            DEFAULT_ERGO_RMS_NORM_EPS,
        );
        let rope = parse_hf_rope(
            map,
            RopeStyle::Neox,
            dims.max_position_embeddings,
            Some(DEFAULT_ERGO_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;

        let moe_expert_output_rms_norm = get_bool_opt(map, FIELD_MOE_EXPERT_OUTPUT_RMS_NORM, true);
        let mut quirks = ArchQuirks::for_arch(arch);
        quirks.extensions_mut().ergo = Some(ErgoExtensionSpec {
            moe_expert_output_rms_norm,
            moe_routed_scaling_factor: routed_scaling,
            post_residual_scales: true,
            fused_qkv: true,
            fused_gate_up: true,
        });

        Ok(ModelSpec {
            arch,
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
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &ERGO_NAMER
    }
}
