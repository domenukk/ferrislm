//! `OpenAI` `gpt-oss` (`model_type == "gpt_oss"`) architecture adapter (`L190.C`).
//!
//! Supports:
//! - Sparse `MoE` (`num_local_experts`, `num_experts_per_tok`) with `MXFP4` (`quant_method: "mxfp4"`)
//!   weight detection.
//! - Alternating sliding-window (`sliding_attention`) and full (`full_attention`) GQA layers with
//!   QKV/O attention biases and learnable per-head attention sinks (`self_attn.sinks`).
//! - Clamped `SwiGLU` (`swiglu_limit`, default `7.0`) with alpha `1.702`.

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExpertCount,
    ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec,
    ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeStyle, RoutingSpec,
    SoftmaxTopKSpec, StreamOptions, WindowSize, spec::parse_hf_rope,
};
use serde_json::Value;

use crate::arch::{
    gpt_oss::namer::GPT_OSS_NAMER,
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, get_f64_opt, parse_positive_usize_any, require_positive_usize,
        require_positive_usize_any,
    },
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
    },
};

/// Canonical architecture identifier for `OpenAI` `gpt-oss` (`"gpt_oss"`, `L190.C`).
pub const ARCH_ID_GPT_OSS: ArchId = ArchId("gpt_oss");

const DEFAULT_GPT_OSS_ROPE_THETA: f64 = 150_000.0;
const DEFAULT_GPT_OSS_RMS_NORM_EPS: f64 = 1e-5;
const DEFAULT_GPT_OSS_TOP_K: usize = 4;
const KEY_FULL_ATTENTION: &str = "full_attention";
const KEY_SLIDING_ATTENTION: &str = "sliding_attention";
const KEY_SWIGLU_LIMIT: &str = "swiglu_limit";
const KEY_SLIDING_WINDOW: &str = "sliding_window";
const KEY_LAYER_TYPES: &str = "layer_types";
const KEY_ATTENTION_BIAS: &str = "attention_bias";
const KEY_TEXT_CONFIG: &str = "text_config";
const ARCH_TAG_GPT_OSS: &str = "GptOssForCausalLM";
const MODEL_TYPES_GPT_OSS: &[&str] = &["gpt_oss", "gpt-oss", "gptoss"];

fn validate_optional_swiglu_limit(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<(), ArchError> {
    if let Some(raw) = map.get(KEY_SWIGLU_LIMIT)
        && !raw.is_null()
    {
        let Some(limit) = raw.as_f64() else {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{KEY_SWIGLU_LIMIT}' must be a positive finite number, got {raw}"),
            });
        };
        if !limit.is_finite() || limit <= 0.0 {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{KEY_SWIGLU_LIMIT}' must be > 0 and finite, got {limit}"),
            });
        }
    }
    Ok(())
}

fn gpt_oss_layer_is_sliding(
    map: &serde_json::Map<String, Value>,
    layer_idx: usize,
    has_sliding_window: bool,
) -> bool {
    if !has_sliding_window {
        return false;
    }
    if let Some(layer_types) = map.get(KEY_LAYER_TYPES).and_then(Value::as_array)
        && let Some(kind) = layer_types.get(layer_idx).and_then(Value::as_str)
    {
        if kind == KEY_SLIDING_ATTENTION {
            return true;
        }
        if kind == KEY_FULL_ATTENTION {
            return false;
        }
    }
    // Default HF `GptOssConfig` schedule: alternating even=sliding_attention, odd=full_attention.
    layer_idx.is_multiple_of(2)
}

/// `OpenAI` `gpt-oss` (`gpt-oss-20b` / `gpt-oss-120b`) architecture adapter (`L190.C`).
#[derive(Debug)]
pub struct GptOssArch;

impl Architecture for GptOssArch {
    fn id(&self) -> ArchId {
        ARCH_ID_GPT_OSS
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        if let Some(archs) = config_json
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        {
            let matched = archs
                .iter()
                .filter_map(Value::as_str)
                .any(|s| s.eq_ignore_ascii_case(ARCH_TAG_GPT_OSS));
            if matched {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(format!(
                "Missing '{ARCH_TAG_GPT_OSS}' in architectures array"
            )));
        }
        if let Some(mt) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            && MODEL_TYPES_GPT_OSS
                .iter()
                .any(|t| mt.eq_ignore_ascii_case(t))
        {
            return Detection::Claim(Confidence::Exact);
        }
        Detection::Reject(RejectReason::MismatchedArchitecture(
            "Missing gpt_oss model_type or GptOssForCausalLM architecture".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let top_map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch: self.id(),
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let map = top_map
            .get(KEY_TEXT_CONFIG)
            .and_then(Value::as_object)
            .unwrap_or(top_map);
        validate_optional_swiglu_limit(map, self.id())?;

        let hidden_size = require_positive_usize(map, "hidden_size", self.id())?;
        let num_hidden_layers = require_positive_usize(map, "num_hidden_layers", self.id())?;
        let vocab_size = match parse_positive_usize_any(map, &["vocab_size"], self.id())? {
            Some(v) => v,
            None => require_positive_usize(top_map, "vocab_size", self.id())?,
        };
        let max_position_embeddings =
            extract_max_position_embeddings(map, Some(top_map), self.id())?;
        let tie_word_embeddings = get_bool_opt(map, "tie_word_embeddings", false);
        let dims = Dims {
            hidden_size,
            vocab_size,
            num_hidden_layers,
            max_position_embeddings,
            tie_word_embeddings,
        };

        let (num_attention_heads, num_key_value_heads, head_dim) =
            extract_strict_gqa_heads(map, hidden_size, self.id())?;
        let qkv_bias = get_bool_opt(map, KEY_ATTENTION_BIAS, true);
        let sliding_window =
            parse_positive_usize_any(map, &[KEY_SLIDING_WINDOW], self.id())?.map(WindowSize::new);

        let full_gqa = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(num_attention_heads),
            kv_heads: HeadCount::new(num_key_value_heads),
            head_dim,
            qkv_bias,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: GqaRopeMode::Rotary,
        });
        let (attn_cfgs, has_dual_attn) = if let Some(win) = sliding_window {
            let sliding_gqa = AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(num_attention_heads),
                kv_heads: HeadCount::new(num_key_value_heads),
                head_dim,
                qkv_bias,
                qk_norm: None,
                sliding_window: Some(win),
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            });
            (vec![sliding_gqa, full_gqa], true)
        } else {
            (vec![full_gqa], false)
        };

        let n_routed = require_positive_usize_any(
            map,
            &["num_local_experts", "num_experts", "n_routed_experts"],
            self.id(),
        )?;
        let top_k = match parse_positive_usize_any(
            map,
            &["num_experts_per_tok", "experts_per_token", "top_k"],
            self.id(),
        )? {
            Some(k) => k,
            None => DEFAULT_GPT_OSS_TOP_K.min(n_routed),
        };
        if top_k > n_routed {
            return Err(ArchError::ParseError {
                arch: self.id(),
                err: format!(
                    "'num_experts_per_tok' ({top_k}) cannot exceed routed experts ({n_routed})"
                ),
            });
        }
        let moe_intermediate = require_positive_usize_any(
            map,
            &["moe_intermediate_size", "intermediate_size"],
            self.id(),
        )?;
        let moe_spec = MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(n_routed),
            top_k: ExpertCount::new(top_k),
            shared: None,
            intermediate: moe_intermediate,
            act: ActKind::Silu,
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
        });

        let layers = (0..num_hidden_layers)
            .map(|idx| {
                let attn_cfg_idx = if has_dual_attn {
                    let is_sliding = gpt_oss_layer_is_sliding(map, idx, true);
                    CfgIdx::new(u16::from(!is_sliding))
                } else {
                    CfgIdx::new(0)
                };
                LayerPlan {
                    layer_idx: LayerIdx::new(idx),
                    attention: AttentionKind::Gqa,
                    attn_cfg: attn_cfg_idx,
                    mlp: MlpKind::Moe,
                    mlp_cfg: CfgIdx::new(0),
                }
            })
            .collect();

        let rms_norm_eps = get_f64_opt(map, "rms_norm_eps", DEFAULT_GPT_OSS_RMS_NORM_EPS);
        let rope = parse_hf_rope(
            map,
            RopeStyle::Neox,
            dims.max_position_embeddings,
            Some(DEFAULT_GPT_OSS_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch: self.id(),
            err: err.to_string(),
        })?;

        Ok(ModelSpec {
            arch: self.id(),
            dims,
            layers,
            attn_cfgs,
            mlp_cfgs: vec![moe_spec],
            rope,
            norm: NormSpec {
                eps: rms_norm_eps,
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::StreamedExperts(StreamOptions::baseline()),
            quirks: ArchQuirks::for_arch(self.id()),
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &GPT_OSS_NAMER
    }
}
