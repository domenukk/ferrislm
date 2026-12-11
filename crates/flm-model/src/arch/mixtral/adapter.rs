//! `Mixtral-8x7B` architecture adapter (sparse `MoE`, `PerExpert` layout).

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExpertCount,
    ExpertLayout, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, MoeSpec,
    NormKind, NormSpec, ResidencyPolicy, RopeStyle, SoftmaxTopKSpec, StreamOptions, WindowSize,
    spec::parse_hf_rope,
};
use serde_json::Value;

use crate::arch::{
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, get_f64_opt, parse_positive_usize_any, require_positive_usize,
        require_positive_usize_any,
    },
    mixtral::namer::MIXTRAL_NAMER,
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
    },
};

/// `rope_theta` of Mixtral configs that omit it (HF `MixtralConfig` default).
const MIXTRAL_DEFAULT_ROPE_THETA: f64 = 1_000_000.0;

const KNOWN_MIXTRAL_FIELDS: &[&str] = &[
    "architectures",
    "model_type",
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "intermediate_size",
    "num_local_experts",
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
    "sliding_window",
    "attention_dropout",
    "embedding_dropout",
    "output_dropout",
    "initializer_range",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "use_cache",
    "rope_scaling",
    "quantization_config",
    "transformers_version",
    "_name_or_path",
];

fn is_known_mixtral_field(field: &str) -> bool {
    KNOWN_MIXTRAL_FIELDS.contains(&field)
}

fn extract_mixtral_dims(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<Dims, ArchError> {
    let hidden_size = require_positive_usize(map, "hidden_size", arch)?;
    let num_hidden_layers = require_positive_usize(map, "num_hidden_layers", arch)?;
    let vocab_size = require_positive_usize(map, "vocab_size", arch)?;
    let max_position_embeddings = extract_max_position_embeddings(map, None, arch)?;
    let tie_word_embeddings = get_bool_opt(map, "tie_word_embeddings", false);

    Ok(Dims {
        hidden_size,
        vocab_size,
        num_hidden_layers,
        max_position_embeddings,
        tie_word_embeddings,
    })
}

fn extract_mixtral_attention(
    map: &serde_json::Map<String, Value>,
    hidden_size: usize,
    arch: ArchId,
) -> Result<AttentionSpec, ArchError> {
    let (num_attention_heads, num_key_value_heads, head_dim) =
        extract_strict_gqa_heads(map, hidden_size, arch)?;
    let sliding_window =
        parse_positive_usize_any(map, &["sliding_window"], arch)?.map(WindowSize::new);

    Ok(AttentionSpec::Gqa(GqaSpec {
        q_heads: HeadCount::new(num_attention_heads),
        kv_heads: HeadCount::new(num_key_value_heads),
        head_dim,
        qkv_bias: false,
        qk_norm: None,
        sliding_window,
        logit_softcap: None,
        attn_output_gate: false,
        rope_mode: flm_common::GqaRopeMode::Rotary,
    }))
}

fn extract_mixtral_mlp(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<MlpSpec, ArchError> {
    let intermediate = require_positive_usize(map, "intermediate_size", arch)?;
    let num_local_experts =
        require_positive_usize_any(map, &["num_local_experts", "num_experts"], arch)?;
    let num_experts_per_tok = require_positive_usize(map, "num_experts_per_tok", arch)?;
    if num_experts_per_tok > num_local_experts {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'num_experts_per_tok' ({num_experts_per_tok}) cannot exceed routed experts ({num_local_experts})"
            ),
        });
    }

    Ok(MlpSpec::Moe(MoeSpec {
        n_routed: ExpertCount::new(num_local_experts),
        top_k: ExpertCount::new(num_experts_per_tok),
        shared: None,
        intermediate,
        act: ActKind::Silu,
        routing: flm_common::RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec {
            norm_topk: true,
        })),
        layout: ExpertLayout::PerExpert,
    }))
}

fn build_mixtral_layers(num_hidden_layers: usize) -> Vec<LayerPlan> {
    (0..num_hidden_layers)
        .map(|idx| LayerPlan {
            layer_idx: LayerIdx::new(idx),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Moe,
            mlp_cfg: CfgIdx::new(0),
        })
        .collect()
}

/// `Mixtral-8x7B` architecture adapter.
#[derive(Debug)]
pub struct MixtralArch;

impl Architecture for MixtralArch {
    fn id(&self) -> ArchId {
        ArchId::MIXTRAL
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
                .any(|s| s.contains("MixtralForCausalLM"));
            if has_match {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'MixtralForCausalLM' in architectures array".to_owned(),
            ));
        }

        for (key, val) in map {
            if !is_known_mixtral_field(key) {
                return Detection::Reject(RejectReason::UnsupportedField {
                    field: key.clone(),
                    value: val.to_string(),
                });
            }
        }

        if let Some(model_type) = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            && model_type == "mixtral"
        {
            return Detection::Claim(Confidence::Heuristic);
        }

        Detection::Reject(RejectReason::Custom(
            "No architecture tag matched".to_owned(),
        ))
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch: self.id(),
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;

        for (key, val) in map {
            if !is_known_mixtral_field(key) {
                return Err(ArchError::UnsupportedFeature {
                    arch: self.id(),
                    feature: key.clone(),
                    value: val.to_string(),
                });
            }
        }

        let dims = extract_mixtral_dims(map, self.id())?;
        let attn_cfg = extract_mixtral_attention(map, dims.hidden_size, self.id())?;
        let mlp_cfg = extract_mixtral_mlp(map, self.id())?;
        let layers = build_mixtral_layers(dims.num_hidden_layers);

        let rms_norm_eps = get_f64_opt(map, "rms_norm_eps", 1e-5);
        let rope = parse_hf_rope(
            map,
            RopeStyle::Neox,
            dims.max_position_embeddings,
            Some(MIXTRAL_DEFAULT_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch: self.id(),
            err: err.to_string(),
        })?;

        Ok(ModelSpec {
            arch: self.id(),
            dims,
            layers,
            attn_cfgs: vec![attn_cfg],
            mlp_cfgs: vec![mlp_cfg],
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
        &MIXTRAL_NAMER
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn test_mixtral_detect_spec_and_namer() {
        let cfg = json!({
            "architectures": ["MixtralForCausalLM"],
            "model_type": "mixtral",
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "vocab_size": 32000,
            "intermediate_size": 256,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 32768
        });
        assert_eq!(
            MixtralArch.detect(&cfg),
            Detection::Claim(Confidence::Exact)
        );
        let spec = MixtralArch
            .spec(&cfg)
            .expect("MixtralArch::spec should succeed");
        assert_eq!(spec.arch, ArchId::MIXTRAL);
        assert_eq!(spec.layers.len(), 2);
        assert!(matches!(
            spec.mlp_cfgs[0],
            MlpSpec::Moe(MoeSpec {
                layout: ExpertLayout::PerExpert,
                ..
            })
        ));
        assert_eq!(
            MixtralArch
                .namer()
                .name(
                    crate::arch::namer::TensorRole::MoeExpertGateProj {
                        layer: 0,
                        expert: 3,
                    },
                    crate::arch::namer::WeightPart::Weight,
                )
                .as_ref()
                .map(crate::arch::namer::TensorName::as_str),
            Some("model.layers.0.block_sparse_moe.experts.3.w1.weight")
        );
    }
}
