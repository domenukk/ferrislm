//! `L198.C` model-specific architecture adapters (`Track L208.C`):
//! - `AionArch` (`microsoft/Aion-1.0` — per-layer mixed `rope_parameters`)
//! - `InfixArch` (`InfiX-ai/InfiX-V1` — heterogeneous per-layer SWA / `head_dim` / `kv_heads`)
//! - `KolibriArch` (`Aleph-Alpha/Kolibri-1.1` — sparse `indexed_attention`)
//! - `OlmicroArch` (`allenai/OLMicro` — negative-eigenvalue split-conv GDN `linear_allow_neg_eigval`)

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, KdaSpec, LayerIdx, LayerPlan,
    MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeScaling,
    RopeSpec, RopeStyle, RoutingSpec, SharedExpertSpec, SigmoidGroupTopKSpec, SoftmaxTopKSpec,
    StreamOptions, WindowSize,
    spec::{FULL_ROTARY_FACTOR, IndexedAttentionSpec, parse_hf_per_layer_rope, parse_hf_rope},
};
use serde_json::{Map, Value};

use crate::arch::{
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, get_f32_opt, get_f64_opt, get_usize_opt, parse_positive_usize_any,
        parse_usize_opt, require_positive_usize, require_positive_usize_any,
    },
    llama::namer::LLAMA_NAMER,
    namer::TensorNamer,
    qwen::namer::QWEN_NAMER,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
    },
};

const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_RMS_EPS: f64 = 1e-6;
const DEFAULT_INFIX_RMS_EPS: f64 = 1e-5;
const DEFAULT_CONV_KERNEL: usize = 4;
const DEFAULT_INDEX_BUDGET: usize = 512;
const DEFAULT_INDEX_N_HEADS: usize = 4;
const DEFAULT_INDEX_KV_HEADS: usize = 1;
const DEFAULT_INDEX_COMPRESS_RATIO: usize = 1;
const LAYER_SLIDING: &str = "sliding_attention";
const LAYER_FULL: &str = "full_attention";
const LAYER_INDEXED: &str = "indexed_attention";
const LAYER_LINEAR: &str = "linear_attention";
const FIELD_SOFTMAX_TYPE: &str = "softmax_type";
const FIELD_SWA_HEAD_DIM: &str = "swa_head_dim";
const FIELD_SWA_V_HEAD_DIM: &str = "swa_v_head_dim";
const SOFTMAX_STANDARD: &str = "standard";
const SOFTMAX_DEFAULT: &str = "default";

fn check_infix_unsupported(map: &Map<String, Value>) -> Option<(&'static str, String)> {
    if let Some(sm) = map.get(FIELD_SOFTMAX_TYPE).and_then(Value::as_str)
        && !sm.eq_ignore_ascii_case(SOFTMAX_STANDARD)
        && !sm.eq_ignore_ascii_case(SOFTMAX_DEFAULT)
    {
        return Some((FIELD_SOFTMAX_TYPE, sm.to_owned()));
    }
    if let (Some(hd), Some(vd)) = (
        map.get(FIELD_SWA_HEAD_DIM).and_then(Value::as_u64),
        map.get(FIELD_SWA_V_HEAD_DIM).and_then(Value::as_u64),
    ) && hd != vd
    {
        return Some((
            FIELD_SWA_HEAD_DIM,
            format!("{hd} != {FIELD_SWA_V_HEAD_DIM} {vd}"),
        ));
    }
    None
}

fn match_arch_or_model_type(
    config_json: &Value,
    model_types: &[&str],
    arch_tags: &[&str],
    label: &str,
) -> Detection {
    let Some(map) = config_json.as_object() else {
        return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
    };
    if let Some(archs) = map
        .get(flm_common::FIELD_ARCHITECTURES)
        .and_then(Value::as_array)
        && archs.iter().filter_map(Value::as_str).any(|a| {
            arch_tags
                .iter()
                .any(|expected| a.eq_ignore_ascii_case(expected))
        })
    {
        return Detection::Claim(Confidence::Exact);
    }
    if let Some(mt) = map
        .get(flm_common::FIELD_MODEL_TYPE)
        .and_then(Value::as_str)
        && model_types
            .iter()
            .any(|expected| mt.eq_ignore_ascii_case(expected))
    {
        return Detection::Claim(Confidence::Exact);
    }
    Detection::Reject(RejectReason::MismatchedArchitecture(format!(
        "Not a {label} config"
    )))
}

fn parse_usize_vec_field(
    map: &Map<String, Value>,
    key: &str,
    expected_len: usize,
    arch: ArchId,
) -> Result<Option<Vec<usize>>, ArchError> {
    let Some(raw) = map.get(key) else {
        return Ok(None);
    };
    let Value::Array(arr) = raw else {
        return Ok(None);
    };
    if arr.len() != expected_len {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{key}' length ({}) != num_hidden_layers ({expected_len})",
                arr.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_len);
    for (idx, v) in arr.iter().enumerate() {
        let Some(u) = v.as_u64() else {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{key}[{idx}]' must be an unsigned integer, got {v}"),
            });
        };
        let n = usize::try_from(u).map_err(|e| ArchError::ParseError {
            arch,
            err: format!("'{key}[{idx}]' overflow: {e}"),
        })?;
        out.push(n);
    }
    Ok(Some(out))
}

fn parse_optional_usize_vec_field(
    map: &Map<String, Value>,
    key: &str,
    expected_len: usize,
    arch: ArchId,
) -> Result<Option<Vec<Option<usize>>>, ArchError> {
    let Some(raw) = map.get(key) else {
        return Ok(None);
    };
    let Value::Array(arr) = raw else {
        return Ok(None);
    };
    if arr.len() != expected_len {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{key}' length ({}) != num_hidden_layers ({expected_len})",
                arr.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_len);
    for (idx, v) in arr.iter().enumerate() {
        match v {
            Value::Null => out.push(None),
            Value::Number(_) => {
                let Some(u) = v.as_u64() else {
                    return Err(ArchError::ParseError {
                        arch,
                        err: format!("'{key}[{idx}]' must be unsigned integer or null, got {v}"),
                    });
                };
                let n = usize::try_from(u).map_err(|e| ArchError::ParseError {
                    arch,
                    err: format!("'{key}[{idx}]' overflow: {e}"),
                })?;
                out.push((n > 0).then_some(n));
            }
            other => {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("'{key}[{idx}]' must be integer or null, got {other}"),
                });
            }
        }
    }
    Ok(Some(out))
}

fn parse_layer_types_strings(
    map: &Map<String, Value>,
    num_layers: usize,
    arch: ArchId,
) -> Result<Option<Vec<String>>, ArchError> {
    let Some(raw) = map.get("layer_types") else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(arr) = raw.as_array() else {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'layer_types' must be an array, got {raw}"),
        });
    };
    if arr.len() != num_layers {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'layer_types' length ({}) != num_hidden_layers ({num_layers})",
                arr.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(num_layers);
    for (i, v) in arr.iter().enumerate() {
        let Some(s) = v.as_str() else {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'layer_types[{i}]' must be a string, got {v}"),
            });
        };
        out.push(s.to_owned());
    }
    Ok(Some(out))
}

type ParsedMlpLayout = (Vec<MlpSpec>, Vec<(MlpKind, CfgIdx)>, ResidencyPolicy);

fn parse_dense_or_moe_mlps(
    map: &Map<String, Value>,
    num_layers: usize,
    arch: ArchId,
) -> Result<ParsedMlpLayout, ArchError> {
    let num_experts = parse_positive_usize_any(
        map,
        &["n_routed_experts", "num_experts", "num_local_experts"],
        arch,
    )?;
    if let Some(n_routed) = num_experts.filter(|&n| n > 1) {
        let top_k = require_positive_usize_any(map, &["num_experts_per_tok", "top_k"], arch)?;
        if top_k > n_routed {
            return Err(ArchError::ParseError {
                arch,
                err: format!("top_k ({top_k}) exceeds n_routed ({n_routed})"),
            });
        }
        let moe_inter = require_positive_usize_any(
            map,
            &["moe_intermediate_size", flm_common::FIELD_INTERMEDIATE_SIZE],
            arch,
        )?;
        let shared = parse_positive_usize_any(
            map,
            &[
                "shared_expert_intermediate_size",
                "moe_shared_expert_intermediate_size",
            ],
            arch,
        )?
        .map(|inter| SharedExpertSpec {
            intermediate: inter,
            gated: false,
        });
        let norm_topk = get_bool_opt(map, "norm_topk_prob", true);
        let scoring = map
            .get("scoring_func")
            .and_then(Value::as_str)
            .unwrap_or("softmax");
        let routing = if scoring.eq_ignore_ascii_case("sigmoid") {
            RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
                n_group: parse_usize_opt(map, "n_group").unwrap_or(1).max(1),
                topk_group: parse_usize_opt(map, "topk_group").unwrap_or(1).max(1),
                expert_bias: get_bool_opt(map, "use_moe_router_bias", false),
                scaling: get_f32_opt(map, "routed_scaling_factor", 1.0),
                norm_topk,
            }))
        } else {
            RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk }))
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

        let mut is_dense = vec![false; num_layers];
        let first_k = get_usize_opt(map, "first_k_dense_replace", 0);
        for slot in is_dense.iter_mut().take(first_k.min(num_layers)) {
            *slot = true;
        }
        if let Some(arr) = map.get("mlp_only_layers").and_then(Value::as_array) {
            for v in arr {
                if let Some(u) = v.as_u64()
                    && let Ok(idx) = usize::try_from(u)
                    && let Some(slot) = is_dense.get_mut(idx)
                {
                    *slot = true;
                }
            }
        }
        if is_dense.iter().any(|&d| d) {
            let dense_inter = require_positive_usize_any(
                map,
                &[
                    "mlp_only_intermediate_size",
                    flm_common::FIELD_INTERMEDIATE_SIZE,
                    "moe_intermediate_size",
                ],
                arch,
            )?;
            let mlp_cfgs = vec![
                MlpSpec::Dense(DenseMlpSpec {
                    intermediate: dense_inter,
                    act: ActKind::Silu,
                }),
                moe_spec,
            ];
            let per_layer = is_dense
                .into_iter()
                .map(|d| {
                    if d {
                        (MlpKind::Dense, CfgIdx::new(0))
                    } else {
                        (MlpKind::Moe, CfgIdx::new(1))
                    }
                })
                .collect();
            return Ok((
                mlp_cfgs,
                per_layer,
                ResidencyPolicy::StreamedExperts(StreamOptions::baseline()),
            ));
        }
        return Ok((
            vec![moe_spec],
            vec![(MlpKind::Moe, CfgIdx::new(0)); num_layers],
            ResidencyPolicy::StreamedExperts(StreamOptions::baseline()),
        ));
    }

    let inter = require_positive_usize(map, flm_common::FIELD_INTERMEDIATE_SIZE, arch)?;
    Ok((
        vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: inter,
            act: ActKind::Silu,
        })],
        vec![(MlpKind::Dense, CfgIdx::new(0)); num_layers],
        ResidencyPolicy::Resident,
    ))
}

fn push_unique_attn_cfg(
    cfgs: &mut Vec<AttentionSpec>,
    spec: AttentionSpec,
    arch: ArchId,
) -> Result<CfgIdx, ArchError> {
    let idx = if let Some(pos) = cfgs.iter().position(|c| c == &spec) {
        pos
    } else {
        cfgs.push(spec);
        cfgs.len() - 1
    };
    let idx_u16 = u16::try_from(idx).map_err(|e| ArchError::ParseError {
        arch,
        err: format!("attn_cfg index overflow: {e}"),
    })?;
    Ok(CfgIdx::new(idx_u16))
}

/// Architecture adapter for `microsoft/Aion-1.0` (`aion_instruct` / `aion`) with per-layer mixed
/// `rope_parameters` (both array-of-objects and `layer_types`-keyed maps) and sliding/full GQA.
#[derive(Debug, Clone, Copy, Default)]
pub struct AionArch;

impl Architecture for AionArch {
    fn id(&self) -> ArchId {
        ArchId::AION
    }

    fn detect(&self, config_json: &Value) -> Detection {
        match_arch_or_model_type(
            config_json,
            &["aion_instruct", "aion"],
            &["AionInstructForCausalLM", "AionForCausalLM"],
            "Aion",
        )
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let hidden_size = require_positive_usize(map, flm_common::FIELD_HIDDEN_SIZE, arch)?;
        let num_hidden_layers =
            require_positive_usize(map, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize(map, flm_common::FIELD_VOCAB_SIZE, arch)?;
        let max_position_embeddings = extract_max_position_embeddings(map, None, arch)?;
        let tie_word_embeddings = get_bool_opt(map, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false);
        let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(map, hidden_size, arch)?;
        let qkv_bias = get_bool_opt(map, "attention_bias", false);
        let qk_norm = (get_bool_opt(map, "qk_norm", false)
            || get_bool_opt(map, "use_qk_norm", false))
        .then_some(NormKind::RmsNorm);
        let sw_scalar =
            parse_positive_usize_any(map, &["sliding_window"], arch)?.map(WindowSize::new);
        let layer_types = parse_layer_types_strings(map, num_hidden_layers, arch)?;

        let (rope, per_layer_rope) = if let Some(cfg) = parse_hf_per_layer_rope(
            map,
            num_hidden_layers,
            RopeStyle::Neox,
            max_position_embeddings,
            Some(DEFAULT_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })? {
            (cfg.base, cfg.layers)
        } else {
            let base = parse_hf_rope(
                map,
                RopeStyle::Neox,
                max_position_embeddings,
                Some(DEFAULT_ROPE_THETA),
            )
            .map_err(|err| ArchError::ParseError {
                arch,
                err: err.to_string(),
            })?;
            (base, Vec::new())
        };

        let (mlp_cfgs, mlp_per_layer, residency) =
            parse_dense_or_moe_mlps(map, num_hidden_layers, arch)?;
        let mut attn_cfgs = Vec::new();
        let mut layers = Vec::with_capacity(num_hidden_layers);
        for (idx, (mlp_kind, mlp_cfg)) in mlp_per_layer.into_iter().enumerate() {
            let is_sliding = layer_types
                .as_ref()
                .and_then(|lt| lt.get(idx))
                .is_some_and(|s| s == LAYER_SLIDING);
            let attn_spec = AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_heads),
                kv_heads: HeadCount::new(kv_heads),
                head_dim,
                qkv_bias,
                qk_norm,
                sliding_window: if is_sliding { sw_scalar } else { None },
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            });
            let attn_cfg = push_unique_attn_cfg(&mut attn_cfgs, attn_spec, arch)?;
            layers.push(LayerPlan::new(
                LayerIdx::new(idx),
                AttentionKind::Gqa,
                attn_cfg,
                mlp_kind,
                mlp_cfg,
            ));
        }

        let mut quirks = ArchQuirks::for_arch(arch);
        if !per_layer_rope.is_empty() {
            quirks.extensions_mut().layer_rope = per_layer_rope;
        }
        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size,
                vocab_size,
                num_hidden_layers,
                max_position_embeddings,
                tie_word_embeddings,
            },
            layers,
            attn_cfgs,
            mlp_cfgs,
            rope,
            norm: NormSpec {
                eps: get_f64_opt(map, flm_common::FIELD_RMS_NORM_EPS, DEFAULT_RMS_EPS),
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency,
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// Architecture adapter for `InfiX-ai/InfiX-V1` (`infix_v1` / `infix`) supporting explicit
/// per-layer `head_dims`, `num_key_value_heads` arrays, `sliding_window_sizes` arrays, and
/// `swa_*` per-layer SWA overrides.
#[derive(Debug, Clone, Copy, Default)]
pub struct InfixArch;

impl Architecture for InfixArch {
    fn id(&self) -> ArchId {
        ArchId::INFIX
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let base = match_arch_or_model_type(
            config_json,
            &["infix_v1", "infix"],
            &["InfixV1ForCausalLM", "InfixForCausalLM"],
            "InfiX",
        );
        if matches!(base, Detection::Claim(_))
            && let Some(map) = config_json.as_object()
            && let Some((field, value)) = check_infix_unsupported(map)
        {
            return Detection::Reject(RejectReason::UnsupportedField {
                field: field.to_owned(),
                value,
            });
        }
        base
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        if let Some((feature, value)) = check_infix_unsupported(map) {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: feature.to_owned(),
                value,
            });
        }
        let hidden_size = require_positive_usize(map, flm_common::FIELD_HIDDEN_SIZE, arch)?;
        let num_hidden_layers =
            require_positive_usize(map, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize(map, flm_common::FIELD_VOCAB_SIZE, arch)?;
        let max_position_embeddings = extract_max_position_embeddings(map, None, arch)?;
        let tie_word_embeddings = get_bool_opt(map, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false);
        let qkv_bias = get_bool_opt(map, "attention_bias", false);
        let qk_norm = (get_bool_opt(map, "qk_layernorm", false)
            || get_bool_opt(map, "qk_norm", false))
        .then_some(NormKind::RmsNorm);

        let layer_types = parse_layer_types_strings(map, num_hidden_layers, arch)?;
        let q_heads_arr =
            parse_usize_vec_field(map, "num_attention_heads", num_hidden_layers, arch)?;
        let kv_heads_arr =
            parse_usize_vec_field(map, "num_key_value_heads", num_hidden_layers, arch)?;
        let head_dims_arr = parse_usize_vec_field(map, "head_dims", num_hidden_layers, arch)?.or(
            parse_usize_vec_field(map, flm_common::FIELD_HEAD_DIM, num_hidden_layers, arch)?,
        );
        let sw_arr =
            parse_optional_usize_vec_field(map, "sliding_window_sizes", num_hidden_layers, arch)?
                .or(parse_optional_usize_vec_field(
                    map,
                    "sliding_window",
                    num_hidden_layers,
                    arch,
                )?);

        let scalar_q =
            parse_positive_usize_any(map, &[flm_common::FIELD_NUM_ATTENTION_HEADS], arch)?;
        let scalar_kv =
            parse_positive_usize_any(map, &[flm_common::FIELD_NUM_KEY_VALUE_HEADS], arch)?;
        let scalar_hd = parse_positive_usize_any(map, &[flm_common::FIELD_HEAD_DIM], arch)?;
        let swa_q = parse_positive_usize_any(map, &["swa_num_attention_heads"], arch)?;
        let swa_kv = parse_positive_usize_any(map, &["swa_num_key_value_heads"], arch)?;
        let swa_hd = parse_positive_usize_any(map, &["swa_head_dim"], arch)?;
        let sw_scalar = parse_positive_usize_any(map, &["sliding_window"], arch)?;

        let base_theta = get_f64_opt(map, flm_common::spec::FIELD_ROPE_THETA, DEFAULT_ROPE_THETA);
        let swa_theta = map.get("swa_rope_theta").and_then(Value::as_f64);
        let base_partial = get_f64_opt(
            map,
            flm_common::spec::FIELD_PARTIAL_ROTARY_FACTOR,
            FULL_ROTARY_FACTOR,
        );
        let swa_partial = map.get("swa_partial_rotary_factor").and_then(Value::as_f64);

        let explicit_per_layer_rope = parse_hf_per_layer_rope(
            map,
            num_hidden_layers,
            RopeStyle::Neox,
            max_position_embeddings,
            Some(base_theta),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;

        let (mlp_cfgs, mlp_per_layer, residency) =
            parse_dense_or_moe_mlps(map, num_hidden_layers, arch)?;
        let mut attn_cfgs = Vec::new();
        let mut layers = Vec::with_capacity(num_hidden_layers);
        let mut per_layer_rope: Vec<Option<RopeSpec>> = Vec::with_capacity(num_hidden_layers);

        for (l, (mlp_kind, mlp_cfg)) in mlp_per_layer.into_iter().enumerate() {
            let is_sliding = layer_types
                .as_ref()
                .and_then(|lt| lt.get(l))
                .is_some_and(|s| s == LAYER_SLIDING);
            let q_h = if let Some(ref arr) = q_heads_arr {
                *arr.get(l).ok_or_else(|| ArchError::ParseError {
                    arch,
                    err: format!("num_attention_heads OOB at {l}"),
                })?
            } else if is_sliding && let Some(sq) = swa_q {
                sq
            } else {
                scalar_q.ok_or_else(|| ArchError::ParseError {
                    arch,
                    err: "InfiX missing 'num_attention_heads'".to_owned(),
                })?
            };
            let kv_h = if let Some(ref arr) = kv_heads_arr {
                *arr.get(l).ok_or_else(|| ArchError::ParseError {
                    arch,
                    err: format!("num_key_value_heads OOB at {l}"),
                })?
            } else if is_sliding && let Some(skv) = swa_kv {
                skv
            } else {
                scalar_kv.unwrap_or(q_h)
            };
            let hd = if let Some(ref arr) = head_dims_arr {
                *arr.get(l).ok_or_else(|| ArchError::ParseError {
                    arch,
                    err: format!("head_dims OOB at {l}"),
                })?
            } else if is_sliding && let Some(shd) = swa_hd {
                shd
            } else {
                scalar_hd.unwrap_or_else(|| hidden_size.div_euclid(q_h.max(1)))
            };
            if q_h == 0 || kv_h == 0 || hd == 0 || !q_h.is_multiple_of(kv_h) {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!(
                        "InfiX layer {l} invalid GQA geometry q_heads={q_h}, kv_heads={kv_h}, head_dim={hd}"
                    ),
                });
            }
            let sw = if let Some(ref arr) = sw_arr {
                arr.get(l).copied().flatten().map(WindowSize::new)
            } else if is_sliding {
                sw_scalar.map(WindowSize::new)
            } else {
                None
            };
            let attn_spec = AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_h),
                kv_heads: HeadCount::new(kv_h),
                head_dim: hd,
                qkv_bias,
                qk_norm,
                sliding_window: sw,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            });
            let attn_cfg = push_unique_attn_cfg(&mut attn_cfgs, attn_spec, arch)?;
            layers.push(LayerPlan::new(
                LayerIdx::new(l),
                AttentionKind::Gqa,
                attn_cfg,
                mlp_kind,
                mlp_cfg,
            ));

            if let Some(ref rp_cfg) = explicit_per_layer_rope {
                per_layer_rope.push(rp_cfg.layers.get(l).cloned().flatten());
            } else if swa_theta.is_some() || swa_partial.is_some() {
                per_layer_rope.push(Some(RopeSpec {
                    theta: if is_sliding {
                        swa_theta.unwrap_or(base_theta)
                    } else {
                        base_theta
                    },
                    style: RopeStyle::Neox,
                    partial_rotary_factor: if is_sliding {
                        swa_partial.unwrap_or(base_partial)
                    } else {
                        base_partial
                    },
                    scaling: RopeScaling::None,
                }));
            }
        }

        let base_rope = match explicit_per_layer_rope {
            Some(cfg) => cfg.base,
            None => RopeSpec {
                theta: base_theta,
                style: RopeStyle::Neox,
                partial_rotary_factor: base_partial,
                scaling: RopeScaling::None,
            },
        };
        let mut quirks = ArchQuirks::for_arch(arch);
        if !per_layer_rope.is_empty() {
            quirks.extensions_mut().layer_rope = per_layer_rope;
        }
        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size,
                vocab_size,
                num_hidden_layers,
                max_position_embeddings,
                tie_word_embeddings,
            },
            layers,
            attn_cfgs,
            mlp_cfgs,
            rope: base_rope,
            norm: NormSpec {
                eps: get_f64_opt(map, flm_common::FIELD_RMS_NORM_EPS, DEFAULT_INFIX_RMS_EPS),
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency,
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// Architecture adapter for `Aleph-Alpha/Kolibri-1.1` (`kolibri1_1` / `kolibri`) with sparse
/// `indexed_attention` (`index_q_proj` / `index_k_proj` top-`index_budget` causal key selection).
#[derive(Debug, Clone, Copy, Default)]
pub struct KolibriArch;

impl Architecture for KolibriArch {
    fn id(&self) -> ArchId {
        ArchId::KOLIBRI
    }

    fn detect(&self, config_json: &Value) -> Detection {
        match_arch_or_model_type(
            config_json,
            &["kolibri1_1", "kolibri"],
            &["Kolibri1_1ForCausalLM", "KolibriForCausalLM"],
            "Kolibri",
        )
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let hidden_size = require_positive_usize(map, flm_common::FIELD_HIDDEN_SIZE, arch)?;
        let num_hidden_layers =
            require_positive_usize(map, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize(map, flm_common::FIELD_VOCAB_SIZE, arch)?;
        let max_position_embeddings = extract_max_position_embeddings(map, None, arch)?;
        let tie_word_embeddings = get_bool_opt(map, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false);
        let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(map, hidden_size, arch)?;
        let sw_scalar =
            parse_positive_usize_any(map, &["sliding_window"], arch)?.map(WindowSize::new);
        let layer_types = parse_layer_types_strings(map, num_hidden_layers, arch)?;
        let rope = parse_hf_rope(
            map,
            RopeStyle::Neox,
            max_position_embeddings,
            Some(DEFAULT_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;

        let (mlp_cfgs, mlp_per_layer, residency) =
            parse_dense_or_moe_mlps(map, num_hidden_layers, arch)?;
        let mut attn_cfgs = Vec::new();
        let mut layers = Vec::with_capacity(num_hidden_layers);
        let mut indexed_layers = Vec::new();

        for (idx, (mlp_kind, mlp_cfg)) in mlp_per_layer.into_iter().enumerate() {
            let lt = layer_types
                .as_ref()
                .and_then(|v| v.get(idx))
                .map_or(LAYER_FULL, String::as_str);
            let is_sliding = lt == LAYER_SLIDING;
            if lt == LAYER_INDEXED {
                indexed_layers.push(idx);
            }
            let attn_spec = AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_heads),
                kv_heads: HeadCount::new(kv_heads),
                head_dim,
                qkv_bias: get_bool_opt(map, "attention_bias", false),
                qk_norm: get_bool_opt(map, "qk_norm", false).then_some(NormKind::RmsNorm),
                sliding_window: if is_sliding { sw_scalar } else { None },
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            });
            let attn_cfg = push_unique_attn_cfg(&mut attn_cfgs, attn_spec, arch)?;
            layers.push(LayerPlan::new(
                LayerIdx::new(idx),
                AttentionKind::Gqa,
                attn_cfg,
                mlp_kind,
                mlp_cfg,
            ));
        }

        let nested_ia = map.get("indexed_attention").and_then(Value::as_object);
        if indexed_layers.is_empty()
            && let Some(ia_obj) = nested_ia
        {
            if let Some(arr) = ia_obj
                .get("layer_ids")
                .or_else(|| ia_obj.get("indexed_layers"))
                .and_then(Value::as_array)
            {
                for (i, item) in arr.iter().enumerate() {
                    let Some(u) = item.as_u64() else {
                        return Err(ArchError::ParseError {
                            arch,
                            err: format!(
                                "'indexed_attention.layer_ids[{i}]' must be an integer, got {item}"
                            ),
                        });
                    };
                    let l = usize::try_from(u).map_err(|e| ArchError::ParseError {
                        arch,
                        err: format!("'indexed_attention.layer_ids[{i}]' overflow: {e}"),
                    })?;
                    if l < num_hidden_layers {
                        indexed_layers.push(l);
                    }
                }
            } else {
                indexed_layers.extend(0..num_hidden_layers);
            }
        }

        let ia_src = nested_ia.unwrap_or(map);
        let mut quirks = ArchQuirks::for_arch(arch);
        if !indexed_layers.is_empty() {
            let index_budget = parse_positive_usize_any(
                ia_src,
                &["index_budget", "indexer_budget", "index_topk"],
                arch,
            )?
            .unwrap_or(DEFAULT_INDEX_BUDGET);
            let index_head_dim =
                parse_positive_usize_any(ia_src, &["index_head_dim", "indexer_head_dim"], arch)?
                    .unwrap_or(head_dim);
            let index_n_heads =
                parse_positive_usize_any(ia_src, &["index_n_heads", "indexer_n_heads"], arch)?
                    .unwrap_or_else(|| DEFAULT_INDEX_N_HEADS.min(q_heads).max(1));
            let index_kv_heads =
                parse_positive_usize_any(ia_src, &["index_kv_heads", "indexer_kv_heads"], arch)?
                    .unwrap_or(DEFAULT_INDEX_KV_HEADS);
            let compress_ratio = parse_positive_usize_any(
                ia_src,
                &[
                    "compress_ratio",
                    "index_compress_ratio",
                    "indexer_compress_ratio",
                ],
                arch,
            )?
            .unwrap_or(DEFAULT_INDEX_COMPRESS_RATIO);
            quirks.extensions_mut().indexed_attention = Some(IndexedAttentionSpec {
                indexed_layers,
                index_budget,
                index_head_dim,
                index_n_heads,
                index_kv_heads,
                compress_ratio,
            });
        }

        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size,
                vocab_size,
                num_hidden_layers,
                max_position_embeddings,
                tie_word_embeddings,
            },
            layers,
            attn_cfgs,
            mlp_cfgs,
            rope,
            norm: NormSpec {
                eps: get_f64_opt(map, flm_common::FIELD_RMS_NORM_EPS, DEFAULT_RMS_EPS),
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency,
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}

/// Architecture adapter for `allenai/OLMicro` (`olmicro`, `OlmicroForCausalLM`) supporting
/// negative-eigenvalue Gated `DeltaNet` (`linear_allow_neg_eigval: true`) and split causal conv1d.
#[derive(Debug, Clone, Copy, Default)]
pub struct OlmicroArch;

impl Architecture for OlmicroArch {
    fn id(&self) -> ArchId {
        ArchId::OLMICRO
    }

    fn detect(&self, config_json: &Value) -> Detection {
        match_arch_or_model_type(
            config_json,
            &["olmicro"],
            &["OlmicroForCausalLM"],
            "OLMicro",
        )
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = self.id();
        let map = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let hidden_size = require_positive_usize(map, flm_common::FIELD_HIDDEN_SIZE, arch)?;
        let num_hidden_layers =
            require_positive_usize(map, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize(map, flm_common::FIELD_VOCAB_SIZE, arch)?;
        let max_position_embeddings = extract_max_position_embeddings(map, None, arch)?;
        let tie_word_embeddings = get_bool_opt(map, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false);
        let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(map, hidden_size, arch)?;
        let linear_key_heads =
            parse_positive_usize_any(map, &["linear_num_key_heads"], arch)?.unwrap_or(kv_heads);
        let linear_value_heads =
            parse_positive_usize_any(map, &["linear_num_value_heads"], arch)?.unwrap_or(q_heads);
        let linear_key_dim =
            parse_positive_usize_any(map, &["linear_key_head_dim"], arch)?.unwrap_or(head_dim);
        let linear_value_dim =
            parse_positive_usize_any(map, &["linear_value_head_dim"], arch)?.unwrap_or(head_dim);
        let conv_kernel = parse_positive_usize_any(map, &["linear_conv_kernel_dim"], arch)?
            .unwrap_or(DEFAULT_CONV_KERNEL);
        let allow_neg = get_bool_opt(map, "linear_allow_neg_eigval", true);

        let full_spec = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(q_heads),
            kv_heads: HeadCount::new(kv_heads),
            head_dim,
            qkv_bias: get_bool_opt(map, "attention_bias", false),
            qk_norm: get_bool_opt(map, "use_head_qk_norm", true).then_some(NormKind::RmsNorm),
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: get_bool_opt(map, "use_attention_gate", false),
            rope_mode: GqaRopeMode::Rotary,
        });
        let linear_spec = AttentionSpec::Kda(KdaSpec {
            num_heads: HeadCount::new(linear_value_heads),
            head_dim: linear_value_dim,
            conv_kernel_size: conv_kernel,
            conv_dim: linear_key_heads
                .saturating_mul(linear_key_dim)
                .saturating_mul(2)
                .saturating_add(linear_value_heads.saturating_mul(linear_value_dim)),
        });

        let layer_types = parse_layer_types_strings(map, num_hidden_layers, arch)?;
        let (mlp_cfgs, mlp_per_layer, residency) =
            parse_dense_or_moe_mlps(map, num_hidden_layers, arch)?;
        let mut layers = Vec::with_capacity(num_hidden_layers);
        for (idx, (mlp_kind, mlp_cfg)) in mlp_per_layer.into_iter().enumerate() {
            let is_linear = layer_types
                .as_ref()
                .and_then(|v| v.get(idx))
                .map_or(idx % 5 != 4, |s| s == LAYER_LINEAR);
            let (attention, attn_cfg) = if is_linear {
                (AttentionKind::Kda, CfgIdx::new(1))
            } else {
                (AttentionKind::Gqa, CfgIdx::new(0))
            };
            layers.push(LayerPlan::new(
                LayerIdx::new(idx),
                attention,
                attn_cfg,
                mlp_kind,
                mlp_cfg,
            ));
        }

        let rope = parse_hf_rope(
            map,
            RopeStyle::Neox,
            max_position_embeddings,
            Some(DEFAULT_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;
        let mut quirks = ArchQuirks::for_arch(arch);
        quirks.extensions_mut().linear_allow_neg_eigval = allow_neg;
        if let Some(scale) = map.get("embed_scale").and_then(Value::as_f64) {
            let mult = flm_common::sampling::f64_to_f32_lossy(scale, 1.0_f32);
            if mult.is_finite() && mult > 0.0 && (mult - 1.0_f32).abs() > f32::EPSILON {
                quirks.scaling_mut().embedding_multiplier = Some(mult);
            }
        }

        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size,
                vocab_size,
                num_hidden_layers,
                max_position_embeddings,
                tie_word_embeddings,
            },
            layers,
            attn_cfgs: vec![full_spec, linear_spec],
            mlp_cfgs,
            rope,
            norm: NormSpec {
                eps: get_f64_opt(map, flm_common::FIELD_RMS_NORM_EPS, DEFAULT_RMS_EPS),
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency,
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &QWEN_NAMER
    }
}
