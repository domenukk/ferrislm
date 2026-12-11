//! `LiquidAI/LFM3` (`lfm3` / `lfm3_omni` / `lfm3_audio`) architecture adapter (`Track L207.B`).
//!
//! Supports:
//! - Hybrid `conv` (depthwise causal short convolution with `conv_L_cache = 7`, `4`, or `3`) +
//!   `sliding_attention` + `full_attention` layers.
//! - Zero-tail partial `RoPE` (`inv_freq` evaluated over full `head_dim`, zeroed beyond
//!   `floor(partial_rotary_factor * head_dim) / 2`).
//! - Per-layer-type `rope_parameters` (`full_attention` vs `sliding_attention` with independent
//!   `rope_theta`, `partial_rotary_factor`, and `rope_type` such as `YaRN` vs `default`).
//! - Sandwich norms (`use_sandwich_norm: true`).

pub mod namer;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    ExpertCount, ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, Mamba2Spec,
    MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, ResidencyPolicy, RopeScaling,
    RopeSpec, RopeStyle, RoutingSpec, SoftmaxTopKSpec, StreamOptions, WindowSize,
    spec::{
        FULL_ROTARY_FACTOR, Lfm3ConvSpec, Lfm3Modality, PerLayerRopeEntry, ZeroTailRopeSpec,
        parse_hf_rope, parse_hf_rope_section,
    },
};
pub use namer::{
    LFM3_NAMER, Lfm3Namer, PATTERN_LFM3_EMBED_TOKENS, PATTERN_LFM3_FINAL_NORM, PATTERN_LFM3_LM_HEAD,
};
use serde_json::{Map, Value};

use crate::arch::{
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, get_f64_opt, parse_positive_usize_any, require_positive_usize,
        require_positive_usize_any,
    },
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
        detect_active_loop_feature, detect_active_mhc_feature, detect_unsupported_activation,
    },
};

/// Canonical architecture identifier for `LiquidAI/LFM3` (`"lfm3"`).
pub const ARCH_ID_LFM3: ArchId = ArchId::LFM3;
/// Canonical `HuggingFace` `model_type` for text `LFM3`.
pub const MODEL_TYPE_LFM3: &str = "lfm3";
/// Nested text backbone `model_type` for `LFM3`.
pub const MODEL_TYPE_LFM3_TEXT: &str = "lfm3_text";
/// Canonical `HuggingFace` `model_type` for `LFM3-Omni`.
pub const MODEL_TYPE_LFM3_OMNI: &str = "lfm3_omni";
/// Canonical `HuggingFace` `model_type` for `LFM3-Audio`.
pub const MODEL_TYPE_LFM3_AUDIO: &str = "lfm3_audio";

/// Supported `LFM3` `HuggingFace` `model_type` values.
pub const LFM3_MODEL_TYPES: &[&str] = &[
    MODEL_TYPE_LFM3,
    MODEL_TYPE_LFM3_TEXT,
    MODEL_TYPE_LFM3_OMNI,
    MODEL_TYPE_LFM3_AUDIO,
];

/// Supported `LFM3` `HuggingFace` `architectures` class tags.
pub const LFM3_ARCH_TAGS: &[&str] = &[
    "Lfm3ForCausalLM",
    "Lfm3ForConditionalGeneration",
    "Lfm3OmniForConditionalGeneration",
    "Lfm3AudioForConditionalGeneration",
    "Lfm3AudioForCausalLM",
];

/// Default short-convolution kernel cache width for `LFM3` (`conv_L_cache = 7`).
pub const DEFAULT_LFM3_CONV_L_CACHE: usize = 7;
const MIN_CONV_L_CACHE: usize = 2;
const DEFAULT_LFM3_ROPE_THETA: f64 = 1_000_000.0;
const DEFAULT_LFM3_RMS_NORM_EPS: f64 = 1e-5;
const DEFAULT_LFM3_ATTN_PERIOD: usize = 4;
const DEFAULT_LFM3_MOE_TOP_K: usize = 4;
const SHORT_CONV_D_STATE: usize = 1;

const FIELD_TEXT_CONFIG: &str = "text_config";
const FIELD_CONV_L_CACHE: &str = "conv_L_cache";
const FIELD_CONV_KERNEL: &str = "conv_kernel";
const FIELD_USE_SANDWICH_NORM: &str = "use_sandwich_norm";
const FIELD_LAYER_TYPES: &str = "layer_types";
const FIELD_FULL_ATTN_IDXS: &str = "full_attn_idxs";
const FIELD_SLIDING_WINDOW: &str = "sliding_window";
const FIELD_ROPE_PARAMETERS: &str = "rope_parameters";
const FIELD_FULL_ATTENTION: &str = "full_attention";
const FIELD_SLIDING_ATTENTION: &str = "sliding_attention";
const FIELD_CONV: &str = "conv";
const FIELD_SHORT_CONV: &str = "short_conv";
const FIELD_ZERO_TAIL_PARTIAL_ROPE: &str = "zero_tail_partial_rope";
const FIELD_ATTENTION_BIAS: &str = "attention_bias";
const FIELD_USE_QK_NORM: &str = "use_qk_norm";
const FIELD_QK_NORM: &str = "qk_norm";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lfm3LayerKind {
    Conv,
    SlidingAttention,
    FullAttention,
}

fn detect_lfm3_modality(
    top_map: &Map<String, Value>,
    text_map: &Map<String, Value>,
) -> Lfm3Modality {
    let mt = top_map
        .get(flm_common::FIELD_MODEL_TYPE)
        .and_then(Value::as_str)
        .or_else(|| {
            text_map
                .get(flm_common::FIELD_MODEL_TYPE)
                .and_then(Value::as_str)
        });
    if let Some(m) = mt {
        if m.eq_ignore_ascii_case(MODEL_TYPE_LFM3_OMNI) {
            return Lfm3Modality::Omni;
        }
        if m.eq_ignore_ascii_case(MODEL_TYPE_LFM3_AUDIO) {
            return Lfm3Modality::Audio;
        }
    }
    if let Some(archs) = top_map
        .get(flm_common::FIELD_ARCHITECTURES)
        .and_then(Value::as_array)
    {
        for tag in archs.iter().filter_map(Value::as_str) {
            if tag.contains("Omni") {
                return Lfm3Modality::Omni;
            }
            if tag.contains("Audio") {
                return Lfm3Modality::Audio;
            }
        }
    }
    Lfm3Modality::Text
}

fn parse_lfm3_schedule(
    map: &Map<String, Value>,
    num_hidden_layers: usize,
    has_sliding_window: bool,
    arch: ArchId,
) -> Result<Vec<Lfm3LayerKind>, ArchError> {
    if let Some(raw) = map.get(FIELD_LAYER_TYPES)
        && !raw.is_null()
    {
        let Some(arr) = raw.as_array() else {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{FIELD_LAYER_TYPES}' must be an array, got {raw}"),
            });
        };
        if arr.len() != num_hidden_layers {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_LAYER_TYPES}' length ({}) must equal num_hidden_layers ({num_hidden_layers})",
                    arr.len()
                ),
            });
        }
        let mut out = Vec::with_capacity(num_hidden_layers);
        for entry in arr {
            let Some(s) = entry.as_str() else {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("'{FIELD_LAYER_TYPES}' entries must be strings, got {entry}"),
                });
            };
            let kind = match s {
                FIELD_CONV | FIELD_SHORT_CONV => Lfm3LayerKind::Conv,
                FIELD_SLIDING_ATTENTION => Lfm3LayerKind::SlidingAttention,
                FIELD_FULL_ATTENTION => Lfm3LayerKind::FullAttention,
                other => {
                    return Err(ArchError::UnsupportedFeature {
                        arch,
                        feature: FIELD_LAYER_TYPES.to_owned(),
                        value: other.to_owned(),
                    });
                }
            };
            out.push(kind);
        }
        return Ok(out);
    }

    if let Some(full_idxs) = map.get(FIELD_FULL_ATTN_IDXS).and_then(Value::as_array) {
        let mut is_full = vec![false; num_hidden_layers];
        for entry in full_idxs {
            let Some(u) = entry.as_u64() else {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("'{FIELD_FULL_ATTN_IDXS}' entries must be integers, got {entry}"),
                });
            };
            let idx = usize::try_from(u).map_err(|err| ArchError::ParseError {
                arch,
                err: format!("'{FIELD_FULL_ATTN_IDXS}' index overflow: {err}"),
            })?;
            let slot = is_full.get_mut(idx).ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_FULL_ATTN_IDXS}' index {idx} out of range for num_hidden_layers={num_hidden_layers}"
                ),
            })?;
            *slot = true;
        }
        return Ok(is_full
            .into_iter()
            .map(|full| {
                if full {
                    Lfm3LayerKind::FullAttention
                } else {
                    Lfm3LayerKind::Conv
                }
            })
            .collect());
    }

    Ok((0..num_hidden_layers)
        .map(|idx| {
            if (idx + 1).is_multiple_of(DEFAULT_LFM3_ATTN_PERIOD) {
                Lfm3LayerKind::FullAttention
            } else if has_sliding_window && idx.is_multiple_of(2) {
                Lfm3LayerKind::SlidingAttention
            } else {
                Lfm3LayerKind::Conv
            }
        })
        .collect())
}

fn parse_lfm3_rope_and_per_layer(
    map: &Map<String, Value>,
    schedule: &[Lfm3LayerKind],
    max_pos: usize,
    arch: ArchId,
) -> Result<(RopeSpec, ZeroTailRopeSpec), ArchError> {
    let default_theta = map
        .get(flm_common::spec::FIELD_ROPE_THETA)
        .and_then(Value::as_f64)
        .unwrap_or(DEFAULT_LFM3_ROPE_THETA);
    let zero_tail_default = get_bool_opt(map, FIELD_ZERO_TAIL_PARTIAL_ROPE, true);

    let rp_obj = map.get(FIELD_ROPE_PARAMETERS).and_then(Value::as_object);
    let full_sec = rp_obj
        .and_then(|rp| rp.get(FIELD_FULL_ATTENTION))
        .and_then(Value::as_object);
    let slide_sec = rp_obj
        .and_then(|rp| rp.get(FIELD_SLIDING_ATTENTION))
        .and_then(Value::as_object);

    if full_sec.is_some() || slide_sec.is_some() {
        let top_partial = map
            .get(flm_common::spec::FIELD_PARTIAL_ROTARY_FACTOR)
            .and_then(Value::as_f64)
            .unwrap_or(FULL_ROTARY_FACTOR);
        let fallback_rope = RopeSpec {
            theta: default_theta,
            style: RopeStyle::Neox,
            partial_rotary_factor: top_partial,
            scaling: RopeScaling::None,
        };
        let full_rope = match full_sec {
            Some(sec) => parse_hf_rope_section(sec, RopeStyle::Neox, max_pos, Some(default_theta))
                .map_err(|err| ArchError::ParseError {
                    arch,
                    err: err.to_string(),
                })?,
            None => fallback_rope,
        };
        let slide_rope = match slide_sec {
            Some(sec) => {
                parse_hf_rope_section(sec, RopeStyle::Neox, max_pos, Some(full_rope.theta))
                    .map_err(|err| ArchError::ParseError {
                        arch,
                        err: err.to_string(),
                    })?
            }
            None => full_rope.clone(),
        };

        let per_layer = schedule
            .iter()
            .map(|&kind| match kind {
                Lfm3LayerKind::Conv => None,
                Lfm3LayerKind::FullAttention => Some(PerLayerRopeEntry {
                    theta: full_rope.theta,
                    partial_rotary_factor: full_rope.partial_rotary_factor,
                    zero_tail: zero_tail_default,
                    scaling: full_rope.scaling.clone(),
                }),
                Lfm3LayerKind::SlidingAttention => Some(PerLayerRopeEntry {
                    theta: slide_rope.theta,
                    partial_rotary_factor: slide_rope.partial_rotary_factor,
                    zero_tail: zero_tail_default,
                    scaling: slide_rope.scaling.clone(),
                }),
            })
            .collect();

        return Ok((
            full_rope,
            ZeroTailRopeSpec {
                zero_tail_partial_rope: zero_tail_default,
                per_layer,
            },
        ));
    }

    let base_rope = parse_hf_rope(map, RopeStyle::Neox, max_pos, Some(DEFAULT_LFM3_ROPE_THETA))
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;
    let per_layer = schedule
        .iter()
        .map(|&kind| match kind {
            Lfm3LayerKind::Conv => None,
            Lfm3LayerKind::FullAttention | Lfm3LayerKind::SlidingAttention => {
                Some(PerLayerRopeEntry {
                    theta: base_rope.theta,
                    partial_rotary_factor: base_rope.partial_rotary_factor,
                    zero_tail: zero_tail_default,
                    scaling: base_rope.scaling.clone(),
                })
            }
        })
        .collect();
    Ok((
        base_rope,
        ZeroTailRopeSpec {
            zero_tail_partial_rope: zero_tail_default,
            per_layer,
        },
    ))
}

/// Architecture adapter for `LiquidAI/LFM3`, `LFM3-Omni`, and `LFM3-Audio`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Lfm3Arch;

fn parse_lfm3_mlp_cfgs(
    map: &Map<String, Value>,
    arch: ArchId,
) -> Result<(Vec<MlpSpec>, MlpKind, ResidencyPolicy), ArchError> {
    let num_experts = parse_positive_usize_any(
        map,
        &["num_experts", "n_routed_experts", "num_local_experts"],
        arch,
    )?;
    if let Some(n_routed) = num_experts.filter(|&n| n > 1) {
        let top_k = parse_positive_usize_any(map, &["num_experts_per_tok", "top_k"], arch)?
            .unwrap_or_else(|| DEFAULT_LFM3_MOE_TOP_K.min(n_routed));
        if top_k > n_routed {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'num_experts_per_tok' ({top_k}) cannot exceed routed experts ({n_routed})"
                ),
            });
        }
        let moe_inter = require_positive_usize_any(
            map,
            &["moe_intermediate_size", flm_common::FIELD_INTERMEDIATE_SIZE],
            arch,
        )?;
        Ok((
            vec![MlpSpec::Moe(MoeSpec {
                n_routed: ExpertCount::new(n_routed),
                top_k: ExpertCount::new(top_k),
                shared: None,
                intermediate: moe_inter,
                act: ActKind::Silu,
                routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec {
                    norm_topk: get_bool_opt(map, "norm_topk_prob", true),
                })),
                layout: ExpertLayout::Stacked,
            })],
            MlpKind::Moe,
            ResidencyPolicy::StreamedExperts(StreamOptions::baseline()),
        ))
    } else {
        let inter = require_positive_usize_any(
            map,
            &[flm_common::FIELD_INTERMEDIATE_SIZE, "block_ff_dim"],
            arch,
        )?;
        Ok((
            vec![MlpSpec::Dense(DenseMlpSpec {
                intermediate: inter,
                act: ActKind::Silu,
            })],
            MlpKind::Dense,
            ResidencyPolicy::Resident,
        ))
    }
}

impl Architecture for Lfm3Arch {
    fn id(&self) -> ArchId {
        ARCH_ID_LFM3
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
        if let Some(archs) = top_map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        {
            let matched = archs
                .iter()
                .filter_map(Value::as_str)
                .any(|s| LFM3_ARCH_TAGS.iter().any(|tag| s.eq_ignore_ascii_case(tag)));
            if matched {
                return Detection::Claim(Confidence::Exact);
            }
            return Detection::Reject(RejectReason::MismatchedArchitecture(
                "Missing 'Lfm3*' in architectures array".to_owned(),
            ));
        }
        let mt_match = |m: &Map<String, Value>| {
            m.get(flm_common::FIELD_MODEL_TYPE)
                .and_then(Value::as_str)
                .is_some_and(|mt| {
                    LFM3_MODEL_TYPES
                        .iter()
                        .any(|expected| mt.eq_ignore_ascii_case(expected))
                })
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
            "Missing 'lfm3' model_type or 'Lfm3*' architecture".to_owned(),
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
        let (map, top_fallback) =
            if let Some(tc) = top_map.get(FIELD_TEXT_CONFIG).and_then(Value::as_object) {
                (tc, Some(top_map))
            } else {
                (top_map, None)
            };

        let hidden_size = require_positive_usize(map, flm_common::FIELD_HIDDEN_SIZE, arch)?;
        let num_hidden_layers =
            require_positive_usize(map, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = match parse_positive_usize_any(map, &[flm_common::FIELD_VOCAB_SIZE], arch)?
        {
            Some(v) => v,
            None => require_positive_usize(top_map, flm_common::FIELD_VOCAB_SIZE, arch)?,
        };
        let max_position_embeddings = extract_max_position_embeddings(map, top_fallback, arch)?;
        let tie_word_embeddings = get_bool_opt(map, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false);
        let dims = Dims {
            hidden_size,
            vocab_size,
            num_hidden_layers,
            max_position_embeddings,
            tie_word_embeddings,
        };

        let conv_l_cache =
            parse_positive_usize_any(map, &[FIELD_CONV_L_CACHE, FIELD_CONV_KERNEL], arch)?
                .unwrap_or(DEFAULT_LFM3_CONV_L_CACHE);
        if conv_l_cache < MIN_CONV_L_CACHE {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_CONV_L_CACHE}' must be >= {MIN_CONV_L_CACHE}, got {conv_l_cache}"
                ),
            });
        }
        let use_sandwich_norm = get_bool_opt(map, FIELD_USE_SANDWICH_NORM, true);
        let modality = detect_lfm3_modality(top_map, map);

        let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(map, hidden_size, arch)?;
        let sliding_window = parse_positive_usize_any(map, &[FIELD_SLIDING_WINDOW], arch)?;
        let schedule = parse_lfm3_schedule(map, num_hidden_layers, sliding_window.is_some(), arch)?;

        let qkv_bias = get_bool_opt(map, FIELD_ATTENTION_BIAS, false);
        let qk_norm = if get_bool_opt(
            map,
            FIELD_USE_QK_NORM,
            get_bool_opt(map, FIELD_QK_NORM, true),
        ) {
            Some(NormKind::RmsNorm)
        } else {
            None
        };

        let mut attn_cfgs = Vec::new();
        let full_cfg_idx = CfgIdx::new(0);
        attn_cfgs.push(AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(q_heads),
            kv_heads: HeadCount::new(kv_heads),
            head_dim,
            qkv_bias,
            qk_norm,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: GqaRopeMode::Rotary,
        }));

        let sliding_cfg_idx = if schedule.contains(&Lfm3LayerKind::SlidingAttention) {
            let win = sliding_window.ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_LAYER_TYPES}' contains '{FIELD_SLIDING_ATTENTION}' but '{FIELD_SLIDING_WINDOW}' is missing"
                ),
            })?;
            let idx = u16::try_from(attn_cfgs.len()).map_err(|err| ArchError::ParseError {
                arch,
                err: format!("attn_cfgs index overflow: {err}"),
            })?;
            attn_cfgs.push(AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(q_heads),
                kv_heads: HeadCount::new(kv_heads),
                head_dim,
                qkv_bias,
                qk_norm,
                sliding_window: Some(WindowSize::new(win)),
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::Rotary,
            }));
            Some(CfgIdx::new(idx))
        } else {
            None
        };

        let conv_cfg_idx = if schedule.contains(&Lfm3LayerKind::Conv) {
            let conv_head_dim = if hidden_size.is_multiple_of(q_heads) {
                hidden_size.div_euclid(q_heads)
            } else {
                hidden_size
            };
            let conv_heads = if conv_head_dim == hidden_size {
                1
            } else {
                q_heads
            };
            let idx = u16::try_from(attn_cfgs.len()).map_err(|err| ArchError::ParseError {
                arch,
                err: format!("attn_cfgs index overflow: {err}"),
            })?;
            attn_cfgs.push(AttentionSpec::Mamba2(Mamba2Spec {
                num_heads: HeadCount::new(conv_heads),
                head_dim: conv_head_dim,
                d_state: SHORT_CONV_D_STATE,
                conv_kernel_size: conv_l_cache,
            }));
            Some(CfgIdx::new(idx))
        } else {
            None
        };

        let (mlp_cfgs, mlp_kind, residency) = parse_lfm3_mlp_cfgs(map, arch)?;

        let layers = schedule
            .iter()
            .enumerate()
            .map(|(idx, &kind)| {
                let (attention, attn_cfg) = match kind {
                    Lfm3LayerKind::FullAttention => (AttentionKind::Gqa, full_cfg_idx),
                    Lfm3LayerKind::SlidingAttention => {
                        (AttentionKind::Gqa, sliding_cfg_idx.unwrap_or(full_cfg_idx))
                    }
                    Lfm3LayerKind::Conv => {
                        (AttentionKind::Mamba2, conv_cfg_idx.unwrap_or(full_cfg_idx))
                    }
                };
                LayerPlan {
                    layer_idx: LayerIdx::new(idx),
                    attention,
                    attn_cfg,
                    mlp: mlp_kind,
                    mlp_cfg: CfgIdx::new(0),
                }
            })
            .collect();

        let (rope, zero_tail_rope) =
            parse_lfm3_rope_and_per_layer(map, &schedule, dims.max_position_embeddings, arch)?;
        let rms_norm_eps = get_f64_opt(
            map,
            flm_common::FIELD_RMS_NORM_EPS,
            DEFAULT_LFM3_RMS_NORM_EPS,
        );

        let mut quirks = ArchQuirks::for_arch(arch);
        let ext = quirks.extensions_mut();
        ext.zero_tail_rope = Some(zero_tail_rope);
        ext.lfm3 = Some(Lfm3ConvSpec {
            conv_l_cache,
            use_sandwich_norm,
            modality,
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
            residency,
            quirks,
        })
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LFM3_NAMER
    }
}
