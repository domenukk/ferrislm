//! `Muse-Glimmer` text adapter (`meta-models/Muse-Glimmer-1.5-30B`, `LoyalAI/Loyal-Puli-30B`).
//!
//! Dense GQA with a weightless norm on the token embeddings, scaleless QK norm with a constant query
//! gain, an elementwise sigmoid gate on the attention output, norms before and after both
//! sub-layers, sliding-window layers with `RoPE` interleaved with full-attention layers without
//! positions, and scaled, `tanh`-capped logits. Reference: `transformers` `modeling_muse_glimmer.py`.
//! Only the text path is implemented; the vision tower of the checkpoint is not loaded.

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    GqaRopeMode, GqaSpec, HeadCount, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, NormKind,
    NormSpec, ResidencyPolicy, RopeStyle, WindowSize,
    spec::{MuseGlimmerSpec, parse_hf_rope},
};
use serde_json::{Map, Value};

use super::{
    helpers::{
        extract_max_position_embeddings, extract_quant_scheme, extract_strict_gqa_heads,
        get_bool_opt, require_positive_usize,
    },
    llama::namer::LLAMA_NAMER,
    namer::TensorNamer,
    registry::{
        ArchError, Architecture, Confidence, Detection, ERR_EXPECTED_JSON_OBJECT, RejectReason,
    },
};

const HF_ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";
const KEY_TEXT_CONFIG: &str = "text_config";
const KEY_LAYER_TYPES: &str = "layer_types";
const KEY_LAYER_ROPE_THETA: &str = "layer_rope_theta";
const KEY_HIDDEN_ACTIVATION: &str = "hidden_activation";
const KEY_ATTENTION_BIAS: &str = "attention_bias";
const KEY_POST_NORM_EPS: &str = "post_norm_eps";
const KEY_QK_SCALE_FACTOR: &str = "qk_scale_factor";
const KEY_OUTPUT_MULTIPLIER: &str = "output_multiplier";
const KEY_FINAL_LOGIT_SOFTCAPPING: &str = "final_logit_softcapping";
const KEY_SLIDING_WINDOW: &str = "sliding_window";
const LAYER_SLIDING: &str = "sliding_attention";
const LAYER_FULL: &str = "full_attention";
const ACTIVATION_SILU: &str = "silu";
/// `layer_rope_theta` entry that disables rotary embeddings for its layer.
const THETA_NO_POSITIONS: f64 = 0.0;
const SLIDING_CFG: u16 = 0;
const FULL_CFG: u16 = 1;

/// Every `text_config` key this adapter interprets or knows to be irrelevant for inference.
const KNOWN_TEXT_KEYS: [&str; 32] = [
    KEY_LAYER_TYPES,
    KEY_LAYER_ROPE_THETA,
    KEY_HIDDEN_ACTIVATION,
    KEY_ATTENTION_BIAS,
    KEY_POST_NORM_EPS,
    KEY_QK_SCALE_FACTOR,
    KEY_OUTPUT_MULTIPLIER,
    KEY_FINAL_LOGIT_SOFTCAPPING,
    KEY_SLIDING_WINDOW,
    "attention_dropout",
    "bos_token_id",
    "dtype",
    "eos_token_id",
    "head_dim",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "max_position_embeddings",
    "model_type",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "pad_token_id",
    "rms_norm_eps",
    "rope_parameters",
    "tie_word_embeddings",
    "torch_dtype",
    "transformers_version",
    "use_cache",
    "vocab_size",
    "architectures",
    "_name_or_path",
];

/// `Muse-Glimmer` dense GQA text adapter.
#[derive(Debug, Clone, Copy, Default)]
pub struct MuseGlimmerArch;

/// Values shared by the `config.json` and GGUF front ends.
#[derive(Debug, Clone)]
pub(crate) struct MuseGlimmerParams {
    pub(crate) dims: Dims,
    pub(crate) q_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) intermediate: usize,
    pub(crate) sliding_window: usize,
    /// Per layer: `true` for sliding-window attention with `RoPE`, `false` for full attention
    /// without positions.
    pub(crate) sliding_layers: Vec<bool>,
    pub(crate) rms_norm_eps: f64,
    pub(crate) logit_scale: f32,
    pub(crate) spec: MuseGlimmerSpec,
}

/// Build the canonical spec for a `Muse-Glimmer` text model.
pub(crate) fn build_spec(
    params: &MuseGlimmerParams,
    rope: flm_common::RopeSpec,
    quant: flm_common::QuantScheme,
) -> ModelSpec {
    let gqa = |sliding_window, rope_mode| {
        AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(params.q_heads),
            kv_heads: HeadCount::new(params.kv_heads),
            head_dim: params.head_dim,
            qkv_bias: false,
            qk_norm: Some(NormKind::RmsNorm),
            sliding_window,
            logit_softcap: None,
            attn_output_gate: true,
            rope_mode,
        })
    };
    let layers = params
        .sliding_layers
        .iter()
        .enumerate()
        .map(|(idx, &sliding)| {
            LayerPlan::new(
                LayerIdx::new(idx),
                AttentionKind::Gqa,
                CfgIdx::new(if sliding { SLIDING_CFG } else { FULL_CFG }),
                MlpKind::Dense,
                CfgIdx::new(0),
            )
        })
        .collect();
    let mut quirks = ArchQuirks::for_arch(ArchId::MUSE_GLIMMER);
    quirks.scaling_mut().logit_scale = Some(params.logit_scale);
    quirks.extensions_mut().muse_glimmer = Some(params.spec);
    ModelSpec {
        arch: ArchId::MUSE_GLIMMER,
        dims: params.dims,
        layers,
        attn_cfgs: vec![
            gqa(
                Some(WindowSize::new(params.sliding_window)),
                GqaRopeMode::Rotary,
            ),
            gqa(None, GqaRopeMode::NoPositionalEncoding),
        ],
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate: params.intermediate,
            act: ActKind::Swiglu,
        })],
        rope,
        norm: NormSpec {
            eps: params.rms_norm_eps,
            kind: NormKind::RmsNorm,
        },
        quant,
        residency: ResidencyPolicy::Resident,
        quirks,
    }
}

fn parse_error(err: impl std::fmt::Display) -> ArchError {
    ArchError::ParseError {
        arch: ArchId::MUSE_GLIMMER,
        err: err.to_string(),
    }
}

fn unsupported(feature: &str, value: &Value) -> ArchError {
    ArchError::UnsupportedFeature {
        arch: ArchId::MUSE_GLIMMER,
        feature: feature.to_owned(),
        value: value.to_string(),
    }
}

fn require_f64(map: &Map<String, Value>, key: &str) -> Result<f64, ArchError> {
    map.get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| parse_error(format!("'{key}' must be a positive number")))
}

fn require_array<'a>(
    map: &'a Map<String, Value>,
    key: &str,
    len: usize,
) -> Result<&'a [Value], ArchError> {
    map.get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .filter(|a| a.len() == len)
        .ok_or_else(|| parse_error(format!("'{key}' must list {len} layers")))
}

/// Decode `layer_types` and check that `layer_rope_theta` pairs `RoPE` with sliding layers only.
fn parse_sliding_layers(
    map: &Map<String, Value>,
    num_layers: usize,
    rope_theta: f64,
) -> Result<Vec<bool>, ArchError> {
    let thetas = require_array(map, KEY_LAYER_ROPE_THETA, num_layers)?;
    require_array(map, KEY_LAYER_TYPES, num_layers)?
        .iter()
        .zip(thetas)
        .map(|(kind, theta)| {
            let (sliding, expected_theta) = match kind.as_str() {
                Some(LAYER_SLIDING) => (true, rope_theta),
                Some(LAYER_FULL) => (false, THETA_NO_POSITIONS),
                _ => return Err(unsupported(KEY_LAYER_TYPES, kind)),
            };
            if theta
                .as_f64()
                .is_none_or(|t| (t - expected_theta).abs() > f64::EPSILON)
            {
                return Err(unsupported(KEY_LAYER_ROPE_THETA, theta));
            }
            Ok(sliding)
        })
        .collect()
}

fn parse_text_config(
    map: &Map<String, Value>,
    tie_word_embeddings: bool,
    quant: flm_common::QuantScheme,
) -> Result<ModelSpec, ArchError> {
    let arch = ArchId::MUSE_GLIMMER;
    if let Some((key, value)) = map
        .iter()
        .find(|(k, _)| !KNOWN_TEXT_KEYS.contains(&k.as_str()))
    {
        return Err(unsupported(key, value));
    }
    if let Some(act) = map.get(KEY_HIDDEN_ACTIVATION)
        && act.as_str() != Some(ACTIVATION_SILU)
    {
        return Err(unsupported(KEY_HIDDEN_ACTIVATION, act));
    }
    if get_bool_opt(map, KEY_ATTENTION_BIAS, false) {
        return Err(unsupported(KEY_ATTENTION_BIAS, &Value::Bool(true)));
    }
    let hidden_size = require_positive_usize(map, flm_common::FIELD_HIDDEN_SIZE, arch)?;
    let num_hidden_layers = require_positive_usize(map, flm_common::FIELD_NUM_HIDDEN_LAYERS, arch)?;
    let max_position_embeddings = extract_max_position_embeddings(map, None, arch)?;
    let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(map, hidden_size, arch)?;
    let rope =
        parse_hf_rope(map, RopeStyle::Neox, max_position_embeddings, None).map_err(parse_error)?;
    let rms_norm_eps = require_f64(map, flm_common::FIELD_RMS_NORM_EPS)?;
    let to_f32 =
        |key| require_f64(map, key).map(|v| flm_common::sampling::f64_to_f32_lossy(v, f32::NAN));
    let params = MuseGlimmerParams {
        dims: Dims {
            hidden_size,
            vocab_size: require_positive_usize(map, flm_common::FIELD_VOCAB_SIZE, arch)?,
            num_hidden_layers,
            max_position_embeddings,
            tie_word_embeddings: get_bool_opt(
                map,
                flm_common::FIELD_TIE_WORD_EMBEDDINGS,
                tie_word_embeddings,
            ),
        },
        q_heads,
        kv_heads,
        head_dim,
        intermediate: require_positive_usize(map, flm_common::FIELD_INTERMEDIATE_SIZE, arch)?,
        sliding_window: require_positive_usize(map, KEY_SLIDING_WINDOW, arch)?,
        sliding_layers: parse_sliding_layers(map, num_hidden_layers, rope.theta)?,
        rms_norm_eps,
        logit_scale: to_f32(KEY_OUTPUT_MULTIPLIER)?,
        spec: MuseGlimmerSpec {
            embedding_norm_eps: rms_norm_eps,
            post_norm_eps: require_f64(map, KEY_POST_NORM_EPS)?,
            query_gain: to_f32(KEY_QK_SCALE_FACTOR)?,
            final_logit_softcapping: to_f32(KEY_FINAL_LOGIT_SOFTCAPPING)?,
        },
    };
    Ok(build_spec(&params, rope, quant))
}

impl Architecture for MuseGlimmerArch {
    fn id(&self) -> ArchId {
        ArchId::MUSE_GLIMMER
    }

    fn detect(&self, config_json: &Value) -> Detection {
        let Some(map) = config_json.as_object() else {
            return Detection::Reject(RejectReason::Custom(ERR_EXPECTED_JSON_OBJECT.to_owned()));
        };
        let has_architecture = map
            .get(flm_common::FIELD_ARCHITECTURES)
            .and_then(Value::as_array)
            .is_some_and(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .any(|s| s == HF_ARCHITECTURE)
            });
        let has_model_type = map
            .get(flm_common::FIELD_MODEL_TYPE)
            .and_then(Value::as_str)
            .is_some_and(|m| m == self.id().as_str());
        if has_architecture || has_model_type {
            Detection::Claim(Confidence::Exact)
        } else {
            Detection::Reject(RejectReason::MismatchedArchitecture(format!(
                "Missing '{HF_ARCHITECTURE}' in architectures array"
            )))
        }
    }

    fn spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let top = config_json
            .as_object()
            .ok_or_else(|| parse_error(ERR_EXPECTED_JSON_OBJECT))?;
        let text = top
            .get(KEY_TEXT_CONFIG)
            .and_then(Value::as_object)
            .ok_or_else(|| parse_error(format!("missing '{KEY_TEXT_CONFIG}'")))?;
        let tie = get_bool_opt(top, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false);
        parse_text_config(text, tie, extract_quant_scheme(config_json))
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}
