//! `Dory 2.0` adapter (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B`).
//!
//! Single-mixer blocks of gated delta products, attention without positional encoding, and
//! squared-`ReLU` MLPs. The middle blocks run several times per token in a gated state recurrence.
//!
//! The checkpoint ships no modeling code; the reference is the `dory2` graph of `llama.cpp`
//! (PR #32766).

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, GqaRopeMode, GqaSpec,
    HeadCount, Mamba2Spec, MlpSpec, ModelSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy,
    RopeScaling, RopeSpec, RopeStyle,
    spec::{
        DeltaProductSpec, FULL_ROTARY_FACTOR, MixerCfgIndices, MixerKind, MixerStackSpec,
        StateLoopSpec,
    },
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

const HF_ARCHITECTURE: &str = "Dory2ForCausalLM";
const KEY_LAYER_TYPES: &str = "layer_types";
const KEY_HIDDEN_ACT: &str = "hidden_act";
const KEY_KV_CACHE_MODE: &str = "recurrent_kv_cache_mode";
const KEY_ADAPTER_RANK: &str = "loop_adapter_rank";
const KEY_INPUT_MIXING: &str = "loop_input_mixing";
const KEY_INPUT_LAYERS: &str = "n_input_layers";
const KEY_RECURRENT_LAYERS: &str = "n_recurrent_layers";
const KEY_OUTPUT_LAYERS: &str = "n_output_layers";
const KEY_LOOPS: &str = "n_recurrent_loops";
const KEY_MAX_LOOPS: &str = "loop_conditioning_max_loops";
const KEY_CONDITION_DIM: &str = "loop_conditioning_hidden_size";
const KEY_VALUE_HEADS: &str = "linear_num_value_heads";
const KEY_VALUE_DIM: &str = "linear_value_head_dim";
const KEY_KEY_HEADS: &str = "linear_num_key_heads";
const KEY_KEY_DIM: &str = "linear_key_head_dim";
const KEY_CONV_KERNEL: &str = "linear_conv_kernel_dim";
const KEY_HOUSEHOLDER: &str = "linear_num_householder";
const ACTIVATION_SQUARED_RELU: &str = "relu2";
/// The only implemented cache mode: every pass keeps its own attention cache.
pub(crate) const KV_CACHE_PER_LOOP: &str = "per_loop";
/// The pass embedding has equally many `cos` and `sin` channels.
const CONDITION_DIM_MULTIPLE: usize = 2;
/// Unused by attention without positions; the spec requires a valid base frequency.
const UNUSED_ROPE_THETA: f64 = 10_000.0;

/// Every key this adapter interprets or knows to be irrelevant for inference.
const KNOWN_KEYS: [&str; 37] = [
    KEY_LAYER_TYPES,
    KEY_HIDDEN_ACT,
    KEY_KV_CACHE_MODE,
    KEY_ADAPTER_RANK,
    KEY_INPUT_MIXING,
    KEY_INPUT_LAYERS,
    KEY_RECURRENT_LAYERS,
    KEY_OUTPUT_LAYERS,
    KEY_LOOPS,
    KEY_MAX_LOOPS,
    KEY_CONDITION_DIM,
    KEY_VALUE_HEADS,
    KEY_VALUE_DIM,
    KEY_KEY_HEADS,
    KEY_KEY_DIM,
    KEY_CONV_KERNEL,
    KEY_HOUSEHOLDER,
    "_name_or_path",
    "architectures",
    "bos_token_id",
    "dtype",
    "eos_token_id",
    "head_dim",
    "hidden_size",
    "intermediate_size",
    "max_position_embeddings",
    "model_type",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "pad_token_id",
    "quantization_config",
    "rms_norm_eps",
    "tie_word_embeddings",
    "torch_dtype",
    "transformers_version",
    "vocab_size",
];

const NO_FEED_FORWARD_CFG: u16 = 0;
const DENSE_CFG: u16 = 1;
const DELTA_CFG: u16 = 0;
const ATTENTION_CFG: u16 = 1;

/// `Dory 2.0` adapter.
#[derive(Debug, Clone, Copy, Default)]
pub struct Dory2Arch;

/// Values shared by the `config.json` and GGUF front ends.
#[derive(Debug, Clone)]
pub(crate) struct Dory2Params {
    pub(crate) dims: Dims,
    pub(crate) blocks: Vec<MixerKind>,
    pub(crate) output_blocks: usize,
    pub(crate) state_loop: StateLoopSpec,
    /// Value heads, value and key channels per head, and convolution width.
    pub(crate) values: Mamba2Spec,
    pub(crate) key_heads: usize,
    pub(crate) householder: usize,
    pub(crate) q_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dense_width: usize,
    pub(crate) norm_eps: f64,
}

/// Build the canonical spec of a `Dory 2.0` model.
///
/// # Errors
/// Returns [`flm_common::Error`] if block counts, conditioning, and block pattern disagree.
pub(crate) fn build_spec(params: Dory2Params, quant: QuantScheme) -> flm_common::Result<ModelSpec> {
    let l = params.state_loop;
    let num_blocks = params.blocks.len();
    if l.input_blocks
        .saturating_add(l.recurrent_blocks)
        .saturating_add(params.output_blocks)
        != num_blocks
        || !l.condition_dim.is_multiple_of(CONDITION_DIM_MULTIPLE)
    {
        return Err(flm_common::Error::Config(format!(
            "{l:?} and {} output blocks do not describe {num_blocks} blocks",
            params.output_blocks
        )));
    }
    let stack = MixerStackSpec {
        blocks: params.blocks,
        mamba_groups: params.key_heads,
        delta_product: Some(DeltaProductSpec {
            key_heads: params.key_heads,
            key_dim: params.values.d_state,
            householder: params.householder,
        }),
        state_loop: Some(l),
    };
    let layers = stack.paired_plan(MixerCfgIndices {
        mamba2: CfgIdx::new(DELTA_CFG),
        attention: CfgIdx::new(ATTENTION_CFG),
        no_feed_forward: CfgIdx::new(NO_FEED_FORWARD_CFG),
        dense: CfgIdx::new(DENSE_CFG),
        moe: CfgIdx::new(DENSE_CFG),
    })?;
    let mut quirks = ArchQuirks::for_arch(ArchId::DORY2);
    let extensions = quirks.extensions_mut();
    extensions.stack_loop = stack.paired_stack_loop()?;
    extensions.mixer_stack = Some(stack);
    let mut dims = params.dims;
    dims.num_hidden_layers = layers.len();
    let dense = |intermediate| {
        MlpSpec::Dense(DenseMlpSpec {
            intermediate,
            act: ActKind::SquaredRelu,
        })
    };
    Ok(ModelSpec {
        arch: ArchId::DORY2,
        dims,
        layers,
        attn_cfgs: vec![
            AttentionSpec::Mamba2(params.values),
            AttentionSpec::Gqa(GqaSpec {
                q_heads: HeadCount::new(params.q_heads),
                kv_heads: HeadCount::new(params.kv_heads),
                head_dim: params.head_dim,
                qkv_bias: false,
                qk_norm: None,
                sliding_window: None,
                logit_softcap: None,
                attn_output_gate: false,
                rope_mode: GqaRopeMode::NoPositionalEncoding,
            }),
        ],
        mlp_cfgs: vec![dense(0), dense(params.dense_width)],
        rope: RopeSpec {
            theta: UNUSED_ROPE_THETA,
            style: RopeStyle::Neox,
            partial_rotary_factor: FULL_ROTARY_FACTOR,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: params.norm_eps,
            kind: NormKind::RmsNorm,
        },
        quant,
        residency: ResidencyPolicy::Resident,
        quirks,
    })
}

fn parse_error(err: impl std::fmt::Display) -> ArchError {
    ArchError::ParseError {
        arch: ArchId::DORY2,
        err: err.to_string(),
    }
}

fn unsupported(feature: &str, value: &Value) -> ArchError {
    ArchError::UnsupportedFeature {
        arch: ArchId::DORY2,
        feature: feature.to_owned(),
        value: value.to_string(),
    }
}

fn parse_blocks(map: &Map<String, Value>) -> Result<Vec<MixerKind>, ArchError> {
    map.get(KEY_LAYER_TYPES)
        .and_then(Value::as_array)
        .ok_or_else(|| parse_error(format!("missing '{KEY_LAYER_TYPES}'")))?
        .iter()
        .map(|kind| match kind.as_str() {
            Some("linear_attention") => Ok(MixerKind::DeltaProduct),
            Some("full_attention") => Ok(MixerKind::Attention),
            Some("mlp") => Ok(MixerKind::Dense),
            _ => Err(unsupported(KEY_LAYER_TYPES, kind)),
        })
        .collect()
}

fn require_known_values(map: &Map<String, Value>) -> Result<(), ArchError> {
    if let Some((key, value)) = map.iter().find(|(k, _)| !KNOWN_KEYS.contains(&k.as_str())) {
        return Err(unsupported(key, value));
    }
    let activation = map.get(KEY_HIDDEN_ACT).unwrap_or(&Value::Null);
    if activation.as_str() != Some(ACTIVATION_SQUARED_RELU) {
        return Err(unsupported(KEY_HIDDEN_ACT, activation));
    }
    match map.get(KEY_KV_CACHE_MODE) {
        Some(mode) if mode.as_str() != Some(KV_CACHE_PER_LOOP) => {
            Err(unsupported(KEY_KV_CACHE_MODE, mode))
        }
        _ => Ok(()),
    }
}

/// A count that may be zero.
fn require_count(map: &Map<String, Value>, key: &str) -> Result<usize, ArchError> {
    map.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| parse_error(format!("'{key}' must be a non-negative integer")))
        .and_then(|v| usize::try_from(v).map_err(parse_error))
}

fn require_bool(map: &Map<String, Value>, key: &str) -> Result<bool, ArchError> {
    map.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| parse_error(format!("'{key}' must be a boolean")))
}

fn parse_config(map: &Map<String, Value>, quant: QuantScheme) -> Result<ModelSpec, ArchError> {
    let arch = ArchId::DORY2;
    require_known_values(map)?;
    let size = |key: &str| require_positive_usize(map, key, arch);
    let hidden_size = size(flm_common::FIELD_HIDDEN_SIZE)?;
    let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(map, hidden_size, arch)?;
    let num_blocks = size(flm_common::FIELD_NUM_HIDDEN_LAYERS)?;
    let blocks = parse_blocks(map)?;
    if blocks.len() != num_blocks {
        return Err(parse_error(format!(
            "'{KEY_LAYER_TYPES}' lists {} blocks, expected {num_blocks}",
            blocks.len()
        )));
    }
    let rank = require_count(map, KEY_ADAPTER_RANK)?;
    let norm_eps = map
        .get(flm_common::FIELD_RMS_NORM_EPS)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| parse_error("'rms_norm_eps' must be a positive number"))?;
    let params = Dory2Params {
        dims: Dims {
            hidden_size,
            vocab_size: size(flm_common::FIELD_VOCAB_SIZE)?,
            num_hidden_layers: num_blocks,
            max_position_embeddings: extract_max_position_embeddings(map, None, arch)?,
            tie_word_embeddings: get_bool_opt(map, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false),
        },
        blocks,
        output_blocks: require_count(map, KEY_OUTPUT_LAYERS)?,
        state_loop: StateLoopSpec {
            input_blocks: require_count(map, KEY_INPUT_LAYERS)?,
            recurrent_blocks: size(KEY_RECURRENT_LAYERS)?,
            num_loops: size(KEY_LOOPS)?,
            max_loops: size(KEY_MAX_LOOPS)?,
            condition_dim: size(KEY_CONDITION_DIM)?,
            adapter_rank: (rank > 0).then_some(rank),
            input_mixing: require_bool(map, KEY_INPUT_MIXING)?,
        },
        values: Mamba2Spec {
            num_heads: HeadCount::new(size(KEY_VALUE_HEADS)?),
            head_dim: size(KEY_VALUE_DIM)?,
            d_state: size(KEY_KEY_DIM)?,
            conv_kernel_size: size(KEY_CONV_KERNEL)?,
        },
        key_heads: size(KEY_KEY_HEADS)?,
        householder: size(KEY_HOUSEHOLDER)?,
        q_heads,
        kv_heads,
        head_dim,
        dense_width: size(flm_common::FIELD_INTERMEDIATE_SIZE)?,
        norm_eps,
    };
    build_spec(params, quant).map_err(parse_error)
}

impl Architecture for Dory2Arch {
    fn id(&self) -> ArchId {
        ArchId::DORY2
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
        let map = config_json
            .as_object()
            .ok_or_else(|| parse_error(ERR_EXPECTED_JSON_OBJECT))?;
        parse_config(map, extract_quant_scheme(config_json))
    }

    fn namer(&self) -> &dyn TensorNamer {
        &LLAMA_NAMER
    }
}
