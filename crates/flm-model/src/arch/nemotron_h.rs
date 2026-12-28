//! `Nemotron-H` adapter: single-mixer blocks alternating grouped `Mamba-2`, attention without
//! positional encoding, and squared-`ReLU` feed-forward or mixture-of-experts blocks.
//!
//! Covers `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` and `third-intelligence/edama-petit-0.1-31b-a3b`.
//! Reference: `transformers` `modeling_nemotron_h.py`.

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, ExpertCount,
    ExpertLayout, GqaRopeMode, GqaSpec, HeadCount, Mamba2Spec, MlpSpec, ModelSpec, MoeSpec,
    NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle,
    RoutingSpec, SharedExpertSpec, SigmoidGroupTopKSpec,
    sampling::f64_to_f32_lossy,
    spec::{FULL_ROTARY_FACTOR, MixerCfgIndices, MixerKind, MixerStackSpec},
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

const HF_ARCHITECTURE: &str = "NemotronHForCausalLM";
const KEY_BLOCK_TYPES: &str = "layers_block_type";
const KEY_LAYER_TYPES: &str = "layer_types";
const KEY_PATTERN: &str = "hybrid_override_pattern";
const KEY_EPS: &str = "layer_norm_epsilon";
const KEY_ROUTED_SCALING: &str = "routed_scaling_factor";
const KEY_NORM_TOPK: &str = "norm_topk_prob";
const KEY_TOP_K: &str = "num_experts_per_tok";
const KEY_EXPERTS: &str = "n_routed_experts";
const KEY_EXPERT_WIDTH: &str = "moe_intermediate_size";
const KEY_SHARED_WIDTH: &str = "moe_shared_expert_intermediate_size";
const DEFAULT_EPS: f64 = 1e-5;
const DEFAULT_ROUTED_SCALING: f64 = 1.0;
/// Unused by attention without positions; the spec requires a valid base frequency.
const UNUSED_ROPE_THETA: f64 = 10_000.0;

/// Keys with exactly one implemented value.
const FIXED_VALUES: [(&str, FixedValue); 15] = [
    ("attention_bias", FixedValue::Bool(false)),
    ("mamba_proj_bias", FixedValue::Bool(false)),
    ("mlp_bias", FixedValue::Bool(false)),
    ("use_bias", FixedValue::Bool(false)),
    ("use_conv_bias", FixedValue::Bool(true)),
    ("mamba_hidden_act", FixedValue::Str("silu")),
    ("mlp_hidden_act", FixedValue::Str("relu2")),
    ("n_group", FixedValue::Int(1)),
    ("topk_group", FixedValue::Int(1)),
    ("n_shared_experts", FixedValue::Int(1)),
    ("moe_latent_size", FixedValue::Null),
    ("sliding_window", FixedValue::Null),
    ("time_step_limit", FixedValue::Null),
    ("mamba_dt_limit", FixedValue::Null),
    ("rope_scaling", FixedValue::Null),
];

/// Keys read by [`parse_config`].
const INTERPRETED_KEYS: [&str; 26] = [
    KEY_BLOCK_TYPES,
    KEY_LAYER_TYPES,
    KEY_PATTERN,
    KEY_EPS,
    KEY_ROUTED_SCALING,
    KEY_NORM_TOPK,
    KEY_TOP_K,
    KEY_EXPERTS,
    KEY_EXPERT_WIDTH,
    KEY_SHARED_WIDTH,
    "conv_kernel",
    "head_dim",
    "hidden_size",
    "intermediate_size",
    "mamba_head_dim",
    "mamba_num_heads",
    "max_position_embeddings",
    "n_groups",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "ssm_state_size",
    "tie_word_embeddings",
    "vocab_size",
    "quantization",
    "quantization_config",
];

/// Keys the reference never reads on the inference path: initialization ranges, dropout, kernel and
/// output selection, speculative heads, and metadata. `norm_eps`, `expand`, `rope_theta`, and
/// `partial_rotary_factor` are declared by the checkpoints but unused by the modeling code.
const INERT_KEYS: [&str; 44] = [
    "_name_or_path",
    "architectures",
    "attention_dropout",
    "auto_map",
    "bos_token_id",
    "chunk_size",
    "chunk_size_feed_forward",
    "dtype",
    "eos_token_id",
    "expand",
    "hidden_dropout",
    "id2label",
    "initializer_range",
    "is_encoder_decoder",
    "label2id",
    "mamba_ssm_cache_dtype",
    "model_type",
    "moe_shared_expert_overlap",
    "mtp_layers_block_type",
    "norm_eps",
    "num_logits_to_keep",
    "num_nextn_predict_layers",
    "output_attentions",
    "output_hidden_states",
    "pad_token_id",
    "partial_rotary_factor",
    "problem_type",
    "rescale_prenorm_residual",
    "residual_in_fp32",
    "return_dict",
    "rope_parameters",
    "rope_theta",
    "time_step_floor",
    "time_step_max",
    "time_step_min",
    "torch_dtype",
    "transformers_version",
    "use_cache",
    "use_mamba_kernels",
    "use_return_dict",
    "logits_to_keep",
    "num_local_experts",
    "router_aux_loss_coef",
    "output_router_logits",
];

#[derive(Debug, Clone, Copy)]
enum FixedValue {
    Bool(bool),
    Int(u64),
    Str(&'static str),
    Null,
}

impl FixedValue {
    fn matches(self, value: &Value) -> bool {
        match self {
            Self::Bool(want) => value.as_bool() == Some(want),
            Self::Int(want) => value.as_u64() == Some(want),
            Self::Str(want) => value.as_str() == Some(want),
            Self::Null => value.is_null(),
        }
    }
}

/// `Nemotron-H` hybrid adapter.
#[derive(Debug, Clone, Copy, Default)]
pub struct NemotronHArch;

/// Values shared by the `config.json` and GGUF front ends.
#[derive(Debug, Clone)]
pub(crate) struct NemotronHParams {
    pub(crate) dims: Dims,
    pub(crate) blocks: Vec<MixerKind>,
    pub(crate) mamba: Mamba2Spec,
    pub(crate) mamba_groups: usize,
    pub(crate) q_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) dense_width: usize,
    pub(crate) moe: Option<NemotronHMoe>,
    pub(crate) norm_eps: f64,
}

/// Mixture-of-experts dimensions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NemotronHMoe {
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) expert_width: usize,
    pub(crate) shared_width: usize,
    pub(crate) scaling: f32,
    pub(crate) normalize: bool,
}

const NO_FEED_FORWARD_CFG: u16 = 0;
const DENSE_CFG: u16 = 1;
const MOE_CFG: u16 = 2;
const MAMBA_CFG: u16 = 0;
const ATTENTION_CFG: u16 = 1;

/// Build the canonical spec of a `Nemotron-H` model.
///
/// # Errors
/// Returns [`flm_common::Error`] if the block pattern cannot be planned or needs a missing
/// mixture-of-experts configuration.
pub(crate) fn build_spec(
    params: NemotronHParams,
    quant: QuantScheme,
) -> flm_common::Result<ModelSpec> {
    let stack = MixerStackSpec {
        blocks: params.blocks,
        mamba_groups: params.mamba_groups,
        delta_product: None,
        state_loop: None,
    };
    let layers = stack.paired_plan(MixerCfgIndices {
        mamba2: CfgIdx::new(MAMBA_CFG),
        attention: CfgIdx::new(ATTENTION_CFG),
        no_feed_forward: CfgIdx::new(NO_FEED_FORWARD_CFG),
        dense: CfgIdx::new(DENSE_CFG),
        moe: CfgIdx::new(MOE_CFG),
    })?;
    let dense = |intermediate| {
        MlpSpec::Dense(DenseMlpSpec {
            intermediate,
            act: ActKind::SquaredRelu,
        })
    };
    let mut mlp_cfgs = vec![dense(0), dense(params.dense_width)];
    match params.moe {
        Some(moe) => mlp_cfgs.push(MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(moe.num_experts),
            top_k: ExpertCount::new(moe.top_k),
            shared: Some(SharedExpertSpec {
                intermediate: moe.shared_width,
                gated: false,
            }),
            intermediate: moe.expert_width,
            act: ActKind::SquaredRelu,
            routing: RoutingSpec::SigmoidGroupTopK(Box::new(SigmoidGroupTopKSpec {
                n_group: 1,
                topk_group: 1,
                expert_bias: true,
                scaling: moe.scaling,
                norm_topk: moe.normalize,
            })),
            layout: ExpertLayout::PerExpert,
        })),
        None if stack.blocks.contains(&MixerKind::Moe) => {
            return Err(flm_common::Error::Config(
                "mixture-of-experts blocks without an expert configuration".to_owned(),
            ));
        }
        None => {}
    }
    let mut quirks = ArchQuirks::for_arch(ArchId::NEMOTRON_H);
    quirks.extensions_mut().mixer_stack = Some(stack);
    let mut dims = params.dims;
    dims.num_hidden_layers = layers.len();
    Ok(ModelSpec {
        arch: ArchId::NEMOTRON_H,
        dims,
        layers,
        attn_cfgs: vec![
            AttentionSpec::Mamba2(params.mamba),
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
        mlp_cfgs,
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
        arch: ArchId::NEMOTRON_H,
        err: err.to_string(),
    }
}

fn unsupported(feature: &str, value: &Value) -> ArchError {
    ArchError::UnsupportedFeature {
        arch: ArchId::NEMOTRON_H,
        feature: feature.to_owned(),
        value: value.to_string(),
    }
}

/// Reject unknown keys and known keys with values the runtime does not implement.
fn validate_keys(map: &Map<String, Value>) -> Result<(), ArchError> {
    for (key, value) in map {
        let supported = match FIXED_VALUES.iter().find(|(k, _)| k == key) {
            Some((_, fixed)) => fixed.matches(value),
            None => INTERPRETED_KEYS.contains(&key.as_str()) || INERT_KEYS.contains(&key.as_str()),
        };
        if !supported {
            return Err(unsupported(key, value));
        }
    }
    Ok(())
}

/// Decode the block list, or the one-letter-per-block pattern that takes precedence over it.
fn parse_blocks(map: &Map<String, Value>) -> Result<Vec<MixerKind>, ArchError> {
    if let Some(pattern) = map.get(KEY_PATTERN).and_then(Value::as_str) {
        return pattern
            .chars()
            .map(|letter| match letter {
                'M' => Ok(MixerKind::Mamba2),
                '*' => Ok(MixerKind::Attention),
                '-' => Ok(MixerKind::Dense),
                'E' => Ok(MixerKind::Moe),
                other => Err(unsupported(KEY_PATTERN, &Value::from(other.to_string()))),
            })
            .collect();
    }
    map.get(KEY_BLOCK_TYPES)
        .or_else(|| map.get(KEY_LAYER_TYPES))
        .and_then(Value::as_array)
        .ok_or_else(|| parse_error(format!("missing '{KEY_PATTERN}' and '{KEY_BLOCK_TYPES}'")))?
        .iter()
        .map(|kind| match kind.as_str() {
            Some("mamba" | "linear_attention") => Ok(MixerKind::Mamba2),
            Some("attention" | "full_attention") => Ok(MixerKind::Attention),
            Some("mlp") => Ok(MixerKind::Dense),
            Some("moe") => Ok(MixerKind::Moe),
            _ => Err(unsupported(KEY_BLOCK_TYPES, kind)),
        })
        .collect()
}

fn positive_f64(map: &Map<String, Value>, key: &str, default: f64) -> Result<f64, ArchError> {
    match map.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| unsupported(key, value)),
    }
}

fn parse_config(map: &Map<String, Value>, quant: QuantScheme) -> Result<ModelSpec, ArchError> {
    let arch = ArchId::NEMOTRON_H;
    validate_keys(map)?;
    let size = |key: &str| require_positive_usize(map, key, arch);
    let hidden_size = size(flm_common::FIELD_HIDDEN_SIZE)?;
    let (q_heads, kv_heads, head_dim) = extract_strict_gqa_heads(map, hidden_size, arch)?;
    let blocks = parse_blocks(map)?;
    if let Some(declared) = map.get(flm_common::FIELD_NUM_HIDDEN_LAYERS)
        && declared.as_u64() != u64::try_from(blocks.len()).ok()
    {
        return Err(parse_error(format!(
            "{} blocks listed, num_hidden_layers = {declared}",
            blocks.len()
        )));
    }
    let moe = if blocks.contains(&MixerKind::Moe) {
        let scaling = positive_f64(map, KEY_ROUTED_SCALING, DEFAULT_ROUTED_SCALING)?;
        Some(NemotronHMoe {
            num_experts: size(KEY_EXPERTS)?,
            top_k: size(KEY_TOP_K)?,
            expert_width: size(KEY_EXPERT_WIDTH)?,
            shared_width: size(KEY_SHARED_WIDTH)?,
            scaling: f64_to_f32_lossy(scaling, f32::NAN),
            normalize: get_bool_opt(map, KEY_NORM_TOPK, true),
        })
    } else {
        None
    };
    let params = NemotronHParams {
        dims: Dims {
            hidden_size,
            vocab_size: size(flm_common::FIELD_VOCAB_SIZE)?,
            num_hidden_layers: blocks.len(),
            max_position_embeddings: extract_max_position_embeddings(map, None, arch)?,
            tie_word_embeddings: get_bool_opt(map, flm_common::FIELD_TIE_WORD_EMBEDDINGS, false),
        },
        blocks,
        mamba: Mamba2Spec {
            num_heads: HeadCount::new(size("mamba_num_heads")?),
            head_dim: size("mamba_head_dim")?,
            d_state: size("ssm_state_size")?,
            conv_kernel_size: size("conv_kernel")?,
        },
        mamba_groups: size("n_groups")?,
        q_heads,
        kv_heads,
        head_dim,
        dense_width: size(flm_common::FIELD_INTERMEDIATE_SIZE)?,
        moe,
        norm_eps: positive_f64(map, KEY_EPS, DEFAULT_EPS)?,
    };
    build_spec(params, quant).map_err(parse_error)
}

impl Architecture for NemotronHArch {
    fn id(&self) -> ArchId {
        ArchId::NEMOTRON_H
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
