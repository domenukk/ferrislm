//! Configuration parser and [`ModelSpec`] builder for `sensenova/SenseNova-Loop-9B`
//! (`sensenova_loop`, `Track L198.B`).

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, DenseMlpSpec, Dims,
    GqaRopeMode, GqaSpec, HeadCount, KdaSpec, LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec,
    NormKind, NormSpec, ResidencyPolicy, RopeStyle, spec::parse_hf_rope,
};
use serde_json::{Map, Value};

use super::{
    config::LoopSchedule,
    constants::{
        ALLOWED_QUANT_KEYS, ALLOWED_SENSENOVA_LOOP_KEYS, ALLOWED_SENSENOVA_MHC_KEYS,
        ALLOWED_SENSENOVA_TEXT_KEYS, ALLOWED_SENSENOVA_TOP_KEYS, ALLOWED_SENSENOVA_VISION_KEYS,
        ARCH_ID_SENSENOVA_LOOP, DEFAULT_LOOP_RMS_NORM_EPS, DEFAULT_SCONV_KERNEL_SIZE,
        DEFAULT_SENSENOVA_FULL_ATTN_INTERVAL, DEFAULT_SENSENOVA_ROPE_THETA, KEY_ATTENTION_BIAS,
        KEY_ATTN_OUTPUT_GATE, KEY_COUNTS, KEY_END, KEY_EVAL_COUNT, KEY_FIXED_IDENTITY,
        KEY_FULL_ATTENTION_INTERVAL, KEY_HEAD_DIM, KEY_HIDDEN_SIZE, KEY_INTERMEDIATE_SIZE,
        KEY_ITERATIONS, KEY_LAYER_TYPES, KEY_LINEAR_CONV_KERNEL_DIM, KEY_LINEAR_KEY_HEAD_DIM,
        KEY_LINEAR_NUM_KEY_HEADS, KEY_LINEAR_NUM_VALUE_HEADS, KEY_LINEAR_VALUE_HEAD_DIM,
        KEY_LOOP_SETTINGS, KEY_MAX_POSITION_EMBEDDINGS, KEY_MHC, KEY_NUM_ATTENTION_HEADS,
        KEY_NUM_HIDDEN_LAYERS, KEY_NUM_KEY_VALUE_HEADS, KEY_PRE_SCALE, KEY_QUANTIZATION,
        KEY_QUANTIZATION_CONFIG, KEY_RMS_NORM_EPS, KEY_START, KEY_STREAMS, KEY_TEXT_CONFIG,
        KEY_TIE_WORD_EMBEDDINGS, KEY_VISION_CONFIG, KEY_VOCAB_SIZE, LAYER_TYPE_FULL_ATTENTION,
        LAYER_TYPE_LINEAR_ATTENTION, MLP_CFG_PRIMARY, SENSENOVA_ATTN_CFG_FULL,
        SENSENOVA_ATTN_CFG_LINEAR, SENSENOVA_SCALAR_GATE_RANK, UNIT_F32, ZERO_USIZE,
    },
    parse::{
        optional_bool_strict, optional_bool_with_fallback, optional_positive_f32_default,
        optional_positive_f64_strict, optional_positive_usize_strict, parse_head_triple,
        parse_positive_usize_vec_opt, reject_unknown_keys, require_positive_usize_strict,
        require_usize_strict, validate_optional_subobject,
    },
};
use crate::arch::{
    helpers::extract_quant_scheme,
    registry::{ArchError, ERR_EXPECTED_JSON_OBJECT},
};

/// Manifold hyper-connection (`mhc`) parameters for `SenseNova-Loop-9B`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhcConfig {
    /// Inclusive starting physical layer index.
    pub start: usize,
    /// Exclusive ending physical layer index.
    pub end: usize,
    /// Number of parallel residual streams (`streams`).
    pub streams: usize,
    /// Sinkhorn projection iterations (`iterations`).
    pub iterations: usize,
    /// Residual pre-scale factor (`pre_scale`).
    pub pre_scale: f32,
    /// Whether routing matrices are fixed to identity.
    pub fixed_identity: bool,
}

/// Layer attention variant declared in `SenseNova-Loop-9B` `text_config.layer_types`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SenseNovaLayerKind {
    /// Hybrid recurrent linear attention (`linear_attention`).
    LinearAttention,
    /// Full rotary grouped-query attention (`full_attention`).
    FullAttention,
}

/// Validated `sensenova/SenseNova-Loop-9B` (`sensenova_loop`) configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct SenseNovaLoopConfig {
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Physical transformer layer count (`32` in `SenseNova-Loop-9B`).
    pub num_physical_layers: usize,
    /// Vocabulary size (`248,320`).
    pub vocab_size: usize,
    /// Maximum context length (`524,288`).
    pub max_position_embeddings: usize,
    /// Whether input embeddings and `lm_head` are tied.
    pub tie_word_embeddings: bool,
    /// Full-attention query head count.
    pub num_attention_heads: usize,
    /// Full-attention KV head count.
    pub num_key_value_heads: usize,
    /// Full-attention per-head dimension.
    pub head_dim: usize,
    /// Whether full attention uses an output gate.
    pub attn_output_gate: bool,
    /// Whether full attention projections carry additive bias.
    pub attention_bias: bool,
    /// Dense `SwiGLU` intermediate width.
    pub intermediate_size: usize,
    /// Linear-attention depthwise short convolution kernel width.
    pub linear_conv_kernel_dim: usize,
    /// Linear-attention key head count.
    pub linear_num_key_heads: usize,
    /// Linear-attention value head count.
    pub linear_num_value_heads: usize,
    /// Linear-attention per-key-head dimension.
    pub linear_key_head_dim: usize,
    /// Linear-attention per-value-head dimension.
    pub linear_value_head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f64,
    /// Per-physical-layer attention schedule (`len == num_physical_layers`).
    pub physical_layer_kinds: Vec<SenseNovaLayerKind>,
    /// Allowed training/eval pass counts declared in `loop_settings.counts`.
    pub allowed_counts: Vec<usize>,
    /// Optional manifold hyper-connection configuration (`mhc`).
    pub mhc: Option<MhcConfig>,
    /// Unrolled multi-pass loop schedule (`4 + 24 * 2 + 4 = 56` logical layers).
    pub schedule: LoopSchedule,
}

impl SenseNovaLoopConfig {
    /// Strictly parses and validates a `SenseNova-Loop-9B` `config.json`.
    ///
    /// # Errors
    /// Returns [`ArchError::UnsupportedFeature`] for unknown keys or invalid pass counts, and
    /// [`ArchError::ParseError`] for missing or out-of-range fields.
    pub fn from_config_json(config_json: &Value) -> Result<Self, ArchError> {
        let arch = ARCH_ID_SENSENOVA_LOOP;
        let top = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        reject_unknown_keys(top, ALLOWED_SENSENOVA_TOP_KEYS, arch)?;
        let text = match top.get(KEY_TEXT_CONFIG) {
            Some(Value::Object(nested)) => {
                reject_unknown_keys(nested, ALLOWED_SENSENOVA_TEXT_KEYS, arch)?;
                nested
            }
            Some(other) => {
                return Err(ArchError::UnsupportedFeature {
                    arch,
                    feature: KEY_TEXT_CONFIG.to_owned(),
                    value: other.to_string(),
                });
            }
            None => {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Missing required '{KEY_TEXT_CONFIG}'"),
                });
            }
        };
        validate_optional_subobject(top, KEY_VISION_CONFIG, ALLOWED_SENSENOVA_VISION_KEYS, arch)?;
        validate_optional_subobject(top, KEY_QUANTIZATION_CONFIG, ALLOWED_QUANT_KEYS, arch)?;
        validate_optional_subobject(top, KEY_QUANTIZATION, ALLOWED_QUANT_KEYS, arch)?;

        let hidden_size = require_positive_usize_strict(text, KEY_HIDDEN_SIZE, arch)?;
        let num_physical_layers = require_positive_usize_strict(text, KEY_NUM_HIDDEN_LAYERS, arch)?;
        let vocab_size = require_positive_usize_strict(text, KEY_VOCAB_SIZE, arch)?;
        let max_position_embeddings =
            require_positive_usize_strict(text, KEY_MAX_POSITION_EMBEDDINGS, arch)?;
        let tie_word_embeddings =
            optional_bool_with_fallback(text, top, KEY_TIE_WORD_EMBEDDINGS, false, arch)?;
        let (num_attention_heads, num_key_value_heads, head_dim) = parse_head_triple(
            text,
            KEY_NUM_ATTENTION_HEADS,
            KEY_NUM_KEY_VALUE_HEADS,
            KEY_HEAD_DIM,
            hidden_size,
            arch,
        )?;
        let linear_conv_kernel_dim =
            match optional_positive_usize_strict(text, KEY_LINEAR_CONV_KERNEL_DIM, arch)? {
                Some(v) => v,
                None => DEFAULT_SCONV_KERNEL_SIZE,
            };
        let (schedule, allowed_counts) =
            parse_sensenova_loop_settings(top, num_physical_layers, arch)?;
        Ok(Self {
            hidden_size,
            num_physical_layers,
            vocab_size,
            max_position_embeddings,
            tie_word_embeddings,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_output_gate: optional_bool_strict(text, KEY_ATTN_OUTPUT_GATE, true, arch)?,
            attention_bias: optional_bool_strict(text, KEY_ATTENTION_BIAS, false, arch)?,
            intermediate_size: require_positive_usize_strict(text, KEY_INTERMEDIATE_SIZE, arch)?,
            linear_conv_kernel_dim,
            linear_num_key_heads: require_positive_usize_strict(
                text,
                KEY_LINEAR_NUM_KEY_HEADS,
                arch,
            )?,
            linear_num_value_heads: require_positive_usize_strict(
                text,
                KEY_LINEAR_NUM_VALUE_HEADS,
                arch,
            )?,
            linear_key_head_dim: require_positive_usize_strict(
                text,
                KEY_LINEAR_KEY_HEAD_DIM,
                arch,
            )?,
            linear_value_head_dim: require_positive_usize_strict(
                text,
                KEY_LINEAR_VALUE_HEAD_DIM,
                arch,
            )?,
            rms_norm_eps: optional_positive_f64_strict(
                text,
                KEY_RMS_NORM_EPS,
                DEFAULT_LOOP_RMS_NORM_EPS,
                arch,
            )?,
            physical_layer_kinds: parse_sensenova_layer_kinds(text, num_physical_layers, arch)?,
            allowed_counts,
            mhc: parse_optional_mhc(top, num_physical_layers, arch)?,
            schedule,
        })
    }

    /// Converts this validated [`SenseNovaLoopConfig`] into an unrolled canonical [`ModelSpec`].
    ///
    /// # Errors
    /// Returns [`ArchError::ParseError`] on malformed `RoPE` parameters or layer bounds.
    pub fn to_model_spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError> {
        let arch = ARCH_ID_SENSENOVA_LOOP;
        let top = config_json
            .as_object()
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: ERR_EXPECTED_JSON_OBJECT.to_owned(),
            })?;
        let text = match top.get(KEY_TEXT_CONFIG).and_then(Value::as_object) {
            Some(nested) => nested,
            None => top,
        };
        let rope = parse_hf_rope(
            text,
            RopeStyle::Neox,
            self.max_position_embeddings,
            Some(DEFAULT_SENSENOVA_ROPE_THETA),
        )
        .map_err(|err| ArchError::ParseError {
            arch,
            err: err.to_string(),
        })?;
        let conv_dim = self
            .linear_num_key_heads
            .checked_mul(self.linear_key_head_dim)
            .ok_or_else(|| ArchError::ParseError {
                arch,
                err: "linear attention conv_dim overflow".to_owned(),
            })?;
        let linear_spec = AttentionSpec::Kda(KdaSpec {
            num_heads: HeadCount::new(self.linear_num_value_heads),
            head_dim: self.linear_value_head_dim,
            conv_kernel_size: self.linear_conv_kernel_dim,
            conv_dim,
        });
        let full_spec = AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(self.num_attention_heads),
            kv_heads: HeadCount::new(self.num_key_value_heads),
            head_dim: self.head_dim,
            qkv_bias: self.attention_bias,
            qk_norm: Some(NormKind::RmsNorm),
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: self.attn_output_gate,
            rope_mode: GqaRopeMode::Rotary,
        });
        let mut layers = Vec::with_capacity(self.num_physical_layers);
        for (phys_idx, &kind) in self.physical_layer_kinds.iter().enumerate() {
            let (attn_kind, attn_cfg) = match kind {
                SenseNovaLayerKind::LinearAttention => {
                    (AttentionKind::Kda, CfgIdx::new(SENSENOVA_ATTN_CFG_LINEAR))
                }
                SenseNovaLayerKind::FullAttention => {
                    (AttentionKind::Gqa, CfgIdx::new(SENSENOVA_ATTN_CFG_FULL))
                }
            };
            layers.push(LayerPlan::new(
                LayerIdx::new(phys_idx),
                attn_kind,
                attn_cfg,
                MlpKind::Dense,
                CfgIdx::new(MLP_CFG_PRIMARY),
            ));
        }
        let mut quirks = ArchQuirks::for_arch(arch);
        quirks.extensions_mut().looped_model = Some(flm_common::spec::LoopedModelSpec {
            num_physical_layers: self.num_physical_layers,
            prelude_layers: self.schedule.core_start,
            core_start: self.schedule.core_start,
            core_end: self.schedule.core_end,
            coda_layers: self
                .num_physical_layers
                .saturating_sub(self.schedule.core_end),
            num_loop_steps: self.schedule.num_passes,
            min_loop_steps: self.schedule.num_passes,
            max_loop_steps: self.schedule.num_passes,
            is_varloop: false,
            halt_epsilon: crate::modules::looped_core::generic_loop::DEFAULT_VARLOOP_HALT_EPSILON,
            accumulate_weighted_hidden: false,
            mhc_streams: self.mhc.map(|m| m.streams),
            mhc_sinkhorn_iters: self.mhc.map(|m| m.iterations),
            mhc_pre_scale: self.mhc.map(|m| m.pre_scale),
        });
        Ok(ModelSpec {
            arch,
            dims: Dims {
                hidden_size: self.hidden_size,
                vocab_size: self.vocab_size,
                num_hidden_layers: self.num_physical_layers,
                max_position_embeddings: self.max_position_embeddings,
                tie_word_embeddings: self.tie_word_embeddings,
            },
            layers,
            attn_cfgs: vec![linear_spec, full_spec],
            mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
                intermediate: self.intermediate_size,
                act: ActKind::Swiglu,
            })],
            rope,
            norm: NormSpec {
                eps: self.rms_norm_eps,
                kind: NormKind::RmsNorm,
            },
            quant: extract_quant_scheme(config_json),
            residency: ResidencyPolicy::Resident,
            quirks,
        })
    }
}

fn parse_sensenova_loop_settings(
    top: &Map<String, Value>,
    num_physical_layers: usize,
    arch: ArchId,
) -> Result<(LoopSchedule, Vec<usize>), ArchError> {
    let loop_obj = match top.get(KEY_LOOP_SETTINGS) {
        Some(Value::Object(obj)) => {
            reject_unknown_keys(obj, ALLOWED_SENSENOVA_LOOP_KEYS, arch)?;
            obj
        }
        Some(other) => {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: KEY_LOOP_SETTINGS.to_owned(),
                value: other.to_string(),
            });
        }
        None => {
            return Err(ArchError::ParseError {
                arch,
                err: format!("Missing required '{KEY_LOOP_SETTINGS}'"),
            });
        }
    };
    let core_start = require_usize_strict(loop_obj, KEY_START, arch)?;
    let core_end = require_positive_usize_strict(loop_obj, KEY_END, arch)?;
    let eval_count = require_usize_strict(loop_obj, KEY_EVAL_COUNT, arch)?;
    let allowed_counts = parse_positive_usize_vec_opt(loop_obj, KEY_COUNTS, arch)?;
    let schedule = LoopSchedule::new(
        num_physical_layers,
        core_start,
        core_end,
        eval_count,
        SENSENOVA_SCALAR_GATE_RANK,
        arch,
    )?;
    Ok((schedule, allowed_counts))
}

fn parse_sensenova_layer_kinds(
    text: &Map<String, Value>,
    num_physical_layers: usize,
    arch: ArchId,
) -> Result<Vec<SenseNovaLayerKind>, ArchError> {
    if let Some(raw) = text.get(KEY_LAYER_TYPES) {
        let arr = raw.as_array().ok_or_else(|| ArchError::ParseError {
            arch,
            err: format!("'{KEY_LAYER_TYPES}' must be an array, got {raw}"),
        })?;
        if arr.len() != num_physical_layers {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{KEY_LAYER_TYPES}' length {} != '{KEY_NUM_HIDDEN_LAYERS}' ({num_physical_layers})",
                    arr.len()
                ),
            });
        }
        let mut out = Vec::with_capacity(num_physical_layers);
        for item in arr {
            let label = item.as_str().ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!("'{KEY_LAYER_TYPES}' entry must be a string, got {item}"),
            })?;
            match label {
                LAYER_TYPE_LINEAR_ATTENTION => out.push(SenseNovaLayerKind::LinearAttention),
                LAYER_TYPE_FULL_ATTENTION => out.push(SenseNovaLayerKind::FullAttention),
                other => {
                    return Err(ArchError::UnsupportedFeature {
                        arch,
                        feature: KEY_LAYER_TYPES.to_owned(),
                        value: other.to_owned(),
                    });
                }
            }
        }
        return Ok(out);
    }
    let interval = match optional_positive_usize_strict(text, KEY_FULL_ATTENTION_INTERVAL, arch)? {
        Some(v) => v,
        None => DEFAULT_SENSENOVA_FULL_ATTN_INTERVAL,
    };
    Ok((ZERO_USIZE..num_physical_layers)
        .map(|idx| {
            if (idx + 1).is_multiple_of(interval) {
                SenseNovaLayerKind::FullAttention
            } else {
                SenseNovaLayerKind::LinearAttention
            }
        })
        .collect())
}

fn parse_optional_mhc(
    top: &Map<String, Value>,
    num_physical_layers: usize,
    arch: ArchId,
) -> Result<Option<MhcConfig>, ArchError> {
    let obj = match top.get(KEY_MHC) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(o)) => {
            reject_unknown_keys(o, ALLOWED_SENSENOVA_MHC_KEYS, arch)?;
            o
        }
        Some(other) => {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: KEY_MHC.to_owned(),
                value: other.to_string(),
            });
        }
    };
    let start = require_usize_strict(obj, KEY_START, arch)?;
    let end = require_positive_usize_strict(obj, KEY_END, arch)?;
    if start >= end || end > num_physical_layers {
        return Err(ArchError::ParseError {
            arch,
            err: format!("invalid '{KEY_MHC}' layer range {start}..{end}"),
        });
    }
    Ok(Some(MhcConfig {
        start,
        end,
        streams: require_positive_usize_strict(obj, KEY_STREAMS, arch)?,
        iterations: require_positive_usize_strict(obj, KEY_ITERATIONS, arch)?,
        pre_scale: optional_positive_f32_default(obj, KEY_PRE_SCALE, UNIT_F32, arch)?,
        fixed_identity: optional_bool_strict(obj, KEY_FIXED_IDENTITY, false, arch)?,
    }))
}
