//! Hybrid `GLM-4.7-Flash` (`glm4_moe_lite`), `GLM-5.3-Flash` (`glm5_next`), and `DeepSeek-V4`
//! configuration constants, heterogeneous `KDA` + `NoPE` `MLA` layer planning, Sinkhorn-Knopp
//! `mHC` doubly-stochastic projection, and `sqrtsoftplus` routing helpers (`L198.C`, `L198.D`).

use flm_common::{
    ArchId, AttentionKind, AttentionSpec, CfgIdx, HeadCount, KdaSpec, LayerIdx, LayerPlan, MlaSpec,
    MlpKind, ModelSpec, spec::FULL_ROTARY_FACTOR,
};
use serde_json::Value;

use crate::arch::{helpers::require_positive_usize, registry::ArchError};

/// `HuggingFace` architecture class for `DeepSeek-V2`.
pub const ARCH_TAG_DEEPSEEK_V2: &str = "DeepseekV2ForCausalLM";
/// `HuggingFace` architecture class for `DeepSeek-V3`.
pub const ARCH_TAG_DEEPSEEK_V3: &str = "DeepseekV3ForCausalLM";
/// `HuggingFace` architecture class for `DeepSeek-V3.2`.
pub const ARCH_TAG_DEEPSEEK_V32: &str = "DeepseekV32ForCausalLM";
/// `HuggingFace` architecture class for `DeepSeek-V4`.
pub const ARCH_TAG_DEEPSEEK_V4: &str = "DeepseekV4ForCausalLM";
/// `HuggingFace` architecture class for `DeepSeek-V4.1`.
pub const ARCH_TAG_DEEPSEEK_V41: &str = "DeepseekV41ForCausalLM";
/// `HuggingFace` architecture class for `DeepSeek-OCR`.
pub const ARCH_TAG_DEEPSEEK_OCR: &str = "DeepseekOCRForCausalLM";
/// `HuggingFace` architecture class for `baidu/Unlimited-SVG` (`deepseek_vl_v2`).
pub const ARCH_TAG_UNLIMITED_SVG: &str = "UnlimitedSVGForCausalLM";
/// Legacy `HuggingFace` architecture class for `DeepSeek`.
pub const ARCH_TAG_DEEPSEEK_LEGACY: &str = "DeepSeekForCausalLM";
/// `HuggingFace` architecture class for `GLM-5.3` (`glm_moe_dsa`).
pub const ARCH_TAG_GLM_MOE_DSA: &str = "GlmMoeDsaForCausalLM";
/// `HuggingFace` architecture class for `GLM-4.7-Flash` (`glm4_moe_lite`, `L198.D`).
pub const ARCH_TAG_GLM4_MOE_LITE: &str = "Glm4MoeLiteForCausalLM";
/// `HuggingFace` architecture class for `GLM-5.3-Flash` (`glm5_next`, `L198.D`).
pub const ARCH_TAG_GLM5_NEXT: &str = "Glm5NextForConditionalGeneration";

/// Substring prefix shared by `DeepSeek` `model_type` values.
pub const MODEL_TYPE_DEEPSEEK_PREFIX: &str = "deepseek";
/// `model_type` substring for `DeepSeek-V3.2`.
pub const MODEL_TYPE_DEEPSEEK_V32: &str = "deepseek_v32";
/// `model_type` substring for `DeepSeek-V4`.
pub const MODEL_TYPE_DEEPSEEK_V4: &str = "deepseek_v4";
/// `model_type` for `GLM-5.3` `DSA` checkpoints.
pub const MODEL_TYPE_GLM_MOE_DSA: &str = "glm_moe_dsa";
/// `model_type` for `GLM-4.7-Flash` (`L198.D`).
pub const MODEL_TYPE_GLM4_MOE_LITE: &str = "glm4_moe_lite";
/// Top-level `model_type` for `GLM-5.3-Flash` (`L198.D`).
pub const MODEL_TYPE_GLM5_NEXT: &str = "glm5_next";
/// Nested `text_config.model_type` for `GLM-5.3-Flash` (`L198.D`).
pub const MODEL_TYPE_GLM5_NEXT_TEXT: &str = "glm5_next_text";

/// `config.json` key for nested multimodal text backbone configuration.
pub(super) const FIELD_TEXT_CONFIG: &str = "text_config";
/// `config.json` key for `deepseek_vl_v2` / `Unlimited-SVG` nested language config.
pub(super) const FIELD_LANGUAGE_CONFIG: &str = "language_config";
/// `config.json` key toggling MLA vs GQA in `deepseek_vl_v2` / `Unlimited-SVG`.
pub(super) const FIELD_USE_MLA: &str = "use_mla";
/// `config.json` key for partial rotary factor (`(0.0, 1.0]`).
pub const FIELD_PARTIAL_ROTARY_FACTOR: &str = flm_common::spec::FIELD_PARTIAL_ROTARY_FACTOR;
/// `config.json` key for `MLA` KV compression `LoRA` rank.
pub const FIELD_KV_LORA_RANK: &str = "kv_lora_rank";
/// `config.json` key for `MLA` query compression `LoRA` rank.
pub const FIELD_Q_LORA_RANK: &str = "q_lora_rank";
/// `config.json` key for `DeepSeek-V4` grouped low-rank output projection rank.
pub const FIELD_O_LORA_RANK: &str = "o_lora_rank";
/// `config.json` key for `DeepSeek-V4` grouped low-rank output projection group count.
pub const FIELD_O_GROUPS: &str = "o_groups";
/// `config.json` key for `MLA` non-rotary query/key head dimension.
pub const FIELD_QK_NOPE_HEAD_DIM: &str = "qk_nope_head_dim";
/// `config.json` key for `MLA` rotary query/key head dimension.
pub const FIELD_QK_ROPE_HEAD_DIM: &str = "qk_rope_head_dim";
/// `config.json` key for `MLA` value head dimension.
pub const FIELD_V_HEAD_DIM: &str = "v_head_dim";
/// `config.json` key for `MoE` router scoring function.
pub const FIELD_SCORING_FUNC: &str = "scoring_func";
/// `config.json` key for per-layer attention schedule (`layer_types`).
pub const FIELD_LAYER_TYPES: &str = "layer_types";
/// `config.json` key for per-layer `MLP` schedule (`mlp_layer_types`).
pub const FIELD_MLP_LAYER_TYPES: &str = "mlp_layer_types";
/// `config.json` key for `GLM-5.3-Flash` `KDA` linear-attention sub-object.
pub const FIELD_LINEAR_ATTN_CONFIG: &str = "linear_attn_config";
/// Sub-key inside `linear_attn_config` for linear-attention head count.
pub const FIELD_LINEAR_NUM_HEADS: &str = "num_heads";
/// Sub-key inside `linear_attn_config` for linear-attention head dimension.
pub const FIELD_LINEAR_HEAD_DIM: &str = "head_dim";
/// Sub-key inside `linear_attn_config` for causal depthwise conv kernel width.
pub const FIELD_LINEAR_SHORT_CONV_KERNEL_SIZE: &str = "short_conv_kernel_size";
/// Sub-key inside `linear_attn_config` for safe decay-gate lower bound.
pub const FIELD_LINEAR_GATE_LOWER_BOUND: &str = "gate_lower_bound";
/// Sub-key inside `linear_attn_config` listing `KDA` layer indices.
pub const FIELD_LINEAR_KDA_LAYERS: &str = "kda_layers";
/// Sub-key inside `linear_attn_config` listing full/sparse `MLA` layer indices.
pub const FIELD_LINEAR_FULL_ATTN_LAYERS: &str = "full_attn_layers";
/// `config.json` key enabling `NoPE` (`qk_rope_head_dim == 0`) on `MLA` layers.
pub const FIELD_MLA_USE_NOPE: &str = "mla_use_nope";
/// `config.json` key enabling Manifold-Constrained Hyper-Connections (`mHC`).
pub const FIELD_MHC: &str = "mhc";
/// `config.json` key for `mHC` residual stream multiplicity (`hc_mult`).
pub const FIELD_HC_MULT: &str = "hc_mult";
/// `config.json` key for `mHC` Sinkhorn-Knopp iteration count.
pub const FIELD_HC_SINKHORN_ITERS: &str = "hc_sinkhorn_iters";
/// `config.json` key for `mHC` Sinkhorn-Knopp denominator epsilon.
pub const FIELD_HC_EPS: &str = "hc_eps";
/// `config.json` key for `SwiGLU` activation clamp limit.
pub const FIELD_SWIGLU_LIMIT: &str = "swiglu_limit";
/// `config.json` key for `DSA` indexer key-pooling stride.
pub const FIELD_INDEX_KPOOL: &str = "index_kpool";
/// `config.json` key forcing `DSA` key-pooling to always retain tail tokens.
pub const FIELD_INDEX_KPOOL_ALWAYS_SELECT_TAIL: &str = "index_kpool_always_select_tail";
/// `config.json` key enabling learned compression inside `DSA` key-pooling.
pub const FIELD_INDEX_KPOOL_COMPRESS: &str = "index_kpool_compress";
/// `config.json` key for `DSA` Lightning Indexer head count.
pub const FIELD_INDEX_N_HEADS: &str = "index_n_heads";
/// `config.json` key for `DSA` Lightning Indexer head dimension.
pub const FIELD_INDEX_HEAD_DIM: &str = "index_head_dim";
/// `config.json` key for `DSA` Lightning Indexer top-k token budget.
pub const FIELD_INDEX_TOPK: &str = "index_topk";

/// `DeepSeek-V4` `MoE` router scoring function (`sqrt(ln(1 + exp(x)))`).
pub const SCORING_FUNC_SQRTSOFTPLUS: &str = "sqrtsoftplus";
/// Sigmoid `MoE` router scoring function.
pub const SCORING_FUNC_SIGMOID: &str = "sigmoid";
/// Softmax `MoE` router scoring function.
pub const SCORING_FUNC_SOFTMAX: &str = "softmax";
/// `DeepSeek-V4` compressed `MQA-512` key-value latent projection tensor suffix (`wkv`).
pub const TENSOR_NAME_WKV: &str = "wkv";

/// `layer_types` entry denoting a `KDA` linear-attention layer.
pub const LAYER_TYPE_LINEAR_ATTENTION: &str = "linear_attention";
/// `layer_types` entry denoting a `DeepSeek` Sparse Attention (`DSA` + `MLA`) layer.
pub const LAYER_TYPE_DEEPSEEK_SPARSE_ATTENTION: &str = "deepseek_sparse_attention";
/// `layer_types` entry denoting a full `MLA` attention layer.
pub const LAYER_TYPE_FULL_ATTENTION: &str = "full_attention";

/// `mlp_layer_types` entry denoting a dense `SwiGLU` layer.
pub const MLP_LAYER_TYPE_DENSE: &str = "dense";
/// `mlp_layer_types` entry denoting a sparse `MoE` layer.
pub const MLP_LAYER_TYPE_SPARSE: &str = "sparse";

/// Single-stream residual multiplicity (no `mHC` expansion).
pub const SINGLE_STREAM_HC_MULT: usize = 1;
/// Minimum residual stream multiplicity for active `mHC`.
pub const MIN_ACTIVE_HC_MULT: usize = 2;
/// Default `mHC` residual stream multiplicity (`GLM-5.3-Flash` / `DeepSeek-V4`).
pub const DEFAULT_HC_MULT: usize = 4;
/// Default `mHC` Sinkhorn-Knopp iteration count.
pub const DEFAULT_HC_SINKHORN_ITERS: usize = 20;
/// Default `mHC` Sinkhorn-Knopp numerical stability epsilon.
pub const DEFAULT_HC_EPS: f64 = 1e-6;
/// Default `GLM-5.3-Flash` `KDA` gate lower bound (`-5.0`).
pub const DEFAULT_GLM5_NEXT_GATE_LOWER_BOUND: f64 = -5.0;
const DEFAULT_GLM5_NEXT_GATE_LOWER_BOUND_F32: f32 = -5.0;
/// Default `GLM-5.3-Flash` `SwiGLU` activation clamp limit (`10.0`).
pub const DEFAULT_GLM5_NEXT_SWIGLU_LIMIT: f64 = 10.0;
/// Default `GLM-5.3-Flash` `DSA` key-pooling factor (`4`).
pub const DEFAULT_GLM5_NEXT_INDEX_KPOOL: usize = 4;

const ATTN_CFG_IDX_MLA: u16 = 0;
const ATTN_CFG_IDX_KDA: u16 = 1;
const MLP_CFG_IDX_MOE: u16 = 0;
const MLP_CFG_IDX_DENSE: u16 = 1;
const ZERO_F64: f64 = 0.0;
const ZERO_F32: f32 = 0.0;

const KNOWN_LINEAR_ATTN_CONFIG_FIELDS: &[&str] = &[
    FIELD_LINEAR_NUM_HEADS,
    FIELD_LINEAR_HEAD_DIM,
    FIELD_LINEAR_SHORT_CONV_KERNEL_SIZE,
    FIELD_LINEAR_GATE_LOWER_BOUND,
    FIELD_LINEAR_KDA_LAYERS,
    FIELD_LINEAR_FULL_ATTN_LAYERS,
];

/// Manifold-Constrained Hyper-Connections (`mHC`) Sinkhorn-Knopp projection parameters (`L198.D`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinkhornMhcSpec {
    /// Residual stream multiplicity ($n \ge 2$, e.g. `4` for `GLM-5.3-Flash`).
    pub hc_mult: usize,
    /// Number of alternating row/column Sinkhorn-Knopp normalization iterations (e.g. `20`).
    pub sinkhorn_iters: usize,
    /// Positive denominator stabilizer epsilon (e.g. `1e-6`).
    pub eps: f64,
}

impl SinkhornMhcSpec {
    /// Validate that `hc_mult >= 2`, `sinkhorn_iters >= 1`, and `eps` is finite and positive.
    ///
    /// # Errors
    /// Returns [`ArchError::ParseError`] if any parameter violates these invariants.
    pub fn validate(&self, arch: ArchId) -> Result<(), ArchError> {
        if self.hc_mult < MIN_ACTIVE_HC_MULT {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_HC_MULT}' must be >= {MIN_ACTIVE_HC_MULT} when '{FIELD_MHC}' is active, got {}",
                    self.hc_mult
                ),
            });
        }
        if self.sinkhorn_iters == 0 {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{FIELD_HC_SINKHORN_ITERS}' must be > 0, got 0"),
            });
        }
        if !self.eps.is_finite() || self.eps <= ZERO_F64 {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{FIELD_HC_EPS}' must be finite and > 0, got {}", self.eps),
            });
        }
        Ok(())
    }

    /// Project a row-major `hc_mult x hc_mult` matrix of raw logits onto the Birkhoff polytope
    /// of doubly-stochastic matrices via log-stabilized Sinkhorn-Knopp iterations.
    ///
    /// # Errors
    /// Returns [`ArchError::ParseError`] if `self` is invalid, `logits.len() != hc_mult * hc_mult`,
    /// or any entry in `logits` is non-finite.
    pub fn project_doubly_stochastic(&self, logits: &[f64]) -> Result<Vec<f64>, ArchError> {
        self.validate(ArchId::DEEPSEEK_V3)?;
        let n = self.hc_mult;
        let expected_len = n.checked_mul(n).ok_or_else(|| ArchError::ParseError {
            arch: ArchId::DEEPSEEK_V3,
            err: format!("'{FIELD_HC_MULT}' ({n}) squared overflows usize"),
        })?;
        if logits.len() != expected_len {
            return Err(ArchError::ParseError {
                arch: ArchId::DEEPSEEK_V3,
                err: format!(
                    "Sinkhorn projection expected {expected_len} logits for {n}x{n} matrix, got {}",
                    logits.len()
                ),
            });
        }
        if let Some(&bad) = logits.iter().find(|v| !v.is_finite()) {
            return Err(ArchError::ParseError {
                arch: ArchId::DEEPSEEK_V3,
                err: format!("Sinkhorn projection received non-finite logit {bad}"),
            });
        }

        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut matrix: Vec<f64> = logits.iter().map(|&v| (v - max_logit).exp()).collect();
        let mut col_sums = vec![ZERO_F64; n];

        for _ in 0..self.sinkhorn_iters {
            for row in matrix.chunks_exact_mut(n) {
                let row_sum: f64 = row.iter().copied().sum();
                let denom = row_sum + self.eps;
                for cell in row {
                    *cell /= denom;
                }
            }
            col_sums.fill(ZERO_F64);
            for row in matrix.chunks_exact(n) {
                for (sum, &cell) in col_sums.iter_mut().zip(row.iter()) {
                    *sum += cell;
                }
            }
            for row in matrix.chunks_exact_mut(n) {
                for (cell, &col_sum) in row.iter_mut().zip(col_sums.iter()) {
                    *cell /= col_sum + self.eps;
                }
            }
        }

        Ok(matrix)
    }
}

/// Strongly-typed `linear_attn_config` parsed from `GLM-5.3-Flash` (`glm5_next_text`).
#[derive(Debug, Clone, PartialEq)]
pub struct LinearAttnConfigSpec {
    /// Number of `KDA` linear-attention heads (`64`).
    pub num_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Causal depthwise convolution kernel width (`4`).
    pub short_conv_kernel_size: usize,
    /// Lower bound clamp on the exponential decay gate (`-5.0`).
    pub gate_lower_bound: f64,
    /// Explicit `KDA` layer indices (when provided in `linear_attn_config`).
    pub kda_layers: Vec<usize>,
    /// Explicit full/sparse `MLA` layer indices (when provided in `linear_attn_config`).
    pub full_attn_layers: Vec<usize>,
}

/// Strongly-typed `DSA` indexer key-pooling metadata (`GLM-5.3-Flash`, `L198.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexKpoolSpec {
    /// Key-pooling compression stride (`4`).
    pub index_kpool: usize,
    /// Whether tail tokens are always preserved unpooled.
    pub always_select_tail: bool,
    /// Whether learned key-pool compression weights are enabled.
    pub compress: bool,
}

/// Hybrid architectural metadata extracted from `GLM-5.3-Flash` / `DeepSeek-V4` configs (`L198.D`).
#[derive(Debug, Clone, PartialEq)]
pub struct Glm5NextHybridMetadata {
    /// Whether `MLA` layers omit rotary positional encoding (`qk_rope_head_dim == 0`).
    pub mla_use_nope: bool,
    /// Parsed `KDA` linear-attention sub-configuration, if present.
    pub linear_attn: Option<LinearAttnConfigSpec>,
    /// Active multi-stream Sinkhorn `mHC` specification, if enabled.
    pub mhc: Option<SinkhornMhcSpec>,
    /// Optional positive finite `SwiGLU` clamp threshold (`10.0`).
    pub swiglu_limit: Option<f64>,
    /// Optional `DSA` key-pooling metadata (`index_kpool = 4`).
    pub index_kpool: Option<IndexKpoolSpec>,
}

/// Full parsed `DeepSeek` / `GLM-4.7-Flash` / `GLM-5.3-Flash` plan prior to runtime-gating checks.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekParsedPlan {
    /// Canonical `ModelSpec` with heterogeneous `LayerPlan` and `attn_cfgs` entries.
    pub spec: ModelSpec,
    /// Hybrid `GLM-5.3-Flash` / `DeepSeek-V4` metadata (`NoPE`, `KDA`, `mHC`, `swiglu_limit`, `index_kpool`).
    pub hybrid: Glm5NextHybridMetadata,
}

/// Numerically stable `sqrtsoftplus(x) = sqrt(ln(1 + exp(x)))` routing activation (`DeepSeek-V4`, `L198.C`).
///
/// Uses `x + ln_1p(exp(-x))` for `x >= 0` and `ln_1p(exp(x))` for `x < 0` so arbitrarily large
/// finite inputs never overflow `exp(x)`.
#[must_use]
pub fn sqrtsoftplus(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return ZERO_F64;
    }
    let softplus = if x >= ZERO_F64 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    };
    softplus.max(ZERO_F64).sqrt()
}

/// Single-precision numerically stable `sqrtsoftplus(x) = sqrt(ln(1 + exp(x)))` (`DeepSeek-V4`, `L198.C`).
#[must_use]
pub fn sqrtsoftplus_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == f32::INFINITY {
        return f32::INFINITY;
    }
    if x == f32::NEG_INFINITY {
        return ZERO_F32;
    }
    let softplus = if x >= ZERO_F32 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    };
    softplus.max(ZERO_F32).sqrt()
}

pub(super) fn optional_bool_strict(
    map: &serde_json::Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<Option<bool>, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(other) => Err(ArchError::ParseError {
            arch,
            err: format!("Field '{key}' must be a boolean or null, got {other}"),
        }),
    }
}

pub(super) fn optional_finite_f64_strict(
    map: &serde_json::Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<Option<f64>, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let Some(val) = raw.as_f64().filter(|v| v.is_finite()) else {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be a finite number, got {raw}"),
                });
            };
            Ok(Some(val))
        }
    }
}

pub(super) fn optional_usize_strict(
    map: &serde_json::Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<Option<usize>, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let Some(u) = raw.as_u64() else {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be a non-negative integer, got {raw}"),
                });
            };
            usize::try_from(u)
                .map(Some)
                .map_err(|err| ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' exceeds usize: {err}"),
                })
        }
    }
}

fn parse_layer_index_list(
    map: &serde_json::Map<String, Value>,
    key: &str,
    num_hidden_layers: usize,
    arch: ArchId,
) -> Result<Vec<usize>, ArchError> {
    let Some(raw) = map.get(key) else {
        return Ok(Vec::new());
    };
    if raw.is_null() {
        return Ok(Vec::new());
    }
    let Some(arr) = raw.as_array() else {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'{FIELD_LINEAR_ATTN_CONFIG}.{key}' must be an array, got {raw}"),
        });
    };
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let Some(u) = entry.as_u64() else {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_LINEAR_ATTN_CONFIG}.{key}' entries must be non-negative integers, got {entry}"
                ),
            });
        };
        let idx = usize::try_from(u).map_err(|err| ArchError::ParseError {
            arch,
            err: format!("'{FIELD_LINEAR_ATTN_CONFIG}.{key}' index exceeds usize: {err}"),
        })?;
        if idx >= num_hidden_layers {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_LINEAR_ATTN_CONFIG}.{key}' index {idx} out of range for num_hidden_layers={num_hidden_layers}"
                ),
            });
        }
        out.push(idx);
    }
    Ok(out)
}

/// Validate `partial_rotary_factor` if present, failing loudly outside `(0.0, 1.0]`.
///
/// # Errors
/// Returns [`ArchError::ParseError`] if `partial_rotary_factor` is non-numeric, non-finite, or
/// outside `(0.0, 1.0]`.
pub(super) fn validate_partial_rotary_factor(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<Option<f64>, ArchError> {
    let Some(factor) = optional_finite_f64_strict(map, FIELD_PARTIAL_ROTARY_FACTOR, arch)? else {
        return Ok(None);
    };
    if !(factor > ZERO_F64 && factor <= FULL_ROTARY_FACTOR) {
        return Err(ArchError::ParseError {
            arch,
            err: format!(
                "'{FIELD_PARTIAL_ROTARY_FACTOR}' must be in (0.0, {FULL_ROTARY_FACTOR}], got {factor}"
            ),
        });
    }
    Ok(Some(factor))
}

pub(super) fn validate_optional_swiglu_limit(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<Option<f64>, ArchError> {
    let Some(limit) = optional_finite_f64_strict(map, FIELD_SWIGLU_LIMIT, arch)? else {
        return Ok(None);
    };
    if limit <= ZERO_F64 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'{FIELD_SWIGLU_LIMIT}' must be > 0.0, got {limit}"),
        });
    }
    Ok(Some(limit))
}

pub(super) fn extract_index_kpool_spec(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<Option<IndexKpoolSpec>, ArchError> {
    let Some(kpool) = optional_usize_strict(map, FIELD_INDEX_KPOOL, arch)? else {
        return Ok(None);
    };
    if kpool == 0 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'{FIELD_INDEX_KPOOL}' must be > 0, got 0"),
        });
    }
    let always_select_tail =
        optional_bool_strict(map, FIELD_INDEX_KPOOL_ALWAYS_SELECT_TAIL, arch)? == Some(true);
    let compress = optional_bool_strict(map, FIELD_INDEX_KPOOL_COMPRESS, arch)? == Some(true);
    Ok(Some(IndexKpoolSpec {
        index_kpool: kpool,
        always_select_tail,
        compress,
    }))
}

pub(super) fn extract_sinkhorn_mhc_spec(
    map: &serde_json::Map<String, Value>,
    arch: ArchId,
) -> Result<Option<SinkhornMhcSpec>, ArchError> {
    let mhc_flag = optional_bool_strict(map, FIELD_MHC, arch)?;
    let hc_mult_opt = optional_usize_strict(map, FIELD_HC_MULT, arch)?;
    let iters_opt = optional_usize_strict(map, FIELD_HC_SINKHORN_ITERS, arch)?;
    let eps_opt = optional_finite_f64_strict(map, FIELD_HC_EPS, arch)?;

    let active = match mhc_flag {
        Some(true) => true,
        Some(false) => false,
        None => hc_mult_opt.is_some_and(|m| m > SINGLE_STREAM_HC_MULT),
    };
    if !active {
        if hc_mult_opt == Some(0) {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{FIELD_HC_MULT}' must be >= {SINGLE_STREAM_HC_MULT}, got 0"),
            });
        }
        return Ok(None);
    }

    let spec = SinkhornMhcSpec {
        hc_mult: hc_mult_opt.unwrap_or(DEFAULT_HC_MULT),
        sinkhorn_iters: iters_opt.unwrap_or(DEFAULT_HC_SINKHORN_ITERS),
        eps: eps_opt.unwrap_or(DEFAULT_HC_EPS),
    };
    spec.validate(arch)?;
    Ok(Some(spec))
}

pub(super) fn extract_linear_attn_config(
    map: &serde_json::Map<String, Value>,
    num_hidden_layers: usize,
    arch: ArchId,
) -> Result<Option<LinearAttnConfigSpec>, ArchError> {
    let Some(raw) = map.get(FIELD_LINEAR_ATTN_CONFIG) else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(obj) = raw.as_object() else {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'{FIELD_LINEAR_ATTN_CONFIG}' must be a JSON object, got {raw}"),
        });
    };
    for (key, val) in obj {
        if !KNOWN_LINEAR_ATTN_CONFIG_FIELDS.contains(&key.as_str()) {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: format!("{FIELD_LINEAR_ATTN_CONFIG}.{key}"),
                value: val.to_string(),
            });
        }
    }
    let num_heads = require_positive_usize(obj, FIELD_LINEAR_NUM_HEADS, arch)?;
    let head_dim = require_positive_usize(obj, FIELD_LINEAR_HEAD_DIM, arch)?;
    let short_conv_kernel_size =
        require_positive_usize(obj, FIELD_LINEAR_SHORT_CONV_KERNEL_SIZE, arch)?;
    let gate_lower_bound = optional_finite_f64_strict(obj, FIELD_LINEAR_GATE_LOWER_BOUND, arch)?
        .unwrap_or(DEFAULT_GLM5_NEXT_GATE_LOWER_BOUND);
    let kda_layers = parse_layer_index_list(obj, FIELD_LINEAR_KDA_LAYERS, num_hidden_layers, arch)?;
    let full_attn_layers =
        parse_layer_index_list(obj, FIELD_LINEAR_FULL_ATTN_LAYERS, num_hidden_layers, arch)?;

    Ok(Some(LinearAttnConfigSpec {
        num_heads,
        head_dim,
        short_conv_kernel_size,
        gate_lower_bound,
        kda_layers,
        full_attn_layers,
    }))
}

fn parse_attention_schedule(
    map: &serde_json::Map<String, Value>,
    num_hidden_layers: usize,
    linear_attn: Option<&LinearAttnConfigSpec>,
    arch: ArchId,
) -> Result<Vec<AttentionKind>, ArchError> {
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
        let mut schedule = Vec::with_capacity(num_hidden_layers);
        for entry in arr {
            let Some(kind_str) = entry.as_str() else {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("'{FIELD_LAYER_TYPES}' entries must be strings, got {entry}"),
                });
            };
            let kind = match kind_str {
                LAYER_TYPE_LINEAR_ATTENTION => AttentionKind::Kda,
                LAYER_TYPE_DEEPSEEK_SPARSE_ATTENTION | LAYER_TYPE_FULL_ATTENTION => {
                    AttentionKind::Mla
                }
                other => {
                    return Err(ArchError::UnsupportedFeature {
                        arch,
                        feature: FIELD_LAYER_TYPES.to_owned(),
                        value: other.to_owned(),
                    });
                }
            };
            schedule.push(kind);
        }
        if let Some(la) = linear_attn {
            verify_linear_attn_layer_lists(&schedule, la, arch)?;
        }
        return Ok(schedule);
    }

    if let Some(la) = linear_attn {
        if la.kda_layers.is_empty() && la.full_attn_layers.is_empty() {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_LINEAR_ATTN_CONFIG}' requires '{FIELD_LAYER_TYPES}' or explicit '{FIELD_LINEAR_KDA_LAYERS}'/'{FIELD_LINEAR_FULL_ATTN_LAYERS}'"
                ),
            });
        }
        let mut assigned: Vec<Option<AttentionKind>> = vec![None; num_hidden_layers];
        for &idx in &la.kda_layers {
            let slot = assigned.get_mut(idx).ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!("'{FIELD_LINEAR_KDA_LAYERS}' index {idx} out of range"),
            })?;
            if slot.replace(AttentionKind::Kda).is_some() {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Duplicate layer index {idx} in '{FIELD_LINEAR_ATTN_CONFIG}'"),
                });
            }
        }
        for &idx in &la.full_attn_layers {
            let slot = assigned.get_mut(idx).ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!("'{FIELD_LINEAR_FULL_ATTN_LAYERS}' index {idx} out of range"),
            })?;
            if slot.replace(AttentionKind::Mla).is_some() {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!(
                        "Overlapping layer index {idx} between '{FIELD_LINEAR_KDA_LAYERS}' and '{FIELD_LINEAR_FULL_ATTN_LAYERS}'"
                    ),
                });
            }
        }
        let mut schedule = Vec::with_capacity(num_hidden_layers);
        for (idx, maybe_kind) in assigned.into_iter().enumerate() {
            let kind = maybe_kind.ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!(
                    "Layer {idx} missing from '{FIELD_LINEAR_KDA_LAYERS}' and '{FIELD_LINEAR_FULL_ATTN_LAYERS}'"
                ),
            })?;
            schedule.push(kind);
        }
        return Ok(schedule);
    }

    Ok(vec![AttentionKind::Mla; num_hidden_layers])
}

fn verify_linear_attn_layer_lists(
    schedule: &[AttentionKind],
    la: &LinearAttnConfigSpec,
    arch: ArchId,
) -> Result<(), ArchError> {
    if !la.kda_layers.is_empty() {
        let expected_kda: Vec<usize> = schedule
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| (k == AttentionKind::Kda).then_some(i))
            .collect();
        if la.kda_layers != expected_kda {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_LINEAR_ATTN_CONFIG}.{FIELD_LINEAR_KDA_LAYERS}' does not match '{FIELD_LAYER_TYPES}'"
                ),
            });
        }
    }
    if !la.full_attn_layers.is_empty() {
        let expected_mla: Vec<usize> = schedule
            .iter()
            .enumerate()
            .filter_map(|(i, &k)| (k == AttentionKind::Mla).then_some(i))
            .collect();
        if la.full_attn_layers != expected_mla {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_LINEAR_ATTN_CONFIG}.{FIELD_LINEAR_FULL_ATTN_LAYERS}' does not match '{FIELD_LAYER_TYPES}'"
                ),
            });
        }
    }
    Ok(())
}

fn parse_mlp_schedule(
    map: &serde_json::Map<String, Value>,
    num_hidden_layers: usize,
    first_k_dense_replace: usize,
    moe_layer_freq: usize,
    arch: ArchId,
) -> Result<Vec<MlpKind>, ArchError> {
    if let Some(raw) = map.get(FIELD_MLP_LAYER_TYPES)
        && !raw.is_null()
    {
        let Some(arr) = raw.as_array() else {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{FIELD_MLP_LAYER_TYPES}' must be an array, got {raw}"),
            });
        };
        if arr.len() != num_hidden_layers {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{FIELD_MLP_LAYER_TYPES}' length ({}) must equal num_hidden_layers ({num_hidden_layers})",
                    arr.len()
                ),
            });
        }
        let mut schedule = Vec::with_capacity(num_hidden_layers);
        for entry in arr {
            let Some(kind_str) = entry.as_str() else {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("'{FIELD_MLP_LAYER_TYPES}' entries must be strings, got {entry}"),
                });
            };
            let kind = match kind_str {
                MLP_LAYER_TYPE_DENSE => MlpKind::Dense,
                MLP_LAYER_TYPE_SPARSE => MlpKind::Moe,
                other => {
                    return Err(ArchError::UnsupportedFeature {
                        arch,
                        feature: FIELD_MLP_LAYER_TYPES.to_owned(),
                        value: other.to_owned(),
                    });
                }
            };
            schedule.push(kind);
        }
        return Ok(schedule);
    }

    Ok((0..num_hidden_layers)
        .map(|idx| {
            let is_dense = idx < first_k_dense_replace
                || (moe_layer_freq > 1 && !idx.is_multiple_of(moe_layer_freq));
            if is_dense {
                MlpKind::Dense
            } else {
                MlpKind::Moe
            }
        })
        .collect())
}

/// Output of [`build_deepseek_attention_and_layers`].
pub(super) struct BuiltDeepSeekLayers {
    pub(super) attn_cfgs: Vec<AttentionSpec>,
    pub(super) layers: Vec<LayerPlan>,
    pub(super) kda_lower_bound: Option<f32>,
}

/// Build deduplicated `attn_cfgs`, heterogeneous `LayerPlan` entries, and optional `KDA` decay
/// lower bound without ever silently collapsing hybrid `KDA` + `MLA` configs to uniform `MLA`.
///
/// # Errors
/// Returns [`ArchError`] if `layer_types`, `linear_attn_config`, or `mlp_layer_types` are malformed,
/// inconsistent, or name an unsupported layer kind.
pub(super) fn build_deepseek_attention_and_layers(
    map: &serde_json::Map<String, Value>,
    mla_spec: MlaSpec,
    linear_attn: Option<&LinearAttnConfigSpec>,
    num_hidden_layers: usize,
    first_k_dense_replace: usize,
    moe_layer_freq: usize,
    arch: ArchId,
) -> Result<BuiltDeepSeekLayers, ArchError> {
    let attn_schedule = parse_attention_schedule(map, num_hidden_layers, linear_attn, arch)?;
    let mlp_schedule = parse_mlp_schedule(
        map,
        num_hidden_layers,
        first_k_dense_replace,
        moe_layer_freq,
        arch,
    )?;

    let has_kda = attn_schedule.contains(&AttentionKind::Kda);
    let mut attn_cfgs = vec![AttentionSpec::Mla(mla_spec)];
    let kda_lower_bound = if has_kda {
        let la = linear_attn.ok_or_else(|| ArchError::ParseError {
            arch,
            err: format!(
                "'{FIELD_LAYER_TYPES}' declares '{LAYER_TYPE_LINEAR_ATTENTION}' layers but '{FIELD_LINEAR_ATTN_CONFIG}' is missing"
            ),
        })?;
        let conv_dim =
            la.num_heads
                .checked_mul(la.head_dim)
                .ok_or_else(|| ArchError::ParseError {
                    arch,
                    err: format!(
                        "'{FIELD_LINEAR_ATTN_CONFIG}' conv_dim ({} * {}) overflows usize",
                        la.num_heads, la.head_dim
                    ),
                })?;
        attn_cfgs.push(AttentionSpec::Kda(KdaSpec {
            num_heads: HeadCount::new(la.num_heads),
            head_dim: la.head_dim,
            conv_kernel_size: la.short_conv_kernel_size,
            conv_dim,
        }));
        Some(flm_common::sampling::f64_to_f32_lossy(
            la.gate_lower_bound,
            DEFAULT_GLM5_NEXT_GATE_LOWER_BOUND_F32,
        ))
    } else {
        None
    };

    let layers = attn_schedule
        .into_iter()
        .zip(mlp_schedule)
        .enumerate()
        .map(|(idx, (attention, mlp))| {
            let attn_cfg = match attention {
                AttentionKind::Kda => CfgIdx::new(ATTN_CFG_IDX_KDA),
                _ => CfgIdx::new(ATTN_CFG_IDX_MLA),
            };
            let mlp_cfg = match mlp {
                MlpKind::Dense => CfgIdx::new(MLP_CFG_IDX_DENSE),
                MlpKind::Moe => CfgIdx::new(MLP_CFG_IDX_MOE),
            };
            LayerPlan {
                layer_idx: LayerIdx::new(idx),
                attention,
                attn_cfg,
                mlp,
                mlp_cfg,
            }
        })
        .collect();

    Ok(BuiltDeepSeekLayers {
        attn_cfgs,
        layers,
        kda_lower_bound,
    })
}
