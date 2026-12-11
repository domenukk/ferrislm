//! Rotary position embedding (`RoPE`) specification and Hugging Face `config.json` parsing.
//!
//! Semantics follow `transformers/modeling_rope_utils.py` (`_compute_linear_scaling_rope_parameters`,
//! `_compute_llama3_parameters`, `_compute_yarn_parameters`).

use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Error;

/// `config.json` key holding the base frequency theta.
pub const FIELD_ROPE_THETA: &str = "rope_theta";
/// `config.json` key holding the transformers-v5 `RoPE` parameter object.
pub const FIELD_ROPE_PARAMETERS: &str = "rope_parameters";
/// `config.json` key holding the legacy `RoPE` scaling object.
pub const FIELD_ROPE_SCALING: &str = "rope_scaling";
/// `config.json` key holding the fraction of each head that is rotated.
pub const FIELD_PARTIAL_ROTARY_FACTOR: &str = "partial_rotary_factor";

const FIELD_ROPE_TYPE: &str = "rope_type";
const FIELD_LEGACY_TYPE: &str = "type";
const FIELD_FACTOR: &str = "factor";
const FIELD_LOW_FREQ_FACTOR: &str = "low_freq_factor";
const FIELD_HIGH_FREQ_FACTOR: &str = "high_freq_factor";
const FIELD_ORIGINAL_MAX_POSITION_EMBEDDINGS: &str = "original_max_position_embeddings";
const FIELD_BETA_FAST: &str = "beta_fast";
const FIELD_BETA_SLOW: &str = "beta_slow";
const FIELD_ATTENTION_FACTOR: &str = "attention_factor";
const FIELD_MSCALE: &str = "mscale";
const FIELD_MSCALE_ALL_DIM: &str = "mscale_all_dim";
const FIELD_TRUNCATE: &str = "truncate";

/// Partial rotary factor of a model that rotates every head dimension (HF default).
pub const FULL_ROTARY_FACTOR: f64 = 1.0;
/// `YaRN` `beta_fast` used when the config omits it (HF `_compute_yarn_parameters`).
pub const YARN_DEFAULT_BETA_FAST: f64 = 32.0;
/// `YaRN` `beta_slow` used when the config omits it (HF `_compute_yarn_parameters`).
pub const YARN_DEFAULT_BETA_SLOW: f64 = 1.0;
/// `YaRN` correction-range truncation used when the config omits `truncate` (HF default).
pub const YARN_DEFAULT_TRUNCATE: bool = true;
/// `YaRN` correction-range truncation default for `OpenAI` `gpt-oss` (`truncate = false`).
pub const YARN_GPT_OSS_DEFAULT_TRUNCATE: bool = false;
/// Coefficient of `ln(scale)` in the `YaRN` magnitude correction (`0.1 * mscale * ln(s) + 1`).
const YARN_MSCALE_LOG_COEFF: f64 = 0.1;
/// Attention scaling of every `RoPE` variant that does not rescale `cos` / `sin`.
const UNIT_ATTENTION_SCALING: f64 = 1.0;

/// Rotary positional embedding (`RoPE`) specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeSpec {
    /// Base frequency theta ($\theta$).
    pub theta: f64,
    /// Pairing style for rotary coordinates.
    pub style: RopeStyle,
    /// Partial rotary factor applied to head dimensions ($(0.0, 1.0]$).
    pub partial_rotary_factor: f64,
    /// Context window frequency scaling algorithm.
    pub scaling: RopeScaling,
}

/// Coordinate pairing style for `RoPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RopeStyle {
    /// Interleaved pairing: `[-x1, x0, -x3, x2, ...]` (Bailing).
    Interleaved,
    /// `NeoX` half-split pairing: `[-x_{D/2..}, x_{..D/2}]` (Llama, Mistral, Qwen).
    Neox,
}

/// `RoPE` context extension scaling strategy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RopeScaling {
    /// No frequency scaling (HF `rope_type = "default"`).
    None,
    /// Linear interpolation scaling (HF `rope_type = "linear"`).
    Linear {
        /// Scaling factor.
        factor: f64,
    },
    /// `YaRN` scaling (HF `rope_type = "yarn"`).
    Yarn {
        /// Scaling factor.
        factor: f64,
        /// Original context length without scaling.
        original_max_position_embeddings: usize,
        /// Rotation count bounding the extrapolation-only band.
        beta_fast: f64,
        /// Rotation count bounding the interpolation-only band.
        beta_slow: f64,
        /// Whether the correction range is rounded outward to whole dimensions.
        truncate: bool,
        /// Magnitude correction applied to `cos` / `sin` (resolved HF `attention_factor`).
        attention_factor: f64,
    },
    /// Llama-3 frequency scaling with low and high frequency factors (HF `rope_type = "llama3"`).
    Llama3 {
        /// Scaling factor.
        factor: f64,
        /// Low frequency factor boundary.
        low_freq_factor: f64,
        /// High frequency factor boundary.
        high_freq_factor: f64,
        /// Original context length without scaling.
        original_max_position_embeddings: usize,
    },
}

/// `RoPE` variants named by the HF `rope_type` / legacy `type` key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HfRopeType {
    Default,
    Linear,
    Llama3,
    Yarn,
}

impl HfRopeType {
    const DEFAULT: &'static str = "default";
    const LINEAR: &'static str = "linear";
    const LLAMA3: &'static str = "llama3";
    const YARN: &'static str = "yarn";
    const DYNAMIC: &'static str = "dynamic";
}

impl FromStr for HfRopeType {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            Self::DEFAULT => Ok(Self::Default),
            Self::LINEAR => Ok(Self::Linear),
            Self::LLAMA3 => Ok(Self::Llama3),
            Self::YARN => Ok(Self::Yarn),
            Self::DYNAMIC => Err(Error::Config(format!(
                "rope_type '{name}' rescales theta per sequence length beyond max_position_embeddings \
                 at run time; it is not supported"
            ))),
            other => Err(Error::Config(format!("unsupported rope_type '{other}'"))),
        }
    }
}

impl RopeScaling {
    /// Magnitude correction HF applies to the computed `cos` / `sin` tables
    /// (`attention_factor` / `attention_scaling`); `1.0` for every variant except `YaRN`.
    #[must_use]
    pub const fn attention_scaling(&self) -> f64 {
        match self {
            Self::Yarn {
                attention_factor, ..
            } => *attention_factor,
            Self::None | Self::Linear { .. } | Self::Llama3 { .. } => UNIT_ATTENTION_SCALING,
        }
    }

    /// Parse an HF `rope_parameters` / `rope_scaling` object.
    ///
    /// A missing `rope_type` / `type` key means `"default"` (HF `standardize_rope_params`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] for unknown or unsupported `rope_type`s (including `"dynamic"`)
    /// and for missing or malformed required parameters.
    pub fn from_hf_parameters(
        params: &Map<String, Value>,
        max_position_embeddings: usize,
    ) -> Result<Self, Error> {
        let type_name = params
            .get(FIELD_ROPE_TYPE)
            .or_else(|| params.get(FIELD_LEGACY_TYPE))
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| Error::Config(format!("rope_type must be a string, got {v}")))
            })
            .transpose()?
            .unwrap_or(HfRopeType::DEFAULT);
        match type_name.parse::<HfRopeType>()? {
            HfRopeType::Default => Ok(Self::None),
            HfRopeType::Linear => Ok(Self::Linear {
                factor: required_positive(params, FIELD_FACTOR)?,
            }),
            HfRopeType::Llama3 => Ok(Self::Llama3 {
                factor: required_positive(params, FIELD_FACTOR)?,
                low_freq_factor: required_positive(params, FIELD_LOW_FREQ_FACTOR)?,
                high_freq_factor: required_positive(params, FIELD_HIGH_FREQ_FACTOR)?,
                original_max_position_embeddings: required_usize(
                    params,
                    FIELD_ORIGINAL_MAX_POSITION_EMBEDDINGS,
                )?,
            }),
            HfRopeType::Yarn => parse_yarn(params, max_position_embeddings),
        }
    }
}

fn parse_yarn(
    params: &Map<String, Value>,
    max_position_embeddings: usize,
) -> Result<RopeScaling, Error> {
    let original_max_position_embeddings =
        required_usize(params, FIELD_ORIGINAL_MAX_POSITION_EMBEDDINGS)?;
    let factor = match optional_f64(params, FIELD_FACTOR)? {
        Some(factor) => factor,
        None => context_ratio(max_position_embeddings, original_max_position_embeddings)?,
    };
    if factor <= 0.0 {
        return Err(Error::Config(format!(
            "yarn factor must be > 0, got {factor}"
        )));
    }
    let attention_factor = match optional_f64(params, FIELD_ATTENTION_FACTOR)? {
        Some(explicit) => explicit,
        None => match (
            optional_f64(params, FIELD_MSCALE)?,
            optional_f64(params, FIELD_MSCALE_ALL_DIM)?,
        ) {
            (Some(mscale), Some(mscale_all_dim)) if mscale != 0.0 && mscale_all_dim != 0.0 => {
                yarn_mscale(factor, mscale) / yarn_mscale(factor, mscale_all_dim)
            }
            (Some(mscale), _) if mscale != 0.0 => yarn_mscale(factor, mscale),
            _ => yarn_mscale(factor, 1.0),
        },
    };
    let truncate = match params.get(FIELD_TRUNCATE) {
        None => YARN_DEFAULT_TRUNCATE,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| Error::Config(format!("yarn truncate must be a bool, got {v}")))?,
    };
    Ok(RopeScaling::Yarn {
        factor,
        original_max_position_embeddings,
        beta_fast: nonzero_or(
            optional_f64(params, FIELD_BETA_FAST)?,
            YARN_DEFAULT_BETA_FAST,
        ),
        beta_slow: nonzero_or(
            optional_f64(params, FIELD_BETA_SLOW)?,
            YARN_DEFAULT_BETA_SLOW,
        ),
        truncate,
        attention_factor,
    })
}

/// HF `get_mscale(scale, mscale) = 0.1 * mscale * ln(scale) + 1` (`1` for `scale <= 1`).
fn yarn_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        UNIT_ATTENTION_SCALING
    } else {
        YARN_MSCALE_LOG_COEFF.mul_add(mscale * scale.ln(), UNIT_ATTENTION_SCALING)
    }
}

/// HF `beta_fast or 32`: a missing or zero value selects the default.
fn nonzero_or(value: Option<f64>, default: f64) -> f64 {
    value.filter(|v| *v != 0.0).unwrap_or(default)
}

fn context_ratio(max_position_embeddings: usize, original: usize) -> Result<f64, Error> {
    let max_pos = u32::try_from(max_position_embeddings).map_err(|e| {
        Error::Config(format!(
            "max_position_embeddings {max_position_embeddings}: {e}"
        ))
    })?;
    let orig = u32::try_from(original)
        .map_err(|e| Error::Config(format!("original_max_position_embeddings {original}: {e}")))?;
    Ok(f64::from(max_pos) / f64::from(orig))
}

fn optional_f64(params: &Map<String, Value>, key: &str) -> Result<Option<f64>, Error> {
    match params.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|f| f.is_finite())
            .map(Some)
            .ok_or_else(|| {
                Error::Config(format!(
                    "rope parameter '{key}' must be a finite number, got {v}"
                ))
            }),
    }
}

fn required_positive(params: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    let value = optional_f64(params, key)?
        .ok_or_else(|| Error::Config(format!("rope parameter '{key}' is required")))?;
    if value <= 0.0 {
        return Err(Error::Config(format!(
            "rope parameter '{key}' must be > 0, got {value}"
        )));
    }
    Ok(value)
}

fn required_usize(params: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    let value = params.get(key).and_then(Value::as_u64).ok_or_else(|| {
        Error::Config(format!("rope parameter '{key}' must be a positive integer"))
    })?;
    usize::try_from(value)
        .map_err(|e| Error::Config(format!("rope parameter '{key}' {value}: {e}")))
}

/// Parse the `RoPE` specification of one (text) section of an HF `config.json`.
///
/// Theta is read from `rope_parameters.rope_theta`, then from the top-level `rope_theta`; when
/// neither is present `default_theta` is used, and `None` makes the missing theta an error.
/// The partial rotary factor is read the same way and defaults to [`FULL_ROTARY_FACTOR`].
/// Scaling comes from `rope_parameters` or, for older configs, from `rope_scaling`.
///
/// # Errors
/// Returns [`Error::Config`] if theta is missing (with `default_theta == None`) or not positive,
/// if the partial rotary factor is outside `(0, 1]`, if both `rope_parameters` and `rope_scaling`
/// are objects, or if the scaling object is malformed (see [`RopeScaling::from_hf_parameters`]).
pub fn parse_hf_rope(
    map: &Map<String, Value>,
    style: RopeStyle,
    max_position_embeddings: usize,
    default_theta: Option<f64>,
) -> Result<RopeSpec, Error> {
    let rope_parameters = optional_object(map, FIELD_ROPE_PARAMETERS)?;
    let legacy_scaling = optional_object(map, FIELD_ROPE_SCALING)?;
    let scaling_params = match (rope_parameters, legacy_scaling) {
        (Some(_), Some(_)) => {
            return Err(Error::Config(format!(
                "config defines both '{FIELD_ROPE_PARAMETERS}' and '{FIELD_ROPE_SCALING}'"
            )));
        }
        (params, legacy) => params.or(legacy),
    };

    let nested_or_top = |key: &str| -> Result<Option<f64>, Error> {
        match rope_parameters
            .map(|p| optional_f64(p, key))
            .transpose()?
            .flatten()
        {
            Some(value) => Ok(Some(value)),
            None => optional_f64(map, key),
        }
    };

    let theta = nested_or_top(FIELD_ROPE_THETA)?
        .or(default_theta)
        .ok_or_else(|| {
            Error::Config(format!(
                "missing '{FIELD_ROPE_THETA}' (neither '{FIELD_ROPE_PARAMETERS}.{FIELD_ROPE_THETA}' \
                 nor a top-level '{FIELD_ROPE_THETA}' is present)"
            ))
        })?;
    if theta <= 0.0 {
        return Err(Error::Config(format!(
            "{FIELD_ROPE_THETA} must be > 0, got {theta}"
        )));
    }

    let partial_rotary_factor =
        nested_or_top(FIELD_PARTIAL_ROTARY_FACTOR)?.unwrap_or(FULL_ROTARY_FACTOR);
    if !(partial_rotary_factor > 0.0 && partial_rotary_factor <= FULL_ROTARY_FACTOR) {
        return Err(Error::Config(format!(
            "{FIELD_PARTIAL_ROTARY_FACTOR} must be in (0, 1], got {partial_rotary_factor}"
        )));
    }

    let scaling = match scaling_params {
        Some(params) => RopeScaling::from_hf_parameters(params, max_position_embeddings)?,
        None => RopeScaling::None,
    };

    Ok(RopeSpec {
        theta,
        style,
        partial_rotary_factor,
        scaling,
    })
}

/// Parse a single per-layer `rope_parameters.<layer_type>` section object into a [`RopeSpec`].
///
/// Unlike [`parse_hf_rope`], `section` IS the parameter object directly (containing `rope_type`,
/// `rope_theta`, `partial_rotary_factor`, and optional `YaRN`/`Linear`/`Llama3` keys).
///
/// # Errors
/// Returns [`Error::Config`] if `rope_theta` is missing (when `default_theta` is `None`) or `<= 0`,
/// `partial_rotary_factor` is outside `(0, 1]`, or scaling parameters are invalid.
pub fn parse_hf_rope_section(
    section: &Map<String, Value>,
    style: RopeStyle,
    max_position_embeddings: usize,
    default_theta: Option<f64>,
) -> Result<RopeSpec, Error> {
    let theta = optional_f64(section, FIELD_ROPE_THETA)?
        .or(default_theta)
        .ok_or_else(|| {
            Error::Config(format!(
                "missing '{FIELD_ROPE_THETA}' in '{FIELD_ROPE_PARAMETERS}' section"
            ))
        })?;
    if !theta.is_finite() || theta <= 0.0 {
        return Err(Error::Config(format!(
            "{FIELD_ROPE_THETA} must be finite and > 0, got {theta}"
        )));
    }
    let partial_rotary_factor =
        optional_f64(section, FIELD_PARTIAL_ROTARY_FACTOR)?.unwrap_or(FULL_ROTARY_FACTOR);
    if !(partial_rotary_factor > 0.0 && partial_rotary_factor <= FULL_ROTARY_FACTOR) {
        return Err(Error::Config(format!(
            "{FIELD_PARTIAL_ROTARY_FACTOR} must be in (0, 1], got {partial_rotary_factor}"
        )));
    }
    let scaling = RopeScaling::from_hf_parameters(section, max_position_embeddings)?;
    Ok(RopeSpec {
        theta,
        style,
        partial_rotary_factor,
        scaling,
    })
}

/// Compute zero-tail partial `RoPE` inverse frequencies (`LFM3` / `Gemma-4` proportional `RoPE`).
///
/// Evaluates `inv_freq[i] = 1.0 / theta^(2*i / head_dim)` over the FULL `head_dim` denominator
/// (`length = head_dim / 2`) and sets all tail pairs `i >= floor(partial_rotary_factor * head_dim) / 2`
/// to `0.0` so non-rotated dimensions remain invariant under rotation (`cos(0)=1, sin(0)=0`).
///
/// # Errors
/// Returns [`Error::Config`] if `head_dim` is `0` or odd, `theta` is non-finite or `<= 1.0`,
/// or `partial_rotary_factor` is outside `(0.0, 1.0]`.
pub fn compute_zero_tail_partial_rope_inv_freq(
    head_dim: usize,
    theta: f64,
    partial_rotary_factor: f64,
) -> Result<Vec<f32>, Error> {
    const PAIR_WIDTH: usize = 2;
    const MIN_VALID_THETA: f64 = 1.0;
    const ZERO_F32: f32 = 0.0;
    const ONE_F64: f64 = 1.0;

    if head_dim == 0 || !head_dim.is_multiple_of(PAIR_WIDTH) {
        return Err(Error::Config(format!(
            "zero-tail partial RoPE requires even positive head_dim, got {head_dim}"
        )));
    }
    if !theta.is_finite() || theta <= MIN_VALID_THETA {
        return Err(Error::Config(format!(
            "zero-tail partial RoPE requires finite theta > {MIN_VALID_THETA}, got {theta}"
        )));
    }
    if !(partial_rotary_factor > 0.0 && partial_rotary_factor <= FULL_ROTARY_FACTOR) {
        return Err(Error::Config(format!(
            "zero-tail partial RoPE requires partial_rotary_factor in (0, 1], got {partial_rotary_factor}"
        )));
    }

    let head_dim_u32 = u32::try_from(head_dim).map_err(|err| {
        Error::Config(format!(
            "zero-tail partial RoPE head_dim {head_dim} overflow: {err}"
        ))
    })?;
    let denom_f64 = f64::from(head_dim_u32);
    let half = head_dim.div_euclid(PAIR_WIDTH);
    let rotated_dim_limit = denom_f64 * partial_rotary_factor;
    let rotated_dims = (0..=head_dim_u32)
        .rfind(|&k| f64::from(k) <= rotated_dim_limit)
        .map_or(head_dim, |k| k as usize);
    let rotated_pairs = rotated_dims.div_euclid(PAIR_WIDTH).min(half);

    let mut inv_freqs = Vec::with_capacity(half);
    for pair_idx in 0..half {
        if pair_idx >= rotated_pairs {
            inv_freqs.push(ZERO_F32);
            continue;
        }
        let two_i = u32::try_from(pair_idx.saturating_mul(PAIR_WIDTH)).map_err(|err| {
            Error::Config(format!("zero-tail partial RoPE pair index overflow: {err}"))
        })?;
        let exponent = f64::from(two_i) / denom_f64;
        let inv = ONE_F64 / theta.powf(exponent);
        inv_freqs.push(crate::sampling::f64_to_f32_lossy(inv, ZERO_F32));
    }
    Ok(inv_freqs)
}

const FIELD_LAYER_TYPES: &str = "layer_types";
const FIELD_ROPE_INTERLEAVED: &str = "rope_interleaved";
const FIELD_ROPE_STYLE: &str = "rope_style";

/// Resolve an optional per-section [`RopeStyle`] override (`rope_interleaved` / `rope_style`).
fn resolve_section_rope_style(
    section: &Map<String, Value>,
    default_style: RopeStyle,
) -> Result<RopeStyle, Error> {
    if let Some(raw_style) = section.get(FIELD_ROPE_STYLE)
        && !raw_style.is_null()
    {
        let Some(s) = raw_style.as_str() else {
            return Err(Error::Config(format!(
                "'{FIELD_ROPE_STYLE}' must be a string, got {raw_style}"
            )));
        };
        if s.eq_ignore_ascii_case("interleaved") {
            return Ok(RopeStyle::Interleaved);
        }
        if s.eq_ignore_ascii_case("neox") || s.eq_ignore_ascii_case("half") {
            return Ok(RopeStyle::Neox);
        }
        return Err(Error::Config(format!(
            "unsupported '{FIELD_ROPE_STYLE}': '{s}'"
        )));
    }
    if let Some(raw_inter) = section.get(FIELD_ROPE_INTERLEAVED)
        && !raw_inter.is_null()
    {
        let Some(flag) = raw_inter.as_bool() else {
            return Err(Error::Config(format!(
                "'{FIELD_ROPE_INTERLEAVED}' must be a boolean, got {raw_inter}"
            )));
        };
        return Ok(if flag {
            RopeStyle::Interleaved
        } else {
            RopeStyle::Neox
        });
    }
    Ok(default_style)
}

/// Parsed per-layer `RoPE` configuration returned by [`parse_hf_per_layer_rope`].
#[derive(Debug, Clone, PartialEq)]
pub struct PerLayerRopeConfig {
    /// Representative base `RopeSpec` for top-level `ModelSpec::rope`.
    pub base: RopeSpec,
    /// Per-layer `RopeSpec` overrides aligned to `0..num_hidden_layers`.
    pub layers: Vec<Option<RopeSpec>>,
}

/// Parse heterogeneous per-layer `rope_parameters` when present as EITHER:
/// 1. An array of per-layer objects/nulls (`rope_parameters: [{...}, ...]` of length `num_hidden_layers`), or
/// 2. A `layer_types`-keyed map of objects (`rope_parameters: {"sliding_attention": {...}, "full_attention": {...}}`).
///
/// Returns `Ok(None)` when `rope_parameters` is absent, `null`, or a single flat parameter object.
/// When present, returns `Ok(Some(PerLayerRopeConfig { base, layers }))`.
///
/// # Errors
/// Returns [`Error::Config`] if the array length mismatches `num_hidden_layers`, a `layer_types`
/// entry is malformed, or any per-layer section has invalid `RoPE` parameters.
pub fn parse_hf_per_layer_rope(
    map: &Map<String, Value>,
    num_hidden_layers: usize,
    default_style: RopeStyle,
    max_position_embeddings: usize,
    default_theta: Option<f64>,
) -> Result<Option<PerLayerRopeConfig>, Error> {
    let top_theta = optional_f64(map, FIELD_ROPE_THETA)?.or(default_theta);
    let top_partial = optional_f64(map, FIELD_PARTIAL_ROTARY_FACTOR)?;
    let parse_entry = |section: &Map<String, Value>| -> Result<RopeSpec, Error> {
        let style = resolve_section_rope_style(section, default_style)?;
        let mut parsed = parse_hf_rope_section(section, style, max_position_embeddings, top_theta)?;
        if section.get(FIELD_PARTIAL_ROTARY_FACTOR).is_none()
            && let Some(p) = top_partial
        {
            if !(p > 0.0 && p <= FULL_ROTARY_FACTOR) {
                return Err(Error::Config(format!(
                    "{FIELD_PARTIAL_ROTARY_FACTOR} must be in (0, 1], got {p}"
                )));
            }
            parsed.partial_rotary_factor = p;
        }
        Ok(parsed)
    };

    match map.get(FIELD_ROPE_PARAMETERS) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            if arr.len() != num_hidden_layers {
                return Err(Error::Config(format!(
                    "'{FIELD_ROPE_PARAMETERS}' array length ({}) must equal num_hidden_layers ({num_hidden_layers})",
                    arr.len()
                )));
            }
            let mut per_layer = Vec::with_capacity(num_hidden_layers);
            let mut representative: Option<RopeSpec> = None;
            for (idx, item) in arr.iter().enumerate() {
                match item {
                    Value::Null => per_layer.push(None),
                    Value::Object(section) => {
                        let parsed = parse_entry(section)?;
                        if representative.is_none() {
                            representative = Some(parsed.clone());
                        }
                        per_layer.push(Some(parsed));
                    }
                    other => {
                        return Err(Error::Config(format!(
                            "'{FIELD_ROPE_PARAMETERS}[{idx}]' must be an object or null, got {other}"
                        )));
                    }
                }
            }
            let base = if let Some(rep) = representative {
                rep
            } else {
                let theta = top_theta.ok_or_else(|| {
                    Error::Config(format!(
                        "'{FIELD_ROPE_PARAMETERS}' array had all null entries and no '{FIELD_ROPE_THETA}'"
                    ))
                })?;
                RopeSpec {
                    theta,
                    style: default_style,
                    partial_rotary_factor: top_partial.unwrap_or(FULL_ROTARY_FACTOR),
                    scaling: RopeScaling::None,
                }
            };
            Ok(Some(PerLayerRopeConfig {
                base,
                layers: per_layer,
            }))
        }
        Some(Value::Object(obj)) => {
            let has_nested_objects = obj.values().any(Value::is_object);
            if !has_nested_objects {
                return Ok(None);
            }
            let mut by_type = std::collections::BTreeMap::new();
            for (k, v) in obj {
                if let Some(section) = v.as_object() {
                    by_type.insert(k.as_str(), parse_entry(section)?);
                }
            }
            let representative = by_type
                .get("full_attention")
                .or_else(|| by_type.get("sliding_attention"))
                .or_else(|| by_type.values().next())
                .cloned()
                .ok_or_else(|| {
                    Error::Config(format!(
                        "nested '{FIELD_ROPE_PARAMETERS}' object had no valid section"
                    ))
                })?;
            let per_layer = if let Some(raw_types) = map.get(FIELD_LAYER_TYPES)
                && !raw_types.is_null()
            {
                let Some(arr) = raw_types.as_array() else {
                    return Err(Error::Config(format!(
                        "'{FIELD_LAYER_TYPES}' must be an array, got {raw_types}"
                    )));
                };
                if arr.len() != num_hidden_layers {
                    return Err(Error::Config(format!(
                        "'{FIELD_LAYER_TYPES}' length ({}) must equal num_hidden_layers ({num_hidden_layers})",
                        arr.len()
                    )));
                }
                let mut resolved = Vec::with_capacity(num_hidden_layers);
                for entry in arr {
                    let Some(lt) = entry.as_str() else {
                        return Err(Error::Config(format!(
                            "'{FIELD_LAYER_TYPES}' entries must be strings, got {entry}"
                        )));
                    };
                    resolved.push(by_type.get(lt).cloned());
                }
                resolved
            } else {
                vec![Some(representative.clone()); num_hidden_layers]
            };
            Ok(Some(PerLayerRopeConfig {
                base: representative,
                layers: per_layer,
            }))
        }
        Some(other) => Err(Error::Config(format!(
            "'{FIELD_ROPE_PARAMETERS}' must be an object, array, or null, got {other}"
        ))),
    }
}

fn optional_object<'a>(
    map: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a Map<String, Value>>, Error> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(obj)) => Ok(Some(obj)),
        Some(other) => Err(Error::Config(format!(
            "'{key}' must be an object or null, got {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yarn_honors_explicit_mscale_when_mscale_all_dim_absent_or_zero() {
        let absent: Map<String, Value> = serde_json::from_str(
            r#"{"rope_type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096, "mscale": 0.707}"#,
        )
        .expect("parse yarn params");
        let RopeScaling::Yarn {
            attention_factor: af_absent,
            ..
        } = RopeScaling::from_hf_parameters(&absent, 163_840).expect("yarn absent")
        else {
            panic!("expected Yarn");
        };
        let expected = yarn_mscale(40.0, 0.707);
        assert!((af_absent - expected).abs() < 1e-12);

        let zero_all: Map<String, Value> = serde_json::from_str(
            r#"{"rope_type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096, "mscale": 0.707, "mscale_all_dim": 0.0}"#,
        )
        .expect("parse yarn zero mscale_all_dim");
        let RopeScaling::Yarn {
            attention_factor: af_zero,
            ..
        } = RopeScaling::from_hf_parameters(&zero_all, 163_840).expect("yarn zero")
        else {
            panic!("expected Yarn");
        };
        assert!((af_zero - expected).abs() < 1e-12);
    }
}
