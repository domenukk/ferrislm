//! Shared parsing and validation helpers for architecture adapters.

use flm_common::{ArchId, QuantScheme};
use serde_json::Value;

use crate::arch::registry::ArchError;

/// Parse a required `usize` field from a JSON map.
///
/// # Errors
/// Returns `ArchError::ParseError` if the field is missing or exceeds `usize` range.
pub fn get_usize(
    map: &serde_json::Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    let val = map
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| ArchError::ParseError {
            arch,
            err: format!("Missing required '{key}'"),
        })?;
    usize::try_from(val).map_err(|e| ArchError::ParseError {
        arch,
        err: format!("Field '{key}' exceeds usize: {e}"),
    })
}

/// Parse a required strictly-positive (`> 0`) `usize` field from a JSON map.
///
/// # Errors
/// Returns [`ArchError::ParseError`] if the field is missing, `0`, non-integer, or exceeds `usize`.
pub fn get_positive_usize(
    map: &serde_json::Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    let val = get_usize(map, key, arch)?;
    if val == 0 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("Field '{key}' must be > 0, got 0"),
        });
    }
    Ok(val)
}

/// Parse the first present strictly-positive (`> 0`) `usize` field among `keys`.
///
/// # Errors
/// Returns [`ArchError::ParseError`] if none of `keys` is present, or if the present value is `0` or invalid.
pub fn get_positive_usize_any(
    map: &serde_json::Map<String, Value>,
    keys: &[&str],
    arch: ArchId,
) -> Result<usize, ArchError> {
    for &key in keys {
        if let Some(raw) = map.get(key) {
            let Some(val_u64) = raw.as_u64() else {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be a non-negative integer, got {raw}"),
                });
            };
            let val = usize::try_from(val_u64).map_err(|e| ArchError::ParseError {
                arch,
                err: format!("Field '{key}' exceeds usize: {e}"),
            })?;
            if val == 0 {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be > 0, got 0"),
                });
            }
            return Ok(val);
        }
    }
    let primary = keys.first().copied().unwrap_or("unknown");
    Err(ArchError::ParseError {
        arch,
        err: format!("Missing required '{primary}'"),
    })
}

/// Parse and validate `(num_attention_heads, num_key_value_heads, head_dim)` without silent head guesses.
///
/// # Errors
/// Returns [`ArchError::ParseError`] if `num_attention_heads` is missing or `0`, if `num_key_value_heads`
/// does not divide `num_attention_heads`, or if `head_dim` cannot be derived cleanly.
pub fn parse_strict_gqa_head_geometry(
    map: &serde_json::Map<String, Value>,
    hidden_size: usize,
    arch: ArchId,
) -> Result<(usize, usize, usize), ArchError> {
    let num_attention_heads = get_positive_usize(map, "num_attention_heads", arch)?;
    let num_key_value_heads = if map.contains_key("num_key_value_heads") {
        let kv = get_positive_usize(map, "num_key_value_heads", arch)?;
        if !num_attention_heads.is_multiple_of(kv) {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "num_attention_heads ({num_attention_heads}) must be divisible by num_key_value_heads ({kv})"
                ),
            });
        }
        kv
    } else {
        num_attention_heads
    };
    let head_dim = if map.contains_key("head_dim") {
        get_positive_usize(map, "head_dim", arch)?
    } else {
        if hidden_size < num_attention_heads || !hidden_size.is_multiple_of(num_attention_heads) {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "hidden_size ({hidden_size}) must be a positive multiple of num_attention_heads ({num_attention_heads}) when 'head_dim' is omitted"
                ),
            });
        }
        compute_head_dim(hidden_size, num_attention_heads)
    };
    Ok((num_attention_heads, num_key_value_heads, head_dim))
}

/// Parse an optional `usize` field from a JSON map returning `Option<usize>`.
#[must_use]
pub fn parse_usize_opt(map: &serde_json::Map<String, Value>, key: &str) -> Option<usize> {
    if let Some(val) = map.get(key).and_then(Value::as_u64) {
        match usize::try_from(val) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::debug!("Failed to convert '{key}' value {val} to usize: {err}");
                None
            }
        }
    } else {
        None
    }
}

/// Parse an optional `usize` field from a JSON map with a fallback.
#[must_use]
pub fn get_usize_opt(map: &serde_json::Map<String, Value>, key: &str, default: usize) -> usize {
    match parse_usize_opt(map, key) {
        Some(v) => v,
        None => default,
    }
}

/// Parse an optional `f32` field from a JSON map with a fallback.
#[must_use]
pub fn get_f32_opt(map: &serde_json::Map<String, Value>, key: &str, default: f32) -> f32 {
    if let Some(v) = map.get(key).and_then(Value::as_f64) {
        flm_common::sampling::f64_to_f32_lossy(v, default)
    } else {
        default
    }
}

/// Parse an optional `f64` field from a JSON map with a fallback.
#[must_use]
pub fn get_f64_opt(map: &serde_json::Map<String, Value>, key: &str, default: f64) -> f64 {
    if let Some(v) = map.get(key).and_then(Value::as_f64) {
        v
    } else {
        default
    }
}

/// Parse an optional `bool` field from a JSON map with a fallback.
#[must_use]
pub fn get_bool_opt(map: &serde_json::Map<String, Value>, key: &str, default: bool) -> bool {
    if let Some(v) = map.get(key).and_then(Value::as_bool) {
        v
    } else {
        default
    }
}

/// Parse an optional strictly-positive (`> 0`) `usize` from the first matching key in `keys`.
///
/// # Errors
/// Returns [`ArchError::ParseError`] if a matching field is `0` or overflows `usize`.
pub fn parse_positive_usize_any(
    map: &serde_json::Map<String, Value>,
    keys: &[&str],
    arch: ArchId,
) -> Result<Option<usize>, ArchError> {
    for &key in keys {
        if let Some(raw) = map.get(key).and_then(Value::as_u64) {
            let val = usize::try_from(raw).map_err(|e| ArchError::ParseError {
                arch,
                err: format!("Field '{key}' exceeds usize: {e}"),
            })?;
            if val == 0 {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be > 0, got 0"),
                });
            }
            return Ok(Some(val));
        }
    }
    Ok(None)
}

/// Parse a required strictly-positive (`> 0`) `usize` field from `map`.
///
/// # Errors
/// Returns [`ArchError::ParseError`] if `key` is missing, `0`, or overflows `usize`.
pub fn require_positive_usize(
    map: &serde_json::Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    let val = get_usize(map, key, arch)?;
    if val == 0 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("Field '{key}' must be > 0, got 0"),
        });
    }
    Ok(val)
}

/// Parse a required strictly-positive (`> 0`) `usize` from the first matching key in `keys`.
///
/// # Errors
/// Returns [`ArchError::ParseError`] if none of `keys` is present or the value is `0` / overflows `usize`.
pub fn require_positive_usize_any(
    map: &serde_json::Map<String, Value>,
    keys: &[&str],
    arch: ArchId,
) -> Result<usize, ArchError> {
    parse_positive_usize_any(map, keys, arch)?.ok_or_else(|| ArchError::ParseError {
        arch,
        err: format!("Missing required field (expected one of {keys:?})"),
    })
}

/// Extract validated GQA head geometry `(num_attention_heads, num_key_value_heads, head_dim)`.
///
/// Fails loudly with [`ArchError::ParseError`] when `num_attention_heads` is missing or `0`,
/// `num_key_value_heads` does not divide `num_attention_heads`, or omitted `head_dim` does not
/// divide `hidden_size` evenly.
///
/// # Errors
/// Returns [`ArchError::ParseError`] on missing or inconsistent head dimensions.
pub fn extract_strict_gqa_heads(
    map: &serde_json::Map<String, Value>,
    hidden_size: usize,
    arch: ArchId,
) -> Result<(usize, usize, usize), ArchError> {
    let num_attention_heads = require_positive_usize(map, "num_attention_heads", arch)?;
    let num_key_value_heads = match parse_positive_usize_any(map, &["num_key_value_heads"], arch)? {
        Some(kv) => {
            if !num_attention_heads.is_multiple_of(kv) {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!(
                        "'num_attention_heads' ({num_attention_heads}) must be divisible by 'num_key_value_heads' ({kv})"
                    ),
                });
            }
            kv
        }
        None => num_attention_heads,
    };
    let head_dim = if let Some(hd) = parse_positive_usize_any(map, &["head_dim"], arch)? {
        hd
    } else {
        if hidden_size < num_attention_heads || !hidden_size.is_multiple_of(num_attention_heads) {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'hidden_size' ({hidden_size}) must be a positive multiple of 'num_attention_heads' ({num_attention_heads}) when 'head_dim' is omitted"
                ),
            });
        }
        hidden_size.div_euclid(num_attention_heads)
    };
    Ok((num_attention_heads, num_key_value_heads, head_dim))
}

/// Compute head dimension from hidden size and attention heads count.
#[must_use]
pub const fn compute_head_dim(hidden_size: usize, num_heads: usize) -> usize {
    let divisor = if num_heads == 0 { 1 } else { num_heads };
    hidden_size.div_euclid(divisor)
}

const KEY_QUANTIZATION: &str = "quantization";
const KEY_QUANTIZATION_CONFIG: &str = "quantization_config";
const KEY_TEXT_CONFIG: &str = "text_config";
const KEY_GROUP_SIZE: &str = "group_size";
const KEY_BITS: &str = "bits";
const KEY_MODE: &str = "mode";
const KEY_QUANT_METHOD: &str = "quant_method";
const KEY_DTYPE: &str = "dtype";
const KEY_TORCH_DTYPE: &str = "torch_dtype";
const DEFAULT_QUANT_GROUP_SIZE: usize = 64;
const DEFAULT_QUANT_BITS: usize = 4;
const OCTET_QUANT_BITS: usize = 8;

/// Extract quantization scheme from configuration JSON.
#[must_use]
pub fn extract_quant_scheme(config_json: &Value) -> QuantScheme {
    let text_cfg = config_json.get(KEY_TEXT_CONFIG);
    let quant_obj = config_json
        .get(KEY_QUANTIZATION)
        .or_else(|| config_json.get(KEY_QUANTIZATION_CONFIG))
        .or_else(|| text_cfg.and_then(|tc| tc.get(KEY_QUANTIZATION)))
        .or_else(|| text_cfg.and_then(|tc| tc.get(KEY_QUANTIZATION_CONFIG)))
        .and_then(Value::as_object);
    if let Some(q) = quant_obj {
        let group_size = get_usize_opt(q, KEY_GROUP_SIZE, DEFAULT_QUANT_GROUP_SIZE);
        let bits = get_usize_opt(q, KEY_BITS, DEFAULT_QUANT_BITS);
        let mode = q
            .get(KEY_MODE)
            .or_else(|| q.get(KEY_QUANT_METHOD))
            .and_then(Value::as_str);
        match mode {
            Some("plain") => QuantScheme::Plain {
                dtype: extract_plain_dtype(config_json),
            },
            Some("awq") => QuantScheme::Awq4 { group_size },
            Some("gptq") => QuantScheme::Gptq4 {
                group_size,
                act_order: false,
            },
            Some("affine8") => QuantScheme::Affine8Bit { group_size },
            Some("mxfp4") => QuantScheme::Mxfp4,
            Some("fp8_e4m3" | "fp8") => QuantScheme::Fp8E4m3 {
                block_size: group_size,
            },
            _ if bits == OCTET_QUANT_BITS => QuantScheme::Affine8Bit { group_size },
            _ => QuantScheme::Affine4Bit { group_size },
        }
    } else {
        QuantScheme::Plain {
            dtype: extract_plain_dtype(config_json),
        }
    }
}

fn extract_plain_dtype(config_json: &Value) -> flm_common::DType {
    let text_cfg = config_json.get(KEY_TEXT_CONFIG);
    let raw = config_json
        .get(KEY_DTYPE)
        .or_else(|| config_json.get(KEY_TORCH_DTYPE))
        .or_else(|| text_cfg.and_then(|tc| tc.get(KEY_DTYPE)))
        .or_else(|| text_cfg.and_then(|tc| tc.get(KEY_TORCH_DTYPE)))
        .and_then(Value::as_str);
    match raw {
        Some("float16" | "fp16" | "f16") => flm_common::DType::F16,
        Some("float32" | "fp32" | "f32") => flm_common::DType::F32,
        _ => flm_common::DType::BF16,
    }
}

/// Canonical Hugging Face JSON keys for maximum context / sequence length.
const MAX_POSITION_KEYS: [&str; 4] = [
    "max_position_embeddings",
    "max_seq_len",
    "seq_length",
    "n_positions",
];

/// Extract the model's maximum context length (`max_position_embeddings`) from `map`
/// (or fallback `top_map` for nested multimodal `text_config` blocks).
///
/// Fails loudly with `ArchError::ParseError` if missing or `0`.
///
/// # Errors
/// Returns `ArchError::ParseError` when no positive context length is declared.
pub fn extract_max_position_embeddings(
    map: &serde_json::Map<String, Value>,
    top_map: Option<&serde_json::Map<String, Value>>,
    arch: ArchId,
) -> Result<usize, ArchError> {
    for key in MAX_POSITION_KEYS {
        if let Some(val) = parse_usize_opt(map, key) {
            if val == 0 {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be > 0, got 0"),
                });
            }
            return Ok(val);
        }
    }
    if let Some(top) = top_map {
        for key in MAX_POSITION_KEYS {
            if let Some(val) = parse_usize_opt(top, key) {
                if val == 0 {
                    return Err(ArchError::ParseError {
                        arch,
                        err: format!("Field '{key}' must be > 0, got 0"),
                    });
                }
                return Ok(val);
            }
        }
    }
    Err(ArchError::ParseError {
        arch,
        err: "Missing required 'max_position_embeddings' in config.json".to_owned(),
    })
}

const KEY_LAYER_TYPES: &str = "layer_types";
const KEY_FULL_ATTN_IDXS: &str = "full_attn_idxs";
const KEY_FULL_ATTENTION: &str = "full_attention";
const KEY_CONVOLUTION: &str = "conv";
const KEY_SHORT_CONV: &str = "short_conv";
const KEY_LINEAR_ATTENTION: &str = "linear_attention";
const KEY_MAMBA: &str = "mamba";
const KEY_RECURRENT: &str = "recurrent";

/// Resolve whether hybrid layer `layer_idx` is explicitly configured as full attention
/// (`Some(true)`) or a recurrent/convolutional layer (`Some(false)`) via `layer_types` or
/// `full_attn_idxs` (`L190.C`).
///
/// Returns `None` when neither field specifies `layer_idx`, allowing callers to apply a
/// consistent periodic hybrid fallback.
#[must_use]
pub fn explicit_hybrid_layer_is_full_attention(
    map: &serde_json::Map<String, Value>,
    layer_idx: usize,
) -> Option<bool> {
    if let Some(layer_types) = map.get(KEY_LAYER_TYPES).and_then(Value::as_array)
        && let Some(kind) = layer_types.get(layer_idx).and_then(Value::as_str)
    {
        if kind == KEY_FULL_ATTENTION {
            return Some(true);
        }
        if kind == KEY_CONVOLUTION
            || kind == KEY_SHORT_CONV
            || kind == KEY_LINEAR_ATTENTION
            || kind == KEY_MAMBA
            || kind == KEY_RECURRENT
            || kind.contains(KEY_CONVOLUTION)
        {
            return Some(false);
        }
    }
    if let Some(full_idxs) = map.get(KEY_FULL_ATTN_IDXS).and_then(Value::as_array) {
        let target = match u64::try_from(layer_idx) {
            Ok(v) => v,
            Err(err) => {
                tracing::trace!(layer_idx, error = %err, "layer_idx exceeded u64");
                u64::MAX
            }
        };
        return Some(
            full_idxs
                .iter()
                .filter_map(Value::as_u64)
                .any(|i| i == target),
        );
    }
    None
}
