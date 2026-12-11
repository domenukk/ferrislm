//! Strict fail-loud JSON and `GGUF` metadata parsing helpers for looped architecture configs.

use std::collections::{BTreeMap, BTreeSet};

use flm_common::{ArchId, sampling::f64_to_f32_lossy};
use flm_safetensors::GgufMetadataValue;
use serde_json::{Map, Value};

use super::constants::{
    GGUF_KEY_GENERAL_VOCAB_SIZE, GGUF_KEY_TOKENIZER_TOKENS, GGUF_KEY_VOCAB_SIZE, KEY_HIDDEN_SIZE,
    KEY_LOCAL_LAYER_IDS, KEY_MAX_POSITION_EMBEDDINGS, KEY_MODEL_MAX_LENGTH, ZERO_F32, ZERO_F64,
    ZERO_USIZE,
};
use crate::arch::registry::ArchError;

pub(super) fn reject_unknown_keys(
    map: &Map<String, Value>,
    allowed: &[&str],
    arch: ArchId,
) -> Result<(), ArchError> {
    for (key, val) in map {
        if !allowed.contains(&key.as_str()) {
            return Err(ArchError::UnsupportedFeature {
                arch,
                feature: key.clone(),
                value: val.to_string(),
            });
        }
    }
    Ok(())
}

pub(super) fn validate_optional_subobject(
    map: &Map<String, Value>,
    key: &str,
    allowed: &[&str],
    arch: ArchId,
) -> Result<(), ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Object(sub)) => reject_unknown_keys(sub, allowed, arch),
        Some(other) => Err(ArchError::UnsupportedFeature {
            arch,
            feature: key.to_owned(),
            value: other.to_string(),
        }),
    }
}

pub(super) fn require_usize_strict(
    map: &Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    let raw = map.get(key).ok_or_else(|| ArchError::ParseError {
        arch,
        err: format!("Missing required '{key}'"),
    })?;
    let val_u64 = raw.as_u64().ok_or_else(|| ArchError::ParseError {
        arch,
        err: format!("Field '{key}' must be a non-negative integer, got {raw}"),
    })?;
    usize::try_from(val_u64).map_err(|err| ArchError::ParseError {
        arch,
        err: format!("Field '{key}' exceeds usize: {err}"),
    })
}

pub(super) fn require_positive_usize_strict(
    map: &Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    let val = require_usize_strict(map, key, arch)?;
    if val == ZERO_USIZE {
        return Err(ArchError::ParseError {
            arch,
            err: format!("Field '{key}' must be > 0, got 0"),
        });
    }
    Ok(val)
}

pub(super) fn require_positive_usize_with_fallback(
    primary: &Map<String, Value>,
    fallback: &Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    if primary.contains_key(key) {
        require_positive_usize_strict(primary, key, arch)
    } else {
        require_positive_usize_strict(fallback, key, arch)
    }
}

pub(super) fn optional_usize_strict(
    map: &Map<String, Value>,
    key: &str,
    default: usize,
    arch: ArchId,
) -> Result<usize, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(_) => require_usize_strict(map, key, arch),
    }
}

pub(super) fn optional_positive_usize_strict(
    map: &Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<Option<usize>, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(_) => Ok(Some(require_positive_usize_strict(map, key, arch)?)),
    }
}

pub(super) fn optional_bool_strict(
    map: &Map<String, Value>,
    key: &str,
    default: bool,
    arch: ArchId,
) -> Result<bool, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(ArchError::ParseError {
            arch,
            err: format!("Field '{key}' must be a boolean, got {other}"),
        }),
    }
}

pub(super) fn optional_bool_with_fallback(
    primary: &Map<String, Value>,
    fallback: &Map<String, Value>,
    key: &str,
    default: bool,
    arch: ArchId,
) -> Result<bool, ArchError> {
    if primary.contains_key(key) {
        optional_bool_strict(primary, key, default, arch)
    } else {
        optional_bool_strict(fallback, key, default, arch)
    }
}

pub(super) fn optional_positive_f64_strict(
    map: &Map<String, Value>,
    key: &str,
    default: f64,
    arch: ArchId,
) -> Result<f64, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(raw) => {
            let v = raw.as_f64().ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!("Field '{key}' must be a finite positive number, got {raw}"),
            })?;
            if !v.is_finite() || v <= ZERO_F64 {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be finite and > 0, got {v}"),
                });
            }
            Ok(v)
        }
    }
}

pub(super) fn optional_positive_f32_opt(
    map: &Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<Option<f32>, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let v = raw.as_f64().ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!("Field '{key}' must be a finite positive number, got {raw}"),
            })?;
            if !v.is_finite() || v <= ZERO_F64 {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be finite and > 0, got {v}"),
                });
            }
            let converted = f64_to_f32_lossy(v, ZERO_F32);
            if !converted.is_finite() || converted <= ZERO_F32 {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' out of positive f32 range: {v}"),
                });
            }
            Ok(Some(converted))
        }
    }
}

pub(super) fn optional_positive_f32_default(
    map: &Map<String, Value>,
    key: &str,
    default: f32,
    arch: ArchId,
) -> Result<f32, ArchError> {
    match optional_positive_f32_opt(map, key, arch)? {
        Some(v) => Ok(v),
        None => Ok(default),
    }
}

pub(super) fn optional_non_negative_f32_strict(
    map: &Map<String, Value>,
    key: &str,
    default: f32,
    arch: ArchId,
) -> Result<f32, ArchError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(raw) => {
            let v = raw.as_f64().ok_or_else(|| ArchError::ParseError {
                arch,
                err: format!("Field '{key}' must be a finite non-negative number, got {raw}"),
            })?;
            if !v.is_finite() || v < ZERO_F64 {
                return Err(ArchError::ParseError {
                    arch,
                    err: format!("Field '{key}' must be finite and >= 0, got {v}"),
                });
            }
            Ok(f64_to_f32_lossy(v, default))
        }
    }
}

pub(super) fn parse_inkling_max_pos(
    text: &Map<String, Value>,
    top: &Map<String, Value>,
    arch: ArchId,
) -> Result<usize, ArchError> {
    for (source, key) in [
        (text, KEY_MODEL_MAX_LENGTH),
        (text, KEY_MAX_POSITION_EMBEDDINGS),
        (top, KEY_MODEL_MAX_LENGTH),
        (top, KEY_MAX_POSITION_EMBEDDINGS),
    ] {
        if let Some(val) = optional_positive_usize_strict(source, key, arch)? {
            return Ok(val);
        }
    }
    Err(ArchError::ParseError {
        arch,
        err: format!(
            "Missing required '{KEY_MODEL_MAX_LENGTH}' or '{KEY_MAX_POSITION_EMBEDDINGS}'"
        ),
    })
}

pub(super) fn parse_head_triple(
    map: &Map<String, Value>,
    q_key: &str,
    kv_key: &str,
    dim_key: &str,
    hidden_size: usize,
    arch: ArchId,
) -> Result<(usize, usize, usize), ArchError> {
    let q_heads = require_positive_usize_strict(map, q_key, arch)?;
    let kv_heads = match optional_positive_usize_strict(map, kv_key, arch)? {
        Some(kv) => kv,
        None => q_heads,
    };
    if !q_heads.is_multiple_of(kv_heads) {
        return Err(ArchError::ParseError {
            arch,
            err: format!("'{q_key}' ({q_heads}) must be divisible by '{kv_key}' ({kv_heads})"),
        });
    }
    let head_dim = if let Some(hd) = optional_positive_usize_strict(map, dim_key, arch)? {
        hd
    } else {
        if !hidden_size.is_multiple_of(q_heads) {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{KEY_HIDDEN_SIZE}' ({hidden_size}) not divisible by '{q_key}' ({q_heads})"
                ),
            });
        }
        hidden_size.div_euclid(q_heads)
    };
    Ok((q_heads, kv_heads, head_dim))
}

pub(super) fn parse_local_layer_ids(
    map: &Map<String, Value>,
    num_physical_layers: usize,
    arch: ArchId,
) -> Result<Vec<usize>, ArchError> {
    let Some(raw) = map.get(KEY_LOCAL_LAYER_IDS) else {
        return Ok(Vec::new());
    };
    if raw.is_null() {
        return Ok(Vec::new());
    }
    let arr = raw.as_array().ok_or_else(|| ArchError::ParseError {
        arch,
        err: format!("'{KEY_LOCAL_LAYER_IDS}' must be an array, got {raw}"),
    })?;
    let mut seen = BTreeSet::new();
    for item in arr {
        let idx_u64 = item.as_u64().ok_or_else(|| ArchError::ParseError {
            arch,
            err: format!(
                "'{KEY_LOCAL_LAYER_IDS}' entries must be non-negative integers, got {item}"
            ),
        })?;
        let idx = usize::try_from(idx_u64).map_err(|err| ArchError::ParseError {
            arch,
            err: format!("'{KEY_LOCAL_LAYER_IDS}' entry exceeds usize: {err}"),
        })?;
        if idx >= num_physical_layers {
            return Err(ArchError::ParseError {
                arch,
                err: format!(
                    "'{KEY_LOCAL_LAYER_IDS}' contains out-of-range layer {idx} (>= {num_physical_layers})"
                ),
            });
        }
        if !seen.insert(idx) {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{KEY_LOCAL_LAYER_IDS}' contains duplicate layer {idx}"),
            });
        }
    }
    Ok(seen.into_iter().collect())
}

pub(super) fn parse_positive_usize_vec_opt(
    map: &Map<String, Value>,
    key: &str,
    arch: ArchId,
) -> Result<Vec<usize>, ArchError> {
    let Some(raw) = map.get(key) else {
        return Ok(Vec::new());
    };
    let arr = raw.as_array().ok_or_else(|| ArchError::ParseError {
        arch,
        err: format!("'{key}' must be an array of positive integers, got {raw}"),
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v_u64 = item.as_u64().ok_or_else(|| ArchError::ParseError {
            arch,
            err: format!("'{key}' entry must be a positive integer, got {item}"),
        })?;
        let v = usize::try_from(v_u64).map_err(|err| ArchError::ParseError {
            arch,
            err: format!("'{key}' entry exceeds usize: {err}"),
        })?;
        if v == ZERO_USIZE {
            return Err(ArchError::ParseError {
                arch,
                err: format!("'{key}' entries must be > 0, got 0"),
            });
        }
        out.push(v);
    }
    Ok(out)
}

fn gguf_value_to_usize(
    val: &GgufMetadataValue,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    let raw_u64 = match *val {
        GgufMetadataValue::U8(v) => u64::from(v),
        GgufMetadataValue::U16(v) => u64::from(v),
        GgufMetadataValue::U32(v) => u64::from(v),
        GgufMetadataValue::U64(v) => v,
        GgufMetadataValue::I32(v) if v >= 0 => {
            u64::try_from(v).map_err(|err| ArchError::ParseError {
                arch,
                err: format!("GGUF key '{key}': {err}"),
            })?
        }
        GgufMetadataValue::I64(v) if v >= 0 => {
            u64::try_from(v).map_err(|err| ArchError::ParseError {
                arch,
                err: format!("GGUF key '{key}': {err}"),
            })?
        }
        _ => {
            return Err(ArchError::ParseError {
                arch,
                err: format!("GGUF key '{key}' expected non-negative integer, got {val:?}"),
            });
        }
    };
    usize::try_from(raw_u64).map_err(|err| ArchError::ParseError {
        arch,
        err: format!("GGUF key '{key}' exceeds usize: {err}"),
    })
}

pub(super) fn gguf_required_usize(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    let val = metadata.get(key).ok_or_else(|| ArchError::ParseError {
        arch,
        err: format!("Missing required GGUF key '{key}'"),
    })?;
    gguf_value_to_usize(val, key, arch)
}

pub(super) fn gguf_required_positive_usize(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    arch: ArchId,
) -> Result<usize, ArchError> {
    let val = gguf_required_usize(metadata, key, arch)?;
    if val == ZERO_USIZE {
        return Err(ArchError::ParseError {
            arch,
            err: format!("GGUF key '{key}' must be > 0, got 0"),
        });
    }
    Ok(val)
}

pub(super) fn gguf_optional_usize(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    arch: ArchId,
) -> Result<Option<usize>, ArchError> {
    match metadata.get(key) {
        None => Ok(None),
        Some(val) => Ok(Some(gguf_value_to_usize(val, key, arch)?)),
    }
}

pub(super) fn gguf_optional_positive_usize_opt(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    arch: ArchId,
) -> Result<Option<usize>, ArchError> {
    match gguf_optional_usize(metadata, key, arch)? {
        None => Ok(None),
        Some(ZERO_USIZE) => Err(ArchError::ParseError {
            arch,
            err: format!("GGUF key '{key}' must be > 0, got 0"),
        }),
        Some(v) => Ok(Some(v)),
    }
}

pub(super) fn gguf_optional_bool(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    default: bool,
    arch: ArchId,
) -> Result<bool, ArchError> {
    match metadata.get(key) {
        None => Ok(default),
        Some(GgufMetadataValue::Bool(flag)) => Ok(*flag),
        Some(other) => Err(ArchError::ParseError {
            arch,
            err: format!("GGUF key '{key}' expected Bool, got {other:?}"),
        }),
    }
}

fn gguf_value_to_f64(val: &GgufMetadataValue, key: &str, arch: ArchId) -> Result<f64, ArchError> {
    let raw = match *val {
        GgufMetadataValue::F32(v) => f64::from(v),
        GgufMetadataValue::F64(v) => v,
        GgufMetadataValue::U32(v) => f64::from(v),
        GgufMetadataValue::I32(v) => f64::from(v),
        _ => {
            return Err(ArchError::ParseError {
                arch,
                err: format!("GGUF key '{key}' expected numeric value, got {val:?}"),
            });
        }
    };
    if !raw.is_finite() {
        return Err(ArchError::ParseError {
            arch,
            err: format!("GGUF key '{key}' must be finite, got {raw}"),
        });
    }
    Ok(raw)
}

pub(super) fn gguf_optional_positive_f64(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    default: f64,
    arch: ArchId,
) -> Result<f64, ArchError> {
    let Some(val) = metadata.get(key) else {
        return Ok(default);
    };
    let parsed = gguf_value_to_f64(val, key, arch)?;
    if parsed <= ZERO_F64 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("GGUF key '{key}' must be > 0, got {parsed}"),
        });
    }
    Ok(parsed)
}

pub(super) fn gguf_optional_positive_f32_opt(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    arch: ArchId,
) -> Result<Option<f32>, ArchError> {
    let Some(val) = metadata.get(key) else {
        return Ok(None);
    };
    let parsed = gguf_value_to_f64(val, key, arch)?;
    if parsed <= ZERO_F64 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("GGUF key '{key}' must be > 0, got {parsed}"),
        });
    }
    let converted = f64_to_f32_lossy(parsed, ZERO_F32);
    if !converted.is_finite() || converted <= ZERO_F32 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("GGUF key '{key}' out of positive f32 range: {parsed}"),
        });
    }
    Ok(Some(converted))
}

pub(super) fn gguf_optional_positive_f32(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    default: f32,
    arch: ArchId,
) -> Result<f32, ArchError> {
    match gguf_optional_positive_f32_opt(metadata, key, arch)? {
        Some(v) => Ok(v),
        None => Ok(default),
    }
}

pub(super) fn gguf_optional_non_negative_f32(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    key: &str,
    default: f32,
    arch: ArchId,
) -> Result<f32, ArchError> {
    let Some(val) = metadata.get(key) else {
        return Ok(default);
    };
    let parsed = gguf_value_to_f64(val, key, arch)?;
    if parsed < ZERO_F64 {
        return Err(ArchError::ParseError {
            arch,
            err: format!("GGUF key '{key}' must be >= 0, got {parsed}"),
        });
    }
    Ok(f64_to_f32_lossy(parsed, default))
}

pub(super) fn resolve_gguf_vocab_size(
    metadata: &BTreeMap<String, GgufMetadataValue>,
    arch: ArchId,
) -> Result<usize, ArchError> {
    if let Some(v) = gguf_optional_positive_usize_opt(metadata, GGUF_KEY_VOCAB_SIZE, arch)? {
        return Ok(v);
    }
    if let Some(v) = gguf_optional_positive_usize_opt(metadata, GGUF_KEY_GENERAL_VOCAB_SIZE, arch)?
    {
        return Ok(v);
    }
    if let Some(GgufMetadataValue::StringArray(tokens)) = metadata.get(GGUF_KEY_TOKENIZER_TOKENS)
        && !tokens.is_empty()
    {
        return Ok(tokens.len());
    }
    Err(ArchError::ParseError {
        arch,
        err: format!(
            "Missing required vocab size ('{GGUF_KEY_VOCAB_SIZE}', '{GGUF_KEY_GENERAL_VOCAB_SIZE}', or non-empty '{GGUF_KEY_TOKENIZER_TOKENS}')"
        ),
    })
}
