//! Raw unstructured `config.json` representation and universal configuration fields.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

// Universal field name constants to avoid inline string literals.
/// Field name for `model_type` in `config.json`.
pub const FIELD_MODEL_TYPE: &str = "model_type";
/// Field name for `architectures` list in `config.json`.
pub const FIELD_ARCHITECTURES: &str = "architectures";
/// Field name for `hidden_size` in `config.json`.
pub const FIELD_HIDDEN_SIZE: &str = "hidden_size";
/// Field name for `num_hidden_layers` in `config.json`.
pub const FIELD_NUM_HIDDEN_LAYERS: &str = "num_hidden_layers";
/// Field name for `vocab_size` in `config.json`.
pub const FIELD_VOCAB_SIZE: &str = "vocab_size";
/// Field name for `intermediate_size` in `config.json`.
pub const FIELD_INTERMEDIATE_SIZE: &str = "intermediate_size";
/// Field name for `num_attention_heads` in `config.json`.
pub const FIELD_NUM_ATTENTION_HEADS: &str = "num_attention_heads";
/// Field name for `num_key_value_heads` in `config.json`.
pub const FIELD_NUM_KEY_VALUE_HEADS: &str = "num_key_value_heads";
/// Field name for `head_dim` in `config.json`.
pub const FIELD_HEAD_DIM: &str = "head_dim";
/// Field name for `rms_norm_eps` in `config.json`.
pub const FIELD_RMS_NORM_EPS: &str = "rms_norm_eps";
/// Field name for `max_position_embeddings` in `config.json`.
pub const FIELD_MAX_POSITION_EMBEDDINGS: &str = "max_position_embeddings";
/// Field name for `tie_word_embeddings` in `config.json`.
pub const FIELD_TIE_WORD_EMBEDDINGS: &str = "tie_word_embeddings";
/// Field name for `hidden_act` in `config.json`.
pub const FIELD_HIDDEN_ACT: &str = "hidden_act";
/// Field name for nested `text_config` in multimodal `config.json`.
const FIELD_TEXT_CONFIG: &str = "text_config";

/// Raw parsed `config.json` containing the full JSON object map
/// plus the universal configuration fields common across transformer architectures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawConfig {
    /// Model type tag (e.g. `"bailing_moe_v3"`, `"llama"`, `"qwen2"`).
    pub model_type: Option<String>,

    /// Architecture class names (e.g. `["BailingMoeV3ForCausalLM"]`).
    pub architectures: Vec<String>,

    /// Hidden dimension size ($`d_{\text{model}}`$).
    pub hidden_size: usize,

    /// Total number of hidden transformer layers.
    pub num_hidden_layers: usize,

    /// Vocabulary size.
    pub vocab_size: usize,

    /// Intermediate MLP hidden size (if universally declared).
    pub intermediate_size: Option<usize>,

    /// Number of attention query heads.
    pub num_attention_heads: usize,

    /// Number of attention key/value heads (for GQA/MQA).
    pub num_key_value_heads: Option<usize>,

    /// Per-head dimension.
    pub head_dim: Option<usize>,

    /// Normalization epsilon.
    pub rms_norm_eps: Option<f64>,

    /// Maximum position context embeddings.
    pub max_position_embeddings: Option<usize>,

    /// Whether input embeddings and output `lm_head` weights are tied.
    pub tie_word_embeddings: bool,

    /// Activation function name (e.g. `"silu"`, `"gelu"`).
    pub hidden_act: Option<String>,

    /// The underlying raw key-value map for architecture-specific extraction.
    pub raw: serde_json::Map<String, serde_json::Value>,
}

// Error message constants to avoid inline string literals.
const ERR_ROOT_OBJECT: &str = "config.json root must be a JSON object";
const ERR_MISSING_FIELD: &str = "missing or invalid field in config.json: ";
const ERR_FIELD_OVERFLOW: &str = "field value does not fit in usize: ";

impl RawConfig {
    /// Parse a `RawConfig` from a JSON string slice.
    ///
    /// # Errors
    /// Returns `Error::Json` if parsing fails, or `Error::Config` if required universal fields are missing.
    pub fn from_json(json: &str) -> Result<Self> {
        Self::from_slice(json.as_bytes())
    }

    /// Parse a `RawConfig` from raw JSON bytes.
    ///
    /// # Errors
    /// Returns `Error::Json` if parsing fails, or `Error::Config` if required universal fields are missing.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let value: serde_json::Value = serde_json::from_slice(bytes)?;
        let serde_json::Value::Object(map) = value else {
            return Err(Error::Config(ERR_ROOT_OBJECT.to_owned()));
        };
        Self::from_map(map)
    }

    /// Parse a `RawConfig` from a file path.
    ///
    /// # Errors
    /// Returns `Error::Io` on read failure, `Error::Json` on parse failure, or `Error::Config` on invalid schema.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_slice(content.as_bytes())
    }

    /// Construct `RawConfig` by extracting universal fields from a `serde_json::Map`.
    ///
    /// # Errors
    /// Returns `Error::Config` if universal fields cannot be parsed.
    pub fn from_map(mut map: serde_json::Map<String, serde_json::Value>) -> Result<Self> {
        if let Some(text_cfg) = map
            .get(FIELD_TEXT_CONFIG)
            .and_then(serde_json::Value::as_object)
            .cloned()
        {
            for (k, v) in text_cfg {
                let needs_insert = match map.get(&k) {
                    None => true,
                    Some(existing) => existing.is_null(),
                };
                if needs_insert {
                    map.insert(k, v);
                }
            }
        }

        let model_type = Self::extract_optional_str(&map, FIELD_MODEL_TYPE);
        let architectures = Self::extract_architectures(&map);
        let hidden_size = Self::extract_required_usize(&map, FIELD_HIDDEN_SIZE)?;
        let num_hidden_layers = Self::extract_required_usize(&map, FIELD_NUM_HIDDEN_LAYERS)?;
        let vocab_size = Self::extract_required_usize(&map, FIELD_VOCAB_SIZE)?;
        let num_attention_heads = Self::extract_required_usize(&map, FIELD_NUM_ATTENTION_HEADS)?;

        let intermediate_size = Self::extract_optional_usize(&map, FIELD_INTERMEDIATE_SIZE);
        let num_key_value_heads = Self::extract_optional_usize(&map, FIELD_NUM_KEY_VALUE_HEADS);
        let head_dim = Self::extract_optional_usize(&map, FIELD_HEAD_DIM);
        let max_position_embeddings =
            Self::extract_optional_usize(&map, FIELD_MAX_POSITION_EMBEDDINGS);

        let rms_norm_eps = Self::extract_optional_f64(&map, FIELD_RMS_NORM_EPS);
        let tie_word_embeddings = matches!(
            Self::extract_optional_bool(&map, FIELD_TIE_WORD_EMBEDDINGS),
            Some(true)
        );
        let hidden_act = Self::extract_optional_str(&map, FIELD_HIDDEN_ACT);

        Ok(Self {
            model_type,
            architectures,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            max_position_embeddings,
            tie_word_embeddings,
            hidden_act,
            raw: map,
        })
    }

    fn lookup_field<'a>(
        map: &'a serde_json::Map<String, serde_json::Value>,
        field: &str,
    ) -> Option<&'a serde_json::Value> {
        map.get(field).filter(|v| !v.is_null()).or_else(|| {
            map.get(FIELD_TEXT_CONFIG)
                .and_then(serde_json::Value::as_object)
                .and_then(|tc| tc.get(field))
                .filter(|v| !v.is_null())
        })
    }

    fn extract_architectures(map: &serde_json::Map<String, serde_json::Value>) -> Vec<String> {
        let Some(arr) =
            Self::lookup_field(map, FIELD_ARCHITECTURES).and_then(serde_json::Value::as_array)
        else {
            return Vec::new();
        };
        arr.iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_owned)
            .collect()
    }

    fn extract_required_usize(
        map: &serde_json::Map<String, serde_json::Value>,
        field: &'static str,
    ) -> Result<usize> {
        let val = Self::lookup_field(map, field)
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| {
                let mut msg = String::from(ERR_MISSING_FIELD);
                msg.push_str(field);
                Error::Config(msg)
            })?;
        usize::try_from(val).map_err(|err| {
            let mut msg = String::from(ERR_FIELD_OVERFLOW);
            msg.push_str(field);
            msg.push_str(": ");
            msg.push_str(&err.to_string());
            Error::Config(msg)
        })
    }

    fn extract_optional_usize(
        map: &serde_json::Map<String, serde_json::Value>,
        field: &str,
    ) -> Option<usize> {
        let val = Self::lookup_field(map, field).and_then(serde_json::Value::as_u64)?;
        match usize::try_from(val) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::warn!("Field '{field}' with value {val} overflows usize: {err}");
                None
            }
        }
    }

    fn extract_optional_f64(
        map: &serde_json::Map<String, serde_json::Value>,
        field: &str,
    ) -> Option<f64> {
        Self::lookup_field(map, field).and_then(serde_json::Value::as_f64)
    }

    fn extract_optional_bool(
        map: &serde_json::Map<String, serde_json::Value>,
        field: &str,
    ) -> Option<bool> {
        Self::lookup_field(map, field).and_then(serde_json::Value::as_bool)
    }

    fn extract_optional_str(
        map: &serde_json::Map<String, serde_json::Value>,
        field: &str,
    ) -> Option<String> {
        Self::lookup_field(map, field)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
    }

    /// Access a raw JSON value by key from the underlying map.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.raw.get(key)
    }

    /// Read a `u64` value by key.
    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.raw.get(key).and_then(serde_json::Value::as_u64)
    }

    /// Read a `usize` value by key.
    #[must_use]
    pub fn get_usize(&self, key: &str) -> Option<usize> {
        let val = self.get_u64(key)?;
        match usize::try_from(val) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::warn!("Key '{key}' with value {val} overflows usize: {err}");
                None
            }
        }
    }

    /// Read an `f64` value by key.
    #[must_use]
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.raw.get(key).and_then(serde_json::Value::as_f64)
    }

    /// Read a `&str` value by key.
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.raw.get(key).and_then(serde_json::Value::as_str)
    }

    /// Read a `bool` value by key.
    #[must_use]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.raw.get(key).and_then(serde_json::Value::as_bool)
    }

    /// Reference to the underlying JSON object map.
    #[must_use]
    pub const fn raw_map(&self) -> &serde_json::Map<String, serde_json::Value> {
        &self.raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_raw_config_from_json_parses_nested_text_config() -> Result<()> {
        let json = r#"{
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "vocab_size": 248320,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "hidden_act": "silu",
                "moe_intermediate_size": 512,
                "model_type": "qwen3_5_moe_text"
            },
            "vision_config": {
                "hidden_size": 1152,
                "depth": 27
            }
        }"#;
        let cfg = RawConfig::from_json(json)?;
        assert_eq!(cfg.model_type.as_deref(), Some("qwen3_5_moe"));
        assert_eq!(
            cfg.architectures,
            vec!["Qwen3_5MoeForConditionalGeneration".to_owned()]
        );
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, Some(2));
        assert_eq!(cfg.head_dim, Some(256));
        assert_eq!(cfg.max_position_embeddings, Some(262_144));
        assert_eq!(cfg.hidden_act.as_deref(), Some("silu"));
        assert!(!cfg.tie_word_embeddings);
        assert_eq!(cfg.get_usize("moe_intermediate_size"), Some(512));
        Ok(())
    }
}
