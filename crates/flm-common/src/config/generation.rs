//! Generation configuration structures.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Default sampling temperature.
pub const DEFAULT_TEMPERATURE: f64 = 1.0;

/// Default nucleus sampling probability threshold.
pub const DEFAULT_TOP_P: f64 = 0.95;

/// Default top-K sampling cutoff.
pub const DEFAULT_TOP_K: usize = 20;

/// Specification of end-of-sequence token IDs in `generation_config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenConfig {
    /// Single token ID.
    Single(u32),
    /// Multiple token IDs.
    Multiple(Vec<u32>),
}

impl EosTokenConfig {
    /// Flatten into a vector of token IDs.
    #[must_use]
    pub fn to_vec(&self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

/// Generation parameters loaded from `generation_config.json` or CLI flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationConfig {
    /// Sampling temperature (higher = more random).
    pub temperature: f64,

    /// Nucleus sampling probability threshold.
    pub top_p: f64,

    /// Top-K sampling cutoff.
    pub top_k: usize,

    /// Repetition penalty factor (1.0 = disabled).
    pub repetition_penalty: Option<f64>,

    /// Maximum number of new tokens to generate.
    pub max_new_tokens: Option<usize>,

    /// End-of-sequence token ID(s) loaded from `generation_config.json`.
    #[serde(rename = "eos_token_id")]
    pub eos_token_id: Option<EosTokenConfig>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            repetition_penalty: None,
            max_new_tokens: None,
            eos_token_id: None,
        }
    }
}

impl GenerationConfig {
    /// Load generation config from a JSON string.
    ///
    /// # Errors
    /// Returns `Error::Json` if the string cannot be deserialized.
    pub fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(Error::Json)
    }

    /// Load generation config from a JSON file.
    ///
    /// # Errors
    /// Returns `Error::Io` on read failure or `Error::Json` on parse failure.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_json_str(&content)
    }

    /// Return all configured EOS token IDs as a `Vec<u32>`.
    #[must_use]
    pub fn eos_token_ids(&self) -> Vec<u32> {
        self.eos_token_id
            .as_ref()
            .map_or_else(Vec::new, EosTokenConfig::to_vec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generation_config_default() {
        let cfg = GenerationConfig::default();
        assert!((cfg.temperature - DEFAULT_TEMPERATURE).abs() < f64::EPSILON);
        assert!((cfg.top_p - DEFAULT_TOP_P).abs() < f64::EPSILON);
        assert_eq!(cfg.top_k, DEFAULT_TOP_K);
        assert_eq!(cfg.eos_token_ids().len(), 0);
    }

    #[test]
    fn test_generation_config_defaults_on_empty_json() {
        let json = "{}";
        let cfg = GenerationConfig::from_json_str(json).expect("valid empty json");
        assert!((cfg.temperature - DEFAULT_TEMPERATURE).abs() < f64::EPSILON);
        assert!((cfg.top_p - DEFAULT_TOP_P).abs() < f64::EPSILON);
        assert_eq!(cfg.top_k, DEFAULT_TOP_K);
        assert!(cfg.repetition_penalty.is_none());
        assert!(cfg.max_new_tokens.is_none());
        assert_eq!(cfg.eos_token_ids().len(), 0);
    }

    #[test]
    fn test_generation_config_parse() {
        let json = r#"{"temperature": 0.7, "top_p": 0.9, "top_k": 50}"#;
        let cfg = GenerationConfig::from_json_str(json).expect("valid json");
        assert!((cfg.temperature - 0.7).abs() < 1e-6);
        assert!((cfg.top_p - 0.9).abs() < 1e-6);
        assert_eq!(cfg.top_k, 50);
        assert_eq!(cfg.eos_token_ids().len(), 0);
    }

    #[test]
    fn test_generation_config_parse_single_eos() {
        let json = r#"{"temperature": 1.0, "eos_token_id": 248046}"#;
        let cfg = GenerationConfig::from_json_str(json).expect("valid json with single eos");
        assert_eq!(cfg.eos_token_ids(), vec![248_046]);
    }

    #[test]
    fn test_generation_config_parse_multiple_eos() {
        let json = r#"{"temperature": 1.0, "eos_token_id": [248046, 248044]}"#;
        let cfg = GenerationConfig::from_json_str(json).expect("valid json with multiple eos");
        assert_eq!(cfg.eos_token_ids(), vec![248_046, 248_044]);
    }
}
