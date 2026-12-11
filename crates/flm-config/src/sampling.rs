//! `[sampling]` — the user's default generation parameters.
//!
//! Temperature, nucleus threshold and the output token cap are first-class settings so they
//! participate in precedence, provenance and the `ConfigPatch` surface. Floats are wrapped in
//! [`crate::sampling::FiniteF64`] so the config tree keeps its `Eq` guarantee (NaN can never be stored).

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// Dotted key of the temperature setting, used in provenance and error messages.
pub const SAMPLING_TEMPERATURE_KEY: &str = "sampling.temperature";
/// Dotted key of the nucleus threshold, used in provenance and error messages.
pub const SAMPLING_TOP_P_KEY: &str = "sampling.top_p";
/// Dotted key of the top-k candidate cutoff, used in provenance and error messages.
pub const SAMPLING_TOP_K_KEY: &str = "sampling.top_k";
/// Dotted key of the output token cap, used in provenance and error messages.
pub const SAMPLING_MAX_OUTPUT_TOKENS_KEY: &str = "sampling.max_output_tokens";
/// Dotted key prefix of per-model sampling overrides (`[sampling.per_model."<model_id>"]`).
pub const SAMPLING_PER_MODEL_KEY: &str = "sampling.per_model";

const FIELD_TEMPERATURE: &str = "temperature";
const FIELD_TOP_P: &str = "top_p";
const FIELD_TOP_K: &str = "top_k";
const FIELD_MAX_OUTPUT_TOKENS: &str = "max_output_tokens";
const FIELD_SEED: &str = "seed";
const MODEL_NAMESPACE_SEPARATOR: char = '/';

/// Default sampling temperature.
pub const DEFAULT_TEMPERATURE: f64 = 0.7;
/// Lowest accepted temperature (greedy decoding).
pub const MIN_TEMPERATURE: f64 = 0.0;
/// Highest accepted temperature.
pub const MAX_TEMPERATURE: f64 = 2.0;
/// Default nucleus sampling threshold.
pub const DEFAULT_TOP_P: f64 = 0.9;
/// Lowest accepted nucleus threshold (exclusive: `0.0` would select no token).
pub const MIN_TOP_P_EXCLUSIVE: f64 = 0.0;
/// Highest accepted nucleus threshold.
pub const MAX_TOP_P: f64 = 1.0;
/// Default cap on generated tokens per turn.
pub const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 4096;
/// Smallest useful output token cap.
pub const MIN_MAX_OUTPUT_TOKENS: u32 = 1;
/// Largest accepted output token cap.
pub const MAX_MAX_OUTPUT_TOKENS: u32 = 1_048_576;
/// Dotted key of the seed, used in provenance and error messages.
pub const SAMPLING_SEED_KEY: &str = "sampling.seed";
/// Dotted key of the reasoning budget setting, used in provenance and error messages (`L140.C.3`).
pub const SAMPLING_REASONING_BUDGET_KEY: &str = "sampling.reasoning_budget";
/// Largest seed representable as a TOML integer (`i64::MAX`).
pub const MAX_SEED: u64 = i64::MAX.unsigned_abs();

/// A finite `f64` with bitwise equality, storable inside the `Eq` configuration tree.
///
/// Negative zero is normalised to positive zero on construction so equal numbers compare equal.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct FiniteF64(f64);

impl FiniteF64 {
    /// Wraps `value`, rejecting NaN and infinities.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] when `value` is not finite.
    pub fn new(value: f64) -> Result<Self, ConfigError> {
        if !value.is_finite() {
            return Err(ConfigError::InvalidValue {
                key: "sampling".to_owned(),
                value: value.to_string(),
                expected: "a finite number".to_owned(),
            });
        }
        // `+ 0.0` maps `-0.0` to `0.0` and leaves every other finite value untouched.
        Ok(Self(value + 0.0))
    }

    /// The wrapped number.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// Returns the wrapped number converted to `f32`.
    #[must_use]
    pub fn as_f32(self) -> f32 {
        let mag = std::time::Duration::try_from_secs_f64(self.0.abs())
            .map_or(0.0_f32, |d| d.as_secs_f32());
        if self.0.is_sign_negative() { -mag } else { mag }
    }
}

impl PartialEq for FiniteF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for FiniteF64 {}

impl fmt::Display for FiniteF64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl TryFrom<f64> for FiniteF64 {
    type Error = ConfigError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<FiniteF64> for f64 {
    fn from(value: FiniteF64) -> Self {
        value.0
    }
}

/// Per-model sampling parameter overrides under `[sampling.per_model."<model_id>"]`.
///
/// Every field is optional; present fields override global `[sampling]` and active preset
/// parameters for the matching model while leaving all other models untouched.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSamplingOverride {
    /// Softmax temperature in `[MIN_TEMPERATURE, MAX_TEMPERATURE]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<FiniteF64>,
    /// Nucleus threshold in `(MIN_TOP_P_EXCLUSIVE, MAX_TOP_P]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<FiniteF64>,
    /// Optional Top-$k$ candidate cutoff (`>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Upper bound on generated tokens per turn in `[MIN_MAX_OUTPUT_TOKENS, MAX_MAX_OUTPUT_TOKENS]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Fixed RNG seed for reproducible sampling in `[0, MAX_SEED]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Optional reasoning token budget limit for thinking channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<usize>,
}

fn validate_temperature(key: &str, temperature: f64) -> Result<(), ConfigError> {
    if !(MIN_TEMPERATURE..=MAX_TEMPERATURE).contains(&temperature) {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: temperature.to_string(),
            expected: format!("a number in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}]"),
        });
    }
    Ok(())
}

fn validate_top_p(key: &str, top_p: f64) -> Result<(), ConfigError> {
    if top_p <= MIN_TOP_P_EXCLUSIVE || top_p > MAX_TOP_P {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: top_p.to_string(),
            expected: format!("a number in ({MIN_TOP_P_EXCLUSIVE}, {MAX_TOP_P}]"),
        });
    }
    Ok(())
}

fn validate_top_k(key: &str, top_k: usize) -> Result<(), ConfigError> {
    if top_k == 0 {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: top_k.to_string(),
            expected: "an integer >= 1".to_owned(),
        });
    }
    Ok(())
}

fn validate_max_output_tokens(key: &str, max_output_tokens: u32) -> Result<(), ConfigError> {
    if !(MIN_MAX_OUTPUT_TOKENS..=MAX_MAX_OUTPUT_TOKENS).contains(&max_output_tokens) {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: max_output_tokens.to_string(),
            expected: format!("an integer in [{MIN_MAX_OUTPUT_TOKENS}, {MAX_MAX_OUTPUT_TOKENS}]"),
        });
    }
    Ok(())
}

fn validate_seed(key: &str, seed: u64) -> Result<(), ConfigError> {
    if seed > MAX_SEED {
        return Err(ConfigError::InvalidValue {
            key: key.to_owned(),
            value: seed.to_string(),
            expected: format!("an integer in [0, {MAX_SEED}]"),
        });
    }
    Ok(())
}

impl ModelSamplingOverride {
    /// Rejects out-of-range parameters on this per-model override using `model_id` in error keys.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] naming the offending key and accepted range.
    pub fn validate_for(&self, model_id: &str) -> Result<(), ConfigError> {
        let prefix = format!("{SAMPLING_PER_MODEL_KEY}.{model_id}");
        if let Some(temp) = self.temperature {
            validate_temperature(&format!("{prefix}.{FIELD_TEMPERATURE}"), temp.get())?;
        }
        if let Some(top_p) = self.top_p {
            validate_top_p(&format!("{prefix}.{FIELD_TOP_P}"), top_p.get())?;
        }
        if let Some(top_k) = self.top_k {
            validate_top_k(&format!("{prefix}.{FIELD_TOP_K}"), top_k)?;
        }
        if let Some(max_tok) = self.max_output_tokens {
            validate_max_output_tokens(&format!("{prefix}.{FIELD_MAX_OUTPUT_TOKENS}"), max_tok)?;
        }
        if let Some(seed) = self.seed {
            validate_seed(&format!("{prefix}.{FIELD_SEED}"), seed)?;
        }
        Ok(())
    }

    /// Rejects out-of-range parameters on this per-model override.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] naming the offending key and accepted range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.validate_for("<model>")
    }
}

/// `[sampling]` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingConfig {
    /// Softmax temperature in `[MIN_TEMPERATURE, MAX_TEMPERATURE]`.
    #[serde(default = "default_temperature")]
    pub temperature: FiniteF64,
    /// Nucleus threshold in `(MIN_TOP_P_EXCLUSIVE, MAX_TOP_P]`.
    #[serde(default = "default_top_p")]
    pub top_p: FiniteF64,
    /// Optional Top-$k$ candidate cutoff (`>= 1`, `L150.F.3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Upper bound on generated tokens per turn in `[MIN_MAX_OUTPUT_TOKENS, MAX_MAX_OUTPUT_TOKENS]`.
    #[serde(default = "default_max_output_tokens")]
    pub max_output_tokens: u32,
    /// Fixed RNG seed for reproducible sampling; `None` draws a fresh seed per turn.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional reasoning token budget limit for thinking channels (`L140.C.3`).
    #[serde(default)]
    pub reasoning_budget: Option<usize>,
    /// Per-model sampling overrides keyed by exact model ID or basename after `/`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub per_model: BTreeMap<String, ModelSamplingOverride>,
}

const fn default_temperature() -> FiniteF64 {
    FiniteF64(DEFAULT_TEMPERATURE)
}

const fn default_top_p() -> FiniteF64 {
    FiniteF64(DEFAULT_TOP_P)
}

const fn default_max_output_tokens() -> u32 {
    DEFAULT_MAX_OUTPUT_TOKENS
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: None,
            max_output_tokens: default_max_output_tokens(),
            seed: None,
            reasoning_budget: None,
            per_model: BTreeMap::new(),
        }
    }
}

impl SamplingConfig {
    /// Looks up a per-model override matching `model_id` by exact key (or case-insensitive exact
    /// match), falling back to the basename after the last `/` (e.g., `"org/model"` -> `"model"`).
    #[must_use]
    pub fn override_for_model(&self, model_id: &str) -> Option<&ModelSamplingOverride> {
        let trimmed = model_id.trim();
        if trimmed.is_empty() || self.per_model.is_empty() {
            return None;
        }
        if let Some(exact) = self.per_model.get(trimmed) {
            return Some(exact);
        }
        if let Some((_, matched)) = self
            .per_model
            .iter()
            .find(|(k, _)| k.trim().eq_ignore_ascii_case(trimmed))
        {
            return Some(matched);
        }
        if let Some((_, basename)) = trimmed.rsplit_once(MODEL_NAMESPACE_SEPARATOR) {
            let base = basename.trim();
            if !base.is_empty() {
                if let Some(exact_base) = self.per_model.get(base) {
                    return Some(exact_base);
                }
                if let Some((_, matched_base)) = self
                    .per_model
                    .iter()
                    .find(|(k, _)| k.trim().eq_ignore_ascii_case(base))
                {
                    return Some(matched_base);
                }
            }
        }
        None
    }

    /// Rejects out-of-range parameters.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] naming the offending key and the accepted range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_temperature(SAMPLING_TEMPERATURE_KEY, self.temperature.get())?;
        validate_top_p(SAMPLING_TOP_P_KEY, self.top_p.get())?;
        if let Some(top_k) = self.top_k {
            validate_top_k(SAMPLING_TOP_K_KEY, top_k)?;
        }
        validate_max_output_tokens(SAMPLING_MAX_OUTPUT_TOKENS_KEY, self.max_output_tokens)?;
        if let Some(seed) = self.seed {
            validate_seed(SAMPLING_SEED_KEY, seed)?;
        }
        for (model_id, entry) in &self.per_model {
            if model_id.trim().is_empty() {
                return Err(ConfigError::InvalidValue {
                    key: SAMPLING_PER_MODEL_KEY.to_owned(),
                    value: model_id.clone(),
                    expected: "a non-empty model identifier".to_owned(),
                });
            }
            entry.validate_for(model_id)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_and_round_trip_through_toml() {
        let config = SamplingConfig::default();
        config.validate().expect("defaults validate");
        let text = toml::to_string(&config).expect("serialize");
        assert!(text.contains("temperature = 0.7"));
        assert!(text.contains("top_p = 0.9"));
        assert!(text.contains("max_output_tokens = 4096"));
        let parsed: SamplingConfig = toml::from_str(&text).expect("parse");
        assert_eq!(parsed, config);
    }

    #[test]
    fn missing_fields_take_defaults_and_unknown_fields_are_rejected() {
        let parsed: SamplingConfig = toml::from_str("temperature = 1.5").expect("parse");
        assert_eq!(parsed.temperature, FiniteF64::new(1.5).expect("finite"));
        assert_eq!(parsed.top_p, default_top_p());
        assert_eq!(parsed.top_k, None);
        assert_eq!(parsed.max_output_tokens, DEFAULT_MAX_OUTPUT_TOKENS);
        let parsed_top_k: SamplingConfig = toml::from_str("top_k = 40").expect("parse top_k");
        assert_eq!(parsed_top_k.top_k, Some(40));
        let unknown = toml::from_str::<SamplingConfig>("unknown_sampling_field = 40");
        assert!(unknown.is_err_and(|err| err.to_string().contains("unknown_sampling_field")));
    }

    #[test]
    fn finite_f64_rejects_nan_and_normalises_negative_zero() {
        assert!(matches!(
            FiniteF64::new(f64::NAN),
            Err(ConfigError::InvalidValue { .. })
        ));
        assert!(matches!(
            FiniteF64::new(f64::INFINITY),
            Err(ConfigError::InvalidValue { .. })
        ));
        let negative_zero = FiniteF64::new(-0.0).expect("finite");
        let positive_zero = FiniteF64::new(0.0).expect("finite");
        assert_eq!(negative_zero, positive_zero);
        assert_eq!(negative_zero.get().to_bits(), 0.0_f64.to_bits());
        let nan_outcome = toml::from_str::<SamplingConfig>("temperature = nan");
        assert!(nan_outcome.is_err_and(|err| err.to_string().contains("finite")));
    }

    #[test]
    fn out_of_range_values_name_their_key() {
        let config = SamplingConfig {
            temperature: FiniteF64::new(MAX_TEMPERATURE + 0.1).expect("finite"),
            ..SamplingConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::InvalidValue { key, .. }) if key == SAMPLING_TEMPERATURE_KEY
        ));

        let config = SamplingConfig {
            top_p: FiniteF64::new(MIN_TOP_P_EXCLUSIVE).expect("finite"),
            ..SamplingConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::InvalidValue { key, .. }) if key == SAMPLING_TOP_P_KEY
        ));

        let config = SamplingConfig {
            max_output_tokens: MIN_MAX_OUTPUT_TOKENS - 1,
            ..SamplingConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::InvalidValue { key, .. }) if key == SAMPLING_MAX_OUTPUT_TOKENS_KEY
        ));
    }

    #[test]
    fn boundaries_are_inclusive_where_documented() {
        let config = SamplingConfig {
            temperature: FiniteF64::new(MIN_TEMPERATURE).expect("finite"),
            top_p: FiniteF64::new(MAX_TOP_P).expect("finite"),
            top_k: Some(1),
            max_output_tokens: MAX_MAX_OUTPUT_TOKENS,
            seed: Some(MAX_SEED),
            reasoning_budget: None,
            per_model: BTreeMap::new(),
        };
        config.validate().expect("boundaries accepted");
        let config = SamplingConfig {
            temperature: FiniteF64::new(MAX_TEMPERATURE).expect("finite"),
            top_p: FiniteF64::new(0.5).expect("finite"),
            top_k: None,
            max_output_tokens: MIN_MAX_OUTPUT_TOKENS,
            seed: None,
            reasoning_budget: None,
            per_model: BTreeMap::new(),
        };
        config.validate().expect("boundaries accepted");
    }

    #[test]
    fn seed_is_omitted_when_unset_and_round_trips_when_set() {
        let unset = toml::to_string(&SamplingConfig::default()).expect("serialize");
        assert!(!unset.contains("seed"));
        let set = SamplingConfig {
            seed: Some(42),
            ..SamplingConfig::default()
        };
        let text = toml::to_string(&set).expect("serialize");
        assert!(text.contains("seed = 42"));
        let parsed: SamplingConfig = toml::from_str(&text).expect("parse");
        assert_eq!(parsed.seed, Some(42));
        let too_large = SamplingConfig {
            seed: Some(MAX_SEED + 1),
            ..SamplingConfig::default()
        };
        assert!(matches!(
            too_large.validate(),
            Err(ConfigError::InvalidValue { key, .. }) if key == SAMPLING_SEED_KEY
        ));
    }

    #[test]
    fn reasoning_budget_round_trips_in_sampling_config() {
        let set = SamplingConfig {
            reasoning_budget: Some(1024),
            ..SamplingConfig::default()
        };
        let text = toml::to_string(&set).expect("serialize");
        assert!(text.contains("reasoning_budget = 1024"));
        let parsed: SamplingConfig = toml::from_str(&text).expect("parse");
        assert_eq!(parsed.reasoning_budget, Some(1024));
    }

    #[test]
    fn per_model_overrides_parse_validate_round_trip_and_match_basename() {
        let raw_toml = r#"
temperature = 0.6

[per_model."org/model-alpha"]
temperature = 0.15
top_p = 0.85
top_k = 32
max_output_tokens = 2048
seed = 99
reasoning_budget = 512

[per_model."model-beta"]
temperature = 0.45
"#;
        let parsed: SamplingConfig = toml::from_str(raw_toml).expect("parse per_model");
        parsed.validate().expect("per_model validates");
        assert_eq!(parsed.per_model.len(), 2);

        let exact = parsed
            .override_for_model("org/model-alpha")
            .expect("exact match");
        assert_eq!(exact.temperature, Some(FiniteF64::new(0.15).expect("f64")));
        assert_eq!(exact.top_p, Some(FiniteF64::new(0.85).expect("f64")));
        assert_eq!(exact.top_k, Some(32));
        assert_eq!(exact.max_output_tokens, Some(2048));
        assert_eq!(exact.seed, Some(99));
        assert_eq!(exact.reasoning_budget, Some(512));

        let by_basename = parsed
            .override_for_model("provider/model-beta")
            .expect("basename match");
        assert_eq!(
            by_basename.temperature,
            Some(FiniteF64::new(0.45).expect("f64"))
        );
        assert!(parsed.override_for_model("provider/model-gamma").is_none());

        let serialized = toml::to_string(&parsed).expect("serialize");
        let reparsed: SamplingConfig = toml::from_str(&serialized).expect("reparse");
        assert_eq!(reparsed, parsed);

        let mut bad = parsed;
        bad.per_model.insert(
            "bad-model".to_owned(),
            ModelSamplingOverride {
                top_k: Some(0),
                ..ModelSamplingOverride::default()
            },
        );
        assert!(matches!(
            bad.validate(),
            Err(ConfigError::InvalidValue { key, .. })
                if key == "sampling.per_model.bad-model.top_k"
        ));
    }
}
