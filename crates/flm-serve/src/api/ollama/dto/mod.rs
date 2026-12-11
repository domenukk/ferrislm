//! Wire data transfer objects (DTOs) for Ollama-compatible REST and NDJSON endpoints.
//!
//! Enforces `docs/design/serve.md` §16.6 and TODO L14.11: wire schemas match Ollama endpoint specifications.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Response payload for `GET /api/tags` listing local models.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaTagsResponse {
    /// List of available model descriptors.
    pub models: Vec<OllamaModelTag>,
}

/// An individual model descriptor in [`OllamaTagsResponse`].
///
/// Every metadata field is rendered from the backend's
/// [`crate::backend::ModelDescriptor`]; a value the backend cannot establish is omitted
/// (`modified_at`, `size`, `digest`) or empty (`details.*`) — never a default constant
/// (`L84.E.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaModelTag {
    /// Model name tag (e.g. `"edge0-8b:latest"`).
    pub name: String,
    /// Model identifier alias.
    pub model: String,
    /// ISO 8601 timestamp of the newest file in the model directory; omitted when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_at: Option<String>,
    /// Sum of the model directory's file sizes in bytes; omitted when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// Manifest digest `sha256:<hex>` (see [`crate::backend::ModelDigest`]); omitted when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// Architectural details of the model.
    pub details: OllamaModelDetails,
}

/// Architectural metadata describing an Ollama model.
///
/// Ollama clients expect these keys to be present, so an unknown value is rendered as an
/// empty string (or an empty `families` list), never as a placeholder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct OllamaModelDetails {
    /// Parent model identifier if fine-tuned or derived.
    pub parent_model: String,
    /// Storage format (e.g. `"safetensors"`); empty when unknown.
    pub format: String,
    /// Model architecture family (`config.json` `model_type`); empty when unknown.
    pub family: String,
    /// List of model families; empty when unknown.
    pub families: Vec<String>,
    /// Parameter count descriptor (e.g. `"8.2B"`); empty when unknown.
    pub parameter_size: String,
    /// Quantization level descriptor (e.g. `"affine-4bit"`); empty when unknown.
    pub quantization_level: String,
}

/// Request payload for `POST /api/show`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct OllamaShowRequest {
    /// Model identifier to inspect.
    #[serde(default)]
    pub name: Option<String>,
    /// Optional alias for `name`.
    #[serde(default)]
    pub model: Option<String>,
    /// Whether to return full verbose metadata.
    #[serde(default)]
    pub verbose: Option<bool>,
}

/// Strongly typed value for Ollama `model_info` metadata entries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OllamaModelInfoValue {
    /// String metadata value.
    String(String),
    /// Integer metadata value.
    Integer(i64),
    /// Unsigned integer metadata value.
    Unsigned(u64),
    /// Boolean metadata value.
    Bool(bool),
    /// List of string metadata values.
    StringList(Vec<String>),
}

impl From<String> for OllamaModelInfoValue {
    fn from(s: String) -> Self {
        Self::String(s)
    }
}

impl From<&str> for OllamaModelInfoValue {
    fn from(s: &str) -> Self {
        Self::String(s.to_owned())
    }
}

impl From<u64> for OllamaModelInfoValue {
    fn from(n: u64) -> Self {
        Self::Unsigned(n)
    }
}

impl From<u32> for OllamaModelInfoValue {
    fn from(n: u32) -> Self {
        Self::Unsigned(u64::from(n))
    }
}

impl From<usize> for OllamaModelInfoValue {
    fn from(n: usize) -> Self {
        Self::Unsigned(n as u64)
    }
}

impl From<i64> for OllamaModelInfoValue {
    fn from(n: i64) -> Self {
        Self::Integer(n)
    }
}

impl From<i32> for OllamaModelInfoValue {
    fn from(n: i32) -> Self {
        Self::Integer(i64::from(n))
    }
}

impl From<bool> for OllamaModelInfoValue {
    fn from(b: bool) -> Self {
        Self::Bool(b)
    }
}

/// Response payload for `POST /api/show`.
///
/// `license`, `template` and `parameters` are rendered from the backend's descriptor and
/// declared chat template style; each is empty when the backend cannot establish it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaShowResponse {
    /// License file content; empty when the model directory ships none or is not visible.
    #[serde(default)]
    pub license: String,
    /// Modelfile content string.
    pub modelfile: String,
    /// Model parameter settings text (the stop sequence of the declared style).
    pub parameters: String,
    /// Prompt template text (Go-template rendering of the declared style).
    pub template: String,
    /// System prompt text.
    #[serde(default)]
    pub system: String,
    /// Model architecture details.
    pub details: OllamaModelDetails,
    /// Key-value model information metadata.
    pub model_info: HashMap<String, OllamaModelInfoValue>,
    /// Declared model capabilities (`"completion"`, `"tools"`, `"thinking"`, `"vision"`, `"audio"`, `L106.C.2`).
    #[serde(default)]
    pub capabilities: Vec<String>,
}

/// Response payload for `GET /api/version`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OllamaVersionResponse {
    /// Ollama-compatible version string.
    pub version: String,
}

/// Request payload for `POST /api/pull`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct OllamaPullRequest {
    /// Model identifier to pull.
    #[serde(default)]
    pub name: Option<String>,
    /// Optional alias for `name`.
    #[serde(default)]
    pub model: Option<String>,
    /// Whether to allow insecure connections.
    #[serde(default)]
    pub insecure: Option<bool>,
    /// Whether to stream progress updates.
    #[serde(default)]
    pub stream: Option<bool>,
}

/// Fine-grained generation hyperparameters for Ollama requests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct OllamaOptions {
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling cumulative probability threshold.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-k candidate sampling limit.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Maximum number of tokens to predict.
    #[serde(default)]
    pub num_predict: Option<usize>,
    /// Random seed for deterministic generation.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Custom stop sequence strings.
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    /// Min-p probability threshold relative to the top token probability (`[0.0, 1.0]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    /// Locally typical sampling mass cutoff (`(0.0, 1.0]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,
    /// Top-n-sigma cutoff threshold (`> 0.0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_n_sigma: Option<f32>,
    /// DRY repetition penalty multiplier (`>= 0.0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,
    /// DRY exponential base (`>= 1.0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_base: Option<f32>,
    /// DRY minimum allowed repetition length before penalty applies (`>= 1`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_allowed_length: Option<i64>,
    /// DRY token history window (`-1` for full context, `>= 0` for explicit window, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_penalty_last_n: Option<i32>,
    /// DRY sequence-breaker entries (`L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_sequence_breakers: Option<Vec<crate::api::completion_dto::DrySequenceBreaker>>,
    /// XTC removal probability (`[0.0, 1.0]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtc_probability: Option<f32>,
    /// XTC probability threshold (`(0.0, 0.5]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtc_threshold: Option<f32>,
    /// Mirostat mode (`0` disabled, `2` Mirostat v2, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat: Option<i32>,
    /// Mirostat target entropy `tau` (`> 0.0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat_tau: Option<f32>,
    /// Mirostat learning rate `eta` (`(0.0, 1.0]`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirostat_eta: Option<f32>,
    /// Explicit sampler stage ordering (`L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samplers: Option<Vec<String>>,
    /// Top token probabilities count per step (`0..=20`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_probs: Option<i64>,
    /// Repetition penalty (`> 0.0`, `L140.C.4`).
    #[serde(
        default,
        alias = "repetition_penalty",
        skip_serializing_if = "Option::is_none"
    )]
    pub repeat_penalty: Option<f32>,
    /// Repetition penalty token window (`-1` or `>= 0`, `L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<i32>,
    /// Presence penalty (`L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// Frequency penalty (`L140.C.4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    /// Per-request `LoRA` adapter overrides (`[{"id": ..., "scale": ...}]`, `L185.D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora: Option<Vec<crate::api::lora::RequestLoraAdapter>>,
}

impl OllamaOptions {
    /// Extract a borrowed [`crate::api::completion_dto::WireExtendedSamplerFields`] view from these options.
    #[must_use]
    pub fn extended_sampler_fields(
        &self,
    ) -> crate::api::completion_dto::WireExtendedSamplerFields<'_> {
        crate::api::completion_dto::WireExtendedSamplerFields {
            min_p: self.min_p,
            typical_p: self.typical_p,
            top_n_sigma: self.top_n_sigma,
            dry_multiplier: self.dry_multiplier,
            dry_base: self.dry_base,
            dry_allowed_length: self.dry_allowed_length,
            dry_penalty_last_n: self.dry_penalty_last_n,
            dry_sequence_breakers: self.dry_sequence_breakers.as_deref(),
            xtc_probability: self.xtc_probability,
            xtc_threshold: self.xtc_threshold,
            mirostat: self.mirostat,
            mirostat_tau: self.mirostat_tau,
            mirostat_eta: self.mirostat_eta,
            samplers: self.samplers.as_deref(),
            n_probs: self.n_probs,
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: self.repeat_last_n,
        }
    }
}

/// Ollama `think` parameter accepting a boolean (`true`/`false`), integer token budget (`8`), or effort level (`"low"`/`"medium"`/`"high"`, `L106.C.2`, `L140.C.3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OllamaThinkValue {
    /// Boolean toggle (`true` or `false`).
    Bool(bool),
    /// Explicit integer token budget (`8`, `L140.C.3`).
    Integer(usize),
    /// String effort level (`"low"`, `"medium"`, `"high"`) or numeric string (`"8"`, `L140.C.3`).
    Level(String),
}

impl OllamaThinkValue {
    /// Returns `true` if thinking is enabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Integer(n) => *n > 0,
            Self::Level(s) => !matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "false" | "off" | "none" | "disabled" | "0"
            ),
        }
    }

    /// Return explicit or named-constant token budget if specified (`L140.C.3`).
    #[must_use]
    pub fn budget_tokens(&self) -> Option<usize> {
        match self {
            Self::Bool(_) => None,
            Self::Integer(n) => Some(*n),
            Self::Level(s) => crate::api::reasoning_budget::parse_reasoning_effort_to_budget(s),
        }
    }
}

/// Ollama `keep_alive` duration parameter accepting seconds (`0`, `-1`, `300`) or duration string (`"0"`, `"5m"`, `L106.C.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OllamaDuration {
    /// Integer seconds (`0` unloads immediately, `< 0` keeps loaded indefinitely).
    Seconds(i64),
    /// Floating-point seconds.
    FloatSeconds(f64),
    /// Go-style duration string (`"0"`, `"0s"`, `"5m"`).
    DurationString(String),
}

const INDEFINITE_KEEP_ALIVE_SECS: u64 = 86_400 * 365;
const INDEFINITE_KEEP_ALIVE_SECS_F64: f64 = 86_400.0 * 365.0;
const INDEFINITE_KEEP_ALIVE_MS: u64 = INDEFINITE_KEEP_ALIVE_SECS * 1_000;
const DEFAULT_KEEP_ALIVE_SECS: u64 = 300;
const MS_PER_HOUR: f64 = 3_600_000.0;
const MS_PER_MINUTE: f64 = 60_000.0;
const MS_PER_SECOND: f64 = 1_000.0;
const MS_PER_MICROSECOND: f64 = 0.001;
const MS_PER_NANOSECOND: f64 = 0.000_001;

impl OllamaDuration {
    /// Returns `true` if `keep_alive` is `0` (the unload sentinel).
    #[must_use]
    pub fn is_zero(&self) -> bool {
        match self {
            Self::Seconds(s) => *s == 0,
            Self::FloatSeconds(f) => *f == 0.0,
            Self::DurationString(s) => {
                let trimmed = s.trim();
                let unsigned = match trimmed.strip_prefix(['+', '-']) {
                    Some(rest) => rest,
                    None => trimmed,
                };
                unsigned
                    .bytes()
                    .next()
                    .is_some_and(|b| b.is_ascii_digit() || b == b'.')
                    && parse_go_duration_secs(unsigned) == Some(0)
            }
        }
    }

    /// Returns `true` if `keep_alive` is negative (`< 0`, e.g. `-1`, `"-1m"`, `"-1s"`),
    /// indicating the model should remain loaded indefinitely (`L145.B.2`).
    #[must_use]
    pub fn is_negative(&self) -> bool {
        if self.is_zero() {
            return false;
        }
        match self {
            Self::Seconds(s) => *s < 0,
            Self::FloatSeconds(f) => *f < 0.0,
            Self::DurationString(s) => {
                let Some(after_minus) = s.trim().strip_prefix('-') else {
                    return false;
                };
                after_minus
                    .bytes()
                    .next()
                    .is_some_and(|b| b.is_ascii_digit() || b == b'.')
                    && parse_go_duration_secs(after_minus).is_some_and(|secs| secs > 0)
            }
        }
    }

    /// Convert this [`OllamaDuration`] into effective keep-alive seconds (`0` for immediate unload,
    /// `31_536_000` for negative/indefinite keep-alive, or parsed duration in seconds, `L137.F.2`, `L145.B.2`).
    #[must_use]
    pub fn to_keep_alive_secs(&self) -> u64 {
        if self.is_zero() {
            return 0;
        }
        if self.is_negative() {
            return INDEFINITE_KEEP_ALIVE_SECS;
        }
        match self {
            Self::Seconds(s) => match u64::try_from(*s) {
                Ok(secs) => secs.min(INDEFINITE_KEEP_ALIVE_SECS),
                Err(err) => {
                    tracing::debug!(error = %err, "negative Seconds handled by is_negative");
                    DEFAULT_KEEP_ALIVE_SECS
                }
            },
            Self::FloatSeconds(f) => {
                if f.is_finite() && *f > 0.0 {
                    let bounded = f.round().clamp(1.0, INDEFINITE_KEEP_ALIVE_SECS_F64);
                    std::time::Duration::from_secs_f64(bounded).as_secs().max(1)
                } else {
                    tracing::warn!(
                        raw_float_secs = *f,
                        default_secs = DEFAULT_KEEP_ALIVE_SECS,
                        "non-finite or non-positive Ollama keep_alive float seconds; falling back to default"
                    );
                    DEFAULT_KEEP_ALIVE_SECS
                }
            }
            Self::DurationString(raw) => {
                if let Some(secs) = parse_go_duration_secs(raw.trim()) {
                    secs
                } else {
                    tracing::warn!(
                        raw_duration = %raw,
                        default_secs = DEFAULT_KEEP_ALIVE_SECS,
                        "invalid Ollama keep_alive duration string; falling back to default"
                    );
                    DEFAULT_KEEP_ALIVE_SECS
                }
            }
        }
    }
}

impl From<i64> for OllamaDuration {
    fn from(secs: i64) -> Self {
        Self::Seconds(secs)
    }
}

impl From<&str> for OllamaDuration {
    fn from(s: &str) -> Self {
        Self::DurationString(s.to_owned())
    }
}

impl From<String> for OllamaDuration {
    fn from(s: String) -> Self {
        Self::DurationString(s)
    }
}

fn parse_duration_unit_prefix(after_num: &str) -> Option<(f64, &str)> {
    if let Some(r) = after_num.strip_prefix("ms") {
        Some((1.0, r))
    } else if let Some(r) = after_num
        .strip_prefix("us")
        .or_else(|| after_num.strip_prefix("µs"))
        .or_else(|| after_num.strip_prefix("μs"))
    {
        Some((MS_PER_MICROSECOND, r))
    } else if let Some(r) = after_num.strip_prefix("ns") {
        Some((MS_PER_NANOSECOND, r))
    } else if let Some(r) = after_num.strip_prefix('h') {
        Some((MS_PER_HOUR, r))
    } else if let Some(r) = after_num.strip_prefix('m') {
        Some((MS_PER_MINUTE, r))
    } else {
        after_num.strip_prefix('s').map(|r| (MS_PER_SECOND, r))
    }
}

fn parse_go_duration_secs(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    let unsigned = match trimmed.strip_prefix('+') {
        Some(rest) => rest,
        None => trimmed,
    };
    if !unsigned
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_digit() || b == b'.')
    {
        return None;
    }
    match unsigned.parse::<u64>() {
        Ok(plain_secs) => return Some(plain_secs.min(INDEFINITE_KEEP_ALIVE_SECS)),
        Err(err) => {
            tracing::trace!(error = %err, "duration is not a plain u64; parsing Go duration units");
        }
    }
    if unsigned.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return match unsigned.parse::<f64>() {
            Ok(v) if v.is_finite() && v == 0.0 => Some(0),
            Ok(v) if v.is_finite() && v > 0.0 => {
                let bounded = v.round().clamp(1.0, INDEFINITE_KEEP_ALIVE_SECS_F64);
                Some(std::time::Duration::from_secs_f64(bounded).as_secs().max(1))
            }
            Ok(_) => None,
            Err(err) => {
                tracing::debug!(error = %err, "invalid floating-point seconds in Go duration");
                None
            }
        };
    }
    let mut total_ms: u64 = 0;
    let mut rest = unsigned;
    let mut parsed_any = false;
    let mut saw_positive = false;
    while !rest.is_empty() {
        let num_end = match rest.find(|c: char| !c.is_ascii_digit() && c != '.') {
            Some(idx) => idx,
            None => rest.len(),
        };
        if num_end == 0 || num_end == rest.len() {
            return None;
        }
        let num_str = rest.get(..num_end)?;
        let after_num = rest.get(num_end..)?;
        let (unit_scale_ms, next_rest) = parse_duration_unit_prefix(after_num)?;
        let val: f64 = match num_str.parse::<f64>() {
            Ok(v) if v.is_finite() && v >= 0.0 => v,
            Ok(_) => return None,
            Err(err) => {
                tracing::debug!(error = %err, "invalid numeric segment in Go duration string");
                return None;
            }
        };
        if val > 0.0 {
            saw_positive = true;
        }
        let unit_ms = val * unit_scale_ms;
        let add_ms = std::time::Duration::from_secs_f64(
            (unit_ms / MS_PER_SECOND).clamp(0.0, INDEFINITE_KEEP_ALIVE_SECS_F64),
        )
        .as_millis();
        let add_u64 = match u64::try_from(add_ms) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::debug!(error = %err, "clamping oversized duration milliseconds");
                INDEFINITE_KEEP_ALIVE_MS
            }
        };
        total_ms = total_ms.saturating_add(add_u64);
        parsed_any = true;
        rest = next_rest.trim_start();
    }
    if !parsed_any {
        return None;
    }
    if saw_positive {
        Some(
            std::time::Duration::from_millis(total_ms)
                .as_secs()
                .clamp(1, INDEFINITE_KEEP_ALIVE_SECS),
        )
    } else {
        Some(0)
    }
}

/// Flexible tool specification for Ollama `/api/chat` and `/api/generate` (`L106.C.2`).
mod endpoints;
pub use endpoints::*;

#[cfg(test)]
mod tests {
    use super::{DEFAULT_KEEP_ALIVE_SECS, INDEFINITE_KEEP_ALIVE_SECS, OllamaDuration};

    #[test]
    fn test_ollama_duration_zero_negative_and_go_duration_edge_cases() {
        for zero_str in [
            "0", "0s", "0ms", "0m", "0h", "-0", "-0s", "-0m", "+0s", "0.0", "0.0s", "0m0s", "0us",
            "0ns",
        ] {
            let d = OllamaDuration::from(zero_str);
            assert!(d.is_zero(), "expected is_zero() for {zero_str}");
            assert!(!d.is_negative(), "expected !is_negative() for {zero_str}");
            assert_eq!(d.to_keep_alive_secs(), 0, "expected 0s for {zero_str}");
        }

        for neg_str in ["-1", "-1s", "-5m", "-0.5s", "-0.4"] {
            let d = OllamaDuration::from(neg_str);
            assert!(!d.is_zero(), "expected !is_zero() for {neg_str}");
            assert!(d.is_negative(), "expected is_negative() for {neg_str}");
            assert_eq!(d.to_keep_alive_secs(), INDEFINITE_KEEP_ALIVE_SECS);
        }

        for invalid_minus in ["-", "-garbage", "- 5m", "--1s"] {
            let d = OllamaDuration::from(invalid_minus);
            assert!(!d.is_zero(), "expected !is_zero() for {invalid_minus}");
            assert!(
                !d.is_negative(),
                "expected !is_negative() for {invalid_minus}"
            );
            assert_eq!(
                d.to_keep_alive_secs(),
                DEFAULT_KEEP_ALIVE_SECS,
                "expected default fallback for {invalid_minus}"
            );
        }

        assert!(OllamaDuration::Seconds(0).is_zero());
        assert_eq!(OllamaDuration::Seconds(0).to_keep_alive_secs(), 0);
        assert!(OllamaDuration::Seconds(-1).is_negative());
        assert_eq!(
            OllamaDuration::Seconds(-1).to_keep_alive_secs(),
            INDEFINITE_KEEP_ALIVE_SECS
        );
        assert_eq!(OllamaDuration::Seconds(120).to_keep_alive_secs(), 120);
        assert_eq!(
            OllamaDuration::Seconds(i64::MAX).to_keep_alive_secs(),
            INDEFINITE_KEEP_ALIVE_SECS
        );

        assert!(OllamaDuration::FloatSeconds(0.0).is_zero());
        assert!(OllamaDuration::FloatSeconds(-0.0).is_zero());
        assert!(!OllamaDuration::FloatSeconds(-0.0).is_negative());
        assert_eq!(OllamaDuration::FloatSeconds(-0.0).to_keep_alive_secs(), 0);
        assert!(OllamaDuration::FloatSeconds(-1.5).is_negative());
        assert_eq!(
            OllamaDuration::FloatSeconds(-1.5).to_keep_alive_secs(),
            INDEFINITE_KEEP_ALIVE_SECS
        );
        assert_eq!(OllamaDuration::FloatSeconds(0.4).to_keep_alive_secs(), 1);
        assert_eq!(OllamaDuration::from("0.4").to_keep_alive_secs(), 1);
        assert_eq!(OllamaDuration::from("0.4s").to_keep_alive_secs(), 1);
        assert_eq!(OllamaDuration::FloatSeconds(2.6).to_keep_alive_secs(), 3);
        assert_eq!(
            OllamaDuration::FloatSeconds(f64::NAN).to_keep_alive_secs(),
            DEFAULT_KEEP_ALIVE_SECS
        );
        assert_eq!(
            OllamaDuration::FloatSeconds(f64::INFINITY).to_keep_alive_secs(),
            DEFAULT_KEEP_ALIVE_SECS
        );

        assert_eq!(OllamaDuration::from("+5m").to_keep_alive_secs(), 300);
        assert_eq!(OllamaDuration::from("1h30m").to_keep_alive_secs(), 5_400);
        assert_eq!(OllamaDuration::from("2.5").to_keep_alive_secs(), 3);
        assert_eq!(OllamaDuration::from("500ms").to_keep_alive_secs(), 1);
        assert_eq!(OllamaDuration::from("500us").to_keep_alive_secs(), 1);
        assert_eq!(OllamaDuration::from("100ns").to_keep_alive_secs(), 1);
        assert_eq!(
            OllamaDuration::from("invalid").to_keep_alive_secs(),
            DEFAULT_KEEP_ALIVE_SECS
        );
    }
}
