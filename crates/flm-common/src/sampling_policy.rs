//! Sampling policy precedence resolution (`request -> user -> model_defaults`) and
//! checkpoint-derived `generation_config.json` defaults (`L114.B.2`, `L114.B.3`).

use crate::{
    Result,
    sampling::{
        DEFAULT_POLICY_REPETITION_PENALTY, DEFAULT_POLICY_TEMPERATURE, DEFAULT_POLICY_TOP_K,
        DEFAULT_POLICY_TOP_P, MirostatV2Config, SamplerConfig, SamplingParams, SamplingStrategy,
        f64_to_f32_lossy,
    },
};

const GENERATION_CONFIG_FILENAME: &str = "generation_config.json";

/// Checkpoint-derived sampling defaults sourced from `generation_config.json` (`L114.B.2`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelSamplingDefaults {
    /// Default temperature.
    pub temperature: Option<f32>,
    /// Default top-p.
    pub top_p: Option<f32>,
    /// Default top-k.
    pub top_k: Option<usize>,
    /// Default min-p.
    pub min_p: Option<f32>,
    /// Default repetition penalty.
    pub repetition_penalty: Option<f32>,
    /// Default maximum new tokens.
    pub max_new_tokens: Option<usize>,
}

impl Default for ModelSamplingDefaults {
    fn default() -> Self {
        Self {
            temperature: Some(DEFAULT_POLICY_TEMPERATURE),
            top_p: Some(DEFAULT_POLICY_TOP_P),
            top_k: Some(DEFAULT_POLICY_TOP_K),
            min_p: None,
            repetition_penalty: Some(DEFAULT_POLICY_REPETITION_PENALTY),
            max_new_tokens: None,
        }
    }
}

impl ModelSamplingDefaults {
    /// Construct [`ModelSamplingDefaults`] from a parsed [`crate::config::GenerationConfig`].
    #[must_use]
    pub fn from_generation_config(cfg: &crate::config::GenerationConfig) -> Self {
        Self {
            temperature: Some(f64_to_f32_lossy(
                cfg.temperature,
                DEFAULT_POLICY_TEMPERATURE,
            )),
            top_p: Some(f64_to_f32_lossy(cfg.top_p, DEFAULT_POLICY_TOP_P)),
            top_k: (cfg.top_k > 0).then_some(cfg.top_k),
            min_p: None,
            repetition_penalty: Some(
                cfg.repetition_penalty
                    .map_or(DEFAULT_POLICY_REPETITION_PENALTY, |r| {
                        f64_to_f32_lossy(r, DEFAULT_POLICY_REPETITION_PENALTY)
                    }),
            ),
            max_new_tokens: cfg.max_new_tokens,
        }
    }
    /// Parse [`ModelSamplingDefaults`] from a `generation_config.json` string (`L114.B.2`).
    ///
    /// # Errors
    /// Returns [`crate::Error::Json`] if the JSON payload is malformed.
    pub fn from_json_str(json: &str) -> Result<Self> {
        Ok(Self::from_generation_config(
            &crate::config::GenerationConfig::from_json_str(json)?,
        ))
    }
    /// Load [`ModelSamplingDefaults`] from `<model_dir>/generation_config.json` if present (`L114.B.2`).
    #[must_use]
    pub fn from_model_dir(model_dir: &std::path::Path) -> Self {
        let path = model_dir.join(GENERATION_CONFIG_FILENAME);
        std::fs::read_to_string(&path).map_or_else(
            |io_err| {
                tracing::info!(
                    path = %path.display(),
                    error = %io_err,
                    "No generation_config.json found in model directory; using policy ModelSamplingDefaults"
                );
                Self::default()
            },
            |raw| match Self::from_json_str(&raw) {
                Ok(defaults) => defaults,
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "Failed parsing generation_config.json; falling back to policy ModelSamplingDefaults"
                    );
                    Self::default()
                }
            },
        )
    }
}

/// User-level sampling configuration overrides (`L114.B.2`).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SamplingConfig {
    /// Optional user temperature override.
    pub temperature: Option<f32>,
    /// Optional user top-p override.
    pub top_p: Option<f32>,
    /// Optional user top-k override.
    pub top_k: Option<usize>,
    /// Optional user min-p override.
    pub min_p: Option<f32>,
    /// Optional user repetition penalty override.
    pub repetition_penalty: Option<f32>,
    /// Optional user max new tokens override.
    pub max_new_tokens: Option<usize>,
    /// Optional user typical-p override.
    pub typical_p: Option<f32>,
}

impl SamplingConfig {
    /// Build a [`SamplingConfig`] from an optional caller [`crate::config::GenerationConfig`].
    #[must_use]
    pub fn from_optional_generation_config(cfg: Option<&crate::config::GenerationConfig>) -> Self {
        let Some(c) = cfg else {
            return Self::default();
        };
        Self {
            temperature: Some(f64_to_f32_lossy(c.temperature, DEFAULT_POLICY_TEMPERATURE)),
            top_p: Some(f64_to_f32_lossy(c.top_p, DEFAULT_POLICY_TOP_P)),
            top_k: (c.top_k > 0).then_some(c.top_k),
            min_p: None,
            repetition_penalty: c
                .repetition_penalty
                .map(|r| f64_to_f32_lossy(r, DEFAULT_POLICY_REPETITION_PENALTY)),
            max_new_tokens: c.max_new_tokens,
            typical_p: None,
        }
    }
}

/// Trait implemented by request DTOs so [`SamplingPolicy::resolve`] is the SSOT for precedence (`L114.B.2`).
pub trait SamplingRequestSource {
    /// Request-level temperature override.
    fn request_temperature(&self) -> Option<f32>;
    /// Request-level top-p override.
    fn request_top_p(&self) -> Option<f32>;
    /// Request-level top-k override.
    fn request_top_k(&self) -> Option<usize>;
    /// Request-level min-p override.
    fn request_min_p(&self) -> Option<f32>;
    /// Request-level repetition penalty override.
    fn request_repetition_penalty(&self) -> Option<f32>;
    /// Request-level PRNG seed.
    fn request_seed(&self) -> Option<u64>;
    /// Request-level max new tokens override.
    fn request_max_tokens(&self) -> Option<usize>;
    /// Whether explicit greedy decoding (`temperature == 0.0`) was requested.
    fn request_greedy(&self) -> bool {
        false
    }
    /// Request-level typical-p override.
    fn request_typical_p(&self) -> Option<f32> {
        None
    }
    /// Request-level Mirostat tau override.
    fn request_mirostat_tau(&self) -> Option<f32> {
        None
    }
}

/// Standalone per-request sampling overrides implementing [`SamplingRequestSource`] (`L114.B.2`).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SamplingRequestOverrides {
    /// Request temperature override.
    pub temperature: Option<f32>,
    /// Request top-p override.
    pub top_p: Option<f32>,
    /// Request top-k override.
    pub top_k: Option<usize>,
    /// Request min-p override.
    pub min_p: Option<f32>,
    /// Request repetition penalty override.
    pub repetition_penalty: Option<f32>,
    /// Request seed override.
    pub seed: Option<u64>,
    /// Request max tokens override.
    pub max_tokens: Option<usize>,
    /// Explicit greedy flag.
    pub greedy: bool,
    /// Request typical-p override.
    pub typical_p: Option<f32>,
    /// Request Mirostat tau override.
    pub mirostat_tau: Option<f32>,
}

macro_rules! impl_req_source {
    ($($method:ident -> $ret:ty = $field:ident;)*) => {
        $(fn $method(&self) -> $ret { self.$field })*
    };
}

impl SamplingRequestSource for SamplingRequestOverrides {
    impl_req_source! {
        request_temperature -> Option<f32> = temperature;
        request_top_p -> Option<f32> = top_p;
        request_top_k -> Option<usize> = top_k;
        request_min_p -> Option<f32> = min_p;
        request_repetition_penalty -> Option<f32> = repetition_penalty;
        request_seed -> Option<u64> = seed;
        request_max_tokens -> Option<usize> = max_tokens;
        request_greedy -> bool = greedy;
        request_typical_p -> Option<f32> = typical_p;
        request_mirostat_tau -> Option<f32> = mirostat_tau;
    }
}

/// Single source of truth resolving effective [`SamplerConfig`] and token budgets (`L114.B.2`, `L114.B.3`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SamplingPolicy;

impl SamplingPolicy {
    /// Resolve the effective [`SamplerConfig`] via `request -> user -> model_defaults` (`L114.B.2`).
    #[must_use]
    pub fn resolve<R: SamplingRequestSource + ?Sized>(
        model_defaults: &ModelSamplingDefaults,
        user: &SamplingConfig,
        request: &R,
    ) -> SamplerConfig {
        let temperature = if request.request_greedy() {
            0.0
        } else {
            request
                .request_temperature()
                .or(user.temperature)
                .or(model_defaults.temperature)
                .unwrap_or(DEFAULT_POLICY_TEMPERATURE)
        };
        let repetition_penalty = request
            .request_repetition_penalty()
            .or(user.repetition_penalty)
            .or(model_defaults.repetition_penalty)
            .or(Some(DEFAULT_POLICY_REPETITION_PENALTY));
        let typical_p = request.request_typical_p().or(user.typical_p);
        let mirostat_v2 = request
            .request_mirostat_tau()
            .map(|tau| MirostatV2Config { tau, eta: 0.1 });
        SamplingParams {
            temperature,
            top_k: request
                .request_top_k()
                .or(user.top_k)
                .or(model_defaults.top_k),
            top_p: request
                .request_top_p()
                .or(user.top_p)
                .or(model_defaults.top_p),
            min_p: request
                .request_min_p()
                .or(user.min_p)
                .or(model_defaults.min_p),
            repetition_penalty,
            seed: request.request_seed(),
            typical_p,
            mirostat_v2,
            strategy: if temperature <= 0.0 {
                SamplingStrategy::Greedy
            } else {
                SamplingStrategy::Categorical
            },
            ..Default::default()
        }
    }

    /// Resolve the effective maximum new token budget (`L114.B.3`).
    #[must_use]
    pub fn resolve_max_tokens<R: SamplingRequestSource + ?Sized>(
        model_defaults: &ModelSamplingDefaults,
        user: &SamplingConfig,
        request: &R,
        remaining_context_window: Option<usize>,
    ) -> Option<usize> {
        request
            .request_max_tokens()
            .or(user.max_new_tokens)
            .or(model_defaults.max_new_tokens)
            .or(remaining_context_window)
    }
}
