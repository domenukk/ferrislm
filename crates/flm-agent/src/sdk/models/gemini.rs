//! Gemini, Vertex, and local proxy model configuration and builders (`flm_agent::sdk::models::gemini`).

use std::{
    fmt,
    net::{SocketAddr, TcpStream},
    str::FromStr,
    time::Duration,
};

use serde::{Deserialize, Serialize};

use super::{ModelSpec, RemoteModelSpec, RemoteProtocol};

/// Canonical Google Gemini v1beta REST base URL.
pub const GEMINI_V1BETA_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Default local proxy loopback base URL when no active port is discovered.
pub const DEFAULT_LOCAL_PROXY_URL: &str = "http://127.0.0.1:11434";

/// Sentinel API key supplied when an upstream proxy manages authentication.
pub const PROXY_MANAGED_AUTH_SENTINEL: &str = "proxy-managed-auth";

/// Fast loopback probe timeout used when discovering local proxy ports (200 ms).
pub const LOCAL_PROXY_PROBE_TIMEOUT: Duration = Duration::from_millis(200);

/// Candidate local proxy loopback ports (empty by default: never implicitly port-scan localhost, `DEF-01`).
pub const CANDIDATE_LOCAL_PROXY_PORTS: &[u16] = &[];

/// Environment variable names checked when `discover_healthy_local_proxy()` is explicitly invoked.
pub const ENV_LOCAL_PROXY_URLS: &[&str] =
    &["LLM_PROXY_URL", "GOOGLE_GEMINI_BASE_URL", "GEMINI_BASE_URL"];

/// Environment variable names checked for Gemini API keys.
pub const ENV_GEMINI_API_KEYS: &[&str] = &["GEMINI_API_KEY", "GOOGLE_API_KEY"];

const REDACTED_SECRET_LABEL: &str = "[REDACTED]";

/// Trims whitespace from a model identifier (`DEF-01`).
#[must_use]
pub fn strip_custom_model_prefix(model: &str) -> &str {
    model.trim()
}

/// Probes whether `127.0.0.1:port` accepts a TCP connection within `timeout`.
#[must_use]
pub fn probe_local_proxy_port(port: u16, timeout: Duration) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    match TcpStream::connect_timeout(&addr, timeout) {
        Ok(_stream) => true,
        Err(err) => {
            tracing::trace!(port, error = %err, "local proxy loopback probe did not connect");
            false
        }
    }
}

/// Discovers a live local proxy endpoint from environment variables or candidate local loopback ports.
#[must_use]
pub fn discover_healthy_local_proxy() -> Option<String> {
    for &env_key in ENV_LOCAL_PROXY_URLS {
        if let Some(val) = super::super::env_var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty()
                && !trimmed.eq_ignore_ascii_case("none")
                && !trimmed.eq_ignore_ascii_case("direct")
            {
                return Some(trimmed.to_owned());
            }
        }
    }
    for &port in CANDIDATE_LOCAL_PROXY_PORTS {
        if probe_local_proxy_port(port, LOCAL_PROXY_PROBE_TIMEOUT) {
            return Some(format!("http://127.0.0.1:{port}"));
        }
    }
    None
}

/// Controls the depth of extended thinking for models that support reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLevel {
    /// Least reasoning depth; fastest and lowest token cost.
    Minimal,
    /// Below-average reasoning depth.
    Low,
    /// Balanced reasoning depth (default).
    #[default]
    Medium,
    /// High reasoning depth.
    High,
    /// Maximum reasoning depth.
    ExtraHigh,
}

impl ThinkingLevel {
    /// Returns the canonical `snake_case` string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::ExtraHigh => "extra_high",
        }
    }

    /// Maps this thinking level to an approximate thinking token budget.
    #[must_use]
    pub const fn thinking_budget_tokens(self) -> u32 {
        match self {
            Self::Minimal => 512,
            Self::Low => 2_048,
            Self::Medium => 8_192,
            Self::High => 24_576,
            Self::ExtraHigh => 65_536,
        }
    }
}

impl fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ThinkingLevel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "minimal" | "min" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" | "med" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "extra_high" | "extrahigh" | "xhigh" | "max" => Ok(Self::ExtraHigh),
            other => Err(format!("unrecognized ThinkingLevel: '{other}'")),
        }
    }
}

/// Service tier for cloud model requests (`agy-bridge` compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceTier {
    /// Standard service tier.
    #[default]
    Standard,
    /// Priority low-latency service tier.
    Priority,
    /// Flexible batch/discounted service tier.
    Flex,
}

impl ServiceTier {
    /// Returns the lowercase wire string for this service tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Priority => "priority",
            Self::Flex => "flex",
        }
    }
}

impl fmt::Display for ServiceTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Generation parameters for a model (`agy-bridge` `GenerationConfig` compatibility + extended sampling).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationConfig {
    /// Thinking level for models that support extended thinking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<ThinkingLevel>,
    /// Service tier for the model (`standard`, `priority`, `flex`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,
    /// Sampling temperature override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Nucleus sampling `top_p` override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Maximum output tokens per generation step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
}

impl GenerationConfig {
    /// Creates a new default `GenerationConfig`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the thinking level.
    #[must_use]
    pub const fn with_thinking_level(mut self, level: ThinkingLevel) -> Self {
        self.thinking_level = Some(level);
        self
    }

    /// Sets the service tier.
    #[must_use]
    pub const fn with_service_tier(mut self, tier: ServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    /// Sets the sampling temperature.
    #[must_use]
    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets the nucleus sampling `top_p`.
    #[must_use]
    pub const fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Sets the maximum output tokens per generation call.
    #[must_use]
    pub const fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }
}

/// A single model slot with its name, optional API key, and generation config (`agy-bridge` compatibility).
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Explicit model identifier configured by the caller.
    #[serde(default)]
    pub name: String,
    /// Per-model API key override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Generation parameters for this model.
    #[serde(default)]
    pub generation: GenerationConfig,
}

impl fmt::Debug for ModelEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelEntry")
            .field("name", &self.name)
            .field(
                "api_key",
                &self.api_key.is_some().then_some(REDACTED_SECRET_LABEL),
            )
            .field("generation", &self.generation)
            .finish()
    }
}

/// Per-capability model selection (`agy-bridge` `ModelConfig` compatibility).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Primary reasoning/chat model.
    #[serde(default)]
    pub default: ModelEntry,
    /// Image generation model slot.
    #[serde(default)]
    pub image_generation: ModelEntry,
}

/// Configuration for the Gemini / proxy model backend (`agy-bridge` `GeminiConfig` compatibility).
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GeminiConfig {
    /// Shared API key for all models. Falls back to `$GEMINI_API_KEY` env var.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Base URL override for the Gemini or local proxy endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Per-modality model selection and configuration.
    #[serde(default)]
    pub models: ModelConfig,
}

impl GeminiConfig {
    /// Creates a new default `GeminiConfig`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl fmt::Debug for GeminiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiConfig")
            .field(
                "api_key",
                &self.api_key.is_some().then_some(REDACTED_SECRET_LABEL),
            )
            .field("base_url", &self.base_url)
            .field("models", &self.models)
            .finish()
    }
}

impl RemoteModelSpec {
    /// Creates a pre-configured Google Gemini REST/SSE model spec targeting [`GEMINI_V1BETA_BASE_URL`].
    #[must_use]
    pub fn gemini(model_id: impl Into<String>) -> Self {
        Self::new(GEMINI_V1BETA_BASE_URL, model_id).with_protocol(RemoteProtocol::GeminiNative)
    }

    /// Creates a model spec targeting an explicit local proxy endpoint URL.
    #[must_use]
    pub fn local_proxy(endpoint_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self::new(endpoint_url, model_id)
            .with_protocol(RemoteProtocol::GeminiNative)
            .with_api_key(PROXY_MANAGED_AUTH_SENTINEL)
    }

    /// Creates a model spec that automatically discovers a running local proxy instance
    /// across environment variables or candidate local loopback ports.
    #[must_use]
    pub fn local_proxy_auto(model_id: impl Into<String>) -> Self {
        let endpoint =
            discover_healthy_local_proxy().unwrap_or_else(|| DEFAULT_LOCAL_PROXY_URL.to_owned());
        Self::local_proxy(endpoint, model_id)
    }
}

impl ModelSpec {
    /// Defines a remote Google Gemini REST/SSE model.
    #[must_use]
    pub fn gemini(model_id: impl Into<String>) -> Self {
        Self::Remote(RemoteModelSpec::gemini(model_id))
    }

    /// Defines a remote model routed through an explicit local proxy URL.
    #[must_use]
    pub fn local_proxy(endpoint_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self::Remote(RemoteModelSpec::local_proxy(endpoint_url, model_id))
    }

    /// Defines a remote model routed through an auto-discovered local proxy instance.
    #[must_use]
    pub fn local_proxy_auto(model_id: impl Into<String>) -> Self {
        Self::Remote(RemoteModelSpec::local_proxy_auto(model_id))
    }

    /// Constructs a [`ModelSpec`] from an `agy-bridge` [`GeminiConfig`] and explicit fallback model/key fields.
    ///
    /// # Errors
    /// Returns an error string if neither `gemini` nor `fallback_model` specifies a non-empty model ID.
    pub fn from_gemini_config(
        gemini: Option<&GeminiConfig>,
        fallback_model: &str,
        fallback_api_key: Option<&str>,
    ) -> Result<Self, String> {
        let model_name = gemini
            .map(|g| g.models.default.name.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(fallback_model);
        let clean_model = strip_custom_model_prefix(model_name);
        if clean_model.is_empty() {
            return Err(
                "no model specified: configure a `ModelSpec` (`local_model_path`, `hub_model`, `gemini_model`, `openai_model`, `remote_model`) or pass an explicit `.model(\"<model-id>\")`".to_owned(),
            );
        }
        let base_url = gemini
            .and_then(|g| g.base_url.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(GEMINI_V1BETA_BASE_URL)
            .to_owned();
        let api_key = gemini
            .and_then(|g| g.models.default.api_key.as_deref().or(g.api_key.as_deref()))
            .or(fallback_api_key)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let mut remote = RemoteModelSpec::new(base_url, clean_model);
        if let Some(g) = gemini {
            remote.generation = g.models.default.generation.clone();
        }
        if let Some(k) = api_key {
            remote.set_api_key(k);
        }
        Ok(Self::Remote(remote))
    }
}
