#![forbid(unsafe_code)]
//! Local and remote backend configuration and routing schema (`[backends]`, `[routing]`).

use serde::{Deserialize, Serialize};

use super::{FallbackAction, default_long_context_threshold, default_routing_target, default_true};
use crate::{error::ConfigError, secrets::SecretRef};

/// Local model backend configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalBackendConfig {
    /// Whether local inference is enabled.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Default local model identifier.
    #[serde(default)]
    pub default_model: Option<String>,
    /// Direct filesystem path to a specific local model directory or weights file.
    #[serde(default)]
    pub model_path: Option<String>,
    /// Filesystem directory where local models are stored.
    #[serde(default)]
    pub models_dir: Option<String>,
    /// Maximum context tokens for local execution.
    #[serde(default)]
    pub max_context: Option<usize>,
}

impl Default for LocalBackendConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            default_model: None,
            model_path: None,
            models_dir: None,
            max_context: None,
        }
    }
}

/// Strongly-typed remote API provider classification (`docs/design/serve.md` §17).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RemoteProviderKind {
    /// Automatically detect protocol from endpoint URL and API key prefix (`AQ.` / `AIza` / `sk-`).
    #[default]
    Auto,
    /// Native Google Gemini REST/SSE (`:streamGenerateContent?alt=sse`).
    #[serde(alias = "google")]
    Gemini,
    /// Google Gemini OpenAI-compatible (`/v1beta/openai/chat/completions`).
    GeminiOpenAi,
    /// `OpenAI` API (`https://api.openai.com/v1/chat/completions`).
    #[serde(alias = "openai")]
    OpenAi,
    /// `OpenRouter` API (`https://openrouter.ai/api/v1/chat/completions`).
    #[serde(alias = "openrouter")]
    OpenRouter,
    /// Groq API (`https://api.groq.com/openai/v1/chat/completions`).
    Groq,
    /// `DeepSeek` API (`https://api.deepseek.com/v1/chat/completions`).
    #[serde(alias = "deepseek")]
    DeepSeek,
    /// Anthropic API.
    Anthropic,
    /// Self-hosted `flm-serve` or peer Flutter App instance (`/v1/chat/completions` + `/mcp`).
    #[serde(
        alias = "flm-serve",
        alias = "flm_serve",
        alias = "remote",
        alias = "peer"
    )]
    FlmServe,
    /// Custom OpenAI-compatible HTTP/SSE endpoint.
    Custom,
}

impl RemoteProviderKind {
    /// Canonical lowercase identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gemini => "gemini",
            Self::GeminiOpenAi => "gemini_openai",
            Self::OpenAi => "openai",
            Self::OpenRouter => "openrouter",
            Self::Groq => "groq",
            Self::DeepSeek => "deepseek",
            Self::Anthropic => "anthropic",
            Self::FlmServe => "flm_serve",
            Self::Custom => "custom",
        }
    }

    /// Canonical default HTTP/HTTPS endpoint URL for this provider.
    #[must_use]
    pub const fn default_endpoint(self) -> &'static str {
        match self {
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
            Self::GeminiOpenAi => {
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            }
            Self::OpenAi => "https://api.openai.com/v1/chat/completions",
            Self::OpenRouter => "https://openrouter.ai/api/v1/chat/completions",
            Self::Groq => "https://api.groq.com/openai/v1/chat/completions",
            Self::DeepSeek => "https://api.deepseek.com/v1/chat/completions",
            Self::Anthropic => "https://api.anthropic.com/v1/messages",
            Self::Auto | Self::FlmServe => "http://127.0.0.1:8080/v1/chat/completions",
            Self::Custom => "",
        }
    }

    /// Standard environment / `.env` / `agent.local.toml` variable names for this provider's API key.
    #[must_use]
    pub const fn default_env_vars(self) -> &'static [&'static str] {
        match self {
            Self::Gemini | Self::GeminiOpenAi => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            Self::OpenAi => &["OPENAI_API_KEY"],
            Self::OpenRouter => &["OPENROUTER_API_KEY"],
            Self::Groq => &["GROQ_API_KEY"],
            Self::DeepSeek => &["DEEPSEEK_API_KEY"],
            Self::Anthropic => &["ANTHROPIC_API_KEY"],
            Self::Auto | Self::FlmServe | Self::Custom => {
                &["FLM_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"]
            }
        }
    }

    /// Parses a provider token string into [`RemoteProviderKind`].
    #[must_use]
    pub fn parse_token(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Self::Auto,
            "gemini" | "google" => Self::Gemini,
            "gemini_openai" | "gemini-openai" => Self::GeminiOpenAi,
            "openai" => Self::OpenAi,
            "openrouter" => Self::OpenRouter,
            "groq" => Self::Groq,
            "deepseek" => Self::DeepSeek,
            "anthropic" => Self::Anthropic,
            "flm_serve" | "flm-serve" | "peer" | "remote" => Self::FlmServe,
            _ => Self::Custom,
        }
    }
}

/// Remote API backend configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct RemoteBackendConfig {
    /// Backend identifier (e.g. "gemini", "openai", "openrouter", "`flm_serve`", "custom").
    pub id: String,
    /// Optional provider protocol ("gemini", "openai", "openrouter", "`flm_serve`", "custom").
    #[serde(default)]
    pub provider: Option<String>,
    /// Remote HTTP/HTTPS or WebSocket endpoint URI (optional when `provider` has a canonical default).
    #[serde(default)]
    pub endpoint: String,
    /// API credential reference pointer (`env:VAR` or `keychain:KEY`).
    #[serde(default)]
    pub api_key_ref: Option<SecretRef>,
    /// Direct API key string or `env:VAR` (e.g. `"env:GEMINI_API_KEY"`).
    #[serde(default)]
    pub api_key: Option<String>,
    /// Explicit default model identifier for this remote backend.
    #[serde(default)]
    pub default_model: Option<String>,
    /// Model identifiers exposed by this backend.
    #[serde(default)]
    pub models: Vec<String>,
    /// Maximum concurrent runs allowed on this backend.
    #[serde(default)]
    pub max_concurrent_runs: Option<usize>,
}

impl RemoteBackendConfig {
    /// Resolves the strongly-typed [`RemoteProviderKind`] from `provider`, `id`, `endpoint`, and key format.
    #[must_use]
    pub fn resolved_provider_kind(&self) -> RemoteProviderKind {
        if let Some(p) = self
            .provider
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let kind = RemoteProviderKind::parse_token(p);
            if kind != RemoteProviderKind::Auto {
                return kind;
            }
        }
        let id_kind = RemoteProviderKind::parse_token(&self.id);
        if !matches!(
            id_kind,
            RemoteProviderKind::Auto | RemoteProviderKind::Custom | RemoteProviderKind::FlmServe
        ) {
            return id_kind;
        }
        if self.endpoint.contains("generativelanguage.googleapis.com")
            || self
                .api_key
                .as_deref()
                .is_some_and(|k| k.starts_with("AQ.") || k.starts_with("AIza"))
        {
            if self.endpoint.contains("/openai/") {
                RemoteProviderKind::GeminiOpenAi
            } else {
                RemoteProviderKind::Gemini
            }
        } else if self.endpoint.contains("api.openai.com") {
            RemoteProviderKind::OpenAi
        } else if self.endpoint.contains("openrouter.ai") {
            RemoteProviderKind::OpenRouter
        } else {
            id_kind
        }
    }

    /// Resolves the effective provider string (`"gemini"`, `"openai"`, `"openrouter"`, `"flm_serve"`, etc.).
    #[must_use]
    pub fn resolved_provider(&self) -> &str {
        self.resolved_provider_kind().as_str()
    }

    /// Resolves the effective HTTP/HTTPS endpoint URL, filling in canonical defaults when omitted.
    #[must_use]
    pub fn resolved_endpoint(&self) -> String {
        let trimmed = self.endpoint.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
            return trimmed.to_owned();
        }
        self.resolved_provider_kind().default_endpoint().to_owned()
    }

    /// Resolves the API key from `api_key`, `api_key_ref`, process env, or gitignored `.env` / `agent.local.toml`.
    #[must_use]
    pub fn resolve_api_key(&self) -> Option<String> {
        if let Some(raw) = self
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(env_var) = raw.strip_prefix("env:") {
                if let Some(val) =
                    crate::secrets::resolve_secret_from_env_or_local_files(env_var.trim())
                {
                    return Some(val);
                }
            } else {
                return Some(raw.to_owned());
            }
        }
        if let Some(secret_ref) = &self.api_key_ref
            && let Ok(Some(val)) = secret_ref.resolve()
            && !val.trim().is_empty()
        {
            return Some(val);
        }
        for var_name in self.resolved_provider_kind().default_env_vars() {
            if let Some(val) = crate::secrets::resolve_secret_from_env_or_local_files(var_name) {
                return Some(val);
            }
        }
        None
    }

    /// Resolves the explicitly configured default model identifier (`default_model` or first `models` entry),
    /// returning `None` when no model was configured.
    #[must_use]
    pub fn resolved_default_model(&self) -> Option<&str> {
        if let Some(m) = self
            .default_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(m);
        }
        self.models
            .first()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
    }

    /// Requires an explicitly configured default model identifier (`default_model` or `models[0]`),
    /// failing loudly with [`ConfigError::InvalidValue`] if omitted.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] when neither `default_model` nor a non-empty `models` entry is configured.
    pub fn require_default_model(&self) -> Result<&str, ConfigError> {
        self.resolved_default_model().ok_or_else(|| {
            let backend_label = if self.id.trim().is_empty() {
                self.resolved_provider()
            } else {
                self.id.trim()
            };
            ConfigError::InvalidValue {
                key: format!("backends.remote[{backend_label}].default_model"),
                value: String::new(),
                expected: "an explicit remote model identifier (`default_model = \"<model-id>\"` in config or `--remote-model <model-id>` on the CLI)".to_owned(),
            }
        })
    }
}

/// Backends configuration section in `agent.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackendsConfig {
    /// Local model inference configuration.
    #[serde(default)]
    pub local: LocalBackendConfig,
    /// List of configured remote API backends.
    #[serde(default)]
    pub remote: Vec<RemoteBackendConfig>,
}

/// Model routing section in `agent.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingConfig {
    /// Default backend identifier (e.g. "local").
    #[serde(default = "default_routing_target")]
    pub default: String,
    /// Backend used for cheap, background title generation.
    #[serde(default = "default_routing_target")]
    pub title_generation: String,
    /// Context token threshold above which user confirmation is asked before remote routing.
    #[serde(default = "default_long_context_threshold")]
    pub long_context_threshold_tokens: usize,
    /// Fallback strategy when local model is unavailable.
    #[serde(default)]
    pub on_local_unavailable: FallbackAction,
    /// Explicit user-configured allowlist of models permitted for per-message and inter-agent selection.
    #[serde(default = "default_allowed_models")]
    pub allowed_models: Vec<String>,
}

const fn default_allowed_models() -> Vec<String> {
    Vec::new()
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            default: default_routing_target(),
            title_generation: default_routing_target(),
            long_context_threshold_tokens: default_long_context_threshold(),
            on_local_unavailable: FallbackAction::Ask,
            allowed_models: default_allowed_models(),
        }
    }
}
