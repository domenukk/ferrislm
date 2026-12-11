//! Remote HTTP/SSE model specifications (`OpenAI`, Anthropic, Ollama, vLLM, `flm-serve`).

use std::{collections::BTreeMap, fmt, time::Duration};

use serde::{Deserialize, Serialize};

use super::{
    ENV_GEMINI_API_KEYS, GenerationConfig, ModelSpec, PROXY_MANAGED_AUTH_SENTINEL, ThinkingLevel,
    strip_custom_model_prefix,
};

/// Canonical `OpenAI` `/v1/chat/completions` URL.
pub const OPENAI_CHAT_COMPLETIONS_URL: &str = "https://api.openai.com/v1/chat/completions";

/// Canonical Anthropic `/v1/messages` URL.
pub const ANTHROPIC_MESSAGES_URL: &str = "https://api.anthropic.com/v1/messages";

/// Default remote context window in tokens (128k).
pub const DEFAULT_REMOTE_CONTEXT_LENGTH: u32 = 131_072;

/// Default TCP/TLS connection timeout in milliseconds (10 seconds).
pub const DEFAULT_REMOTE_CONNECT_TIMEOUT_MS: u64 = 10_000;

/// Default TCP/TLS connection timeout for remote model endpoints (10 seconds).
pub const DEFAULT_REMOTE_CONNECT_TIMEOUT: Duration =
    Duration::from_millis(DEFAULT_REMOTE_CONNECT_TIMEOUT_MS);

/// Default per-chunk stream idle timeout in milliseconds (3 minutes).
pub const DEFAULT_REMOTE_IDLE_TIMEOUT_MS: u64 = 180_000;

/// Default per-chunk stream idle timeout for remote model endpoints (3 minutes).
pub const DEFAULT_REMOTE_IDLE_TIMEOUT: Duration = Duration::from_mins(3);

/// Environment variable name checked for `OpenAI` API keys.
pub const ENV_OPENAI_API_KEY: &str = "OPENAI_API_KEY";

/// Environment variable name checked for Anthropic API keys.
pub const ENV_ANTHROPIC_API_KEY: &str = "ANTHROPIC_API_KEY";

const REDACTED_SECRET_LABEL: &str = "[REDACTED]";

/// Wire protocol spoken by a remote HTTP/SSE model endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteProtocol {
    /// Automatically detect `GeminiNative`, `AnthropicMessages`, or `OpenAiCompatible` from URL and API key.
    #[default]
    Auto,
    /// `OpenAI` `/v1/chat/completions` SSE protocol (`OpenAI`, vLLM, Ollama, `flm-serve`, `OpenRouter`, Groq, `DeepSeek`).
    OpenAiCompatible,
    /// Google Gemini Native REST/SSE (`:streamGenerateContent?alt=sse`).
    GeminiNative,
    /// Anthropic Messages REST/SSE (`/v1/messages`).
    AnthropicMessages,
}

impl RemoteProtocol {
    /// Resolves `Auto` into a concrete wire protocol given `endpoint_url` and `api_key`.
    #[must_use]
    pub fn resolve(self, endpoint_url: &str, api_key: Option<&str>) -> Self {
        match self {
            Self::OpenAiCompatible => Self::OpenAiCompatible,
            Self::GeminiNative => Self::GeminiNative,
            Self::AnthropicMessages => Self::AnthropicMessages,
            Self::Auto => {
                let lower = endpoint_url.trim().to_ascii_lowercase();
                if lower.contains("api.anthropic.com")
                    || lower.ends_with("/v1/messages")
                    || lower.ends_with("/messages")
                    || api_key.is_some_and(|k| k.trim().starts_with("sk-ant-"))
                {
                    Self::AnthropicMessages
                } else if lower.contains("/openai") || lower.contains("/chat/completions") {
                    Self::OpenAiCompatible
                } else if lower.contains("streamgeneratecontent")
                    || lower.contains("generatecontent")
                    || lower.contains("generativelanguage.googleapis.com")
                    || api_key.is_some_and(|k| k.starts_with("AQ.") || k.starts_with("AIza"))
                {
                    Self::GeminiNative
                } else {
                    Self::OpenAiCompatible
                }
            }
        }
    }
}

/// Programmatic specification for a remote HTTP/HTTPS SSE model endpoint
/// (`OpenAI`, Gemini, Anthropic, Ollama, vLLM, `OpenRouter`, `flm-serve`).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct RemoteModelSpec {
    /// Base URL or full SSE endpoint URL.
    pub endpoint_url: String,
    /// Remote model identifier (e.g. `"gemini-2.5-pro"`, `"gpt-4o"`, `"claude-sonnet-4-5"`).
    pub model_id: String,
    /// Wire protocol (`Auto`, `OpenAiCompatible`, `GeminiNative`, `AnthropicMessages`).
    #[serde(default)]
    pub protocol: RemoteProtocol,
    /// Optional API key / Bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// Optional environment variable name from which to resolve the API key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Additional custom HTTP headers included on every request.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Advertised context window in tokens.
    #[serde(default = "default_remote_context_len")]
    pub context_length: u32,
    /// Whether the remote model supports chain-of-thought reasoning.
    #[serde(default = "default_true")]
    pub supports_reasoning: bool,
    /// Whether the remote model supports tool calling.
    #[serde(default = "default_true")]
    pub supports_tools: bool,
    /// Default generation parameters (`thinking_level`, `temperature`, `top_p`, `max_output_tokens`).
    #[serde(default)]
    pub generation: GenerationConfig,
    /// TCP/TLS connection timeout in milliseconds.
    #[serde(default = "default_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
    /// Per-chunk stream idle timeout in milliseconds.
    #[serde(default = "default_idle_timeout_ms")]
    pub idle_timeout_ms: u64,
    /// Optional explicit override indicating whether this endpoint is an `flm-serve` instance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flm_serve: Option<bool>,
}

const fn default_remote_context_len() -> u32 {
    DEFAULT_REMOTE_CONTEXT_LENGTH
}

const fn default_true() -> bool {
    true
}

const fn default_connect_timeout_ms() -> u64 {
    DEFAULT_REMOTE_CONNECT_TIMEOUT_MS
}

const fn default_idle_timeout_ms() -> u64 {
    DEFAULT_REMOTE_IDLE_TIMEOUT_MS
}

impl fmt::Debug for RemoteModelSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteModelSpec")
            .field("endpoint_url", &self.endpoint_url)
            .field("model_id", &self.model_id)
            .field("protocol", &self.protocol)
            .field(
                "api_key",
                &self.api_key.is_some().then_some(REDACTED_SECRET_LABEL),
            )
            .field("api_key_env", &self.api_key_env)
            .field("headers_count", &self.headers.len())
            .field("context_length", &self.context_length)
            .field("supports_reasoning", &self.supports_reasoning)
            .field("supports_tools", &self.supports_tools)
            .field("generation", &self.generation)
            .field("connect_timeout_ms", &self.connect_timeout_ms)
            .field("idle_timeout_ms", &self.idle_timeout_ms)
            .field("flm_serve", &self.flm_serve)
            .finish()
    }
}

impl RemoteModelSpec {
    /// Creates a new `RemoteModelSpec` for `endpoint_url` and `model_id`.
    #[must_use]
    pub fn new(endpoint_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        let raw_model = model_id.into();
        let clean_model = strip_custom_model_prefix(&raw_model).to_owned();
        Self {
            endpoint_url: endpoint_url.into(),
            model_id: clean_model,
            protocol: RemoteProtocol::Auto,
            api_key: None,
            api_key_env: None,
            headers: BTreeMap::new(),
            context_length: DEFAULT_REMOTE_CONTEXT_LENGTH,
            supports_reasoning: true,
            supports_tools: true,
            generation: GenerationConfig::default(),
            connect_timeout_ms: default_connect_timeout_ms(),
            idle_timeout_ms: default_idle_timeout_ms(),
            flm_serve: None,
        }
    }

    /// Creates a pre-configured `OpenAI` `/v1/chat/completions` model spec.
    #[must_use]
    pub fn openai(model_id: impl Into<String>) -> Self {
        Self::new(OPENAI_CHAT_COMPLETIONS_URL, model_id)
            .with_protocol(RemoteProtocol::OpenAiCompatible)
            .with_api_key_env(ENV_OPENAI_API_KEY)
            .with_flm_serve(false)
    }

    /// Creates a pre-configured OpenAI-compatible model spec for custom base URLs
    /// (vLLM, Ollama `http://127.0.0.1:11434/v1`, `flm-serve`, `OpenRouter`, Groq, `DeepSeek`).
    #[must_use]
    pub fn openai_compatible(base_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self::new(base_url, model_id).with_protocol(RemoteProtocol::OpenAiCompatible)
    }

    /// Creates a pre-configured Anthropic `/v1/messages` model spec.
    #[must_use]
    pub fn anthropic(model_id: impl Into<String>) -> Self {
        Self::new(ANTHROPIC_MESSAGES_URL, model_id)
            .with_protocol(RemoteProtocol::AnthropicMessages)
            .with_api_key_env(ENV_ANTHROPIC_API_KEY)
            .with_flm_serve(false)
    }

    /// Resolves the effective API key from `self.api_key`, `self.api_key_env`, or provider environment variables.
    #[must_use]
    pub fn resolve_api_key(&self) -> Option<String> {
        if let Some(ref key) = self.api_key {
            let trimmed = key.trim();
            if !trimmed.is_empty() {
                if let Some(env_name) = trimmed.strip_prefix("env:") {
                    return super::super::env_var(env_name.trim());
                }
                return Some(trimmed.to_owned());
            }
        }
        if let Some(ref env_name) = self.api_key_env
            && let Some(val) = super::super::env_var(env_name.trim())
            && !val.trim().is_empty()
        {
            return Some(val.trim().to_owned());
        }
        let resolved_proto = self.protocol.resolve(&self.endpoint_url, None);
        match resolved_proto {
            RemoteProtocol::GeminiNative => {
                for &k in ENV_GEMINI_API_KEYS {
                    if let Some(val) = super::super::env_var(k)
                        && !val.trim().is_empty()
                    {
                        return Some(val.trim().to_owned());
                    }
                }
                if self.endpoint_url.starts_with("http://127.0.0.1")
                    || self.endpoint_url.starts_with("http://localhost")
                {
                    return Some(PROXY_MANAGED_AUTH_SENTINEL.to_owned());
                }
                None
            }
            RemoteProtocol::AnthropicMessages => super::super::env_var(ENV_ANTHROPIC_API_KEY)
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty()),
            RemoteProtocol::OpenAiCompatible | RemoteProtocol::Auto => {
                super::super::env_var(ENV_OPENAI_API_KEY)
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            }
        }
    }

    /// Updates the API key in place without cloning `RemoteModelSpec`.
    pub fn set_api_key(&mut self, api_key: impl Into<String>) {
        self.api_key = Some(api_key.into());
    }

    /// Updates the base/endpoint URL in place without cloning `RemoteModelSpec`.
    pub fn set_base_url(&mut self, url: impl Into<String>) {
        self.endpoint_url = url.into();
    }

    /// Updates the wire protocol in place.
    pub const fn set_protocol(&mut self, protocol: RemoteProtocol) {
        self.protocol = protocol;
    }

    /// Updates the TCP/TLS connection timeout in place.
    pub fn set_connect_timeout(&mut self, timeout: Duration) {
        self.connect_timeout_ms =
            u64::try_from(timeout.as_millis()).unwrap_or(DEFAULT_REMOTE_CONNECT_TIMEOUT_MS);
    }

    /// Updates the per-chunk stream idle timeout in place.
    pub fn set_idle_timeout(&mut self, timeout: Duration) {
        self.idle_timeout_ms =
            u64::try_from(timeout.as_millis()).unwrap_or(DEFAULT_REMOTE_IDLE_TIMEOUT_MS);
    }

    /// Sets an API key.
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.set_api_key(api_key);
        self
    }

    /// Sets the environment variable name used to look up the API key.
    #[must_use]
    pub fn with_api_key_env(mut self, env_var: impl Into<String>) -> Self {
        self.api_key_env = Some(env_var.into());
        self
    }

    /// Overrides the base/endpoint URL.
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.set_base_url(url);
        self
    }

    /// Sets the wire protocol (`OpenAiCompatible`, `GeminiNative`, `AnthropicMessages`, `Auto`).
    #[must_use]
    pub const fn with_protocol(mut self, protocol: RemoteProtocol) -> Self {
        self.set_protocol(protocol);
        self
    }

    /// Inserts a custom HTTP header sent with every request to this endpoint.
    #[must_use]
    pub fn with_header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(key.into(), value.into());
        self
    }

    /// Sets the context window length in tokens.
    #[must_use]
    pub const fn with_context_length(mut self, tokens: u32) -> Self {
        self.context_length = tokens;
        self
    }

    /// Sets whether this model supports reasoning tokens.
    #[must_use]
    pub const fn with_supports_reasoning(mut self, supports: bool) -> Self {
        self.supports_reasoning = supports;
        self
    }

    /// Sets whether this model supports tool calling.
    #[must_use]
    pub const fn with_supports_tools(mut self, supports: bool) -> Self {
        self.supports_tools = supports;
        self
    }

    /// Sets the thinking level.
    #[must_use]
    pub const fn with_thinking_level(mut self, level: ThinkingLevel) -> Self {
        self.generation.thinking_level = Some(level);
        self
    }

    /// Sets the sampling temperature.
    #[must_use]
    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.generation.temperature = Some(temperature);
        self
    }

    /// Sets the nucleus sampling `top_p`.
    #[must_use]
    pub const fn with_top_p(mut self, top_p: f32) -> Self {
        self.generation.top_p = Some(top_p);
        self
    }

    /// Sets the maximum output tokens per generation request.
    #[must_use]
    pub const fn with_max_output_tokens(mut self, max_tokens: u32) -> Self {
        self.generation.max_output_tokens = Some(max_tokens);
        self
    }

    /// Sets the TCP/TLS connection establishment timeout.
    #[must_use]
    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.set_connect_timeout(timeout);
        self
    }

    /// Sets the per-chunk stream idle timeout.
    #[must_use]
    pub fn with_idle_timeout(mut self, timeout: Duration) -> Self {
        self.set_idle_timeout(timeout);
        self
    }

    /// Explicitly marks whether this remote model endpoint targets an `flm-serve` instance.
    pub const fn set_flm_serve(&mut self, enabled: bool) {
        self.flm_serve = Some(enabled);
    }

    /// Explicitly marks whether this remote model endpoint targets an `flm-serve` instance.
    #[must_use]
    pub const fn with_flm_serve(mut self, enabled: bool) -> Self {
        self.flm_serve = Some(enabled);
        self
    }
}

impl ModelSpec {
    /// Defines a remote HTTP/HTTPS SSE model at `endpoint_url` with `model_id`.
    #[must_use]
    pub fn remote(endpoint_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self::Remote(RemoteModelSpec::new(endpoint_url, model_id))
    }

    /// Defines a remote `OpenAI` `/v1/chat/completions` model.
    #[must_use]
    pub fn openai(model_id: impl Into<String>) -> Self {
        Self::Remote(RemoteModelSpec::openai(model_id))
    }

    /// Defines a remote OpenAI-compatible model (vLLM, Ollama, `flm-serve`, `OpenRouter`, Groq, `DeepSeek`).
    #[must_use]
    pub fn openai_compatible(base_url: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self::Remote(RemoteModelSpec::openai_compatible(base_url, model_id))
    }

    /// Defines a remote Anthropic `/v1/messages` model.
    #[must_use]
    pub fn anthropic(model_id: impl Into<String>) -> Self {
        Self::Remote(RemoteModelSpec::anthropic(model_id))
    }
}
