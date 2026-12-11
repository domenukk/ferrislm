//! Programmatic model definitions (`ModelSpec`, `ModelTransport`, `LocalModelSpec`, `HubModelSpec`, `RemoteModelSpec`).
//!
//! Also provides `agy-bridge`-compatible model configuration (`GeminiConfig`, `ModelConfig`,
//! `ModelEntry`, `GenerationConfig`, `ThinkingLevel`, `ServiceTier`).

use std::{fmt, path::PathBuf, sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};

use crate::backend::InferenceBackend;

/// Gemini, Vertex, and local proxy model definitions and builders.
pub mod gemini;
/// Remote HTTP/SSE model definitions (`OpenAI`, Anthropic, Ollama, vLLM, `flm-serve`).
pub mod remote;

pub use gemini::{
    CANDIDATE_LOCAL_PROXY_PORTS, DEFAULT_LOCAL_PROXY_URL, ENV_GEMINI_API_KEYS,
    ENV_LOCAL_PROXY_URLS, GEMINI_V1BETA_BASE_URL, GeminiConfig, GenerationConfig,
    LOCAL_PROXY_PROBE_TIMEOUT, ModelConfig, ModelEntry, PROXY_MANAGED_AUTH_SENTINEL, ServiceTier,
    ThinkingLevel, discover_healthy_local_proxy, probe_local_proxy_port, strip_custom_model_prefix,
};
pub use remote::{
    ANTHROPIC_MESSAGES_URL, DEFAULT_REMOTE_CONNECT_TIMEOUT, DEFAULT_REMOTE_CONNECT_TIMEOUT_MS,
    DEFAULT_REMOTE_CONTEXT_LENGTH, DEFAULT_REMOTE_IDLE_TIMEOUT, DEFAULT_REMOTE_IDLE_TIMEOUT_MS,
    ENV_ANTHROPIC_API_KEY, ENV_OPENAI_API_KEY, OPENAI_CHAT_COMPLETIONS_URL, RemoteModelSpec,
    RemoteProtocol,
};

const DEFAULT_LOCAL_MODEL_ID: &str = "local_model";

/// Transport category backing a [`ModelSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTransport {
    /// Local weights loaded from a filesystem directory or `.gguf` file.
    LocalWeights,
    /// Weights resolved (and downloaded on cache miss) from Hugging Face Hub.
    HubDownload,
    /// Remote HTTP/HTTPS SSE endpoint (`OpenAI`, Gemini, Anthropic, Ollama, vLLM, `flm-serve`).
    RemoteHttp,
    /// Pre-constructed in-process [`InferenceBackend`] handle.
    CustomBackend,
}

impl ModelTransport {
    /// Canonical lowercase label for this transport kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LocalWeights => "local_weights",
            Self::HubDownload => "hub_download",
            Self::RemoteHttp => "remote_http",
            Self::CustomBackend => "custom_backend",
        }
    }
}

impl fmt::Display for ModelTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Preferred hardware compute backend when mounting local model weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeDevicePreference {
    /// Automatically select the fastest available GPU/NPU backend (Vulkan -> Wgpu/Metal -> CPU).
    #[default]
    Auto,
    /// Vulkan compute backend (`ash` Vulkan 1.2+).
    Vulkan,
    /// WebGPU / Metal / DX12 compute backend (`wgpu`).
    Wgpu,
    /// Host CPU reference backend.
    Cpu,
}

/// Programmatic specification for loading model weights from a local filesystem path
/// (directory containing `config.json` + `.safetensors` shards, or a `.gguf` file).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalModelSpec {
    /// Path to the local model directory or `.gguf` file.
    pub path: PathBuf,
    /// Optional logical model identifier override (defaults to the directory/file stem).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Optional model architecture override (e.g. `"qwen3"`, `"llama"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    /// Preferred hardware compute backend (`Auto`, `Vulkan`, `Wgpu`, `Cpu`).
    #[serde(default)]
    pub device: ComputeDevicePreference,
    /// Optional context length override in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
    /// Optional MoE / KV slot capacity override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_slots: Option<usize>,
    /// Generation parameters applied by default for this model.
    #[serde(default)]
    pub generation: GenerationConfig,
}

impl LocalModelSpec {
    /// Creates a new `LocalModelSpec` pointing to `path`.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            model_id: None,
            architecture: None,
            device: ComputeDevicePreference::Auto,
            context_length: None,
            max_slots: None,
            generation: GenerationConfig::default(),
        }
    }

    /// Resolves the logical model identifier from `model_id` or `path` file name.
    #[must_use]
    pub fn resolved_model_id(&self) -> String {
        if let Some(ref id) = self.model_id
            && !id.trim().is_empty()
        {
            return id.trim().to_owned();
        }
        self.path
            .file_stem()
            .or_else(|| self.path.file_name())
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_LOCAL_MODEL_ID)
            .to_owned()
    }

    /// Sets a logical model ID override.
    #[must_use]
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = Some(model_id.into());
        self
    }

    /// Sets a model architecture override (e.g. `"qwen3"`, `"llama"`).
    #[must_use]
    pub fn with_architecture(mut self, arch: impl Into<String>) -> Self {
        self.architecture = Some(arch.into());
        self
    }

    /// Sets the preferred hardware compute device (`Auto`, `Vulkan`, `Wgpu`, `Cpu`).
    #[must_use]
    pub const fn with_device(mut self, device: ComputeDevicePreference) -> Self {
        self.device = device;
        self
    }

    /// Sets the context window length in tokens.
    #[must_use]
    pub const fn with_context_length(mut self, tokens: u32) -> Self {
        self.context_length = Some(tokens);
        self
    }

    /// Sets the maximum LRU slot count.
    #[must_use]
    pub const fn with_max_slots(mut self, slots: usize) -> Self {
        self.max_slots = Some(slots);
        self
    }

    /// Sets generation parameters for this local model.
    #[must_use]
    pub const fn with_generation(mut self, generation: GenerationConfig) -> Self {
        self.generation = generation;
        self
    }
}

/// Programmatic specification for loading (and auto-downloading if needed) a model from
/// Hugging Face Hub or a known `ferrisLM` short alias (e.g. `"qwen3.5-4b"`, `"edge0-8b"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HubModelSpec {
    /// Repository ID (`"owner/repo"`) or short alias (`"qwen3.5-0.8b"`).
    pub repo_or_alias: String,
    /// Optional local directory where downloaded checkpoints are cached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_dir: Option<PathBuf>,
    /// Optional Hugging Face Hub mirror base URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// Optional environment variable name holding the Hugging Face Hub Bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_env: Option<String>,
    /// Preferred hardware compute backend (`Auto`, `Vulkan`, `Wgpu`, `Cpu`).
    #[serde(default)]
    pub device: ComputeDevicePreference,
    /// Optional context window override in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u32>,
    /// Optional MoE / KV slot capacity override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_slots: Option<usize>,
    /// Generation parameters applied by default for this model.
    #[serde(default)]
    pub generation: GenerationConfig,
}

impl HubModelSpec {
    /// Creates a new `HubModelSpec` for `repo_or_alias`.
    #[must_use]
    pub fn new(repo_or_alias: impl Into<String>) -> Self {
        Self {
            repo_or_alias: repo_or_alias.into(),
            cache_dir: None,
            endpoint: None,
            token_env: None,
            device: ComputeDevicePreference::Auto,
            context_length: None,
            max_slots: None,
            generation: GenerationConfig::default(),
        }
    }

    /// Sets the local cache directory where weights are stored/downloaded.
    #[must_use]
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// Sets a custom Hugging Face Hub mirror endpoint URL.
    #[must_use]
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }

    /// Sets the environment variable name used to read the Hub token.
    #[must_use]
    pub fn with_token_env(mut self, env_var_name: impl Into<String>) -> Self {
        self.token_env = Some(env_var_name.into());
        self
    }

    /// Sets the preferred hardware compute device.
    #[must_use]
    pub const fn with_device(mut self, device: ComputeDevicePreference) -> Self {
        self.device = device;
        self
    }

    /// Sets the context window length in tokens.
    #[must_use]
    pub const fn with_context_length(mut self, tokens: u32) -> Self {
        self.context_length = Some(tokens);
        self
    }

    /// Sets the maximum LRU slot count.
    #[must_use]
    pub const fn with_max_slots(mut self, slots: usize) -> Self {
        self.max_slots = Some(slots);
        self
    }
}

/// Wrapper around an in-memory `Arc<dyn InferenceBackend>` allowing it to be stored inside [`ModelSpec`].
#[derive(Clone)]
pub struct CustomBackendSpec {
    /// The custom inference backend instance.
    pub backend: Arc<dyn InferenceBackend>,
}

impl fmt::Debug for CustomBackendSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomBackendSpec")
            .field("model_id", &self.backend.model_id())
            .field("caps", &self.backend.caps())
            .finish()
    }
}

impl PartialEq for CustomBackendSpec {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.backend, &other.backend)
            || (self.backend.model_id() == other.backend.model_id()
                && self.backend.caps().max_context_length
                    == other.backend.caps().max_context_length
                && self.backend.caps().execution_path == other.backend.caps().execution_path)
    }
}

/// Unified programmatic model specification.
///
/// Supports local weight paths, Hugging Face Hub repositories, remote HTTP/SSE endpoints
/// (`OpenAI`, Gemini, Anthropic, Ollama, vLLM, `flm-serve`), and custom
/// [`InferenceBackend`] instances.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSpec {
    /// Load model weights from a local directory (`config.json` + `.safetensors`) or `.gguf` file.
    LocalPath(LocalModelSpec),
    /// Load (and auto-download if needed) a model from Hugging Face Hub or a known alias.
    Hub(HubModelSpec),
    /// Connect to a remote HTTP/HTTPS SSE model endpoint.
    Remote(RemoteModelSpec),
    /// Use a pre-constructed `Arc<dyn InferenceBackend>` instance.
    #[serde(skip)]
    Backend(CustomBackendSpec),
}

impl ModelSpec {
    /// Defines a local model loaded from a directory or `.gguf` file on disk.
    #[must_use]
    pub fn local_path(path: impl Into<PathBuf>) -> Self {
        Self::LocalPath(LocalModelSpec::new(path))
    }

    /// Defines a model loaded (and auto-downloaded if needed) from Hugging Face Hub or a short alias.
    #[must_use]
    pub fn hub(repo_or_alias: impl Into<String>) -> Self {
        Self::Hub(HubModelSpec::new(repo_or_alias))
    }

    /// Alias for [`Self::hub`].
    #[must_use]
    pub fn hub_repo(repo_or_alias: impl Into<String>) -> Self {
        Self::hub(repo_or_alias)
    }

    /// Wraps a custom `Arc<dyn InferenceBackend>` directly as a `ModelSpec`.
    #[must_use]
    pub fn backend(backend: Arc<dyn InferenceBackend>) -> Self {
        Self::Backend(CustomBackendSpec { backend })
    }

    /// Returns the [`ModelTransport`] category of this specification.
    #[must_use]
    pub const fn transport(&self) -> ModelTransport {
        match self {
            Self::LocalPath(_) => ModelTransport::LocalWeights,
            Self::Hub(_) => ModelTransport::HubDownload,
            Self::Remote(_) => ModelTransport::RemoteHttp,
            Self::Backend(_) => ModelTransport::CustomBackend,
        }
    }

    /// Returns the logical model identifier for this specification.
    #[must_use]
    pub fn model_id(&self) -> String {
        match self {
            Self::LocalPath(local) => local.resolved_model_id(),
            Self::Hub(hub) => hub.repo_or_alias.clone(),
            Self::Remote(remote) => remote.model_id.clone(),
            Self::Backend(custom) => custom.backend.model_id().to_owned(),
        }
    }

    /// Mutates the API key in place (`Remote` variant) without cloning `ModelSpec`.
    pub fn set_api_key(&mut self, api_key: impl Into<String>) {
        if let Self::Remote(r) = self {
            r.set_api_key(api_key);
        }
    }

    /// Mutates the base/endpoint URL in place (`Remote` and `Hub` variants) without cloning `ModelSpec`.
    pub fn set_base_url(&mut self, url: impl Into<String>) {
        match self {
            Self::Remote(r) => r.set_base_url(url),
            Self::Hub(h) => h.endpoint = Some(url.into()),
            Self::LocalPath(_) | Self::Backend(_) => {}
        }
    }

    /// Mutates the wire protocol in place (`Remote` variant).
    pub const fn set_protocol(&mut self, protocol: RemoteProtocol) {
        if let Self::Remote(r) = self {
            r.set_protocol(protocol);
        }
    }

    /// Mutates the context window length in place across `LocalPath`, `Hub`, and `Remote` specs.
    pub const fn set_context_length(&mut self, tokens: u32) {
        match self {
            Self::LocalPath(l) => l.context_length = Some(tokens),
            Self::Hub(h) => h.context_length = Some(tokens),
            Self::Remote(r) => r.context_length = tokens,
            Self::Backend(_) => {}
        }
    }

    /// Mutates the preferred hardware compute device in place across `LocalPath` and `Hub` specs.
    pub const fn set_device(&mut self, device: ComputeDevicePreference) {
        match self {
            Self::LocalPath(l) => l.device = device,
            Self::Hub(h) => h.device = device,
            Self::Remote(_) | Self::Backend(_) => {}
        }
    }

    /// Mutates the local cache directory in place (`Hub` variant).
    pub fn set_cache_dir(&mut self, dir: impl Into<PathBuf>) {
        if let Self::Hub(h) = self {
            h.cache_dir = Some(dir.into());
        }
    }

    /// Mutates the thinking level in place across `LocalPath`, `Hub`, and `Remote` specs.
    pub const fn set_thinking_level(&mut self, level: ThinkingLevel) {
        match self {
            Self::LocalPath(l) => l.generation.thinking_level = Some(level),
            Self::Hub(h) => h.generation.thinking_level = Some(level),
            Self::Remote(r) => r.generation.thinking_level = Some(level),
            Self::Backend(_) => {}
        }
    }

    /// Mutates the sampling temperature in place across `LocalPath`, `Hub`, and `Remote` specs.
    pub const fn set_temperature(&mut self, temperature: f32) {
        match self {
            Self::LocalPath(l) => l.generation.temperature = Some(temperature),
            Self::Hub(h) => h.generation.temperature = Some(temperature),
            Self::Remote(r) => r.generation.temperature = Some(temperature),
            Self::Backend(_) => {}
        }
    }

    /// Mutates the maximum output tokens in place across `LocalPath`, `Hub`, and `Remote` specs.
    pub const fn set_max_output_tokens(&mut self, max_tokens: u32) {
        match self {
            Self::LocalPath(l) => l.generation.max_output_tokens = Some(max_tokens),
            Self::Hub(h) => h.generation.max_output_tokens = Some(max_tokens),
            Self::Remote(r) => r.generation.max_output_tokens = Some(max_tokens),
            Self::Backend(_) => {}
        }
    }

    /// Mutates the remote connection and idle timeouts in place (`Remote` variant).
    pub fn set_timeout(&mut self, timeout: Duration) {
        if let Self::Remote(r) = self {
            r.set_connect_timeout(timeout);
            r.set_idle_timeout(timeout);
        }
    }

    /// Sets the API key (applies to `Remote` specs).
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.set_api_key(api_key);
        self
    }

    /// Sets the base URL (applies to `Remote` and `Hub` specs).
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.set_base_url(url);
        self
    }

    /// Sets the wire protocol (applies to `Remote` specs).
    #[must_use]
    pub const fn with_protocol(mut self, protocol: RemoteProtocol) -> Self {
        self.set_protocol(protocol);
        self
    }

    /// Sets the context window length in tokens.
    #[must_use]
    pub const fn with_context_length(mut self, tokens: u32) -> Self {
        self.set_context_length(tokens);
        self
    }

    /// Sets the preferred hardware compute device (applies to `LocalPath` and `Hub` specs).
    #[must_use]
    pub const fn with_device(mut self, device: ComputeDevicePreference) -> Self {
        self.set_device(device);
        self
    }

    /// Sets the local cache directory (applies to `Hub` specs).
    #[must_use]
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.set_cache_dir(dir);
        self
    }

    /// Sets the thinking level across `LocalPath`, `Hub`, and `Remote` specs.
    #[must_use]
    pub const fn with_thinking_level(mut self, level: ThinkingLevel) -> Self {
        self.set_thinking_level(level);
        self
    }

    /// Sets the sampling temperature across `LocalPath`, `Hub`, and `Remote` specs.
    #[must_use]
    pub const fn with_temperature(mut self, temperature: f32) -> Self {
        self.set_temperature(temperature);
        self
    }

    /// Sets the maximum output tokens per turn step.
    #[must_use]
    pub const fn with_max_output_tokens(mut self, max_tokens: u32) -> Self {
        self.set_max_output_tokens(max_tokens);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_spec_transport_and_in_place_mutation() {
        let mut remote = ModelSpec::openai("gpt-4o")
            .with_api_key("sk-initial")
            .with_thinking_level(ThinkingLevel::Low);
        assert_eq!(remote.transport(), ModelTransport::RemoteHttp);
        remote.set_base_url("http://127.0.0.1:8080/v1");
        remote.set_api_key("sk-updated");
        remote.set_thinking_level(ThinkingLevel::High);
        remote.set_temperature(0.25);
        remote.set_timeout(Duration::from_secs(42));
        if let ModelSpec::Remote(r) = &remote {
            assert_eq!(r.endpoint_url, "http://127.0.0.1:8080/v1");
            assert_eq!(r.api_key.as_deref(), Some("sk-updated"));
            assert_eq!(r.generation.thinking_level, Some(ThinkingLevel::High));
            assert_eq!(r.generation.temperature, Some(0.25));
            assert_eq!(r.connect_timeout_ms, 42_000);
            assert_eq!(r.idle_timeout_ms, 42_000);
        } else {
            panic!("expected ModelSpec::Remote, got: {remote:?}");
        }

        let local = ModelSpec::local_path("weights/edge0-8b.gguf");
        assert_eq!(local.transport(), ModelTransport::LocalWeights);
        assert_eq!(local.model_id(), "edge0-8b");

        let hub = ModelSpec::hub("qwen3.5-4b");
        assert_eq!(hub.transport(), ModelTransport::HubDownload);
        assert_eq!(hub.model_id(), "qwen3.5-4b");
    }

    #[test]
    fn custom_prefix_trim_and_remote_protocol_resolution() {
        assert_eq!(
            strip_custom_model_prefix("  custom-model-v1  "),
            "custom-model-v1"
        );
        assert_eq!(
            RemoteProtocol::Auto.resolve("https://api.anthropic.com/v1/messages", None),
            RemoteProtocol::AnthropicMessages
        );
        assert_eq!(
            RemoteProtocol::Auto.resolve(GEMINI_V1BETA_BASE_URL, None),
            RemoteProtocol::GeminiNative
        );
    }
}
