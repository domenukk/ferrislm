//! `AgyBridge`, `AgyBridgeBuilder`, and `AgentBuilder` for constructing embedded agents with
//! custom tools, middleware hooks, policy rules, and programmatic local/Hub/remote [`super::models::ModelSpec`]s.

use std::{
    collections::HashSet,
    future::{Ready, ready},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

/// Fluent [`AgentBuilder`] implementation.
pub mod builder;
/// Tool, policy, workspace, and saved-history initialization helpers.
pub mod registry_init;

pub use builder::AgentBuilder;
pub(crate) use registry_init::validate_conversation_id_for_path;

pub use super::handle::{Agent, AgentHandle, EmbeddedAgent};
use super::{
    config::{Hooks, SdkAgentConfig},
    models::ModelSpec,
    tools_ext::IntoAgentTools,
    types::Error,
};
use crate::{backend::InferenceBackend, registry::ToolRegistry};

/// Unique numeric identifier for an agent instance (`agy-bridge` `AgentId` compatibility).
pub type AgentId = u64;

const DEFAULT_CHANNEL_CAPACITY: usize = 256;
const DEFAULT_SHUTDOWN_TIMEOUT_SECS: u64 = 10;
const DEFAULT_MAX_CONSECUTIVE_MODEL_ERRORS: u32 = 3;
const DEFAULT_MAX_CONSECUTIVE_EMPTY_STEPS: u32 = 500;
const DEFAULT_STREAMING_CHANNEL_BUFFER: usize = 256;

static NEXT_AGENT_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn allocate_agent_id() -> AgentId {
    NEXT_AGENT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Log verbosity level for the runtime (`agy-bridge` `BackendLogLevel` compatibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackendLogLevel {
    /// Error-only logging.
    Error,
    /// Warning and error logging (default).
    #[default]
    Warn,
    /// Informational logging.
    Info,
    /// Debug protocol logging.
    Debug,
}

/// Runtime configuration for [`AgyBridge`] (`agy-bridge` `RuntimeConfig` compatibility).
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Command channel capacity.
    pub channel_capacity: usize,
    /// Graceful shutdown timeout.
    pub shutdown_timeout: Duration,
    /// Optional delay between successive agent chat calls.
    pub inter_agent_delay: Duration,
    /// Backend runtime log verbosity.
    pub backend_log_level: BackendLogLevel,
    /// Maximum consecutive model-quality errors before aborting a stream.
    pub max_consecutive_model_errors: Option<u32>,
    /// Maximum consecutive empty steps before aborting a stream.
    pub max_consecutive_empty_steps: Option<u32>,
    /// Per-channel buffer size for streaming responses.
    pub streaming_channel_buffer: Option<usize>,
    /// Optional harness binary path (accepted for `agy-bridge` builder parity).
    pub harness_binary_path: Option<PathBuf>,
    /// Optional default [`ModelSpec`] shared by agents created on this bridge.
    pub default_model_spec: Option<ModelSpec>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            channel_capacity: DEFAULT_CHANNEL_CAPACITY,
            shutdown_timeout: Duration::from_secs(DEFAULT_SHUTDOWN_TIMEOUT_SECS),
            inter_agent_delay: Duration::ZERO,
            backend_log_level: BackendLogLevel::Warn,
            max_consecutive_model_errors: Some(DEFAULT_MAX_CONSECUTIVE_MODEL_ERRORS),
            max_consecutive_empty_steps: Some(DEFAULT_MAX_CONSECUTIVE_EMPTY_STEPS),
            streaming_channel_buffer: Some(DEFAULT_STREAMING_CHANNEL_BUFFER),
            harness_binary_path: None,
            default_model_spec: None,
        }
    }
}

/// Primary entry point for creating agents (`agy-bridge` drop-in compatible).
#[derive(Clone, Debug, Default)]
pub struct AgyBridge {
    pub(crate) config: RuntimeConfig,
    pub(crate) active_count: Arc<AtomicUsize>,
}

/// Builder for constructing an [`AgyBridge`].
#[derive(Debug, Clone, Default)]
pub struct AgyBridgeBuilder {
    config: RuntimeConfig,
}

impl AgyBridgeBuilder {
    /// Sets the command channel capacity.
    #[must_use]
    pub const fn channel_capacity(mut self, capacity: usize) -> Self {
        self.config.channel_capacity = capacity;
        self
    }

    /// Sets the shutdown timeout.
    #[must_use]
    pub const fn shutdown_timeout(mut self, timeout: Duration) -> Self {
        self.config.shutdown_timeout = timeout;
        self
    }

    /// Sets the delay between successive agent turns.
    #[must_use]
    pub const fn inter_agent_delay(mut self, delay: Duration) -> Self {
        self.config.inter_agent_delay = delay;
        self
    }

    /// Sets the backend log verbosity level.
    #[must_use]
    pub const fn backend_log_level(mut self, level: BackendLogLevel) -> Self {
        self.config.backend_log_level = level;
        self
    }

    /// Replaces the entire [`RuntimeConfig`].
    #[must_use]
    pub fn runtime_config(mut self, config: RuntimeConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets the maximum consecutive model errors before aborting a turn.
    #[must_use]
    pub const fn max_consecutive_model_errors(mut self, limit: u32) -> Self {
        self.config.max_consecutive_model_errors = Some(limit);
        self
    }

    /// Sets the maximum consecutive empty steps before aborting a turn.
    #[must_use]
    pub const fn max_consecutive_empty_steps(mut self, limit: u32) -> Self {
        self.config.max_consecutive_empty_steps = Some(limit);
        self
    }

    /// Sets the streaming channel buffer size.
    #[must_use]
    pub const fn streaming_channel_buffer(mut self, size: usize) -> Self {
        self.config.streaming_channel_buffer = Some(size);
        self
    }

    /// Accepted for `agy-bridge` builder compatibility.
    #[must_use]
    pub fn harness_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.config.harness_binary_path = Some(path.into());
        self
    }

    /// Sets a default [`ModelSpec`] used by agents spawned on this bridge unless overridden.
    #[must_use]
    pub fn with_model_spec(mut self, spec: ModelSpec) -> Self {
        self.config.default_model_spec = Some(spec);
        self
    }

    /// Sets a default [`InferenceBackend`] used by agents spawned on this bridge unless overridden.
    #[must_use]
    pub fn with_backend(mut self, backend: Arc<dyn InferenceBackend>) -> Self {
        self.config.default_model_spec = Some(ModelSpec::backend(backend));
        self
    }

    /// Finalizes and returns the [`AgyBridge`].
    ///
    /// # Errors
    /// Returns [`Error`] if initialization fails.
    pub fn build(self) -> Result<AgyBridge, Error> {
        Ok(AgyBridge {
            config: self.config,
            active_count: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Alias for [`Self::build`] (`agy-bridge` `build_native` compatibility).
    ///
    /// # Errors
    /// Returns [`Error`] if initialization fails.
    pub fn build_native(self) -> Result<AgyBridge, Error> {
        self.build()
    }
}

impl AgyBridge {
    /// Creates a new `AgyBridge` with default runtime configuration.
    ///
    /// # Errors
    /// Returns [`Error`] if initialization fails.
    pub fn new() -> Result<Self, Error> {
        Self::builder().build()
    }

    /// Creates a new `AgyBridge` reading `.env` and environment variables.
    ///
    /// # Errors
    /// Returns [`Error`] if initialization fails.
    pub fn from_env() -> Result<Self, Error> {
        let dotenv_entries = super::load_dotenv().len();
        tracing::trace!(
            dotenv_entries,
            "loaded dotenv cache for AgyBridge::from_env"
        );
        Self::new()
    }

    /// Starts building a new [`AgyBridge`].
    #[must_use]
    pub fn builder() -> AgyBridgeBuilder {
        AgyBridgeBuilder::default()
    }

    /// Alias for [`Self::builder`] (`agy-bridge` `native_builder` compatibility).
    #[must_use]
    pub fn native_builder() -> AgyBridgeBuilder {
        Self::builder()
    }

    /// Begins building an [`AgentHandle`] with `config`.
    #[must_use]
    pub fn agent(&self, mut config: SdkAgentConfig) -> AgentBuilder {
        if config.model_spec.is_none()
            && let Some(ref default_spec) = self.config.default_model_spec
        {
            config.model_spec = Some(default_spec.clone());
        }
        AgentBuilder {
            bridge: Some(self.clone()),
            config,
            custom_registry: None,
            custom_tool_names: HashSet::new(),
            pending_reg_err: None,
            hooks: None,
            policy_handler: None,
        }
    }

    /// Creates and starts an [`AgentHandle`] with `config`.
    ///
    /// # Errors
    /// Returns [`Error`] if model loading or configuration validation fails.
    pub async fn create_agent(&self, config: SdkAgentConfig) -> Result<AgentHandle, Error> {
        Box::pin(self.agent(config).build()).await
    }

    /// Creates and starts an [`AgentHandle`] with a custom tool registry.
    ///
    /// # Errors
    /// Returns [`Error`] if tool registration or model loading fails.
    pub async fn create_agent_with_tools(
        &self,
        config: SdkAgentConfig,
        registry: impl IntoAgentTools,
    ) -> Result<AgentHandle, Error> {
        Box::pin(self.agent(config).tools(registry).build()).await
    }

    /// Creates and starts an [`AgentHandle`] with both a custom tool registry and [`Hooks`].
    ///
    /// # Errors
    /// Returns [`Error`] if tool registration or model loading fails.
    pub async fn create_agent_full(
        &self,
        config: SdkAgentConfig,
        registry: Option<ToolRegistry>,
        hooks: Option<Hooks>,
    ) -> Result<AgentHandle, Error> {
        let mut b = self.agent(config);
        if let Some(reg) = registry {
            b = b.tools(reg);
        }
        if let Some(h) = hooks {
            b = b.hooks(h);
        }
        Box::pin(b.build()).await
    }

    /// Creates and starts an [`AgentHandle`] with [`Hooks`] middleware.
    ///
    /// # Errors
    /// Returns [`Error`] if model loading fails.
    pub async fn create_agent_with_hooks(
        &self,
        config: SdkAgentConfig,
        hooks: Hooks,
    ) -> Result<AgentHandle, Error> {
        Box::pin(self.agent(config).hooks(hooks).build()).await
    }

    /// Convenience shorthand for `self.agent(AgentConfig::default())`.
    #[must_use]
    pub fn default_agent(&self) -> AgentBuilder {
        self.agent(SdkAgentConfig::default())
    }

    /// Returns the number of currently active (non-shut-down) agents created on this bridge.
    ///
    /// # Errors
    /// Never fails on the pure-Rust runtime.
    pub fn active_agent_count(&self) -> Ready<Result<usize, Error>> {
        ready(Ok(self.active_count.load(Ordering::SeqCst)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::models::{RemoteModelSpec, ThinkingLevel};

    #[test]
    fn agent_builder_mutates_model_spec_in_place_without_rebuilding() {
        let initial_remote = RemoteModelSpec::new("http://127.0.0.1:8080/v1", "qwen3.5-4b")
            .with_header("x-trace-id", "trace-001");
        let builder = Agent::builder().remote_model_spec(initial_remote);
        let (initial_model_ptr, initial_hdr_ptr) = match builder.configured_model_spec() {
            Some(ModelSpec::Remote(r)) => (
                r.model_id.as_ptr(),
                r.headers
                    .get("x-trace-id")
                    .map(String::as_str)
                    .map(str::as_ptr),
            ),
            other => panic!("expected Remote spec, got {other:?}"),
        };

        let mutated = builder
            .endpoint("http://127.0.0.1:9090/v1")
            .api_key("sk-in-place")
            .thinking_level(ThinkingLevel::High)
            .temperature(0.15)
            .timeout(Duration::from_secs(75));

        match mutated.configured_model_spec() {
            Some(ModelSpec::Remote(r)) => {
                assert!(std::ptr::eq(r.model_id.as_ptr(), initial_model_ptr));
                assert_eq!(
                    r.headers
                        .get("x-trace-id")
                        .map(String::as_str)
                        .map(str::as_ptr),
                    initial_hdr_ptr
                );
                assert_eq!(r.endpoint_url, "http://127.0.0.1:9090/v1");
                assert_eq!(r.api_key.as_deref(), Some("sk-in-place"));
                assert_eq!(r.generation.thinking_level, Some(ThinkingLevel::High));
                assert_eq!(r.generation.temperature, Some(0.15));
                assert_eq!(r.connect_timeout_ms, 75_000);
                assert_eq!(r.idle_timeout_ms, 75_000);
            }
            other => panic!("expected Remote spec after mutation, got {other:?}"),
        }
    }
}
