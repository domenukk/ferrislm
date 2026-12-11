//! Browser `fetch` chunk transport and [`RemoteHttpBackend`] `InferenceBackend` implementation.

use std::{fmt, sync::Arc};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend,
    types::TokenCount,
};

use super::{
    DEFAULT_REMOTE_CONTEXT_TOKENS, HttpClientTransport, RemoteConnectionState, RemoteHttpRequest,
    RemoteHttpResponse, RemoteQuotaSnapshot, ReqwestTransport, RetryPolicy, SseFrame, live_stream,
};
use crate::{error::ChatError, store::StoreFuture};

/// Callback contract for browser `fetch` / `ReadableStream` or `FlutterHttpBridge` SSE chunk delivery.
pub trait BrowserFetchChunkSource: Send + Sync + fmt::Debug {
    /// Whether this chunk source is a deterministic static test fixture (exempt from premature-EOF reconnect).
    fn is_static_fixture(&self) -> bool {
        false
    }

    /// Fetches raw SSE byte chunks for `request`.
    fn fetch_chunks<'a>(&'a self, request: &'a RemoteHttpRequest) -> StoreFuture<'a, Vec<Vec<u8>>>;

    /// Streams raw SSE byte chunks incrementally into `frame_tx` as each `ReadableStream` chunk arrives,
    /// returning the total parsed SSE frame count.
    ///
    /// Implementations backed by a live browser `ReadableStreamDefaultReader` can override this method
    /// to emit frames token-by-token before response EOF; the default implementation streams each
    /// chunk from [`Self::fetch_chunks`] incrementally through [`super::SseLineParser`].
    fn stream_sse_frames<'a>(
        &'a self,
        request: &'a RemoteHttpRequest,
        frame_tx: tokio::sync::mpsc::Sender<SseFrame>,
    ) -> StoreFuture<'a, RemoteHttpResponse> {
        Box::pin(async move {
            let chunks = self.fetch_chunks(request).await?;
            ReqwestTransport::stream_mock_sse_chunks_async(&chunks, &frame_tx).await
        })
    }
}

#[derive(Debug, Clone)]
struct StaticChunkSource {
    chunks: Vec<Vec<u8>>,
}

impl BrowserFetchChunkSource for StaticChunkSource {
    fn is_static_fixture(&self) -> bool {
        true
    }

    fn fetch_chunks<'a>(
        &'a self,
        _request: &'a RemoteHttpRequest,
    ) -> StoreFuture<'a, Vec<Vec<u8>>> {
        Box::pin(async move { Ok(self.chunks.clone()) })
    }
}

/// Browser `fetch` + `ReadableStream` SSE transport and `FlutterHttpBridge` callback transport
/// (`docs/agent_core.md` §12.3).
#[derive(Debug, Clone)]
pub struct BrowserFetchTransport {
    source: Arc<dyn BrowserFetchChunkSource>,
}

impl BrowserFetchTransport {
    /// Creates a new `BrowserFetchTransport` backed by a custom [`BrowserFetchChunkSource`].
    #[must_use]
    pub fn new(source: Arc<dyn BrowserFetchChunkSource>) -> Self {
        Self { source }
    }

    /// Creates a `BrowserFetchTransport` that streams a sequence of raw SSE byte chunks
    /// through the incremental [`super::SseLineParser`].
    #[must_use]
    pub fn from_sse_chunks(chunks: Vec<Vec<u8>>) -> Self {
        Self::new(Arc::new(StaticChunkSource { chunks }))
    }
}

impl HttpClientTransport for BrowserFetchTransport {
    fn is_static_mock(&self) -> bool {
        self.source.is_static_fixture()
    }

    fn stream_sse<'a>(
        &'a self,
        request: RemoteHttpRequest,
        mut on_frame: Box<dyn FnMut(SseFrame) -> Result<(), ChatError> + Send + 'a>,
    ) -> StoreFuture<'a, RemoteHttpResponse> {
        Box::pin(async move {
            let chunks = self.source.fetch_chunks(&request).await?;
            ReqwestTransport::stream_mock_sse_chunks(&chunks, &mut *on_frame)
        })
    }

    fn stream_sse_backpressured(
        &self,
        request: RemoteHttpRequest,
        frame_tx: tokio::sync::mpsc::Sender<SseFrame>,
    ) -> StoreFuture<'_, RemoteHttpResponse> {
        Box::pin(async move { self.source.stream_sse_frames(&request, frame_tx).await })
    }
}

/// Remote inference backend implementing [`InferenceBackend`] over [`HttpClientTransport`] SSE streaming
/// (`docs/agent_core.md` §12.3, `L104.A.1`, `L104.B.1`, `L104.F.1`).
#[derive(Debug, Clone)]
pub struct RemoteHttpBackend {
    endpoint_url: String,
    model_id: String,
    api_key: Option<String>,
    protocol: crate::remote_providers::ApiProviderProtocol,
    explicit_flm_serve: Option<bool>,
    transport: Arc<dyn HttpClientTransport>,
    retry_policy: RetryPolicy,
    telemetry: live_stream::RemoteBackendTelemetry,
    caps: BackendCaps,
}

impl RemoteHttpBackend {
    /// Creates a new `RemoteHttpBackend` for `endpoint_url` and `model_id` using `transport`.
    #[must_use]
    pub fn new(
        endpoint_url: impl Into<String>,
        model_id: impl Into<String>,
        transport: Arc<dyn HttpClientTransport>,
    ) -> Self {
        let endpoint_url = endpoint_url.into();
        let model_id = model_id.into();
        let telemetry = live_stream::RemoteBackendTelemetry::with_target(
            endpoint_url.clone(),
            model_id.clone(),
        );
        Self {
            endpoint_url,
            model_id,
            api_key: None,
            protocol: crate::remote_providers::ApiProviderProtocol::Auto,
            explicit_flm_serve: None,
            transport,
            retry_policy: RetryPolicy::default(),
            telemetry,
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(DEFAULT_REMOTE_CONTEXT_TOKENS),
                execution_path: ExecutionPath::Remote,
            },
        }
    }

    /// Creates a pre-configured **Google Gemini API** backend (`AQ....` or `AIza...` API key).
    #[must_use]
    pub fn new_gemini(
        api_key: impl Into<String>,
        model_id: impl Into<String>,
        transport: Arc<dyn HttpClientTransport>,
    ) -> Self {
        Self::new(
            crate::remote_providers::GEMINI_V1BETA_BASE_URL,
            model_id,
            transport,
        )
        .with_api_key(api_key)
        .with_protocol(crate::remote_providers::ApiProviderProtocol::GeminiNative)
        .with_flm_serve_mode(false)
    }

    /// Creates a pre-configured **`OpenAI` API** backend (`sk-...` API key).
    #[must_use]
    pub fn new_openai(
        api_key: impl Into<String>,
        model_id: impl Into<String>,
        transport: Arc<dyn HttpClientTransport>,
    ) -> Self {
        Self::new(
            crate::remote_providers::OPENAI_CHAT_COMPLETIONS_URL,
            model_id,
            transport,
        )
        .with_api_key(api_key)
        .with_protocol(crate::remote_providers::ApiProviderProtocol::OpenAiCompatible)
        .with_flm_serve_mode(false)
    }

    /// Creates a pre-configured **Anthropic Messages API** backend (`sk-ant-...` API key, `/v1/messages`).
    #[must_use]
    pub fn new_anthropic(
        api_key: impl Into<String>,
        model_id: impl Into<String>,
        transport: Arc<dyn HttpClientTransport>,
    ) -> Self {
        Self::new(
            crate::remote_providers::ANTHROPIC_MESSAGES_URL,
            model_id,
            transport,
        )
        .with_api_key(api_key)
        .with_protocol(crate::remote_providers::ApiProviderProtocol::AnthropicMessages)
        .with_flm_serve_mode(false)
    }

    /// Constructs a [`RemoteHttpBackend`] directly from a [`flm_config::RemoteBackendConfig`] entry in `agent.toml`.
    ///
    /// # Errors
    /// Returns [`flm_config::ConfigError::InvalidValue`] if neither `default_model` nor `models` is configured.
    pub fn from_remote_config(
        cfg: &flm_config::RemoteBackendConfig,
        transport: Arc<dyn HttpClientTransport>,
    ) -> Result<Self, flm_config::ConfigError> {
        let model_id = cfg.require_default_model()?;
        let provider_lower = cfg.resolved_provider().to_ascii_lowercase();
        let (protocol, explicit_flm_serve) = match provider_lower.as_str() {
            "gemini" | "google" => (
                crate::remote_providers::ApiProviderProtocol::GeminiNative,
                Some(false),
            ),
            "anthropic" | "claude" => (
                crate::remote_providers::ApiProviderProtocol::AnthropicMessages,
                Some(false),
            ),
            "gemini_openai" | "openai" | "openrouter" | "groq" | "deepseek" | "mistral" => (
                crate::remote_providers::ApiProviderProtocol::OpenAiCompatible,
                Some(false),
            ),
            "flm_serve" | "flm-serve" => (
                crate::remote_providers::ApiProviderProtocol::OpenAiCompatible,
                Some(true),
            ),
            _ => (crate::remote_providers::ApiProviderProtocol::Auto, None),
        };
        let raw_endpoint = cfg.resolved_endpoint();
        let normalized_endpoint = match protocol {
            crate::remote_providers::ApiProviderProtocol::OpenAiCompatible
            | crate::remote_providers::ApiProviderProtocol::Auto
                if raw_endpoint.trim_end_matches('/').ends_with("/v1") =>
            {
                format!("{}/chat/completions", raw_endpoint.trim_end_matches('/'))
            }
            _ => raw_endpoint,
        };
        let mut backend =
            Self::new(normalized_endpoint, model_id, transport).with_protocol(protocol);
        backend.explicit_flm_serve = explicit_flm_serve;
        if let Some(key) = cfg.resolve_api_key() {
            backend = backend.with_api_key(key);
        }
        Ok(backend)
    }

    /// Explicitly marks whether this backend targets an `flm-serve` instance (`enable_thinking`,
    /// `prompt_cache_key`, `Last-Event-ID`, and `DELETE` abort support).
    #[must_use]
    pub const fn with_flm_serve_mode(mut self, enabled: bool) -> Self {
        self.explicit_flm_serve = Some(enabled);
        self
    }

    /// Configures an explicit [`crate::remote_providers::ApiProviderProtocol`].
    #[must_use]
    pub const fn with_protocol(
        mut self,
        protocol: crate::remote_providers::ApiProviderProtocol,
    ) -> Self {
        self.protocol = protocol;
        self
    }

    /// Configures an optional API key / Bearer token (`AQ....`, `AIza...`, `sk-...`, `sk-ant-...`).
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Configures a custom [`RetryPolicy`] (`L104.A.1`).
    #[must_use]
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Registers a callback invoked on every [`RemoteConnectionState`] transition (`L104.B.1`).
    #[must_use]
    pub fn with_connection_state_listener(
        self,
        listener: impl Fn(RemoteConnectionState) + Send + Sync + 'static,
    ) -> Self {
        self.telemetry.set_listener(Arc::new(listener));
        self
    }

    /// Registers a callback invoked on every [`RemoteConnectionState`] transition (`L104.B.1`).
    pub fn on_connection_state_change(
        &self,
        listener: impl Fn(RemoteConnectionState) + Send + Sync + 'static,
    ) {
        self.telemetry.set_listener(Arc::new(listener));
    }

    /// Returns the active [`RetryPolicy`].
    #[must_use]
    pub const fn retry_policy(&self) -> &RetryPolicy {
        &self.retry_policy
    }

    /// Returns the current [`RemoteConnectionState`] (`L104.B.1`).
    #[must_use]
    pub fn connection_state(&self) -> RemoteConnectionState {
        self.telemetry.connection_state()
    }

    /// Returns the history of [`RemoteConnectionState`] transitions recorded on this backend (`L104.B.1`).
    #[must_use]
    pub fn connection_state_history(&self) -> Vec<RemoteConnectionState> {
        self.telemetry.connection_state_history()
    }

    /// Records an explicit [`RemoteConnectionState`] transition (e.g. `FellBackToLocal` from `BackendRouter`).
    pub fn record_connection_state(&self, state: RemoteConnectionState) {
        self.telemetry.transition(state);
    }

    /// Returns the most recently parsed [`RemoteQuotaSnapshot`] from HTTP headers (`L104.A.1`).
    #[must_use]
    pub fn latest_quota_snapshot(&self) -> Option<RemoteQuotaSnapshot> {
        self.telemetry
            .latest_quota_snapshot()
            .or_else(|| self.transport.latest_quota_snapshot())
    }

    /// Accesses the configured [`crate::remote_providers::ApiProviderProtocol`].
    #[must_use]
    pub const fn protocol(&self) -> crate::remote_providers::ApiProviderProtocol {
        self.protocol
    }

    /// Accesses the configured endpoint URL.
    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    /// Accesses the configured remote model ID.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Accesses the underlying [`HttpClientTransport`].
    #[must_use]
    pub fn transport(&self) -> &Arc<dyn HttpClientTransport> {
        &self.transport
    }

    /// Executes remote generation using the lossless byte-bounded `VecDeque<TokenEvent>` drain path.
    ///
    /// Exercises the exact `wasm32` buffered path (`[P1-8]`) so `>512`-chunk responses never drop tokens.
    pub fn generate_buffered_lossless(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let transport = self.transport.clone();
        let endpoint_url = self.endpoint_url.clone();
        let model_id = self.model_id.clone();
        let api_key = self.api_key.clone();
        let protocol = self.protocol;
        let explicit_flm_serve = self.explicit_flm_serve;
        let retry_policy = self.retry_policy;
        let telemetry = self.telemetry.clone();
        let is_static_mock = self.transport.is_static_mock();

        Box::pin(async move {
            let spec = live_stream::LiveStreamLaunchSpec {
                transport,
                protocol,
                endpoint_url,
                model_id,
                api_key,
                explicit_flm_serve,
                policy: retry_policy,
                telemetry,
                is_static_mock_transport: is_static_mock,
            };
            live_stream::start_remote_generation_with_mode(spec, req, true).await
        })
    }
}

impl InferenceBackend for RemoteHttpBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let transport = self.transport.clone();
        let endpoint_url = self.endpoint_url.clone();
        let model_id = self.model_id.clone();
        let api_key = self.api_key.clone();
        let protocol = self.protocol;
        let explicit_flm_serve = self.explicit_flm_serve;
        let retry_policy = self.retry_policy;
        let telemetry = self.telemetry.clone();
        let is_static_mock = self.transport.is_static_mock();

        Box::pin(async move {
            let spec = live_stream::LiveStreamLaunchSpec {
                transport,
                protocol,
                endpoint_url,
                model_id,
                api_key,
                explicit_flm_serve,
                policy: retry_policy,
                telemetry,
                is_static_mock_transport: is_static_mock,
            };
            live_stream::start_live_remote_generation(spec, req).await
        })
    }
}
