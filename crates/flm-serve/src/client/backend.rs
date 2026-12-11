//! Remote inference backend client implementation (`docs/design/serve.md` §16.6, `L104.A.1`).
//!
//! Enforces:
//! - Implements [`crate::InferenceBackend`]
//! - Transparent SSE streaming over HTTP/HTTPS
//! - `RetryPolicy` decorrelated-jitter exponential backoff + `RemoteQuotaSnapshot` header parsing
//! - Full support for desktop and `wasm32-unknown-unknown` targets

#![forbid(unsafe_code)]

use std::sync::{Arc, RwLock};

use crate::{
    api::{
        completion_dto::{CompletionRequest, CompletionResponse},
        dto::{ChatCompletionRequest, ChatCompletionResponse},
        llamacpp::dto::{
            LlamaCppDetokenizeRequest, LlamaCppDetokenizeResponse, LlamaCppTokenizeRequest,
            LlamaCppTokenizeResponse,
        },
    },
    client::{
        config::{RemoteConfig, RemoteConfigBuilder, RemoteQuotaSnapshot, RetryPolicy},
        error::RemoteClientError,
        stream::{RemoteStream, RemoteTokenEvent},
    },
    error::ErrorResponse,
    names::{
        HEADER_AUTHORIZATION, HEADER_BEARER_PREFIX, HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON,
        PATH_DETOKENIZE, PATH_TOKENIZE, PATH_V1_CHAT_COMPLETIONS, PATH_V1_COMPLETIONS,
    },
};

/// Remote backend client connecting to an Flm or OpenAI-compatible server.
#[derive(Debug, Clone)]
pub struct RemoteBackend {
    config: Arc<RemoteConfig>,
    http_client: reqwest::Client,
    latest_quota_snapshot: Arc<RwLock<Option<RemoteQuotaSnapshot>>>,
    #[cfg(not(target_arch = "wasm32"))]
    agent_caps: flm_agent::BackendCaps,
}

enum ClassifiedHttpFailure {
    Retryable { retry_after_ms: Option<u64> },
    Immediate(RemoteClientError),
}

impl RemoteBackend {
    /// Create a new remote backend client with validated configuration.
    ///
    /// # Errors
    /// Returns [`RemoteClientError`] if URL validation fails or HTTP client construction fails.
    pub fn new(config: RemoteConfig) -> Result<Self, RemoteClientError> {
        config.validate()?;
        #[cfg(not(target_arch = "wasm32"))]
        match rustls::crypto::CryptoProvider::install_default(
            rustls::crypto::aws_lc_rs::default_provider(),
        ) {
            Ok(()) => {
                tracing::debug!("Installed rustls default ring crypto provider for RemoteBackend");
            }
            Err(err) => {
                tracing::trace!(error = ?err, "Rustls crypto provider already set");
            }
        }
        let builder = reqwest::Client::builder();
        #[cfg(not(target_arch = "wasm32"))]
        let builder = {
            const MAX_REMOTE_BACKEND_REDIRECTS: usize = 5;
            let has_credentials = config
                .api_key
                .as_deref()
                .is_some_and(|k| !k.trim().is_empty())
                || config.named_api_key.is_some();
            let allow_insecure = config.allow_insecure_transport;
            let redirect_policy = reqwest::redirect::Policy::custom(move |attempt| {
                if attempt.previous().len() >= MAX_REMOTE_BACKEND_REDIRECTS {
                    return attempt.error("exceeded maximum allowed HTTP redirects");
                }
                let next = attempt.url();
                if !next.username().is_empty() || next.password().is_some() {
                    return attempt.error("refusing redirect to URL containing embedded userinfo");
                }
                let next_scheme = next.scheme();
                if !next_scheme.eq_ignore_ascii_case("https")
                    && !next_scheme.eq_ignore_ascii_case("http")
                {
                    return attempt.error("refusing redirect to unsupported URL scheme");
                }
                if !allow_insecure
                    && next_scheme.eq_ignore_ascii_case("http")
                    && next
                        .host_str()
                        .is_none_or(|h| !crate::config::is_loopback_host(h))
                {
                    return attempt.error("refusing cleartext HTTP redirect to non-loopback host");
                }
                if attempt
                    .previous()
                    .iter()
                    .any(|prev| prev.scheme().eq_ignore_ascii_case("https"))
                    && !next_scheme.eq_ignore_ascii_case("https")
                {
                    return attempt.error("refusing HTTPS-to-HTTP redirect scheme downgrade");
                }
                if has_credentials
                    && let Some(origin) = attempt.previous().first()
                    && !(origin.scheme().eq_ignore_ascii_case(next.scheme())
                        && origin
                            .host_str()
                            .zip(next.host_str())
                            .is_some_and(|(ha, hb)| ha.eq_ignore_ascii_case(hb))
                        && origin.port_or_known_default() == next.port_or_known_default())
                {
                    return attempt
                        .error("refusing cross-origin redirect when credentials are attached");
                }
                attempt.follow()
            });
            let connect_timeout = config
                .connect_timeout
                .or(config.timeout)
                .unwrap_or_else(|| {
                    std::time::Duration::from_millis(
                        crate::client::config::DEFAULT_CONNECT_TIMEOUT_MS,
                    )
                });
            builder
                .redirect(redirect_policy)
                .connect_timeout(connect_timeout)
                .pool_idle_timeout(std::time::Duration::from_secs(
                    crate::client::config::DEFAULT_POOL_IDLE_TIMEOUT_SECS,
                ))
                .tcp_keepalive(std::time::Duration::from_secs(
                    crate::client::config::DEFAULT_TCP_KEEPALIVE_SECS,
                ))
        };

        let http_client = builder.build()?;
        #[cfg(not(target_arch = "wasm32"))]
        let agent_caps = flm_agent::BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: flm_agent::TokenCount::new(config.max_context_length.get()),
            execution_path: flm_agent::ExecutionPath::Remote,
        };

        Ok(Self {
            config: Arc::new(config),
            http_client,
            latest_quota_snapshot: Arc::new(RwLock::new(None)),
            #[cfg(not(target_arch = "wasm32"))]
            agent_caps,
        })
    }

    /// Access the active client configuration.
    #[must_use]
    pub fn config(&self) -> &RemoteConfig {
        &self.config
    }

    /// Access the active [`RetryPolicy`] (`L104.A.1`).
    #[must_use]
    pub fn retry_policy(&self) -> &RetryPolicy {
        &self.config.retry_policy
    }

    /// Returns the most recently parsed [`RemoteQuotaSnapshot`] from `200` or `4xx/5xx` HTTP headers (`L104.A.1`).
    #[must_use]
    pub fn latest_quota_snapshot(&self) -> Option<RemoteQuotaSnapshot> {
        self.latest_quota_snapshot
            .read()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "latest_quota_snapshot read lock poisoned; recovering");
                poisoned.into_inner()
            })
            .clone()
    }

    fn record_quota_snapshot(&self, snapshot: RemoteQuotaSnapshot) {
        let mut guard = self
            .latest_quota_snapshot
            .write()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "latest_quota_snapshot write lock poisoned; recovering");
                poisoned.into_inner()
            });
        *guard = Some(snapshot);
    }

    /// Access the served model identifier.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.config.model_name
    }

    /// Return agent backend capabilities if running on supported platforms.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub const fn agent_caps(&self) -> &flm_agent::BackendCaps {
        &self.agent_caps
    }

    /// Create a configuration builder initialized with the given endpoint.
    #[must_use]
    pub fn builder(endpoint_url: impl Into<String>) -> RemoteConfigBuilder {
        RemoteConfig::builder(endpoint_url)
    }

    fn endpoint_for_path(&self, path: &str) -> String {
        let base = self.config.endpoint_url.trim_end_matches('/');
        let subpath = path.trim_start_matches('/');
        format!("{base}/{subpath}")
    }

    pub(super) fn apply_auth(&self, mut req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(ref key) = self.config.api_key {
            let auth_val = format!("{HEADER_BEARER_PREFIX}{key}");
            req = req.header(HEADER_AUTHORIZATION, auth_val);
        }
        if let Some(ref named) = self.config.named_api_key {
            req = req.header(crate::names::HEADER_FLM_CLIENT_NAME, &named.name);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            req = req.header(reqwest::header::ACCEPT_ENCODING, "gzip");
        }
        req.header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) const fn http_client(&self) -> &reqwest::Client {
        &self.http_client
    }

    fn effective_upload_and_ttft_timeout(&self) -> std::time::Duration {
        self.config
            .upload_and_ttft_timeout
            .or(self.config.timeout)
            .unwrap_or_else(|| {
                std::time::Duration::from_millis(
                    crate::client::config::DEFAULT_UPLOAD_AND_TTFT_TIMEOUT_MS,
                )
            })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn effective_idle_timeout(&self) -> std::time::Duration {
        self.config.timeout.unwrap_or_else(|| {
            std::time::Duration::from_millis(
                self.config.retry_policy.stream_chunk_idle_timeout_ms.max(1),
            )
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn elapsed_millis_u64(start: tokio::time::Instant) -> u64 {
    match u64::try_from(start.elapsed().as_millis().min(u128::from(u64::MAX))) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, "elapsed_ms u64 conversion failed");
            0
        }
    }
}

impl RemoteBackend {
    fn parse_error_response(status: reqwest::StatusCode, text: String) -> RemoteClientError {
        let error_response = match serde_json::from_str::<ErrorResponse>(&text) {
            Ok(envelope) => Some(Box::new(envelope)),
            Err(e) => {
                tracing::debug!(error = %e, "Response text is not ErrorResponse JSON");
                None
            }
        };
        RemoteClientError::HttpStatus {
            status: status.as_u16(),
            message: text,
            error_response,
        }
    }

    fn classify_http_failure(
        status: reqwest::StatusCode,
        text: String,
        snapshot: RemoteQuotaSnapshot,
        remaining_deadline_ms: u64,
    ) -> ClassifiedHttpFailure {
        let status_code = status.as_u16();
        let error_response = match serde_json::from_str::<ErrorResponse>(&text) {
            Ok(envelope) => Some(Box::new(envelope)),
            Err(e) => {
                tracing::debug!(error = %e, "Response text is not ErrorResponse JSON");
                None
            }
        };

        let lower = text.to_ascii_lowercase();
        let code_lower = error_response
            .as_ref()
            .and_then(|er| er.error.code.as_deref())
            .unwrap_or("")
            .to_ascii_lowercase();

        if code_lower == "tenant_rate_limit_exceeded"
            && snapshot
                .retry_after_ms
                .is_some_and(|ra| ra > remaining_deadline_ms)
        {
            return ClassifiedHttpFailure::Immediate(RemoteClientError::HttpStatus {
                status: status_code,
                message: text,
                error_response,
            });
        }

        let is_hard_quota = status_code == 402
            || code_lower == "insufficient_quota"
            || code_lower == "daily_token_budget_exceeded"
            || code_lower == "total_token_budget_exceeded"
            || lower.contains("insufficient_quota")
            || lower.contains("daily_token_budget_exceeded")
            || lower.contains("total_token_budget_exceeded")
            || lower.contains("billing_hard_limit_reached")
            || lower.contains("credit_balance_too_low")
            || snapshot
                .retry_after_ms
                .is_some_and(|ra| ra > remaining_deadline_ms);

        if is_hard_quota {
            return ClassifiedHttpFailure::Immediate(RemoteClientError::QuotaExhausted {
                status: status_code,
                message: text,
                error_response,
                quota_snapshot: Box::new(snapshot),
            });
        }

        if status_code == 429
            || matches!(
                status_code,
                408 | 500 | 502 | 503 | 504 | 520 | 522 | 524 | 529
            )
        {
            return ClassifiedHttpFailure::Retryable {
                retry_after_ms: snapshot.retry_after_ms,
            };
        }

        ClassifiedHttpFailure::Immediate(RemoteClientError::HttpStatus {
            status: status_code,
            message: text,
            error_response,
        })
    }

    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "WebAssembly browser runtime is single-threaded; reqwest types do not implement Send"
        )
    )]
    async fn post_json_text(&self, url: &str, body: String) -> Result<String, RemoteClientError> {
        #[cfg(unix)]
        if let Some(ref sock_path) = self.config.unix_socket_path {
            return self.post_json_unix_socket(sock_path, url, body).await;
        }

        let policy = self.config.retry_policy;
        let mut attempt: u32 = 0;
        let mut prev_delay_ms: u64 = policy.base_delay_ms;
        #[cfg(not(target_arch = "wasm32"))]
        let start_instant = tokio::time::Instant::now();
        let request_ttft_timeout = self.effective_upload_and_ttft_timeout();

        loop {
            let req = self
                .apply_auth(self.http_client.post(url))
                .body(body.clone());
            #[cfg(not(target_arch = "wasm32"))]
            let send_outcome = tokio::time::timeout(request_ttft_timeout, req.send()).await;
            #[cfg(target_arch = "wasm32")]
            let send_outcome: Result<Result<reqwest::Response, reqwest::Error>, ()> =
                Ok(req.send().await);

            #[cfg(not(target_arch = "wasm32"))]
            let elapsed_ms = elapsed_millis_u64(start_instant);
            #[cfg(target_arch = "wasm32")]
            let elapsed_ms = 0_u64;

            let response = match send_outcome {
                Ok(Ok(resp)) => resp,
                Ok(Err(req_err)) => {
                    let seed = elapsed_ms
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(u64::from(attempt));
                    if let Some(delay_ms) =
                        policy.compute_next_delay_ms(attempt, prev_delay_ms, elapsed_ms, None, seed)
                    {
                        attempt = attempt.saturating_add(1);
                        prev_delay_ms = delay_ms;
                        #[cfg(not(target_arch = "wasm32"))]
                        if delay_ms > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                        }
                        continue;
                    }
                    return Err(RemoteClientError::Http(req_err));
                }
                Err(_timeout) => {
                    let seed = elapsed_ms
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(u64::from(attempt));
                    if let Some(delay_ms) =
                        policy.compute_next_delay_ms(attempt, prev_delay_ms, elapsed_ms, None, seed)
                    {
                        attempt = attempt.saturating_add(1);
                        prev_delay_ms = delay_ms;
                        #[cfg(not(target_arch = "wasm32"))]
                        if delay_ms > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                        }
                        continue;
                    }
                    return Err(RemoteClientError::HttpStatus {
                        status: 408,
                        message: format!(
                            "Remote request timed out after {} ms",
                            request_ttft_timeout.as_millis()
                        ),
                        error_response: None,
                    });
                }
            };
            let status = response.status();
            let snapshot = RemoteQuotaSnapshot::from_reqwest_headers(response.headers());
            self.record_quota_snapshot(snapshot.clone());

            let text = crate::client::gzip_stream::read_bounded_remote_response_text(
                response,
                crate::client::gzip_stream::MAX_REMOTE_JSON_RESPONSE_BYTES,
            )
            .await?;
            if status.is_success() {
                return Ok(text);
            }

            let remaining_deadline_ms = policy.remaining_deadline_ms(elapsed_ms);
            match Self::classify_http_failure(status, text.clone(), snapshot, remaining_deadline_ms)
            {
                ClassifiedHttpFailure::Immediate(err) => return Err(err),
                ClassifiedHttpFailure::Retryable { retry_after_ms } => {
                    let seed = elapsed_ms
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(u64::from(attempt));
                    let Some(delay_ms) = policy.compute_next_delay_ms(
                        attempt,
                        prev_delay_ms,
                        elapsed_ms,
                        retry_after_ms,
                        seed,
                    ) else {
                        return Err(Self::parse_error_response(status, text));
                    };
                    attempt = attempt.saturating_add(1);
                    prev_delay_ms = delay_ms;
                    #[cfg(not(target_arch = "wasm32"))]
                    if delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    async fn post_json_unix_socket(
        &self,
        sock_path: &std::path::Path,
        url_or_path: &str,
        body: String,
    ) -> Result<String, RemoteClientError> {
        let uri_path = if let Some(rest) = url_or_path.strip_prefix(&self.config.endpoint_url) {
            if rest.starts_with('/') {
                rest.to_owned()
            } else {
                format!("/{rest}")
            }
        } else {
            url_or_path.to_owned()
        };

        let stream = tokio::net::UnixStream::connect(sock_path)
            .await
            .map_err(|e| {
                RemoteClientError::InvalidUrl(format!("Unix socket connect failed: {e}"))
            })?;
        let io = hyper_util::rt::TokioIo::new(stream);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .map_err(|e| {
                RemoteClientError::InvalidUrl(format!("Unix socket HTTP handshake failed: {e}"))
            })?;

        tokio::spawn(async move {
            if let Err(err) = conn.await {
                tracing::debug!("Unix socket HTTP client connection finished: {err}");
            }
        });

        let mut req_builder = http::Request::builder()
            .method(crate::names::METHOD_POST)
            .uri(&uri_path)
            .header(crate::names::HEADER_HOST, "localhost")
            .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON);

        if let Some(ref key) = self.config.api_key {
            let auth_val = format!("{HEADER_BEARER_PREFIX}{key}");
            req_builder = req_builder.header(HEADER_AUTHORIZATION, auth_val);
        }
        if let Some(ref named) = self.config.named_api_key {
            req_builder = req_builder.header(crate::names::HEADER_FLM_CLIENT_NAME, &named.name);
        }

        let req = req_builder
            .body(axum::body::Body::from(body))
            .map_err(|e| RemoteClientError::InvalidUrl(format!("Request build failed: {e}")))?;

        let response = sender.send_request(req).await.map_err(|e| {
            RemoteClientError::InvalidUrl(format!("Unix socket request send failed: {e}"))
        })?;

        let status = response.status();
        let bytes = axum::body::to_bytes(
            axum::body::Body::new(response.into_body()),
            crate::client::gzip_stream::MAX_UNIX_SOCKET_RESPONSE_BYTES,
        )
        .await
        .map_err(|e| {
            RemoteClientError::InvalidUrl(format!("Unix socket response read failed: {e}"))
        })?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if !status.is_success() {
            return Err(Self::parse_error_response(status, text));
        }
        Ok(text)
    }

    /// Execute a non-streaming chat completion request.
    ///
    /// # Errors
    /// Returns [`RemoteClientError`] on transport, status, or deserialization failures.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "WebAssembly browser runtime is single-threaded; reqwest types do not implement Send"
        )
    )]
    pub async fn chat_completions(
        &self,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, RemoteClientError> {
        let url = self.endpoint_for_path(PATH_V1_CHAT_COMPLETIONS);
        let body = serde_json::to_string(request)?;
        let text = self.post_json_text(&url, body).await?;
        let completion = serde_json::from_str::<ChatCompletionResponse>(&text)?;
        Ok(completion)
    }

    /// Execute a non-streaming text completion request.
    ///
    /// # Errors
    /// Returns [`RemoteClientError`] on transport, status, or deserialization failures.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "WebAssembly browser runtime is single-threaded; reqwest types do not implement Send"
        )
    )]
    pub async fn completions(
        &self,
        request: &CompletionRequest,
    ) -> Result<CompletionResponse, RemoteClientError> {
        let url = self.endpoint_for_path(PATH_V1_COMPLETIONS);
        let body = serde_json::to_string(request)?;
        let text = self.post_json_text(&url, body).await?;
        let completion = serde_json::from_str::<CompletionResponse>(&text)?;
        Ok(completion)
    }

    /// Execute a tokenization request against `/tokenize`.
    ///
    /// # Errors
    /// Returns [`RemoteClientError`] on transport, status, or deserialization failures.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "WebAssembly browser runtime is single-threaded; reqwest types do not implement Send"
        )
    )]
    pub async fn tokenize(
        &self,
        content: &str,
        add_special: bool,
    ) -> Result<Vec<u32>, RemoteClientError> {
        let url = self.endpoint_for_path(PATH_TOKENIZE);
        let req_body = LlamaCppTokenizeRequest {
            content: content.to_owned(),
            add_special: Some(add_special),
            with_pieces: Some(false),
        };
        let body = serde_json::to_string(&req_body)?;
        let text = self.post_json_text(&url, body).await?;
        let parsed: LlamaCppTokenizeResponse = serde_json::from_str(&text)?;
        Ok(parsed.tokens.into_iter().map(|item| item.id()).collect())
    }

    /// Execute a detokenization request against `/detokenize`.
    ///
    /// # Errors
    /// Returns [`RemoteClientError`] on transport, status, or deserialization failures.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "WebAssembly browser runtime is single-threaded; reqwest types do not implement Send"
        )
    )]
    pub async fn detokenize(&self, tokens: &[u32]) -> Result<String, RemoteClientError> {
        let url = self.endpoint_for_path(PATH_DETOKENIZE);
        let req_body = LlamaCppDetokenizeRequest {
            tokens: tokens.to_vec(),
        };
        let body = serde_json::to_string(&req_body)?;
        let text = self.post_json_text(&url, body).await?;
        let parsed: LlamaCppDetokenizeResponse = serde_json::from_str(&text)?;
        Ok(parsed.content)
    }

    /// Stream chat completion tokens and tool events via SSE.
    ///
    /// # Errors
    /// Returns [`RemoteClientError`] if initial request transmission fails.
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::future_not_send,
            reason = "WebAssembly browser runtime is single-threaded; reqwest types do not implement Send"
        )
    )]
    pub async fn stream_chat_events(
        &self,
        request: &ChatCompletionRequest,
    ) -> Result<RemoteStream<Result<RemoteTokenEvent, RemoteClientError>>, RemoteClientError> {
        let mut req_body = request.clone();
        req_body.stream = Some(true);

        let url = self.endpoint_for_path(PATH_V1_CHAT_COMPLETIONS);
        let body = serde_json::to_string(&req_body)?;
        let policy = self.config.retry_policy;
        let mut attempt: u32 = 0;
        let mut prev_delay_ms: u64 = policy.base_delay_ms;
        #[cfg(not(target_arch = "wasm32"))]
        let start_instant = tokio::time::Instant::now();
        #[cfg(not(target_arch = "wasm32"))]
        let idle_timeout = self.effective_idle_timeout();
        let request_ttft_timeout = self.effective_upload_and_ttft_timeout();

        loop {
            let req = self
                .apply_auth(self.http_client.post(&url))
                .body(body.clone());
            #[cfg(not(target_arch = "wasm32"))]
            let send_outcome = tokio::time::timeout(request_ttft_timeout, req.send()).await;
            #[cfg(target_arch = "wasm32")]
            let send_outcome: Result<Result<reqwest::Response, reqwest::Error>, ()> =
                Ok(req.send().await);

            #[cfg(not(target_arch = "wasm32"))]
            let elapsed_ms = elapsed_millis_u64(start_instant);
            #[cfg(target_arch = "wasm32")]
            let elapsed_ms = 0_u64;

            let response = match send_outcome {
                Ok(Ok(resp)) => resp,
                Ok(Err(req_err)) => {
                    let seed = elapsed_ms
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(u64::from(attempt));
                    if let Some(delay_ms) =
                        policy.compute_next_delay_ms(attempt, prev_delay_ms, elapsed_ms, None, seed)
                    {
                        attempt = attempt.saturating_add(1);
                        prev_delay_ms = delay_ms;
                        #[cfg(not(target_arch = "wasm32"))]
                        if delay_ms > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                        }
                        continue;
                    }
                    return Err(RemoteClientError::Http(req_err));
                }
                Err(_timeout) => {
                    let seed = elapsed_ms
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(u64::from(attempt));
                    if let Some(delay_ms) =
                        policy.compute_next_delay_ms(attempt, prev_delay_ms, elapsed_ms, None, seed)
                    {
                        attempt = attempt.saturating_add(1);
                        prev_delay_ms = delay_ms;
                        #[cfg(not(target_arch = "wasm32"))]
                        if delay_ms > 0 {
                            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                        }
                        continue;
                    }
                    return Err(RemoteClientError::HttpStatus {
                        status: 408,
                        message: format!(
                            "Remote stream header timed out after {} ms",
                            request_ttft_timeout.as_millis()
                        ),
                        error_response: None,
                    });
                }
            };
            let status = response.status();
            let snapshot = RemoteQuotaSnapshot::from_reqwest_headers(response.headers());
            self.record_quota_snapshot(snapshot.clone());

            if status.is_success() {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let completion_id = response
                        .headers()
                        .get(crate::api::chat_stream::HEADER_COMPLETION_ID)
                        .or_else(|| {
                            response
                                .headers()
                                .get(crate::api::chat_stream::HEADER_STREAM_ID)
                        })
                        .and_then(|v| match v.to_str() {
                            Ok(s) => {
                                let trimmed = s.trim();
                                (!trimmed.is_empty()).then(|| trimmed.to_owned())
                            }
                            Err(err) => {
                                tracing::debug!(error = %err, "non-UTF-8 completion_id header");
                                None
                            }
                        });
                    return Ok(
                        crate::client::resilient_sse::create_resilient_remote_event_stream(
                            crate::client::resilient_sse::ResilientSseStreamState {
                                backend: self.clone(),
                                url,
                                body,
                                byte_stream:
                                    crate::client::gzip_stream::into_decoded_sse_byte_stream(
                                        response,
                                    ),
                                decoder: crate::client::stream::SseLineDecoder::with_expected_completion_id(
                                    completion_id.clone(),
                                ),
                                done: false,
                                pending: std::collections::VecDeque::new(),
                                completion_id,
                                events_emitted: 0,
                                attempt,
                                prev_delay_ms,
                                start_instant,
                                idle_timeout,
                                upload_and_ttft_timeout: request_ttft_timeout,
                            },
                        ),
                    );
                }
                #[cfg(target_arch = "wasm32")]
                {
                    return Ok(crate::client::stream::create_remote_event_stream(
                        response.bytes_stream(),
                    ));
                }
            }

            let text = crate::client::gzip_stream::read_bounded_remote_response_text(
                response,
                crate::client::gzip_stream::MAX_REMOTE_JSON_RESPONSE_BYTES,
            )
            .await?;

            let remaining_deadline_ms = policy.remaining_deadline_ms(elapsed_ms);
            match Self::classify_http_failure(status, text.clone(), snapshot, remaining_deadline_ms)
            {
                ClassifiedHttpFailure::Immediate(err) => return Err(err),
                ClassifiedHttpFailure::Retryable { retry_after_ms } => {
                    let seed = elapsed_ms
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(u64::from(attempt));
                    let Some(delay_ms) = policy.compute_next_delay_ms(
                        attempt,
                        prev_delay_ms,
                        elapsed_ms,
                        retry_after_ms,
                        seed,
                    ) else {
                        return Err(Self::parse_error_response(status, text));
                    };
                    attempt = attempt.saturating_add(1);
                    prev_delay_ms = delay_ms;
                    #[cfg(not(target_arch = "wasm32"))]
                    if delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                    }
                }
            }
        }
    }
}
