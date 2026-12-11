//! Cross-platform HTTP/SSE remote and hybrid model transport (`docs/agent_core.md` §12.3).

use std::{
    collections::{HashMap, VecDeque},
    fmt,
    sync::Arc,
};

#[cfg(not(target_arch = "wasm32"))]
use futures::StreamExt;

use crate::{error::ChatError, store::StoreFuture};

pub mod delegation;
pub(crate) mod gzip_stream;
pub mod live_stream;
mod live_telemetry;
mod remote_backend;
pub mod resilience;
pub mod sse;
pub(crate) mod stream_frame;

pub use delegation::{
    HybridDelegationOutcome, HybridDelegationSpec, execute_hybrid_delegated_turn,
};
pub use gzip_stream::{
    ACCEPT_ENCODING_GZIP_IDENTITY, MOBILE_CGNAT_POOL_IDLE_TIMEOUT, MOBILE_CGNAT_TCP_KEEPALIVE,
    decode_possibly_gzipped_utf8_bounded,
};
pub use live_stream::{
    ConnectionStateCallback, HEADER_FLM_COMPLETION_ID, HEADER_FLM_RESUME_COMPLETION_ID,
    HEADER_FLM_RESUME_TOKENS, HEADER_FLM_SESSION, HEADER_FLM_STREAM_ID, HEADER_LAST_EVENT_ID,
    LIVE_EVENT_CHANNEL_CAPACITY, LiveRemoteGenerationHandle, MAX_FLM_SESSION_HEADER_LEN,
    sanitize_flm_session_header_id,
};
pub use remote_backend::{BrowserFetchChunkSource, BrowserFetchTransport, RemoteHttpBackend};
pub use resilience::{
    DEFAULT_BASE_UPLOAD_AND_TTFT_TIMEOUT_MS, DEFAULT_CONNECT_TIMEOUT_MS,
    DEFAULT_RETRY_BASE_DELAY_MS, DEFAULT_RETRY_MAX_ATTEMPTS, DEFAULT_RETRY_MAX_DURATION_MS,
    DEFAULT_RETRY_MAX_SINGLE_DELAY_MS, DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT_MS,
    DEGRADED_MOBILE_TTFT_THRESHOLD_MS, FAST_LOCAL_FAILOVER_MAX_RETRY_AFTER_MS,
    HEADER_FLM_QUOTA_REMAINING_TOKENS, HEADER_FLM_QUOTA_USED_TOKENS,
    HEADER_RATELIMIT_LIMIT_REQUESTS, HEADER_RATELIMIT_LIMIT_TOKENS,
    HEADER_RATELIMIT_REMAINING_REQUESTS, HEADER_RATELIMIT_REMAINING_TOKENS,
    HEADER_RATELIMIT_RESET_REQUESTS, HEADER_RATELIMIT_RESET_TOKENS, HEADER_RETRY_AFTER,
    HEADER_RETRY_AFTER_MS, RESPONSE_DIAGNOSTIC_HEADER_MARKER, RemoteConnectionState,
    RemoteErrorClassification, RemoteQuotaSnapshot, RetryPolicy,
    UPLOAD_TTFT_DEEP_THINKING_ALLOWANCE_MS, attach_response_headers_diagnostic,
    classify_remote_error, compute_upload_and_ttft_timeout_ms, extract_http_status_from_text,
    extract_response_headers_diagnostic, parse_http_date_to_epoch_ms, parse_ratelimit_duration_ms,
    parse_retry_after_value,
};
pub use sse::{
    MAX_SSE_FRAME_BYTES, ParsedSseDelta, SSE_DATA_PREFIX, SSE_DONE_MARKER, SSE_EVENT_PREFIX,
    SSE_ID_PREFIX, SSE_KEEPALIVE_EVENT, SseFrame, SseLineParser, parse_sse_frame_delta,
};

/// Default context window advertised by [`RemoteHttpBackend`] when not overridden.
pub const DEFAULT_REMOTE_CONTEXT_TOKENS: u32 = 131_072;

/// Default SSE endpoint path for chat completions.
pub const DEFAULT_CHAT_COMPLETIONS_PATH: &str = "/v1/chat/completions";

const HTTP_STATUS_OK: u16 = 200;

/// Outgoing HTTP request descriptor for [`HttpClientTransport`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RemoteHttpRequest {
    /// Full target URL (e.g., `"http://127.0.0.1:8080/v1/chat/completions"`).
    pub url: String,
    /// Target model identifier (e.g., `"edge0-35b"`).
    pub model_id: String,
    /// Optional Bearer API token.
    pub api_key: Option<String>,
    /// Additional HTTP headers.
    pub headers: HashMap<String, String>,
    /// JSON-serialized request body.
    pub body_json: String,
}

/// Summary response returned when an SSE stream completes.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RemoteHttpResponse {
    /// HTTP status code (e.g., `200`).
    pub status_code: u16,
    /// Number of SSE `data:` frames processed.
    pub frames_received: usize,
}

/// Cross-platform HTTP/SSE client transport trait (`docs/agent_core.md` §12.3).
///
/// Abstracts [`ReqwestTransport`] (Native) and [`BrowserFetchTransport`] (Web `fetch` + `ReadableStream` / `FlutterHttpBridge`).
pub trait HttpClientTransport: Send + Sync + fmt::Debug {
    /// Executes an HTTP POST request and streams parsed [`SseFrame`] records to `on_frame`.
    fn stream_sse<'a>(
        &'a self,
        request: RemoteHttpRequest,
        on_frame: Box<dyn FnMut(SseFrame) -> Result<(), ChatError> + Send + 'a>,
    ) -> StoreFuture<'a, RemoteHttpResponse>;

    /// Executes an HTTP POST request delivering [`SseFrame`] records over a bounded async channel
    /// so slow consumers apply natural socket backpressure without unbounded memory buffering.
    fn stream_sse_backpressured(
        &self,
        request: RemoteHttpRequest,
        frame_tx: tokio::sync::mpsc::Sender<SseFrame>,
    ) -> StoreFuture<'_, RemoteHttpResponse> {
        Box::pin(async move {
            let mut overflow_queue: VecDeque<SseFrame> = VecDeque::new();
            let resp = self
                .stream_sse(
                    request,
                    Box::new(|frame| {
                        if overflow_queue.is_empty() {
                            match frame_tx.try_send(frame) {
                                Ok(()) => Ok(()),
                                Err(tokio::sync::mpsc::error::TrySendError::Full(f)) => {
                                    overflow_queue.push_back(f);
                                    Ok(())
                                }
                                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                                    Err(ChatError::BackendError {
                                        details: "SSE frame receiver closed".to_owned(),
                                    })
                                }
                            }
                        } else {
                            overflow_queue.push_back(frame);
                            Ok(())
                        }
                    }),
                )
                .await?;
            while let Some(queued) = overflow_queue.pop_front() {
                if frame_tx.send(queued).await.is_err() {
                    break;
                }
            }
            Ok(resp)
        })
    }

    /// Returns `true` if this transport replays a fixed in-memory mock buffer without a live socket.
    fn is_static_mock(&self) -> bool {
        false
    }

    /// Returns the most recent [`RemoteQuotaSnapshot`] captured from HTTP response headers, if any.
    fn latest_quota_snapshot(&self) -> Option<RemoteQuotaSnapshot> {
        None
    }

    /// Best-effort background cancellation (`DELETE /v1/chat/completions/{id}`) for an aborted `flm-serve` stream.
    fn abort_remote_completion(
        &self,
        _completions_url: String,
        _completion_id: String,
        _api_key: Option<String>,
    ) {
    }
}

/// Native HTTP/SSE transport backed by `reqwest::Client` (`docs/agent_core.md` §12.3).
///
/// Configures `MOBILE_CGNAT_POOL_IDLE_TIMEOUT` (`25s`), `MOBILE_CGNAT_TCP_KEEPALIVE` (`15s`),
/// `Accept-Encoding: gzip, identity` with pure-Rust `flate2` streaming decompression, and
/// separate pre-header `upload_and_ttft_timeout` vs post-header `chunk_idle_timeout`.
#[derive(Debug, Clone)]
pub struct ReqwestTransport {
    #[cfg(not(target_arch = "wasm32"))]
    client: Result<reqwest::Client, String>,
    #[cfg(not(target_arch = "wasm32"))]
    credentialed_client: Result<reqwest::Client, String>,
    connect_timeout: std::time::Duration,
    chunk_idle_timeout: Option<std::time::Duration>,
    fallback_chunks: Option<Arc<[Vec<u8>]>>,
    latest_quota: Arc<std::sync::RwLock<Option<RemoteQuotaSnapshot>>>,
}

#[cfg(not(target_arch = "wasm32"))]
const MAX_SSE_REDIRECT_HOPS: usize = 5;

#[cfg(not(target_arch = "wasm32"))]
fn url_has_raw_backslash_in_authority(raw_url: &str) -> bool {
    let trimmed = raw_url.trim();
    let Some((_scheme, after_colon)) = trimmed.split_once("://") else {
        return trimmed.contains('\\');
    };
    let authority = after_colon.split(['/', '?', '#']).next().unwrap_or("");
    authority.contains('\\')
}

#[cfg(not(target_arch = "wasm32"))]
fn is_loopback_parsed_url_host(url: &reqwest::Url) -> bool {
    let Some(host_raw) = url.host_str() else {
        return false;
    };
    let inner = host_raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host_raw);
    if inner.eq_ignore_ascii_case("localhost") {
        return true;
    }
    inner
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(not(target_arch = "wasm32"))]
fn is_same_origin(a: &reqwest::Url, b: &reqwest::Url) -> bool {
    a.scheme().eq_ignore_ascii_case(b.scheme())
        && a.host_str()
            .zip(b.host_str())
            .is_some_and(|(ha, hb)| ha.eq_ignore_ascii_case(hb))
        && a.port_or_known_default() == b.port_or_known_default()
}

/// Returns `true` when an HTTP request header name carries authentication or secret material
/// (`cookie`, or containing `auth`, `token`, `key`, or `secret`, excluding `accept`/`content-`).
#[must_use]
pub fn header_name_is_credentialed(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower == "accept" || lower.starts_with("accept-") || lower.starts_with("content-") {
        return false;
    }
    lower == "cookie"
        || lower.contains("auth")
        || lower.contains("token")
        || lower.contains("key")
        || lower.contains("secret")
}

#[cfg(not(target_arch = "wasm32"))]
fn request_carries_sensitive_credentials(request: &RemoteHttpRequest) -> bool {
    if request
        .api_key
        .as_deref()
        .is_some_and(|k| !k.trim().is_empty())
    {
        return true;
    }
    request
        .headers
        .keys()
        .any(|name| header_name_is_credentialed(name))
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_sse_transport_request_url(
    raw_url: &str,
    has_credentials: bool,
) -> Result<(), ChatError> {
    if url_has_raw_backslash_in_authority(raw_url) {
        return Err(ChatError::InvalidArgument {
            reason: "invalid transport URL: backslash in authority is forbidden".to_owned(),
        });
    }
    let parsed = reqwest::Url::parse(raw_url.trim()).map_err(|err| ChatError::InvalidArgument {
        reason: format!("invalid transport URL '{raw_url}': {err}"),
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(ChatError::InvalidArgument {
            reason: "invalid transport URL: embedded userinfo credentials are forbidden".to_owned(),
        });
    }
    let scheme = parsed.scheme();
    let is_https = scheme.eq_ignore_ascii_case("https");
    let is_http = scheme.eq_ignore_ascii_case("http");
    if !is_https && !is_http {
        return Err(ChatError::InvalidArgument {
            reason: format!("unsupported transport URL scheme '{scheme}'"),
        });
    }
    let Some(host_raw) = parsed.host_str().filter(|h| !h.is_empty()) else {
        return Err(ChatError::InvalidArgument {
            reason: "invalid transport URL: missing host".to_owned(),
        });
    };
    let is_loopback = is_loopback_parsed_url_host(&parsed);
    if !is_loopback {
        let inner_host = host_raw
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(host_raw);
        if flm_config::ssrf::is_ssrf_blocked_hostname(inner_host) {
            return Err(ChatError::InvalidArgument {
                reason: format!("SSRF protection blocked restricted hostname '{inner_host}'"),
            });
        }
        if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(inner_host)
            && flm_config::ssrf::is_non_global_ip(&ip)
        {
            return Err(ChatError::InvalidArgument {
                reason: format!("SSRF protection blocked non-global IP '{ip}'"),
            });
        }
    }
    if has_credentials && is_http && !is_loopback {
        return Err(ChatError::InvalidArgument {
            reason: "refusing to transmit API credentials over non-loopback plaintext HTTP"
                .to_owned(),
        });
    }
    Ok(())
}

impl Default for ReqwestTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl ReqwestTransport {
    #[cfg(not(target_arch = "wasm32"))]
    fn build_reqwest_client(
        connect_timeout: std::time::Duration,
        block_cross_origin_redirects: bool,
    ) -> Result<reqwest::Client, String> {
        if let Err(e) = rustls::crypto::aws_lc_rs::default_provider().install_default() {
            tracing::debug!(error = ?e, "Rustls default crypto provider already installed");
        }
        let redirect_policy = reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= MAX_SSE_REDIRECT_HOPS {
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
            if attempt
                .previous()
                .iter()
                .any(|prev| prev.scheme().eq_ignore_ascii_case("https"))
                && !next_scheme.eq_ignore_ascii_case("https")
            {
                return attempt.error("refusing HTTPS-to-HTTP redirect scheme downgrade");
            }
            if block_cross_origin_redirects
                && let Some(origin) = attempt.previous().first()
                && !is_same_origin(origin, next)
            {
                return attempt.error("refusing cross-origin redirect on credentialed request");
            }
            if let Some(origin) = attempt.previous().first() {
                let same_loopback_origin =
                    is_loopback_parsed_url_host(origin) && is_same_origin(origin, next);
                if !same_loopback_origin {
                    let next_host_raw = next.host_str().unwrap_or("");
                    let next_inner = next_host_raw
                        .strip_prefix('[')
                        .and_then(|s| s.strip_suffix(']'))
                        .unwrap_or(next_host_raw);
                    if is_loopback_parsed_url_host(next)
                        || flm_config::ssrf::is_ssrf_blocked_hostname(next_inner)
                        || flm_config::ssrf::parse_ip_or_numeric_host(next_inner)
                            .is_some_and(|ip| flm_config::ssrf::is_non_global_ip(&ip))
                    {
                        return attempt
                            .error("refusing redirect to non-global or SSRF-blocked target");
                    }
                }
            }
            attempt.follow()
        });
        reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .pool_idle_timeout(MOBILE_CGNAT_POOL_IDLE_TIMEOUT)
            .tcp_keepalive(MOBILE_CGNAT_TCP_KEEPALIVE)
            .redirect(redirect_policy)
            .tcp_nodelay(true)
            .build()
            .map_err(|err| {
                tracing::error!(error = %err, "reqwest::Client::builder failed in ReqwestTransport");
                format!("failed building hardened SSE reqwest::Client: {err}")
            })
    }

    /// Creates a new `ReqwestTransport` with bounded connect timeout (`DEFAULT_CONNECT_TIMEOUT_MS`),
    /// `25s` CGNAT pool idle timeout, and `15s` TCP keepalive.
    #[must_use]
    pub fn new() -> Self {
        let connect_timeout = std::time::Duration::from_millis(DEFAULT_CONNECT_TIMEOUT_MS);
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            client: Self::build_reqwest_client(connect_timeout, false),
            #[cfg(not(target_arch = "wasm32"))]
            credentialed_client: Self::build_reqwest_client(connect_timeout, true),
            connect_timeout,
            chunk_idle_timeout: None,
            fallback_chunks: None,
            latest_quota: Arc::new(std::sync::RwLock::new(None)),
        }
    }

    /// Configures the bounded TCP/TLS connection establishment timeout (separate from per-chunk read idle timeout).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_connect_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.connect_timeout = timeout;
        self.client = Self::build_reqwest_client(timeout, false);
        self.credentialed_client = Self::build_reqwest_client(timeout, true);
        self
    }

    /// Configures the bounded connection establishment timeout on `wasm32`.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn with_connect_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Configures an optional post-header per-chunk read idle timeout (resets whenever any bytes or `: keepalive` arrive).
    #[must_use]
    pub const fn with_chunk_idle_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.chunk_idle_timeout = Some(timeout);
        self
    }

    /// Returns the configured TCP/TLS connection establishment timeout.
    #[must_use]
    pub const fn connect_timeout(&self) -> std::time::Duration {
        self.connect_timeout
    }

    /// Returns the configured per-chunk read idle timeout, if set on the transport.
    #[must_use]
    pub const fn chunk_idle_timeout(&self) -> Option<std::time::Duration> {
        self.chunk_idle_timeout
    }

    /// Creates a `ReqwestTransport` with pre-configured SSE byte chunks for offline/deterministic testing.
    #[must_use]
    pub fn with_mock_sse_chunks(chunks: Vec<Vec<u8>>) -> Self {
        let connect_timeout = std::time::Duration::from_millis(DEFAULT_CONNECT_TIMEOUT_MS);
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            client: Self::build_reqwest_client(connect_timeout, false),
            #[cfg(not(target_arch = "wasm32"))]
            credentialed_client: Self::build_reqwest_client(connect_timeout, true),
            connect_timeout,
            chunk_idle_timeout: None,
            fallback_chunks: Some(chunks.into()),
            latest_quota: Arc::new(std::sync::RwLock::new(None)),
        }
    }

    pub(super) fn stream_mock_sse_chunks(
        chunks: &[Vec<u8>],
        on_frame: &mut (dyn FnMut(SseFrame) -> Result<(), ChatError> + Send),
    ) -> Result<RemoteHttpResponse, ChatError> {
        let mut parser = SseLineParser::new();
        let mut frames_received: usize = 0;
        for chunk in chunks {
            let parsed_frames = parser
                .try_push_bytes(chunk)
                .map_err(|reason| ChatError::BackendError { details: reason })?;
            for frame in parsed_frames {
                let is_done = frame.is_done;
                frames_received = frames_received.saturating_add(1);
                on_frame(frame)?;
                if is_done {
                    return Ok(RemoteHttpResponse {
                        status_code: HTTP_STATUS_OK,
                        frames_received,
                    });
                }
            }
        }
        for frame in parser.finish() {
            frames_received = frames_received.saturating_add(1);
            on_frame(frame)?;
        }
        Ok(RemoteHttpResponse {
            status_code: HTTP_STATUS_OK,
            frames_received,
        })
    }

    async fn stream_mock_sse_chunks_async(
        chunks: &[Vec<u8>],
        frame_tx: &tokio::sync::mpsc::Sender<SseFrame>,
    ) -> Result<RemoteHttpResponse, ChatError> {
        let mut parser = SseLineParser::new();
        let mut frames_received: usize = 0;
        for chunk in chunks {
            let parsed_frames = parser
                .try_push_bytes(chunk)
                .map_err(|reason| ChatError::BackendError { details: reason })?;
            for frame in parsed_frames {
                let is_done = frame.is_done;
                frames_received = frames_received.saturating_add(1);
                if frame_tx.send(frame).await.is_err() {
                    return Ok(RemoteHttpResponse {
                        status_code: HTTP_STATUS_OK,
                        frames_received,
                    });
                }
                if is_done {
                    return Ok(RemoteHttpResponse {
                        status_code: HTTP_STATUS_OK,
                        frames_received,
                    });
                }
            }
        }
        for frame in parser.finish() {
            frames_received = frames_received.saturating_add(1);
            if frame_tx.send(frame).await.is_err() {
                break;
            }
        }
        Ok(RemoteHttpResponse {
            status_code: HTTP_STATUS_OK,
            frames_received,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn send_and_validate_sse_request_raw(
        &self,
        request: &RemoteHttpRequest,
    ) -> Result<(u16, Option<String>, bool, reqwest::Response), ChatError> {
        let has_credentials = request_carries_sensitive_credentials(request);
        validate_sse_transport_request_url(&request.url, has_credentials)?;
        let active_client = if has_credentials {
            &self.credentialed_client
        } else {
            &self.client
        }
        .as_ref()
        .map_err(|reason| ChatError::BackendError {
            details: reason.clone(),
        })?;
        let mut req_builder = active_client
            .post(&request.url)
            .header("Accept", "text/event-stream")
            .header("Accept-Encoding", ACCEPT_ENCODING_GZIP_IDENTITY)
            .header("Content-Type", "application/json")
            .body(request.body_json.clone());

        if let Some(api_key) = &request.api_key
            && !request.headers.contains_key("x-goog-api-key")
            && !request
                .headers
                .contains_key(crate::remote_providers::ANTHROPIC_API_KEY_HEADER)
        {
            req_builder = req_builder.bearer_auth(api_key);
        }
        for (k, v) in &request.headers {
            req_builder = req_builder.header(k, v);
        }

        let upload_ttft_dur = std::time::Duration::from_millis(compute_upload_and_ttft_timeout_ms(
            request.body_json.len(),
        ));
        let response = tokio::time::timeout(upload_ttft_dur, req_builder.send())
            .await
            .map_err(|elapsed| ChatError::BackendUnreachable {
                endpoint: request.url.clone(),
                reason: format!("upload/TTFT timeout after {elapsed} before HTTP response headers"),
            })?
            .map_err(|err| ChatError::BackendUnreachable {
                endpoint: request.url.clone(),
                reason: err.to_string(),
            })?;

        let status_code = response.status().as_u16();
        let mut resp_headers = HashMap::new();
        for (name, val) in response.headers() {
            match val.to_str() {
                Ok(val_str) => {
                    resp_headers.insert(name.as_str().to_owned(), val_str.to_owned());
                }
                Err(err) => {
                    tracing::trace!(header = %name, error = %err, "skipping non-ASCII response header");
                }
            }
        }
        let is_gzip = gzip_stream::is_gzip_content_encoding(
            resp_headers.get("content-encoding").map(String::as_str),
        );
        let snap = RemoteQuotaSnapshot::from_headers(&resp_headers);
        if snap.is_populated() {
            let mut guard = self
                .latest_quota
                .write()
                .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
            *guard = Some(snap);
        }

        if !response.status().is_success() {
            let err_body = match gzip_stream::read_bounded_response_utf8(
                response,
                is_gzip,
                gzip_stream::MAX_REMOTE_ERROR_BODY_BYTES,
                gzip_stream::REMOTE_ERROR_BODY_TIMEOUT,
            )
            .await
            {
                Ok(txt) => txt,
                Err(err) => {
                    tracing::debug!(error = %err, "failed reading or decoding error response body from remote endpoint");
                    format!("[unreadable error body: {err}]")
                }
            };
            let base_msg = format!(
                "HTTP {} from remote endpoint '{}': {}",
                status_code, request.url, err_body
            );
            let details = attach_response_headers_diagnostic(&base_msg, &resp_headers);
            return Err(ChatError::BackendError { details });
        }

        let header_comp_id = resp_headers
            .get(HEADER_FLM_COMPLETION_ID)
            .or_else(|| resp_headers.get(HEADER_FLM_STREAM_ID))
            .cloned();
        Ok((status_code, header_comp_id, is_gzip, response))
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn pump_reqwest_byte_stream_sync_cb(
        &self,
        url: &str,
        status_code: u16,
        is_gzip: bool,
        response: reqwest::Response,
        on_frame: &mut (dyn FnMut(SseFrame) -> Result<(), ChatError> + Send),
    ) -> Result<RemoteHttpResponse, ChatError> {
        let mut parser = SseLineParser::new();
        let mut gz_decoder = is_gzip.then(gzip_stream::StreamingGzipDecoder::new);
        let mut frames_received: usize = 0;
        let mut byte_stream = response.bytes_stream();

        loop {
            let next_chunk_opt = if let Some(idle_dur) = self.chunk_idle_timeout {
                match tokio::time::timeout(idle_dur, byte_stream.next()).await {
                    Ok(opt) => opt,
                    Err(_elapsed) => {
                        return Err(ChatError::BackendUnreachable {
                            endpoint: url.to_owned(),
                            reason: format!(
                                "SSE stream chunk idle timeout ({} ms) exceeded on zombie socket",
                                idle_dur.as_millis()
                            ),
                        });
                    }
                }
            } else {
                byte_stream.next().await
            };
            let Some(chunk_res) = next_chunk_opt else {
                break;
            };
            let chunk = chunk_res.map_err(|err| ChatError::BackendError {
                details: format!("SSE stream read error from '{url}': {err}"),
            })?;
            let plain_bytes: Vec<u8>;
            let slice_to_parse: &[u8] = if let Some(ref mut gz) = gz_decoder {
                plain_bytes =
                    gz.push_compressed(&chunk)
                        .map_err(|err| ChatError::BackendUnreachable {
                            endpoint: url.to_owned(),
                            reason: format!("gzip SSE stream decode error: {err}"),
                        })?;
                &plain_bytes
            } else {
                &chunk
            };
            let parsed_frames = parser.try_push_bytes(slice_to_parse).map_err(|reason| {
                ChatError::BackendError {
                    details: format!("SSE frame error from '{url}': {reason}"),
                }
            })?;
            if parsed_frames.is_empty() {
                if !chunk.is_empty() {
                    on_frame(SseFrame::keepalive())?;
                }
                continue;
            }
            for frame in parsed_frames {
                let is_done = frame.is_done;
                frames_received = frames_received.saturating_add(1);
                on_frame(frame)?;
                if is_done {
                    return Ok(RemoteHttpResponse {
                        status_code,
                        frames_received,
                    });
                }
            }
        }

        if let Some(gz) = gz_decoder {
            let tail = gz.finish().map_err(|err| ChatError::BackendUnreachable {
                endpoint: url.to_owned(),
                reason: format!("gzip SSE stream trailer error: {err}"),
            })?;
            if !tail.is_empty() {
                let tail_frames =
                    parser
                        .try_push_bytes(&tail)
                        .map_err(|reason| ChatError::BackendError {
                            details: format!("SSE frame error from '{url}': {reason}"),
                        })?;
                for frame in tail_frames {
                    let is_done = frame.is_done;
                    frames_received = frames_received.saturating_add(1);
                    on_frame(frame)?;
                    if is_done {
                        return Ok(RemoteHttpResponse {
                            status_code,
                            frames_received,
                        });
                    }
                }
            }
        }

        for frame in parser.finish() {
            frames_received = frames_received.saturating_add(1);
            on_frame(frame)?;
        }

        Ok(RemoteHttpResponse {
            status_code,
            frames_received,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn pump_reqwest_byte_stream_channel(
        &self,
        url: &str,
        status_code: u16,
        is_gzip: bool,
        response: reqwest::Response,
        frame_tx: &tokio::sync::mpsc::Sender<SseFrame>,
    ) -> Result<RemoteHttpResponse, ChatError> {
        let mut parser = SseLineParser::new();
        let mut gz_decoder = is_gzip.then(gzip_stream::StreamingGzipDecoder::new);
        let mut frames_received: usize = 0;
        let mut byte_stream = response.bytes_stream();

        loop {
            let next_chunk_opt = if let Some(idle_dur) = self.chunk_idle_timeout {
                match tokio::time::timeout(idle_dur, byte_stream.next()).await {
                    Ok(opt) => opt,
                    Err(_elapsed) => {
                        return Err(ChatError::BackendUnreachable {
                            endpoint: url.to_owned(),
                            reason: format!(
                                "SSE stream chunk idle timeout ({} ms) exceeded on zombie socket",
                                idle_dur.as_millis()
                            ),
                        });
                    }
                }
            } else {
                byte_stream.next().await
            };
            let Some(chunk_res) = next_chunk_opt else {
                break;
            };
            let chunk = chunk_res.map_err(|err| ChatError::BackendError {
                details: format!("SSE stream read error from '{url}': {err}"),
            })?;
            let plain_bytes: Vec<u8>;
            let slice_to_parse: &[u8] = if let Some(ref mut gz) = gz_decoder {
                plain_bytes =
                    gz.push_compressed(&chunk)
                        .map_err(|err| ChatError::BackendUnreachable {
                            endpoint: url.to_owned(),
                            reason: format!("gzip SSE stream decode error: {err}"),
                        })?;
                &plain_bytes
            } else {
                &chunk
            };
            let parsed_frames = parser.try_push_bytes(slice_to_parse).map_err(|reason| {
                ChatError::BackendError {
                    details: format!("SSE frame error from '{url}': {reason}"),
                }
            })?;
            if parsed_frames.is_empty() {
                if !chunk.is_empty() && frame_tx.send(SseFrame::keepalive()).await.is_err() {
                    return Ok(RemoteHttpResponse {
                        status_code,
                        frames_received,
                    });
                }
                continue;
            }
            for frame in parsed_frames {
                let is_done = frame.is_done;
                frames_received = frames_received.saturating_add(1);
                if frame_tx.send(frame).await.is_err() {
                    return Ok(RemoteHttpResponse {
                        status_code,
                        frames_received,
                    });
                }
                if is_done {
                    return Ok(RemoteHttpResponse {
                        status_code,
                        frames_received,
                    });
                }
            }
        }

        if let Some(gz) = gz_decoder {
            let tail = gz.finish().map_err(|err| ChatError::BackendUnreachable {
                endpoint: url.to_owned(),
                reason: format!("gzip SSE stream trailer error: {err}"),
            })?;
            if !tail.is_empty() {
                let tail_frames =
                    parser
                        .try_push_bytes(&tail)
                        .map_err(|reason| ChatError::BackendError {
                            details: format!("SSE frame error from '{url}': {reason}"),
                        })?;
                for frame in tail_frames {
                    let is_done = frame.is_done;
                    frames_received = frames_received.saturating_add(1);
                    if frame_tx.send(frame).await.is_err() || is_done {
                        return Ok(RemoteHttpResponse {
                            status_code,
                            frames_received,
                        });
                    }
                }
            }
        }

        for frame in parser.finish() {
            frames_received = frames_received.saturating_add(1);
            if frame_tx.send(frame).await.is_err() {
                break;
            }
        }

        Ok(RemoteHttpResponse {
            status_code,
            frames_received,
        })
    }
}

impl HttpClientTransport for ReqwestTransport {
    fn is_static_mock(&self) -> bool {
        self.fallback_chunks.is_some()
    }

    fn latest_quota_snapshot(&self) -> Option<RemoteQuotaSnapshot> {
        self.latest_quota
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    fn abort_remote_completion(
        &self,
        completions_url: String,
        completion_id: String,
        api_key: Option<String>,
    ) {
        if self.fallback_chunks.is_some() {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(delete_url) =
                gzip_stream::build_flm_serve_delete_url(&completions_url, &completion_id)
            else {
                tracing::debug!(
                    completion_id = %completion_id,
                    "rejected unsafe or empty completion_id for flm-serve abort DELETE"
                );
                return;
            };
            let clean_key = api_key
                .as_deref()
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .map(ToOwned::to_owned);
            if let Err(err) = validate_sse_transport_request_url(&delete_url, clean_key.is_some()) {
                tracing::debug!(url = %delete_url, error = %err, "blocked flm-serve abort DELETE URL");
                return;
            }
            let Ok(parsed) = reqwest::Url::parse(&delete_url) else {
                return;
            };
            let Some(raw_host) = parsed.host_str() else {
                return;
            };
            let host = raw_host
                .trim_start_matches('[')
                .trim_end_matches(']')
                .to_owned();
            let port = parsed.port_or_known_default().unwrap_or(80);
            let literal_ip = flm_config::ssrf::parse_ip_or_numeric_host(&host);
            if let Some(ip) = literal_ip {
                if flm_config::ssrf::is_ssrf_blocked_ip_ext(&ip, true, true) {
                    tracing::warn!(url = %delete_url, %ip, "SSRF guard blocked flm-serve abort DELETE IP");
                    return;
                }
            } else if flm_config::ssrf::is_ssrf_blocked_hostname(&host) {
                tracing::warn!(url = %delete_url, %host, "SSRF guard blocked flm-serve abort DELETE hostname");
                return;
            }

            let Ok(rt_handle) = tokio::runtime::Handle::try_current() else {
                return;
            };
            let pooled_client = if clean_key.is_some() {
                self.credentialed_client.clone()
            } else {
                self.client.clone()
            };
            rt_handle.spawn(async move {
                let client = if literal_ip.is_some() {
                    match pooled_client {
                        Ok(c) => c,
                        Err(err) => {
                            tracing::debug!(error = %err, "pooled reqwest::Client unavailable for flm-serve abort DELETE");
                            return;
                        }
                    }
                } else {
                    let lookup = tokio::time::timeout(
                        gzip_stream::FLM_SERVE_ABORT_DELETE_TIMEOUT,
                        tokio::net::lookup_host((host.as_str(), port)),
                    )
                    .await;
                    let resolved: Vec<std::net::SocketAddr> = match lookup {
                        Ok(Ok(iter)) => iter.collect(),
                        Ok(Err(err)) => {
                            tracing::debug!(error = %err, %host, "DNS lookup failed for flm-serve abort DELETE");
                            return;
                        }
                        Err(elapsed) => {
                            tracing::debug!(error = %elapsed, %host, "DNS lookup timed out for flm-serve abort DELETE");
                            return;
                        }
                    };
                    if resolved.is_empty()
                        || resolved
                            .iter()
                            .any(|a| flm_config::ssrf::is_ssrf_blocked_ip_ext(&a.ip(), true, true))
                    {
                        tracing::warn!(%host, "SSRF guard blocked resolved IP for flm-serve abort DELETE");
                        return;
                    }
                    match reqwest::Client::builder()
                        .timeout(gzip_stream::FLM_SERVE_ABORT_DELETE_TIMEOUT)
                        .redirect(reqwest::redirect::Policy::none())
                        .resolve_to_addrs(&host, &resolved)
                        .build()
                    {
                        Ok(pinned) => pinned,
                        Err(err) => {
                            tracing::debug!(error = %err, "failed building pinned client for flm-serve abort DELETE");
                            return;
                        }
                    }
                };
                let mut req = client.delete(&delete_url);
                if let Some(ref key) = clean_key {
                    req = req.bearer_auth(key);
                }
                match tokio::time::timeout(gzip_stream::FLM_SERVE_ABORT_DELETE_TIMEOUT, req.send())
                    .await
                {
                    Ok(Ok(_resp)) => {}
                    Ok(Err(err)) => {
                        tracing::debug!(url = %delete_url, error = %err, "best-effort flm-serve abort DELETE failed");
                    }
                    Err(elapsed) => {
                        tracing::debug!(url = %delete_url, error = %elapsed, "best-effort flm-serve abort DELETE timed out");
                    }
                }
            });
        }
        #[cfg(target_arch = "wasm32")]
        {
            tracing::trace!(
                url = completions_url,
                completion_id,
                has_api_key = api_key.is_some(),
                "skipping background flm-serve abort DELETE on wasm32"
            );
        }
    }

    fn stream_sse<'a>(
        &'a self,
        request: RemoteHttpRequest,
        mut on_frame: Box<dyn FnMut(SseFrame) -> Result<(), ChatError> + Send + 'a>,
    ) -> StoreFuture<'a, RemoteHttpResponse> {
        Box::pin(async move {
            if let Some(chunks) = &self.fallback_chunks {
                return Self::stream_mock_sse_chunks(chunks, &mut *on_frame);
            }

            #[cfg(not(target_arch = "wasm32"))]
            {
                let (status_code, header_comp_id, is_gzip, response) =
                    self.send_and_validate_sse_request_raw(&request).await?;
                on_frame(SseFrame::keepalive_with_completion_id(
                    header_comp_id.as_deref(),
                ))?;
                self.pump_reqwest_byte_stream_sync_cb(
                    &request.url,
                    status_code,
                    is_gzip,
                    response,
                    &mut *on_frame,
                )
                .await
            }

            #[cfg(target_arch = "wasm32")]
            {
                Err(ChatError::BackendUnreachable {
                    endpoint: request.url,
                    reason:
                        "ReqwestTransport network socket requires BrowserFetchTransport on wasm32"
                            .to_owned(),
                })
            }
        })
    }

    fn stream_sse_backpressured(
        &self,
        request: RemoteHttpRequest,
        frame_tx: tokio::sync::mpsc::Sender<SseFrame>,
    ) -> StoreFuture<'_, RemoteHttpResponse> {
        Box::pin(async move {
            if let Some(chunks) = &self.fallback_chunks {
                return Self::stream_mock_sse_chunks_async(chunks, &frame_tx).await;
            }

            #[cfg(not(target_arch = "wasm32"))]
            {
                let (status_code, header_comp_id, is_gzip, response) =
                    self.send_and_validate_sse_request_raw(&request).await?;
                if frame_tx
                    .send(SseFrame::keepalive_with_completion_id(
                        header_comp_id.as_deref(),
                    ))
                    .await
                    .is_err()
                {
                    return Ok(RemoteHttpResponse {
                        status_code,
                        frames_received: 0,
                    });
                }
                self.pump_reqwest_byte_stream_channel(
                    &request.url,
                    status_code,
                    is_gzip,
                    response,
                    &frame_tx,
                )
                .await
            }

            #[cfg(target_arch = "wasm32")]
            {
                drop(frame_tx);
                Err(ChatError::BackendUnreachable {
                    endpoint: request.url,
                    reason:
                        "ReqwestTransport network socket requires BrowserFetchTransport on wasm32"
                            .to_owned(),
                })
            }
        })
    }
}
