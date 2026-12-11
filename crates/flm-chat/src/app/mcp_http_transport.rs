#![forbid(unsafe_code)]
//! Streamable HTTP MCP client transport (`L84.B.2`).
//!
//! Every JSON-RPC message is `POST`ed to the server URL with
//! `Accept: application/json, text/event-stream`. Replies are accepted either as a single JSON
//! body or as an SSE stream (parsed incrementally with [`SseLineParser`]). The `Mcp-Session-Id`
//! header handed out by the server is echoed on every later request and released with `DELETE`
//! on shutdown. Plain `http://` is only accepted for loopback hosts; everything else must be
//! `https://`.

use std::{
    fmt,
    sync::{
        RwLock,
        atomic::{AtomicI64, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::mcp::{
    McpError, McpRpcLogEntry, McpServerTransport, McpToolSpec, McpTrafficLog, McpTransportFuture,
    ToolsCallResult, TransportDescription, TransportKind,
    transport::jsonrpc::{
        IncomingFrame, InitializeParams, InitializeResult, JsonRpcId, JsonRpcNotificationRef,
        JsonRpcRequestRef, JsonRpcResponse, MCP_ACCEPTED_PROTOCOL_VERSIONS, METHOD_INITIALIZE,
        METHOD_INITIALIZED, METHOD_TOOLS_CALL, METHOD_TOOLS_LIST, ToolsCallParamsRef,
        ToolsListParams, ToolsListResult, parse_incoming_frame,
    },
};
use futures::StreamExt;
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderName, HeaderValue};
use serde::{Serialize, de::DeserializeOwned};

use crate::remote_transport::{
    ACCEPT_ENCODING_GZIP_IDENTITY, MOBILE_CGNAT_POOL_IDLE_TIMEOUT, MOBILE_CGNAT_TCP_KEEPALIVE,
    SseLineParser, gzip_stream,
};

/// Default request/TTFT timeout (`60 s`) for Streamable HTTP MCP calls over mobile/remote links.
pub const DEFAULT_MCP_HTTP_REQUEST_TIMEOUT: Duration = Duration::from_mins(1);

/// Header carrying the server-assigned session identifier.
pub const MCP_SESSION_ID_HEADER: &str = "mcp-session-id";

/// Header carrying the negotiated protocol version on post-handshake requests.
pub const MCP_PROTOCOL_VERSION_HEADER: &str = "mcp-protocol-version";

/// `Accept` value announcing that both JSON and SSE replies are understood.
const ACCEPT_JSON_OR_SSE: &str = "application/json, text/event-stream";

/// JSON request/response media type.
const MEDIA_TYPE_JSON: &str = "application/json";

/// SSE response media type.
const MEDIA_TYPE_SSE: &str = "text/event-stream";

/// Maximum number of body bytes quoted in an HTTP error.
const ERROR_BODY_PREVIEW_BYTES: usize = 200;

/// Upper bound on `tools/list` pages followed before the cursor chain is declared cyclic.
const MAX_TOOLS_LIST_PAGES: usize = 64;

/// First request id handed out by a fresh transport.
const FIRST_REQUEST_ID: i64 = 1;

/// URL scheme prefixes.
const HTTPS_PREFIX: &str = "https://";
const HTTP_PREFIX: &str = "http://";

/// Hosts for which plain `http://` is tolerated (no bearer token leaves the machine).
const LOOPBACK_HOSTS: [&str; 3] = ["127.0.0.1", "localhost", "[::1]"];

/// Characters ending the host part of an authority (`host:port/path`).
const HOST_TERMINATORS: [char; 5] = [':', '/', '?', '#', '@'];

/// Authority terminators separating authority (`[userinfo@]host[:port]`) from path/query/fragment.
const AUTHORITY_TERMINATORS: [char; 3] = ['/', '?', '#'];

/// Redaction marker used when describing a transport that carries a bearer token.
const REDACTED_TOKEN: &str = "<redacted>";

/// MCP client transport speaking streamable HTTP.
pub struct HttpMcpTransport {
    server_id: String,
    url: String,
    auth_token: Option<String>,
    client: reqwest::Client,
    log: McpTrafficLog,
    timeout: Duration,
    next_id: AtomicI64,
    session_id: RwLock<Option<String>>,
    negotiated_version: RwLock<Option<String>>,
    handshake: tokio::sync::Mutex<Option<InitializeResult>>,
}

impl fmt::Debug for HttpMcpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HttpMcpTransport")
            .field("server_id", &self.server_id)
            .field("url", &self.url)
            .field(
                "auth_token",
                &self.auth_token.as_ref().map(|_token| REDACTED_TOKEN),
            )
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// Validates that `url` is `https://<non-empty-host>…` or `http://<loopback>…` with no userinfo (`@`).
fn validate_url(server_id: &str, url: &str) -> Result<(), McpError> {
    let configuration_error = |reason: String| McpError::Configuration {
        server_id: server_id.to_owned(),
        reason,
    };
    let (is_https, after_scheme) = if let Some(rest) = url.strip_prefix(HTTPS_PREFIX) {
        (true, rest)
    } else if let Some(rest) = url.strip_prefix(HTTP_PREFIX) {
        (false, rest)
    } else {
        return Err(configuration_error(format!(
            "MCP http transport URL '{url}' must start with {HTTPS_PREFIX} or {HTTP_PREFIX}"
        )));
    };
    let authority = after_scheme
        .find(AUTHORITY_TERMINATORS)
        .map_or(after_scheme, |end| {
            after_scheme.get(..end).unwrap_or(after_scheme)
        });
    if authority.contains('@') {
        return Err(configuration_error(format!(
            "MCP http transport URL '{url}' must not contain userinfo ('@') in authority"
        )));
    }
    let host = after_scheme
        .find(HOST_TERMINATORS)
        .map_or(after_scheme, |end| {
            after_scheme.get(..end).unwrap_or(after_scheme)
        });
    let ipv6_host = after_scheme
        .strip_prefix('[')
        .and_then(|rest| rest.find(']'))
        .and_then(|close| after_scheme.get(..=close.saturating_add(1)));
    let host = ipv6_host.unwrap_or(host);
    if host.is_empty() {
        return Err(configuration_error(format!(
            "MCP http transport URL '{url}' has an empty host"
        )));
    }
    if LOOPBACK_HOSTS.contains(&host) {
        return Ok(());
    }
    let inner_host = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    if flm_config::ssrf::is_ssrf_blocked_hostname(inner_host) {
        return Err(configuration_error(format!(
            "MCP http transport blocked restricted SSRF hostname '{inner_host}'"
        )));
    }
    if let Some(ip) = flm_config::ssrf::parse_ip_or_numeric_host(inner_host)
        && flm_config::ssrf::is_non_global_ip(&ip)
    {
        return Err(configuration_error(format!(
            "MCP http transport blocked non-global SSRF IP '{ip}'"
        )));
    }
    if is_https {
        return Ok(());
    }
    Err(configuration_error(format!(
        "plain http:// is only allowed for loopback hosts ({}); use https:// for '{url}'",
        LOOPBACK_HOSTS.join(", ")
    )))
}

impl HttpMcpTransport {
    /// Creates a transport for `server_id` at `url`, optionally sending `auth_token` as a bearer
    /// token, with [`DEFAULT_MCP_HTTP_REQUEST_TIMEOUT`] (`60 s`) and a private traffic log.
    ///
    /// # Errors
    /// Returns [`McpError::Configuration`] when the URL is neither `https://` nor loopback
    /// `http://`, or when the HTTP client cannot be built.
    pub fn new(server_id: &str, url: &str, auth_token: Option<String>) -> Result<Self, McpError> {
        Self::with_options(
            server_id,
            url,
            auth_token,
            McpTrafficLog::default(),
            DEFAULT_MCP_HTTP_REQUEST_TIMEOUT,
        )
    }

    /// Creates a transport logging into `log` with an explicit per-request `timeout`.
    ///
    /// # Errors
    /// Returns [`McpError::Configuration`] as described for [`Self::new`].
    pub fn with_options(
        server_id: &str,
        url: &str,
        auth_token: Option<String>,
        log: McpTrafficLog,
        timeout: Duration,
    ) -> Result<Self, McpError> {
        validate_url(server_id, url)?;
        if let Err(err) = rustls::crypto::aws_lc_rs::default_provider().install_default() {
            tracing::trace!(error = ?err, "rustls ring provider already installed");
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .pool_idle_timeout(MOBILE_CGNAT_POOL_IDLE_TIMEOUT)
            .tcp_keepalive(MOBILE_CGNAT_TCP_KEEPALIVE)
            .timeout(timeout)
            .build()
            .map_err(|err| McpError::Configuration {
                server_id: server_id.to_owned(),
                reason: format!("cannot build HTTP client: {err}"),
            })?;
        Ok(Self {
            server_id: server_id.to_owned(),
            url: url.to_owned(),
            auth_token,
            client,
            log,
            timeout,
            next_id: AtomicI64::new(FIRST_REQUEST_ID),
            session_id: RwLock::new(None),
            negotiated_version: RwLock::new(None),
            handshake: tokio::sync::Mutex::new(None),
        })
    }

    /// Endpoint URL.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Session id assigned by the server, once known.
    #[must_use]
    pub fn session_id(&self) -> Option<String> {
        self.session_id
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone()
    }

    /// Performs the `initialize` / `notifications/initialized` handshake once per session.
    ///
    /// # Errors
    /// Returns [`McpError`] on transport failure or an unsupported protocol version.
    pub async fn initialize(&self) -> Result<InitializeResult, McpError> {
        let mut guard = self.handshake.lock().await;
        if let Some(done) = guard.as_ref() {
            return Ok(done.clone());
        }
        let init_params = InitializeParams::default();
        let result: InitializeResult = self
            .request_once_with(METHOD_INITIALIZE, Some(&init_params))
            .await?;
        if !result.is_protocol_version_accepted() {
            return Err(McpError::UnsupportedProtocolVersion {
                server_id: self.server_id.clone(),
                version: result.protocol_version,
                supported: MCP_ACCEPTED_PROTOCOL_VERSIONS.join(", "),
            });
        }
        *self
            .negotiated_version
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) =
            Some(result.protocol_version.clone());
        self.notify_with::<serde_json::Value>(METHOD_INITIALIZED, None)
            .await?;
        *guard = Some(result.clone());
        drop(guard);
        Ok(result)
    }

    /// Fetches every `tools/list` page and normalizes each tool's `input_schema` (`L104.D.2`).
    ///
    /// # Errors
    /// Returns [`McpError`] on transport failure or a cyclic cursor chain.
    pub async fn list_all_tools(&self) -> Result<Vec<McpToolSpec>, McpError> {
        self.initialize().await?;
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _page in 0..MAX_TOOLS_LIST_PAGES {
            let list_params = ToolsListParams {
                cursor: cursor.take(),
            };
            let page: ToolsListResult = self
                .send_jsonrpc_with(METHOD_TOOLS_LIST, Some(&list_params))
                .await?;
            for mut spec in page.tools {
                spec.input_schema =
                    crate::turn_prompt::normalize_mcp_input_schema(&spec.input_schema);
                tools.push(spec);
            }
            match page.next_cursor {
                Some(next) => cursor = Some(next),
                None => return Ok(tools),
            }
        }
        Err(self.protocol_error(format!(
            "tools/list pagination exceeded {MAX_TOOLS_LIST_PAGES} pages without a final page"
        )))
    }

    /// Encodes a borrowed JSON-RPC 2.0 request envelope directly into its wire JSON string without
    /// cloning `method` or `params` (`L176.D.1`).
    ///
    /// # Errors
    /// Returns [`McpError::ProtocolError`] if JSON serialization fails.
    pub fn encode_jsonrpc_request<'a, P: Serialize>(
        &self,
        id: &'a JsonRpcId,
        method: &'a str,
        params: Option<&'a P>,
    ) -> Result<String, McpError> {
        let request = JsonRpcRequestRef::new(id, method, params);
        serde_json::to_string(&request)
            .map_err(|err| self.protocol_error(format!("cannot encode JSON-RPC frame: {err}")))
    }

    /// Sends a JSON-RPC request borrowing `params: Option<&serde_json::Value>` without cloning (`L176.D.1`).
    ///
    /// Automatically intercepts `HTTP 404 Not Found` on stale/expired `Mcp-Session-Id` (`2025-03-26`
    /// Streamable HTTP spec), clears session state, re-runs `initialize` + `notifications/initialized`,
    /// and replays the failed request once (`L104.D.2`).
    ///
    /// # Errors
    /// Returns [`McpError::Timeout`], [`McpError::Transport`], [`McpError::Rpc`], or
    /// [`McpError::ProtocolError`].
    pub async fn send_jsonrpc<T: DeserializeOwned>(
        &self,
        method: &str,
        params: Option<&serde_json::Value>,
    ) -> Result<T, McpError> {
        self.send_jsonrpc_with(method, params).await
    }

    /// Sends a JSON-RPC request borrowing any `Serialize` `params` directly onto the wire without
    /// allocating an intermediate [`serde_json::Value`] (`L176.D.1`).
    ///
    /// # Errors
    /// Returns [`McpError::Timeout`], [`McpError::Transport`], [`McpError::Rpc`], or
    /// [`McpError::ProtocolError`].
    pub async fn send_jsonrpc_with<P: Serialize + Sync, T: DeserializeOwned>(
        &self,
        method: &str,
        params: Option<&P>,
    ) -> Result<T, McpError> {
        match self.request_once_with(method, params).await {
            Ok(val) => Ok(val),
            Err(McpError::Transport { ref reason, .. })
                if method != METHOD_INITIALIZE && reason.contains("HTTP 404") =>
            {
                tracing::info!(
                    server_id = %self.server_id,
                    method,
                    "MCP session expired (HTTP 404); re-running initialize handshake and replaying request"
                );
                self.reset_session_state().await;
                Box::pin(self.initialize()).await?;
                self.request_once_with(method, params).await
            }
            Err(err) => Err(err),
        }
    }

    /// Sends a JSON-RPC request and decodes its result.
    ///
    /// # Errors
    /// Returns [`McpError::Timeout`], [`McpError::Transport`], [`McpError::Rpc`], or
    /// [`McpError::ProtocolError`].
    pub async fn request<T: DeserializeOwned>(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<T, McpError> {
        self.send_jsonrpc(method, params.as_ref()).await
    }

    async fn reset_session_state(&self) {
        let mut handshake = self.handshake.lock().await;
        *self
            .session_id
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) = None;
        *self
            .negotiated_version
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) = None;
        *handshake = None;
    }

    async fn request_once_with<P: Serialize + Sync, T: DeserializeOwned>(
        &self,
        method: &str,
        params: Option<&P>,
    ) -> Result<T, McpError> {
        let id = JsonRpcId::Number(self.next_id.fetch_add(1, Ordering::Relaxed));
        let request = JsonRpcRequestRef::new(&id, method, params);
        self.log
            .record(McpRpcLogEntry::outbound(&self.server_id, method, &request));
        let started = Instant::now();
        let exchange = self.post_and_read(method, &request, Some(&id));
        let response = match tokio::time::timeout(self.timeout, exchange).await {
            Ok(Ok(Some(response))) => response,
            Ok(Ok(None)) => {
                return Err(
                    self.protocol_error(format!("server sent no JSON-RPC response to '{method}'"))
                );
            }
            Ok(Err(err)) => return Err(err),
            Err(elapsed) => {
                tracing::debug!(
                    server_id = %self.server_id,
                    method = method,
                    error = %elapsed,
                    "MCP HTTP request timed out"
                );
                return Err(McpError::Timeout {
                    server_id: self.server_id.clone(),
                    method: method.to_owned(),
                    timeout_ms: flm_agent::mcp::log::duration_millis(self.timeout),
                });
            }
        };
        self.log.record(McpRpcLogEntry::inbound(
            &self.server_id,
            method,
            &response,
            started.elapsed(),
        ));
        let value = response.into_result(&self.server_id, method)?;
        serde_json::from_value(value)
            .map_err(|err| self.protocol_error(format!("cannot decode '{method}' result: {err}")))
    }

    /// Sends a JSON-RPC notification; any body the server returns is ignored.
    ///
    /// # Errors
    /// Returns [`McpError::Transport`] on a non-2xx status or connection failure.
    pub async fn notify(
        &self,
        method: &str,
        params: Option<serde_json::Value>,
    ) -> Result<(), McpError> {
        self.notify_with(method, params.as_ref()).await
    }

    /// Sends a JSON-RPC notification borrowing `params` without cloning (`L176.D.1`).
    ///
    /// # Errors
    /// Returns [`McpError::Transport`] on a non-2xx status or connection failure.
    pub async fn notify_with<P: Serialize + Sync>(
        &self,
        method: &str,
        params: Option<&P>,
    ) -> Result<(), McpError> {
        let notification = JsonRpcNotificationRef::new(method, params);
        self.log.record(McpRpcLogEntry::outbound(
            &self.server_id,
            method,
            &notification,
        ));
        match tokio::time::timeout(
            self.timeout,
            self.post_and_read(method, &notification, None),
        )
        .await
        {
            Ok(Ok(_ignored_body)) => Ok(()),
            Ok(Err(err)) => Err(err),
            Err(elapsed) => {
                tracing::debug!(error = %elapsed, "MCP HTTP request timed out");
                Err(McpError::Timeout {
                    server_id: self.server_id.clone(),
                    method: method.to_owned(),
                    timeout_ms: flm_agent::mcp::log::duration_millis(self.timeout),
                })
            }
        }
    }

    /// Builds the outgoing `POST` with auth, session, and protocol-version headers.
    fn build_post(&self, body: &impl Serialize) -> Result<reqwest::RequestBuilder, McpError> {
        let body_text = serde_json::to_string(body)
            .map_err(|err| self.protocol_error(format!("cannot encode JSON-RPC frame: {err}")))?;
        let mut builder = self
            .client
            .post(&self.url)
            .header(ACCEPT, HeaderValue::from_static(ACCEPT_JSON_OR_SSE))
            .header(
                HeaderName::from_static("accept-encoding"),
                HeaderValue::from_static(ACCEPT_ENCODING_GZIP_IDENTITY),
            )
            .header(CONTENT_TYPE, HeaderValue::from_static(MEDIA_TYPE_JSON))
            .body(body_text);
        if let Some(token) = &self.auth_token {
            builder = builder.bearer_auth(token);
        }
        if let Some(session) = self.session_id() {
            builder = builder.header(HeaderName::from_static(MCP_SESSION_ID_HEADER), session);
        }
        let negotiated = self
            .negotiated_version
            .read()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .clone();
        if let Some(version) = negotiated {
            builder = builder.header(
                HeaderName::from_static(MCP_PROTOCOL_VERSION_HEADER),
                version,
            );
        }
        Ok(builder)
    }

    /// POSTs `body`; when `want_id` is set, reads the reply (JSON or SSE) until the response with
    /// that id arrives. Notifications (`want_id == None`) only check the status code.
    /// Retries transient `HTTP 429`, `502`, `503`, and `504` statuses with `Retry-After` / exponential backoff (`L104.D.2`).
    async fn post_and_read(
        &self,
        method: &str,
        body: &(impl Serialize + Sync),
        want_id: Option<&JsonRpcId>,
    ) -> Result<Option<JsonRpcResponse>, McpError> {
        const MAX_TRANSIENT_HTTP_RETRIES: u32 = 4;
        const BASE_RETRY_BACKOFF_MS: u64 = 40;
        const MAX_RETRY_BACKOFF_MS: u64 = 1_500;

        let mut attempt: u32 = 0;
        let response = loop {
            let resp = self
                .build_post(body)?
                .send()
                .await
                .map_err(|err| self.reqwest_error(method, &err))?;
            if let Some(session) = self.header_text(&resp, MCP_SESSION_ID_HEADER)? {
                *self
                    .session_id
                    .write()
                    .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) =
                    Some(session.to_owned());
            }
            let status = resp.status();
            let code = status.as_u16();
            if matches!(code, 429 | 502 | 503 | 504) && attempt < MAX_TRANSIENT_HTTP_RETRIES {
                let retry_delay = Self::parse_retry_after_delay(
                    resp.headers(),
                    attempt,
                    BASE_RETRY_BACKOFF_MS,
                    MAX_RETRY_BACKOFF_MS,
                );
                attempt = attempt.saturating_add(1);
                tokio::time::sleep(retry_delay).await;
                continue;
            }
            break resp;
        };

        let is_gzip =
            gzip_stream::is_gzip_content_encoding(self.header_text(&response, "content-encoding")?);
        let status = response.status();
        if !status.is_success() {
            let err_timeout = self.timeout.min(gzip_stream::REMOTE_ERROR_BODY_TIMEOUT);
            let body = match gzip_stream::read_bounded_response_utf8(
                response,
                is_gzip,
                gzip_stream::MAX_REMOTE_ERROR_BODY_BYTES,
                err_timeout,
            )
            .await
            {
                Ok(txt) => txt,
                Err(err) => format!("unreadable response body: {err}"),
            };
            let preview: String = body.chars().take(ERROR_BODY_PREVIEW_BYTES).collect();
            return Err(McpError::Transport {
                server_id: self.server_id.clone(),
                reason: format!("HTTP {status} for '{method}': {preview}"),
            });
        }
        let Some(want_id) = want_id else {
            return Ok(None);
        };
        let is_sse = self
            .header_text(&response, CONTENT_TYPE.as_str())?
            .is_some_and(|content_type| content_type.starts_with(MEDIA_TYPE_SSE));
        if is_sse {
            self.read_sse_response(method, response, is_gzip, want_id)
                .await
        } else {
            const MAX_MCP_JSON_BODY_BYTES: usize = 8 * 1024 * 1024;
            let text = gzip_stream::read_bounded_response_utf8(
                response,
                is_gzip,
                MAX_MCP_JSON_BODY_BYTES,
                self.timeout,
            )
            .await
            .map_err(|err| self.protocol_error(format!("invalid or oversized JSON body: {err}")))?;
            self.classify_response_frame(method, &text, want_id)
        }
    }

    fn parse_retry_after_delay(
        headers: &reqwest::header::HeaderMap,
        attempt: u32,
        base_ms: u64,
        max_ms: u64,
    ) -> Duration {
        if let Some(ms_str) = headers
            .get("retry-after-ms")
            .and_then(|v| match v.to_str() {
                Ok(s) => Some(s),
                Err(err) => {
                    tracing::debug!(error = %err, "invalid ASCII in retry-after-ms header");
                    None
                }
            })
            && let Ok(ms) = ms_str.trim().parse::<u64>()
        {
            return Duration::from_millis(ms.min(max_ms));
        }
        if let Some(sec_str) = headers.get("retry-after").and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid ASCII in retry-after header");
                None
            }
        }) && let Ok(secs) = sec_str.trim().parse::<u64>()
        {
            return Duration::from_millis(secs.saturating_mul(1_000).min(max_ms));
        }
        let exp_ms = base_ms
            .saturating_mul(1u64.checked_shl(attempt.min(10)).unwrap_or(1024))
            .min(max_ms);
        Duration::from_millis(exp_ms)
    }

    /// Returns the visible-ASCII text of response header `name`, `None` when absent, and a
    /// typed protocol error when the server sent a value that is not valid header text.
    fn header_text<'r>(
        &self,
        response: &'r reqwest::Response,
        name: &str,
    ) -> Result<Option<&'r str>, McpError> {
        response
            .headers()
            .get(name)
            .map(|value| {
                value.to_str().map_err(|err| {
                    self.protocol_error(format!("header '{name}' is not valid text: {err}"))
                })
            })
            .transpose()
    }

    /// Consumes an SSE body until the response for `want_id` arrives, enforcing a `40s` chunk idle
    /// timeout, streaming gzip decompression, and UTF-8 reassembly across TCP byte boundaries (`L104.D.2`).
    async fn read_sse_response(
        &self,
        method: &str,
        response: reqwest::Response,
        is_gzip: bool,
        want_id: &JsonRpcId,
    ) -> Result<Option<JsonRpcResponse>, McpError> {
        const SSE_CHUNK_IDLE_TIMEOUT: Duration = Duration::from_secs(40);
        let mut parser = SseLineParser::new();
        let mut gz_decoder = is_gzip.then(gzip_stream::StreamingGzipDecoder::new);
        let mut pending_utf8: Vec<u8> = Vec::new();
        let mut stream = response.bytes_stream();
        loop {
            let next_chunk = match tokio::time::timeout(SSE_CHUNK_IDLE_TIMEOUT, stream.next()).await
            {
                Ok(Some(res)) => res.map_err(|err| self.reqwest_error(method, &err))?,
                Ok(None) => break,
                Err(elapsed) => {
                    tracing::debug!(
                        server_id = %self.server_id,
                        method = method,
                        error = %elapsed,
                        "MCP SSE chunk stream timed out"
                    );
                    return Err(McpError::Timeout {
                        server_id: self.server_id.clone(),
                        method: method.to_owned(),
                        timeout_ms: flm_agent::mcp::log::duration_millis(SSE_CHUNK_IDLE_TIMEOUT),
                    });
                }
            };
            if let Some(ref mut gz) = gz_decoder {
                let decompressed = gz.push_compressed(&next_chunk).map_err(|err| {
                    self.protocol_error(format!("gzip SSE decompression failed: {err}"))
                })?;
                pending_utf8.extend_from_slice(&decompressed);
            } else {
                pending_utf8.extend_from_slice(&next_chunk);
            }
            for frame in Self::drain_pending_sse_utf8(
                &self.server_id,
                method,
                &mut pending_utf8,
                &mut parser,
            )
            .map_err(|reason| self.protocol_error(reason))?
            {
                if frame.is_done || frame.data.trim().is_empty() {
                    continue;
                }
                if let Some(matched) = self.classify_response_frame(method, &frame.data, want_id)? {
                    return Ok(Some(matched));
                }
            }
        }
        if let Some(gz) = gz_decoder {
            let tail = gz
                .finish()
                .map_err(|err| self.protocol_error(format!("gzip SSE trailer failed: {err}")))?;
            pending_utf8.extend_from_slice(&tail);
        }
        if !pending_utf8.is_empty() {
            let tail_str = String::from_utf8_lossy(&pending_utf8);
            let tail_frames = parser
                .try_push_str(&tail_str)
                .map_err(|reason| self.protocol_error(reason))?;
            for frame in tail_frames {
                if frame.is_done || frame.data.trim().is_empty() {
                    continue;
                }
                if let Some(matched) = self.classify_response_frame(method, &frame.data, want_id)? {
                    return Ok(Some(matched));
                }
            }
        }
        for frame in parser.finish() {
            if frame.is_done || frame.data.trim().is_empty() {
                continue;
            }
            if let Some(matched) = self.classify_response_frame(method, &frame.data, want_id)? {
                return Ok(Some(matched));
            }
        }
        Err(self.protocol_error(format!("SSE stream ended without a response to '{method}'")))
    }

    /// Drains complete UTF-8 lines and segments from `sse_buffer` directly as borrowed `&str`
    /// slices into `parser` before calling `sse_buffer.drain(...)`, avoiding per-line `Vec<u8>` /
    /// `String` copies while enforcing [`crate::remote_transport::MAX_SSE_FRAME_BYTES`] (`L104.D.2`, `L176.D.1`).
    fn drain_pending_sse_utf8(
        server_id: &str,
        method: &str,
        sse_buffer: &mut Vec<u8>,
        parser: &mut SseLineParser,
    ) -> Result<Vec<crate::backend::SseFrame>, String> {
        let mut frames = Vec::new();
        while !sse_buffer.is_empty() {
            if let Some(newline_pos) = sse_buffer.iter().position(|&b| b == b'\n')
                && let Some(line_slice) = sse_buffer.get(..=newline_pos)
                && let Ok(valid_line) = std::str::from_utf8(line_slice)
            {
                frames.extend(parser.try_push_str(valid_line)?);
                sse_buffer.drain(..=newline_pos);
                continue;
            }
            let valid_len = match std::str::from_utf8(sse_buffer) {
                Ok(valid_str) => valid_str.len(),
                Err(utf8_err) => {
                    let valid_up_to = utf8_err.valid_up_to();
                    if valid_up_to == 0 {
                        if let Some(bad_len) = utf8_err.error_len() {
                            let drain_len = bad_len.min(sse_buffer.len());
                            tracing::warn!(
                                server_id,
                                method,
                                bad_len = drain_len,
                                "draining invalid UTF-8 bytes from MCP SSE stream"
                            );
                            sse_buffer.drain(..drain_len);
                            continue;
                        }
                        break;
                    }
                    valid_up_to
                }
            };
            if let Some(valid_bytes) = sse_buffer.get(..valid_len)
                && !valid_bytes.is_empty()
                && let Ok(valid_str) = std::str::from_utf8(valid_bytes)
            {
                frames.extend(parser.try_push_str(valid_str)?);
                sse_buffer.drain(..valid_len);
            } else {
                break;
            }
        }
        Ok(frames)
    }

    /// Parses one frame: returns the response matching `want_id`, logs everything else.
    fn classify_response_frame(
        &self,
        method: &str,
        text: &str,
        want_id: &JsonRpcId,
    ) -> Result<Option<JsonRpcResponse>, McpError> {
        match parse_incoming_frame(text) {
            Ok(IncomingFrame::Response(response)) if response.id.as_ref() == Some(want_id) => {
                Ok(Some(response))
            }
            Ok(IncomingFrame::Response(other)) => {
                tracing::warn!(
                    server_id = %self.server_id,
                    method,
                    "ignoring MCP response with unexpected id {:?}",
                    other.id
                );
                Ok(None)
            }
            Ok(IncomingFrame::Request(request)) => {
                self.log.record(McpRpcLogEntry::inbound(
                    &self.server_id,
                    &request.method,
                    &request,
                    Duration::ZERO,
                ));
                tracing::warn!(
                    server_id = %self.server_id,
                    method = %request.method,
                    "server-initiated MCP request over HTTP is not answered by this client"
                );
                Ok(None)
            }
            Ok(IncomingFrame::Notification(notification)) => {
                self.log.record(McpRpcLogEntry::inbound(
                    &self.server_id,
                    &notification.method,
                    &notification,
                    Duration::ZERO,
                ));
                Ok(None)
            }
            Err(err) => Err(self.protocol_error(format!("unparseable reply to '{method}': {err}"))),
        }
    }

    /// Releases the session with `DELETE` (best effort) and forgets the handshake.
    async fn end_session(&self) {
        let mut handshake = self.handshake.lock().await;
        let session = self
            .session_id
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock)
            .take();
        *self
            .negotiated_version
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock) = None;
        *handshake = None;
        drop(handshake);
        let Some(session) = session else {
            return;
        };
        let mut builder = self
            .client
            .delete(&self.url)
            .header(HeaderName::from_static(MCP_SESSION_ID_HEADER), session);
        if let Some(token) = &self.auth_token {
            builder = builder.bearer_auth(token);
        }
        if let Err(err) = builder.send().await {
            tracing::debug!(server_id = %self.server_id, error = %err, "MCP session DELETE failed");
        }
    }

    fn protocol_error(&self, reason: String) -> McpError {
        McpError::ProtocolError {
            server_id: self.server_id.clone(),
            reason,
        }
    }

    fn reqwest_error(&self, method: &str, err: &reqwest::Error) -> McpError {
        if err.is_timeout() {
            McpError::Timeout {
                server_id: self.server_id.clone(),
                method: method.to_owned(),
                timeout_ms: flm_agent::mcp::log::duration_millis(self.timeout),
            }
        } else {
            McpError::Transport {
                server_id: self.server_id.clone(),
                reason: err.to_string(),
            }
        }
    }
}

impl McpServerTransport for HttpMcpTransport {
    fn server_id(&self) -> &str {
        &self.server_id
    }

    fn describe(&self) -> TransportDescription {
        TransportDescription::new(TransportKind::StreamableHttp, self.url.clone())
    }

    fn list_tools(&self) -> McpTransportFuture<'_, Vec<McpToolSpec>> {
        Box::pin(self.list_all_tools())
    }

    fn call_tool<'a>(
        &'a self,
        tool_name: &'a str,
        arguments: &'a serde_json::Value,
    ) -> McpTransportFuture<'a, ToolsCallResult> {
        Box::pin(async move {
            self.initialize().await?;
            let params = ToolsCallParamsRef::new(tool_name, arguments);
            self.send_jsonrpc_with(METHOD_TOOLS_CALL, Some(&params))
                .await
        })
    }

    fn shutdown(&self) -> McpTransportFuture<'_, ()> {
        Box::pin(async move {
            self.end_session().await;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_http_is_loopback_only() {
        assert!(validate_url("s", "https://mcp.example.com/mcp").is_ok());
        assert!(validate_url("s", "http://127.0.0.1:8080/mcp").is_ok());
        assert!(validate_url("s", "http://localhost/mcp").is_ok());
        assert!(validate_url("s", "http://[::1]:9000/mcp").is_ok());
        let remote = validate_url("s", "http://mcp.example.com/mcp").expect_err("remote http");
        assert!(matches!(remote, McpError::Configuration { .. }));
        let scheme = validate_url("s", "ftp://127.0.0.1/mcp").expect_err("bad scheme");
        assert!(matches!(scheme, McpError::Configuration { .. }));
    }

    #[test]
    fn debug_output_redacts_token() -> Result<(), McpError> {
        let transport = HttpMcpTransport::new(
            "s",
            "http://127.0.0.1:1/mcp",
            Some("secret-token".to_owned()),
        )?;
        let rendered = format!("{transport:?}");
        assert!(!rendered.contains("secret-token"));
        assert!(rendered.contains(REDACTED_TOKEN));
        Ok(())
    }

    #[test]
    fn rejects_userinfo_at_sign_and_empty_https_host() {
        for bad_url in [
            "http://127.0.0.1:80@evil.com/mcp",
            "http://127.0.0.1@evil.com/mcp",
            "http://localhost@evil.com/mcp",
            "http://[::1]@evil.com/mcp",
            "https://user:pass@evil.com/mcp",
            "https://",
            "https:///mcp",
            "https://:443/mcp",
            "http://",
            "http:///mcp",
        ] {
            let err = validate_url("s", bad_url).expect_err(bad_url);
            assert!(
                matches!(err, McpError::Configuration { .. }),
                "expected McpError::Configuration for '{bad_url}', got: {err:?}"
            );
        }
        // '@' in query or fragment after '/' must still be accepted.
        assert!(validate_url("s", "http://127.0.0.1:8080/mcp?acct=user@example.com").is_ok());
    }

    #[test]
    fn drain_pending_sse_utf8_recovers_from_invalid_utf8_bytes() {
        let mut parser = SseLineParser::new();
        let mut pending: Vec<u8> = Vec::new();
        // Leading 0xFF and embedded 0xFE followed by valid SSE frame and incomplete trailing UTF-8
        pending.extend_from_slice(
            b"\xff\xfedata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n\xe2\x82",
        );
        let frames = HttpMcpTransport::drain_pending_sse_utf8(
            "srv",
            "tools/list",
            &mut pending,
            &mut parser,
        )
        .expect("drain_pending_sse_utf8 ok");
        assert_eq!(frames.len(), 1);
        assert_eq!(
            frames.first().map(|f| f.data.as_str()),
            Some("{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}")
        );
        // Incomplete 2-byte prefix of 3-byte UTF-8 sequence is preserved in `pending`.
        assert_eq!(pending, b"\xe2\x82");

        // Completing the 3-byte sequence (`€`) and newline drains `pending` completely.
        pending.extend_from_slice(b"\xac\ndata: done\n\n");
        let frames_next = HttpMcpTransport::drain_pending_sse_utf8(
            "srv",
            "tools/list",
            &mut pending,
            &mut parser,
        )
        .expect("drain_pending_sse_utf8 next ok");
        assert_eq!(pending.len(), 0);
        assert_eq!(frames_next.len(), 1);
    }
}
