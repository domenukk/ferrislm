//! Remote HTTP/HTTPS + Server-Sent Events (SSE) [`super::ChatSessionTransport`] client (`flm attach <url>`).
//!
//! Enforces strict transport security (refusing cleartext `Authorization: Bearer` to non-loopback
//! hosts and disabling redirects so credentials never leak across `302` hops), explicit connect,
//! upload+TTFT, and per-chunk idle timeouts, a `4 MiB` SSE line buffer cap, collision-free
//! `--fork` session IDs, and standard JSON request bodies (`x-flm-session` carried in HTTP headers).

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use futures::StreamExt as _;
use serde::{Deserialize, Serialize};

use super::{
    ChatLaunchOptions, ChatSessionTransport, CliOutputFormat, MCP_SLASH_COMMAND_PREFIX,
    RemoteAttachSessionSummary, RemoteTurnStreamReceipt, global_mcp_slash_runtime,
};

/// Default TCP/TLS connection timeout for `flm attach` (`15s`).
pub(super) const ATTACH_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Default upload + prefill Time-To-First-Token header timeout for `flm attach` (`3m` / `180s`).
pub(super) const ATTACH_UPLOAD_AND_TTFT_TIMEOUT: Duration = Duration::from_mins(3);

/// Default per-chunk SSE stream idle timeout for `flm attach` (`40s`).
pub(super) const ATTACH_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(40);

/// Maximum buffered SSE line length (`4 MiB`) before aborting an unbounded frame (`P1-7`).
pub(super) const MAX_ATTACH_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

const MAX_ATTACH_METADATA_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_ATTACH_ERROR_BODY_BYTES: usize = 64 * 1024;
const MAX_RAW_FALLBACK_BUF_BYTES: usize = 65_536;

const ENV_FLM_API_KEY: &str = "FLM_API_KEY";
const CLI_FLAG_API_KEY: &str = "--api-key";
const CLI_FLAG_API_KEY_EQ_PREFIX: &str = "--api-key=";
const SCHEME_HTTP: &str = "http://";
const SCHEME_HTTPS: &str = "https://";
const SCHEME_WS: &str = "ws://";
const SCHEME_WSS: &str = "wss://";
const HEADER_AUTHORIZATION: &str = "authorization";
const HEADER_BEARER_PREFIX: &str = "Bearer ";
const HEADER_ACCEPT: &str = "accept";
const HEADER_ACCEPT_SSE_JSON: &str = "text/event-stream, application/json";
const HEADER_CONTENT_TYPE: &str = "content-type";
const MIME_APPLICATION_JSON: &str = "application/json";
const HEADER_X_FLM_SESSION: &str = "x-flm-session";
const PATH_V1_MODELS: &str = "/v1/models";
const PATH_HEALTH: &str = "/health";
const PATH_V1_CHAT_COMPLETIONS: &str = "/v1/chat/completions";
const DEFAULT_REMOTE_MODEL_FALLBACK: &str = "flm-serve-remote";
const DEFAULT_REQUEST_MODEL: &str = "default";
const DEFAULT_SESSION_CONTINUED: &str = "remote-continued-latest";
const DEFAULT_SESSION_ATTACHED: &str = "remote-attached-1";
const DEFAULT_AGENT_PROFILE: &str = "build";
const ROLE_USER: &str = "user";
const ROLE_ASSISTANT: &str = "assistant";
const SSE_DATA_PREFIX: &str = "data:";
const SSE_DONE_SENTINEL: &str = "[DONE]";

static LAST_FORK_SUFFIX_MS: AtomicU64 = AtomicU64::new(0);

fn next_unique_fork_suffix_ms() -> u64 {
    let wall_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1_u64, |d| {
            u64::try_from(d.as_millis().min(u128::from(u64::MAX - 1024))).unwrap_or(1)
        });
    let mut prev = LAST_FORK_SUFFIX_MS.load(Ordering::Relaxed);
    loop {
        let candidate = wall_ms.max(prev.saturating_add(1));
        match LAST_FORK_SUFFIX_MS.compare_exchange_weak(
            prev,
            candidate,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return candidate,
            Err(actual) => prev = actual,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct RemoteChatMessageDto {
    role: &'static str,
    content: String,
}

#[derive(Debug, Serialize)]
struct RemoteChatCompletionStreamRequest<'a> {
    model: &'a str,
    stream: bool,
    messages: &'a [RemoteChatMessageDto],
}

#[derive(Debug, Deserialize)]
struct RemoteModelItemDto {
    id: String,
}

#[derive(Debug, Deserialize)]
struct RemoteModelsListDto {
    #[serde(default)]
    data: Vec<RemoteModelItemDto>,
}

#[derive(Debug, Deserialize)]
struct RemoteHealthDto {
    #[serde(default)]
    model: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RemoteDeltaDto {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RemoteChoiceDto {
    #[serde(default)]
    delta: Option<RemoteDeltaDto>,
    #[serde(default)]
    message: Option<RemoteDeltaDto>,
}

#[derive(Debug, Deserialize)]
struct RemoteStreamChunkDto {
    #[serde(default)]
    choices: Vec<RemoteChoiceDto>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    response: Option<String>,
}

fn normalize_attach_base_url(raw_url: &str) -> flm_common::Result<String> {
    let trimmed = raw_url.trim().trim_end_matches('/');
    let normalized = if let Some(rest) = trimmed.strip_prefix(SCHEME_WSS) {
        format!("{SCHEME_HTTPS}{rest}")
    } else if let Some(rest) = trimmed.strip_prefix(SCHEME_WS) {
        format!("{SCHEME_HTTP}{rest}")
    } else if trimmed.starts_with(SCHEME_HTTPS) || trimmed.starts_with(SCHEME_HTTP) {
        trimmed.to_owned()
    } else {
        return Err(flm_common::Error::Config(format!(
            "Invalid attach URL '{raw_url}': expected http://, https://, ws://, or wss://"
        )));
    };
    if flm_serve::config::extract_host_from_url(&normalized).is_none() {
        return Err(flm_common::Error::Config(format!(
            "Invalid attach URL '{raw_url}': missing host"
        )));
    }
    Ok(normalized)
}

fn resolve_cli_or_env_api_key() -> Option<String> {
    let mut iter = std::env::args();
    while let Some(arg) = iter.next() {
        if arg == CLI_FLAG_API_KEY {
            if let Some(val) = iter.next() {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        } else if let Some(rest) = arg.strip_prefix(CLI_FLAG_API_KEY_EQ_PREFIX) {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    match std::env::var(ENV_FLM_API_KEY) {
        Ok(val) => {
            let trimmed = val.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Err(err) => {
            tracing::trace!(error = %err, "FLM_API_KEY env var not set");
            None
        }
    }
}

fn extract_chunk_content(dto: &RemoteStreamChunkDto) -> Option<&str> {
    if let Some(choice) = dto.choices.first() {
        if let Some(ref d) = choice.delta
            && let Some(ref c) = d.content
        {
            return Some(c.as_str());
        }
        if let Some(ref m) = choice.message
            && let Some(ref c) = m.content
        {
            return Some(c.as_str());
        }
    }
    if let Some(ref text) = dto.text {
        return Some(text.as_str());
    }
    if let Some(ref resp) = dto.response {
        return Some(resp.as_str());
    }
    None
}

async fn read_bounded_response_text(
    resp: reqwest::Response,
    idle_timeout: Duration,
    max_bytes: usize,
) -> flm_common::Result<String> {
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    loop {
        let next_chunk = tokio::time::timeout(idle_timeout, stream.next())
            .await
            .map_err(|elapsed| {
                flm_common::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!(
                        "Remote attach response body stalled after {}s ({elapsed})",
                        idle_timeout.as_secs()
                    ),
                ))
            })?;
        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res
            .map_err(|err| flm_common::Error::Io(std::io::Error::other(err.to_string())))?;
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(flm_common::Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Remote attach response body exceeded {max_bytes} byte cap"),
            )));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Remote HTTP/HTTPS + Server-Sent Events (SSE) implementation of [`ChatSessionTransport`] for `flm attach <url>`.
#[derive(Debug, Clone)]
pub struct RemoteHttpSseChatTransport {
    base_url: String,
    api_key: Option<String>,
    client: reqwest::Client,
    upload_and_ttft_timeout: Duration,
    stream_idle_timeout: Duration,
    discovered_model: Arc<Mutex<Option<String>>>,
    histories: Arc<Mutex<BTreeMap<String, Vec<RemoteChatMessageDto>>>>,
}

impl RemoteHttpSseChatTransport {
    /// Create a new [`RemoteHttpSseChatTransport`] targeting `base_url` (e.g. `"https://node.example.com"` or `"http://127.0.0.1:8080"`).
    #[must_use]
    pub fn new(base_url: impl Into<String>) -> Self {
        let raw = base_url.into();
        let trimmed = raw.trim().trim_end_matches('/').to_owned();
        let client =
            flm_get::ReqwestHubTransport::build_no_redirect_tls_client(ATTACH_CONNECT_TIMEOUT);
        Self {
            base_url: trimmed,
            api_key: resolve_cli_or_env_api_key(),
            client,
            upload_and_ttft_timeout: ATTACH_UPLOAD_AND_TTFT_TIMEOUT,
            stream_idle_timeout: ATTACH_STREAM_IDLE_TIMEOUT,
            discovered_model: Arc::new(Mutex::new(None)),
            histories: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    /// Override the Bearer authentication token sent in `Authorization: Bearer <token>`.
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        let trimmed = api_key.into().trim().to_owned();
        self.api_key = (!trimmed.is_empty()).then_some(trimmed);
        self
    }

    /// Override connection, upload+TTFT, and per-chunk stream idle timeouts.
    #[must_use]
    pub fn with_timeouts(
        mut self,
        connect_timeout: Duration,
        upload_and_ttft_timeout: Duration,
        stream_idle_timeout: Duration,
    ) -> Self {
        self.client = flm_get::ReqwestHubTransport::build_no_redirect_tls_client(connect_timeout);
        self.upload_and_ttft_timeout = upload_and_ttft_timeout;
        self.stream_idle_timeout = stream_idle_timeout;
        self
    }

    /// Return the normalized base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn effective_api_key(&self) -> Option<String> {
        self.api_key.clone().or_else(resolve_cli_or_env_api_key)
    }

    fn validate_attach_security(&self, base_normalized: &str) -> flm_common::Result<()> {
        let Some(host) = flm_serve::config::extract_host_from_url(base_normalized) else {
            return Err(flm_common::Error::Config(format!(
                "Invalid attach URL '{}': missing or malformed host",
                self.base_url
            )));
        };
        if self.effective_api_key().is_some()
            && base_normalized.starts_with(SCHEME_HTTP)
            && !flm_serve::config::is_loopback_host(host)
        {
            return Err(flm_common::Error::Config(format!(
                "Refusing to send Bearer API key over cleartext HTTP/WS to non-loopback host '{host}'; use https:// or wss://"
            )));
        }
        Ok(())
    }

    fn apply_common_headers(
        &self,
        mut req: reqwest::RequestBuilder,
        session_id: Option<&str>,
    ) -> reqwest::RequestBuilder {
        req = req.header(HEADER_ACCEPT, HEADER_ACCEPT_SSE_JSON);
        if let Some(key) = self.effective_api_key() {
            req = req.header(HEADER_AUTHORIZATION, format!("{HEADER_BEARER_PREFIX}{key}"));
        }
        if let Some(sid) = session_id.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.header(HEADER_X_FLM_SESSION, sid);
        }
        req
    }

    async fn get_text(
        &self,
        base_normalized: &str,
        subpath: &str,
    ) -> flm_common::Result<(u16, String)> {
        self.validate_attach_security(base_normalized)?;
        let url = format!("{base_normalized}{subpath}");
        let send_fut = self
            .apply_common_headers(self.client.get(&url), None)
            .send();
        let resp = tokio::time::timeout(self.upload_and_ttft_timeout, send_fut)
            .await
            .map_err(|elapsed| {
                flm_common::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!(
                        "Remote attach GET {subpath} timed out after {}s ({elapsed})",
                        self.upload_and_ttft_timeout.as_secs()
                    ),
                ))
            })?
            .map_err(|err| flm_common::Error::Io(std::io::Error::other(err.to_string())))?;
        let status = resp.status().as_u16();
        if (300..400).contains(&status) {
            return Err(flm_common::Error::Config(format!(
                "Refusing HTTP {status} redirect from remote attach endpoint '{url}'"
            )));
        }
        let body = read_bounded_response_text(
            resp,
            self.stream_idle_timeout,
            MAX_ATTACH_METADATA_BODY_BYTES,
        )
        .await?;
        Ok((status, body))
    }

    async fn discover_remote_model_name(&self) -> flm_common::Result<String> {
        let base_normalized = normalize_attach_base_url(&self.base_url)?;
        self.validate_attach_security(&base_normalized)?;
        let mut remote_model = DEFAULT_REMOTE_MODEL_FALLBACK.to_owned();
        match self.get_text(&base_normalized, PATH_V1_MODELS).await {
            Ok((200, body)) => match serde_json::from_str::<RemoteModelsListDto>(&body) {
                Ok(parsed) => {
                    if let Some(first) = parsed.data.first()
                        && !first.id.trim().is_empty()
                    {
                        first.id.trim().clone_into(&mut remote_model);
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "failed to parse /v1/models response JSON");
                }
            },
            Ok((401 | 403, body)) => {
                return Err(flm_common::Error::Config(format!(
                    "Authentication rejected by remote flm serve (/v1/models): {body}"
                )));
            }
            Ok((status, body)) => {
                tracing::debug!(status, "/v1/models returned non-200: {body}");
            }
            Err(err) => {
                tracing::debug!(error = %err, "failed to query /v1/models");
            }
        }
        if remote_model == DEFAULT_REMOTE_MODEL_FALLBACK {
            match self.get_text(&base_normalized, PATH_HEALTH).await {
                Ok((200, body)) => match serde_json::from_str::<RemoteHealthDto>(&body) {
                    Ok(health) => {
                        if let Some(m) = health.model
                            && !m.trim().is_empty()
                        {
                            m.trim().clone_into(&mut remote_model);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "failed to parse /health response JSON");
                    }
                },
                Ok((status, body)) => {
                    tracing::debug!(status, "/health returned non-200: {body}");
                }
                Err(err) => {
                    tracing::debug!(error = %err, "failed to query /health");
                }
            }
        }
        *self.discovered_model.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "discovered_model mutex poisoned; recovering");
            poisoned.into_inner()
        }) = Some(remote_model.clone());
        Ok(remote_model)
    }

    fn snapshot_messages_with_user_turn(
        &self,
        session_id: &str,
        prompt: &str,
    ) -> Vec<RemoteChatMessageDto> {
        let mut out = self
            .histories
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "attach histories mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .get(session_id)
            .cloned()
            .unwrap_or_else(Vec::new);
        out.push(RemoteChatMessageDto {
            role: ROLE_USER,
            content: prompt.to_owned(),
        });
        out
    }

    fn commit_turn_history(&self, session_id: &str, user_prompt: &str, assistant_reply: &str) {
        let mut guard = self.histories.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "attach histories mutex poisoned; recovering");
            poisoned.into_inner()
        });
        let entry = guard.entry(session_id.to_owned()).or_default();
        entry.push(RemoteChatMessageDto {
            role: ROLE_USER,
            content: user_prompt.to_owned(),
        });
        entry.push(RemoteChatMessageDto {
            role: ROLE_ASSISTANT,
            content: assistant_reply.to_owned(),
        });
        drop(guard);
    }

    async fn open_turn_response(
        &self,
        url: &str,
        session_id: &str,
        body_str: String,
    ) -> flm_common::Result<reqwest::Response> {
        let send_fut = self
            .apply_common_headers(
                self.client
                    .post(url)
                    .header(HEADER_CONTENT_TYPE, MIME_APPLICATION_JSON)
                    .body(body_str),
                Some(session_id),
            )
            .send();
        let resp = tokio::time::timeout(self.upload_and_ttft_timeout, send_fut)
            .await
            .map_err(|elapsed| {
                flm_common::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!(
                        "Remote attach upload/TTFT timed out after {}s ({elapsed})",
                        self.upload_and_ttft_timeout.as_secs()
                    ),
                ))
            })?
            .map_err(|err| flm_common::Error::Io(std::io::Error::other(err.to_string())))?;

        let status = resp.status().as_u16();
        if (300..400).contains(&status) {
            return Err(flm_common::Error::Config(format!(
                "Refusing HTTP {status} redirect from remote flm serve '{url}'"
            )));
        }
        if status >= 400 {
            let err_body = read_bounded_response_text(
                resp,
                self.stream_idle_timeout,
                MAX_ATTACH_ERROR_BODY_BYTES,
            )
            .await
            .unwrap_or_else(|err| format!("<unreadable error body: {err}>"));
            return Err(flm_common::Error::Config(format!(
                "Remote flm serve returned HTTP {status}: {err_body}"
            )));
        }
        Ok(resp)
    }

    async fn drain_turn_sse_stream(
        &self,
        resp: reqwest::Response,
    ) -> flm_common::Result<(String, usize)> {
        let mut byte_stream = resp.bytes_stream();
        let mut utf8_decoder = flm_serve::Utf8ByteDecoder::new();
        let mut line_buf = String::new();
        let mut raw_fallback_buf = String::new();
        let mut assembled = String::new();
        let mut chunks = 0usize;
        let mut saw_done = false;

        loop {
            let next_item = tokio::time::timeout(self.stream_idle_timeout, byte_stream.next())
                .await
                .map_err(|elapsed| {
                    flm_common::Error::Io(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!(
                            "Remote attach SSE stream idle timeout after {}s ({elapsed})",
                            self.stream_idle_timeout.as_secs()
                        ),
                    ))
                })?;
            let Some(chunk_res) = next_item else {
                break;
            };
            let chunk = chunk_res
                .map_err(|err| flm_common::Error::Io(std::io::Error::other(err.to_string())))?;
            if let Some(decoded) = utf8_decoder.feed_bytes(&chunk) {
                if raw_fallback_buf.len() < MAX_RAW_FALLBACK_BUF_BYTES {
                    let rem = MAX_RAW_FALLBACK_BUF_BYTES - raw_fallback_buf.len();
                    if decoded.len() <= rem {
                        raw_fallback_buf.push_str(&decoded);
                    }
                }
                line_buf.push_str(&decoded);
            }
            while let Some(nl_idx) = line_buf.find('\n') {
                if nl_idx > MAX_ATTACH_SSE_LINE_BYTES {
                    return Err(flm_common::Error::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "Remote attach SSE line exceeded {MAX_ATTACH_SSE_LINE_BYTES} byte cap"
                        ),
                    )));
                }
                let line: String = line_buf.drain(..=nl_idx).collect();
                if process_sse_line_into_accumulator(&line, &mut assembled, &mut chunks) {
                    saw_done = true;
                    break;
                }
            }
            if line_buf.len() > MAX_ATTACH_SSE_LINE_BYTES {
                return Err(flm_common::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Remote attach SSE line exceeded {MAX_ATTACH_SSE_LINE_BYTES} byte cap"),
                )));
            }
            if saw_done {
                break;
            }
        }

        if !saw_done {
            if let Some(tail) = utf8_decoder.flush() {
                if raw_fallback_buf.len() < MAX_RAW_FALLBACK_BUF_BYTES {
                    raw_fallback_buf.push_str(&tail);
                }
                line_buf.push_str(&tail);
                if line_buf.len() > MAX_ATTACH_SSE_LINE_BYTES {
                    return Err(flm_common::Error::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "Remote attach SSE line exceeded {MAX_ATTACH_SSE_LINE_BYTES} byte cap"
                        ),
                    )));
                }
            }
            if !line_buf.trim().is_empty() {
                let final_line = std::mem::take(&mut line_buf);
                let trailing_done =
                    process_sse_line_into_accumulator(&final_line, &mut assembled, &mut chunks);
                tracing::trace!(trailing_done, "processed trailing SSE line");
            }
        }

        if assembled.is_empty() && !raw_fallback_buf.trim().is_empty() {
            match serde_json::from_str::<RemoteStreamChunkDto>(raw_fallback_buf.trim()) {
                Ok(dto) => {
                    if let Some(content) = extract_chunk_content(&dto)
                        && !content.is_empty()
                    {
                        assembled.push_str(content);
                        chunks = 1;
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "fallback non-SSE body JSON parse skipped");
                }
            }
        }

        Ok((assembled, chunks))
    }
}

fn process_sse_line_into_accumulator(
    line: &str,
    assembled: &mut String,
    chunks: &mut usize,
) -> bool {
    let trimmed = line.trim();
    let Some(data_str) = trimmed.strip_prefix(SSE_DATA_PREFIX) else {
        return false;
    };
    let data_trimmed = data_str.trim();
    if data_trimmed == SSE_DONE_SENTINEL {
        return true;
    }
    match serde_json::from_str::<RemoteStreamChunkDto>(data_trimmed) {
        Ok(dto) => {
            if let Some(piece) = extract_chunk_content(&dto)
                && !piece.is_empty()
            {
                assembled.push_str(piece);
                *chunks = chunks.saturating_add(1);
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "failed to parse SSE chunk JSON '{data_trimmed}'");
        }
    }
    false
}

impl ChatSessionTransport for RemoteHttpSseChatTransport {
    fn transport_kind(&self) -> &'static str {
        "remote_http_sse"
    }

    fn connect_or_resume<'a>(
        &'a self,
        opts: &'a ChatLaunchOptions,
    ) -> Pin<Box<dyn Future<Output = flm_common::Result<RemoteAttachSessionSummary>> + Send + 'a>>
    {
        Box::pin(async move {
            let remote_model = self.discover_remote_model_name().await?;

            let base_session = opts.resume_id.clone().unwrap_or_else(|| {
                if opts.continue_session {
                    DEFAULT_SESSION_CONTINUED.to_owned()
                } else {
                    DEFAULT_SESSION_ATTACHED.to_owned()
                }
            });
            let session_id = if opts.fork {
                let suffix_ms = next_unique_fork_suffix_ms();
                tracing::trace!(suffix_ms, "forking remote attach session");
                format!("{base_session}-fork-{suffix_ms}")
            } else {
                base_session
            };
            let agent_profile = opts
                .agent_profile
                .clone()
                .unwrap_or_else(|| DEFAULT_AGENT_PROFILE.to_owned());

            let initial_prompt = if let Some(cmd) = &opts.initial_slash_command {
                if cmd.trim_start().starts_with(MCP_SLASH_COMMAND_PREFIX) {
                    Some(
                        global_mcp_slash_runtime()
                            .execute_mcp_slash_command(cmd)
                            .map_err(flm_common::Error::Config)?
                            .rendered_prompt,
                    )
                } else {
                    Some(cmd.clone())
                }
            } else {
                opts.initial_prompt.clone()
            };

            let initial_turn_response = if let Some(prompt_text) = initial_prompt {
                let rec = self.send_turn_and_stream(&session_id, &prompt_text).await?;
                Some(rec.assistant_text)
            } else {
                None
            };

            Ok(RemoteAttachSessionSummary {
                transport_kind: self.transport_kind().to_owned(),
                endpoint_url: self.base_url.clone(),
                session_id,
                forked: opts.fork,
                agent_profile,
                remote_model,
                initial_turn_response,
            })
        })
    }

    fn send_turn_and_stream<'a>(
        &'a self,
        session_id: &'a str,
        prompt: &'a str,
    ) -> Pin<Box<dyn Future<Output = flm_common::Result<RemoteTurnStreamReceipt>> + Send + 'a>>
    {
        Box::pin(async move {
            let base_normalized = normalize_attach_base_url(&self.base_url)?;
            self.validate_attach_security(&base_normalized)?;
            let url = format!("{base_normalized}{PATH_V1_CHAT_COMPLETIONS}");
            let model_name = self
                .discovered_model
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "discovered_model mutex poisoned; recovering");
                    poisoned.into_inner()
                })
                .clone()
                .unwrap_or_else(|| DEFAULT_REQUEST_MODEL.to_owned());
            let messages = self.snapshot_messages_with_user_turn(session_id, prompt);
            let payload = RemoteChatCompletionStreamRequest {
                model: &model_name,
                stream: true,
                messages: &messages,
            };
            let body_str = serde_json::to_string(&payload)
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;

            let resp = self.open_turn_response(&url, session_id, body_str).await?;
            let (assembled, chunks) = self.drain_turn_sse_stream(resp).await?;

            self.commit_turn_history(session_id, prompt, &assembled);

            Ok(RemoteTurnStreamReceipt {
                session_id: session_id.to_owned(),
                assistant_text: assembled,
                sse_chunks_received: chunks,
            })
        })
    }
}

/// Connect the CLI/TUI to a remote `flm serve` instance (`flm attach <url>`).
///
/// # Errors
/// Returns [`flm_common::Error`] if connecting or streaming the initial turn fails.
pub fn run_remote_attach_session(
    url: &str,
    opts: &ChatLaunchOptions,
    json_output: bool,
) -> flm_common::Result<RemoteAttachSessionSummary> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(flm_common::Error::Io)?;
    let transport = RemoteHttpSseChatTransport::new(url);
    let summary = rt.block_on(transport.connect_or_resume(opts))?;
    if json_output || opts.output_format == Some(CliOutputFormat::Json) {
        match serde_json::to_string(&summary) {
            Ok(s) => {
                if !crate::output::is_quiet() {
                    crate::output::write_stdout_line(format_args!("{s}"));
                }
            }
            Err(err) => {
                tracing::warn!("failed to serialize attach summary JSON: {err}");
            }
        }
    } else if !crate::output::is_quiet() {
        crate::output::write_stdout_line(format_args!(
            "Attached to {} [session={}, model={}]",
            summary.endpoint_url, summary.session_id, summary.remote_model
        ));
        if let Some(ref reply) = summary.initial_turn_response {
            crate::output::write_stdout_line(format_args!("{reply}"));
        }
    }
    Ok(summary)
}
