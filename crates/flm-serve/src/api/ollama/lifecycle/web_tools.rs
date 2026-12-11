//! Policy-gated experimental Ollama web search and DNS-pinned SSRF-hardened web fetch endpoints
//! (`L137.F.2`, `SEC-17`, `L179.B`).

#![forbid(unsafe_code)]

use std::{
    future::Future,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    pin::Pin,
    sync::Arc,
    time::Duration,
};

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};
use flm_agent::{
    ToolError, ToolName,
    tools::{
        HttpSearchProvider, ReaderModeExtractor, WebSearchProvider,
        http::{
            HEADER_CONTENT_TYPE, HEADER_LOCATION, ParsedUrl, SCHEME_HTTP, SCHEME_HTTPS,
            connect_stream, is_allowed_content_type, is_redirect_status, read_body, read_headers,
            resolve_redirect_url, send_request,
        },
        resolve_api_key_from_env,
        search::http::ENV_FLM_WEB_SEARCH_ENDPOINT,
        validate_search_query,
    },
};
use flm_config::ssrf::is_non_global_ip;

use super::{is_expose_web_enabled_for_state, read_lifecycle_registry, state_key};
use crate::{
    api::ollama::{
        FlatErrorBody,
        dto::{
            OllamaWebFetchRequest, OllamaWebFetchResponse, OllamaWebSearchRequest,
            OllamaWebSearchResponse, OllamaWebSearchResultItem,
        },
    },
    state::AppState,
};

/// Environment flag opting a standalone server into `[server.tools] expose_web = true`.
pub(super) const ENV_FLM_SERVE_EXPOSE_WEB: &str = "FLM_SERVE_EXPOSE_WEB";

const TOOL_NAME_EXPERIMENTAL_WEB_FETCH: &str = "web_fetch";
const TOOL_NAME_EXPERIMENTAL_WEB_SEARCH: &str = "web_search";
const DEFAULT_SEARCH_MAX_RESULTS: usize = 5;
const MIN_SEARCH_MAX_RESULTS: usize = 1;
const MAX_SEARCH_MAX_RESULTS: usize = 10;
const DEFAULT_FETCH_MAX_BYTES: usize = 65_536;
const MIN_FETCH_MAX_BYTES: usize = 64;
const MAX_FETCH_MAX_BYTES: usize = 4 * 1024 * 1024;
const RAW_HTML_READ_MULTIPLIER: usize = 4;
const MAX_WEB_FETCH_REDIRECTS: usize = 5;
const WEB_FETCH_IO_TIMEOUT: Duration = Duration::from_secs(10);
const HTTP_STATUS_CLIENT_ERROR_MIN: u16 = 400;
const HTML_HREF_ATTR_PREFIX: &str = "href=\"";
const HTML_ATTR_QUOTE: char = '"';
const BACKSLASH_CHAR: char = '\\';

const MSG_SEARCH_MCP_FORBIDDEN: &str =
    "API key policy (`allow_mcp = false`) forbids POST /api/experimental/web_search";
const MSG_FETCH_MCP_FORBIDDEN: &str =
    "API key policy (`allow_mcp = false`) forbids POST /api/experimental/web_fetch";
const MSG_SEARCH_DISABLED: &str = "POST /api/experimental/web_search is disabled unless [server.tools] expose_web = true is configured in agent.toml";
const MSG_FETCH_DISABLED: &str = "POST /api/experimental/web_fetch is disabled unless [server.tools] expose_web = true is configured in agent.toml";
const MSG_SEARCH_UNCONFIGURED: &str = "web_search is unavailable: no upstream search provider configured; set [server.tools] search_endpoint in agent.toml (or FLM_WEB_SEARCH_ENDPOINT) and optional FLM_WEB_SEARCH_API_KEY";
const MSG_FETCH_INVALID_URL: &str =
    "Field 'url' must be a valid http:// or https:// URL for POST /api/experimental/web_fetch";

pub(super) type DnsResolveFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<SocketAddr>, String>> + Send + 'a>>;

pub(super) trait AsyncHttpIo:
    tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send
{
}

impl<T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send> AsyncHttpIo for T {}

pub(super) type ConnectPinnedFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Box<dyn AsyncHttpIo>, String>> + Send + 'a>>;

/// DNS resolution and pinned-socket transport used by [`execute_pinned_web_fetch`] so every hop
/// resolves once, validates every returned [`SocketAddr`], and dials the exact validated socket.
pub(super) trait WebFetchDnsResolver: Send + Sync {
    fn resolve<'a>(&'a self, host: &'a str, port: u16) -> DnsResolveFuture<'a>;

    fn connect_pinned<'a>(
        &'a self,
        pinned_addr: SocketAddr,
        parsed: &'a ParsedUrl,
        tool_name: &'a ToolName,
    ) -> ConnectPinnedFuture<'a> {
        Box::pin(async move {
            let stream = connect_stream(pinned_addr, parsed, tool_name, WEB_FETCH_IO_TIMEOUT)
                .await
                .map_err(|err| err.to_string())?;
            let boxed: Box<dyn AsyncHttpIo> = Box::new(stream);
            Ok(boxed)
        })
    }
}

pub(super) struct SystemDnsResolver;

impl WebFetchDnsResolver for SystemDnsResolver {
    fn resolve<'a>(&'a self, host: &'a str, port: u16) -> DnsResolveFuture<'a> {
        Box::pin(async move {
            tokio::net::lookup_host((host, port))
                .await
                .map(Iterator::collect)
                .map_err(|err| format!("DNS resolution failed for '{host}': {err}"))
        })
    }
}

/// Typed outcome failure for experimental web tools endpoints.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(super) enum WebToolsError {
    /// Invalid request parameter (`400 Bad Request`).
    #[error("{0}")]
    BadRequest(String),
    /// Disabled endpoint, disallowed client token, SSRF block, or unsafe redirect (`403 Forbidden`).
    #[error("{0}")]
    Forbidden(String),
    /// Upstream search provider missing or temporarily unavailable (`503 Service Unavailable`).
    #[error("{0}")]
    ServiceUnavailable(String),
    /// Upstream HTTP protocol/status failure (`502 Bad Gateway`).
    #[error("{0}")]
    BadGateway(String),
}

impl WebToolsError {
    pub(super) const fn status_code(&self) -> http::StatusCode {
        match self {
            Self::BadRequest(_) => http::StatusCode::BAD_REQUEST,
            Self::Forbidden(_) => http::StatusCode::FORBIDDEN,
            Self::ServiceUnavailable(_) => http::StatusCode::SERVICE_UNAVAILABLE,
            Self::BadGateway(_) => http::StatusCode::BAD_GATEWAY,
        }
    }

    pub(super) fn message(&self) -> &str {
        match self {
            Self::BadRequest(msg)
            | Self::Forbidden(msg)
            | Self::ServiceUnavailable(msg)
            | Self::BadGateway(msg) => msg,
        }
    }

    fn into_ollama_response(self) -> Response {
        let status = self.status_code();
        let message = self.message().to_owned();
        (status, Json(FlatErrorBody { error: &message })).into_response()
    }
}

/// Returns `true` when `parsed` is an explicit loopback HTTP endpoint (`http://127.0.0.1[:port]`
/// or `http://[::1][:port]`) permitted as a local search proxy (`L179.B`).
#[must_use]
fn is_explicit_loopback_http_url(parsed: &ParsedUrl) -> bool {
    parsed.scheme == SCHEME_HTTP
        && parsed.host.parse::<IpAddr>().is_ok_and(|ip| {
            ip == IpAddr::V4(Ipv4Addr::LOCALHOST) || ip == IpAddr::V6(Ipv6Addr::LOCALHOST)
        })
}

/// Validates a pre-parsed [`ParsedUrl`] against hostname and strict non-global IP SSRF policy
/// (`flm_config::ssrf::is_non_global_ip`) without touching DNS.
fn validate_parsed_url_hostname_ssrf(parsed: &ParsedUrl) -> Result<(), String> {
    let clean_host = parsed.host.trim().trim_end_matches('.');
    if clean_host.is_empty() || flm_config::ssrf::is_ssrf_blocked_hostname(clean_host) {
        return Err(format!(
            "hostname '{}' is blocked by SSRF policy",
            parsed.host
        ));
    }
    if let Some(literal_ip) = flm_config::ssrf::parse_ip_or_numeric_host(clean_host)
        && is_non_global_ip(&literal_ip)
    {
        return Err(format!(
            "IP literal '{literal_ip}' for host '{}' is blocked by SSRF policy",
            parsed.host
        ));
    }
    Ok(())
}

/// Validates URL syntax (including RFC 9110 case-insensitive `http`/`https` schemes), authority,
/// and hostname SSRF rules without touching DNS.
pub(super) fn validate_url_syntax_and_hostname_ssrf(raw_url: &str) -> Result<ParsedUrl, String> {
    let tool_name = ToolName::new(TOOL_NAME_EXPERIMENTAL_WEB_FETCH);
    let parsed = ParsedUrl::parse_for_tool(raw_url, &tool_name)
        .map_err(|err| format!("invalid URL '{raw_url}': {err}"))?;
    validate_parsed_url_hostname_ssrf(&parsed)?;
    Ok(parsed)
}

/// Validates `raw_url`, resolves its host exactly once via `resolver` (or directly for global IP
/// literals), verifies EVERY resolved [`SocketAddr`] against [`flm_config::ssrf::is_non_global_ip`],
/// and returns the validated pinned `(ParsedUrl, Vec<SocketAddr>)` without re-resolving DNS.
pub(super) async fn resolve_and_validate_pinned_target(
    raw_url: &str,
    resolver: &dyn WebFetchDnsResolver,
) -> Result<(ParsedUrl, Vec<SocketAddr>), WebToolsError> {
    let parsed = validate_url_syntax_and_hostname_ssrf(raw_url).map_err(|reason| {
        WebToolsError::Forbidden(format!("web_fetch blocked by SSRF policy: {reason}"))
    })?;
    let clean_host = parsed.host.trim().trim_end_matches('.');
    if let Some(literal_ip) = flm_config::ssrf::parse_ip_or_numeric_host(clean_host) {
        if is_non_global_ip(&literal_ip) {
            return Err(WebToolsError::Forbidden(format!(
                "web_fetch blocked by SSRF policy: non-global IP '{literal_ip}'"
            )));
        }
        return Ok((
            parsed.clone(),
            vec![SocketAddr::new(literal_ip, parsed.port)],
        ));
    }

    let addrs = resolver
        .resolve(clean_host, parsed.port)
        .await
        .map_err(|reason| {
            WebToolsError::Forbidden(format!("web_fetch blocked by SSRF/DNS policy: {reason}"))
        })?;
    if addrs.is_empty() {
        return Err(WebToolsError::Forbidden(format!(
            "web_fetch blocked by SSRF policy: hostname '{clean_host}' resolved to zero addresses"
        )));
    }
    for addr in &addrs {
        if is_non_global_ip(&addr.ip()) {
            return Err(WebToolsError::Forbidden(format!(
                "web_fetch blocked by SSRF policy: resolved address '{}' for '{clean_host}' is non-global",
                addr.ip()
            )));
        }
    }
    Ok((parsed, addrs))
}

/// Resolves and validates an HTTP `3xx` `Location` header against `current` using the canonical
/// [`flm_agent::tools::http::resolve_redirect_url`] SSOT, enforcing case-insensitive scheme
/// parsing, blocking `https://` -> `http://` scheme downgrades, and verifying SSRF rules.
pub(super) fn resolve_validated_redirect_url(
    current: &ParsedUrl,
    raw_location: Option<&str>,
) -> Result<String, WebToolsError> {
    let Some(loc) = raw_location.map(str::trim).filter(|s| !s.is_empty()) else {
        return Err(WebToolsError::Forbidden(
            "web_fetch refused redirect without a valid Location header".to_owned(),
        ));
    };
    if loc.chars().any(|c| c.is_control() || c.is_whitespace()) || loc.contains(BACKSLASH_CHAR) {
        return Err(WebToolsError::Forbidden(
            "web_fetch refused redirect with unsafe characters in Location header".to_owned(),
        ));
    }

    let candidate = resolve_redirect_url(current, loc)
        .map_err(|err| WebToolsError::Forbidden(format!("web_fetch refused redirect: {err}")))?;
    let next_parsed = validate_url_syntax_and_hostname_ssrf(&candidate).map_err(|reason| {
        WebToolsError::Forbidden(format!(
            "web_fetch blocked redirect target by SSRF policy: {reason}"
        ))
    })?;
    if current.scheme == SCHEME_HTTPS && next_parsed.scheme == SCHEME_HTTP {
        return Err(WebToolsError::Forbidden(
            "web_fetch refused HTTPS-to-HTTP downgrade redirect".to_owned(),
        ));
    }
    Ok(next_parsed.to_url_string())
}

async fn connect_first_pinned_addr(
    resolver: &dyn WebFetchDnsResolver,
    addrs: &[SocketAddr],
    parsed: &ParsedUrl,
    tool_name: &ToolName,
) -> Result<Box<dyn AsyncHttpIo>, WebToolsError> {
    let mut last_err: Option<String> = None;
    for &pinned_addr in addrs {
        if is_non_global_ip(&pinned_addr.ip()) {
            return Err(WebToolsError::Forbidden(format!(
                "web_fetch blocked non-global pinned address '{}'",
                pinned_addr.ip()
            )));
        }
        match resolver
            .connect_pinned(pinned_addr, parsed, tool_name)
            .await
        {
            Ok(stream) => return Ok(stream),
            Err(err) => {
                last_err = Some(err);
            }
        }
    }
    let detail = last_err.unwrap_or_else(|| "no validated socket addresses available".to_owned());
    Err(WebToolsError::ServiceUnavailable(format!(
        "web_fetch pinned connection failed for '{}': {detail}",
        parsed.host
    )))
}

fn collect_extracted_http_links(html: &str) -> Vec<String> {
    let tool_name = ToolName::new(TOOL_NAME_EXPERIMENTAL_WEB_FETCH);
    let mut links = Vec::new();
    let mut rest = html;
    while let Some(pos) = rest.find(HTML_HREF_ATTR_PREFIX) {
        let after = &rest[pos + HTML_HREF_ATTR_PREFIX.len()..];
        let Some(end) = after.find(HTML_ATTR_QUOTE) else {
            break;
        };
        let href = after[..end].trim();
        if ParsedUrl::parse_for_tool(href, &tool_name).is_ok()
            && !links.iter().any(|existing| existing == href)
        {
            links.push(href.to_owned());
        }
        rest = &after[end + 1..];
    }
    links
}

/// Executes a full SSRF-validated, DNS-socket-pinned HTTP(S) GET with validated per-hop redirect
/// following and [`WEB_FETCH_IO_TIMEOUT`] across write, header, and body phases (`L179.B`).
pub(super) async fn execute_pinned_web_fetch(
    initial_url: &str,
    max_bytes: usize,
    resolver: &dyn WebFetchDnsResolver,
) -> Result<OllamaWebFetchResponse, WebToolsError> {
    execute_pinned_web_fetch_with_timeout(initial_url, max_bytes, WEB_FETCH_IO_TIMEOUT, resolver)
        .await
}

/// Executes [`execute_pinned_web_fetch`] with an explicit per-phase `io_timeout` (covering request
/// transmission, response headers, and bounded body streaming).
pub(super) async fn execute_pinned_web_fetch_with_timeout(
    initial_url: &str,
    max_bytes: usize,
    io_timeout: Duration,
    resolver: &dyn WebFetchDnsResolver,
) -> Result<OllamaWebFetchResponse, WebToolsError> {
    let clamped_max = max_bytes.clamp(MIN_FETCH_MAX_BYTES, MAX_FETCH_MAX_BYTES);
    let raw_read_cap = clamped_max
        .saturating_mul(RAW_HTML_READ_MULTIPLIER)
        .min(MAX_FETCH_MAX_BYTES);
    let tool_name = ToolName::new(TOOL_NAME_EXPERIMENTAL_WEB_FETCH);
    let mut current_url = initial_url.trim().to_owned();

    for hop in 0..=MAX_WEB_FETCH_REDIRECTS {
        let (parsed, pinned_addrs) =
            resolve_and_validate_pinned_target(&current_url, resolver).await?;
        let mut stream =
            connect_first_pinned_addr(resolver, &pinned_addrs, &parsed, &tool_name).await?;

        tokio::time::timeout(io_timeout, send_request(&mut stream, &parsed, None))
            .await
            .map_err(|elapsed| {
                WebToolsError::ServiceUnavailable(format!(
                    "web_fetch timed out sending request to '{}': {elapsed}",
                    parsed.host
                ))
            })?
            .map_err(|err| {
                WebToolsError::BadGateway(format!(
                    "web_fetch failed sending request to '{}': {err}",
                    parsed.host
                ))
            })?;

        let (status_code, status_text, headers, remainder) =
            tokio::time::timeout(io_timeout, read_headers(&mut stream))
                .await
                .map_err(|elapsed| {
                    WebToolsError::ServiceUnavailable(format!(
                        "web_fetch timed out reading response headers from '{}': {elapsed}",
                        parsed.host
                    ))
                })?
                .map_err(|err| {
                    WebToolsError::BadGateway(format!(
                        "web_fetch received invalid HTTP headers from '{}': {err}",
                        parsed.host
                    ))
                })?;

        if is_redirect_status(status_code) {
            if hop >= MAX_WEB_FETCH_REDIRECTS {
                return Err(WebToolsError::Forbidden(format!(
                    "web_fetch exceeded maximum redirect limit ({MAX_WEB_FETCH_REDIRECTS})"
                )));
            }
            let location = headers.get(HEADER_LOCATION).map(String::as_str);
            current_url = resolve_validated_redirect_url(&parsed, location)?;
            continue;
        }

        if status_code >= HTTP_STATUS_CLIENT_ERROR_MIN {
            return Err(WebToolsError::BadGateway(format!(
                "web_fetch upstream returned HTTP {status_code} {status_text} for '{current_url}'"
            )));
        }

        if let Some(ct) = headers.get(HEADER_CONTENT_TYPE)
            && !is_allowed_content_type(ct)
        {
            return Err(WebToolsError::BadRequest(format!(
                "web_fetch rejected unsupported Content-Type '{ct}'"
            )));
        }

        let (raw_body, _bytes_read, _truncated) = tokio::time::timeout(
            io_timeout,
            read_body(&mut stream, remainder, &headers, raw_read_cap),
        )
        .await
        .map_err(|elapsed| {
            WebToolsError::ServiceUnavailable(format!(
                "web_fetch timed out reading body from '{}': {elapsed}",
                parsed.host
            ))
        })?
        .map_err(|err| {
            WebToolsError::BadGateway(format!(
                "web_fetch failed reading response body from '{}': {err}",
                parsed.host
            ))
        })?;

        let canonical_url = parsed.to_url_string();
        let links = collect_extracted_http_links(&raw_body);
        let extracted = ReaderModeExtractor::extract(&raw_body, &canonical_url);
        let mut content = extracted.content_markdown;
        if content.len() > clamped_max {
            let safe_end = content.floor_char_boundary(clamped_max);
            content.truncate(safe_end);
        }
        let title = if extracted.title.is_empty() {
            canonical_url.clone()
        } else {
            extracted.title
        };
        return Ok(OllamaWebFetchResponse {
            url: canonical_url,
            title,
            content,
            links,
        });
    }

    Err(WebToolsError::Forbidden(format!(
        "web_fetch exceeded maximum redirect limit ({MAX_WEB_FETCH_REDIRECTS})"
    )))
}

fn resolve_configured_search_provider(
    state: &Arc<AppState>,
) -> Result<Arc<dyn WebSearchProvider>, WebToolsError> {
    let key = state_key(state);
    let explicit_provider = read_lifecycle_registry()
        .get(&key)
        .and_then(|st| st.search_provider.clone());
    if let Some(provider) = explicit_provider {
        return Ok(provider);
    }

    let endpoint = state.config.tools.search_endpoint.clone().or_else(|| {
        match std::env::var(ENV_FLM_WEB_SEARCH_ENDPOINT) {
            Ok(val) => {
                let trimmed = val.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            }
            Err(err) => {
                tracing::trace!(error = %err, "FLM_WEB_SEARCH_ENDPOINT not configured");
                None
            }
        }
    });

    let Some(endpoint_url) = endpoint else {
        return Err(WebToolsError::ServiceUnavailable(
            MSG_SEARCH_UNCONFIGURED.to_owned(),
        ));
    };

    let search_tool_name = ToolName::new(TOOL_NAME_EXPERIMENTAL_WEB_SEARCH);
    let parsed_endpoint =
        ParsedUrl::parse_for_tool(&endpoint_url, &search_tool_name).map_err(|err| {
            WebToolsError::ServiceUnavailable(format!(
                "Configured web_search endpoint '{endpoint_url}' is invalid: {err}"
            ))
        })?;
    let explicit_local_search_proxy = is_explicit_loopback_http_url(&parsed_endpoint);
    if !explicit_local_search_proxy
        && let Err(reason) = validate_parsed_url_hostname_ssrf(&parsed_endpoint)
    {
        return Err(WebToolsError::Forbidden(format!(
            "Configured web_search endpoint blocked by SSRF policy: {reason}"
        )));
    }

    let provider =
        HttpSearchProvider::new(parsed_endpoint.to_url_string(), resolve_api_key_from_env())
            .with_allow_loopback(explicit_local_search_proxy);
    Ok(Arc::new(provider))
}

/// Handle policy-gated `POST /api/experimental/web_search` (`docs/design/llama_cpp_parity.md` §6.1, `L137.F.2`, `L179.B`).
///
/// - Returns `403 Forbidden` when `[server.tools] expose_web` is `false` (default) or token policy forbids tools.
/// - Returns `503 Service Unavailable` with an actionable diagnostic when enabled without a configured provider/endpoint.
pub async fn handle_experimental_web_search(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<OllamaWebSearchRequest>,
) -> Response {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return WebToolsError::Forbidden(MSG_SEARCH_MCP_FORBIDDEN.to_owned())
            .into_ollama_response();
    }
    if !is_expose_web_enabled_for_state(&state) {
        return WebToolsError::Forbidden(MSG_SEARCH_DISABLED.to_owned()).into_ollama_response();
    }

    let clean_query = match validate_search_query(&req.query) {
        Ok(q) => q,
        Err(err) => {
            return WebToolsError::BadRequest(format!("Invalid web_search query: {err}"))
                .into_ollama_response();
        }
    };
    let max_results = req
        .max_results
        .unwrap_or(DEFAULT_SEARCH_MAX_RESULTS)
        .clamp(MIN_SEARCH_MAX_RESULTS, MAX_SEARCH_MAX_RESULTS);

    let provider = match resolve_configured_search_provider(&state) {
        Ok(p) => p,
        Err(err) => return err.into_ollama_response(),
    };

    let hits = match provider.search(&clean_query, max_results).await {
        Ok(list) => list,
        Err(ToolError::PermissionDenied { reason, .. }) => {
            return WebToolsError::Forbidden(format!(
                "web_search blocked by SSRF/network policy: {reason}"
            ))
            .into_ollama_response();
        }
        Err(ToolError::InvalidArgs { reason, .. }) => {
            return WebToolsError::BadRequest(format!("Invalid web_search request: {reason}"))
                .into_ollama_response();
        }
        Err(ToolError::Timeout { timeout_ms, .. }) => {
            return WebToolsError::ServiceUnavailable(format!(
                "web_search upstream timed out after {timeout_ms}ms"
            ))
            .into_ollama_response();
        }
        Err(ToolError::Unavailable { detail, .. }) => {
            return WebToolsError::ServiceUnavailable(format!(
                "web_search upstream unavailable: {detail}"
            ))
            .into_ollama_response();
        }
        Err(err) => {
            return WebToolsError::BadGateway(format!("web_search execution failed: {err}"))
                .into_ollama_response();
        }
    };

    let results = hits
        .into_iter()
        .map(|h| OllamaWebSearchResultItem {
            title: h.title,
            url: h.url,
            content: h.snippet,
        })
        .collect();

    Json(OllamaWebSearchResponse {
        query: clean_query,
        results,
    })
    .into_response()
}

/// Handle policy-gated `POST /api/experimental/web_fetch` (`docs/design/llama_cpp_parity.md` §6.1, `L137.F.2`, `L179.B`).
///
/// Enforces `[server.tools] expose_web` in `agent.toml`, validates every resolved [`SocketAddr`]
/// against [`flm_config::ssrf::is_non_global_ip`], pins TCP/TLS directly to the validated socket
/// address, and validates every redirect hop before connecting.
pub async fn handle_experimental_web_fetch(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<OllamaWebFetchRequest>,
) -> Response {
    if !crate::api::flm::client_allows_mcp_or_scripts(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
    ) {
        return WebToolsError::Forbidden(MSG_FETCH_MCP_FORBIDDEN.to_owned()).into_ollama_response();
    }
    if !is_expose_web_enabled_for_state(&state) {
        return WebToolsError::Forbidden(MSG_FETCH_DISABLED.to_owned()).into_ollama_response();
    }

    let url = req.url.trim();
    if url.is_empty() {
        return WebToolsError::BadRequest(MSG_FETCH_INVALID_URL.to_owned()).into_ollama_response();
    }
    let tool_name = ToolName::new(TOOL_NAME_EXPERIMENTAL_WEB_FETCH);
    let parsed = match ParsedUrl::parse_for_tool(url, &tool_name) {
        Ok(p) => p,
        Err(parse_err) => {
            tracing::trace!(error = %parse_err, url, "Rejected invalid web_fetch URL syntax");
            return WebToolsError::BadRequest(MSG_FETCH_INVALID_URL.to_owned())
                .into_ollama_response();
        }
    };

    if let Err(reason) = validate_parsed_url_hostname_ssrf(&parsed) {
        return WebToolsError::Forbidden(format!(
            "web_fetch blocked by SSRF/network policy: {reason}"
        ))
        .into_ollama_response();
    }

    let canonical_url = parsed.to_url_string();

    #[cfg(any(test, debug_assertions))]
    {
        let fixture_opt = read_lifecycle_registry()
            .get(&state_key(&state))
            .and_then(|st| {
                st.web_fetch_fixtures
                    .get(url)
                    .or_else(|| st.web_fetch_fixtures.get(&canonical_url))
                    .cloned()
            });
        if let Some(fixture) = fixture_opt {
            return Json(fixture).into_response();
        }
    }

    let max_len = req.max_bytes.unwrap_or(DEFAULT_FETCH_MAX_BYTES);
    match execute_pinned_web_fetch(&canonical_url, max_len, &SystemDnsResolver).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => err.into_ollama_response(),
    }
}
