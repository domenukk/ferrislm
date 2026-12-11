#![forbid(unsafe_code)]
//! Extended hook handlers and structured JSON hook output contracts (`Claude Code` parity):
//! - [`StructuredHookStdout`] (`additionalContext`, `permissionDecision`, `updatedInput`, `suppressOutput`, `systemMessage`, `status`)
//! - [`HttpHookSpec`] (SSRF-checked HTTP/HTTPS POST webhook hooks with allowlisted `${VAR}` header interpolation)
//! - [`AgentHookSpec`] + [`AgentHookEvaluator`] (multi-turn read-only verifier subagent hooks)
//! - [`hook_event_from_config_name`] mapping all 19 [`flm_config::hooks::HookEventName`] variants

use std::{future::Future, pin::Pin, sync::Arc, time::Duration};

use flm_config::hooks::{
    HookConfig, HookErrorPolicy, HookEventName, HookKindConfig, HookMatcherConfig,
};
use serde::{Deserialize, Serialize};

use crate::hooks::{
    CommandHookSpec, HookEngine, HookEvent, HookHandler, HookOutcome, HookSource, PromptHook,
    PromptHookEvaluator,
};

/// Default HTTP hook timeout in seconds.
pub const DEFAULT_HTTP_HOOK_TIMEOUT_SECS: u64 = 10;
/// Default max steps for an agent-based verifier hook.
pub const DEFAULT_AGENT_HOOK_MAX_STEPS: u32 = 8;
/// Maximum HTTP response body read from a webhook hook (`256 KiB`).
pub const MAX_HTTP_HOOK_RESPONSE_BYTES: usize = 256 * 1024;
const PERMISSION_DECISION_ALLOW: &str = "allow";
const PERMISSION_DECISION_DENY: &str = "deny";
const PERMISSION_DECISION_ASK: &str = "ask";
const STATUS_MET: &str = "met";

/// Structured JSON payload accepted on `stdout` from Command hooks and HTTP response bodies.
///
/// Mirrors Claude Code's hook output contract so noisy non-JSON linter output returns
/// [`HookOutcome::Continue`] instead of corrupting tool inputs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StructuredHookStdout {
    /// Optional explicit permission verdict (`"allow"`, `"deny"`, `"ask"`).
    #[serde(default, alias = "permissionDecision")]
    pub permission_decision: Option<String>,
    /// Optional reason accompanying `permission_decision` or denial.
    #[serde(default, alias = "permissionDecisionReason")]
    pub permission_decision_reason: Option<String>,
    /// Optional context message injected into the model conversation.
    #[serde(default, alias = "additionalContext")]
    pub additional_context: Option<String>,
    /// Optional user/system notice message.
    #[serde(default, alias = "systemMessage")]
    pub system_message: Option<String>,
    /// Optional rewritten tool input payload (`PreToolUse`).
    #[serde(default, alias = "updatedInput")]
    pub updated_input: Option<serde_json::Value>,
    /// Optional goal status (`"Met"`).
    #[serde(default)]
    pub status: Option<String>,
    /// Optional `continue: false` + `stopReason` stop signal.
    #[serde(default, rename = "continue")]
    pub continue_run: Option<bool>,
    /// Reason when `continue` is `false`.
    #[serde(default, alias = "stopReason")]
    pub stop_reason: Option<String>,
    /// When `true`, suppress raw stdout forwarding.
    #[serde(default, alias = "suppressOutput")]
    pub suppress_output: bool,
    /// Optional nested Claude Code `hookSpecificOutput` envelope.
    #[serde(default, alias = "hookSpecificOutput")]
    pub hook_specific_output: Option<Box<Self>>,
}

/// Parses structured JSON stdout/response into a typed [`HookOutcome`].
///
/// Plain non-JSON stdout (e.g. `rustfmt` or linter banners) cleanly maps to [`HookOutcome::Continue`]
/// so it never corrupts a tool call's JSON arguments.
#[must_use]
pub fn parse_structured_hook_output(raw_stdout: &str) -> HookOutcome {
    let trimmed = raw_stdout.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') {
        return HookOutcome::Continue;
    }
    let parsed: StructuredHookStdout = match serde_json::from_str(trimmed) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, "Hook stdout is not structured JSON; continuing");
            return HookOutcome::Continue;
        }
    };
    let effective = parsed.hook_specific_output.as_deref().unwrap_or(&parsed);

    if parsed.continue_run == Some(false) || effective.continue_run == Some(false) {
        let reason = parsed
            .stop_reason
            .clone()
            .or_else(|| effective.stop_reason.clone())
            .unwrap_or_else(|| "Stopped by hook".to_owned());
        return HookOutcome::StopRun { reason };
    }
    if let Some(status) = parsed.status.as_deref().or(effective.status.as_deref())
        && status.eq_ignore_ascii_case(STATUS_MET)
    {
        return HookOutcome::StopRun {
            reason: "Goal met via hook JSON".to_owned(),
        };
    }
    if let Some(decision) = effective
        .permission_decision
        .as_deref()
        .or(parsed.permission_decision.as_deref())
    {
        let reason = effective
            .permission_decision_reason
            .clone()
            .or_else(|| parsed.permission_decision_reason.clone())
            .unwrap_or_else(|| format!("Hook rendered decision '{decision}'"));
        match decision.trim().to_ascii_lowercase().as_str() {
            PERMISSION_DECISION_DENY => return HookOutcome::Block { reason },
            PERMISSION_DECISION_ASK => return HookOutcome::Ask { prompt: reason },
            PERMISSION_DECISION_ALLOW => {}
            other => {
                tracing::debug!(decision = other, "Ignoring unrecognized permissionDecision");
            }
        }
    }
    if let Some(updated) = effective
        .updated_input
        .as_ref()
        .or(parsed.updated_input.as_ref())
    {
        match serde_json::to_string(updated) {
            Ok(serialized) => {
                return HookOutcome::Modify {
                    updated_payload: serialized,
                };
            }
            Err(err) => {
                return HookOutcome::Error {
                    message: format!("failed serializing hook updatedInput: {err}"),
                };
            }
        }
    }
    if let Some(ctx) = effective
        .additional_context
        .as_deref()
        .or(parsed.additional_context.as_deref())
        .or(parsed.system_message.as_deref())
    {
        let clean = ctx.trim();
        if !clean.is_empty() {
            return HookOutcome::Inject {
                message: clean.to_owned(),
            };
        }
    }
    HookOutcome::Continue
}

/// Maps a config-layer [`HookEventName`] to the runtime [`HookEvent`].
#[must_use]
pub const fn hook_event_from_config_name(name: HookEventName) -> HookEvent {
    match name {
        HookEventName::SessionStart => HookEvent::SessionStart,
        HookEventName::UserPromptSubmit => HookEvent::UserPromptSubmit,
        HookEventName::PreModelRequest => HookEvent::PreModelRequest,
        HookEventName::PostModelResponse => HookEvent::PostModelResponse,
        HookEventName::PreToolUse => HookEvent::PreToolUse,
        HookEventName::PostToolUse => HookEvent::PostToolUse,
        HookEventName::PostToolUseFailure => HookEvent::PostToolUseFailure,
        HookEventName::PermissionRequest => HookEvent::PermissionRequest,
        HookEventName::InstructionsLoaded => HookEvent::InstructionsLoaded,
        HookEventName::SubagentStart => HookEvent::SubagentStart,
        HookEventName::SubagentStop => HookEvent::SubagentStop,
        HookEventName::WorktreeCreate => HookEvent::WorktreeCreate,
        HookEventName::WorktreeRemove => HookEvent::WorktreeRemove,
        HookEventName::ConfigChange => HookEvent::ConfigChange,
        HookEventName::TurnEnd => HookEvent::TurnEnd,
        HookEventName::PreCompact => HookEvent::PreCompact,
        HookEventName::Notification => HookEvent::Notification,
        HookEventName::Stop => HookEvent::Stop,
        HookEventName::SessionEnd => HookEvent::SessionEnd,
    }
}

/// Interpolates `${VAR}` references in a hook header value strictly from `allowed_env_vars`.
#[must_use]
pub fn interpolate_allowed_header_env(
    raw_value: &str,
    allowed_env_vars: &[String],
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> String {
    let mut out = String::with_capacity(raw_value.len());
    let mut rest = raw_value;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            out.push_str(&rest[start..]);
            return out;
        };
        let var_name = after[..end].trim();
        if allowed_env_vars.iter().any(|allowed| allowed == var_name)
            && let Some(val) = env_lookup(var_name)
        {
            out.push_str(&val);
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

/// Wire JSON body posted by [`HttpHookSpec`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpHookEnvelope<'a> {
    /// Lifecycle event identifier.
    pub event: &'a str,
    /// Hook identifier.
    pub hook_id: &'a str,
    /// Raw event payload string.
    pub payload: &'a str,
}

/// HTTP webhook hook handler posting lifecycle events to an SSRF-checked URL.
#[derive(Debug, Clone)]
pub struct HttpHookSpec {
    /// Unique hook identifier.
    pub id: String,
    /// Execution priority.
    pub priority: i32,
    /// Hook source layer.
    pub source: HookSource,
    /// Target `http://` or `https://` endpoint URL.
    pub url: String,
    /// Additional headers (`(name, raw_value)`).
    pub headers: Vec<(String, String)>,
    /// Allowlist of env vars permitted in `${VAR}` header interpolation.
    pub allowed_env_vars: Vec<String>,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Error policy when network dispatch fails.
    pub error_policy: HookErrorPolicy,
    /// Whether explicit user consent was granted.
    pub consent_granted: bool,
    /// Test-only loopback opt-in (always `false` in production!).
    pub allow_loopback_for_tests: bool,
}

impl HttpHookSpec {
    /// Parses `http://host:port/path` for local/direct TCP dispatch and enforces SSRF & CRLF checks.
    #[cfg(not(target_arch = "wasm32"))]
    fn parse_and_validate_http_url(&self) -> Result<(String, u16, String, bool), String> {
        if self
            .url
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
        {
            return Err(
                "HTTP hook URL must not contain whitespace or control characters".to_owned(),
            );
        }
        let (is_https, remainder) = if let Some(rest) = self.url.strip_prefix("https://") {
            (true, rest)
        } else if let Some(rest) = self.url.strip_prefix("http://") {
            (false, rest)
        } else {
            return Err(format!(
                "HTTP hook URL must use http:// or https://: {}",
                self.url
            ));
        };
        let (authority, path) = match remainder.find('/') {
            Some(idx) => (&remainder[..idx], &remainder[idx..]),
            None => (remainder, "/"),
        };
        if authority.is_empty() || authority.contains(['@', '?', '#']) {
            return Err(format!("invalid authority in HTTP hook URL: '{authority}'"));
        }
        let default_port = if is_https { 443 } else { 80 };
        let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            let Some((ipv6, rest)) = bracketed.split_once(']') else {
                return Err("unclosed IPv6 bracket in HTTP hook URL".to_owned());
            };
            let port = if rest.is_empty() {
                default_port
            } else if let Some(p_str) = rest.strip_prefix(':') {
                p_str
                    .parse::<u16>()
                    .map_err(|err| format!("invalid IPv6 port in HTTP hook URL: {err}"))?
            } else {
                return Err(format!(
                    "unexpected trailing characters after IPv6 host: '{rest}'"
                ));
            };
            (ipv6.to_owned(), port)
        } else if let Some((h, p_str)) = authority.rsplit_once(':') {
            let port = p_str
                .parse::<u16>()
                .map_err(|err| format!("invalid port in HTTP hook URL: {err}"))?;
            (h.to_owned(), port)
        } else {
            (authority.to_owned(), default_port)
        };
        if host.is_empty() || port == 0 {
            return Err("empty host or zero port in HTTP hook URL".to_owned());
        }
        let is_loopback_host = host.eq_ignore_ascii_case("localhost")
            || host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback());
        let allowed_loopback = self.allow_loopback_for_tests && is_loopback_host;
        if !allowed_loopback && flm_config::is_ssrf_blocked_hostname(&host) {
            return Err(format!("SSRF policy blocked HTTP hook host '{host}'"));
        }
        Ok((host, port, path.to_owned(), is_https))
    }
}

impl HookHandler for HttpHookSpec {
    fn source(&self) -> HookSource {
        self.source
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn id(&self) -> &str {
        &self.id
    }
    fn timeout(&self) -> Duration {
        self.timeout
    }
    fn error_policy(&self) -> HookErrorPolicy {
        self.error_policy
    }

    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        payload: &'a str,
    ) -> Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        Box::pin(async move {
            if !self.consent_granted {
                return HookOutcome::Error {
                    message: "ConsentRequired".to_owned(),
                };
            }
            #[cfg(target_arch = "wasm32")]
            {
                HookOutcome::Error {
                    message: format!(
                        "HTTP hooks are unavailable on wasm32: {} ({}, {} payload bytes)",
                        event.as_str(),
                        self.url,
                        payload.len()
                    ),
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

                let (host, port, path, is_https) = match self.parse_and_validate_http_url() {
                    Ok(parsed) => parsed,
                    Err(msg) => return HookOutcome::Error { message: msg },
                };
                if is_https {
                    return dispatch_https_hook(self, &host, port, &path, event, payload).await;
                }
                let addrs = match tokio::net::lookup_host((host.as_str(), port)).await {
                    Ok(iter) => iter.collect::<Vec<_>>(),
                    Err(err) => {
                        return HookOutcome::Error {
                            message: format!("DNS lookup failed for HTTP hook '{host}': {err}"),
                        };
                    }
                };
                let mut valid_addr = None;
                for addr in addrs {
                    if !(self.allow_loopback_for_tests && addr.ip().is_loopback())
                        && flm_config::is_ssrf_blocked_ip(&addr.ip(), false)
                    {
                        return HookOutcome::Error {
                            message: format!(
                                "SSRF policy blocked resolved IP {} for HTTP hook '{host}'",
                                addr.ip()
                            ),
                        };
                    }
                    if valid_addr.is_none() {
                        valid_addr = Some(addr);
                    }
                }
                let Some(target_addr) = valid_addr else {
                    return HookOutcome::Error {
                        message: format!("no DNS addresses resolved for HTTP hook '{host}'"),
                    };
                };
                let body = match serde_json::to_string(&HttpHookEnvelope {
                    event: event.as_str(),
                    hook_id: &self.id,
                    payload,
                }) {
                    Ok(b) => b,
                    Err(err) => {
                        return HookOutcome::Error {
                            message: format!("failed serializing HTTP hook body: {err}"),
                        };
                    }
                };
                let req = build_http_post_request(self, &host, port, &path, &body);
                let mut stream = match tokio::net::TcpStream::connect(target_addr).await {
                    Ok(s) => s,
                    Err(err) => {
                        return HookOutcome::Error {
                            message: format!("HTTP hook connect failed: {err}"),
                        };
                    }
                };
                if let Err(err) = stream.write_all(req.as_bytes()).await {
                    return HookOutcome::Error {
                        message: format!("HTTP hook write failed: {err}"),
                    };
                }
                let mut resp_bytes = Vec::new();
                let mut limited = stream.take(MAX_HTTP_HOOK_RESPONSE_BYTES as u64);
                if let Err(err) = limited.read_to_end(&mut resp_bytes).await {
                    return HookOutcome::Error {
                        message: format!("HTTP hook read failed: {err}"),
                    };
                }
                parse_http_hook_response(&resp_bytes)
            }
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn cached_https_hook_tls_config() -> Arc<rustls::ClientConfig> {
    static TLS_CFG: std::sync::OnceLock<Arc<rustls::ClientConfig>> = std::sync::OnceLock::new();
    Arc::clone(TLS_CFG.get_or_init(|| {
        let mut root_store = rustls::RootCertStore::empty();
        root_store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        Arc::new(
            rustls::ClientConfig::builder()
                .with_root_certificates(root_store)
                .with_no_client_auth(),
        )
    }))
}

#[cfg(not(target_arch = "wasm32"))]
fn build_http_post_request(
    spec: &HttpHookSpec,
    host: &str,
    port: u16,
    path: &str,
    body: &str,
) -> String {
    let host_header = if host.contains(':') {
        if port == 80 || port == 443 {
            format!("[{host}]")
        } else {
            format!("[{host}]:{port}")
        }
    } else if port == 80 || port == 443 {
        host.to_owned()
    } else {
        format!("{host}:{port}")
    };
    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_header}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    let env_lookup = |var: &str| match std::env::var(var) {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::debug!(error = %err, var, "HTTP hook env var missing");
            None
        }
    };
    for (k, raw_v) in &spec.headers {
        let clean_k = k.replace(['\r', '\n'], "");
        let clean_v = interpolate_allowed_header_env(raw_v, &spec.allowed_env_vars, &env_lookup)
            .replace(['\r', '\n'], "");
        if !clean_k.is_empty() {
            req.push_str(&clean_k);
            req.push_str(": ");
            req.push_str(&clean_v);
            req.push_str("\r\n");
        }
    }
    req.push_str("\r\n");
    req.push_str(body);
    req
}

#[cfg(not(target_arch = "wasm32"))]
async fn dispatch_https_hook(
    spec: &HttpHookSpec,
    host: &str,
    port: u16,
    path: &str,
    event: &HookEvent,
    payload: &str,
) -> HookOutcome {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let addrs = match tokio::net::lookup_host((host, port)).await {
        Ok(iter) => iter.collect::<Vec<_>>(),
        Err(err) => {
            return HookOutcome::Error {
                message: format!("DNS lookup failed for HTTPS hook '{host}': {err}"),
            };
        }
    };
    let mut valid_addr = None;
    for addr in addrs {
        if !(spec.allow_loopback_for_tests && addr.ip().is_loopback())
            && flm_config::is_ssrf_blocked_ip(&addr.ip(), false)
        {
            return HookOutcome::Error {
                message: format!(
                    "SSRF policy blocked resolved IP {} for HTTPS hook '{host}'",
                    addr.ip()
                ),
            };
        }
        if valid_addr.is_none() {
            valid_addr = Some(addr);
        }
    }
    let Some(target_addr) = valid_addr else {
        return HookOutcome::Error {
            message: format!("no DNS addresses resolved for HTTPS hook '{host}'"),
        };
    };
    let connector = tokio_rustls::TlsConnector::from(cached_https_hook_tls_config());
    let server_name = match rustls_pki_types::ServerName::try_from(host.to_owned()) {
        Ok(sn) => sn,
        Err(err) => {
            return HookOutcome::Error {
                message: format!("invalid TLS server name '{host}': {err}"),
            };
        }
    };
    let tcp = match tokio::net::TcpStream::connect(target_addr).await {
        Ok(s) => s,
        Err(err) => {
            return HookOutcome::Error {
                message: format!("HTTPS hook TCP connect failed: {err}"),
            };
        }
    };
    let mut tls_stream = match connector.connect(server_name, tcp).await {
        Ok(s) => s,
        Err(err) => {
            return HookOutcome::Error {
                message: format!("HTTPS hook TLS handshake failed: {err}"),
            };
        }
    };
    let body = match serde_json::to_string(&HttpHookEnvelope {
        event: event.as_str(),
        hook_id: &spec.id,
        payload,
    }) {
        Ok(b) => b,
        Err(err) => {
            return HookOutcome::Error {
                message: format!("failed serializing HTTPS hook body: {err}"),
            };
        }
    };
    let req = build_http_post_request(spec, host, port, path, &body);
    if let Err(err) = tls_stream.write_all(req.as_bytes()).await {
        return HookOutcome::Error {
            message: format!("HTTPS hook write failed: {err}"),
        };
    }
    let mut resp_bytes = Vec::new();
    let mut limited = tls_stream.take(MAX_HTTP_HOOK_RESPONSE_BYTES as u64);
    if let Err(err) = limited.read_to_end(&mut resp_bytes).await {
        return HookOutcome::Error {
            message: format!("HTTPS hook read failed: {err}"),
        };
    }
    parse_http_hook_response(&resp_bytes)
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_chunked_body(raw: &str) -> Result<String, String> {
    let mut out = String::new();
    let mut rest = raw;
    loop {
        let Some((size_line, after_size)) = rest.split_once("\r\n") else {
            return Err("malformed chunked HTTP hook response".to_owned());
        };
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let len = usize::from_str_radix(size_hex, 16)
            .map_err(|err| format!("invalid chunk length '{size_hex}': {err}"))?;
        if len == 0 {
            return Ok(out);
        }
        if after_size.len() < len + 2 {
            return Err("truncated chunked HTTP hook response".to_owned());
        }
        let chunk = after_size
            .get(..len)
            .ok_or_else(|| "chunk split not on UTF-8 boundary".to_owned())?;
        out.push_str(chunk);
        rest = after_size
            .get(len..)
            .and_then(|s| s.strip_prefix("\r\n"))
            .ok_or_else(|| "missing CRLF after HTTP chunk".to_owned())?;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_http_hook_response(raw: &[u8]) -> HookOutcome {
    let text = String::from_utf8_lossy(raw);
    let (head, raw_body) = text
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| (text.as_ref(), ""));
    let Some(status_code) = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|tok| match tok.parse::<u16>() {
            Ok(code) => Some(code),
            Err(err) => {
                tracing::debug!(error = %err, status = tok, "invalid HTTP hook status code");
                None
            }
        })
    else {
        return HookOutcome::Error {
            message: "HTTP hook returned malformed response without status code".to_owned(),
        };
    };
    if !(200..300).contains(&status_code) {
        return HookOutcome::Error {
            message: format!("HTTP hook returned non-2xx status {status_code}"),
        };
    }
    let is_chunked = head.lines().any(|line| {
        line.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        })
    });
    let decoded_body;
    let body = if is_chunked {
        match decode_chunked_body(raw_body) {
            Ok(decoded) => {
                decoded_body = decoded;
                decoded_body.as_str()
            }
            Err(message) => return HookOutcome::Error { message },
        }
    } else {
        raw_body
    };
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return HookOutcome::Continue;
    }
    if !trimmed.starts_with('{') {
        return HookOutcome::Error {
            message: "HTTP hook returned non-JSON 2xx payload (fail-closed)".to_owned(),
        };
    }
    parse_structured_hook_output(trimmed)
}

/// Evaluator trait for multi-turn read-only verifier subagent hooks (`HookKindConfig::Agent`).
pub trait AgentHookEvaluator: Send + Sync {
    /// Runs a bounded verifier subagent with `instructions`, optional `model`, and `max_steps`.
    fn evaluate_agent<'a>(
        &'a self,
        event: &'a HookEvent,
        instructions: &'a str,
        payload: &'a str,
        model: Option<&'a str>,
        max_steps: u32,
    ) -> Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>>;
}

/// Multi-turn verifier subagent hook (`HookKindConfig::Agent`).
pub struct AgentHookSpec {
    /// Unique hook identifier.
    pub id: String,
    /// Execution priority.
    pub priority: i32,
    /// Hook source layer.
    pub source: HookSource,
    /// Verification rubric instructions.
    pub prompt: String,
    /// Optional model override.
    pub model: Option<String>,
    /// Max verifier subagent steps.
    pub max_steps: u32,
    /// Execution timeout.
    pub timeout: Duration,
    /// Error policy.
    pub error_policy: HookErrorPolicy,
    /// Backing verifier evaluator.
    pub evaluator: Arc<dyn AgentHookEvaluator>,
}

impl std::fmt::Debug for AgentHookSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentHookSpec")
            .field("id", &self.id)
            .field("max_steps", &self.max_steps)
            .finish_non_exhaustive()
    }
}

impl HookHandler for AgentHookSpec {
    fn source(&self) -> HookSource {
        self.source
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn id(&self) -> &str {
        &self.id
    }
    fn timeout(&self) -> Duration {
        self.timeout
    }
    fn error_policy(&self) -> HookErrorPolicy {
        self.error_policy
    }
    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        payload: &'a str,
    ) -> Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        Box::pin(async move {
            self.evaluator
                .evaluate_agent(
                    event,
                    &self.prompt,
                    payload,
                    self.model.as_deref(),
                    self.max_steps,
                )
                .await
        })
    }
}

/// Parses a human timeout duration (`"15s"`, `"500ms"`, `"2m"`, or bare seconds `"30"`).
#[must_use]
pub fn parse_hook_timeout_spec(raw: Option<&str>) -> Duration {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Duration::from_secs(DEFAULT_HTTP_HOOK_TIMEOUT_SECS);
    };
    if let Some(ms) = s.strip_suffix("ms")
        && let Ok(val) = ms.trim().parse::<u64>()
    {
        return Duration::from_millis(val.max(100));
    }
    if let Some(secs) = s.strip_suffix('s')
        && let Ok(val) = secs.trim().parse::<u64>()
    {
        return Duration::from_secs(val.max(1));
    }
    if let Some(mins) = s.strip_suffix('m')
        && let Ok(val) = mins.trim().parse::<u64>()
    {
        return Duration::from_secs(val.max(1).saturating_mul(60));
    }
    match s.parse::<u64>() {
        Ok(secs) => Duration::from_secs(secs.max(1)),
        Err(err) => {
            tracing::debug!(error = %err, raw = s, "Invalid hook timeout string; using default");
            Duration::from_secs(DEFAULT_HTTP_HOOK_TIMEOUT_SECS)
        }
    }
}

#[derive(Deserialize, Default)]
struct HookMatcherPayloadProbe {
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default)]
    tool: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    file_path: Option<String>,
    #[serde(default)]
    subagent_role: Option<String>,
}

fn matcher_tool_matches(pattern: &str, tool_name: &str) -> bool {
    let trimmed = pattern.trim();
    if trimmed.is_empty() || trimmed == "*" {
        return true;
    }
    trimmed.split('|').any(|part| {
        let p = part.trim();
        !p.is_empty()
            && (p == "*"
                || p.eq_ignore_ascii_case(tool_name)
                || flm_config::glob_match(&p.to_ascii_lowercase(), &tool_name.to_ascii_lowercase()))
    })
}

fn hook_matcher_applies(matcher: &HookMatcherConfig, payload: &str) -> bool {
    if matcher.tool.is_none() && matcher.path_glob.is_none() && matcher.subagent_role.is_none() {
        return true;
    }
    let probe: HookMatcherPayloadProbe = match serde_json::from_str(payload) {
        Ok(p) => p,
        Err(err) => {
            tracing::trace!(error = %err, "Hook payload is not JSON for matcher probe");
            return false;
        }
    };
    if let Some(ref tool_pat) = matcher.tool {
        let Some(tool_name) = probe.tool_name.as_deref().or(probe.tool.as_deref()) else {
            return false;
        };
        if !matcher_tool_matches(tool_pat, tool_name) {
            return false;
        }
    }
    if let Some(ref path_pat) = matcher.path_glob {
        let Some(path) = probe.path.as_deref().or(probe.file_path.as_deref()) else {
            return false;
        };
        if !flm_config::glob_match(path_pat, path) {
            return false;
        }
    }
    if let Some(ref role_pat) = matcher.subagent_role {
        let Some(role) = probe.subagent_role.as_deref() else {
            return false;
        };
        if !matcher_tool_matches(role_pat, role) {
            return false;
        }
    }
    true
}

/// Wraps a [`HookHandler`] so it executes strictly for its configured [`HookEvent`] and [`HookMatcherConfig`].
struct EventFilteredHook {
    target_event: HookEvent,
    matcher: HookMatcherConfig,
    inner: Box<dyn HookHandler>,
}

impl std::fmt::Debug for EventFilteredHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventFilteredHook")
            .field("target_event", &self.target_event)
            .field("matcher", &self.matcher)
            .field("id", &self.inner.id())
            .finish()
    }
}

impl HookHandler for EventFilteredHook {
    fn source(&self) -> HookSource {
        self.inner.source()
    }
    fn priority(&self) -> i32 {
        self.inner.priority()
    }
    fn id(&self) -> &str {
        self.inner.id()
    }
    fn timeout(&self) -> Duration {
        self.inner.timeout()
    }
    fn error_policy(&self) -> HookErrorPolicy {
        self.inner.error_policy()
    }
    fn handle<'a>(
        &'a self,
        event: &'a HookEvent,
        payload: &'a str,
    ) -> Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
        if *event != self.target_event || !hook_matcher_applies(&self.matcher, payload) {
            return Box::pin(std::future::ready(HookOutcome::Continue));
        }
        self.inner.handle(event, payload)
    }
}

/// Registers declarative [`HookConfig`] items into `engine`.
pub fn register_hooks_from_config(
    engine: &mut HookEngine,
    configs: &[HookConfig],
    source: HookSource,
    consent_granted: bool,
    prompt_evaluator: Option<&Arc<dyn PromptHookEvaluator>>,
    agent_evaluator: Option<&Arc<dyn AgentHookEvaluator>>,
) {
    for (idx, cfg) in configs.iter().enumerate() {
        let priority = match i32::try_from(idx) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(idx, error = %err, "Hook index exceeded i32 range; capping priority");
                i32::MAX
            }
        };
        let timeout = parse_hook_timeout_spec(cfg.timeout.as_deref());
        let target_event = hook_event_from_config_name(cfg.event);
        let event_str = target_event.as_str();
        let matcher = cfg.matcher.clone();
        let wrap = |inner: Box<dyn HookHandler>| -> Box<dyn HookHandler> {
            Box::new(EventFilteredHook {
                target_event: target_event.clone(),
                matcher: matcher.clone(),
                inner,
            })
        };
        match &cfg.kind {
            HookKindConfig::Command { command } => {
                engine.register(wrap(Box::new(CommandHookSpec {
                    id: format!("cmd_{event_str}_{idx}"),
                    priority,
                    source,
                    command: command.clone(),
                    timeout,
                    consent_granted,
                })));
            }
            HookKindConfig::Http {
                url,
                headers,
                allowed_env_vars,
            } => {
                engine.register(wrap(Box::new(HttpHookSpec {
                    id: format!("http_{event_str}_{idx}"),
                    priority,
                    source,
                    url: url.clone(),
                    headers: headers.clone(),
                    allowed_env_vars: allowed_env_vars.clone(),
                    timeout,
                    error_policy: cfg.on_error,
                    consent_granted,
                    allow_loopback_for_tests: false,
                })));
            }
            HookKindConfig::Prompt { prompt, .. } => {
                if let Some(eval) = &prompt_evaluator {
                    engine.register(wrap(Box::new(PromptHook {
                        id: format!("prompt_{event_str}_{idx}"),
                        priority,
                        source,
                        template: prompt.clone(),
                        evaluator: Arc::clone(eval),
                    })));
                } else {
                    tracing::debug!(event = event_str, "Skipping prompt hook without evaluator");
                }
            }
            HookKindConfig::Agent {
                prompt,
                model,
                max_steps,
            } => {
                if let Some(eval) = &agent_evaluator {
                    engine.register(wrap(Box::new(AgentHookSpec {
                        id: format!("agent_{event_str}_{idx}"),
                        priority,
                        source,
                        prompt: prompt.clone(),
                        model: model.clone(),
                        max_steps: max_steps.unwrap_or(DEFAULT_AGENT_HOOK_MAX_STEPS),
                        timeout,
                        error_policy: cfg.on_error,
                        evaluator: Arc::clone(eval),
                    })));
                } else {
                    tracing::debug!(event = event_str, "Skipping agent hook without evaluator");
                }
            }
            HookKindConfig::Builtin { name } => {
                tracing::debug!(event = event_str, builtin = %name, "Declarative builtin hook registered");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_hook_stdout_distinguishes_plain_logs_from_json_contracts() {
        assert_eq!(
            parse_structured_hook_output("Formatted 3 files cleanly."),
            HookOutcome::Continue
        );
        assert_eq!(
            parse_structured_hook_output(
                r#"{"permissionDecision":"deny","permissionDecisionReason":"protected path"}"#
            ),
            HookOutcome::Block {
                reason: "protected path".to_owned()
            }
        );
        assert_eq!(
            parse_structured_hook_output(
                r#"{"hookSpecificOutput":{"additionalContext":"Remember to run cargo clippy"}}"#
            ),
            HookOutcome::Inject {
                message: "Remember to run cargo clippy".to_owned()
            }
        );
        assert_eq!(
            parse_structured_hook_output(r#"{"continue":false,"stopReason":"all checks green"}"#),
            HookOutcome::StopRun {
                reason: "all checks green".to_owned()
            }
        );
    }

    #[test]
    fn http_hook_interpolates_only_allowlisted_env_vars_and_blocks_ssrf() {
        let lookup = |k: &str| match k {
            "ALLOWED_TOK" => Some("secret_ok".to_owned()),
            "LEAKED_TOK" => Some("must_not_leak".to_owned()),
            _ => None,
        };
        let rendered = interpolate_allowed_header_env(
            "Bearer ${ALLOWED_TOK} / ${LEAKED_TOK}",
            &["ALLOWED_TOK".to_owned()],
            &lookup,
        );
        assert_eq!(rendered, "Bearer secret_ok / ");

        let ssrf_hook = HttpHookSpec {
            id: "ssrf_test".to_owned(),
            priority: 0,
            source: HookSource::Project,
            url: "http://169.254.169.254/latest/meta-data".to_owned(),
            headers: Vec::new(),
            allowed_env_vars: Vec::new(),
            timeout: Duration::from_secs(2),
            error_policy: HookErrorPolicy::FailTurn,
            consent_granted: true,
            allow_loopback_for_tests: false,
        };
        assert!(ssrf_hook.parse_and_validate_http_url().is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[tokio::test]
    async fn http_hook_dispatches_live_post_and_parses_structured_verdict() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback listener");
        let addr = listener.local_addr().expect("local_addr");
        let server_task = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.expect("read");
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            assert!(req.contains("POST /hook HTTP/1.1"));
            assert!(req.contains("PreToolUse"));
            let body =
                r#"{"permissionDecision":"ask","permissionDecisionReason":"confirm prod deploy"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.expect("write resp");
        });

        let hook = HttpHookSpec {
            id: "live_http".to_owned(),
            priority: 0,
            source: HookSource::Project,
            url: format!("http://{addr}/hook"),
            headers: vec![("X-Hook-Test".to_owned(), "yes".to_owned())],
            allowed_env_vars: Vec::new(),
            timeout: Duration::from_secs(5),
            error_policy: HookErrorPolicy::FailTurn,
            consent_granted: true,
            allow_loopback_for_tests: true,
        };
        let outcome = hook
            .handle(&HookEvent::PreToolUse, r#"{"tool":"shell"}"#)
            .await;
        server_task.await.expect("server task");
        assert_eq!(
            outcome,
            HookOutcome::Ask {
                prompt: "confirm prod deploy".to_owned()
            }
        );
    }

    struct StubAgentEvaluator;
    impl AgentHookEvaluator for StubAgentEvaluator {
        fn evaluate_agent<'a>(
            &'a self,
            _event: &'a HookEvent,
            instructions: &'a str,
            _payload: &'a str,
            _model: Option<&'a str>,
            max_steps: u32,
        ) -> Pin<Box<dyn Future<Output = HookOutcome> + Send + 'a>> {
            let msg = format!("verified:{instructions}:steps={max_steps}");
            Box::pin(async move { HookOutcome::Inject { message: msg } })
        }
    }

    #[tokio::test]
    async fn agent_hook_evaluates_via_engine_from_config() {
        let cfg = HookConfig {
            event: HookEventName::PostToolUseFailure,
            matcher: HookMatcherConfig::default(),
            kind: HookKindConfig::Agent {
                prompt: "check_build".to_owned(),
                model: Some("fast".to_owned()),
                max_steps: Some(4),
            },
            timeout: Some("5s".to_owned()),
            on_error: HookErrorPolicy::Ask,
        };
        let mut engine = HookEngine::empty();
        let eval: Arc<dyn AgentHookEvaluator> = Arc::new(StubAgentEvaluator);
        register_hooks_from_config(
            &mut engine,
            &[cfg],
            HookSource::Project,
            true,
            None,
            Some(&eval),
        );
        let unmatched = engine
            .dispatch(&HookEvent::PreToolUse, "{}".to_owned())
            .await
            .expect("unmatched event continues");
        assert_eq!(unmatched, HookOutcome::Continue);
        let outcome = engine
            .dispatch(&HookEvent::PostToolUseFailure, "{}".to_owned())
            .await
            .expect("dispatch ok");
        assert_eq!(
            outcome,
            HookOutcome::Inject {
                message: "verified:check_build:steps=4".to_owned()
            }
        );
    }
}
