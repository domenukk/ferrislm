//! Configuration options, [`RetryPolicy`], and [`RemoteQuotaSnapshot`] for [`super::RemoteBackend`].
//!
//! Enforces `docs/design/serve.md` §16.6, §16.7, and `L104.A.1`: named parameters, strict transport security,
//! bounded decorrelated-jitter exponential backoff, and `RemoteQuotaSnapshot` header parsing.

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

pub use flm_get::{compute_retry_after_delay_ms, parse_rfc9110_http_date_epoch_ms};
use serde::{Deserialize, Serialize};

use crate::{
    client::error::RemoteClientError,
    config::{extract_host_from_url, is_loopback_host},
    names::{self, MSG_INSECURE_TRANSPORT_REFUSED},
};

/// Default base retry delay (`250 ms`).
pub const DEFAULT_RETRY_BASE_DELAY_MS: u64 = 250;

/// Default maximum single retry sleep duration (`8,000 ms`).
pub const DEFAULT_RETRY_MAX_SINGLE_DELAY_MS: u64 = 8_000;

/// Default total wall-clock retry budget across all attempts (`45,000 ms`).
pub const DEFAULT_RETRY_MAX_DURATION_MS: u64 = 45_000;

/// Default maximum retry attempts (`6`).
pub const DEFAULT_RETRY_MAX_ATTEMPTS: u32 = 6;

/// Default TCP / TLS connection establishment timeout (`15,000 ms`).
pub const DEFAULT_CONNECT_TIMEOUT_MS: u64 = 15_000;

/// Default request upload + prefill Time-To-First-Token header timeout (`180,000 ms`).
pub const DEFAULT_UPLOAD_AND_TTFT_TIMEOUT_MS: u64 = 180_000;

/// Default per-chunk SSE post-header idle watchdog timeout (`40,000 ms`).
pub const DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT_MS: u64 = 40_000;

/// Default HTTP connection pool idle timeout (`25 s`) before NAT conntrack eviction.
pub const DEFAULT_POOL_IDLE_TIMEOUT_SECS: u64 = 25;

/// Default TCP keepalive probe interval (`15 s`).
pub const DEFAULT_TCP_KEEPALIVE_SECS: u64 = 15;

/// Default advertised context window (tokens) for [`super::RemoteBackend`] agent turns.
pub const DEFAULT_REMOTE_AGENT_CONTEXT_TOKENS: u32 = 8_192;

fn parse_u64_opt(s: &str) -> Option<u64> {
    match s.trim().parse::<u64>() {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::trace!(error = %err, input = s, "failed to parse u64 header value");
            None
        }
    }
}

/// Parses an HTTP `Retry-After` value (delta-seconds or RFC 9110 HTTP-date) into milliseconds (`P2-7`).
#[must_use]
pub fn parse_retry_after_value(raw: &str, now_epoch_ms: u64) -> Option<u64> {
    compute_retry_after_delay_ms(raw, now_epoch_ms, None)
}

/// Parses an RFC 9110 HTTP-date (`"Wed, 21 Oct 2015 07:28:00 GMT"`) into Unix epoch milliseconds (`P2-7`).
#[must_use]
pub fn parse_http_date_to_epoch_ms(date_str: &str) -> Option<u64> {
    parse_rfc9110_http_date_epoch_ms(date_str)
}

fn parse_f64_opt(s: &str) -> Option<f64> {
    match s.trim().parse::<f64>() {
        Ok(v) if v.is_finite() => Some(v),
        Ok(_) => None,
        Err(err) => {
            tracing::trace!(error = %err, input = s, "failed to parse f64 header value");
            None
        }
    }
}

fn non_negative_f64_to_u64(val_ms: f64) -> u64 {
    if !val_ms.is_finite() || val_ms <= 0.0 {
        return 0;
    }
    match Duration::try_from_secs_f64(val_ms / 1_000.0) {
        Ok(d) => match u64::try_from(d.as_millis()) {
            Ok(v) => v,
            Err(overflow) => {
                tracing::trace!(?overflow, val_ms, "duration milliseconds overflowed u64");
                u64::MAX
            }
        },
        Err(err) => {
            tracing::trace!(error = %err, val_ms, "f64 ms duration overflowed Duration");
            u64::MAX
        }
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Bounded decorrelated-jitter exponential backoff and SSE watchdog configuration (`L104.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// Initial backoff delay in milliseconds (`250 ms`).
    pub base_delay_ms: u64,
    /// Cap on any single backoff sleep (`8,000 ms`).
    pub max_single_delay_ms: u64,
    /// Hard wall-clock deadline across all attempts (`45,000 ms`).
    pub max_retry_duration_ms: u64,
    /// Maximum number of retry attempts (`6`).
    pub max_attempts: u32,
    /// Maximum silence allowed between consecutive SSE chunks before aborting socket (`12,000 ms`).
    pub stream_chunk_idle_timeout_ms: u64,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl RetryPolicy {
    /// Creates a new `RetryPolicy` with the canonical `L104.A.1` defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base_delay_ms: DEFAULT_RETRY_BASE_DELAY_MS,
            max_single_delay_ms: DEFAULT_RETRY_MAX_SINGLE_DELAY_MS,
            max_retry_duration_ms: DEFAULT_RETRY_MAX_DURATION_MS,
            max_attempts: DEFAULT_RETRY_MAX_ATTEMPTS,
            stream_chunk_idle_timeout_ms: DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT_MS,
        }
    }

    /// Computes the remaining wall-clock retry budget (`max_retry_duration_ms - elapsed_ms`).
    #[must_use]
    pub const fn remaining_deadline_ms(&self, elapsed_ms: u64) -> u64 {
        self.max_retry_duration_ms.saturating_sub(elapsed_ms)
    }

    /// Computes decorrelated jitter backoff (`t_k` bounded by single-sleep cap and remaining deadline).
    #[must_use]
    pub fn compute_next_delay_ms(
        &self,
        attempt: u32,
        prev_delay_ms: u64,
        elapsed_ms: u64,
        retry_after_ms: Option<u64>,
        seed: u64,
    ) -> Option<u64> {
        if attempt >= self.max_attempts {
            return None;
        }
        let remaining_ms = self.remaining_deadline_ms(elapsed_ms);
        if remaining_ms == 0 {
            return None;
        }
        if let Some(ra) = retry_after_ms
            && ra > remaining_ms
        {
            return None;
        }
        let low = self.base_delay_ms.min(self.max_single_delay_ms);
        let prev = prev_delay_ms.max(low);
        let high = prev.saturating_mul(3).max(low);
        let span = high.saturating_sub(low).saturating_add(1);
        let jittered = if span <= 1 {
            low
        } else {
            low.saturating_add(splitmix64(seed ^ u64::from(attempt)) % span)
        };
        let mut delay = jittered.min(self.max_single_delay_ms);
        if let Some(ra) = retry_after_ms {
            delay = delay.max(ra);
        }
        Some(delay.min(remaining_ms))
    }
}

/// Parsed rate-limit and token quota telemetry from an HTTP response (`L104.A.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteQuotaSnapshot {
    /// Parsed `Retry-After` (delta-seconds or RFC 9110 HTTP-date) or `retry-after-ms` in milliseconds.
    pub retry_after_ms: Option<u64>,
    /// `x-ratelimit-limit-requests`
    pub ratelimit_limit_requests: Option<u64>,
    /// `x-ratelimit-remaining-requests`
    pub ratelimit_remaining_requests: Option<u64>,
    /// `x-ratelimit-reset-requests` in milliseconds.
    pub ratelimit_reset_requests_ms: Option<u64>,
    /// `x-ratelimit-limit-tokens`
    pub ratelimit_limit_tokens: Option<u64>,
    /// `x-ratelimit-remaining-tokens`
    pub ratelimit_remaining_tokens: Option<u64>,
    /// `x-ratelimit-reset-tokens` in milliseconds.
    pub ratelimit_reset_tokens_ms: Option<u64>,
    /// `x-flm-quota-used-tokens`
    pub flm_quota_used_tokens: Option<u64>,
    /// `x-flm-quota-remaining-tokens`
    pub flm_quota_remaining_tokens: Option<u64>,
}

fn current_epoch_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => match u64::try_from(d.as_millis().min(u128::from(u64::MAX))) {
            Ok(ms) => ms,
            Err(err) => {
                tracing::debug!(error = %err, "epoch_ms u64 conversion failed");
                0
            }
        },
        Err(err) => {
            tracing::debug!(error = %err, "SystemTime before UNIX_EPOCH");
            0
        }
    }
}

impl RemoteQuotaSnapshot {
    /// Parses a [`RemoteQuotaSnapshot`] from a `reqwest::header::HeaderMap`.
    #[must_use]
    pub fn from_reqwest_headers(headers: &reqwest::header::HeaderMap) -> Self {
        let mut map = HashMap::new();
        for (k, v) in headers {
            match v.to_str() {
                Ok(v_str) => {
                    map.insert(k.as_str().to_owned(), v_str.to_owned());
                }
                Err(err) => {
                    tracing::debug!(error = %err, header = k.as_str(), "skipping non-UTF-8 response header");
                }
            }
        }
        Self::from_header_pairs(
            map.iter().map(|(k, v)| (k.as_str(), v.as_str())),
            current_epoch_ms(),
        )
    }

    /// Parses a [`RemoteQuotaSnapshot`] from an iterator of `(header_name, header_value)` pairs.
    #[must_use]
    pub fn from_header_pairs<'a, I>(headers: I, now_epoch_ms: u64) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let mut snap = Self::default();
        let mut retry_after_ms_explicit: Option<u64> = None;
        let mut retry_after_standard: Option<u64> = None;

        for (raw_name, raw_val) in headers {
            let name = raw_name.trim().to_ascii_lowercase();
            let val = raw_val.trim();
            match name.as_str() {
                "retry-after-ms" => {
                    retry_after_ms_explicit = parse_u64_opt(val).or_else(|| {
                        parse_f64_opt(val).map(|f| non_negative_f64_to_u64(f.max(0.0).ceil()))
                    });
                }
                "retry-after" => {
                    retry_after_standard = parse_retry_after_value(val, now_epoch_ms);
                }
                "x-ratelimit-limit-requests" => {
                    snap.ratelimit_limit_requests = parse_u64_opt(val);
                }
                "x-ratelimit-remaining-requests" => {
                    snap.ratelimit_remaining_requests = parse_u64_opt(val);
                }
                "x-ratelimit-reset-requests" => {
                    snap.ratelimit_reset_requests_ms = parse_ratelimit_duration_ms(val);
                }
                "x-ratelimit-limit-tokens" => {
                    snap.ratelimit_limit_tokens = parse_u64_opt(val);
                }
                "x-ratelimit-remaining-tokens" => {
                    snap.ratelimit_remaining_tokens = parse_u64_opt(val);
                }
                "x-ratelimit-reset-tokens" => {
                    snap.ratelimit_reset_tokens_ms = parse_ratelimit_duration_ms(val);
                }
                "x-flm-quota-used-tokens" => {
                    snap.flm_quota_used_tokens = parse_u64_opt(val);
                }
                "x-flm-quota-remaining-tokens" => {
                    snap.flm_quota_remaining_tokens = parse_u64_opt(val);
                }
                _ => {}
            }
        }

        snap.retry_after_ms = retry_after_ms_explicit.or(retry_after_standard);
        snap
    }

    /// Returns `true` if any rate-limit or quota header field was populated.
    #[must_use]
    pub const fn is_populated(&self) -> bool {
        self.retry_after_ms.is_some()
            || self.ratelimit_limit_requests.is_some()
            || self.ratelimit_remaining_requests.is_some()
            || self.ratelimit_reset_requests_ms.is_some()
            || self.ratelimit_limit_tokens.is_some()
            || self.ratelimit_remaining_tokens.is_some()
            || self.ratelimit_reset_tokens_ms.is_some()
            || self.flm_quota_used_tokens.is_some()
            || self.flm_quota_remaining_tokens.is_some()
    }
}

/// Parses an `x-ratelimit-reset-*` duration value (`"150ms"`, `"2s"`, `"1m30s"`, or plain seconds) into milliseconds.
#[must_use]
pub fn parse_ratelimit_duration_ms(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(ms_str) = s.strip_suffix("ms")
        && let Some(v) = parse_f64_opt(ms_str)
    {
        return Some(non_negative_f64_to_u64(v.max(0.0).ceil()));
    }
    if let Some(secs) = parse_u64_opt(s) {
        return Some(secs.saturating_mul(1_000));
    }
    if let Some(secs_f) = parse_f64_opt(s)
        && secs_f >= 0.0
    {
        return Some(non_negative_f64_to_u64((secs_f * 1_000.0).ceil()));
    }

    let mut total_ms: u64 = 0;
    let mut num_buf = String::new();
    let mut chars = s.chars().peekable();
    let mut parsed_any = false;
    while let Some(ch) = chars.next() {
        if ch.is_ascii_digit() || ch == '.' {
            num_buf.push(ch);
        } else if ch == 'h' {
            let v = parse_f64_opt(&num_buf)?;
            num_buf.clear();
            total_ms = total_ms.saturating_add(non_negative_f64_to_u64((v * 3_600_000.0).round()));
            parsed_any = true;
        } else if ch == 'm' {
            if chars.peek() == Some(&'s') {
                chars.next()?;
                let v = parse_f64_opt(&num_buf)?;
                num_buf.clear();
                total_ms = total_ms.saturating_add(non_negative_f64_to_u64(v.max(0.0).ceil()));
                parsed_any = true;
            } else {
                let v = parse_f64_opt(&num_buf)?;
                num_buf.clear();
                total_ms = total_ms.saturating_add(non_negative_f64_to_u64((v * 60_000.0).round()));
                parsed_any = true;
            }
        } else if ch == 's' {
            let v = parse_f64_opt(&num_buf)?;
            num_buf.clear();
            total_ms = total_ms.saturating_add(non_negative_f64_to_u64((v * 1_000.0).round()));
            parsed_any = true;
        }
    }
    if parsed_any { Some(total_ms) } else { None }
}

/// Configuration for connecting to a remote Flm or OpenAI-compatible server.
#[derive(Debug, Clone)]
pub struct RemoteConfig {
    /// Base URL of the serving endpoint (e.g. `http://127.0.0.1:8080` or `unix:///path/to/flm.sock`).
    pub endpoint_url: String,
    /// Optional Bearer authentication API key.
    pub api_key: Option<String>,
    /// Optional strongly-typed [`crate::auth_keys::NamedApiKey`] identifying the user/client.
    pub named_api_key: Option<crate::auth_keys::NamedApiKey>,
    /// Optional local Unix Domain Socket filesystem path when connecting over `AF_UNIX`.
    pub unix_socket_path: Option<std::path::PathBuf>,
    /// Model identifier to target for completions.
    pub model_name: String,
    /// Explicit flag permitting plaintext HTTP to non-loopback hosts.
    pub allow_insecure_transport: bool,
    /// Optional explicit request timeout override.
    pub timeout: Option<Duration>,
    /// Optional TCP/TLS connection establishment timeout override (`15 s` default).
    pub connect_timeout: Option<Duration>,
    /// Optional request upload + prefill Time-To-First-Token timeout override (`180 s` default).
    pub upload_and_ttft_timeout: Option<Duration>,
    /// Bounded decorrelated-jitter retry and SSE watchdog policy (`L104.A.1`).
    pub retry_policy: RetryPolicy,
    /// Optional chat template style override if serving through a local server.
    pub chat_template_style: Option<crate::backend::ChatTemplateStyle>,
    /// Context window capacity (in tokens) advertised via `BackendCaps::max_context_length`.
    pub max_context_length: std::num::NonZeroU32,
}

impl RemoteConfig {
    /// Create a builder initialized with the target endpoint URL.
    #[must_use]
    pub fn builder(endpoint_url: impl Into<String>) -> RemoteConfigBuilder {
        RemoteConfigBuilder::new(endpoint_url)
    }

    /// Construct a [`RemoteConfigBuilder`] directly from a [`crate::endpoint::ListenEndpoint`].
    #[must_use]
    pub fn from_endpoint(endpoint: &crate::endpoint::ListenEndpoint) -> RemoteConfigBuilder {
        match endpoint {
            crate::endpoint::ListenEndpoint::Unix(path) => {
                RemoteConfigBuilder::new(endpoint.to_uri_string()).unix_socket_path(path.clone())
            }
            crate::endpoint::ListenEndpoint::Tcp { .. }
            | crate::endpoint::ListenEndpoint::WebMessageChannel { .. } => {
                RemoteConfigBuilder::new(endpoint.to_uri_string())
            }
        }
    }

    /// Validates the remote backend client configuration.
    ///
    /// # Errors
    /// Returns [`RemoteClientError`] if URLs, socket paths, or timeouts are invalid.
    pub fn validate(&self) -> Result<(), RemoteClientError> {
        if let Some(ref sock_path) = self.unix_socket_path {
            crate::endpoint::validate_unix_socket_path(sock_path)
                .map_err(|e| RemoteClientError::InvalidUrl(e.to_string()))?;
            #[cfg(not(unix))]
            {
                return Err(RemoteClientError::InvalidUrl(format!(
                    "Unix domain socket client '{}' requires a Unix target",
                    sock_path.display()
                )));
            }
            #[cfg(unix)]
            {
                return Ok(());
            }
        }
        if let Some(unix_rest) = self.endpoint_url.strip_prefix(names::PREFIX_UNIX) {
            let path = std::path::Path::new(unix_rest);
            crate::endpoint::validate_unix_socket_path(path)
                .map_err(|e| RemoteClientError::InvalidUrl(e.to_string()))?;
            #[cfg(not(unix))]
            {
                return Err(RemoteClientError::InvalidUrl(format!(
                    "Unix domain socket URL '{}' requires a Unix target",
                    self.endpoint_url
                )));
            }
            #[cfg(unix)]
            {
                return Ok(());
            }
        }
        let trimmed = self.endpoint_url.trim();
        let Some((scheme, _rest)) = trimmed.split_once("://") else {
            return Err(RemoteClientError::InvalidUrl(self.endpoint_url.clone()));
        };
        let is_https = scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("wss");
        let is_http = scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("ws");
        if !is_https && !is_http {
            return Err(RemoteClientError::InvalidUrl(self.endpoint_url.clone()));
        }

        let Some(host) = extract_host_from_url(trimmed) else {
            return Err(RemoteClientError::InvalidUrl(self.endpoint_url.clone()));
        };
        let unbracketed = host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(host);
        match unbracketed.parse::<std::net::IpAddr>() {
            Ok(ip) => {
                let canonical = ip.to_canonical();
                let forbidden_ssrf_ip = match canonical {
                    std::net::IpAddr::V4(v4) => {
                        v4.is_unspecified()
                            || v4.is_link_local()
                            || v4.is_multicast()
                            || v4.is_broadcast()
                    }
                    std::net::IpAddr::V6(v6) => {
                        v6.is_unspecified()
                            || v6.is_unicast_link_local()
                            || v6.is_multicast()
                            || v6.segments() == [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254]
                    }
                };
                if forbidden_ssrf_ip {
                    return Err(RemoteClientError::InvalidUrl(format!(
                        "Refusing SSRF-sensitive link-local, unspecified, or multicast endpoint IP '{host}'"
                    )));
                }
            }
            Err(_not_ip) => {}
        }

        if is_https || is_loopback_host(host) || self.allow_insecure_transport {
            return Ok(());
        }

        Err(RemoteClientError::InsecureTransportRefused(
            MSG_INSECURE_TRANSPORT_REFUSED.to_owned(),
        ))
    }
}

/// Fluent builder for [`RemoteConfig`].
#[derive(Debug, Clone)]
pub struct RemoteConfigBuilder {
    endpoint_url: String,
    api_key: Option<String>,
    named_api_key: Option<crate::auth_keys::NamedApiKey>,
    unix_socket_path: Option<std::path::PathBuf>,
    model_name: String,
    allow_insecure_transport: bool,
    timeout: Option<Duration>,
    connect_timeout: Option<Duration>,
    upload_and_ttft_timeout: Option<Duration>,
    retry_policy: RetryPolicy,
    chat_template_style: Option<crate::backend::ChatTemplateStyle>,
    max_context_length: std::num::NonZeroU32,
}

impl RemoteConfigBuilder {
    /// Create a new builder with the target endpoint URL.
    #[must_use]
    pub fn new(endpoint_url: impl Into<String>) -> Self {
        let url = endpoint_url.into();
        let unix_socket_path = url
            .strip_prefix(names::PREFIX_UNIX)
            .map(std::path::PathBuf::from);
        Self {
            endpoint_url: url,
            api_key: None,
            named_api_key: None,
            unix_socket_path,
            model_name: String::new(),
            allow_insecure_transport: false,
            timeout: None,
            connect_timeout: None,
            upload_and_ttft_timeout: None,
            retry_policy: RetryPolicy::default(),
            chat_template_style: None,
            max_context_length: std::num::NonZeroU32::MIN
                .saturating_add(DEFAULT_REMOTE_AGENT_CONTEXT_TOKENS - 1),
        }
    }

    /// Set the optional Bearer API key.
    #[must_use]
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set the served model identifier.
    #[must_use]
    pub fn model_name(mut self, name: impl Into<String>) -> Self {
        self.model_name = name.into();
        self
    }

    /// Set the chat template style override.
    #[must_use]
    pub const fn chat_template_style(mut self, style: crate::backend::ChatTemplateStyle) -> Self {
        self.chat_template_style = Some(style);
        self
    }

    /// Set whether plaintext HTTP transport to non-loopback hosts is allowed.
    #[must_use]
    pub const fn allow_insecure_transport(mut self, allow: bool) -> Self {
        self.allow_insecure_transport = allow;
        self
    }

    /// Set the explicit per-request timeout override.
    #[must_use]
    pub const fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Set the TCP/TLS connection establishment timeout (`15 s` default).
    #[must_use]
    pub const fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = Some(timeout);
        self
    }

    /// Set the upload + prefill Time-To-First-Token timeout (`180 s` default).
    #[must_use]
    pub const fn upload_and_ttft_timeout(mut self, timeout: Duration) -> Self {
        self.upload_and_ttft_timeout = Some(timeout);
        self
    }

    /// Configure a custom [`RetryPolicy`] (`L104.A.1`).
    #[must_use]
    pub const fn retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Configure a strongly-typed [`crate::auth_keys::NamedApiKey`] for authenticating requests.
    #[must_use]
    pub fn named_api_key(mut self, key: crate::auth_keys::NamedApiKey) -> Self {
        self.api_key = Some(key.secret.clone());
        self.named_api_key = Some(key);
        self
    }

    /// Configure a local Unix Domain Socket filesystem path (`unix:///path/to/flm.sock`).
    #[must_use]
    pub fn unix_socket_path(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        let p = path.into();
        self.endpoint_url = format!("{}{}", names::PREFIX_UNIX, p.display());
        self.unix_socket_path = Some(p);
        self
    }

    /// Set the advertised context window length (tokens) reported in `BackendCaps::max_context_length`.
    #[must_use]
    pub const fn max_context_length(mut self, tokens: std::num::NonZeroU32) -> Self {
        self.max_context_length = tokens;
        self
    }

    /// Validates and builds the [`RemoteConfig`].
    ///
    /// # Errors
    /// Returns [`RemoteClientError`] if validation fails.
    pub fn build(self) -> Result<RemoteConfig, RemoteClientError> {
        let config = RemoteConfig {
            endpoint_url: self.endpoint_url,
            api_key: self.api_key,
            named_api_key: self.named_api_key,
            unix_socket_path: self.unix_socket_path,
            model_name: self.model_name,
            allow_insecure_transport: self.allow_insecure_transport,
            timeout: self.timeout,
            connect_timeout: self.connect_timeout,
            upload_and_ttft_timeout: self.upload_and_ttft_timeout,
            retry_policy: self.retry_policy,
            chat_template_style: self.chat_template_style,
            max_context_length: self.max_context_length,
        };
        config.validate()?;
        Ok(config)
    }
}
