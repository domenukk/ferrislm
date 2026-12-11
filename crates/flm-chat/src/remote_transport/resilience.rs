//! Bounded decorrelated-jitter `RetryPolicy` and quota/error classification (`L104.A.1`, `L104.B.1`).
//!
//! Provides three-phase mobile timeouts, `RemoteQuotaSnapshot` header parsing, and `RemoteConnectionState`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::types::current_timestamp_millis;

/// Default TCP/TLS connection establishment timeout (`15,000 ms`).
pub const DEFAULT_CONNECT_TIMEOUT_MS: u64 = 15_000;

/// Default base retry delay (`250 ms`).
pub const DEFAULT_RETRY_BASE_DELAY_MS: u64 = 250;

/// Default maximum single retry sleep duration (`8,000 ms`).
pub const DEFAULT_RETRY_MAX_SINGLE_DELAY_MS: u64 = 8_000;

/// Default total wall-clock retry budget across all attempts (`240,000 ms`).
pub const DEFAULT_RETRY_MAX_DURATION_MS: u64 = 240_000;

/// Default maximum retry attempts (`6`).
pub const DEFAULT_RETRY_MAX_ATTEMPTS: u32 = 6;

/// Default post-header per-chunk SSE idle watchdog timeout (`40,000 ms` — safely inside
/// `flm-serve`'s `90s` grace window while tolerating `15s` keepalives with 2x packet loss).
pub const DEFAULT_STREAM_CHUNK_IDLE_TIMEOUT_MS: u64 = 40_000;

/// Minimum pre-header upload + deep-thinking TTFT timeout (`180,000 ms`).
pub const DEFAULT_BASE_UPLOAD_AND_TTFT_TIMEOUT_MS: u64 = 180_000;

/// Deep-thinking TTFT allowance (`120,000 ms`) added to payload upload budget (`body_bytes / 8`).
pub const UPLOAD_TTFT_DEEP_THINKING_ALLOWANCE_MS: u64 = 120_000;

/// Maximum `Retry-After` (`8,000 ms`) tolerated before `FallbackToLocalOnQuotaOrOffline`
/// immediately routes to the on-device local backend instead of sleeping.
pub const FAST_LOCAL_FAILOVER_MAX_RETRY_AFTER_MS: u64 = 8_000;

/// TTFT threshold (`5,000 ms`) above which [`RemoteConnectionState::DegradedMobileLink`] is emitted.
pub const DEGRADED_MOBILE_TTFT_THRESHOLD_MS: u64 = 5_000;

/// Computes the pre-header upload + TTFT timeout (`max(180_000, body_bytes / 8 + 120_000)` ms)
/// so large multimodal payloads over slow cellular uplinks complete without premature self-abort.
#[must_use]
pub const fn compute_upload_and_ttft_timeout_ms(body_bytes: usize) -> u64 {
    flm_agent::sdk::remote_backend::compute_upload_and_ttft_timeout_ms(body_bytes)
}

/// Header name for standard HTTP `Retry-After`.
pub const HEADER_RETRY_AFTER: &str = "retry-after";

/// Header name for millisecond `retry-after-ms`.
pub const HEADER_RETRY_AFTER_MS: &str = "retry-after-ms";

/// Header name for `x-ratelimit-limit-requests`.
pub const HEADER_RATELIMIT_LIMIT_REQUESTS: &str = "x-ratelimit-limit-requests";

/// Header name for `x-ratelimit-remaining-requests`.
pub const HEADER_RATELIMIT_REMAINING_REQUESTS: &str = "x-ratelimit-remaining-requests";

/// Header name for `x-ratelimit-reset-requests`.
pub const HEADER_RATELIMIT_RESET_REQUESTS: &str = "x-ratelimit-reset-requests";

/// Header name for `x-ratelimit-limit-tokens`.
pub const HEADER_RATELIMIT_LIMIT_TOKENS: &str = "x-ratelimit-limit-tokens";

/// Header name for `x-ratelimit-remaining-tokens`.
pub const HEADER_RATELIMIT_REMAINING_TOKENS: &str = "x-ratelimit-remaining-tokens";

/// Header name for `x-ratelimit-reset-tokens`.
pub const HEADER_RATELIMIT_RESET_TOKENS: &str = "x-ratelimit-reset-tokens";

/// Header name for `x-flm-quota-used-tokens`.
pub const HEADER_FLM_QUOTA_USED_TOKENS: &str = "x-flm-quota-used-tokens";

/// Header name for `x-flm-quota-remaining-tokens`.
pub const HEADER_FLM_QUOTA_REMAINING_TOKENS: &str = "x-flm-quota-remaining-tokens";

/// Internal marker prefix used to serialize response headers and status inside `ChatError::BackendError`.
pub const RESPONSE_DIAGNOSTIC_HEADER_MARKER: &str = "\n[flm_response_headers_json]=";

fn parse_u64_opt(s: &str) -> Option<u64> {
    let Ok(parsed) = s.trim().parse::<u64>() else {
        return None;
    };
    Some(parsed)
}

fn parse_u32_opt(s: &str) -> Option<u32> {
    let Ok(parsed) = s.trim().parse::<u32>() else {
        return None;
    };
    Some(parsed)
}

fn parse_i64_opt(s: &str) -> Option<i64> {
    let Ok(parsed) = s.trim().parse::<i64>() else {
        return None;
    };
    Some(parsed)
}

fn parse_scaled_decimal_u64(s: &str, scale: u64, round_up: bool) -> Option<u64> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return None;
    }
    let Some((int_part, frac_part)) = trimmed.split_once('.') else {
        let whole = parse_u64_opt(trimmed)?;
        return Some(whole.saturating_mul(scale));
    };
    if frac_part.contains('.') || !frac_part.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let whole = if int_part.is_empty() {
        0
    } else {
        parse_u64_opt(int_part)?
    };
    let frac_prefix: String = frac_part.chars().take(9).collect();
    if frac_prefix.is_empty() {
        return Some(whole.saturating_mul(scale));
    }
    let frac_val = parse_u64_opt(&frac_prefix)?;
    let Ok(exp) = u32::try_from(frac_prefix.len()) else {
        return None;
    };
    let denom = u128::from(10_u64.pow(exp).max(1));
    let num = u128::from(frac_val).saturating_mul(u128::from(scale));
    let scaled_frac_128 = if round_up {
        num.saturating_add(denom.saturating_sub(1))
            .div_euclid(denom)
    } else {
        num.saturating_add(denom.div_euclid(2)).div_euclid(denom)
    };
    let Ok(scaled_frac) = u64::try_from(scaled_frac_128) else {
        return None;
    };
    Some(whole.saturating_mul(scale).saturating_add(scaled_frac))
}

/// Bounded decorrelated-jitter exponential backoff and SSE watchdog configuration (`L104.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// Initial backoff delay in milliseconds (`250 ms`).
    pub base_delay_ms: u64,
    /// Cap on any single backoff sleep (`8,000 ms`).
    pub max_single_delay_ms: u64,
    /// Hard wall-clock deadline across all attempts (`240,000 ms`).
    pub max_retry_duration_ms: u64,
    /// Maximum number of retry attempts (`6`).
    pub max_attempts: u32,
    /// Maximum post-header silence allowed between consecutive SSE chunks (`40,000 ms`).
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

    /// Computes the remaining wall-clock retry budget in milliseconds (`max_retry_duration_ms - elapsed_ms`).
    #[must_use]
    pub const fn remaining_deadline_ms(&self, elapsed_ms: u64) -> u64 {
        self.max_retry_duration_ms.saturating_sub(elapsed_ms)
    }

    /// Computes decorrelated jitter backoff:
    /// `dt_k = min(dt_cap, Uniform(dt_base, 3 * dt_{k-1}), T_deadline - t_elapsed)`,
    /// applying `+0..=15%` positive jitter on explicit `Retry-After` delays to prevent thundering herds.
    ///
    /// Returns `None` if `attempt >= max_attempts` or `elapsed_ms >= max_retry_duration_ms`.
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
            let max_positive_jitter = ra.saturating_mul(15).div_euclid(100);
            let ra_with_jitter = if max_positive_jitter > 0 {
                let offset = splitmix64(seed ^ 0xA5A5_5A5A_F0F0_0F0F ^ u64::from(attempt))
                    % max_positive_jitter.saturating_add(1);
                ra.saturating_add(offset)
            } else {
                ra
            };
            delay = delay.max(ra_with_jitter);
        }
        Some(delay.min(remaining_ms))
    }
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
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

impl RemoteQuotaSnapshot {
    /// Parses a [`RemoteQuotaSnapshot`] from a header map using the current wall-clock time.
    #[must_use]
    pub fn from_headers<S: std::hash::BuildHasher>(headers: &HashMap<String, String, S>) -> Self {
        let now_ms = match u64::try_from(current_timestamp_millis()) {
            Ok(ms) => ms,
            Err(overflow) => {
                tracing::warn!(error = %overflow, "timestamp overflowed u64; clamping to u64::MAX");
                u64::MAX
            }
        };
        Self::from_header_pairs(
            headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
            now_ms,
        )
    }

    /// Parses a [`RemoteQuotaSnapshot`] from an arbitrary `(name, value)` header iterator and reference epoch time.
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
                HEADER_RETRY_AFTER_MS => {
                    retry_after_ms_explicit =
                        parse_u64_opt(val).or_else(|| parse_scaled_decimal_u64(val, 1, true));
                }
                HEADER_RETRY_AFTER => {
                    retry_after_standard = parse_retry_after_value(val, now_epoch_ms);
                }
                HEADER_RATELIMIT_LIMIT_REQUESTS => {
                    snap.ratelimit_limit_requests = parse_u64_opt(val);
                }
                HEADER_RATELIMIT_REMAINING_REQUESTS => {
                    snap.ratelimit_remaining_requests = parse_u64_opt(val);
                }
                HEADER_RATELIMIT_RESET_REQUESTS => {
                    snap.ratelimit_reset_requests_ms = parse_ratelimit_duration_ms(val);
                }
                HEADER_RATELIMIT_LIMIT_TOKENS => {
                    snap.ratelimit_limit_tokens = parse_u64_opt(val);
                }
                HEADER_RATELIMIT_REMAINING_TOKENS => {
                    snap.ratelimit_remaining_tokens = parse_u64_opt(val);
                }
                HEADER_RATELIMIT_RESET_TOKENS => {
                    snap.ratelimit_reset_tokens_ms = parse_ratelimit_duration_ms(val);
                }
                HEADER_FLM_QUOTA_USED_TOKENS => {
                    snap.flm_quota_used_tokens = parse_u64_opt(val);
                }
                HEADER_FLM_QUOTA_REMAINING_TOKENS => {
                    snap.flm_quota_remaining_tokens = parse_u64_opt(val);
                }
                _ => {}
            }
        }

        snap.retry_after_ms = retry_after_ms_explicit.or(retry_after_standard);
        snap
    }

    /// Returns `true` if any quota or rate-limit header was populated.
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

/// Parses an HTTP `Retry-After` header value (either delta-seconds or RFC 9110 HTTP-date) into milliseconds.
#[must_use]
pub fn parse_retry_after_value(raw: &str, now_epoch_ms: u64) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(secs) = parse_u64_opt(trimmed) {
        return Some(secs.saturating_mul(1_000));
    }
    if let Some(ms) = parse_scaled_decimal_u64(trimmed, 1_000, true) {
        return Some(ms);
    }
    let target_epoch_ms = parse_http_date_to_epoch_ms(trimmed)?;
    Some(target_epoch_ms.saturating_sub(now_epoch_ms))
}

/// Parses an RFC 9110 IMF-fixdate (`"Wed, 21 Oct 2015 07:28:00 GMT"`) into Unix epoch milliseconds.
#[must_use]
pub fn parse_http_date_to_epoch_ms(date_str: &str) -> Option<u64> {
    let after_comma = date_str
        .split_once(',')
        .map_or(date_str, |(_, rest)| rest)
        .trim();
    let parts: Vec<&str> = after_comma.split_whitespace().collect();
    if parts.len() < 4 {
        return None;
    }
    let day: u32 = parse_u32_opt(parts.first()?)?;
    let month: u32 = match *parts.get(1)? {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = parse_i64_opt(parts.get(2)?)?;
    let time_parts: Vec<&str> = parts.get(3)?.split(':').collect();
    if time_parts.len() != 3 {
        return None;
    }
    let hour: u64 = parse_u64_opt(time_parts.first()?)?;
    let minute: u64 = parse_u64_opt(time_parts.get(1)?)?;
    let second: u64 = parse_u64_opt(time_parts.get(2)?)?;
    if day == 0 || day > 31 || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let days = days_from_civil(year, month, day)?;
    let total_secs = days
        .saturating_mul(86_400)
        .saturating_add(hour.saturating_mul(3_600))
        .saturating_add(minute.saturating_mul(60))
        .saturating_add(second);
    Some(total_secs.saturating_mul(1_000))
}

fn days_from_civil(year: i64, month: u32, day: u32) -> Option<u64> {
    let m = i64::from(month);
    let d = i64::from(day);
    let y = if m <= 2 { year.saturating_sub(1) } else { year };
    let era = (if y >= 0 { y } else { y.saturating_sub(399) }).div_euclid(400);
    let yoe = y.saturating_sub(era.saturating_mul(400));
    let mp = if m > 2 {
        m.saturating_sub(3)
    } else {
        m.saturating_add(9)
    };
    let doy = mp
        .saturating_mul(153)
        .saturating_add(2)
        .div_euclid(5)
        .saturating_add(d)
        .saturating_sub(1);
    let doe = yoe
        .saturating_mul(365)
        .saturating_add(yoe.div_euclid(4))
        .saturating_sub(yoe.div_euclid(100))
        .saturating_add(doy);
    let days_since_epoch = era
        .saturating_mul(146_097)
        .saturating_add(doe)
        .saturating_sub(719_468);
    let Ok(days_u64) = u64::try_from(days_since_epoch) else {
        return None;
    };
    Some(days_u64)
}

/// Parses an `x-ratelimit-reset-*` header value (`"150ms"`, `"2s"`, `"1m30s"`, `"6m0s"`, or plain seconds) into milliseconds.
#[must_use]
pub fn parse_ratelimit_duration_ms(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(ms_str) = s.strip_suffix("ms")
        && let Some(v) = parse_scaled_decimal_u64(ms_str, 1, true)
    {
        return Some(v);
    }
    if let Some(secs) = parse_u64_opt(s) {
        return Some(secs.saturating_mul(1_000));
    }
    if let Some(ms) = parse_scaled_decimal_u64(s, 1_000, true) {
        return Some(ms);
    }

    let mut total_ms: u64 = 0;
    let mut num_buf = String::new();
    let mut chars = s.chars().peekable();
    let mut parsed_any = false;
    while let Some(ch) = chars.next() {
        if ch.is_ascii_digit() || ch == '.' {
            num_buf.push(ch);
        } else if ch == 'h' {
            let v = parse_scaled_decimal_u64(&num_buf, 3_600_000, false)?;
            num_buf.clear();
            total_ms = total_ms.saturating_add(v);
            parsed_any = true;
        } else if ch == 'm' {
            if chars.peek() == Some(&'s') {
                chars.next()?;
                let v = parse_scaled_decimal_u64(&num_buf, 1, true)?;
                num_buf.clear();
                total_ms = total_ms.saturating_add(v);
                parsed_any = true;
            } else {
                let v = parse_scaled_decimal_u64(&num_buf, 60_000, false)?;
                num_buf.clear();
                total_ms = total_ms.saturating_add(v);
                parsed_any = true;
            }
        } else if ch == 's' {
            let v = parse_scaled_decimal_u64(&num_buf, 1_000, false)?;
            num_buf.clear();
            total_ms = total_ms.saturating_add(v);
            parsed_any = true;
        }
    }
    if parsed_any { Some(total_ms) } else { None }
}

/// Classification of remote HTTP/SSE errors into retryable vs immediate hard-fail (`L104.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RemoteErrorClassification {
    /// Hard quota exhaustion (`HTTP 402`, `insufficient_quota`, `daily_token_budget_exceeded`,
    /// `total_token_budget_exceeded`, or `Retry-After > RemainingDeadline`). Fails in `0` retries.
    QuotaExhausted {
        /// HTTP status code, if present.
        status: Option<u16>,
        /// Diagnostic failure reason.
        reason: String,
        /// Parsed quota snapshot from response headers.
        snapshot: RemoteQuotaSnapshot,
    },
    /// Short-horizon rate limit (`HTTP 429` with `rate_limit_exceeded` / `token_rpm_exceeded` / `token_tpm_exceeded`
    /// and `Retry-After <= RemainingDeadline`). Retryable after sleeping `max(Retry-After, backoff)`.
    ShortHorizonRateLimit {
        /// HTTP status code (`429`).
        status: u16,
        /// Optional `Retry-After` duration in milliseconds.
        retry_after_ms: Option<u64>,
        /// Diagnostic message.
        reason: String,
        /// Parsed quota snapshot from response headers.
        snapshot: RemoteQuotaSnapshot,
    },
    /// Transient upstream gateway, overload (`529`), socket drop (`500`, `502`, `503`, `504`), or `40s` idle timeout.
    TransientRetryable {
        /// HTTP status code, if any.
        status: Option<u16>,
        /// Optional `Retry-After` duration in milliseconds.
        retry_after_ms: Option<u64>,
        /// Diagnostic message.
        reason: String,
        /// Parsed quota snapshot from response headers.
        snapshot: RemoteQuotaSnapshot,
    },
    /// Permanent client/auth/TLS/evicted-slot error (`400`, `401`, `403`, `404`, `410`, `422`, `InvalidArgument`, TLS cert failure).
    NonRetryable {
        /// HTTP status code, if any.
        status: Option<u16>,
        /// Diagnostic message.
        reason: String,
        /// Parsed quota snapshot from response headers.
        snapshot: RemoteQuotaSnapshot,
    },
}

impl RemoteErrorClassification {
    /// Returns `true` if this error is `QuotaExhausted` (`0` retries).
    #[must_use]
    pub const fn is_quota_exhausted(&self) -> bool {
        matches!(self, Self::QuotaExhausted { .. })
    }

    /// Returns `true` if this error is retryable under [`RetryPolicy`].
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::ShortHorizonRateLimit { .. } | Self::TransientRetryable { .. }
        )
    }

    /// Returns the extracted [`RemoteQuotaSnapshot`].
    #[must_use]
    pub const fn quota_snapshot(&self) -> &RemoteQuotaSnapshot {
        match self {
            Self::QuotaExhausted { snapshot, .. }
            | Self::ShortHorizonRateLimit { snapshot, .. }
            | Self::TransientRetryable { snapshot, .. }
            | Self::NonRetryable { snapshot, .. } => snapshot,
        }
    }
}

/// Encodes response headers as a diagnostic suffix for transport errors so callers can extract [`RemoteQuotaSnapshot`].
#[must_use]
pub fn attach_response_headers_diagnostic<S: std::hash::BuildHasher>(
    message: &str,
    headers: &HashMap<String, String, S>,
) -> String {
    if headers.is_empty() {
        return message.to_owned();
    }
    match serde_json::to_string(headers) {
        Ok(json_str) => format!("{message}{RESPONSE_DIAGNOSTIC_HEADER_MARKER}{json_str}"),
        Err(err) => {
            tracing::debug!(error = %err, "failed serializing diagnostic headers");
            message.to_owned()
        }
    }
}

/// Extracts embedded response headers and clean message text from an error string.
#[must_use]
pub fn extract_response_headers_diagnostic(raw: &str) -> (&str, HashMap<String, String>) {
    if let Some((head, tail)) = raw.split_once(RESPONSE_DIAGNOSTIC_HEADER_MARKER)
        && let Ok(map) = serde_json::from_str::<HashMap<String, String>>(tail.trim())
    {
        return (head, map);
    }
    (raw, HashMap::new())
}

/// Extracts an `HTTP <status>` code from a diagnostic string if present.
#[must_use]
pub fn extract_http_status_from_text(text: &str) -> Option<u16> {
    if let Some(rest) = text.strip_prefix("HTTP ") {
        let code_str: String = rest.chars().take_while(char::is_ascii_digit).collect();
        match code_str.parse::<u16>() {
            Ok(code) => return Some(code),
            Err(err) => tracing::trace!(code_str, error = %err, "status token was not u16"),
        }
    }
    if let Some(idx) = text.find("HTTP ") {
        let rest = &text[idx + 5..];
        let code_str: String = rest.chars().take_while(char::is_ascii_digit).collect();
        match code_str.parse::<u16>() {
            Ok(code) => return Some(code),
            Err(err) => tracing::trace!(code_str, error = %err, "status token was not u16"),
        }
    }
    None
}

fn is_permanent_client_or_tls_error_text(lower: &str) -> bool {
    lower.starts_with("invalid argument:")
        || lower.contains("invalid transport url")
        || lower.contains("refusing to transmit api credentials")
        || lower.contains("refusing cross-origin redirect")
        || lower.contains("refusing https-to-http redirect")
        || lower.contains("exceeded maximum allowed http redirects")
        || lower.contains("invalid peer certificate")
        || lower.contains("unknownissuer")
        || lower.contains("unknown issuer")
        || lower.contains("certificaterror")
        || lower.contains("certificate verify failed")
        || lower.contains("certificateexpired")
        || lower.contains("certificatenotvalidforname")
        || lower.contains("unrecognized name")
}

/// Classifies an HTTP status code, error body, and [`RemoteQuotaSnapshot`] against `remaining_deadline_ms` (`L104.A.1`).
#[must_use]
pub fn classify_remote_error(
    status: Option<u16>,
    error_text: &str,
    explicit_snapshot: Option<&RemoteQuotaSnapshot>,
    remaining_deadline_ms: u64,
) -> RemoteErrorClassification {
    let (clean_text, embedded_headers) = extract_response_headers_diagnostic(error_text);
    let snapshot = match explicit_snapshot {
        Some(s) if s.is_populated() => s.clone(),
        _ if !embedded_headers.is_empty() => RemoteQuotaSnapshot::from_headers(&embedded_headers),
        Some(s) => s.clone(),
        None => RemoteQuotaSnapshot::default(),
    };
    let effective_status = status.or_else(|| extract_http_status_from_text(clean_text));
    let lower = clean_text.to_ascii_lowercase();

    if effective_status == Some(410) || is_permanent_client_or_tls_error_text(&lower) {
        return RemoteErrorClassification::NonRetryable {
            status: effective_status,
            reason: clean_text.to_owned(),
            snapshot,
        };
    }

    let is_hard_quota_body = effective_status == Some(402)
        || lower.contains("insufficient_quota")
        || lower.contains("daily_token_budget_exceeded")
        || lower.contains("total_token_budget_exceeded")
        || lower.contains("billing_hard_limit_reached")
        || lower.contains("credit_balance_too_low")
        || lower.contains("quota_exhausted");

    if is_hard_quota_body {
        return RemoteErrorClassification::QuotaExhausted {
            status: effective_status,
            reason: format!("QuotaExhausted: {clean_text}"),
            snapshot,
        };
    }

    if let Some(ra_ms) = snapshot.retry_after_ms
        && ra_ms > remaining_deadline_ms
    {
        return RemoteErrorClassification::QuotaExhausted {
            status: effective_status,
            reason: format!(
                "QuotaExhausted: Retry-After ({ra_ms} ms) exceeds remaining deadline ({remaining_deadline_ms} ms): {clean_text}"
            ),
            snapshot,
        };
    }

    if effective_status == Some(429)
        || lower.contains("rate_limit_exceeded")
        || lower.contains("token_rpm_exceeded")
        || lower.contains("token_tpm_exceeded")
    {
        return RemoteErrorClassification::ShortHorizonRateLimit {
            status: effective_status.unwrap_or(429),
            retry_after_ms: snapshot.retry_after_ms,
            reason: clean_text.to_owned(),
            snapshot,
        };
    }

    if matches!(
        effective_status,
        Some(408 | 500 | 502 | 503 | 504 | 520 | 522 | 524 | 529)
    ) || effective_status.is_none()
    {
        return RemoteErrorClassification::TransientRetryable {
            status: effective_status,
            retry_after_ms: snapshot.retry_after_ms,
            reason: clean_text.to_owned(),
            snapshot,
        };
    }

    RemoteErrorClassification::NonRetryable {
        status: effective_status,
        reason: clean_text.to_owned(),
        snapshot,
    }
}

/// Live connection lifecycle state emitted by [`super::RemoteHttpBackend`] and [`crate::backend::BackendRouter`]
/// (`L104.A.2`, `L104.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum RemoteConnectionState {
    /// Healthy connection receiving SSE tokens.
    #[default]
    Connected,
    /// Establishing initial HTTP/SSE connection.
    Connecting,
    /// Reconnecting after a transient drop, gateway error, or `40s` SSE stall watchdog.
    Reconnecting {
        /// Current retry attempt (`1..=max_attempts`).
        attempt: u32,
        /// Configured maximum retry attempts.
        max_attempts: u32,
        /// Planned sleep duration before next attempt in milliseconds.
        next_retry_in_ms: u64,
        /// Total wall-clock time elapsed in the retry loop in milliseconds.
        elapsed_ms: u64,
        /// Configured hard retry deadline in milliseconds.
        max_retry_duration_ms: u64,
    },
    /// Waiting out a short-horizon `HTTP 429` rate limit (`Retry-After <= RemainingDeadline`).
    RateLimited {
        /// Parsed `Retry-After` delay in milliseconds.
        retry_after_ms: Option<u64>,
        /// Current retry attempt.
        attempt: u32,
    },
    /// Hard quota or billing limit reached (`0` retries).
    QuotaExhausted {
        /// Diagnostic quota failure reason.
        reason: String,
    },
    /// Degraded mobile connection (e.g. TTFT > `5,000 ms` or mid-stream reconnect).
    DegradedMobileLink {
        /// Diagnostic link degradation description (including `rtt_ms=<ms>`).
        reason: String,
    },
    /// Automatically fell back to the on-device local backend (`L104.A.2`).
    FellBackToLocal {
        /// Reason the primary remote backend triggered local failover.
        reason: String,
    },
    /// Remote endpoint unreachable after exhausting retry deadline or attempts.
    Offline {
        /// Diagnostic offline failure reason.
        reason: String,
    },
}

impl RemoteConnectionState {
    /// Constructs a [`Self::DegradedMobileLink`] state carrying measured `rtt_ms` in its diagnostic reason.
    #[must_use]
    pub fn degraded_mobile_link(rtt_ms: u64) -> Self {
        Self::DegradedMobileLink {
            reason: format!("degraded mobile link (rtt_ms={rtt_ms})"),
        }
    }

    /// Returns `true` if the state is [`Self::Connected`].
    #[must_use]
    pub const fn is_connected(&self) -> bool {
        matches!(self, Self::Connected)
    }

    /// Returns `true` if the state is [`Self::Reconnecting`].
    #[must_use]
    pub const fn is_reconnecting(&self) -> bool {
        matches!(self, Self::Reconnecting { .. })
    }

    /// Returns `true` if the state is [`Self::QuotaExhausted`].
    #[must_use]
    pub const fn is_quota_exhausted(&self) -> bool {
        matches!(self, Self::QuotaExhausted { .. })
    }

    /// Returns `true` if the state is [`Self::DegradedMobileLink`].
    #[must_use]
    pub const fn is_degraded_mobile_link(&self) -> bool {
        matches!(self, Self::DegradedMobileLink { .. })
    }

    /// Extracts the measured `rtt_ms` recorded on a [`Self::DegradedMobileLink`] state, if present.
    #[must_use]
    pub fn degraded_rtt_ms(&self) -> Option<u64> {
        let Self::DegradedMobileLink { reason } = self else {
            return None;
        };
        let after = reason.split_once("rtt_ms=")?.1;
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        parse_u64_opt(&digits)
    }

    /// Returns `true` if the state is [`Self::FellBackToLocal`].
    #[must_use]
    pub const fn is_fell_back_to_local(&self) -> bool {
        matches!(self, Self::FellBackToLocal { .. })
    }

    /// Returns `true` if the state is [`Self::Offline`].
    #[must_use]
    pub const fn is_offline(&self) -> bool {
        matches!(self, Self::Offline { .. })
    }
}
