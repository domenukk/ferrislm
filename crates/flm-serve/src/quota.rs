#![forbid(unsafe_code)]
//! Per-token rate limiting, concurrency leases, and rolling/cumulative token budget tracking (`[[server.tokens]]`).
//!
//! Enforces per-client `TokenQuotaPolicy` (`rpm`, `tpm`, `daily_token_budget`, `total_token_budget`,
//! `max_tokens_per_request`, `max_concurrent_requests`, `allowed_models`, and `allow_mcp`).

use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::{
    auth_keys::{ApiKeyRing, NamedApiKey, TokenQuotaPolicy},
    error::ApiError,
};

const WINDOW_MINUTE: Duration = Duration::from_mins(1);
const WINDOW_DAY: Duration = Duration::from_hours(24);

/// Maximum completion tokens reserved upfront at admission before generation begins (`L104.C.1`).
pub const MAX_UPFRONT_COMPLETION_RESERVE: usize = 256;

/// Standard HTTP rate-limit header for maximum requests per window.
pub const HEADER_RATELIMIT_LIMIT_REQUESTS: &str = "x-ratelimit-limit-requests";
/// Standard HTTP rate-limit header for remaining requests in window.
pub const HEADER_RATELIMIT_REMAINING_REQUESTS: &str = "x-ratelimit-remaining-requests";
/// Standard HTTP rate-limit header for request window reset duration.
pub const HEADER_RATELIMIT_RESET_REQUESTS: &str = "x-ratelimit-reset-requests";
/// Standard HTTP rate-limit header for maximum tokens per window/budget.
pub const HEADER_RATELIMIT_LIMIT_TOKENS: &str = "x-ratelimit-limit-tokens";
/// Standard HTTP rate-limit header for remaining tokens in window/budget.
pub const HEADER_RATELIMIT_REMAINING_TOKENS: &str = "x-ratelimit-remaining-tokens";
/// Standard HTTP rate-limit header for token window reset duration.
pub const HEADER_RATELIMIT_RESET_TOKENS: &str = "x-ratelimit-reset-tokens";
/// `FerrisLM` quota header reporting cumulative/window used tokens.
pub const HEADER_FLM_QUOTA_USED_TOKENS: &str = "x-flm-quota-used-tokens";
/// `FerrisLM` quota header reporting maximum configured token budget.
pub const HEADER_FLM_QUOTA_LIMIT_TOKENS: &str = "x-flm-quota-limit-tokens";
/// `FerrisLM` quota header reporting remaining token budget.
pub const HEADER_FLM_QUOTA_REMAINING_TOKENS: &str = "x-flm-quota-remaining-tokens";
/// Standard HTTP `Retry-After` header (delta-seconds).
pub const HEADER_RETRY_AFTER: &str = "retry-after";
/// Millisecond-precision retry delay header (`retry-after-ms`).
pub const HEADER_RETRY_AFTER_MS: &str = "retry-after-ms";

/// Compute the upfront token budget reservation (`prompt_tokens + min(max_tokens, 256)`) (`L104.C.1`).
#[must_use]
pub const fn compute_upfront_reserved_tokens(prompt_tokens: usize, max_tokens: usize) -> u64 {
    let capped_completion = if max_tokens < MAX_UPFRONT_COMPLETION_RESERVE {
        max_tokens
    } else {
        MAX_UPFRONT_COMPLETION_RESERVE
    };
    (prompt_tokens as u64).saturating_add(capped_completion as u64)
}

/// Typed violation returned when a client token exceeds its configured [`TokenQuotaPolicy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuotaViolation {
    /// Client token is not permitted to invoke `/mcp` endpoints.
    McpForbidden {
        /// Logical client name.
        client_name: String,
    },
    /// Client token is not permitted to query the requested model.
    ModelForbidden {
        /// Logical client name.
        client_name: String,
        /// Requested model identifier.
        model: String,
    },
    /// Client token exceeded its `max_concurrent_requests` cap.
    ConcurrencyExceeded {
        /// Logical client name.
        client_name: String,
        /// Configured concurrency limit.
        limit: usize,
    },
    /// Client token exceeded its per-minute request cap (`rpm`).
    RpmExceeded {
        /// Logical client name.
        client_name: String,
        /// Configured RPM limit.
        limit: u32,
        /// Suggested retry delay in seconds.
        retry_after_secs: u64,
    },
    /// Client token exceeded its per-minute token cap (`tpm`).
    TpmExceeded {
        /// Logical client name.
        client_name: String,
        /// Tokens consumed in the last 60s.
        used: u64,
        /// Configured TPM limit.
        limit: u64,
        /// Suggested retry delay in seconds.
        retry_after_secs: u64,
    },
    /// Client token exhausted its rolling 24-hour token budget (`daily_token_budget`).
    DailyBudgetExceeded {
        /// Logical client name.
        client_name: String,
        /// Tokens consumed in the last 24h.
        used: u64,
        /// Configured 24h token budget.
        limit: u64,
        /// Suggested retry delay in seconds.
        retry_after_secs: u64,
    },
    /// Client token exhausted its cumulative lifetime token budget (`total_token_budget`).
    TotalBudgetExceeded {
        /// Logical client name.
        client_name: String,
        /// Cumulative tokens consumed.
        used: u64,
        /// Configured lifetime token budget.
        limit: u64,
    },
}

impl QuotaViolation {
    /// Return the suggested `Retry-After` delay in seconds for this violation, if applicable.
    #[must_use]
    pub const fn retry_after_secs(&self) -> Option<u64> {
        match self {
            Self::McpForbidden { .. } | Self::ModelForbidden { .. } => None,
            Self::ConcurrencyExceeded { .. } => Some(1),
            Self::RpmExceeded {
                retry_after_secs, ..
            }
            | Self::TpmExceeded {
                retry_after_secs, ..
            }
            | Self::DailyBudgetExceeded {
                retry_after_secs, ..
            } => Some(*retry_after_secs),
            Self::TotalBudgetExceeded { .. } => Some(3_600),
        }
    }

    /// Convert this [`QuotaViolation`] into a typed HTTP [`ApiError`].
    #[must_use]
    pub fn into_api_error(self) -> ApiError {
        match self {
            Self::McpForbidden { client_name } => ApiError::forbidden(format!(
                "Token '{client_name}' is not authorized to access /mcp endpoints (allow_mcp = false)"
            )),
            Self::ModelForbidden { client_name, model } => ApiError::forbidden(format!(
                "Token '{client_name}' is not permitted to use model '{model}'"
            )),
            Self::ConcurrencyExceeded { client_name, limit } => ApiError::rate_limited(
                format!("Token '{client_name}' exceeded max_concurrent_requests limit ({limit})"),
                Some("token_concurrency_exceeded".to_owned()),
                Some(1),
            ),
            Self::RpmExceeded {
                client_name,
                limit,
                retry_after_secs,
            } => ApiError::rate_limited(
                format!("Token '{client_name}' exceeded per-token RPM limit ({limit} req/min)"),
                Some("token_rpm_exceeded".to_owned()),
                Some(retry_after_secs),
            ),
            Self::TpmExceeded {
                client_name,
                used,
                limit,
                retry_after_secs,
            } => ApiError::rate_limited(
                format!(
                    "Token '{client_name}' exceeded per-token TPM limit ({used}/{limit} tokens/min)"
                ),
                Some("token_tpm_exceeded".to_owned()),
                Some(retry_after_secs),
            ),
            Self::DailyBudgetExceeded {
                client_name,
                used,
                limit,
                retry_after_secs,
            } => ApiError::rate_limited(
                format!(
                    "Token '{client_name}' exhausted its 24h daily_token_budget ({used}/{limit} tokens)"
                ),
                Some("daily_token_budget_exceeded".to_owned()),
                Some(retry_after_secs),
            ),
            Self::TotalBudgetExceeded {
                client_name,
                used,
                limit,
            } => ApiError::rate_limited(
                format!(
                    "Token '{client_name}' exhausted its cumulative total_token_budget ({used}/{limit} tokens)"
                ),
                Some("total_token_budget_exceeded".to_owned()),
                Some(3_600),
            ),
        }
    }
}

#[derive(Debug, Default)]
struct TokenUsageBucket {
    request_timestamps: VecDeque<Instant>,
    minute_token_events: VecDeque<(Instant, u64)>,
    daily_token_events: VecDeque<(Instant, u64)>,
    total_tokens_used: u64,
    reserved_tokens_in_flight: u64,
    total_requests: u64,
    active_requests: usize,
}

impl TokenUsageBucket {
    fn prune(&mut self, now: Instant) {
        while let Some(&front) = self.request_timestamps.front() {
            if now.duration_since(front) >= WINDOW_MINUTE {
                self.request_timestamps.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(ts, _)) = self.minute_token_events.front() {
            if now.duration_since(ts) >= WINDOW_MINUTE {
                self.minute_token_events.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(ts, _)) = self.daily_token_events.front() {
            if now.duration_since(ts) >= WINDOW_DAY {
                self.daily_token_events.pop_front();
            } else {
                break;
            }
        }
    }

    fn tokens_in_minute(&self) -> u64 {
        self.minute_token_events
            .iter()
            .fold(0u64, |acc, &(_, n)| acc.saturating_add(n))
    }

    fn tokens_in_day(&self) -> u64 {
        self.daily_token_events
            .iter()
            .fold(0u64, |acc, &(_, n)| acc.saturating_add(n))
    }

    fn tokens_in_minute_with_reserved(&self) -> u64 {
        self.tokens_in_minute()
            .saturating_add(self.reserved_tokens_in_flight)
    }

    fn tokens_in_day_with_reserved(&self) -> u64 {
        self.tokens_in_day()
            .saturating_add(self.reserved_tokens_in_flight)
    }

    const fn total_tokens_with_reserved(&self) -> u64 {
        self.total_tokens_used
            .saturating_add(self.reserved_tokens_in_flight)
    }
}

/// Live usage snapshot for a single named API token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenQuotaUsageDto {
    /// Requests admitted in the rolling 60-second window.
    pub requests_last_minute: u32,
    /// Tokens (`prompt + completion`) consumed in the rolling 60-second window.
    pub tokens_last_minute: u64,
    /// Tokens (`prompt + completion`) consumed in the rolling 24-hour window.
    pub tokens_last_24h: u64,
    /// Cumulative tokens (`prompt + completion`) consumed across the server lifetime.
    pub total_tokens_used: u64,
    /// Remaining tokens before hitting `daily_token_budget`, if configured.
    pub remaining_daily_tokens: Option<u64>,
    /// Remaining tokens before hitting `total_token_budget`, if configured.
    pub remaining_total_tokens: Option<u64>,
    /// Currently executing in-flight requests for this token.
    pub active_requests: usize,
    /// Total requests admitted for this token.
    pub total_requests: u64,
}

/// Per-token entry returned by `GET /v1/flm/quotas`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenQuotaEntryDto {
    /// Logical client/agent name (`"claude-code"`, `"cursor"`, `"zed"`).
    pub name: String,
    /// Non-secret SHA-256 fingerprint (`flm_fp_<12-hex>`).
    pub fingerprint: String,
    /// Configured rate-limit and token-budget policy.
    pub policy: TokenQuotaPolicy,
    /// Current measured token and request usage.
    pub usage: TokenQuotaUsageDto,
}

/// Response payload for `GET /v1/flm/quotas`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotasOverviewResponse {
    /// Number of configured named API tokens.
    pub configured_tokens: usize,
    /// Per-token quota policies and live usage snapshots.
    pub tokens: Vec<TokenQuotaEntryDto>,
}

/// RAII lease decrementing a token's `active_requests` counter when dropped.
#[derive(Debug)]
pub struct TokenConcurrencyLease {
    tracker: TokenQuotaTracker,
    fingerprint: String,
}

impl Drop for TokenConcurrencyLease {
    fn drop(&mut self) {
        self.tracker.release_concurrency(&self.fingerprint);
    }
}

/// RAII token budget reservation (`prompt_tokens + min(max_tokens, 256)`) acquired at request
/// admission and reconciled (`actual - reserved`) on explicit commit or [`Drop`] (`L104.C.1`).
#[derive(Debug)]
pub struct TokenBudgetReservation {
    tracker: TokenQuotaTracker,
    key: NamedApiKey,
    reserved_tokens: u64,
    actual_tokens: Option<u64>,
    reconciled: bool,
}

impl TokenBudgetReservation {
    /// Return the number of tokens reserved upfront at admission.
    #[must_use]
    pub const fn reserved_tokens(&self) -> u64 {
        self.reserved_tokens
    }

    /// Return the signed delta (`actual - reserved`) once actual consumption is known.
    #[must_use]
    pub fn reconciliation_delta(&self, actual_tokens: u64) -> i128 {
        i128::from(actual_tokens) - i128::from(self.reserved_tokens)
    }

    /// Reconcile the upfront reservation with the actual consumed token count (`prompt + completion`).
    #[must_use]
    pub fn commit_actual(&mut self, actual_tokens: u64) -> TokenQuotaUsageDto {
        self.actual_tokens = Some(actual_tokens);
        if self.reconciled {
            return self.tracker.usage_for_key(&self.key);
        }
        self.reconciled = true;
        self.tracker
            .reconcile_reservation(&self.key, self.reserved_tokens, actual_tokens)
    }
}

impl Drop for TokenBudgetReservation {
    fn drop(&mut self) {
        if !self.reconciled {
            self.reconciled = true;
            let actual = match self.actual_tokens.as_ref() {
                Some(&val) => val,
                None => 0,
            };
            let usage = self
                .tracker
                .reconcile_reservation(&self.key, self.reserved_tokens, actual);
            tracing::trace!(?usage, "reconciled dropped token budget reservation");
        }
    }
}

/// Populate standard `x-ratelimit-{limit,remaining,reset}-{requests,tokens}`, `Retry-After`,
fn insert_static_header(headers: &mut http::HeaderMap, name: &'static str, value_str: &str) {
    match http::HeaderValue::try_from(value_str) {
        Ok(v) => {
            headers.insert(http::HeaderName::from_static(name), v);
        }
        Err(err) => {
            tracing::debug!(error = %err, header = name, "invalid header value in insert_static_header");
        }
    }
}

/// Helper to populate `x-ratelimit-limit-*`, `x-ratelimit-remaining-*`, `x-ratelimit-reset-*`,
/// `retry-after-ms`, and `x-flm-quota-*` headers on an HTTP response (`L104.C.1`).
pub fn apply_quota_and_ratelimit_headers(
    headers: &mut http::HeaderMap,
    key: &NamedApiKey,
    usage: &TokenQuotaUsageDto,
    retry_after_secs: Option<u64>,
) {
    let existing_retry_secs = match headers.get(http::header::RETRY_AFTER) {
        Some(val) => match val.to_str() {
            Ok(s) => match s.trim().parse::<u64>() {
                Ok(secs) => Some(secs),
                Err(err) => {
                    tracing::debug!(error = %err, "Ignoring non-integer retry-after header value");
                    None
                }
            },
            Err(err) => {
                tracing::debug!(error = %err, "Ignoring non-ASCII retry-after header value");
                None
            }
        },
        None => None,
    };
    let effective_retry_secs = existing_retry_secs.or(retry_after_secs);
    let reset_str = effective_retry_secs.map_or_else(|| "60s".to_owned(), |s| format!("{s}s"));

    let req_limit = key.quota.rpm.unwrap_or(1_000);
    let req_remaining = req_limit.saturating_sub(usage.requests_last_minute);
    insert_static_header(
        headers,
        HEADER_RATELIMIT_LIMIT_REQUESTS,
        &req_limit.to_string(),
    );
    insert_static_header(
        headers,
        HEADER_RATELIMIT_REMAINING_REQUESTS,
        &req_remaining.to_string(),
    );
    insert_static_header(headers, HEADER_RATELIMIT_RESET_REQUESTS, &reset_str);

    let tok_limit = key
        .quota
        .tpm
        .or(key.quota.daily_token_budget)
        .or(key.quota.total_token_budget)
        .unwrap_or(1_000_000);
    let mut tok_remaining = tok_limit.saturating_sub(usage.tokens_last_minute);
    if let Some(rem_daily) = usage.remaining_daily_tokens {
        tok_remaining = tok_remaining.min(rem_daily);
    }
    if let Some(rem_total) = usage.remaining_total_tokens {
        tok_remaining = tok_remaining.min(rem_total);
    }

    let tok_limit_str = tok_limit.to_string();
    let tok_remaining_str = tok_remaining.to_string();
    insert_static_header(headers, HEADER_RATELIMIT_LIMIT_TOKENS, &tok_limit_str);
    insert_static_header(headers, HEADER_FLM_QUOTA_LIMIT_TOKENS, &tok_limit_str);
    insert_static_header(
        headers,
        HEADER_RATELIMIT_REMAINING_TOKENS,
        &tok_remaining_str,
    );
    insert_static_header(
        headers,
        HEADER_FLM_QUOTA_REMAINING_TOKENS,
        &tok_remaining_str,
    );
    insert_static_header(headers, HEADER_RATELIMIT_RESET_TOKENS, &reset_str);
    insert_static_header(
        headers,
        HEADER_FLM_QUOTA_USED_TOKENS,
        &usage.total_tokens_used.to_string(),
    );

    if let Some(retry_secs) = effective_retry_secs {
        let clamped_secs = retry_secs.max(1);
        if !headers.contains_key(http::header::RETRY_AFTER) {
            insert_static_header(headers, HEADER_RETRY_AFTER, &clamped_secs.to_string());
        }
        insert_static_header(
            headers,
            HEADER_RETRY_AFTER_MS,
            &clamped_secs.saturating_mul(1_000).to_string(),
        );
    }
}

/// Thread-safe per-token quota and rate-limit tracker.
#[derive(Debug, Clone, Default)]
pub struct TokenQuotaTracker {
    buckets: Arc<Mutex<HashMap<String, TokenUsageBucket>>>,
}

impl TokenQuotaTracker {
    /// Create a new empty [`TokenQuotaTracker`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserve `prompt_tokens + min(max_tokens, 256)` upfront at request admission (`L104.C.1`).
    ///
    /// # Errors
    /// Returns [`QuotaViolation`] if the upfront reservation would exceed `tpm`, `daily_token_budget`,
    /// or `total_token_budget`.
    pub fn reserve_budget(
        &self,
        key: &NamedApiKey,
        prompt_tokens: usize,
        max_tokens: usize,
    ) -> Result<TokenBudgetReservation, QuotaViolation> {
        let reserved = compute_upfront_reserved_tokens(prompt_tokens, max_tokens);
        let fp = key.fingerprint();
        let now = Instant::now();
        let mut guard = match self.buckets.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let bucket = guard.entry(fp).or_default();
        bucket.prune(now);

        if let Some(tpm_limit) = key.quota.tpm {
            let used_tpm = bucket.tokens_in_minute_with_reserved();
            if used_tpm >= tpm_limit || used_tpm.saturating_add(reserved) > tpm_limit {
                let retry_after = bucket.minute_token_events.front().map_or(1, |(oldest, _)| {
                    WINDOW_MINUTE
                        .saturating_sub(now.duration_since(*oldest))
                        .as_secs()
                        .max(1)
                });
                return Err(QuotaViolation::TpmExceeded {
                    client_name: key.name.clone(),
                    used: used_tpm,
                    limit: tpm_limit,
                    retry_after_secs: retry_after,
                });
            }
        }

        if let Some(daily_limit) = key.quota.daily_token_budget {
            let used_daily = bucket.tokens_in_day_with_reserved();
            if used_daily >= daily_limit || used_daily.saturating_add(reserved) > daily_limit {
                return Err(QuotaViolation::DailyBudgetExceeded {
                    client_name: key.name.clone(),
                    used: used_daily,
                    limit: daily_limit,
                    retry_after_secs: 60,
                });
            }
        }

        if let Some(total_limit) = key.quota.total_token_budget {
            let used_total = bucket.total_tokens_with_reserved();
            if used_total >= total_limit || used_total.saturating_add(reserved) > total_limit {
                return Err(QuotaViolation::TotalBudgetExceeded {
                    client_name: key.name.clone(),
                    used: used_total,
                    limit: total_limit,
                });
            }
        }

        bucket.reserved_tokens_in_flight =
            bucket.reserved_tokens_in_flight.saturating_add(reserved);
        drop(guard);

        Ok(TokenBudgetReservation {
            tracker: self.clone(),
            key: key.clone(),
            reserved_tokens: reserved,
            actual_tokens: None,
            reconciled: false,
        })
    }

    fn reconcile_reservation(
        &self,
        key: &NamedApiKey,
        reserved_tokens: u64,
        actual_tokens: u64,
    ) -> TokenQuotaUsageDto {
        let fp = key.fingerprint();
        let now = Instant::now();
        let mut guard = match self.buckets.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let bucket = guard.entry(fp).or_default();
        bucket.prune(now);
        bucket.reserved_tokens_in_flight = bucket
            .reserved_tokens_in_flight
            .saturating_sub(reserved_tokens);
        if actual_tokens > 0 {
            bucket.minute_token_events.push_back((now, actual_tokens));
            bucket.daily_token_events.push_back((now, actual_tokens));
            bucket.total_tokens_used = bucket.total_tokens_used.saturating_add(actual_tokens);
        }
        let dto = Self::build_usage_dto(key, bucket);
        drop(guard);
        dto
    }

    fn verify_token_rate_and_budget_limits(
        key: &NamedApiKey,
        bucket: &TokenUsageBucket,
        now: Instant,
    ) -> Result<(), QuotaViolation> {
        if let Some(max_conc) = key.quota.max_concurrent_requests
            && bucket.active_requests >= max_conc
        {
            return Err(QuotaViolation::ConcurrencyExceeded {
                client_name: key.name.clone(),
                limit: max_conc,
            });
        }

        if let Some(rpm_limit) = key.quota.rpm {
            let current_rpm = match u32::try_from(bucket.request_timestamps.len()) {
                Ok(v) => v,
                Err(overflow) => {
                    tracing::warn!(
                        ?overflow,
                        "request_timestamps.len() overflowed u32; clamping to u32::MAX"
                    );
                    u32::MAX
                }
            };
            if current_rpm >= rpm_limit {
                let retry_after = bucket.request_timestamps.front().map_or(1, |oldest| {
                    WINDOW_MINUTE
                        .saturating_sub(now.duration_since(*oldest))
                        .as_secs()
                        .max(1)
                });
                return Err(QuotaViolation::RpmExceeded {
                    client_name: key.name.clone(),
                    limit: rpm_limit,
                    retry_after_secs: retry_after,
                });
            }
        }

        if let Some(tpm_limit) = key.quota.tpm {
            let used_tpm = bucket.tokens_in_minute_with_reserved();
            if used_tpm >= tpm_limit {
                let retry_after = bucket.minute_token_events.front().map_or(1, |(oldest, _)| {
                    WINDOW_MINUTE
                        .saturating_sub(now.duration_since(*oldest))
                        .as_secs()
                        .max(1)
                });
                return Err(QuotaViolation::TpmExceeded {
                    client_name: key.name.clone(),
                    used: used_tpm,
                    limit: tpm_limit,
                    retry_after_secs: retry_after,
                });
            }
        }

        if let Some(daily_limit) = key.quota.daily_token_budget {
            let used_daily = bucket.tokens_in_day_with_reserved();
            if used_daily >= daily_limit {
                return Err(QuotaViolation::DailyBudgetExceeded {
                    client_name: key.name.clone(),
                    used: used_daily,
                    limit: daily_limit,
                    retry_after_secs: 60,
                });
            }
        }

        if let Some(total_limit) = key.quota.total_token_budget
            && bucket.total_tokens_with_reserved() >= total_limit
        {
            return Err(QuotaViolation::TotalBudgetExceeded {
                client_name: key.name.clone(),
                used: bucket.total_tokens_with_reserved(),
                limit: total_limit,
            });
        }
        Ok(())
    }

    /// Validate that `key` may execute a request, recording the admission and returning a [`TokenConcurrencyLease`].
    ///
    /// # Errors
    /// Returns [`QuotaViolation`] if any configured RPM, TPM, daily budget, lifetime budget, concurrency, or scope rule is violated.
    pub fn check_and_acquire(
        &self,
        key: &NamedApiKey,
        requested_model: Option<&str>,
        is_mcp_route: bool,
    ) -> Result<TokenConcurrencyLease, QuotaViolation> {
        if is_mcp_route && !key.quota.allow_mcp {
            return Err(QuotaViolation::McpForbidden {
                client_name: key.name.clone(),
            });
        }
        if let Some(model) = requested_model
            && !key.quota.allowed_models.is_empty()
            && !key
                .quota
                .allowed_models
                .iter()
                .any(|m| m.eq_ignore_ascii_case(model.trim()))
        {
            return Err(QuotaViolation::ModelForbidden {
                client_name: key.name.clone(),
                model: model.to_owned(),
            });
        }

        let fp = key.fingerprint();
        let now = Instant::now();
        let mut guard = match self.buckets.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let bucket = guard.entry(fp.clone()).or_default();
        bucket.prune(now);

        Self::verify_token_rate_and_budget_limits(key, bucket, now)?;

        bucket.request_timestamps.push_back(now);
        bucket.active_requests = bucket.active_requests.saturating_add(1);
        bucket.total_requests = bucket.total_requests.saturating_add(1);
        drop(guard);

        Ok(TokenConcurrencyLease {
            tracker: self.clone(),
            fingerprint: fp,
        })
    }

    fn release_concurrency(&self, fingerprint: &str) {
        let mut guard = match self.buckets.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    "quota buckets mutex poisoned in release_concurrency; recovering inner guard"
                );
                poisoned.into_inner()
            }
        };
        if let Some(bucket) = guard.get_mut(fingerprint) {
            bucket.active_requests = bucket.active_requests.saturating_sub(1);
        }
    }

    /// Record consumed tokens (`prompt_tokens + completion_tokens`) for `key` and return updated usage.
    #[must_use]
    pub fn record_tokens(&self, key: &NamedApiKey, tokens: u64) -> TokenQuotaUsageDto {
        let fp = key.fingerprint();
        let now = Instant::now();
        let mut guard = match self.buckets.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    "quota buckets mutex poisoned in record_tokens; recovering inner guard"
                );
                poisoned.into_inner()
            }
        };
        let bucket = guard.entry(fp).or_default();
        bucket.prune(now);
        if tokens > 0 {
            bucket.minute_token_events.push_back((now, tokens));
            bucket.daily_token_events.push_back((now, tokens));
            bucket.total_tokens_used = bucket.total_tokens_used.saturating_add(tokens);
        }
        let dto = Self::build_usage_dto(key, bucket);
        drop(guard);
        dto
    }

    /// Query the current [`TokenQuotaUsageDto`] for `key`.
    #[must_use]
    pub fn usage_for_key(&self, key: &NamedApiKey) -> TokenQuotaUsageDto {
        let fp = key.fingerprint();
        let now = Instant::now();
        let mut guard = match self.buckets.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(
                    "quota buckets mutex poisoned in usage_for_key; recovering inner guard"
                );
                poisoned.into_inner()
            }
        };
        let bucket = guard.entry(fp).or_default();
        bucket.prune(now);
        let dto = Self::build_usage_dto(key, bucket);
        drop(guard);
        dto
    }

    /// Build a complete [`QuotasOverviewResponse`] across all keys in `ring`.
    #[must_use]
    pub fn snapshot(&self, ring: &ApiKeyRing) -> QuotasOverviewResponse {
        let now = Instant::now();
        let mut guard = match self.buckets.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("quota buckets mutex poisoned in snapshot; recovering inner guard");
                poisoned.into_inner()
            }
        };
        let mut entries = Vec::with_capacity(ring.keys().len());
        for key in ring.keys() {
            let fp = key.fingerprint();
            let bucket = guard.entry(fp.clone()).or_default();
            bucket.prune(now);
            let usage = Self::build_usage_dto(key, bucket);
            entries.push(TokenQuotaEntryDto {
                name: key.name.clone(),
                fingerprint: fp,
                policy: key.quota.clone(),
                usage,
            });
        }
        drop(guard);
        QuotasOverviewResponse {
            configured_tokens: entries.len(),
            tokens: entries,
        }
    }

    fn build_usage_dto(key: &NamedApiKey, bucket: &TokenUsageBucket) -> TokenQuotaUsageDto {
        let tokens_last_minute = bucket.tokens_in_minute_with_reserved();
        let tokens_last_24h = bucket.tokens_in_day_with_reserved();
        let total_tokens_used = bucket.total_tokens_with_reserved();
        let remaining_daily_tokens = key
            .quota
            .daily_token_budget
            .map(|limit| limit.saturating_sub(tokens_last_24h));
        let remaining_total_tokens = key
            .quota
            .total_token_budget
            .map(|limit| limit.saturating_sub(total_tokens_used));
        TokenQuotaUsageDto {
            requests_last_minute: match u32::try_from(bucket.request_timestamps.len()) {
                Ok(v) => v,
                Err(overflow) => {
                    tracing::warn!(
                        ?overflow,
                        "request_timestamps.len() overflowed u32 in build_usage_dto; clamping to u32::MAX"
                    );
                    u32::MAX
                }
            },
            tokens_last_minute,
            tokens_last_24h,
            total_tokens_used,
            remaining_daily_tokens,
            remaining_total_tokens,
            active_requests: bucket.active_requests,
            total_requests: bucket.total_requests,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_per_token_quota_enforcement_rpm_tpm_and_budget() -> Result<(), String> {
        let key =
            NamedApiKey::parse("cursor:flm_sk_cursor_123:rpm=2;tpm=500;budget=1000;mcp=false")
                .map_err(|e| e.to_string())?;
        assert_eq!(key.name, "cursor");
        assert_eq!(key.quota.rpm, Some(2));
        assert_eq!(key.quota.tpm, Some(500));
        assert_eq!(key.quota.total_token_budget, Some(1000));
        assert!(!key.quota.allow_mcp);

        let tracker = TokenQuotaTracker::new();

        // MCP route blocked when allow_mcp = false
        let mcp_res = tracker.check_and_acquire(&key, None, true);
        assert!(matches!(mcp_res, Err(QuotaViolation::McpForbidden { .. })));

        // 2 requests succeed within RPM=2
        let lease1 = tracker
            .check_and_acquire(&key, Some("edge0-8b"), false)
            .map_err(|e| format!("{e:?}"))?;
        drop(lease1);
        let usage = tracker.record_tokens(&key, 300);
        assert_eq!(usage.total_tokens_used, 300);
        assert_eq!(usage.remaining_total_tokens, Some(700));

        let lease2 = tracker
            .check_and_acquire(&key, Some("edge0-8b"), false)
            .map_err(|e| format!("{e:?}"))?;
        drop(lease2);

        // 3rd request in same minute hits RPM=2
        let rpm_res = tracker.check_and_acquire(&key, Some("edge0-8b"), false);
        assert!(matches!(
            rpm_res,
            Err(QuotaViolation::RpmExceeded { limit: 2, .. })
        ));
        Ok(())
    }

    #[test]
    fn test_apply_quota_and_ratelimit_headers_preserves_existing_retry_after() -> Result<(), String>
    {
        let key = NamedApiKey::parse("cursor:flm_sk_cursor_123:rpm=2;daily=1000")
            .map_err(|e| e.to_string())?;
        let tracker = TokenQuotaTracker::new();
        let usage = tracker.usage_for_key(&key);
        let mut headers = http::HeaderMap::new();
        headers.insert(
            http::header::RETRY_AFTER,
            http::HeaderValue::from_static("60"),
        );

        apply_quota_and_ratelimit_headers(&mut headers, &key, &usage, Some(1));

        assert_eq!(
            headers
                .get(http::header::RETRY_AFTER)
                .map(|v| match v.to_str() {
                    Ok(s) => s,
                    Err(err) => panic!("non-ASCII Retry-After header: {err}"),
                }),
            Some("60"),
            "Existing Retry-After header must not be overwritten with 1"
        );
        assert_eq!(
            headers
                .get(HEADER_RETRY_AFTER_MS)
                .map(|v| match v.to_str() {
                    Ok(s) => s,
                    Err(err) => panic!("non-ASCII retry-after-ms header: {err}"),
                }),
            Some("60000")
        );
        Ok(())
    }
}
