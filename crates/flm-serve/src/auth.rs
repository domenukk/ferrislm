//! Per-API-Key / Per-Tenant Quotas, Session Isolation, and Expert-Thrash Rate Limiter (`docs/design/serve.md` §16.9.4, `L76.F.2`).
//!
//! Enforces strict per-[`crate::NamedApiKey`] / per-`TenantScope` isolation in server mode:
//! - `max_concurrent_active_sessions` (default `2`): excess requests wait in the tenant's FIFO admission queue.
//! - `max_queued_sessions` (default `16`): excess queued requests return `429 Too Many Requests` with `Retry-After`.
//! - `max_retained_sessions` (default `64`): oldest idle sessions for the tenant are evicted in LRU order.
//! - Per-tenant RPM and TPM rolling rate limits returning `429 Too Many Requests` with `Retry-After`.
//! - `ExpertBytesRead` thrash detection throttling only the offending tenant while isolating other keys.
//! - Unrepresentable cross-tenant session resolution: foreign `x-flm-session` IDs return `404 Not Found`.

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use axum::{
    body::Body,
    extract::State,
    http::{HeaderName, HeaderValue, Method, Request, header::AUTHORIZATION},
    middleware::Next,
    response::Response,
};
use flm_runtime::{
    SessionId,
    tenant::{
        DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS, DEFAULT_MAX_EXPERT_BYTES_PER_MINUTE,
        DEFAULT_MAX_EXPERT_BYTES_PER_REQUEST, DEFAULT_MAX_QUEUED_SESSIONS,
        DEFAULT_MAX_RETAINED_SESSIONS, DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE,
        DEFAULT_RATE_LIMIT_TOKENS_PER_MINUTE, QuotaError, TenantActiveSessionLease,
        TenantAdmissionTicket, TenantId, TenantRegistry, TenantScope, TenantServerQuotas,
    },
};
use futures::StreamExt as _;

pub use crate::auth_keys::constant_time_eq;
use crate::{
    auth_keys::{ApiKeyRing, AuthenticatedClient, NamedApiKey},
    error::ApiError,
    middleware::auth::{auth_middleware, is_exempt_route},
    names,
    state::AppState,
};

/// HTTP request/response header metering or reporting `ExpertBytesRead` (`docs/design/serve.md` §16.9.4).
pub const HEADER_EXPERT_BYTES_READ: &str = "x-flm-expert-bytes-read";
/// Alternate HTTP header for per-request expert byte metering.
pub const HEADER_EXPERT_BYTES_ALT: &str = "x-flm-expert-bytes";
/// HTTP response header reporting the resolved [`TenantId`].
pub const HEADER_TENANT_ID: &str = "x-flm-tenant-id";
/// HTTP response header reporting the tenant's currently retained session count.
pub const HEADER_TENANT_RETAINED_SESSIONS: &str = "x-flm-tenant-retained-sessions";
/// Error code returned when a tenant's queued session capacity (`max_queued_sessions`) is exceeded.
pub const ERROR_CODE_TENANT_QUEUE_EXCEEDED: &str = "tenant_queue_exceeded";
/// Error code returned when a tenant is throttled due to `ExpertBytesRead` thrash detection.
pub const ERROR_CODE_EXPERT_THRASH_THROTTLED: &str = "expert_thrash_throttled";
/// Error code returned when a tenant exceeds its RPM or TPM rate limit.
pub const ERROR_CODE_TENANT_RATE_LIMIT_EXCEEDED: &str = "tenant_rate_limit_exceeded";
/// Error message returned when a queued request is cancelled before acquiring an active slot.
const MSG_TENANT_QUEUE_CANCELLED: &str =
    "Queued request cancelled before acquiring an active tenant session slot";
/// Content-Type prefix for Server-Sent Events responses.
const CONTENT_TYPE_EVENT_STREAM: &str = "text/event-stream";

/// Per-key tenant policy binding a [`NamedApiKey`] to its [`TenantId`] and [`TenantServerQuotas`].
#[derive(Debug, Clone)]
pub struct PerKeyTenantPolicy {
    /// Authenticated key metadata.
    pub key: NamedApiKey,
    /// Deterministic tenant identifier derived from the key secret.
    pub tenant_id: TenantId,
    /// Server-mode quota configuration for this tenant.
    pub quotas: TenantServerQuotas,
}

impl PerKeyTenantPolicy {
    /// Construct a [`PerKeyTenantPolicy`] from a [`NamedApiKey`] and optional server-level RPM fallback.
    #[must_use]
    pub fn from_named_key(key: NamedApiKey, fallback_rpm: Option<u32>) -> Self {
        let tenant_id = TenantId::from_api_key(&key.secret);
        let max_active = key
            .quota
            .max_concurrent_requests
            .unwrap_or(DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS)
            .max(1);
        let rpm = key
            .quota
            .rpm
            .or(fallback_rpm)
            .or(Some(DEFAULT_RATE_LIMIT_REQUESTS_PER_MINUTE));
        let tpm = key.quota.tpm.or(Some(DEFAULT_RATE_LIMIT_TOKENS_PER_MINUTE));
        let quotas = TenantServerQuotas {
            max_concurrent_active_sessions: max_active,
            max_queued_sessions: DEFAULT_MAX_QUEUED_SESSIONS,
            max_retained_sessions: DEFAULT_MAX_RETAINED_SESSIONS,
            rate_limit_requests_per_minute: rpm,
            rate_limit_tokens_per_minute: tpm,
            max_expert_bytes_per_minute: Some(DEFAULT_MAX_EXPERT_BYTES_PER_MINUTE),
            max_expert_bytes_per_request: Some(DEFAULT_MAX_EXPERT_BYTES_PER_REQUEST),
        };
        Self {
            key,
            tenant_id,
            quotas,
        }
    }
}

/// RAII admission guard keeping a [`TenantActiveSessionLease`] alive for the duration of an HTTP request or SSE stream.
#[derive(Debug)]
pub struct TenantAdmissionGuard {
    _lease: TenantActiveSessionLease,
}

/// Multi-tenant quota, admission queue, and session isolation controller attached to [`crate::Server`] (`L76.F.2`).
#[derive(Debug)]
pub struct TenantQuotaController {
    registry: Arc<TenantRegistry>,
    key_lookup: Mutex<HashMap<String, PerKeyTenantPolicy>>,
    session_owners: Mutex<HashMap<String, TenantId>>,
}

impl TenantQuotaController {
    /// Construct a [`TenantQuotaController`] from an explicit [`ApiKeyRing`] and optional default RPM.
    #[must_use]
    pub fn from_key_ring(ring: &ApiKeyRing, default_rpm: Option<u32>) -> Self {
        let registry = Arc::new(TenantRegistry::new());
        let mut lookup = HashMap::new();

        for key in ring.keys() {
            let policy = PerKeyTenantPolicy::from_named_key(key.clone(), default_rpm);
            let created_scope =
                registry.get_or_create_with_server_quotas(policy.tenant_id, policy.quotas.clone());
            tracing::trace!(tenant = %created_scope.id(), "initialized tenant quota scope");
            lookup.insert(key.name.clone(), policy.clone());
            lookup.insert(key.secret.clone(), policy.clone());
            lookup.insert(key.fingerprint(), policy);
        }

        Self {
            registry,
            key_lookup: Mutex::new(lookup),
            session_owners: Mutex::new(HashMap::new()),
        }
    }

    /// Construct a [`TenantQuotaController`] initialized from [`AppState`]'s configured [`crate::auth_keys::ApiKeyRing`].
    #[must_use]
    pub fn from_state(state: &Arc<AppState>) -> Self {
        match state.key_ring() {
            Ok(ring) => Self::from_key_ring(ring, state.config.rate_limit_rpm),
            Err(err) => {
                tracing::warn!(error = %err, "failed to load key_ring in TenantQuotaController::from_state; using empty controller");
                Self {
                    registry: Arc::new(TenantRegistry::new()),
                    key_lookup: Mutex::new(HashMap::new()),
                    session_owners: Mutex::new(HashMap::new()),
                }
            }
        }
    }

    /// Access the underlying [`TenantRegistry`].
    #[must_use]
    pub const fn registry(&self) -> &Arc<TenantRegistry> {
        &self.registry
    }

    /// Look up the [`PerKeyTenantPolicy`] associated with a key name, fingerprint, or raw secret.
    #[must_use]
    pub fn policy_for_key(&self, key_name_or_secret: &str) -> Option<PerKeyTenantPolicy> {
        let lock = match self.key_lookup.lock() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(error = %p, "key_lookup mutex poisoned; recovering");
                p.into_inner()
            }
        };
        lock.get(key_name_or_secret).cloned()
    }

    /// Look up the [`TenantScope`] associated with a key name, fingerprint, or raw secret.
    #[must_use]
    pub fn scope_for_key(&self, key_name_or_secret: &str) -> Option<Arc<TenantScope>> {
        let tid = self.policy_for_key(key_name_or_secret)?.tenant_id;
        self.registry.get(tid)
    }

    /// Override the [`TenantServerQuotas`] for a configured key (by name, fingerprint, or secret).
    pub fn set_key_quotas(
        &self,
        key_name_or_secret: &str,
        quotas: TenantServerQuotas,
    ) -> Option<Arc<TenantScope>> {
        let tid = {
            let mut lock = match self.key_lookup.lock() {
                Ok(g) => g,
                Err(p) => {
                    tracing::warn!(error = %p, "key_lookup mutex poisoned; recovering");
                    p.into_inner()
                }
            };
            let policy = lock.get_mut(key_name_or_secret)?.clone();
            let target_tid = policy.tenant_id;
            for entry in lock.values_mut() {
                if entry.tenant_id == target_tid {
                    entry.quotas = quotas.clone();
                }
            }
            drop(lock);
            target_tid
        };
        Some(self.registry.get_or_create_with_server_quotas(tid, quotas))
    }

    /// Record `ExpertBytesRead` against a key's [`TenantScope`], returning the updated total expert bytes read.
    pub fn record_expert_bytes_for_key(&self, key_name_or_secret: &str, bytes: u64) -> Option<u64> {
        let scope = self.scope_for_key(key_name_or_secret)?;
        scope.record_expert_bytes(bytes);
        Some(scope.stats().expert_bytes_read)
    }

    /// Resolve or register a [`TenantScope`] for an authenticated [`NamedApiKey`].
    #[must_use]
    pub fn resolve_key_scope(
        &self,
        key: &NamedApiKey,
        fallback_rpm: Option<u32>,
    ) -> Arc<TenantScope> {
        if let Some(existing) = self.scope_for_key(&key.fingerprint()) {
            return existing;
        }
        let policy = PerKeyTenantPolicy::from_named_key(key.clone(), fallback_rpm);
        let scope = self
            .registry
            .get_or_create_with_server_quotas(policy.tenant_id, policy.quotas.clone());
        let mut lock = match self.key_lookup.lock() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(error = %p, "key_lookup mutex poisoned; recovering");
                p.into_inner()
            }
        };
        lock.insert(key.name.clone(), policy.clone());
        lock.insert(key.secret.clone(), policy.clone());
        lock.insert(key.fingerprint(), policy);
        scope
    }

    /// Validate that `session_id` is not owned by a foreign tenant, bind it to `scope`,
    /// and enforce `max_retained_sessions` (`docs/design/serve.md` §16.9.1, §16.9.4).
    ///
    /// # Errors
    /// Returns [`ApiError::NotFound`] (HTTP `404`) if `session_id` belongs to a different tenant.
    pub fn validate_and_bind_session(
        &self,
        scope: &Arc<TenantScope>,
        session_id_raw: &str,
    ) -> Result<(), ApiError> {
        if session_id_raw.trim().is_empty() {
            return Err(ApiError::bad_request(
                "invalid x-flm-session header: must match ^[A-Za-z0-9_.-]{1,128}$ without leading '.' or '..'",
            ));
        }
        let validated = crate::api::chat::validate_session_id_header_value(session_id_raw)?;
        let trimmed = validated.as_str();
        let session_id = SessionId::new(trimmed);
        let tenant_id = scope.id();

        {
            let owners = match self.session_owners.lock() {
                Ok(g) => g,
                Err(p) => {
                    tracing::warn!(error = %p, "session_owners mutex poisoned; recovering");
                    p.into_inner()
                }
            };
            if let Some(&owner_tid) = owners.get(trimmed)
                && owner_tid != tenant_id
            {
                return Err(ApiError::not_found(format!(
                    "Session '{trimmed}' not found"
                )));
            }
        }

        if let Some(foreign_tid) = self.registry.find_session_owner(&session_id)
            && foreign_tid != tenant_id
        {
            return Err(ApiError::not_found(format!(
                "Session '{trimmed}' not found"
            )));
        }

        let evicted = scope.touch_or_admit_session(&session_id);
        let mut owners = match self.session_owners.lock() {
            Ok(g) => g,
            Err(p) => {
                tracing::warn!(error = %p, "session_owners mutex poisoned; recovering");
                p.into_inner()
            }
        };
        for old_id in evicted {
            owners.remove(old_id.as_str());
        }
        owners.insert(trimmed.to_owned(), tenant_id);
        drop(owners);
        Ok(())
    }

    /// Acquire an active session slot for `scope`, waiting in `scope`'s FIFO prefill admission queue
    /// if `active_sessions >= max_concurrent_active_sessions`, or returning `429 Too Many Requests`
    /// with `Retry-After` if `queued_sessions >= max_queued_sessions` (`L76.F.2`).
    ///
    /// # Errors
    /// Returns [`ApiError::RateLimited`] (HTTP `429`) with `Retry-After` if `max_queued_sessions` is exceeded.
    pub async fn acquire_session_slot_async(
        &self,
        scope: &Arc<TenantScope>,
    ) -> Result<TenantActiveSessionLease, ApiError> {
        match scope.try_acquire_active_or_enqueue() {
            Ok(TenantAdmissionTicket::Active(lease)) => Ok(lease),
            Ok(TenantAdmissionTicket::Queued(ticket)) => {
                let (tx, rx) = tokio::sync::oneshot::channel::<()>();
                let already_promoted = ticket.register_waker(Box::new(move || {
                    if tx.send(()).is_err() {
                        tracing::trace!("queue waiter dropped before wake");
                    }
                }));
                if !already_promoted && rx.await.is_err() {
                    return Err(ApiError::rate_limited(
                        MSG_TENANT_QUEUE_CANCELLED,
                        Some(ERROR_CODE_TENANT_QUEUE_EXCEEDED.to_owned()),
                        Some(1),
                    ));
                }
                Ok(ticket.into_active_lease())
            }
            Err(err) => Err(quota_error_to_api_error(&err)),
        }
    }
}

/// Convert a [`QuotaError`] into a typed [`ApiError`] with HTTP `429 Too Many Requests` and calculated `Retry-After`.
#[must_use]
pub fn quota_error_to_api_error(err: &QuotaError) -> ApiError {
    let retry_after = err.retry_after_secs().max(1);
    let msg = err.to_string();
    match err {
        QuotaError::QueuedSessionsExceeded { .. }
        | QuotaError::ConcurrentSessionsExceeded { .. } => ApiError::rate_limited(
            msg,
            Some(ERROR_CODE_TENANT_QUEUE_EXCEEDED.to_owned()),
            Some(retry_after),
        ),
        QuotaError::ExpertThrashThrottled { .. } => ApiError::rate_limited(
            msg,
            Some(ERROR_CODE_EXPERT_THRASH_THROTTLED.to_owned()),
            Some(retry_after),
        ),
        QuotaError::RpmLimitExceeded { .. } | QuotaError::TpmLimitExceeded { .. } => {
            ApiError::rate_limited(
                msg,
                Some(ERROR_CODE_TENANT_RATE_LIMIT_EXCEEDED.to_owned()),
                Some(retry_after),
            )
        }
        QuotaError::ContextTokensExceeded { .. } => ApiError::bad_request(msg),
        QuotaError::CrossTenantSessionAccess { .. } => ApiError::forbidden(msg),
    }
}

fn extract_bearer_or_api_key(req: &Request<Body>) -> Option<String> {
    if let Some(auth_val) = req
        .headers()
        .get(AUTHORIZATION)
        .and_then(|h| match h.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid UTF-8 in Authorization header");
                None
            }
        })
    {
        let mut parts = auth_val.trim().split_ascii_whitespace();
        if let (Some(prefix), Some(token)) = (parts.next(), parts.next())
            && prefix.eq_ignore_ascii_case(names::SCHEME_BEARER)
        {
            return Some(token.trim().to_owned());
        }
    }
    req.headers()
        .get("x-goog-api-key")
        .or_else(|| req.headers().get("x-api-key"))
        .or_else(|| req.headers().get(crate::api::mcp::HEADER_X_MCP_TOKEN))
        .and_then(|h| match h.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid UTF-8 in API key header");
                None
            }
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn extract_candidate_expert_bytes(req: &Request<Body>) -> u64 {
    match req
        .headers()
        .get(HEADER_EXPERT_BYTES_READ)
        .or_else(|| req.headers().get(HEADER_EXPERT_BYTES_ALT))
        .and_then(|h| match h.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid UTF-8 in expert bytes header");
                None
            }
        })
        .and_then(|s| match s.trim().parse::<u64>() {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(error = %err, "failed to parse expert bytes header as u64");
                None
            }
        })
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    }
}

/// Shared state passed to [`tenant_quota_middleware`].
#[derive(Debug, Clone)]
pub struct TenantMiddlewareState {
    /// Application server state.
    pub app_state: Arc<AppState>,
    /// Multi-tenant quota & admission controller.
    pub controller: Arc<TenantQuotaController>,
}

/// Axum middleware enforcing per-API-key / per-tenant quotas, prefill session queueing,
/// session retention, RPM/TPM rate limits, and `ExpertBytesRead` thrash isolation (`L76.F.2`).
///
/// # Errors
/// Returns [`ApiError::Unauthorized`] (401), [`ApiError::NotFound`] (404 on foreign session),
/// or [`ApiError::RateLimited`] (429 with `Retry-After`).
pub async fn tenant_quota_middleware(
    State(mw_state): State<TenantMiddlewareState>,
    mut req: Request<Body>,
    next: Next,
) -> Result<Response, ApiError> {
    if req.method() == Method::OPTIONS
        || is_exempt_route(req.uri().path())
        || req
            .uri()
            .path()
            .starts_with(crate::api::webhooks::PATH_WEBHOOKS_PREFIX)
    {
        return Ok(next.run(req).await);
    }

    let ring = match mw_state.app_state.key_ring() {
        Ok(ring) => ring,
        Err(err) => {
            tracing::warn!(error = %err, "failed to access key_ring in tenant_quota_middleware");
            return Err(ApiError::unauthorized(names::MSG_INVALID_BEARER_TOKEN));
        }
    };

    if ring.is_empty() {
        return Ok(next.run(req).await);
    }

    let auth_client = if let Some(existing) = req.extensions().get::<AuthenticatedClient>().cloned()
    {
        if existing == AuthenticatedClient::unix_peer() {
            return Ok(next.run(req).await);
        }
        existing
    } else if let Some(candidate_token) = extract_bearer_or_api_key(&req) {
        let Some(client) = ring.authenticate(&candidate_token) else {
            if req.uri().path().starts_with(crate::api::mcp::PATH_MCP)
                && crate::api::mcp::allows_mcp_handler_auth(&req, &mw_state.app_state)
            {
                return Ok(next.run(req).await);
            }
            return Err(ApiError::unauthorized(names::MSG_INVALID_BEARER_TOKEN));
        };
        client
    } else if req.uri().path().starts_with(crate::api::mcp::PATH_MCP)
        && crate::api::mcp::allows_mcp_handler_auth(&req, &mw_state.app_state)
    {
        return Ok(next.run(req).await);
    } else {
        return Err(ApiError::unauthorized(names::MSG_INVALID_BEARER_TOKEN));
    };

    let Some(named_key) = ring.find_by_client(&auth_client).cloned() else {
        return Err(ApiError::unauthorized(names::MSG_INVALID_BEARER_TOKEN));
    };

    let scope = mw_state
        .controller
        .resolve_key_scope(&named_key, mw_state.app_state.config.rate_limit_rpm);

    if let Some(ref session_hdr) =
        crate::api::chat::extract_validated_session_id_header(req.headers())?
    {
        mw_state
            .controller
            .validate_and_bind_session(&scope, session_hdr)?;
    }

    let candidate_expert_bytes = extract_candidate_expert_bytes(&req);
    if let Err((thrash_err, retry_after_secs)) =
        scope.check_expert_bytes_quota_with_retry(candidate_expert_bytes)
    {
        return Err(ApiError::rate_limited(
            thrash_err.to_string(),
            Some(ERROR_CODE_EXPERT_THRASH_THROTTLED.to_owned()),
            Some(retry_after_secs.max(1)),
        ));
    }
    if candidate_expert_bytes > 0 {
        scope.record_expert_bytes(candidate_expert_bytes);
    }

    if let Err(rate_err) = scope.check_rate_limits() {
        return Err(quota_error_to_api_error(&rate_err));
    }

    let active_lease = mw_state
        .controller
        .acquire_session_slot_async(&scope)
        .await?;
    if req.extensions_mut().insert(auth_client).is_some() {
        tracing::trace!("replaced prior AuthenticatedClient extension");
    }
    if req.extensions_mut().insert(Arc::clone(&scope)).is_some() {
        tracing::trace!("replaced prior TenantScope extension");
    }

    let tokens_before = mw_state
        .app_state
        .quota_tracker
        .usage_for_key(&named_key)
        .total_tokens_used;

    let mut resp = next.run(req).await;

    if resp.status().is_success() {
        let tokens_after = mw_state
            .app_state
            .quota_tracker
            .usage_for_key(&named_key)
            .total_tokens_used;
        let delta_tokens = usize::try_from(tokens_after.saturating_sub(tokens_before))
            .unwrap_or_else(|err| {
                tracing::debug!(error = %err, "delta_tokens usize conversion overflow");
                0
            });
        scope.record_request(delta_tokens, 0);

        match HeaderValue::from_str(&scope.id().to_string()) {
            Ok(val) => {
                resp.headers_mut()
                    .insert(HeaderName::from_static(HEADER_TENANT_ID), val);
            }
            Err(err) => {
                tracing::debug!(error = %err, "invalid tenant ID header value");
            }
        }
        match HeaderValue::from_str(&scope.retained_sessions_count().to_string()) {
            Ok(val) => {
                resp.headers_mut().insert(
                    HeaderName::from_static(HEADER_TENANT_RETAINED_SESSIONS),
                    val,
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "invalid retained sessions header value");
            }
        }
        match HeaderValue::from_str(&scope.stats().expert_bytes_read.to_string()) {
            Ok(val) => {
                resp.headers_mut()
                    .insert(HeaderName::from_static(HEADER_EXPERT_BYTES_READ), val);
            }
            Err(err) => {
                tracing::debug!(error = %err, "invalid expert bytes header value");
            }
        }
    }

    let is_sse = resp
        .headers()
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid UTF-8 in response Content-Type header");
                None
            }
        })
        .is_some_and(|ct| ct.contains(CONTENT_TYPE_EVENT_STREAM));

    if is_sse {
        let (parts, body) = resp.into_parts();
        let guard = Arc::new(TenantAdmissionGuard {
            _lease: active_lease,
        });
        let stream = body.into_data_stream().map(move |chunk| {
            let _keep_alive = &guard;
            chunk
        });
        Ok(Response::from_parts(parts, Body::from_stream(stream)))
    } else {
        drop(active_lease);
        Ok(resp)
    }
}

/// Attach the per-key / per-tenant quota and isolation layer to an Axum [`axum::Router`].
///
/// Keeps `auth_middleware` outermost so authentication executes strictly before any
/// admission queue slot acquisition or rate-limiter bucket insertion (`SEC-03`, `L85.B.6`).
pub fn attach_tenant_quota_layer(
    router: axum::Router,
    app_state: Arc<AppState>,
    controller: Arc<TenantQuotaController>,
) -> axum::Router {
    let auth_state = Arc::clone(&app_state);
    let mw_state = TenantMiddlewareState {
        app_state,
        controller,
    };
    router
        .layer(axum::middleware::from_fn_with_state(
            mw_state,
            tenant_quota_middleware,
        ))
        .layer(axum::middleware::from_fn_with_state(
            auth_state,
            auth_middleware,
        ))
}

#[cfg(test)]
mod tests {
    use flm_runtime::tenant::{
        DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS, DEFAULT_MAX_QUEUED_SESSIONS,
        DEFAULT_MAX_RETAINED_SESSIONS, QuotaError, TenantAdmissionTicket, TenantServerQuotas,
    };

    use super::*;
    use crate::auth_keys::{ApiKeyRing, NamedApiKey};

    #[test]
    fn test_per_key_quotas_active_queued_retained_and_expert_thrash()
    -> Result<(), Box<dyn std::error::Error>> {
        let defaults = TenantServerQuotas::default();
        assert_eq!(
            defaults.max_concurrent_active_sessions,
            DEFAULT_MAX_CONCURRENT_ACTIVE_SESSIONS
        );
        assert_eq!(defaults.max_queued_sessions, DEFAULT_MAX_QUEUED_SESSIONS);
        assert_eq!(
            defaults.max_retained_sessions,
            DEFAULT_MAX_RETAINED_SESSIONS
        );

        let key_alice = NamedApiKey::new("alice", "flm_sk_unit_alice_secret_123456")?;
        let key_bob = NamedApiKey::new("bob", "flm_sk_unit_bob_secret_654321")?;
        let ring = ApiKeyRing::new(vec![key_alice, key_bob]);
        let controller = TenantQuotaController::from_key_ring(&ring, Some(120));

        let alice_quotas = TenantServerQuotas {
            max_concurrent_active_sessions: 1,
            max_queued_sessions: 1,
            max_retained_sessions: 2,
            rate_limit_requests_per_minute: Some(2),
            rate_limit_tokens_per_minute: Some(100),
            max_expert_bytes_per_minute: Some(4_096),
            max_expert_bytes_per_request: Some(2_048),
        };
        let scope_alice = controller
            .set_key_quotas("alice", alice_quotas)
            .ok_or("missing alice scope")?;
        let scope_bob = controller.scope_for_key("bob").ok_or("missing bob scope")?;

        let slot1 = scope_alice.try_acquire_active_or_enqueue()?;
        assert!(matches!(slot1, TenantAdmissionTicket::Active(_)));
        let slot2 = scope_alice.try_acquire_active_or_enqueue()?;
        assert!(matches!(slot2, TenantAdmissionTicket::Queued(_)));

        let overflow = scope_alice.try_acquire_active_or_enqueue();
        assert!(matches!(
            overflow,
            Err(QuotaError::QueuedSessionsExceeded { .. })
        ));
        if let Err(err) = overflow {
            let api_err = quota_error_to_api_error(&err);
            assert_eq!(api_err.http_status(), http::StatusCode::TOO_MANY_REQUESTS);
            if let ApiError::RateLimited {
                retry_after_secs, ..
            } = api_err
            {
                assert!(retry_after_secs.unwrap_or(0) >= 1);
            }
        }

        // Bob's key remains completely isolated from Alice's queue saturation.
        let bob_slot = scope_bob.try_acquire_active_or_enqueue()?;
        assert!(matches!(bob_slot, TenantAdmissionTicket::Active(_)));
        drop(bob_slot);
        drop(slot2);
        drop(slot1);

        // ExpertBytesRead thrash throttling returns 429 with Retry-After >= 1.
        scope_alice.record_expert_bytes(4_096);
        let thrash = scope_alice.check_expert_bytes_quota_with_retry(512);
        assert!(thrash.is_err());
        if let Err((q_err, retry_secs)) = thrash {
            assert!(retry_secs >= 1);
            let api_err = quota_error_to_api_error(&q_err);
            assert_eq!(api_err.http_status(), http::StatusCode::TOO_MANY_REQUESTS);
        }

        Ok(())
    }
}
