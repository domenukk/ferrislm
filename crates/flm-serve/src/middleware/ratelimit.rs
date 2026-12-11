//! Token-bucket rate limiting and queue-depth admission control middleware.
//!
//! Enforces `docs/design/serve.md` (§6.7) and TODO L14.18:
//! - Sharded token-bucket rate limiting per authenticated key or validated client IP.
//! - Bounded capacity with TTL and LRU eviction to prevent memory exhaustion and `HashDoS`.
//! - Queue-depth admission rejection returning HTTP 429 with `Retry-After`.

#![forbid(unsafe_code)]

use std::{
    borrow::Cow,
    collections::HashMap,
    hash::{Hash, Hasher},
    net::{IpAddr, SocketAddr},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::{ConnectInfo, State},
    http::{HeaderMap, HeaderValue, Method, Request},
    middleware::Next,
    response::Response,
};

use crate::{
    config::TrustedCidr,
    endpoint::TransportSource,
    error::ApiError,
    middleware::auth::{AuthenticatedClient, is_exempt_matched_request},
    names,
    state::AppState,
};

const NUM_SHARDS: usize = 16;
const NUM_SHARDS_U64: u64 = 16;
const MAX_BUCKETS_PER_SHARD: usize = 1_024;
const BUCKET_TTL_SECS: u64 = 300;
const PREFIX_USER: &str = "user:";
const PREFIX_KEY: &str = "key:";
const PREFIX_IP: &str = "ip:";
const CLIENT_ID_UNIX_SOCKET: &str = "uds:local";
const FORWARDED_HOP_SEPARATOR: char = ',';
const OLLAMA_API_ROOT: &str = "/api";
const OLLAMA_API_PREFIX: &str = "/api/";
const MCP_ROUTE_PREFIX: &str = "/mcp";
const MSG_MISSING_TRANSPORT_IDENTITY: &str =
    "Rate limiter requires authenticated principal, Unix domain socket, or socket peer ConnectInfo";
const MSG_MISSING_X_FORWARDED_FOR: &str =
    "Missing X-Forwarded-For header on request from configured trusted proxy";
const MSG_INVALID_X_FORWARDED_FOR: &str =
    "Malformed IP address in X-Forwarded-For header from configured trusted proxy";
const MSG_ALL_TRUSTED_X_FORWARDED_FOR: &str = "All hops in X-Forwarded-For belong to configured trusted proxies; no untrusted client IP identified";
const SECONDS_PER_MINUTE: f64 = 60.0;
const MIN_RETRY_AFTER_SECS: u64 = 1;
const MAX_RETRY_AFTER_SECS: u64 = 3_600;
const MIN_RETRY_AFTER_SECS_F64: f64 = 1.0;
const MAX_RETRY_AFTER_SECS_F64: f64 = 3_600.0;

static LOGGED_MISSING_CONNECT_INFO: AtomicBool = AtomicBool::new(false);

#[derive(Debug)]
struct BucketState {
    tokens: f64,
    last_refill: Instant,
    last_accessed: Instant,
}

#[derive(Debug, Default)]
struct RateLimitShard {
    buckets: HashMap<String, BucketState>,
}

/// Thread-safe in-memory sharded token bucket rate limiter with bounded capacity and eviction.
#[derive(Debug, Clone)]
pub struct RateLimiter {
    rpm: u32,
    burst: u32,
    shards: Arc<[Mutex<RateLimitShard>]>,
}

fn shard_index(key: &str) -> usize {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    let hash = hasher.finish();
    let mod_val = hash % NUM_SHARDS_U64;
    match usize::try_from(mod_val) {
        Ok(idx) => idx,
        Err(err) => {
            tracing::trace!(error = %err, "Failed to convert shard hash mod to usize");
            0
        }
    }
}

impl RateLimiter {
    /// Create a new [`RateLimiter`] with given requests-per-minute and burst capacity.
    #[must_use]
    pub fn new(rpm: u32, burst: u32) -> Self {
        let shards: Vec<Mutex<RateLimitShard>> =
            std::iter::repeat_with(|| Mutex::new(RateLimitShard::default()))
                .take(NUM_SHARDS)
                .collect();
        Self {
            rpm,
            burst,
            shards: shards.into(),
        }
    }

    /// Return the total number of rate-limiter buckets currently allocated across all shards (`SEC-03`).
    #[must_use]
    pub fn total_tracked_buckets(&self) -> usize {
        self.shards
            .iter()
            .map(|shard_mutex| match shard_mutex.lock() {
                Ok(g) => g.buckets.len(),
                Err(p) => p.into_inner().buckets.len(),
            })
            .sum()
    }

    /// Check if a request for the given client identifier is permitted.
    ///
    /// # Errors
    /// Returns `Err(retry_after_secs)` if the rate limit has been exceeded.
    pub fn check(&self, key: &str) -> Result<(), u64> {
        let now = Instant::now();
        let refill_rate = f64::from(self.rpm) / SECONDS_PER_MINUTE;
        let max_capacity = f64::from(self.burst);
        let shard_idx = shard_index(key);

        let Some(shard_mutex) = self.shards.get(shard_idx) else {
            return Ok(());
        };

        let mut shard = match shard_mutex.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                tracing::warn!("Rate limiter shard mutex poisoned, recovering: {poisoned}");
                poisoned.into_inner()
            }
        };

        let bucket = if let Some(existing) = shard.buckets.get_mut(key) {
            existing
        } else {
            // Enforce bounded memory: evict expired buckets or oldest accessed entry if at capacity
            if shard.buckets.len() >= MAX_BUCKETS_PER_SHARD {
                let ttl = Duration::from_secs(BUCKET_TTL_SECS);
                shard
                    .buckets
                    .retain(|_, b| now.duration_since(b.last_accessed) < ttl);

                if shard.buckets.len() >= MAX_BUCKETS_PER_SHARD
                    && let Some(oldest_key) = shard
                        .buckets
                        .iter()
                        .min_by_key(|(_, b)| b.last_accessed)
                        .map(|(k, _)| k.clone())
                {
                    shard.buckets.remove(&oldest_key);
                }
            }
            shard.buckets.entry(key.to_owned()).or_insert(BucketState {
                tokens: max_capacity,
                last_refill: now,
                last_accessed: now,
            })
        };

        let elapsed = now.duration_since(bucket.last_refill).as_secs_f64();
        bucket.tokens = (bucket.tokens + elapsed * refill_rate).min(max_capacity);
        bucket.last_refill = now;
        bucket.last_accessed = now;

        if bucket.tokens >= 1.0 {
            bucket.tokens -= 1.0;
            Ok(())
        } else {
            let deficit = 1.0 - bucket.tokens;
            let wait_secs = (deficit / refill_rate).ceil();
            drop(shard);

            let wait_u64 = if wait_secs.is_finite() && wait_secs > 0.0 {
                let bounded = wait_secs.clamp(MIN_RETRY_AFTER_SECS_F64, MAX_RETRY_AFTER_SECS_F64);
                Duration::from_secs_f64(bounded).as_secs()
            } else {
                MIN_RETRY_AFTER_SECS
            };
            let retry_after = wait_u64.clamp(MIN_RETRY_AFTER_SECS, MAX_RETRY_AFTER_SECS);
            Err(retry_after)
        }
    }
}

fn is_ollama_api_route(path: &str) -> bool {
    path == OLLAMA_API_ROOT || path.starts_with(OLLAMA_API_PREFIX)
}

fn ollama_busy_response(message: &str) -> Response {
    use axum::{Json, response::IntoResponse};
    (
        http::StatusCode::SERVICE_UNAVAILABLE,
        Json(crate::api::ollama::FlatErrorBody { error: message }),
    )
        .into_response()
}

fn is_trusted_proxy_ip(ip: IpAddr, trusted_proxies: &[TrustedCidr]) -> bool {
    trusted_proxies.iter().any(|cidr| cidr.contains(ip))
}

fn resolve_forwarded_client_ip(
    headers: &HeaderMap,
    trusted_proxies: &[TrustedCidr],
) -> Result<IpAddr, ApiError> {
    let header_values: Vec<&HeaderValue> = headers
        .get_all(names::HEADER_X_FORWARDED_FOR)
        .iter()
        .collect();
    if header_values.is_empty() {
        return Err(ApiError::bad_request(MSG_MISSING_X_FORWARDED_FOR));
    }

    let mut saw_hop = false;
    for value in header_values.into_iter().rev() {
        let raw = value.to_str().map_err(|err| {
            tracing::debug!(error = %err, "invalid UTF-8 in x-forwarded-for header");
            ApiError::bad_request(MSG_INVALID_X_FORWARDED_FOR)
        })?;
        for hop in raw.rsplit(FORWARDED_HOP_SEPARATOR) {
            saw_hop = true;
            let trimmed = hop.trim();
            let hop_ip = trimmed.parse::<IpAddr>().map_err(|err| {
                tracing::debug!(
                    error = %err,
                    hop = trimmed,
                    "failed to parse IpAddr hop in x-forwarded-for header"
                );
                ApiError::bad_request(MSG_INVALID_X_FORWARDED_FOR)
            })?;
            if !is_trusted_proxy_ip(hop_ip, trusted_proxies) {
                return Ok(hop_ip);
            }
        }
    }

    if !saw_hop {
        return Err(ApiError::bad_request(MSG_MISSING_X_FORWARDED_FOR));
    }
    Err(ApiError::bad_request(MSG_ALL_TRUSTED_X_FORWARDED_FOR))
}

fn extract_client_id<'a>(
    req: &'a Request<Body>,
    trusted_proxies: &[TrustedCidr],
) -> Result<Cow<'a, str>, ApiError> {
    // 1. Validated AuthenticatedClient inserted by auth_middleware
    if let Some(auth_client) = req.extensions().get::<AuthenticatedClient>()
        && !auth_client.0.is_empty()
    {
        if auth_client.0.starts_with(PREFIX_USER) || auth_client.0.starts_with(PREFIX_KEY) {
            return Ok(Cow::Borrowed(auth_client.0.as_str()));
        }
        return Ok(Cow::Owned(format!("{PREFIX_KEY}{}", auth_client.0)));
    }

    // 2. Unix Domain Socket listener transport extension (server.rs)
    if req
        .extensions()
        .get::<TransportSource>()
        .is_some_and(|src| *src == TransportSource::UnixDomainSocket)
    {
        return Ok(Cow::Borrowed(CLIENT_ID_UNIX_SOCKET));
    }

    // 3. Require ConnectInfo<SocketAddr>; fail closed with 500 if absent
    let Some(connect_info) = req.extensions().get::<ConnectInfo<SocketAddr>>() else {
        if !LOGGED_MISSING_CONNECT_INFO.swap(true, Ordering::Relaxed) {
            tracing::error!("{}", MSG_MISSING_TRANSPORT_IDENTITY);
        }
        return Err(ApiError::internal(
            MSG_MISSING_TRANSPORT_IDENTITY,
            names::ERROR_TYPE_SERVER,
        ));
    };

    let peer_ip = connect_info.0.ip();

    // 4. Direct exposure (trusted_proxies empty) or untrusted peer IP: ignore X-Forwarded-For & X-Real-IP
    if trusted_proxies.is_empty() || !is_trusted_proxy_ip(peer_ip, trusted_proxies) {
        return Ok(Cow::Owned(format!("{PREFIX_IP}{peer_ip}")));
    }

    // 5. Trusted reverse-proxy peer: extract rightmost untrusted IP from X-Forwarded-For
    let client_ip = resolve_forwarded_client_ip(req.headers(), trusted_proxies)?;
    Ok(Cow::Owned(format!("{PREFIX_IP}{client_ip}")))
}

/// Middleware enforcing admission control (queue depth cap), per-token quota policies, and token-bucket rate limiting.
///
/// On `/api/*` (Ollama surface), queue saturation or rate/quota exhaustion returns HTTP `503 Service Unavailable`
/// with a flat `{"error": "<message>"}` JSON body (`L145.B.2`). On `/v1/*` and other surfaces, it returns
/// [`ApiError::RateLimited`] (HTTP `429 Too Many Requests` with `Retry-After`).
///
/// # Errors
/// Returns [`ApiError::RateLimited`] (HTTP 429), [`ApiError::BadRequest`] (HTTP 400 on malformed proxy headers),
/// [`ApiError::Internal`] (HTTP 500 when transport identity is absent), or [`ApiError::Unauthorized`] if the server
/// queue is saturated or rate/token quota is exceeded on non-Ollama routes.
pub async fn ratelimit_and_admission_middleware(
    State(state): State<Arc<AppState>>,
    mut req: Request<Body>,
    next: Next,
) -> Result<Response, ApiError> {
    if req.method() == Method::OPTIONS || is_exempt_matched_request(&req) {
        return Ok(next.run(req).await);
    }

    let is_ollama = is_ollama_api_route(req.uri().path());

    // 1. Admission control via active requests / queue depth check
    if state.active_requests_count() >= state.config.max_queue_depth
        || state.queue_depth() >= state.config.max_queue_depth
    {
        if is_ollama {
            return Ok(ollama_busy_response(names::MSG_QUEUE_FULL));
        }
        return Err(ApiError::rate_limited(
            names::MSG_QUEUE_FULL,
            Some(names::ERROR_CODE_QUEUE_FULL.to_owned()),
            Some(MIN_RETRY_AFTER_SECS),
        ));
    }

    // 2. Per-token quota & concurrency enforcement when authenticated via NamedApiKey
    if let Some(auth_client) = req.extensions().get::<AuthenticatedClient>().cloned()
        && let Ok(ring) = state.key_ring()
        && let Some(named_key) = ring.find_by_client(&auth_client)
    {
        let is_mcp_route = req.uri().path().starts_with(MCP_ROUTE_PREFIX);
        let lease = match state
            .quota_tracker
            .check_and_acquire(named_key, None, is_mcp_route)
        {
            Ok(lease) => lease,
            Err(violation) => {
                let api_err = violation.into_api_error();
                if is_ollama && let ApiError::RateLimited { ref message, .. } = api_err {
                    return Ok(ollama_busy_response(message));
                }
                return Err(api_err);
            }
        };
        if let Some(prev) = req.extensions_mut().insert(Arc::new(lease)) {
            tracing::trace!(?prev, "replaced existing TokenConcurrencyLease extension");
        }
    }

    // 3. Token-bucket rate limiting per key / IP
    if let Some(ref limiter) = state.rate_limiter {
        let client_id = extract_client_id(&req, &state.config.trusted_proxies)?;
        if let Err(retry_after) = limiter.check(&client_id) {
            if is_ollama {
                return Ok(ollama_busy_response(names::MSG_RATE_LIMIT_EXCEEDED));
            }
            return Err(ApiError::rate_limited(
                names::MSG_RATE_LIMIT_EXCEEDED,
                Some(names::ERROR_CODE_RATE_LIMIT_EXCEEDED.to_owned()),
                Some(retry_after),
            ));
        }
    }

    Ok(next.run(req).await)
}

#[cfg(test)]
mod tests {
    use axum::{http::header::AUTHORIZATION, response::IntoResponse};

    use super::*;

    #[test]
    fn test_rate_limiter_basic_consumption_and_refill() {
        let limiter = RateLimiter::new(60, 2);
        assert!(limiter.check("user-1").is_ok());
        assert!(limiter.check("user-1").is_ok());
        let err = limiter.check("user-1");
        assert!(err.is_err());
        assert!(err.unwrap_err() >= 1);

        // Different user has isolated bucket
        assert!(limiter.check("user-2").is_ok());
    }

    #[test]
    fn test_rate_limiter_bounded_capacity() {
        let limiter = RateLimiter::new(60, 10);
        for i in 0..1500 {
            let key = format!("bench-key-{i}");
            assert!(limiter.check(&key).is_ok());
        }
        let shard_len = limiter.shards[0].lock().expect("lock shard").buckets.len();
        assert!(shard_len <= MAX_BUCKETS_PER_SHARD);
    }

    #[test]
    fn test_extract_client_id_fails_closed_without_connect_info() {
        let req = Request::builder()
            .header(names::HEADER_X_FORWARDED_FOR, "203.0.113.195")
            .body(Body::empty())
            .expect("build request");
        let err = extract_client_id(&req, &[]).expect_err("missing ConnectInfo must fail closed");
        assert_eq!(err.http_status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[test]
    fn test_extract_client_id_ignores_forwarded_for_on_loopback_without_trusted_proxies() {
        let mut req = Request::builder()
            .header(names::HEADER_X_FORWARDED_FOR, "203.0.113.195, 10.0.0.1")
            .header("x-real-ip", "198.51.100.77")
            .body(Body::empty())
            .expect("build request");
        let loopback_addr = SocketAddr::from(([127, 0, 0, 1], 8080));
        let prev = req.extensions_mut().insert(ConnectInfo(loopback_addr));
        assert!(prev.is_none());
        let client_id = extract_client_id(&req, &[]).expect("loopback peer identity");
        assert_eq!(client_id, "ip:127.0.0.1");
    }

    #[test]
    fn test_extract_client_id_right_to_left_behind_trusted_proxies() {
        let trusted = [
            "127.0.0.1/32".parse::<TrustedCidr>().expect("loopback"),
            "10.0.0.0/8".parse::<TrustedCidr>().expect("rfc1918"),
        ];
        let mut req = Request::builder()
            .header(
                names::HEADER_X_FORWARDED_FOR,
                "198.51.100.77, 203.0.113.195, 10.0.0.1",
            )
            .body(Body::empty())
            .expect("build request");
        let loopback_addr = SocketAddr::from(([127, 0, 0, 1], 8080));
        let prev = req.extensions_mut().insert(ConnectInfo(loopback_addr));
        assert!(prev.is_none());
        let client_id = extract_client_id(&req, &trusted).expect("trusted proxy extraction");
        assert_eq!(client_id, "ip:203.0.113.195");

        let mut missing_xff = Request::builder().body(Body::empty()).expect("build req");
        assert!(
            missing_xff
                .extensions_mut()
                .insert(ConnectInfo(loopback_addr))
                .is_none()
        );
        let err_missing =
            extract_client_id(&missing_xff, &trusted).expect_err("missing xff must 400");
        assert_eq!(err_missing.http_status(), http::StatusCode::BAD_REQUEST);

        let mut bad_xff = Request::builder()
            .header(names::HEADER_X_FORWARDED_FOR, "not-an-ip")
            .body(Body::empty())
            .expect("build req");
        assert!(
            bad_xff
                .extensions_mut()
                .insert(ConnectInfo(loopback_addr))
                .is_none()
        );
        let err_bad = extract_client_id(&bad_xff, &trusted).expect_err("malformed xff must 400");
        assert_eq!(err_bad.http_status(), http::StatusCode::BAD_REQUEST);

        let mut all_trusted_xff = Request::builder()
            .header(names::HEADER_X_FORWARDED_FOR, "10.0.0.2, 127.0.0.1")
            .body(Body::empty())
            .expect("build req");
        assert!(
            all_trusted_xff
                .extensions_mut()
                .insert(ConnectInfo(loopback_addr))
                .is_none()
        );
        let err_all_trusted =
            extract_client_id(&all_trusted_xff, &trusted).expect_err("all-trusted xff must 400");
        assert_eq!(err_all_trusted.http_status(), http::StatusCode::BAD_REQUEST);
    }

    #[test]
    fn test_extract_client_id_rejects_forwarded_for_from_untrusted_peer() {
        let trusted = ["10.0.0.0/8".parse::<TrustedCidr>().expect("rfc1918")];
        let mut req = Request::builder()
            .header(names::HEADER_X_FORWARDED_FOR, "203.0.113.195, 10.0.0.1")
            .body(Body::empty())
            .expect("build request");
        let public_peer = SocketAddr::from(([198, 51, 100, 2], 54321));
        let prev = req.extensions_mut().insert(ConnectInfo(public_peer));
        assert!(prev.is_none());
        let client_id = extract_client_id(&req, &trusted).expect("untrusted peer");
        assert_eq!(client_id, "ip:198.51.100.2");
    }

    #[test]
    fn test_extract_client_id_unix_domain_socket() {
        let mut req = Request::builder().body(Body::empty()).expect("build req");
        assert!(
            req.extensions_mut()
                .insert(TransportSource::UnixDomainSocket)
                .is_none()
        );
        let client_id = extract_client_id(&req, &[]).expect("uds identity");
        assert_eq!(client_id, CLIENT_ID_UNIX_SOCKET);
    }

    #[test]
    fn test_extract_client_id_prefers_authenticated_bearer_token() {
        let mut req = Request::builder()
            .header(AUTHORIZATION, "bearer valid-token-123")
            .header(names::HEADER_X_FORWARDED_FOR, "203.0.113.195")
            .body(Body::empty())
            .expect("build request");
        let loopback_addr = SocketAddr::from(([127, 0, 0, 1], 8080));
        let prev = req.extensions_mut().insert(ConnectInfo(loopback_addr));
        assert!(prev.is_none());
        let prev_auth = req
            .extensions_mut()
            .insert(AuthenticatedClient("valid-token-123".to_owned()));
        assert!(prev_auth.is_none());
        let client_id = extract_client_id(&req, &[]).expect("authenticated identity");
        assert_eq!(client_id, "key:valid-token-123");
    }

    #[test]
    fn test_exploit_rotating_unauthenticated_bearer_tokens_hits_same_ip_bucket_and_triggers_429() {
        let limiter = RateLimiter::new(60, 2);
        let attacker_ip = SocketAddr::from(([198, 51, 100, 99], 50000));

        for attempt in 1..=3 {
            let random_bearer = format!("Bearer attacker-random-uuid-{attempt}");
            let mut req = Request::builder()
                .uri("/v1/chat/completions")
                .header(AUTHORIZATION, random_bearer)
                .body(Body::empty())
                .expect("build request");
            let prev = req.extensions_mut().insert(ConnectInfo(attacker_ip));
            assert!(prev.is_none());

            let client_id = extract_client_id(&req, &[]).expect("unauth peer ip");
            assert_eq!(
                client_id, "ip:198.51.100.99",
                "Rotating unauthenticated Bearer headers must hit the same IP rate-limit bucket"
            );

            let check_res = limiter.check(&client_id);
            if attempt <= 2 {
                assert!(
                    check_res.is_ok(),
                    "Attempt {attempt} within burst should succeed"
                );
            } else {
                let retry_after = check_res.expect_err("Attempt 3 must exhaust IP bucket");
                let api_err = ApiError::rate_limited(
                    names::MSG_RATE_LIMIT_EXCEEDED,
                    Some(names::ERROR_CODE_RATE_LIMIT_EXCEEDED.to_owned()),
                    Some(retry_after),
                );
                let resp = api_err.into_response();
                assert_eq!(resp.status(), http::StatusCode::TOO_MANY_REQUESTS);
            }
        }
    }
}
