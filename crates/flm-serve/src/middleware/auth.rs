//! Bearer token authentication middleware.
//!
//! Enforces `docs/design/serve.md` (§6.7): constant-time token comparison for authorization.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    body::Body,
    extract::State,
    http::{Method, Request, header::AUTHORIZATION},
    middleware::Next,
    response::Response,
};

pub use crate::auth_keys::{AuthenticatedClient, constant_time_eq};
use crate::{error::ApiError, names, state::AppState};

const HEADER_X_GOOG_API_KEY: &str = "x-goog-api-key";
const HEADER_X_API_KEY: &str = "x-api-key";

/// Return `true` iff `route` matches one of the exact health/readiness probe route constants.
#[must_use]
pub fn is_exempt_route(route: &str) -> bool {
    matches!(
        route,
        names::PATH_HEALTH | names::PATH_HEALTHZ | names::PATH_READYZ | names::PATH_ROOT
    )
}

/// Return `true` iff Axum's router matched this request to one of the exempt probe routes (`SEC-F2`).
#[must_use]
pub fn is_exempt_matched_request<B>(req: &Request<B>) -> bool {
    req.extensions()
        .get::<axum::extract::MatchedPath>()
        .is_some_and(|matched| is_exempt_route(matched.as_str()))
}

fn ensure_valid_session_header<B>(req: &Request<B>) -> Result<(), ApiError> {
    if let Some(sid) = crate::api::chat::extract_validated_session_id_header(req.headers())? {
        tracing::trace!(session = %sid, "validated x-flm-session header in auth_middleware");
    }
    Ok(())
}

/// Axum middleware enforcing Bearer token authentication when configured.
///
/// When `api_key` is configured and the request presents a matching Bearer token,
/// inserts [`AuthenticatedClient`] into request extensions for downstream rate-limiting.
///
/// # Errors
/// Returns [`ApiError::Unauthorized`] if credentials are required but missing or invalid.
pub async fn auth_middleware(
    State(state): State<Arc<AppState>>,
    mut req: Request<Body>,
    next: Next,
) -> Result<Response, ApiError> {
    if req.extensions().get::<AuthenticatedClient>().is_some() {
        return Ok(next.run(req).await);
    }

    if state.config.insecure_no_auth && !crate::config::is_loopback_host(&state.config.host) {
        tracing::warn!(
            "INSECURE: Non-loopback server running without authentication; request allowed due to --insecure-no-auth"
        );
    }

    let key_ring = state.key_ring().map_err(|e| {
        tracing::error!("Invalid server key ring configuration: {e}");
        ApiError::unauthorized(names::MSG_INVALID_BEARER_TOKEN)
    })?;

    let is_unix_socket = req
        .extensions()
        .get::<crate::endpoint::TransportSource>()
        .is_some_and(|src| *src == crate::endpoint::TransportSource::UnixDomainSocket);

    if key_ring.is_empty() {
        if is_unix_socket
            && let Some(prev) = req
                .extensions_mut()
                .insert(AuthenticatedClient::unix_peer())
        {
            tracing::trace!(previous = %prev.0, "Replaced existing AuthenticatedClient extension");
        }
        if req.method() != Method::OPTIONS && !is_exempt_matched_request(&req) {
            ensure_valid_session_header(&req)?;
        }
        return Ok(next.run(req).await);
    }

    if req.method() == Method::OPTIONS
        || is_exempt_matched_request(&req)
        || req
            .uri()
            .path()
            .starts_with(crate::api::webhooks::PATH_WEBHOOKS_PREFIX)
    {
        return Ok(next.run(req).await);
    }

    let auth_header = match req.headers().get(AUTHORIZATION) {
        Some(h) => match h.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!("Authorization header contains non-ASCII characters: {err}");
                None
            }
        },
        None => None,
    };

    let alt_key_header = req
        .headers()
        .get(HEADER_X_GOOG_API_KEY)
        .or_else(|| req.headers().get(HEADER_X_API_KEY))
        .or_else(|| req.headers().get(crate::api::mcp::HEADER_X_MCP_TOKEN))
        .and_then(|h| match h.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "x-goog-api-key/x-api-key header contains non-ASCII characters");
                None
            }
        })
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if auth_header.is_none()
        && alt_key_header.is_none()
        && is_unix_socket
        && state.config.unix_socket_auth_policy.trusts_local_user()
    {
        ensure_valid_session_header(&req)?;
        if let Some(prev) = req
            .extensions_mut()
            .insert(AuthenticatedClient::unix_peer())
        {
            tracing::trace!(previous = %prev.0, "Replaced existing AuthenticatedClient extension");
        }
        return Ok(next.run(req).await);
    }

    let authenticated_client = auth_header
        .and_then(|header| {
            let trimmed = header.trim();
            let mut parts = trimmed.split_ascii_whitespace();
            if let (Some(prefix), Some(token)) = (parts.next(), parts.next())
                && prefix.eq_ignore_ascii_case(names::SCHEME_BEARER)
            {
                return key_ring.authenticate(token);
            }
            None
        })
        .or_else(|| alt_key_header.and_then(|token| key_ring.authenticate(token)));

    if let Some(client) = authenticated_client {
        ensure_valid_session_header(&req)?;
        if let Some(prev) = req.extensions_mut().insert(client) {
            tracing::trace!(previous = %prev.0, "Replaced existing AuthenticatedClient extension");
        }
        Ok(next.run(req).await)
    } else if req.uri().path().starts_with(crate::api::mcp::PATH_MCP)
        && crate::api::mcp::allows_mcp_handler_auth(&req, &state)
    {
        ensure_valid_session_header(&req)?;
        Ok(next.run(req).await)
    } else {
        Err(ApiError::unauthorized(names::MSG_INVALID_BEARER_TOKEN))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_time_eq_matches() {
        assert!(constant_time_eq(b"secret-token", b"secret-token"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn test_constant_time_eq_mismatches() {
        assert!(!constant_time_eq(b"secret-token", b"wrong-token"));
        assert!(!constant_time_eq(b"secret-token", b"secret-toke"));
        assert!(!constant_time_eq(b"secret-token", b"secret-token-extra"));
        assert!(!constant_time_eq(b"", b"token"));
    }

    #[test]
    fn test_is_exempt_route_exact_constants_only() {
        assert!(is_exempt_route("/health"));
        assert!(is_exempt_route("/healthz"));
        assert!(is_exempt_route("/readyz"));
        assert!(is_exempt_route("/"));

        // Non-canonical, trailing-slash, or traversal paths are never exempted without router match
        assert!(!is_exempt_route("/health/"));
        assert!(!is_exempt_route("//health"));
        assert!(!is_exempt_route("/health?foo=bar"));
        assert!(!is_exempt_route("/health/.."));
        assert!(!is_exempt_route("/health/../v1/models"));
        assert!(!is_exempt_route("/readyz/../v1/chat/completions"));
        assert!(!is_exempt_route("/v1/models/../../health"));
        assert!(!is_exempt_route("/health/../api/tags"));

        // Case confusion
        assert!(!is_exempt_route("/HEALTH"));
        assert!(!is_exempt_route("/Healthz"));

        // Regular non-exempt routes
        assert!(!is_exempt_route("/v1/models"));
        assert!(!is_exempt_route("/v1/chat/completions"));
    }

    #[test]
    fn test_bearer_prefix_case_insensitivity() {
        let expected = "my-secret-key-123";
        let valid_headers = [
            "Bearer my-secret-key-123",
            "bearer my-secret-key-123",
            "BEARER my-secret-key-123",
            "   Bearer   my-secret-key-123   ",
            "bEaReR my-secret-key-123",
        ];
        for header in valid_headers {
            let mut parts = header.trim().split_ascii_whitespace();
            let prefix = parts.next();
            let token = parts.next();
            assert!(prefix.is_some_and(|p| p.eq_ignore_ascii_case(names::SCHEME_BEARER)));
            assert!(token.is_some_and(|t| constant_time_eq(t.as_bytes(), expected.as_bytes())));
        }
    }
}
