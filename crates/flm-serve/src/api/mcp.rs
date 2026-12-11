//! Streamable HTTP JSON-RPC 2.0 MCP Server handler.
//!
//! Enforces `docs/agent/mcp.md` §3.1, §5.3:
//! - Routes `POST /mcp` to [`McpServerAdapter`], dispatching `initialize`, `tools/list`,
//!   `tools/call`, and `ping`.
//! - Enforces [`McpServerExposureScope`] (`disabled`, `unix_socket_only`, `loopback_only`, `general`).
//! - Enforces constant-time Bearer token authentication when configured or when scope is `general`.
//! - Isolates conversation scope per session using `mcp-session-id` or allocated `mcp_session_<uuid>`.

#![forbid(unsafe_code)]

use std::sync::{Arc, OnceLock, RwLock};

use axum::{
    Router,
    body::Body,
    extract::State,
    http::{HeaderMap, Request, Response, StatusCode, header},
    routing::post,
};
use flm_agent::{
    mcp::{
        McpServerAdapter,
        transport::jsonrpc::{JsonRpcError, JsonRpcId, JsonRpcRequest, JsonRpcResponse},
    },
    types::ConversationId,
};
use flm_config::mcp::{McpConfig, McpServerExposureScope};

use crate::{
    error::ApiError,
    state::{AppState, TrajectoryStoreAttachment},
};

/// Route path for the streamable HTTP MCP JSON-RPC server (`POST /mcp`).
pub const PATH_MCP: &str = "/mcp";

/// Header for extracting or returning the conversation-scoped MCP session ID (`mcp-session-id`).
pub const HEADER_MCP_SESSION_ID: &str = "mcp-session-id";

/// Alias header for extracting the conversation-scoped MCP session ID (`x-mcp-session-id`).
pub const HEADER_X_MCP_SESSION_ID: &str = "x-mcp-session-id";

/// Header for dedicated MCP auth token (`X-Mcp-Token`).
pub const HEADER_X_MCP_TOKEN: &str = "x-mcp-token";

/// JSON Content-Type wire header string.
pub const HEADER_CONTENT_TYPE_JSON: &str = "application/json";

/// Standard Bearer auth prefix with trailing space.
pub const PREFIX_BEARER: &str = "Bearer ";

/// Lowercase Bearer auth prefix with trailing space.
pub const PREFIX_BEARER_LOWER: &str = "bearer ";

/// Prefix used when allocating an isolated per-session conversation ID.
pub const PREFIX_SESSION_UUID: &str = "mcp_session_";

/// Error message returned when built-in MCP server is disabled (HTTP 403).
pub const MSG_MCP_DISABLED: &str =
    "MCP server exposure is disabled ([mcp].server_exposure_scope = \"disabled\")";

/// Error message returned when built-in MCP server is restricted to Unix domain sockets (HTTP 403).
pub const MSG_MCP_UNIX_SOCKET_ONLY: &str = "MCP server is restricted to Unix domain sockets ([mcp].server_exposure_scope = \"unix_socket_only\")";

/// Error message returned when built-in MCP server is restricted to loopback (HTTP 403).
pub const MSG_MCP_LOOPBACK_ONLY: &str = "MCP server is restricted to loopback (127.0.0.1 / ::1) and Unix domain sockets ([mcp].server_exposure_scope = \"loopback_only\")";

/// Error message returned when required MCP authentication token is missing (HTTP 401).
pub const MSG_MCP_UNAUTHORIZED_MISSING: &str =
    "Unauthorized: missing MCP server authentication token";

/// Error message returned when presented MCP authentication token is invalid (HTTP 401).
pub const MSG_MCP_UNAUTHORIZED_INVALID: &str =
    "Unauthorized: invalid MCP server authentication token";

/// Error message returned when request body is not valid JSON-RPC 2.0.
pub const MSG_MCP_JSON_PARSE_ERROR: &str = "Parse error: request body is not valid JSON-RPC 2.0";

/// JSON-RPC 2.0 parse error code.
pub const JSONRPC_CODE_PARSE_ERROR: i64 = -32700;

/// Fallback error message if internal response serialization fails.
pub const MSG_MCP_INTERNAL_ERROR: &str = "Internal Server Error in MCP JSON-RPC serialization";

static GLOBAL_MCP_CONFIG: OnceLock<RwLock<Option<McpConfig>>> = OnceLock::new();

/// Set or clear the global default [`McpConfig`] override used by tests and embedded runners.
pub fn set_global_mcp_config(config: Option<McpConfig>) {
    let cell = GLOBAL_MCP_CONFIG.get_or_init(|| RwLock::new(None));
    match cell.write() {
        Ok(mut guard) => {
            *guard = config;
        }
        Err(err) => {
            tracing::error!(error = %err, "Failed to acquire write lock on GLOBAL_MCP_CONFIG");
        }
    }
}

/// Constant-time string equality check to mitigate timing attacks on bearer tokens.
#[must_use]
pub fn constant_time_eq_str(expected: &str, presented: &str) -> bool {
    crate::auth_keys::constant_time_eq(expected.as_bytes(), presented.as_bytes())
}

/// Extract candidate MCP auth token from `Authorization: Bearer <token>` or `X-Mcp-Token: <token>`.
#[must_use]
pub fn extract_presented_token(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth_val) = headers.get(header::AUTHORIZATION)
        && let Ok(auth_str) = auth_val.to_str()
    {
        let trimmed = auth_str.trim();
        if let Some(token) = trimmed
            .strip_prefix(PREFIX_BEARER)
            .or_else(|| trimmed.strip_prefix(PREFIX_BEARER_LOWER))
        {
            let token_trimmed = token.trim();
            if !token_trimmed.is_empty() {
                return Some(token_trimmed);
            }
        }
    }
    if let Some(token_val) = headers.get(HEADER_X_MCP_TOKEN)
        && let Ok(token_str) = token_val.to_str()
    {
        let token_trimmed = token_str.trim();
        if !token_trimmed.is_empty() {
            return Some(token_trimmed);
        }
    }
    None
}

/// Resolve the active [`McpConfig`] from request extensions, application store, or global fallback.
#[must_use]
pub fn resolve_mcp_config(req: &Request<Body>, state: &AppState) -> McpConfig {
    if let Some(cfg) = req.extensions().get::<McpConfig>() {
        return cfg.clone();
    }
    if let Some(cfg) = req.extensions().get::<Arc<McpConfig>>() {
        return (**cfg).clone();
    }
    match &state.trajectory_store {
        TrajectoryStoreAttachment::Attached(app) => app.config_snapshot().mcp,
        TrajectoryStoreAttachment::NotAttached => {
            if let Some(cell) = GLOBAL_MCP_CONFIG.get()
                && let Ok(guard) = cell.read()
                && let Some(ref c) = *guard
            {
                return c.clone();
            }
            McpConfig::default()
        }
    }
}

/// Returns `true` when `handle_mcp` should evaluate its own `McpConfig` token/exposure rules
/// after `auth_middleware` did not match a `KeyRing` client.
#[must_use]
pub fn allows_mcp_handler_auth(req: &Request<Body>, state: &AppState) -> bool {
    let mcp_cfg = resolve_mcp_config(req, state);
    if mcp_cfg
        .server_auth_token
        .as_deref()
        .is_some_and(|t| !t.trim().is_empty())
    {
        return true;
    }
    if let Some(presented) = extract_presented_token(req.headers())
        && let Ok(ring) = state.key_ring()
        && let Some(authed) = ring.authenticate(presented)
        && ring
            .find_by_client(&authed)
            .is_some_and(|named| named.quota.allow_mcp)
    {
        return true;
    }
    state
        .key_ring()
        .is_ok_and(super::super::auth_keys::ApiKeyRing::is_empty)
        && mcp_cfg.server_exposure_scope != McpServerExposureScope::General
        && extract_presented_token(req.headers()).is_none()
}

/// Resolve the active [`McpServerAdapter`] from request extensions or application store.
#[must_use]
pub fn resolve_mcp_adapter(req: &Request<Body>, state: &AppState) -> Arc<McpServerAdapter> {
    if let Some(adapter) = req.extensions().get::<Arc<McpServerAdapter>>() {
        return Arc::clone(adapter);
    }
    match &state.trajectory_store {
        TrajectoryStoreAttachment::Attached(app) => {
            Arc::new(McpServerAdapter::from_ref(app.tools()))
        }
        TrajectoryStoreAttachment::NotAttached => {
            static DEFAULT_REGISTRY: OnceLock<Arc<flm_agent::registry::ToolRegistry>> =
                OnceLock::new();
            let reg = DEFAULT_REGISTRY.get_or_init(|| {
                let mut policy = flm_agent::policy::Policy::default_desktop();
                policy.auto_approve.clear();
                policy.auto_approve.insert(flm_agent::Permission::Pure);
                policy.set_active_workspace(None);
                Arc::new(flm_agent::registry::ToolRegistry::with_builtins(policy))
            });
            Arc::new(McpServerAdapter::from_ref(Arc::clone(reg)))
        }
    }
}

fn has_reverse_proxy_forwarding_header(headers: &HeaderMap) -> bool {
    const PROXY_HEADERS: &[&str] = &[
        "x-forwarded-for",
        "forwarded",
        "x-real-ip",
        "cf-connecting-ip",
        "true-client-ip",
    ];
    PROXY_HEADERS.iter().any(|name| headers.contains_key(*name))
}

fn is_loopback_origin(origin_raw: &str) -> bool {
    let Some((_scheme, host, _port)) = crate::cluster_tls::canonical_peer_origin(origin_raw) else {
        return false;
    };
    matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1")
}

fn is_loopback_host_header(raw_host: &str) -> bool {
    let trimmed = raw_host.trim();
    if trimmed.is_empty()
        || trimmed.contains('@')
        || trimmed.contains('\\')
        || trimmed.contains('/')
    {
        return false;
    }
    let host_only = if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((v6, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty()
            && after
                .strip_prefix(':')
                .is_none_or(|p| p.is_empty() || p.parse::<u16>().is_err())
        {
            return false;
        }
        v6
    } else if let Some((h, port_str)) = trimmed.split_once(':') {
        if port_str.is_empty() || port_str.contains(':') || port_str.parse::<u16>().is_err() {
            return false;
        }
        h
    } else {
        trimmed
    };
    crate::config::is_loopback_host(host_only)
}

fn has_verified_mcp_key_ring_client(req: &Request<Body>, state: &AppState) -> bool {
    if let Some(ext_client) = req
        .extensions()
        .get::<crate::auth_keys::AuthenticatedClient>()
        && let Ok(ring) = state.key_ring()
        && ring
            .find_by_client(ext_client)
            .is_some_and(|named| named.quota.allow_mcp)
    {
        return true;
    }
    if let Some(presented) = extract_presented_token(req.headers())
        && let Ok(ring) = state.key_ring()
        && let Some(authed) = ring.authenticate(presented)
        && ring
            .find_by_client(&authed)
            .is_some_and(|named| named.quota.allow_mcp)
    {
        return true;
    }
    false
}

fn enforce_mcp_csrf_and_key_scope(req: &Request<Body>, state: &AppState) -> Result<(), ApiError> {
    let headers = req.headers();
    let content_type_ok = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::trace!(error = %err, "non-UTF8 Content-Type on POST /mcp");
                None
            }
        })
        .is_some_and(|ct| {
            ct.trim()
                .to_ascii_lowercase()
                .starts_with(HEADER_CONTENT_TYPE_JSON)
        });
    if !content_type_ok {
        return Err(ApiError::forbidden(
            "POST /mcp requires Content-Type: application/json (CSRF protection)",
        ));
    }

    if let Some(raw_sec_site) = headers.get("sec-fetch-site") {
        let sec_site = raw_sec_site.to_str().map_err(|_err| {
            ApiError::forbidden(
                "Malformed non-UTF8 Sec-Fetch-Site header rejected on POST /mcp (CSRF protection)",
            )
        })?;
        let norm = sec_site.trim().to_ascii_lowercase();
        if norm != "same-origin" && norm != "none" {
            return Err(ApiError::forbidden(
                "Cross-site browser requests to POST /mcp are forbidden (CSRF protection)",
            ));
        }
    }

    if let Some(raw_origin) = headers.get(header::ORIGIN) {
        let origin = raw_origin.to_str().map_err(|_err| {
            ApiError::forbidden(
                "Malformed non-UTF8 Origin header rejected on POST /mcp (CSRF protection)",
            )
        })?;
        if extract_presented_token(headers).is_none() && !is_loopback_origin(origin) {
            return Err(ApiError::forbidden(
                "Untrusted Origin header rejected on unauthenticated POST /mcp (CSRF protection)",
            ));
        }
    }

    let ext_client = req
        .extensions()
        .get::<crate::auth_keys::AuthenticatedClient>();
    if !crate::api::flm::client_allows_mcp_or_scripts(state, ext_client) {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids invoking POST /mcp",
        ));
    }

    if let Some(presented) = extract_presented_token(headers)
        && let Ok(ring) = state.key_ring()
        && let Some(authed) = ring.authenticate(presented)
        && let Some(named) = ring.find_by_client(&authed)
        && !named.quota.allow_mcp
    {
        return Err(ApiError::forbidden(
            "API key policy (`allow_mcp = false`) forbids invoking POST /mcp",
        ));
    }

    Ok(())
}

fn enforce_mcp_exposure_and_auth(
    req: &Request<Body>,
    state: &AppState,
    mcp_cfg: &McpConfig,
) -> Result<(), ApiError> {
    enforce_mcp_csrf_and_key_scope(req, state)?;

    let is_unix_socket = req
        .extensions()
        .get::<crate::endpoint::TransportSource>()
        .is_some_and(|src| *src == crate::endpoint::TransportSource::UnixDomainSocket);

    let is_loopback = is_unix_socket || {
        if has_reverse_proxy_forwarding_header(req.headers()) {
            false
        } else if let Some(ci) = req
            .extensions()
            .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        {
            ci.0.ip().is_loopback()
        } else {
            false
        }
    };

    match mcp_cfg.server_exposure_scope {
        McpServerExposureScope::Disabled => {
            return Err(ApiError::forbidden(MSG_MCP_DISABLED));
        }
        McpServerExposureScope::UnixSocketOnly => {
            if !is_unix_socket {
                return Err(ApiError::forbidden(MSG_MCP_UNIX_SOCKET_ONLY));
            }
        }
        McpServerExposureScope::LoopbackOnly => {
            if !is_loopback {
                return Err(ApiError::forbidden(MSG_MCP_LOOPBACK_ONLY));
            }
            if !is_unix_socket {
                let host_str = match req.headers().get(header::HOST) {
                    Some(raw_host) => raw_host.to_str().map_err(|_err| {
                        ApiError::forbidden("Malformed non-UTF8 Host header rejected on POST /mcp")
                    })?,
                    None => req
                        .uri()
                        .authority()
                        .map(http::uri::Authority::as_str)
                        .ok_or_else(|| {
                            ApiError::forbidden(
                                "Missing Host header rejected on LoopbackOnly POST /mcp (DNS rebinding protection)",
                            )
                        })?,
                };
                if !is_loopback_host_header(host_str) {
                    return Err(ApiError::forbidden(
                        "Non-loopback Host header rejected on LoopbackOnly POST /mcp (DNS rebinding protection)",
                    ));
                }
            }
        }
        McpServerExposureScope::General => {}
    }

    if has_verified_mcp_key_ring_client(req, state) {
        return Ok(());
    }

    let configured_token = mcp_cfg
        .server_auth_token
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .or_else(|| {
            state
                .config
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|k| !k.is_empty())
        });

    let auth_enforced = mcp_cfg
        .server_auth_token
        .as_deref()
        .is_some_and(|t| !t.trim().is_empty())
        || mcp_cfg.server_exposure_scope == McpServerExposureScope::General;

    if auth_enforced {
        let Some(expected) = configured_token else {
            return Err(ApiError::unauthorized(MSG_MCP_UNAUTHORIZED_MISSING));
        };
        let Some(presented) = extract_presented_token(req.headers()) else {
            return Err(ApiError::unauthorized(MSG_MCP_UNAUTHORIZED_MISSING));
        };
        if !constant_time_eq_str(expected, presented) {
            return Err(ApiError::unauthorized(MSG_MCP_UNAUTHORIZED_INVALID));
        }
    }
    Ok(())
}

/// Handle incoming `POST /mcp` JSON-RPC 2.0 requests.
///
/// # Errors
/// Returns [`ApiError::Forbidden`] (HTTP 403) when rejected by exposure scope,
/// [`ApiError::Unauthorized`] (HTTP 401) when rejected by missing/invalid Bearer token,
/// or [`ApiError::BadRequest`] / [`ApiError::Internal`] on transport/decoding failures.
pub async fn handle_mcp(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Result<Response<Body>, ApiError> {
    let mcp_cfg = resolve_mcp_config(&req, &state);
    enforce_mcp_exposure_and_auth(&req, &state, &mcp_cfg)?;

    // Conversation-Scoped Session ID Resolution
    let session_id_str = req
        .headers()
        .get(HEADER_MCP_SESSION_ID)
        .or_else(|| req.headers().get(HEADER_X_MCP_SESSION_ID))
        .and_then(|h| match h.to_str() {
            Ok(s) => Some(s.trim().to_owned()),
            Err(err) => {
                tracing::debug!(error = %err, "mcp-session-id contains non-ASCII characters");
                None
            }
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("{PREFIX_SESSION_UUID}{}", uuid::Uuid::new_v4()));

    let session_conv_id = ConversationId::new(&session_id_str);
    let adapter = resolve_mcp_adapter(&req, &state);

    // Request Body Read & JSON-RPC Dispatch
    let (_parts, body) = req.into_parts();
    let body_bytes = axum::body::to_bytes(body, state.config.max_body_bytes)
        .await
        .map_err(|err| ApiError::bad_request(err.to_string()))?;

    let rpc_req: JsonRpcRequest = match serde_json::from_slice(&body_bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            let has_id_field = match serde_json::from_slice::<serde_json::Value>(&body_bytes) {
                Ok(val) => val.as_object().is_some_and(|obj| obj.contains_key("id")),
                Err(val_err) => {
                    tracing::debug!(error = %val_err, "MCP request body is not valid JSON");
                    false
                }
            };
            if !has_id_field {
                match serde_json::from_slice::<
                    flm_agent::mcp::transport::jsonrpc::JsonRpcNotification,
                >(&body_bytes)
                {
                    Ok(notif)
                        if notif.jsonrpc == flm_agent::mcp::transport::jsonrpc::JSONRPC_VERSION
                            && !notif.method.trim().is_empty() =>
                    {
                        return Response::builder()
                            .status(StatusCode::ACCEPTED)
                            .header(HEADER_MCP_SESSION_ID, session_id_str)
                            .body(Body::empty())
                            .map_err(|build_err| {
                                ApiError::internal(build_err.to_string(), "mcp_response_build")
                            });
                    }
                    Ok(_) => {}
                    Err(notif_err) => {
                        tracing::debug!(error = %notif_err, "MCP body is neither JsonRpcRequest nor JsonRpcNotification");
                    }
                }
            }
            let parse_failure = JsonRpcResponse::failure(
                None::<JsonRpcId>,
                JsonRpcError::new(
                    JSONRPC_CODE_PARSE_ERROR,
                    format!("{MSG_MCP_JSON_PARSE_ERROR}: {err}"),
                ),
            );
            let resp_bytes = serde_json::to_vec(&parse_failure)
                .map_err(|ser_err| ApiError::internal(ser_err.to_string(), "mcp_serialization"))?;
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, HEADER_CONTENT_TYPE_JSON)
                .header(HEADER_MCP_SESSION_ID, session_id_str)
                .body(Body::from(resp_bytes))
                .map_err(|build_err| {
                    ApiError::internal(build_err.to_string(), "mcp_response_build")
                });
        }
    };

    let rpc_resp = adapter
        .handle_jsonrpc_request_scoped(&rpc_req, Some(&session_conv_id))
        .await;

    let resp_bytes = serde_json::to_vec(&rpc_resp)
        .map_err(|ser_err| ApiError::internal(ser_err.to_string(), "mcp_serialization"))?;

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, HEADER_CONTENT_TYPE_JSON)
        .header(HEADER_MCP_SESSION_ID, session_id_str)
        .body(Body::from(resp_bytes))
        .map_err(|build_err| ApiError::internal(build_err.to_string(), "mcp_response_build"))
}

/// Construct the Axum router for the `POST /mcp` JSON-RPC endpoint.
pub fn mcp_routes() -> Router<Arc<AppState>> {
    Router::new().route(PATH_MCP, post(handle_mcp))
}
