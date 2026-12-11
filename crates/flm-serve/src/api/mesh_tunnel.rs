//! Outbound NAT-traversing Reverse MCP Tunnel routes for `flm-serve` (`docs/design/personal_assistant_and_channels.md` §4.1–§4.2, `L138.C.1`).
//!
//! Exposes `POST /v1/flm/mesh/register`, `GET /v1/flm/mesh/tunnel`, and `POST /v1/flm/mesh/respond`
//! so mobile/roaming peripheral nodes behind NAT or cellular firewalls can dial out to a home
//! `flm-serve` instance, register their safe `HostDeviceBridge` tools (`Permission::Dangerous`
//! stripped), and service incoming `tools/call` JSON-RPC 2.0 requests over a persistent SSE stream.

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    convert::Infallible,
    sync::{Arc, OnceLock},
    time::Duration,
};

use axum::{
    Json, Router,
    extract::{Query, State},
    http::{HeaderMap, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use flm_agent::mcp::{
    MESH_ROUTE_REGISTER, MESH_ROUTE_RESPOND, MESH_ROUTE_TUNNEL, MeshTunnelRegisterRequest,
    MeshTunnelRespondRequest, ReverseMcpTunnelHub,
};
use flm_chat::universal_mesh::mesh_reverse_tunnel_router;

use crate::{api::ollama::FlatErrorBody, state::AppState};

const MSG_MISSING_MESH_AUTH_TOKEN: &str = "Unauthorized: missing mesh tunnel auth token";
const MSG_INVALID_MESH_AUTH_TOKEN: &str = "Unauthorized: invalid mesh tunnel auth token";
const MSG_MESH_KEYRING_UNAVAILABLE: &str =
    "Unauthorized: server API key ring failed validation; mesh tunnel closed";
const MSG_MESH_MCP_FORBIDDEN: &str =
    "Forbidden: API key policy (`allow_mcp = false`) forbids mesh tunnel endpoints";
const MSG_MISSING_NODE_QUERY: &str = "missing ?node=<slug> query parameter";
const QUERY_KEY_NODE: &str = "node";
const QUERY_KEY_TOKEN: &str = "token";

static GLOBAL_MESH_TUNNEL_HUB: OnceLock<Arc<ReverseMcpTunnelHub>> = OnceLock::new();

/// Returns the process-wide shared [`ReverseMcpTunnelHub`] instance for `flm-serve` (`L138.C.1`).
#[must_use]
pub fn global_mesh_tunnel_hub() -> Arc<ReverseMcpTunnelHub> {
    Arc::clone(GLOBAL_MESH_TUNNEL_HUB.get_or_init(ReverseMcpTunnelHub::new))
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(header::AUTHORIZATION)?;
    match raw.to_str() {
        Ok(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "ignoring non-UTF-8 Authorization header on mesh tunnel");
            None
        }
    }
}

fn mesh_error_response(status: StatusCode, message: &str) -> Response {
    (status, Json(FlatErrorBody { error: message })).into_response()
}

fn verify_mesh_state_auth(
    state: &AppState,
    hub: &ReverseMcpTunnelHub,
    ext_client: Option<&crate::auth_keys::AuthenticatedClient>,
    presented_token: Option<&str>,
) -> Option<Response> {
    if let Some(c) = ext_client
        && !crate::api::flm::client_allows_mcp_or_scripts(state, Some(c))
    {
        return Some(mesh_error_response(
            StatusCode::FORBIDDEN,
            MSG_MESH_MCP_FORBIDDEN,
        ));
    }
    let ring = match state.key_ring() {
        Ok(ring) => ring,
        Err(err) => {
            tracing::warn!(error = %err, "state.key_ring() failed in verify_mesh_state_auth; failing closed");
            return Some(mesh_error_response(
                StatusCode::UNAUTHORIZED,
                MSG_MESH_KEYRING_UNAVAILABLE,
            ));
        }
    };
    if hub.expected_auth_token().is_some() {
        if let Some(raw) = presented_token.map(str::trim).filter(|s| !s.is_empty()) {
            let token = raw
                .strip_prefix("Bearer ")
                .or_else(|| raw.strip_prefix("bearer "))
                .map_or(raw, str::trim);
            if let Some(authed) = ring.authenticate(token)
                && !crate::api::flm::client_allows_mcp_or_scripts(state, Some(&authed))
            {
                return Some(mesh_error_response(
                    StatusCode::FORBIDDEN,
                    MSG_MESH_MCP_FORBIDDEN,
                ));
            }
        }
        return None;
    }
    if ring.is_empty() {
        if !crate::api::flm::client_allows_mcp_or_scripts(state, ext_client) {
            return Some(mesh_error_response(
                StatusCode::FORBIDDEN,
                MSG_MESH_MCP_FORBIDDEN,
            ));
        }
        return None;
    }
    let Some(raw) = presented_token.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(mesh_error_response(
            StatusCode::UNAUTHORIZED,
            MSG_MISSING_MESH_AUTH_TOKEN,
        ));
    };
    let token = raw
        .strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .map_or(raw, str::trim);
    let Some(authed_client) = ring.authenticate(token) else {
        return Some(mesh_error_response(
            StatusCode::UNAUTHORIZED,
            MSG_INVALID_MESH_AUTH_TOKEN,
        ));
    };
    if !crate::api::flm::client_allows_mcp_or_scripts(state, Some(&authed_client)) {
        return Some(mesh_error_response(
            StatusCode::FORBIDDEN,
            MSG_MESH_MCP_FORBIDDEN,
        ));
    }
    None
}

/// Axum handler for `POST /v1/flm/mesh/register` (`L138.C.1`).
pub async fn handle_mesh_register(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: HeaderMap,
    Json(mut req): Json<MeshTunnelRegisterRequest>,
) -> Response {
    if req.auth_token.is_none() {
        req.auth_token = extract_bearer_token(&headers);
    }
    let hub = global_mesh_tunnel_hub();
    let ext_client = client.as_ref().map(|axum::Extension(c)| c);
    if let Some(unauth) =
        verify_mesh_state_auth(&state, &hub, ext_client, req.auth_token.as_deref())
    {
        return unauth;
    }
    match hub.register_node(req) {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(err) => mesh_error_response(StatusCode::BAD_REQUEST, &err.to_string()),
    }
}

/// Axum handler for `GET /v1/flm/mesh/tunnel?node=<slug>` (`L138.C.1`).
pub async fn handle_mesh_tunnel_sse<S: std::hash::BuildHasher + Send + 'static>(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: HeaderMap,
    Query(params): Query<HashMap<String, String, S>>,
) -> Response {
    let Some(node_slug) = params.get(QUERY_KEY_NODE) else {
        return mesh_error_response(StatusCode::BAD_REQUEST, MSG_MISSING_NODE_QUERY);
    };
    let token = extract_bearer_token(&headers).or_else(|| params.get(QUERY_KEY_TOKEN).cloned());
    let hub = global_mesh_tunnel_hub();
    let ext_client = client.as_ref().map(|axum::Extension(c)| c);
    if let Some(unauth) = verify_mesh_state_auth(&state, &hub, ext_client, token.as_deref()) {
        return unauth;
    }
    let rx = match hub.open_tunnel_stream(node_slug, token.as_deref()) {
        Ok(rx) => rx,
        Err(err) => {
            return mesh_error_response(StatusCode::UNAUTHORIZED, &err.to_string());
        }
    };
    let stream = futures::stream::unfold(rx, |mut receiver| async move {
        let req = receiver.recv().await?;
        let payload = serde_json::to_string(&req).unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed serializing mesh tunnel JsonRpcRequest");
            "{}".to_owned()
        });
        Some((
            Ok::<Event, Infallible>(Event::default().data(payload)),
            receiver,
        ))
    });
    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keepalive"),
        )
        .into_response()
}

/// Axum handler for `POST /v1/flm/mesh/respond` (`L138.C.1`).
pub async fn handle_mesh_respond(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: HeaderMap,
    Json(mut payload): Json<MeshTunnelRespondRequest>,
) -> Response {
    if payload.auth_token.is_none() {
        payload.auth_token = extract_bearer_token(&headers);
    }
    let hub = global_mesh_tunnel_hub();
    let ext_client = client.as_ref().map(|axum::Extension(c)| c);
    if let Some(unauth) =
        verify_mesh_state_auth(&state, &hub, ext_client, payload.auth_token.as_deref())
    {
        return unauth;
    }
    match hub.submit_response(payload) {
        Ok(ack) => (StatusCode::OK, Json(ack)).into_response(),
        Err(err) => mesh_error_response(StatusCode::BAD_REQUEST, &err.to_string()),
    }
}

/// Returns the [`Router<Arc<AppState>>`] mounting `POST /v1/flm/mesh/register`,
/// `GET /v1/flm/mesh/tunnel`, and `POST /v1/flm/mesh/respond` (`L138.C.1`).
pub fn mesh_tunnel_routes() -> Router<Arc<AppState>> {
    Router::new()
        .route(MESH_ROUTE_REGISTER, post(handle_mesh_register))
        .route(
            MESH_ROUTE_TUNNEL,
            get(handle_mesh_tunnel_sse::<std::collections::hash_map::RandomState>),
        )
        .route(MESH_ROUTE_RESPOND, post(handle_mesh_respond))
}

/// Returns a standalone [`Router`] backed by a dedicated [`ReverseMcpTunnelHub`] (`L138.C.1`).
pub fn mesh_tunnel_router_with_hub(hub: Arc<ReverseMcpTunnelHub>) -> Router {
    mesh_reverse_tunnel_router(hub)
}
