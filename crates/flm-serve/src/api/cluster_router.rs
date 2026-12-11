//! NVIDIA `PAIR`-style transparent cluster request router, 64-bit FNV-1a prefix-affinity
//! hashing, and `1`-hop HTTP/SSE forwarding (`docs/design/serve.md` §16.17.2, `L162.B.2`).

#![forbid(unsafe_code)]

use std::{sync::OnceLock, time::Duration};

use axum::{
    body::Body,
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header},
    response::Response,
};
use flm_config::placement::ClusterRoutingMode;

use crate::{
    api::dto::{ChatCompletionRequest, Role},
    cluster_pool::{
        ClusterPeerLiveState, FLM_HOP_ONE_VALUE, LOCAL_CLUSTER_NODE_SLUG,
        ensure_rustls_crypto_provider, normalize_cluster_model_id, resolve_peer_bearer_token,
    },
    error::ApiError,
    names,
    state::AppState,
};

/// 64-bit FNV-1a initial offset basis (`0xcbf29ce484222325`).
pub const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// 64-bit FNV-1a prime multiplier (`0x00000100000001b3`).
pub const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;

/// Default timeout (`2 minutes`) for forwarded cluster inference requests (`L162.B.2`).
pub const DEFAULT_CLUSTER_FORWARD_TIMEOUT: Duration = Duration::from_mins(2);

/// Maximum number of leading prompt bytes hashed for legacy `/v1/completions` prefix affinity.
const MAX_COMPLETION_PREFIX_HASH_BYTES: usize = 256;

/// Domain tag mixed into FNV-1a when hashing an explicit `x-flm-prefix-group` header.
const TAG_PREFIX_GROUP: &[u8] = b"flm:prefix_group:";

/// Domain tag mixed into FNV-1a when hashing leading system/developer messages.
const TAG_CHAT_SYSTEM: &[u8] = b"flm:chat_system:";

/// Domain tag mixed into FNV-1a when hashing tool declarations.
const TAG_CHAT_TOOLS: &[u8] = b"flm:chat_tools:";

/// Domain tag mixed into FNV-1a when hashing a `/v1/completions` prompt prefix.
const TAG_COMPLETION_PROMPT: &[u8] = b"flm:completion_prompt:";

static CLUSTER_FORWARD_HTTP_CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();

fn forward_http_client() -> Result<&'static reqwest::Client, ApiError> {
    CLUSTER_FORWARD_HTTP_CLIENT
        .get_or_init(|| {
            ensure_rustls_crypto_provider();
            reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(crate::cluster_pool::DEFAULT_CLUSTER_PEER_PROBE_TIMEOUT)
                .build()
                .map_err(|err| {
                    tracing::error!(
                        error = %err,
                        "Failed building timed cluster forwarding reqwest::Client"
                    );
                    format!("Failed building cluster forwarding HTTP client: {err}")
                })
        })
        .as_ref()
        .map_err(|reason| ApiError::internal(reason.clone(), names::ERROR_TYPE_SERVER))
}

/// Updates an existing 64-bit FNV-1a hash state with `bytes`.
#[must_use]
pub const fn fnv1a_64_update(mut hash: u64, mut bytes: &[u8]) -> u64 {
    while let [byte, rest @ ..] = bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
        bytes = rest;
    }
    hash
}

/// Computes the deterministic 64-bit FNV-1a hash of `bytes`.
#[must_use]
pub const fn fnv1a_64_hash_bytes(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET_BASIS, bytes)
}

fn extract_prefix_group_header(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(names::HEADER_FLM_PREFIX_GROUP)?;
    match raw.to_str() {
        Ok(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        }
        Err(err) => {
            tracing::debug!(error = %err, "Ignoring non-UTF-8 x-flm-prefix-group header");
            None
        }
    }
}

/// Computes a 64-bit FNV-1a prefix hash for a [`ChatCompletionRequest`] (`L162.B.2`).
///
/// Priority:
/// 1. Explicit `x-flm-prefix-group` request header if present and non-empty.
/// 2. Leading `system` / `developer` messages (`Role::System`) plus serialized `request.tools`.
/// 3. `None` if neither an explicit prefix group nor any leading system/tool context is present.
#[must_use]
pub fn compute_chat_prefix_hash(
    headers: &HeaderMap,
    request: &ChatCompletionRequest,
) -> Option<u64> {
    if let Some(group) = extract_prefix_group_header(headers) {
        let hash = fnv1a_64_update(FNV1A_64_OFFSET_BASIS, TAG_PREFIX_GROUP);
        return Some(fnv1a_64_update(hash, group.as_bytes()));
    }

    let mut hash = FNV1A_64_OFFSET_BASIS;
    let mut contributed = false;

    for msg in request
        .messages
        .iter()
        .take_while(|m| m.role == Role::System)
    {
        if let Some(text) = msg.text() {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                hash = fnv1a_64_update(hash, TAG_CHAT_SYSTEM);
                hash = fnv1a_64_update(hash, trimmed.as_bytes());
                hash = fnv1a_64_update(hash, &[0]);
                contributed = true;
            }
        }
    }

    if let Some(ref tools) = request.tools
        && !tools.is_empty()
        && let Ok(serialized_tools) = serde_json::to_string(tools)
    {
        hash = fnv1a_64_update(hash, TAG_CHAT_TOOLS);
        hash = fnv1a_64_update(hash, serialized_tools.as_bytes());
        contributed = true;
    }

    contributed.then_some(hash)
}

/// Computes a 64-bit FNV-1a prefix hash for a `/v1/completions` request (`L162.B.2`).
///
/// Uses `x-flm-prefix-group` when present, or hashes up to the first 256 UTF-8 bytes of `prompt_text`.
#[must_use]
pub fn compute_completion_prefix_hash(headers: &HeaderMap, prompt_text: &str) -> Option<u64> {
    if let Some(group) = extract_prefix_group_header(headers) {
        let hash = fnv1a_64_update(FNV1A_64_OFFSET_BASIS, TAG_PREFIX_GROUP);
        return Some(fnv1a_64_update(hash, group.as_bytes()));
    }
    let trimmed = prompt_text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let end = trimmed.floor_char_boundary(MAX_COMPLETION_PREFIX_HASH_BYTES.min(trimmed.len()));
    let prefix_slice = trimmed.as_bytes().get(..end).unwrap_or(trimmed.as_bytes());
    let hash = fnv1a_64_update(FNV1A_64_OFFSET_BASIS, TAG_COMPLETION_PROMPT);
    Some(fnv1a_64_update(hash, prefix_slice))
}

/// Routing target decision returned by [`select_cluster_route_target`] (`L162.B.2`).
#[derive(Debug, Clone, PartialEq)]
pub enum ClusterRouteDecision {
    /// Execute the request in-process on the local `flm-serve` backend (`x-flm-routed-node: local`).
    ExecuteLocal,
    /// Forward the request `1`-hop to the selected remote peer (`x-flm-routed-node: <peer_slug>`).
    ForwardToPeer(Box<ClusterPeerLiveState>),
}

/// Evaluates cluster routing rules (loop guard, model availability, prefix-cache affinity, and
/// least-loaded queue spillover) to choose between local execution and `1`-hop peer forwarding (`L162.B.2`).
///
/// # Errors
/// Returns [`ApiError::NotFound`] when the requested model is not hosted locally and either
/// `x-flm-hop` prevents forwarding or no healthy paired peer hosts the model.
pub async fn select_cluster_route_target(
    state: &AppState,
    headers: &HeaderMap,
    requested_model: Option<&str>,
    prefix_hash: Option<u64>,
) -> Result<ClusterRouteDecision, ApiError> {
    let local_model = state.backend.model_name();
    let req_model = requested_model.map(str::trim).filter(|s| !s.is_empty());
    let local_hosts_model = req_model
        .is_none_or(|m| normalize_cluster_model_id(m) == normalize_cluster_model_id(local_model));
    let has_routing_peers = state.cluster_pool.has_routing_peers();

    // 1. 1-hop loop prevention: requests carrying `x-flm-hop` never forward to another peer.
    if headers.contains_key(names::HEADER_FLM_HOP) {
        if !local_hosts_model {
            let wanted = req_model.unwrap_or("");
            return Err(ApiError::not_found(format!(
                "Model '{wanted}' is not hosted on local node '{local_model}' ({} loop guard active)",
                names::HEADER_FLM_HOP
            )));
        }
        return Ok(ClusterRouteDecision::ExecuteLocal);
    }

    // 2. If routing mode is explicitly pipeline-only or no routing peers are configured, run locally.
    if state.cluster_pool.routing_mode() == ClusterRoutingMode::LayerRangePipeline
        || !has_routing_peers
    {
        return Ok(ClusterRouteDecision::ExecuteLocal);
    }

    // 3. Refresh peer health, hosted models, and queue load (bounded by TTL cache).
    let peers = state.cluster_pool.refresh_peers_cached().await;
    let candidates: Vec<&ClusterPeerLiveState> = peers
        .iter()
        .filter(|p| p.is_routing_candidate() && req_model.is_none_or(|m| p.hosts_model(m)))
        .collect();

    // Rule (a): Model Availability — requested model is not hosted locally.
    if !local_hosts_model {
        if let Some(hash) = prefix_hash
            && let Some(aff_slug) = state.cluster_pool.lookup_prefix_affinity(hash)
            && let Some(warm_peer) = candidates
                .iter()
                .copied()
                .find(|p| p.slug() == aff_slug && p.active_requests == 0)
        {
            state
                .cluster_pool
                .record_prefix_affinity(hash, warm_peer.slug().to_owned());
            return Ok(ClusterRouteDecision::ForwardToPeer(Box::new(
                warm_peer.clone(),
            )));
        }

        if let Some(best_peer) = candidates.into_iter().min_by_key(|p| p.total_load()) {
            if let Some(hash) = prefix_hash {
                state
                    .cluster_pool
                    .record_prefix_affinity(hash, best_peer.slug().to_owned());
            }
            return Ok(ClusterRouteDecision::ForwardToPeer(Box::new(
                best_peer.clone(),
            )));
        }

        let wanted = req_model.unwrap_or("");
        return Err(ApiError::not_found(format!(
            "Model '{wanted}' not found on local node ('{local_model}') or any healthy cluster peer"
        )));
    }

    let local_active = state.active_requests_count();
    let local_load = local_active.saturating_add(state.queue_depth());

    // Rule (b): Prefix-Cache Affinity — stick to the warm node when that node is idle (`active_requests == 0`).
    if let Some(hash) = prefix_hash
        && let Some(aff_slug) = state.cluster_pool.lookup_prefix_affinity(hash)
    {
        if aff_slug == LOCAL_CLUSTER_NODE_SLUG && local_active == 0 {
            state
                .cluster_pool
                .record_prefix_affinity(hash, LOCAL_CLUSTER_NODE_SLUG.to_owned());
            return Ok(ClusterRouteDecision::ExecuteLocal);
        }
        if let Some(warm_peer) = candidates
            .iter()
            .copied()
            .find(|p| p.slug() == aff_slug && p.active_requests == 0)
        {
            state
                .cluster_pool
                .record_prefix_affinity(hash, warm_peer.slug().to_owned());
            return Ok(ClusterRouteDecision::ForwardToPeer(Box::new(
                warm_peer.clone(),
            )));
        }
    }

    // Rule (c): Least-Loaded Spillover — when local is busy (`local_load > 0`), spill over to a less-loaded peer.
    if local_load == 0 {
        if let Some(hash) = prefix_hash {
            state
                .cluster_pool
                .record_prefix_affinity(hash, LOCAL_CLUSTER_NODE_SLUG.to_owned());
        }
        return Ok(ClusterRouteDecision::ExecuteLocal);
    }

    if let Some(best_peer) = candidates.into_iter().min_by_key(|p| p.total_load())
        && best_peer.total_load() < local_load
    {
        if let Some(hash) = prefix_hash {
            state
                .cluster_pool
                .record_prefix_affinity(hash, best_peer.slug().to_owned());
        }
        return Ok(ClusterRouteDecision::ForwardToPeer(Box::new(
            best_peer.clone(),
        )));
    }

    if let Some(hash) = prefix_hash {
        state
            .cluster_pool
            .record_prefix_affinity(hash, LOCAL_CLUSTER_NODE_SLUG.to_owned());
    }
    Ok(ClusterRouteDecision::ExecuteLocal)
}

/// Stamps `x-flm-routed-node: <node_slug>` onto an outgoing HTTP [`Response`] (`L162.B.2`).
pub fn stamp_routed_node_header(resp: &mut Response, node_slug: &str) {
    let header_name = HeaderName::from_static(names::HEADER_FLM_ROUTED_NODE);
    match HeaderValue::from_str(node_slug) {
        Ok(val) => {
            resp.headers_mut().insert(header_name, val);
        }
        Err(err) => {
            tracing::warn!(
                node_slug,
                error = %err,
                "Invalid header value for x-flm-routed-node; falling back to 'local'"
            );
            resp.headers_mut().insert(
                header_name,
                HeaderValue::from_static(LOCAL_CLUSTER_NODE_SLUG),
            );
        }
    }
}

/// Forwards a JSON or SSE inference request `1`-hop to `peer`, attaching `x-flm-hop: 1` and
/// stamping `x-flm-routed-node: <peer.slug()>` on the returned [`Response`] (`L162.B.2`).
///
/// # Errors
/// Returns [`ApiError`] if serialization fails, the peer cannot be reached, or response reading fails.
pub async fn forward_request_to_cluster_peer(
    peer: &ClusterPeerLiveState,
    path: &str,
    headers: &HeaderMap,
    body_json: &serde_json::Value,
    is_stream: bool,
) -> Result<Response, ApiError> {
    let base = peer.config.url.trim_end_matches('/');
    let subpath = path.trim_start_matches('/');
    let url = format!("{base}/{subpath}");

    let payload_bytes = serde_json::to_vec(body_json).map_err(|err| {
        ApiError::internal(
            format!("Failed to serialize cluster forwarded request JSON: {err}"),
            names::ERROR_TYPE_SERVER,
        )
    })?;

    let peer_token = resolve_peer_bearer_token(&peer.config);
    crate::cluster_tls::validate_cluster_peer_transport(
        &peer.config.url,
        peer.config.tls_cert_fp.as_deref(),
        peer_token.is_some(),
    )
    .map_err(|err| ApiError::internal(err, names::ERROR_TYPE_SERVER))?;

    let pinned_client_holder: Option<reqwest::Client> = match peer.config.tls_cert_fp.as_deref() {
        Some(fp) => Some(
            crate::cluster_tls::build_pinned_peer_http_client(
                fp,
                crate::cluster_pool::DEFAULT_CLUSTER_PEER_PROBE_TIMEOUT,
                None,
            )
            .map_err(|err| ApiError::internal(err, names::ERROR_TYPE_SERVER))?,
        ),
        None => None,
    };
    let active_client = match pinned_client_holder.as_ref() {
        Some(client) => client,
        None => forward_http_client()?,
    };

    let mut req_builder = active_client
        .post(&url)
        .header(names::HEADER_CONTENT_TYPE, names::MIME_APPLICATION_JSON)
        .header(names::HEADER_FLM_HOP, FLM_HOP_ONE_VALUE);

    for forwarded_header in [
        names::HEADER_X_REQUEST_ID,
        names::HEADER_FLM_SESSION,
        names::HEADER_FLM_PREFIX_GROUP,
        names::HEADER_FLM_PRIORITY,
        crate::api::chat_stream::HEADER_LAST_EVENT_ID,
        crate::api::replay_hub::HEADER_RESUME_COMPLETION_ID,
        crate::api::chat_stream::HEADER_COMPLETION_ID,
        crate::api::chat_stream::HEADER_STREAM_ID,
    ] {
        if let Some(val) = headers.get(forwarded_header)
            && let Ok(val_str) = val.to_str()
        {
            req_builder = req_builder.header(forwarded_header, val_str);
        }
    }

    if let Some(peer_token) = peer_token {
        req_builder = req_builder.header(
            names::HEADER_AUTHORIZATION,
            format!("{}{peer_token}", names::HEADER_BEARER_PREFIX),
        );
    }

    let send_res = tokio::time::timeout(
        DEFAULT_CLUSTER_FORWARD_TIMEOUT,
        req_builder.body(payload_bytes).send(),
    )
    .await
    .map_err(|elapsed| {
        ApiError::internal(
            format!(
                "Cluster peer '{}' ({url}) header timeout after {:?}: {elapsed}",
                peer.slug(),
                DEFAULT_CLUSTER_FORWARD_TIMEOUT
            ),
            names::ERROR_TYPE_SERVER,
        )
    })?;
    let upstream_resp = send_res.map_err(|err| {
        ApiError::internal(
            format!(
                "Cluster peer '{}' ({url}) request failed: {err}",
                peer.slug()
            ),
            names::ERROR_TYPE_SERVER,
        )
    })?;

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let upstream_headers = upstream_resp.headers().clone();
    let is_sse_content = upstream_headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s.to_ascii_lowercase()),
            Err(err) => {
                tracing::debug!(error = %err, "Ignoring non-UTF-8 content-type from cluster peer");
                None
            }
        })
        .is_some_and(|ct| ct.contains(names::MIME_TEXT_EVENT_STREAM));

    let mut response = if (is_stream || is_sse_content) && status.is_success() {
        use futures::StreamExt;
        let raw_stream = upstream_resp.bytes_stream();
        let activity_stream = futures::stream::unfold(raw_stream, |mut s| async move {
            match tokio::time::timeout(DEFAULT_CLUSTER_FORWARD_TIMEOUT, s.next()).await {
                Ok(Some(Ok(chunk))) => Some((Ok::<_, std::io::Error>(chunk), s)),
                Ok(Some(Err(err))) => Some((Err(std::io::Error::other(err.to_string())), s)),
                Ok(None) => None,
                Err(elapsed) => Some((
                    Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!("cluster peer SSE stream idle timeout: {elapsed}"),
                    )),
                    s,
                )),
            }
        });
        let mut resp = Response::new(Body::from_stream(activity_stream));
        *resp.status_mut() = status;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static(names::MIME_TEXT_EVENT_STREAM),
        );
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static(names::MIME_CACHE_CONTROL_NO_CACHE),
        );
        resp
    } else {
        let body_bytes =
            tokio::time::timeout(DEFAULT_CLUSTER_FORWARD_TIMEOUT, upstream_resp.bytes())
                .await
                .map_err(|elapsed| {
                    ApiError::internal(
                        format!(
                            "Cluster peer '{}' response body timed out: {elapsed}",
                            peer.slug()
                        ),
                        names::ERROR_TYPE_SERVER,
                    )
                })?
                .map_err(|err| {
                    ApiError::internal(
                        format!(
                            "Failed reading response body from cluster peer '{}': {err}",
                            peer.slug()
                        ),
                        names::ERROR_TYPE_SERVER,
                    )
                })?;
        let mut resp = Response::new(Body::from(body_bytes));
        *resp.status_mut() = status;
        if let Some(ct) = upstream_headers.get(header::CONTENT_TYPE)
            && let Ok(hv) = HeaderValue::from_bytes(ct.as_bytes())
        {
            resp.headers_mut().insert(header::CONTENT_TYPE, hv);
        } else {
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static(names::MIME_APPLICATION_JSON),
            );
        }
        resp
    };

    for passthrough_key in [
        names::HEADER_X_REQUEST_ID,
        names::HEADER_FLM_CACHED_TOKENS,
        crate::api::chat_stream::HEADER_COMPLETION_ID,
        crate::api::chat_stream::HEADER_STREAM_ID,
    ] {
        if let Some(val) = upstream_headers.get(passthrough_key)
            && let Ok(name) = HeaderName::from_bytes(passthrough_key.as_bytes())
            && let Ok(hv) = HeaderValue::from_bytes(val.as_bytes())
        {
            response.headers_mut().insert(name, hv);
        }
    }

    stamp_routed_node_header(&mut response, peer.slug());
    Ok(response)
}

/// Forwards a cluster request to `primary_peer`, failing over to remaining healthy candidate
/// peers or local execution (`Ok(None)`) if `primary_peer` fails at transport level (`L162.B.2`).
///
/// # Errors
/// Returns [`ApiError`] if all candidate peers fail and the local node does not host `requested_model`.
pub async fn forward_or_failover_cluster_request(
    state: &AppState,
    primary_peer: &ClusterPeerLiveState,
    requested_model: Option<&str>,
    path: &str,
    headers: &HeaderMap,
    body_json: &serde_json::Value,
    is_stream: bool,
) -> Result<Option<Response>, ApiError> {
    let mut primary_error_resp: Option<Response> = None;
    let mut primary_transport_err: Option<ApiError> = None;

    match forward_request_to_cluster_peer(primary_peer, path, headers, body_json, is_stream).await {
        Ok(resp)
            if !resp.status().is_server_error()
                && resp.status() != StatusCode::TOO_MANY_REQUESTS =>
        {
            return Ok(Some(resp));
        }
        Ok(err_resp) => {
            let code = err_resp.status();
            tracing::warn!(
                peer = primary_peer.slug(),
                status = %code,
                "Cluster peer returned HTTP {code}; attempting failover"
            );
            if code.is_server_error() {
                state
                    .cluster_pool
                    .mark_peer_unreachable(primary_peer.slug(), format!("HTTP {code}"));
            }
            primary_error_resp = Some(err_resp);
        }
        Err(first_err) => {
            tracing::warn!(
                peer = primary_peer.slug(),
                error = ?first_err,
                "Cluster peer transport failed; marking unreachable and attempting failover"
            );
            state
                .cluster_pool
                .mark_peer_unreachable(primary_peer.slug(), format!("{first_err:?}"));
            primary_transport_err = Some(first_err);
        }
    }

    let req_model = requested_model.map(str::trim).filter(|s| !s.is_empty());
    let peers = state.cluster_pool.peers_snapshot();
    let mut fallbacks: Vec<&ClusterPeerLiveState> = peers
        .iter()
        .filter(|p| {
            p.slug() != primary_peer.slug()
                && p.is_routing_candidate()
                && req_model.is_none_or(|m| p.hosts_model(m))
        })
        .collect();
    fallbacks.sort_by_key(|p| p.total_load());
    for alt_peer in fallbacks {
        match forward_request_to_cluster_peer(alt_peer, path, headers, body_json, is_stream).await {
            Ok(resp)
                if !resp.status().is_server_error()
                    && resp.status() != StatusCode::TOO_MANY_REQUESTS =>
            {
                return Ok(Some(resp));
            }
            Ok(alt_err_resp) => {
                let code = alt_err_resp.status();
                tracing::warn!(
                    peer = alt_peer.slug(),
                    status = %code,
                    "Fallback cluster peer returned HTTP {code}"
                );
                if code.is_server_error() {
                    state
                        .cluster_pool
                        .mark_peer_unreachable(alt_peer.slug(), format!("HTTP {code}"));
                }
                if primary_error_resp.is_none() {
                    primary_error_resp = Some(alt_err_resp);
                }
            }
            Err(alt_err) => {
                tracing::warn!(
                    peer = alt_peer.slug(),
                    error = ?alt_err,
                    "Fallback cluster peer transport failed; marking unreachable"
                );
                state
                    .cluster_pool
                    .mark_peer_unreachable(alt_peer.slug(), format!("{alt_err:?}"));
            }
        }
    }
    let local_hosts_model = req_model.is_none_or(|m| {
        normalize_cluster_model_id(m) == normalize_cluster_model_id(state.backend.model_name())
    });
    if local_hosts_model {
        return Ok(None);
    }
    if let Some(resp) = primary_error_resp {
        return Ok(Some(resp));
    }
    Err(primary_transport_err.unwrap_or_else(|| {
        ApiError::internal("All cluster peers failed", names::ERROR_TYPE_SERVER)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::dto::IncomingChatMessage;

    #[test]
    fn test_fnv1a_64_known_vectors() {
        assert_eq!(fnv1a_64_hash_bytes(b""), FNV1A_64_OFFSET_BASIS);
        let h1 = fnv1a_64_hash_bytes(b"system prompt alpha");
        let h2 = fnv1a_64_hash_bytes(b"system prompt alpha");
        let h3 = fnv1a_64_hash_bytes(b"system prompt beta");
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }

    #[test]
    fn test_compute_chat_prefix_hash_prefers_header_and_hashes_system_messages() {
        let req_a = ChatCompletionRequest {
            messages: vec![
                IncomingChatMessage::system("You are a coding assistant."),
                IncomingChatMessage::user("Write a function"),
            ],
            ..ChatCompletionRequest::default()
        };
        let req_b = ChatCompletionRequest {
            messages: vec![
                IncomingChatMessage::system("You are a coding assistant."),
                IncomingChatMessage::user("Different user turn entirely"),
            ],
            ..ChatCompletionRequest::default()
        };
        let empty_headers = HeaderMap::new();
        let hash_a = compute_chat_prefix_hash(&empty_headers, &req_a);
        let hash_b = compute_chat_prefix_hash(&empty_headers, &req_b);
        assert!(hash_a.is_some());
        assert_eq!(
            hash_a, hash_b,
            "Same leading system prompt must yield identical prefix hash across user turns"
        );

        let mut group_headers = HeaderMap::new();
        group_headers.insert(
            HeaderName::from_static(names::HEADER_FLM_PREFIX_GROUP),
            HeaderValue::from_static("swarm-group-7"),
        );
        let hash_group = compute_chat_prefix_hash(&group_headers, &req_a);
        assert!(hash_group.is_some());
        assert_ne!(hash_group, hash_a);
    }

    #[tokio::test]
    async fn test_cluster_model_latest_tag_matching_and_no_auth_header_leak() {
        use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let mut peer_state = ClusterPeerLiveState::from_config(ClusterPeerConfig {
            name: "peer-alpha".to_owned(),
            url: "http://127.0.0.1:1".to_owned(),
            token_ref: None,
            tls_cert_fp: None,
            roles: ClusterPeerRoles {
                request_routing: true,
                layer_range_worker: false,
                mcp_tools: false,
            },
            layer_range: None,
        });
        peer_state.hosted_models = vec!["qwen3-8b".to_owned()];
        assert!(peer_state.hosts_model("qwen3-8b"));
        assert!(peer_state.hosts_model("qwen3-8b:latest"));
        assert_eq!(normalize_cluster_model_id("qwen3-8b:latest"), "qwen3-8b");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock peer listener");
        let addr = listener.local_addr().expect("local_addr");
        peer_state.config.url = format!("http://{addr}");

        let server_task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 4096];
            let n = stream.read(&mut buf).await.expect("read request");
            let req_text = String::from_utf8_lossy(&buf[..n]).into_owned();
            let http_resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\n\r\n{\"ok\":true}";
            stream
                .write_all(http_resp.as_bytes())
                .await
                .expect("write response");
            req_text
        });

        let mut client_headers = HeaderMap::new();
        client_headers.insert(
            HeaderName::from_static(names::HEADER_AUTHORIZATION),
            HeaderValue::from_static("Bearer client-local-secret-token"),
        );
        let resp = forward_request_to_cluster_peer(
            &peer_state,
            "/v1/chat/completions",
            &client_headers,
            &serde_json::json!({"model": "qwen3-8b:latest"}),
            false,
        )
        .await
        .expect("forward_request_to_cluster_peer succeeds");
        assert_eq!(resp.status(), StatusCode::OK);

        let captured_req = server_task.await.expect("join server_task");
        assert!(
            !captured_req
                .to_ascii_lowercase()
                .contains("client-local-secret-token"),
            "Client Authorization header must never be leaked to an unauthenticated peer: {captured_req}"
        );
    }
}
