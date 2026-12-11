//! HTTP handlers and header inspection helpers for [`super::StreamReplayHub`] (`L104.C.1`, `SEC-19`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    extract::Path as AxumPath,
    http::HeaderMap,
    response::{IntoResponse, Json, Response},
};
use serde::Serialize;

use super::{
    HEADER_COMPLETION_ID, HEADER_LAST_EVENT_ID, HEADER_RESUME_COMPLETION_ID, HEADER_STREAM_ID,
    ReplayAttachError, StreamReplayHub,
};
use crate::{error::ApiError, state::AppState};

const OBJECT_CHAT_COMPLETION_DELETED: &str = "chat.completion.deleted";

/// Resolve the caller's tenant name from an authenticated API key extension, if present.
#[must_use]
pub fn resolve_authenticated_tenant_name(
    state: &AppState,
    client_ext: Option<&axum::Extension<crate::auth_keys::AuthenticatedClient>>,
) -> Option<String> {
    let axum::Extension(auth_client) = client_ext?;
    match state.key_ring() {
        Ok(ring) => Some(
            ring.find_by_client(auth_client)
                .map_or_else(|| auth_client.name().to_owned(), |named| named.name.clone()),
        ),
        Err(err) => {
            tracing::debug!(error = %err, "key_ring lookup unavailable in resolve_authenticated_tenant_name");
            Some(auth_client.name().to_owned())
        }
    }
}

#[derive(Debug, Serialize)]
struct DeleteChatCompletionResponse<'a> {
    id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    completion_id: Option<&'a str>,
    object: &'static str,
    deleted: bool,
    cancelled: bool,
    tokens_generated_before_cancel: usize,
}

/// Handle `DELETE /v1/chat/completions/{id}` to explicitly cancel an in-flight stream (`L104.C.1`, `SEC-19`).
///
/// # Errors
/// Returns [`ApiError::NotFound`] if `id` does not match an active or recent completion stream owned by the caller.
pub async fn handle_delete_chat_completion(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
    client_ext: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    AxumPath(completion_id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let trimmed = completion_id.trim();
    let caller_tenant = resolve_authenticated_tenant_name(&state, client_ext.as_ref());
    if let Some(slot) = StreamReplayHub::global().get_slot(trimmed) {
        if !slot.matches_scope(Some(state.state_id()), caller_tenant.as_deref()) {
            tracing::warn!(
                completion_id = %trimmed,
                caller_tenant = ?caller_tenant,
                owner_tenant = ?slot.owner_tenant,
                "Blocked cross-tenant DELETE /v1/chat/completions/{trimmed}"
            );
            return Err(ApiError::not_found(format!(
                "Active chat completion stream '{trimmed}' not found"
            )));
        }
        let tokens_at_cancel = slot.cancel();
        let ctrl_applied = crate::api::llamacpp::apply_stream_control_action_scoped(
            trimmed,
            crate::api::llamacpp::StreamControlAction::Cancel,
            state.state_id(),
            caller_tenant.as_deref(),
        );
        tracing::trace!(
            stream_id = trimmed,
            ?ctrl_applied,
            "forwarded stream cancel action"
        );
        return Ok(Json(DeleteChatCompletionResponse {
            id: trimmed,
            completion_id: None,
            object: OBJECT_CHAT_COMPLETION_DELETED,
            deleted: true,
            cancelled: true,
            tokens_generated_before_cancel: tokens_at_cancel,
        })
        .into_response());
    }
    if let Some(ctrl_resp) = crate::api::llamacpp::apply_stream_control_action_scoped(
        trimmed,
        crate::api::llamacpp::StreamControlAction::Cancel,
        state.state_id(),
        caller_tenant.as_deref(),
    ) {
        Ok(Json(DeleteChatCompletionResponse {
            id: trimmed,
            completion_id: Some(&ctrl_resp.completion_id),
            object: OBJECT_CHAT_COMPLETION_DELETED,
            deleted: true,
            cancelled: true,
            tokens_generated_before_cancel: ctrl_resp.tokens_generated,
        })
        .into_response())
    } else {
        Err(ApiError::not_found(format!(
            "Active chat completion stream '{trimmed}' not found"
        )))
    }
}

/// Return `true` when `headers` carries `Last-Event-ID` or `x-flm-resume-completion-id`.
#[must_use]
pub fn has_resume_headers(headers: &HeaderMap) -> bool {
    headers.contains_key(HEADER_LAST_EVENT_ID) || headers.contains_key(HEADER_RESUME_COMPLETION_ID)
}

fn extract_explicit_resume_completion_id(headers: &HeaderMap) -> Option<String> {
    headers
        .get(HEADER_RESUME_COMPLETION_ID)
        .or_else(|| headers.get(HEADER_COMPLETION_ID))
        .or_else(|| headers.get(HEADER_STREAM_ID))
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid UTF-8 in completion/stream header");
                None
            }
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Inspect `Last-Event-ID` on an incoming request and, if present, replay missed SSE chunks from
/// [`StreamReplayHub`] strictly scoped to the caller's tenant (`L104.C.1`, `SEC-19`).
#[must_use]
pub fn try_resume_from_headers(headers: &HeaderMap, state: &Arc<AppState>) -> Option<Response> {
    try_resume_from_headers_scoped(headers, state, None)
}

/// Tenant- and session-scoped variant of [`try_resume_from_headers`] returning `400 Bad Request`
/// on cross-session `x-flm-session` mismatches or malformed resume headers (`SERVE-4`, `SEC-19`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] (`400`) when `x-flm-session` or `Last-Event-ID` is malformed
/// or when a same-tenant `Last-Event-ID` cursor references a different `x-flm-session`.
pub fn try_resume_from_headers_checked(
    headers: &HeaderMap,
    state: &Arc<AppState>,
    client_ext: Option<&axum::Extension<crate::auth_keys::AuthenticatedClient>>,
) -> Result<Option<Response>, ApiError> {
    let caller_tenant = resolve_authenticated_tenant_name(state, client_ext);
    let caller_state_id = Some(state.state_id());
    let request_session_id = crate::api::chat::extract_validated_session_id_header(headers)?;

    let (completion_id, last_seq) = if let Some(raw_hdr) = headers.get(HEADER_LAST_EVENT_ID) {
        let raw_last_id = match raw_hdr.to_str() {
            Ok(s) => s.trim(),
            Err(err) => {
                tracing::debug!(error = %err, "invalid UTF-8 in Last-Event-ID header");
                return Err(ApiError::bad_request(
                    "invalid Last-Event-ID header: non-UTF8 header value",
                ));
            }
        };
        if let Some(parsed) = StreamReplayHub::parse_last_event_id(raw_last_id) {
            parsed
        } else {
            match raw_last_id.parse::<u64>() {
                Ok(seq) => {
                    let explicit_id = extract_explicit_resume_completion_id(headers)
                        .filter(|s| !s.eq_ignore_ascii_case("latest"));
                    let Some(comp_id) = explicit_id.or_else(|| {
                        StreamReplayHub::global().latest_completion_id_scoped(
                            caller_state_id,
                            caller_tenant.as_deref(),
                            request_session_id.as_deref(),
                        )
                    }) else {
                        return Ok(None);
                    };
                    (comp_id, seq)
                }
                Err(err) => {
                    tracing::debug!(error = %err, "failed to parse Last-Event-ID header");
                    return Err(ApiError::bad_request(
                        "invalid Last-Event-ID header: expected '<completion_id>:<seq>' or numeric '<seq>'",
                    ));
                }
            }
        }
    } else {
        let Some(explicit) = extract_explicit_resume_completion_id(headers) else {
            return Ok(None);
        };
        let comp_id = if explicit.eq_ignore_ascii_case("latest") {
            let Some(latest_id) = StreamReplayHub::global().latest_completion_id_scoped(
                caller_state_id,
                caller_tenant.as_deref(),
                request_session_id.as_deref(),
            ) else {
                return Ok(None);
            };
            latest_id
        } else {
            explicit
        };
        (comp_id, 0)
    };

    match StreamReplayHub::global().resume_stream_checked(
        &completion_id,
        request_session_id.as_deref(),
        caller_state_id,
        caller_tenant.as_deref(),
        last_seq,
        Arc::clone(state),
    ) {
        Ok(resp) => Ok(Some(resp)),
        Err(ReplayAttachError::SessionMismatch) => Err(ApiError::bad_request(
            "Cross-session Last-Event-ID replay is not permitted for this x-flm-session",
        )),
        Err(ReplayAttachError::NotFoundOrExpired) => Ok(None),
    }
}

/// Tenant-scoped variant of [`try_resume_from_headers`] (`SEC-19`).
#[must_use]
pub fn try_resume_from_headers_scoped(
    headers: &HeaderMap,
    state: &Arc<AppState>,
    client_ext: Option<&axum::Extension<crate::auth_keys::AuthenticatedClient>>,
) -> Option<Response> {
    match try_resume_from_headers_checked(headers, state, client_ext) {
        Ok(resp) => resp,
        Err(err) => {
            tracing::debug!(error = %err, "SSE stream resume rejected");
            None
        }
    }
}
