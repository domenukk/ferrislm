//! Runtime scheduler coordination for `POST /v1/chat/completions` (`FLM-SERVE-1`, `L76.F.6`).
//!
//! Bridges incoming chat completion requests to [`crate::inference::RuntimeBackend`]:
//! - Extracts `x-flm-session` (`SessionId`) and binds it to the caller's [`flm_runtime::TenantScope`]
//!   (rejecting cross-tenant session access with `403 Forbidden`).
//! - Evaluates [`flm_runtime::RadixKvCache`] prefix reuse across multi-turn sessions (`cached_tokens > 0`).
//! - Gates prefill execution behind [`flm_runtime::PrefillAdmissionQueue`] with [`flm_runtime::RunPriority`] ordering.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::http::HeaderMap;
use flm_runtime::PrincipalScope;

use crate::{
    api::prep::PreparedChat, auth_keys::NamedApiKey, error::ApiError, names, state::AppState,
};

/// Resolve the active [`PrincipalScope`] strictly from an authenticated [`NamedApiKey`] (`SEC-19`, `FLM-SERVE-1`).
///
/// Untrusted client headers (`x-flm-tenant-id`) are never trusted to select or spoof tenant identity.
#[must_use]
pub fn resolve_request_tenant_scope(
    _headers: &HeaderMap,
    auth_key: Option<&NamedApiKey>,
) -> PrincipalScope {
    if let Some(key) = auth_key {
        return PrincipalScope::from_api_key(Some(key.name.as_str()));
    }
    PrincipalScope::Loopback
}

/// Extract optional prefill admission priority (`x-flm-priority`) from request headers.
#[must_use]
pub fn extract_request_priority(headers: &HeaderMap) -> Option<String> {
    headers
        .get(names::HEADER_FLM_PRIORITY)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "invalid UTF-8 in x-flm-priority header");
                None
            }
        })
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Coordinate `TenantScope` session binding (`x-flm-session`), `RadixKvCache` prefix lookup,
/// and `PrefillAdmissionQueue` slot admission for a prepared chat completion request (`FLM-SERVE-1`, `L76.F.6`).
///
/// # Errors
/// Returns [`ApiError`] (`403 Forbidden`) if `x-flm-session` belongs to a different tenant.
pub async fn coordinate_runtime_chat_turn(
    state: &AppState,
    prep: &mut PreparedChat,
    headers: &HeaderMap,
) -> Result<(), ApiError> {
    let tenant_scope = resolve_request_tenant_scope(headers, prep.authenticated_key.as_ref());
    prep.tenant_scope = match &tenant_scope {
        PrincipalScope::ApiKey(k) | PrincipalScope::Tenant(k) => Some(k.clone()),
        PrincipalScope::Loopback => None,
    };

    let lora_manager = Arc::clone(&state.lora_manager);
    let request_lora = prep.lora.clone();
    let active_backend = prep
        .resolved_backend
        .as_ref()
        .map_or_else(|| Arc::clone(&state.backend), Arc::clone);
    let backend = Arc::clone(&active_backend);
    let session_id = prep.session_id.clone();
    let tenant_scope_str = prep.tenant_scope.clone();
    let prompt_for_prep = prep.prompt.clone();

    let checkpoint_policy = if prep.stream_mode.is_streaming() {
        crate::backend::SessionTurnCheckpointPolicy::DeferToRuntime
    } else {
        crate::backend::SessionTurnCheckpointPolicy::EagerRollingCheckpoint
    };

    let cached_tokens = tokio::task::spawn_blocking(move || {
        crate::inference::with_active_lora_context(&lora_manager, request_lora.as_deref(), || {
            backend.prepare_session_turn_with_policy(
                session_id.as_deref(),
                tenant_scope_str.as_deref(),
                &prompt_for_prep,
                checkpoint_policy,
            )
        })
    })
    .await
    .map_err(|join_err| {
        ApiError::internal(
            format!("prepare_session_turn worker failed: {join_err}"),
            names::ERROR_TYPE_INFERENCE,
        )
    })??;
    prep.cached_prefix_tokens = cached_tokens;

    let priority = extract_request_priority(headers);
    let permit = active_backend
        .acquire_prefill_slot(prep.session_id.as_deref(), priority.as_deref())
        .await;
    prep.prefill_slot_permit = Some(permit);
    Ok(())
}
