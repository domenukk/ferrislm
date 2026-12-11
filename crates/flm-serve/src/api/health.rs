//! Health and readiness probe handlers.
//!
//! Enforces `docs/design/serve.md` §16.6 and TODO L14.13: modular endpoints for health checks (`/health`, `/healthz`)
//! and readiness status probes (`/readyz`).

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Json},
};

use crate::{
    api::dto::{HealthResponse, ReadyResponse},
    state::AppState,
};

/// Handle liveness probe requests (`/health`, `/healthz`, `/`).
pub async fn handle_health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: crate::api::dto::HealthStatus::Ok,
        model: state.backend.model_name().to_owned(),
    })
}

/// Handle Kubernetes readiness probe requests (`/readyz`).
///
/// Returns 200 OK with [`ReadyResponse`] when the server is ready to accept requests,
/// or 503 Service Unavailable if the server is shutting down.
pub async fn handle_readyz(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if state.is_shutting_down() {
        let resp = ReadyResponse {
            status: crate::api::dto::ReadyStatus::NotReady,
            model: state.backend.model_name().to_owned(),
            slots_free: 0,
        };
        (StatusCode::SERVICE_UNAVAILABLE, Json(resp)).into_response()
    } else {
        let slots_free = usize::from(!state.is_inference_active());
        let resp = ReadyResponse {
            status: crate::api::dto::ReadyStatus::Ready,
            model: state.backend.model_name().to_owned(),
            slots_free,
        };
        (StatusCode::OK, Json(resp)).into_response()
    }
}
