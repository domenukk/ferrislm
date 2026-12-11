//! System status endpoint.
//!
//! Enforces `docs/design/multi_arch.md` §14.13: `GET /v1/status` returning unified memory pool and active models.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{extract::State, response::Json};
use serde::Serialize;

use crate::state::AppState;

/// Response payload for `GET /v1/status`.
#[derive(Debug, Serialize)]
pub struct StatusResponse {
    /// The number of bytes currently used in the unified memory pool.
    pub memory_pool_used_bytes: u64,
    /// List of actively loaded model identifiers.
    pub active_models: Vec<String>,
}

/// Handle `GET /v1/status` requests.
pub async fn handle_status(State(state): State<Arc<AppState>>) -> Json<StatusResponse> {
    Json(StatusResponse {
        memory_pool_used_bytes: state.live_memory_pool_used_bytes(),
        active_models: vec![state.backend.model_name().to_owned()],
    })
}
