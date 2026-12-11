//! Telemetry and flight recorder endpoints (`L76.C.3`).
//!
//! Exposes `/v1/telemetry/flight_recorder` for exporting ring-buffer event traces
//! for post-mortem diagnostics, performance monitoring, and debugging.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{Json, extract::State, http::StatusCode};
use flm_runtime::telemetry::FlightRecorderSnapshot;

use crate::state::AppState;

/// Handle `GET /v1/telemetry/flight_recorder`.
pub async fn handle_flight_recorder(
    State(state): State<Arc<AppState>>,
) -> Json<FlightRecorderSnapshot> {
    Json(state.flight_recorder.snapshot())
}

/// Handle `DELETE /v1/telemetry/flight_recorder`.
pub async fn handle_clear_flight_recorder(State(state): State<Arc<AppState>>) -> StatusCode {
    state.flight_recorder.clear();
    StatusCode::NO_CONTENT
}
