//! llama.cpp-server properties inspection endpoint handler.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{Json, extract::State};

use crate::{
    api::llamacpp::dto::{LlamaCppGenSettings, LlamaCppPropsResponse},
    config::DEFAULT_TEMPERATURE,
    names,
    state::AppState,
};

/// Handle `GET /props` request returning server properties and default hyperparameters.
pub async fn handle_props(State(state): State<Arc<AppState>>) -> Json<LlamaCppPropsResponse> {
    let model = state.backend.model_name().to_owned();
    Json(LlamaCppPropsResponse {
        default_generation_settings: LlamaCppGenSettings {
            n_predict: state.config.default_max_tokens,
            seed: names::LLAMACPP_DEFAULT_SEED,
            temperature: DEFAULT_TEMPERATURE,
            top_k: names::LLAMACPP_DEFAULT_TOP_K,
            top_p: names::LLAMACPP_DEFAULT_TOP_P,
        },
        total_slots: names::LLAMACPP_TOTAL_SLOTS,
        model_path: model.clone(),
        model,
    })
}
