//! Ollama-compatible REST and NDJSON endpoints.
//!
//! Enforces `docs/design/serve.md` §16.6 and TODO L14.11: modular submodules for Ollama
//! chat, text generation, model inspection/tags, timestamp formatting, and wire DTOs.

#![forbid(unsafe_code)]

pub mod dto;

#[cfg(not(target_arch = "wasm32"))]
pub mod chat;
#[cfg(not(target_arch = "wasm32"))]
mod chat_stream;
#[cfg(not(target_arch = "wasm32"))]
pub mod generate;
#[cfg(not(target_arch = "wasm32"))]
mod generate_stream;
#[cfg(not(target_arch = "wasm32"))]
pub mod iso8601;
#[cfg(not(target_arch = "wasm32"))]
pub mod lifecycle;
#[cfg(not(target_arch = "wasm32"))]
pub mod params;
#[cfg(not(target_arch = "wasm32"))]
pub mod tags;

#[cfg(not(target_arch = "wasm32"))]
pub use chat::handle_chat;
pub use dto::*;
#[cfg(not(target_arch = "wasm32"))]
pub use flm_agent::tools::search::{MockSearchProvider, SearchResult, WebSearchProvider};
#[cfg(not(target_arch = "wasm32"))]
pub use generate::handle_generate;
#[cfg(not(target_arch = "wasm32"))]
pub use iso8601::format_iso8601;
#[cfg(all(not(target_arch = "wasm32"), any(test, debug_assertions)))]
#[doc(hidden)]
pub use lifecycle::set_web_fetch_fixture_for_state;
#[cfg(not(target_arch = "wasm32"))]
pub use lifecycle::{
    DEFAULT_OLLAMA_KEEP_ALIVE_SECS, OllamaAliasEntry, apply_ollama_keep_alive_for_state,
    blob_ref_count_for_state, compile_ollama_modelfile, find_ollama_alias_for_state, handle_copy,
    handle_create, handle_delete, handle_experimental_web_fetch, handle_experimental_web_search,
    is_expose_web_enabled_for_state, is_ollama_indefinite_keep_alive_for_state,
    is_ollama_model_loaded_for_state, list_ollama_aliases_for_state,
    mark_ollama_model_loaded_for_state, normalize_ollama_tag, ollama_expires_at_for_state,
    ollama_keep_alive_secs_for_state, set_expose_web_for_state,
    set_ollama_keep_alive_secs_for_state, set_web_search_provider_for_state,
};
#[cfg(not(target_arch = "wasm32"))]
pub use params::OllamaGenParams;
#[cfg(not(target_arch = "wasm32"))]
pub use tags::{
    check_model_match, handle_embed, handle_head_tags, handle_head_version, handle_ps, handle_pull,
    handle_show, handle_tags, handle_version, is_ollama_model_loaded, ollama_error_response,
    set_ollama_model_loaded,
};

/// Borrowed flat `{"error": "<message>"}` JSON error body used by Ollama and mesh endpoints.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub(crate) struct FlatErrorBody<'a> {
    pub(crate) error: &'a str,
}

/// Middleware converting nested `OpenAI` `{"error": {"message": "..."}}` error bodies into
/// native Ollama's flat `{"error": "<message>"}` JSON shape on `/api/*` routes (`L106.C.2`, `L145.B.2`).
#[cfg(not(target_arch = "wasm32"))]
pub async fn ollama_flat_error_middleware(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::{Json, response::IntoResponse};
    let path = req.uri().path();
    let is_ollama_api = path == "/api" || path.starts_with("/api/");
    let response = next.run(req).await;
    if !is_ollama_api
        || !(response.status().is_client_error() || response.status().is_server_error())
    {
        return response;
    }

    let (mut parts, body) = response.into_parts();
    if parts.status == http::StatusCode::TOO_MANY_REQUESTS {
        parts.status = http::StatusCode::SERVICE_UNAVAILABLE;
        parts.headers.remove(http::header::RETRY_AFTER);
        parts.headers.remove("retry-after-ms");
    }
    let bytes = match axum::body::to_bytes(body, 65_536).await {
        Ok(b) => b,
        Err(err) => {
            tracing::debug!(error = %err, "Failed to read error body for Ollama error envelope");
            return axum::response::Response::from_parts(parts, axum::body::Body::empty());
        }
    };

    let flat_msg = match serde_json::from_slice::<serde_json::Value>(&bytes) {
        Ok(val) => {
            if let Some(s) = val.get("error").and_then(serde_json::Value::as_str) {
                s.to_owned()
            } else if let Some(s) = val
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(serde_json::Value::as_str)
            {
                s.to_owned()
            } else {
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "Error response body is not JSON; falling back to UTF-8 string");
            String::from_utf8_lossy(&bytes).into_owned()
        }
    };

    parts.headers.remove(http::header::CONTENT_LENGTH);
    parts.headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static(crate::names::MIME_APPLICATION_JSON),
    );
    let new_body = Json(FlatErrorBody { error: &flat_msg }).into_response();
    axum::response::Response::from_parts(parts, new_body.into_body())
}
