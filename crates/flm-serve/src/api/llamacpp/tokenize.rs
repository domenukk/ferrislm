//! llama.cpp-server tokenization and detokenization endpoint handlers.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{Json, extract::State};

use crate::{
    api::llamacpp::dto::{
        LlamaCppDetokenizeRequest, LlamaCppDetokenizeResponse, LlamaCppTokenItem,
        LlamaCppTokenPiece, LlamaCppTokenizeRequest, LlamaCppTokenizeResponse,
    },
    error::ApiError,
    names,
    state::AppState,
};

/// Handle `POST /tokenize` request mapping text content to token identifiers.
///
/// # Errors
/// Returns [`ApiError`] if backend tokenization fails.
pub async fn handle_tokenize(
    State(state): State<Arc<AppState>>,
    Json(request): Json<LlamaCppTokenizeRequest>,
) -> Result<Json<LlamaCppTokenizeResponse>, ApiError> {
    let add_special = matches!(request.add_special, Some(true));
    let token_ids = state
        .backend
        .encode(&request.content, add_special)
        .map_err(|e| ApiError::bad_request(format!("Tokenization failed: {e}")))?;

    let with_pieces = matches!(request.with_pieces, Some(true));
    let tokens = if with_pieces {
        token_ids
            .iter()
            .map(|&id| {
                let piece = state.backend.decode(&[id]).map_err(|e| {
                    ApiError::internal(
                        format!("Detokenization of piece {id} failed: {e}"),
                        names::ERROR_TYPE_TOKENIZER,
                    )
                })?;
                Ok(LlamaCppTokenItem::Piece(LlamaCppTokenPiece { id, piece }))
            })
            .collect::<Result<Vec<_>, ApiError>>()?
    } else {
        token_ids.into_iter().map(LlamaCppTokenItem::Id).collect()
    };

    Ok(Json(LlamaCppTokenizeResponse { tokens }))
}

/// Handle `POST /detokenize` request reconstructing text from token identifiers.
///
/// # Errors
/// Returns [`ApiError`] if backend detokenization fails.
pub async fn handle_detokenize(
    State(state): State<Arc<AppState>>,
    Json(request): Json<LlamaCppDetokenizeRequest>,
) -> Result<Json<LlamaCppDetokenizeResponse>, ApiError> {
    let content = state.backend.decode(&request.tokens).map_err(|e| {
        ApiError::internal(
            format!("Detokenization failed: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    Ok(Json(LlamaCppDetokenizeResponse { content }))
}
