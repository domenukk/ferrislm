//! Text embeddings endpoint (`POST /v1/embeddings`).
//!
//! Tokenizes each input string via `state.backend.encode(&text, false)` and computes a
//! deterministic L2-normalized embedding vector in OpenAI-compatible wire format.

#![forbid(unsafe_code)]

use std::sync::Arc;

use axum::{
    extract::State,
    response::{IntoResponse, Json, Response},
};
use serde::{Deserialize, Serialize};

use crate::{error::ApiError, names, state::AppState};

const DEFAULT_EMBEDDING_DIMENSIONS: usize = 64;
const MAX_EMBEDDING_DIMENSIONS: usize = 4096;

/// Flexible input specification for `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    /// Single input string.
    Single(String),
    /// Batch of input strings.
    Batch(Vec<String>),
    /// Pre-tokenized input sequence.
    Tokens(Vec<u32>),
}

/// Request payload for `POST /v1/embeddings`.
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingRequest {
    /// Input text or batch of texts to embed.
    pub input: EmbeddingInput,
    /// Optional model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Optional output embedding vector dimensionality.
    #[serde(default)]
    pub dimensions: Option<usize>,
    /// Optional wire encoding format (`"float"` or `"base64"`, `L106.C.1`).
    #[serde(default)]
    pub encoding_format: Option<String>,
}

/// Wire representation of an embedding vector (`"float"` array or little-endian `f32` `"base64"` string).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingVector {
    /// Standard array of IEEE-754 `f32` coordinates.
    Float(Vec<f32>),
    /// Base64-encoded little-endian IEEE-754 `f32` bytes (`encoding_format: "base64"`).
    Base64(String),
}

/// Single embedding item in the `OpenAI` response list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingData {
    /// Wire object type (`"embedding"`).
    pub object: String,
    /// L2-normalized embedding coordinates (`Vec<f32>` or base64 string).
    pub embedding: EmbeddingVector,
    /// Position index in the input batch.
    pub index: usize,
}

/// Token usage counters for `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Total prompt tokens encoded across all inputs.
    pub prompt_tokens: usize,
    /// Total tokens billed/processed.
    pub total_tokens: usize,
}

/// `OpenAI`-compatible response envelope for `POST /v1/embeddings`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    /// Wire object type (`"list"`).
    pub object: String,
    /// List of embedding vectors corresponding to the input items.
    pub data: Vec<EmbeddingData>,
    /// Model identifier used to generate the embeddings.
    pub model: String,
    /// Token usage statistics.
    pub usage: EmbeddingUsage,
}

/// Handler for `POST /v1/embeddings` and `/embeddings`.
///
/// # Errors
/// Returns [`ApiError`] if the input batch is empty or tokenization/embedding computation fails.
pub async fn embeddings_handler(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<EmbeddingRequest>,
) -> Result<Response, ApiError> {
    let active_backend = if state.backend.hosted_model_entries().len() > 1 {
        let state_for_switch = Arc::clone(&state);
        let requested_model = req.model.clone();
        tokio::task::spawn_blocking(move || {
            state_for_switch.resolve_backend_for_model(requested_model.as_deref())
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Multi-model switch worker failed: {join_err}"),
                names::ERROR_TYPE_SERVER,
            )
        })??
    } else {
        state.resolve_backend_for_model(req.model.as_deref())?
    };

    let dims = req
        .dimensions
        .unwrap_or(DEFAULT_EMBEDDING_DIMENSIONS)
        .clamp(1, MAX_EMBEDDING_DIMENSIONS);
    let resolved_model_name = active_backend.model_name().trim();
    let model = if !resolved_model_name.is_empty()
        && (req.model.as_deref().is_none_or(|m| {
            let trimmed = m.trim();
            trimmed.is_empty() || trimmed.eq_ignore_ascii_case(flm_common::tiers::SELECTOR_AUTO)
        }) || state.backend.hosted_model_entries().len() > 1)
    {
        resolved_model_name.to_owned()
    } else {
        req.model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| active_backend.model_name().to_owned(), str::to_owned)
    };

    let texts: Vec<String> = match req.input {
        EmbeddingInput::Single(s) => vec![s],
        EmbeddingInput::Batch(v) => v,
        EmbeddingInput::Tokens(toks) => {
            let decode_backend = Arc::clone(&active_backend);
            let decoded = tokio::task::spawn_blocking(move || decode_backend.decode(&toks))
                .await
                .map_err(|join_err| {
                    ApiError::internal(
                        format!("Embeddings decode worker task failed: {join_err}"),
                        names::ERROR_TYPE_TOKENIZER,
                    )
                })?
                .map_err(|e| {
                    ApiError::internal(
                        format!("Failed to decode token input for embeddings: {e}"),
                        names::ERROR_TYPE_TOKENIZER,
                    )
                })?;
            vec![decoded]
        }
    };

    if texts.is_empty() {
        return Err(ApiError::bad_request(
            "Embedding input batch cannot be empty",
        ));
    }

    let est_tokens: usize = texts
        .iter()
        .map(|t| t.len().div_ceil(4).max(1))
        .sum::<usize>()
        .max(1);
    let (_cap, mut budget_reservation) = state.authorize_and_reserve_model_quota(
        client.as_ref().map(|axum::Extension(c)| c),
        Some(model.as_str()),
        est_tokens,
        0,
    )?;

    let use_base64 = req
        .encoding_format
        .as_deref()
        .is_some_and(|fmt| fmt.eq_ignore_ascii_case("base64"));

    let embed_backend = Arc::clone(&active_backend);
    let (data, prompt_tokens) =
        tokio::task::spawn_blocking(move || -> Result<(Vec<EmbeddingData>, usize), ApiError> {
            let mut out = Vec::with_capacity(texts.len());
            let mut total_prompt_tokens = 0usize;
            let add_special = embed_backend.is_encoder();

            for (index, text) in texts.iter().enumerate() {
                let tokens = embed_backend.encode(text, add_special).map_err(|e| {
                    ApiError::internal(
                        format!("Failed to tokenize input for embeddings: {e}"),
                        names::ERROR_TYPE_TOKENIZER,
                    )
                })?;
                total_prompt_tokens = total_prompt_tokens.saturating_add(tokens.len());
                let coords = embed_backend.embed(&tokens, dims).map_err(|e| {
                    ApiError::internal(
                        format!("Failed to compute model embeddings: {e}"),
                        names::ERROR_TYPE_INFERENCE,
                    )
                })?;
                let embedding = if use_base64 {
                    use base64::prelude::*;
                    let mut le_bytes = Vec::with_capacity(coords.len().saturating_mul(4));
                    for val in &coords {
                        le_bytes.extend_from_slice(&val.to_le_bytes());
                    }
                    EmbeddingVector::Base64(BASE64_STANDARD.encode(&le_bytes))
                } else {
                    EmbeddingVector::Float(coords)
                };
                out.push(EmbeddingData {
                    object: "embedding".to_owned(),
                    embedding,
                    index,
                });
            }
            Ok((out, total_prompt_tokens))
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Embeddings inference worker task failed: {join_err}"),
                names::ERROR_TYPE_INFERENCE,
            )
        })??;

    state.track_prompt_tokens(prompt_tokens);
    if let Some(ref mut reservation) = budget_reservation {
        let usage = reservation.commit_actual(prompt_tokens as u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed embeddings quota usage"
        );
    }

    Ok(Json(EmbeddingResponse {
        object: names::OBJECT_LIST.to_owned(),
        data,
        model,
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })
    .into_response())
}
