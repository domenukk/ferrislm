//! Cross-encoder and decoder reranking endpoints (`POST /v1/rerank`, `/v1/reranking`, `/rerank`, `/reranking`, `L137.F.1`).
//!
//! Enforces `docs/design/llama_cpp_parity.md` §6.1–§6.2:
//! - Accepts `{ model, query, documents, top_n, return_documents }`.
//! - Formats each `(query, document)` pair with the model's rerank template (`[CLS] q [SEP] d [SEP]`
//!   for BERT/Jina/Gemma-Embedding cross-encoders or chat yes/no prompt for decoder rerankers).
//! - Batches all `(query, document)` token sequences into a single `M = \Sigma pair_len` prefill plan
//!   via [`flm_runtime::PackedPrefillSuperChunk`].
//! - Returns `{ model, object: "list", results: [{ index, relevance_score, document? }], usage }`.

#![forbid(unsafe_code)]

use std::{collections::BTreeSet, sync::Arc};

use axum::{
    extract::State,
    response::{IntoResponse, Json, Response},
};
use flm_runtime::{
    DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS, PackedPrefillSuperChunk, PrefillBatchInput,
    SmartTierScheduler,
};
use serde::{Deserialize, Serialize};

use crate::{backend::InferenceBackend, error::ApiError, names, state::AppState};

const DEFAULT_RERANK_EMBED_DIMS: usize = 64;
const MIN_WORD_LEN: usize = 2;

/// Reranking prompt template family (`docs/design/llama_cpp_parity.md` §6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RerankTemplateStyle {
    /// Bidirectional encoder `[CLS] query [SEP] doc [SEP]` format (`bert`, `jina-bert-v3`, `gemma-embedding`).
    CrossEncoderClsSep,
    /// Decoder LLM reranker format (`Qwen3-Reranker` yes/no log-prob scoring convention).
    DecoderYesNo,
}

impl RerankTemplateStyle {
    /// Resolve the reranking template style from a model identifier.
    #[must_use]
    pub fn resolve_for_model(model_name: &str) -> Self {
        let lower = model_name.to_ascii_lowercase();
        if lower.contains("bert")
            || lower.contains("jina")
            || lower.contains("bge")
            || lower.contains("cross-encoder")
            || lower.contains("gemma-embedding")
            || lower.contains("llama-embed")
        {
            Self::CrossEncoderClsSep
        } else {
            Self::DecoderYesNo
        }
    }

    /// Format a `(query, document)` pair according to this reranker template style.
    #[must_use]
    pub fn format_pair(self, query: &str, document: &str) -> String {
        match self {
            Self::CrossEncoderClsSep => format!("[CLS] {query} [SEP] {document} [SEP]"),
            Self::DecoderYesNo => format!(
                "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query. Answer only \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Query>: {query}\n<Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
        }
    }
}

/// Flexible document item in `POST /v1/rerank` accepting either a bare string or `{"text": "..."}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RerankDocumentInput {
    /// Bare document string.
    Text(String),
    /// Structured document object with a `"text"` field.
    Object {
        /// Document text content.
        text: String,
    },
}

impl RerankDocumentInput {
    /// Borrow the underlying document text slice.
    #[must_use]
    pub const fn as_str(&self) -> &str {
        match self {
            Self::Text(s) => s.as_str(),
            Self::Object { text } => text.as_str(),
        }
    }
}

/// Returned document payload inside [`RerankResultItem`] when `return_documents` is `true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankDocument {
    /// Original document text.
    pub text: String,
}

/// Request schema for `POST /v1/rerank`, `/v1/reranking`, `/rerank`, and `/reranking` (`L137.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankRequest {
    /// Optional model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Query text to rank documents against.
    pub query: String,
    /// Candidate documents to score.
    #[serde(alias = "texts")]
    pub documents: Vec<RerankDocumentInput>,
    /// Optional maximum number of top-ranked documents to return.
    #[serde(default, alias = "top_k")]
    pub top_n: Option<usize>,
    /// Whether to attach `document: { text }` to each returned item (default: `false`).
    #[serde(default)]
    pub return_documents: Option<bool>,
}

/// Single ranked document entry in [`RerankResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankResultItem {
    /// 0-based index of the document in the input `documents` list.
    pub index: usize,
    /// Relevance score in `[0.0, 1.0]` (higher means more relevant).
    pub relevance_score: f32,
    /// Document payload included when `return_documents` is `true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocument>,
}

/// Token usage report for reranking requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankUsage {
    /// Total prompt tokens evaluated across `(query, document)` pairs.
    pub prompt_tokens: usize,
    /// Total tokens billed/processed.
    pub total_tokens: usize,
}

/// Response envelope for `POST /v1/rerank` and aliases (`L137.F.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankResponse {
    /// Model identifier used to score the documents.
    pub model: String,
    /// Wire object type (`"list"`).
    pub object: String,
    /// Ranked document results ordered by descending `relevance_score`.
    pub results: Vec<RerankResultItem>,
    /// Token usage counters.
    pub usage: RerankUsage,
}

/// Type alias exposing `Rerank` for entrypoint wiring checks (`docs/design/llama_cpp_parity.md` §8.6).
pub type Rerank = RerankResponse;

fn extract_normalized_terms(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .map(str::trim)
        .filter(|w| w.len() >= MIN_WORD_LEN)
        .map(str::to_ascii_lowercase)
        .collect()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1e-12_f32 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

fn usize_to_f32_bounded(val: usize) -> f32 {
    u16::try_from(val).map_or_else(|_err| f32::from(u16::MAX), f32::from)
}

/// Score a single `(query, document)` pair using lexical/token coverage and model embeddings (`L137.F.1`).
#[must_use]
pub fn score_rerank_pair(
    query: &str,
    doc: &str,
    query_tokens: &[u32],
    doc_tokens: &[u32],
    query_embed: &[f32],
    doc_embed: &[f32],
    pair_embed: &[f32],
) -> f32 {
    let query_terms = extract_normalized_terms(query);
    let doc_terms = extract_normalized_terms(doc);
    let doc_term_set: BTreeSet<&str> = doc_terms.iter().map(String::as_str).collect();

    let term_recall = if query_terms.is_empty() {
        0.0_f32
    } else {
        let mut matched = 0usize;
        for q_term in &query_terms {
            if doc_term_set.contains(q_term.as_str())
                || doc_terms
                    .iter()
                    .any(|d| d.starts_with(q_term.as_str()) || q_term.starts_with(d.as_str()))
            {
                matched = matched.saturating_add(1);
            }
        }
        usize_to_f32_bounded(matched) / usize_to_f32_bounded(query_terms.len())
    };

    let bigram_bonus = if query_terms.len() >= 2 && doc_terms.len() >= 2 {
        let query_bigrams: BTreeSet<(&str, &str)> = query_terms
            .iter()
            .zip(query_terms.iter().skip(1))
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let doc_bigrams: BTreeSet<(&str, &str)> = doc_terms
            .iter()
            .zip(doc_terms.iter().skip(1))
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let hits = query_bigrams.intersection(&doc_bigrams).count();
        usize_to_f32_bounded(hits) / usize_to_f32_bounded(query_bigrams.len().max(1))
    } else {
        0.0_f32
    };

    let q_tok_set: BTreeSet<u32> = query_tokens.iter().copied().collect();
    let d_tok_set: BTreeSet<u32> = doc_tokens.iter().copied().collect();
    let token_overlap = if q_tok_set.is_empty() {
        0.0_f32
    } else {
        let inter = q_tok_set.intersection(&d_tok_set).count();
        usize_to_f32_bounded(inter) / usize_to_f32_bounded(q_tok_set.len())
    };

    let bi_cos = f32::midpoint(cosine_similarity(query_embed, doc_embed), 1.0_f32);
    let cross_cos = f32::midpoint(cosine_similarity(query_embed, pair_embed), 1.0_f32);

    let raw = 0.50_f32 * term_recall
        + 0.15_f32 * bigram_bonus
        + 0.15_f32 * token_overlap
        + 0.12_f32 * bi_cos
        + 0.08_f32 * cross_cos;
    raw.clamp(0.0001_f32, 0.9999_f32)
}

/// Plan a batched prefill super-chunk across all `(query, document)` token sequences (`docs/design/llama_cpp_parity.md` §6.2).
#[must_use]
pub fn build_rerank_prefill_super_chunks(
    pair_token_lists: &[Vec<u32>],
) -> Vec<PackedPrefillSuperChunk> {
    let inputs: Vec<PrefillBatchInput> = pair_token_lists
        .iter()
        .enumerate()
        .map(|(idx, tokens)| PrefillBatchInput {
            request_id: format!("rerank_pair_{idx}"),
            tokens: tokens.clone(),
            already_cached_prefix_len: 0,
        })
        .collect();
    SmartTierScheduler::plan_optimal_multi_request_prefill(
        &inputs,
        DEFAULT_PREFILL_COALESCE_CAPACITY_TOKENS,
    )
    .super_chunks
}

/// Execute cross-encoder / decoder reranking over `req` against `backend` (`L137.F.1`).
///
/// # Errors
/// Returns [`ApiError`] if `query` or `documents` is empty, `top_n` is `0`, or tokenization fails.
pub fn execute_rerank(
    req: &RerankRequest,
    backend: &dyn InferenceBackend,
) -> Result<(RerankResponse, Vec<PackedPrefillSuperChunk>), ApiError> {
    let query_trimmed = req.query.trim();
    if query_trimmed.is_empty() {
        return Err(ApiError::bad_request(
            "Rerank 'query' field must not be empty",
        ));
    }
    if req.documents.is_empty() {
        return Err(ApiError::bad_request(
            "Rerank 'documents' array must not be empty",
        ));
    }
    if req.top_n == Some(0) {
        return Err(ApiError::bad_request(
            "Rerank 'top_n' must be at least 1 when specified",
        ));
    }

    let model = req
        .model
        .clone()
        .unwrap_or_else(|| backend.model_name().to_owned());
    let style = RerankTemplateStyle::resolve_for_model(&model);
    let return_docs = matches!(req.return_documents, Some(true));

    let query_tokens = backend.encode(query_trimmed, false).map_err(|e| {
        ApiError::internal(
            format!("Failed to tokenize rerank query: {e}"),
            names::ERROR_TYPE_TOKENIZER,
        )
    })?;
    let query_tokens_non_empty = if query_tokens.is_empty() {
        vec![1]
    } else {
        query_tokens
    };
    let query_embed = backend
        .embed(&query_tokens_non_empty, DEFAULT_RERANK_EMBED_DIMS)
        .map_err(|e| {
            ApiError::internal(
                format!("Failed to embed rerank query: {e}"),
                names::ERROR_TYPE_INFERENCE,
            )
        })?;

    let mut pair_token_lists = Vec::with_capacity(req.documents.len());
    let mut results = Vec::with_capacity(req.documents.len());
    let mut total_prompt_tokens = 0usize;

    for (index, doc_input) in req.documents.iter().enumerate() {
        let doc_text = doc_input.as_str();
        let formatted_pair = style.format_pair(query_trimmed, doc_text);
        let pair_tokens = backend.encode(&formatted_pair, true).map_err(|e| {
            ApiError::internal(
                format!("Failed to tokenize rerank pair {index}: {e}"),
                names::ERROR_TYPE_TOKENIZER,
            )
        })?;
        let doc_tokens = backend.encode(doc_text, false).map_err(|e| {
            ApiError::internal(
                format!("Failed to tokenize rerank document {index}: {e}"),
                names::ERROR_TYPE_TOKENIZER,
            )
        })?;
        let doc_tokens_non_empty = if doc_tokens.is_empty() {
            vec![1]
        } else {
            doc_tokens
        };
        let pair_tokens_non_empty = if pair_tokens.is_empty() {
            vec![1]
        } else {
            pair_tokens
        };

        total_prompt_tokens = total_prompt_tokens.saturating_add(pair_tokens_non_empty.len());

        let doc_embed = backend
            .embed(&doc_tokens_non_empty, DEFAULT_RERANK_EMBED_DIMS)
            .map_err(|e| {
                ApiError::internal(
                    format!("Failed to embed rerank document {index}: {e}"),
                    names::ERROR_TYPE_INFERENCE,
                )
            })?;
        let pair_embed = backend
            .embed(&pair_tokens_non_empty, DEFAULT_RERANK_EMBED_DIMS)
            .map_err(|e| {
                ApiError::internal(
                    format!("Failed to embed rerank pair {index}: {e}"),
                    names::ERROR_TYPE_INFERENCE,
                )
            })?;

        let relevance_score = match backend.score_cross_encoder(&pair_tokens_non_empty) {
            Ok(Some(cross_score)) => {
                let prob = 1.0_f32 / (1.0_f32 + (-cross_score).exp());
                prob.clamp(0.0001_f32, 0.9999_f32)
            }
            Ok(None) => score_rerank_pair(
                query_trimmed,
                doc_text,
                &query_tokens_non_empty,
                &doc_tokens_non_empty,
                &query_embed,
                &doc_embed,
                &pair_embed,
            ),
            Err(err) => {
                tracing::debug!(error = %err, "cross encoder scoring failed; falling back to heuristic");
                score_rerank_pair(
                    query_trimmed,
                    doc_text,
                    &query_tokens_non_empty,
                    &doc_tokens_non_empty,
                    &query_embed,
                    &doc_embed,
                    &pair_embed,
                )
            }
        };

        pair_token_lists.push(pair_tokens_non_empty);
        results.push(RerankResultItem {
            index,
            relevance_score,
            document: return_docs.then(|| RerankDocument {
                text: doc_text.to_owned(),
            }),
        });
    }

    let super_chunks = build_rerank_prefill_super_chunks(&pair_token_lists);
    let batched_tokens: usize = super_chunks.iter().map(|c| c.packed_tokens.len()).sum();
    let prompt_tokens = batched_tokens.max(total_prompt_tokens);

    results.sort_by(|a, b| {
        b.relevance_score
            .total_cmp(&a.relevance_score)
            .then_with(|| a.index.cmp(&b.index))
    });

    if let Some(top_n) = req.top_n {
        results.truncate(top_n);
    }

    let response = RerankResponse {
        model,
        object: names::OBJECT_LIST.to_owned(),
        results,
        usage: RerankUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    };
    Ok((response, super_chunks))
}

/// Handler for `POST /v1/rerank`, `/v1/reranking`, `/rerank`, and `/reranking` (`L137.F.1`).
///
/// # Errors
/// Returns [`ApiError`] if the request is malformed or scoring fails.
pub async fn handle_rerank(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<RerankRequest>,
) -> Result<Response, ApiError> {
    if state.is_shutting_down() {
        return Err(ApiError::internal(
            names::STATUS_INTERNAL_SERVER_ERROR_TEXT,
            names::ERROR_TYPE_SERVER,
        ));
    }

    let est_tokens = req
        .query
        .len()
        .div_ceil(4)
        .saturating_add(req.documents.len())
        .max(1);
    let (_cap, mut budget_reservation) = state.authorize_and_reserve_model_quota(
        client.as_ref().map(|axum::Extension(c)| c),
        req.model.as_deref(),
        est_tokens,
        0,
    )?;

    let backend = Arc::clone(&state.backend);
    let (response, super_chunks) =
        tokio::task::spawn_blocking(move || execute_rerank(&req, backend.as_ref()))
            .await
            .map_err(|join_err| {
                ApiError::internal(
                    format!("Rerank worker task failed: {join_err}"),
                    names::ERROR_TYPE_INFERENCE,
                )
            })??;
    if let Some(ref mut reservation) = budget_reservation {
        let usage = reservation.commit_actual(response.usage.prompt_tokens as u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed rerank quota usage"
        );
    }
    tracing::debug!(
        super_chunks = super_chunks.len(),
        prompt_tokens = response.usage.prompt_tokens,
        results = response.results.len(),
        "completed batched rerank scoring"
    );
    state.track_prompt_tokens(response.usage.prompt_tokens);

    Ok(Json(response).into_response())
}
