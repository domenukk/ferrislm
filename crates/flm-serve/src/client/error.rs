//! Error types for the Flm remote inference client (`docs/design/serve.md` §16.6, `L104.A.1`).
//!
//! Enforces typed, contextual error reporting with `RemoteQuotaSnapshot` and `QuotaExhausted` classification.

#![forbid(unsafe_code)]

use crate::{client::config::RemoteQuotaSnapshot, error::ErrorResponse};

/// Typed errors emitted by [`crate::client::RemoteBackend`].
#[derive(Debug, thiserror::Error)]
pub enum RemoteClientError {
    /// Invalid target endpoint URL format.
    #[error("Invalid endpoint URL: {0}")]
    InvalidUrl(String),

    /// Plain HTTP connection to non-loopback host was refused per security posture.
    #[error("Insecure transport refused: {0}")]
    InsecureTransportRefused(String),

    /// HTTP request transport or networking failure.
    #[error("HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),

    /// Hard quota or billing limit reached (`HTTP 402`, `insufficient_quota`, `daily_token_budget_exceeded`,
    /// `total_token_budget_exceeded`, or `Retry-After > RemainingDeadline`). Fails immediately with `0` retries (`L104.A.1`).
    #[error("Quota exhausted (HTTP {status}): {message}")]
    QuotaExhausted {
        /// HTTP status code (`402` or `429`).
        status: u16,
        /// Error message text.
        message: String,
        /// Optional parsed `OpenAI` error envelope.
        error_response: Option<Box<ErrorResponse>>,
        /// Parsed rate-limit and quota header snapshot.
        quota_snapshot: Box<RemoteQuotaSnapshot>,
    },

    /// HTTP status code error with server error response.
    #[error("HTTP error {status}: {message}")]
    HttpStatus {
        /// HTTP status code number.
        status: u16,
        /// Error message text.
        message: String,
        /// Optional parsed `OpenAI` error envelope.
        error_response: Option<Box<ErrorResponse>>,
    },

    /// JSON serialization or deserialization failure.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    /// Stream parsing failure or unexpected termination.
    #[error("Stream error: {0}")]
    Stream(String),

    /// Remote SSE stream reached EOF before emitting terminal `[DONE]`.
    #[error("SSE stream truncated before [DONE]: {0}")]
    StreamTruncated(String),

    /// Server reported an SSE replay ring gap (`event: flm.replay_gap`) when resuming a stream (`P1-5`).
    #[error("SSE replay gap: missed events {missed_from_seq}..{resumed_at_seq}")]
    ReplayGap {
        /// First missed 1-indexed sequence number (`last_seq + 1`).
        missed_from_seq: u64,
        /// Sequence number at which the retained ring resumes.
        resumed_at_seq: u64,
    },

    /// Generation request aborted by caller.
    #[error("Generation request was aborted")]
    Aborted,

    /// Execution failure in sync bridge or runtime.
    #[error("Internal runtime bridge error: {0}")]
    RuntimeBridge(String),
}

impl RemoteClientError {
    /// Returns `true` if this error represents hard quota exhaustion (`0` retries).
    #[must_use]
    pub const fn is_quota_exhausted(&self) -> bool {
        matches!(self, Self::QuotaExhausted { .. })
    }

    /// Returns the attached [`RemoteQuotaSnapshot`] if present.
    #[must_use]
    pub fn quota_snapshot(&self) -> Option<&RemoteQuotaSnapshot> {
        match self {
            Self::QuotaExhausted { quota_snapshot, .. } => Some(quota_snapshot),
            _ => None,
        }
    }
}
