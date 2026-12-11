//! `OpenAI` chat completion route parameter validation and handler re-exports.
//!
//! Enforces `docs/design/serve.md` §16.2.1 & §16.3: rejects unsupported `OpenAI` request parameters
//! (`logit_bias`, `logprobs`, `top_logprobs`, `n > 1`, `service_tier`) with a typed `400 Bad Request`
//! (`unsupported_parameter` error body naming the rejected field).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
pub use crate::api::chat::handle_chat_completions;
#[cfg(not(target_arch = "wasm32"))]
pub mod scheduler;
#[cfg(not(target_arch = "wasm32"))]
pub use scheduler::{
    coordinate_runtime_chat_turn, extract_request_priority, resolve_request_tenant_scope,
};

use crate::{api::dto::ChatCompletionRequest, error::ApiError, names};

/// Unsupported `OpenAI` request parameter rejected with HTTP `400 Bad Request` (`unsupported_parameter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnsupportedField {
    /// Token likelihood bias map (`logit_bias`).
    LogitBias,
    /// Token log-probability flag (`logprobs`).
    Logprobs,
    /// Top-k token log-probabilities count (`top_logprobs`).
    TopLogprobs,
    /// Multi-candidate completion count (`n != 1`).
    N,
    /// `OpenAI` cloud tier selection (`service_tier`).
    ServiceTier,
    /// Legacy completion `best_of` candidate count (`best_of > 1`).
    BestOf,
}

impl UnsupportedField {
    /// Return the canonical `OpenAI` wire field name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LogitBias => names::PARAM_LOGIT_BIAS,
            Self::Logprobs => names::PARAM_LOGPROBS,
            Self::TopLogprobs => names::PARAM_TOP_LOGPROBS,
            Self::N => names::PARAM_N,
            Self::ServiceTier => names::PARAM_SERVICE_TIER,
            Self::BestOf => names::PARAM_BEST_OF,
        }
    }

    /// Return the human-readable rejection reason for this unsupported parameter.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::LogitBias => names::ERR_MSG_LOGIT_BIAS_UNSUPPORTED,
            Self::Logprobs => names::ERR_MSG_LOGPROBS_UNSUPPORTED,
            Self::TopLogprobs => names::ERR_MSG_TOP_LOGPROBS_UNSUPPORTED,
            Self::N => names::ERR_MSG_N_UNSUPPORTED,
            Self::ServiceTier => names::ERR_MSG_SERVICE_TIER_UNSUPPORTED,
            Self::BestOf => names::ERR_MSG_BEST_OF_UNSUPPORTED,
        }
    }

    /// Convert this [`UnsupportedField`] into a `400 Bad Request` [`ApiError`].
    #[must_use]
    pub fn into_api_error(self) -> ApiError {
        ApiError::unsupported_parameter(self.as_str(), self.reason())
    }
}

impl std::fmt::Display for UnsupportedField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for UnsupportedField {}

impl From<UnsupportedField> for ApiError {
    fn from(field: UnsupportedField) -> Self {
        field.into_api_error()
    }
}

/// Validate that a [`ChatCompletionRequest`] does not contain unsupported `OpenAI` parameters.
///
/// # Errors
/// Returns [`UnsupportedField`] if `n != 1`, `logit_bias`, `logprobs`, `top_logprobs`, or `service_tier` is requested.
pub fn validate_unsupported_chat_fields(
    req: &ChatCompletionRequest,
) -> Result<(), UnsupportedField> {
    if let Some(n) = req.n
        && n != 1
    {
        return Err(UnsupportedField::N);
    }
    if let Some(best_of) = req.best_of
        && best_of != 1
    {
        return Err(UnsupportedField::BestOf);
    }
    if req.has_unsupported_logit_bias() {
        return Err(UnsupportedField::LogitBias);
    }
    if req.logprobs() == Some(true) {
        return Err(UnsupportedField::Logprobs);
    }
    if req.top_logprobs().is_some() {
        return Err(UnsupportedField::TopLogprobs);
    }
    if req.service_tier().is_some() {
        return Err(UnsupportedField::ServiceTier);
    }
    Ok(())
}
