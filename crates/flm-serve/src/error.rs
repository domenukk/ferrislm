//! Error types and JSON error formatting for the Flm serving runtime.
//!
//! Standardizes error responses against the `OpenAI` API schema:
//! `{ "error": { "message": "...", "type": "...", "param": null, "code": null } }`.

#![forbid(unsafe_code)]

#[cfg(not(target_arch = "wasm32"))]
use axum::response::IntoResponse;
use serde::{Deserialize, Serialize};

use crate::names;

/// Configuration errors during server initialization.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// Configuration parameter or constraint validation error.
    #[error("Configuration validation error: {0}")]
    Invalid(String),
}

/// Standardized JSON error response envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorResponse {
    /// Nested error details.
    pub error: ErrorDetails,
}

/// Details of an API error matching `OpenAI` conventions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorDetails {
    /// Human-readable error message.
    pub message: String,
    /// Categorical error type identifier.
    pub r#type: String,
    /// Parameter causing the error, if applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
    /// Machine-readable error code identifier, if applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// Typed API error categories returned by HTTP handlers.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    /// Client error due to malformed payload or parameters (HTTP 400).
    #[error("Bad Request: {message}")]
    BadRequest {
        /// Explanation of error.
        message: String,
        /// Invalid parameter name.
        param: Option<String>,
        /// Specific error code.
        code: Option<String>,
    },
    /// Request lacking valid credentials when required (HTTP 401).
    #[error("Unauthorized: {message}")]
    Unauthorized {
        /// Explanation of authentication failure.
        message: String,
    },
    /// Request forbidden due to insufficient permissions (HTTP 403).
    #[error("Forbidden: {message}")]
    Forbidden {
        /// Explanation of access denial.
        message: String,
    },
    /// Target resource or endpoint not found (HTTP 404).
    #[error("Not Found: {message}")]
    NotFound {
        /// Explanation of missing resource.
        message: String,
    },
    /// Target stream or ephemeral resource has expired and is permanently gone (HTTP 410).
    #[error("Gone: {message}")]
    Gone {
        /// Explanation of expired resource.
        message: String,
        /// Machine-readable error code.
        code: Option<String>,
    },
    /// Request payload exceeded configured body limit (HTTP 413).
    #[error("Payload Too Large: {message}")]
    PayloadTooLarge {
        /// Explanation of exceeded limit.
        message: String,
    },
    /// Request carried an unsupported or stacked `Content-Encoding` / media coding (HTTP 415).
    #[error("Unsupported Media Type: {message}")]
    UnsupportedMediaType {
        /// Explanation of unsupported content coding or media type.
        message: String,
    },
    /// Request was syntactically valid but semantically unprocessable (HTTP 422).
    #[error("Unprocessable Entity: {message}")]
    UnprocessableEntity {
        /// Explanation of why the payload cannot be processed.
        message: String,
        /// Machine-readable error code.
        code: Option<String>,
    },
    /// Request rejected due to rate limiting or queue depth (HTTP 429).
    #[error("Too Many Requests: {message}")]
    RateLimited {
        /// Explanation of rate limit.
        message: String,
        /// Machine-readable error code.
        code: Option<String>,
        /// Seconds until retry is permitted.
        retry_after_secs: Option<u64>,
    },
    /// Internal failure in template, tokenization, or inference (HTTP 500).
    #[error("Internal Server Error: {message}")]
    Internal {
        /// Explanation of server failure.
        message: String,
        /// Categorical error classification tag.
        err_type: &'static str,
    },
    /// Endpoint not implemented (HTTP 501).
    #[error("Not Implemented: {message}")]
    NotImplemented {
        /// Explanation of unimplemented endpoint.
        message: String,
    },
    /// Temporary overload or active model-lease exhaustion (HTTP 503).
    #[error("Service Unavailable: {message}")]
    ServiceUnavailable {
        /// Explanation of transient unavailability.
        message: String,
        /// Optional seconds until caller should retry.
        retry_after_secs: Option<u64>,
    },
    /// Underlying transport I/O error.
    #[error("IO Error: {0}")]
    Io(#[from] std::io::Error),
}

impl ApiError {
    /// Create a [`ApiError::BadRequest`] with message.
    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::BadRequest {
            message: message.into(),
            param: None,
            code: None,
        }
    }

    /// Create a [`ApiError::BadRequest`] for an unsupported `OpenAI` request parameter (`unsupported_parameter`).
    #[must_use]
    pub fn unsupported_parameter(param: impl Into<String>, reason: impl Into<String>) -> Self {
        let param_str = param.into();
        let reason_str = reason.into();
        Self::BadRequest {
            message: format!(
                "Unsupported parameter '{}' ({}): {}",
                param_str,
                names::ERROR_CODE_UNSUPPORTED_PARAMETER,
                reason_str
            ),
            param: Some(param_str),
            code: Some(names::ERROR_CODE_UNSUPPORTED_PARAMETER.to_owned()),
        }
    }

    /// Create a [`ApiError::BadRequest`] for an invalid request parameter (`invalid_parameter`).
    #[must_use]
    pub fn invalid_parameter(param: impl Into<String>, reason: impl Into<String>) -> Self {
        let param_str = param.into();
        let reason_str = reason.into();
        Self::BadRequest {
            message: format!("Invalid parameter '{param_str}': {reason_str}"),
            param: Some(param_str),
            code: Some(names::ERROR_CODE_INVALID_PARAMETER.to_owned()),
        }
    }

    /// Create a [`ApiError::Unauthorized`] with message.
    #[must_use]
    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self::Unauthorized {
            message: message.into(),
        }
    }

    /// Create a [`ApiError::Forbidden`] with message.
    #[must_use]
    pub fn forbidden(message: impl Into<String>) -> Self {
        Self::Forbidden {
            message: message.into(),
        }
    }

    /// Create a [`ApiError::NotFound`] with message.
    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::NotFound {
            message: message.into(),
        }
    }

    /// Create a [`ApiError::Gone`] (`HTTP 410 Gone`) indicating an expired or unavailable SSE replay stream (`replay_stream_expired`).
    #[must_use]
    pub fn replay_stream_expired(message: impl Into<String>) -> Self {
        Self::Gone {
            message: message.into(),
            code: Some(names::ERROR_CODE_REPLAY_STREAM_EXPIRED.to_owned()),
        }
    }

    /// Create a [`ApiError::UnsupportedMediaType`] (`HTTP 415 Unsupported Media Type`).
    #[must_use]
    pub fn unsupported_media_type(message: impl Into<String>) -> Self {
        Self::UnsupportedMediaType {
            message: message.into(),
        }
    }

    /// Create an [`ApiError::UnprocessableEntity`] (`HTTP 422 Unprocessable Entity`).
    #[must_use]
    pub fn unprocessable_entity(message: impl Into<String>, code: Option<&str>) -> Self {
        Self::UnprocessableEntity {
            message: message.into(),
            code: code.map(str::to_owned),
        }
    }

    /// Create a [`ApiError::Internal`] with message and error type.
    #[must_use]
    pub fn internal(message: impl Into<String>, err_type: &'static str) -> Self {
        Self::Internal {
            message: message.into(),
            err_type,
        }
    }

    /// Create a [`ApiError::NotImplemented`] with message.
    #[must_use]
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self::NotImplemented {
            message: message.into(),
        }
    }

    /// Create a [`ApiError::ServiceUnavailable`] (`HTTP 503 Service Unavailable`) with optional retry delay.
    #[must_use]
    pub fn service_unavailable(message: impl Into<String>, retry_after_secs: Option<u64>) -> Self {
        Self::ServiceUnavailable {
            message: message.into(),
            retry_after_secs,
        }
    }

    /// Create a [`ApiError::RateLimited`] with message, optional code, and optional retry-after.
    #[must_use]
    pub fn rate_limited(
        message: impl Into<String>,
        code: Option<String>,
        retry_after_secs: Option<u64>,
    ) -> Self {
        Self::RateLimited {
            message: message.into(),
            code,
            retry_after_secs,
        }
    }

    /// Return the HTTP status code corresponding to this error.
    #[must_use]
    pub const fn http_status(&self) -> http::StatusCode {
        match self {
            Self::BadRequest { .. } => http::StatusCode::BAD_REQUEST,
            Self::Unauthorized { .. } => http::StatusCode::UNAUTHORIZED,
            Self::Forbidden { .. } => http::StatusCode::FORBIDDEN,
            Self::NotFound { .. } => http::StatusCode::NOT_FOUND,
            Self::Gone { .. } => http::StatusCode::GONE,
            Self::PayloadTooLarge { .. } => http::StatusCode::PAYLOAD_TOO_LARGE,
            Self::UnsupportedMediaType { .. } => http::StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Self::UnprocessableEntity { .. } => http::StatusCode::UNPROCESSABLE_ENTITY,
            Self::RateLimited { .. } => http::StatusCode::TOO_MANY_REQUESTS,
            Self::Internal { .. } | Self::Io(_) => http::StatusCode::INTERNAL_SERVER_ERROR,
            Self::NotImplemented { .. } => http::StatusCode::NOT_IMPLEMENTED,
            Self::ServiceUnavailable { .. } => http::StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    /// Return the numeric HTTP status code corresponding to this error.
    #[must_use]
    pub const fn status_code(&self) -> u16 {
        self.http_status().as_u16()
    }

    /// Return the standard HTTP status reason text corresponding to this error.
    #[must_use]
    pub const fn status_text(&self) -> &'static str {
        match self {
            Self::BadRequest { .. } => names::STATUS_BAD_REQUEST_TEXT,
            Self::Unauthorized { .. } => names::STATUS_UNAUTHORIZED_TEXT,
            Self::Forbidden { .. } => names::STATUS_FORBIDDEN_TEXT,
            Self::NotFound { .. } => names::STATUS_NOT_FOUND_TEXT,
            Self::Gone { .. } => names::STATUS_GONE_TEXT,
            Self::PayloadTooLarge { .. } => names::STATUS_PAYLOAD_TOO_LARGE_TEXT,
            Self::UnsupportedMediaType { .. } => names::STATUS_UNSUPPORTED_MEDIA_TYPE_TEXT,
            Self::UnprocessableEntity { .. } => "Unprocessable Entity",
            Self::RateLimited { .. } => names::STATUS_TOO_MANY_REQUESTS_TEXT,
            Self::Internal { .. } | Self::Io(_) => names::STATUS_INTERNAL_SERVER_ERROR_TEXT,
            Self::NotImplemented { .. } => names::STATUS_NOT_IMPLEMENTED_TEXT,
            Self::ServiceUnavailable { .. } => "Service Unavailable",
        }
    }

    /// Convert this error into an [`ErrorResponse`] payload.
    #[must_use]
    pub fn to_error_response(&self) -> ErrorResponse {
        let (message, err_type, param, code) = match self {
            Self::BadRequest {
                message,
                param,
                code,
            } => (
                message.clone(),
                names::ERROR_TYPE_INVALID_REQUEST.to_owned(),
                param.clone(),
                code.clone(),
            ),
            Self::Unauthorized { message } => (
                message.clone(),
                names::ERROR_TYPE_AUTHENTICATION.to_owned(),
                None,
                None,
            ),
            Self::Forbidden { message } => (
                message.clone(),
                names::ERROR_TYPE_PERMISSION.to_owned(),
                None,
                None,
            ),
            Self::NotFound { message } => (
                message.clone(),
                names::ERROR_TYPE_NOT_FOUND.to_owned(),
                None,
                None,
            ),
            Self::Gone { message, code } | Self::UnprocessableEntity { message, code } => (
                message.clone(),
                names::ERROR_TYPE_INVALID_REQUEST.to_owned(),
                None,
                code.clone(),
            ),
            Self::PayloadTooLarge { message }
            | Self::UnsupportedMediaType { message }
            | Self::NotImplemented { message } => (
                message.clone(),
                names::ERROR_TYPE_INVALID_REQUEST.to_owned(),
                None,
                None,
            ),
            Self::RateLimited { message, code, .. } => (
                message.clone(),
                names::ERROR_TYPE_RATE_LIMIT.to_owned(),
                None,
                code.clone(),
            ),
            Self::Internal { message, err_type } => {
                (message.clone(), (*err_type).to_owned(), None, None)
            }
            Self::ServiceUnavailable { message, .. } => (
                message.clone(),
                names::ERROR_TYPE_SERVER.to_owned(),
                None,
                Some("service_unavailable".to_owned()),
            ),
            Self::Io(err) => (
                format!("I/O failure: {err}"),
                names::ERROR_TYPE_SERVER.to_owned(),
                None,
                None,
            ),
        };
        ErrorResponse {
            error: ErrorDetails {
                message,
                r#type: err_type,
                param,
                code,
            },
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        let status = self.http_status();
        let retry_after = match self {
            Self::RateLimited {
                retry_after_secs: Some(secs),
                ..
            }
            | Self::ServiceUnavailable {
                retry_after_secs: Some(secs),
                ..
            } => Some(secs),
            _ => None,
        };
        let mut response = (status, axum::Json(self.to_error_response())).into_response();
        if let Some(secs) = retry_after {
            let header_name = http::HeaderName::from_static(names::HEADER_RETRY_AFTER);
            let val = http::HeaderValue::from(secs);
            response.headers_mut().insert(header_name, val);
        }
        response
    }
}
