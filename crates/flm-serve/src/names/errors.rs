//! Error type names and tracing field identifiers.

#![forbid(unsafe_code)]

/// Error category for invalid client requests.
pub const ERROR_TYPE_INVALID_REQUEST: &str = "invalid_request_error";
/// Error category for authentication failures.
pub const ERROR_TYPE_AUTHENTICATION: &str = "authentication_error";
/// Error category for permission / authorization failures.
pub const ERROR_TYPE_PERMISSION: &str = "permission_error";
/// Error category for rate limiting rejections.
pub const ERROR_TYPE_RATE_LIMIT: &str = "rate_limit_error";
/// Error category for internal server errors.
pub const ERROR_TYPE_SERVER: &str = "server_error";
/// Error category for missing resource lookups.
pub const ERROR_TYPE_NOT_FOUND: &str = "not_found_error";
/// Error category for template formatting failures.
pub const ERROR_TYPE_TEMPLATE: &str = "template_error";
/// Error category for tokenization failures.
pub const ERROR_TYPE_TOKENIZER: &str = "tokenizer_error";
/// Error category for model inference execution errors.
pub const ERROR_TYPE_INFERENCE: &str = "inference_error";

/// Root tracing span name for HTTP requests.
pub const SPAN_HTTP_REQUEST: &str = "http_request";
/// Tracing field name for request ID.
pub const TRACE_FIELD_REQUEST_ID: &str = "request_id";
/// Tracing field name for HTTP method.
pub const TRACE_FIELD_METHOD: &str = "method";
/// Tracing field name for request URI.
pub const TRACE_FIELD_URI: &str = "uri";
/// Tracing field name for response HTTP status code.
pub const TRACE_FIELD_STATUS: &str = "status";
/// Tracing field name for request processing latency.
pub const TRACE_FIELD_LATENCY_MS: &str = "latency_ms";
/// Fallback placeholder value for unknown request properties.
pub const VALUE_UNKNOWN: &str = "unknown";
/// Prefix used when generating random request IDs.
pub const PREFIX_REQUEST_ID: &str = "req-";

/// Machine-readable error code when token-bucket rate limit is exceeded.
pub const ERROR_CODE_RATE_LIMIT_EXCEEDED: &str = "rate_limit_exceeded";
/// Machine-readable error code when admission queue depth is exceeded.
pub const ERROR_CODE_QUEUE_FULL: &str = "queue_full";
/// Machine-readable error code when admission is rejected.
pub const ERROR_CODE_ADMISSION_REJECTED: &str = "admission_rejected";
/// Machine-readable error code when insecure transport is refused.
pub const ERROR_CODE_INSECURE_TRANSPORT: &str = "insecure_transport_refused";
/// Machine-readable error code when request header limits are exceeded.
pub const ERROR_CODE_HEADER_LIMIT_EXCEEDED: &str = "header_limit_exceeded";
/// Machine-readable error code when message count limits are exceeded.
pub const ERROR_CODE_MESSAGE_LIMIT_EXCEEDED: &str = "message_limit_exceeded";
/// Machine-readable error code when prompt token limits are exceeded.
pub const ERROR_CODE_PROMPT_LIMIT_EXCEEDED: &str = "prompt_limit_exceeded";
/// Machine-readable error code when an unsupported `OpenAI` request parameter is supplied.
pub const ERROR_CODE_UNSUPPORTED_PARAMETER: &str = "unsupported_parameter";
/// Machine-readable error code when an invalid request parameter is supplied.
pub const ERROR_CODE_INVALID_PARAMETER: &str = "invalid_parameter";
/// Machine-readable error code when a `Last-Event-ID` or `x-flm-resume-completion-id` stream has expired or is unavailable.
pub const ERROR_CODE_REPLAY_STREAM_EXPIRED: &str = "replay_stream_expired";

/// `OpenAI` request parameter name: `logit_bias`.
pub const PARAM_LOGIT_BIAS: &str = "logit_bias";
/// `OpenAI` request parameter name: `logprobs`.
pub const PARAM_LOGPROBS: &str = "logprobs";
/// `OpenAI` request parameter name: `top_logprobs`.
pub const PARAM_TOP_LOGPROBS: &str = "top_logprobs";
/// `OpenAI` request parameter name: `n`.
pub const PARAM_N: &str = "n";
/// `OpenAI` request parameter name: `service_tier`.
pub const PARAM_SERVICE_TIER: &str = "service_tier";
/// `OpenAI` request parameter name: `best_of`.
pub const PARAM_BEST_OF: &str = "best_of";
