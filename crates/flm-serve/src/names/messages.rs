//! Diagnostic, error, and default value message strings.

#![forbid(unsafe_code)]

/// Error message for invalid or absent bearer authorization tokens.
pub const MSG_INVALID_BEARER_TOKEN: &str = "Invalid or missing API bearer token";
/// Error message when request body exceeds configured byte limit.
pub const MSG_PAYLOAD_TOO_LARGE: &str = "HTTP request body exceeds configured limit";
/// Error message when an unrecognized endpoint path is requested.
pub const MSG_ENDPOINT_NOT_FOUND: &str = "Endpoint not found";
/// Error message when requested model identifier does not match loaded model.
pub const MSG_MODEL_NOT_FOUND: &str = "Model not found";
/// Error message when chat messages array is empty.
pub const MSG_EMPTY_MESSAGES: &str = "Field 'messages' must not be empty";
/// Error message when server startup is invoked more than once.
pub const MSG_SERVER_ALREADY_STARTED: &str = "Server already started";
/// Error message when generation or connection times out.
pub const MSG_REQUEST_TIMEOUT: &str = "Request timed out";
/// Default organization or owner identifier in model descriptors.
pub const DEFAULT_OWNED_BY: &str = "flm";
/// Environment variable name for API key authentication.
pub const ENV_FLM_API_KEY: &str = "FLM_API_KEY";
/// ID prefix for chat completion objects.
pub const PREFIX_CHAT_COMPLETION_ID: &str = "chatcmpl-";
/// ID prefix for text completion objects.
pub const PREFIX_COMPLETION_ID: &str = "cmpl-";
/// Prefix for hex-encoded byte tokens.
pub const PREFIX_HEX_BYTE_TOKEN: &str = "<0x";
/// Suffix character for hex-encoded byte tokens.
pub const SUFFIX_HEX_BYTE_TOKEN: char = '>';

/// HTTP status description: OK.
pub const STATUS_OK_TEXT: &str = "OK";
/// HTTP status description: Bad Request.
pub const STATUS_BAD_REQUEST_TEXT: &str = "Bad Request";
/// HTTP status description: Unauthorized.
pub const STATUS_UNAUTHORIZED_TEXT: &str = "Unauthorized";
/// HTTP status description: Forbidden.
pub const STATUS_FORBIDDEN_TEXT: &str = "Forbidden";
/// HTTP status description: Not Found.
pub const STATUS_NOT_FOUND_TEXT: &str = "Not Found";
/// HTTP status description: Gone.
pub const STATUS_GONE_TEXT: &str = "Gone";
/// HTTP status description: Payload Too Large.
pub const STATUS_PAYLOAD_TOO_LARGE_TEXT: &str = "Payload Too Large";
/// HTTP status description: Unsupported Media Type.
pub const STATUS_UNSUPPORTED_MEDIA_TYPE_TEXT: &str = "Unsupported Media Type";
/// HTTP status description: Too Many Requests.
pub const STATUS_TOO_MANY_REQUESTS_TEXT: &str = "Too Many Requests";
/// HTTP status description: Internal Server Error.
pub const STATUS_INTERNAL_SERVER_ERROR_TEXT: &str = "Internal Server Error";
/// HTTP status description: Not Implemented.
pub const STATUS_NOT_IMPLEMENTED_TEXT: &str = "Not Implemented";
/// Status string for healthy service checks.
pub const STATUS_HEALTH_OK: &str = "ok";

/// Error message indicating embeddings generation is unsupported.
pub const ERR_MSG_EMBEDDINGS_UNSUPPORTED: &str =
    "Embeddings are not supported by this generative causal language model checkpoint";
/// Error message indicating dynamic model pulling is unsupported.
pub const ERR_MSG_PULL_UNSUPPORTED: &str =
    "Model pulling is not supported; Flm models are loaded via 'flm fetch' or 'flm repack'";
/// Error message indicating multiple candidate sequence generation is unsupported.
pub const ERR_MSG_N_UNSUPPORTED: &str =
    "n > 1 is not supported; Flm supports single-sequence generation (n = 1)";
/// Error message indicating `best_of` selection is unsupported.
pub const ERR_MSG_BEST_OF_UNSUPPORTED: &str =
    "best_of > 1 is not supported; Flm supports single-sequence generation";
/// Error message indicating logit bias adjustments are unsupported.
pub const ERR_MSG_LOGIT_BIAS_UNSUPPORTED: &str = "logit_bias is not supported by this engine";
/// Error message indicating token log-probabilities are unsupported.
pub const ERR_MSG_LOGPROBS_UNSUPPORTED: &str = "logprobs is not supported by this engine";
/// Error message indicating top-k token log-probabilities are unsupported.
pub const ERR_MSG_TOP_LOGPROBS_UNSUPPORTED: &str = "top_logprobs is not supported by this engine";
/// Error message indicating cloud service tier selection is unsupported.
pub const ERR_MSG_SERVICE_TIER_UNSUPPORTED: &str = "service_tier is not supported by this engine";
/// Error message indicating prompt must not be empty.
pub const ERR_MSG_EMPTY_PROMPT: &str = concat!("", "prompt array must not be empty");
/// Error message indicating strict JSON schema is unsupported without constrained decoding.
pub const ERR_MSG_STRICT_JSON_SCHEMA_UNSUPPORTED: &str = "strict json_schema response_format is unsupported: backend does not provide constrained decoding";
/// Error message when server is shutting down.
pub const ERR_MSG_SERVER_SHUTTING_DOWN: &str = "Server is shutting down";
/// Status string for service ready.
pub const STATUS_READY: &str = "ready";
/// Status string for service not ready.
pub const STATUS_NOT_READY: &str = "not_ready";
/// Prompt instruction appended when JSON object output is requested.
pub const INSTRUCTION_JSON_OBJECT_OUTPUT: &str =
    "\nYou must format your entire response as a valid JSON object.";
/// Standard newline character sequence.
pub const NEWLINE: &str = "\n";
/// Standard double newline delimiter sequence.
pub const DOUBLE_NEWLINE: &str = "\n\n";

/// Error message when client sends an unsupported WebSocket protocol version.
pub const ERR_MSG_UNSUPPORTED_PROTOCOL_VERSION: &str = "Unsupported protocol version";
/// Decision string for tool denial.
pub const DECISION_DENY: &str = "deny";
/// Tool approval preview string for approved decision.
pub const APPROVAL_PREVIEW_APPROVED: &str = "Approved";
/// Tool approval preview string for denied decision.
pub const APPROVAL_PREVIEW_DENIED: &str = "Denied";
/// Prefix for turn identifier strings.
pub const PREFIX_TURN_ID: &str = "turn_";
/// Prefix for message identifier strings.
pub const PREFIX_MSG_ID: &str = "msg_";
/// Default fallback tool name when name is omitted in delta.
pub const DEFAULT_FALLBACK_TOOL_NAME: &str = "tool";

/// Error message when wildcard CORS origin is specified with an active API key.
pub const MSG_CORS_WILDCARD_WITH_KEY: &str =
    "Wildcard CORS origin '*' is not permitted when an API key is configured";
/// Error message when token-bucket rate limit is exceeded.
pub const MSG_RATE_LIMIT_EXCEEDED: &str = "Rate limit exceeded, please retry later";
/// Error message when request queue is saturated.
pub const MSG_QUEUE_FULL: &str = "Server queue is full, please retry later";
/// Error message when request header count exceeds limit.
pub const MSG_MAX_HEADER_COUNT_EXCEEDED: &str =
    "HTTP request header count exceeds configured limit";
/// Error message when request header size exceeds limit.
pub const MSG_MAX_HEADER_SIZE_EXCEEDED: &str = "HTTP request header size exceeds configured limit";
/// Error message when chat messages count exceeds limit.
pub const MSG_TOO_MANY_MESSAGES: &str = "Number of chat messages exceeds configured limit";
/// Error message when prompt tokens exceed limit.
pub const MSG_PROMPT_TOO_LONG: &str = concat!("", "Prompt token count exceeds configured limit");
/// Error message when insecure HTTP is used to non-loopback host.
pub const MSG_INSECURE_TRANSPORT_REFUSED: &str = "Refusing insecure plaintext HTTP transport to non-loopback host. Enable --allow-insecure-transport to override";
/// Error message when only one of TLS cert or key is provided.
pub const MSG_TLS_CONFIG_INCOMPLETE: &str =
    "Both --tls-cert and --tls-key must be provided together";
/// Error message when TLS certificate or key file cannot be read.
pub const MSG_TLS_FILE_READ_FAILED: &str = "Failed to read TLS certificate or private key file";
/// Trace log redaction notice for prompts.
pub const MSG_PROMPT_REDACTED_NOTICE: &str = concat!("", "[PROMPT REDACTED FOR LOG HYGIENE]");
/// Trace log redaction notice for completions.
pub const MSG_COMPLETION_REDACTED_NOTICE: &str = "[COMPLETION REDACTED FOR LOG HYGIENE]";

/// PEM certificate block start delimiter.
pub const PEM_CERT_BEGIN: &str = "-----BEGIN CERTIFICATE-----";
/// PEM certificate block end delimiter.
pub const PEM_CERT_END: &str = "-----END CERTIFICATE-----";
/// PEM PKCS#8 private key block start delimiter.
pub const PEM_PKCS8_KEY_BEGIN: &str = "-----BEGIN PRIVATE KEY-----";
/// PEM PKCS#8 private key block end delimiter.
pub const PEM_PKCS8_KEY_END: &str = "-----END PRIVATE KEY-----";
/// PEM PKCS#1 RSA private key block start delimiter.
pub const PEM_PKCS1_KEY_BEGIN: &str = "-----BEGIN RSA PRIVATE KEY-----";
/// PEM PKCS#1 RSA private key block end delimiter.
pub const PEM_PKCS1_KEY_END: &str = "-----END RSA PRIVATE KEY-----";
/// PEM SEC1 EC private key block start delimiter.
pub const PEM_SEC1_KEY_BEGIN: &str = "-----BEGIN EC PRIVATE KEY-----";
/// PEM SEC1 EC private key block end delimiter.
pub const PEM_SEC1_KEY_END: &str = "-----END EC PRIVATE KEY-----";
/// ALPN protocol identifier for HTTP/1.1.
pub const ALPN_HTTP_1_1: &[u8] = b"http/1.1";
