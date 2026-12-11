//! HTTP methods, header keys, and MIME media types.

#![forbid(unsafe_code)]

/// HTTP GET method.
pub const METHOD_GET: &str = "GET";
/// HTTP POST method.
pub const METHOD_POST: &str = "POST";
/// HTTP OPTIONS method.
pub const METHOD_OPTIONS: &str = "OPTIONS";
/// HTTP DELETE method.
pub const METHOD_DELETE: &str = "DELETE";

/// Content-Length header.
pub const HEADER_CONTENT_LENGTH: &str = "content-length";
/// Content-Type header.
pub const HEADER_CONTENT_TYPE: &str = "content-type";
/// Authorization header.
pub const HEADER_AUTHORIZATION: &str = "authorization";
/// Access-Control-Allow-Origin header.
pub const HEADER_ACCESS_CONTROL_ALLOW_ORIGIN: &str = "access-control-allow-origin";
/// Access-Control-Allow-Headers header.
pub const HEADER_ACCESS_CONTROL_ALLOW_HEADERS: &str = "access-control-allow-headers";
/// Access-Control-Allow-Methods header.
pub const HEADER_ACCESS_CONTROL_ALLOW_METHODS: &str = "access-control-allow-methods";
/// Cache-Control header.
pub const HEADER_CACHE_CONTROL: &str = "cache-control";
/// Connection header.
pub const HEADER_CONNECTION: &str = "connection";
/// Retry-After header.
pub const HEADER_RETRY_AFTER: &str = "retry-after";
/// X-Request-ID header.
pub const HEADER_X_REQUEST_ID: &str = "x-request-id";
/// Flm session identification header (`docs/design/serve.md` §16.4, §16.4.7).
pub const HEADER_FLM_SESSION: &str = "x-flm-session";
/// Flm cached prefix token count response header.
pub const HEADER_FLM_CACHED_TOKENS: &str = "x-flm-cached-tokens";
/// Accept header.
pub const HEADER_ACCEPT: &str = "accept";
/// Host header.
pub const HEADER_HOST: &str = "host";
/// Bearer token scheme name.
pub const SCHEME_BEARER: &str = "bearer";
/// Bearer token header prefix.
pub const HEADER_BEARER_PREFIX: &str = "Bearer ";

/// JSON MIME type.
pub const MIME_APPLICATION_JSON: &str = "application/json";
/// Server-Sent Events MIME type.
pub const MIME_TEXT_EVENT_STREAM: &str = "text/event-stream";
/// NDJSON MIME type.
pub const MIME_APPLICATION_X_NDJSON: &str = "application/x-ndjson";
/// Cache control no-cache directive.
pub const MIME_CACHE_CONTROL_NO_CACHE: &str = "no-cache";
/// Connection close header value.
pub const MIME_CONNECTION_CLOSE: &str = "close";
/// Content-Type for Prometheus exposition format.
pub const MIME_PROMETHEUS_TEXT: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Wildcard CORS origin.
pub const CORS_ALLOW_ALL: &str = "*";
/// Default CORS allowed methods string.
pub const CORS_ALLOWED_METHODS: &str = "GET, POST, OPTIONS";

/// X-Forwarded-For header.
pub const HEADER_X_FORWARDED_FOR: &str = "x-forwarded-for";
/// Plain HTTP URL scheme.
pub const SCHEME_HTTP: &str = "http";
/// Secure HTTPS URL scheme.
pub const SCHEME_HTTPS: &str = "https";
/// Plain WebSocket URL scheme.
pub const SCHEME_WS: &str = "ws";
/// Secure WebSocket URL scheme.
pub const SCHEME_WSS: &str = "wss";
/// HTTP protocol prefix.
pub const PREFIX_HTTP: &str = "http://";
/// HTTPS protocol prefix.
pub const PREFIX_HTTPS: &str = "https://";
/// WebSocket protocol prefix.
pub const PREFIX_WS: &str = "ws://";
/// Secure WebSocket protocol prefix.
pub const PREFIX_WSS: &str = "wss://";

/// Flm client name identification header (`X-Flm-Client-Name`).
pub const HEADER_FLM_CLIENT_NAME: &str = "x-flm-client-name";
/// Unix domain socket URI scheme.
pub const SCHEME_UNIX: &str = "unix";
/// Unix domain socket URI prefix (`unix://`).
pub const PREFIX_UNIX: &str = "unix://";
/// Web message channel URI prefix (`web+flm://`).
pub const PREFIX_WEB_FLM: &str = "web+flm://";
/// Flm prefill scheduling priority header (`x-flm-priority`).
pub const HEADER_FLM_PRIORITY: &str = "x-flm-priority";
/// Flm 1-hop cluster routing loop-prevention header (`x-flm-hop`, `L162.B.1`).
pub const HEADER_FLM_HOP: &str = "x-flm-hop";
/// Flm cluster routing execution node response header (`x-flm-routed-node`, `L162.B.1`).
pub const HEADER_FLM_ROUTED_NODE: &str = "x-flm-routed-node";
/// Flm smart-tier routed model identifier response header (`x-flm-routed-model`).
pub const HEADER_FLM_ROUTED_MODEL: &str = "x-flm-routed-model";
/// Flm smart-tier routed tier slot response header (`x-flm-routing-tier`).
pub const HEADER_FLM_ROUTING_TIER: &str = "x-flm-routing-tier";
/// Flm smart-tier routing badge summary response header (`x-flm-routing-badge`).
pub const HEADER_FLM_ROUTING_BADGE: &str = "x-flm-routing-badge";
/// Flm per-request cloud routing policy override header (`x-flm-cloud-policy`).
pub const HEADER_FLM_CLOUD_POLICY: &str = "x-flm-cloud-policy";
/// Flm prefix-cache affinity group header (`x-flm-prefix-group`, `L162.B.1`).
pub const HEADER_FLM_PREFIX_GROUP: &str = "x-flm-prefix-group";
/// Fallback session identifier for stateless requests entering the prefill admission queue.
pub const DEFAULT_ANONYMOUS_SESSION_ID: &str = "anonymous-session";
