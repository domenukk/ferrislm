//! Log hygiene, trace logging helpers, and opt-in `[serve.logging] inference_requests` JSONL sink.
//!
//! Enforces `docs/design/serve.md` §16.7, TODO L14.19, and `docs/design/llama_cpp_parity.md` §6.4 (`L137.F.2`):
//! - Prompts and completion text are NEVER logged above `trace` level in standard tracing.
//! - API keys (`Authorization`, `x-api-key`, etc.) are NEVER logged at any level and are redacted
//!   to `"[REDACTED]"` in opt-in inference request JSONL logs.
//! - When `inference_requests_log_path` is `None` (the default), zero filesystem I/O occurs.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, RwLock},
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

use crate::names;
#[cfg(not(target_arch = "wasm32"))]
use crate::state::AppState;

/// Placeholder string substituted for redacted sensitive headers and JSON fields (`L137.F.2`).
pub const REDACTED_HEADER_VALUE: &str = "[REDACTED]";

/// Default maximum size (`10 MiB`) of an inference request JSONL log file before rotation (`L137.F.2`).
pub const DEFAULT_INFERENCE_LOG_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// Emit a trace-level log for a prompt with redaction notification.
pub fn log_trace_prompt(prompt: &str, req_id: &str) {
    tracing::trace!(
        request_id = %req_id,
        notice = %names::MSG_PROMPT_REDACTED_NOTICE,
        prompt_len = prompt.len(),
        prompt = %prompt,
        "Prompt payload trace"
    );
}

/// Emit a trace-level log for generated completion text with redaction notification.
pub fn log_trace_completion(completion: &str, req_id: &str) {
    tracing::trace!(
        request_id = %req_id,
        notice = %names::MSG_COMPLETION_REDACTED_NOTICE,
        completion_len = completion.len(),
        completion = %completion,
        "Completion output trace"
    );
}

/// Returns `true` if `header_name` (case-insensitive) carries credentials or session secrets.
#[must_use]
pub fn is_sensitive_header_name(header_name: &str) -> bool {
    let lower = header_name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "authorization"
            | "x-api-key"
            | "api-key"
            | "x-auth-token"
            | "proxy-authorization"
            | "cookie"
            | "set-cookie"
            | "x-flm-admin-key"
            | "x-openai-api-key"
            | "anthropic-api-key"
    ) || lower.contains("api-key")
        || lower.contains("apikey")
        || lower.contains("secret")
        || lower.contains("token")
}

/// Copy HTTP headers into a deterministic map while redacting `Authorization`, `x-api-key`,
/// and any other credential-bearing headers (`L137.F.2`).
#[must_use]
pub fn redact_headers(headers: &http::HeaderMap) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (name, value) in headers {
        let key = name.as_str().to_ascii_lowercase();
        if is_sensitive_header_name(&key) {
            out.insert(key, REDACTED_HEADER_VALUE.to_owned());
            continue;
        }
        let val_str = match value.to_str() {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(header = %key, error = %err, "non-UTF8 header value in request log");
                "<non-utf8>"
            }
        };
        let trimmed = val_str.trim();
        let lower_val = trimmed.to_ascii_lowercase();
        if lower_val.starts_with("bearer ") || trimmed.starts_with("sk-") {
            out.insert(key, REDACTED_HEADER_VALUE.to_owned());
        } else {
            out.insert(key, val_str.to_owned());
        }
    }
    out
}

/// Recursively redact secret keys (`api_key`, `authorization`, `x_api_key`, `password`, `secret`, `access_token`)
/// inside a parsed JSON request body (`L137.F.2`).
#[must_use]
pub fn redact_json_secrets(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut clean = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                let lower = k.trim().to_ascii_lowercase();
                if matches!(
                    lower.as_str(),
                    "authorization"
                        | "x-api-key"
                        | "x_api_key"
                        | "api_key"
                        | "apikey"
                        | "access_token"
                        | "secret"
                        | "password"
                ) {
                    clean.insert(
                        k.clone(),
                        serde_json::Value::String(REDACTED_HEADER_VALUE.to_owned()),
                    );
                } else {
                    clean.insert(k.clone(), redact_json_secrets(v));
                }
            }
            serde_json::Value::Object(clean)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(redact_json_secrets).collect())
        }
        other => other.clone(),
    }
}

/// A single structured JSONL line written by [`InferenceRequestLogger`] (`docs/design/llama_cpp_parity.md` §6.4, `L137.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceRequestLogEntry {
    /// Unix epoch timestamp in milliseconds when the request was logged.
    pub timestamp_ms: u64,
    /// Correlation request identifier (`x-request-id`).
    pub request_id: String,
    /// HTTP method (`"POST"`, `"GET"`, etc.).
    pub method: String,
    /// Request URI path (e.g. `"/v1/chat/completions"`).
    pub route: String,
    /// Optional `Content-Type` header value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_type: Option<String>,
    /// Redacted HTTP request headers.
    pub headers: BTreeMap<String, String>,
    /// Parsed JSON body (with secret fields redacted) or UTF-8 string representation.
    pub body: serde_json::Value,
    /// HTTP response status code if recorded after handler completion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<u16>,
}

/// Opt-in structured JSONL request logger (`[serve.logging] inference_requests`, `L137.F.2`).
///
/// When `log_path` is `None` (the default), [`Self::is_enabled`] is `false` and no file or directory
/// is created or written.
#[derive(Debug, Clone)]
pub struct InferenceRequestLogger {
    log_path: Option<PathBuf>,
    max_bytes: u64,
    write_lock: Arc<Mutex<()>>,
}

impl Default for InferenceRequestLogger {
    fn default() -> Self {
        Self::disabled()
    }
}

fn current_epoch_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(dur) => dur
            .as_secs()
            .saturating_mul(1000)
            .saturating_add(u64::from(dur.subsec_millis())),
        Err(err) => {
            tracing::warn!(error = %err, "system clock before UNIX_EPOCH while logging request");
            0
        }
    }
}

impl InferenceRequestLogger {
    /// Construct a disabled [`InferenceRequestLogger`] (`log_path = None`).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            log_path: None,
            max_bytes: DEFAULT_INFERENCE_LOG_MAX_BYTES,
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Construct an [`InferenceRequestLogger`] with an optional target JSONL path.
    #[must_use]
    pub fn new(log_path: Option<PathBuf>) -> Self {
        Self {
            log_path: log_path.filter(|p| !p.as_os_str().is_empty()),
            max_bytes: DEFAULT_INFERENCE_LOG_MAX_BYTES,
            write_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Construct an enabled [`InferenceRequestLogger`] writing to `path`.
    #[must_use]
    pub fn with_path(path: impl Into<PathBuf>) -> Self {
        Self::new(Some(path.into()))
    }

    /// Configure the size rotation threshold in bytes (default `10 MiB`).
    #[must_use]
    pub const fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = if max_bytes == 0 {
            DEFAULT_INFERENCE_LOG_MAX_BYTES
        } else {
            max_bytes
        };
        self
    }

    /// Return the configured JSONL output path, or `None` when disabled.
    #[must_use]
    pub fn log_path(&self) -> Option<&Path> {
        self.log_path.as_deref()
    }

    /// Return `true` only when an output path is configured (`Some`).
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.log_path.is_some()
    }

    /// Build a redacted [`InferenceRequestLogEntry`] from raw HTTP request metadata and body bytes.
    #[must_use]
    pub fn build_entry(
        &self,
        request_id: &str,
        method: &str,
        route: &str,
        headers: &http::HeaderMap,
        body_bytes: &[u8],
        status: Option<u16>,
    ) -> InferenceRequestLogEntry {
        let redacted_headers = redact_headers(headers);
        let content_type = redacted_headers.get("content-type").cloned();
        let body = if body_bytes.is_empty() {
            serde_json::Value::Null
        } else {
            match serde_json::from_slice::<serde_json::Value>(body_bytes) {
                Ok(parsed) => redact_json_secrets(&parsed),
                Err(err) => {
                    tracing::trace!(error = %err, "request body is not JSON; logging as UTF-8 text");
                    serde_json::Value::String(String::from_utf8_lossy(body_bytes).into_owned())
                }
            }
        };
        InferenceRequestLogEntry {
            timestamp_ms: current_epoch_ms(),
            request_id: request_id.to_owned(),
            method: method.to_owned(),
            route: route.to_owned(),
            content_type,
            headers: redacted_headers,
            body,
            status,
        }
    }

    /// Write `entry` as a single JSONL line if and only if [`Self::is_enabled`] is `true`.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if creating parent directories, rotating, or appending fails.
    pub fn log_entry(&self, entry: &InferenceRequestLogEntry) -> std::io::Result<bool> {
        let Some(ref path) = self.log_path else {
            return Ok(false);
        };

        let guard = match self.write_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!("InferenceRequestLogger mutex poisoned; recovering");
                poisoned.into_inner()
            }
        };

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let should_rotate = match fs::metadata(path) {
            Ok(meta) => meta.len() >= self.max_bytes,
            Err(err) => {
                tracing::trace!(path = %path.display(), error = %err, "log file does not exist yet before append");
                false
            }
        };
        if should_rotate {
            let mut rotated_os = path.as_os_str().to_os_string();
            rotated_os.push(".1");
            let rotated_path = PathBuf::from(rotated_os);
            if let Err(err) = fs::rename(path, &rotated_path) {
                tracing::warn!(
                    path = %path.display(),
                    rotated = %rotated_path.display(),
                    error = %err,
                    "Failed rotating inference request log file"
                );
            }
        }

        let line = serde_json::to_string(entry).map_err(std::io::Error::other)?;
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
        file.flush()?;
        drop(guard);
        Ok(true)
    }

    /// Build and write a single [`InferenceRequestLogEntry`] if enabled.
    ///
    /// Returns `Ok(None)` without touching the filesystem when disabled (`log_path == None`).
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if writing the JSONL line fails.
    pub fn record_request(
        &self,
        request_id: &str,
        method: &str,
        route: &str,
        headers: &http::HeaderMap,
        body_bytes: &[u8],
        status: Option<u16>,
    ) -> std::io::Result<Option<InferenceRequestLogEntry>> {
        if !self.is_enabled() {
            return Ok(None);
        }
        let entry = self.build_entry(request_id, method, route, headers, body_bytes, status);
        self.log_entry(&entry)?;
        Ok(Some(entry))
    }

    /// Read and parse all JSONL entries currently stored at [`Self::log_path`].
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if reading or parsing the log file fails.
    pub fn read_entries(&self) -> std::io::Result<Vec<InferenceRequestLogEntry>> {
        let Some(ref path) = self.log_path else {
            return Ok(Vec::new());
        };
        let raw = fs::read_to_string(path)?;
        let mut entries = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: InferenceRequestLogEntry =
                serde_json::from_str(trimmed).map_err(std::io::Error::other)?;
            entries.push(entry);
        }
        Ok(entries)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Default)]
struct InferenceLoggerRegistry {
    by_state: HashMap<u64, InferenceRequestLogger>,
}

#[cfg(not(target_arch = "wasm32"))]
fn logger_registry() -> &'static RwLock<InferenceLoggerRegistry> {
    static REGISTRY: OnceLock<RwLock<InferenceLoggerRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(InferenceLoggerRegistry::default()))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn set_inference_requests_log_path_for_state_id(
    state_id: u64,
    log_path: Option<PathBuf>,
) {
    let logger = InferenceRequestLogger::new(log_path);
    let mut guard = match logger_registry().write() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("InferenceLoggerRegistry write lock poisoned; recovering");
            poisoned.into_inner()
        }
    };
    if logger.is_enabled() {
        guard.by_state.insert(state_id, logger);
    } else {
        guard.by_state.remove(&state_id);
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn remove_inference_request_logger_for_state_id(state_id: u64) {
    let mut guard = match logger_registry().write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.by_state.remove(&state_id);
}

/// Configure the opt-in [`InferenceRequestLogger`] for a specific [`AppState`] (`L137.F.2`).
#[cfg(not(target_arch = "wasm32"))]
pub fn set_inference_request_logger_for_state(
    state: &Arc<AppState>,
    logger: InferenceRequestLogger,
) {
    let key = state.state_id();
    match logger_registry().write() {
        Ok(mut guard) => {
            if logger.is_enabled() {
                guard.by_state.insert(key, logger);
            } else {
                guard.by_state.remove(&key);
            }
        }
        Err(poisoned) => {
            tracing::warn!("InferenceLoggerRegistry write lock poisoned; recovering");
            let mut guard = poisoned.into_inner();
            if logger.is_enabled() {
                guard.by_state.insert(key, logger);
            } else {
                guard.by_state.remove(&key);
            }
        }
    }
}

/// Configure the opt-in `[serve.logging] inference_requests` JSONL file path for `state` (`L137.F.2`).
///
/// Passing `None` disables inference request logging (the default).
#[cfg(not(target_arch = "wasm32"))]
pub fn set_inference_requests_log_path_for_state(state: &Arc<AppState>, log_path: Option<PathBuf>) {
    set_inference_request_logger_for_state(state, InferenceRequestLogger::new(log_path));
}

/// Retrieve the active [`InferenceRequestLogger`] for `state` (disabled by default, `L137.F.2`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn inference_request_logger_for_state(state: &Arc<AppState>) -> InferenceRequestLogger {
    let key = state.state_id();
    let guard = match logger_registry().read() {
        Ok(g) => g,
        Err(poisoned) => {
            tracing::warn!("InferenceLoggerRegistry read lock poisoned; recovering");
            poisoned.into_inner()
        }
    };
    if let Some(found) = guard.by_state.get(&key) {
        return found.clone();
    }
    drop(guard);
    if let Some(ref cfg_path) = state.config.inference_requests_log_path {
        return InferenceRequestLogger::new(Some(cfg_path.clone()));
    }
    if let Some(env_path) = std::env::var_os("FLM_INFERENCE_REQUESTS_LOG") {
        let pb = PathBuf::from(env_path);
        if !pb.as_os_str().is_empty() {
            return InferenceRequestLogger::new(Some(pb));
        }
    }
    InferenceRequestLogger::disabled()
}

/// Retrieve the configured `inference_requests` JSONL path for `state`, if any (`L137.F.2`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn inference_requests_log_path_for_state(state: &Arc<AppState>) -> Option<PathBuf> {
    inference_request_logger_for_state(state)
        .log_path()
        .map(Path::to_path_buf)
}

/// Axum middleware that writes one redacted JSONL [`InferenceRequestLogEntry`] per request
/// when `[serve.logging] inference_requests` is enabled (`L137.F.2`).
///
/// When `inference_requests` is `None` (default), this middleware forwards the request
/// immediately without buffering the body or performing any disk I/O.
#[cfg(not(target_arch = "wasm32"))]
pub async fn inference_request_logging_middleware(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let logger = inference_request_logger_for_state(&state);
    if !logger.is_enabled() {
        return next.run(req).await;
    }

    let (parts, body) = req.into_parts();
    let method = parts.method.as_str().to_owned();
    let route = parts.uri.path().to_owned();
    let headers = parts.headers.clone();
    let request_id = headers
        .get(names::HEADER_X_REQUEST_ID)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s.to_owned()),
            Err(err) => {
                tracing::debug!(error = %err, "non-UTF8 x-request-id header");
                None
            }
        })
        .unwrap_or_else(|| "req-logged".to_owned());

    let max_bytes = state.config.max_body_bytes;
    let body_bytes = match axum::body::to_bytes(body, max_bytes).await {
        Ok(b) => b,
        Err(err) => {
            use axum::response::IntoResponse as _;
            tracing::warn!(
                request_id = %request_id,
                route = %route,
                max_body_bytes = max_bytes,
                error = %err,
                "Request body exceeded max_body_bytes in inference_request_logging_middleware"
            );
            return crate::error::ApiError::PayloadTooLarge {
                message: names::MSG_PAYLOAD_TOO_LARGE.to_owned(),
            }
            .into_response();
        }
    };

    let rebuilt_req =
        axum::extract::Request::from_parts(parts, axum::body::Body::from(body_bytes.clone()));
    let response = next.run(rebuilt_req).await;
    let status = Some(response.status().as_u16());

    if let Err(err) =
        logger.record_request(&request_id, &method, &route, &headers, &body_bytes, status)
    {
        tracing::warn!(
            request_id = %request_id,
            route = %route,
            error = %err,
            "Failed writing inference request log entry"
        );
    }

    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trace_functions_do_not_panic() {
        log_trace_prompt("test prompt", "req-123");
        log_trace_completion("test completion", "req-123");
    }

    #[test]
    fn test_disabled_logger_performs_no_io() {
        let logger = InferenceRequestLogger::disabled();
        assert!(!logger.is_enabled());
        let headers = http::HeaderMap::new();
        let res = logger.record_request(
            "req-1",
            "POST",
            "/v1/chat/completions",
            &headers,
            b"{}",
            Some(200),
        );
        assert!(res.is_ok());
        assert_eq!(res.unwrap_or(None), None);
    }

    #[test]
    fn test_redact_headers_scrubs_authorization_and_api_key() {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            http::header::AUTHORIZATION,
            http::HeaderValue::from_static("Bearer sk-secret-token-123"),
        );
        headers.insert(
            http::HeaderName::from_static("x-api-key"),
            http::HeaderValue::from_static("flm-super-secret-key"),
        );
        headers.insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json"),
        );
        let redacted = redact_headers(&headers);
        assert_eq!(
            redacted.get("authorization").map(String::as_str),
            Some(REDACTED_HEADER_VALUE)
        );
        assert_eq!(
            redacted.get("x-api-key").map(String::as_str),
            Some(REDACTED_HEADER_VALUE)
        );
        assert_eq!(
            redacted.get("content-type").map(String::as_str),
            Some("application/json")
        );
    }
}
