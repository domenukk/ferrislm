#![forbid(unsafe_code)]
//! Pluggable dynamic HTTP request handler contract for [`super::LocalWorkspaceWebServer`].
//!
//! Enables sandboxed embedded Python (`monty` `BaseHTTPRequestHandler` / `SimpleHTTPRequestHandler`)
//! servers to serve stateful `GET` / `POST` / `PUT` / `DELETE` / `PATCH` routes on loopback while
//! seamlessly falling through to static workspace asset serving (with live `.ts`/`.scss` compilation
//! and [`crate::tools::webview_backend::OBSERVER_SHIM_JS`] injection) whenever a handler delegates
//! to `SimpleHTTPRequestHandler.do_GET(self)`.

use std::{io::Write as _, path::Path};

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
use super::MIME_HTML;
use super::{
    HEADER_SEC_FETCH_DEST, HEADER_USER_AGENT, HEADER_X_FLM_OBSERVER_SHIM, MIME_CSS, MIME_JS,
    MIME_OCTET_STREAM, MIME_TXT, WebSandboxJsHookRegistry, compile_scss_source,
    inject_custom_js_bootstrap, inject_observer_shim, should_inject_observer_shim,
    transpile_inline_ts_and_scss_in_html, transpile_typescript_source,
};

/// Maximum request body size (4 MiB) buffered for a [`DynamicHttpHandler`] invocation.
pub const MAX_DYNAMIC_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;

const HEADER_CONTENT_TYPE: &str = "content-type";
const HEADER_CONTENT_LENGTH: &str = "content-length";
const HEADER_CACHE_CONTROL: &str = "cache-control";
const HEADER_CONNECTION: &str = "connection";
const CACHE_CONTROL_NO_STORE: &str = "no-store";
const HTML_CONTENT_TYPE_PREFIX: &str = "text/html";
const DEFAULT_TS_FILENAME_HINT: &str = "dynamic.ts";
const DEFAULT_TSX_FILENAME_HINT: &str = "dynamic.tsx";
const DEFAULT_REQUEST_PATH: &str = "/";
const HTTP_STATUS_OK: u16 = 200;
const HTTP_STATUS_SUCCESS_END: u16 = 300;
#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
const HTTP_STATUS_BAD_REQUEST: u16 = 400;
#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
const HTTP_STATUS_PAYLOAD_TOO_LARGE: u16 = 413;
const HTTP_STATUS_INTERNAL_ERROR: u16 = 500;

/// Incoming HTTP request normalized for a [`DynamicHttpHandler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicHttpRequest {
    /// Uppercase HTTP verb (`"GET"`, `"POST"`, `"PUT"`, `"DELETE"`, `"PATCH"`, `"HEAD"`, `"OPTIONS"`).
    pub method: String,
    /// Raw request target including query string (e.g. `"/api/todos?done=false"`).
    pub path: String,
    /// Request header `(name, value)` pairs in wire order.
    pub headers: Vec<(String, String)>,
    /// Raw request body bytes.
    pub body: Vec<u8>,
}

/// Outgoing HTTP response produced by a [`DynamicHttpHandler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicHttpResponse {
    /// HTTP status code (e.g. `200`, `201`, `204`, `404`, `500`).
    pub status: u16,
    /// Response header `(name, value)` pairs emitted via `send_header`.
    pub headers: Vec<(String, String)>,
    /// Raw response payload bytes emitted via `wfile.write`.
    pub body: Vec<u8>,
}

/// Result of dispatching an incoming HTTP request to a [`DynamicHttpHandler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DynamicHttpOutcome {
    /// Handler produced a complete HTTP response.
    Respond(DynamicHttpResponse),
    /// Handler invoked `SimpleHTTPRequestHandler.do_GET` / `do_HEAD` to serve a static workspace asset.
    FallThroughToStatic,
}

/// Thread-safe dynamic HTTP handler attached to [`super::LocalWorkspaceWebServer`].
pub trait DynamicHttpHandler: Send + Sync + std::fmt::Debug {
    /// Executes the registered route handler for `req`.
    ///
    /// # Errors
    /// Returns a diagnostic message if handler invocation throws an uncaught exception or fails.
    fn handle_request(&self, req: &DynamicHttpRequest) -> Result<DynamicHttpOutcome, String>;
}

fn contains_header_crlf(raw: &str) -> bool {
    raw.bytes().any(|b| matches!(b, b'\r' | b'\n' | b'\0'))
}

fn primary_content_type_mime(headers: &[(String, String)]) -> Option<String> {
    headers.iter().rev().find_map(|(k, v)| {
        if k.trim().eq_ignore_ascii_case(HEADER_CONTENT_TYPE) {
            let mime = v
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            (!mime.is_empty()).then_some(mime)
        } else {
            None
        }
    })
}

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
fn is_html_response_headers(headers: &[(String, String)]) -> bool {
    primary_content_type_mime(headers)
        .is_some_and(|mime| mime.starts_with(HTML_CONTENT_TYPE_PREFIX))
}

fn normalized_request_path_extension(req_path: &str) -> Option<String> {
    let clean = req_path.split(['?', '#']).next().unwrap_or("");
    let ext = Path::new(clean).extension()?.to_str()?;
    Some(ext.to_ascii_lowercase())
}

fn is_explicit_typescript_mime(mime: &str) -> bool {
    matches!(
        mime,
        "text/typescript"
            | "application/typescript"
            | "text/tsx"
            | "application/tsx"
            | "text/x-typescript"
            | "application/x-typescript"
    )
}

fn is_explicit_scss_mime(mime: &str) -> bool {
    matches!(mime, "text/scss" | "text/x-scss" | "application/scss")
}

fn is_non_source_binary_or_structured_mime(mime: &str) -> bool {
    mime == "application/json"
        || mime == "application/octet-stream"
        || mime.starts_with("image/")
        || mime.starts_with("audio/")
        || mime.starts_with("video/")
        || mime.starts_with("font/")
}

fn transform_dynamic_http_body(
    status: u16,
    req_path: &str,
    headers: &[(String, String)],
    body: Vec<u8>,
    workspace_root: Option<&Path>,
    js_hooks: &WebSandboxJsHookRegistry,
    inject_shim: bool,
) -> (Option<&'static str>, Vec<u8>) {
    if body.is_empty() {
        return (None, body);
    }
    let content_type = primary_content_type_mime(headers);
    let is_html = content_type
        .as_deref()
        .is_some_and(|m| m.starts_with(HTML_CONTENT_TYPE_PREFIX));
    if is_html {
        let raw_html = match String::from_utf8(body) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(
                    path = %req_path,
                    error = %err,
                    "dynamic HTML response is not valid UTF-8; preserving raw bytes"
                );
                return (None, err.into_bytes());
            }
        };
        let compiled = transpile_inline_ts_and_scss_in_html(&raw_html, workspace_root);
        let output = if inject_shim {
            let with_shim = inject_observer_shim(&compiled);
            inject_custom_js_bootstrap(&with_shim, &js_hooks.render_bootstrap_js(), &[])
        } else {
            compiled
        };
        return (None, output.into_bytes());
    }

    let is_success = (HTTP_STATUS_OK..HTTP_STATUS_SUCCESS_END).contains(&status);
    if !is_success {
        return (None, body);
    }
    let ext = normalized_request_path_extension(req_path);
    let blocked_mime = content_type
        .as_deref()
        .is_some_and(is_non_source_binary_or_structured_mime);

    let is_ts_mime = content_type
        .as_deref()
        .is_some_and(is_explicit_typescript_mime);
    let is_ts_ext = matches!(ext.as_deref(), Some("ts" | "tsx" | "mts"));
    if is_ts_mime || (is_ts_ext && !blocked_mime && content_type.as_deref() != Some("text/css")) {
        let raw_ts = match std::str::from_utf8(&body) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(
                    path = %req_path,
                    error = %err,
                    "dynamic TypeScript response is not valid UTF-8; preserving raw bytes"
                );
                return (None, body);
            }
        };
        let clean_path = req_path.split(['?', '#']).next().unwrap_or("");
        let hint_path = if is_ts_ext && !clean_path.is_empty() {
            Path::new(clean_path)
        } else if matches!(
            content_type.as_deref(),
            Some("text/tsx" | "application/tsx")
        ) {
            Path::new(DEFAULT_TSX_FILENAME_HINT)
        } else {
            Path::new(DEFAULT_TS_FILENAME_HINT)
        };
        return match transpile_typescript_source(raw_ts, hint_path) {
            Ok(js) => (Some(MIME_JS), js.into_bytes()),
            Err(err) => {
                tracing::warn!(
                    path = %req_path,
                    error = %err,
                    "failed transpiling dynamic TypeScript response; preserving original body"
                );
                (None, body)
            }
        };
    }

    let is_scss_mime = content_type.as_deref().is_some_and(is_explicit_scss_mime);
    let is_scss_ext = matches!(ext.as_deref(), Some("scss"));
    if is_scss_mime || (is_scss_ext && !blocked_mime) {
        let raw_scss = match std::str::from_utf8(&body) {
            Ok(s) => s,
            Err(err) => {
                tracing::debug!(
                    path = %req_path,
                    error = %err,
                    "dynamic SCSS response is not valid UTF-8; preserving raw bytes"
                );
                return (None, body);
            }
        };
        let load_paths: Vec<&Path> = workspace_root.into_iter().collect();
        return match compile_scss_source(raw_scss, &load_paths) {
            Ok(css) => (Some(MIME_CSS), css.into_bytes()),
            Err(err) => {
                tracing::warn!(
                    path = %req_path,
                    error = %err,
                    "failed compiling dynamic SCSS response; preserving original body"
                );
                (None, body)
            }
        };
    }

    (None, body)
}

const fn status_reason_phrase(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        301 => "Moved Permanently",
        302 => "Found",
        304 => "Not Modified",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Response",
    }
}

/// Evaluates a raw-TCP HTTP request against `handler`.
///
/// Returns `true` when a complete HTTP response was written to `stream`, or `false` when the
/// caller should fall through to static workspace asset serving.
/// Borrowed raw-TCP HTTP request fields forwarded to [`try_handle_raw_tcp_dynamic_request`].
pub(crate) struct RawTcpDynamicRequest<'a> {
    pub(crate) method: &'a str,
    pub(crate) req_path: &'a str,
    pub(crate) headers_section: &'a str,
    pub(crate) body: &'a [u8],
}

pub(crate) fn try_handle_raw_tcp_dynamic_request(
    stream: &mut std::net::TcpStream,
    handler: &dyn DynamicHttpHandler,
    raw: &RawTcpDynamicRequest<'_>,
    workspace_root: Option<&Path>,
    js_hooks: &WebSandboxJsHookRegistry,
) -> bool {
    let RawTcpDynamicRequest {
        method,
        req_path,
        headers_section,
        body,
    } = *raw;
    let mut headers = Vec::new();
    let mut ua = None;
    let mut sec_dest = None;
    let mut shim_hdr = None;
    for line in headers_section.lines().skip(1) {
        if let Some((raw_k, raw_v)) = line.split_once(':') {
            let k = raw_k.trim();
            let v = raw_v.trim();
            if k.eq_ignore_ascii_case(HEADER_USER_AGENT) {
                ua = Some(v);
            } else if k.eq_ignore_ascii_case(HEADER_SEC_FETCH_DEST) {
                sec_dest = Some(v);
            } else if k.eq_ignore_ascii_case(HEADER_X_FLM_OBSERVER_SHIM) {
                shim_hdr = Some(v);
            }
            headers.push((k.to_owned(), v.to_owned()));
        }
    }
    let inject_shim = should_inject_observer_shim(ua, sec_dest, shim_hdr);
    let normalized_path = if req_path.is_empty() {
        DEFAULT_REQUEST_PATH.to_owned()
    } else {
        req_path.to_owned()
    };
    let dyn_req = DynamicHttpRequest {
        method: method.trim().to_ascii_uppercase(),
        path: normalized_path,
        headers,
        body: body.to_vec(),
    };
    match handler.handle_request(&dyn_req) {
        Ok(DynamicHttpOutcome::FallThroughToStatic) => false,
        Ok(DynamicHttpOutcome::Respond(resp)) => {
            write_raw_tcp_dynamic_response(
                stream,
                &dyn_req.path,
                resp,
                workspace_root,
                js_hooks,
                inject_shim,
            );
            true
        }
        Err(err) => {
            tracing::warn!(
                method = %dyn_req.method,
                path = %dyn_req.path,
                error = %err,
                "dynamic Python HTTP handler failed on raw loopback connection"
            );
            let resp = DynamicHttpResponse {
                status: HTTP_STATUS_INTERNAL_ERROR,
                headers: vec![("Content-Type".to_owned(), MIME_TXT.to_owned())],
                body: format!("500 Internal Server Error: {err}").into_bytes(),
            };
            write_raw_tcp_dynamic_response(
                stream,
                &dyn_req.path,
                resp,
                workspace_root,
                js_hooks,
                false,
            );
            true
        }
    }
}

fn write_raw_tcp_dynamic_response(
    stream: &mut std::net::TcpStream,
    req_path: &str,
    resp: DynamicHttpResponse,
    workspace_root: Option<&Path>,
    js_hooks: &WebSandboxJsHookRegistry,
    inject_shim: bool,
) {
    let code = if resp.status == 0 {
        HTTP_STATUS_OK
    } else {
        resp.status
    };
    let (override_content_type, body) = transform_dynamic_http_body(
        code,
        req_path,
        &resp.headers,
        resp.body,
        workspace_root,
        js_hooks,
        inject_shim,
    );
    let mut wire = format!("HTTP/1.1 {code} {}\r\n", status_reason_phrase(code));
    let mut has_content_type = false;
    let mut has_cache_control = false;
    for (k, v) in &resp.headers {
        let kt = k.trim();
        let vt = v.trim();
        if kt.is_empty() || contains_header_crlf(kt) || contains_header_crlf(vt) {
            continue;
        }
        if kt.eq_ignore_ascii_case(HEADER_CONTENT_LENGTH)
            || kt.eq_ignore_ascii_case(HEADER_CONNECTION)
        {
            continue;
        }
        if kt.eq_ignore_ascii_case(HEADER_CONTENT_TYPE) {
            if override_content_type.is_some() {
                continue;
            }
            has_content_type = true;
        }
        if kt.eq_ignore_ascii_case(HEADER_CACHE_CONTROL) {
            has_cache_control = true;
        }
        wire.push_str(kt);
        wire.push_str(": ");
        wire.push_str(vt);
        wire.push_str("\r\n");
    }
    if let Some(ct) = override_content_type {
        wire.push_str("Content-Type: ");
        wire.push_str(ct);
        wire.push_str("\r\n");
    } else if !has_content_type && !body.is_empty() {
        let inferred = if std::str::from_utf8(&body).is_ok() {
            MIME_TXT
        } else {
            MIME_OCTET_STREAM
        };
        wire.push_str("Content-Type: ");
        wire.push_str(inferred);
        wire.push_str("\r\n");
    }
    if !has_cache_control {
        wire.push_str("Cache-Control: ");
        wire.push_str(CACHE_CONTROL_NO_STORE);
        wire.push_str("\r\n");
    }
    wire.push_str("Content-Length: ");
    wire.push_str(&body.len().to_string());
    wire.push_str("\r\nConnection: close\r\n\r\n");
    if let Err(err) = stream
        .write_all(wire.as_bytes())
        .and_then(|()| stream.write_all(&body))
    {
        tracing::debug!(error = %err, "failed writing dynamic HTTP response to loopback stream");
    }
}

#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
pub(super) enum AxumDynamicDispatch {
    Handled(axum::response::Response),
    FallThrough(Box<axum::http::Request<axum::body::Body>>),
}

/// Evaluates an Axum [`axum::http::Request`] against `handler` on a blocking worker thread.
#[cfg(not(any(target_arch = "wasm32", target_os = "ios")))]
pub(super) async fn try_dispatch_axum_dynamic_request(
    handler: std::sync::Arc<dyn DynamicHttpHandler>,
    req: axum::http::Request<axum::body::Body>,
    workspace_root: Option<&Path>,
    js_hooks: &WebSandboxJsHookRegistry,
    inject_shim: bool,
) -> AxumDynamicDispatch {
    use axum::{
        body::{Body, to_bytes},
        http::{HeaderName, HeaderValue, Request, StatusCode, header},
        response::{IntoResponse, Response},
    };

    let (parts, body) = req.into_parts();
    let body_bytes = match to_bytes(body, MAX_DYNAMIC_HTTP_BODY_BYTES).await {
        Ok(bytes) => bytes.to_vec(),
        Err(err) => {
            let msg =
                format!("request body error or exceeds {MAX_DYNAMIC_HTTP_BODY_BYTES} B: {err}");
            let code = if msg.contains("length limit") {
                StatusCode::from_u16(HTTP_STATUS_PAYLOAD_TOO_LARGE)
                    .unwrap_or(StatusCode::PAYLOAD_TOO_LARGE)
            } else {
                StatusCode::from_u16(HTTP_STATUS_BAD_REQUEST).unwrap_or(StatusCode::BAD_REQUEST)
            };
            return AxumDynamicDispatch::Handled(
                (
                    code,
                    [(header::CONTENT_TYPE, HeaderValue::from_static(MIME_TXT))],
                    msg,
                )
                    .into_response(),
            );
        }
    };

    let raw_path = parts
        .uri
        .path_and_query()
        .map_or(DEFAULT_REQUEST_PATH, axum::http::uri::PathAndQuery::as_str)
        .to_owned();
    let mut headers = Vec::with_capacity(parts.headers.len());
    for (name, val) in &parts.headers {
        match val.to_str() {
            Ok(v) => headers.push((name.as_str().to_owned(), v.to_owned())),
            Err(err) => {
                tracing::trace!(
                    header = name.as_str(),
                    error = %err,
                    "skipping non-ASCII header when building DynamicHttpRequest"
                );
            }
        }
    }
    let method_upper = parts.method.as_str().to_ascii_uppercase();
    let dyn_req = DynamicHttpRequest {
        method: method_upper.clone(),
        path: raw_path.clone(),
        headers,
        body: body_bytes,
    };

    let join_res = tokio::task::spawn_blocking(move || handler.handle_request(&dyn_req)).await;
    let outcome = match join_res {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(err)) => {
            tracing::warn!(
                method = %method_upper,
                path = %raw_path,
                error = %err,
                "dynamic Python HTTP handler returned error"
            );
            return AxumDynamicDispatch::Handled(
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    [(header::CONTENT_TYPE, HeaderValue::from_static(MIME_TXT))],
                    format!("500 Internal Server Error: {err}"),
                )
                    .into_response(),
            );
        }
        Err(join_err) => {
            tracing::error!(
                method = %method_upper,
                path = %raw_path,
                error = %join_err,
                "dynamic Python HTTP handler worker panicked"
            );
            return AxumDynamicDispatch::Handled(
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    [(header::CONTENT_TYPE, HeaderValue::from_static(MIME_TXT))],
                    format!("500 Internal Server Error: handler task failed: {join_err}"),
                )
                    .into_response(),
            );
        }
    };

    match outcome {
        DynamicHttpOutcome::FallThroughToStatic => {
            AxumDynamicDispatch::FallThrough(Box::new(Request::from_parts(parts, Body::empty())))
        }
        DynamicHttpOutcome::Respond(dyn_resp) => {
            let status_code = if dyn_resp.status == 0 {
                HTTP_STATUS_OK
            } else {
                dyn_resp.status
            };
            let status =
                StatusCode::from_u16(status_code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            let (override_content_type, final_body) = transform_dynamic_http_body(
                status_code,
                &raw_path,
                &dyn_resp.headers,
                dyn_resp.body,
                workspace_root,
                js_hooks,
                inject_shim,
            );
            let final_len = final_body.len();
            let mut resp = Response::new(Body::from(final_body.clone()));
            *resp.status_mut() = status;
            let mut has_content_type = false;
            let mut has_cache_control = false;
            for (k, v) in &dyn_resp.headers {
                let kt = k.trim();
                let vt = v.trim();
                if kt.is_empty()
                    || kt.eq_ignore_ascii_case(HEADER_CONTENT_LENGTH)
                    || kt.eq_ignore_ascii_case(HEADER_CONNECTION)
                {
                    continue;
                }
                let Ok(hname) = HeaderName::from_bytes(kt.as_bytes()) else {
                    tracing::debug!(header = %kt, "ignoring invalid dynamic HTTP header name");
                    continue;
                };
                if hname == header::CONTENT_TYPE {
                    if override_content_type.is_some() {
                        continue;
                    }
                    has_content_type = true;
                }
                let Ok(hval) = HeaderValue::from_str(vt) else {
                    tracing::debug!(header = %kt, "ignoring invalid dynamic HTTP header value");
                    continue;
                };
                if hname == header::CACHE_CONTROL {
                    has_cache_control = true;
                }
                resp.headers_mut().append(hname, hval);
            }
            if let Some(ct) = override_content_type {
                resp.headers_mut()
                    .insert(header::CONTENT_TYPE, HeaderValue::from_static(ct));
            } else if !has_content_type && !final_body.is_empty() {
                let fallback_ct = if is_html_response_headers(&dyn_resp.headers) {
                    MIME_HTML
                } else if std::str::from_utf8(&final_body).is_ok() {
                    MIME_TXT
                } else {
                    MIME_OCTET_STREAM
                };
                resp.headers_mut()
                    .insert(header::CONTENT_TYPE, HeaderValue::from_static(fallback_ct));
            }
            match HeaderValue::from_str(&final_len.to_string()) {
                Ok(len_val) => {
                    resp.headers_mut().insert(header::CONTENT_LENGTH, len_val);
                }
                Err(err) => {
                    tracing::debug!(
                        final_len,
                        error = %err,
                        "failed encoding dynamic HTTP Content-Length header"
                    );
                }
            }
            if !has_cache_control {
                resp.headers_mut().insert(
                    header::CACHE_CONTROL,
                    HeaderValue::from_static(CACHE_CONTROL_NO_STORE),
                );
            }
            AxumDynamicDispatch::Handled(resp)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_handler_transpiles_ts_scss_and_inline_html_and_preserves_non_utf8() {
        let hooks = WebSandboxJsHookRegistry::new();

        // Inline TypeScript inside HTML transpiles even when inject_shim == false.
        let html = r#"<html><head><script type="text/typescript">const x: number = 42; console.log(x);</script></head><body>hi</body></html>"#;
        let html_headers = vec![(
            "Content-Type".to_owned(),
            "text/html; charset=utf-8".to_owned(),
        )];
        let (ct, out_html) = transform_dynamic_http_body(
            200,
            "/",
            &html_headers,
            html.as_bytes().to_vec(),
            None,
            &hooks,
            false,
        );
        assert!(ct.is_none());
        let out_html_str = String::from_utf8(out_html).expect("valid utf8 html");
        assert!(
            !out_html_str.contains(": number"),
            "inline TS type annotation must be stripped: {out_html_str}"
        );
        assert!(out_html_str.contains("42"));

        // Standalone .ts response transpiles and rewrites Content-Type to MIME_JS.
        let ts_src = "export function add(a: number, b: number): number { return a + b; }";
        let ts_headers = vec![("Content-Type".to_owned(), "text/typescript".to_owned())];
        let (ts_ct, out_js) = transform_dynamic_http_body(
            200,
            "/app.ts?v=1",
            &ts_headers,
            ts_src.as_bytes().to_vec(),
            None,
            &hooks,
            false,
        );
        assert_eq!(ts_ct, Some(MIME_JS));
        let out_js_str = String::from_utf8(out_js).expect("valid utf8 js");
        assert!(
            !out_js_str.contains(": number"),
            "TS types must be stripped: {out_js_str}"
        );
        assert!(out_js_str.contains("return a + b"));

        // Standalone .scss response compiles and rewrites Content-Type to MIME_CSS.
        let scss_src = "$fg: #123456; .btn { color: $fg; }";
        let scss_headers = vec![("Content-Type".to_owned(), "text/scss".to_owned())];
        let (scss_ct, out_css) = transform_dynamic_http_body(
            200,
            "/theme.scss",
            &scss_headers,
            scss_src.as_bytes().to_vec(),
            None,
            &hooks,
            false,
        );
        assert_eq!(scss_ct, Some(MIME_CSS));
        let out_css_str = String::from_utf8(out_css).expect("valid utf8 css");
        assert!(
            out_css_str.contains("#123456"),
            "SCSS variable must expand: {out_css_str}"
        );

        // Non-UTF-8 HTML bytes are preserved verbatim without truncation.
        let bad_utf8 = vec![0xff, 0xfe, 0x00, 0x41];
        let (bin_ct, out_bin) = transform_dynamic_http_body(
            200,
            "/raw",
            &html_headers,
            bad_utf8.clone(),
            None,
            &hooks,
            true,
        );
        assert!(bin_ct.is_none());
        assert_eq!(out_bin, bad_utf8);

        // Non-2xx response on a .ts path is not rewritten.
        let err_body = b"404 Not Found".to_vec();
        let (err_ct, out_err) = transform_dynamic_http_body(
            404,
            "/missing.ts",
            &[("Content-Type".to_owned(), "text/plain".to_owned())],
            err_body.clone(),
            None,
            &hooks,
            false,
        );
        assert!(err_ct.is_none());
        assert_eq!(out_err, err_body);
    }
}
