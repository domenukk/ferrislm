#![forbid(unsafe_code)]
//! Native platform `WebView` bridge (`WKWebView` on iOS/macOS, `android.webkit.WebView` on Android).
//!
//! Host application glue (`flm-ffi` / Swift / Kotlin) registers a single process-wide
//! [`WebSandboxNativeBridge`] via [`register_native_webview_bridge`]. When present,
//! `PlatformBridgeSandboxBackend` delegates `load_html`, `navigate`, `click`, `input`, `select`,
//! `scroll`, `press_key`, `hover`, `evaluate_js`, and `capture_screenshot` to the real OS web
//! engine (real JavaScript/DOM/CSS/layout + real PNG snapshots). When no host bridge is registered
//! (e.g. headless CLI or unit tests), `PlatformBridgeSandboxBackend` falls back cleanly to
//! [`super::webview_backend::EmbeddedDomSandboxBackend`].
//!
//! All security containment (workspace path normalization & traversal guard, loopback server
//! allowlist, `allow_external_navigation`, `allow_js_eval`, and prompt-injection delimiter
//! sanitization) is enforced in Rust **before** dispatching into the OS `WebView` and on every field
//! returned from it.

use std::{
    path::Path,
    sync::{Arc, OnceLock, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::tools::{
    webview::{
        ConsoleLogRecord, DomBoundingBox, DomElementSnapshot, DomSnapshot, RuntimeErrorRecord,
        UnhandledRejectionRecord, ViewportSize, WebViewSession,
    },
    webview_backend::{
        WebSandboxSecurityPolicy, normalize_workspace_entry_target,
        resolve_contained_workspace_path,
    },
    webview_runtime::{neutralize_page_text, sanitize_dom_snapshot},
    webview_server_security::{
        LoopbackUrlClassification, classify_strict_loopback_http_url,
        contains_forbidden_local_path_ctrl, contains_forbidden_url_ctrl_or_ws,
    },
};

/// Wire-protocol callback implemented by the host OS `WebView` runtime (Swift `WKWebView` or
/// Kotlin `android.webkit.WebView`).
pub trait WebSandboxNativeBridge: Send + Sync + std::fmt::Debug {
    /// Executes one serialized [`NativeWebViewRequest`] JSON command synchronously and returns
    /// a serialized [`NativeWebViewResponse`] JSON object.
    ///
    /// # Errors
    /// Returns a diagnostic message if the native runtime fails to execute or serialize the call.
    fn dispatch_json(&self, req_json: &str) -> Result<String, String>;
}

static NATIVE_WEBVIEW_BRIDGE: OnceLock<RwLock<Option<Arc<dyn WebSandboxNativeBridge>>>> =
    OnceLock::new();

fn bridge_slot() -> &'static RwLock<Option<Arc<dyn WebSandboxNativeBridge>>> {
    NATIVE_WEBVIEW_BRIDGE.get_or_init(|| RwLock::new(None))
}

/// Registers (or replaces) the process-wide native OS `WebView` bridge.
pub fn register_native_webview_bridge(bridge: Arc<dyn WebSandboxNativeBridge>) {
    match bridge_slot().write() {
        Ok(mut guard) => {
            *guard = Some(bridge);
        }
        Err(poisoned) => {
            *poisoned.into_inner() = Some(bridge);
        }
    }
}

/// Clears any registered native OS `WebView` bridge (used on teardown or in tests).
pub fn clear_native_webview_bridge() {
    match bridge_slot().write() {
        Ok(mut guard) => {
            *guard = None;
        }
        Err(poisoned) => {
            *poisoned.into_inner() = None;
        }
    }
}

/// Returns the currently registered native OS `WebView` bridge, if any.
#[must_use]
pub fn active_native_webview_bridge() -> Option<Arc<dyn WebSandboxNativeBridge>> {
    match bridge_slot().read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Returns `true` when a native OS `WebView` bridge (`WKWebView` / `android.webkit.WebView`) is active.
#[must_use]
pub fn has_native_webview_bridge() -> bool {
    active_native_webview_bridge().is_some()
}

/// JSON request payload passed from Rust into the native OS `WebView` host bridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeWebViewRequest {
    /// Action name: `load_html`, `navigate`, `click`, `input`, `select`, `scroll`, `press_key`,
    /// `hover`, `snapshot`, `evaluate_js`, `screenshot`, `close_session`.
    pub action: String,
    /// Stable `WebViewSession` identifier.
    pub session_id: String,
    /// Raw HTML payload (`load_html`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub html: Option<String>,
    /// Target `http(s)://` URL (`navigate`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Canonical host file path for `loadFileURL` (`navigate` to a local workspace file).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_path: Option<String>,
    /// Canonical workspace root directory for `allowingReadAccessTo` (`loadFileURL` / asset loader).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace_root: Option<String>,
    /// Whether the `WKNavigationDelegate` / `WebViewClient` may follow non-loopback HTTP(S) origins.
    #[serde(default)]
    pub allow_external_navigation: bool,
    /// Element selector (`#id`, `.class`, CSS, `@e1`, `e1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
    /// Viewport click/scroll coordinate X.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    /// Viewport click/scroll coordinate Y.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    /// Text value (`input` / `select`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    /// Scroll delta X (`scroll`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_x: Option<f64>,
    /// Scroll delta Y (`scroll`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_y: Option<f64>,
    /// Key identifier (`press_key`, e.g. `"Enter"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// JavaScript snippet (`evaluate_js`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub script: Option<String>,
}

impl NativeWebViewRequest {
    fn new(action: &str, session_id: &str) -> Self {
        Self {
            action: action.to_owned(),
            session_id: session_id.to_owned(),
            html: None,
            url: None,
            file_path: None,
            workspace_root: None,
            allow_external_navigation: false,
            selector: None,
            x: None,
            y: None,
            value: None,
            delta_x: None,
            delta_y: None,
            key: None,
            script: None,
        }
    }
}

/// Interactive DOM element metadata returned by the native `WebView` DOM inspector.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NativeDomElement {
    /// Deterministic ref ID (`"e1"`, `"e2"`, ...).
    #[serde(default)]
    pub ref_id: String,
    /// Lowercase HTML tag name.
    #[serde(default)]
    pub tag: String,
    /// `id` attribute, if present.
    #[serde(default)]
    pub id: Option<String>,
    /// CSS classes split by whitespace.
    #[serde(default)]
    pub classes: Vec<String>,
    /// Canonical CSS selector (preferring `#id`).
    #[serde(default)]
    pub selector: String,
    /// Visible element text/label/value.
    #[serde(default)]
    pub text: String,
    /// Element rect X coordinate.
    #[serde(default)]
    pub x: f64,
    /// Element rect Y coordinate.
    #[serde(default)]
    pub y: f64,
    /// Element rect width.
    #[serde(default)]
    pub width: f64,
    /// Element rect height.
    #[serde(default)]
    pub height: f64,
    /// Whether the element is interactive.
    #[serde(default = "default_true")]
    pub is_interactive: bool,
    /// Whether the element has non-zero visible bounds.
    #[serde(default = "default_true")]
    pub is_visible: bool,
}

const fn default_true() -> bool {
    true
}

/// Console log entry drained from the native `WebView`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NativeConsoleLog {
    /// Log level (`"log"`, `"info"`, `"warn"`, `"error"`).
    #[serde(default)]
    pub level: String,
    /// Log message text.
    #[serde(default)]
    pub message: String,
    /// Timestamp in epoch milliseconds.
    #[serde(default)]
    pub timestamp_ms: i64,
}

/// Runtime error entry drained from the native `WebView`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NativeRuntimeError {
    /// Error message text.
    #[serde(default)]
    pub message: String,
    /// Source line number.
    #[serde(default)]
    pub source_line: u32,
    /// Source column number.
    #[serde(default)]
    pub source_column: u32,
    /// Source URL.
    #[serde(default)]
    pub source_url: String,
    /// Stack trace string, if available.
    #[serde(default)]
    pub stack_trace: String,
    /// Timestamp in epoch milliseconds.
    #[serde(default)]
    pub timestamp_ms: i64,
}

/// JSON response returned by the native OS `WebView` bridge.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NativeWebViewResponse {
    /// `true` when the command succeeded.
    #[serde(default)]
    pub ok: bool,
    /// Error description when `ok == false`.
    #[serde(default)]
    pub error: Option<String>,
    /// Document title.
    #[serde(default)]
    pub title: Option<String>,
    /// Current document URL.
    #[serde(default)]
    pub url: Option<String>,
    /// Bounded visible body text (`document.body.innerText`).
    #[serde(default)]
    pub visible_text_summary: Option<String>,
    /// Viewport width in logical pixels.
    #[serde(default)]
    pub viewport_width: Option<f64>,
    /// Viewport height in logical pixels.
    #[serde(default)]
    pub viewport_height: Option<f64>,
    /// Whether horizontal layout overflow was detected.
    #[serde(default)]
    pub overflow_detected: bool,
    /// Snapshot timestamp in milliseconds.
    #[serde(default)]
    pub timestamp_ms: i64,
    /// Interactive elements discovered by the real DOM engine.
    #[serde(default)]
    pub interactive_elements: Vec<NativeDomElement>,
    /// Compact aria reference lines (`[e1] button "Increment" (x=...,y=...)`).
    #[serde(default)]
    pub aria_ref_summary: Vec<String>,
    /// New console logs captured since the previous call.
    #[serde(default)]
    pub console_logs: Vec<NativeConsoleLog>,
    /// New uncaught errors captured since the previous call.
    #[serde(default)]
    pub runtime_errors: Vec<NativeRuntimeError>,
    /// New unhandled promise rejections captured since the previous call.
    #[serde(default)]
    pub unhandled_rejections: Vec<NativeRuntimeError>,
    /// Horizontal scroll offset.
    #[serde(default)]
    pub scroll_x: Option<f64>,
    /// Vertical scroll offset.
    #[serde(default)]
    pub scroll_y: Option<f64>,
    /// String result for `evaluate_js`.
    #[serde(default)]
    pub result: Option<String>,
    /// Data URL screenshot (`data:image/png;base64,...`) for `screenshot`.
    #[serde(default)]
    pub screenshot_data_url: Option<String>,
}

fn invoke_bridge(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    req: &NativeWebViewRequest,
) -> Result<NativeWebViewResponse, String> {
    let payload = serde_json::to_string(req)
        .map_err(|err| format!("failed to serialize native WebView request: {err}"))?;
    let raw_reply = bridge.dispatch_json(&payload)?;
    let resp: NativeWebViewResponse = serde_json::from_str(&raw_reply)
        .map_err(|err| format!("failed to parse native WebView response JSON: {err}"))?;
    if !resp.ok {
        let msg = resp
            .error
            .unwrap_or_else(|| format!("native WebView action '{}' failed", req.action));
        return Err(neutralize_page_text(&msg));
    }
    Ok(resp)
}

fn apply_reply_to_session(
    session: &mut WebViewSession,
    resp: NativeWebViewResponse,
) -> DomSnapshot {
    for log in resp.console_logs {
        session.console_logs.push(ConsoleLogRecord {
            level: if log.level.is_empty() {
                "log".to_owned()
            } else {
                neutralize_page_text(&log.level)
            },
            message: neutralize_page_text(&log.message),
            timestamp_ms: log.timestamp_ms,
        });
    }
    for err in resp.runtime_errors {
        session.runtime_errors.push(RuntimeErrorRecord {
            message: neutralize_page_text(&err.message),
            source_line: err.source_line,
            source_column: err.source_column,
            source_url: neutralize_page_text(&err.source_url),
            stack_trace: neutralize_page_text(&err.stack_trace),
            timestamp_ms: err.timestamp_ms,
        });
    }
    for rej in resp.unhandled_rejections {
        session.unhandled_rejections.push(UnhandledRejectionRecord {
            message: neutralize_page_text(&rej.message),
            stack_trace: neutralize_page_text(&rej.stack_trace),
            timestamp_ms: rej.timestamp_ms,
        });
    }
    if let Some(sx) = resp.scroll_x {
        session.scroll_x = sx;
    }
    if let Some(sy) = resp.scroll_y {
        session.scroll_y = sy;
    }

    let elements: Vec<DomElementSnapshot> = resp
        .interactive_elements
        .into_iter()
        .map(|el| DomElementSnapshot {
            ref_id: el.ref_id,
            tag: el.tag,
            id: el.id,
            classes: el.classes,
            selector: el.selector,
            text: el.text,
            bounding_box: DomBoundingBox {
                x: el.x,
                y: el.y,
                width: el.width,
                height: el.height,
            },
            is_interactive: el.is_interactive,
            is_visible: el.is_visible,
        })
        .collect();
    let title = resp.title.as_deref().unwrap_or("").to_owned();
    let summary = resp
        .visible_text_summary
        .as_deref()
        .unwrap_or("")
        .to_owned();
    let viewport = ViewportSize {
        width: resp.viewport_width.unwrap_or(390.0),
        height: resp.viewport_height.unwrap_or(844.0),
    };
    let mut snap = sanitize_dom_snapshot(DomSnapshot {
        title,
        visible_text_summary: summary,
        computed_viewport: viewport,
        overflow_detected: resp.overflow_detected,
        interactive_elements: elements,
        aria_ref_summary: resp.aria_ref_summary,
        console_errors: Vec::new(),
        network_errors: Vec::new(),
        timestamp_ms: resp.timestamp_ms,
    });
    snap.console_errors = session.collected_console_errors();
    snap.network_errors = session.collected_network_errors();
    session.dom_snapshot = Some(snap.clone());
    session.sync_active_tab(resp.url.as_deref());
    snap
}

/// Validates and executes `load_html` via the registered native OS `WebView` bridge.
pub(crate) fn native_load_html(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    html: &str,
    workspace_root: Option<&Path>,
    entry_rel_path: Option<&str>,
) -> Result<DomSnapshot, String> {
    let mut req = NativeWebViewRequest::new("load_html", &session.session_id);
    req.html = Some(html.to_owned());
    req.url = match entry_rel_path.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw_hint) => {
            match classify_strict_loopback_http_url(raw_hint)? {
                LoopbackUrlClassification::Loopback(parsed) => {
                    let active = crate::tools::WebViewSessionRegistry::shared()
                        .has_active_server_on_authority(&parsed.registry_authority);
                    if !active {
                        return Err(format!(
                            "PermissionDenied: loopback base URL '{raw_hint}' is not an active workspace server registered in WebViewSessionRegistry"
                        ));
                    }
                }
                LoopbackUrlClassification::External => {
                    validate_external_webview_url_ssrf(raw_hint)?;
                }
                LoopbackUrlClassification::NotHttp => {}
            }
            Some(raw_hint.to_owned())
        }
        None => None,
    };
    if let Some(root) = workspace_root {
        let canonical = match root.canonicalize() {
            Ok(path) => path,
            Err(err) => {
                tracing::debug!(error = %err, root = %root.display(), "canonicalize workspace_root failed; using raw path");
                root.to_path_buf()
            }
        };
        req.workspace_root = Some(canonical.to_string_lossy().into_owned());
    }
    let resp = invoke_bridge(bridge, &req)?;
    session.html_source = Some(html.to_owned());
    Ok(apply_reply_to_session(session, resp))
}

/// Validates an external `http(s)://` navigation target against strict SSRF policy, blocking
/// loopback, link-local (`169.254.0.0/16`, `fe80::/10`), private RFC 1918/ULA ranges,
/// CGNAT/transition prefixes, and restricted metadata/local hostnames even when
/// `allow_external_navigation == true`.
pub(crate) fn validate_external_webview_url_ssrf(raw_url: &str) -> Result<(), String> {
    let parsed = crate::tools::http::ParsedUrl::parse_for_tool(
        raw_url,
        &crate::types::ToolName::new(crate::names::TOOL_NAME_WEBVIEW_INSPECT),
    )
    .map_err(|err| err.to_string())?;
    let host = parsed.host.as_str();
    if crate::tools::http::ssrf::is_ssrf_blocked_hostname(host) {
        return Err(format!(
            "PermissionDenied: SSRF protection blocked restricted hostname '{host}'"
        ));
    }
    if let Some(ip) = crate::tools::http::ssrf::parse_ip_or_numeric_host(host)
        && crate::tools::http::ssrf::is_ssrf_blocked_ip(&ip)
    {
        return Err(format!(
            "PermissionDenied: SSRF protection blocked restricted IP address '{ip}'"
        ));
    }
    Ok(())
}

/// Validates policy/containment in Rust and dispatches `navigate` via the native OS `WebView`.
pub(crate) fn native_navigate(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    target: &str,
    workspace_root: Option<&Path>,
    policy: &WebSandboxSecurityPolicy,
) -> Result<DomSnapshot, String> {
    let trimmed = target.trim();
    let is_http = trimmed.len() >= 7
        && (trimmed
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("http://"))
            || trimmed
                .get(..8)
                .is_some_and(|p| p.eq_ignore_ascii_case("https://")));

    let mut req = NativeWebViewRequest::new("navigate", &session.session_id);
    req.allow_external_navigation = policy.allow_external_navigation;

    if is_http {
        if contains_forbidden_url_ctrl_or_ws(trimmed) {
            return Err(
                "target URL contains forbidden control characters or whitespace".to_owned(),
            );
        }
        match classify_strict_loopback_http_url(trimmed)? {
            LoopbackUrlClassification::Loopback(parsed) => {
                let active = crate::tools::WebViewSessionRegistry::shared()
                    .has_active_server_on_authority(&parsed.registry_authority);
                if !active {
                    return Err(format!(
                        "PermissionDenied: loopback target '{trimmed}' is not an active workspace server registered in WebViewSessionRegistry"
                    ));
                }
                req.url = Some(trimmed.to_owned());
            }
            LoopbackUrlClassification::External => {
                if !policy.allow_external_navigation {
                    return Err(format!(
                        "PermissionDenied: external URL navigation to '{trimmed}' is forbidden when allow_external_navigation=false"
                    ));
                }
                validate_external_webview_url_ssrf(trimmed)?;
                req.url = Some(trimmed.to_owned());
            }
            LoopbackUrlClassification::NotHttp => {
                return Err(format!("invalid HTTP navigation target '{trimmed}'"));
            }
        }
    } else {
        if contains_forbidden_local_path_ctrl(trimmed) {
            return Err("target path contains forbidden control characters".to_owned());
        }
        if !policy.allow_local_workspace {
            return Err(
                "PermissionDenied: local workspace navigation is disabled by WebSandboxSecurityPolicy"
                    .to_owned(),
            );
        }
        let root = workspace_root.ok_or_else(|| {
            format!("local workspace root unavailable for navigating to '{trimmed}'")
        })?;
        let entry = normalize_workspace_entry_target(root, trimmed);
        let full_entry = resolve_contained_workspace_path(root, "", &entry)?;
        if !full_entry.is_file() {
            return Err(format!(
                "workspace page '{}' not found at {}",
                entry,
                full_entry.display()
            ));
        }
        let canonical_root = match root.canonicalize() {
            Ok(path) => path,
            Err(err) => {
                tracing::debug!(error = %err, root = %root.display(), "canonicalize workspace_root failed; using raw path");
                root.to_path_buf()
            }
        };
        let html_content = match std::fs::read_to_string(&full_entry) {
            Ok(text) => text,
            Err(err) => {
                tracing::debug!(error = %err, path = %full_entry.display(), "failed reading workspace page for fallback html_source cache");
                String::new()
            }
        };
        session.html_source = Some(html_content);
        req.file_path = Some(full_entry.to_string_lossy().into_owned());
        req.workspace_root = Some(canonical_root.to_string_lossy().into_owned());
        req.url = Some(entry);
    }

    let resp = invoke_bridge(bridge, &req)?;
    Ok(apply_reply_to_session(session, resp))
}

/// Dispatches `click` inside the native OS `WebView` and refreshes the session DOM snapshot.
pub(crate) fn native_click(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    selector: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
) -> Result<DomSnapshot, String> {
    let mut req = NativeWebViewRequest::new("click", &session.session_id);
    req.selector = selector.map(str::to_owned);
    req.x = x;
    req.y = y;
    let resp = invoke_bridge(bridge, &req)?;
    Ok(apply_reply_to_session(session, resp))
}

/// Dispatches `input` (setting value + `input`/`change` events) inside the native OS `WebView`.
pub(crate) fn native_input(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    selector: &str,
    value: &str,
) -> Result<DomSnapshot, String> {
    let mut req = NativeWebViewRequest::new("input", &session.session_id);
    req.selector = Some(selector.to_owned());
    req.value = Some(value.to_owned());
    let resp = invoke_bridge(bridge, &req)?;
    Ok(apply_reply_to_session(session, resp))
}

/// Dispatches `select` (`<select>` value update + `change` event) inside the native OS `WebView`.
pub(crate) fn native_select(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    selector: &str,
    value_or_label: &str,
) -> Result<DomSnapshot, String> {
    let mut req = NativeWebViewRequest::new("select", &session.session_id);
    req.selector = Some(selector.to_owned());
    req.value = Some(value_or_label.to_owned());
    let resp = invoke_bridge(bridge, &req)?;
    Ok(apply_reply_to_session(session, resp))
}

/// Dispatches `scroll` inside the native OS `WebView`.
pub(crate) fn native_scroll(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    selector: Option<&str>,
    delta_x: f64,
    delta_y: f64,
) -> Result<DomSnapshot, String> {
    let mut req = NativeWebViewRequest::new("scroll", &session.session_id);
    req.selector = selector.map(str::to_owned);
    req.delta_x = Some(delta_x);
    req.delta_y = Some(delta_y);
    let resp = invoke_bridge(bridge, &req)?;
    Ok(apply_reply_to_session(session, resp))
}

/// Dispatches `press_key` (`keydown`/`keyup` + `Enter` submit) inside the native OS `WebView`.
pub(crate) fn native_press_key(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    key: &str,
    selector: Option<&str>,
) -> Result<DomSnapshot, String> {
    let mut req = NativeWebViewRequest::new("press_key", &session.session_id);
    req.key = Some(key.to_owned());
    req.selector = selector.map(str::to_owned);
    let resp = invoke_bridge(bridge, &req)?;
    Ok(apply_reply_to_session(session, resp))
}

/// Dispatches `hover` (`mouseenter`/`mouseover`) inside the native OS `WebView`.
pub(crate) fn native_hover(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    selector: &str,
) -> Result<DomSnapshot, String> {
    let mut req = NativeWebViewRequest::new("hover", &session.session_id);
    req.selector = Some(selector.to_owned());
    let resp = invoke_bridge(bridge, &req)?;
    Ok(apply_reply_to_session(session, resp))
}

/// Evaluates JavaScript inside the native OS `WebView` when `policy.allow_js_eval == true`.
pub(crate) fn native_evaluate_js(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
    script: &str,
    policy: &WebSandboxSecurityPolicy,
) -> Result<String, String> {
    if !policy.allow_js_eval {
        return Err(
            "PermissionDenied: JavaScript evaluation (`Evaluate`) is disabled by WebSandboxSecurityPolicy (`allow_js_eval = false`)"
                .to_owned(),
        );
    }
    let mut req = NativeWebViewRequest::new("evaluate_js", &session.session_id);
    req.script = Some(script.to_owned());
    let resp = invoke_bridge(bridge, &req)?;
    let result_str = resp
        .result
        .clone()
        .unwrap_or_else(|| "undefined".to_owned());
    let _snap = apply_reply_to_session(session, resp);
    Ok(neutralize_page_text(&result_str))
}

/// Refreshes the live DOM snapshot and drains newly emitted console logs / runtime errors
/// from the native OS `WebView` session without reloading the page.
pub(crate) fn native_snapshot(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
) -> Result<DomSnapshot, String> {
    let req = NativeWebViewRequest::new("snapshot", &session.session_id);
    let resp = invoke_bridge(bridge, &req)?;
    Ok(apply_reply_to_session(session, resp))
}

/// Releases the native OS `WebView` instance backing `session_id`, if any.
pub fn close_native_session(session_id: &str) {
    let Some(bridge) = active_native_webview_bridge() else {
        return;
    };
    let req = NativeWebViewRequest::new("close_session", session_id);
    if let Err(err) = invoke_bridge(&bridge, &req) {
        tracing::debug!(
            session_id = %session_id,
            error = %err,
            "native WebView close_session returned error"
        );
    }
}

/// Captures a real rendered PNG screenshot (`data:image/png;base64,...`) from the native OS `WebView`.
pub(crate) fn native_capture_screenshot(
    bridge: &Arc<dyn WebSandboxNativeBridge>,
    session: &mut WebViewSession,
) -> Result<String, String> {
    let req = NativeWebViewRequest::new("screenshot", &session.session_id);
    let resp = invoke_bridge(bridge, &req)?;
    let url = resp
        .screenshot_data_url
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "native WebView screenshot returned empty payload".to_owned())?;
    session.last_screenshot_data_url = Some(url.clone());
    Ok(url)
}
