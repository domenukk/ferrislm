#![forbid(unsafe_code)]
//! Sandboxed `WebView` inspection, console log capture, and DOM observation tool.
//!
//! Implements milestone **L27.16** and **Track L138.D.1** exposing the `webview_inspect` agent tool
//! for querying rendered DOM snapshots with deterministic `[e1]`..`[eN]` accessibility refs,
//! inspecting console telemetry, reading runtime exceptions, managing multi-tab sessions,
//! and executing synthetic interaction checks during an autonomous agent loop.

use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
};

/// Pluggable driver trait for live `WebView` DOM inspection and JS expression evaluation (`L117.A.2`).
pub trait WebViewDriver: Send + Sync + std::fmt::Debug {
    /// Evaluate a JavaScript expression or DOM mutation against `session_id`.
    ///
    /// # Errors
    ///
    /// Returns an error description if the target session cannot be evaluated.
    fn evaluate_js(&self, session_id: &str, expression: &str) -> Result<String, String>;
}

/// Default session identifier for webview tool interactions.
pub const DEFAULT_WEBVIEW_SESSION_ID: &str = "default";
/// Default tab identifier for the initial page in a `WebViewSession`.
pub const DEFAULT_WEBVIEW_TAB_ID: &str = "tab-1";
/// Standard maximum number of console logs returned in a single inspection query.
pub const DEFAULT_MAX_LOGS_LIMIT: usize = 50;
/// Prefix identifying loopback authority addresses.
pub const LOOPBACK_AUTHORITY_PREFIX: &str = "127.0.0.1:";

pub(crate) const STATUS_EVALUATED: &str = "evaluated";
pub(crate) const RESULT_OK: &str = "ok";

/// 2D bounding box representing an element's computed layout geometry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DomBoundingBox {
    /// X coordinate (pixels from left edge).
    pub x: f64,
    /// Y coordinate (pixels from top edge).
    pub y: f64,
    /// Width in pixels.
    pub width: f64,
    /// Height in pixels.
    pub height: f64,
}

/// Viewport dimensions of the sandboxed `WebView`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewportSize {
    /// Viewport width in logical pixels.
    pub width: f64,
    /// Viewport height in logical pixels.
    pub height: f64,
}

impl Default for ViewportSize {
    fn default() -> Self {
        Self {
            width: 390.0,
            height: 844.0,
        }
    }
}

/// Snapshot of an interactive DOM element.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DomElementSnapshot {
    /// Deterministic accessibility reference ID (e.g. `"e1"`, `"e2"`) (`Track L138.D.1`).
    #[serde(default)]
    pub ref_id: String,
    /// HTML tag name (e.g. `button`, `input`, `a`).
    pub tag: String,
    /// Optional element ID.
    pub id: Option<String>,
    /// CSS class list.
    pub classes: Vec<String>,
    /// Computed CSS selector.
    pub selector: String,
    /// Visible text or value preview.
    pub text: String,
    /// Bounding rectangle in viewport coordinates.
    pub bounding_box: DomBoundingBox,
    /// Whether the element responds to touch/click interactions.
    pub is_interactive: bool,
    /// Whether the element has non-zero geometry and is rendered.
    pub is_visible: bool,
}

/// Captured non-2xx HTTP response or rejected `fetch()` call recorded in a `WebView` session.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebNetworkError {
    /// Requested URL or relative path.
    pub url: String,
    /// Uppercase HTTP method (`"GET"`, `"POST"`, `"PUT"`, `"DELETE"`, `"PATCH"`, etc.).
    pub method: String,
    /// HTTP response status code (e.g. `404`, `500`), or `0` when the network/fetch request threw.
    pub status: u16,
    /// Optional failure description when the `fetch()` promise rejected before receiving a status.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Maximum number of console or network error entries surfaced in a single snapshot.
pub const MAX_SNAPSHOT_TELEMETRY_ERRORS: usize = 64;

/// Structured DOM state snapshot captured from the `WebView` sandbox.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DomSnapshot {
    /// Page document title.
    pub title: String,
    /// Summary of visible body text content.
    pub visible_text_summary: String,
    /// Computed viewport dimensions.
    pub computed_viewport: ViewportSize,
    /// Whether any element or the body causes horizontal/vertical layout overflow.
    pub overflow_detected: bool,
    /// Discovered interactive and focusable elements.
    pub interactive_elements: Vec<DomElementSnapshot>,
    /// Compact accessibility-tree reference lines (`[e1] button "Sign in" (x=120,y=45)`) (`Track L138.D.1`).
    #[serde(default)]
    pub aria_ref_summary: Vec<String>,
    /// Captured `console.error`, `window.onerror`, and unhandled promise rejection messages.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub console_errors: Vec<String>,
    /// Captured non-2xx HTTP `fetch` responses (4xx/5xx) and rejected network requests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub network_errors: Vec<WebNetworkError>,
    /// Timestamp when this snapshot was captured (milliseconds).
    pub timestamp_ms: i64,
}

/// Captured console log entry from the sandboxed `WebView`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsoleLogRecord {
    /// Log severity level (`log`, `info`, `warn`, `error`).
    pub level: String,
    /// Text message payload.
    pub message: String,
    /// Millisecond timestamp of occurrence.
    pub timestamp_ms: i64,
}

/// Captured runtime JavaScript exception from `window.onerror`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeErrorRecord {
    /// Exception message.
    pub message: String,
    /// Source line number where error occurred.
    pub source_line: u32,
    /// Source column number where error occurred.
    pub source_column: u32,
    /// URL or filename of script.
    pub source_url: String,
    /// Complete call stack trace string.
    pub stack_trace: String,
    /// Millisecond timestamp of occurrence.
    pub timestamp_ms: i64,
}

/// Captured unhandled promise rejection from `window.onunhandledrejection`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnhandledRejectionRecord {
    /// Rejection reason or error message.
    pub message: String,
    /// Complete stack trace string if available.
    pub stack_trace: String,
    /// Millisecond timestamp of occurrence.
    pub timestamp_ms: i64,
}

/// Telemetry event emitted by the JavaScript `__flm_observer` shim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event_type", rename_all = "snake_case")]
pub enum WebViewObservationEvent {
    /// Standard console output (`console.log`, `info`, `warn`, `error`).
    ConsoleLog {
        /// Severity level.
        level: String,
        /// Log message.
        message: String,
        /// Millisecond timestamp.
        timestamp_ms: i64,
    },
    /// Uncaught runtime exception.
    RuntimeError {
        /// Error message.
        message: String,
        /// Source line number.
        source_line: u32,
        /// Source column number.
        source_column: u32,
        /// Source URL.
        source_url: String,
        /// Stack trace.
        stack_trace: String,
        /// Millisecond timestamp.
        timestamp_ms: i64,
    },
    /// Unhandled promise rejection.
    UnhandledRejection {
        /// Error message.
        message: String,
        /// Stack trace.
        stack_trace: String,
        /// Millisecond timestamp.
        timestamp_ms: i64,
    },
    /// Non-2xx `fetch()` HTTP response or rejected network request.
    NetworkError {
        /// Target request URL.
        url: String,
        /// Uppercase HTTP method.
        method: String,
        /// HTTP status code (`0` on transport/promise rejection).
        status: u16,
        /// Optional rejection error description.
        #[serde(default)]
        error: Option<String>,
        /// Millisecond timestamp.
        timestamp_ms: i64,
    },
    /// Full DOM state snapshot.
    DomSnapshot {
        /// Document title.
        title: String,
        /// Body text summary.
        visible_text_summary: String,
        /// Computed viewport.
        computed_viewport: ViewportSize,
        /// Overflow flag.
        overflow_detected: bool,
        /// Interactive element list.
        interactive_elements: Vec<DomElementSnapshot>,
        /// Millisecond timestamp.
        timestamp_ms: i64,
    },
    /// Layout overflow detection event.
    LayoutOverflow {
        /// Viewport width.
        viewport_width: f64,
        /// Scroll width.
        scroll_width: f64,
        /// Viewport height.
        viewport_height: f64,
        /// Scroll height.
        scroll_height: f64,
        /// Millisecond timestamp.
        timestamp_ms: i64,
    },
    /// Captured visual screenshot of the rendered viewport (`data:image/...;base64,...`).
    ScreenshotCaptured {
        /// Data URL containing the encoded screenshot image.
        data_url: String,
        /// Captured viewport width in pixels.
        width: u32,
        /// Captured viewport height in pixels.
        height: u32,
        /// Millisecond timestamp.
        timestamp_ms: i64,
    },
}

/// Metadata and cached state for an individual browser tab/page within a [`WebViewSession`] (`Track L138.D.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewTabState {
    /// Unique tab or CDP target identifier (e.g. `"tab-1"`, `"target-1"`).
    pub tab_id: String,
    /// Page URL or workspace path loaded in this tab.
    pub url: String,
    /// Document title of this tab.
    pub title: String,
    /// Whether this tab is currently active in the session.
    pub active: bool,
    /// Cached HTML source for this tab when switching between tabs.
    #[serde(default)]
    pub html_source: Option<String>,
    /// Cached DOM snapshot for this tab when switching between tabs.
    #[serde(default)]
    pub dom_snapshot: Option<DomSnapshot>,
}

const fn default_allow_custom_host_apis() -> bool {
    true
}

fn default_active_tab_id() -> String {
    DEFAULT_WEBVIEW_TAB_ID.to_owned()
}

/// Active state and telemetry log history for a single sandboxed `WebView` session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewSession {
    /// Unique session identifier (e.g. `session-1`, `project-abc`).
    pub session_id: String,
    /// Latest DOM state snapshot.
    pub dom_snapshot: Option<DomSnapshot>,
    /// Chronological list of captured console logs.
    pub console_logs: Vec<ConsoleLogRecord>,
    /// Chronological list of captured runtime exceptions.
    pub runtime_errors: Vec<RuntimeErrorRecord>,
    /// Chronological list of unhandled promise rejections.
    pub unhandled_rejections: Vec<UnhandledRejectionRecord>,
    /// Chronological list of non-2xx HTTP `fetch` responses and rejected network requests.
    #[serde(default)]
    pub network_errors: Vec<WebNetworkError>,
    /// Raw HTML/JS source code loaded in this session.
    pub html_source: Option<String>,
    /// Latest captured screenshot data URL (`data:image/svg+xml;base64,...` or `data:image/png;base64,...`).
    pub last_screenshot_data_url: Option<String>,
    /// Latest JSON result returned by a `window.flmHost.invoke(...)` custom host API call (`L136.B.1`).
    #[serde(default)]
    pub last_host_rpc_result: Option<serde_json::Value>,
    /// Custom JavaScript host API hook registry bound to this session (`L136.B.1`).
    #[serde(skip)]
    pub js_hooks: Option<crate::tools::webview_backend::WebSandboxJsHookRegistry>,
    /// Whether `window.flmHost.invoke(...)` calls are permitted in this session (`L136.A.1`).
    #[serde(default = "default_allow_custom_host_apis")]
    pub allow_custom_host_apis: bool,
    /// Arbitrary client-side state stored under `window.<prop>`.
    #[serde(default)]
    pub window_state: HashMap<String, serde_json::Value>,
    /// Open browser tabs/pages tracked in this session (`Track L138.D.1`).
    #[serde(default)]
    pub tabs: Vec<WebViewTabState>,
    /// Identifier of the currently active tab (`"tab-1"` by default) (`Track L138.D.1`).
    #[serde(default = "default_active_tab_id")]
    pub active_tab_id: String,
    /// Current horizontal scroll offset in pixels (`Track L138.D.1`).
    #[serde(default)]
    pub scroll_x: f64,
    /// Current vertical scroll offset in pixels (`Track L138.D.1`).
    #[serde(default)]
    pub scroll_y: f64,
    /// Selector or `[eN]` ref of the currently hovered element, if any (`Track L138.D.1`).
    #[serde(default)]
    pub hovered_selector: Option<String>,
    /// Persistent cookie key-value pairs for this session (`Track L138.D.1`).
    #[serde(default)]
    pub cookies: HashMap<String, String>,
    /// Persistent `localStorage` key-value pairs for this session (`Track L138.D.1`).
    #[serde(default)]
    pub local_storage: HashMap<String, String>,
}

impl WebViewSession {
    /// Creates a new empty `WebViewSession`.
    #[must_use]
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            dom_snapshot: None,
            console_logs: Vec::new(),
            runtime_errors: Vec::new(),
            unhandled_rejections: Vec::new(),
            network_errors: Vec::new(),
            html_source: None,
            last_screenshot_data_url: None,
            last_host_rpc_result: None,
            js_hooks: None,
            allow_custom_host_apis: true,
            window_state: HashMap::new(),
            tabs: Vec::new(),
            active_tab_id: DEFAULT_WEBVIEW_TAB_ID.to_owned(),
            scroll_x: 0.0,
            scroll_y: 0.0,
            hovered_selector: None,
            cookies: HashMap::new(),
            local_storage: HashMap::new(),
        }
    }

    /// Synchronizes the active tab entry in `self.tabs` with the current `dom_snapshot` and `html_source`.
    pub fn sync_active_tab(&mut self, url_override: Option<&str>) {
        if self.active_tab_id.trim().is_empty() {
            DEFAULT_WEBVIEW_TAB_ID.clone_into(&mut self.active_tab_id);
        }
        let title = self
            .dom_snapshot
            .as_ref()
            .map_or_else(String::new, |s| s.title.clone());
        let active_id = self.active_tab_id.clone();
        let mut found = false;
        for tab in &mut self.tabs {
            if tab.tab_id == active_id {
                tab.active = true;
                if let Some(u) = url_override {
                    u.clone_into(&mut tab.url);
                }
                if !title.is_empty() {
                    tab.title.clone_from(&title);
                }
                tab.html_source.clone_from(&self.html_source);
                tab.dom_snapshot.clone_from(&self.dom_snapshot);
                found = true;
            } else {
                tab.active = false;
            }
        }
        if !found {
            self.tabs.push(WebViewTabState {
                tab_id: active_id,
                url: url_override.unwrap_or("about:blank").to_owned(),
                title,
                active: true,
                html_source: self.html_source.clone(),
                dom_snapshot: self.dom_snapshot.clone(),
            });
        }
    }

    /// Switches the active tab in this session to `target_tab_id`, saving the previous tab's DOM/HTML
    /// and restoring (or initializing) the target tab's state (`Track L138.D.1`).
    pub fn switch_to_tab(&mut self, target_tab_id: &str) -> bool {
        let clean_target = target_tab_id.trim();
        if clean_target.is_empty() {
            return false;
        }
        self.sync_active_tab(None);
        let mut restored_html: Option<String> = None;
        let mut restored_snap: Option<DomSnapshot> = None;
        let mut existed = false;
        for tab in &mut self.tabs {
            if tab.tab_id == clean_target {
                tab.active = true;
                restored_html.clone_from(&tab.html_source);
                restored_snap.clone_from(&tab.dom_snapshot);
                existed = true;
            } else {
                tab.active = false;
            }
        }
        clean_target.clone_into(&mut self.active_tab_id);
        if existed {
            if restored_html.is_some() {
                self.html_source = restored_html;
            }
            if restored_snap.is_some() {
                self.dom_snapshot = restored_snap;
            }
        } else {
            self.tabs.push(WebViewTabState {
                tab_id: clean_target.to_owned(),
                url: "about:blank".to_owned(),
                title: String::new(),
                active: true,
                html_source: None,
                dom_snapshot: None,
            });
        }
        existed
    }

    /// Ingests a structured observation event emitted from the JavaScript bridge.
    pub fn ingest_event(&mut self, event: WebViewObservationEvent) {
        match event {
            WebViewObservationEvent::ConsoleLog {
                level,
                message,
                timestamp_ms,
            } => {
                let is_err = level.eq_ignore_ascii_case("error");
                self.console_logs.push(ConsoleLogRecord {
                    level,
                    message: crate::tools::webview_runtime::neutralize_page_text(&message),
                    timestamp_ms,
                });
                if is_err {
                    self.sync_telemetry_into_snapshot();
                }
            }
            WebViewObservationEvent::RuntimeError {
                message,
                source_line,
                source_column,
                source_url,
                stack_trace,
                timestamp_ms,
            } => {
                self.runtime_errors.push(RuntimeErrorRecord {
                    message: crate::tools::webview_runtime::neutralize_page_text(&message),
                    source_line,
                    source_column,
                    source_url: crate::tools::webview_runtime::neutralize_page_text(&source_url),
                    stack_trace: crate::tools::webview_runtime::neutralize_page_text(&stack_trace),
                    timestamp_ms,
                });
                self.sync_telemetry_into_snapshot();
            }
            WebViewObservationEvent::UnhandledRejection {
                message,
                stack_trace,
                timestamp_ms,
            } => {
                self.unhandled_rejections.push(UnhandledRejectionRecord {
                    message: crate::tools::webview_runtime::neutralize_page_text(&message),
                    stack_trace: crate::tools::webview_runtime::neutralize_page_text(&stack_trace),
                    timestamp_ms,
                });
                self.sync_telemetry_into_snapshot();
            }
            WebViewObservationEvent::NetworkError {
                url,
                method,
                status,
                error,
                timestamp_ms: _,
            } => {
                if self.network_errors.len() < MAX_SNAPSHOT_TELEMETRY_ERRORS {
                    self.network_errors.push(WebNetworkError {
                        url: crate::tools::webview_runtime::neutralize_page_text(&url),
                        method: crate::tools::webview_runtime::neutralize_page_text(&method)
                            .to_ascii_uppercase(),
                        status,
                        error: error
                            .as_deref()
                            .map(crate::tools::webview_runtime::neutralize_page_text),
                    });
                }
                self.sync_telemetry_into_snapshot();
            }
            WebViewObservationEvent::DomSnapshot {
                title,
                visible_text_summary,
                computed_viewport,
                overflow_detected,
                interactive_elements,
                timestamp_ms,
            } => {
                self.dom_snapshot = Some(crate::tools::webview_runtime::sanitize_dom_snapshot(
                    DomSnapshot {
                        title,
                        visible_text_summary,
                        computed_viewport,
                        overflow_detected,
                        interactive_elements,
                        aria_ref_summary: Vec::new(),
                        console_errors: Vec::new(),
                        network_errors: Vec::new(),
                        timestamp_ms,
                    },
                ));
                self.sync_telemetry_into_snapshot();
                self.sync_active_tab(None);
            }
            WebViewObservationEvent::LayoutOverflow {
                viewport_width,
                viewport_height,
                scroll_width,
                scroll_height,
                timestamp_ms,
            } => {
                let overflow =
                    scroll_width > viewport_width + 2.0 || scroll_height > viewport_height + 2.0;
                if let Some(snap) = &mut self.dom_snapshot {
                    snap.overflow_detected = overflow;
                    snap.timestamp_ms = timestamp_ms;
                }
            }
            WebViewObservationEvent::ScreenshotCaptured { data_url, .. } => {
                self.last_screenshot_data_url = Some(data_url);
            }
        }
    }
}

static SHARED_WEBVIEW_REGISTRY: std::sync::LazyLock<WebViewSessionRegistry> =
    std::sync::LazyLock::new(WebViewSessionRegistry::new);

/// Shared registry holding active `WebView` inspection sessions and live workspace HTTP servers.
#[derive(Debug, Clone, Default)]
pub struct WebViewSessionRegistry {
    sessions: Arc<RwLock<HashMap<String, Arc<std::sync::Mutex<WebViewSession>>>>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) servers:
        Arc<RwLock<HashMap<String, Arc<crate::tools::webview_server::LocalWorkspaceWebServer>>>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) registered_loopback_ports: Arc<RwLock<std::collections::HashSet<u16>>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) daemon_loopback_ports: Arc<RwLock<HashMap<u16, crate::task::TaskId>>>,
}

impl WebViewSessionRegistry {
    /// Creates a new empty `WebViewSessionRegistry`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sessions: Arc::new(RwLock::new(HashMap::new())),
            #[cfg(not(target_arch = "wasm32"))]
            servers: Arc::new(RwLock::new(HashMap::new())),
            #[cfg(not(target_arch = "wasm32"))]
            registered_loopback_ports: Arc::new(RwLock::new(std::collections::HashSet::new())),
            #[cfg(not(target_arch = "wasm32"))]
            daemon_loopback_ports: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Returns the process-wide shared `WebViewSessionRegistry`.
    #[must_use]
    pub fn shared() -> Self {
        SHARED_WEBVIEW_REGISTRY.clone()
    }

    fn session_handle(&self, session_id: &str) -> Arc<std::sync::Mutex<WebViewSession>> {
        match self.sessions.read() {
            Ok(map) => {
                if let Some(h) = map.get(session_id) {
                    return Arc::clone(h);
                }
            }
            Err(err) => {
                tracing::error!("failed read lock on WebViewSessionRegistry: {err}");
            }
        }
        match self.sessions.write() {
            Ok(mut map) => Arc::clone(map.entry(session_id.to_owned()).or_insert_with(|| {
                Arc::new(std::sync::Mutex::new(WebViewSession::new(session_id)))
            })),
            Err(err) => {
                tracing::error!("failed write lock on WebViewSessionRegistry: {err}");
                Arc::new(std::sync::Mutex::new(WebViewSession::new(session_id)))
            }
        }
    }

    /// Retrieves or creates a session by identifier.
    #[must_use]
    pub fn get_or_create(&self, session_id: &str) -> WebViewSession {
        let handle = self.session_handle(session_id);
        let guard = match handle.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    /// Mutates a session in place and returns the result of `f` without holding the registry lock.
    pub fn update_session<F, R>(&self, session_id: &str, f: F) -> R
    where
        F: FnOnce(&mut WebViewSession) -> R,
    {
        let handle = self.session_handle(session_id);
        let mut guard = match handle.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        f(&mut guard)
    }

    /// Records an observation event into a specific session.
    pub fn record_event(&self, session_id: &str, event: WebViewObservationEvent) {
        self.update_session(session_id, |session| {
            session.ingest_event(event);
        });
    }

    /// Sets the raw HTML source code loaded in a session, transpiles inline `<script lang="ts">` and
    /// `<style lang="scss">` blocks, stamps deterministic `data-flm-ref` attributes, parses its initial
    /// DOM state, and executes any inline `<script>` tags.
    pub fn set_html_source(&self, session_id: &str, html: String) {
        self.update_session(session_id, move |session| {
            let transpiled =
                crate::tools::webview_server::transpile_inline_ts_and_scss_in_html(&html, None);
            let stamped = crate::tools::webview_runtime::stamp_flm_refs_in_html(&transpiled);
            session.dom_snapshot =
                Some(crate::tools::webview_runtime::parse_simulated_dom(&stamped));
            crate::tools::webview_runtime::execute_inline_scripts(session, &stamped);
            session.html_source = Some(if stamped.is_empty() {
                transpiled
            } else {
                stamped
            });
            session.sync_active_tab(None);
        });
    }

    /// Sets a DOM snapshot directly for a session.
    pub fn set_dom_snapshot(&self, session_id: &str, snapshot: DomSnapshot) {
        self.update_session(session_id, |session| {
            session.dom_snapshot = Some(crate::tools::webview_runtime::sanitize_dom_snapshot(
                snapshot,
            ));
            session.sync_active_tab(None);
        });
    }

    /// Clears all sessions and stops any active workspace HTTP servers in the registry.
    pub fn clear(&self) {
        match self.sessions.write() {
            Ok(mut map) => map.clear(),
            Err(err) => tracing::error!("failed write lock on WebViewSessionRegistry: {err}"),
        }
        #[cfg(not(target_arch = "wasm32"))]
        match self.servers.write() {
            Ok(mut map) => map.clear(),
            Err(err) => {
                tracing::error!("failed write lock on WebViewSessionRegistry servers: {err}");
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        match self.registered_loopback_ports.write() {
            Ok(mut set) => set.clear(),
            Err(err) => {
                tracing::error!(
                    "failed write lock on WebViewSessionRegistry registered_loopback_ports: {err}"
                );
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        match self.daemon_loopback_ports.write() {
            Ok(mut map) => map.clear(),
            Err(err) => {
                tracing::error!(
                    "failed write lock on WebViewSessionRegistry daemon_loopback_ports: {err}"
                );
            }
        }
    }

    /// Starts or replaces a live workspace HTTP server for `session_id` (`axum` + `web_modules::Dev`).
    ///
    /// # Errors
    ///
    /// Returns an error if the server cannot be started on the current platform.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn start_session_server(
        &self,
        session_id: &str,
        workspace_root: std::path::PathBuf,
        js_hooks: crate::tools::webview_backend::WebSandboxJsHookRegistry,
        allow_custom_host_apis: bool,
        port: Option<u16>,
    ) -> Result<Arc<crate::tools::webview_server::LocalWorkspaceWebServer>, String> {
        self.start_session_server_with_handler(
            session_id,
            workspace_root,
            js_hooks,
            allow_custom_host_apis,
            port,
            None,
        )
    }

    /// Starts or replaces a live workspace HTTP server for `session_id`, attaching an optional
    /// [`crate::tools::webview_server::DynamicHttpHandler`] (e.g. an embedded Monty Python
    /// `BaseHTTPRequestHandler` / `SimpleHTTPRequestHandler` subclass).
    ///
    /// # Errors
    ///
    /// Returns an error if the server cannot be started on the current platform.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn start_session_server_with_handler(
        &self,
        session_id: &str,
        workspace_root: std::path::PathBuf,
        js_hooks: crate::tools::webview_backend::WebSandboxJsHookRegistry,
        allow_custom_host_apis: bool,
        port: Option<u16>,
        dynamic_handler: Option<Arc<dyn crate::tools::webview_server::DynamicHttpHandler>>,
    ) -> Result<Arc<crate::tools::webview_server::LocalWorkspaceWebServer>, String> {
        if let Some(requested) = port {
            if dynamic_handler.is_none()
                && let Some(existing) = self.running_server_for(requested, &workspace_root)
                && !existing.has_dynamic_handler()
            {
                tracing::debug!(
                    session_id,
                    port = requested,
                    "reusing running workspace server for the same port and directory"
                );
                return Ok(existing);
            }
            // Tear down any stale server bound to `requested` (different dir or prior handler)
            // so the replacement binds the exact requested port rather than an ephemeral port.
            match self.servers.write() {
                Ok(mut map) => map.retain(|_, srv| srv.port() != requested),
                Err(err) => {
                    tracing::error!("failed write lock on WebViewSessionRegistry servers: {err}");
                }
            }
        }
        let server = Arc::new(
            crate::tools::webview_server::LocalWorkspaceWebServer::start_with_hooks_and_handler_on_port(
                workspace_root,
                js_hooks,
                allow_custom_host_apis,
                port,
                dynamic_handler,
            )?,
        );
        match self.servers.write() {
            Ok(mut map) => {
                if let Some(prev) = map.insert(session_id.to_owned(), Arc::clone(&server)) {
                    tracing::debug!(
                        session_id,
                        prev_port = prev.port(),
                        "replaced previous workspace server for session"
                    );
                }
            }
            Err(err) => {
                tracing::error!("failed write lock on WebViewSessionRegistry servers: {err}");
            }
        }
        Ok(server)
    }

    /// The running workspace server already bound to `port` for `workspace_root`, if any.
    ///
    /// A retried `HTTPServer(("127.0.0.1", 8765), ...)` for a folder that is already being served
    /// returns that server instead of failing with `Address already in use`.
    #[cfg(not(target_arch = "wasm32"))]
    fn running_server_for(
        &self,
        port: u16,
        workspace_root: &std::path::Path,
    ) -> Option<Arc<crate::tools::webview_server::LocalWorkspaceWebServer>> {
        let map = match self.servers.read() {
            Ok(map) => map,
            Err(err) => {
                tracing::error!("failed read lock on WebViewSessionRegistry servers: {err}");
                return None;
            }
        };
        map.values()
            .find(|srv| srv.port() == port && srv.workspace_root() == workspace_root)
            .map(Arc::clone)
    }

    /// Stops and removes any active workspace HTTP server for `session_id`.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn stop_session_server(&self, session_id: &str) -> bool {
        match self.servers.write() {
            Ok(mut map) => map.remove(session_id).is_some(),
            Err(err) => {
                tracing::error!("failed write lock on WebViewSessionRegistry servers: {err}");
                false
            }
        }
    }

    /// Sorted list of loopback TCP ports currently served by active workspace servers.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn active_server_ports(&self) -> Vec<u16> {
        let mut ports: Vec<u16> = match self.servers.read() {
            Ok(map) => map.values().map(|srv| srv.port()).collect(),
            Err(err) => {
                tracing::error!("failed read lock on WebViewSessionRegistry servers: {err}");
                return Vec::new();
            }
        };
        ports.sort_unstable();
        ports.dedup();
        ports
    }

    /// Stops and removes all active workspace HTTP servers, returning how many were stopped.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn stop_all_servers(&self) -> usize {
        match self.servers.write() {
            Ok(mut map) => {
                let count = map.len();
                map.clear();
                count
            }
            Err(err) => {
                tracing::error!("failed write lock on WebViewSessionRegistry servers: {err}");
                0
            }
        }
    }
}

/// Agent tool providing sandboxed inspection and interaction verification of `WebView` apps.
#[derive(Debug, Clone)]
pub struct WebViewInspectTool {
    pub(crate) spec: ToolSpec,
    pub(crate) registry: WebViewSessionRegistry,
    pub(crate) backend: Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    pub(crate) security_policy: crate::tools::webview_backend::WebSandboxSecurityPolicy,
    pub(crate) sandbox_config: crate::tools::webview_backend::WebSandboxConfig,
    pub(crate) js_hooks: crate::tools::webview_backend::WebSandboxJsHookRegistry,
    pub(crate) workspace_root: Option<std::path::PathBuf>,
    pub(crate) execution_mode: flm_config::SessionExecutionMode,
}

impl WebViewInspectTool {
    /// Creates a new `WebViewInspectTool` instance backed by [`WebViewSessionRegistry::shared`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_registry(WebViewSessionRegistry::shared())
    }

    /// Creates a new `WebViewInspectTool` with a specific session registry.
    #[must_use]
    pub fn with_registry(registry: WebViewSessionRegistry) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_webview_inspect_description(),
        );
        let js_hooks = crate::tools::webview_backend::WebSandboxJsHookRegistry::new();
        Self {
            spec,
            registry,
            backend: Arc::new(
                crate::tools::webview_backend::PlaywrightBrowserBackend::discover()
                    .with_js_hooks(js_hooks.clone()),
            ),
            security_policy:
                crate::tools::webview_backend::WebSandboxSecurityPolicy::recommended_balanced(),
            sandbox_config: crate::tools::webview_backend::WebSandboxConfig::default(),
            js_hooks,
            workspace_root: None,
            execution_mode: flm_config::SessionExecutionMode::Standard,
        }
    }

    /// Configures the active [`flm_config::SessionExecutionMode`] (`PlanReadOnly` / `Anonymous` write gate, `SEC-12`).
    #[must_use]
    pub const fn with_execution_mode(mut self, mode: flm_config::SessionExecutionMode) -> Self {
        self.execution_mode = mode;
        self
    }

    /// Configures this tool from a [`crate::tools::webview_backend::WebSandboxConfig`] (`Track L136.A.1`).
    #[must_use]
    pub fn with_sandbox_config(
        mut self,
        config: crate::tools::webview_backend::WebSandboxConfig,
    ) -> Self {
        self.security_policy = config.to_security_policy();
        self.backend =
            crate::tools::webview_backend::WebSandboxBackendRegistry::select_with_config_and_hooks(
                &config,
                self.js_hooks.clone(),
            );
        self.sandbox_config = config;
        self
    }

    /// Attaches a custom [`crate::tools::webview_backend::WebSandboxJsHookRegistry`] (`Track L136.B.1`).
    #[must_use]
    pub fn with_js_hooks(
        mut self,
        js_hooks: crate::tools::webview_backend::WebSandboxJsHookRegistry,
    ) -> Self {
        self.backend =
            crate::tools::webview_backend::WebSandboxBackendRegistry::select_with_config_and_hooks(
                &self.sandbox_config,
                js_hooks.clone(),
            );
        self.js_hooks = js_hooks;
        self
    }

    /// Attaches a custom [`crate::tools::webview_backend::WebSandboxBackend`] implementation.
    #[must_use]
    pub fn with_backend(
        mut self,
        backend: Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> Self {
        self.backend = backend;
        self
    }

    /// Attaches a [`crate::tools::webview_backend::WebSandboxSecurityPolicy`] governing JS execution and navigation.
    #[must_use]
    pub const fn with_security_policy(
        mut self,
        policy: crate::tools::webview_backend::WebSandboxSecurityPolicy,
    ) -> Self {
        self.sandbox_config.allow_js_eval = policy.allow_js_eval;
        self.sandbox_config.allow_external_navigation = policy.allow_external_navigation;
        self.security_policy = policy;
        self
    }

    /// Attaches a local workspace root directory for relative assets.
    #[must_use]
    pub fn with_workspace_root(mut self, root: impl Into<std::path::PathBuf>) -> Self {
        self.workspace_root = Some(root.into());
        self
    }

    /// Returns the active [`crate::tools::webview_backend::WebSandboxBackendKind`].
    #[must_use]
    pub fn backend_kind(&self) -> crate::tools::webview_backend::WebSandboxBackendKind {
        self.backend.kind()
    }

    /// Returns the active [`crate::tools::webview_backend::WebSandboxConfig`].
    #[must_use]
    pub const fn sandbox_config(&self) -> &crate::tools::webview_backend::WebSandboxConfig {
        &self.sandbox_config
    }

    /// Returns the attached [`crate::tools::webview_backend::WebSandboxJsHookRegistry`].
    #[must_use]
    pub const fn js_hooks(&self) -> &crate::tools::webview_backend::WebSandboxJsHookRegistry {
        &self.js_hooks
    }

    /// Returns the active [`crate::tools::webview_backend::WebSandboxSecurityPolicy`].
    #[must_use]
    pub const fn security_policy(
        &self,
    ) -> &crate::tools::webview_backend::WebSandboxSecurityPolicy {
        &self.security_policy
    }

    /// Returns the configured workspace root path, if any.
    #[must_use]
    pub fn workspace_root(&self) -> Option<&std::path::Path> {
        self.workspace_root.as_deref()
    }

    /// Returns a reference to the shared session registry.
    #[must_use]
    pub const fn registry(&self) -> &WebViewSessionRegistry {
        &self.registry
    }

    pub(crate) fn build_dom_state_output(
        session: &WebViewSession,
        html_arg: Option<&str>,
    ) -> crate::tools::webview_output::WebViewDomStateOutput {
        let snap = if let Some(existing) = &session.dom_snapshot {
            existing.clone()
        } else {
            let html_content = html_arg.or(session.html_source.as_deref()).unwrap_or("");
            crate::tools::webview_runtime::parse_simulated_dom(html_content)
        };
        let console_errors = session.collected_console_errors();
        let network_errors = session.collected_network_errors();
        crate::tools::webview_output::WebViewDomStateOutput {
            session_id: session.session_id.clone(),
            title: snap.title,
            visible_text_summary: snap.visible_text_summary,
            viewport: snap.computed_viewport,
            overflow_detected: snap.overflow_detected,
            interactive_elements: snap.interactive_elements,
            aria_ref_summary: snap.aria_ref_summary,
            console_errors,
            network_errors,
            active_tab_id: session.active_tab_id.clone(),
            error_count: session.runtime_errors.len(),
            log_count: session.console_logs.len(),
        }
    }

    pub(crate) fn execute_get_dom_state(
        session: &WebViewSession,
        html_arg: Option<&str>,
    ) -> crate::tools::webview_output::WebViewActionPayload {
        crate::tools::webview_output::WebViewActionPayload::DomState(Self::build_dom_state_output(
            session, html_arg,
        ))
    }

    pub(crate) fn execute_screenshot(
        &self,
        session_id: &str,
        html_arg: Option<&str>,
        active_backend: &Arc<dyn crate::tools::webview_backend::WebSandboxBackend>,
    ) -> crate::tools::webview_output::WebViewActionPayload {
        let backend = Arc::clone(active_backend);
        let session = self.registry.update_session(session_id, |sess| {
            if let Some(html) = html_arg
                && sess.dom_snapshot.is_none()
            {
                let stamped = crate::tools::webview_runtime::stamp_flm_refs_in_html(html);
                sess.dom_snapshot =
                    Some(crate::tools::webview_runtime::parse_simulated_dom(&stamped));
                crate::tools::webview_runtime::execute_inline_scripts(sess, &stamped);
                sess.html_source = Some(stamped);
            }
            if let Err(err) = backend.capture_screenshot(sess) {
                tracing::debug!(error = %err, "backend capture_screenshot fell back to SVG");
            }
            let (_svg, data_url, _w, _h) =
                crate::tools::webview_runtime::render_session_screenshot_svg(sess);
            if sess.last_screenshot_data_url.is_none() {
                sess.last_screenshot_data_url = Some(data_url);
            }
            sess.clone()
        });

        let (svg, rendered_data_url, width, height) =
            crate::tools::webview_runtime::render_session_screenshot_svg(&session);
        let data_url = session
            .last_screenshot_data_url
            .clone()
            .unwrap_or(rendered_data_url);

        let mime_type = if data_url.starts_with("data:image/png;") {
            "image/png"
        } else if data_url.starts_with("data:image/jpeg;") {
            "image/jpeg"
        } else {
            "image/svg+xml"
        };
        let dom_state = Self::build_dom_state_output(&session, html_arg);
        crate::tools::webview_output::WebViewActionPayload::Screenshot(
            crate::tools::webview_output::WebViewScreenshotOutput {
                dom_state,
                screenshot_data_url: data_url.clone(),
                screenshot_svg: svg,
                multimodal_media: crate::tools::webview_output::WebViewMultimodalMedia {
                    mime_type: mime_type.to_owned(),
                    data_url,
                    width,
                    height,
                },
            },
        )
    }

    pub(crate) fn execute_get_console_logs(
        session: &WebViewSession,
        log_level: Option<WebViewLogLevel>,
        limit: usize,
    ) -> crate::tools::webview_output::WebViewActionPayload {
        let level_filter = log_level.unwrap_or(WebViewLogLevel::All).as_str();
        let filtered: Vec<ConsoleLogRecord> = session
            .console_logs
            .iter()
            .filter(|log| level_filter == "all" || log.level.eq_ignore_ascii_case(level_filter))
            .take(limit)
            .cloned()
            .collect();
        let error_count = session
            .console_logs
            .iter()
            .filter(|l| l.level == "error")
            .count();
        let warn_count = session
            .console_logs
            .iter()
            .filter(|l| l.level == "warn")
            .count();
        let filtered_count = filtered.len();
        crate::tools::webview_output::WebViewActionPayload::ConsoleLogs(
            crate::tools::webview_output::WebViewConsoleLogsOutput {
                session_id: session.session_id.clone(),
                total_count: session.console_logs.len(),
                filtered_count,
                error_count,
                warn_count,
                logs: filtered,
            },
        )
    }

    pub(crate) fn execute_get_runtime_errors(
        session: &WebViewSession,
    ) -> crate::tools::webview_output::WebViewActionPayload {
        crate::tools::webview_output::WebViewActionPayload::RuntimeErrors(
            crate::tools::webview_output::WebViewRuntimeErrorsOutput {
                session_id: session.session_id.clone(),
                error_count: session.runtime_errors.len(),
                rejection_count: session.unhandled_rejections.len(),
                runtime_errors: session.runtime_errors.clone(),
                unhandled_rejections: session.unhandled_rejections.clone(),
            },
        )
    }
}

impl Default for WebViewInspectTool {
    fn default() -> Self {
        Self::new()
    }
}

mod webview_serve;
mod webview_tail;
pub use webview_tail::{WebViewAction, WebViewArgs, WebViewLogLevel};
