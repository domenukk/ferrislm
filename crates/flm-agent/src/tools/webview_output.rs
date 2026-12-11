//! Strongly-typed response payloads for [`crate::tools::webview::WebViewInspectTool`] (`webview_inspect`).

use serde::{Deserialize, Serialize};

use crate::tools::webview::{
    ConsoleLogRecord, DomElementSnapshot, RuntimeErrorRecord, UnhandledRejectionRecord,
    ViewportSize, WebNetworkError, WebViewTabState,
};

/// Rendered DOM state snapshot returned by `get_dom_state`, `snapshot`, `write_html`, `load_html`, and `navigate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewDomStateOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Document `<title>` string.
    pub title: String,
    /// Visible text summary extracted from the DOM.
    pub visible_text_summary: String,
    /// Computed viewport dimensions.
    pub viewport: ViewportSize,
    /// Whether horizontal or vertical overflow was detected.
    pub overflow_detected: bool,
    /// Interactive accessibility/DOM elements with `@eN` refs.
    pub interactive_elements: Vec<DomElementSnapshot>,
    /// Concise accessibility tree summary lines.
    pub aria_ref_summary: Vec<String>,
    /// Captured `console.error`, `window.onerror`, and unhandled promise rejection messages.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub console_errors: Vec<String>,
    /// Captured non-2xx HTTP `fetch` responses (4xx/5xx) and rejected network requests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub network_errors: Vec<WebNetworkError>,
    /// Active tab identifier in the session.
    pub active_tab_id: String,
    /// Total count of captured runtime errors.
    pub error_count: usize,
    /// Total count of captured console log entries.
    pub log_count: usize,
}

/// Multimodal media attachment descriptor for `screenshot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewMultimodalMedia {
    /// Media MIME type (`"image/svg+xml"` or `"image/png"`).
    pub mime_type: String,
    /// Base64 data URL of the rendered screenshot.
    pub data_url: String,
    /// Width in pixels.
    pub width: f64,
    /// Height in pixels.
    pub height: f64,
}

/// Strongly-typed response returned by `webview_inspect(action="screenshot")`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewScreenshotOutput {
    /// Underlying DOM state snapshot.
    #[serde(flatten)]
    pub dom_state: WebViewDomStateOutput,
    /// Base64 data URL of the rendered screenshot.
    pub screenshot_data_url: String,
    /// Raw SVG markup of the rendered screenshot.
    pub screenshot_svg: String,
    /// Multimodal attachment descriptor.
    pub multimodal_media: WebViewMultimodalMedia,
}

/// Strongly-typed response returned by `webview_inspect(action="get_console_logs")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewConsoleLogsOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Total unfiltered console log count.
    pub total_count: usize,
    /// Number of logs matching the level filter and limit.
    pub filtered_count: usize,
    /// Total error-level log count.
    pub error_count: usize,
    /// Total warn-level log count.
    pub warn_count: usize,
    /// Filtered console log records.
    pub logs: Vec<ConsoleLogRecord>,
}

/// Strongly-typed response returned by `webview_inspect(action="get_runtime_errors")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewRuntimeErrorsOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Total count of runtime errors.
    pub error_count: usize,
    /// Total count of unhandled promise rejections.
    pub rejection_count: usize,
    /// Captured runtime error records.
    pub runtime_errors: Vec<RuntimeErrorRecord>,
    /// Captured unhandled promise rejection records.
    pub unhandled_rejections: Vec<UnhandledRejectionRecord>,
}

/// Viewport coordinates for a synthetic click action.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WebViewClickCoordinates {
    /// X coordinate in viewport pixels.
    pub x: f64,
    /// Y coordinate in viewport pixels.
    pub y: f64,
}

/// Strongly-typed response returned by `webview_inspect(action="click")`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewClickOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"click"`).
    pub action: String,
    /// Matched element selector or coordinate target description.
    pub target: String,
    /// Updated document `<title>`.
    pub title: String,
    /// Whether the target element was found in the DOM.
    pub element_found: bool,
    /// Whether the click action completed.
    pub success: bool,
    /// Whether a synthetic click event was dispatched.
    pub synthetic_event_dispatched: bool,
    /// Updated visible text summary after click handlers ran.
    pub visible_text_summary: String,
    /// Total console log count after click handlers ran.
    pub log_count: usize,
    /// Matched accessibility ref ID (`"@eN"`), if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_id: Option<String>,
    /// Click coordinates, when `x` and `y` were provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coordinates: Option<WebViewClickCoordinates>,
    /// Captured `console.error`, `window.onerror`, and unhandled rejection messages.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub console_errors: Vec<String>,
    /// Captured non-2xx HTTP `fetch` responses and rejected network requests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub network_errors: Vec<WebNetworkError>,
}

/// Strongly-typed response returned by `webview_inspect(action="input" | "type_text")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewInputOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"input"`).
    pub action: String,
    /// Target CSS selector or `@eN` ref.
    pub target_selector: String,
    /// Text value assigned to the input element.
    pub value_set: String,
    /// Whether the target element was found in the DOM.
    pub element_found: bool,
    /// Updated visible text summary.
    pub visible_text_summary: String,
    /// Whether the input action completed.
    pub success: bool,
    /// Matched accessibility ref ID (`"@eN"`), if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_id: Option<String>,
}

/// Strongly-typed response returned by `webview_inspect(action="select")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewSelectOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"select"`).
    pub action: String,
    /// Resolved CSS selector of the `<select>` element.
    pub target_selector: String,
    /// Selected option value.
    pub selected_value: String,
    /// Whether the target element was found in the DOM.
    pub element_found: bool,
    /// Updated visible text summary.
    pub visible_text_summary: String,
    /// Whether the select action completed.
    pub success: bool,
    /// Matched accessibility ref ID (`"@eN"`), if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_id: Option<String>,
}

/// Strongly-typed response returned by `webview_inspect(action="scroll")`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewScrollOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"scroll"`).
    pub action: String,
    /// Scroll target selector or `"window"`.
    pub target_selector: String,
    /// Applied horizontal scroll delta.
    pub delta_x: f64,
    /// Applied vertical scroll delta.
    pub delta_y: f64,
    /// Resulting horizontal scroll offset.
    pub scroll_x: f64,
    /// Resulting vertical scroll offset.
    pub scroll_y: f64,
    /// Whether the scroll action completed.
    pub success: bool,
}

/// Strongly-typed response returned by `webview_inspect(action="press_key")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewPressKeyOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"press_key"`).
    pub action: String,
    /// Dispatched key name.
    pub key: String,
    /// Target selector or `"body"`.
    pub target_selector: String,
    /// Matched accessibility ref ID (`"@eN"`), if any.
    pub ref_id: Option<String>,
    /// Whether pressing `"Enter"` triggered form submission.
    pub form_submitted: bool,
    /// Updated visible text summary.
    pub visible_text_summary: String,
    /// Whether the key press action completed.
    pub success: bool,
}

/// Strongly-typed response returned by `webview_inspect(action="hover")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewHoverOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"hover"`).
    pub action: String,
    /// Target CSS selector.
    pub target_selector: String,
    /// Matched accessibility ref ID (`"@eN"`), if any.
    pub ref_id: Option<String>,
    /// Currently hovered element selector.
    pub hovered_selector: Option<String>,
    /// Whether the target element was found in the DOM.
    pub element_found: bool,
    /// Updated visible text summary.
    pub visible_text_summary: String,
    /// Whether the hover action completed.
    pub success: bool,
}

/// Strongly-typed response returned by `webview_inspect(action="list_tabs")`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewListTabsOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"list_tabs"`).
    pub action: String,
    /// Currently active tab identifier.
    pub active_tab_id: String,
    /// Total number of open tabs.
    pub tab_count: usize,
    /// Open tab descriptors.
    pub tabs: Vec<WebViewTabState>,
    /// Whether the `list_tabs` action completed.
    pub success: bool,
}

/// Strongly-typed response returned by `webview_inspect(action="switch_tab")`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewSwitchTabOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"switch_tab"`).
    pub action: String,
    /// Newly active tab identifier.
    pub active_tab_id: String,
    /// Active tab document `<title>`.
    pub title: String,
    /// Active tab visible text summary.
    pub visible_text_summary: String,
    /// Total number of open tabs.
    pub tab_count: usize,
    /// Open tab descriptors.
    pub tabs: Vec<WebViewTabState>,
    /// Whether the `switch_tab` action completed.
    pub success: bool,
}

/// Strongly-typed response returned by `webview_inspect(action="evaluate")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewEvaluateOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Execution status (`"evaluated"`).
    pub status: String,
    /// Evaluated JavaScript return value string.
    pub result: String,
    /// Total console log count after evaluation.
    pub log_count: usize,
    /// Total runtime error count after evaluation.
    pub error_count: usize,
    /// Captured `console.error`, `window.onerror`, and unhandled rejection messages.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub console_errors: Vec<String>,
    /// Captured non-2xx HTTP `fetch` responses and rejected network requests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub network_errors: Vec<WebNetworkError>,
}

/// Strongly-typed response returned by `webview_inspect(action="register_js_hook")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewRegisterJsHookOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"register_js_hook"`).
    pub action: String,
    /// Registration status (`"registered"`).
    pub status: String,
    /// Registered host API name.
    pub api_name: String,
    /// Optional JavaScript wrapper snippet.
    pub js_wrapper_script: Option<String>,
    /// Total number of registered JS hooks.
    pub hook_count: usize,
}

/// Strongly-typed response returned by `webview_inspect(action="call_host_api")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewCallHostApiOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"call_host_api"`).
    pub action: String,
    /// Execution status (`"ok"`).
    pub status: String,
    /// Invoked host API name.
    pub api_name: String,
    /// Structured JSON payload returned by the host API handler.
    pub result: serde_json::Value,
}

/// Strongly-typed response returned by `webview_inspect(action="serve")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewServeOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"serve"`).
    pub action: String,
    /// Server lifecycle status (`"serving"`).
    pub status: String,
    /// Underlying HTTP server engine (`"axum+web_modules"`).
    pub engine: String,
    /// Bound loopback TCP port.
    pub port: u16,
    /// Base loopback URL (`http://127.0.0.1:<port>`).
    pub base_url: String,
    /// Full entry-point URL (`http://127.0.0.1:<port>/<entry>`).
    pub url: String,
    /// Served workspace root directory path.
    pub workspace_root: String,
    /// Whether `tower-livereload` is active.
    pub live_reload: bool,
    /// Whether on-the-fly TypeScript (`oxc`) and SCSS (`grass`) compilation is active.
    pub typescript_and_scss: bool,
}

/// Strongly-typed response returned by `webview_inspect(action="stop_server")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebViewStopServerOutput {
    /// Target `WebView` session identifier.
    pub session_id: String,
    /// Executed action name (`"stop_server"`).
    pub action: String,
    /// Server lifecycle status (`"stopped"`).
    pub status: String,
    /// Whether an active server was running and stopped for this session.
    pub was_running: bool,
}

/// Strongly-typed action-specific payload variants for [`WebViewInspectOutput`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WebViewActionPayload {
    /// DOM state snapshot (`get_dom_state`, `snapshot`, `write_html`, `load_html`, `navigate`).
    DomState(WebViewDomStateOutput),
    /// Screenshot capture (`screenshot`).
    Screenshot(WebViewScreenshotOutput),
    /// Console log query (`get_console_logs`).
    ConsoleLogs(WebViewConsoleLogsOutput),
    /// Runtime error query (`get_runtime_errors`).
    RuntimeErrors(WebViewRuntimeErrorsOutput),
    /// Synthetic click (`click`).
    Click(WebViewClickOutput),
    /// Text input (`input`, `type_text`).
    Input(WebViewInputOutput),
    /// Dropdown option selection (`select`).
    Select(WebViewSelectOutput),
    /// Viewport or element scroll (`scroll`).
    Scroll(WebViewScrollOutput),
    /// Keyboard key dispatch (`press_key`).
    PressKey(WebViewPressKeyOutput),
    /// Element hover (`hover`).
    Hover(WebViewHoverOutput),
    /// Open tab listing (`list_tabs`).
    ListTabs(WebViewListTabsOutput),
    /// Active tab switch (`switch_tab`).
    SwitchTab(WebViewSwitchTabOutput),
    /// JavaScript evaluation (`evaluate`).
    Evaluate(WebViewEvaluateOutput),
    /// Declarative JS host hook registration (`register_js_hook`).
    RegisterJsHook(WebViewRegisterJsHookOutput),
    /// Host API invocation (`call_host_api`).
    CallHostApi(WebViewCallHostApiOutput),
    /// Live workspace HTTP server start (`serve`).
    Serve(WebViewServeOutput),
    /// Live workspace HTTP server stop (`stop_server`).
    StopServer(WebViewStopServerOutput),
}

/// Strongly-typed top-level response returned by [`crate::tools::webview::WebViewInspectTool`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebViewInspectOutput {
    /// Action-specific response fields.
    #[serde(flatten)]
    pub payload: WebViewActionPayload,
    /// Active `WebSandboxBackend` kind identifier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_kind: Option<String>,
    /// URL fetched or navigated during this invocation, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loaded_url: Option<String>,
}
